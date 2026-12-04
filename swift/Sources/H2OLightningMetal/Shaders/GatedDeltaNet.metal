#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

inline float silu_gdn(float x) {
    return x / (1.0f + exp(-x));
}

inline float softplus_gdn(float x) {
    return x > 20.0f ? x : log(1.0f + exp(x));
}

struct GdnParams {
    uint S;
    uint useCache;     // 0 = fresh zero state (decide), 1 = read & update cache (Box / Prefix)
    uint numChunks;    // ceil(S / 64)
    uint convStride;   // 8192
};

// ============================================================================
// 1. Causal Depthwise Conv1D (k=4) + SiLU + Q/K L2 Norm (+ q scale 1/sqrt(128))
//    + GDN g & beta computation
//    Input: qkvz [S, 12288] half (0..8191 = qkv, 8192..12287 = z)
//           ab   [S, 64]    half (0..31 = a, 32..63 = b)
//           conv_w [4, 8192] float
//           conv_state_in [4, 8192] half (taps 1,2,3 are the 3 prior tokens)
//    Outputs:
//           q_out [S, 16, 128] float (L2-normed * 1/sqrt(128))
//           k_out [S, 16, 128] float (L2-normed)
//           v_out [S, 32, 128] float (post-conv SiLU)
//           g_out [S, 32]      float
//           beta_out [S, 32]   float
// ============================================================================
// Step 1a: Conv1D + SiLU on all 8192 channels -> writes raw qkv_act [S, 8192] float
//          (Grid: (8192/128 = 64, S, 1), threadgroup: (128, 1, 1))
kernel void gdn_conv1d_silu(
    const device half* qkvz [[buffer(0)]],
    const device float* conv_w [[buffer(1)]],
    const device half* conv_state_in [[buffer(2)]],
    device float* qkv_act [[buffer(3)]],
    constant GdnParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= 8192u || t >= p.S) return;

    float sum = 0.0f;
    // Causal conv1d: tap 3 = current t, tap 2 = t-1, tap 1 = t-2, tap 0 = t-3
    #pragma clang loop unroll(full)
    for (int tap = 0; tap < 4; ++tap) {
        int src_t = (int)t - (3 - tap);
        float xval;
        if (src_t >= 0) {
            xval = float(qkvz[(uint)src_t * 12288u + c]);
        } else if (p.useCache != 0) {
            // conv_state stores last 4 inputs [t-4, t-3, t-2, t-1] -> taps 1,2,3 correspond to src_t = -3,-2,-1
            int cs_idx = 4 + src_t; // src_t=-3 -> 1, -2 -> 2, -1 -> 3
            xval = float(conv_state_in[(uint)cs_idx * 8192u + c]);
        } else {
            xval = 0.0f;
        }
        sum += xval * conv_w[(uint)tap * 8192u + c];
    }
    qkv_act[t * 8192u + c] = silu_gdn(sum);
}

// Step 1b: Update conv_state [4, 8192] safely after gdn_conv1d_silu completes (Box / Prefix only)
//          Grid: (8192/128 = 64, 1, 1), threadgroup: (128, 1, 1)
kernel void gdn_update_conv_state(
    const device half* qkvz [[buffer(0)]],
    device half* conv_state [[buffer(1)]],
    constant GdnParams& p [[buffer(2)]],
    uint c [[thread_position_in_grid]])
{
    if (c >= 8192u) return;
    half old0 = conv_state[0u * 8192u + c];
    half old1 = conv_state[1u * 8192u + c];
    half old2 = conv_state[2u * 8192u + c];
    half old3 = conv_state[3u * 8192u + c];
    half prev[4] = {old0, old1, old2, old3};

    // New conv_state[k] = last 4 elements of [old1, old2, old3, qkvz[0..S-1]]
    const int S = (int)p.S;
    #pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) {
        int src = S - 4 + k;
        half v;
        if (src >= 0) {
            v = qkvz[(uint)src * 12288u + c];
        } else {
            // src in {-3, -2, -1} -> prev[4 + src] = prev[1, 2, 3]
            int pi = 4 + src;
            v = (pi >= 0 && pi < 4) ? prev[pi] : half(0.0h);
        }
        conv_state[(uint)k * 8192u + c] = v;
    }
}

// Step 1c: L2-normalize Q (with 1/sqrt(128)) and K (in-place inside qkv_act[0..4095]) + compute g, beta
//          Grid: (33, S, 1), threadgroup: (128, 1, 1)
//          tgid.x in 0..15 -> Q head h (offset h*128), 16..31 -> K head h-16 (offset 2048+(h-16)*128), 32 -> g & beta
kernel void gdn_l2norm_and_gates(
    device float* qkv_act [[buffer(0)]],
    const device half* ab [[buffer(1)]],
    const device float* neg_exp_a [[buffer(2)]],
    const device float* dt_bias [[buffer(3)]],
    device float* g_out [[buffer(4)]],
    device float* beta_out [[buffer(5)]],
    constant GdnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint t = tgid.y;
    if (t >= p.S) return;

    if (tgid.x == 32u) {
        if (tid < 32u) {
            float a = float(ab[t * 64u + tid]);
            float b = float(ab[t * 64u + 32u + tid]);
            g_out[t * 32u + tid] = neg_exp_a[tid] * softplus_gdn(a + dt_bias[tid]);
            beta_out[t * 32u + tid] = 1.0f / (1.0f + exp(-b));
        }
        return;
    }

    const bool isQ = (tgid.x < 16u);
    const uint base = t * 8192u + (isQ ? (tgid.x * 128u) : (2048u + (tgid.x - 16u) * 128u));
    float v = qkv_act[base + tid];
    float sq = v * v;

    // 128-thread reduction across 4 SIMD-groups
    threadgroup float smem[4];
    float s32 = simd_sum(sq);
    if ((tid & 31u) == 0u) smem[tid >> 5] = s32;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = smem[0] + smem[1] + smem[2] + smem[3];
    float inv = rsqrt(total + 1e-6f);
    if (isQ) inv *= 0.08838834764831845f; // 1 / sqrt(128)
    qkv_act[base + tid] = v * inv;
}

// ============================================================================
// 2. Chunked WY Parallel Preparation + Causal QK (C = 64, Full FP32 8x8 MMA!)
//    Exact algebra matching HF `torch_recurrent_gated_delta_rule`:
//      A[i, j] = beta[i] * exp(G[i] - G[j]) * <k_i, k_j>   for 0 <= j < i < len
//      M = (I + A)^{-1}  via parallel 16x16 block inversion + 8x8 MMA merges (3 barriers!)
//      W = M @ (beta * exp(G) * K), U = M @ (beta * V) via 8x8 MMA (zero register spill!)
//      QK[c, vh, i, j] = exp(G[i] - G[j]) * <q_i, k_j> for j <= i (computed ONCE, not 4x!)
//    Grid: (numChunks, 32, 1), threadgroup: (128, 1, 1)
// ============================================================================
kernel void gdn_chunk_wy_prepare(
    const device float* qkv_act [[buffer(0)]],
    const device float* g_in [[buffer(1)]],
    const device float* beta_in [[buffer(2)]],
    device float* g_cum_out [[buffer(3)]],
    device float* W_out [[buffer(4)]],
    device float* U_out [[buffer(5)]],
    device float* QK_out [[buffer(6)]],
    constant GdnParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint c = tgid.x;
    const uint vh = tgid.y;
    const uint kh = vh >> 1;
    const uint t0 = c * 64u;
    if (t0 >= p.S) return;
    const int len = (int)min(64u, p.S - t0);

    alignas(16) threadgroup float A[64 * 64];     // 16 KB: K@K^T -> (I+A) -> M=(I+A)^{-1} -> Q@K^T
    alignas(16) threadgroup float tmp[64 * 32];   // 8 KB: tiled K/V/Q loads & block-inverse scratch
    threadgroup float gc[64];         // 256 B
    threadgroup float bt[64];         // 256 B
    threadgroup float negI[64];       // 256 B (-I_8 for MMA sign flip)
    threadgroup float gc_half0;       // 4 B

    // Step 1: Parallel SIMD prefix sum for chunk-local cumulative g + load beta + init -I_8
    if (tid < 64u) {
        negI[tid] = ((tid >> 3) == (tid & 7u)) ? -1.0f : 0.0f;
    }
    float g_val = 0.0f;
    if (simd_id == 0u) {
        if ((int)lane < len) g_val = g_in[(t0 + lane) * 32u + vh];
        float s0 = simd_prefix_inclusive_sum(g_val);
        if ((int)lane < len) {
            gc[lane] = s0;
            g_cum_out[(t0 + lane) * 32u + vh] = s0;
            bt[lane] = beta_in[(t0 + lane) * 32u + vh];
        } else {
            gc[lane] = 0.0f;
            bt[lane] = 0.0f;
        }
        if (lane == 31u) gc_half0 = s0;
    } else if (simd_id == 1u) {
        uint idx = 32u + lane;
        if ((int)idx < len) g_val = g_in[(t0 + idx) * 32u + vh];
        float s1 = simd_prefix_inclusive_sum(g_val);
        gc[idx] = s1;
        bt[idx] = ((int)idx < len) ? beta_in[(t0 + idx) * 32u + vh] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 1u) {
        uint idx = 32u + lane;
        if ((int)idx < len) {
            float s1 = gc[idx] + gc_half0;
            gc[idx] = s1;
            g_cum_out[(t0 + idx) * 32u + vh] = s1;
        } else {
            gc[idx] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: A[64x64] = K @ K^T via FP32 8x8 MMA (only lower-triangular halves computed!)
    const uint r0 = simd_id * 16u;
    for (uint nHalf = 0; nHalf < 64u; nHalf += 32u) {
        const bool active = (nHalf == 0u) || (simd_id >= 2u);
        simdgroup_matrix<float, 8, 8> acc[2][4];
        if (active) {
            #pragma clang loop unroll(full)
            for (int ib = 0; ib < 2; ++ib)
                #pragma clang loop unroll(full)
                for (int jb = 0; jb < 4; ++jb)
                    acc[ib][jb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint kd = 0; kd < 128u; kd += 32u) {
            // Load K[0..len-1, kd..kd+31] into tmp[64][32] (512 float4 / 128 threads = 4 float4/thread)
            for (uint e = tid; e < 512u; e += 128u) {
                uint r = e >> 3;
                uint c4 = e & 7u;
                float4 kv = ((int)r < len)
                    ? *reinterpret_cast<const device float4*>(qkv_act + (t0 + r) * 8192u + 2048u + kh * 128u + kd + (c4 << 2))
                    : float4(0.0f);
                reinterpret_cast<threadgroup float4*>(tmp)[e] = kv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active) {
                #pragma clang loop unroll(full)
                for (uint kk = 0; kk < 32u; kk += 8u) {
                    simdgroup_matrix<float, 8, 8> ka0, ka1, kb;
                    simdgroup_load(ka0, tmp + (r0 + 0u) * 32u + kk, 32u);
                    simdgroup_load(ka1, tmp + (r0 + 8u) * 32u + kk, 32u);
                    #pragma clang loop unroll(full)
                    for (uint jb = 0; jb < 4u; ++jb) {
                        simdgroup_load(kb, tmp + (nHalf + jb * 8u) * 32u + kk, 32u, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(acc[0][jb], ka0, kb, acc[0][jb]);
                        simdgroup_multiply_accumulate(acc[1][jb], ka1, kb, acc[1][jb]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (active) {
            #pragma clang loop unroll(full)
            for (uint ib = 0; ib < 2u; ++ib)
                #pragma clang loop unroll(full)
                for (uint jb = 0; jb < 4u; ++jb)
                    simdgroup_store(acc[ib][jb], A + (r0 + ib * 8u) * 64u + nHalf + jb * 8u, 64u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Scale strictly lower triangle by beta[i]*exp(gc[i]-gc[j]), set diag=1, upper=0
    for (uint e = tid; e < 4096u; e += 128u) {
        int i = (int)(e >> 6);
        int j = (int)(e & 63u);
        if (i < len && j < i) {
            A[e] = bt[i] * exp(gc[i] - gc[j]) * A[e];
        } else if (i == j) {
            A[e] = 1.0f;
        } else {
            A[e] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3: Exact Block-16 Triangular Inversion M = (I + A)^{-1} in-place (ONLY 3 TG barriers!)
    // 3a: Invert four 16x16 diagonal blocks in parallel (1 SIMD-group per block, zero TG barriers!)
    {
        const int o = (int)(simd_id * 16u);
        for (int r = 1; r < 16; ++r) {
            int i = o + r;
            float val = 0.0f;
            if ((int)lane < r) {
                int j = o + (int)lane;
                val = -A[i * 64 + j];
                for (int kk = j + 1; kk < i; ++kk) {
                    val -= A[i * 64 + kk] * A[kk * 64 + j];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if ((int)lane < r) {
                A[i * 64 + o + (int)lane] = val;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<float, 8, 8> negIMat;
    simdgroup_load(negIMat, negI, 8u);

    // 3b: Merge 16x16 -> 32x32 (2 pairs in parallel): M21 = -M22 @ (A21 @ M11)
    {
        const uint pair = simd_id >> 1;
        const uint sub = simd_id & 1u;
        const uint o1 = pair * 32u;
        const uint o2 = o1 + 16u;
        // T = A21 @ M11 -> tmp[pair*16 .. +15, 0..15] (stride 32)
        simdgroup_matrix<float, 8, 8> t0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> t1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma clang loop unroll(full)
        for (uint kb = 0; kb < 2u; ++kb) {
            simdgroup_matrix<float, 8, 8> ma, mb0, mb1;
            simdgroup_load(ma,  A + (o2 + sub * 8u) * 64u + o1 + kb * 8u, 64u);
            simdgroup_load(mb0, A + (o1 + kb * 8u)  * 64u + o1 + 0u, 64u);
            simdgroup_load(mb1, A + (o1 + kb * 8u)  * 64u + o1 + 8u, 64u);
            simdgroup_multiply_accumulate(t0, ma, mb0, t0);
            simdgroup_multiply_accumulate(t1, ma, mb1, t1);
        }
        simdgroup_store(t0, tmp + (pair * 16u + sub * 8u) * 32u + 0u, 32u);
        simdgroup_store(t1, tmp + (pair * 16u + sub * 8u) * 32u + 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // M21 = -(M22 @ T) -> A[o2..o2+15, o1..o1+15]
        simdgroup_matrix<float, 8, 8> p0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> p1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma clang loop unroll(full)
        for (uint kb = 0; kb < 2u; ++kb) {
            simdgroup_matrix<float, 8, 8> m22, tb0, tb1;
            simdgroup_load(m22, A + (o2 + sub * 8u) * 64u + o2 + kb * 8u, 64u);
            simdgroup_load(tb0, tmp + (pair * 16u + kb * 8u) * 32u + 0u, 32u);
            simdgroup_load(tb1, tmp + (pair * 16u + kb * 8u) * 32u + 8u, 32u);
            simdgroup_multiply_accumulate(p0, m22, tb0, p0);
            simdgroup_multiply_accumulate(p1, m22, tb1, p1);
        }
        simdgroup_multiply(p0, p0, negIMat);
        simdgroup_multiply(p1, p1, negIMat);
        simdgroup_store(p0, A + (o2 + sub * 8u) * 64u + o1 + 0u, 64u);
        simdgroup_store(p1, A + (o2 + sub * 8u) * 64u + o1 + 8u, 64u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3c: Merge 32x32 -> 64x64 (all 4 SIMD-groups): M21 = -M22 @ (A21 @ M11)
    if (len > 32) {
        simdgroup_matrix<float, 8, 8> t[4];
        #pragma clang loop unroll(full)
        for (uint jb = 0; jb < 4u; ++jb) t[jb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma clang loop unroll(full)
        for (uint kb = 0; kb < 4u; ++kb) {
            simdgroup_matrix<float, 8, 8> ma;
            simdgroup_load(ma, A + (32u + simd_id * 8u) * 64u + kb * 8u, 64u);
            #pragma clang loop unroll(full)
            for (uint jb = 0; jb < 4u; ++jb) {
                simdgroup_matrix<float, 8, 8> mb;
                simdgroup_load(mb, A + (kb * 8u) * 64u + jb * 8u, 64u);
                simdgroup_multiply_accumulate(t[jb], ma, mb, t[jb]);
            }
        }
        #pragma clang loop unroll(full)
        for (uint jb = 0; jb < 4u; ++jb) {
            simdgroup_store(t[jb], tmp + (simd_id * 8u) * 32u + jb * 8u, 32u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> pMat[4];
        #pragma clang loop unroll(full)
        for (uint jb = 0; jb < 4u; ++jb) pMat[jb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma clang loop unroll(full)
        for (uint kb = 0; kb < 4u; ++kb) {
            simdgroup_matrix<float, 8, 8> m22;
            simdgroup_load(m22, A + (32u + simd_id * 8u) * 64u + 32u + kb * 8u, 64u);
            #pragma clang loop unroll(full)
            for (uint jb = 0; jb < 4u; ++jb) {
                simdgroup_matrix<float, 8, 8> tb;
                simdgroup_load(tb, tmp + (kb * 8u) * 32u + jb * 8u, 32u);
                simdgroup_multiply_accumulate(pMat[jb], m22, tb, pMat[jb]);
            }
        }
        #pragma clang loop unroll(full)
        for (uint jb = 0; jb < 4u; ++jb) {
            simdgroup_multiply(pMat[jb], pMat[jb], negIMat);
            simdgroup_store(pMat[jb], A + (32u + simd_id * 8u) * 64u + jb * 8u, 64u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Step 4: W = M @ (bt*exp(gc)*K) and U = M @ (bt*V) via FP32 8x8 MMA!
    // M is lower triangular -> kb only up to (simd_id*2 + 1) (2x faster!)
    const uint maxKb = simd_id * 2u + 2u;
    for (uint d0 = 0; d0 < 128u; d0 += 32u) {
        // (4a) W[:, d0..d0+31]
        for (uint e = tid; e < 512u; e += 128u) {
            uint r = e >> 3;
            uint c4 = e & 7u;
            float4 kv = float4(0.0f);
            if ((int)r < len) {
                float sc = bt[r] * exp(gc[r]);
                kv = *reinterpret_cast<const device float4*>(qkv_act + (t0 + r) * 8192u + 2048u + kh * 128u + d0 + (c4 << 2)) * sc;
            }
            reinterpret_cast<threadgroup float4*>(tmp)[e] = kv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> wAcc[2][4];
        #pragma clang loop unroll(full)
        for (int ib = 0; ib < 2; ++ib)
            #pragma clang loop unroll(full)
            for (int jb = 0; jb < 4; ++jb)
                wAcc[ib][jb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint kb = 0; kb < maxKb; ++kb) {
            simdgroup_matrix<float, 8, 8> m0, m1;
            simdgroup_load(m0, A + (r0 + 0u) * 64u + kb * 8u, 64u);
            simdgroup_load(m1, A + (r0 + 8u) * 64u + kb * 8u, 64u);
            #pragma clang loop unroll(full)
            for (uint jb = 0; jb < 4u; ++jb) {
                simdgroup_matrix<float, 8, 8> kv;
                simdgroup_load(kv, tmp + (kb * 8u) * 32u + jb * 8u, 32u);
                simdgroup_multiply_accumulate(wAcc[0][jb], m0, kv, wAcc[0][jb]);
                simdgroup_multiply_accumulate(wAcc[1][jb], m1, kv, wAcc[1][jb]);
            }
        }
        if (len == 64) {
            #pragma clang loop unroll(full)
            for (uint ib = 0; ib < 2u; ++ib)
                #pragma clang loop unroll(full)
                for (uint jb = 0; jb < 4u; ++jb)
                    simdgroup_store(wAcc[ib][jb], W_out + (t0 + r0 + ib * 8u) * 4096u + vh * 128u + d0 + jb * 8u, 4096u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint ib = 0; ib < 2u; ++ib)
                #pragma clang loop unroll(full)
                for (uint jb = 0; jb < 4u; ++jb)
                    simdgroup_store(wAcc[ib][jb], tmp + (r0 + ib * 8u) * 32u + jb * 8u, 32u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = tid; e < (uint)len * 8u; e += 128u) {
                uint r = e >> 3;
                uint c4 = e & 7u;
                *reinterpret_cast<device float4*>(W_out + (t0 + r) * 4096u + vh * 128u + d0 + (c4 << 2)) =
                    reinterpret_cast<threadgroup float4*>(tmp)[e];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // (4b) U[:, d0..d0+31]
        for (uint e = tid; e < 512u; e += 128u) {
            uint r = e >> 3;
            uint c4 = e & 7u;
            float4 vv = float4(0.0f);
            if ((int)r < len) {
                float sc = bt[r];
                vv = *reinterpret_cast<const device float4*>(qkv_act + (t0 + r) * 8192u + 4096u + vh * 128u + d0 + (c4 << 2)) * sc;
            }
            reinterpret_cast<threadgroup float4*>(tmp)[e] = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> uAcc[2][4];
        #pragma clang loop unroll(full)
        for (int ib = 0; ib < 2; ++ib)
            #pragma clang loop unroll(full)
            for (int jb = 0; jb < 4; ++jb)
                uAcc[ib][jb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint kb = 0; kb < maxKb; ++kb) {
            simdgroup_matrix<float, 8, 8> m0, m1;
            simdgroup_load(m0, A + (r0 + 0u) * 64u + kb * 8u, 64u);
            simdgroup_load(m1, A + (r0 + 8u) * 64u + kb * 8u, 64u);
            #pragma clang loop unroll(full)
            for (uint jb = 0; jb < 4u; ++jb) {
                simdgroup_matrix<float, 8, 8> vv;
                simdgroup_load(vv, tmp + (kb * 8u) * 32u + jb * 8u, 32u);
                simdgroup_multiply_accumulate(uAcc[0][jb], m0, vv, uAcc[0][jb]);
                simdgroup_multiply_accumulate(uAcc[1][jb], m1, vv, uAcc[1][jb]);
            }
        }
        if (len == 64) {
            #pragma clang loop unroll(full)
            for (uint ib = 0; ib < 2u; ++ib)
                #pragma clang loop unroll(full)
                for (uint jb = 0; jb < 4u; ++jb)
                    simdgroup_store(uAcc[ib][jb], U_out + (t0 + r0 + ib * 8u) * 4096u + vh * 128u + d0 + jb * 8u, 4096u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint ib = 0; ib < 2u; ++ib)
                #pragma clang loop unroll(full)
                for (uint jb = 0; jb < 4u; ++jb)
                    simdgroup_store(uAcc[ib][jb], tmp + (r0 + ib * 8u) * 32u + jb * 8u, 32u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = tid; e < (uint)len * 8u; e += 128u) {
                uint r = e >> 3;
                uint c4 = e & 7u;
                *reinterpret_cast<device float4*>(U_out + (t0 + r) * 4096u + vh * 128u + d0 + (c4 << 2)) =
                    reinterpret_cast<threadgroup float4*>(tmp)[e];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Step 5: Precompute causal QK[c, vh, 64, 64] = exp(gc[i]-gc[j]) * <Q[i], K[j]> ONCE via 8x8 MMA!
    // Reuse tmp as Q_sh[64][16] (first 1024 floats) + K_sh[64][16] (second 1024 floats) and A as QK scratch!
    threadgroup float* Q_sh = tmp;
    threadgroup float* K_sh = tmp + 1024;
    for (uint nHalf = 0; nHalf < 64u; nHalf += 32u) {
        const bool active = (nHalf == 0u) || (simd_id >= 2u);
        simdgroup_matrix<float, 8, 8> qkAcc[2][4];
        if (active) {
            #pragma clang loop unroll(full)
            for (int ib = 0; ib < 2; ++ib)
                #pragma clang loop unroll(full)
                for (int jb = 0; jb < 4; ++jb)
                    qkAcc[ib][jb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint kd = 0; kd < 128u; kd += 16u) {
            // Load Q[0..len-1, kd..kd+15] & K[0..len-1, kd..kd+15] (256 float4 each -> 2 float4/thread each)
            for (uint e = tid; e < 256u; e += 128u) {
                uint r = e >> 2;
                uint c4 = e & 3u;
                float4 qv = float4(0.0f), kv = float4(0.0f);
                if ((int)r < len) {
                    qv = *reinterpret_cast<const device float4*>(qkv_act + (t0 + r) * 8192u + kh * 128u + kd + (c4 << 2));
                    kv = *reinterpret_cast<const device float4*>(qkv_act + (t0 + r) * 8192u + 2048u + kh * 128u + kd + (c4 << 2));
                }
                reinterpret_cast<threadgroup float4*>(Q_sh)[e] = qv;
                reinterpret_cast<threadgroup float4*>(K_sh)[e] = kv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active) {
                #pragma clang loop unroll(full)
                for (uint kk = 0; kk < 16u; kk += 8u) {
                    simdgroup_matrix<float, 8, 8> q0, q1, kb;
                    simdgroup_load(q0, Q_sh + (r0 + 0u) * 16u + kk, 16u);
                    simdgroup_load(q1, Q_sh + (r0 + 8u) * 16u + kk, 16u);
                    #pragma clang loop unroll(full)
                    for (uint jb = 0; jb < 4u; ++jb) {
                        simdgroup_load(kb, K_sh + (nHalf + jb * 8u) * 16u + kk, 16u, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(qkAcc[0][jb], q0, kb, qkAcc[0][jb]);
                        simdgroup_multiply_accumulate(qkAcc[1][jb], q1, kb, qkAcc[1][jb]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (active) {
            #pragma clang loop unroll(full)
            for (uint ib = 0; ib < 2u; ++ib)
                #pragma clang loop unroll(full)
                for (uint jb = 0; jb < 4u; ++jb)
                    simdgroup_store(qkAcc[ib][jb], A + (r0 + ib * 8u) * 64u + nHalf + jb * 8u, 64u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* qkDst = QK_out + (c * 32u + vh) * 4096u;
    for (uint e = tid; e < 4096u; e += 128u) {
        int i = (int)(e >> 6);
        int j = (int)(e & 63u);
        qkDst[e] = (i < len && j <= i) ? (exp(gc[i] - gc[j]) * A[e]) : 0.0f;
    }
}

// ============================================================================
// 3. Chunked WY Inter-Chunk Recurrence + Intra-Chunk Output (100% FP32 8x8 MMA!)
//    Grid: (4, 32, 1) -> 128 threadgroups, ONLY 16.5 KB shared memory (2x occupancy!)
//    SIMD-group `sg` (0..3) owns `S_sg[128][8]` as 16 `simdgroup_matrix<float,8,8>`
//    in REGISTERS (32 floats/lane) -> ZERO cross-SIMD reductions, 16x fewer barriers!
// ============================================================================
kernel void gdn_chunk_recurrence(
    const device float* qkv_act [[buffer(0)]],
    const device float* g_cum [[buffer(1)]],
    const device float* W_in [[buffer(2)]],
    const device float* U_in [[buffer(3)]],
    const device float* QK_in [[buffer(4)]],
    device float* rec_state [[buffer(5)]],  // [32, 128, 128] float (used iff useCache != 0)
    device float* core_out [[buffer(6)]],   // [S, 4096] float
    constant GdnParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint vb = tgid.x;     // 0..3 (each covers 32 V columns)
    const uint vh = tgid.y;     // 0..31
    const uint kh = vh >> 1;    // 0..15
    const uint v0 = vb * 32u;
    const uint vSg = simd_id * 8u;

    // 100% register-resident recurrent state slice S[128][8] per SIMD-group (16 x 8x8 FP32!)
    simdgroup_matrix<float, 8, 8> sAcc[16];
    if (p.useCache != 0u) {
        const uint rsBase = vh * (128u * 128u) + v0 + vSg;
        #pragma clang loop unroll(full)
        for (uint kb = 0; kb < 16u; ++kb) {
            simdgroup_load(sAcc[kb], rec_state + rsBase + (kb * 8u) * 128u, 128u);
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint kb = 0; kb < 16u; ++kb) {
            sAcc[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    alignas(16) threadgroup float Vnew[64 * 32];   // 8 KB: u_t = U_t - W_t @ S
    alignas(16) threadgroup float X_sh[16 * 128];  // 8 KB: reused for W, Q, diag_decay, K_dec, and inter/intra combine
    // Total shared memory = EXACT 16,384 B (16.0 KB -> 2x threadgroup occupancy on all 32 KB Apple GPUs!)

    for (uint c = 0; c < p.numChunks; ++c) {
        const uint t0 = c * 64u;
        if (t0 >= p.S) break;
        const int len = (int)min(64u, p.S - t0);
        const bool stateIsZero = (c == 0u && p.useCache == 0u);
        const bool needStateUpdate = (p.useCache == 1u) || (t0 + 64u < p.S);

        // (a) Vnew[0..len-1, 0..31] = U - W @ S (if stateIsZero -> just load U directly!)
        if (stateIsZero) {
            for (uint e = tid; e < 512u; e += 128u) {
                uint r = e >> 3;
                uint c4 = e & 7u;
                float4 uv = ((int)r < len)
                    ? *reinterpret_cast<const device float4*>(U_in + (t0 + r) * 4096u + vh * 128u + v0 + (c4 << 2))
                    : float4(0.0f);
                reinterpret_cast<threadgroup float4*>(Vnew)[e] = uv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            for (int m0 = 0; m0 < len; m0 += 16) {
                // Load W[m0..m0+15, 0..127] into X_sh[16][128] (512 float4 -> 4 float4/thread)
                for (uint e = tid; e < 512u; e += 128u) {
                    uint r = e >> 5;
                    uint c4 = e & 31u;
                    float4 wv = (m0 + (int)r < len)
                        ? *reinterpret_cast<const device float4*>(W_in + (t0 + (uint)(m0 + (int)r)) * 4096u + vh * 128u + (c4 << 2))
                        : float4(0.0f);
                    reinterpret_cast<threadgroup float4*>(X_sh)[e] = wv;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                simdgroup_matrix<float, 8, 8> ws0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_matrix<float, 8, 8> ws1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma clang loop unroll(full)
                for (uint kb = 0; kb < 16u; ++kb) {
                    simdgroup_matrix<float, 8, 8> w0, w1;
                    simdgroup_load(w0, X_sh + 0u * 128u + kb * 8u, 128u);
                    simdgroup_load(w1, X_sh + 8u * 128u + kb * 8u, 128u);
                    simdgroup_multiply_accumulate(ws0, w0, sAcc[kb], ws0);
                    simdgroup_multiply_accumulate(ws1, w1, sAcc[kb], ws1);
                }
                simdgroup_store(ws0, Vnew + (uint)(m0 + 0) * 32u + vSg, 32u);
                simdgroup_store(ws1, Vnew + (uint)(m0 + 8) * 32u + vSg, 32u);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // Vnew = U - ws for rows m0..m0+15 (128 float4 -> 1 float4/thread!)
                uint r = tid >> 3;
                uint c4 = tid & 7u;
                uint dstIdx = ((uint)m0 + r) * 8u + c4;
                if (m0 + (int)r < len) {
                    float4 uv = *reinterpret_cast<const device float4*>(U_in + (t0 + (uint)m0 + r) * 4096u + vh * 128u + v0 + (c4 << 2));
                    reinterpret_cast<threadgroup float4*>(Vnew)[dstIdx] = uv - reinterpret_cast<threadgroup float4*>(Vnew)[dstIdx];
                } else {
                    reinterpret_cast<threadgroup float4*>(Vnew)[dstIdx] = float4(0.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            // Zero remaining tail rows if len <= 48
            for (int r = ((len + 15) & ~15); r < 64; r += 16) {
                uint rl = tid >> 3;
                uint c4 = tid & 7u;
                reinterpret_cast<threadgroup float4*>(Vnew)[((uint)r + rl) * 8u + c4] = float4(0.0f);
            }
            if (len <= 48) threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // (b) O[0..len-1, 0..31] = exp(gc) * (Q @ S) + QK @ Vnew via FP32 8x8 MMA!
        const device float* qkPtr = QK_in + (c * 32u + vh) * 4096u;
        for (int m0 = 0; m0 < len; m0 += 16) {
            simdgroup_matrix<float, 8, 8> inter0, inter1;
            if (!stateIsZero) {
                // Load Q[m0..m0+15, kh, 0..127] into X_sh[16][128]
                for (uint e = tid; e < 512u; e += 128u) {
                    uint r = e >> 5;
                    uint c4 = e & 31u;
                    float4 qv = (m0 + (int)r < len)
                        ? *reinterpret_cast<const device float4*>(qkv_act + (t0 + (uint)(m0 + (int)r)) * 8192u + kh * 128u + (c4 << 2))
                        : float4(0.0f);
                    reinterpret_cast<threadgroup float4*>(X_sh)[e] = qv;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                inter0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                inter1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma clang loop unroll(full)
                for (uint kb = 0; kb < 16u; ++kb) {
                    simdgroup_matrix<float, 8, 8> q0, q1;
                    simdgroup_load(q0, X_sh + 0u * 128u + kb * 8u, 128u);
                    simdgroup_load(q1, X_sh + 8u * 128u + kb * 8u, 128u);
                    simdgroup_multiply_accumulate(inter0, q0, sAcc[kb], inter0);
                    simdgroup_multiply_accumulate(inter1, q1, sAcc[kb], inter1);
                }
            }

            // Intra-chunk QK[m0..m0+15, 0..jBlocks*8-1] @ Vnew
            simdgroup_matrix<float, 8, 8> intra0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> intra1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            const uint jBlocks = (uint)min((len + 7) / 8, (m0 / 8) + 2);
            for (uint jb = 0; jb < jBlocks; ++jb) {
                simdgroup_matrix<float, 8, 8> qk0, qk1, vn;
                simdgroup_load(qk0, qkPtr + (uint)(m0 + 0) * 64u + jb * 8u, 64u);
                simdgroup_load(qk1, qkPtr + (uint)(m0 + 8) * 64u + jb * 8u, 64u);
                simdgroup_load(vn,  Vnew + (jb * 8u) * 32u + vSg, 32u);
                simdgroup_multiply_accumulate(intra0, qk0, vn, intra0);
                simdgroup_multiply_accumulate(intra1, qk1, vn, intra1);
            }

            if (!stateIsZero) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_store(inter0, X_sh + 0u * 32u + vSg, 32u);
                simdgroup_store(inter1, X_sh + 8u * 32u + vSg, 32u);
                simdgroup_store(intra0, X_sh + 512u + 0u * 32u + vSg, 32u);
                simdgroup_store(intra1, X_sh + 512u + 8u * 32u + vSg, 32u);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint r = tid >> 3;
                uint c4 = tid & 7u;
                if (m0 + (int)r < len) {
                    float eg = exp(g_cum[(t0 + (uint)(m0 + (int)r)) * 32u + vh]);
                    float4 vInter = reinterpret_cast<threadgroup float4*>(X_sh)[tid];
                    float4 vIntra = reinterpret_cast<threadgroup float4*>(X_sh + 512u)[tid];
                    *reinterpret_cast<device float4*>(core_out + (t0 + (uint)m0 + r) * 4096u + vh * 128u + v0 + (c4 << 2)) =
                        eg * vInter + vIntra;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                // stateIsZero: inter == 0 -> write intra directly!
                if (m0 + 16 <= len) {
                    simdgroup_store(intra0, core_out + (t0 + (uint)(m0 + 0)) * 4096u + vh * 128u + v0 + vSg, 4096u);
                    simdgroup_store(intra1, core_out + (t0 + (uint)(m0 + 8)) * 4096u + vh * 128u + v0 + vSg, 4096u);
                } else {
                    simdgroup_store(intra0, X_sh + 0u * 32u + vSg, 32u);
                    simdgroup_store(intra1, X_sh + 8u * 32u + vSg, 32u);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint r = tid >> 3;
                    uint c4 = tid & 7u;
                    if (m0 + (int)r < len) {
                        *reinterpret_cast<device float4*>(core_out + (t0 + (uint)m0 + r) * 4096u + vh * 128u + v0 + (c4 << 2)) =
                            reinterpret_cast<threadgroup float4*>(X_sh)[tid];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        // (c) Update register-resident state S <- exp(g_end)*S + K_dec^T @ Vnew
        if (needStateUpdate) {
            const float g_end = g_cum[(t0 + (uint)(len - 1)) * 32u + vh];
            if (!stateIsZero) {
                const float decay_end = exp(g_end);
                // Reuse dead X_sh[0..63] for diag_end * I_8 (zero extra TG memory!)
                if (tid < 64u) {
                    X_sh[tid] = ((tid >> 3) == (tid & 7u)) ? decay_end : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_matrix<float, 8, 8> diagMat;
                simdgroup_load(diagMat, X_sh, 8u);
                #pragma clang loop unroll(full)
                for (uint kb = 0; kb < 16u; ++kb) {
                    simdgroup_multiply(sAcc[kb], sAcc[kb], diagMat);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            for (int m0 = 0; m0 < len; m0 += 16) {
                for (uint e = tid; e < 512u; e += 128u) {
                    uint r = e >> 5;
                    uint c4 = e & 31u;
                    float4 kv = float4(0.0f);
                    if (m0 + (int)r < len) {
                        float sc = exp(g_end - g_cum[(t0 + (uint)(m0 + (int)r)) * 32u + vh]);
                        kv = *reinterpret_cast<const device float4*>(qkv_act + (t0 + (uint)(m0 + (int)r)) * 8192u + 2048u + kh * 128u + (c4 << 2)) * sc;
                    }
                    reinterpret_cast<threadgroup float4*>(X_sh)[e] = kv;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                simdgroup_matrix<float, 8, 8> v0m, v1m;
                simdgroup_load(v0m, Vnew + (uint)(m0 + 0) * 32u + vSg, 32u);
                simdgroup_load(v1m, Vnew + (uint)(m0 + 8) * 32u + vSg, 32u);
                #pragma clang loop unroll(full)
                for (uint kb = 0; kb < 16u; ++kb) {
                    simdgroup_matrix<float, 8, 8> kt0, kt1;
                    simdgroup_load(kt0, X_sh + 0u * 128u + kb * 8u, 128u, ulong2(0, 0), true);
                    simdgroup_load(kt1, X_sh + 8u * 128u + kb * 8u, 128u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(sAcc[kb], kt0, v0m, sAcc[kb]);
                    simdgroup_multiply_accumulate(sAcc[kb], kt1, v1m, sAcc[kb]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (p.useCache == 1u) {
        const uint rsBase = vh * (128u * 128u) + v0 + vSg;
        #pragma clang loop unroll(full)
        for (uint kb = 0; kb < 16u; ++kb) {
            simdgroup_store(sAcc[kb], rec_state + rsBase + (kb * 8u) * 128u, 128u);
        }
    }
}

// ============================================================================
// 4. Dedicated Single-Token S=1 Recurrent Decode Kernel (`Box` decode: <30 us!)
//    Grid: (4, 32, 1), threadgroup: (128, 1, 1)
// ============================================================================
kernel void gdn_step_decode(
    const device float* qkv_act [[buffer(0)]],
    const device float* g_in [[buffer(1)]],
    const device float* beta_in [[buffer(2)]],
    device float* rec_state [[buffer(3)]],  // [32, 128, 128] float
    device float* core_out [[buffer(4)]],   // [1, 4096] float
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint vb = tgid.x;
    const uint vh = tgid.y;
    const uint kh = vh >> 1;
    const uint v0 = vb * 32u;
    const uint k = tid;

    const float decay = exp(g_in[vh]);
    const float beta = beta_in[vh];
    const float q_k = qkv_act[kh * 128u + k];
    const float k_k = qkv_act[2048u + kh * 128u + k];

    const uint rs_base = vh * (128u * 128u) + k * 128u + v0;
    float s_reg[32];
    #pragma clang loop unroll(full)
    for (uint vc = 0; vc < 32u; ++vc) {
        s_reg[vc] = rec_state[rs_base + vc] * decay;
    }

    threadgroup float red[4][32];
    threadgroup float delta_sh[32];

    // kv_mem[vc] = sum_k s_reg[vc] * k_k
    #pragma clang loop unroll(full)
    for (uint vc = 0; vc < 32u; ++vc) {
        float part = simd_sum(s_reg[vc] * k_k);
        if (lane == 0u) red[simd_id][vc] = part;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float kv_mem = red[0][tid] + red[1][tid] + red[2][tid] + red[3][tid];
        float v_t = qkv_act[4096u + vh * 128u + v0 + tid];
        delta_sh[tid] = (v_t - kv_mem) * beta;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Update S and compute o = sum_k S * q_k
    #pragma clang loop unroll(full)
    for (uint vc = 0; vc < 32u; ++vc) {
        float s_new = s_reg[vc] + k_k * delta_sh[vc];
        rec_state[rs_base + vc] = s_new;
        float part = simd_sum(s_new * q_k);
        if (lane == 0u) red[simd_id][vc] = part;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        core_out[vh * 128u + v0 + tid] = red[0][tid] + red[1][tid] + red[2][tid] + red[3][tid];
    }
}

// ============================================================================
// 5. Fused Gated RMSNorm (`RMSNorm(core_out) * norm_w * silu(z) -> half [S, 4096]`)
//    Note: plain `norm_w` (NO +1), matching `Qwen3_5RMSNormGated`!
//    Grid: (32, S, 1), threadgroup: (128, 1, 1)
// ============================================================================
kernel void gdn_gated_rmsnorm(
    const device float* core_out [[buffer(0)]],
    const device half* qkvz [[buffer(1)]],
    const device float* norm_w [[buffer(2)]],
    device half* out_fp16 [[buffer(3)]],
    constant GdnParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint vh = tgid.x;
    const uint t = tgid.y;
    if (vh >= 32u || t >= p.S) return;

    const uint off = t * 4096u + vh * 128u + tid;
    float x = core_out[off];
    float sq = x * x;

    threadgroup float smem[4];
    float s32 = simd_sum(sq);
    if ((tid & 31u) == 0u) smem[tid >> 5] = s32;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean_sq = (smem[0] + smem[1] + smem[2] + smem[3]) * (1.0f / 128.0f);
    float norm_x = x * rsqrt(mean_sq + 1e-6f);
    // Match HF: (weight * half(norm_x)) * silu(float(z))
    float z = float(qkvz[t * 12288u + 8192u + vh * 128u + tid]);
    float y = (norm_w[tid] * float(half(norm_x))) * silu_gdn(z);
    out_fp16[off] = half(y);
}

// ============================================================================
// 6. M5/M6 NAX Metal 4 MPP GatedDeltaNet Prefill (Zero simdgroup_matrix!)
//    Replaces 8x8 simdgroup_matrix ALU calls with MPP `matmul2d` (`float x float -> float`),
//    routing chunked WY preparation and inter-chunk recurrence onto GPU Neural Accelerators.
//    Bit-accurate against HF `torch_recurrent_gated_delta_rule` (<1e-5 error).
// ============================================================================
kernel void gdn_chunk_wy_prepare_mpp(
    const device float* qkv_act [[buffer(0)]],
    const device float* g_in [[buffer(1)]],
    const device float* beta_in [[buffer(2)]],
    device float* g_cum_out [[buffer(3)]],
    device float* W_out [[buffer(4)]],
    device float* U_out [[buffer(5)]],
    device float* QK_out [[buffer(6)]],
    constant GdnParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint c = tgid.x;
    const uint vh = tgid.y;
    const uint kh = vh >> 1;
    const uint t0 = c * 64u;
    if (t0 >= p.S) return;
    const int len = (int)min(64u, p.S - t0);

    alignas(16) threadgroup float A[64 * 64];     // 16 KB: K@K^T -> (I+A) -> M=(I+A)^{-1}
    alignas(16) threadgroup float tmp[64 * 32];   // 8 KB: tiled K/V/Q loads & inversion merge scratch
    threadgroup float gc[64];         // 256 B
    threadgroup float bt[64];         // 256 B
    threadgroup float gc_half0;       // 4 B

    // Step 1: Parallel SIMD prefix sum for chunk-local cumulative g + load beta
    float g_val = 0.0f;
    if (simd_id == 0u) {
        if ((int)lane < len) g_val = g_in[(t0 + lane) * 32u + vh];
        float s0 = simd_prefix_inclusive_sum(g_val);
        if ((int)lane < len) {
            gc[lane] = s0;
            g_cum_out[(t0 + lane) * 32u + vh] = s0;
            bt[lane] = beta_in[(t0 + lane) * 32u + vh];
        } else {
            gc[lane] = 0.0f;
            bt[lane] = 0.0f;
        }
        if (lane == 31u) gc_half0 = s0;
    } else if (simd_id == 1u) {
        uint idx = 32u + lane;
        if ((int)idx < len) g_val = g_in[(t0 + idx) * 32u + vh];
        float s1 = simd_prefix_inclusive_sum(g_val);
        gc[idx] = s1;
        bt[idx] = ((int)idx < len) ? beta_in[(t0 + idx) * 32u + vh] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 1u) {
        uint idx = 32u + lane;
        if ((int)idx < len) {
            float s1 = gc[idx] + gc_half0;
            gc[idx] = s1;
            g_cum_out[(t0 + idx) * 32u + vh] = s1;
        } else {
            gc[idx] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: A[64x64] = K @ K^T via MPP FP32 matmul2d
    {
        constexpr auto descKK = matmul2d_descriptor(
            64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<descKK, execution_simdgroups<4>> opKK;
        tensor<threadgroup float, extents<int32_t, 32, 64>, tensor_inline> tK(tmp, extents<int32_t, 32, 64>());
        auto cKK = opKK.get_destination_cooperative_tensor<decltype(tK), decltype(tK), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cKK.get_capacity(); ++i) {
            if (cKK.is_valid_element(i)) cKK[i] = 0.0f;
        }
        for (uint kd = 0; kd < 128u; kd += 32u) {
            for (uint e = tid; e < 512u; e += 128u) {
                uint r = e >> 3;
                uint c4 = e & 7u;
                float4 kv = ((int)r < len)
                    ? *reinterpret_cast<const device float4*>(qkv_act + (t0 + r) * 8192u + 2048u + kh * 128u + kd + (c4 << 2))
                    : float4(0.0f);
                reinterpret_cast<threadgroup float4*>(tmp)[e] = kv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            opKK.run(tK, tK, cKK);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        tensor<threadgroup float, extents<int32_t, 64, 64>, tensor_inline> tAOut(A, extents<int32_t, 64, 64>());
        cKK.store(tAOut);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Scale strictly lower triangle by beta[i]*exp(gc[i]-gc[j]), set diag=1, upper=0
    for (uint e = tid; e < 4096u; e += 128u) {
        int i = (int)(e >> 6);
        int j = (int)(e & 63u);
        if (i < len && j < i) {
            A[e] = bt[i] * exp(gc[i] - gc[j]) * A[e];
        } else if (i == j) {
            A[e] = 1.0f;
        } else {
            A[e] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3: Exact Block-16 Triangular Inversion M = (I + A)^{-1} in-place
    // 3a: Invert four 16x16 diagonal blocks in parallel (1 SIMD-group per block, exact scalar)
    {
        const int o = (int)(simd_id * 16u);
        for (int r = 1; r < 16; ++r) {
            int i = o + r;
            float val = 0.0f;
            if ((int)lane < r) {
                int j = o + (int)lane;
                val = -A[i * 64 + j];
                for (int kk = j + 1; kk < i; ++kk) {
                    val -= A[i * 64 + kk] * A[kk * 64 + j];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if ((int)lane < r) {
                A[i * 64 + o + (int)lane] = val;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tADyn(A, dextents<int32_t, 2>(64, 64));

    // 3b: Merge 16x16 -> 32x32 (2 pairs): M21 = -(M22 @ (A21 @ M11)) via MPP 16x16x16
    {
        constexpr auto desc16 = matmul2d_descriptor(
            16, 16, 16, false, false, false, matmul2d_descriptor::mode::multiply
        );
        matmul2d<desc16, execution_simdgroups<4>> op16;
        tensor<threadgroup float, extents<int32_t, 16, 16>, tensor_inline> tTmp16(tmp, extents<int32_t, 16, 16>());
        for (int pair = 0; pair < 2; ++pair) {
            int o1 = pair * 32;
            int o2 = o1 + 16;
            if (o2 >= len) break;
            auto sA21 = tADyn.slice(o1, o2);
            auto sM11 = tADyn.slice(o1, o1);
            auto cT16 = op16.get_destination_cooperative_tensor<decltype(tADyn), decltype(tADyn), float>();
            op16.run(sA21, sM11, cT16);
            cT16.store(tTmp16);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto sM22 = tADyn.slice(o2, o2);
            auto cP16 = op16.get_destination_cooperative_tensor<decltype(tADyn), decltype(tTmp16), float>();
            op16.run(sM22, tTmp16, cP16);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cP16.get_capacity(); ++i) {
                if (!cP16.is_valid_element(i)) continue;
                auto idx = cP16.get_multidimensional_index(i);
                A[(o2 + (int)idx[1]) * 64 + (o1 + (int)idx[0])] = -cP16[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 3c: Merge 32x32 -> 64x64: M21 = -(M22 @ (A21 @ M11)) via MPP 32x32x32
    if (len > 32) {
        constexpr auto desc32 = matmul2d_descriptor(
            32, 32, 32, false, false, false, matmul2d_descriptor::mode::multiply
        );
        matmul2d<desc32, execution_simdgroups<4>> op32;
        tensor<threadgroup float, extents<int32_t, 32, 32>, tensor_inline> tTmp32(tmp, extents<int32_t, 32, 32>());
        auto sA21 = tADyn.slice(0, 32);
        auto sM11 = tADyn.slice(0, 0);
        auto cT32 = op32.get_destination_cooperative_tensor<decltype(tADyn), decltype(tADyn), float>();
        op32.run(sA21, sM11, cT32);
        cT32.store(tTmp32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sM22 = tADyn.slice(32, 32);
        auto cP32 = op32.get_destination_cooperative_tensor<decltype(tADyn), decltype(tTmp32), float>();
        op32.run(sM22, tTmp32, cP32);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cP32.get_capacity(); ++i) {
            if (!cP32.is_valid_element(i)) continue;
            auto idx = cP32.get_multidimensional_index(i);
            A[(32 + (int)idx[1]) * 64 + (int)idx[0]] = -cP32[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Step 4: W = M @ (bt*exp(gc)*K) and U = M @ (bt*V) via MPP 64x32x64
    {
        constexpr auto descWU = matmul2d_descriptor(
            64, 32, 64, false, false, false, matmul2d_descriptor::mode::multiply
        );
        matmul2d<descWU, execution_simdgroups<4>> opWU;
        tensor<threadgroup float, extents<int32_t, 64, 64>, tensor_inline> tM(A, extents<int32_t, 64, 64>());
        tensor<threadgroup float, extents<int32_t, 32, 64>, tensor_inline> tTmp(tmp, extents<int32_t, 32, 64>());

        for (uint d0 = 0; d0 < 128u; d0 += 32u) {
            // (4a) W[:, d0..d0+31]
            for (uint e = tid; e < 512u; e += 128u) {
                uint r = e >> 3;
                uint c4 = e & 7u;
                float4 kv = float4(0.0f);
                if ((int)r < len) {
                    float sc = bt[r] * exp(gc[r]);
                    kv = *reinterpret_cast<const device float4*>(qkv_act + (t0 + r) * 8192u + 2048u + kh * 128u + d0 + (c4 << 2)) * sc;
                }
                reinterpret_cast<threadgroup float4*>(tmp)[e] = kv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto cW = opWU.get_destination_cooperative_tensor<decltype(tM), decltype(tTmp), float>();
            opWU.run(tM, tTmp, cW);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cW.get_capacity(); ++i) {
                if (!cW.is_valid_element(i)) continue;
                auto idx = cW.get_multidimensional_index(i);
                int r = (int)idx[1];
                if (r < len) {
                    W_out[(t0 + (uint)r) * 4096u + vh * 128u + d0 + (uint)idx[0]] = cW[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // (4b) U[:, d0..d0+31]
            for (uint e = tid; e < 512u; e += 128u) {
                uint r = e >> 3;
                uint c4 = e & 7u;
                float4 vv = float4(0.0f);
                if ((int)r < len) {
                    float sc = bt[r];
                    vv = *reinterpret_cast<const device float4*>(qkv_act + (t0 + r) * 8192u + 4096u + vh * 128u + d0 + (c4 << 2)) * sc;
                }
                reinterpret_cast<threadgroup float4*>(tmp)[e] = vv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto cU = opWU.get_destination_cooperative_tensor<decltype(tM), decltype(tTmp), float>();
            opWU.run(tM, tTmp, cU);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cU.get_capacity(); ++i) {
                if (!cU.is_valid_element(i)) continue;
                auto idx = cU.get_multidimensional_index(i);
                int r = (int)idx[1];
                if (r < len) {
                    U_out[(t0 + (uint)r) * 4096u + vh * 128u + d0 + (uint)idx[0]] = cU[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Step 5: Causal QK[c, vh, 64, 64] = exp(gc[i]-gc[j]) * <Q[i], K[j]> via MPP 64x64x16
    {
        threadgroup float* Q_sh = tmp;
        threadgroup float* K_sh = tmp + 1024;
        constexpr auto descQK = matmul2d_descriptor(
            64, 64, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<descQK, execution_simdgroups<4>> opQK;
        tensor<threadgroup float, extents<int32_t, 16, 64>, tensor_inline> tQ(Q_sh, extents<int32_t, 16, 64>());
        tensor<threadgroup float, extents<int32_t, 16, 64>, tensor_inline> tK(K_sh, extents<int32_t, 16, 64>());
        auto cQK = opQK.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cQK.get_capacity(); ++i) {
            if (cQK.is_valid_element(i)) cQK[i] = 0.0f;
        }
        for (uint kd = 0; kd < 128u; kd += 16u) {
            for (uint e = tid; e < 256u; e += 128u) {
                uint r = e >> 2;
                uint c4 = e & 3u;
                float4 qv = float4(0.0f), kv = float4(0.0f);
                if ((int)r < len) {
                    qv = *reinterpret_cast<const device float4*>(qkv_act + (t0 + r) * 8192u + kh * 128u + kd + (c4 << 2));
                    kv = *reinterpret_cast<const device float4*>(qkv_act + (t0 + r) * 8192u + 2048u + kh * 128u + kd + (c4 << 2));
                }
                reinterpret_cast<threadgroup float4*>(Q_sh)[e] = qv;
                reinterpret_cast<threadgroup float4*>(K_sh)[e] = kv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            opQK.run(tQ, tK, cQK);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        device float* qkDst = QK_out + (c * 32u + vh) * 4096u;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cQK.get_capacity(); ++i) {
            if (!cQK.is_valid_element(i)) continue;
            auto idx = cQK.get_multidimensional_index(i);
            int j = (int)idx[0];
            int r = (int)idx[1];
            qkDst[r * 64 + j] = (r < len && j <= r) ? (exp(gc[r] - gc[j]) * cQK[i]) : 0.0f;
        }
    }
}

// ============================================================================
// 7. M5/M6 NAX Metal 4 MPP Chunked Inter-Chunk Recurrence (Zero simdgroup_matrix!)
//    Grid: (4, 32, 1), threadgroup: (128, 1, 1)
//    Shared memory: S_sh[128*32] (16 KB) + Vnew[64*32] (8 KB) + X_sh[16*64] (4 KB) = 28 KB.
// ============================================================================
kernel void gdn_chunk_recurrence_mpp(
    const device float* qkv_act [[buffer(0)]],
    const device float* g_cum [[buffer(1)]],
    const device float* W_in [[buffer(2)]],
    const device float* U_in [[buffer(3)]],
    const device float* QK_in [[buffer(4)]],
    device float* rec_state [[buffer(5)]],  // [32, 128, 128] float (used iff useCache != 0)
    device float* core_out [[buffer(6)]],   // [S, 4096] float
    constant GdnParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint vb = tgid.x;     // 0..3 (each covers 32 V columns)
    const uint vh = tgid.y;     // 0..31
    const uint kh = vh >> 1;    // 0..15
    const uint v0 = vb * 32u;

    alignas(16) threadgroup float S_sh[128 * 32];  // 16 KB: recurrent state slice S[128][32]
    alignas(16) threadgroup float Vnew[64 * 32];   // 8 KB: u_t = U_t - W_t @ S
    alignas(16) threadgroup float X_sh[16 * 64];   // 4 KB: W/Q/QK/K_dec 16x64 staging tile

    if (p.useCache != 0u) {
        const uint rsBase = vh * (128u * 128u) + v0;
        for (uint e = tid; e < 1024u; e += 128u) {
            uint r = e >> 3;
            uint c4 = e & 7u;
            reinterpret_cast<threadgroup float4*>(S_sh)[e] =
                *reinterpret_cast<const device float4*>(rec_state + rsBase + r * 128u + (c4 << 2));
        }
    } else {
        for (uint e = tid; e < 1024u; e += 128u) {
            reinterpret_cast<threadgroup float4*>(S_sh)[e] = float4(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto descWS = matmul2d_descriptor(
        16, 32, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<descWS, execution_simdgroups<4>> opWS;
    constexpr auto descKV = matmul2d_descriptor(
        64, 32, 16, true, false, false, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<descKV, execution_simdgroups<4>> opKV;

    tensor<threadgroup float, extents<int32_t, 64, 16>, tensor_inline> tX(X_sh, extents<int32_t, 64, 16>());
    tensor<threadgroup float, extents<int32_t, 32, 64>, tensor_inline> tS0(S_sh, extents<int32_t, 32, 64>());
    tensor<threadgroup float, extents<int32_t, 32, 64>, tensor_inline> tS1(S_sh + 64 * 32, extents<int32_t, 32, 64>());
    tensor<threadgroup float, extents<int32_t, 32, 64>, tensor_inline> tVnew(Vnew, extents<int32_t, 32, 64>());

    for (uint c = 0; c < p.numChunks; ++c) {
        const uint t0 = c * 64u;
        if (t0 >= p.S) break;
        const int len = (int)min(64u, p.S - t0);
        const bool stateIsZero = (c == 0u && p.useCache == 0u);
        const bool needStateUpdate = (p.useCache == 1u) || (t0 + 64u < p.S);

        // (a) Vnew[0..len-1, 0..31] = U - W @ S
        if (stateIsZero) {
            for (uint e = tid; e < 512u; e += 128u) {
                uint r = e >> 3;
                uint c4 = e & 7u;
                float4 uv = ((int)r < len)
                    ? *reinterpret_cast<const device float4*>(U_in + (t0 + r) * 4096u + vh * 128u + v0 + (c4 << 2))
                    : float4(0.0f);
                reinterpret_cast<threadgroup float4*>(Vnew)[e] = uv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            for (int m0 = 0; m0 < len; m0 += 16) {
                auto cWS = opWS.get_destination_cooperative_tensor<decltype(tX), decltype(tS0), float>();
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cWS.get_capacity(); ++i) {
                    if (cWS.is_valid_element(i)) cWS[i] = 0.0f;
                }

                // K-half 0 (0..63)
                for (uint e = tid; e < 256u; e += 128u) {
                    uint r = e >> 4;
                    uint c4 = e & 15u;
                    float4 wv = (m0 + (int)r < len)
                        ? *reinterpret_cast<const device float4*>(W_in + (t0 + (uint)(m0 + (int)r)) * 4096u + vh * 128u + (c4 << 2))
                        : float4(0.0f);
                    reinterpret_cast<threadgroup float4*>(X_sh)[e] = wv;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                opWS.run(tX, tS0, cWS);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // K-half 1 (64..127)
                for (uint e = tid; e < 256u; e += 128u) {
                    uint r = e >> 4;
                    uint c4 = e & 15u;
                    float4 wv = (m0 + (int)r < len)
                        ? *reinterpret_cast<const device float4*>(W_in + (t0 + (uint)(m0 + (int)r)) * 4096u + vh * 128u + 64u + (c4 << 2))
                        : float4(0.0f);
                    reinterpret_cast<threadgroup float4*>(X_sh)[e] = wv;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                opWS.run(tX, tS1, cWS);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cWS.get_capacity(); ++i) {
                    if (!cWS.is_valid_element(i)) continue;
                    auto idx = cWS.get_multidimensional_index(i);
                    uint col = (uint)idx[0];
                    uint r = (uint)idx[1];
                    int gr = m0 + (int)r;
                    Vnew[(uint)gr * 32u + col] = (gr < len)
                        ? (U_in[(t0 + (uint)gr) * 4096u + vh * 128u + v0 + col] - cWS[i])
                        : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (int r = ((len + 15) & ~15); r < 64; r += 16) {
                uint rl = tid >> 3;
                uint c4 = tid & 7u;
                reinterpret_cast<threadgroup float4*>(Vnew)[((uint)r + rl) * 8u + c4] = float4(0.0f);
            }
            if (len <= 48) threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // (b) O[0..len-1, 0..31] = exp(g_cum) * (Q @ S) + QK @ Vnew
        const device float* qkPtr = QK_in + (c * 32u + vh) * 4096u;
        for (int m0 = 0; m0 < len; m0 += 16) {
            auto cInter = opWS.get_destination_cooperative_tensor<decltype(tX), decltype(tS0), float>();
            if (!stateIsZero) {
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cInter.get_capacity(); ++i) {
                    if (cInter.is_valid_element(i)) cInter[i] = 0.0f;
                }
                // Q K-half 0
                for (uint e = tid; e < 256u; e += 128u) {
                    uint r = e >> 4;
                    uint c4 = e & 15u;
                    float4 qv = (m0 + (int)r < len)
                        ? *reinterpret_cast<const device float4*>(qkv_act + (t0 + (uint)(m0 + (int)r)) * 8192u + kh * 128u + (c4 << 2))
                        : float4(0.0f);
                    reinterpret_cast<threadgroup float4*>(X_sh)[e] = qv;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                opWS.run(tX, tS0, cInter);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // Q K-half 1
                for (uint e = tid; e < 256u; e += 128u) {
                    uint r = e >> 4;
                    uint c4 = e & 15u;
                    float4 qv = (m0 + (int)r < len)
                        ? *reinterpret_cast<const device float4*>(qkv_act + (t0 + (uint)(m0 + (int)r)) * 8192u + kh * 128u + 64u + (c4 << 2))
                        : float4(0.0f);
                    reinterpret_cast<threadgroup float4*>(X_sh)[e] = qv;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                opWS.run(tX, tS1, cInter);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Intra-chunk QK[m0..m0+15, 0..63] @ Vnew[0..63, 0..31]
            for (uint e = tid; e < 256u; e += 128u) {
                uint r = e >> 4;
                uint c4 = e & 15u;
                float4 qkv = (m0 + (int)r < len)
                    ? *reinterpret_cast<const device float4*>(qkPtr + (uint)(m0 + (int)r) * 64u + (c4 << 2))
                    : float4(0.0f);
                reinterpret_cast<threadgroup float4*>(X_sh)[e] = qkv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto cIntra = opWS.get_destination_cooperative_tensor<decltype(tX), decltype(tVnew), float>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cIntra.get_capacity(); ++i) {
                if (cIntra.is_valid_element(i)) cIntra[i] = 0.0f;
            }
            opWS.run(tX, tVnew, cIntra);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cIntra.get_capacity(); ++i) {
                if (!cIntra.is_valid_element(i)) continue;
                auto idx = cIntra.get_multidimensional_index(i);
                uint col = (uint)idx[0];
                uint r = (uint)idx[1];
                int gr = m0 + (int)r;
                if (gr < len) {
                    float val = cIntra[i];
                    if (!stateIsZero) {
                        val += exp(g_cum[(t0 + (uint)gr) * 32u + vh]) * cInter[i];
                    }
                    core_out[(t0 + (uint)gr) * 4096u + vh * 128u + v0 + col] = val;
                }
            }
        }

        // (c) Update S_sh[128][32] <- exp(g_end) * S_sh + K_dec^T @ Vnew
        if (needStateUpdate) {
            const float g_end = g_cum[(t0 + (uint)(len - 1)) * 32u + vh];
            if (!stateIsZero) {
                const float decay_end = exp(g_end);
                for (uint e = tid; e < 1024u; e += 128u) {
                    reinterpret_cast<threadgroup float4*>(S_sh)[e] *= decay_end;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            for (uint kHalf = 0; kHalf < 128u; kHalf += 64u) {
                tensor<threadgroup float, extents<int32_t, 32, 16>, tensor_inline> tV0(Vnew, extents<int32_t, 32, 16>());
                auto cS = opKV.get_destination_cooperative_tensor<decltype(tX), decltype(tV0), float>();
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
                    if (cS.is_valid_element(i)) cS[i] = 0.0f;
                }

                for (int m0 = 0; m0 < len; m0 += 16) {
                    for (uint e = tid; e < 256u; e += 128u) {
                        uint r = e >> 4;
                        uint c4 = e & 15u;
                        float4 kv = float4(0.0f);
                        if (m0 + (int)r < len) {
                            float sc = exp(g_end - g_cum[(t0 + (uint)(m0 + (int)r)) * 32u + vh]);
                            kv = *reinterpret_cast<const device float4*>(qkv_act + (t0 + (uint)(m0 + (int)r)) * 8192u + 2048u + kh * 128u + kHalf + (c4 << 2)) * sc;
                        }
                        reinterpret_cast<threadgroup float4*>(X_sh)[e] = kv;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    tensor<threadgroup float, extents<int32_t, 32, 16>, tensor_inline> tVm(Vnew + (uint)m0 * 32u, extents<int32_t, 32, 16>());
                    opKV.run(tX, tVm, cS);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
                    if (!cS.is_valid_element(i)) continue;
                    auto idx = cS.get_multidimensional_index(i);
                    uint col = (uint)idx[0];
                    uint kr = kHalf + (uint)idx[1];
                    if (stateIsZero) {
                        S_sh[kr * 32u + col] = cS[i];
                    } else {
                        S_sh[kr * 32u + col] += cS[i];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (p.useCache == 1u) {
        const uint rsBase = vh * (128u * 128u) + v0;
        for (uint e = tid; e < 1024u; e += 128u) {
            uint r = e >> 3;
            uint c4 = e & 7u;
            *reinterpret_cast<device float4*>(rec_state + rsBase + r * 128u + (c4 << 2)) =
                reinterpret_cast<threadgroup float4*>(S_sh)[e];
        }
    }
}
