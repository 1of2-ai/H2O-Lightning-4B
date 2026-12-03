#include <metal_stdlib>

using namespace metal;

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
// 2. Chunked WY Parallel Preparation (chunk size C = 64)
//    Exact algebra matching HF `torch_recurrent_gated_delta_rule`:
//      A[i, j] = beta[i] * exp(G[i] - G[j]) * <k_i, k_j>   for 0 <= j < i < len
//      M = (I + A)^{-1}  (unit lower-triangular, inverted in-place in shared mem)
//      W[i, d] = sum_{j<=i} M[i, j] * (beta[j] * exp(G[j]) * K[j, d])
//      U[i, d] = sum_{j<=i} M[i, j] * (beta[j] * V[j, d])
//    Grid: (numChunks, 32, 1), threadgroup: (128, 1, 1)
// ============================================================================
kernel void gdn_chunk_wy_prepare(
    const device float* qkv_act [[buffer(0)]],
    const device float* g_in [[buffer(1)]],
    const device float* beta_in [[buffer(2)]],
    device float* g_cum_out [[buffer(3)]],
    device float* W_out [[buffer(4)]],
    device float* U_out [[buffer(5)]],
    constant GdnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint c = tgid.x;
    const uint vh = tgid.y;
    const uint kh = vh >> 1; // 16 key heads repeated 2x to 32 value heads
    const uint t0 = c * 64u;
    if (t0 >= p.S) return;
    const int len = (int)min(64u, p.S - t0);

    threadgroup float A[64][65]; // 16.6 KB (padded to avoid bank conflicts)
    threadgroup float gc[64];
    threadgroup float bt[64];

    // Step 1: Load beta & compute chunk-local cumulative sum of g
    if (tid == 0u) {
        float acc = 0.0f;
        for (int i = 0; i < len; ++i) {
            uint t = t0 + (uint)i;
            acc += g_in[t * 32u + vh];
            gc[i] = acc;
            g_cum_out[t * 32u + vh] = acc;
            bt[i] = beta_in[t * 32u + vh];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: Compute strictly lower-triangular A[i][j] (j < i)
    const int totalPairs = (len * (len - 1)) / 2;
    for (int idx = (int)tid; idx < totalPairs; idx += 128) {
        // Map linear index 0..totalPairs-1 to (i, j) with 0 <= j < i < len
        // i = floor((1 + sqrt(1 + 8*idx)) / 2)
        int i = (int)floor(0.5f * (1.0f + sqrt(1.0f + 8.0f * float(idx))));
        while ((i * (i - 1)) / 2 > idx) --i;
        while (((i + 1) * i) / 2 <= idx) ++i;
        int j = idx - (i * (i - 1)) / 2;

        const device float4* ki = reinterpret_cast<const device float4*>(qkv_act + (t0 + (uint)i) * 8192u + 2048u + kh * 128u);
        const device float4* kj = reinterpret_cast<const device float4*>(qkv_act + (t0 + (uint)j) * 8192u + 2048u + kh * 128u);
        float d = 0.0f;
        #pragma clang loop unroll(full)
        for (int f = 0; f < 32; ++f) {
            d += dot(ki[f], kj[f]);
        }
        A[i][j] = bt[i] * exp(gc[i] - gc[j]) * d;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3: Exact in-place forward substitution M = (I + A)^{-1}
    for (int i = 1; i < len; ++i) {
        float val = 0.0f;
        if ((int)tid < i) {
            int j = (int)tid;
            val = -A[i][j];
            for (int r = j + 1; r < i; ++r) {
                val -= A[i][r] * A[r][j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((int)tid < i) {
            A[i][tid] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Step 4: Emit W[t, vh, d] and U[t, vh, d] (1 thread per feature dim d = tid in 0..127!)
    // Cache scaled K and scaled V for this thread's column `d` in private registers (64 floats each -> keep in loop or register array)
    float ks[64];
    float vs[64];
    for (int j = 0; j < len; ++j) {
        uint t = t0 + (uint)j;
        float k_val = qkv_act[t * 8192u + 2048u + kh * 128u + tid];
        float v_val = qkv_act[t * 8192u + 4096u + vh * 128u + tid];
        ks[j] = bt[j] * exp(gc[j]) * k_val;
        vs[j] = bt[j] * v_val;
    }

    for (int i = 0; i < len; ++i) {
        float w_acc = ks[i]; // M[i][i] == 1.0
        float u_acc = vs[i];
        for (int j = 0; j < i; ++j) {
            float mij = A[i][j];
            w_acc += mij * ks[j];
            u_acc += mij * vs[j];
        }
        uint out_off = (t0 + (uint)i) * 4096u + vh * 128u + tid;
        W_out[out_off] = w_acc;
        U_out[out_off] = u_acc;
    }
}

// ============================================================================
// 3. Chunked WY Inter-Chunk Recurrence + Intra-Chunk Output (Register-Resident S!)
//    Grid: (4, 32, 1) -> 128 threadgroups across 40 M4 Max GPU cores (100% occupancy!)
//    Each threadgroup owns (vh in 0..31, v_block vb in 0..3 -> 32 V columns)
//    Thread `tid = k` (0..127) holds `float s_reg[32]` = S[k, vb*32 .. vb*32+31] in REGISTERS!
// ============================================================================
kernel void gdn_chunk_recurrence(
    const device float* qkv_act [[buffer(0)]],
    const device float* g_cum [[buffer(1)]],
    const device float* W_in [[buffer(2)]],
    const device float* U_in [[buffer(3)]],
    device float* rec_state [[buffer(4)]],  // [32, 128, 128] float (used iff useCache != 0)
    device float* core_out [[buffer(5)]],   // [S, 4096] float
    constant GdnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint vb = tgid.x;     // 0..3 (each covers 32 V columns)
    const uint vh = tgid.y;     // 0..31
    const uint kh = vh >> 1;    // 0..15
    const uint v0 = vb * 32u;
    const uint k = tid;         // 0..127

    // Load initial recurrent state slice into registers
    float s_reg[32];
    if (p.useCache != 0) {
        const uint rs_base = vh * (128u * 128u) + k * 128u + v0;
        #pragma clang loop unroll(full)
        for (uint vc = 0; vc < 32u; ++vc) s_reg[vc] = rec_state[rs_base + vc];
    } else {
        #pragma clang loop unroll(full)
        for (uint vc = 0; vc < 32u; ++vc) s_reg[vc] = 0.0f;
    }

    threadgroup float Vnew[64][33];   // 8.4 KB: u_t = U_t - W_t @ S
    threadgroup float QK[64][65];     // 16.6 KB: causal Q_c K_c^T * exp(G_i - G_j)
    threadgroup float red[4][32];     // 512 B: 4-SIMD-group reduction buffer
    threadgroup float gc_sh[64];      // 256 B
    // Total shared memory = 25.8 KB (< 32 KB Apple Silicon limit!)

    for (uint c = 0; c < p.numChunks; ++c) {
        const uint t0 = c * 64u;
        const int len = (int)min(64u, p.S - t0);

        if ((int)tid < len) {
            gc_sh[tid] = g_cum[(t0 + tid) * 32u + vh];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // (a) Compute Vnew[t, vc] = U[t, vc] - sum_{k=0..127} W[t, k] * s_reg[vc]
        //     AND O_inter[t, vc] = exp(gc[t]) * sum_{k=0..127} Q[t, k] * s_reg[vc]
        for (int i = 0; i < len; ++i) {
            uint t = t0 + (uint)i;
            float w_k = W_in[t * 4096u + vh * 128u + k];
            #pragma clang loop unroll(full)
            for (uint vc = 0; vc < 32u; ++vc) {
                float part = simd_sum(w_k * s_reg[vc]);
                if (lane == 0u) red[simd_id][vc] = part;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 32u) {
                float ws = red[0][tid] + red[1][tid] + red[2][tid] + red[3][tid];
                Vnew[i][tid] = U_in[t * 4096u + vh * 128u + v0 + tid] - ws;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // (b) Compute lower-triangular QK[i][j] = exp(gc[i] - gc[j]) * dot(Q[i], K[j]) for j <= i
        const int totalTri = (len * (len + 1)) / 2;
        for (int idx = (int)tid; idx < totalTri; idx += 128) {
            int i = (int)floor(0.5f * (-1.0f + sqrt(1.0f + 8.0f * float(idx))));
            while (((i + 1) * i) / 2 > idx) --i;
            while (((i + 2) * (i + 1)) / 2 <= idx) ++i;
            int j = idx - ((i + 1) * i) / 2;

            const device float4* qi = reinterpret_cast<const device float4*>(qkv_act + (t0 + (uint)i) * 8192u + kh * 128u);
            const device float4* kj = reinterpret_cast<const device float4*>(qkv_act + (t0 + (uint)j) * 8192u + 2048u + kh * 128u);
            float d = 0.0f;
            #pragma clang loop unroll(full)
            for (int f = 0; f < 32; ++f) d += dot(qi[f], kj[f]);
            QK[i][j] = exp(gc_sh[i] - gc_sh[j]) * d;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // (c) Compute O_c[i, vc] = exp(gc[i]) * (Q[i] @ S)[vc] + sum_{j<=i} QK[i][j] * Vnew[j][vc]
        for (int i = 0; i < len; ++i) {
            uint t = t0 + (uint)i;
            float q_k = qkv_act[t * 8192u + kh * 128u + k];
            #pragma clang loop unroll(full)
            for (uint vc = 0; vc < 32u; ++vc) {
                float part = simd_sum(q_k * s_reg[vc]);
                if (lane == 0u) red[simd_id][vc] = part;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 32u) {
                float inter = exp(gc_sh[i]) * (red[0][tid] + red[1][tid] + red[2][tid] + red[3][tid]);
                float intra = 0.0f;
                for (int j = 0; j <= i; ++j) {
                    intra += QK[i][j] * Vnew[j][tid];
                }
                core_out[t * 4096u + vh * 128u + v0 + tid] = inter + intra;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // (d) Update register-resident state S <- exp(g_end)*S + sum_i (K[i,k]*exp(g_end - gc[i])) * Vnew[i]
        const float g_end = gc_sh[len - 1];
        const float decay_end = exp(g_end);
        #pragma clang loop unroll(full)
        for (uint vc = 0; vc < 32u; ++vc) s_reg[vc] *= decay_end;

        for (int i = 0; i < len; ++i) {
            uint t = t0 + (uint)i;
            float k_dec = qkv_act[t * 8192u + 2048u + kh * 128u + k] * exp(g_end - gc_sh[i]);
            #pragma clang loop unroll(full)
            for (uint vc = 0; vc < 32u; ++vc) {
                s_reg[vc] += k_dec * Vnew[i][vc];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.useCache != 0) {
        const uint rs_base = vh * (128u * 128u) + k * 128u + v0;
        #pragma clang loop unroll(full)
        for (uint vc = 0; vc < 32u; ++vc) rec_state[rs_base + vc] = s_reg[vc];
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
