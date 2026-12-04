#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct AttnParams {
    uint S;               // query length
    uint kvLen;           // total KV length (== S for decide, == cacheOffset + S for Box/Prefix)
    uint kvStride;        // stride per KV head in tokens (== S for scratch, == boxCtx for cache)
    uint cacheOffset;     // 0 for decide, cursor for Box/Prefix
    uint isBidirectional; // 1 = two-way (no mask), 0 = causal (k <= cacheOffset + q)
    uint lastTokenOnly;   // 1 = Layer 31 decide (read query row S - 1 in flash_attn_decode_gqa)
    float rmsEps;         // 1e-6
    uint splitK;          // Split-K partitions for flash_attn_decode_splitk (1, 2, 4, or 8)
};

// ============================================================================
// 1. Fused Q/K RMSNorm (+1 pre-baked) + Partial Interleaved M-RoPE (rotary_dim=64)
//    + Gate unpack + Head-Major KV Scatter
//    Input:  qgkv [S, 10240] half:
//              0..8191:     16 heads x [q(256), gate(256)] interleaved per head!
//              8192..9215:  4 kv_heads x k(256)
//              9216..10239: 4 kv_heads x v(256)
//    Outputs (HEAD-MAJOR for zero-stride Metal 4 MPP FlashAttention-2 & coalesced S=1 decode!):
//              Q_out    [16, S, 256] half
//              Gate_out [16, S, 256] half
//              K_cache  [4, kvStride, 256] half
//              V_cache  [4, kvStride, 256] half
//    Grid: (20, S, 1), threadgroup: (128, 1, 1) -> each thread handles 2 dims (d, d+128)
// ============================================================================
kernel void attn_qknorm_mrope_scatter(
    const device half* qgkv [[buffer(0)]],
    const device float* q_norm [[buffer(1)]],
    const device float* k_norm [[buffer(2)]],
    const device half* rope_cos [[buffer(3)]], // [S, 64] half
    const device half* rope_sin [[buffer(4)]], // [S, 64] half
    device half* Q_out [[buffer(5)]],          // [16, S, 256] half
    device half* Gate_out [[buffer(6)]],       // [16, S, 256] half
    device half* K_cache [[buffer(7)]],        // [4, kvStride, 256] half
    device half* V_cache [[buffer(8)]],        // [4, kvStride, 256] half
    constant AttnParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint t = tgid.y;
    if (t >= p.S) return;

    const uint d0 = tid;          // 0..127
    const uint d1 = tid + 128u;   // 128..255
    threadgroup float smem[4];
    threadgroup float xsh[64];    // for partial M-RoPE rotate_half on dims 0..63

    if (tgid.x < 16u) {
        const uint h = tgid.x;
        const uint base = t * 10240u + h * 512u;
        const uint dstBase = (h * p.S + t) * 256u;

        // Copy gate directly (head-major)
        Gate_out[dstBase + d0] = qgkv[base + 256u + d0];
        Gate_out[dstBase + d1] = qgkv[base + 256u + d1];

        // RMSNorm on Q (256 dims)
        float v0 = float(qgkv[base + d0]);
        float v1 = float(qgkv[base + d1]);
        float s32 = simd_sum(v0 * v0 + v1 * v1);
        if ((tid & 31u) == 0u) smem[tid >> 5] = s32;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt((smem[0] + smem[1] + smem[2] + smem[3]) * (1.0f / 256.0f) + p.rmsEps);

        float n0 = v0 * inv * q_norm[d0];
        float n1 = v1 * inv * q_norm[d1];
        if (d0 < 64u) xsh[d0] = n0;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (d0 < 64u) {
            float c = float(rope_cos[t * 64u + d0]);
            float s = float(rope_sin[t * 64u + d0]);
            float partner = (d0 < 32u) ? -xsh[d0 + 32u] : xsh[d0 - 32u];
            n0 = n0 * c + partner * s;
        }
        Q_out[dstBase + d0] = half(n0);
        Q_out[dstBase + d1] = half(n1);
    } else {
        const uint kvh = tgid.x - 16u;
        const uint dstPos = p.cacheOffset + t;
        if (kvh >= 4u || dstPos >= p.kvStride) return;
        const uint kBase = t * 10240u + 8192u + kvh * 256u;
        const uint vBase = t * 10240u + 9216u + kvh * 256u;
        const uint kvBase = (kvh * p.kvStride + dstPos) * 256u;

        // Scatter V directly (head-major)
        V_cache[kvBase + d0] = qgkv[vBase + d0];
        V_cache[kvBase + d1] = qgkv[vBase + d1];

        // RMSNorm + M-RoPE on K
        float v0 = float(qgkv[kBase + d0]);
        float v1 = float(qgkv[kBase + d1]);
        float s32 = simd_sum(v0 * v0 + v1 * v1);
        if ((tid & 31u) == 0u) smem[tid >> 5] = s32;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt((smem[0] + smem[1] + smem[2] + smem[3]) * (1.0f / 256.0f) + p.rmsEps);

        float n0 = v0 * inv * k_norm[d0];
        float n1 = v1 * inv * k_norm[d1];
        if (d0 < 64u) xsh[d0] = n0;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (d0 < 64u) {
            float c = float(rope_cos[t * 64u + d0]);
            float s = float(rope_sin[t * 64u + d0]);
            float partner = (d0 < 32u) ? -xsh[d0 + 32u] : xsh[d0 - 32u];
            n0 = n0 * c + partner * s;
        }
        K_cache[kvBase + d0] = half(n0);
        K_cache[kvBase + d1] = half(n1);
    }
}

// ============================================================================
// 2. Metal 4 MPP FlashAttention-2 for Backbone Full-Attention (head_dim=256, GQA 4:1)
//    - Br=32, Bc=64 hardware MPP matmul2d (zero manual Q/K/V staging, 8 KB smem!)
//    - In-register cooperative_tensor rescale + exp2 online FP32 softmax
//    - Fuses `* sigmoid(gate)` in epilogue and writes token-major Out [S, 16, 256]!
//    Grid: (ceil(S / 32), 16, 1), threadgroup: (128, 1, 1) (4 SIMD-groups)
// ============================================================================
kernel void flash_attn2_backbone(
    device half* Q [[buffer(0)]],      // [16, S, 256] head-major
    device half* Gate [[buffer(1)]],   // [16, S, 256] head-major
    device half* K [[buffer(2)]],      // [4, kvStride, 256] head-major
    device half* V [[buffer(3)]],      // [4, kvStride, 256] head-major
    device half* Out [[buffer(4)]],    // [S, 16, 256] token-major
    constant AttnParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint qh = tgid.y;
    const uint kvh = qh >> 2;
    const uint q0 = tgid.x * 32u;
    const int S = (int)p.S;
    const int kvLen = (int)p.kvLen;
    if (qh >= 16u || (int)q0 >= S) return;

    const bool isBi = (p.isBidirectional != 0);
    const int tg_max_kv = isBi
        ? kvLen
        : min(kvLen, (int)p.cacheOffset + min(S - 1, (int)q0 + 31) + 1);

    device half* Qh = Q + qh * p.S * 256u;
    device half* Gh = Gate + qh * p.S * 256u;
    device half* Kh = K + kvh * p.kvStride * 256u;
    device half* Vh = V + kvh * p.kvStride * 256u;

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ(Qh, dextents<int32_t, 2>(256, S));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tK(Kh, dextents<int32_t, 2>(256, kvLen));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tV(Vh, dextents<int32_t, 2>(256, kvLen));

    constexpr auto descQK = matmul2d_descriptor(32, 64, 256, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 64, 64, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    alignas(16) threadgroup float S_sh[32 * 64]; // 8 KB (aliased with P_sh half[32*64] = 4 KB!)
    threadgroup half* P_sh = reinterpret_cast<threadgroup half*>(S_sh);
    tensor<threadgroup float, extents<int32_t, 64, 32>, tensor_inline> tS(S_sh, extents<int32_t, 64, 32>());
    tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline> tP(P_sh, extents<int32_t, 64, 32>());

    threadgroup float m_row[32];
    threadgroup float l_row[32];
    threadgroup float alpha_row[32];
    if (tid < 32u) { m_row[tid] = -1e30f; l_row[tid] = 0.0f; alpha_row[tid] = 1.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto o0 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto o1 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto o2 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto o3 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        if (o0.is_valid_element(i)) { o0[i] = 0.0f; o1[i] = 0.0f; o2[i] = 0.0f; o3[i] = 0.0f; }
    }

    auto sQ = tQ.slice(0, (int)q0);
    // 1/sqrt(256) * log2(e) = 0.0625 * 1.4426950408889634
    constexpr float kScaleLog2 = 0.09016844005556021f;

    for (int kb = 0; kb < tg_max_kv; kb += 64) {
        const uint tileLen = (uint)min(64, tg_max_kv - kb);
        auto sK = tK.slice(0, kb);
        auto sT = opQK.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        opQK.run(sQ, sK, sT);
        sT.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        half p0r[8], p1r[8];
        #pragma clang loop unroll(full)
        for (uint rr = 0; rr < 8u; ++rr) {
            uint r = simd_id * 8u + rr;
            uint q_abs = p.cacheOffset + q0 + r;
            uint kv_lim = isBi ? p.kvLen : min(p.kvLen, q_abs + 1u);
            uint c0 = lane, c1 = lane + 32u;
            bool ok0 = (c0 < tileLen) && ((uint)kb + c0 < kv_lim);
            bool ok1 = (c1 < tileLen) && ((uint)kb + c1 < kv_lim);
            float v0 = ok0 ? (S_sh[r * 64u + c0] * kScaleLog2) : -1e30f;
            float v1 = ok1 ? (S_sh[r * 64u + c1] * kScaleLog2) : -1e30f;
            float mt = simd_max(max(v0, v1));
            float mo = m_row[r];
            float mn = max(mo, mt);
            float a = (mo > -1e29f && mn > -1e29f) ? exp2(mo - mn) : 0.0f;
            float e0 = (ok0 && mn > -1e29f) ? exp2(v0 - mn) : 0.0f;
            float e1 = (ok1 && mn > -1e29f) ? exp2(v1 - mn) : 0.0f;
            float lt = simd_sum(e0 + e1);
            p0r[rr] = half(e0);
            p1r[rr] = half(e1);
            if (lane == 0u) {
                m_row[r] = mn;
                l_row[r] = l_row[r] * a + lt;
                alpha_row[r] = a;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint rr = 0; rr < 8u; ++rr) {
            uint r = simd_id * 8u + rr;
            P_sh[r * 64u + lane]       = p0r[rr];
            P_sh[r * 64u + lane + 32u] = p1r[rr];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (kb > 0) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
                if (o0.is_valid_element(i)) {
                    auto idx = o0.get_multidimensional_index(i);
                    float a = alpha_row[(uint)idx[1]];
                    o0[i] *= a; o1[i] *= a; o2[i] *= a; o3[i] *= a;
                }
            }
        }

        auto sV0 = tV.slice(0,   kb); opPV.run(tP, sV0, o0);
        auto sV1 = tV.slice(64,  kb); opPV.run(tP, sV1, o1);
        auto sV2 = tV.slice(128, kb); opPV.run(tP, sV2, o2);
        auto sV3 = tV.slice(192, kb); opPV.run(tP, sV3, o3);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        if (!o0.is_valid_element(i)) continue;
        auto idx = o0.get_multidimensional_index(i);
        uint c = (uint)idx[0];
        uint r = (uint)idx[1];
        uint gr = q0 + r;
        if ((int)gr < S) {
            float l = l_row[r];
            float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
            uint gBase = gr * 256u;
            uint oBase = (gr * 16u + qh) * 256u;
            Out[oBase +   0u + c] = half(o0[i] * invL / (1.0f + exp(-float(Gh[gBase +   0u + c]))));
            Out[oBase +  64u + c] = half(o1[i] * invL / (1.0f + exp(-float(Gh[gBase +  64u + c]))));
            Out[oBase + 128u + c] = half(o2[i] * invL / (1.0f + exp(-float(Gh[gBase + 128u + c]))));
            Out[oBase + 192u + c] = half(o3[i] * invL / (1.0f + exp(-float(Gh[gBase + 192u + c]))));
        }
    }
}

// ============================================================================
// 2b. Low-Register Backbone FlashAttention-2 for M1 (Apple7) & M2 (Apple8)
//     Splits head_dim=256 into two D=128 slices (tgid.z in {0, 1}), holding only
//     TWO 32x64 FP32 accumulators (o0, o1 = 32 regs/lane instead of 64) to avoid
//     static-register-file spilling on GPUs without Dynamic Caching!
//     Grid: (ceil(S / 32), 16, 2), threadgroup: (128, 1, 1)
// ============================================================================
kernel void flash_attn2_backbone_lowreg(
    device half* Q [[buffer(0)]],      // [16, S, 256] head-major
    device half* Gate [[buffer(1)]],   // [16, S, 256] head-major
    device half* K [[buffer(2)]],      // [4, kvStride, 256] head-major
    device half* V [[buffer(3)]],      // [4, kvStride, 256] head-major
    device half* Out [[buffer(4)]],    // [S, 16, 256] token-major
    constant AttnParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint qh = tgid.y;
    const uint kvh = qh >> 2;
    const uint q0 = tgid.x * 32u;
    const uint dOff = tgid.z * 128u;
    const int S = (int)p.S;
    const int kvLen = (int)p.kvLen;
    if (qh >= 16u || (int)q0 >= S || tgid.z >= 2u) return;

    const bool isBi = (p.isBidirectional != 0);
    const int tg_max_kv = isBi
        ? kvLen
        : min(kvLen, (int)p.cacheOffset + min(S - 1, (int)q0 + 31) + 1);

    device half* Qh = Q + qh * p.S * 256u;
    device half* Gh = Gate + qh * p.S * 256u;
    device half* Kh = K + kvh * p.kvStride * 256u;
    device half* Vh = V + kvh * p.kvStride * 256u;

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ(Qh, dextents<int32_t, 2>(256, S));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tK(Kh, dextents<int32_t, 2>(256, kvLen));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tV(Vh, dextents<int32_t, 2>(256, kvLen));

    constexpr auto descQK = matmul2d_descriptor(32, 64, 256, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 64, 64, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    alignas(16) threadgroup float S_sh[32 * 64]; // 8 KB (aliased with P_sh half[32*64] = 4 KB)
    threadgroup half* P_sh = reinterpret_cast<threadgroup half*>(S_sh);
    tensor<threadgroup float, extents<int32_t, 64, 32>, tensor_inline> tS(S_sh, extents<int32_t, 64, 32>());
    tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline> tP(P_sh, extents<int32_t, 64, 32>());

    threadgroup float m_row[32];
    threadgroup float l_row[32];
    threadgroup float alpha_row[32];
    if (tid < 32u) { m_row[tid] = -1e30f; l_row[tid] = 0.0f; alpha_row[tid] = 1.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto o0 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto o1 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        if (o0.is_valid_element(i)) { o0[i] = 0.0f; o1[i] = 0.0f; }
    }

    auto sQ = tQ.slice(0, (int)q0);
    constexpr float kScaleLog2 = 0.09016844005556021f;

    for (int kb = 0; kb < tg_max_kv; kb += 64) {
        const uint tileLen = (uint)min(64, tg_max_kv - kb);
        auto sK = tK.slice(0, kb);
        auto sT = opQK.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        opQK.run(sQ, sK, sT);
        sT.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        half p0r[8], p1r[8];
        #pragma clang loop unroll(full)
        for (uint rr = 0; rr < 8u; ++rr) {
            uint r = simd_id * 8u + rr;
            uint q_abs = p.cacheOffset + q0 + r;
            uint kv_lim = isBi ? p.kvLen : min(p.kvLen, q_abs + 1u);
            uint c0 = lane, c1 = lane + 32u;
            bool ok0 = (c0 < tileLen) && ((uint)kb + c0 < kv_lim);
            bool ok1 = (c1 < tileLen) && ((uint)kb + c1 < kv_lim);
            float v0 = ok0 ? (S_sh[r * 64u + c0] * kScaleLog2) : -1e30f;
            float v1 = ok1 ? (S_sh[r * 64u + c1] * kScaleLog2) : -1e30f;
            float mt = simd_max(max(v0, v1));
            float mo = m_row[r];
            float mn = max(mo, mt);
            float a = (mo > -1e29f && mn > -1e29f) ? exp2(mo - mn) : 0.0f;
            float e0 = (ok0 && mn > -1e29f) ? exp2(v0 - mn) : 0.0f;
            float e1 = (ok1 && mn > -1e29f) ? exp2(v1 - mn) : 0.0f;
            float lt = simd_sum(e0 + e1);
            p0r[rr] = half(e0);
            p1r[rr] = half(e1);
            if (lane == 0u) {
                m_row[r] = mn;
                l_row[r] = l_row[r] * a + lt;
                alpha_row[r] = a;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint rr = 0; rr < 8u; ++rr) {
            uint r = simd_id * 8u + rr;
            P_sh[r * 64u + lane]       = p0r[rr];
            P_sh[r * 64u + lane + 32u] = p1r[rr];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (kb > 0) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
                if (o0.is_valid_element(i)) {
                    auto idx = o0.get_multidimensional_index(i);
                    float a = alpha_row[(uint)idx[1]];
                    o0[i] *= a; o1[i] *= a;
                }
            }
        }

        auto sV0 = tV.slice((int)dOff,        kb); opPV.run(tP, sV0, o0);
        auto sV1 = tV.slice((int)(dOff + 64), kb); opPV.run(tP, sV1, o1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        if (!o0.is_valid_element(i)) continue;
        auto idx = o0.get_multidimensional_index(i);
        uint c = (uint)idx[0];
        uint r = (uint)idx[1];
        uint gr = q0 + r;
        if ((int)gr < S) {
            float l = l_row[r];
            float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
            uint gBase = gr * 256u + dOff;
            uint oBase = (gr * 16u + qh) * 256u + dOff;
            Out[oBase +  0u + c] = half(o0[i] * invL / (1.0f + exp(-float(Gh[gBase +  0u + c]))));
            Out[oBase + 64u + c] = half(o1[i] * invL / (1.0f + exp(-float(Gh[gBase + 64u + c]))));
        }
    }
}

// ============================================================================
// 3. Dedicated S=1 / Layer-31 Split-K FlashAttention Decode (Head-Major Coalesced!)
//    Grid: (16, 1, 1) (1 threadgroup per Q head), threadgroup: (128, 1, 1)
// ============================================================================
kernel void flash_attn_decode_gqa(
    const device half* Q [[buffer(0)]],      // [16, S, 256] head-major
    const device half* Gate [[buffer(1)]],   // [16, S, 256] head-major
    const device half* K [[buffer(2)]],      // [4, kvStride, 256] head-major
    const device half* V [[buffer(3)]],      // [4, kvStride, 256] head-major
    device half* Out [[buffer(4)]],          // [1, 16, 256] token-major
    constant AttnParams& p [[buffer(5)]],
    uint qh [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (qh >= 16u || p.S == 0u) return;
    const uint kvh = qh >> 2;
    const uint qRow = (p.lastTokenOnly != 0) ? (p.S - 1u) : 0u;
    const uint qOff = (qh * p.S + qRow) * 256u;
    const device half4* qPtr = reinterpret_cast<const device half4*>(Q + qOff + lane * 8u);
    float4 q0 = float4(qPtr[0]) * 0.0625f;
    float4 q1 = float4(qPtr[1]) * 0.0625f;

    const device half* Kh = K + kvh * p.kvStride * 256u;
    const device half* Vh = V + kvh * p.kvStride * 256u;

    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m_i = -1e30f;
    float l_i = 0.0f;

    for (uint pos = simd_id; pos < p.kvLen; pos += 4u) {
        const device half4* kPtr = reinterpret_cast<const device half4*>(Kh + pos * 256u + lane * 8u);
        float s = simd_sum(dot(q0, float4(kPtr[0])) + dot(q1, float4(kPtr[1])));
        float m_new = max(m_i, s);
        float alpha = (m_i > -1e29f) ? exp(m_i - m_new) : 0.0f;
        float w = exp(s - m_new);
        const device half4* vPtr = reinterpret_cast<const device half4*>(Vh + pos * 256u + lane * 8u);
        o0 = o0 * alpha + w * float4(vPtr[0]);
        o1 = o1 * alpha + w * float4(vPtr[1]);
        l_i = l_i * alpha + w;
        m_i = m_new;
    }

    // Merge 4 SIMD-groups via online log-sum-exp in threadgroup memory
    threadgroup float m_sh[4];
    threadgroup float l_sh[4];
    alignas(16) threadgroup float o_sh[4][256];
    if (lane == 0u) { m_sh[simd_id] = m_i; l_sh[simd_id] = l_i; }
    *reinterpret_cast<threadgroup float4*>(o_sh[simd_id] + lane * 8u) = o0;
    *reinterpret_cast<threadgroup float4*>(o_sh[simd_id] + lane * 8u + 4u) = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float m_all = max(max(m_sh[0], m_sh[1]), max(m_sh[2], m_sh[3]));
        float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
        float l_all = 0.0f;
        #pragma clang loop unroll(full)
        for (int s = 0; s < 4; ++s) {
            if (m_sh[s] > -1e29f) {
                float scale = exp(m_sh[s] - m_all);
                l_all += l_sh[s] * scale;
                acc0 += *reinterpret_cast<threadgroup float4*>(o_sh[s] + lane * 8u) * scale;
                acc1 += *reinterpret_cast<threadgroup float4*>(o_sh[s] + lane * 8u + 4u) * scale;
            }
        }
        float invL = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        const device half4* gPtr = reinterpret_cast<const device half4*>(Gate + qOff + lane * 8u);
        float4 g0 = 1.0f / (1.0f + exp(-float4(gPtr[0])));
        float4 g1 = 1.0f / (1.0f + exp(-float4(gPtr[1])));
        device half4* oPtr = reinterpret_cast<device half4*>(Out + qh * 256u + lane * 8u);
        oPtr[0] = half4(acc0 * invL * g0);
        oPtr[1] = half4(acc1 * invL * g1);
    }
}

// ============================================================================
// 3b. Split-K Decode Attention for High-Core GPUs (Pro/Max/Ultra: 32..128 TGs!)
//     Pass 1 (`part`): Grid (16, splitK, 1), TG (128, 1, 1) -> PartialOut [16, splitK, 260] float
//     Pass 2 (`reduce`): Grid (16, 1, 1), TG (32, 1, 1) -> Out [1, 16, 256] half
// ============================================================================
kernel void flash_attn_decode_splitk_part(
    const device half* Q [[buffer(0)]],        // [16, S, 256] head-major
    const device half* K [[buffer(1)]],        // [4, kvStride, 256] head-major
    const device half* V [[buffer(2)]],        // [4, kvStride, 256] head-major
    device float* PartialOut [[buffer(3)]],    // [16, splitK, 260] float: [m, l, 0, 0, O[0..255]] (16 B aligned)
    constant AttnParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint qh = tgid.x;
    const uint sp = tgid.y;
    if (qh >= 16u || p.splitK == 0u || sp >= p.splitK || p.S == 0u) return;

    const uint chunk = (p.kvLen + p.splitK - 1u) / p.splitK;
    const uint kvStart = sp * chunk;
    const uint kvEnd = min(p.kvLen, kvStart + chunk);

    device float* dst = PartialOut + (qh * p.splitK + sp) * 260u;
    if (kvStart >= kvEnd) {
        if (simd_id == 0u) {
            if (lane == 0u) { dst[0] = -1e30f; dst[1] = 0.0f; dst[2] = 0.0f; dst[3] = 0.0f; }
            *reinterpret_cast<device float4*>(dst + 4u + lane * 8u) = float4(0.0f);
            *reinterpret_cast<device float4*>(dst + 4u + lane * 8u + 4u) = float4(0.0f);
        }
        return;
    }

    const uint kvh = qh >> 2;
    const uint qRow = (p.lastTokenOnly != 0) ? (p.S - 1u) : 0u;
    const uint qOff = (qh * p.S + qRow) * 256u;
    const device half4* qPtr = reinterpret_cast<const device half4*>(Q + qOff + lane * 8u);
    float4 q0 = float4(qPtr[0]) * 0.0625f;
    float4 q1 = float4(qPtr[1]) * 0.0625f;

    const device half* Kh = K + kvh * p.kvStride * 256u;
    const device half* Vh = V + kvh * p.kvStride * 256u;

    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m_i = -1e30f;
    float l_i = 0.0f;

    for (uint pos = kvStart + simd_id; pos < kvEnd; pos += 4u) {
        const device half4* kPtr = reinterpret_cast<const device half4*>(Kh + pos * 256u + lane * 8u);
        float s = simd_sum(dot(q0, float4(kPtr[0])) + dot(q1, float4(kPtr[1])));
        float m_new = max(m_i, s);
        float alpha = (m_i > -1e29f) ? exp(m_i - m_new) : 0.0f;
        float w = exp(s - m_new);
        const device half4* vPtr = reinterpret_cast<const device half4*>(Vh + pos * 256u + lane * 8u);
        o0 = o0 * alpha + w * float4(vPtr[0]);
        o1 = o1 * alpha + w * float4(vPtr[1]);
        l_i = l_i * alpha + w;
        m_i = m_new;
    }

    threadgroup float m_sh[4];
    threadgroup float l_sh[4];
    alignas(16) threadgroup float o_sh[4][256];
    if (lane == 0u) { m_sh[simd_id] = m_i; l_sh[simd_id] = l_i; }
    *reinterpret_cast<threadgroup float4*>(o_sh[simd_id] + lane * 8u) = o0;
    *reinterpret_cast<threadgroup float4*>(o_sh[simd_id] + lane * 8u + 4u) = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float m_all = max(max(m_sh[0], m_sh[1]), max(m_sh[2], m_sh[3]));
        float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
        float l_all = 0.0f;
        #pragma clang loop unroll(full)
        for (int s = 0; s < 4; ++s) {
            if (m_sh[s] > -1e29f) {
                float sc = exp(m_sh[s] - m_all);
                l_all += l_sh[s] * sc;
                acc0 += *reinterpret_cast<threadgroup float4*>(o_sh[s] + lane * 8u) * sc;
                acc1 += *reinterpret_cast<threadgroup float4*>(o_sh[s] + lane * 8u + 4u) * sc;
            }
        }
        if (lane == 0u) { dst[0] = m_all; dst[1] = l_all; dst[2] = 0.0f; dst[3] = 0.0f; }
        *reinterpret_cast<device float4*>(dst + 4u + lane * 8u) = acc0;
        *reinterpret_cast<device float4*>(dst + 4u + lane * 8u + 4u) = acc1;
    }
}

kernel void flash_attn_decode_splitk_reduce(
    const device float* PartialIn [[buffer(0)]], // [16, splitK, 260] float
    const device half* Gate [[buffer(1)]],       // [16, S, 256] head-major
    device half* Out [[buffer(2)]],              // [1, 16, 256] token-major
    constant AttnParams& p [[buffer(3)]],
    uint qh [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (qh >= 16u || p.splitK == 0u || p.S == 0u) return;
    const uint splitK = p.splitK;
    const device float* headBase = PartialIn + qh * splitK * 260u;

    float m_all = -1e30f;
    for (uint s = 0; s < splitK; ++s) {
        m_all = max(m_all, headBase[s * 260u]);
    }
    float l_all = 0.0f;
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    for (uint s = 0; s < splitK; ++s) {
        const device float* rec = headBase + s * 260u;
        float ms = rec[0];
        if (ms > -1e29f) {
            float sc = exp(ms - m_all);
            l_all += rec[1] * sc;
            acc0 += *reinterpret_cast<const device float4*>(rec + 4u + lane * 8u) * sc;
            acc1 += *reinterpret_cast<const device float4*>(rec + 4u + lane * 8u + 4u) * sc;
        }
    }
    float invL = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    const uint qRow = (p.lastTokenOnly != 0) ? (p.S - 1u) : 0u;
    const uint qOff = (qh * p.S + qRow) * 256u;
    const device half4* gPtr = reinterpret_cast<const device half4*>(Gate + qOff + lane * 8u);
    float4 g0 = 1.0f / (1.0f + exp(-float4(gPtr[0])));
    float4 g1 = 1.0f / (1.0f + exp(-float4(gPtr[1])));
    device half4* oPtr = reinterpret_cast<device half4*>(Out + qh * 256u + lane * 8u);
    oPtr[0] = half4(acc0 * invL * g0);
    oPtr[1] = half4(acc1 * invL * g1);
}

// ============================================================================
// 4. ViT QKV Unpack + 2D Rotary -> Head-Major Q, K, V [16, N, 64] half
//    Input: qkv [N, 3072] half (packed [3, 16, 64] per token — 2x less DRAM traffic!)
//    Grid: (16, N, 1), threadgroup: (64, 1, 1)
// ============================================================================
struct VitAttnParams {
    uint N;
    uint numHeads; // 16
    uint headDim;  // 64
};

kernel void vit_qkv_rope_split(
    const device half* qkv [[buffer(0)]],      // [N, 3072] half
    const device float* rot_cos [[buffer(1)]], // [N, 64] float
    const device float* rot_sin [[buffer(2)]], // [N, 64] float
    device half* Q_out [[buffer(3)]],          // [16, N, 64] half
    device half* K_out [[buffer(4)]],          // [16, N, 64] half
    device half* V_out [[buffer(5)]],          // [16, N, 64] half
    constant VitAttnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]])
{
    const uint h = tgid.x;
    const uint n = tgid.y;
    if (h >= 16u || n >= p.N) return;

    const uint base = n * 3072u + h * 64u;
    threadgroup float qsh[64];
    threadgroup float ksh[64];
    float qv = 0.0f;
    float kv = 0.0f;
    float vv = 0.0f;
    if (d < 64u) {
        qv = float(qkv[base + d]);
        kv = float(qkv[base + 1024u + d]);
        vv = float(qkv[base + 2048u + d]);
        qsh[d] = qv;
        ksh[d] = kv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (d >= 64u) return;
    float c = rot_cos[n * 64u + d];
    float s = rot_sin[n * 64u + d];
    float qp = (d < 32u) ? -qsh[d + 32u] : qsh[d - 32u];
    float kp = (d < 32u) ? -ksh[d + 32u] : ksh[d - 32u];

    const uint outOff = (h * p.N + n) * 64u + d;
    Q_out[outOff] = half(qv * c + qp * s);
    K_out[outOff] = half(kv * c + kp * s);
    V_out[outOff] = half(vv);
}

// ============================================================================
// 5. ViT Bidirectional Metal 4 MPP FlashAttention-2 (Br=32, Bc=64, D=64!)
//    ONLY 8 KB shared memory (4 TGs/core!), zero O_sh spill, in-register exp2 rescale!
//    Grid: (ceil(N / 32), 16, 1), threadgroup: (128, 1, 1)
// ============================================================================
kernel void flash_attn2_vit_mma(
    device half* Q [[buffer(0)]],   // [16, N, 64] half
    device half* K [[buffer(1)]],   // [16, N, 64] half
    device half* V [[buffer(2)]],   // [16, N, 64] half
    device half* Out [[buffer(3)]], // [N, 1024] half (token-major ready for proj MPP GEMM!)
    constant VitAttnParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint h = tgid.y;
    const uint q0 = tgid.x * 32u;
    const int N = (int)p.N;
    if (h >= 16u || (int)q0 >= N) return;

    device half* Qh = Q + h * p.N * 64u;
    device half* Kh = K + h * p.N * 64u;
    device half* Vh = V + h * p.N * 64u;

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ(Qh, dextents<int32_t, 2>(64, N));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tK(Kh, dextents<int32_t, 2>(64, N));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tV(Vh, dextents<int32_t, 2>(64, N));

    constexpr auto descQK = matmul2d_descriptor(32, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 64, 64, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    alignas(16) threadgroup float S_sh[32 * 64]; // 8 KB (aliased with P_sh half[32*64] = 4 KB!)
    threadgroup half* P_sh = reinterpret_cast<threadgroup half*>(S_sh);
    tensor<threadgroup float, extents<int32_t, 64, 32>, tensor_inline> tS(S_sh, extents<int32_t, 64, 32>());
    tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline> tP(P_sh, extents<int32_t, 64, 32>());

    threadgroup float m_row[32];
    threadgroup float l_row[32];
    threadgroup float alpha_row[32];
    if (tid < 32u) { m_row[tid] = -1e30f; l_row[tid] = 0.0f; alpha_row[tid] = 1.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto oT = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < oT.get_capacity(); ++i) if (oT.is_valid_element(i)) oT[i] = 0.0f;

    auto sQ = tQ.slice(0, (int)q0);
    // 1/sqrt(64) * log2(e) = 0.125 * 1.4426950408889634
    constexpr float kScaleLog2 = 0.18033688011112042f;

    for (int kb = 0; kb < N; kb += 64) {
        const uint tileLen = (uint)min(64, N - kb);
        auto sK = tK.slice(0, kb);
        auto sT = opQK.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        opQK.run(sQ, sK, sT);
        sT.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        half p0r[8], p1r[8];
        #pragma clang loop unroll(full)
        for (uint rr = 0; rr < 8u; ++rr) {
            uint r = simd_id * 8u + rr;
            uint c0 = lane, c1 = lane + 32u;
            float v0 = (c0 < tileLen) ? (S_sh[r * 64u + c0] * kScaleLog2) : -1e30f;
            float v1 = (c1 < tileLen) ? (S_sh[r * 64u + c1] * kScaleLog2) : -1e30f;
            float mt = simd_max(max(v0, v1));
            float mo = m_row[r];
            float mn = max(mo, mt);
            float a = (kb > 0) ? exp2(mo - mn) : 0.0f;
            float e0 = (c0 < tileLen) ? exp2(v0 - mn) : 0.0f;
            float e1 = (c1 < tileLen) ? exp2(v1 - mn) : 0.0f;
            float lt = simd_sum(e0 + e1);
            p0r[rr] = half(e0);
            p1r[rr] = half(e1);
            if (lane == 0u) {
                m_row[r] = mn;
                l_row[r] = l_row[r] * a + lt;
                alpha_row[r] = a;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint rr = 0; rr < 8u; ++rr) {
            uint r = simd_id * 8u + rr;
            P_sh[r * 64u + lane]       = p0r[rr];
            P_sh[r * 64u + lane + 32u] = p1r[rr];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (kb > 0) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
                if (oT.is_valid_element(i)) {
                    auto idx = oT.get_multidimensional_index(i);
                    oT[i] *= alpha_row[(uint)idx[1]];
                }
            }
        }

        auto sV = tV.slice(0, kb);
        opPV.run(tP, sV, oT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
        if (!oT.is_valid_element(i)) continue;
        auto idx = oT.get_multidimensional_index(i);
        uint c = (uint)idx[0];
        uint r = (uint)idx[1];
        uint gr = q0 + r;
        if ((int)gr < N) {
            float l = l_row[r];
            float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
            Out[gr * 1024u + h * 64u + c] = half(oT[i] * invL);
        }
    }
}
