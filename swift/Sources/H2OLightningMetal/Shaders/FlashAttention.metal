#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

struct AttnParams {
    uint S;             // query length
    uint kvLen;         // total KV length (== S for decide, == cacheOffset + S for Box)
    uint cacheOffset;   // 0 for decide, cursor for Box/Prefix
    uint isBidirectional; // 1 = two-way (no mask), 0 = causal (k <= cacheOffset + q)
    uint lastTokenOnly; // 1 = Layer 31 decide (only compute q = S - 1 -> write to out[0])
    float rmsEps;       // 1e-6
};

// ============================================================================
// 1. Fused Q/K RMSNorm (+1 pre-baked) + Partial Interleaved M-RoPE (rotary_dim=64)
//    + Gate unpack + KV Cache Scatter
//    Input: qgkv [S, 10240] half:
//      0..8191:   16 heads x [q(256), gate(256)] interleaved per head!
//      8192..9215: 4 kv_heads x k(256)
//      9216..10239: 4 kv_heads x v(256)
//    Grid: (20, S, 1), threadgroup: (128, 1, 1) -> each thread handles 2 dims (d, d+128)
//    tgid.x in 0..15 -> Q head + Gate; 16..19 -> K + V head
// ============================================================================
kernel void attn_qknorm_mrope_scatter(
    const device half* qgkv [[buffer(0)]],
    const device float* q_norm [[buffer(1)]],
    const device float* k_norm [[buffer(2)]],
    const device half* rope_cos [[buffer(3)]], // [S, 64] half
    const device half* rope_sin [[buffer(4)]], // [S, 64] half
    device half* Q_out [[buffer(5)]],          // [S, 16, 256] half
    device half* Gate_out [[buffer(6)]],       // [S, 16, 256] half
    device half* K_cache [[buffer(7)]],        // [maxKV, 4, 256] half
    device half* V_cache [[buffer(8)]],        // [maxKV, 4, 256] half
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
        // Copy gate directly
        Gate_out[(t * 16u + h) * 256u + d0] = qgkv[base + 256u + d0];
        Gate_out[(t * 16u + h) * 256u + d1] = qgkv[base + 256u + d1];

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
        Q_out[(t * 16u + h) * 256u + d0] = half(n0);
        Q_out[(t * 16u + h) * 256u + d1] = half(n1);
    } else {
        const uint kvh = tgid.x - 16u;
        const uint kBase = t * 10240u + 8192u + kvh * 256u;
        const uint vBase = t * 10240u + 9216u + kvh * 256u;
        const uint dstPos = p.cacheOffset + t;

        // Scatter V directly
        V_cache[(dstPos * 4u + kvh) * 256u + d0] = qgkv[vBase + d0];
        V_cache[(dstPos * 4u + kvh) * 256u + d1] = qgkv[vBase + d1];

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
        K_cache[(dstPos * 4u + kvh) * 256u + d0] = half(n0);
        K_cache[(dstPos * 4u + kvh) * 256u + d1] = half(n1);
    }
}

// ============================================================================
// 2. Fused Metal FlashAttention-2 for Backbone Full-Attention (head_dim=256, GQA 4:1)
//    - Supports bidirectional (two-way decide), causal (one-way / Box prefill),
//      and `lastTokenOnly` (Layer 31 decide!)
//    - Reuses ONE 16 KB threadgroup buffer for K_tile then V_tile (zero [S,S] DRAM!)
//    - Fuses `* sigmoid(gate)` in epilogue!
//    Grid: (ceil(Q_count / 4), 16, 1), threadgroup: (128, 1, 1) -> 4 SIMD-groups,
//    1 SIMD-group per query row (lane owns 8 of 256 dims -> 100% register-resident Q & O!)
// ============================================================================
kernel void flash_attn2_backbone(
    const device half* Q [[buffer(0)]],      // [S, 16, 256]
    const device half* Gate [[buffer(1)]],   // [S, 16, 256]
    const device half* K [[buffer(2)]],      // [kvLen, 4, 256]
    const device half* V [[buffer(3)]],      // [kvLen, 4, 256]
    device half* Out [[buffer(4)]],          // [S_out, 16, 256]
    constant AttnParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint qh = tgid.y;
    const uint kvh = qh >> 2; // 16 Q heads / 4 KV heads = 4:1 GQA

    uint q_idx;
    uint out_row;
    bool validQ;
    if (p.lastTokenOnly != 0) {
        if (tgid.x > 0u) return;
        q_idx = p.S - 1u;
        out_row = 0u;
        validQ = (simd_id == 0u);
    } else {
        q_idx = tgid.x * 4u + simd_id;
        out_row = q_idx;
        validQ = (q_idx < p.S);
    }
    const uint q_abs = p.cacheOffset + q_idx;
    const uint kv_limit = (p.isBidirectional != 0) ? p.kvLen : min(p.kvLen, q_abs + 1u);
    const uint tg_max_kv = (p.isBidirectional != 0)
        ? p.kvLen
        : min(p.kvLen, p.cacheOffset + min(p.S - 1u, (p.lastTokenOnly != 0 ? (p.S - 1u) : (tgid.x * 4u + 3u))) + 1u);

    // Load Q[q_idx, qh, lane*8 .. +7] into registers (scaled by 1/sqrt(256) = 0.0625)
    float4 q0 = float4(0.0f), q1 = float4(0.0f);
    if (validQ) {
        const device half4* qPtr = reinterpret_cast<const device half4*>(Q + (q_idx * 16u + qh) * 256u + lane * 8u);
        q0 = float4(qPtr[0]) * 0.0625f;
        q1 = float4(qPtr[1]) * 0.0625f;
    }

    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m_i = -1e30f;
    float l_i = 0.0f;

    // 16 KB shared tile reused for K_tile[32][256] then V_tile[32][256]
    threadgroup half kvTile[32 * 256];
    float scores[32];

    for (uint kb = 0; kb < tg_max_kv; kb += 32u) {
        const uint tileLen = min(32u, tg_max_kv - kb);

        // Cooperatively load K[kb..kb+tileLen, kvh, 0..255] (128 threads x 64 halfs = 8192 halfs)
        for (uint idx4 = tid; idx4 < tileLen * 64u; idx4 += 128u) {
            uint row = idx4 >> 6;
            uint col4 = idx4 & 63u;
            const device half4* src = reinterpret_cast<const device half4*>(K + ((kb + row) * 4u + kvh) * 256u);
            reinterpret_cast<threadgroup half4*>(kvTile)[idx4] = src[col4];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compute Q @ K^T scores & online softmax weights for this tile
        float m_tile = -1e30f;
        if (validQ) {
            for (uint j = 0; j < tileLen; ++j) {
                if (kb + j < kv_limit) {
                    const threadgroup half4* kPtr = reinterpret_cast<const threadgroup half4*>(kvTile + j * 256u + lane * 8u);
                    float d = dot(q0, float4(kPtr[0])) + dot(q1, float4(kPtr[1]));
                    d = simd_sum(d);
                    scores[j] = d;
                    m_tile = max(m_tile, d);
                } else {
                    scores[j] = -1e30f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Cooperatively load V[kb..kb+tileLen, kvh, 0..255] into the same 16 KB shared buffer
        for (uint idx4 = tid; idx4 < tileLen * 64u; idx4 += 128u) {
            uint row = idx4 >> 6;
            uint col4 = idx4 & 63u;
            const device half4* src = reinterpret_cast<const device half4*>(V + ((kb + row) * 4u + kvh) * 256u);
            reinterpret_cast<threadgroup half4*>(kvTile)[idx4] = src[col4];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (validQ && m_tile > -1e29f) {
            float m_new = max(m_i, m_tile);
            float alpha = (m_i > -1e29f) ? exp(m_i - m_new) : 0.0f;
            o0 *= alpha;
            o1 *= alpha;
            l_i *= alpha;
            for (uint j = 0; j < tileLen; ++j) {
                if (kb + j < kv_limit) {
                    float w = exp(scores[j] - m_new);
                    l_i += w;
                    const threadgroup half4* vPtr = reinterpret_cast<const threadgroup half4*>(kvTile + j * 256u + lane * 8u);
                    o0 += w * float4(vPtr[0]);
                    o1 += w * float4(vPtr[1]);
                }
            }
            m_i = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (validQ) {
        float invL = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        const device half4* gPtr = reinterpret_cast<const device half4*>(Gate + (q_idx * 16u + qh) * 256u + lane * 8u);
        float4 g0 = 1.0f / (1.0f + exp(-float4(gPtr[0])));
        float4 g1 = 1.0f / (1.0f + exp(-float4(gPtr[1])));
        device half4* oPtr = reinterpret_cast<device half4*>(Out + (out_row * 16u + qh) * 256u + lane * 8u);
        oPtr[0] = half4(o0 * invL * g0);
        oPtr[1] = half4(o1 * invL * g1);
    }
}

// ============================================================================
// 3. Dedicated S=1 Split-K FlashAttention Decode (Box decode: 4 SIMD-groups split kvLen!)
//    Grid: (16, 1, 1) (1 threadgroup per Q head), threadgroup: (128, 1, 1)
// ============================================================================
kernel void flash_attn_decode_gqa(
    const device half* Q [[buffer(0)]],      // [1, 16, 256]
    const device half* Gate [[buffer(1)]],   // [1, 16, 256]
    const device half* K [[buffer(2)]],      // [kvLen, 4, 256]
    const device half* V [[buffer(3)]],      // [kvLen, 4, 256]
    device half* Out [[buffer(4)]],          // [1, 16, 256]
    constant AttnParams& p [[buffer(5)]],
    uint qh [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (qh >= 16u) return;
    const uint kvh = qh >> 2;
    const device half4* qPtr = reinterpret_cast<const device half4*>(Q + qh * 256u + lane * 8u);
    float4 q0 = float4(qPtr[0]) * 0.0625f;
    float4 q1 = float4(qPtr[1]) * 0.0625f;

    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m_i = -1e30f;
    float l_i = 0.0f;

    for (uint pos = simd_id; pos < p.kvLen; pos += 4u) {
        const device half4* kPtr = reinterpret_cast<const device half4*>(K + (pos * 4u + kvh) * 256u + lane * 8u);
        float s = simd_sum(dot(q0, float4(kPtr[0])) + dot(q1, float4(kPtr[1])));
        float m_new = max(m_i, s);
        float alpha = (m_i > -1e29f) ? exp(m_i - m_new) : 0.0f;
        float w = exp(s - m_new);
        const device half4* vPtr = reinterpret_cast<const device half4*>(V + (pos * 4u + kvh) * 256u + lane * 8u);
        o0 = o0 * alpha + w * float4(vPtr[0]);
        o1 = o1 * alpha + w * float4(vPtr[1]);
        l_i = l_i * alpha + w;
        m_i = m_new;
    }

    // Merge 4 SIMD-groups via online log-sum-exp in threadgroup memory
    threadgroup float m_sh[4];
    threadgroup float l_sh[4];
    threadgroup float o_sh[4][256];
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
        const device half4* gPtr = reinterpret_cast<const device half4*>(Gate + qh * 256u + lane * 8u);
        float4 g0 = 1.0f / (1.0f + exp(-float4(gPtr[0])));
        float4 g1 = 1.0f / (1.0f + exp(-float4(gPtr[1])));
        device half4* oPtr = reinterpret_cast<device half4*>(Out + qh * 256u + lane * 8u);
        oPtr[0] = half4(acc0 * invL * g0);
        oPtr[1] = half4(acc1 * invL * g1);
    }
}

// ============================================================================
// 4. ViT QKV Unpack + 2D Rotary -> Head-Major Q, K, V [16, N, 64] half
//    Input: qkv [N, 3072] float (packed [3, 16, 64] per token matching HF!)
//    Grid: (16, N, 1), threadgroup: (64, 1, 1)
// ============================================================================
struct VitAttnParams {
    uint N;
    uint numHeads; // 16
    uint headDim;  // 64
};

kernel void vit_qkv_rope_split(
    const device float* qkv [[buffer(0)]],     // [N, 3072] float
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
    if (h >= 16u || n >= p.N || d >= 64u) return;

    // HF qkv layout: [N, 3, 16, 64] -> q at 0, k at 1024, v at 2048
    const uint base = n * 3072u + h * 64u;
    threadgroup float qsh[64];
    threadgroup float ksh[64];
    float qv = qkv[base + d];
    float kv = qkv[base + 1024u + d];
    float vv = qkv[base + 2048u + d];
    qsh[d] = qv;
    ksh[d] = kv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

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
// 5. ViT Bidirectional FlashAttention-2 with Hardware `simdgroup_matrix` 8x8 MMA!
//    Br = 32 (4 SIMD-groups x 8 rows), Bc = 32, head_dim = 64 (= 8x8 tiles!)
//    Zero [16, N, N] DRAM materialization, full FP32 online softmax & O accum!
//    Grid: (ceil(N / 32), 16, 1), threadgroup: (128, 1, 1)
// ============================================================================
kernel void flash_attn2_vit_mma(
    const device half* Q [[buffer(0)]],   // [16, N, 64] half
    const device half* K [[buffer(1)]],   // [16, N, 64] half
    const device half* V [[buffer(2)]],   // [16, N, 64] half
    device half* Out [[buffer(3)]],       // [N, 1024] half (token-major ready for proj MPP GEMM!)
    constant VitAttnParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint h = tgid.y;
    const uint q0 = tgid.x * 32u;
    const uint N = p.N;
    if (h >= 16u || q0 >= N) return;

    const device half* Qh = Q + h * N * 64u;
    const device half* Kh = K + h * N * 64u;
    const device half* Vh = V + h * N * 64u;

    // Shared memory:
    //   Q_sh[32][64] half = 4 KB
    //   K_sh[32][64] half = 4 KB
    //   V_sh[32][64] half = 4 KB
    //   S_sh[4][8][32] float = 4 KB (per-simdgroup 8x32 score/prob tile)
    //   P_sh[4][8][32] half = 2 KB (per-simdgroup 8x32 half prob tile for MMA)
    //   Total = 18 KB (< 32 KB -> 2 threadgroups/core!)
    threadgroup half Q_sh[32 * 64];
    threadgroup half K_sh[32 * 64];
    threadgroup half V_sh[32 * 64];
    threadgroup float S_sh[4][8 * 32];
    threadgroup half P_sh[4][8 * 32];
    threadgroup float O_sh[4][8 * 64];

    // Load Q_sh[0..31, 0..63] (32*64 = 2048 halfs = 512 half4 -> 4 per thread)
    for (uint i = tid; i < 512u; i += 128u) {
        uint r = i >> 4;
        uint c4 = i & 15u;
        uint gr = q0 + r;
        reinterpret_cast<threadgroup half4*>(Q_sh)[i] =
            (gr < N) ? reinterpret_cast<const device half4*>(Qh + gr * 64u)[c4] : half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Load this SIMD-group's 8x64 Q tile into 8 simdgroup_matrix<half, 8, 8> fragments
    simdgroup_matrix<half, 8, 8> qFrag[8];
    #pragma clang loop unroll(full)
    for (uint kd = 0; kd < 8u; ++kd) {
        simdgroup_load(qFrag[kd], Q_sh + (simd_id * 8u) * 64u + kd * 8u, 64u);
    }

    // Output accumulator: 8 simdgroup_matrix<float, 8, 8> covering 8 rows x 64 dims
    simdgroup_matrix<float, 8, 8> oAcc[8];
    #pragma clang loop unroll(full)
    for (uint d = 0; d < 8u; ++d) {
        oAcc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    // Per-row softmax state for this SIMD-group's 8 rows (kept in shared per-simdgroup or registers via lane)
    threadgroup float m_row[4][8];
    threadgroup float l_row[4][8];
    threadgroup float scale_row[4][8];
    if (lane < 8u) {
        m_row[simd_id][lane] = -1e30f;
        l_row[simd_id][lane] = 0.0f;
    }

    constexpr float kScale = 0.125f; // 1 / sqrt(64)

    for (uint kb = 0; kb < N; kb += 32u) {
        const uint tileLen = min(32u, N - kb);

        // Cooperatively load K_sh & V_sh
        for (uint i = tid; i < 512u; i += 128u) {
            uint r = i >> 4;
            uint c4 = i & 15u;
            uint gr = kb + r;
            if (gr < N) {
                reinterpret_cast<threadgroup half4*>(K_sh)[i] = reinterpret_cast<const device half4*>(Kh + gr * 64u)[c4];
                reinterpret_cast<threadgroup half4*>(V_sh)[i] = reinterpret_cast<const device half4*>(Vh + gr * 64u)[c4];
            } else {
                reinterpret_cast<threadgroup half4*>(K_sh)[i] = half4(0.0h);
                reinterpret_cast<threadgroup half4*>(V_sh)[i] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 1. S_tile (8 x 32) = Q_frag (8 x 64) @ K_sh^T (64 x 32) using 4 blocks of 8x8 MMA!
        #pragma clang loop unroll(full)
        for (uint jb = 0; jb < 4u; ++jb) {
            simdgroup_matrix<float, 8, 8> sAcc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint kd = 0; kd < 8u; ++kd) {
                simdgroup_matrix<half, 8, 8> kFrag;
                // Transpose load K_sh[jb*8..jb*8+7, kd*8..kd*8+7] -> (8x8)^T
                simdgroup_load(kFrag, K_sh + (jb * 8u) * 64u + kd * 8u, 64u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(sAcc, qFrag[kd], kFrag, sAcc);
            }
            simdgroup_store(sAcc, S_sh[simd_id] + jb * 8u, 32u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Online FP32 softmax across the 8 rows (32 lanes = 1 col per lane per row!)
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 8u; ++r) {
            float s = (lane < tileLen) ? (S_sh[simd_id][r * 32u + lane] * kScale) : -1e30f;
            float m_tile = simd_max(s);
            float m_old = m_row[simd_id][r];
            float m_new = max(m_old, m_tile);
            float alpha = (m_old > -1e29f) ? exp(m_old - m_new) : 0.0f;
            float p_val = (lane < tileLen) ? exp(s - m_new) : 0.0f;
            float l_tile = simd_sum(p_val);
            P_sh[simd_id][r * 32u + lane] = half(p_val);
            if (lane == 0u) {
                m_row[simd_id][r] = m_new;
                l_row[simd_id][r] = l_row[simd_id][r] * alpha + l_tile;
                scale_row[simd_id][r] = alpha;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Rescale existing oAcc by per-row alpha via O_sh (only when kb > 0)
        if (kb > 0u) {
            #pragma clang loop unroll(full)
            for (uint d = 0; d < 8u; ++d) {
                simdgroup_store(oAcc[d], O_sh[simd_id] + d * 8u, 64u);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            // 32 lanes rescale 8 rows x 64 dims (16 floats per lane)
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 8u; ++r) {
                float a = scale_row[simd_id][r];
                O_sh[simd_id][r * 64u + lane] *= a;
                O_sh[simd_id][r * 64u + lane + 32u] *= a;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint d = 0; d < 8u; ++d) {
                simdgroup_load(oAcc[d], O_sh[simd_id] + d * 8u, 64u);
            }
        }

        // 4. oAcc (8 x 64) += P_sh (8 x 32) @ V_sh (32 x 64) via 8x8 MMA!
        #pragma clang loop unroll(full)
        for (uint jb = 0; jb < 4u; ++jb) {
            simdgroup_matrix<half, 8, 8> pFrag;
            simdgroup_load(pFrag, P_sh[simd_id] + jb * 8u, 32u);
            #pragma clang loop unroll(full)
            for (uint d = 0; d < 8u; ++d) {
                simdgroup_matrix<half, 8, 8> vFrag;
                simdgroup_load(vFrag, V_sh + (jb * 8u) * 64u + d * 8u, 64u);
                simdgroup_multiply_accumulate(oAcc[d], pFrag, vFrag, oAcc[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Finalize: divide by l_row and write token-major Out[q0 + r, h * 64 + c] half!
    #pragma clang loop unroll(full)
    for (uint d = 0; d < 8u; ++d) {
        simdgroup_store(oAcc[d], O_sh[simd_id] + d * 8u, 64u);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint r = 0; r < 8u; ++r) {
        uint gr = q0 + simd_id * 8u + r;
        if (gr < N) {
            float invL = 1.0f / l_row[simd_id][r];
            Out[gr * 1024u + h * 64u + lane]        = half(O_sh[simd_id][r * 64u + lane] * invL);
            Out[gr * 1024u + h * 64u + lane + 32u]  = half(O_sh[simd_id][r * 64u + lane + 32u] * invL);
        }
    }
}
