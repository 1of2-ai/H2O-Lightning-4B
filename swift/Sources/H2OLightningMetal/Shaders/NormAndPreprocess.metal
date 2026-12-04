#include <metal_stdlib>

using namespace metal;

// ============================================================================
// 1. Fused Int8 Embedding Lookup + Multimodal Image Embedding Scatter
//    Grid: (2560/128 = 20, S, 1), threadgroup: (128, 1, 1)
//    If imgMap[t] >= 0, copies imageEmbeds[imgMap[t] * 2560 + d] directly on GPU!
// ============================================================================
struct EmbedParams {
    uint S;
    uint H; // 2560
};

kernel void embed_int8_scatter(
    const device int32_t* input_ids [[buffer(0)]],
    const device int8_t* emb_q [[buffer(1)]],
    const device half* emb_scale [[buffer(2)]],
    const device int32_t* img_map [[buffer(3)]],     // [S]: -1 for text token, >=0 = row index in img_embeds
    const device half* img_embeds [[buffer(4)]],     // [totalImgTokens, 2560] half
    device half* out_embeds [[buffer(5)]],           // [S, 2560] half
    constant EmbedParams& p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= p.H || t >= p.S) return;

    int32_t imRow = img_map[t];
    if (imRow >= 0) {
        out_embeds[t * p.H + d] = img_embeds[(uint)imRow * p.H + d];
    } else {
        uint tid = (uint)input_ids[t];
        half sc = emb_scale[tid];
        out_embeds[t * p.H + d] = half(emb_q[tid * p.H + d]) * sc;
    }
}

// ============================================================================
// 2. Fused Residual-Add + Y_FR Last-Token Residual Tap + RMSNorm (H = 2560)
//    Note: `norm_w` has `1.0 + weight` pre-baked!
//    Grid: (S, 1, 1) (or (1, 1, 1) when lastTokenOnly==1), threadgroup: (256, 1, 1)
// ============================================================================
struct RmsNormParams {
    uint S;
    uint H;            // 2560
    uint addDelta;     // 1 = resid += delta before norm, 0 = read resid directly
    int32_t tapIndex;  // -1 = no tap; 0..3 = copy residual[S-1] to aux_residuals[tapIndex]
    uint lastTokenOnly;// 1 = normalize only row S-1 and write to normed_out[0]
    float eps;         // 1e-6
};

kernel void fused_add_rmsnorm(
    device half* resid [[buffer(0)]],          // [S, 2560] half (in/out)
    const device half* delta [[buffer(1)]],    // [S, 2560] half (read iff addDelta==1)
    const device float* norm_w [[buffer(2)]],  // [2560] float (1.0 + weight pre-baked)
    device half* normed_out [[buffer(3)]],     // [S_out, 2560] half
    device half* aux_res [[buffer(4)]],        // [4, 2560] half (Y_FR residual tap)
    constant RmsNormParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (p.S == 0u || p.H == 0u) return;
    if (p.lastTokenOnly != 0u && tgid != 0u) return;
    const uint row = (p.lastTokenOnly != 0u) ? (p.S - 1u) : tgid;
    const uint outRow = (p.lastTokenOnly != 0u) ? 0u : tgid;
    if (row >= p.S) return;

    const uint base = row * p.H;
    const bool doTap = (p.tapIndex >= 0 && row == p.S - 1u);
    const uint tapBase = doTap ? ((uint)p.tapIndex * p.H) : 0u;
    const uint outBase = outRow * p.H;

    threadgroup float smem[8];
    if (p.H == 2560u) {
        // Fast register-cached path for H=2560 (256 threads x 10 dims)
        float vals[10];
        float sq = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 10u; ++k) {
            uint d = tid + k * 256u;
            float v = float(resid[base + d]);
            if (p.addDelta != 0u) {
                v += float(delta[base + d]);
                resid[base + d] = half(v);
            }
            if (doTap) {
                aux_res[tapBase + d] = half(v);
            }
            vals[k] = v;
            sq += v * v;
        }
        float s32 = simd_sum(sq);
        if (lane == 0u) smem[simd_id] = s32;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
        float inv = rsqrt(total * (1.0f / 2560.0f) + p.eps);
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 10u; ++k) {
            uint d = tid + k * 256u;
            normed_out[outBase + d] = half(vals[k] * inv * norm_w[d]);
        }
    } else {
        // General path honoring arbitrary p.H
        float sq = 0.0f;
        for (uint d = tid; d < p.H; d += 256u) {
            float v = float(resid[base + d]);
            if (p.addDelta != 0u) {
                v += float(delta[base + d]);
                resid[base + d] = half(v);
            }
            if (doTap) {
                aux_res[tapBase + d] = half(v);
            }
            sq += v * v;
        }
        float s32 = simd_sum(sq);
        if (lane == 0u) smem[simd_id] = s32;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
        float inv = rsqrt(total / float(p.H) + p.eps);
        for (uint d = tid; d < p.H; d += 256u) {
            normed_out[outBase + d] = half(float(resid[base + d]) * inv * norm_w[d]);
        }
    }
}

// ============================================================================
// 3. ViT Bilinear Position Embedding Add (`patch_out += sum_4 bi_w * pos_raw[bi_idx]`)
//    Grid: (1024/128 = 8, N, 1), threadgroup: (128, 1, 1)
// ============================================================================
struct VitPosParams {
    uint N;
    uint dim; // 1024
};

kernel void vit_add_bilinear_pos_embed(
    device float* x [[buffer(0)]],             // [N, 1024] float (in/out)
    const device float* pos_raw [[buffer(1)]], // [2304, 1024] float
    const device int32_t* bi_idx [[buffer(2)]],// [N, 4] int32
    const device float* bi_w [[buffer(3)]],    // [N, 4] float
    constant VitPosParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint n = gid.y;
    if (d >= p.dim || n >= p.N) return;

    int4 idx = *reinterpret_cast<const device int4*>(bi_idx + n * 4u);
    float4 w = *reinterpret_cast<const device float4*>(bi_w + n * 4u);
    float pe = w.x * pos_raw[(uint)idx.x * p.dim + d]
             + w.y * pos_raw[(uint)idx.y * p.dim + d]
             + w.z * pos_raw[(uint)idx.z * p.dim + d]
             + w.w * pos_raw[(uint)idx.w * p.dim + d];
    x[n * p.dim + d] += pe;
}

// ============================================================================
// 4. ViT Exact FP32 LayerNorm (dim = 1024, eps = 1e-6) -> outputs FP16 ready for MPP GEMM!
//    Grid: (N, 1, 1), threadgroup: (256, 1, 1) (4 dims per thread)
// ============================================================================
struct VitLNParams {
    uint N;
    uint dim; // 1024
    float eps;
};

kernel void vit_layernorm_fp32_to_fp16(
    const device float* x [[buffer(0)]],      // [N, 1024] float
    const device float* w [[buffer(1)]],      // [1024] float
    const device float* b [[buffer(2)]],      // [1024] float
    device half* out [[buffer(3)]],           // [N, 1024] half
    constant VitLNParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (row >= p.N || p.dim == 0u) return;
    const uint base = row * p.dim;
    threadgroup float smem_m[8];
    threadgroup float smem_v[8];
    if (p.dim == 1024u) {
        float v[4];
        float s = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 4u; ++k) {
            v[k] = x[base + tid + k * 256u];
            s += v[k];
        }
        float s32 = simd_sum(s);
        if (lane == 0u) smem_m[simd_id] = s32;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mean = (smem_m[0] + smem_m[1] + smem_m[2] + smem_m[3] + smem_m[4] + smem_m[5] + smem_m[6] + smem_m[7]) * (1.0f / 1024.0f);

        float sq = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 4u; ++k) {
            v[k] -= mean;
            sq += v[k] * v[k];
        }
        float sq32 = simd_sum(sq);
        if (lane == 0u) smem_v[simd_id] = sq32;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float var = (smem_v[0] + smem_v[1] + smem_v[2] + smem_v[3] + smem_v[4] + smem_v[5] + smem_v[6] + smem_v[7]) * (1.0f / 1024.0f);
        float inv = rsqrt(var + p.eps);

        #pragma clang loop unroll(full)
        for (uint k = 0; k < 4u; ++k) {
            uint d = tid + k * 256u;
            out[base + d] = half(v[k] * inv * w[d] + b[d]);
        }
    } else {
        float s = 0.0f;
        for (uint d = tid; d < p.dim; d += 256u) {
            s += x[base + d];
        }
        float s32 = simd_sum(s);
        if (lane == 0u) smem_m[simd_id] = s32;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mean = (smem_m[0] + smem_m[1] + smem_m[2] + smem_m[3] + smem_m[4] + smem_m[5] + smem_m[6] + smem_m[7]) / float(p.dim);

        float sq = 0.0f;
        for (uint d = tid; d < p.dim; d += 256u) {
            float diff = x[base + d] - mean;
            sq += diff * diff;
        }
        float sq32 = simd_sum(sq);
        if (lane == 0u) smem_v[simd_id] = sq32;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float var = (smem_v[0] + smem_v[1] + smem_v[2] + smem_v[3] + smem_v[4] + smem_v[5] + smem_v[6] + smem_v[7]) / float(p.dim);
        float inv = rsqrt(var + p.eps);

        for (uint d = tid; d < p.dim; d += 256u) {
            out[base + d] = half((x[base + d] - mean) * inv * w[d] + b[d]);
        }
    }
}

// Cast FP32 buffer to FP16 (e.g., ViT GELU output [N, 4096] float -> half for fc2 MPP GEMM)
kernel void cast_fp32_to_fp16(
    const device float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    uint i4 = idx * 4u;
    if (i4 + 3u < count) {
        *reinterpret_cast<device half4*>(dst + i4) = half4(*reinterpret_cast<const device float4*>(src + i4));
    } else {
        for (uint k = i4; k < count && k < i4 + 4u; ++k) dst[k] = half(src[k]);
    }
}

// ============================================================================
// 5. GPU Bit-Exact Pillow 22-bit Fixed-Point Separable BICUBIC + Merge-Block Pack
//    Pass A (Horizontal): rgb [inH, inW, 3] uint8 -> horiz [inH, outW, 3] uint8
//    Pass B (Vertical + Pack): horiz [inH, outW, 3] uint8 -> patches [N, 1536] half
// ============================================================================
struct BicubicPassParams {
    uint inSize;
    uint outSize;
    uint otherDim; // inH for horiz pass, outW for vert pass
    uint ksize;
    uint patchW;   // outW / 16
    uint patchH;   // outH / 16
};

inline uint8_t pillow_clip8(int32_t v) {
    int32_t shifted = v >> 22;
    return (uint8_t)clamp(shifted, 0, 255);
}

kernel void bicubic_horiz_pillow(
    const device uint8_t* src [[buffer(0)]],     // [inH, inW, 3]
    const device int32_t* xmins [[buffer(1)]],   // [outW]
    const device int32_t* counts [[buffer(2)]],  // [outW]
    const device int32_t* coeffs [[buffer(3)]],  // [outW * ksize]
    device uint8_t* dst [[buffer(4)]],           // [inH, outW, 3]
    constant BicubicPassParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])       // (x=outCol, y=inRow)
{
    const uint x = gid.x;
    const uint y = gid.y;
    if (x >= p.outSize || y >= p.otherDim) return;

    const int32_t xmin = xmins[x];
    const int32_t cnt = counts[x];
    const device int32_t* kptr = coeffs + x * p.ksize;
    const uint rowOff = y * p.inSize * 3u;

    int32_t acc0 = 1 << 21;
    int32_t acc1 = 1 << 21;
    int32_t acc2 = 1 << 21;
    for (int32_t j = 0; j < cnt; ++j) {
        int32_t c = kptr[j];
        uint sOff = rowOff + (uint)(xmin + j) * 3u;
        acc0 += (int32_t)src[sOff + 0u] * c;
        acc1 += (int32_t)src[sOff + 1u] * c;
        acc2 += (int32_t)src[sOff + 2u] * c;
    }
    uint dOff = (y * p.outSize + x) * 3u;
    dst[dOff + 0u] = pillow_clip8(acc0);
    dst[dOff + 1u] = pillow_clip8(acc1);
    dst[dOff + 2u] = pillow_clip8(acc2);
}

// Vertical pass + direct Qwen3.5 [-1, 1] normalize + merge-block-major patch pack [N, 1536] half!
// Matches `ImagePreprocess.preprocessToPatches` bit-for-bit!
kernel void bicubic_vert_pack_pillow(
    const device uint8_t* horiz [[buffer(0)]],   // [inH, outW, 3]
    const device int32_t* xmins [[buffer(1)]],   // [outH]
    const device int32_t* counts [[buffer(2)]],  // [outH]
    const device int32_t* coeffs [[buffer(3)]],  // [outH * ksize]
    device half* patches [[buffer(4)]],          // [numPatches, 1536] half
    constant BicubicPassParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])       // (x=outCol, y=outRow)
{
    const uint x = gid.x;
    const uint y = gid.y;
    if (x >= p.otherDim || y >= p.outSize) return;

    const int32_t ymin = xmins[y];
    const int32_t cnt = counts[y];
    const device int32_t* kptr = coeffs + y * p.ksize;

    int32_t acc0 = 1 << 21;
    int32_t acc1 = 1 << 21;
    int32_t acc2 = 1 << 21;
    for (int32_t j = 0; j < cnt; ++j) {
        int32_t c = kptr[j];
        uint sOff = ((uint)(ymin + j) * p.otherDim + x) * 3u;
        acc0 += (int32_t)horiz[sOff + 0u] * c;
        acc1 += (int32_t)horiz[sOff + 1u] * c;
        acc2 += (int32_t)horiz[sOff + 2u] * c;
    }

    float r = (float(pillow_clip8(acc0)) * (1.0f / 255.0f) - 0.5f) * 2.0f;
    float g = (float(pillow_clip8(acc1)) * (1.0f / 255.0f) - 0.5f) * 2.0f;
    float b = (float(pillow_clip8(acc2)) * (1.0f / 255.0f) - 0.5f) * 2.0f;

    // Map pixel (y, x) directly into merge-block-major patch index + intra-patch offset!
    const uint gh = y >> 5;           // y / 32
    const uint gw = x >> 5;           // x / 32
    const uint mh = (y >> 4) & 1u;    // (y % 32) / 16
    const uint mw = (x >> 4) & 1u;    // (x % 32) / 16
    const uint py = y & 15u;          // y % 16
    const uint px = x & 15u;          // x % 16
    const uint gridW = p.patchW >> 1;
    const uint patchIdx = ((gh * gridW + gw) * 4u) + (mh * 2u + mw);
    const uint pBase = patchIdx * 1536u;
    const uint pixOff = py * 16u + px;

    // Patch layout: [C=3, T=2, 16, 16] (temporal_patch_size=2 duplicates the frame)
    half hr = half(r), hg = half(g), hb = half(b);
    patches[pBase + 0u   + pixOff] = hr;
    patches[pBase + 256u + pixOff] = hr;
    patches[pBase + 512u + pixOff] = hg;
    patches[pBase + 768u + pixOff] = hg;
    patches[pBase + 1024u + pixOff] = hb;
    patches[pBase + 1280u + pixOff] = hb;
}
