#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "H2OMetalShaderABI.h"

using namespace metal;
using namespace mpp::tensor_ops;

inline float gelu_tanh(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    float inner = clamp(kSqrt2OverPi * (x + kCoeff * x * x * x), -10.0f, 10.0f);
    return 0.5f * x * (1.0f + tanh(inner));
}

inline float fast_erff(float x) {
    float sign = x < 0.0f ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    return sign * (1.0f - poly * exp(-ax * ax));
}

inline float gelu_exact(float x) {
    return 0.5f * x * (1.0f + fast_erff(x * 0.7071067811865475f));
}

inline float silu_f(float x) {
    return x / (1.0f + exp(-x));
}

// GemmParams & QmmParams are defined in H2OMetalShaderABI.h
// GemmParams.epilogueMode: 0=fp32+bias, 1=fp16+bias+gelu_tanh, 2=resid+fp32+bias, 3=fp16+bias+gelu_exact, 4=fp16+bias, 5=fp32_nobias, 6=fp16_nobias

// ============================================================================
// Shared Tile-Dequant & Epilogue Helpers (MSL 4.0 C++17 templates)
// ============================================================================
inline void load_int8_g32_tile_row(
    const device int8_t* Wq,
    const device half* Scales,
    threadgroup half* bTile,
    int rowL,
    int rowG,
    int colL,
    int g,
    int gSub,
    int nGroups,
    int N,
    int K)
{
    threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(bTile + rowL * 64 + colL);
    if (rowG < N && (g + gSub) < nGroups) {
        half sc = Scales[ulong(rowG) * ulong(nGroups) + ulong(g + gSub)];
        const device char4* src = reinterpret_cast<const device char4*>(
            Wq + ulong(rowG) * ulong(K) + ulong((g << 5) + colL)
        );
        dst[0] = half4(src[0]) * sc;
        dst[1] = half4(src[1]) * sc;
        dst[2] = half4(src[2]) * sc;
        dst[3] = half4(src[3]) * sc;
    } else {
        dst[0] = half4(0.0h);
        dst[1] = half4(0.0h);
        dst[2] = half4(0.0h);
        dst[3] = half4(0.0h);
    }
}

inline void load_uint4_g32_tile_row(
    const device uint8_t* Wq,
    const device half2* ScaleMin,
    threadgroup half* bTile,
    int rowL,
    int rowG,
    int colL,
    int g,
    int gSub,
    int nGroups,
    int N,
    int K2)
{
    threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(bTile + rowL * 64 + colL);
    if (rowG < N && (g + gSub) < nGroups) {
        half2 sm = ScaleMin[ulong(rowG) * ulong(nGroups) + ulong(g + gSub)];
        half sc = sm.x, mn = sm.y;
        uint2 pk = *reinterpret_cast<const device uint2*>(
            Wq + ulong(rowG) * ulong(K2) + ulong(((g << 5) + colL) >> 1)
        );
        uint32_t p0 = pk.x, p1 = pk.y;
        dst[0] = fma(half4(half(p0 & 0xFu), half((p0 >> 4) & 0xFu), half((p0 >> 8) & 0xFu), half((p0 >> 12) & 0xFu)), sc, mn);
        dst[1] = fma(half4(half((p0 >> 16) & 0xFu), half((p0 >> 20) & 0xFu), half((p0 >> 24) & 0xFu), half((p0 >> 28) & 0xFu)), sc, mn);
        dst[2] = fma(half4(half(p1 & 0xFu), half((p1 >> 4) & 0xFu), half((p1 >> 8) & 0xFu), half((p1 >> 12) & 0xFu)), sc, mn);
        dst[3] = fma(half4(half((p1 >> 16) & 0xFu), half((p1 >> 20) & 0xFu), half((p1 >> 24) & 0xFu), half((p1 >> 28) & 0xFu)), sc, mn);
    } else {
        dst[0] = half4(0.0h);
        dst[1] = half4(0.0h);
        dst[2] = half4(0.0h);
        dst[3] = half4(0.0h);
    }
}

template <typename CoopTensor>
inline void store_qmm_epilogue(
    thread const CoopTensor& cT,
    const device half* Resid,
    device half* Out,
    int m0,
    int n0,
    int M,
    int N,
    bool addRes)
{
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto idx = cT.get_multidimensional_index(i);
        int n = n0 + (int)idx[0];
        int m = m0 + (int)idx[1];
        if (m < M && n < N) {
            ulong outIdx = ulong(m) * ulong(N) + ulong(n);
            float v = cT[i];
            if (addRes) v += float(Resid[outIdx]);
            Out[outIdx] = half(v);
        }
    }
}

template <typename CoopTensor>
inline void store_swiglu_epilogue(
    thread const CoopTensor& cGate,
    thread const CoopTensor& cUp,
    device half* Out,
    int m0,
    int n0,
    int M,
    int N)
{
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
        if (!cGate.is_valid_element(i)) continue;
        auto idx = cGate.get_multidimensional_index(i);
        int n = n0 + (int)idx[0];
        int m = m0 + (int)idx[1];
        if (m < M && n < N) {
            Out[ulong(m) * ulong(N) + ulong(n)] = half(silu_f(cGate[i]) * cUp[i]);
        }
    }
}

template <int BM>
inline void compute_row_sum_a(
    const device half* A,
    threadgroup float* rowSumA,
    int m0,
    int M,
    int K,
    int k,
    uint simd_id,
    uint lane)
{
    constexpr int rowsPerSg = BM / 4;
    #pragma clang loop unroll(full)
    for (int rr = 0; rr < rowsPerSg; ++rr) {
        int ml = (int)simd_id * rowsPerSg + rr;
        int mg = m0 + ml;
        float av = (mg < M) ? float(A[ulong(mg) * ulong(K) + ulong(k + (int)lane)]) : 0.0f;
        float rs = simd_sum(av);
        if (lane == 0u) rowSumA[ml] = rs;
    }
}

// ============================================================================
// 1. Dense FP16 -> FP32 MPP MatMul (`BM in {64, 128}, BN=64`, dynamic K -> MPP internal K-tiling!)
//    Grid: (ceil(N/64), ceil(M/BM), 1), threadgroup: (128, 1, 1) (4 SIMD-groups)
// ============================================================================
template <int BM>
kernel void gemm_fp16_mpp_impl(
    device half* A [[buffer(0)]],
    device half* B [[buffer(1)]],
    const device float* bias [[buffer(2)]],
    const device float* resid [[buffer(3)]],
    device float* out_fp32 [[buffer(4)]],
    device half* out_fp16 [[buffer(5)]],
    constant GemmParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    const int M = (int)p.M;
    const int N = (int)p.N;
    const int K = (int)p.K;
    const int m0 = (int)tgid.y * BM;
    const int n0 = (int)tgid.x * 64;
    if (m0 >= M || n0 >= N) return;

    constexpr auto desc = matmul2d_descriptor(
        BM, 64, static_cast<int>(dynamic_extent), false, true, true, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(K, N));
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    auto sA = tA.slice(0, m0);
    auto sB = tB.slice(0, n0);
    op.run(sA, sB, cT);

    const uint mode = p.epilogueMode;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto idx = cT.get_multidimensional_index(i);
        int n = n0 + (int)idx[0];
        int m = m0 + (int)idx[1];
        if (m < M && n < N) {
            ulong outIdx = ulong(m) * ulong(N) + ulong(n);
            float v = cT[i];
            if (mode <= 4u) v += bias[n];
            if (mode == 1u) {
                out_fp16[outIdx] = half(gelu_tanh(v));
            } else if (mode == 2u) {
                out_fp32[outIdx] = resid[outIdx] + v;
            } else if (mode == 3u) {
                out_fp16[outIdx] = half(gelu_exact(v));
            } else if (mode == 4u || mode == 6u) {
                out_fp16[outIdx] = half(v);
            } else {
                out_fp32[outIdx] = v;
            }
        }
    }
}

template [[host_name("gemm_fp16_mpp")]]      kernel void gemm_fp16_mpp_impl<64>(device half*, device half*, const device float*, const device float*, device float*, device half*, constant GemmParams&, uint2);
template [[host_name("gemm_fp16_mpp_m128")]] kernel void gemm_fp16_mpp_impl<128>(device half*, device half*, const device float*, const device float*, device float*, device half*, constant GemmParams&, uint2);

// ============================================================================
// 1b. Narrow-N Dense FP16 MPP MatMul (`BM=16, BN=16`, 1 SIMD-group) for GDN a/b (N=64)!
//     Grid: (ceil(N/16), ceil(M/16), 1), threadgroup: (32, 1, 1) -> saturates all 40 cores!
// ============================================================================
kernel void gemm_fp16_narrow_mpp(
    device half* A [[buffer(0)]],
    device half* B [[buffer(1)]],
    device half* Out [[buffer(2)]],
    constant QmmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    const int M = (int)p.M;
    const int N = (int)p.N;
    const int K = (int)p.K;
    const int m0 = (int)tgid.y * 16;
    const int n0 = (int)tgid.x * 16;
    if (m0 >= M || n0 >= N) return;

    constexpr auto desc = matmul2d_descriptor(
        16, 16, static_cast<int>(dynamic_extent), false, true, true, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<1>> op;

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(K, N));

    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    auto sA = tA.slice(0, m0);
    auto sB = tB.slice(0, n0);
    op.run(sA, sB, cT);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto idx = cT.get_multidimensional_index(i);
        int n = n0 + (int)idx[0];
        int m = m0 + (int)idx[1];
        if (m < M && n < N) {
            Out[ulong(m) * ulong(N) + ulong(n)] = half(cT[i]);
        }
    }
}

// ============================================================================
// 2. Adaptive Quantized Int8 (group_size=32) MPP MatMul (`BM in {128, 64, 32, 16}, BN=64, BK=64`)
//    Grid: (ceil(N/64), ceil(M/BM), 1), threadgroup: (128, 1, 1) (4 SIMD-groups)
// ============================================================================
template <int BM>
kernel void qmm_int8_g32_impl(
    device half* A [[buffer(0)]],
    const device int8_t* Wq [[buffer(1)]],
    const device half* Scales [[buffer(2)]],
    const device half* Resid [[buffer(3)]],
    device half* Out [[buffer(4)]],
    constant QmmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const int M = (int)p.M;
    const int N = (int)p.N;
    const int K = (int)p.K;
    const int nGroups = K >> 5;
    const int m0 = (int)tgid.y * BM;
    const int n0 = (int)tgid.x * 64;
    if (m0 >= M || n0 >= N) return;

    constexpr auto desc = matmul2d_descriptor(
        BM, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    alignas(8) threadgroup half bTile[64 * 64];
    tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline> tB(bTile, extents<int32_t, 64, 64>());
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    const int colL = (int)((tid & 3u) << 4);
    const int gSub = (colL >= 32) ? 1 : 0;
    const int r0 = (int)(tid >> 2);
    for (int g = 0; g < nGroups; g += 2) {
        if (g > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (int pass = 0; pass < 2; ++pass) {
            const int rowL = r0 + pass * 32;
            load_int8_g32_tile_row(Wq, Scales, bTile, rowL, n0 + rowL, colL, g, gSub, nGroups, N, K);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(g << 5, m0);
        op.run(sA, tB, cT);
    }
    store_qmm_epilogue(cT, Resid, Out, m0, n0, M, N, p.addResidual != 0u);
}

template [[host_name("qmm_int8_g32_m128")]] kernel void qmm_int8_g32_impl<128>(device half*, const device int8_t*, const device half*, const device half*, device half*, constant QmmParams&, uint2, uint);
template [[host_name("qmm_int8_g32")]]      kernel void qmm_int8_g32_impl<64>(device half*, const device int8_t*, const device half*, const device half*, device half*, constant QmmParams&, uint2, uint);
template [[host_name("qmm_int8_g32_m32")]]  kernel void qmm_int8_g32_impl<32>(device half*, const device int8_t*, const device half*, const device half*, device half*, constant QmmParams&, uint2, uint);
template [[host_name("qmm_int8_g32_m16")]]  kernel void qmm_int8_g32_impl<16>(device half*, const device int8_t*, const device half*, const device half*, device half*, constant QmmParams&, uint2, uint);

// ============================================================================
// 3. Adaptive Quantized UInt4 (group_size=32) MPP MatMul (`BM in {128, 64, 32, 16}, BN=64, BK=64`)
// ============================================================================
template <int BM>
kernel void qmm_uint4_g32_impl(
    device half* A [[buffer(0)]],
    const device uint8_t* Wq [[buffer(1)]],
    const device half2* ScaleMin [[buffer(2)]],
    const device half* Resid [[buffer(3)]],
    device half* Out [[buffer(4)]],
    constant QmmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const int M = (int)p.M;
    const int N = (int)p.N;
    const int K = (int)p.K;
    const int nGroups = K >> 5;
    const int K2 = K >> 1;
    const int m0 = (int)tgid.y * BM;
    const int n0 = (int)tgid.x * 64;
    if (m0 >= M || n0 >= N) return;

    constexpr auto desc = matmul2d_descriptor(
        BM, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    alignas(8) threadgroup half bTile[64 * 64];
    tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline> tB(bTile, extents<int32_t, 64, 64>());
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    const int colL = (int)((tid & 3u) << 4);
    const int gSub = (colL >= 32) ? 1 : 0;
    const int r0 = (int)(tid >> 2);
    for (int g = 0; g < nGroups; g += 2) {
        if (g > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (int pass = 0; pass < 2; ++pass) {
            const int rowL = r0 + pass * 32;
            load_uint4_g32_tile_row(Wq, ScaleMin, bTile, rowL, n0 + rowL, colL, g, gSub, nGroups, N, K2);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(g << 5, m0);
        op.run(sA, tB, cT);
    }
    store_qmm_epilogue(cT, Resid, Out, m0, n0, M, N, p.addResidual != 0u);
}

template [[host_name("qmm_uint4_g32_m128")]] kernel void qmm_uint4_g32_impl<128>(device half*, const device uint8_t*, const device half2*, const device half*, device half*, constant QmmParams&, uint2, uint);
template [[host_name("qmm_uint4_g32")]]      kernel void qmm_uint4_g32_impl<64>(device half*, const device uint8_t*, const device half2*, const device half*, device half*, constant QmmParams&, uint2, uint);
template [[host_name("qmm_uint4_g32_m32")]]  kernel void qmm_uint4_g32_impl<32>(device half*, const device uint8_t*, const device half2*, const device half*, device half*, constant QmmParams&, uint2, uint);
template [[host_name("qmm_uint4_g32_m16")]]  kernel void qmm_uint4_g32_impl<16>(device half*, const device uint8_t*, const device half2*, const device half*, device half*, constant QmmParams&, uint2, uint);

// ============================================================================
// 4. Adaptive Fused SwiGLU MLP (`BM in {128, 64, 32, 16}, BN=64, BK=64`)
//    BOTH bGate & bUp loaded in ONE barrier!
// ============================================================================
template <int BM>
kernel void qmm_swiglu_int8_g32_impl(
    device half* A [[buffer(0)]],
    const device int8_t* Wg [[buffer(1)]],
    const device half* Sg [[buffer(2)]],
    const device int8_t* Wu [[buffer(3)]],
    const device half* Su [[buffer(4)]],
    device half* Out [[buffer(5)]],
    constant QmmParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const int M = (int)p.M;
    const int N = (int)p.N;
    const int K = (int)p.K;
    const int nGroups = K >> 5;
    const int m0 = (int)tgid.y * BM;
    const int n0 = (int)tgid.x * 64;
    if (m0 >= M || n0 >= N) return;

    constexpr auto desc = matmul2d_descriptor(
        BM, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    alignas(8) threadgroup half bGate[64 * 64];
    alignas(8) threadgroup half bUp[64 * 64];
    tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline> tBg(bGate, extents<int32_t, 64, 64>());
    tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline> tBu(bUp, extents<int32_t, 64, 64>());
    auto cGate = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tBg), float>();
    auto cUp   = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tBu), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
        if (cGate.is_valid_element(i)) { cGate[i] = 0.0f; cUp[i] = 0.0f; }
    }

    const int colL = (int)((tid & 3u) << 4);
    const int gSub = (colL >= 32) ? 1 : 0;
    const int r0 = (int)(tid >> 2);
    for (int g = 0; g < nGroups; g += 2) {
        if (g > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (int pass = 0; pass < 2; ++pass) {
            const int rowL = r0 + pass * 32;
            const int rowG = n0 + rowL;
            load_int8_g32_tile_row(Wg, Sg, bGate, rowL, rowG, colL, g, gSub, nGroups, N, K);
            load_int8_g32_tile_row(Wu, Su, bUp,   rowL, rowG, colL, g, gSub, nGroups, N, K);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(g << 5, m0);
        op.run(sA, tBg, cGate);
        op.run(sA, tBu, cUp);
    }
    store_swiglu_epilogue(cGate, cUp, Out, m0, n0, M, N);
}

template [[host_name("qmm_swiglu_int8_g32_m128")]] kernel void qmm_swiglu_int8_g32_impl<128>(device half*, const device int8_t*, const device half*, const device int8_t*, const device half*, device half*, constant QmmParams&, uint2, uint);
template [[host_name("qmm_swiglu_int8_g32")]]      kernel void qmm_swiglu_int8_g32_impl<64>(device half*, const device int8_t*, const device half*, const device int8_t*, const device half*, device half*, constant QmmParams&, uint2, uint);
template [[host_name("qmm_swiglu_int8_g32_m32")]]  kernel void qmm_swiglu_int8_g32_impl<32>(device half*, const device int8_t*, const device half*, const device int8_t*, const device half*, device half*, constant QmmParams&, uint2, uint);
template [[host_name("qmm_swiglu_int8_g32_m16")]]  kernel void qmm_swiglu_int8_g32_impl<16>(device half*, const device int8_t*, const device half*, const device int8_t*, const device half*, device half*, constant QmmParams&, uint2, uint);

template <int BM>
kernel void qmm_swiglu_uint4_g32_impl(
    device half* A [[buffer(0)]],
    const device uint8_t* Wg [[buffer(1)]],
    const device half2* Sg [[buffer(2)]],
    const device uint8_t* Wu [[buffer(3)]],
    const device half2* Su [[buffer(4)]],
    device half* Out [[buffer(5)]],
    constant QmmParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const int M = (int)p.M;
    const int N = (int)p.N;
    const int K = (int)p.K;
    const int nGroups = K >> 5;
    const int K2 = K >> 1;
    const int m0 = (int)tgid.y * BM;
    const int n0 = (int)tgid.x * 64;
    if (m0 >= M || n0 >= N) return;

    constexpr auto desc = matmul2d_descriptor(
        BM, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    alignas(8) threadgroup half bGate[64 * 64];
    alignas(8) threadgroup half bUp[64 * 64];
    tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline> tBg(bGate, extents<int32_t, 64, 64>());
    tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline> tBu(bUp, extents<int32_t, 64, 64>());
    auto cGate = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tBg), float>();
    auto cUp   = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tBu), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
        if (cGate.is_valid_element(i)) { cGate[i] = 0.0f; cUp[i] = 0.0f; }
    }

    const int colL = (int)((tid & 3u) << 4);
    const int gSub = (colL >= 32) ? 1 : 0;
    const int r0 = (int)(tid >> 2);
    for (int g = 0; g < nGroups; g += 2) {
        if (g > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (int pass = 0; pass < 2; ++pass) {
            const int rowL = r0 + pass * 32;
            const int rowG = n0 + rowL;
            load_uint4_g32_tile_row(Wg, Sg, bGate, rowL, rowG, colL, g, gSub, nGroups, N, K2);
            load_uint4_g32_tile_row(Wu, Su, bUp,   rowL, rowG, colL, g, gSub, nGroups, N, K2);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(g << 5, m0);
        op.run(sA, tBg, cGate);
        op.run(sA, tBu, cUp);
    }
    store_swiglu_epilogue(cGate, cUp, Out, m0, n0, M, N);
}

template [[host_name("qmm_swiglu_uint4_g32_m128")]] kernel void qmm_swiglu_uint4_g32_impl<128>(device half*, const device uint8_t*, const device half2*, const device uint8_t*, const device half2*, device half*, constant QmmParams&, uint2, uint);
template [[host_name("qmm_swiglu_uint4_g32")]]      kernel void qmm_swiglu_uint4_g32_impl<64>(device half*, const device uint8_t*, const device half2*, const device uint8_t*, const device half2*, device half*, constant QmmParams&, uint2, uint);
template [[host_name("qmm_swiglu_uint4_g32_m32")]]  kernel void qmm_swiglu_uint4_g32_impl<32>(device half*, const device uint8_t*, const device half2*, const device uint8_t*, const device half2*, device half*, constant QmmParams&, uint2, uint);
template [[host_name("qmm_swiglu_uint4_g32_m16")]]  kernel void qmm_swiglu_uint4_g32_impl<16>(device half*, const device uint8_t*, const device half2*, const device uint8_t*, const device half2*, device half*, constant QmmParams&, uint2, uint);

// ============================================================================
// 4b. M5 (Apple10) & M6 (Apple11) NAX Native Quantized MPP Kernels (`BK=32`)
//     ZERO manual ALU dequantization, ZERO threadgroup bTile[64*64]!
//     Consumes device `int8_t` and packed `uint4b_format` directly in NAX hardware!
// ============================================================================
template <int BM>
kernel void qmm_int8_g32_nax_impl(
    device half* A [[buffer(0)]],
    device int8_t* Wq [[buffer(1)]],
    const device half* Scales [[buffer(2)]],
    const device half* Resid [[buffer(3)]],
    device half* Out [[buffer(4)]],
    constant QmmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    const int M = (int)p.M;
    const int N = (int)p.N;
    const int K = (int)p.K;
    const int nGroups = K >> 5;
    const int m0 = (int)tgid.y * BM;
    const int n0 = (int)tgid.x * 64;
    if (m0 >= M || n0 >= N) return;

    constexpr auto desc = matmul2d_descriptor(
        BM, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tW(Wq, dextents<int32_t, 2>(K, N));
    auto cAcc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
        if (cAcc.is_valid_element(i)) cAcc[i] = 0.0f;
    }

    for (int g = 0; g < nGroups; ++g) {
        auto sA = tA.slice(g << 5, m0);
        auto sW = tW.slice(g << 5, n0);
        auto cTmp = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
        op.run(sA, sW, cTmp);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
            if (!cAcc.is_valid_element(i)) continue;
            auto idx = cAcc.get_multidimensional_index(i);
            int n = n0 + (int)idx[0];
            if (n < N) {
                cAcc[i] = fma(cTmp[i], float(Scales[ulong(n) * ulong(nGroups) + ulong(g)]), cAcc[i]);
            }
        }
    }
    store_qmm_epilogue(cAcc, Resid, Out, m0, n0, M, N, p.addResidual != 0u);
}

template [[host_name("qmm_int8_g32_nax")]]      kernel void qmm_int8_g32_nax_impl<64>(device half*, device int8_t*, const device half*, const device half*, device half*, constant QmmParams&, uint2);
template [[host_name("qmm_int8_g32_nax_m128")]] kernel void qmm_int8_g32_nax_impl<128>(device half*, device int8_t*, const device half*, const device half*, device half*, constant QmmParams&, uint2);

template <int BM>
kernel void qmm_uint4_g32_nax_impl(
    device half* A [[buffer(0)]],
    device uint8_t* Wq [[buffer(1)]],
    const device half2* ScaleMin [[buffer(2)]],
    const device half* Resid [[buffer(3)]],
    device half* Out [[buffer(4)]],
    constant QmmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int M = (int)p.M;
    const int N = (int)p.N;
    const int K = (int)p.K;
    const int nGroups = K >> 5;
    const int m0 = (int)tgid.y * BM;
    const int n0 = (int)tgid.x * 64;
    if (m0 >= M || n0 >= N) return;

    constexpr auto desc = matmul2d_descriptor(
        BM, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tW(Wq, dextents<int32_t, 2>(K, N));
    auto cAcc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
        if (cAcc.is_valid_element(i)) cAcc[i] = 0.0f;
    }

    threadgroup float rowSumA[BM];
    for (int g = 0; g < nGroups; ++g) {
        if (g > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        const int k = g << 5;
        compute_row_sum_a<BM>(A, rowSumA, m0, M, K, k, simd_id, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sA = tA.slice(k, m0);
        auto sW = tW.slice(k, n0);
        auto cTmp = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
        op.run(sA, sW, cTmp);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
            if (!cAcc.is_valid_element(i)) continue;
            auto idx = cAcc.get_multidimensional_index(i);
            int n = n0 + (int)idx[0];
            int ml = (int)idx[1];
            if (n < N) {
                half2 sm = ScaleMin[ulong(n) * ulong(nGroups) + ulong(g)];
                cAcc[i] = fma(cTmp[i], float(sm.x), fma(rowSumA[ml], float(sm.y), cAcc[i]));
            }
        }
    }
    store_qmm_epilogue(cAcc, Resid, Out, m0, n0, M, N, p.addResidual != 0u);
}

template [[host_name("qmm_uint4_g32_nax")]]      kernel void qmm_uint4_g32_nax_impl<64>(device half*, device uint8_t*, const device half2*, const device half*, device half*, constant QmmParams&, uint2, uint, uint);
template [[host_name("qmm_uint4_g32_nax_m128")]] kernel void qmm_uint4_g32_nax_impl<128>(device half*, device uint8_t*, const device half2*, const device half*, device half*, constant QmmParams&, uint2, uint, uint);

template <int BM>
kernel void qmm_swiglu_int8_g32_nax_impl(
    device half* A [[buffer(0)]],
    device int8_t* Wg [[buffer(1)]],
    const device half* Sg [[buffer(2)]],
    device int8_t* Wu [[buffer(3)]],
    const device half* Su [[buffer(4)]],
    device half* Out [[buffer(5)]],
    constant QmmParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    const int M = (int)p.M;
    const int N = (int)p.N;
    const int K = (int)p.K;
    const int nGroups = K >> 5;
    const int m0 = (int)tgid.y * BM;
    const int n0 = (int)tgid.x * 64;
    if (m0 >= M || n0 >= N) return;

    constexpr auto desc = matmul2d_descriptor(
        BM, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tWg(Wg, dextents<int32_t, 2>(K, N));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tWu(Wu, dextents<int32_t, 2>(K, N));
    auto cGate = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tWg), float>();
    auto cUp   = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tWu), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
        if (cGate.is_valid_element(i)) { cGate[i] = 0.0f; cUp[i] = 0.0f; }
    }

    for (int g = 0; g < nGroups; ++g) {
        auto sA = tA.slice(g << 5, m0);
        auto sWg = tWg.slice(g << 5, n0);
        auto sWu = tWu.slice(g << 5, n0);
        auto cTmp = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tWg), float>();
        op.run(sA, sWg, cTmp);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
            if (!cGate.is_valid_element(i)) continue;
            auto idx = cGate.get_multidimensional_index(i);
            int n = n0 + (int)idx[0];
            if (n < N) {
                cGate[i] = fma(cTmp[i], float(Sg[ulong(n) * ulong(nGroups) + ulong(g)]), cGate[i]);
            }
        }
        op.run(sA, sWu, cTmp);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cUp.get_capacity(); ++i) {
            if (!cUp.is_valid_element(i)) continue;
            auto idx = cUp.get_multidimensional_index(i);
            int n = n0 + (int)idx[0];
            if (n < N) {
                cUp[i] = fma(cTmp[i], float(Su[ulong(n) * ulong(nGroups) + ulong(g)]), cUp[i]);
            }
        }
    }
    store_swiglu_epilogue(cGate, cUp, Out, m0, n0, M, N);
}

template [[host_name("qmm_swiglu_int8_g32_nax")]]      kernel void qmm_swiglu_int8_g32_nax_impl<64>(device half*, device int8_t*, const device half*, device int8_t*, const device half*, device half*, constant QmmParams&, uint2);
template [[host_name("qmm_swiglu_int8_g32_nax_m128")]] kernel void qmm_swiglu_int8_g32_nax_impl<128>(device half*, device int8_t*, const device half*, device int8_t*, const device half*, device half*, constant QmmParams&, uint2);

template <int BM>
kernel void qmm_swiglu_uint4_g32_nax_impl(
    device half* A [[buffer(0)]],
    device uint8_t* Wg [[buffer(1)]],
    const device half2* Sg [[buffer(2)]],
    device uint8_t* Wu [[buffer(3)]],
    const device half2* Su [[buffer(4)]],
    device half* Out [[buffer(5)]],
    constant QmmParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int M = (int)p.M;
    const int N = (int)p.N;
    const int K = (int)p.K;
    const int nGroups = K >> 5;
    const int m0 = (int)tgid.y * BM;
    const int n0 = (int)tgid.x * 64;
    if (m0 >= M || n0 >= N) return;

    constexpr auto desc = matmul2d_descriptor(
        BM, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(K, M));
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tWg(Wg, dextents<int32_t, 2>(K, N));
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tWu(Wu, dextents<int32_t, 2>(K, N));
    auto cGate = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tWg), float>();
    auto cUp   = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tWu), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
        if (cGate.is_valid_element(i)) { cGate[i] = 0.0f; cUp[i] = 0.0f; }
    }

    threadgroup float rowSumA[BM];
    for (int g = 0; g < nGroups; ++g) {
        if (g > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        const int k = g << 5;
        compute_row_sum_a<BM>(A, rowSumA, m0, M, K, k, simd_id, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sA = tA.slice(k, m0);
        auto sWg = tWg.slice(k, n0);
        auto sWu = tWu.slice(k, n0);
        auto cTmp = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tWg), float>();
        op.run(sA, sWg, cTmp);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cGate.get_capacity(); ++i) {
            if (!cGate.is_valid_element(i)) continue;
            auto idx = cGate.get_multidimensional_index(i);
            int n = n0 + (int)idx[0];
            int ml = (int)idx[1];
            if (n < N) {
                half2 smg = Sg[ulong(n) * ulong(nGroups) + ulong(g)];
                cGate[i] = fma(cTmp[i], float(smg.x), fma(rowSumA[ml], float(smg.y), cGate[i]));
            }
        }
        op.run(sA, sWu, cTmp);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cUp.get_capacity(); ++i) {
            if (!cUp.is_valid_element(i)) continue;
            auto idx = cUp.get_multidimensional_index(i);
            int n = n0 + (int)idx[0];
            int ml = (int)idx[1];
            if (n < N) {
                half2 smu = Su[ulong(n) * ulong(nGroups) + ulong(g)];
                cUp[i] = fma(cTmp[i], float(smu.x), fma(rowSumA[ml], float(smu.y), cUp[i]));
            }
        }
    }
    store_swiglu_epilogue(cGate, cUp, Out, m0, n0, M, N);
}

template [[host_name("qmm_swiglu_uint4_g32_nax")]]      kernel void qmm_swiglu_uint4_g32_nax_impl<64>(device half*, device uint8_t*, const device half2*, device uint8_t*, const device half2*, device half*, constant QmmParams&, uint2, uint, uint);
template [[host_name("qmm_swiglu_uint4_g32_nax_m128")]] kernel void qmm_swiglu_uint4_g32_nax_impl<128>(device half*, device uint8_t*, const device half2*, device uint8_t*, const device half2*, device half*, constant QmmParams&, uint2, uint, uint);

// ============================================================================
// 5. Bandwidth-Saturated Vectorized Decode GEMV (`M = 1..8`, ~480 GB/s on M4 Max!)
//    Each SIMD-group (32 lanes) processes 2 output rows & 8 groups (256 weights) per iteration!
//    Grid: (ceil(N/8), M, 1), threadgroup: (128, 1, 1) (4 SIMD-groups x 2 rows = 8 rows/TG)
// ============================================================================
kernel void qmv_int8_g32(
    const device half* A [[buffer(0)]],
    const device int8_t* Wq [[buffer(1)]],
    const device half* Scales [[buffer(2)]],
    const device half* Resid [[buffer(3)]],
    device half* Out [[buffer(4)]],
    constant QmmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row0 = tgid.x * 8u + simd_id * 2u;
    const uint m = tgid.y;
    if (row0 >= p.N || m >= p.M) return;
    const bool hasRow1 = (row0 + 1u < p.N);

    const uint K = p.K;
    const uint nGroups = K >> 5;
    const uint gOff = lane >> 2;
    const uint cOff = (lane & 3u) << 3;

    const device half* xRow = A + ulong(m) * ulong(K);
    const device int8_t* w0 = Wq + ulong(row0) * ulong(K);
    const device half* s0 = Scales + ulong(row0) * ulong(nGroups);
    const device int8_t* w1 = hasRow1 ? (Wq + ulong(row0 + 1u) * ulong(K)) : w0;
    const device half* s1 = hasRow1 ? (Scales + ulong(row0 + 1u) * ulong(nGroups)) : s0;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint g = gOff; g < nGroups; g += 8u) {
        uint k = (g << 5) + cOff;
        const device half4* xp = reinterpret_cast<const device half4*>(xRow + k);
        float4 x0 = float4(xp[0]);
        float4 x1 = float4(xp[1]);

        float sc0 = float(s0[g]);
        const device char4* q0p = reinterpret_cast<const device char4*>(w0 + k);
        acc0 += (dot(x0, float4(q0p[0])) + dot(x1, float4(q0p[1]))) * sc0;

        if (hasRow1) {
            float sc1 = float(s1[g]);
            const device char4* q1p = reinterpret_cast<const device char4*>(w1 + k);
            acc1 += (dot(x0, float4(q1p[0])) + dot(x1, float4(q1p[1]))) * sc1;
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0u) {
        ulong outBase = ulong(m) * ulong(p.N) + ulong(row0);
        if (p.addResidual != 0u) acc0 += float(Resid[outBase]);
        Out[outBase] = half(acc0);
        if (hasRow1) {
            if (p.addResidual != 0u) acc1 += float(Resid[outBase + 1ul]);
            Out[outBase + 1ul] = half(acc1);
        }
    }
}

kernel void qmv_uint4_g32(
    const device half* A [[buffer(0)]],
    const device uint8_t* Wq [[buffer(1)]],
    const device half2* ScaleMin [[buffer(2)]],
    const device half* Resid [[buffer(3)]],
    device half* Out [[buffer(4)]],
    constant QmmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row0 = tgid.x * 8u + simd_id * 2u;
    const uint m = tgid.y;
    if (row0 >= p.N || m >= p.M) return;
    const bool hasRow1 = (row0 + 1u < p.N);

    const uint K = p.K;
    const uint nGroups = K >> 5;
    const uint K2 = K >> 1;
    const uint gOff = lane >> 2;
    const uint cOff = (lane & 3u) << 3;

    const device half* xRow = A + ulong(m) * ulong(K);
    const device uint8_t* w0 = Wq + ulong(row0) * ulong(K2);
    const device half2* s0 = ScaleMin + ulong(row0) * ulong(nGroups);
    const device uint8_t* w1 = hasRow1 ? (Wq + ulong(row0 + 1u) * ulong(K2)) : w0;
    const device half2* s1 = hasRow1 ? (ScaleMin + ulong(row0 + 1u) * ulong(nGroups)) : s0;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint g = gOff; g < nGroups; g += 8u) {
        uint k = (g << 5) + cOff;
        const device half4* xp = reinterpret_cast<const device half4*>(xRow + k);
        float4 x0 = float4(xp[0]);
        float4 x1 = float4(xp[1]);
        float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);

        half2 sm0 = s0[g];
        uint32_t pk0 = *reinterpret_cast<const device uint32_t*>(w0 + (k >> 1));
        float4 q0a = float4(float(pk0 & 0xFu), float((pk0 >> 4) & 0xFu), float((pk0 >> 8) & 0xFu), float((pk0 >> 12) & 0xFu));
        float4 q0b = float4(float((pk0 >> 16) & 0xFu), float((pk0 >> 20) & 0xFu), float((pk0 >> 24) & 0xFu), float((pk0 >> 28) & 0xFu));
        acc0 += fma(dot(x0, q0a) + dot(x1, q0b), float(sm0.x), xsum * float(sm0.y));

        if (hasRow1) {
            half2 sm1 = s1[g];
            uint32_t pk1 = *reinterpret_cast<const device uint32_t*>(w1 + (k >> 1));
            float4 q1a = float4(float(pk1 & 0xFu), float((pk1 >> 4) & 0xFu), float((pk1 >> 8) & 0xFu), float((pk1 >> 12) & 0xFu));
            float4 q1b = float4(float((pk1 >> 16) & 0xFu), float((pk1 >> 20) & 0xFu), float((pk1 >> 24) & 0xFu), float((pk1 >> 28) & 0xFu));
            acc1 += fma(dot(x0, q1a) + dot(x1, q1b), float(sm1.x), xsum * float(sm1.y));
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0u) {
        ulong outBase = ulong(m) * ulong(p.N) + ulong(row0);
        if (p.addResidual != 0u) acc0 += float(Resid[outBase]);
        Out[outBase] = half(acc0);
        if (hasRow1) {
            if (p.addResidual != 0u) acc1 += float(Resid[outBase + 1ul]);
            Out[outBase + 1ul] = half(acc1);
        }
    }
}

kernel void qmv_swiglu_int8_g32(
    const device half* A [[buffer(0)]],
    const device int8_t* Wg [[buffer(1)]],
    const device half* Sg [[buffer(2)]],
    const device int8_t* Wu [[buffer(3)]],
    const device half* Su [[buffer(4)]],
    device half* Out [[buffer(5)]],
    constant QmmParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tgid.x * 4u + simd_id;
    const uint m = tgid.y;
    if (row >= p.N || m >= p.M) return;

    const uint K = p.K;
    const uint nGroups = K >> 5;
    const uint gOff = lane >> 2;
    const uint cOff = (lane & 3u) << 3;
    const device half* xRow = A + ulong(m) * ulong(K);
    const device int8_t* wgRow = Wg + ulong(row) * ulong(K);
    const device half* sgRow = Sg + ulong(row) * ulong(nGroups);
    const device int8_t* wuRow = Wu + ulong(row) * ulong(K);
    const device half* suRow = Su + ulong(row) * ulong(nGroups);

    float accG = 0.0f, accU = 0.0f;
    for (uint g = gOff; g < nGroups; g += 8u) {
        uint k = (g << 5) + cOff;
        const device half4* xp = reinterpret_cast<const device half4*>(xRow + k);
        float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
        const device char4* qpG = reinterpret_cast<const device char4*>(wgRow + k);
        const device char4* qpU = reinterpret_cast<const device char4*>(wuRow + k);
        accG += (dot(x0, float4(qpG[0])) + dot(x1, float4(qpG[1]))) * float(sgRow[g]);
        accU += (dot(x0, float4(qpU[0])) + dot(x1, float4(qpU[1]))) * float(suRow[g]);
    }
    accG = simd_sum(accG);
    accU = simd_sum(accU);
    if (lane == 0u) {
        Out[ulong(m) * ulong(p.N) + ulong(row)] = half(silu_f(accG) * accU);
    }
}

kernel void qmv_swiglu_uint4_g32(
    const device half* A [[buffer(0)]],
    const device uint8_t* Wg [[buffer(1)]],
    const device half2* Sg [[buffer(2)]],
    const device uint8_t* Wu [[buffer(3)]],
    const device half2* Su [[buffer(4)]],
    device half* Out [[buffer(5)]],
    constant QmmParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tgid.x * 4u + simd_id;
    const uint m = tgid.y;
    if (row >= p.N || m >= p.M) return;

    const uint K = p.K;
    const uint nGroups = K >> 5;
    const uint K2 = K >> 1;
    const uint gOff = lane >> 2;
    const uint cOff = (lane & 3u) << 3;
    const device half* xRow = A + ulong(m) * ulong(K);
    const device uint8_t* wgRow = Wg + ulong(row) * ulong(K2);
    const device half2* sgRow = Sg + ulong(row) * ulong(nGroups);
    const device uint8_t* wuRow = Wu + ulong(row) * ulong(K2);
    const device half2* suRow = Su + ulong(row) * ulong(nGroups);

    float accG = 0.0f, accU = 0.0f;
    for (uint g = gOff; g < nGroups; g += 8u) {
        uint k = (g << 5) + cOff;
        const device half4* xp = reinterpret_cast<const device half4*>(xRow + k);
        float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
        float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);

        half2 smG = sgRow[g];
        uint32_t pkG = *reinterpret_cast<const device uint32_t*>(wgRow + (k >> 1));
        float4 gA = float4(float(pkG & 0xFu), float((pkG >> 4) & 0xFu), float((pkG >> 8) & 0xFu), float((pkG >> 12) & 0xFu));
        float4 gB = float4(float((pkG >> 16) & 0xFu), float((pkG >> 20) & 0xFu), float((pkG >> 24) & 0xFu), float((pkG >> 28) & 0xFu));
        accG += fma(dot(x0, gA) + dot(x1, gB), float(smG.x), xsum * float(smG.y));

        half2 smU = suRow[g];
        uint32_t pkU = *reinterpret_cast<const device uint32_t*>(wuRow + (k >> 1));
        float4 uA = float4(float(pkU & 0xFu), float((pkU >> 4) & 0xFu), float((pkU >> 8) & 0xFu), float((pkU >> 12) & 0xFu));
        float4 uB = float4(float((pkU >> 16) & 0xFu), float((pkU >> 20) & 0xFu), float((pkU >> 24) & 0xFu), float((pkU >> 28) & 0xFu));
        accU += fma(dot(x0, uA) + dot(x1, uB), float(smU.x), xsum * float(smU.y));
    }
    accG = simd_sum(accG);
    accU = simd_sum(accU);
    if (lane == 0u) {
        Out[ulong(m) * ulong(p.N) + ulong(row)] = half(silu_f(accG) * accU);
    }
}

kernel void qmv_fp16(
    const device half* A [[buffer(0)]],
    const device half* W [[buffer(1)]],
    device float* OutFP32 [[buffer(2)]],
    device half* OutFP16 [[buffer(3)]],
    constant QmmParams& p [[buffer(4)]], // addResidual==1 -> write OutFP32, else OutFP16
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tgid.x * 4u + simd_id;
    const uint m = tgid.y;
    if (row >= p.N || m >= p.M) return;

    const uint K = p.K;
    const device half* xRow = A + ulong(m) * ulong(K);
    const device half* wRow = W + ulong(row) * ulong(K);
    const device half4* x4 = reinterpret_cast<const device half4*>(xRow);
    const device half4* w4 = reinterpret_cast<const device half4*>(wRow);
    const uint K4 = K >> 2;

    float acc = 0.0f;
    for (uint k4 = lane; k4 < K4; k4 += 32u) {
        acc += dot(float4(x4[k4]), float4(w4[k4]));
    }
    // Scalar tail when K % 4 != 0
    for (uint k = (K4 << 2) + lane; k < K; k += 32u) {
        acc += float(xRow[k]) * float(wRow[k]);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        ulong outIdx = ulong(m) * ulong(p.N) + ulong(row);
        if (p.addResidual != 0u) {
            OutFP32[outIdx] = acc;
        } else {
            OutFP16[outIdx] = half(acc);
        }
    }
}
