#ifndef H2O_METAL_SHADER_ABI_H
#define H2O_METAL_SHADER_ABI_H

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

typedef struct {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t epilogueMode;
} GemmParams;

typedef struct {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t addResidual;
} QmmParams;

typedef struct {
    uint32_t S;
    uint32_t useCache;
    uint32_t numChunks;
    uint32_t convStride;
} GdnParams;

typedef struct {
    uint32_t S;
    uint32_t kvLen;
    uint32_t kvStride;
    uint32_t cacheOffset;
    uint32_t isBidirectional;
    uint32_t lastTokenOnly;
    float rmsEps;
    uint32_t splitK;
} AttnParams;

typedef struct {
    uint32_t N;
    uint32_t numHeads;
    uint32_t headDim;
} VitAttnParams;

typedef struct {
    uint32_t S;
    uint32_t H;
} EmbedParams;

typedef struct {
    uint32_t S;
    uint32_t H;
    uint32_t addDelta;
    int32_t tapIndex;
    uint32_t lastTokenOnly;
    float eps;
} RmsNormParams;

typedef struct {
    uint32_t N;
    uint32_t dim;
} VitPosParams;

typedef struct {
    uint32_t N;
    uint32_t dim;
    float eps;
} VitLNParams;

typedef struct {
    uint32_t inSize;
    uint32_t outSize;
    uint32_t otherDim;
    uint32_t ksize;
    uint32_t patchW;
    uint32_t patchH;
} BicubicPassParams;

#ifdef __METAL_VERSION__
static_assert(sizeof(GemmParams) == 16, "GemmParams ABI size mismatch");
static_assert(sizeof(QmmParams) == 16, "QmmParams ABI size mismatch");
static_assert(sizeof(GdnParams) == 16, "GdnParams ABI size mismatch");
static_assert(sizeof(AttnParams) == 32, "AttnParams ABI size mismatch");
static_assert(sizeof(VitAttnParams) == 12, "VitAttnParams ABI size mismatch");
static_assert(sizeof(EmbedParams) == 8, "EmbedParams ABI size mismatch");
static_assert(sizeof(RmsNormParams) == 24, "RmsNormParams ABI size mismatch");
static_assert(sizeof(VitPosParams) == 8, "VitPosParams ABI size mismatch");
static_assert(sizeof(VitLNParams) == 12, "VitLNParams ABI size mismatch");
static_assert(sizeof(BicubicPassParams) == 24, "BicubicPassParams ABI size mismatch");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(GemmParams) == 16, "GemmParams ABI size mismatch");
_Static_assert(sizeof(QmmParams) == 16, "QmmParams ABI size mismatch");
_Static_assert(sizeof(GdnParams) == 16, "GdnParams ABI size mismatch");
_Static_assert(sizeof(AttnParams) == 32, "AttnParams ABI size mismatch");
_Static_assert(sizeof(VitAttnParams) == 12, "VitAttnParams ABI size mismatch");
_Static_assert(sizeof(EmbedParams) == 8, "EmbedParams ABI size mismatch");
_Static_assert(sizeof(RmsNormParams) == 24, "RmsNormParams ABI size mismatch");
_Static_assert(sizeof(VitPosParams) == 8, "VitPosParams ABI size mismatch");
_Static_assert(sizeof(VitLNParams) == 12, "VitLNParams ABI size mismatch");
_Static_assert(sizeof(BicubicPassParams) == 24, "BicubicPassParams ABI size mismatch");
#endif

#endif
