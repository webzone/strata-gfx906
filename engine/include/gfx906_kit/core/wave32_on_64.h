// gfx906_kit/core/wave32_on_64.h - Logical 32-lane and physical 64-lane DPP/swizzle primitives on gfx906.
// Define GFX906_KIT_NO_DPP before including to fall back to __shfl_xor(..., 32/64) for A/B verification.
//
// Row-rotate / mirror DPP reduction idioms adapted in part from MIT-licensed G0ldd1/ruby-gfx906
// (Copyright (c) 2026 G0ldd1).
#pragma once

#include <cstdint>

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>

namespace gfx906 {

// 32-bit ballot scoped strictly to the caller's 32-lane half of a physical wave64.
static __device__ __forceinline__ unsigned int ballot32(int pred) {
    const unsigned long long b = __ballot(pred);
    return static_cast<unsigned int>(b >> (__lane_id() & 32u));
}

// Logical 32-lane XOR exchange on physical wave64:
//   O = 1, 2:       single-cycle VALU DPP quad_perm (0xB1 / 0x4E, zero LDS)
//   O = 4, 8, 16:   single ds_swizzle_b32 BitMode ((O << 10) | 0x1F), strictly within each 32-lane half
template <int O>
static __device__ __forceinline__ int xor_i32(int v) {
#if defined(__gfx906__) && !defined(GFX906_KIT_NO_DPP)
    if constexpr (O == 1) return __builtin_amdgcn_mov_dpp(v, 0xB1, 0xf, 0xf, true);
    else if constexpr (O == 2) return __builtin_amdgcn_mov_dpp(v, 0x4E, 0xf, 0xf, true);
    else if constexpr (O == 4 || O == 8 || O == 16) return __builtin_amdgcn_ds_swizzle(v, (O << 10) | 0x1F);
    else return __shfl_xor(v, O, 32);
#else
    return __shfl_xor(v, O, 32);
#endif
}

template <int O>
static __device__ __forceinline__ float xor_f32(float v) {
    return __int_as_float(xor_i32<O>(__float_as_int(v)));
}

// Logical sub-warp sum for W in {1, 2, 4, 8, 16, 32}; strictly inside each 32-lane half of physical wave64.
template <int W>
static __device__ __forceinline__ float subwarp_sum(float v) {
    static_assert(W == 1 || W == 2 || W == 4 || W == 8 || W == 16 || W == 32, "W must be power of two <= 32");
    if constexpr (W >= 32) v += xor_f32<16>(v);
    if constexpr (W >= 16) v += xor_f32<8>(v);
    if constexpr (W >= 8)  v += xor_f32<4>(v);
    if constexpr (W >= 4)  v += xor_f32<2>(v);
    if constexpr (W >= 2)  v += xor_f32<1>(v);
    return v;
}

static __device__ __forceinline__ float wave32_max(float v) {
    v = fmaxf(v, xor_f32<16>(v));
    v = fmaxf(v, xor_f32<8>(v));
    v = fmaxf(v, xor_f32<4>(v));
    v = fmaxf(v, xor_f32<2>(v));
    v = fmaxf(v, xor_f32<1>(v));
    return v;
}

// Order-free 32-lane DPP all-reduce (max / int32 sum) within each 32-lane half using 4 VALU DPP ops + 1 ds_swizzle.
static __device__ __forceinline__ float wave32_max_dpp(float v) {
#if defined(__gfx906__) && !defined(GFX906_KIT_NO_DPP)
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0xB1, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x4E, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x124, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x128, 0xf, 0xf, false)));
    return fmaxf(v, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401F)));
#else
    return wave32_max(v);
#endif
}

static __device__ __forceinline__ int wave32_sum_i32_dpp(int v) {
#if defined(__gfx906__) && !defined(GFX906_KIT_NO_DPP)
    v += __builtin_amdgcn_update_dpp(0, v, 0xB1, 0xf, 0xf, false);
    v += __builtin_amdgcn_update_dpp(0, v, 0x4E, 0xf, 0xf, false);
    v += __builtin_amdgcn_update_dpp(0, v, 0x124, 0xf, 0xf, false);
    v += __builtin_amdgcn_update_dpp(0, v, 0x128, 0xf, 0xf, false);
    return v + __builtin_amdgcn_ds_swizzle(v, 0x401F);
#else
    v += xor_i32<16>(v);
    v += xor_i32<8>(v);
    v += xor_i32<4>(v);
    v += xor_i32<2>(v);
    v += xor_i32<1>(v);
    return v;
#endif
}

// Physical 64-lane DPP + 4x readlane all-reduce (zero LDS, zero ds_bpermute chain).
static __device__ __forceinline__ float wave64_max_dpp(float v) {
#if defined(__gfx906__) && !defined(GFX906_KIT_NO_DPP)
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0xB1, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x4E, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x141, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x140, 0xf, 0xf, false)));
    const int vi = __float_as_int(v);
    const float r0 = __int_as_float(__builtin_amdgcn_readlane(vi, 0));
    const float r1 = __int_as_float(__builtin_amdgcn_readlane(vi, 16));
    const float r2 = __int_as_float(__builtin_amdgcn_readlane(vi, 32));
    const float r3 = __int_as_float(__builtin_amdgcn_readlane(vi, 48));
    return fmaxf(fmaxf(r0, r1), fmaxf(r2, r3));
#else
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 64));
    return v;
#endif
}

static __device__ __forceinline__ float wave64_sum_f32_dpp(float v) {
#if defined(__gfx906__) && !defined(GFX906_KIT_NO_DPP)
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0xB1, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x4E, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x141, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x140, 0xf, 0xf, false));
    const int vi = __float_as_int(v);
    const float r0 = __int_as_float(__builtin_amdgcn_readlane(vi, 0));
    const float r1 = __int_as_float(__builtin_amdgcn_readlane(vi, 16));
    const float r2 = __int_as_float(__builtin_amdgcn_readlane(vi, 32));
    const float r3 = __int_as_float(__builtin_amdgcn_readlane(vi, 48));
    return (r0 + r1) + (r2 + r3);
#else
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
    return v;
#endif
}

// Block-wide wave64 reductions; `sh` must hold at least `BS / 64` floats in shared memory.
template <int BS>
static __device__ __forceinline__ float block_sum_wave64(float v, float* sh) {
    static_assert((BS % 64) == 0 && BS >= 64, "BS must be a positive multiple of 64");
    constexpr int NW = BS / 64;
    v = wave64_sum_f32_dpp(v);
    if constexpr (NW == 1) return v;
    const int w = static_cast<int>(threadIdx.x) >> 6;
    const int l = static_cast<int>(threadIdx.x) & 63;
    if (l == 0) sh[w] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < NW; ++i) s += sh[i];
    return s;
}

template <int BS>
static __device__ __forceinline__ float block_max_wave64(float v, float* sh) {
    static_assert((BS % 64) == 0 && BS >= 64, "BS must be a positive multiple of 64");
    constexpr int NW = BS / 64;
    v = wave64_max_dpp(v);
    if constexpr (NW == 1) return v;
    const int w = static_cast<int>(threadIdx.x) >> 6;
    const int l = static_cast<int>(threadIdx.x) & 63;
    if (l == 0) sh[w] = v;
    __syncthreads();
    float m = sh[0];
#pragma unroll
    for (int i = 1; i < NW; ++i) m = fmaxf(m, sh[i]);
    return m;
}

}  // namespace gfx906

#endif  // __HIPCC__ || __HIP_PLATFORM_AMD__
