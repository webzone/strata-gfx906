// gfx906_kit/core/wave32_on_64.h - Logical 32-lane warp primitives on physical wave64 (zero lane-32 crossing).
// Define GFX906_KIT_NO_DPP before including to fall back to __shfl_xor(..., 32) for A/B verification.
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

}  // namespace gfx906

#endif  // __HIPCC__ || __HIP_PLATFORM_AMD__
