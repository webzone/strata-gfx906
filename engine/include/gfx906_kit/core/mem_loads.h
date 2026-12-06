// gfx906_kit/core/mem_loads.h - GCN5 2-byte-aligned 32-bit loads and coalesced Q8_0 warp loaders.
#pragma once

#include <cstdint>

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include "math_intrinsics.h"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace gfx906 {

// GCN5 2-byte-aligned 32-bit global/LDS loads (for 18B / 34B / 136B / 210B quantized blocks).
typedef uint32_t u32_a2 __attribute__((aligned(2)));

static __device__ __forceinline__ uint32_t ld32_a2(const void* p) {
    return *reinterpret_cast<const u32_a2*>(p);
}

static __device__ __forceinline__ uint16_t ld16_a2(const void* p) {
    return *reinterpret_cast<const uint16_t*>(p);
}

// Coalesced 32-bit Q8_0 (34 B/block) loader for 32 logical lanes reading 4 contiguous blocks (136 B = 34 u32).
// Precondition: `row4` is 4-byte aligned and `lane` is in [0, 31].
static __device__ __forceinline__ void q8_warp_load4(const uint8_t* row4, int lane, float& d_out, uint32_t& q_out) {
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(row4);
    const uint32_t w0 = __ldg(p32 + lane);
    const uint32_t w1 = lane < 2 ? __ldg(p32 + 32 + lane) : 0u;
    const int bl = lane >> 3, sub = lane & 7;
    const uint32_t dw = __shfl(w0, (bl * 17) >> 1, 32);
    const uint16_t dh = static_cast<uint16_t>((bl & 1) ? (dw >> 16) : (dw & 0xFFFFu));
    d_out = __half2float(__ushort_as_half(dh));
    const int wi = ((bl * 17 + 1) >> 1) + sub;
    const uint32_t a = __shfl(w0, wi & 31, 32);
    const uint32_t b = __shfl(w0, (wi + 1) & 31, 32);
    const uint32_t c = __shfl(w1, sub & 1, 32);
    q_out = (bl & 1) ? (wi >= 32 ? c : a) : alignbyte(b, a, 2u);
}

// Coalesced 32-bit Q8_0 loader for 16 logical lanes (half of logical wave32) reading 2 contiguous blocks (68 B = 17 u32).
// Precondition: `row2` is 4-byte aligned and `lane` is in [0, 31].
static __device__ __forceinline__ void q8_hw_load2(const uint8_t* row2, int lane, float& d_out, uint32_t& q_out) {
    const int hl = lane & 15, hw_base = lane & 16;
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(row2);
    const uint32_t w0 = __ldg(p32 + hl);
    const uint32_t w1 = (hl == 0) ? __ldg(p32 + 16) : 0u;
    const int bl = hl >> 3, sub = hl & 7;
    const uint32_t dw = __shfl(w0, hw_base + (bl << 3), 32);
    const uint16_t dh = static_cast<uint16_t>(bl ? (dw >> 16) : (dw & 0xFFFFu));
    d_out = __half2float(__ushort_as_half(dh));
    const uint32_t a = __shfl(w0, hw_base + (((bl ? 9 : 0) + sub) & 15), 32);
    const uint32_t b = __shfl(w0, hw_base + ((sub + 1) & 15), 32);
    const uint32_t c = __shfl(w1, hw_base, 32);
    q_out = bl ? (sub == 7 ? c : a) : alignbyte(b, a, 2u);
}

}  // namespace gfx906

#endif  // __HIPCC__ || __HIP_PLATFORM_AMD__
