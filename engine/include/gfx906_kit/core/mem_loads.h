// gfx906_kit/core/mem_loads.h - GCN5 explicit address-space loads, nontemporal vectors, and coalesced Q8_0 loaders.
//
// Explicit address_space(1)/(4) and nontemporal load idioms adapted in part from MIT-licensed
// G0ldd1/ruby-gfx906 (Copyright (c) 2026 G0ldd1).
#pragma once

#include <cstdint>

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include "math_intrinsics.h"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace gfx906 {

// Explicit AMDGCN address-space pointers:
//   address_space(1): global HBM memory (tracks vmcnt independently of LDS lgkmcnt)
//   address_space(4): constant/scalar memory (routes wave-uniform loads through SMEM -> SGPRs)
template <typename T>
using GlobalPtr = const T __attribute__((address_space(1))) *;

template <typename T>
using GlobalMutPtr = T __attribute__((address_space(1))) *;

template <typename T>
using ConstScalarPtr = const T __attribute__((address_space(4))) *;

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

// Explicit address-space casts (C-style cast lowers to LLVM addrspacecast in AMDGPU Clang).
template <typename T>
static __device__ __forceinline__ GlobalPtr<T> as_global_ptr(const void* ptr) {
    return (GlobalPtr<T>)(ptr);
}

template <typename T>
static __device__ __forceinline__ ConstScalarPtr<T> as_const_scalar_ptr(const void* ptr) {
    return (ConstScalarPtr<T>)(ptr);
}

// Nontemporal 128-bit and 32-bit global loads (single-use weights bypass L2 cache).
static __device__ __forceinline__ u32x4 nontemporal_load_u32x4(const void* ptr) {
    return __builtin_nontemporal_load(as_global_ptr<u32x4>(ptr));
}

static __device__ __forceinline__ uint32_t nontemporal_load_u32(const void* ptr) {
    return __builtin_nontemporal_load(as_global_ptr<uint32_t>(ptr));
}

static __device__ __forceinline__ float nontemporal_load_f32(const void* ptr) {
    return __builtin_nontemporal_load(as_global_ptr<float>(ptr));
}

// Cached global loads via explicit address_space(1) (GLC=0, SLC=0; retains L1/L2 reuse without flat lgkmcnt).
static __device__ __forceinline__ u32x4 global_load_u32x4(const void* ptr) {
    return *as_global_ptr<u32x4>(ptr);
}

static __device__ __forceinline__ uint32_t global_load_u32(const void* ptr) {
    return *as_global_ptr<uint32_t>(ptr);
}

// Hoist a wave-uniform pointer into SGPRs via readfirstlane so LLVM emits SADDR scalar-base global loads.
template <typename T>
static __device__ __forceinline__ const T* uniform_ptr(const T* p) {
    const uint64_t v = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
    const uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(v & 0xFFFFFFFFu)));
    const uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(v >> 32)));
    return reinterpret_cast<const T*>(static_cast<uintptr_t>((static_cast<uint64_t>(hi) << 32) | lo));
}

// Invalidate CU L1 vector cache after a cross-CU persistent grid barrier.
static __device__ __forceinline__ void buffer_wbinvl1() {
#if __has_builtin(__builtin_amdgcn_buffer_wbinvl1)
    __builtin_amdgcn_buffer_wbinvl1();
#else
    __threadfence();
#endif
}

// Low-contention sleep instruction for spin-wait grid barriers.
static __device__ __forceinline__ void s_sleep_1() {
#if __has_builtin(__builtin_amdgcn_s_sleep)
    __builtin_amdgcn_s_sleep(1);
#endif
}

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
