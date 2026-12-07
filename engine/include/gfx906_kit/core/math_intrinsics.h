// gfx906_kit/core/math_intrinsics.h - Native MI50 (gfx906) dot-product, permute, funnel-shift, and FP16 bit-packers.
#pragma once

#include <cstdint>

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace gfx906 {

// ---- Native INT8 4-way dot product (v_dot4_i32_i8, 53.6 TOPS on MI50) ----------------------------------
static __device__ __forceinline__ int sdot4(int a, int b, int c) {
#if (defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx942__) || \
     defined(__GFX11__) || defined(__GFX12__)) && __has_builtin(__builtin_amdgcn_sdot4)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    const int8_t* va = reinterpret_cast<const int8_t*>(&a);
    const int8_t* vb = reinterpret_cast<const int8_t*>(&b);
    return c + va[0] * vb[0] + va[1] * vb[1] + va[2] * vb[2] + va[3] * vb[3];
#endif
}

// 3-operand zero-initialized signed INT8 4-way dot (v_dot4_i32_i8 %0, %1, %2, 0).
// Avoids an extra v_mov 0 + v_dot4c pair at the start of every INT8 accumulation chain on gfx906/gfx103x.
static __device__ __forceinline__ int sdot4_zero(int a, int b) {
#if defined(__gfx906__) || defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    int r;
    asm("v_dot4_i32_i8 %0, %1, %2, 0" : "=v"(r) : "v"(a), "v"(b));
    return r;
#else
    return sdot4(a, b, 0);
#endif
}

// ---- Native FP16 x FP16 -> FP32 2-way dot product (v_dot2_f32_f16, 26.8 TFLOPS, zero FP16 acc overflow)
typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));

static __device__ __forceinline__ float fdot2(unsigned int a, unsigned int b, float c) {
#if (defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx942__) || \
     defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__)) && __has_builtin(__builtin_amdgcn_fdot2)
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, a), __builtin_bit_cast(f16x2, b), c, false);
#else
    const float2 fa = __half22float2(__builtin_bit_cast(__half2, a));
    const float2 fb = __half22float2(__builtin_bit_cast(__half2, b));
    return fmaf(fa.x, fb.x, fmaf(fa.y, fb.y, c));
#endif
}

static __device__ __forceinline__ float fdot2_h2(__half2 a, __half2 b, float c) {
    return fdot2(__builtin_bit_cast(unsigned int, a), __builtin_bit_cast(unsigned int, b), c);
}

// ---- Byte-aligned 64->32 funnel shift (v_alignbyte_b32) ------------------------------------------------
// Returns (((uint64_t)hi << 32) | lo) >> ((byte_ofs & 3) * 8).
// Note: alignbyte(b, a, 2) equals CUDA __funnelshift_r(a, b, 16).
static __device__ __forceinline__ unsigned int alignbyte(unsigned int hi, unsigned int lo,
                                                         unsigned int byte_ofs) {
#if __has_builtin(__builtin_amdgcn_alignbyte)
    return __builtin_amdgcn_alignbyte(hi, lo, byte_ofs);
#else
    const unsigned int sh = (byte_ofs & 3u) * 8u;
    return sh == 0u ? lo : ((lo >> sh) | (hi << (32u - sh)));
#endif
}

// ---- Direct v_perm_b32 byte permute & 3-op 16-entry LUT decoders ---------------------------------------
// Matches CUDA __byte_perm(x, y, s) in 1 instruction (HIP's built-in __byte_perm spills to scratch memory).
static __device__ __forceinline__ unsigned int byte_perm(unsigned int x, unsigned int y, unsigned int s) {
    const unsigned int sel = (s & 0x7u) | ((s & 0x70u) << 4) | ((s & 0x700u) << 8) | ((s & 0x7000u) << 12);
    return __builtin_amdgcn_perm(y, x, sel);
}

// 3-op v_perm_b32 lookup of 4 4-bit indices (in bytes 0..3 of `idx4`) through a 16-byte table {t0, t1, t2, t3}.
static __device__ __forceinline__ uint32_t table16_perm(uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
                                                        uint32_t idx4) {
    const uint32_t p = idx4 & 0x07070707u;
    const uint32_t a = __builtin_amdgcn_perm(t1, t0, p);
    const uint32_t b = __builtin_amdgcn_perm(t3, t2, p);
    return __builtin_amdgcn_perm(b, a, ((idx4 >> 1) & 0x04040404u) | 0x03020100u);
}

// 6-op v_perm_b32 lookup of 8 packed 4-bit nibbles in `q4` (low nibbles -> lo, high nibbles -> hi).
static __device__ __forceinline__ void table16_perm_pair(uint32_t q4, const uint32_t (&t)[4],
                                                         uint32_t& lo, uint32_t& hi) {
    lo = table16_perm(t[0], t[1], t[2], t[3], q4 & 0x0F0F0F0Fu);
    hi = table16_perm(t[0], t[1], t[2], t[3], (q4 >> 4) & 0x0F0F0F0Fu);
}

// 3-op v_perm_b32 lookup for GGUF kvalues_iq4nl[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113}.
static __device__ __forceinline__ int iq4nl_lut4(uint32_t nibs) {
    constexpr uint32_t T0 = 0xBFAD9881u;   // {-127, -104, -83, -65}
    constexpr uint32_t T1 = 0xF6EADDCFu;   // {-49, -35, -22, -10}
    constexpr uint32_t T2 = 0x26190D01u;   // {1, 13, 25, 38}
    constexpr uint32_t T3 = 0x71594535u;   // {53, 69, 89, 113}
    return static_cast<int>(table16_perm(T0, T1, T2, T3, nibs & 0x0F0F0F0Fu));
}

// ---- IEEE-754 FP16 bit-packing helpers (feed fdot2 directly without int->float instructions) -----------
// Converts two 4-bit unsigned nibbles in low bytes of each 16-bit half (`pair_lo16`) to exact FP16 (q - 8) in [-8..+7].
static __device__ __forceinline__ uint32_t u4_pair_to_h2u(uint32_t pair_lo16) {
    const uint32_t bits = pair_lo16 | 0x64006400u;
    const __half2 h = __hsub2(__builtin_bit_cast(__half2, bits), __float2half2_rn(1032.0f));
    return __builtin_bit_cast(uint32_t, h);
}

// Converts two XOR-0x80-biased int8 values in low bytes of each 16-bit half to exact FP16 (x / 128.0) in [-1..+1).
static __device__ __forceinline__ uint32_t s8_pair_to_h2u_div128(uint32_t pair_lo16) {
    const uint32_t bits = pair_lo16 | 0x48004800u;
    const __half2 h = __hsub2(__builtin_bit_cast(__half2, bits), __float2half2_rn(9.0f));
    return __builtin_bit_cast(uint32_t, h);
}

}  // namespace gfx906

#endif  // __HIPCC__ || __HIP_PLATFORM_AMD__
