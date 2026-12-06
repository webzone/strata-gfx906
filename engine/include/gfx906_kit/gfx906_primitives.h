// gfx906_kit/gfx906_primitives.h - Standalone, engine-agnostic AMD Instinct MI50/MI60 (gfx906 / GCN5)
// hardware-primitive and quirk-mitigation header.
//
// Layer 1 (portable MI50 hardware kit): zero engine dependencies.
// Copy this directory into any HIP/ROCm project (llama.cpp, vLLM, SGLang, PyTorch extensions, Strata, etc.).
//
// Mitigates core MI50 (Vega 20, gfx906, physical wave64, 64 KiB LDS/CU) silicon & ROCm deficits:
//   - Native INT8 4-way dot (v_dot4_i32_i8 -> 53.6 TOPS) via __builtin_amdgcn_sdot4
//   - Native FP16->FP32 2-way dot (v_dot2_f32_f16 -> 26.8 TFLOPS, zero FP16 acc overflow) via __builtin_amdgcn_fdot2
//   - Direct v_perm_b32 byte permute & 3-op 16-entry LUT decode (avoids HIP __byte_perm scratch-memory spills)
//   - Single-cycle v_alignbyte_b32 funnel shift + GCN5 2-byte-aligned 32-bit global loads (u32_a2)
//   - Logical 32-lane warp reductions on physical wave64 without lane-32 crossing:
//       * O = 1, 2: single-cycle VALU DPP quad_perm (0xB1 / 0x4E, zero LDS)
//       * O = 4, 8, 16: single ds_swizzle_b32 BitMode ((O << 10) | 0x1F)
//       * 32-bit ballot: __ballot(p) >> (__lane_id() & 32u)
//   - IEEE-754 FP16 bit-packing helpers to feed fdot2 directly from u4 / s8 weights & activations
//   - Warp/half-warp coalesced 32-bit Q8_0 block loaders (1.06 u32 loads/lane + v_alignbyte_b32)
//
// Define GFX906_KIT_NO_DPP before including to fall back to __shfl_xor(..., 32) for A/B verification.
#pragma once

#include <cstdint>
#include <cstring>

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#endif

namespace gfx906 {

// Exact runtime architecture match for "gfx906" (including feature suffixes like "gfx906:sramecc+:xnack-").
// Safe to call from pure host C++ without HIP headers.
inline bool is_gfx906_arch(const char* gcn_arch_name) noexcept {
    if (gcn_arch_name == nullptr) return false;
    return std::strncmp(gcn_arch_name, "gfx906", 6) == 0 &&
           (gcn_arch_name[6] == '\0' || gcn_arch_name[6] == ':');
}

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)

// ---- GCN5 2-byte-aligned 32-bit global/LDS loads (for 18B / 34B / 136B / 210B quantized blocks) --------
typedef uint32_t u32_a2 __attribute__((aligned(2)));

static __device__ __forceinline__ uint32_t ld32_a2(const void* p) {
    return *reinterpret_cast<const u32_a2*>(p);
}

static __device__ __forceinline__ uint16_t ld16_a2(const void* p) {
    return *reinterpret_cast<const uint16_t*>(p);
}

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

// ---- Logical Wave32 primitives on Physical Wave64 (zero lane-32 crossing) ------------------------------
static __device__ __forceinline__ unsigned int ballot32(int pred) {
    const unsigned long long b = __ballot(pred);
    return static_cast<unsigned int>(b >> (__lane_id() & 32u));
}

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

// Logical sub-warp sum for W in {2, 4, 8, 16, 32}; strictly inside each 32-lane half of physical wave64.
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

// ---- Coalesced 32-bit Q8_0 (34 B/block) loaders using logical wave32 __shfl + v_alignbyte_b32 ----------
// 32 logical lanes read 4 contiguous Q8_0 blocks (136 B = 34 u32, 4-byte aligned) in 1.06 coalesced u32 loads/lane.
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

// 16 logical lanes (one half of a logical wave32) read 2 contiguous Q8_0 blocks (68 B = 17 u32, 4-byte aligned).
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

#endif  // __HIPCC__ || __HIP_PLATFORM_AMD__

}  // namespace gfx906
