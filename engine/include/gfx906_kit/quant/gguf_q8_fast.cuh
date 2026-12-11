// gfx906_kit/quant/gguf_q8_fast.cuh - Fast wave64 Q8_1 quantizers and v4 superblock load/dot primitives for gfx906.
//
// Wave64 v4 load, q8v4_dot, and 4-lane q8_1_store8 idioms adapted in part from MIT-licensed
// G0ldd1/ruby-gfx906 (Copyright (c) 2026 G0ldd1).
#pragma once

#include "../core/math_intrinsics.h"
#include "../core/mem_loads.h"
#include "../core/wave32_on_64.h"
#include "gguf_blocks.h"

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace gfx906 {
namespace v4 {

static __device__ __forceinline__ float h2f_bits(uint32_t h) {
    return __half2float(__ushort_as_half(static_cast<uint16_t>(h)));
}

// Convert 4 packed unsigned 6-bit integers [0..63] in `q` to 4 packed signed int8 [-32..31] (q - 32) without borrow.
static __device__ __forceinline__ int q6_to_s8(uint32_t q) {
    const uint32_t m = (~q) & 0x20202020u;
    return static_cast<int>((q & 0x1F1F1F1Fu) | m | (m << 1) | (m << 2));
}

// Load quad `q` (4 dwords = 16 B) of a full v4 superblock for `lane` via nontemporal global load.
static __device__ __forceinline__ u32x4 load_quad(const uint8_t* sb, int q, int lane) {
    return nontemporal_load_u32x4(sb + static_cast<std::size_t>(q) * 1024u + static_cast<std::size_t>(lane) * 16u);
}

// Load quad `q` (4 dwords = 16 B) of a full v4 superblock for `lane` via L1/L2-cached global load.
static __device__ __forceinline__ u32x4 load_quad_cached(const uint8_t* sb, int q, int lane) {
    return global_load_u32x4(sb + static_cast<std::size_t>(q) * 1024u + static_cast<std::size_t>(lane) * 16u);
}

// Load a single word `w_idx` of a full v4 superblock (W total words) for `lane` via nontemporal global load.
// Use only for isolated tail words outside quads; inside a 4-word quad, prefer `load_word_cached` to keep
// sibling words in L1 instead of discarding 75% of every 64 B HBM cache line.
template <int W>
static __device__ __forceinline__ uint32_t load_word(const uint8_t* sb, int w_idx, int lane) {
    constexpr int Q = W >> 2;
    if (w_idx < (Q << 2)) {
        const int q = w_idx >> 2;
        const int c = w_idx & 3;
        return nontemporal_load_u32(sb + static_cast<std::size_t>(q) * 1024u +
                                    static_cast<std::size_t>(lane) * 16u + static_cast<std::size_t>(c) * 4u);
    }
    return nontemporal_load_u32(sb + static_cast<std::size_t>(Q) * 1024u +
                                static_cast<std::size_t>(w_idx - (Q << 2)) * 256u +
                                static_cast<std::size_t>(lane) * 4u);
}

// Load a single word `w_idx` of a full v4 superblock (W total words) for `lane` via L1/L2-cached global load.
// Preserves all 4 dwords of each lane's 16 B quad in L1 across sub-blocks and retains expert weights in L2
// across tiles in multi-token prefill/decode.
template <int W>
static __device__ __forceinline__ uint32_t load_word_cached(const uint8_t* sb, int w_idx, int lane) {
    constexpr int Q = W >> 2;
    if (w_idx < (Q << 2)) {
        const int q = w_idx >> 2;
        const int c = w_idx & 3;
        return global_load_u32(sb + static_cast<std::size_t>(q) * 1024u +
                               static_cast<std::size_t>(lane) * 16u + static_cast<std::size_t>(c) * 4u);
    }
    return global_load_u32(sb + static_cast<std::size_t>(Q) * 1024u +
                           static_cast<std::size_t>(w_idx - (Q << 2)) * 256u +
                           static_cast<std::size_t>(lane) * 4u);
}

// Load all W dwords of one full v4 superblock for `lane` using 1 KiB wave64 dwordx4 + 256 B dword loads.
template <int W>
static __device__ __forceinline__ void load_sb(const uint8_t* sb, int lane, uint32_t (&w)[W]) {
    constexpr int Q = W >> 2;
#pragma unroll
    for (int q = 0; q < Q; ++q) {
        const u32x4 v = load_quad(sb, q, lane);
        w[4 * q + 0] = v.x;
        w[4 * q + 1] = v.y;
        w[4 * q + 2] = v.z;
        w[4 * q + 3] = v.w;
    }
#pragma unroll
    for (int r = 4 * Q; r < W; ++r) {
        w[r] = nontemporal_load_u32(sb + static_cast<std::size_t>(Q) * 1024u +
                                    static_cast<std::size_t>(r - 4 * Q) * 256u +
                                    static_cast<std::size_t>(lane) * 4u);
    }
}

// Compile-time byte extraction from register-held superblock words.
template <int W>
static __device__ __forceinline__ uint32_t rd32(const uint32_t (&w)[W], int B) {
    return (B & 3) == 0 ? w[B >> 2] : alignbyte(w[(B >> 2) + 1], w[B >> 2], static_cast<unsigned int>(B & 3));
}

template <int W>
static __device__ __forceinline__ uint32_t rd8(const uint32_t (&w)[W], int B) {
    return (w[B >> 2] >> (8 * (B & 3))) & 0xFFu;
}

template <int W>
static __device__ __forceinline__ uint32_t rd16(const uint32_t (&w)[W], int B) {
    return (B & 3) == 3 ? (rd8(w, B) | (rd8(w, B + 1) << 8)) : ((w[B >> 2] >> (8 * (B & 3))) & 0xFFFFu);
}

// Coalesced wave64 byte-offset readers directly from a full v4 superblock (W dwords, 64 rows interleaved by lane).
// Uses L1/L2-cached global loads (`load_word_cached`) so the 4 sibling dwords in each 16 B lane quad stay hot in L1.
template <int W>
static __device__ __forceinline__ uint32_t v4_rd8(const uint8_t* sb, int B, int lane) {
    return (load_word_cached<W>(sb, B >> 2, lane) >> (8 * (B & 3))) & 0xFFu;
}

template <int W>
static __device__ __forceinline__ uint32_t v4_rd16(const uint8_t* sb, int B, int lane) {
    if ((B & 3) == 3) {
        return v4_rd8<W>(sb, B, lane) | (v4_rd8<W>(sb, B + 1, lane) << 8);
    }
    return (load_word_cached<W>(sb, B >> 2, lane) >> (8 * (B & 3))) & 0xFFFFu;
}

template <int W>
static __device__ __forceinline__ uint32_t v4_rd32(const uint8_t* sb, int B, int lane) {
    const uint32_t w0 = load_word_cached<W>(sb, B >> 2, lane);
    if ((B & 3) == 0) return w0;
    const uint32_t w1 = load_word_cached<W>(sb, (B >> 2) + 1, lane);
    return alignbyte(w1, w0, static_cast<unsigned int>(B & 3));
}

// Load one v4 Q8_0 superblock (2 GGUF Q8_0 blocks = 68 B = 17 dwords) for `lane`.
static __device__ __forceinline__ void q8v4_load(const uint8_t* sb, int lane, uint32_t (&w)[17]) {
    load_sb<17>(sb, lane, w);
}

// Accumulate dot product of one v4 Q8_0 superblock (64 weights) against 2 Q8_1 blocks (18 ints at `yb`).
// `YP` may be `const int*` (LDS/generic) or `ConstScalarPtr<int>` (SMEM uniform global).
template <typename YP>
static __device__ __forceinline__ void q8v4_dot(const uint32_t (&w)[17], YP yb, float& acc) {
    {
        const float dw = h2f_bits(w[0] & 0xFFFFu);
        const float dy = h2f_bits(static_cast<uint32_t>(yb[0]) & 0xFFFFu);
        int sumi = sdot4_zero(static_cast<int>(alignbyte(w[1], w[0], 2u)), yb[1]);
        sumi = sdot4(static_cast<int>(alignbyte(w[2], w[1], 2u)), yb[2], sumi);
        sumi = sdot4(static_cast<int>(alignbyte(w[3], w[2], 2u)), yb[3], sumi);
        sumi = sdot4(static_cast<int>(alignbyte(w[4], w[3], 2u)), yb[4], sumi);
        sumi = sdot4(static_cast<int>(alignbyte(w[5], w[4], 2u)), yb[5], sumi);
        sumi = sdot4(static_cast<int>(alignbyte(w[6], w[5], 2u)), yb[6], sumi);
        sumi = sdot4(static_cast<int>(alignbyte(w[7], w[6], 2u)), yb[7], sumi);
        sumi = sdot4(static_cast<int>(alignbyte(w[8], w[7], 2u)), yb[8], sumi);
        acc = fmaf(dw * dy, static_cast<float>(sumi), acc);
    }
    {
        const float dw = h2f_bits(w[8] >> 16);
        const float dy = h2f_bits(static_cast<uint32_t>(yb[9]) & 0xFFFFu);
        int sumi = sdot4_zero(static_cast<int>(w[9]), yb[10]);
        sumi = sdot4(static_cast<int>(w[10]), yb[11], sumi);
        sumi = sdot4(static_cast<int>(w[11]), yb[12], sumi);
        sumi = sdot4(static_cast<int>(w[12]), yb[13], sumi);
        sumi = sdot4(static_cast<int>(w[13]), yb[14], sumi);
        sumi = sdot4(static_cast<int>(w[14]), yb[15], sumi);
        sumi = sdot4(static_cast<int>(w[15]), yb[16], sumi);
        sumi = sdot4(static_cast<int>(w[16]), yb[17], sumi);
        acc = fmaf(dw * dy, static_cast<float>(sumi), acc);
    }
}

// Fast 4-lane Q8_1 quantizer: each thread supplies 8 consecutive floats `y[0..7]` at element offset `8 * group_idx`.
// Every 4 consecutive lanes (`group_idx % 4 == 0..3`) collaboratively quantize one 32-element Q8_1 block using
// only 2+2 DPP quad_perm shuffles (zero LDS, zero ds_bpermute).
static __device__ __forceinline__ void q8_1_store8(const float (&y)[8], gguf::Q81Block* __restrict__ row,
                                                   int group_idx) {
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) amax = fmaxf(amax, fabsf(y[k]));
    amax = fmaxf(amax, xor_f32<1>(amax));
    amax = fmaxf(amax, xor_f32<2>(amax));
    const float d = amax / 127.0f;
    const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
    uint32_t pk[2] = {0u, 0u};
    int sum = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int qi = amax > 0.0f ? static_cast<int>(roundf(y[k] * inv_d)) : 0;
        const int8_t q = static_cast<int8_t>(qi < -127 ? -127 : (qi > 127 ? 127 : qi));
        sum += q;
        pk[k >> 2] |= static_cast<uint32_t>(static_cast<uint8_t>(q)) << (8 * (k & 3));
    }
    sum += xor_i32<1>(sum);
    sum += xor_i32<2>(sum);
    gguf::Q81Block* blk = row + (group_idx >> 2);
    uint32_t* qw = reinterpret_cast<uint32_t*>(blk->qs) + (group_idx & 3) * 2;
    qw[0] = pk[0];
    qw[1] = pk[1];
    if ((group_idx & 3) == 0) {
        blk->ds = __floats2half2_rn(d, d * static_cast<float>(sum));
    }
}

// Fast 32-lane DPP Q8_1 quantizer: every 32 contiguous lanes quantize one Q8_1 block (all 32 lanes must be active).
static __device__ __forceinline__ void q8_1_store_dpp(float v, gguf::Q81Block* __restrict__ row, int elem_idx) {
    const float amax = wave32_max_dpp(fabsf(v));
    const float d = amax / 127.0f;
    const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
    const int qi = amax > 0.0f ? static_cast<int>(roundf(v * inv_d)) : 0;
    const int8_t q = static_cast<int8_t>(qi < -127 ? -127 : (qi > 127 ? 127 : qi));
    const int sum = wave32_sum_i32_dpp(static_cast<int>(q));
    gguf::Q81Block* blk = row + (elem_idx >> 5);
    blk->qs[elem_idx & 31] = q;
    if ((elem_idx & 31) == 0) {
        blk->ds = __floats2half2_rn(d, d * static_cast<float>(sum));
    }
}

}  // namespace v4
}  // namespace gfx906

#endif  // __HIPCC__ || __HIP_PLATFORM_AMD__
