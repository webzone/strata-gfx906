// gfx906_kit/quant/v4_mmvq.cuh - Wave64 1-lane-per-row v4 decode/verify MMVQ with SMEM scalar activations.
//
// Wave64 v4 matvec design, address_space(4) activation broadcast, waves_per_eu tuning, and runtime
// localSizeBytes spill splitting adapted in part from MIT-licensed G0ldd1/ruby-gfx906
// (Copyright (c) 2026 G0ldd1).
//
// Zero-spill streaming design:
//   - Q8_0 (17 dwords), Q4_0 / IQ4_NL (9 dwords) load full superblocks in registers.
//   - Q4_K (36 dwords), Q5_K (44 dwords), IQ4_XS (34 dwords), and Q6_K (105 dwords) stream sub-block
//     128-bit quads directly from v4 global memory, capping live weight registers at <= 32 VGPRs so
//     all 7 formats compile with 0 VGPR/SGPR spills on gfx906.
//   - multi_exact invariant: per-column arithmetic and split-K wave count depend only on (TYPE, N, K),
//     never on ncols, so every column of ncols in 2..8 is bit-identical to ncols == 1.
#pragma once

#include "../core/math_intrinsics.h"
#include "../core/mem_loads.h"
#include "gguf_blocks.h"
#include "gguf_q8_fast.cuh"
#include "v4_layout.h"

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace gfx906 {
namespace v4 {

namespace detail {

// Decode 12-byte Q4_K / Q5_K packed scale/min block from 3 dwords (words 1..3 of superblock quad 0).
static __device__ __forceinline__ void decode_k4_scales_u32(uint32_t w0, uint32_t w1, uint32_t w2,
                                                            int (&sc)[8], int (&mn)[8]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b0 = (w0 >> (8 * i)) & 0xFFu;
        const uint32_t b1 = (w1 >> (8 * i)) & 0xFFu;
        const uint32_t b2 = (w2 >> (8 * i)) & 0xFFu;
        sc[i]     = static_cast<int>(b0 & 63u);
        mn[i]     = static_cast<int>(b1 & 63u);
        sc[i + 4] = static_cast<int>((b2 & 15u) | ((b0 >> 6) << 4));
        mn[i + 4] = static_cast<int>((b2 >> 4)  | ((b1 >> 6) << 4));
    }
}

// Compute sum of 32 int8 activations in a Q8_1 block via 8x sdot4(0x01010101, ...).
static __device__ __forceinline__ int q8_1_sum32(ConstScalarPtr<int> yb) {
    int s = sdot4_zero(0x01010101, yb[1]);
    s = sdot4(0x01010101, yb[2], s);
    s = sdot4(0x01010101, yb[3], s);
    s = sdot4(0x01010101, yb[4], s);
    s = sdot4(0x01010101, yb[5], s);
    s = sdot4(0x01010101, yb[6], s);
    s = sdot4(0x01010101, yb[7], s);
    s = sdot4(0x01010101, yb[8], s);
    return s;
}

// Activation accessors: constant-stride columns (dense MMVQ / contiguous MoE down) or indirect token pointers (MoE gate/up).
struct StridedY {
    ConstScalarPtr<int> base;
    int64_t stride_i;
    __device__ __forceinline__ ConstScalarPtr<int> col(int t, int off_i = 0) const {
        return base + static_cast<int64_t>(t) * stride_i + off_i;
    }
};

template <int NT>
struct IndirectY {
    ConstScalarPtr<int> ptrs[NT];
    int off_i;
    __device__ __forceinline__ ConstScalarPtr<int> col(int t, int sub_off_i = 0) const {
        return ptrs[t] + (off_i + sub_off_i);
    }
};

// ---- Q8_0 (g=2, W=17, 64 elements/superblock) ----
template <int NT, typename YAcc>
static __device__ __forceinline__ void sb_dot_q8_0(const uint8_t* sb, int lane, const YAcc& yacc, float (&acc)[NT]) {
    uint32_t w[17];
    load_sb<17>(sb, lane, w);
    const float dw0 = h2f_bits(w[0] & 0xFFFFu);
    const float dw1 = h2f_bits(w[8] >> 16);
    int b0[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) b0[i] = static_cast<int>(alignbyte(w[i + 1], w[i], 2u));
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        ConstScalarPtr<int> yt = yacc.col(t);
        {
            const float dy = h2f_bits(static_cast<uint32_t>(yt[0]) & 0xFFFFu);
            int s = sdot4_zero(b0[0], yt[1]);
            s = sdot4(b0[1], yt[2], s);
            s = sdot4(b0[2], yt[3], s);
            s = sdot4(b0[3], yt[4], s);
            s = sdot4(b0[4], yt[5], s);
            s = sdot4(b0[5], yt[6], s);
            s = sdot4(b0[6], yt[7], s);
            s = sdot4(b0[7], yt[8], s);
            acc[t] = fmaf(dw0 * dy, static_cast<float>(s), acc[t]);
        }
        {
            const float dy = h2f_bits(static_cast<uint32_t>(yt[9]) & 0xFFFFu);
            int s = sdot4_zero(static_cast<int>(w[9]), yt[10]);
            s = sdot4(static_cast<int>(w[10]), yt[11], s);
            s = sdot4(static_cast<int>(w[11]), yt[12], s);
            s = sdot4(static_cast<int>(w[12]), yt[13], s);
            s = sdot4(static_cast<int>(w[13]), yt[14], s);
            s = sdot4(static_cast<int>(w[14]), yt[15], s);
            s = sdot4(static_cast<int>(w[15]), yt[16], s);
            s = sdot4(static_cast<int>(w[16]), yt[17], s);
            acc[t] = fmaf(dw1 * dy, static_cast<float>(s), acc[t]);
        }
    }
}

// ---- Q4_0 (g=2, W=9, 64 elements/superblock) ----
template <int NT, typename YAcc>
static __device__ __forceinline__ void sb_dot_q4_0(const uint8_t* sb, int lane, const YAcc& yacc, float (&acc)[NT]) {
    uint32_t w[9];
    load_sb<9>(sb, lane, w);
    const float dw0 = h2f_bits(w[0] & 0xFFFFu);
    const float dw1 = h2f_bits(w[4] >> 16);
    uint32_t q0[4], q1[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        q0[i] = alignbyte(w[i + 1], w[i], 2u);
        q1[i] = w[5 + i];
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        ConstScalarPtr<int> yt = yacc.col(t);
        {
            const float dy = h2f_bits(static_cast<uint32_t>(yt[0]) & 0xFFFFu);
            const float sy = h2f_bits(static_cast<uint32_t>(yt[0]) >> 16);
            int s = sdot4_zero(static_cast<int>(q0[0] & 0x0F0F0F0Fu), yt[1]);
            s = sdot4(static_cast<int>(q0[1] & 0x0F0F0F0Fu), yt[2], s);
            s = sdot4(static_cast<int>(q0[2] & 0x0F0F0F0Fu), yt[3], s);
            s = sdot4(static_cast<int>(q0[3] & 0x0F0F0F0Fu), yt[4], s);
            s = sdot4(static_cast<int>((q0[0] >> 4) & 0x0F0F0F0Fu), yt[5], s);
            s = sdot4(static_cast<int>((q0[1] >> 4) & 0x0F0F0F0Fu), yt[6], s);
            s = sdot4(static_cast<int>((q0[2] >> 4) & 0x0F0F0F0Fu), yt[7], s);
            s = sdot4(static_cast<int>((q0[3] >> 4) & 0x0F0F0F0Fu), yt[8], s);
            acc[t] = fmaf(dw0, fmaf(dy, static_cast<float>(s), -8.0f * sy), acc[t]);
        }
        {
            const float dy = h2f_bits(static_cast<uint32_t>(yt[9]) & 0xFFFFu);
            const float sy = h2f_bits(static_cast<uint32_t>(yt[9]) >> 16);
            int s = sdot4_zero(static_cast<int>(q1[0] & 0x0F0F0F0Fu), yt[10]);
            s = sdot4(static_cast<int>(q1[1] & 0x0F0F0F0Fu), yt[11], s);
            s = sdot4(static_cast<int>(q1[2] & 0x0F0F0F0Fu), yt[12], s);
            s = sdot4(static_cast<int>(q1[3] & 0x0F0F0F0Fu), yt[13], s);
            s = sdot4(static_cast<int>((q1[0] >> 4) & 0x0F0F0F0Fu), yt[14], s);
            s = sdot4(static_cast<int>((q1[1] >> 4) & 0x0F0F0F0Fu), yt[15], s);
            s = sdot4(static_cast<int>((q1[2] >> 4) & 0x0F0F0F0Fu), yt[16], s);
            s = sdot4(static_cast<int>((q1[3] >> 4) & 0x0F0F0F0Fu), yt[17], s);
            acc[t] = fmaf(dw1, fmaf(dy, static_cast<float>(s), -8.0f * sy), acc[t]);
        }
    }
}

// ---- IQ4_NL (g=2, W=9, 64 elements/superblock) ----
template <int NT, typename YAcc>
static __device__ __forceinline__ void sb_dot_iq4_nl(const uint8_t* sb, int lane, const YAcc& yacc, float (&acc)[NT]) {
    uint32_t w[9];
    load_sb<9>(sb, lane, w);
    const float dw0 = h2f_bits(w[0] & 0xFFFFu);
    const float dw1 = h2f_bits(w[4] >> 16);
    int a0[8], a1[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t q0 = alignbyte(w[i + 1], w[i], 2u);
        a0[i]     = iq4nl_lut4(q0);
        a0[i + 4] = iq4nl_lut4(q0 >> 4);
        const uint32_t q1 = w[5 + i];
        a1[i]     = iq4nl_lut4(q1);
        a1[i + 4] = iq4nl_lut4(q1 >> 4);
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        ConstScalarPtr<int> yt = yacc.col(t);
        {
            const float dy = h2f_bits(static_cast<uint32_t>(yt[0]) & 0xFFFFu);
            int s = sdot4_zero(a0[0], yt[1]);
            s = sdot4(a0[1], yt[2], s);
            s = sdot4(a0[2], yt[3], s);
            s = sdot4(a0[3], yt[4], s);
            s = sdot4(a0[4], yt[5], s);
            s = sdot4(a0[5], yt[6], s);
            s = sdot4(a0[6], yt[7], s);
            s = sdot4(a0[7], yt[8], s);
            acc[t] = fmaf(dw0 * dy, static_cast<float>(s), acc[t]);
        }
        {
            const float dy = h2f_bits(static_cast<uint32_t>(yt[9]) & 0xFFFFu);
            int s = sdot4_zero(a1[0], yt[10]);
            s = sdot4(a1[1], yt[11], s);
            s = sdot4(a1[2], yt[12], s);
            s = sdot4(a1[3], yt[13], s);
            s = sdot4(a1[4], yt[14], s);
            s = sdot4(a1[5], yt[15], s);
            s = sdot4(a1[6], yt[16], s);
            s = sdot4(a1[7], yt[17], s);
            acc[t] = fmaf(dw1 * dy, static_cast<float>(s), acc[t]);
        }
    }
}

// ---- Q4_K (g=1, W=36, Q=9 quads, 256 elements/superblock; streaming 2 quads per pair -> <= 16 weight VGPRs) ----
template <int NT, typename YAcc>
static __device__ __forceinline__ void sb_dot_q4_k(const uint8_t* sb, int lane, const YAcc& yacc, float (&acc)[NT]) {
    const u32x4 hdr = load_quad(sb, 0, lane);
    const float d = h2f_bits(hdr.x & 0xFFFFu);
    const float dmin = h2f_bits(hdr.x >> 16);
    int sc[8], mn[8];
    decode_k4_scales_u32(hdr.y, hdr.z, hdr.w, sc, mn);

    float sd[NT], sm[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) { sd[t] = 0.0f; sm[t] = 0.0f; }

#pragma unroll 1
    for (int c = 0; c < 4; ++c) {
        const u32x4 qa = load_quad(sb, 1 + 2 * c, lane);
        const u32x4 qb = load_quad(sb, 2 + 2 * c, lane);
        const int ib0 = 2 * c;
        const int ib1 = 2 * c + 1;
        const int l0 = static_cast<int>(qa.x & 0x0F0F0F0Fu), h0 = static_cast<int>((qa.x >> 4) & 0x0F0F0F0Fu);
        const int l1 = static_cast<int>(qa.y & 0x0F0F0F0Fu), h1 = static_cast<int>((qa.y >> 4) & 0x0F0F0F0Fu);
        const int l2 = static_cast<int>(qa.z & 0x0F0F0F0Fu), h2 = static_cast<int>((qa.z >> 4) & 0x0F0F0F0Fu);
        const int l3 = static_cast<int>(qa.w & 0x0F0F0F0Fu), h3 = static_cast<int>((qa.w >> 4) & 0x0F0F0F0Fu);
        const int l4 = static_cast<int>(qb.x & 0x0F0F0F0Fu), h4 = static_cast<int>((qb.x >> 4) & 0x0F0F0F0Fu);
        const int l5 = static_cast<int>(qb.y & 0x0F0F0F0Fu), h5 = static_cast<int>((qb.y >> 4) & 0x0F0F0F0Fu);
        const int l6 = static_cast<int>(qb.z & 0x0F0F0F0Fu), h6 = static_cast<int>((qb.z >> 4) & 0x0F0F0F0Fu);
        const int l7 = static_cast<int>(qb.w & 0x0F0F0F0Fu), h7 = static_cast<int>((qb.w >> 4) & 0x0F0F0F0Fu);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            ConstScalarPtr<int> y0 = yacc.col(t, ib0 * 9);
            ConstScalarPtr<int> y1 = y0 + 9;
            int s0 = sdot4_zero(l0, y0[1]);
            s0 = sdot4(l1, y0[2], s0); s0 = sdot4(l2, y0[3], s0); s0 = sdot4(l3, y0[4], s0);
            s0 = sdot4(l4, y0[5], s0); s0 = sdot4(l5, y0[6], s0); s0 = sdot4(l6, y0[7], s0); s0 = sdot4(l7, y0[8], s0);
            const float dy0 = h2f_bits(static_cast<uint32_t>(y0[0]) & 0xFFFFu);
            sd[t] = fmaf(dy0, static_cast<float>(s0 * sc[ib0]), sd[t]);
            sm[t] = fmaf(dy0, static_cast<float>(q8_1_sum32(y0) * mn[ib0]), sm[t]);

            int s1 = sdot4_zero(h0, y1[1]);
            s1 = sdot4(h1, y1[2], s1); s1 = sdot4(h2, y1[3], s1); s1 = sdot4(h3, y1[4], s1);
            s1 = sdot4(h4, y1[5], s1); s1 = sdot4(h5, y1[6], s1); s1 = sdot4(h6, y1[7], s1); s1 = sdot4(h7, y1[8], s1);
            const float dy1 = h2f_bits(static_cast<uint32_t>(y1[0]) & 0xFFFFu);
            sd[t] = fmaf(dy1, static_cast<float>(s1 * sc[ib1]), sd[t]);
            sm[t] = fmaf(dy1, static_cast<float>(q8_1_sum32(y1) * mn[ib1]), sm[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] += d * sd[t] - dmin * sm[t];
}

// ---- Q5_K (g=1, W=44, Q=11 quads, 256 elements/superblock; streaming 2 quads per pair -> <= 24 weight VGPRs) ----
template <int NT, typename YAcc>
static __device__ __forceinline__ void sb_dot_q5_k(const uint8_t* sb, int lane, const YAcc& yacc, float (&acc)[NT]) {
    const u32x4 hdr = load_quad(sb, 0, lane);
    const u32x4 qha = load_quad(sb, 1, lane);
    const u32x4 qhb = load_quad(sb, 2, lane);
    const float d = h2f_bits(hdr.x & 0xFFFFu);
    const float dmin = h2f_bits(hdr.x >> 16);
    int sc[8], mn[8];
    decode_k4_scales_u32(hdr.y, hdr.z, hdr.w, sc, mn);

    float sd[NT], sm[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) { sd[t] = 0.0f; sm[t] = 0.0f; }

#pragma unroll 2
    for (int c = 0; c < 4; ++c) {
        const u32x4 qa = load_quad(sb, 3 + 2 * c, lane);
        const u32x4 qb = load_quad(sb, 4 + 2 * c, lane);
        const int ib0 = 2 * c;
        const int ib1 = 2 * c + 1;
        auto mk0 = [&](uint32_t qv, uint32_t hv) -> int {
            return static_cast<int>((qv & 0x0F0F0F0Fu) | (((hv >> ib0) & 0x01010101u) << 4));
        };
        auto mk1 = [&](uint32_t qv, uint32_t hv) -> int {
            return static_cast<int>(((qv >> 4) & 0x0F0F0F0Fu) | (((hv >> ib1) & 0x01010101u) << 4));
        };
        const int l0 = mk0(qa.x, qha.x), h0 = mk1(qa.x, qha.x);
        const int l1 = mk0(qa.y, qha.y), h1 = mk1(qa.y, qha.y);
        const int l2 = mk0(qa.z, qha.z), h2 = mk1(qa.z, qha.z);
        const int l3 = mk0(qa.w, qha.w), h3 = mk1(qa.w, qha.w);
        const int l4 = mk0(qb.x, qhb.x), h4 = mk1(qb.x, qhb.x);
        const int l5 = mk0(qb.y, qhb.y), h5 = mk1(qb.y, qhb.y);
        const int l6 = mk0(qb.z, qhb.z), h6 = mk1(qb.z, qhb.z);
        const int l7 = mk0(qb.w, qhb.w), h7 = mk1(qb.w, qhb.w);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            ConstScalarPtr<int> y0 = yacc.col(t, ib0 * 9);
            ConstScalarPtr<int> y1 = y0 + 9;
            int s0 = sdot4_zero(l0, y0[1]);
            s0 = sdot4(l1, y0[2], s0); s0 = sdot4(l2, y0[3], s0); s0 = sdot4(l3, y0[4], s0);
            s0 = sdot4(l4, y0[5], s0); s0 = sdot4(l5, y0[6], s0); s0 = sdot4(l6, y0[7], s0); s0 = sdot4(l7, y0[8], s0);
            const float dy0 = h2f_bits(static_cast<uint32_t>(y0[0]) & 0xFFFFu);
            sd[t] = fmaf(dy0, static_cast<float>(s0 * sc[ib0]), sd[t]);
            sm[t] = fmaf(dy0, static_cast<float>(q8_1_sum32(y0) * mn[ib0]), sm[t]);

            int s1 = sdot4_zero(h0, y1[1]);
            s1 = sdot4(h1, y1[2], s1); s1 = sdot4(h2, y1[3], s1); s1 = sdot4(h3, y1[4], s1);
            s1 = sdot4(h4, y1[5], s1); s1 = sdot4(h5, y1[6], s1); s1 = sdot4(h6, y1[7], s1); s1 = sdot4(h7, y1[8], s1);
            const float dy1 = h2f_bits(static_cast<uint32_t>(y1[0]) & 0xFFFFu);
            sd[t] = fmaf(dy1, static_cast<float>(s1 * sc[ib1]), sd[t]);
            sm[t] = fmaf(dy1, static_cast<float>(q8_1_sum32(y1) * mn[ib1]), sm[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] += d * sd[t] - dmin * sm[t];
}

// ---- IQ4_XS (g=1, W=34, Q=8 quads + R=2 tail words, 256 elements/superblock) ----
template <int NT, typename YAcc>
static __device__ __forceinline__ void sb_dot_iq4_xs(const uint8_t* sb, int lane, const YAcc& yacc, float (&acc)[NT]) {
    const u32x4 q0 = load_quad(sb, 0, lane);   // words 0..3: d@0, sh@2, sl@4..7, qs[0..7]@8..15
    const float d = h2f_bits(q0.x & 0xFFFFu);
    const uint32_t sh = q0.x >> 16;
    const uint32_t sl = q0.y;
    uint32_t prev_lo = q0.z, prev_hi = q0.w;   // words 2..3 (first 2 words of sub-block 0 qs)

    float sf[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) sf[t] = 0.0f;

#pragma unroll 1
    for (int ib = 0; ib < 7; ++ib) {
        const u32x4 qn = load_quad(sb, ib + 1, lane);
        const uint32_t w2 = qn.x;
        const uint32_t w3 = qn.y;
        const int a0 = iq4nl_lut4(prev_lo), a4 = iq4nl_lut4(prev_lo >> 4);
        const int a1 = iq4nl_lut4(prev_hi), a5 = iq4nl_lut4(prev_hi >> 4);
        const int a2 = iq4nl_lut4(w2),      a6 = iq4nl_lut4(w2 >> 4);
        const int a3 = iq4nl_lut4(w3),      a7 = iq4nl_lut4(w3 >> 4);
        const int ls = static_cast<int>(((sl >> (4 * ib)) & 0xFu) | (((sh >> (2 * ib)) & 0x3u) << 4)) - 32;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            ConstScalarPtr<int> yt = yacc.col(t, ib * 9);
            int s = sdot4_zero(a0, yt[1]);
            s = sdot4(a1, yt[2], s); s = sdot4(a2, yt[3], s); s = sdot4(a3, yt[4], s);
            s = sdot4(a4, yt[5], s); s = sdot4(a5, yt[6], s); s = sdot4(a6, yt[7], s); s = sdot4(a7, yt[8], s);
            const float dy = h2f_bits(static_cast<uint32_t>(yt[0]) & 0xFFFFu);
            sf[t] = fmaf(dy, static_cast<float>(s * ls), sf[t]);
        }
        prev_lo = qn.z;
        prev_hi = qn.w;
    }
    {
        const uint32_t w2 = load_word<34>(sb, 32, lane);
        const uint32_t w3 = load_word<34>(sb, 33, lane);
        const int a0 = iq4nl_lut4(prev_lo), a4 = iq4nl_lut4(prev_lo >> 4);
        const int a1 = iq4nl_lut4(prev_hi), a5 = iq4nl_lut4(prev_hi >> 4);
        const int a2 = iq4nl_lut4(w2),      a6 = iq4nl_lut4(w2 >> 4);
        const int a3 = iq4nl_lut4(w3),      a7 = iq4nl_lut4(w3 >> 4);
        const int ls = static_cast<int>(((sl >> 28) & 0xFu) | (((sh >> 14) & 0x3u) << 4)) - 32;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            ConstScalarPtr<int> yt = yacc.col(t, 7 * 9);
            int s = sdot4_zero(a0, yt[1]);
            s = sdot4(a1, yt[2], s); s = sdot4(a2, yt[3], s); s = sdot4(a3, yt[4], s);
            s = sdot4(a4, yt[5], s); s = sdot4(a5, yt[6], s); s = sdot4(a6, yt[7], s); s = sdot4(a7, yt[8], s);
            const float dy = h2f_bits(static_cast<uint32_t>(yt[0]) & 0xFFFFu);
            sf[t] = fmaf(dy, static_cast<float>(s * ls), sf[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = fmaf(d, sf[t], acc[t]);
}

// ---- Q6_K (g=2, W=105, Q=26 quads + R=1 tail word, 512 elements/superblock) ----
// Streams 16-element sub-groups from v4 quads with q6_to_s8 (<= 24 live weight VGPRs -> 0 spills).
template <int NT, typename YAcc>
static __device__ __forceinline__ void q6k_half_step(const uint32_t (&ql_a)[4], const uint32_t (&ql_b)[4],
                                                     const uint32_t (&qh_v)[4], uint32_t sc_lo, uint32_t sc_hi,
                                                     int h_half, const YAcc& yacc, int y_base_off,
                                                     float (&sf)[NT]) {
    // h_half in {0, 1}: processes elements l = 16*h_half .. 16*h_half + 15 of all 4 sub-blocks g in {0, 1, 2, 3}.
    // Scale bytes: sc_lo holds scales[0..3], sc_hi holds scales[4..7]; for sub-block g, scale index is 2*g + h_half.
    const int sc0 = static_cast<int>(static_cast<int8_t>((sc_lo >> (8 * (0 + h_half))) & 0xFFu));
    const int sc1 = static_cast<int>(static_cast<int8_t>((sc_lo >> (8 * (2 + h_half))) & 0xFFu));
    const int sc2 = static_cast<int>(static_cast<int8_t>((sc_hi >> (8 * (0 + h_half))) & 0xFFu));
    const int sc3 = static_cast<int>(static_cast<int8_t>((sc_hi >> (8 * (2 + h_half))) & 0xFFu));
    int w0[4], w1[4], w2[4], w3[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t la = ql_a[k], lb = ql_b[k], hv = qh_v[k];
        w0[k] = q6_to_s8((la & 0x0F0F0F0Fu) | ((hv & 0x03030303u) << 4));
        w1[k] = q6_to_s8((lb & 0x0F0F0F0Fu) | (((hv >> 2) & 0x03030303u) << 4));
        w2[k] = q6_to_s8(((la >> 4) & 0x0F0F0F0Fu) | (((hv >> 4) & 0x03030303u) << 4));
        w3[k] = q6_to_s8(((lb >> 4) & 0x0F0F0F0Fu) | (((hv >> 6) & 0x03030303u) << 4));
    }
    const int k_off = 1 + 4 * h_half;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        ConstScalarPtr<int> yt = yacc.col(t, y_base_off);
        {
            const float dy = h2f_bits(static_cast<uint32_t>(yt[0]) & 0xFFFFu);
            int s = sdot4_zero(w0[0], yt[k_off + 0]);
            s = sdot4(w0[1], yt[k_off + 1], s); s = sdot4(w0[2], yt[k_off + 2], s); s = sdot4(w0[3], yt[k_off + 3], s);
            sf[t] = fmaf(dy, static_cast<float>(s * sc0), sf[t]);
        }
        {
            const float dy = h2f_bits(static_cast<uint32_t>(yt[9]) & 0xFFFFu);
            int s = sdot4_zero(w1[0], yt[9 + k_off + 0]);
            s = sdot4(w1[1], yt[9 + k_off + 1], s); s = sdot4(w1[2], yt[9 + k_off + 2], s); s = sdot4(w1[3], yt[9 + k_off + 3], s);
            sf[t] = fmaf(dy, static_cast<float>(s * sc1), sf[t]);
        }
        {
            const float dy = h2f_bits(static_cast<uint32_t>(yt[18]) & 0xFFFFu);
            int s = sdot4_zero(w2[0], yt[18 + k_off + 0]);
            s = sdot4(w2[1], yt[18 + k_off + 1], s); s = sdot4(w2[2], yt[18 + k_off + 2], s); s = sdot4(w2[3], yt[18 + k_off + 3], s);
            sf[t] = fmaf(dy, static_cast<float>(s * sc2), sf[t]);
        }
        {
            const float dy = h2f_bits(static_cast<uint32_t>(yt[27]) & 0xFFFFu);
            int s = sdot4_zero(w3[0], yt[27 + k_off + 0]);
            s = sdot4(w3[1], yt[27 + k_off + 1], s); s = sdot4(w3[2], yt[27 + k_off + 2], s); s = sdot4(w3[3], yt[27 + k_off + 3], s);
            sf[t] = fmaf(dy, static_cast<float>(s * sc3), sf[t]);
        }
    }
}

template <int NT, typename YAcc>
static __device__ __forceinline__ void sb_dot_q6_k(const uint8_t* sb, int lane, const YAcc& yacc, float (&acc)[NT]) {
    // ---- Block 0 (bytes 0..209, 4-byte aligned) ----
    {
        const u32x4 scq = load_quad(sb, 12, lane);               // words 48..51 = scales[0..15]
        const u32x4 q13 = load_quad(sb, 13, lane);               // word 52 low16 = d0
        const float d0 = h2f_bits(q13.x & 0xFFFFu);
        float sf[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) sf[t] = 0.0f;

        // Block 0, n = 0 (ql quads 0..3, qh quads 8..9, scales scq.x/scq.y) and n = 1 (ql quads 4..7, qh quads 10..11)
#pragma unroll 1
        for (int n = 0; n < 2; ++n) {
            const uint32_t slo = (n == 0) ? scq.x : scq.z;
            const uint32_t shi = (n == 0) ? scq.y : scq.w;
#pragma unroll 1
            for (int h = 0; h < 2; ++h) {
                const u32x4 la = load_quad(sb, 4 * n + h, lane);
                const u32x4 lb = load_quad(sb, 4 * n + 2 + h, lane);
                const u32x4 hv = load_quad(sb, 8 + 2 * n + h, lane);
                const uint32_t qa[4] = {la.x, la.y, la.z, la.w};
                const uint32_t qb[4] = {lb.x, lb.y, lb.z, lb.w};
                const uint32_t qh[4] = {hv.x, hv.y, hv.z, hv.w};
                q6k_half_step<NT>(qa, qb, qh, slo, shi, h, yacc, (4 * n) * 9, sf);
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = fmaf(d0, sf[t], acc[t]);
    }

    // ---- Block 1 (bytes 210..419, +2-byte shifted -> alignbyte(w[i+1], w[i], 2)) ----
    {
        const u32x4 q25 = load_quad(sb, 25, lane);               // words 100..103
        const uint32_t w104 = load_word<105>(sb, 104, lane);     // word 104: scales[14..15] | d1<<16
        const uint32_t sc0 = alignbyte(q25.y, q25.x, 2u);        // bytes 402..405 = scales[0..3]
        const uint32_t sc1 = alignbyte(q25.z, q25.y, 2u);        // bytes 406..409 = scales[4..7]
        const uint32_t sc2 = alignbyte(q25.w, q25.z, 2u);        // bytes 410..413 = scales[8..11]
        const uint32_t sc3 = alignbyte(w104,  q25.w, 2u);        // bytes 414..417 = scales[12..15]
        const float d1 = h2f_bits(w104 >> 16);
        float sf[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) sf[t] = 0.0f;

        // Helper to extract 4 shifted words starting at byte (4 * w_base + 2) from quads (w_base/4) and (w_base/4 + 1).
        auto load_shifted4 = [&](int q_base, uint32_t (&out)[4]) {
            const u32x4 a = load_quad_cached(sb, q_base, lane);
            const uint32_t next0 = load_word_cached<105>(sb, 4 * (q_base + 1), lane);
            out[0] = alignbyte(a.y, a.x, 2u);
            out[1] = alignbyte(a.z, a.y, 2u);
            out[2] = alignbyte(a.w, a.z, 2u);
            out[3] = alignbyte(next0, a.w, 2u);
        };

#pragma unroll 1
        for (int n = 0; n < 2; ++n) {
            const uint32_t slo = (n == 0) ? sc0 : sc2;
            const uint32_t shi = (n == 0) ? sc1 : sc3;
#pragma unroll 1
            for (int h = 0; h < 2; ++h) {
                uint32_t qa[4], qb[4], qh[4];
                load_shifted4(13 + 4 * n + h, qa);
                load_shifted4(13 + 4 * n + 2 + h, qb);
                load_shifted4(21 + 2 * n + h, qh);
                q6k_half_step<NT>(qa, qb, qh, slo, shi, h, yacc, (8 + 4 * n) * 9, sf);
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = fmaf(d1, sf[t], acc[t]);
    }
}

// Partial tail superblock fallback for g == 2 types with rem == 1 (Q8_0, Q4_0, IQ4_NL, Q6_K).
template <int TYPE, int NT>
static __device__ __forceinline__ void sb_dot_tail(const uint8_t* sb, int lane, ConstScalarPtr<int> yq,
                                                   int64_t ystride_i, float (&acc)[NT]) {
    if constexpr (TYPE == gguf::kTypeQ8_0) {
        uint32_t w[9];
#pragma unroll
        for (int i = 0; i < 9; ++i) {
            w[i] = nontemporal_load_u32(sb + static_cast<std::size_t>(i) * 256u +
                                        static_cast<std::size_t>(lane) * 4u);
        }
        const float dw0 = h2f_bits(w[0] & 0xFFFFu);
        int b0[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) b0[i] = static_cast<int>(alignbyte(w[i + 1], w[i], 2u));
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            ConstScalarPtr<int> yt = yq + static_cast<int64_t>(t) * ystride_i;
            const float dy = h2f_bits(static_cast<uint32_t>(yt[0]) & 0xFFFFu);
            int s = sdot4_zero(b0[0], yt[1]);
            s = sdot4(b0[1], yt[2], s); s = sdot4(b0[2], yt[3], s); s = sdot4(b0[3], yt[4], s);
            s = sdot4(b0[4], yt[5], s); s = sdot4(b0[5], yt[6], s); s = sdot4(b0[6], yt[7], s); s = sdot4(b0[7], yt[8], s);
            acc[t] = fmaf(dw0 * dy, static_cast<float>(s), acc[t]);
        }
    } else if constexpr (TYPE == gguf::kTypeQ4_0) {
        uint32_t w[5];
#pragma unroll
        for (int i = 0; i < 5; ++i) {
            w[i] = nontemporal_load_u32(sb + static_cast<std::size_t>(i) * 256u +
                                        static_cast<std::size_t>(lane) * 4u);
        }
        const float dw0 = h2f_bits(w[0] & 0xFFFFu);
        uint32_t q0[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) q0[i] = alignbyte(w[i + 1], w[i], 2u);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            ConstScalarPtr<int> yt = yq + static_cast<int64_t>(t) * ystride_i;
            const float dy = h2f_bits(static_cast<uint32_t>(yt[0]) & 0xFFFFu);
            const float sy = h2f_bits(static_cast<uint32_t>(yt[0]) >> 16);
            int s = sdot4_zero(static_cast<int>(q0[0] & 0x0F0F0F0Fu), yt[1]);
            s = sdot4(static_cast<int>(q0[1] & 0x0F0F0F0Fu), yt[2], s);
            s = sdot4(static_cast<int>(q0[2] & 0x0F0F0F0Fu), yt[3], s);
            s = sdot4(static_cast<int>(q0[3] & 0x0F0F0F0Fu), yt[4], s);
            s = sdot4(static_cast<int>((q0[0] >> 4) & 0x0F0F0F0Fu), yt[5], s);
            s = sdot4(static_cast<int>((q0[1] >> 4) & 0x0F0F0F0Fu), yt[6], s);
            s = sdot4(static_cast<int>((q0[2] >> 4) & 0x0F0F0F0Fu), yt[7], s);
            s = sdot4(static_cast<int>((q0[3] >> 4) & 0x0F0F0F0Fu), yt[8], s);
            acc[t] = fmaf(dw0, fmaf(dy, static_cast<float>(s), -8.0f * sy), acc[t]);
        }
    } else if constexpr (TYPE == gguf::kTypeIQ4_NL) {
        uint32_t w[5];
#pragma unroll
        for (int i = 0; i < 5; ++i) {
            w[i] = nontemporal_load_u32(sb + static_cast<std::size_t>(i) * 256u +
                                        static_cast<std::size_t>(lane) * 4u);
        }
        const float dw0 = h2f_bits(w[0] & 0xFFFFu);
        int a0[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t q0 = alignbyte(w[i + 1], w[i], 2u);
            a0[i] = iq4nl_lut4(q0);
            a0[i + 4] = iq4nl_lut4(q0 >> 4);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            ConstScalarPtr<int> yt = yq + static_cast<int64_t>(t) * ystride_i;
            const float dy = h2f_bits(static_cast<uint32_t>(yt[0]) & 0xFFFFu);
            int s = sdot4_zero(a0[0], yt[1]);
            s = sdot4(a0[1], yt[2], s); s = sdot4(a0[2], yt[3], s); s = sdot4(a0[3], yt[4], s);
            s = sdot4(a0[4], yt[5], s); s = sdot4(a0[5], yt[6], s); s = sdot4(a0[6], yt[7], s); s = sdot4(a0[7], yt[8], s);
            acc[t] = fmaf(dw0 * dy, static_cast<float>(s), acc[t]);
        }
    } else if constexpr (TYPE == gguf::kTypeQ6_K) {
        // Tail Q6_K block is stored as 53 lane-major dwords (words 0..52).
        auto ld_t = [&](int idx) -> uint32_t {
            return nontemporal_load_u32(sb + static_cast<std::size_t>(idx) * 256u +
                                        static_cast<std::size_t>(lane) * 4u);
        };
        const uint32_t sc0 = ld_t(48), sc1 = ld_t(49), sc2 = ld_t(50), sc3 = ld_t(51);
        const float d0 = h2f_bits(ld_t(52) & 0xFFFFu);
        float sf[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) sf[t] = 0.0f;
#pragma unroll 1
        for (int n = 0; n < 2; ++n) {
            const uint32_t slo = (n == 0) ? sc0 : sc2;
            const uint32_t shi = (n == 0) ? sc1 : sc3;
#pragma unroll 1
            for (int h = 0; h < 2; ++h) {
                uint32_t qa[4], qb[4], qh[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    qa[k] = ld_t(16 * n + 4 * h + k);
                    qb[k] = ld_t(16 * n + 8 + 4 * h + k);
                    qh[k] = ld_t(32 + 8 * n + 4 * h + k);
                }
                q6k_half_step<NT>(qa, qb, qh, slo, shi, h, StridedY{yq, ystride_i}, (4 * n) * 9, sf);
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = fmaf(d0, sf[t], acc[t]);
    }
}

template <int TYPE, int NT, typename YAcc>
static __device__ __forceinline__ void sb_dot_dispatch_acc(const uint8_t* sb, int lane, const YAcc& yacc,
                                                           float (&acc)[NT]) {
    if constexpr (TYPE == gguf::kTypeQ8_0)       sb_dot_q8_0<NT>(sb, lane, yacc, acc);
    else if constexpr (TYPE == gguf::kTypeQ4_0)  sb_dot_q4_0<NT>(sb, lane, yacc, acc);
    else if constexpr (TYPE == gguf::kTypeIQ4_NL) sb_dot_iq4_nl<NT>(sb, lane, yacc, acc);
    else if constexpr (TYPE == gguf::kTypeQ4_K)  sb_dot_q4_k<NT>(sb, lane, yacc, acc);
    else if constexpr (TYPE == gguf::kTypeQ5_K)  sb_dot_q5_k<NT>(sb, lane, yacc, acc);
    else if constexpr (TYPE == gguf::kTypeQ6_K)  sb_dot_q6_k<NT>(sb, lane, yacc, acc);
    else if constexpr (TYPE == gguf::kTypeIQ4_XS) sb_dot_iq4_xs<NT>(sb, lane, yacc, acc);
}

template <int TYPE, int NT>
static __device__ __forceinline__ void sb_dot_dispatch(const uint8_t* sb, int lane, ConstScalarPtr<int> yq,
                                                       int64_t ystride_i, float (&acc)[NT]) {
    sb_dot_dispatch_acc<TYPE, NT>(sb, lane, StridedY{yq, ystride_i}, acc);
}

template <int TYPE, int NT>
static __device__ __forceinline__ void sb_dot_dispatch_indirect(const uint8_t* sb, int lane,
                                                                const ConstScalarPtr<int> (&yt)[NT], int off_i,
                                                                float (&acc)[NT]) {
    IndirectY<NT> yacc;
#pragma unroll
    for (int t = 0; t < NT; ++t) yacc.ptrs[t] = yt[t];
    yacc.off_i = off_i;
    sb_dot_dispatch_acc<TYPE, NT>(sb, lane, yacc, acc);
}

template <int TYPE>
constexpr int v4_sb_words() noexcept {
    constexpr int bb = gguf::block_bytes(TYPE);
    constexpr int g = superblock_g(bb);
    return (g * bb) / 4;
}

template <int TYPE>
constexpr int v4_sb_q8_blocks() noexcept {
    constexpr int be = gguf::block_elems(TYPE);
    constexpr int bb = gguf::block_bytes(TYPE);
    constexpr int g = superblock_g(bb);
    return (g * be) / 32;
}

template <int TYPE, int NT>
static __device__ __forceinline__ void v4_mmvq_body(const uint8_t* __restrict__ w_mat,
                                                    const gguf::Q81Block* __restrict__ x,
                                                    int64_t x_stride_blocks, float* __restrict__ out,
                                                    int64_t out_stride, int64_t N, int64_t nsb_full, int rem,
                                                    std::size_t rg_bytes, int64_t part_stride,
                                                    int64_t rg_idx) {
    constexpr int W = v4_sb_words<TYPE>();
    constexpr int SB_Q8 = v4_sb_q8_blocks<TYPE>();
    extern __shared__ float red[];

    const int S = static_cast<int>(blockDim.x) >> 6;
    const int wave = __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x) >> 6);
    const int lane = static_cast<int>(threadIdx.x) & 63;
    const int wg = static_cast<int>(blockIdx.y) * S + wave;
    const int SG = S * static_cast<int>(gridDim.y);

    const uint8_t* base = w_mat + static_cast<std::size_t>(rg_idx) * rg_bytes;
    ConstScalarPtr<int> y_base = as_const_scalar_ptr<int>(x);
    const int64_t ystride_i = x_stride_blocks * 9;

    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (int64_t sb = wg; sb < nsb_full; sb += SG) {
        const uint8_t* sb_ptr = base + static_cast<std::size_t>(sb) * static_cast<std::size_t>(W) * 256u;
        sb_dot_dispatch<TYPE, NT>(sb_ptr, lane, y_base + sb * SB_Q8 * 9, ystride_i, acc);
    }
    if (rem != 0 && wg == static_cast<int>(nsb_full % SG)) {
        const uint8_t* sb_ptr = base + static_cast<std::size_t>(nsb_full) * static_cast<std::size_t>(W) * 256u;
        sb_dot_tail<TYPE, NT>(sb_ptr, lane, y_base + nsb_full * SB_Q8 * 9, ystride_i, acc);
    }

#pragma unroll
    for (int t = 0; t < NT; ++t) {
        red[(t * S + wave) * 64 + lane] = acc[t];
    }
    __syncthreads();

    if (wave == 0) {
        const int64_t row = rg_idx * 64 + lane;
        if (row < N) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                float s = 0.0f;
                for (int w = 0; w < S; ++w) s += red[(t * S + w) * 64 + lane];
                out[static_cast<int64_t>(blockIdx.y) * part_stride + static_cast<int64_t>(t) * out_stride + row] = s;
            }
        }
    }
}

template <int TYPE, int NT>
__global__ void __launch_bounds__(512)
__attribute__((amdgpu_waves_per_eu(NT == 1 ? 4 : 2)))
k_v4_mmvq(const uint8_t* __restrict__ w_mat, const gguf::Q81Block* __restrict__ x, int64_t x_stride_blocks,
          float* __restrict__ out, int64_t out_stride, int64_t N, int64_t nsb_full, int rem,
          std::size_t rg_bytes, int64_t part_stride) {
    v4_mmvq_body<TYPE, NT>(w_mat, x, x_stride_blocks, out, out_stride, N, nsb_full, rem, rg_bytes, part_stride,
                           static_cast<int64_t>(blockIdx.x));
}

// Zero-VRAM dual-matrix v4 MMVQ sharing the same x_q8_1 input (e.g. attn_qkv+attn_gate, attn_k+attn_v, shared gate+up).
// Bit-identical to two separate k_v4_mmvq calls when both matrices use the same wave count S.
template <int TYPE, int NT>
__global__ void __launch_bounds__(512)
__attribute__((amdgpu_waves_per_eu(NT == 1 ? 4 : 2)))
k_v4_mmvq_pair(const uint8_t* __restrict__ w1, int64_t n_rg1, int64_t N1, float* __restrict__ y1,
               const uint8_t* __restrict__ w2, int64_t N2, float* __restrict__ y2,
               const gguf::Q81Block* __restrict__ x, int64_t x_stride_blocks,
               int64_t nsb_full, int rem, std::size_t rg_bytes) {
    const int64_t bx = static_cast<int64_t>(blockIdx.x);
    const bool first = (bx < n_rg1);
    const uint8_t* const w = first ? w1 : w2;
    float* const y = first ? y1 : y2;
    const int64_t N = first ? N1 : N2;
    const int64_t rg = first ? bx : (bx - n_rg1);
    v4_mmvq_body<TYPE, NT>(w, x, x_stride_blocks, y, N, N, nsb_full, rem, rg_bytes, 0, rg);
}

template <int TYPE>
__global__ void __launch_bounds__(512)
__attribute__((amdgpu_waves_per_eu(4)))
k_v4_mmvq_ids(const uint8_t* __restrict__ w0, std::size_t mat_bytes, const int32_t* __restrict__ ids,
              const gguf::Q81Block* __restrict__ x, int64_t x_stride_blocks, float* __restrict__ out,
              int64_t out_stride, int64_t N, int64_t nsb_full, int rem, std::size_t rg_bytes) {
    const int z = static_cast<int>(blockIdx.z);
    const int32_t eid = ids[z];
    v4_mmvq_body<TYPE, 1>(w0 + static_cast<std::size_t>(eid) * mat_bytes,
                          x + static_cast<int64_t>(z) * x_stride_blocks, 0,
                          out + static_cast<int64_t>(z) * out_stride, 0, N, nsb_full, rem, rg_bytes, 0,
                          static_cast<int64_t>(blockIdx.x));
}

static __global__ void __launch_bounds__(256)
k_v4_splitk_reduce(const float* __restrict__ part, int ks, int64_t part_stride, float* __restrict__ out,
                   int64_t out_stride, int64_t N, int ncols) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    const int64_t total = static_cast<int64_t>(ncols) * N;
    if (idx >= total) return;
    const int t = static_cast<int>(idx / N);
    const int64_t r = idx - static_cast<int64_t>(t) * N;
    float s = part[static_cast<int64_t>(t) * out_stride + r];
    for (int z = 1; z < ks; ++z) {
        s += part[static_cast<int64_t>(z) * part_stride + static_cast<int64_t>(t) * out_stride + r];
    }
    out[static_cast<int64_t>(t) * out_stride + r] = s;
}

inline int pick_waves_per_block(const V4Layout& L) noexcept {
    // Depends strictly on (type, N, K) so multi_exact holds across all ncols.
    const int64_t nsb = L.nsb();
    int S = 4;
    if (L.n_rg <= 8 && nsb >= 8) S = 8;
    else if (L.n_rg >= 256 && nsb <= 16) S = 2;
    while (S > 1 && nsb < S) S >>= 1;
    return S;
}

inline int pick_split_k(const V4Layout& L, int S, int ncols, float* splitk_buf, std::size_t splitk_bytes) noexcept {
    if (splitk_buf == nullptr || splitk_bytes == 0) return 1;
    const int64_t nsb = L.nsb();
    const int64_t part_stride = static_cast<int64_t>(ncols) * L.N;
    if (part_stride <= 0) return 1;
    int ks = 1;
    if (L.n_rg <= 8 && nsb >= S * 4) ks = 4;
    else if (L.n_rg <= 16 && nsb >= S * 2) ks = 2;
    while (ks > 1 && static_cast<std::size_t>(ks) * static_cast<std::size_t>(part_stride) * sizeof(float) > splitk_bytes) {
        ks >>= 1;
    }
    return ks;
}

inline std::size_t spill_limit_bytes() noexcept {
    static const std::size_t lim = [] {
        const char* v = std::getenv("GFX906_V4_SPILL_LIMIT");
        return (v != nullptr && v[0] != '\0') ? static_cast<std::size_t>(std::strtoull(v, nullptr, 10)) : 256u;
    }();
    return lim;
}

template <int TYPE, int NT>
inline bool kernel_spills_ok() {
    static const bool ok = [] {
        hipFuncAttributes attr{};
        if (hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(k_v4_mmvq<TYPE, NT>)) != hipSuccess) {
            (void) hipGetLastError();
            return true;
        }
        return attr.localSizeBytes <= spill_limit_bytes();
    }();
    return ok;
}

template <int TYPE, int NT>
inline void launch_exact_nt(const void* w_v4, const V4Layout& L, const gguf::Q81Block* x_q8_1, float* y,
                            int S, int ks, float* splitk_buf, hipStream_t stream) {
    const int64_t x_stride_blocks = L.K >> 5;
    const int64_t out_stride = L.N;
    const int64_t part_stride = static_cast<int64_t>(NT) * L.N;
    const std::size_t smem = static_cast<std::size_t>(NT) * static_cast<std::size_t>(S) * 64u * sizeof(float);
    const dim3 grid(static_cast<unsigned int>(L.n_rg), static_cast<unsigned int>(ks), 1u);
    const dim3 block(static_cast<unsigned int>(S * 64), 1u, 1u);
    float* dst = (ks > 1) ? splitk_buf : y;
    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_v4_mmvq<TYPE, NT>), grid, block, smem, stream,
                       static_cast<const uint8_t*>(w_v4), x_q8_1, x_stride_blocks, dst, out_stride,
                       L.N, L.nsb_full, L.rem, L.rg_bytes, part_stride);
    if (ks > 1) {
        const int64_t total = static_cast<int64_t>(NT) * L.N;
        const unsigned int rgrid = static_cast<unsigned int>((total + 255) / 256);
        hipLaunchKernelGGL(k_v4_splitk_reduce, dim3(rgrid), dim3(256), 0, stream,
                           splitk_buf, ks, part_stride, y, out_stride, L.N, NT);
    }
}

template <int TYPE>
inline bool launch_typed(const void* w_v4, const V4Layout& L, const gguf::Q81Block* x_q8_1, float* y, int ncols,
                         hipStream_t stream, float* splitk_buf, std::size_t splitk_bytes) {
    if (ncols <= 0) return false;
    const int S = pick_waves_per_block(L);
    const int64_t x_stride_blocks = L.K >> 5;
    int col = 0;
    while (col < ncols) {
        const int rem = ncols - col;
        int take = rem >= 8 ? 8 : rem;
        // Automatically step down column batch size if any multi-col specialization exceeds spill limit.
        if (take == 8 && !kernel_spills_ok<TYPE, 8>()) take = 4;
        if (take == 7 && !kernel_spills_ok<TYPE, 7>()) take = 4;
        if (take == 6 && !kernel_spills_ok<TYPE, 6>()) take = 4;
        if (take == 5 && !kernel_spills_ok<TYPE, 5>()) take = 4;
        if (take == 4 && !kernel_spills_ok<TYPE, 4>()) take = 2;
        if (take == 3 && !kernel_spills_ok<TYPE, 3>()) take = 2;
        if (take == 2 && !kernel_spills_ok<TYPE, 2>()) take = 1;

        const gguf::Q81Block* xc = x_q8_1 + static_cast<int64_t>(col) * x_stride_blocks;
        float* yc = y + static_cast<int64_t>(col) * L.N;
        const int ks = pick_split_k(L, S, take, splitk_buf, splitk_bytes);
        switch (take) {
            case 1: launch_exact_nt<TYPE, 1>(w_v4, L, xc, yc, S, ks, splitk_buf, stream); break;
            case 2: launch_exact_nt<TYPE, 2>(w_v4, L, xc, yc, S, ks, splitk_buf, stream); break;
            case 3: launch_exact_nt<TYPE, 3>(w_v4, L, xc, yc, S, ks, splitk_buf, stream); break;
            case 4: launch_exact_nt<TYPE, 4>(w_v4, L, xc, yc, S, ks, splitk_buf, stream); break;
            case 5: launch_exact_nt<TYPE, 5>(w_v4, L, xc, yc, S, ks, splitk_buf, stream); break;
            case 6: launch_exact_nt<TYPE, 6>(w_v4, L, xc, yc, S, ks, splitk_buf, stream); break;
            case 7: launch_exact_nt<TYPE, 7>(w_v4, L, xc, yc, S, ks, splitk_buf, stream); break;
            default: launch_exact_nt<TYPE, 8>(w_v4, L, xc, yc, S, ks, splitk_buf, stream); break;
        }
        col += take;
    }
    return true;
}

template <int TYPE, int NT>
inline void launch_pair_exact_nt(const void* w1, const V4Layout& L1, float* y1,
                                 const void* w2, const V4Layout& L2, float* y2,
                                 const gguf::Q81Block* x_q8_1, int S, hipStream_t stream) {
    const int64_t x_stride_blocks = L1.K >> 5;
    const std::size_t smem = static_cast<std::size_t>(NT) * static_cast<std::size_t>(S) * 64u * sizeof(float);
    const dim3 grid(static_cast<unsigned int>(L1.n_rg + L2.n_rg), 1u, 1u);
    const dim3 block(static_cast<unsigned int>(S * 64), 1u, 1u);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_v4_mmvq_pair<TYPE, NT>), grid, block, smem, stream,
                       static_cast<const uint8_t*>(w1), L1.n_rg, L1.N, y1,
                       static_cast<const uint8_t*>(w2), L2.N, y2,
                       x_q8_1, x_stride_blocks, L1.nsb_full, L1.rem, L1.rg_bytes);
}

template <int TYPE>
inline bool launch_pair_typed(const void* w1, const V4Layout& L1, float* y1,
                              const void* w2, const V4Layout& L2, float* y2,
                              const gguf::Q81Block* x_q8_1, int ncols, hipStream_t stream) {
    if (ncols <= 0) return false;
    const int S1 = pick_waves_per_block(L1);
    const int S2 = pick_waves_per_block(L2);
    if (S1 != S2) {
        return launch_typed<TYPE>(w1, L1, x_q8_1, y1, ncols, stream, nullptr, 0) &&
               launch_typed<TYPE>(w2, L2, x_q8_1, y2, ncols, stream, nullptr, 0);
    }
    const int64_t x_stride_blocks = L1.K >> 5;
    int col = 0;
    while (col < ncols) {
        const int rem = ncols - col;
        int take = rem >= 8 ? 8 : rem;
        if (take == 8 && !kernel_spills_ok<TYPE, 8>()) take = 4;
        if (take == 7 && !kernel_spills_ok<TYPE, 7>()) take = 4;
        if (take == 6 && !kernel_spills_ok<TYPE, 6>()) take = 4;
        if (take == 5 && !kernel_spills_ok<TYPE, 5>()) take = 4;
        if (take == 4 && !kernel_spills_ok<TYPE, 4>()) take = 2;
        if (take == 3 && !kernel_spills_ok<TYPE, 3>()) take = 2;
        if (take == 2 && !kernel_spills_ok<TYPE, 2>()) take = 1;
        const gguf::Q81Block* xc = x_q8_1 + static_cast<int64_t>(col) * x_stride_blocks;
        float* y1c = y1 + static_cast<int64_t>(col) * L1.N;
        float* y2c = y2 + static_cast<int64_t>(col) * L2.N;
        switch (take) {
            case 1: launch_pair_exact_nt<TYPE, 1>(w1, L1, y1c, w2, L2, y2c, xc, S1, stream); break;
            case 2: launch_pair_exact_nt<TYPE, 2>(w1, L1, y1c, w2, L2, y2c, xc, S1, stream); break;
            case 3: launch_pair_exact_nt<TYPE, 3>(w1, L1, y1c, w2, L2, y2c, xc, S1, stream); break;
            case 4: launch_pair_exact_nt<TYPE, 4>(w1, L1, y1c, w2, L2, y2c, xc, S1, stream); break;
            case 5: launch_pair_exact_nt<TYPE, 5>(w1, L1, y1c, w2, L2, y2c, xc, S1, stream); break;
            case 6: launch_pair_exact_nt<TYPE, 6>(w1, L1, y1c, w2, L2, y2c, xc, S1, stream); break;
            case 7: launch_pair_exact_nt<TYPE, 7>(w1, L1, y1c, w2, L2, y2c, xc, S1, stream); break;
            default: launch_pair_exact_nt<TYPE, 8>(w1, L1, y1c, w2, L2, y2c, xc, S1, stream); break;
        }
        col += take;
    }
    return true;
}

template <int TYPE>
inline bool launch_ids_typed(const void* w0_v4, const V4Layout& L, const int32_t* ids,
                             const gguf::Q81Block* x_q8_1, int64_t x_stride_blocks, float* y, int64_t y_stride,
                             int n_items, hipStream_t stream) {
    if (n_items <= 0) return false;
    const int S = pick_waves_per_block(L);
    const std::size_t smem = static_cast<std::size_t>(S) * 64u * sizeof(float);
    const dim3 grid(static_cast<unsigned int>(L.n_rg), 1u, static_cast<unsigned int>(n_items));
    const dim3 block(static_cast<unsigned int>(S * 64), 1u, 1u);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_v4_mmvq_ids<TYPE>), grid, block, smem, stream,
                       static_cast<const uint8_t*>(w0_v4), L.mat_bytes, ids, x_q8_1, x_stride_blocks,
                       y, y_stride, L.N, L.nsb_full, L.rem, L.rg_bytes);
    return true;
}

}  // namespace detail

constexpr bool mmvq_supported(int ggml_type) noexcept {
    return ggml_type == gguf::kTypeQ8_0 || ggml_type == gguf::kTypeQ4_0 || ggml_type == gguf::kTypeIQ4_NL ||
           ggml_type == gguf::kTypeQ4_K || ggml_type == gguf::kTypeQ5_K || ggml_type == gguf::kTypeQ6_K ||
           ggml_type == gguf::kTypeIQ4_XS;
}

inline bool launch_mmvq(int ggml_type, const void* w_v4, const V4Layout& L, const gguf::Q81Block* x_q8_1,
                        float* y, int ncols, hipStream_t stream,
                        float* splitk_buf = nullptr, std::size_t splitk_bytes = 0) {
    if (!L.valid() || L.type != ggml_type || w_v4 == nullptr || x_q8_1 == nullptr || y == nullptr || ncols <= 0) {
        return false;
    }
    switch (ggml_type) {
        case gguf::kTypeQ8_0:   return detail::launch_typed<gguf::kTypeQ8_0>(w_v4, L, x_q8_1, y, ncols, stream, splitk_buf, splitk_bytes);
        case gguf::kTypeQ4_0:   return detail::launch_typed<gguf::kTypeQ4_0>(w_v4, L, x_q8_1, y, ncols, stream, splitk_buf, splitk_bytes);
        case gguf::kTypeIQ4_NL: return detail::launch_typed<gguf::kTypeIQ4_NL>(w_v4, L, x_q8_1, y, ncols, stream, splitk_buf, splitk_bytes);
        case gguf::kTypeQ4_K:   return detail::launch_typed<gguf::kTypeQ4_K>(w_v4, L, x_q8_1, y, ncols, stream, splitk_buf, splitk_bytes);
        case gguf::kTypeQ5_K:   return detail::launch_typed<gguf::kTypeQ5_K>(w_v4, L, x_q8_1, y, ncols, stream, splitk_buf, splitk_bytes);
        case gguf::kTypeQ6_K:   return detail::launch_typed<gguf::kTypeQ6_K>(w_v4, L, x_q8_1, y, ncols, stream, splitk_buf, splitk_bytes);
        case gguf::kTypeIQ4_XS: return detail::launch_typed<gguf::kTypeIQ4_XS>(w_v4, L, x_q8_1, y, ncols, stream, splitk_buf, splitk_bytes);
        default:                return false;
    }
}

inline bool launch_mmvq_pair(int ggml_type, const void* w1_v4, const V4Layout& L1, float* y1,
                             const void* w2_v4, const V4Layout& L2, float* y2,
                             const gguf::Q81Block* x_q8_1, int ncols, hipStream_t stream) {
    if (!L1.valid() || !L2.valid() || L1.type != ggml_type || L2.type != ggml_type || L1.K != L2.K ||
        w1_v4 == nullptr || w2_v4 == nullptr || x_q8_1 == nullptr || y1 == nullptr || y2 == nullptr || ncols <= 0) {
        return false;
    }
    switch (ggml_type) {
        case gguf::kTypeQ8_0:   return detail::launch_pair_typed<gguf::kTypeQ8_0>(w1_v4, L1, y1, w2_v4, L2, y2, x_q8_1, ncols, stream);
        case gguf::kTypeQ4_0:   return detail::launch_pair_typed<gguf::kTypeQ4_0>(w1_v4, L1, y1, w2_v4, L2, y2, x_q8_1, ncols, stream);
        case gguf::kTypeIQ4_NL: return detail::launch_pair_typed<gguf::kTypeIQ4_NL>(w1_v4, L1, y1, w2_v4, L2, y2, x_q8_1, ncols, stream);
        case gguf::kTypeQ4_K:   return detail::launch_pair_typed<gguf::kTypeQ4_K>(w1_v4, L1, y1, w2_v4, L2, y2, x_q8_1, ncols, stream);
        case gguf::kTypeQ5_K:   return detail::launch_pair_typed<gguf::kTypeQ5_K>(w1_v4, L1, y1, w2_v4, L2, y2, x_q8_1, ncols, stream);
        case gguf::kTypeQ6_K:   return detail::launch_pair_typed<gguf::kTypeQ6_K>(w1_v4, L1, y1, w2_v4, L2, y2, x_q8_1, ncols, stream);
        case gguf::kTypeIQ4_XS: return detail::launch_pair_typed<gguf::kTypeIQ4_XS>(w1_v4, L1, y1, w2_v4, L2, y2, x_q8_1, ncols, stream);
        default:                return false;
    }
}

inline bool launch_mmvq_ids(int ggml_type, const void* w0_v4, const V4Layout& L, const int32_t* ids,
                            const gguf::Q81Block* x_q8_1, int64_t x_stride_blocks, float* y, int64_t y_stride,
                            int n_items, hipStream_t stream) {
    if (!L.valid() || L.type != ggml_type || w0_v4 == nullptr || ids == nullptr || x_q8_1 == nullptr ||
        y == nullptr || n_items <= 0) {
        return false;
    }
    switch (ggml_type) {
        case gguf::kTypeQ8_0:   return detail::launch_ids_typed<gguf::kTypeQ8_0>(w0_v4, L, ids, x_q8_1, x_stride_blocks, y, y_stride, n_items, stream);
        case gguf::kTypeQ4_0:   return detail::launch_ids_typed<gguf::kTypeQ4_0>(w0_v4, L, ids, x_q8_1, x_stride_blocks, y, y_stride, n_items, stream);
        case gguf::kTypeIQ4_NL: return detail::launch_ids_typed<gguf::kTypeIQ4_NL>(w0_v4, L, ids, x_q8_1, x_stride_blocks, y, y_stride, n_items, stream);
        case gguf::kTypeQ4_K:   return detail::launch_ids_typed<gguf::kTypeQ4_K>(w0_v4, L, ids, x_q8_1, x_stride_blocks, y, y_stride, n_items, stream);
        case gguf::kTypeQ5_K:   return detail::launch_ids_typed<gguf::kTypeQ5_K>(w0_v4, L, ids, x_q8_1, x_stride_blocks, y, y_stride, n_items, stream);
        case gguf::kTypeQ6_K:   return detail::launch_ids_typed<gguf::kTypeQ6_K>(w0_v4, L, ids, x_q8_1, x_stride_blocks, y, y_stride, n_items, stream);
        case gguf::kTypeIQ4_XS: return detail::launch_ids_typed<gguf::kTypeIQ4_XS>(w0_v4, L, ids, x_q8_1, x_stride_blocks, y, y_stride, n_items, stream);
        default:                return false;
    }
}

}  // namespace v4
}  // namespace gfx906

#endif  // __HIPCC__ || __HIP_PLATFORM_AMD__
