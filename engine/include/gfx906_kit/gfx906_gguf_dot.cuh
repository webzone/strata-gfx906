// gfx906_kit/gfx906_gguf_dot.cuh - Standalone MI50 (gfx906) LDS-staged native sdot4 GGUF dot & MMVQ kernels.
//
// Layer 1 (portable MI50 hardware kit): zero engine dependencies.
// Covers standard GGUF binary block formats:
//   - Type  2: Q4_0   ( 18 B /  32 values)
//   - Type  8: Q8_0   ( 34 B /  32 values)
//   - Type 12: Q4_K   (144 B / 256 values)
//   - Type 13: Q5_K   (176 B / 256 values)
//   - Type 14: Q6_K   (210 B / 256 values)
//   - Type 20: IQ4_NL ( 18 B /  32 values, 3-op v_perm_b32 LUT)
//   - Type 23: IQ4_XS (136 B / 256 values, 3-op v_perm_b32 LUT)
//
// Architecture (MI50 / Vega 20 gfx906):
//   * Stages up to NCOLS columns of Q8_1 activations ONCE per CTA into compact LDS:
//       sx   [NCOLS][dim]        int8_t  (16-byte aligned per 32-value block)
//       sd   [NCOLS][dim / 32]   float   (__low2float(ds))
//       ss16 [NCOLS][dim / 16]   int16_t (precomputed 16-element activation sums; eliminates per-row offset dp4a)
//   * Computes row dots using native v_dot4_i32_i8 (gfx906::sdot4), 3-op v_perm_b32 LUTs (gfx906::iq4nl_lut4),
//     and 2-byte-aligned 32-bit global loads (gfx906::ld32_a2).
//   * Reduces partial sums with wave64-safe logical sub-warp DPP/ds_swizzle (gfx906::subwarp_sum<TPR>).
#pragma once

#include "gfx906_primitives.h"

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace gfx906 {
namespace gguf {

// Standard GGUF binary block formats (layout matches ggml/llama.cpp specification exactly).
struct Q81Block   { __half2 ds; int8_t qs[32]; };
struct Q80Block   { __half d; int8_t qs[32]; };
struct Q40Block   { __half d; uint8_t qs[16]; };
struct IQ4NLBlock { __half d; uint8_t qs[16]; };
struct Q4KBlock   { __half2 dm; uint8_t scales[12]; uint8_t qs[128]; };
struct Q5KBlock   { __half2 dm; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
struct Q6KBlock   { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; __half d; };
struct IQ4XSBlock { __half d; uint16_t scales_h; uint8_t scales_l[4]; uint8_t qs[128]; };

static_assert(sizeof(Q81Block) == 36,   "GGUF Q8_1 block size");
static_assert(sizeof(Q80Block) == 34,   "GGUF Q8_0 block size");
static_assert(sizeof(Q40Block) == 18,   "GGUF Q4_0 block size");
static_assert(sizeof(IQ4NLBlock) == 18, "GGUF IQ4_NL block size");
static_assert(sizeof(Q4KBlock) == 144,  "GGUF Q4_K block size");
static_assert(sizeof(Q5KBlock) == 176,  "GGUF Q5_K block size");
static_assert(sizeof(Q6KBlock) == 210,  "GGUF Q6_K block size");
static_assert(sizeof(IQ4XSBlock) == 136, "GGUF IQ4_XS block size");

constexpr int kTypeQ4_0   = 2;
constexpr int kTypeQ8_0   = 8;
constexpr int kTypeQ4_K   = 12;
constexpr int kTypeQ5_K   = 13;
constexpr int kTypeQ6_K   = 14;
constexpr int kTypeIQ4_NL = 20;
constexpr int kTypeIQ4_XS = 23;

constexpr int kMmvqThreads = 256;          // 4 physical wave64s
constexpr int kMaxCols = 8;
constexpr std::size_t kMaxSmemBytes = 48 * 1024;   // fits 1-2 CTAs/CU inside MI50's 64 KiB LDS

inline std::size_t stage_bytes(int ncols, int dim) noexcept {
    const std::size_t nb = static_cast<std::size_t>(dim / 32);
    const std::size_t sz_x = (static_cast<std::size_t>(ncols) * static_cast<std::size_t>(dim) + 15u) & ~std::size_t(15u);
    const std::size_t sz_d = static_cast<std::size_t>(ncols) * nb * sizeof(float);
    const std::size_t sz_s = static_cast<std::size_t>(ncols) * (2u * nb) * sizeof(int16_t);
    return sz_x + sz_d + sz_s;
}

inline int max_cols_for_smem(int dim, std::size_t smem_cap = kMaxSmemBytes) noexcept {
    for (int m = kMaxCols; m >= 1; --m) {
        if (stage_bytes(m, dim) <= smem_cap) return m;
    }
    return 0;
}

// Partition dynamic shared memory into (sx, sd, ss16) slices for `ncols` columns of length `dim`.
static __device__ __forceinline__ void partition_stage_smem(void* smem, int ncols, int dim,
                                                            int8_t*& sx, float*& sd, int16_t*& ss16) {
    const int nb = dim >> 5;
    sx = reinterpret_cast<int8_t*>(smem);
    const std::size_t off_d = (static_cast<std::size_t>(ncols) * static_cast<std::size_t>(dim) + 15u) & ~std::size_t(15u);
    sd = reinterpret_cast<float*>(sx + off_d);
    ss16 = reinterpret_cast<int16_t*>(sd + static_cast<std::size_t>(ncols) * nb);
}

// Stage one 32-element Q8_1 block into compact LDS slot `slot_idx`, precomputing 16-element sums ss16.
static __device__ __forceinline__ void stage_q8_1_block(const Q81Block* __restrict__ xb, int slot_idx,
                                                        int8_t* __restrict__ sx, float* __restrict__ sd,
                                                        int16_t* __restrict__ ss16) {
    const int* src = reinterpret_cast<const int*>(xb->qs);
    int* dst = reinterpret_cast<int*>(sx + static_cast<std::size_t>(slot_idx) * 32);
    int s0 = 0, s1 = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int v = src[k];
        dst[k] = v;
        s0 = sdot4(0x01010101, v, s0);
    }
#pragma unroll
    for (int k = 4; k < 8; ++k) {
        const int v = src[k];
        dst[k] = v;
        s1 = sdot4(0x01010101, v, s1);
    }
    sd[slot_idx] = __low2float(xb->ds);
    ss16[2 * slot_idx + 0] = static_cast<int16_t>(s0);
    ss16[2 * slot_idx + 1] = static_cast<int16_t>(s1);
}

// Cooperatively stage NCOLS contiguous Q8_1 columns into LDS across `THREADS` threads.
template <int NCOLS, int THREADS = kMmvqThreads>
static __device__ __forceinline__ void stage_q8_1_contiguous(void* smem, const Q81Block* __restrict__ x, int dim,
                                                             int8_t*& sx, float*& sd, int16_t*& ss16) {
    partition_stage_smem(smem, NCOLS, dim, sx, sd, ss16);
    const int tot = NCOLS * (dim >> 5);
    for (int b = static_cast<int>(threadIdx.x); b < tot; b += THREADS) {
        stage_q8_1_block(x + b, b, sx, sd, ss16);
    }
    __syncthreads();
}

// Decode 8 scale/min pairs from Q4_K / Q5_K 12-byte packed scales[] array.
static __device__ __forceinline__ void decode_k4_scales(const uint8_t* scales, int (&sc)[8], int (&mn)[8]) {
    const uint32_t w0 = ld32_a2(scales + 0);
    const uint32_t w1 = ld32_a2(scales + 4);
    const uint32_t w2 = ld32_a2(scales + 8);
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

// Compute per-lane partial dot products of one GGUF weight row `wrow` against `NCOLS` LDS-staged Q8_1 columns.
// Caller reduces each acc[j] with `gfx906::subwarp_sum<TPR>(acc[j])`.
template <int TYPE, int NCOLS, int TPR>
static __device__ __forceinline__ void row_dot(const uint8_t* __restrict__ wrow, const int8_t* __restrict__ sx,
                                               const float* __restrict__ sd, const int16_t* __restrict__ ss16,
                                               int dim, int lane, float (&acc)[NCOLS]) {
    const int nb32 = dim >> 5;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) acc[j] = 0.0f;

    if constexpr (TYPE == kTypeQ8_0) {
        const Q80Block* wr = reinterpret_cast<const Q80Block*>(wrow);
        for (int b = lane; b < nb32; b += TPR) {
            const Q80Block* blk = wr + b;
            const float dw = __half2float(blk->d);
            const int w0 = static_cast<int>(ld32_a2(blk->qs +  0)), w1 = static_cast<int>(ld32_a2(blk->qs +  4));
            const int w2 = static_cast<int>(ld32_a2(blk->qs +  8)), w3 = static_cast<int>(ld32_a2(blk->qs + 12));
            const int w4 = static_cast<int>(ld32_a2(blk->qs + 16)), w5 = static_cast<int>(ld32_a2(blk->qs + 20));
            const int w6 = static_cast<int>(ld32_a2(blk->qs + 24)), w7 = static_cast<int>(ld32_a2(blk->qs + 28));
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const int bidx = j * nb32 + b;
                const int4* xv = reinterpret_cast<const int4*>(sx + static_cast<std::size_t>(bidx) * 32);
                const int4 x0 = xv[0], x1 = xv[1];
                int s = sdot4(w0, x0.x, 0);
                s = sdot4(w1, x0.y, s);
                s = sdot4(w2, x0.z, s);
                s = sdot4(w3, x0.w, s);
                s = sdot4(w4, x1.x, s);
                s = sdot4(w5, x1.y, s);
                s = sdot4(w6, x1.z, s);
                s = sdot4(w7, x1.w, s);
                acc[j] = fmaf(dw * sd[bidx], static_cast<float>(s), acc[j]);
            }
        }
    } else if constexpr (TYPE == kTypeQ4_0) {
        const Q40Block* wr = reinterpret_cast<const Q40Block*>(wrow);
        for (int b = lane; b < nb32; b += TPR) {
            const Q40Block* blk = wr + b;
            const float dw = __half2float(blk->d);
            const uint32_t q0 = ld32_a2(blk->qs +  0), q1 = ld32_a2(blk->qs +  4);
            const uint32_t q2 = ld32_a2(blk->qs +  8), q3 = ld32_a2(blk->qs + 12);
            const int lo0 = static_cast<int>(q0 & 0x0F0F0F0Fu), hi0 = static_cast<int>((q0 >> 4) & 0x0F0F0F0Fu);
            const int lo1 = static_cast<int>(q1 & 0x0F0F0F0Fu), hi1 = static_cast<int>((q1 >> 4) & 0x0F0F0F0Fu);
            const int lo2 = static_cast<int>(q2 & 0x0F0F0F0Fu), hi2 = static_cast<int>((q2 >> 4) & 0x0F0F0F0Fu);
            const int lo3 = static_cast<int>(q3 & 0x0F0F0F0Fu), hi3 = static_cast<int>((q3 >> 4) & 0x0F0F0F0Fu);
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const int bidx = j * nb32 + b;
                const int4* xv = reinterpret_cast<const int4*>(sx + static_cast<std::size_t>(bidx) * 32);
                const int4 x0 = xv[0], x1 = xv[1];
                int s = sdot4(lo0, x0.x, 0);
                s = sdot4(lo1, x0.y, s);
                s = sdot4(lo2, x0.z, s);
                s = sdot4(lo3, x0.w, s);
                s = sdot4(hi0, x1.x, s);
                s = sdot4(hi1, x1.y, s);
                s = sdot4(hi2, x1.z, s);
                s = sdot4(hi3, x1.w, s);
                const int xsum = static_cast<int>(ss16[2 * bidx]) + static_cast<int>(ss16[2 * bidx + 1]);
                acc[j] = fmaf(dw * sd[bidx], static_cast<float>(s - 8 * xsum), acc[j]);
            }
        }
    } else if constexpr (TYPE == kTypeIQ4_NL) {
        const IQ4NLBlock* wr = reinterpret_cast<const IQ4NLBlock*>(wrow);
        for (int b = lane; b < nb32; b += TPR) {
            const IQ4NLBlock* blk = wr + b;
            const float dw = __half2float(blk->d);
            const uint32_t q0 = ld32_a2(blk->qs +  0), q1 = ld32_a2(blk->qs +  4);
            const uint32_t q2 = ld32_a2(blk->qs +  8), q3 = ld32_a2(blk->qs + 12);
            const int lo0 = iq4nl_lut4(q0), hi0 = iq4nl_lut4(q0 >> 4);
            const int lo1 = iq4nl_lut4(q1), hi1 = iq4nl_lut4(q1 >> 4);
            const int lo2 = iq4nl_lut4(q2), hi2 = iq4nl_lut4(q2 >> 4);
            const int lo3 = iq4nl_lut4(q3), hi3 = iq4nl_lut4(q3 >> 4);
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const int bidx = j * nb32 + b;
                const int4* xv = reinterpret_cast<const int4*>(sx + static_cast<std::size_t>(bidx) * 32);
                const int4 x0 = xv[0], x1 = xv[1];
                int s = sdot4(lo0, x0.x, 0);
                s = sdot4(lo1, x0.y, s);
                s = sdot4(lo2, x0.z, s);
                s = sdot4(lo3, x0.w, s);
                s = sdot4(hi0, x1.x, s);
                s = sdot4(hi1, x1.y, s);
                s = sdot4(hi2, x1.z, s);
                s = sdot4(hi3, x1.w, s);
                acc[j] = fmaf(dw * sd[bidx], static_cast<float>(s), acc[j]);
            }
        }
    } else if constexpr (TYPE == kTypeQ4_K) {
        const int nb256 = dim >> 8;
        const Q4KBlock* wr = reinterpret_cast<const Q4KBlock*>(wrow);
        for (int b = lane; b < nb256; b += TPR) {
            const Q4KBlock* blk = wr + b;
            const float2 dm = __half22float2(blk->dm);
            int sc[8], mn[8];
            decode_k4_scales(blk->scales, sc, mn);
            float sum_d[NCOLS], sum_m[NCOLS];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) { sum_d[j] = 0.0f; sum_m[j] = 0.0f; }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint8_t* qp = blk->qs + 32 * c;
                const uint32_t q[8] = {
                    ld32_a2(qp +  0), ld32_a2(qp +  4), ld32_a2(qp +  8), ld32_a2(qp + 12),
                    ld32_a2(qp + 16), ld32_a2(qp + 20), ld32_a2(qp + 24), ld32_a2(qp + 28)
                };
                const int sb0 = 2 * c, sb1 = 2 * c + 1;
                const int sc0 = sc[sb0], sc1 = sc[sb1], mn0 = mn[sb0], mn1 = mn[sb1];
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    const int b0 = j * nb32 + b * 8 + sb0;
                    const int b1 = b0 + 1;
                    const int4* x0p = reinterpret_cast<const int4*>(sx + static_cast<std::size_t>(b0) * 32);
                    const int4* x1p = reinterpret_cast<const int4*>(sx + static_cast<std::size_t>(b1) * 32);
                    const int4 xa0 = x0p[0], xa1 = x0p[1], xb0 = x1p[0], xb1 = x1p[1];
                    int d0 = sdot4(static_cast<int>(q[0] & 0x0F0F0F0Fu), xa0.x, 0);
                    d0 = sdot4(static_cast<int>(q[1] & 0x0F0F0F0Fu), xa0.y, d0);
                    d0 = sdot4(static_cast<int>(q[2] & 0x0F0F0F0Fu), xa0.z, d0);
                    d0 = sdot4(static_cast<int>(q[3] & 0x0F0F0F0Fu), xa0.w, d0);
                    d0 = sdot4(static_cast<int>(q[4] & 0x0F0F0F0Fu), xa1.x, d0);
                    d0 = sdot4(static_cast<int>(q[5] & 0x0F0F0F0Fu), xa1.y, d0);
                    d0 = sdot4(static_cast<int>(q[6] & 0x0F0F0F0Fu), xa1.z, d0);
                    d0 = sdot4(static_cast<int>(q[7] & 0x0F0F0F0Fu), xa1.w, d0);

                    int d1 = sdot4(static_cast<int>((q[0] >> 4) & 0x0F0F0F0Fu), xb0.x, 0);
                    d1 = sdot4(static_cast<int>((q[1] >> 4) & 0x0F0F0F0Fu), xb0.y, d1);
                    d1 = sdot4(static_cast<int>((q[2] >> 4) & 0x0F0F0F0Fu), xb0.z, d1);
                    d1 = sdot4(static_cast<int>((q[3] >> 4) & 0x0F0F0F0Fu), xb0.w, d1);
                    d1 = sdot4(static_cast<int>((q[4] >> 4) & 0x0F0F0F0Fu), xb1.x, d1);
                    d1 = sdot4(static_cast<int>((q[5] >> 4) & 0x0F0F0F0Fu), xb1.y, d1);
                    d1 = sdot4(static_cast<int>((q[6] >> 4) & 0x0F0F0F0Fu), xb1.z, d1);
                    d1 = sdot4(static_cast<int>((q[7] >> 4) & 0x0F0F0F0Fu), xb1.w, d1);

                    const float xd0 = sd[b0], xd1 = sd[b1];
                    const int s0 = static_cast<int>(ss16[2 * b0]) + static_cast<int>(ss16[2 * b0 + 1]);
                    const int s1 = static_cast<int>(ss16[2 * b1]) + static_cast<int>(ss16[2 * b1 + 1]);
                    sum_d[j] = fmaf(xd0, static_cast<float>(d0 * sc0), fmaf(xd1, static_cast<float>(d1 * sc1), sum_d[j]));
                    sum_m[j] = fmaf(xd0, static_cast<float>(s0 * mn0), fmaf(xd1, static_cast<float>(s1 * mn1), sum_m[j]));
                }
            }
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) acc[j] += dm.x * sum_d[j] - dm.y * sum_m[j];
        }
    } else if constexpr (TYPE == kTypeQ5_K) {
        const int nb256 = dim >> 8;
        const Q5KBlock* wr = reinterpret_cast<const Q5KBlock*>(wrow);
        for (int b = lane; b < nb256; b += TPR) {
            const Q5KBlock* blk = wr + b;
            const float2 dm = __half22float2(blk->dm);
            int sc[8], mn[8];
            decode_k4_scales(blk->scales, sc, mn);
            const uint32_t qh[8] = {
                ld32_a2(blk->qh +  0), ld32_a2(blk->qh +  4), ld32_a2(blk->qh +  8), ld32_a2(blk->qh + 12),
                ld32_a2(blk->qh + 16), ld32_a2(blk->qh + 20), ld32_a2(blk->qh + 24), ld32_a2(blk->qh + 28)
            };
            float sum_d[NCOLS], sum_m[NCOLS];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) { sum_d[j] = 0.0f; sum_m[j] = 0.0f; }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint8_t* qp = blk->qs + 32 * c;
                const uint32_t q[8] = {
                    ld32_a2(qp +  0), ld32_a2(qp +  4), ld32_a2(qp +  8), ld32_a2(qp + 12),
                    ld32_a2(qp + 16), ld32_a2(qp + 20), ld32_a2(qp + 24), ld32_a2(qp + 28)
                };
                const int sb0 = 2 * c, sb1 = 2 * c + 1;
                const int sc0 = sc[sb0], sc1 = sc[sb1], mn0 = mn[sb0], mn1 = mn[sb1];
                int v0[8], v1[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    v0[k] = static_cast<int>((q[k] & 0x0F0F0F0Fu) | (((qh[k] >> sb0) << 4) & 0x10101010u));
                    v1[k] = static_cast<int>(((q[k] >> 4) & 0x0F0F0F0Fu) | (((qh[k] >> sb1) << 4) & 0x10101010u));
                }
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    const int b0 = j * nb32 + b * 8 + sb0;
                    const int b1 = b0 + 1;
                    const int4* x0p = reinterpret_cast<const int4*>(sx + static_cast<std::size_t>(b0) * 32);
                    const int4* x1p = reinterpret_cast<const int4*>(sx + static_cast<std::size_t>(b1) * 32);
                    const int4 xa0 = x0p[0], xa1 = x0p[1], xb0 = x1p[0], xb1 = x1p[1];
                    int d0 = sdot4(v0[0], xa0.x, 0);
                    d0 = sdot4(v0[1], xa0.y, d0);
                    d0 = sdot4(v0[2], xa0.z, d0);
                    d0 = sdot4(v0[3], xa0.w, d0);
                    d0 = sdot4(v0[4], xa1.x, d0);
                    d0 = sdot4(v0[5], xa1.y, d0);
                    d0 = sdot4(v0[6], xa1.z, d0);
                    d0 = sdot4(v0[7], xa1.w, d0);

                    int d1 = sdot4(v1[0], xb0.x, 0);
                    d1 = sdot4(v1[1], xb0.y, d1);
                    d1 = sdot4(v1[2], xb0.z, d1);
                    d1 = sdot4(v1[3], xb0.w, d1);
                    d1 = sdot4(v1[4], xb1.x, d1);
                    d1 = sdot4(v1[5], xb1.y, d1);
                    d1 = sdot4(v1[6], xb1.z, d1);
                    d1 = sdot4(v1[7], xb1.w, d1);

                    const float xd0 = sd[b0], xd1 = sd[b1];
                    const int s0 = static_cast<int>(ss16[2 * b0]) + static_cast<int>(ss16[2 * b0 + 1]);
                    const int s1 = static_cast<int>(ss16[2 * b1]) + static_cast<int>(ss16[2 * b1 + 1]);
                    sum_d[j] = fmaf(xd0, static_cast<float>(d0 * sc0), fmaf(xd1, static_cast<float>(d1 * sc1), sum_d[j]));
                    sum_m[j] = fmaf(xd0, static_cast<float>(s0 * mn0), fmaf(xd1, static_cast<float>(s1 * mn1), sum_m[j]));
                }
            }
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) acc[j] += dm.x * sum_d[j] - dm.y * sum_m[j];
        }
    } else if constexpr (TYPE == kTypeQ6_K) {
        const int nb256 = dim >> 8;
        const Q6KBlock* wr = reinterpret_cast<const Q6KBlock*>(wrow);
        for (int b = lane; b < nb256; b += TPR) {
            const Q6KBlock* blk = wr + b;
            const float dw = __half2float(blk->d);
            float bsum[NCOLS];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) bsum[j] = 0.0f;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const uint8_t* ql = blk->ql + 64 * n;
                const uint8_t* qh = blk->qh + 32 * n;
                const int8_t* sc = blk->scales + 8 * n;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint32_t l0 = ld32_a2(ql + 16 * h + 0),      l1 = ld32_a2(ql + 16 * h + 4);
                    const uint32_t l2 = ld32_a2(ql + 16 * h + 8),      l3 = ld32_a2(ql + 16 * h + 12);
                    const uint32_t m0 = ld32_a2(ql + 32 + 16 * h + 0), m1 = ld32_a2(ql + 32 + 16 * h + 4);
                    const uint32_t m2 = ld32_a2(ql + 32 + 16 * h + 8), m3 = ld32_a2(ql + 32 + 16 * h + 12);
                    const uint32_t h0 = ld32_a2(qh + 16 * h + 0),      h1 = ld32_a2(qh + 16 * h + 4);
                    const uint32_t h2 = ld32_a2(qh + 16 * h + 8),      h3 = ld32_a2(qh + 16 * h + 12);

                    const int q0_0 = static_cast<int>((l0 & 0x0F0F0F0Fu) | ((h0 & 0x03030303u) << 4));
                    const int q0_1 = static_cast<int>((l1 & 0x0F0F0F0Fu) | ((h1 & 0x03030303u) << 4));
                    const int q0_2 = static_cast<int>((l2 & 0x0F0F0F0Fu) | ((h2 & 0x03030303u) << 4));
                    const int q0_3 = static_cast<int>((l3 & 0x0F0F0F0Fu) | ((h3 & 0x03030303u) << 4));
                    const int q1_0 = static_cast<int>((m0 & 0x0F0F0F0Fu) | ((h0 & 0x0C0C0C0Cu) << 2));
                    const int q1_1 = static_cast<int>((m1 & 0x0F0F0F0Fu) | ((h1 & 0x0C0C0C0Cu) << 2));
                    const int q1_2 = static_cast<int>((m2 & 0x0F0F0F0Fu) | ((h2 & 0x0C0C0C0Cu) << 2));
                    const int q1_3 = static_cast<int>((m3 & 0x0F0F0F0Fu) | ((h3 & 0x0C0C0C0Cu) << 2));
                    const int q2_0 = static_cast<int>(((l0 >> 4) & 0x0F0F0F0Fu) | (h0 & 0x30303030u));
                    const int q2_1 = static_cast<int>(((l1 >> 4) & 0x0F0F0F0Fu) | (h1 & 0x30303030u));
                    const int q2_2 = static_cast<int>(((l2 >> 4) & 0x0F0F0F0Fu) | (h2 & 0x30303030u));
                    const int q2_3 = static_cast<int>(((l3 >> 4) & 0x0F0F0F0Fu) | (h3 & 0x30303030u));
                    const int q3_0 = static_cast<int>(((m0 >> 4) & 0x0F0F0F0Fu) | ((h0 >> 2) & 0x30303030u));
                    const int q3_1 = static_cast<int>(((m1 >> 4) & 0x0F0F0F0Fu) | ((h1 >> 2) & 0x30303030u));
                    const int q3_2 = static_cast<int>(((m2 >> 4) & 0x0F0F0F0Fu) | ((h2 >> 2) & 0x30303030u));
                    const int q3_3 = static_cast<int>(((m3 >> 4) & 0x0F0F0F0Fu) | ((h3 >> 2) & 0x30303030u));
                    const int s0 = static_cast<int>(sc[0 + h]), s1 = static_cast<int>(sc[2 + h]);
                    const int s2 = static_cast<int>(sc[4 + h]), s3 = static_cast<int>(sc[6 + h]);
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) {
                        const int bbase = j * nb32 + b * 8 + 4 * n;
                        const int4 x0 = *reinterpret_cast<const int4*>(sx + static_cast<std::size_t>(bbase + 0) * 32 + 16 * h);
                        const int4 x1 = *reinterpret_cast<const int4*>(sx + static_cast<std::size_t>(bbase + 1) * 32 + 16 * h);
                        const int4 x2 = *reinterpret_cast<const int4*>(sx + static_cast<std::size_t>(bbase + 2) * 32 + 16 * h);
                        const int4 x3 = *reinterpret_cast<const int4*>(sx + static_cast<std::size_t>(bbase + 3) * 32 + 16 * h);

                        int d0 = sdot4(q0_0, x0.x, 0);
                        d0 = sdot4(q0_1, x0.y, d0);
                        d0 = sdot4(q0_2, x0.z, d0);
                        d0 = sdot4(q0_3, x0.w, d0);
                        d0 -= static_cast<int>(ss16[2 * (bbase + 0) + h]) << 5;

                        int d1 = sdot4(q1_0, x1.x, 0);
                        d1 = sdot4(q1_1, x1.y, d1);
                        d1 = sdot4(q1_2, x1.z, d1);
                        d1 = sdot4(q1_3, x1.w, d1);
                        d1 -= static_cast<int>(ss16[2 * (bbase + 1) + h]) << 5;

                        int d2 = sdot4(q2_0, x2.x, 0);
                        d2 = sdot4(q2_1, x2.y, d2);
                        d2 = sdot4(q2_2, x2.z, d2);
                        d2 = sdot4(q2_3, x2.w, d2);
                        d2 -= static_cast<int>(ss16[2 * (bbase + 2) + h]) << 5;

                        int d3 = sdot4(q3_0, x3.x, 0);
                        d3 = sdot4(q3_1, x3.y, d3);
                        d3 = sdot4(q3_2, x3.z, d3);
                        d3 = sdot4(q3_3, x3.w, d3);
                        d3 -= static_cast<int>(ss16[2 * (bbase + 3) + h]) << 5;

                        bsum[j] = fmaf(sd[bbase + 0], static_cast<float>(d0 * s0), bsum[j]);
                        bsum[j] = fmaf(sd[bbase + 1], static_cast<float>(d1 * s1), bsum[j]);
                        bsum[j] = fmaf(sd[bbase + 2], static_cast<float>(d2 * s2), bsum[j]);
                        bsum[j] = fmaf(sd[bbase + 3], static_cast<float>(d3 * s3), bsum[j]);
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) acc[j] = fmaf(dw, bsum[j], acc[j]);
        }
    } else if constexpr (TYPE == kTypeIQ4_XS) {
        const int nb256 = dim >> 8;
        const IQ4XSBlock* wr = reinterpret_cast<const IQ4XSBlock*>(wrow);
        for (int b = lane; b < nb256; b += TPR) {
            const IQ4XSBlock* blk = wr + b;
            const float dw = __half2float(blk->d);
            const uint32_t sh = static_cast<uint32_t>(blk->scales_h);
            const uint32_t sl = ld32_a2(blk->scales_l);
            float bsum[NCOLS];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) bsum[j] = 0.0f;
#pragma unroll
            for (int sb = 0; sb < 8; ++sb) {
                const int ls = static_cast<int>(((sl >> (4 * sb)) & 0xFu) | (((sh >> (2 * sb)) & 3u) << 4)) - 32;
                const uint8_t* qp = blk->qs + 16 * sb;
                const uint32_t q0 = ld32_a2(qp +  0), q1 = ld32_a2(qp +  4);
                const uint32_t q2 = ld32_a2(qp +  8), q3 = ld32_a2(qp + 12);
                const int lo0 = iq4nl_lut4(q0), hi0 = iq4nl_lut4(q0 >> 4);
                const int lo1 = iq4nl_lut4(q1), hi1 = iq4nl_lut4(q1 >> 4);
                const int lo2 = iq4nl_lut4(q2), hi2 = iq4nl_lut4(q2 >> 4);
                const int lo3 = iq4nl_lut4(q3), hi3 = iq4nl_lut4(q3 >> 4);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    const int bidx = j * nb32 + b * 8 + sb;
                    const int4* xv = reinterpret_cast<const int4*>(sx + static_cast<std::size_t>(bidx) * 32);
                    const int4 x0 = xv[0], x1 = xv[1];
                    int s = sdot4(lo0, x0.x, 0);
                    s = sdot4(lo1, x0.y, s);
                    s = sdot4(lo2, x0.z, s);
                    s = sdot4(lo3, x0.w, s);
                    s = sdot4(hi0, x1.x, s);
                    s = sdot4(hi1, x1.y, s);
                    s = sdot4(hi2, x1.z, s);
                    s = sdot4(hi3, x1.w, s);
                    bsum[j] = fmaf(sd[bidx], static_cast<float>(s * ls), bsum[j]);
                }
            }
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) acc[j] = fmaf(dw, bsum[j], acc[j]);
        }
    }
}

constexpr std::size_t row_bytes(int type, int dim) noexcept {
    switch (type) {
        case kTypeQ4_0:   return static_cast<std::size_t>(dim / 32)  * sizeof(Q40Block);
        case kTypeQ8_0:   return static_cast<std::size_t>(dim / 32)  * sizeof(Q80Block);
        case kTypeIQ4_NL: return static_cast<std::size_t>(dim / 32)  * sizeof(IQ4NLBlock);
        case kTypeQ4_K:   return static_cast<std::size_t>(dim / 256) * sizeof(Q4KBlock);
        case kTypeQ5_K:   return static_cast<std::size_t>(dim / 256) * sizeof(Q5KBlock);
        case kTypeQ6_K:   return static_cast<std::size_t>(dim / 256) * sizeof(Q6KBlock);
        case kTypeIQ4_XS: return static_cast<std::size_t>(dim / 256) * sizeof(IQ4XSBlock);
        default:          return 0;
    }
}

// Persistent grid-stride dense MMVQ kernel: Y[j, row] = dot(W[row, :], X[j, :]), j in [0..NCOLS).
template <int TYPE, int NCOLS, int TPR>
__global__ void __launch_bounds__(kMmvqThreads) mmvq_kernel(const uint8_t* __restrict__ w,
                                                            const Q81Block* __restrict__ x,
                                                            float* __restrict__ y, int n_in, int n_out) {
    extern __shared__ int4 gfx906_gguf_smem[];
    int8_t* sx;
    float* sd;
    int16_t* ss16;
    stage_q8_1_contiguous<NCOLS, kMmvqThreads>(gfx906_gguf_smem, x, n_in, sx, sd, ss16);

    constexpr int RPB = kMmvqThreads / TPR;
    const int lane = static_cast<int>(threadIdx.x) & (TPR - 1);
    const int rloc = static_cast<int>(threadIdx.x) / TPR;
    const int groups = (n_out + RPB - 1) / RPB;
    const std::size_t rb = row_bytes(TYPE, n_in);

    for (int g = static_cast<int>(blockIdx.x); g < groups; g += static_cast<int>(gridDim.x)) {
        const int row = g * RPB + rloc;
        float acc[NCOLS];
        if (row < n_out) {
            row_dot<TYPE, NCOLS, TPR>(w + static_cast<std::size_t>(row) * rb, sx, sd, ss16, n_in, lane, acc);
        } else {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) acc[j] = 0.0f;
        }
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const float v = subwarp_sum<TPR>(acc[j]);
            if (lane == 0 && row < n_out) y[static_cast<std::size_t>(j) * n_out + row] = v;
        }
    }
}

template <int TYPE, int NCOLS, int TPR>
inline void launch_mmvq_fixed(const void* w, const Q81Block* x, float* y, int n_in, int n_out,
                              int max_ctas, hipStream_t stream) {
    const std::size_t smem = stage_bytes(NCOLS, n_in);
    constexpr int RPB = kMmvqThreads / TPR;
    const int groups = (n_out + RPB - 1) / RPB;
    const int grid = (std::min)(groups, max_ctas > 0 ? max_ctas : groups);
    mmvq_kernel<TYPE, NCOLS, TPR><<<static_cast<unsigned>(grid), kMmvqThreads, smem, stream>>>(
        static_cast<const uint8_t*>(w), x, y, n_in, n_out);
}

template <int TYPE, int NCOLS>
inline void launch_mmvq_pick_tpr(const void* w, const Q81Block* x, float* y, int n_in, int n_out,
                                 int max_ctas, hipStream_t stream) {
    if constexpr (TYPE == kTypeQ8_0 || TYPE == kTypeQ4_0 || TYPE == kTypeIQ4_NL) {
        if (n_in >= 2048) launch_mmvq_fixed<TYPE, NCOLS, 16>(w, x, y, n_in, n_out, max_ctas, stream);
        else launch_mmvq_fixed<TYPE, NCOLS, 8>(w, x, y, n_in, n_out, max_ctas, stream);
    } else {
        if (n_in >= 2048) launch_mmvq_fixed<TYPE, NCOLS, 8>(w, x, y, n_in, n_out, max_ctas, stream);
        else launch_mmvq_fixed<TYPE, NCOLS, 4>(w, x, y, n_in, n_out, max_ctas, stream);
    }
}

// Standalone entry point for any GGUF engine. Splits `ncols` into LDS-fitting tiles automatically.
template <int TYPE>
inline bool launch_mmvq(const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                        int max_ctas, hipStream_t stream) {
    if (ncols < 1 || n_out < 1) return false;
    constexpr int kDiv = (TYPE == kTypeQ8_0 || TYPE == kTypeQ4_0 || TYPE == kTypeIQ4_NL) ? 32 : 256;
    if (n_in < kDiv || (n_in % kDiv) != 0) return false;
    const int mc = max_cols_for_smem(n_in);
    if (mc <= 0) return false;
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const std::size_t col_blocks = static_cast<std::size_t>(n_in / 32);
    for (int j = 0; j < ncols; j += mc) {
        const int nj = (ncols - j < mc) ? (ncols - j) : mc;
        const Q81Block* xj = x + static_cast<std::size_t>(j) * col_blocks;
        float* yj = y + static_cast<std::size_t>(j) * static_cast<std::size_t>(n_out);
        switch (nj) {
            case 1: launch_mmvq_pick_tpr<TYPE, 1>(w, xj, yj, n_in, n_out, max_ctas, stream); break;
            case 2: launch_mmvq_pick_tpr<TYPE, 2>(w, xj, yj, n_in, n_out, max_ctas, stream); break;
            case 3: launch_mmvq_pick_tpr<TYPE, 3>(w, xj, yj, n_in, n_out, max_ctas, stream); break;
            case 4: launch_mmvq_pick_tpr<TYPE, 4>(w, xj, yj, n_in, n_out, max_ctas, stream); break;
            case 5: launch_mmvq_pick_tpr<TYPE, 5>(w, xj, yj, n_in, n_out, max_ctas, stream); break;
            case 6: launch_mmvq_pick_tpr<TYPE, 6>(w, xj, yj, n_in, n_out, max_ctas, stream); break;
            case 7: launch_mmvq_pick_tpr<TYPE, 7>(w, xj, yj, n_in, n_out, max_ctas, stream); break;
            default: launch_mmvq_pick_tpr<TYPE, 8>(w, xj, yj, n_in, n_out, max_ctas, stream); break;
        }
    }
    return true;
}

}  // namespace gguf
}  // namespace gfx906

#endif  // __HIPCC__ || __HIP_PLATFORM_AMD__
