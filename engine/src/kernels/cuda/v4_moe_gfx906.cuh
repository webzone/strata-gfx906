// src/kernels/cuda/v4_moe_gfx906.cuh - Wave64 1-lane-per-row v4 grouped MoE decode kernels for MI50/MI60 (gfx906).
//
// Included once by iq_kernels.cu inside its anonymous namespace under STRATA_HIP_GFX906, after i8_expert.cuh.
// Covers all 13 v4-eligible expert quant formats:
//   Q8_0(8), Q4_K(12), Q5_K(13), Q6_K(14), IQ2_XXS(16), IQ2_XS(17), IQ3_XXS(18),
//   IQ4_NL(20), IQ3_S(21), IQ2_S(22), IQ4_XS(23), IQ1_M(29), Q2_0(42).
//
// Design:
//   - Every physical wave64 processes 64 consecutive rows (1 lane = 1 row) with 100%-coalesced v4 loads.
//   - Q8_1 activations are read through explicit address_space(4) ConstScalarPtr<int> (SMEM scalar broadcast;
//     zero activation LDS).
//   - Gate + Up + SwiGLU + Q8_1 quantization are fused into ONE launch (`v4_moe_gu_kernel`), writing only
//     `hq` directly at offset 0 of `scratch` (zero intermediate gate/up/h global traffic).
//   - Down (`v4_moe_down_kernel`) dynamically chooses 1, 2, or 4 wave64s per block so no wave sits idle when
//     K=512 has 1 or 2 superblocks, and writes directly to `out[ent_dst[e]]` with 256 B coalesced stores.
#pragma once

#if defined(STRATA_HIP_GFX906)

namespace v4_moe906 {

constexpr int kMaxChunk = 4;

__host__ __device__ constexpr bool has_kit_sb_dot(int t) {
    return t == 8 || t == 12 || t == 13 || t == 14 || t == 20 || t == 23;
}

__host__ __device__ constexpr bool is_iq_hoist_type(int t) {
    return t == 16 || t == 17 || t == 18 || t == 21 || t == 22 || t == 29;
}

__device__ __forceinline__ int readfirst_i32(int v) {
    return __builtin_amdgcn_readfirstlane(v);
}

// Compute dot product of decoded 32-value weight sub-block (q[8], m0, m1, base, minv) against NC indirect Q8_1 blocks.
template <int T, int NC>
__device__ __forceinline__ void v4_subblock_acc(const uint32_t (&q)[8], int m0, int m1, float base, float minv,
                                                const gfx906::ConstScalarPtr<int> (&yt)[NC], int q8_int_off,
                                                float (&acc)[NC]) {
#pragma unroll
    for (int t = 0; t < NC; ++t) {
        gfx906::ConstScalarPtr<int> yb = yt[t] + q8_int_off;
        const uint32_t ds = static_cast<uint32_t>(yb[0]);
        const float dy = gfx906::v4::h2f_bits(ds & 0xFFFFu);
        int s0 = i8_dot0(static_cast<int>(q[0]), yb[1]);
        s0 = gfx906::sdot4(static_cast<int>(q[1]), yb[2], s0);
        s0 = gfx906::sdot4(static_cast<int>(q[2]), yb[3], s0);
        s0 = gfx906::sdot4(static_cast<int>(q[3]), yb[4], s0);
        int idot;
        if constexpr (i8_two_scales(T)) {
            int s1 = i8_dot0(static_cast<int>(q[4]), yb[5]);
            s1 = gfx906::sdot4(static_cast<int>(q[5]), yb[6], s1);
            s1 = gfx906::sdot4(static_cast<int>(q[6]), yb[7], s1);
            s1 = gfx906::sdot4(static_cast<int>(q[7]), yb[8], s1);
            idot = __mul24(s0, m0) + __mul24(s1, m1);
        } else {
            s0 = gfx906::sdot4(static_cast<int>(q[4]), yb[5], s0);
            s0 = gfx906::sdot4(static_cast<int>(q[5]), yb[6], s0);
            s0 = gfx906::sdot4(static_cast<int>(q[6]), yb[7], s0);
            s0 = gfx906::sdot4(static_cast<int>(q[7]), yb[8], s0);
            if constexpr (i8_unit_scale(T)) idot = s0;
            else if constexpr (i8_wide_scale(T)) idot = s0 * m0;
            else idot = __mul24(s0, m0);
        }
        acc[t] = fmaf(static_cast<float>(idot), base * dy, acc[t]);
        if constexpr (i8_min_type(T)) {
            const float sy = gfx906::v4::h2f_bits(ds >> 16);
            acc[t] = fmaf(minv, sy, acc[t]);
        }
    }
}

// Hoisted block-scale dot product for one 256-value GGUF IQ block `bi` (types 16, 17, 18, 21, 22, 29).
// Uses L1/L2-cached v4 loads (`load_word_cached`) and carries boundary words across sub-blocks ib=0..7 so
// every 16 B lane quad stays hot in L1 (1.0x HBM traffic) and each sequential word issues exactly 1 load.
template <int T, int NC>
__device__ __forceinline__ void v4_iq_block_dot(const uint8_t* mat_base, size_t rg_bytes, int rg, int lane, int bi,
                                                const gfx906::ConstScalarPtr<int> (&yt)[NC],
                                                const uint32_t* s_grid, const uint2* s_sg, const uint32_t (&kv)[4],
                                                float (&acc)[NC]) {
    constexpr int BS = i8_block_bytes(T);
    constexpr int G = (BS % 4 == 0) ? 1 : 2;
    constexpr int W = (G * BS) / 4;
    const int v4_sb = (G == 2) ? (bi >> 1) : bi;
    const int bo = (G == 2) ? ((bi & 1) * BS) : 0;
    const uint8_t* const sbp = mat_base + static_cast<size_t>(rg) * rg_bytes +
                               static_cast<size_t>(v4_sb) * static_cast<size_t>(W * 256);

    const bool unal = ((bo + 2) & 3) != 0;
    uint32_t h_d16 = 0, h_a = 0, h_b = 0, h_c = 0, h_d = 0;
    uint32_t qp0 = 0, qp1 = 0, sp = 0;
    if constexpr (T == 16 || T == 17 || T == 18 || T == 21 || T == 22) {
        const uint32_t w_bo = gfx906::v4::load_word_cached<W>(sbp, bo >> 2, lane);
        h_d16 = unal ? (w_bo & 0xFFFFu) : (w_bo >> 16);
        qp0 = w_bo;
    }
    if constexpr (T == 17) {
        h_a = gfx906::v4::v4_rd32<W>(sbp, bo + 66, lane);
        h_b = gfx906::v4::v4_rd32<W>(sbp, bo + 70, lane);
    } else if constexpr (T == 18) {
        if (unal) sp = gfx906::v4::load_word_cached<W>(sbp, (bo + 66) >> 2, lane);
    } else if constexpr (T == 21) {
        h_a = gfx906::v4::v4_rd32<W>(sbp, bo + 66, lane);
        h_b = gfx906::v4::v4_rd32<W>(sbp, bo + 70, lane);
        h_c = gfx906::v4::v4_rd32<W>(sbp, bo + 106, lane);
        if (unal) sp = gfx906::v4::load_word_cached<W>(sbp, (bo + 74) >> 2, lane);
    } else if constexpr (T == 22) {
        h_a = gfx906::v4::v4_rd32<W>(sbp, bo + 66, lane);
        h_b = gfx906::v4::v4_rd32<W>(sbp, bo + 70, lane);
        h_c = gfx906::v4::v4_rd32<W>(sbp, bo + 74, lane);
        h_d = gfx906::v4::v4_rd32<W>(sbp, bo + 78, lane);
        if (unal) qp1 = gfx906::v4::load_word_cached<W>(sbp, (bo + 34) >> 2, lane);
    } else if constexpr (T == 29) {
        h_a = gfx906::v4::load_word_cached<14>(sbp, 12, lane);
        h_b = gfx906::v4::load_word_cached<14>(sbp, 13, lane);
    }

#pragma unroll 1
    for (int ib = 0; ib < 8; ++ib) {
        uint32_t r[I8NR<T>];
        if constexpr (T == 16 || T == 17 || T == 18 || T == 21) {
            const int qw = ((bo + 2) >> 2) + 2 * ib;
            if (unal) {
                const uint32_t c0 = gfx906::v4::load_word_cached<W>(sbp, qw + 1, lane);
                const uint32_t c1 = gfx906::v4::load_word_cached<W>(sbp, qw + 2, lane);
                r[0] = gfx906::alignbyte(c0, qp0, 2u);
                r[1] = gfx906::alignbyte(c1, c0, 2u);
                qp0 = c1;
            } else {
                r[0] = gfx906::v4::load_word_cached<W>(sbp, qw, lane);
                r[1] = gfx906::v4::load_word_cached<W>(sbp, qw + 1, lane);
            }
            if constexpr (T == 16) {
                r[2] = h_d16;
            } else if constexpr (T == 17) {
                r[2] = h_d16;
                r[3] = (((ib < 4) ? h_a : h_b) >> (8 * (ib & 3))) & 0xFFu;
            } else if constexpr (T == 18) {
                const int sw = ((bo + 66) >> 2) + ib;
                if (unal) {
                    const uint32_t cs = gfx906::v4::load_word_cached<W>(sbp, sw + 1, lane);
                    r[2] = gfx906::alignbyte(cs, sp, 2u);
                    sp = cs;
                } else {
                    r[2] = gfx906::v4::load_word_cached<W>(sbp, sw, lane);
                }
                r[3] = h_d16;
            } else {  // T == 21
                const int sw = ((bo + 74) >> 2) + ib;
                if (unal) {
                    const uint32_t cs = gfx906::v4::load_word_cached<W>(sbp, sw + 1, lane);
                    r[2] = gfx906::alignbyte(cs, sp, 2u);
                    sp = cs;
                } else {
                    r[2] = gfx906::v4::load_word_cached<W>(sbp, sw, lane);
                }
                r[3] = h_d16;
                r[4] = (((ib < 4) ? h_a : h_b) >> (8 * (ib & 3))) & 0xFFu;
                r[5] = (h_c >> (8 * (ib >> 1))) & 0xFFu;
            }
        } else if constexpr (T == 22) {
            const int qw0 = ((bo + 2) >> 2) + ib;
            const int qw1 = ((bo + 34) >> 2) + ib;
            if (unal) {
                const uint32_t c0 = gfx906::v4::load_word_cached<W>(sbp, qw0 + 1, lane);
                const uint32_t c1 = gfx906::v4::load_word_cached<W>(sbp, qw1 + 1, lane);
                r[0] = gfx906::alignbyte(c0, qp0, 2u);
                r[1] = gfx906::alignbyte(c1, qp1, 2u);
                qp0 = c0;
                qp1 = c1;
            } else {
                r[0] = gfx906::v4::load_word_cached<W>(sbp, qw0, lane);
                r[1] = gfx906::v4::load_word_cached<W>(sbp, qw1, lane);
            }
            r[2] = h_d16;
            r[3] = (((ib < 4) ? h_a : h_b) >> (8 * (ib & 3))) & 0xFFu;
            r[4] = (((ib < 4) ? h_c : h_d) >> (8 * (ib & 3))) & 0xFFu;
        } else if constexpr (T == 29) {
            r[0] = gfx906::v4::load_word_cached<14>(sbp, ib, lane);
            r[1] = gfx906::v4::v4_rd16<14>(sbp, 32 + 2 * ib, lane);
            r[2] = h_a;
            r[3] = h_b;
        }
        uint32_t w[I8NW<T>], q[8];
        int m0, m1;
        float base, minv = 0.0f;
        i8_pack<T>(r, ib, w);
        i8_convert<T>(w, s_grid, s_sg, kv, q, m0, m1, base, ib, &minv);
        v4_subblock_acc<T, NC>(q, m0, m1, base, minv, yt, (bi * 8 + ib) * 9, acc);
    }
}

// 128-bit load_sb<9> fast path for one v4 Q2_0 superblock (2 Q2_0 blocks = 128 values = 4 Q8_1 blocks).
template <int NC>
__device__ __forceinline__ void v4_q2_0_sb_dot(const uint8_t* mat_base, size_t rg_bytes, int rg, int lane, int v4_sb,
                                               const gfx906::ConstScalarPtr<int> (&yt)[NC], float (&acc)[NC]) {
    const uint8_t* const sbp = mat_base + static_cast<size_t>(rg) * rg_bytes +
                               static_cast<size_t>(v4_sb) * static_cast<size_t>(9 * 256);
    uint32_t wb[9];
    gfx906::v4::load_sb<9>(sbp, lane, wb);
    const uint32_t kv[4] = {0, 0, 0, 0};
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        const int bo = b * 18;
        const uint32_t d16 = gfx906::v4::rd16<9>(wb, bo);
#pragma unroll
        for (int ib = 0; ib < 2; ++ib) {
            uint32_t r[I8NR<42>], w[I8NW<42>], q[8];
            r[0] = gfx906::v4::rd32<9>(wb, bo + 2 + 8 * ib);
            r[1] = gfx906::v4::rd32<9>(wb, bo + 6 + 8 * ib);
            r[2] = d16;
            int m0, m1;
            float base, minv = 0.0f;
            i8_pack<42>(r, ib, w);
            i8_convert<42>(w, nullptr, nullptr, kv, q, m0, m1, base, ib, &minv);
            v4_subblock_acc<42, NC>(q, m0, m1, base, minv, yt, (v4_sb * 4 + b * 2 + ib) * 9, acc);
        }
    }
}

// Indirect-activation dot accumulation along K for a single matrix (`mat_base`, `K` elements) by `wave` of `NW` waves.
template <int T, int NW, int NC>
__device__ __forceinline__ void v4_mat_dot_indirect(const uint8_t* mat_base, size_t rg_bytes, int K, int rg, int lane,
                                                    int wave, const gfx906::ConstScalarPtr<int> (&yt)[NC],
                                                    const uint32_t* s_grid, const uint2* s_sg, const uint32_t (&kv)[4],
                                                    float (&acc)[NC]) {
    if constexpr (has_kit_sb_dot(T)) {
        constexpr int BE = gfx906::gguf::block_elems(T);
        constexpr int BB = gfx906::gguf::block_bytes(T);
        constexpr int G = gfx906::v4::superblock_g(BB);
        constexpr int W = (G * BB) / 4;
        constexpr int SB_Q8 = (G * BE) / 32;
        const int nsb = (K / BE) / G;
        const uint8_t* const rg_ptr = mat_base + static_cast<size_t>(rg) * rg_bytes;
        for (int sb = wave; sb < nsb; sb += NW) {
            const uint8_t* const sbp = rg_ptr + static_cast<size_t>(sb) * static_cast<size_t>(W * 256);
            gfx906::v4::detail::sb_dot_dispatch_indirect<T, NC>(sbp, lane, yt, sb * SB_Q8 * 9, acc);
        }
    } else if constexpr (is_iq_hoist_type(T)) {
        const int nb = K / 256;
        for (int bi = wave; bi < nb; bi += NW) {
            v4_iq_block_dot<T, NC>(mat_base, rg_bytes, rg, lane, bi, yt, s_grid, s_sg, kv, acc);
        }
    } else if constexpr (T == 42) {
        const int nsb = K / 128;
        for (int sb = wave; sb < nsb; sb += NW) {
            v4_q2_0_sb_dot<NC>(mat_base, rg_bytes, rg, lane, sb, yt, acc);
        }
    }
}

// Contiguous-activation down dot accumulation along K (`hq` has constant stride `ystride_i` ints between entries).
template <int T, int NW, int NC>
__device__ __forceinline__ void v4_mat_dot_contig(const uint8_t* mat_base, size_t rg_bytes, int K, int rg, int lane,
                                                  int wave, gfx906::ConstScalarPtr<int> y0, int64_t ystride_i,
                                                  const uint32_t* s_grid, const uint2* s_sg, const uint32_t (&kv)[4],
                                                  float (&acc)[NC]) {
    if constexpr (has_kit_sb_dot(T)) {
        constexpr int BE = gfx906::gguf::block_elems(T);
        constexpr int BB = gfx906::gguf::block_bytes(T);
        constexpr int G = gfx906::v4::superblock_g(BB);
        constexpr int W = (G * BB) / 4;
        constexpr int SB_Q8 = (G * BE) / 32;
        const int nsb = (K / BE) / G;
        const uint8_t* const rg_ptr = mat_base + static_cast<size_t>(rg) * rg_bytes;
        for (int sb = wave; sb < nsb; sb += NW) {
            const uint8_t* const sbp = rg_ptr + static_cast<size_t>(sb) * static_cast<size_t>(W * 256);
            gfx906::v4::detail::sb_dot_dispatch<T, NC>(sbp, lane, y0 + sb * SB_Q8 * 9, ystride_i, acc);
        }
    } else {
        gfx906::ConstScalarPtr<int> yt[NC];
#pragma unroll
        for (int t = 0; t < NC; ++t) yt[t] = y0 + static_cast<int64_t>(t) * ystride_i;
        v4_mat_dot_indirect<T, NW, NC>(mat_base, rg_bytes, K, rg, lane, wave, yt, s_grid, s_sg, kv, acc);
    }
}

template <int T, int NT>
__device__ __forceinline__ void v4_load_tables(int tid, uint32_t* s_grid, uint2* s_sg, uint32_t (&kv)[4]) {
    if constexpr (is_iq_hoist_type(T)) {
        const uint32_t* src = i8_grid_src<T>();
        for (int i = tid; i < i8_grid_words(T); i += NT) s_grid[i] = src[i];
    }
    if constexpr (i8_sign_type(T)) {
        for (int b = tid; b < 256; b += NT) {
            uint32_t sb = static_cast<uint32_t>(b);
            if constexpr (T != 21 && T != 22) sb = (sb & 127u) | ((static_cast<uint32_t>(__popc(sb & 127u)) & 1u) << 7);
            uint32_t mlo = 0, mhi = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                mlo |= ((sb >> k) & 1u) ? (0xFFu << (8 * k)) : 0u;
                mhi |= ((sb >> (4 + k)) & 1u) ? (0xFFu << (8 * k)) : 0u;
            }
            s_sg[b] = make_uint2(mlo, mhi);
        }
    }
    kv[0] = kv[1] = kv[2] = kv[3] = 0u;
    if constexpr (T == 20 || T == 23) {
        const uint32_t* t = reinterpret_cast<const uint32_t*>(kvalues_iq4nl);
#pragma unroll
        for (int i = 0; i < 4; ++i) kv[i] = t[i];
    }
}

// ---- Kernel 1: Fused Gate + Up + SwiGLU + Q8_1 quantization (4 wave64s = 256 threads per 64-row group) ----
// Waves 0..1 compute gate and waves 2..3 compute up concurrently (halving accumulator VGPRs, I-cache size, and
// LDS reduction footprint while sharing SMEM activations), then waves 0..NC-1 quantize tokens in parallel.
template <int T>
__global__ void __launch_bounds__(256, 2)
v4_moe_gu_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                 const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                 const block_q8_1* __restrict__ xq, NativeExpertLayout L, block_q8_1* __restrict__ hq) {
    const int g = static_cast<int>(blockIdx.y);
    if (g >= *n_groups) return;
    const int e_lo = grp_start[g];
    const int e_hi = grp_start[g + 1];
    if (e_lo >= e_hi) return;

    constexpr int kGridW = is_iq_hoist_type(T) ? i8_grid_words(T) : 1;
    constexpr int kSgW = i8_sign_type(T) ? 256 : 1;
    __shared__ uint32_t s_grid[kGridW];
    __shared__ uint2 s_sg[kSgW];
    __shared__ float s_red[4][kMaxChunk][64];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 63;
    const int wave = tid >> 6;
    const int is_up = wave >> 1;
    const int sub_wave = wave & 1;
    const int rg = static_cast<int>(blockIdx.x);
    const int K = static_cast<int>(L.n_embd);
    const int xb = K / 32;
    const int hb = static_cast<int>(L.n_ff) / 32;
    const size_t rg_bytes = 64u * L.gu_row;

    uint32_t kv[4];
    v4_load_tables<T, 256>(tid, s_grid, s_sg, kv);
    if constexpr (is_iq_hoist_type(T) || i8_sign_type(T)) __syncthreads();

    const uint8_t* const blob = gfx906::uniform_ptr(reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[g])));
    const uint8_t* const mat_p = is_up ? (blob + L.up_off) : blob;

    for (int e0 = e_lo; e0 < e_hi; e0 += kMaxChunk) {
        const int cn = min(kMaxChunk, e_hi - e0);
        auto run_chunk = [&](auto ntc_tag) {
            constexpr int NC = decltype(ntc_tag)::value;
            gfx906::ConstScalarPtr<int> yt[NC];
#pragma unroll
            for (int t = 0; t < NC; ++t) {
                const int tok = readfirst_i32(ent_tok[e0 + t]);
                yt[t] = gfx906::as_const_scalar_ptr<int>(xq + static_cast<size_t>(tok) * xb);
            }
            float acc[NC];
#pragma unroll
            for (int t = 0; t < NC; ++t) acc[t] = 0.0f;

            v4_mat_dot_indirect<T, 2, NC>(mat_p, rg_bytes, K, rg, lane, sub_wave, yt, s_grid, s_sg, kv, acc);

#pragma unroll
            for (int t = 0; t < NC; ++t) s_red[wave][t][lane] = acc[t];
            __syncthreads();
            if (wave < NC) {
                const int t = wave;
                const float gv = s_red[0][t][lane] + s_red[1][t][lane];
                const float uv = s_red[2][t][lane] + s_red[3][t][lane];
                const float xi = (gv / (1.0f + __expf(-gv))) * uv;
                float amax = fabsf(xi), sum = xi;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    amax = fmaxf(amax, __shfl_xor(amax, o, 32));
                    sum += __shfl_xor(sum, o, 32);
                }
                const float d = q8_1_finite(amax / 127.0f);
                const int8_t qi = q8_1_quant(xi, d, amax);
                block_q8_1* dst_b = hq + static_cast<size_t>(e0 + t) * hb + (2 * rg + (lane >> 5));
                dst_b->qs[lane & 31] = qi;
                if ((lane & 31) == 0) dst_b->ds = q8_1_ds(d, sum);
            }
            if (e0 + kMaxChunk < e_hi) __syncthreads();
        };
        switch (cn) {
            case 1: run_chunk(std::integral_constant<int, 1>{}); break;
            case 2: run_chunk(std::integral_constant<int, 2>{}); break;
            case 3: run_chunk(std::integral_constant<int, 3>{}); break;
            default: run_chunk(std::integral_constant<int, 4>{}); break;
        }
    }
}

// ---- Kernel 2: Coalesced wave64 Down projection (NW in {1, 2, 4} wave64s per 64-row group) ----
// Target 2 waves/SIMD (128 VGPR cap, 8 waves/CU) across all NW values with 0 VGPR spills.
template <int T, int NW>
__global__ void __launch_bounds__(NW * 64, 2)
v4_moe_down_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                   const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                   const block_q8_1* __restrict__ hq, NativeExpertLayout L, float* __restrict__ out) {
    const int g = static_cast<int>(blockIdx.y);
    if (g >= *n_groups) return;
    const int e_lo = grp_start[g];
    const int e_hi = grp_start[g + 1];
    if (e_lo >= e_hi) return;

    constexpr int kGridW = is_iq_hoist_type(T) ? i8_grid_words(T) : 1;
    constexpr int kSgW = i8_sign_type(T) ? 256 : 1;
    constexpr int kRedW = (NW > 1) ? (NW - 1) : 1;
    __shared__ uint32_t s_grid[kGridW];
    __shared__ uint2 s_sg[kSgW];
    __shared__ float s_red[kRedW][kMaxChunk][64];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 63;
    const int wave = (NW > 1) ? (tid >> 6) : 0;
    const int rg = static_cast<int>(blockIdx.x);
    const int K = static_cast<int>(L.n_ff);
    const int hb = K / 32;
    const int64_t ystride_i = static_cast<int64_t>(hb) * 9;
    const size_t rg_bytes = 64u * L.d_row;

    uint32_t kv[4];
    v4_load_tables<T, NW * 64>(tid, s_grid, s_sg, kv);
    if constexpr (is_iq_hoist_type(T) || i8_sign_type(T)) __syncthreads();

    const uint8_t* const blob = gfx906::uniform_ptr(reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[g])));
    const uint8_t* const down_p = blob + L.down_off;

    for (int e0 = e_lo; e0 < e_hi; e0 += kMaxChunk) {
        const int cn = min(kMaxChunk, e_hi - e0);
        auto run_chunk = [&](auto ntc_tag) {
            constexpr int NC = decltype(ntc_tag)::value;
            gfx906::ConstScalarPtr<int> y0 = gfx906::as_const_scalar_ptr<int>(hq + static_cast<size_t>(e0) * hb);
            float acc[NC];
#pragma unroll
            for (int t = 0; t < NC; ++t) acc[t] = 0.0f;

            v4_mat_dot_contig<T, NW, NC>(down_p, rg_bytes, K, rg, lane, wave, y0, ystride_i, s_grid, s_sg, kv, acc);

            if constexpr (NW > 1) {
                if (wave > 0) {
#pragma unroll
                    for (int t = 0; t < NC; ++t) s_red[wave - 1][t][lane] = acc[t];
                }
                __syncthreads();
                if (wave == 0) {
#pragma unroll
                    for (int t = 0; t < NC; ++t) {
                        float val = acc[t];
#pragma unroll
                        for (int w = 0; w < NW - 1; ++w) val += s_red[w][t][lane];
                        const int dst = readfirst_i32(ent_dst[e0 + t]);
                        out[static_cast<size_t>(dst) * L.n_embd + static_cast<size_t>(rg) * 64 + lane] = val;
                    }
                }
                if (e0 + kMaxChunk < e_hi) __syncthreads();
            } else {
#pragma unroll
                for (int t = 0; t < NC; ++t) {
                    const int dst = readfirst_i32(ent_dst[e0 + t]);
                    out[static_cast<size_t>(dst) * L.n_embd + static_cast<size_t>(rg) * 64 + lane] = acc[t];
                }
            }
        };
        switch (cn) {
            case 1: run_chunk(std::integral_constant<int, 1>{}); break;
            case 2: run_chunk(std::integral_constant<int, 2>{}); break;
            case 3: run_chunk(std::integral_constant<int, 3>{}); break;
            default: run_chunk(std::integral_constant<int, 4>{}); break;
        }
    }
}

template <int T>
void launch_down_t(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                   const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq, float* out,
                   int64_t cap_groups, cudaStream_t s) {
    const dim3 gd(static_cast<unsigned>(L.n_embd / 64), static_cast<unsigned>(cap_groups));
    int n_work = 4;
    if constexpr (has_kit_sb_dot(T)) {
        constexpr int BE = gfx906::gguf::block_elems(T);
        constexpr int G = gfx906::v4::superblock_g(gfx906::gguf::block_bytes(T));
        n_work = static_cast<int>((L.n_ff / BE) / G);
    } else if constexpr (is_iq_hoist_type(T)) {
        n_work = static_cast<int>(L.n_ff / 256);
    } else if constexpr (T == 42) {
        n_work = static_cast<int>(L.n_ff / 128);
    }
    if (n_work <= 1) {
        v4_moe_down_kernel<T, 1><<<gd, 64, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    } else if (n_work == 2) {
        v4_moe_down_kernel<T, 2><<<gd, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    } else {
        v4_moe_down_kernel<T, 4><<<gd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    }
}

inline bool launch_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                           const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
                           int64_t cap_groups, int64_t cap_entries, const void* x_q8_1, void* scratch,
                           float* out, void* stream, int phase) {
    if (!L.v4 || L.gu_nib || L.tail_off != 0 || L.had_block != 0) return false;
    if ((L.n_ff % 64) != 0 || (L.n_embd % 64) != 0) return false;
    if (!v4_repack_gfx906_expert_layer_eligible(L.gu_type, L.d_type, L.n_embd, L.n_ff,
                                                L.up_off, L.down_off, L.tail_off, L.had_block)) {
        return false;
    }
    (void) cap_entries;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const block_q8_1* X = static_cast<const block_q8_1*>(x_q8_1);
    // Fused gate+up+SwiGLU+Q8_1 writes only hq directly at offset 0 of scratch (never gate/up/h floats).
    block_q8_1* hq = static_cast<block_q8_1*>(scratch);

    if (phase != 2) {
        const dim3 ggu(static_cast<unsigned>(L.n_ff / 64), static_cast<unsigned>(cap_groups));
        switch (L.gu_type) {
            case 8:  v4_moe_gu_kernel<8><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 12: v4_moe_gu_kernel<12><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 13: v4_moe_gu_kernel<13><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 14: v4_moe_gu_kernel<14><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 16: v4_moe_gu_kernel<16><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 17: v4_moe_gu_kernel<17><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 18: v4_moe_gu_kernel<18><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 20: v4_moe_gu_kernel<20><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 21: v4_moe_gu_kernel<21><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 22: v4_moe_gu_kernel<22><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 23: v4_moe_gu_kernel<23><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 29: v4_moe_gu_kernel<29><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 42: v4_moe_gu_kernel<42><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            default: return false;
        }
    }
    if (phase == 1 || phase == 3) return true;

    switch (L.d_type) {
        case 8:  launch_down_t<8>(L, grp_ptr, grp_start, n_groups, ent_dst, hq, out, cap_groups, s); break;
        case 12: launch_down_t<12>(L, grp_ptr, grp_start, n_groups, ent_dst, hq, out, cap_groups, s); break;
        case 13: launch_down_t<13>(L, grp_ptr, grp_start, n_groups, ent_dst, hq, out, cap_groups, s); break;
        case 14: launch_down_t<14>(L, grp_ptr, grp_start, n_groups, ent_dst, hq, out, cap_groups, s); break;
        case 16: launch_down_t<16>(L, grp_ptr, grp_start, n_groups, ent_dst, hq, out, cap_groups, s); break;
        case 17: launch_down_t<17>(L, grp_ptr, grp_start, n_groups, ent_dst, hq, out, cap_groups, s); break;
        case 18: launch_down_t<18>(L, grp_ptr, grp_start, n_groups, ent_dst, hq, out, cap_groups, s); break;
        case 20: launch_down_t<20>(L, grp_ptr, grp_start, n_groups, ent_dst, hq, out, cap_groups, s); break;
        case 21: launch_down_t<21>(L, grp_ptr, grp_start, n_groups, ent_dst, hq, out, cap_groups, s); break;
        case 22: launch_down_t<22>(L, grp_ptr, grp_start, n_groups, ent_dst, hq, out, cap_groups, s); break;
        case 23: launch_down_t<23>(L, grp_ptr, grp_start, n_groups, ent_dst, hq, out, cap_groups, s); break;
        case 29: launch_down_t<29>(L, grp_ptr, grp_start, n_groups, ent_dst, hq, out, cap_groups, s); break;
        case 42: launch_down_t<42>(L, grp_ptr, grp_start, n_groups, ent_dst, hq, out, cap_groups, s); break;
        default: return false;
    }
    return true;
}

}  // namespace v4_moe906

#endif  // STRATA_HIP_GFX906
