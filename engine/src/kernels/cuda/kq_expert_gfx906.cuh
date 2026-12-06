// src/kernels/cuda/kq_expert_gfx906.cuh - Layer-2 Strata grouped MoE expert kernels on MI50 (gfx906).
//
// Opt-in via STRATA_KQ_EXPERT_GFX906=1 (default OFF; existing expert layouts stay byte-identical).
// Included by iq_kernels.cu under STRATA_HIP_GFX906.
//
// Layer-1 GGUF staging, sdot4 row dots, and wave64-safe sub-warp reductions come from
// include/gfx906_kit/gfx906_gguf_dot.cuh; this file owns only Strata's grouped expert schedule
// (NativeExpertLayout, grp_ptr/grp_start/ent_tok/ent_dst) and fused SwiGLU + q8_1 epilogue.
#pragma once

#if defined(STRATA_HIP_GFX906)

// Requires "gfx906_kit/gfx906_gguf_dot.cuh" included at file scope by the enclosing .cu file.
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace kq906_exp {

constexpr int THREADS = 256;
constexpr int GU_TPR = 8;                    // 256 / 8 = 32 (gate, up) pairs per CTA (= 1 q8_1 block of n_ff)
constexpr int GU_RPB = THREADS / GU_TPR;     // 32
constexpr int DN_TPR = 4;                    // 256 / 4 = 64 output rows per CTA
constexpr int DN_RPB = THREADS / DN_TPR;     // 64
constexpr int NT = 4;                        // entries staged per tile (matches LDS_NT)

static_assert(sizeof(block_q8_1) == sizeof(gfx906::gguf::Q81Block), "Q8_1 binary layout match");

template <int TG, int NTC>
__device__ __forceinline__ void gu_step(const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_up,
                                        const int8_t* __restrict__ sx, const float* __restrict__ sd,
                                        const int16_t* __restrict__ ss16, int dim, int sub, int rloc,
                                        float (&s_gate)[NT][GU_RPB], float (&s_up)[NT][GU_RPB]) {
    float sg[NTC], su[NTC];
    gfx906::gguf::row_dot<TG, NTC, GU_TPR>(w_gate, sx, sd, ss16, dim, sub, sg);
    gfx906::gguf::row_dot<TG, NTC, GU_TPR>(w_up,   sx, sd, ss16, dim, sub, su);
#pragma unroll
    for (int j = 0; j < NTC; ++j) {
        const float vg = gfx906::subwarp_sum<GU_TPR>(sg[j]);
        const float vu = gfx906::subwarp_sum<GU_TPR>(su[j]);
        if (sub == 0) { s_gate[j][rloc] = vg; s_up[j][rloc] = vu; }
    }
}

template <int TD, int NTC>
__device__ __forceinline__ void dn_step(const uint8_t* __restrict__ w_dn, const int8_t* __restrict__ sx,
                                        const float* __restrict__ sd, const int16_t* __restrict__ ss16,
                                        int dim, int sub, bool valid, int row, int c0, int64_t n_embd,
                                        const int32_t* __restrict__ ent_dst, float* __restrict__ out) {
    float acc[NTC];
    if (valid) {
        gfx906::gguf::row_dot<TD, NTC, DN_TPR>(w_dn, sx, sd, ss16, dim, sub, acc);
    } else {
#pragma unroll
        for (int j = 0; j < NTC; ++j) acc[j] = 0.0f;
    }
#pragma unroll
    for (int j = 0; j < NTC; ++j) {
        const float v = gfx906::subwarp_sum<DN_TPR>(acc[j]);
        if (sub == 0 && valid) out[std::size_t(ent_dst[c0 + j]) * n_embd + row] = v;
    }
}

template <int TG>
__global__ void __launch_bounds__(THREADS) gu_fused_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                           const int32_t* __restrict__ grp_start,
                                                           const int32_t* __restrict__ n_groups,
                                                           const int32_t* __restrict__ ent_tok,
                                                           const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                           block_q8_1* __restrict__ hq) {
    extern __shared__ int4 kq906_exp_smem[];
    __shared__ float s_gate[NT][GU_RPB];
    __shared__ float s_up[NT][GU_RPB];
    const int g = int(blockIdx.y);
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;

    const int tid = int(threadIdx.x);
    const int rloc = tid / GU_TPR, sub = tid & (GU_TPR - 1);
    const int warp = tid >> 5, lane = tid & 31;
    const int dim = int(L.n_embd), nb = dim >> 5, hb = int(L.n_ff >> 5);
    const int r0 = int(blockIdx.x) * GU_RPB;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const uint8_t* w_gate = blob + std::size_t(r0 + rloc) * L.gu_row;
    const uint8_t* w_up   = blob + L.up_off + std::size_t(r0 + rloc) * L.gu_row;

    int8_t* sx; float* sd; int16_t* ss16;
    gfx906::gguf::partition_stage_smem(kq906_exp_smem, NT, dim, sx, sd, ss16);

    for (int c0 = e0; c0 < e1; c0 += NT) {
        const int cn = (e1 - c0 < NT) ? (e1 - c0) : NT;
        __syncthreads();
        const int tot = cn * nb;
        for (int idx = tid; idx < tot; idx += THREADS) {
            const int j = idx / nb, b = idx - j * nb;
            const auto* xb = reinterpret_cast<const gfx906::gguf::Q81Block*>(xq + std::size_t(ent_tok[c0 + j]) * nb + b);
            gfx906::gguf::stage_q8_1_block(xb, idx, sx, sd, ss16);
        }
        __syncthreads();

        switch (cn) {
            case 1: gu_step<TG, 1>(w_gate, w_up, sx, sd, ss16, dim, sub, rloc, s_gate, s_up); break;
            case 2: gu_step<TG, 2>(w_gate, w_up, sx, sd, ss16, dim, sub, rloc, s_gate, s_up); break;
            case 3: gu_step<TG, 3>(w_gate, w_up, sx, sd, ss16, dim, sub, rloc, s_gate, s_up); break;
            default: gu_step<TG, 4>(w_gate, w_up, sx, sd, ss16, dim, sub, rloc, s_gate, s_up); break;
        }
        __syncthreads();

        if (warp < cn) {
            const float gg = s_gate[warp][lane];
            const float uu = s_up[warp][lane];
            const float xi = (gg / (1.0f + __expf(-gg))) * uu;
            const float amax = gfx906::wave32_max(fabsf(xi));
            const float sum  = gfx906::subwarp_sum<32>(xi);
            const float d = q8_1_finite(amax / 127.0f);
            const int8_t q = q8_1_quant(xi, d, amax);
            block_q8_1* y = hq + std::size_t(c0 + warp) * hb + int(blockIdx.x);
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
    }
}

template <int TD>
__global__ void __launch_bounds__(THREADS) down_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                       const int32_t* __restrict__ grp_start,
                                                       const int32_t* __restrict__ n_groups,
                                                       const int32_t* __restrict__ ent_dst,
                                                       const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                       float* __restrict__ out) {
    extern __shared__ int4 kq906_exp_smem[];
    const int g = int(blockIdx.y);
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;

    const int tid = int(threadIdx.x);
    const int rloc = tid / DN_TPR, sub = tid & (DN_TPR - 1);
    const int dim = int(L.n_ff), hb = dim >> 5;
    const int row = int(blockIdx.x) * DN_RPB + rloc;
    const bool valid = row < int(L.n_embd);
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const uint8_t* w_dn = blob + L.down_off + std::size_t(valid ? row : 0) * L.d_row;

    int8_t* sx; float* sd; int16_t* ss16;
    gfx906::gguf::partition_stage_smem(kq906_exp_smem, NT, dim, sx, sd, ss16);

    for (int c0 = e0; c0 < e1; c0 += NT) {
        const int cn = (e1 - c0 < NT) ? (e1 - c0) : NT;
        __syncthreads();
        const int tot = cn * hb;
        for (int idx = tid; idx < tot; idx += THREADS) {
            const int j = idx / hb, b = idx - j * hb;
            const auto* xb = reinterpret_cast<const gfx906::gguf::Q81Block*>(hq + std::size_t(c0 + j) * hb + b);
            gfx906::gguf::stage_q8_1_block(xb, idx, sx, sd, ss16);
        }
        __syncthreads();

        switch (cn) {
            case 1: dn_step<TD, 1>(w_dn, sx, sd, ss16, dim, sub, valid, row, c0, L.n_embd, ent_dst, out); break;
            case 2: dn_step<TD, 2>(w_dn, sx, sd, ss16, dim, sub, valid, row, c0, L.n_embd, ent_dst, out); break;
            case 3: dn_step<TD, 3>(w_dn, sx, sd, ss16, dim, sub, valid, row, c0, L.n_embd, ent_dst, out); break;
            default: dn_step<TD, 4>(w_dn, sx, sd, ss16, dim, sub, valid, row, c0, L.n_embd, ent_dst, out); break;
        }
    }
}

inline bool enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_KQ_EXPERT_GFX906");
        const bool yes = v != nullptr && v[0] != '\0' && std::atoi(v) > 0;
        if (yes)
            std::fprintf(stderr, "strata kq906_exp: MI50 gfx906 LDS-staged sdot4 MoE expert kernels active "
                                 "(STRATA_KQ_EXPERT_GFX906=1; Q4_K/Q5_K/Q6_K/IQ4_NL/Q8_0)\n");
        return yes;
    }();
    return on;
}

inline bool type_ok(int t, int64_t dim) {
    if (t == 8 || t == 20) return dim >= 32 && (dim % 32) == 0;
    if (t == 12 || t == 13 || t == 14) return dim >= 256 && (dim % 256) == 0;
    return false;
}

inline bool launch_gu(const NativeExpertLayout& L, int64_t cap_groups, cudaStream_t s,
                      const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                      const int32_t* ent_tok, const block_q8_1* X, block_q8_1* hq) {
    if (!enabled() || L.had_block != 0 || L.tail_off != 0 || (L.n_ff % GU_RPB) != 0 ||
        L.n_embd > 4096 || !type_ok(L.gu_type, L.n_embd))
        return false;
    const std::size_t sh = gfx906::gguf::stage_bytes(NT, int(L.n_embd));
    if (sh > gfx906::gguf::kMaxSmemBytes) return false;
    const dim3 grid(unsigned(L.n_ff / GU_RPB), unsigned(cap_groups));
    switch (L.gu_type) {
        case 8:  gu_fused_kernel<8><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); return true;
        case 12: gu_fused_kernel<12><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); return true;
        case 13: gu_fused_kernel<13><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); return true;
        case 14: gu_fused_kernel<14><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); return true;
        case 20: gu_fused_kernel<20><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); return true;
        default: return false;
    }
}

inline bool launch_down(const NativeExpertLayout& L, int64_t cap_groups, cudaStream_t s,
                        const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                        const int32_t* ent_dst, const block_q8_1* hq, float* out) {
    if (!enabled() || L.had_block != 0 || L.tail_off != 0 ||
        L.n_ff > 4096 || !type_ok(L.d_type, L.n_ff))
        return false;
    const std::size_t sh = gfx906::gguf::stage_bytes(NT, int(L.n_ff));
    if (sh > gfx906::gguf::kMaxSmemBytes) return false;
    const dim3 grid(unsigned((L.n_embd + DN_RPB - 1) / DN_RPB), unsigned(cap_groups));
    switch (L.d_type) {
        case 8:  down_kernel<8><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); return true;
        case 12: down_kernel<12><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); return true;
        case 13: down_kernel<13><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); return true;
        case 14: down_kernel<14><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); return true;
        case 20: down_kernel<20><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); return true;
        default: return false;
    }
}

}  // namespace kq906_exp

#endif  // STRATA_HIP_GFX906
