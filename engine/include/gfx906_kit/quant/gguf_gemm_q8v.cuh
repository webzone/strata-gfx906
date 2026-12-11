// gfx906_kit/quant/gguf_gemm_q8v.cuh - Direct-from-v4-Q8_0 INT8 sdot4 prefill GEMM (Q8V) for MI50/MI60 (gfx906).
//
// Q8V direct-from-v4 LDS staging, 128x64x128 tile geometry, 1D token-tile-first grid swizzle, and Split-K
// design adapted from MIT-licensed G0ldd1/ruby-gfx906 (Copyright (c) 2026 G0ldd1).
//
// Hardware profile on MI50 (gfx906, 53.6 TOPS INT8 sdot4, 64 KiB LDS/CU):
//   - Tile: BN=128 output rows x BT=64 tokens x KS=128 reduction elements, 256 threads (4 wave64s = 4 SIMDs/CU).
//   - LDS: lw[128][9] int4 (18,432 B) + lx[64][9] int4 (9,216 B) + lws[4][128] float (2,048 B) + lxd[4][64] float
//     (1,024 B) = 30,720 B <= 32 KiB -> 2 resident CTAs per CU.
//   - Zero weight dequantization scratch: reads v4 Q8_0 directly from VRAM via 1 KiB wave64 dwordx4 loads,
//     pre-issuing all global weight + activation + scale loads before LDS stores.
//   - Supports beta == 0.0f and beta == 1.0f, arbitrary ldy >= N, and auto Split-K for narrow/small-T shapes.
#pragma once

#include "../core/math_intrinsics.h"
#include "../core/mem_loads.h"
#include "../core/wave32_on_64.h"
#include "gguf_blocks.h"
#include "gguf_q8_fast.cuh"
#include "v4_layout.h"

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gfx906 {
namespace gemm {

// Quantize row-major FP16, BF16, or FP32 activations X[T, K] (stride ldx >= K) to split Q8 arrays:
//   xq[T, K]       (int8_t, contiguous)
//   xd[T, K / 32]  (float, FP32 block scale = amax / 127.0f)
// SrcKind: 0 = FP32, 1 = FP16 (uint16_t), 2 = BF16 (uint16_t).
template <typename SrcT, int SrcKind>
__global__ void __launch_bounds__(256) k_quant_to_q8_split(const SrcT* __restrict__ X, int64_t T, int64_t K,
                                                           int64_t ldx, int8_t* __restrict__ xq,
                                                           float* __restrict__ xd) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    const int64_t total = T * K;
    if (i >= total) return;
    const int64_t t = i / K;
    const int64_t k = i - t * K;
    float v;
    if constexpr (SrcKind == 1) {
        v = __half2float(*reinterpret_cast<const __half*>(X + t * ldx + k));
    } else if constexpr (SrcKind == 2) {
        const uint32_t bits = static_cast<uint32_t>(X[t * ldx + k]) << 16;
        v = __uint_as_float(bits);
    } else {
        v = static_cast<float>(X[t * ldx + k]);
    }
    const float amax = wave32_max_dpp(fabsf(v));
    const float d = amax / 127.0f;
    const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
    const int qi = amax > 0.0f ? static_cast<int>(roundf(v * inv_d)) : 0;
    const int8_t q = static_cast<int8_t>(qi < -127 ? -127 : (qi > 127 ? 127 : qi));
    xq[i] = q;
    if ((k & 31) == 0) {
        xd[t * (K >> 5) + (k >> 5)] = d;
    }
}

inline void quantize_f16_to_q8_split(const uint16_t* X_f16, int64_t T, int64_t K, int64_t ldx,
                                     int8_t* xq, float* xd, hipStream_t stream) {
    if (T <= 0 || K <= 0 || (K % 32) != 0) return;
    if (ldx <= 0) ldx = K;
    const int64_t total = T * K;
    const unsigned int grid = static_cast<unsigned int>((total + 255) / 256);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_quant_to_q8_split<uint16_t, 1>), dim3(grid), dim3(256), 0, stream,
                       X_f16, T, K, ldx, xq, xd);
}

inline void quantize_bf16_to_q8_split(const uint16_t* X_bf16, int64_t T, int64_t K, int64_t ldx,
                                      int8_t* xq, float* xd, hipStream_t stream) {
    if (T <= 0 || K <= 0 || (K % 32) != 0) return;
    if (ldx <= 0) ldx = K;
    const int64_t total = T * K;
    const unsigned int grid = static_cast<unsigned int>((total + 255) / 256);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_quant_to_q8_split<uint16_t, 2>), dim3(grid), dim3(256), 0, stream,
                       X_bf16, T, K, ldx, xq, xd);
}

inline void quantize_f32_to_q8_split(const float* X_f32, int64_t T, int64_t K, int64_t ldx,
                                     int8_t* xq, float* xd, hipStream_t stream) {
    if (T <= 0 || K <= 0 || (K % 32) != 0) return;
    if (ldx <= 0) ldx = K;
    const int64_t total = T * K;
    const unsigned int grid = static_cast<unsigned int>((total + 255) / 256);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_quant_to_q8_split<float, 0>), dim3(grid), dim3(256), 0, stream,
                       X_f32, T, K, ldx, xq, xd);
}

// Direct-from-v4-Q8_0 INT8 sdot4 GEMM: Y[T, N] = X[T, K] * W[N, K]^T (+ beta * Y when beta != 0).
// Preconditions: K % 128 == 0, kc % 128 == 0, W_v4 is valid v4 Q8_0 layout with N rows and K cols.
static __global__ void __launch_bounds__(256)
__attribute__((amdgpu_waves_per_eu(2, 2)))
k_gemm_q8v(const uint8_t* __restrict__ w_v4, std::size_t rg_bytes,
           const int8_t* __restrict__ xq, const float* __restrict__ xd,
           float* __restrict__ Y, int64_t N, int64_t K, int64_t T, int64_t ldy,
           float beta, int swz, int64_t kc, float* __restrict__ part) {
    constexpr int BN = 128;
    constexpr int BT = 64;
    constexpr int KS = 128;
    constexpr int KB = KS / 32;  // 4

    __shared__ int4 lw[BN][KS / 16 + 1];   // 18,432 B
    __shared__ int4 lx[BT][KS / 16 + 1];   //  9,216 B
    __shared__ float lws[KB][BN];          //  2,048 B
    __shared__ float lxd[KB][BT];          //  1,024 B

    const int tid = static_cast<int>(threadIdx.x);
    const int gx = static_cast<int>((N + BN - 1) / BN);
    const int gy = static_cast<int>((T + BT - 1) / BT);
    int n0, t0;
    if (swz) {
        // 2D strip swizzle (SWZ_T = 8 token tiles per strip): maximizes L2 weight reuse across <= 8
        // concurrent token tiles while spreading active CUs across N columns to avoid power-of-2
        // HBM/L2 channel camping on wide-N, short-K shapes (e.g. hc_up T=4096 N=8192 K=256).
        constexpr int SWZ_T = 8;
        const int bid = static_cast<int>(blockIdx.x);
        const int strip = bid / (gx * SWZ_T);
        const int strip_t0 = strip * SWZ_T;
        const int h = (gy - strip_t0 < SWZ_T) ? (gy - strip_t0) : SWZ_T;
        const int idx = bid - strip * (gx * SWZ_T);
        n0 = (idx / h) * BN;
        t0 = (strip_t0 + (idx % h)) * BT;
    } else {
        n0 = static_cast<int>(blockIdx.x) * BN;
        t0 = static_cast<int>(blockIdx.y) * BT;
    }
    const int rg = tid & 15;
    const int tg = tid >> 4;

    float acc[8][4] = {};
    const int64_t kb = static_cast<int64_t>(blockIdx.z) * kc;
    const int64_t ke = (kb + kc < K) ? (kb + kc) : K;

    const int r_load = tid & (BN - 1);
    const int s_load = tid >> 7;  // 0 or 1 (2 x 64-element superblocks = KS=128)
    const int64_t n_clamped = (n0 + r_load < N) ? (n0 + r_load) : (N - 1);
    const int64_t row_grp = n_clamped >> 6;
    const int row_lane = static_cast<int>(n_clamped & 63);
    const uint8_t* w_rg_base = w_v4 + static_cast<std::size_t>(row_grp) * rg_bytes;

    for (int64_t k0 = kb; k0 < ke; k0 += KS) {
        // Issue ALL global loads (v4 weights + activations + activation scales) before any LDS stores.
        const uint8_t* sb = w_rg_base + static_cast<std::size_t>((k0 >> 6) + s_load) * (17u * 256u);
        uint32_t w[17];
#pragma unroll
        for (int gi = 0; gi < 4; ++gi) {
            const u32x4 v = *as_global_ptr<u32x4>(sb + static_cast<std::size_t>(gi) * 1024u +
                                                  static_cast<std::size_t>(row_lane) * 16u);
            w[4 * gi + 0] = v.x;
            w[4 * gi + 1] = v.y;
            w[4 * gi + 2] = v.z;
            w[4 * gi + 3] = v.w;
        }
        w[16] = *as_global_ptr<uint32_t>(sb + 4096u + static_cast<std::size_t>(row_lane) * 4u);

        int4 rx[BT * (KS / 16) / 256];
#pragma unroll
        for (int u = 0; u < BT * (KS / 16) / 256; ++u) {
            const int i = tid + 256 * u;
            const int rr = i >> 3;
            const int cc = i & 7;
            const int64_t t_clamped = (t0 + rr < T) ? (t0 + rr) : (T - 1);
            const u32x4 vx = *as_global_ptr<u32x4>(xq + t_clamped * K + k0 + cc * 16);
            rx[u] = make_int4(static_cast<int>(vx.x), static_cast<int>(vx.y),
                              static_cast<int>(vx.z), static_cast<int>(vx.w));
        }
        const int64_t td_clamped = (t0 + (tid >> 2) < T) ? (t0 + (tid >> 2)) : (T - 1);
        const float rd = *as_global_ptr<float>(xd + td_clamped * (K >> 5) + (k0 >> 5) + (tid & 3));

        // Unpack block 0 (2-byte shifted) and block 1 (4-byte aligned) into LDS.
        int q[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            q[i] = static_cast<int>(alignbyte(w[i + 1], w[i], 2u));
        }
        lw[r_load][4 * s_load + 0] = make_int4(q[0], q[1], q[2], q[3]);
        lw[r_load][4 * s_load + 1] = make_int4(q[4], q[5], q[6], q[7]);
        lw[r_load][4 * s_load + 2] = make_int4(static_cast<int>(w[9]), static_cast<int>(w[10]),
                                               static_cast<int>(w[11]), static_cast<int>(w[12]));
        lw[r_load][4 * s_load + 3] = make_int4(static_cast<int>(w[13]), static_cast<int>(w[14]),
                                               static_cast<int>(w[15]), static_cast<int>(w[16]));
        lws[2 * s_load + 0][r_load] = v4::h2f_bits(w[0] & 0xFFFFu);
        lws[2 * s_load + 1][r_load] = v4::h2f_bits(w[8] >> 16);

#pragma unroll
        for (int u = 0; u < BT * (KS / 16) / 256; ++u) {
            const int i = tid + 256 * u;
            lx[i >> 3][i & 7] = rx[u];
        }
        lxd[tid & 3][tid >> 2] = rd;
        __syncthreads();

#pragma unroll
        for (int b = 0; b < KB; ++b) {
            int4 x[4][2];
            float d[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                x[j][0] = lx[tg + 16 * j][2 * b + 0];
                x[j][1] = lx[tg + 16 * j][2 * b + 1];
                d[j] = lxd[b][tg + 16 * j];
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int4 w0 = lw[rg + 16 * i][2 * b + 0];
                const int4 w1 = lw[rg + 16 * i][2 * b + 1];
                const float sa = lws[b][rg + 16 * i];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int s0 = sdot4_zero(w0.x, x[j][0].x);
                    s0 = sdot4(w0.y, x[j][0].y, s0);
                    s0 = sdot4(w0.z, x[j][0].z, s0);
                    s0 = sdot4(w0.w, x[j][0].w, s0);
                    s0 = sdot4(w1.x, x[j][1].x, s0);
                    s0 = sdot4(w1.y, x[j][1].y, s0);
                    s0 = sdot4(w1.z, x[j][1].z, s0);
                    s0 = sdot4(w1.w, x[j][1].w, s0);
                    acc[i][j] = fmaf(sa * d[j], static_cast<float>(s0), acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

    if (part != nullptr) {
        float* pz = part + static_cast<std::size_t>(blockIdx.z) * static_cast<std::size_t>(T) *
                           static_cast<std::size_t>(N);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int64_t n = n0 + rg + 16 * i;
            if (n >= N) continue;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int64_t t = t0 + tg + 16 * j;
                if (t < T) pz[t * N + n] = acc[i][j];
            }
        }
        return;
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int64_t n = n0 + rg + 16 * i;
        if (n >= N) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int64_t t = t0 + tg + 16 * j;
            if (t < T) {
                float* dst = Y + t * ldy + n;
                *dst = (beta == 0.0f) ? acc[i][j] : fmaf(beta, *dst, acc[i][j]);
            }
        }
    }
}

static __global__ void __launch_bounds__(256)
k_gemm_q8v_reduce(const float* __restrict__ part, int ks, int64_t N, int64_t T, int64_t ldy,
                  float beta, float* __restrict__ Y) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    const int64_t NT = N * T;
    if (idx >= NT) return;
    const int64_t t = idx / N;
    const int64_t n = idx - t * N;
    float s = part[idx];
    for (int z = 1; z < ks; ++z) {
        s += part[static_cast<std::size_t>(z) * static_cast<std::size_t>(NT) + static_cast<std::size_t>(idx)];
    }
    float* dst = Y + t * ldy + n;
    *dst = (beta == 0.0f) ? s : fmaf(beta, *dst, s);
}

inline int pick_q8v_split_k(int64_t N, int64_t K, int64_t T, float* splitk_part, std::size_t splitk_floats,
                            int forced_ks = 0) noexcept {
    if (splitk_part == nullptr || splitk_floats == 0 || N <= 0 || T <= 0 || K < 256) return 1;
    const int64_t gx = (N + 127) / 128;
    const int64_t gy = (T + 63) / 64;
    const int64_t tiles = gx * gy;
    int ks = forced_ks > 0 ? forced_ks : 1;
    if (forced_ks <= 0 && tiles < 120) {
        ks = static_cast<int>((120 + tiles - 1) / tiles);
        if (ks > 8) ks = 8;
        const int max_k_slices = static_cast<int>(K / 128);
        if (ks > max_k_slices) ks = max_k_slices;
    }
    const std::size_t nt = static_cast<std::size_t>(N) * static_cast<std::size_t>(T);
    while (ks > 1 && static_cast<std::size_t>(ks) * nt > splitk_floats) {
        --ks;
    }
    if (ks < 1) ks = 1;
    return ks;
}

inline bool launch_gemm_q8v(const void* W_v4, const v4::V4Layout& layout,
                            const int8_t* xq, const float* xd,
                            float* Y, int64_t T, int64_t ldy, float beta,
                            float* splitk_part, std::size_t splitk_floats,
                            hipStream_t stream, int forced_ks = 0, bool use_swizzle = true) {
    if (!layout.valid() || layout.type != gguf::kTypeQ8_0 || (layout.K % 128) != 0 ||
        W_v4 == nullptr || xq == nullptr || xd == nullptr || Y == nullptr || T <= 0) {
        return false;
    }
    const int64_t N = layout.N;
    const int64_t K = layout.K;
    if (ldy <= 0) ldy = N;
    if (ldy < N) return false;

    const int ks = pick_q8v_split_k(N, K, T, splitk_part, splitk_floats, forced_ks);
    const int64_t k_chunks = K / 128;
    const int64_t kc = ((k_chunks + ks - 1) / ks) * 128;
    const int real_ks = static_cast<int>((K + kc - 1) / kc);
    float* part = (real_ks > 1) ? splitk_part : nullptr;

    const int64_t gx = (N + 127) / 128;
    const int64_t gy = (T + 63) / 64;
    const int swz = use_swizzle ? 1 : 0;
    const dim3 grid = swz ? dim3(static_cast<unsigned int>(gx * gy), 1u, static_cast<unsigned int>(real_ks))
                          : dim3(static_cast<unsigned int>(gx), static_cast<unsigned int>(gy), static_cast<unsigned int>(real_ks));
    hipLaunchKernelGGL(k_gemm_q8v, grid, dim3(256), 0, stream,
                       static_cast<const uint8_t*>(W_v4), layout.rg_bytes,
                       xq, xd, Y, N, K, T, ldy, beta, swz, kc, part);
    if (real_ks > 1) {
        const unsigned int rgrid = static_cast<unsigned int>((N * T + 255) / 256);
        hipLaunchKernelGGL(k_gemm_q8v_reduce, dim3(rgrid), dim3(256), 0, stream,
                           part, real_ks, N, T, ldy, beta, Y);
    }
    return true;
}

}  // namespace gemm
}  // namespace gfx906

#endif  // __HIPCC__ || __HIP_PLATFORM_AMD__
