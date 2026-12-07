// gfx906_kit/gemm/bf16_compat.cuh - MI50 (gfx906) BF16->FP16 saturating cast and in-place FP16->FP32 row widen.
#pragma once

#include "../core/arch.h"

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>

namespace gfx906 {

// Saturated BF16 -> FP16 conversion (clamped to +/-65504; NaNs preserved).
static __global__ void bf16_to_f16_sat_kernel(const uint16_t* __restrict__ src, __half* __restrict__ dst, int64_t n) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const float f = __uint_as_float(static_cast<uint32_t>(src[i]) << 16);
        dst[i] = __float2half(isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f));
    }
}

// Vectorized in-place FP16 -> FP32 row widen.
// Preconditions: N <= 16384, (N & 7) == 0, (ldy & 3) == 0, ((uintptr_t)Y & 15u) == 0,
// blockDim.x == 256 (for N <= 8192) or 512 (for N <= 16384) — exact multiples of wave64.
static __global__ void widen_rows_f16_inplace_kernel(float* __restrict__ Y, int N, int ldy, int check_nf,
                                                     unsigned long long* __restrict__ nonfinite_counter) {
    float* row = Y + static_cast<int64_t>(blockIdx.x) * ldy;
    const uint4* h4 = reinterpret_cast<const uint4*>(row);
    float4* f4 = reinterpret_cast<float4*>(row);
    const int n8 = N >> 3;
    const int tid = threadIdx.x;
    const int stride = blockDim.x;
    uint4 v[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = tid + k * stride;
        if (idx < n8) v[k] = h4[idx];
    }
    __syncthreads();
    int bad = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = tid + k * stride;
        if (idx < n8) {
            const __half2* h2 = reinterpret_cast<const __half2*>(&v[k]);
            const float2 a = __half22float2(h2[0]);
            const float2 b = __half22float2(h2[1]);
            const float2 c = __half22float2(h2[2]);
            const float2 d = __half22float2(h2[3]);
            if (check_nf) {
                bad += (!isfinite(a.x)) + (!isfinite(a.y)) + (!isfinite(b.x)) + (!isfinite(b.y)) +
                       (!isfinite(c.x)) + (!isfinite(c.y)) + (!isfinite(d.x)) + (!isfinite(d.y));
            }
            f4[2 * idx + 0] = make_float4(a.x, a.y, b.x, b.y);
            f4[2 * idx + 1] = make_float4(c.x, c.y, d.x, d.y);
        }
    }
    if (check_nf && bad && nonfinite_counter != nullptr) {
        atomicAdd(nonfinite_counter, static_cast<unsigned long long>(bad));
    }
}

// Generic safe reverse-order in-place FP16 -> FP32 row widen for arbitrary N >= 1, ldy >= N
// (narrow matrices such as N=1, 4, 20, unaligned Y/ldy, or wide N > 16384).
static __global__ void widen_rows_f16_generic_kernel(float* __restrict__ Y, int64_t N, int64_t ldy, int check_nf,
                                                     unsigned long long* __restrict__ nonfinite_counter) {
    float* row = Y + static_cast<int64_t>(blockIdx.x) * ldy;
    const __half* h = reinterpret_cast<const __half*>(row);
    const int64_t nb = (N + static_cast<int64_t>(blockDim.x) - 1) / static_cast<int64_t>(blockDim.x);
    int bad = 0;
    for (int64_t b = nb - 1; b >= 0; --b) {
        const int64_t c = b * static_cast<int64_t>(blockDim.x) + static_cast<int64_t>(threadIdx.x);
        const float v = (c < N) ? __half2float(h[c]) : 0.0f;
        if (check_nf && c < N && !isfinite(v)) ++bad;
        __syncthreads();
        if (c < N) row[c] = v;
        __syncthreads();
    }
    if (check_nf && bad && nonfinite_counter != nullptr) {
        atomicAdd(nonfinite_counter, static_cast<unsigned long long>(bad));
    }
}

inline void launch_bf16_to_f16_sat(const uint16_t* src, __half* dst, int64_t n, hipStream_t stream) {
    if (n <= 0) return;
    const unsigned blocks = static_cast<unsigned>((std::min<int64_t>)(1024, (n + 255) / 256));
    bf16_to_f16_sat_kernel<<<blocks, 256u, 0, stream>>>(src, dst, n);
}

inline bool can_widen_rows_f16_inplace(int64_t N, int64_t ldy, const float* Y) noexcept {
    return N > 0 && N <= 16384 && (N & 7) == 0 && (ldy & 3) == 0 && (reinterpret_cast<uintptr_t>(Y) & 15u) == 0;
}

// Dispatches vectorized uint4->float4 widen when aligned and N <= 16384, else falls back to the
// reverse-order generic kernel so any N >= 1, ldy >= N widens safely in-place.
inline void launch_widen_rows_f16_inplace(float* Y, int64_t T, int64_t N, int64_t ldy, hipStream_t stream,
                                          int check_nf = 0, unsigned long long* nonfinite_counter = nullptr) {
    if (T <= 0 || N <= 0 || ldy < N) return;
    if (can_widen_rows_f16_inplace(N, ldy, Y)) {
        const unsigned blk = (N <= 8192) ? 256u : 512u;
        widen_rows_f16_inplace_kernel<<<static_cast<unsigned>(T), blk, 0, stream>>>(
            Y, static_cast<int>(N), static_cast<int>(ldy), check_nf, nonfinite_counter);
    } else {
        const unsigned blk = (N <= 64) ? 64u : 256u;
        widen_rows_f16_generic_kernel<<<static_cast<unsigned>(T), blk, 0, stream>>>(
            Y, N, ldy, check_nf, nonfinite_counter);
    }
}

}  // namespace gfx906

#endif  // __HIPCC__ || __HIP_PLATFORM_AMD__
