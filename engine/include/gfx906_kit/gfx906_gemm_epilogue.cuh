// gfx906_kit/gfx906_gemm_epilogue.cuh - Standalone MI50 (gfx906) FP16 GEMM conversion and widen kernels.
//
// Layer 1 (portable MI50 hardware kit): zero engine dependencies.
// MI50 lacks native BF16 GEMM ALUs and runs tuned Tensile kernels on FP16-in FP16-out (26.8 TFLOPS).
// These kernels let any rocBLAS/hipBLAS caller convert BF16->FP16 (saturated), widen FP16-out rows
// in place to FP32 with vectorized 16-byte loads/stores, and reduce Split-K FP16 partials to FP32.
#pragma once

#include "gfx906_primitives.h"

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)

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
// blockDim.x == 256 (for N <= 8192) or 512 (for N <= 16384) — both exact multiples of wave64.
// Each thread holds 32 halves (4 x uint4) in registers across a single __syncthreads() before writing 8 x float4.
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

// Split-K FP16 partial accumulator + vectorized FP32 store (S splits of stride_h halves each).
// Preconditions: (N & 7) == 0, (ldy & 3) == 0, ((uintptr_t)Y & 15u) == 0, ((uintptr_t)partials & 15u) == 0.
template <int S>
__global__ void reduce_widen_f16_kernel(const __half* __restrict__ partials, float* __restrict__ Y,
                                        int N, int ldy, int64_t stride_h, int check_nf,
                                        unsigned long long* __restrict__ nonfinite_counter) {
    const int row = blockIdx.x;
    float4* dst4 = reinterpret_cast<float4*>(Y + static_cast<int64_t>(row) * ldy);
    const int n8 = N >> 3;
    int bad = 0;
    for (int idx = threadIdx.x; idx < n8; idx += blockDim.x) {
        float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 s1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const uint4* src4 = reinterpret_cast<const uint4*>(partials + s * stride_h + static_cast<int64_t>(row) * N);
            const uint4 v = src4[idx];
            const __half2* h2 = reinterpret_cast<const __half2*>(&v);
            const float2 a = __half22float2(h2[0]);
            const float2 b = __half22float2(h2[1]);
            const float2 c = __half22float2(h2[2]);
            const float2 d = __half22float2(h2[3]);
            s0.x += a.x; s0.y += a.y; s0.z += b.x; s0.w += b.y;
            s1.x += c.x; s1.y += c.y; s1.z += d.x; s1.w += d.y;
        }
        if (check_nf) {
            bad += (!isfinite(s0.x)) + (!isfinite(s0.y)) + (!isfinite(s0.z)) + (!isfinite(s0.w)) +
                   (!isfinite(s1.x)) + (!isfinite(s1.y)) + (!isfinite(s1.z)) + (!isfinite(s1.w));
        }
        dst4[2 * idx + 0] = s0;
        dst4[2 * idx + 1] = s1;
    }
    if (check_nf && bad && nonfinite_counter != nullptr) {
        atomicAdd(nonfinite_counter, static_cast<unsigned long long>(bad));
    }
}

// ---- Host launch wrappers (enforce exact wave64 block sizes) -------------------------------------------
inline void launch_bf16_to_f16_sat(const uint16_t* src, __half* dst, int64_t n, hipStream_t stream) {
    if (n <= 0) return;
    const unsigned blocks = static_cast<unsigned>((std::min<int64_t>)(1024, (n + 255) / 256));
    bf16_to_f16_sat_kernel<<<blocks, 256u, 0, stream>>>(src, dst, n);
}

inline bool can_widen_rows_f16_inplace(int64_t N, int64_t ldy, const float* Y) noexcept {
    return N > 0 && N <= 16384 && (N & 7) == 0 && (ldy & 3) == 0 && (reinterpret_cast<uintptr_t>(Y) & 15u) == 0;
}

inline void launch_widen_rows_f16_inplace(float* Y, int64_t T, int64_t N, int64_t ldy, hipStream_t stream,
                                          int check_nf = 0, unsigned long long* nonfinite_counter = nullptr) {
    if (T <= 0 || N <= 0) return;
    const unsigned blk = (N <= 8192) ? 256u : 512u;
    widen_rows_f16_inplace_kernel<<<static_cast<unsigned>(T), blk, 0, stream>>>(
        Y, static_cast<int>(N), static_cast<int>(ldy), check_nf, nonfinite_counter);
}

template <int S>
inline void launch_reduce_widen_f16(const __half* partials, float* Y, int64_t T, int64_t N, int64_t ldy,
                                    int64_t stride_h, hipStream_t stream, int check_nf = 0,
                                    unsigned long long* nonfinite_counter = nullptr) {
    if (T <= 0 || N <= 0) return;
    const unsigned threads = static_cast<unsigned>((std::max<int64_t>)(64, (std::min<int64_t>)(512, (((N >> 3) + 63) & ~63))));
    reduce_widen_f16_kernel<S><<<static_cast<unsigned>(T), threads, 0, stream>>>(
        partials, Y, static_cast<int>(N), static_cast<int>(ldy), stride_h, check_nf, nonfinite_counter);
}

}  // namespace gfx906

#endif  // __HIPCC__ || __HIP_PLATFORM_AMD__
