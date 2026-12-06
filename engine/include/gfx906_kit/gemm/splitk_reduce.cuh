// gfx906_kit/gemm/splitk_reduce.cuh - Split-K FP16 partial accumulator + vectorized FP32 store for MI50.
#pragma once

#include "../core/arch.h"

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>

namespace gfx906 {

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

template <int S>
inline void launch_reduce_widen_f16(const __half* partials, float* Y, int64_t T, int64_t N, int64_t ldy,
                                    int64_t stride_h, hipStream_t stream, int check_nf = 0,
                                    unsigned long long* nonfinite_counter = nullptr) {
    if (T <= 0 || N <= 0) return;
    const unsigned threads = align_wave64_threads(static_cast<unsigned>(N >> 3), 512u);
    reduce_widen_f16_kernel<S><<<static_cast<unsigned>(T), threads, 0, stream>>>(
        partials, Y, static_cast<int>(N), static_cast<int>(ldy), stride_h, check_nf, nonfinite_counter);
}

}  // namespace gfx906

#endif  // __HIPCC__ || __HIP_PLATFORM_AMD__
