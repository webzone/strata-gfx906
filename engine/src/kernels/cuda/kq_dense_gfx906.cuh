// src/kernels/cuda/kq_dense_gfx906.cuh - Layer-2 Strata dispatcher for MI50 (gfx906) dense decode MMVQ.
//
// Opt-in via STRATA_KQ_DENSE_GFX906=1 (default OFF; default kernels stay byte-identical).
// Delegates all GGUF LDS-staging, sdot4 dot math, and persistent MMVQ kernels to the standalone
// Layer-1 portable hardware kit in include/gfx906_kit/gfx906_gguf_dot.cuh.
#pragma once

#if defined(STRATA_HIP_GFX906)

// Requires "gfx906_kit/gfx906_gguf_dot.cuh" included at file scope by the enclosing .cu file.
#include <cstdio>
#include <cstdlib>

namespace kq906 {

inline int cu_count() {
    static int cache[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 60;
    }
    if (cache[dev] == 0) {
        int n = 0;
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && n > 0) cache[dev] = n;
        else { (void) cudaGetLastError(); cache[dev] = 60; }
    }
    return cache[dev];
}

inline int blocks_per_cu() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_KQ_DENSE_GFX906_BPCU");
        const int x = v ? std::atoi(v) : 0;
        return x > 0 ? x : 4;
    }();
    return env;
}

inline int mode() {
    static const int m = [] {
        const char* v = std::getenv("STRATA_KQ_DENSE_GFX906");
        const int x = (v != nullptr && v[0] != '\0') ? std::atoi(v) : 0;
        if (x == 1)
            std::fprintf(stderr, "strata kq906: MI50 gfx906 LDS-staged sdot4 dense MMVQ active "
                                 "(STRATA_KQ_DENSE_GFX906=1, tuned: Q8_0/Q4_0/IQ4_NL n_out>=512, Q5_K head n_out>=16384)\n");
        else if (x >= 2)
            std::fprintf(stderr, "strata kq906: MI50 gfx906 LDS-staged sdot4 dense MMVQ active "
                                 "(STRATA_KQ_DENSE_GFX906=%d, force-all: Q8_0/Q4_0/IQ4_NL/Q4_K/Q5_K/Q6_K/IQ4_XS)\n", x);
        return x;
    }();
    return m;
}

inline bool enabled() { return mode() > 0; }

template <int TYPE>
inline bool tuned_select(int n_out) {
    // Selection MUST depend only on (TYPE, n_out), never on ncols, so multi-column verify
    // stays bit-identical to single-column decode (multi_exact contract in native_mmvq.hpp).
    // Measured MI50 (gfx906, T5810) winning regimes vs default sdot4 mmvq:
    // - Q8_0 (8): 1.79x-3.12x faster in verify windows (ncols 4-6) when n_out>=512
    // - Q4_0 (2), IQ4_NL (20): 1.09x-1.92x faster at ncols>=2 when n_out>=512
    // - Q5_K (13): 1.06x-1.51x faster across ALL ncols 1..8 on large-row heads (n_out>=16384)
    if constexpr (TYPE == 8 || TYPE == 2 || TYPE == 20) return n_out >= 512;
    else if constexpr (TYPE == 13) return n_out >= 16384;
    else return false;
}

template <int TYPE>
inline bool launch(const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    const int m = mode();
    if (m <= 0) return false;
    if (m == 1 && !tuned_select<TYPE>(n_out)) return false;
    return gfx906::gguf::launch_mmvq<TYPE>(w, x_q8_1, y, n_in, n_out, ncols,
                                           cu_count() * blocks_per_cu(), static_cast<hipStream_t>(stream));
}

}  // namespace kq906

#endif  // STRATA_HIP_GFX906
