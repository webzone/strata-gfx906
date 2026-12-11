// gfx906_kit/quant/v4_repack.cuh - Host and on-GPU lossless v4 repack, unpack, and Q8_0 dequant bridges.
//
// Layout algorithm adapted from MIT-licensed G0ldd1/ruby-gfx906 (Copyright (c) 2026 G0ldd1).
#pragma once

#include "v4_layout.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include "../core/math_intrinsics.h"
#include "../core/mem_loads.h"
#include "gguf_q8_fast.cuh"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#endif

namespace gfx906 {
namespace v4 {

// Host lossless repack: raw row-major GGUF (`n_mat * N * L.row_bytes` bytes) -> v4 (`L.bytes` bytes).
inline bool pack_host(const V4Layout& L, const uint8_t* src, uint8_t* dst) {
    if (!L.valid() || src == nullptr || dst == nullptr) return false;
    std::memset(dst, 0, L.bytes);
    const int64_t nsb = L.nsb();
    for (int64_t m = 0; m < L.n_mat; ++m) {
        const uint8_t* msrc = src + static_cast<std::size_t>(m) * static_cast<std::size_t>(L.N) * L.row_bytes;
        uint8_t* mdst = dst + static_cast<std::size_t>(m) * L.mat_bytes;
        for (int64_t r = 0; r < L.N; ++r) {
            const uint8_t* row = msrc + static_cast<std::size_t>(r) * L.row_bytes;
            for (int64_t sb = 0; sb < nsb; ++sb) {
                const int nw = L.words(sb);
                for (int w = 0; w < nw; ++w) {
                    const std::size_t src_off = (static_cast<std::size_t>(sb) * static_cast<std::size_t>(L.W) +
                                                 static_cast<std::size_t>(w)) * 4u;
                    const std::size_t copy_n = (src_off + 4u <= L.row_bytes) ? 4u : (L.row_bytes - src_off);
                    std::memcpy(mdst + word_offset(L, r, sb, w), row + src_off, copy_n);
                }
            }
        }
    }
    return true;
}

// Host lossless unpack: v4 (`L.bytes` bytes) -> raw row-major GGUF (`n_mat * N * L.row_bytes` bytes).
inline bool unpack_host(const V4Layout& L, const uint8_t* src, uint8_t* dst) {
    if (!L.valid() || src == nullptr || dst == nullptr) return false;
    const int64_t nsb = L.nsb();
    for (int64_t m = 0; m < L.n_mat; ++m) {
        const uint8_t* msrc = src + static_cast<std::size_t>(m) * L.mat_bytes;
        uint8_t* mdst = dst + static_cast<std::size_t>(m) * static_cast<std::size_t>(L.N) * L.row_bytes;
        for (int64_t r = 0; r < L.N; ++r) {
            uint8_t* row = mdst + static_cast<std::size_t>(r) * L.row_bytes;
            for (int64_t sb = 0; sb < nsb; ++sb) {
                const int nw = L.words(sb);
                for (int w = 0; w < nw; ++w) {
                    const std::size_t dst_off = (static_cast<std::size_t>(sb) * static_cast<std::size_t>(L.W) +
                                                 static_cast<std::size_t>(w)) * 4u;
                    const std::size_t copy_n = (dst_off + 4u <= L.row_bytes) ? 4u : (L.row_bytes - dst_off);
                    std::memcpy(row + dst_off, msrc + word_offset(L, r, sb, w), copy_n);
                }
            }
        }
    }
    return true;
}

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)

// GPU lossless pack kernel: 1 wave64 block per (row_group, superblock, matrix).
static __global__ void __launch_bounds__(64) k_v4_pack_gpu(V4Layout L, const uint8_t* __restrict__ src,
                                                           uint8_t* __restrict__ dst) {
    const int64_t rg = static_cast<int64_t>(blockIdx.x);
    const int64_t sb = static_cast<int64_t>(blockIdx.y);
    const int64_t m = static_cast<int64_t>(blockIdx.z);
    const int lane = static_cast<int>(threadIdx.x);
    const int64_t row = (rg << 6) + lane;
    const bool valid_row = row < L.N;

    const uint8_t* msrc = src + static_cast<std::size_t>(m) * static_cast<std::size_t>(L.N) * L.row_bytes;
    const uint8_t* rsrc = valid_row ? (msrc + static_cast<std::size_t>(row) * L.row_bytes) : nullptr;
    uint8_t* mdst = dst + static_cast<std::size_t>(m) * L.mat_bytes;
    uint8_t* dsb = mdst + static_cast<std::size_t>(rg) * L.rg_bytes +
                   static_cast<std::size_t>(sb) * static_cast<std::size_t>(L.W) * 256u;

    auto read_u32_clamped = [&](std::size_t off) -> uint32_t {
        if (!valid_row || off >= L.row_bytes) return 0u;
        if (off + 4u <= L.row_bytes) {
            if ((off & 1u) == 0u && (reinterpret_cast<uintptr_t>(rsrc + off) & 1u) == 0u) {
                return ld32_a2(rsrc + off);
            }
            return static_cast<uint32_t>(rsrc[off + 0]) |
                   (static_cast<uint32_t>(rsrc[off + 1]) << 8) |
                   (static_cast<uint32_t>(rsrc[off + 2]) << 16) |
                   (static_cast<uint32_t>(rsrc[off + 3]) << 24);
        }
        uint32_t v = 0u;
        const std::size_t rem_b = L.row_bytes - off;
        for (std::size_t k = 0; k < rem_b; ++k) {
            v |= static_cast<uint32_t>(rsrc[off + k]) << (8u * k);
        }
        return v;
    };

    const std::size_t base_off = static_cast<std::size_t>(sb) * static_cast<std::size_t>(L.W) * 4u;
    if (sb < L.nsb_full) {
        const int Q = L.W >> 2;
        for (int q = 0; q < Q; ++q) {
            const std::size_t off = base_off + static_cast<std::size_t>(q) * 16u;
            u32x4 vec;
            vec.x = read_u32_clamped(off + 0u);
            vec.y = read_u32_clamped(off + 4u);
            vec.z = read_u32_clamped(off + 8u);
            vec.w = read_u32_clamped(off + 12u);
            reinterpret_cast<u32x4*>(dsb + static_cast<std::size_t>(q) * 1024u)[lane] = vec;
        }
        for (int w = 4 * Q; w < L.W; ++w) {
            const uint32_t val = read_u32_clamped(base_off + static_cast<std::size_t>(w) * 4u);
            reinterpret_cast<uint32_t*>(dsb + static_cast<std::size_t>(Q) * 1024u +
                                        static_cast<std::size_t>(w - 4 * Q) * 256u)[lane] = val;
        }
    } else {
        for (int w = 0; w < L.W_tail; ++w) {
            const uint32_t val = read_u32_clamped(base_off + static_cast<std::size_t>(w) * 4u);
            reinterpret_cast<uint32_t*>(dsb + static_cast<std::size_t>(w) * 256u)[lane] = val;
        }
    }
}

// GPU lossless unpack kernel: inverse of k_v4_pack_gpu.
static __global__ void __launch_bounds__(64) k_v4_unpack_gpu(V4Layout L, const uint8_t* __restrict__ src,
                                                             uint8_t* __restrict__ dst) {
    const int64_t rg = static_cast<int64_t>(blockIdx.x);
    const int64_t sb = static_cast<int64_t>(blockIdx.y);
    const int64_t m = static_cast<int64_t>(blockIdx.z);
    const int lane = static_cast<int>(threadIdx.x);
    const int64_t row = (rg << 6) + lane;
    if (row >= L.N) return;

    const uint8_t* msrc = src + static_cast<std::size_t>(m) * L.mat_bytes;
    const uint8_t* ssb = msrc + static_cast<std::size_t>(rg) * L.rg_bytes +
                         static_cast<std::size_t>(sb) * static_cast<std::size_t>(L.W) * 256u;
    uint8_t* rdst = dst + (static_cast<std::size_t>(m) * static_cast<std::size_t>(L.N) +
                           static_cast<std::size_t>(row)) * L.row_bytes;

    auto write_u32_clamped = [&](std::size_t off, uint32_t v) {
        if (off >= L.row_bytes) return;
        const std::size_t rem_b = (off + 4u <= L.row_bytes) ? 4u : (L.row_bytes - off);
        for (std::size_t k = 0; k < rem_b; ++k) {
            rdst[off + k] = static_cast<uint8_t>((v >> (8u * k)) & 0xFFu);
        }
    };

    const std::size_t base_off = static_cast<std::size_t>(sb) * static_cast<std::size_t>(L.W) * 4u;
    if (sb < L.nsb_full) {
        const int Q = L.W >> 2;
        for (int q = 0; q < Q; ++q) {
            const u32x4 vec = load_quad(ssb, q, lane);
            const std::size_t off = base_off + static_cast<std::size_t>(q) * 16u;
            write_u32_clamped(off + 0u, vec.x);
            write_u32_clamped(off + 4u, vec.y);
            write_u32_clamped(off + 8u, vec.z);
            write_u32_clamped(off + 12u, vec.w);
        }
        for (int w = 4 * Q; w < L.W; ++w) {
            const uint32_t val = nontemporal_load_u32(ssb + static_cast<std::size_t>(Q) * 1024u +
                                                      static_cast<std::size_t>(w - 4 * Q) * 256u +
                                                      static_cast<std::size_t>(lane) * 4u);
            write_u32_clamped(base_off + static_cast<std::size_t>(w) * 4u, val);
        }
    } else {
        for (int w = 0; w < L.W_tail; ++w) {
            const uint32_t val = nontemporal_load_u32(ssb + static_cast<std::size_t>(w) * 256u +
                                                      static_cast<std::size_t>(lane) * 4u);
            write_u32_clamped(base_off + static_cast<std::size_t>(w) * 4u, val);
        }
    }
}

// Fast fallback bridge: dequantize a row slice [row0, row0 + nrows) of v4 Q8_0 directly to row-major FP16 or BF16.
// Supports arbitrary row stride `ld_out >= K`.
template <bool TO_BF16>
__global__ void __launch_bounds__(64) k_v4_dequant_q8_0(V4Layout L, const uint8_t* __restrict__ src_v4,
                                                        int64_t row0, int64_t nrows, int64_t ld_out,
                                                        uint16_t* __restrict__ dst) {
    const int64_t rg_local = static_cast<int64_t>(blockIdx.x);
    const int64_t sb = static_cast<int64_t>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int64_t rg = (row0 >> 6) + rg_local;
    const int64_t row = (rg << 6) + lane;
    if (row < row0 || row >= row0 + nrows || row >= L.N) return;

    const uint8_t* ssb = src_v4 + static_cast<std::size_t>(rg) * L.rg_bytes +
                         static_cast<std::size_t>(sb) * 17u * 256u;
    uint16_t* out_base = dst + static_cast<std::size_t>(row - row0) * static_cast<std::size_t>(ld_out) +
                         static_cast<std::size_t>(sb) * 64u;

    auto cvt = [](float f) -> uint16_t {
        if constexpr (TO_BF16) {
            const uint32_t u = __float_as_uint(f);
            return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        } else {
            return __half_as_ushort(__float2half(f));
        }
    };

    if (sb < L.nsb_full) {
        uint32_t w[17];
        q8v4_load(ssb, lane, w);
        const float d0 = h2f_bits(w[0] & 0xFFFFu);
        const float d1 = h2f_bits(w[8] >> 16);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = alignbyte(w[i + 1], w[i], 2u);
            out_base[4 * i + 0] = cvt(d0 * static_cast<float>(static_cast<int8_t>(q & 0xFFu)));
            out_base[4 * i + 1] = cvt(d0 * static_cast<float>(static_cast<int8_t>((q >> 8) & 0xFFu)));
            out_base[4 * i + 2] = cvt(d0 * static_cast<float>(static_cast<int8_t>((q >> 16) & 0xFFu)));
            out_base[4 * i + 3] = cvt(d0 * static_cast<float>(static_cast<int8_t>((q >> 24) & 0xFFu)));
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = w[9 + i];
            out_base[32 + 4 * i + 0] = cvt(d1 * static_cast<float>(static_cast<int8_t>(q & 0xFFu)));
            out_base[32 + 4 * i + 1] = cvt(d1 * static_cast<float>(static_cast<int8_t>((q >> 8) & 0xFFu)));
            out_base[32 + 4 * i + 2] = cvt(d1 * static_cast<float>(static_cast<int8_t>((q >> 16) & 0xFFu)));
            out_base[32 + 4 * i + 3] = cvt(d1 * static_cast<float>(static_cast<int8_t>((q >> 24) & 0xFFu)));
        }
    } else if (L.rem == 1) {
        uint32_t w[9];
#pragma unroll
        for (int i = 0; i < 9; ++i) {
            w[i] = nontemporal_load_u32(ssb + static_cast<std::size_t>(i) * 256u +
                                        static_cast<std::size_t>(lane) * 4u);
        }
        const float d0 = h2f_bits(w[0] & 0xFFFFu);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = alignbyte(w[i + 1], w[i], 2u);
            out_base[4 * i + 0] = cvt(d0 * static_cast<float>(static_cast<int8_t>(q & 0xFFu)));
            out_base[4 * i + 1] = cvt(d0 * static_cast<float>(static_cast<int8_t>((q >> 8) & 0xFFu)));
            out_base[4 * i + 2] = cvt(d0 * static_cast<float>(static_cast<int8_t>((q >> 16) & 0xFFu)));
            out_base[4 * i + 3] = cvt(d0 * static_cast<float>(static_cast<int8_t>((q >> 24) & 0xFFu)));
        }
    }
}

inline bool launch_pack_gpu(const V4Layout& L, const void* d_src_gguf, void* d_dst_v4, hipStream_t stream) {
    if (!L.valid() || d_src_gguf == nullptr || d_dst_v4 == nullptr) return false;
    const dim3 grid(static_cast<unsigned int>(L.n_rg),
                    static_cast<unsigned int>(L.nsb()),
                    static_cast<unsigned int>(L.n_mat));
    hipLaunchKernelGGL(k_v4_pack_gpu, grid, dim3(64), 0, stream, L,
                       static_cast<const uint8_t*>(d_src_gguf), static_cast<uint8_t*>(d_dst_v4));
    return true;
}

inline bool launch_unpack_gpu(const V4Layout& L, const void* d_src_v4, void* d_dst_gguf, hipStream_t stream) {
    if (!L.valid() || d_src_v4 == nullptr || d_dst_gguf == nullptr) return false;
    const dim3 grid(static_cast<unsigned int>(L.n_rg),
                    static_cast<unsigned int>(L.nsb()),
                    static_cast<unsigned int>(L.n_mat));
    hipLaunchKernelGGL(k_v4_unpack_gpu, grid, dim3(64), 0, stream, L,
                       static_cast<const uint8_t*>(d_src_v4), static_cast<uint8_t*>(d_dst_gguf));
    return true;
}

inline bool launch_dequant_q8_0_to_f16(const V4Layout& L, const void* d_src_v4, int64_t row0, int64_t nrows,
                                       int64_t ld_out, uint16_t* d_dst_f16, hipStream_t stream) {
    if (!L.valid() || L.type != gguf::kTypeQ8_0 || d_src_v4 == nullptr || d_dst_f16 == nullptr ||
        row0 < 0 || nrows <= 0 || row0 + nrows > L.N || ld_out < L.K) {
        return false;
    }
    const int64_t rg0 = row0 >> 6;
    const int64_t rg1 = (row0 + nrows - 1) >> 6;
    const dim3 grid(static_cast<unsigned int>(rg1 - rg0 + 1), static_cast<unsigned int>(L.nsb()), 1u);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_v4_dequant_q8_0<false>), grid, dim3(64), 0, stream, L,
                       static_cast<const uint8_t*>(d_src_v4), row0, nrows, ld_out, d_dst_f16);
    return true;
}

inline bool launch_dequant_q8_0_to_bf16(const V4Layout& L, const void* d_src_v4, int64_t row0, int64_t nrows,
                                        int64_t ld_out, uint16_t* d_dst_bf16, hipStream_t stream) {
    if (!L.valid() || L.type != gguf::kTypeQ8_0 || d_src_v4 == nullptr || d_dst_bf16 == nullptr ||
        row0 < 0 || nrows <= 0 || row0 + nrows > L.N || ld_out < L.K) {
        return false;
    }
    const int64_t rg0 = row0 >> 6;
    const int64_t rg1 = (row0 + nrows - 1) >> 6;
    const dim3 grid(static_cast<unsigned int>(rg1 - rg0 + 1), static_cast<unsigned int>(L.nsb()), 1u);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(k_v4_dequant_q8_0<true>), grid, dim3(64), 0, stream, L,
                       static_cast<const uint8_t*>(d_src_v4), row0, nrows, ld_out, d_dst_bf16);
    return true;
}

#endif  // __HIPCC__ || __HIP_PLATFORM_AMD__

}  // namespace v4
}  // namespace gfx906
