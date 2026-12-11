// gfx906_kit/quant/v4_layout.h - Lossless 64-row wave64 `v4` weight layout descriptor for MI50/MI60 (gfx906).
//
// Algorithm adapted from MIT-licensed G0ldd1/ruby-gfx906 (Copyright (c) 2026 G0ldd1).
//
// Layout invariant:
//   - Each row of K elements is partitioned into superblocks of g consecutive GGUF blocks where g in {1, 2, 4}
//     is the smallest power of two making (g * block_bytes) a multiple of 4 (W = g * bs / 4 dwords).
//   - Bytes keep their exact GGUF order within a superblock.
//   - Rows are grouped by 64 (one physical wave64, lane = row % 64; tail rows in the final group are zero-padded).
//   - Inside each (row_group, superblock):
//       Full superblock: Q = W / 4 quads of 4 dwords/lane stored lane-major (16 B/lane = 1,024 B contiguous wave64
//       dwordx4 transaction), followed by W % 4 tail dwords stored lane-major (4 B/lane = 256 B/wave).
//       Partial tail superblock (when nb % g != 0): W_tail = ceil(rem * bs / 4) lane-major dwords (256 B/word).
//   - When (N % 64 == 0) and (rem == 0), mat_bytes == N * row_bytes(type, K) (+0 bytes VRAM overhead).
#pragma once

#include "gguf_blocks.h"

#include <cstddef>
#include <cstdint>

namespace gfx906 {
namespace v4 {

struct V4Layout {
    int type = -1;
    int64_t K = 0;            // reduction dimension (elements)
    int64_t N = 0;            // output rows per matrix
    int64_t n_mat = 1;        // number of matrices (1 for dense, n_expert for MoE)
    int blck = 0;             // elements per GGUF block
    int bs = 0;               // bytes per GGUF block
    int g = 0;                // GGUF blocks per full superblock (1, 2, or 4)
    int W = 0;                // dwords per full superblock
    int64_t nsb_full = 0;     // full superblocks per row
    int rem = 0;              // remaining GGUF blocks in partial superblock (0 if exact)
    int W_tail = 0;           // dwords in partial superblock (0 if rem == 0)
    int64_t n_rg = 0;         // 64-row groups per matrix
    std::size_t row_bytes = 0;// raw GGUF row byte size
    std::size_t rg_bytes = 0; // byte size of one 64-row group
    std::size_t mat_bytes = 0;// byte size of one repacked matrix
    std::size_t bytes = 0;    // total byte size across all n_mat matrices

    constexpr bool valid() const noexcept { return type >= 0 && K > 0 && N > 0 && n_mat > 0 && W > 0; }
    constexpr int64_t nsb() const noexcept { return nsb_full + (rem != 0 ? 1 : 0); }
    constexpr int words(int64_t sb) const noexcept { return sb < nsb_full ? W : W_tail; }
    constexpr bool is_inplace_compatible() const noexcept {
        return valid() && (N % 64) == 0 && rem == 0 && mat_bytes == static_cast<std::size_t>(N) * row_bytes;
    }
};

constexpr bool supported(int ggml_type) noexcept {
    return gguf::block_elems(ggml_type) > 0 && gguf::block_bytes(ggml_type) > 0;
}

constexpr int superblock_g(int block_bytes) noexcept {
    return (block_bytes % 4 == 0) ? 1 : ((block_bytes % 2 == 0) ? 2 : 4);
}

constexpr V4Layout make_layout(int ggml_type, int64_t K, int64_t N, int64_t n_mat = 1) noexcept {
    V4Layout L{};
    const int be = gguf::block_elems(ggml_type);
    const int bb = gguf::block_bytes(ggml_type);
    if (be <= 0 || bb <= 0 || K <= 0 || N <= 0 || n_mat <= 0 || (K % be) != 0) return L;

    L.type = ggml_type;
    L.K = K;
    L.N = N;
    L.n_mat = n_mat;
    L.blck = be;
    L.bs = bb;
    const int64_t nb = K / be;
    L.g = superblock_g(bb);
    L.W = (L.g * bb) / 4;
    L.nsb_full = nb / L.g;
    L.rem = static_cast<int>(nb % L.g);
    L.W_tail = (L.rem * bb + 3) / 4;
    L.n_rg = (N + 63) / 64;
    L.row_bytes = static_cast<std::size_t>(nb) * static_cast<std::size_t>(bb);
    L.rg_bytes = (static_cast<std::size_t>(L.nsb_full) * static_cast<std::size_t>(L.W) +
                  static_cast<std::size_t>(L.W_tail)) * 256u;
    L.mat_bytes = static_cast<std::size_t>(L.n_rg) * L.rg_bytes;
    L.bytes = L.mat_bytes * static_cast<std::size_t>(n_mat);
    return L;
}

// Byte offset of word `w` inside superblock `sb` for row `row` within a single repacked matrix.
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
__host__ __device__
#endif
inline std::size_t word_offset(const V4Layout& L, int64_t row, int64_t sb, int w) noexcept {
    const int64_t rg = row >> 6;
    const int64_t lane = row & 63;
    const std::size_t base = static_cast<std::size_t>(rg) * L.rg_bytes +
                             static_cast<std::size_t>(sb) * static_cast<std::size_t>(L.W) * 256u;
    if (sb >= L.nsb_full) {
        return base + static_cast<std::size_t>(w) * 256u + static_cast<std::size_t>(lane) * 4u;
    }
    const int Q = L.W >> 2;
    if (w < (Q << 2)) {
        return base + static_cast<std::size_t>(w >> 2) * 1024u +
               static_cast<std::size_t>(lane) * 16u + static_cast<std::size_t>(w & 3) * 4u;
    }
    return base + static_cast<std::size_t>(Q) * 1024u +
           static_cast<std::size_t>(w - (Q << 2)) * 256u + static_cast<std::size_t>(lane) * 4u;
}

}  // namespace v4
}  // namespace gfx906
