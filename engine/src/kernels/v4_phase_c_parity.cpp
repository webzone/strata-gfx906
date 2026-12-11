// src/kernels/v4_phase_c_parity.cpp - End-to-end MI50 (gfx906) parity suite for Phase C:
//   (1) P0-4a/b: STRATA_V4_REPACK_GFX906=2 in-place ExpertCache GPU repack + v4_moe_gfx906 decode (all 13 formats)
//   (2) P0-4c:   STRATA_I8_IQ_DOWN_GFX906=1 IQ2/IQ3/IQ1_M down unlock + i8_kernel/i8b_kernel v4 coalesced loader (bit-exact vs raw)
//   (3) P0-4d:   STRATA_QKVZ_MERGE_GFX906=1 zero-VRAM v4_mmvq_pair (asymmetric GDN QKV+Z & symmetric native_mmvq_pair, bit-exact)
//   (4) P1-2:    STRATA_GDN_PREFETCH_GFX906=1 wave64 64-col coalesced GDN recurrence vs CPU FP64 reference (verify, commit, xq_out)
//
// Synthetic GPU test; requires no model files. Sets the opt-in switches inside main() before first kernel call.
#include "strata/core/geometry.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/v4_registry_gfx906.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "v4_phase_c_parity %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

uint16_t f16_of(float f) { return __half_as_ushort(__float2half(f)); }

void fill_random_gguf_matrix(int type, uint8_t* dst, int64_t n_in, int64_t n_out, std::mt19937& rng) {
    const std::size_t rb = k::iq_row_bytes(type, n_in);
    const std::size_t total = static_cast<std::size_t>(n_out) * rb;
    for (std::size_t i = 0; i < total; ++i) dst[i] = static_cast<uint8_t>(rng() & 0xFFu);
    const float d_hi = (type == 8 || type == 12 || type == 13 || type == 14 || type == 20 || type == 23) ? 0.002f : 0.05f;
    std::uniform_real_distribution<float> sd(d_hi * 0.2f, d_hi);
    for (int64_t r = 0; r < n_out; ++r) {
        uint8_t* row = dst + static_cast<std::size_t>(r) * rb;
        if (type == 8 || type == 20) {
            const int bs = (type == 8) ? 34 : 18;
            for (int64_t b = 0; b < n_in / 32; ++b) {
                const uint16_t d = f16_of(sd(rng));
                std::memcpy(row + b * bs, &d, 2);
            }
        } else if (type == 42) {
            for (int64_t b = 0; b < n_in / 64; ++b) {
                const uint16_t d = f16_of(sd(rng));
                std::memcpy(row + b * 18, &d, 2);
            }
        } else if (type == 12 || type == 13) {
            const int bs = (type == 12) ? 144 : 176;
            for (int64_t b = 0; b < n_in / 256; ++b) {
                const uint16_t d = f16_of(sd(rng)), dm = f16_of(sd(rng));
                std::memcpy(row + b * bs + 0, &d, 2);
                std::memcpy(row + b * bs + 2, &dm, 2);
            }
        } else if (type == 14) {
            for (int64_t b = 0; b < n_in / 256; ++b) {
                const uint16_t d = f16_of(sd(rng));
                std::memcpy(row + b * 210 + 208, &d, 2);
            }
        } else if (type == 16 || type == 17 || type == 18 || type == 21 || type == 22 || type == 23) {
            const int bs = (type == 16) ? 66 : (type == 17) ? 74 : (type == 18) ? 98 :
                           (type == 21) ? 110 : (type == 22) ? 82 : 136;
            for (int64_t b = 0; b < n_in / 256; ++b) {
                const uint16_t d = f16_of(sd(rng));
                std::memcpy(row + b * bs, &d, 2);
            }
        } else if (type == 29) {
            // IQ1_M: 16-bit fp16 d is packed into the top nibble of scales[0..3] (u16 at bytes 48..55).
            for (int64_t b = 0; b < n_in / 256; ++b) {
                uint16_t sc[4];
                std::memcpy(sc, row + b * 56 + 48, 8);
                const uint16_t d = f16_of(sd(rng));
                for (int j = 0; j < 4; ++j) {
                    sc[j] = static_cast<uint16_t>((sc[j] & 0x0FFFu) | (((d >> (4 * j)) & 0xFu) << 12));
                }
                std::memcpy(row + b * 56 + 48, sc, 8);
            }
        }
    }
}

void fill_random_expert_blob(const k::NativeExpertLayout& L, std::vector<uint8_t>& blob, std::mt19937& rng) {
    blob.resize(L.bytes);
    fill_random_gguf_matrix(L.gu_type, blob.data(), L.n_embd, L.n_ff, rng);
    fill_random_gguf_matrix(L.gu_type, blob.data() + L.up_off, L.n_embd, L.n_ff, rng);
    fill_random_gguf_matrix(L.d_type, blob.data() + L.down_off, L.n_ff, L.n_embd, rng);
}

double rel_l2_vec(const std::vector<float>& a, const std::vector<float>& b) {
    double e2 = 0.0, r2 = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e9;
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        e2 += d * d;
        r2 += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return std::sqrt(e2 / std::max(1e-30, r2));
}

float max_abs_vec(const std::vector<float>& a, const std::vector<float>& b, int& diffs) {
    diffs = 0;
    float mx = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { ++diffs; return 1e9f; }
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) ++diffs;
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

int test_p0_4b_v4_moe_decode(std::mt19937& rng) {
    std::printf("\n[P0-4a/b] STRATA_V4_REPACK_GFX906=2: in-place GPU repack + v4_moe_gfx906 decode (all 13 formats)\n");
    int fails = 0;
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");

    const int64_t n_embd = 2048, n_ff = 512;
    const int n_tok = 8;
    // 5 active groups (sizes 1, 2, 3, 4, 7 -> 17 total entries) + 1 trailing empty cap slot (cap_groups = 6).
    const int ng = 5, cap_g = 6;
    const std::vector<int32_t> h_starts = {0, 1, 3, 6, 10, 17, 17};
    const int cap_e = 17;
    std::vector<int32_t> h_tok(cap_e), h_dst(cap_e);
    for (int e = 0; e < cap_e; ++e) {
        h_tok[e] = (e * 3 + 1) % n_tok;
        h_dst[e] = cap_e - 1 - e;  // reversed permutation to verify indirect ent_dst store
    }

    std::vector<float> h_x(static_cast<std::size_t>(n_tok) * n_embd);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    for (auto& v : h_x) v = nd(rng);

    float* d_x = nullptr;
    void* d_xq = nullptr;
    int32_t *d_starts = nullptr, *d_ng = nullptr, *d_tok = nullptr, *d_dst = nullptr;
    unsigned long long *d_ptrs_raw = nullptr, *d_ptrs_v4 = nullptr;
    float *d_out_raw = nullptr, *d_out_v4 = nullptr;
    void *d_scr_raw = nullptr, *d_scr_compact = nullptr;

    ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "d_x");
    ck(cudaMalloc(&d_xq, static_cast<std::size_t>(n_tok) * (n_embd / 32) * 36), "d_xq");
    ck(cudaMalloc(&d_starts, h_starts.size() * sizeof(int32_t)), "d_starts");
    ck(cudaMalloc(&d_ng, sizeof(int32_t)), "d_ng");
    ck(cudaMalloc(&d_tok, cap_e * sizeof(int32_t)), "d_tok");
    ck(cudaMalloc(&d_dst, cap_e * sizeof(int32_t)), "d_dst");
    ck(cudaMalloc(&d_ptrs_raw, cap_g * sizeof(unsigned long long)), "d_ptrs_raw");
    ck(cudaMalloc(&d_ptrs_v4, cap_g * sizeof(unsigned long long)), "d_ptrs_v4");
    ck(cudaMalloc(&d_out_raw, static_cast<std::size_t>(cap_e) * n_embd * sizeof(float)), "d_out_raw");
    ck(cudaMalloc(&d_out_v4, static_cast<std::size_t>(cap_e) * n_embd * sizeof(float)), "d_out_v4");
    ck(cudaMalloc(&d_scr_raw, k::native_expert_scratch_bytes(cap_e, n_ff)), "d_scr_raw");
    // Compact scratch verifying v4_moe_gfx906 never writes past hq at offset 0 (prefill i8_few contract).
    const std::size_t compact_scr = ((static_cast<std::size_t>(cap_e) * (n_ff / 32) * 36u + 255u) & ~std::size_t(255u));
    ck(cudaMalloc(&d_scr_compact, compact_scr), "d_scr_compact");

    ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d x");
    ck(cudaMemcpy(d_starts, h_starts.data(), h_starts.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d starts");
    ck(cudaMemcpy(d_ng, &ng, sizeof(int32_t), cudaMemcpyHostToDevice), "h2d ng");
    ck(cudaMemcpy(d_tok, h_tok.data(), cap_e * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d tok");
    ck(cudaMemcpy(d_dst, h_dst.data(), cap_e * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d dst");
    k::quantize_q8_1_rows(d_x, n_tok, n_embd, d_xq, st);

    struct Pair { int gu; int dn; const char* name; double tol; };
    const Pair cases[] = {
        {8,  8,  "Q8_0/Q8_0",        1e-4},
        {12, 12, "Q4_K/Q4_K",        2e-3},
        {13, 13, "Q5_K/Q5_K",        2e-3},
        {14, 14, "Q6_K/Q6_K",        2e-4},
        {16, 16, "IQ2_XXS/IQ2_XXS",  5e-3},
        {17, 17, "IQ2_XS/IQ2_XS",    5e-3},
        {18, 18, "IQ3_XXS/IQ3_XXS",  5e-3},
        {20, 20, "IQ4_NL/IQ4_NL",    2e-4},
        {21, 21, "IQ3_S/IQ3_S",      5e-3},
        {22, 22, "IQ2_S/IQ2_S",      5e-3},
        {23, 23, "IQ4_XS/IQ4_XS",    2e-4},
        {29, 16, "IQ1_M/IQ2_XXS",    5e-3},
        {42, 42, "Q2_0/Q2_0",        2e-4},
        {21, 22, "IQ3_S/IQ2_S",      5e-3},
        {12, 13, "Q4_K/Q5_K",        2e-3},
    };

    for (const auto& c : cases) {
        k::NativeExpertLayout L_raw = k::native_expert_layout(c.gu, c.dn, n_embd, n_ff);
        if (!k::v4_repack_gfx906_expert_layer_eligible(L_raw.gu_type, L_raw.d_type, L_raw.n_embd, L_raw.n_ff,
                                                       L_raw.up_off, L_raw.down_off, L_raw.tail_off, L_raw.had_block)) {
            std::printf("  %-18s FAIL (not eligible!)\n", c.name);
            ++fails;
            continue;
        }
        std::vector<uint8_t*> raw_blobs(ng, nullptr), v4_blobs(ng, nullptr);
        std::vector<unsigned long long> h_ptrs_raw(cap_g, 0), h_ptrs_v4(cap_g, 0);
        void* d_tmp = nullptr;
        ck(cudaMalloc(&d_tmp, L_raw.bytes), "d_tmp");

        for (int g = 0; g < ng; ++g) {
            std::vector<uint8_t> h_blob;
            fill_random_expert_blob(L_raw, h_blob, rng);
            ck(cudaMalloc(&raw_blobs[g], L_raw.bytes), "raw_blob");
            ck(cudaMalloc(&v4_blobs[g], L_raw.bytes), "v4_blob");
            ck(cudaMemcpy(raw_blobs[g], h_blob.data(), L_raw.bytes, cudaMemcpyHostToDevice), "h2d raw blob");
            ck(cudaMemcpy(v4_blobs[g], h_blob.data(), L_raw.bytes, cudaMemcpyHostToDevice), "h2d v4 blob");
            // In-place GPU repack (+0 B VRAM)
            const bool rpk = k::v4_repack_gfx906_repack_expert_slot_gpu(
                L_raw.gu_type, L_raw.d_type, L_raw.n_embd, L_raw.n_ff, L_raw.up_off, L_raw.down_off,
                v4_blobs[g], d_tmp, L_raw.bytes, st);
            if (!rpk) {
                std::printf("  %-18s FAIL (repack_gpu returned false)\n", c.name);
                ++fails;
            }
            h_ptrs_raw[g] = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(raw_blobs[g]));
            h_ptrs_v4[g] = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(v4_blobs[g]));
        }
        ck(cudaMemcpy(d_ptrs_raw, h_ptrs_raw.data(), cap_g * sizeof(unsigned long long), cudaMemcpyHostToDevice), "ptrs_raw");
        ck(cudaMemcpy(d_ptrs_v4, h_ptrs_v4.data(), cap_g * sizeof(unsigned long long), cudaMemcpyHostToDevice), "ptrs_v4");
        ck(cudaMemsetAsync(d_out_raw, 0, static_cast<std::size_t>(cap_e) * n_embd * sizeof(float), st), "zero raw");
        ck(cudaMemsetAsync(d_out_v4, 0, static_cast<std::size_t>(cap_e) * n_embd * sizeof(float), st), "zero v4");

        k::native_expert_grouped(L_raw, d_ptrs_raw, d_starts, d_ng, d_dst, d_tok, cap_g, cap_e,
                                 d_xq, d_scr_raw, d_out_raw, st);
        k::NativeExpertLayout L_v4 = L_raw;
        L_v4.v4 = true;
        k::native_expert_grouped(L_v4, d_ptrs_v4, d_starts, d_ng, d_dst, d_tok, cap_g, cap_e,
                                 d_xq, d_scr_compact, d_out_v4, st);
        ck(cudaStreamSynchronize(st), "sync moe");

        std::vector<float> y_raw(static_cast<std::size_t>(cap_e) * n_embd);
        std::vector<float> y_v4(y_raw.size());
        ck(cudaMemcpy(y_raw.data(), d_out_raw, y_raw.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h raw");
        ck(cudaMemcpy(y_v4.data(), d_out_v4, y_v4.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h v4");

        const double rl2 = rel_l2_vec(y_v4, y_raw);
        const bool ok = rl2 < c.tol;
        std::printf("  %-18s rel_L2=%.3e (tol=%.0e)  %s\n", c.name, rl2, c.tol, ok ? "PASS" : "FAIL");
        if (!ok) ++fails;

        for (int g = 0; g < ng; ++g) {
            cudaFree(raw_blobs[g]);
            cudaFree(v4_blobs[g]);
        }
        cudaFree(d_tmp);
    }

    cudaFree(d_x); cudaFree(d_xq); cudaFree(d_starts); cudaFree(d_ng);
    cudaFree(d_tok); cudaFree(d_dst); cudaFree(d_ptrs_raw); cudaFree(d_ptrs_v4);
    cudaFree(d_out_raw); cudaFree(d_out_v4); cudaFree(d_scr_raw); cudaFree(d_scr_compact);
    cudaStreamDestroy(st);
    return fails;
}

int test_p0_4c_i8_prefill(std::mt19937& rng) {
    std::printf("\n[P0-4c] STRATA_I8_IQ_DOWN_GFX906=1 + i8_expert v4 coalesced prefill (tile-2 & tile-8)\n");
    int fails = 0;
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");

    const int64_t n_embd = 2048, n_ff = 512;
    struct Pair { int gu; int dn; const char* name; };
    const Pair pairs[] = {
        {21, 21, "IQ3_S/IQ3_S"},
        {22, 21, "IQ2_S/IQ3_S"},
        {16, 21, "IQ2_XXS/IQ3_S"},
        {17, 21, "IQ2_XS/IQ3_S"},
        {18, 21, "IQ3_XXS/IQ3_S"},
        {22, 18, "IQ2_S/IQ3_XXS"},
        {22, 22, "IQ2_S/IQ2_S"},
        {16, 17, "IQ2_XXS/IQ2_XS"},
        {29, 16, "IQ1_M/IQ2_XXS"},
        {12, 13, "Q4_K/Q5_K"},
        {13, 14, "Q5_K/Q6_K"},
        {8,  8,  "Q8_0/Q8_0"},
        {23, 20, "IQ4_XS/IQ4_NL"},
        {42, 42, "Q2_0/Q2_0"},
    };

    // Two regimes: (a) 2 groups x 24 entries = 48 (tile-2 i8_kernel), (b) 2 groups x 128 entries = 256 (tile-8 i8b_kernel).
    const int regimes[2][2] = {{2, 24}, {2, 128}};
    const char* rname[2] = {"tile-2(i8)", "tile-8(i8b)"};

    const int max_e = 256;
    const int n_tok = 64;
    std::vector<float> h_x(static_cast<std::size_t>(n_tok) * n_embd);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    for (auto& v : h_x) v = nd(rng);

    float* d_x = nullptr;
    void *d_xq_i8 = nullptr, *d_xq_grp = nullptr;
    ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "d_x");
    ck(cudaMalloc(&d_xq_i8, static_cast<std::size_t>(n_tok) * (n_embd / 32) * 36), "d_xq_i8");
    ck(cudaMalloc(&d_xq_grp, static_cast<std::size_t>(n_tok) * (n_embd / 32) * 36), "d_xq_grp");
    ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d x");
    k::native_expert_i8_quantize(d_x, n_tok, n_embd, d_xq_i8, st);
    k::quantize_q8_1_rows(d_x, n_tok, n_embd, d_xq_grp, st);

    int32_t *d_starts = nullptr, *d_ng = nullptr, *d_tok = nullptr, *d_dst = nullptr;
    unsigned long long *d_ptrs_raw = nullptr, *d_ptrs_v4 = nullptr;
    float *d_out_raw = nullptr, *d_out_v4 = nullptr, *d_out_grp = nullptr;
    void *d_scr_i8 = nullptr, *d_scr_grp = nullptr;

    ck(cudaMalloc(&d_starts, 4 * sizeof(int32_t)), "d_starts");
    ck(cudaMalloc(&d_ng, sizeof(int32_t)), "d_ng");
    ck(cudaMalloc(&d_tok, max_e * sizeof(int32_t)), "d_tok");
    ck(cudaMalloc(&d_dst, max_e * sizeof(int32_t)), "d_dst");
    ck(cudaMalloc(&d_ptrs_raw, 2 * sizeof(unsigned long long)), "d_ptrs_raw");
    ck(cudaMalloc(&d_ptrs_v4, 2 * sizeof(unsigned long long)), "d_ptrs_v4");
    ck(cudaMalloc(&d_out_raw, static_cast<std::size_t>(max_e) * n_embd * sizeof(float)), "d_out_raw");
    ck(cudaMalloc(&d_out_v4, static_cast<std::size_t>(max_e) * n_embd * sizeof(float)), "d_out_v4");
    ck(cudaMalloc(&d_out_grp, static_cast<std::size_t>(max_e) * n_embd * sizeof(float)), "d_out_grp");
    ck(cudaMalloc(&d_scr_i8, k::native_expert_i8_scratch_bytes(max_e, 2, n_ff)), "d_scr_i8");
    ck(cudaMalloc(&d_scr_grp, k::native_expert_scratch_bytes(max_e, n_ff)), "d_scr_grp");

    std::vector<int32_t> h_tok(max_e), h_dst(max_e);
    for (int e = 0; e < max_e; ++e) {
        h_tok[e] = (e * 7 + 3) % n_tok;
        h_dst[e] = e;
    }
    ck(cudaMemcpy(d_tok, h_tok.data(), max_e * sizeof(int32_t), cudaMemcpyHostToDevice), "tok");
    ck(cudaMemcpy(d_dst, h_dst.data(), max_e * sizeof(int32_t), cudaMemcpyHostToDevice), "dst");

    for (const auto& p : pairs) {
        k::NativeExpertLayout L_raw = k::native_expert_layout(p.gu, p.dn, n_embd, n_ff);
        k::NativeExpertLayout L_v4 = L_raw;
        L_v4.v4 = true;
        if (!k::native_expert_i8_supported(L_raw) || !k::native_expert_i8_supported(L_v4)) {
            std::printf("  %-18s FAIL (native_expert_i8_supported=false!)\n", p.name);
            ++fails;
            continue;
        }
        uint8_t *raw0 = nullptr, *raw1 = nullptr, *v4_0 = nullptr, *v4_1 = nullptr;
        void* d_tmp = nullptr;
        ck(cudaMalloc(&raw0, L_raw.bytes), "raw0");
        ck(cudaMalloc(&raw1, L_raw.bytes), "raw1");
        ck(cudaMalloc(&v4_0, L_raw.bytes), "v4_0");
        ck(cudaMalloc(&v4_1, L_raw.bytes), "v4_1");
        ck(cudaMalloc(&d_tmp, L_raw.bytes), "d_tmp");

        std::vector<uint8_t> hb0, hb1;
        fill_random_expert_blob(L_raw, hb0, rng);
        fill_random_expert_blob(L_raw, hb1, rng);
        ck(cudaMemcpy(raw0, hb0.data(), L_raw.bytes, cudaMemcpyHostToDevice), "h2d r0");
        ck(cudaMemcpy(raw1, hb1.data(), L_raw.bytes, cudaMemcpyHostToDevice), "h2d r1");
        ck(cudaMemcpy(v4_0, hb0.data(), L_raw.bytes, cudaMemcpyHostToDevice), "h2d v0");
        ck(cudaMemcpy(v4_1, hb1.data(), L_raw.bytes, cudaMemcpyHostToDevice), "h2d v1");
        k::v4_repack_gfx906_repack_expert_slot_gpu(L_raw.gu_type, L_raw.d_type, n_embd, n_ff, L_raw.up_off, L_raw.down_off, v4_0, d_tmp, L_raw.bytes, st);
        k::v4_repack_gfx906_repack_expert_slot_gpu(L_raw.gu_type, L_raw.d_type, n_embd, n_ff, L_raw.up_off, L_raw.down_off, v4_1, d_tmp, L_raw.bytes, st);

        const unsigned long long pr[2] = {static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(raw0)),
                                          static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(raw1))};
        const unsigned long long pv[2] = {static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(v4_0)),
                                          static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(v4_1))};
        ck(cudaMemcpy(d_ptrs_raw, pr, sizeof(pr), cudaMemcpyHostToDevice), "pr");
        ck(cudaMemcpy(d_ptrs_v4, pv, sizeof(pv), cudaMemcpyHostToDevice), "pv");

        for (int rg = 0; rg < 2; ++rg) {
            const int ng = regimes[rg][0];
            const int per = regimes[rg][1];
            const int ce = ng * per;
            const int32_t starts[3] = {0, per, ce};
            ck(cudaMemcpy(d_starts, starts, sizeof(starts), cudaMemcpyHostToDevice), "starts");
            ck(cudaMemcpy(d_ng, &ng, sizeof(int32_t), cudaMemcpyHostToDevice), "ng");

            k::native_expert_i8(L_raw, d_ptrs_raw, d_starts, d_ng, d_dst, d_tok, ng, ce, d_xq_i8, d_scr_i8, d_out_raw, st);
            const auto info_raw = k::native_expert_i8_last_launch();
            k::native_expert_i8(L_v4, d_ptrs_v4, d_starts, d_ng, d_dst, d_tok, ng, ce, d_xq_i8, d_scr_i8, d_out_v4, st);
            const auto info_v4 = k::native_expert_i8_last_launch();
            // Also cross-check against independent native_expert_grouped on raw GGUF (validates unlocked IQ down types).
            double rl2_grp = 0.0;
            if (rg == 0) {
                k::native_expert_grouped(L_raw, d_ptrs_raw, d_starts, d_ng, d_dst, d_tok, ng, ce, d_xq_grp, d_scr_grp, d_out_grp, st);
            }
            ck(cudaStreamSynchronize(st), "sync i8");

            std::vector<float> yr(static_cast<std::size_t>(ce) * n_embd), yv(yr.size());
            ck(cudaMemcpy(yr.data(), d_out_raw, yr.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h yr");
            ck(cudaMemcpy(yv.data(), d_out_v4, yv.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h yv");
            int diffs = 0;
            const float mx = max_abs_vec(yv, yr, diffs);
            if (rg == 0) {
                std::vector<float> yg(yr.size());
                ck(cudaMemcpy(yg.data(), d_out_grp, yg.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h yg");
                rl2_grp = rel_l2_vec(yr, yg);
            }
            const bool ok = (diffs == 0) && (info_raw.gu_err == 0 && info_raw.down_err == 0 &&
                                             info_v4.gu_err == 0 && info_v4.down_err == 0) &&
                            (rg != 0 || rl2_grp < 8e-3);
            char extra[48] = "";
            if (rg == 0) std::snprintf(extra, sizeof(extra), " i8_vs_grp=%.2e", rl2_grp);
            std::printf("  %-16s %-11s tile=%d v4_vs_raw_diffs=%d max=%.2e%s  %s\n",
                        p.name, rname[rg], info_v4.tile, diffs, mx, extra,
                        ok ? "PASS" : "FAIL");
            if (!ok) ++fails;
        }

        cudaFree(raw0); cudaFree(raw1); cudaFree(v4_0); cudaFree(v4_1); cudaFree(d_tmp);
    }

    cudaFree(d_x); cudaFree(d_xq_i8); cudaFree(d_xq_grp);
    cudaFree(d_starts); cudaFree(d_ng); cudaFree(d_tok); cudaFree(d_dst);
    cudaFree(d_ptrs_raw); cudaFree(d_ptrs_v4);
    cudaFree(d_out_raw); cudaFree(d_out_v4); cudaFree(d_out_grp);
    cudaFree(d_scr_i8); cudaFree(d_scr_grp);
    cudaStreamDestroy(st);
    return fails;
}

int test_p0_4d_mmvq_pair(std::mt19937& rng) {
    std::printf("\n[P0-4d] STRATA_QKVZ_MERGE_GFX906=1: v4_mmvq_pair (asymmetric GDN QKV+Z & symmetric native_mmvq_pair)\n");
    int fails = 0;
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");

    const int n_in = 2048, n_out1 = 8192, n_out2 = 4096, max_c = 8;
    std::vector<float> h_x(static_cast<std::size_t>(max_c) * n_in);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    for (auto& v : h_x) v = nd(rng);

    float* d_x = nullptr;
    void* d_xq = nullptr;
    float *d_y1_ref = nullptr, *d_y2_ref = nullptr, *d_y1_pr = nullptr, *d_y2_pr = nullptr;
    ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "d_x");
    ck(cudaMalloc(&d_xq, k::native_q8_1_bytes(n_in, max_c)), "d_xq");
    ck(cudaMalloc(&d_y1_ref, static_cast<std::size_t>(max_c) * n_out1 * sizeof(float)), "y1_ref");
    ck(cudaMalloc(&d_y2_ref, static_cast<std::size_t>(max_c) * n_out2 * sizeof(float)), "y2_ref");
    ck(cudaMalloc(&d_y1_pr, static_cast<std::size_t>(max_c) * n_out1 * sizeof(float)), "y1_pr");
    ck(cudaMalloc(&d_y2_pr, static_cast<std::size_t>(max_c) * n_out2 * sizeof(float)), "y2_pr");
    ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d x");
    k::native_quantize_q8_1(d_x, d_xq, n_in, max_c, st);

    const int types[] = {8, 12, 13, 14};
    const char* tnames[] = {"Q8_0", "Q4_K", "Q5_K", "Q6_K"};
    const int ncs[] = {1, 2, 4, 8};

    for (int ti = 0; ti < 4; ++ti) {
        const int ty = types[ti];
        const std::size_t b1 = k::iq_row_bytes(ty, n_in) * n_out1;
        const std::size_t b2 = k::iq_row_bytes(ty, n_in) * n_out2;
        std::vector<uint8_t> h_w1(b1), h_w2(b2), h_v1(k::v4_repack_gfx906_bytes(ty, n_in, n_out1)),
                             h_v2(k::v4_repack_gfx906_bytes(ty, n_in, n_out2));
        fill_random_gguf_matrix(ty, h_w1.data(), n_in, n_out1, rng);
        fill_random_gguf_matrix(ty, h_w2.data(), n_in, n_out2, rng);
        k::v4_repack_gfx906_pack_host(ty, h_w1.data(), h_v1.data(), n_in, n_out1);
        k::v4_repack_gfx906_pack_host(ty, h_w2.data(), h_v2.data(), n_in, n_out2);

        void *d_v1 = nullptr, *d_v2 = nullptr;
        ck(cudaMalloc(&d_v1, h_v1.size()), "d_v1");
        ck(cudaMalloc(&d_v2, h_v2.size()), "d_v2");
        ck(cudaMemcpy(d_v1, h_v1.data(), h_v1.size(), cudaMemcpyHostToDevice), "h2d v1");
        ck(cudaMemcpy(d_v2, h_v2.data(), h_v2.size(), cudaMemcpyHostToDevice), "h2d v2");
        k::v4_repack_gfx906_register(d_v1, d_v1, ty, n_in, n_out1, true);
        k::v4_repack_gfx906_register(d_v2, d_v2, ty, n_in, n_out2, true);

        for (int nc : ncs) {
            const bool ok_a = k::v4_repack_gfx906_mmvq(ty, d_v1, d_xq, d_y1_ref, n_in, n_out1, nc, st);
            const bool ok_b = k::v4_repack_gfx906_mmvq(ty, d_v2, d_xq, d_y2_ref, n_in, n_out2, nc, st);
            const bool ok_p = k::v4_repack_gfx906_mmvq_pair(ty, d_v1, d_v2, d_xq, d_y1_pr, d_y2_pr, n_in, n_out1, n_out2, nc, st);
            ck(cudaStreamSynchronize(st), "sync pair");
            std::vector<float> y1r(static_cast<std::size_t>(nc) * n_out1), y1p(y1r.size());
            std::vector<float> y2r(static_cast<std::size_t>(nc) * n_out2), y2p(y2r.size());
            ck(cudaMemcpy(y1r.data(), d_y1_ref, y1r.size() * sizeof(float), cudaMemcpyDeviceToHost), "y1r");
            ck(cudaMemcpy(y1p.data(), d_y1_pr, y1p.size() * sizeof(float), cudaMemcpyDeviceToHost), "y1p");
            ck(cudaMemcpy(y2r.data(), d_y2_ref, y2r.size() * sizeof(float), cudaMemcpyDeviceToHost), "y2r");
            ck(cudaMemcpy(y2p.data(), d_y2_pr, y2p.size() * sizeof(float), cudaMemcpyDeviceToHost), "y2p");
            int d1 = 0, d2 = 0;
            const float m1 = max_abs_vec(y1p, y1r, d1);
            const float m2 = max_abs_vec(y2p, y2r, d2);
            const bool ok = ok_a && ok_b && ok_p && d1 == 0 && d2 == 0;
            if (nc == 1 || nc == 8 || !ok) {
                std::printf("  %-5s asym(8192+4096) T=%d diffs=(%d,%d) max=(%.2e,%.2e)  %s\n",
                            tnames[ti], nc, d1, d2, m1, m2, ok ? "PASS" : "FAIL");
            }
            if (!ok) ++fails;
        }

        // Also test symmetric native_mmvq_pair routing (4096 + 4096)
        const bool sym_ok = k::native_mmvq_pair(ty, d_v2, d_v2, d_xq, d_y2_pr, d_y1_pr, n_in, n_out2, 4, st);
        const bool ref_ok = k::v4_repack_gfx906_mmvq(ty, d_v2, d_xq, d_y2_ref, n_in, n_out2, 4, st);
        ck(cudaStreamSynchronize(st), "sync sym");
        std::vector<float> yr(4 * n_out2), yp1(4 * n_out2), yp2(4 * n_out2);
        ck(cudaMemcpy(yr.data(), d_y2_ref, yr.size() * sizeof(float), cudaMemcpyDeviceToHost), "yr");
        ck(cudaMemcpy(yp1.data(), d_y2_pr, yp1.size() * sizeof(float), cudaMemcpyDeviceToHost), "yp1");
        ck(cudaMemcpy(yp2.data(), d_y1_pr, yp2.size() * sizeof(float), cudaMemcpyDeviceToHost), "yp2");
        int ds1 = 0, ds2 = 0;
        (void) max_abs_vec(yp1, yr, ds1);
        (void) max_abs_vec(yp2, yr, ds2);
        const bool ok_s = sym_ok && ref_ok && ds1 == 0 && ds2 == 0;
        std::printf("  %-5s native_mmvq_pair(4096+4096) T=4 routed=%d diffs=(%d,%d)  %s\n",
                    tnames[ti], (int) sym_ok, ds1, ds2, ok_s ? "PASS" : "FAIL");
        if (!ok_s) ++fails;

        k::v4_repack_gfx906_unregister(d_v1);
        k::v4_repack_gfx906_unregister(d_v2);
        cudaFree(d_v1); cudaFree(d_v2);
    }

    cudaFree(d_x); cudaFree(d_xq); cudaFree(d_y1_ref); cudaFree(d_y2_ref); cudaFree(d_y1_pr); cudaFree(d_y2_pr);
    cudaStreamDestroy(st);
    return fails;
}

void gdn_cpu_ref(std::vector<float>& state, const std::vector<float>& hbuf, int C,
                 const std::vector<float>& gate, const std::vector<float>& beta,
                 const std::vector<float>& z, const std::vector<float>& gamma, float eps,
                 std::vector<float>& y, int h_k, int h_v, int n_run, int t_out_begin, bool commit) {
    constexpr int S = 128;
    const int qk = S * h_k;
    const int vdim = S * h_v;
    std::vector<double> st(state.begin(), state.end());
    for (int t = 0; t < n_run; ++t) {
        const float* ht = hbuf.data() + static_cast<size_t>(t) * C;
        for (int head = 0; head < h_v; ++head) {
            const int qh = STRATA_GDN_QH(head, h_k, h_v);
            const double g = std::exp(static_cast<double>(gate[static_cast<size_t>(t) * h_v + head]));
            const double b = static_cast<double>(beta[static_cast<size_t>(t) * h_v + head]);
            std::vector<double> oc(S, 0.0);
            for (int col = 0; col < S; ++col) {
                double kv = 0.0;
                for (int r = 0; r < S; ++r) {
                    kv += st[(static_cast<size_t>(r) * h_v + head) * S + col] *
                          static_cast<double>(ht[qk + qh * S + r]);
                }
                const double delta = (static_cast<double>(ht[2 * qk + head * S + col]) - g * kv) * b;
                double o = 0.0;
                for (int r = 0; r < S; ++r) {
                    const size_t idx = (static_cast<size_t>(r) * h_v + head) * S + col;
                    st[idx] = g * st[idx] + static_cast<double>(ht[qk + qh * S + r]) * delta;
                    if (t >= t_out_begin) o += st[idx] * static_cast<double>(ht[qh * S + r]);
                }
                if (t >= t_out_begin) oc[col] = o / std::sqrt(static_cast<double>(S));
            }
            if (t >= t_out_begin) {
                double ss = 0.0;
                for (int col = 0; col < S; ++col) ss += oc[col] * oc[col];
                const double scale = 1.0 / std::sqrt(ss / static_cast<double>(S) + static_cast<double>(eps));
                for (int col = 0; col < S; ++col) {
                    const double zz = static_cast<double>(z[static_cast<size_t>(t) * vdim + head * S + col]);
                    const double sig = 1.0 / (1.0 + std::exp(-zz));
                    y[static_cast<size_t>(t) * vdim + head * S + col] =
                        static_cast<float>(oc[col] * scale * static_cast<double>(gamma[col]) * sig);
                }
            }
        }
    }
    if (commit) {
        for (size_t i = 0; i < state.size(); ++i) state[i] = static_cast<float>(st[i]);
    }
}

int test_p1_2_gdn_prefetch(std::mt19937& rng) {
    std::printf("\n[P1-2] STRATA_GDN_PREFETCH_GFX906=1: wave64 64-col coalesced GDN recurrence vs CPU FP64 oracle\n");
    int fails = 0;
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");

    constexpr int S = 128;
    const int h_k = 16, h_v = 32;
    const int C = 2 * S * h_k + S * h_v;  // 8192 (q4_lite)
    const int vdim = S * h_v;
    const int max_t = 8;
    const float eps = 1e-6f;

    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::uniform_real_distribution<float> gd(-1.5f, -0.05f);
    std::uniform_real_distribution<float> bd(0.05f, 0.95f);

    std::vector<float> h_state0(static_cast<size_t>(S) * h_v * S);
    std::vector<float> h_h(static_cast<size_t>(max_t) * C);
    std::vector<float> h_gate(static_cast<size_t>(max_t) * h_v);
    std::vector<float> h_beta(static_cast<size_t>(max_t) * h_v);
    std::vector<float> h_z(static_cast<size_t>(max_t) * vdim);
    std::vector<float> h_gamma(S);
    for (auto& v : h_state0) v = nd(rng);
    for (auto& v : h_h) v = nd(rng);
    for (auto& v : h_gate) v = gd(rng);
    for (auto& v : h_beta) v = bd(rng);
    for (auto& v : h_z) v = nd(rng);
    for (auto& v : h_gamma) v = bd(rng);

    float *d_state = nullptr, *d_h = nullptr, *d_gate = nullptr, *d_beta = nullptr, *d_z = nullptr, *d_gamma = nullptr, *d_y = nullptr;
    int32_t* d_keep = nullptr;
    void *d_xq_fused = nullptr, *d_xq_ref = nullptr;
    ck(cudaMalloc(&d_state, h_state0.size() * sizeof(float)), "d_state");
    ck(cudaMalloc(&d_h, h_h.size() * sizeof(float)), "d_h");
    ck(cudaMalloc(&d_gate, h_gate.size() * sizeof(float)), "d_gate");
    ck(cudaMalloc(&d_beta, h_beta.size() * sizeof(float)), "d_beta");
    ck(cudaMalloc(&d_z, h_z.size() * sizeof(float)), "d_z");
    ck(cudaMalloc(&d_gamma, h_gamma.size() * sizeof(float)), "d_gamma");
    ck(cudaMalloc(&d_y, static_cast<size_t>(max_t) * vdim * sizeof(float)), "d_y");
    ck(cudaMalloc(&d_keep, sizeof(int32_t)), "d_keep");
    ck(cudaMalloc(&d_xq_fused, k::native_q8_1_bytes(vdim, max_t)), "d_xq_fused");
    ck(cudaMalloc(&d_xq_ref, k::native_q8_1_bytes(vdim, max_t)), "d_xq_ref");

    ck(cudaMemcpy(d_h, h_h.data(), h_h.size() * sizeof(float), cudaMemcpyHostToDevice), "h");
    ck(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(float), cudaMemcpyHostToDevice), "gate");
    ck(cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * sizeof(float), cudaMemcpyHostToDevice), "beta");
    ck(cudaMemcpy(d_z, h_z.data(), h_z.size() * sizeof(float), cudaMemcpyHostToDevice), "z");
    ck(cudaMemcpy(d_gamma, h_gamma.data(), h_gamma.size() * sizeof(float), cudaMemcpyHostToDevice), "gamma");

    struct Case { const char* name; int n_tok; int keep; int t0; bool with_xq; };
    const Case cases[] = {
        {"verify_T1",       1, -1, 0, false},
        {"verify_T4_xq",    4, -1, 0, true},
        {"verify_T8_xq",    8, -1, 0, true},
        {"verify_T8_t0=4",  8, -1, 4, true},
        {"self_commit_T1",  1,  1, 0, true},
        {"commit_T4_k3",    4,  3, 4, false},
    };

    for (const auto& c : cases) {
        ck(cudaMemcpy(d_state, h_state0.data(), h_state0.size() * sizeof(float), cudaMemcpyHostToDevice), "rst state");
        ck(cudaMemsetAsync(d_y, 0, static_cast<size_t>(max_t) * vdim * sizeof(float), st), "rst y");
        int32_t* keep_ptr = nullptr;
        if (c.keep >= 0) {
            ck(cudaMemcpy(d_keep, &c.keep, sizeof(int32_t), cudaMemcpyHostToDevice), "keep");
            keep_ptr = d_keep;
        }
        k::gdn_step_norm_multi(d_state, d_h, C, d_gate, d_beta, d_z, d_gamma, eps, d_y, h_k, h_v,
                               c.n_tok, keep_ptr, st, c.t0, c.with_xq ? d_xq_fused : nullptr);
        if (c.with_xq && c.t0 < c.n_tok) {
            const int n_out = c.n_tok - c.t0;
            k::native_quantize_q8_1(d_y + static_cast<size_t>(c.t0) * vdim, d_xq_ref, vdim, n_out, st);
        }
        ck(cudaStreamSynchronize(st), "sync gdn");

        std::vector<float> st_gpu(h_state0.size()), y_gpu(static_cast<size_t>(max_t) * vdim);
        ck(cudaMemcpy(st_gpu.data(), d_state, st_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h st");
        ck(cudaMemcpy(y_gpu.data(), d_y, y_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h y");

        std::vector<float> st_ref = h_state0;
        std::vector<float> y_ref(static_cast<size_t>(max_t) * vdim, 0.0f);
        const int n_run = (c.keep >= 0) ? c.keep : c.n_tok;
        gdn_cpu_ref(st_ref, h_h, C, h_gate, h_beta, h_z, h_gamma, eps, y_ref, h_k, h_v, n_run, c.t0, c.keep >= 0);

        int sd = 0, yd = 0;
        const float smx = max_abs_vec(st_gpu, st_ref, sd);
        const float ymx = max_abs_vec(y_gpu, y_ref, yd);
        int xq_bad = 0;
        if (c.with_xq && c.t0 < c.n_tok) {
            const size_t xqb = k::native_q8_1_bytes(vdim, c.n_tok - c.t0);
            std::vector<uint8_t> xf(xqb), xr(xqb);
            ck(cudaMemcpy(xf.data(), d_xq_fused, xqb, cudaMemcpyDeviceToHost), "d2h xf");
            ck(cudaMemcpy(xr.data(), d_xq_ref, xqb, cudaMemcpyDeviceToHost), "d2h xr");
            for (size_t i = 0; i < xqb; ++i) if (xf[i] != xr[i]) ++xq_bad;
        }
        const bool ok = (smx < 5e-5f) && (ymx < 5e-5f) && (xq_bad == 0);
        std::printf("  %-16s state_max=%.2e y_max=%.2e xq_byte_diffs=%d  %s\n",
                    c.name, smx, ymx, xq_bad, ok ? "PASS" : "FAIL");
        if (!ok) ++fails;
    }

    cudaFree(d_state); cudaFree(d_h); cudaFree(d_gate); cudaFree(d_beta);
    cudaFree(d_z); cudaFree(d_gamma); cudaFree(d_y); cudaFree(d_keep);
    cudaFree(d_xq_fused); cudaFree(d_xq_ref);
    cudaStreamDestroy(st);
    return fails;
}

}  // namespace

int main() {
    setenv("STRATA_V4_REPACK_GFX906", "2", 1);
    setenv("STRATA_I8_IQ_DOWN_GFX906", "1", 1);
    setenv("STRATA_I8_KQUANT_T8", "1", 1);
    setenv("STRATA_QKVZ_MERGE_GFX906", "1", 1);
    setenv("STRATA_GDN_PREFETCH_GFX906", "1", 1);

    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "props");
    std::printf("v4_phase_c_parity on %s (%s)\n", prop.name, prop.gcnArchName);

    std::mt19937 rng(20261211u);
    int fails = 0;
    fails += test_p0_4b_v4_moe_decode(rng);
    fails += test_p0_4c_i8_prefill(rng);
    fails += test_p0_4d_mmvq_pair(rng);
    fails += test_p1_2_gdn_prefetch(rng);

    std::printf("\nv4_phase_c_parity: %s (fails=%d)\n", fails == 0 ? "ALL PASS" : "FAILED", fails);
    return fails == 0 ? 0 : 1;
}
