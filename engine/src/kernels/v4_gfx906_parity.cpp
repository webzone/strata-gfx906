// src/kernels/v4_gfx906_parity.cpp - End-to-end MI50 (gfx906) parity suite for:
//   (1) P0-1: STRATA_V4_REPACK_GFX906=1 (native_*_mmvq v4 vs raw + multi_exact + in-place dequant_f16/bf16)
//   (2) P0-2: STRATA_GR_Q8_GFX906=10 (persistent T=1 & 2-launch T=2..8 v4 sdot4 HC mixer + q8_mixed + inject)
//   (3) P0-3: STRATA_GEMM_Q8V_GFX906=1 (Gemm::native FP16 & Gemm::bf16_q8v_gfx906 BF16 vs dequant+rocBLAS)
//
// Synthetic GPU test; requires no model files. Sets the opt-in switches inside main() before first kernel call.
#include "strata/core/geometry.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/v4_registry_gfx906.hpp"
#include "strata/prefill/gemm.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "v4_gfx906_parity %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

uint16_t bf16_of(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 64u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

uint16_t f16_of(float f) { return __half_as_ushort(__float2half(f)); }

void fill_random_gguf(int type, std::vector<uint8_t>& buf, int n_in, int n_out, std::mt19937& rng) {
    const std::size_t bytes = k::native_mmvq_weight_bytes(type, n_in, n_out);
    buf.resize(bytes);
    for (auto& b : buf) b = static_cast<uint8_t>(rng() & 0xFFu);
    const std::size_t rb = bytes / static_cast<std::size_t>(n_out);
    std::uniform_real_distribution<float> sd(0.01f, 0.2f);
    for (int r = 0; r < n_out; ++r) {
        uint8_t* row = buf.data() + static_cast<std::size_t>(r) * rb;
        if (type == 8 || type == 2 || type == 20) {
            const int bs = (type == 8) ? 34 : 18;
            for (int b = 0; b < n_in / 32; ++b) {
                const uint16_t d = f16_of(sd(rng));
                std::memcpy(row + b * bs, &d, 2);
            }
        } else if (type == 12 || type == 13) {
            const int bs = (type == 12) ? 144 : 176;
            for (int b = 0; b < n_in / 256; ++b) {
                const uint16_t d = f16_of(sd(rng)), dm = f16_of(sd(rng));
                std::memcpy(row + b * bs + 0, &d, 2);
                std::memcpy(row + b * bs + 2, &dm, 2);
            }
        } else if (type == 14) {
            for (int b = 0; b < n_in / 256; ++b) {
                const uint16_t d = f16_of(sd(rng));
                std::memcpy(row + b * 210 + 208, &d, 2);
            }
        } else if (type == 23) {
            for (int b = 0; b < n_in / 256; ++b) {
                const uint16_t d = f16_of(sd(rng));
                std::memcpy(row + b * 136, &d, 2);
            }
        }
    }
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

int test_p0_1_mmvq_and_dequant(std::mt19937& rng) {
    std::printf("\n[P0-1] STRATA_V4_REPACK_GFX906=1: native_mmvq + multi_exact + in-place dequant\n");
    int fails = 0;
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");

    const int n_in = 512, n_out = 256, max_c = 8;
    std::vector<float> h_x(static_cast<std::size_t>(max_c) * n_in);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : h_x) v = nd(rng);

    float* d_x = nullptr;
    void* d_xq = nullptr;
    float *d_y_raw = nullptr, *d_y_v4 = nullptr;
    ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "d_x");
    ck(cudaMalloc(&d_xq, k::native_q8_1_bytes(n_in, max_c)), "d_xq");
    ck(cudaMalloc(&d_y_raw, static_cast<std::size_t>(max_c) * n_out * sizeof(float)), "d_y_raw");
    ck(cudaMalloc(&d_y_v4, static_cast<std::size_t>(max_c) * n_out * sizeof(float)), "d_y_v4");
    ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d x");
    k::native_quantize_q8_1(d_x, d_xq, n_in, max_c, st);

    struct Fmt { int type; const char* name; };
    const Fmt fmts[] = {{8, "Q8_0"}, {2, "Q4_0"}, {20, "IQ4_NL"}, {12, "Q4_K"}, {13, "Q5_K"}, {14, "Q6_K"}, {23, "IQ4_XS"}};
    for (const auto& f : fmts) {
        std::vector<uint8_t> h_raw;
        fill_random_gguf(f.type, h_raw, n_in, n_out, rng);
        const std::size_t v4b = k::v4_repack_gfx906_bytes(f.type, n_in, n_out);
        std::vector<uint8_t> h_v4(v4b);
        k::v4_repack_gfx906_pack_host(f.type, h_raw.data(), h_v4.data(), n_in, n_out);

        void *d_raw = nullptr, *d_v4 = nullptr;
        ck(cudaMalloc(&d_raw, h_raw.size()), "d_raw");
        ck(cudaMalloc(&d_v4, v4b), "d_v4");
        ck(cudaMemcpy(d_raw, h_raw.data(), h_raw.size(), cudaMemcpyHostToDevice), "h2d raw");
        ck(cudaMemcpy(d_v4, h_v4.data(), v4b, cudaMemcpyHostToDevice), "h2d v4");

        // Reference raw output (unregistered)
        k::native_mmvq(f.type, d_raw, d_xq, d_y_raw, n_in, n_out, max_c, st);
        ck(cudaStreamSynchronize(st), "sync raw");
        std::vector<float> y_raw(static_cast<std::size_t>(max_c) * n_out);
        ck(cudaMemcpy(y_raw.data(), d_y_raw, y_raw.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h raw");

        // Register v4 copy (in-place for Q8_0, shadow for others)
        const bool inplace = k::v4_repack_gfx906_inplace_eligible(f.type, n_in, n_out);
        const void* key = inplace ? d_v4 : d_raw;
        k::v4_repack_gfx906_register(key, d_v4, f.type, n_in, n_out, inplace);

        // 1-col baseline for multi_exact check
        std::vector<float> y_v4_1(static_cast<std::size_t>(max_c) * n_out);
        const std::size_t col_q8_bytes = k::native_q8_1_bytes(n_in, 1);
        for (int c = 0; c < max_c; ++c) {
            k::native_mmvq(f.type, key, static_cast<const uint8_t*>(d_xq) + c * col_q8_bytes,
                           d_y_v4 + static_cast<std::size_t>(c) * n_out, n_in, n_out, 1, st);
        }
        ck(cudaStreamSynchronize(st), "sync v4 1col");
        ck(cudaMemcpy(y_v4_1.data(), d_y_v4, y_v4_1.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h v4 1col");

        const double rl2 = rel_l2_vec(y_v4_1, y_raw);
        int multi_diffs = 0;
        for (int nc : {2, 4, 8}) {
            ck(cudaMemsetAsync(d_y_v4, 0, static_cast<std::size_t>(nc) * n_out * sizeof(float), st), "zero");
            k::native_mmvq(f.type, key, d_xq, d_y_v4, n_in, n_out, nc, st);
            ck(cudaStreamSynchronize(st), "sync v4 nc");
            std::vector<float> yn(static_cast<std::size_t>(nc) * n_out);
            ck(cudaMemcpy(yn.data(), d_y_v4, yn.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h v4 nc");
            for (std::size_t i = 0; i < yn.size(); ++i)
                if (std::memcmp(&yn[i], &y_v4_1[i], 4) != 0) ++multi_diffs;
        }

        // For in-place Q8_0, also verify dequant_f16 and dequant_bf16 bridges match raw bit-for-bit!
        int dq_diffs = 0;
        if (f.type == 8 && inplace) {
            uint16_t *d_f16_a = nullptr, *d_f16_b = nullptr, *d_bf_a = nullptr, *d_bf_b = nullptr;
            const std::size_t el = static_cast<std::size_t>(n_out) * n_in;
            ck(cudaMalloc(&d_f16_a, el * 2), "f16a"); ck(cudaMalloc(&d_f16_b, el * 2), "f16b");
            ck(cudaMalloc(&d_bf_a, el * 2), "bfa");   ck(cudaMalloc(&d_bf_b, el * 2), "bfb");
            k::dequant_f16(8, d_raw, 0, n_out, n_in, d_f16_a, st);
            k::dequant_f16(8, key,   0, n_out, n_in, d_f16_b, st);
            k::dequant_bf16(8, d_raw, 0, n_out, n_in, d_bf_a, st);
            k::dequant_bf16(8, key,   0, n_out, n_in, d_bf_b, st);
            ck(cudaStreamSynchronize(st), "sync dq");
            std::vector<uint16_t> fa(el), fb(el), ba(el), bb(el);
            ck(cudaMemcpy(fa.data(), d_f16_a, el * 2, cudaMemcpyDeviceToHost), "fa");
            ck(cudaMemcpy(fb.data(), d_f16_b, el * 2, cudaMemcpyDeviceToHost), "fb");
            ck(cudaMemcpy(ba.data(), d_bf_a, el * 2, cudaMemcpyDeviceToHost), "ba");
            ck(cudaMemcpy(bb.data(), d_bf_b, el * 2, cudaMemcpyDeviceToHost), "bb");
            for (std::size_t i = 0; i < el; ++i) {
                if (fa[i] != fb[i]) ++dq_diffs;
                if (ba[i] != bb[i]) ++dq_diffs;
            }
            cudaFree(d_f16_a); cudaFree(d_f16_b); cudaFree(d_bf_a); cudaFree(d_bf_b);
        }

        k::v4_repack_gfx906_unregister(key);
        cudaFree(d_raw); cudaFree(d_v4);

        const int bad = (rl2 > 2e-4 || multi_diffs != 0 || dq_diffs != 0) ? 1 : 0;
        fails += bad;
        std::printf("  %-6s inplace=%d | rel_L2_vs_raw=%.2e | multi_exact=%d | dq_diffs=%d -> %s\n",
                    f.name, inplace ? 1 : 0, rl2, multi_diffs, dq_diffs, bad == 0 ? "PASS" : "FAIL");
    }

    cudaFree(d_x); cudaFree(d_xq); cudaFree(d_y_raw); cudaFree(d_y_v4);
    cudaStreamDestroy(st);
    return fails;
}

int test_p0_2_hc_persist_v4(std::mt19937& rng) {
    std::printf("\n[P0-2] STRATA_GR_Q8_GFX906=10: persistent T=1 & 2-launch T=2..8 v4 sdot4 HC mixer\n");
    constexpr int64_t N = strata::core::kCompiledGeometry.n_embd;
    constexpr int64_t HC = strata::core::kCompiledGeometry.hc;
    constexpr int64_t D = N * HC;
    constexpr int64_t LR = strata::core::kCompiledGeometry.hc_lr;
    constexpr int TM = k::kFusedGrMaxT;

    int fails = 0;
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");

    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> wn(D), R((size_t) TM * D), bo((size_t) TM * N), inj((size_t) TM * HC);
    for (auto& x : wn) x = 1.0f + 0.15f * nd(rng);
    for (auto& x : R) x = nd(rng);
    for (auto& x : bo) x = 0.5f * nd(rng);
    for (auto& x : inj) x = nd(rng);

    std::vector<uint16_t> wd_bf((size_t) LR * D), wu_bf((size_t) D * LR), wi_bf((size_t) HC * D);
    for (auto& x : wd_bf) x = bf16_of(0.03f * nd(rng));
    for (auto& x : wu_bf) x = bf16_of(0.05f * nd(rng));
    for (auto& x : wi_bf) x = bf16_of(0.02f * nd(rng));

    float *d_wn = nullptr, *d_R_ref = nullptr, *d_R_v4 = nullptr, *d_bo = nullptr, *d_inj = nullptr;
    float *d_xn = nullptr, *d_lo_ref = nullptr, *d_lo_v4 = nullptr, *d_rs_ref = nullptr, *d_rs_v4 = nullptr;
    float *d_io_ref = nullptr, *d_io_v4 = nullptr, *d_mix_ref = nullptr, *d_mix_v4 = nullptr;
    uint16_t *d_wd_bf = nullptr, *d_wu_bf = nullptr, *d_wi_bf = nullptr;
    uint8_t *d_wd_q8_raw = nullptr, *d_wu_q8_raw = nullptr, *d_wd_v4 = nullptr, *d_wu_v4 = nullptr;
    uint8_t *d_q8m_ref = nullptr, *d_q8m_v4 = nullptr;
    unsigned* d_q8cnt = nullptr;

    const std::size_t wd_q8_b = static_cast<std::size_t>(LR) * (D / 32) * 34;
    const std::size_t wu_q8_b = static_cast<std::size_t>(D) * (LR / 32) * 34;
    const std::size_t q8m_row_b = static_cast<std::size_t>(N / 32) * 36;

    ck(cudaMalloc(&d_wn, wn.size() * 4), "wn");
    ck(cudaMalloc(&d_R_ref, R.size() * 4), "Rref");
    ck(cudaMalloc(&d_R_v4, R.size() * 4), "Rv4");
    ck(cudaMalloc(&d_bo, bo.size() * 4), "bo");
    ck(cudaMalloc(&d_inj, inj.size() * 4), "inj");
    ck(cudaMalloc(&d_xn, (size_t) TM * D * 4), "xn");
    ck(cudaMalloc(&d_lo_ref, (size_t) TM * LR * 4), "loref");
    ck(cudaMalloc(&d_lo_v4, (size_t) TM * LR * 4), "lov4");
    ck(cudaMalloc(&d_rs_ref, (size_t) TM * HC * 4), "rsref");
    ck(cudaMalloc(&d_rs_v4, (size_t) TM * HC * 4), "rsv4");
    ck(cudaMalloc(&d_io_ref, (size_t) TM * HC * 4), "ioref");
    ck(cudaMalloc(&d_io_v4, (size_t) TM * HC * 4), "iov4");
    ck(cudaMalloc(&d_mix_ref, (size_t) TM * N * 4), "mixref");
    ck(cudaMalloc(&d_mix_v4, (size_t) TM * N * 4), "mixv4");
    ck(cudaMalloc(&d_wd_bf, wd_bf.size() * 2), "wdbf");
    ck(cudaMalloc(&d_wu_bf, wu_bf.size() * 2), "wubf");
    ck(cudaMalloc(&d_wi_bf, wi_bf.size() * 2), "wibf");
    ck(cudaMalloc(&d_wd_q8_raw, wd_q8_b), "wdq8");
    ck(cudaMalloc(&d_wu_q8_raw, wu_q8_b), "wuq8");
    ck(cudaMalloc(&d_wd_v4, wd_q8_b), "wdv4");
    ck(cudaMalloc(&d_wu_v4, wu_q8_b), "wuv4");
    ck(cudaMalloc(&d_q8m_ref, (size_t) TM * q8m_row_b), "q8mref");
    ck(cudaMalloc(&d_q8m_v4, (size_t) TM * q8m_row_b), "q8mv4");
    ck(cudaMalloc(&d_q8cnt, static_cast<std::size_t>(N / 32) * sizeof(unsigned)), "q8cnt");

    ck(cudaMemcpy(d_wn, wn.data(), wn.size() * 4, cudaMemcpyHostToDevice), "h2d wn");
    ck(cudaMemcpy(d_bo, bo.data(), bo.size() * 4, cudaMemcpyHostToDevice), "h2d bo");
    ck(cudaMemcpy(d_inj, inj.data(), inj.size() * 4, cudaMemcpyHostToDevice), "h2d inj");
    ck(cudaMemcpy(d_wd_bf, wd_bf.data(), wd_bf.size() * 2, cudaMemcpyHostToDevice), "h2d wd");
    ck(cudaMemcpy(d_wu_bf, wu_bf.data(), wu_bf.size() * 2, cudaMemcpyHostToDevice), "h2d wu");
    ck(cudaMemcpy(d_wi_bf, wi_bf.data(), wi_bf.size() * 2, cudaMemcpyHostToDevice), "h2d wi");
    ck(cudaMemset(d_q8cnt, 0, static_cast<std::size_t>(N / 32) * sizeof(unsigned)), "zero cnt");

    // Quantize BF16 weights to Q8_0 on GPU, then repack to v4 on GPU and register!
    k::fused_gr_quantize_q8_0(d_wd_bf, d_wd_q8_raw, (LR * D) / 32, st);
    k::fused_gr_quantize_q8_0(d_wu_bf, d_wu_q8_raw, (D * LR) / 32, st);
    k::v4_repack_gfx906_pack_gpu(8, d_wd_q8_raw, d_wd_v4, D, LR, st);
    k::v4_repack_gfx906_pack_gpu(8, d_wu_q8_raw, d_wu_v4, LR, D, st);
    ck(cudaStreamSynchronize(st), "sync quant+pack");
    k::v4_repack_gfx906_register(d_wd_v4, d_wd_v4, 8, D, LR, true);
    k::v4_repack_gfx906_register(d_wu_v4, d_wu_v4, 8, LR, D, true);

    for (int T : {1, 2, 4, 8}) {
        for (int with_inj = 0; with_inj < 2; ++with_inj) {
            ck(cudaMemcpy(d_R_ref, R.data(), (size_t) T * D * 4, cudaMemcpyHostToDevice), "Rref");
            ck(cudaMemcpy(d_R_v4,  R.data(), (size_t) T * D * 4, cudaMemcpyHostToDevice), "Rv4");
            ck(cudaMemset(d_q8m_ref, 0, (size_t) T * q8m_row_b), "zref");
            ck(cudaMemset(d_q8m_v4,  0, (size_t) T * q8m_row_b), "zv4");

            k::FusedGrArgs aref[TM], av4[TM];
            for (int t = 0; t < T; ++t) {
                aref[t] = k::FusedGrArgs{};
                aref[t].R = d_R_ref + (size_t) t * D;
                aref[t].R_out = d_R_ref + (size_t) t * D;
                aref[t].apply = (with_inj != 0);
                aref[t].bo_prev = d_bo + (size_t) t * N;
                aref[t].inj_prev = d_inj + (size_t) t * HC;
                aref[t].w_norm = d_wn;
                aref[t].w_down = d_wd_bf;
                aref[t].w_up = d_wu_bf;
                aref[t].w_inject = with_inj ? d_wi_bf : nullptr;
                aref[t].eps = 1e-6f;
                aref[t].lo = d_lo_ref + (size_t) t * LR;
                aref[t].rs = d_rs_ref + (size_t) t * HC;
                aref[t].inject_out = with_inj ? (d_io_ref + (size_t) t * HC) : nullptr;
                aref[t].mixed = d_mix_ref + (size_t) t * N;
                aref[t].q8_mixed = d_q8m_ref + (size_t) t * q8m_row_b;
                aref[t].q8_cnt = d_q8cnt;

                av4[t] = aref[t];
                av4[t].R = d_R_v4 + (size_t) t * D;
                av4[t].R_out = d_R_v4 + (size_t) t * D;
                av4[t].q8_down = d_wd_v4;
                av4[t].q8_up = d_wu_v4;
                av4[t].lo = d_lo_v4 + (size_t) t * LR;
                av4[t].rs = d_rs_v4 + (size_t) t * HC;
                av4[t].inject_out = with_inj ? (d_io_v4 + (size_t) t * HC) : nullptr;
                av4[t].mixed = d_mix_v4 + (size_t) t * N;
                av4[t].q8_mixed = d_q8m_v4 + (size_t) t * q8m_row_b;
            }
            const bool qref = k::fused_gr_read_multi(aref, T, d_xn, st);
            const bool qv4  = k::fused_gr_read_multi(av4, T, d_xn, st);
            ck(cudaStreamSynchronize(st), "sync hc");

            std::vector<float> mr((size_t) T * N), mv((size_t) T * N);
            std::vector<float> lr((size_t) T * LR), lv((size_t) T * LR);
            std::vector<float> rr((size_t) T * D), rv((size_t) T * D);
            std::vector<float> ir((size_t) T * HC, 0.0f), iv((size_t) T * HC, 0.0f);
            ck(cudaMemcpy(mr.data(), d_mix_ref, mr.size() * 4, cudaMemcpyDeviceToHost), "mr");
            ck(cudaMemcpy(mv.data(), d_mix_v4,  mv.size() * 4, cudaMemcpyDeviceToHost), "mv");
            ck(cudaMemcpy(lr.data(), d_lo_ref,  lr.size() * 4, cudaMemcpyDeviceToHost), "lr");
            ck(cudaMemcpy(lv.data(), d_lo_v4,   lv.size() * 4, cudaMemcpyDeviceToHost), "lv");
            ck(cudaMemcpy(rr.data(), d_R_ref,   rr.size() * 4, cudaMemcpyDeviceToHost), "rr");
            ck(cudaMemcpy(rv.data(), d_R_v4,    rv.size() * 4, cudaMemcpyDeviceToHost), "rv");
            if (with_inj) {
                ck(cudaMemcpy(ir.data(), d_io_ref, ir.size() * 4, cudaMemcpyDeviceToHost), "ir");
                ck(cudaMemcpy(iv.data(), d_io_v4,  iv.size() * 4, cudaMemcpyDeviceToHost), "iv");
            }

            // Compare v4 q8_mixed directly against native_quantize_q8_1(d_mix_v4)!
            ck(cudaMemset(d_q8m_ref, 0, (size_t) T * q8m_row_b), "zcmp");
            k::native_quantize_q8_1(d_mix_v4, d_q8m_ref, (int) N, T, st);
            ck(cudaStreamSynchronize(st), "sync qcmp");
            std::vector<uint8_t> qb_ref((size_t) T * q8m_row_b), qb_v4((size_t) T * q8m_row_b);
            ck(cudaMemcpy(qb_ref.data(), d_q8m_ref, qb_ref.size(), cudaMemcpyDeviceToHost), "qbr");
            ck(cudaMemcpy(qb_v4.data(),  d_q8m_v4,  qb_v4.size(),  cudaMemcpyDeviceToHost), "qbv");
            const int q8m_diffs = (std::memcmp(qb_ref.data(), qb_v4.data(), qb_ref.size()) == 0) ? 0 : 1;

            const double emix = rel_l2_vec(mv, mr);
            const double elo  = rel_l2_vec(lv, lr);
            const double eR   = rel_l2_vec(rv, rr);
            const double einj = with_inj ? rel_l2_vec(iv, ir) : 0.0;
            // Q8_0 weights + Q8_1 quantized activations vs BF16 FP32 reference -> ~5e-3 rel_L2 expected; R & inject exact BF16 (< 1e-5)!
            const int bad = (!qref || !qv4 || q8m_diffs != 0 || emix > 1.5e-2 || elo > 1.5e-2 || eR > 1e-5 || einj > 1e-4) ? 1 : 0;
            fails += bad;
            std::printf("  T=%d inj=%d | mixed=%.2e lo=%.2e R=%.2e inj=%.2e q8m_exact=%d -> %s\n",
                        T, with_inj, emix, elo, eR, einj, q8m_diffs == 0 ? 1 : 0, bad == 0 ? "PASS" : "FAIL");
        }
    }

    k::v4_repack_gfx906_unregister(d_wd_v4);
    k::v4_repack_gfx906_unregister(d_wu_v4);
    cudaFree(d_wn); cudaFree(d_R_ref); cudaFree(d_R_v4); cudaFree(d_bo); cudaFree(d_inj);
    cudaFree(d_xn); cudaFree(d_lo_ref); cudaFree(d_lo_v4); cudaFree(d_rs_ref); cudaFree(d_rs_v4);
    cudaFree(d_io_ref); cudaFree(d_io_v4); cudaFree(d_mix_ref); cudaFree(d_mix_v4);
    cudaFree(d_wd_bf); cudaFree(d_wu_bf); cudaFree(d_wi_bf);
    cudaFree(d_wd_q8_raw); cudaFree(d_wu_q8_raw); cudaFree(d_wd_v4); cudaFree(d_wu_v4);
    cudaFree(d_q8m_ref); cudaFree(d_q8m_v4); cudaFree(d_q8cnt);
    cudaStreamDestroy(st);
    return fails;
}

int test_p0_3_gemm_q8v(std::mt19937& rng) {
    std::printf("\n[P0-3] STRATA_GEMM_Q8V_GFX906=1: Gemm::native(FP16) & Gemm::bf16_q8v_gfx906(BF16)\n");
    int fails = 0;
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");

    strata::prefill::Gemm gemm;
    std::string err;
    if (!gemm.init(st, 32ll << 20, err)) {
        std::fprintf(stderr, "Gemm::init failed: %s\n", err.c_str());
        return 1;
    }

    struct Shape { int64_t T, N, K; bool bf16; float beta; };
    const Shape shapes[] = {
        {64,  2048, 2048, false, 0.0f},
        {33,  256,  8192, true,  0.0f},
        {64,  8192, 256,  true,  0.0f},
        {128, 2048, 512,  false, 1.0f},
    };
    std::normal_distribution<float> nd(0.0f, 0.8f);
    for (const auto& s : shapes) {
        std::vector<uint8_t> h_raw;
        fill_random_gguf(8, h_raw, (int) s.K, (int) s.N, rng);
        const std::size_t v4b = k::v4_repack_gfx906_bytes(8, s.K, s.N);
        std::vector<uint8_t> h_v4(v4b);
        k::v4_repack_gfx906_pack_host(8, h_raw.data(), h_v4.data(), s.K, s.N);

        std::vector<uint16_t> h_x((size_t) s.T * s.K);
        for (auto& x : h_x) x = s.bf16 ? bf16_of(nd(rng)) : f16_of(nd(rng));
        std::vector<float> h_y0((size_t) s.T * s.N, 0.0f);
        if (s.beta != 0.0f) for (auto& y : h_y0) y = nd(rng);

        void *d_raw = nullptr, *d_v4 = nullptr;
        uint16_t *d_x = nullptr, *d_w_ref16 = nullptr;
        float *d_y_ref = nullptr, *d_y_q8v = nullptr;
        ck(cudaMalloc(&d_raw, h_raw.size()), "raw");
        ck(cudaMalloc(&d_v4, v4b), "v4");
        ck(cudaMalloc(&d_x, h_x.size() * 2), "x");
        ck(cudaMalloc(&d_w_ref16, (size_t) s.N * s.K * 2), "w16");
        ck(cudaMalloc(&d_y_ref, h_y0.size() * 4), "yref");
        ck(cudaMalloc(&d_y_q8v, h_y0.size() * 4), "yq8v");
        ck(cudaMemcpy(d_raw, h_raw.data(), h_raw.size(), cudaMemcpyHostToDevice), "h2d raw");
        ck(cudaMemcpy(d_v4, h_v4.data(), v4b, cudaMemcpyHostToDevice), "h2d v4");
        ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice), "h2d x");
        ck(cudaMemcpy(d_y_ref, h_y0.data(), h_y0.size() * 4, cudaMemcpyHostToDevice), "h2d yref");
        ck(cudaMemcpy(d_y_q8v, h_y0.data(), h_y0.size() * 4, cudaMemcpyHostToDevice), "h2d yq8v");

        // Reference via dequant + rocBLAS
        if (s.bf16) {
            k::dequant_bf16(8, d_raw, 0, s.N, s.K, d_w_ref16, st);
            gemm.bf16(d_x, d_w_ref16, d_y_ref, s.T, s.N, s.K, s.N, s.beta);
        } else {
            gemm.native(d_x, 8, d_raw, d_y_ref, s.T, s.N, s.K, s.N, s.beta);
        }

        // Direct v4 Q8V path
        k::v4_repack_gfx906_register(d_v4, d_v4, 8, s.K, s.N, true);
        bool ok = true;
        if (s.bf16) ok = gemm.bf16_q8v_gfx906(d_x, s.K, d_v4, d_y_q8v, s.T, s.N, s.K, s.N, s.beta);
        else gemm.native(d_x, 8, d_v4, d_y_q8v, s.T, s.N, s.K, s.N, s.beta);
        ck(cudaStreamSynchronize(st), "sync q8v");
        k::v4_repack_gfx906_unregister(d_v4);

        std::vector<float> yref(h_y0.size()), yq8v(h_y0.size());
        ck(cudaMemcpy(yref.data(), d_y_ref, yref.size() * 4, cudaMemcpyDeviceToHost), "yref");
        ck(cudaMemcpy(yq8v.data(), d_y_q8v, yq8v.size() * 4, cudaMemcpyDeviceToHost), "yq8v");
        const double rl2 = rel_l2_vec(yq8v, yref);
        const int bad = (!ok || rl2 > 1.2e-2) ? 1 : 0;
        fails += bad;
        std::printf("  %s T=%3lld N=%4lld K=%4lld beta=%.0f | rel_L2_vs_blas=%.3e -> %s\n",
                    s.bf16 ? "BF16" : "FP16", (long long) s.T, (long long) s.N, (long long) s.K,
                    s.beta, rl2, bad == 0 ? "PASS" : "FAIL");

        cudaFree(d_raw); cudaFree(d_v4); cudaFree(d_x); cudaFree(d_w_ref16);
        cudaFree(d_y_ref); cudaFree(d_y_q8v);
    }

    cudaStreamDestroy(st);
    return fails;
}

}  // namespace

int main() {
    setenv("STRATA_V4_REPACK_GFX906", "1", 1);
    setenv("STRATA_GR_Q8_GFX906", "10", 1);
    setenv("STRATA_GEMM_Q8V_GFX906", "1", 1);

    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "devprop");
    std::printf("v4_gfx906_parity on %s (%s, %d CUs) geometry=%s\n",
                prop.name, prop.gcnArchName, prop.multiProcessorCount, strata::core::kGeometryName);

    std::mt19937 rng(20261210u);
    int fails = 0;
    fails += test_p0_1_mmvq_and_dequant(rng);
    fails += test_p0_2_hc_persist_v4(rng);
    fails += test_p0_3_gemm_q8v(rng);

    std::printf("\nv4_gfx906_parity: %s (%d failures)\n", fails == 0 ? "PASS" : "FAIL", fails);
    return fails == 0 ? 0 : 1;
}
