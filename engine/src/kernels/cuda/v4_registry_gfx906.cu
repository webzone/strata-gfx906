// src/kernels/cuda/v4_registry_gfx906.cu - Layer-2 Strata wave64 v4 weight registry and Q8V/MMVQ dispatchers for gfx906.
//
// Delegates all Layer-1 v4 layout, GPU repack, MMVQ, and Q8V GEMM kernels to the vendored standalone
// gfx906-kit v0.4.0 in engine/include/gfx906_kit/gfx906_v4.cuh.
#include "strata/kernels/v4_registry_gfx906.hpp"

#if defined(STRATA_HIP_GFX906)

#include "gfx906_kit/gfx906_v4.cuh"

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace strata::kernels {
namespace {

std::mutex g_reg_mu;
std::unordered_map<const void*, V4RegEntry> g_reg;
std::atomic<std::size_t> g_reg_count{0};

constexpr int kMaxV4Devs = 16;
constexpr int kMaxV4Layers = 256;
std::atomic<uint8_t> g_exp_v4_layer[kMaxV4Devs][kMaxV4Layers];
std::atomic<int> g_exp_v4_count{0};

struct Q8VDevScratch {
    int8_t* xq = nullptr;
    std::size_t xq_bytes = 0;
    float* xd = nullptr;
    std::size_t xd_bytes = 0;
    float* part = nullptr;
    std::size_t part_floats = 0;
};

Q8VDevScratch g_q8v_dev[64];
std::mutex g_q8v_mu;

bool ensure_q8v_scratch(int dev, std::size_t want_xq, std::size_t want_xd, std::size_t want_part_floats,
                        void* workspace, std::size_t ws_bytes, hipStream_t stream,
                        int8_t*& xq_out, float*& xd_out, float*& part_out, std::size_t& part_floats_out) {
    auto align256 = [](std::size_t v) { return (v + 255u) & ~std::size_t(255u); };
    const std::size_t axq = align256(want_xq);
    const std::size_t axd = align256(want_xd);
    // Prefer caller-owned workspace if it fits xq + xd (+ optional Split-K partial buffer) cleanly.
    if (workspace != nullptr && (reinterpret_cast<uintptr_t>(workspace) & 15u) == 0 && ws_bytes >= axq + axd) {
        uint8_t* base = static_cast<uint8_t*>(workspace);
        xq_out = reinterpret_cast<int8_t*>(base);
        xd_out = reinterpret_cast<float*>(base + axq);
        const std::size_t rem_bytes = ws_bytes - (axq + axd);
        part_out = (rem_bytes >= 1024u) ? reinterpret_cast<float*>(base + axq + axd) : nullptr;
        part_floats_out = (part_out != nullptr) ? (rem_bytes / sizeof(float)) : 0u;
        return true;
    }

    if (dev < 0 || dev >= 64) return false;
    std::lock_guard<std::mutex> lk(g_q8v_mu);
    Q8VDevScratch& sc = g_q8v_dev[dev];
    if (sc.xq_bytes < want_xq || sc.xd_bytes < want_xd || sc.part_floats < want_part_floats) {
        (void) hipStreamSynchronize(stream);
        if (sc.xq_bytes < want_xq) {
            if (sc.xq) (void) hipFree(sc.xq);
            sc.xq = nullptr; sc.xq_bytes = 0;
            if (hipMalloc(reinterpret_cast<void**>(&sc.xq), axq) != hipSuccess) {
                (void) hipGetLastError();
                return false;
            }
            sc.xq_bytes = axq;
        }
        if (sc.xd_bytes < want_xd) {
            if (sc.xd) (void) hipFree(sc.xd);
            sc.xd = nullptr; sc.xd_bytes = 0;
            if (hipMalloc(reinterpret_cast<void**>(&sc.xd), axd) != hipSuccess) {
                (void) hipGetLastError();
                return false;
            }
            sc.xd_bytes = axd;
        }
        if (want_part_floats > 0 && sc.part_floats < want_part_floats) {
            if (sc.part) (void) hipFree(sc.part);
            sc.part = nullptr; sc.part_floats = 0;
            if (hipMalloc(reinterpret_cast<void**>(&sc.part), want_part_floats * sizeof(float)) == hipSuccess) {
                sc.part_floats = want_part_floats;
            } else {
                (void) hipGetLastError();
            }
        }
    }
    xq_out = sc.xq;
    xd_out = sc.xd;
    part_out = sc.part;
    part_floats_out = sc.part_floats;
    return xq_out != nullptr && xd_out != nullptr;
}

template <bool IS_BF16>
bool run_gemm_q8v_impl(const uint16_t* X, int64_t ldx, const void* W_key, float* Y,
                       int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                       void* workspace, std::size_t ws_bytes, void* stream) {
    if (!v4_repack_gfx906_gemm_q8v_enabled()) return false;
    if (T < 16 || N <= 0 || K <= 0 || (K % 128) != 0 || (beta != 0.0f && beta != 1.0f)) return false;

    V4RegEntry e;
    if (!v4_repack_gfx906_lookup(W_key, e)) return false;
    if (e.ggml_type != gfx906::gguf::kTypeQ8_0 || e.n_in != K || e.n_out != N) return false;

    const gfx906::v4::V4Layout L = gfx906::v4::make_layout(gfx906::gguf::kTypeQ8_0, K, N, 1);
    if (!L.valid()) return false;

    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) { (void) hipGetLastError(); return false; }

    const std::size_t want_xq = static_cast<std::size_t>(T) * static_cast<std::size_t>(K);
    const std::size_t want_xd = static_cast<std::size_t>(T) * static_cast<std::size_t>(K / 32) * sizeof(float);
    const int64_t tiles = ((N + 127) / 128) * ((T + 63) / 64);
    const std::size_t want_part = (tiles < 120) ? static_cast<std::size_t>(8 * T * N) : 0u;

    int8_t* xq = nullptr;
    float* xd = nullptr;
    float* part = nullptr;
    std::size_t part_floats = 0;
    hipStream_t hs = static_cast<hipStream_t>(stream);
    if (!ensure_q8v_scratch(dev, want_xq, want_xd, want_part, workspace, ws_bytes, hs,
                            xq, xd, part, part_floats)) {
        return false;
    }

    static bool said = false;
    if (!said) {
        said = true;
        std::fprintf(stderr, "strata prefill: MI50 (gfx906) direct-from-v4-Q8_0 sdot4 GEMM active (STRATA_GEMM_Q8V_GFX906=1)\n");
    }

    if constexpr (IS_BF16) {
        gfx906::gemm::quantize_bf16_to_q8_split(X, T, K, ldx, xq, xd, hs);
    } else {
        gfx906::gemm::quantize_f16_to_q8_split(X, T, K, ldx, xq, xd, hs);
    }
    return gfx906::gemm::launch_gemm_q8v(e.v4_ptr, L, xq, xd, Y, T, ldy, beta, part, part_floats, hs);
}

}  // namespace

int v4_repack_gfx906_mode() {
    static const int m = [] {
        const char* v = std::getenv("STRATA_V4_REPACK_GFX906");
        const int x = (v != nullptr && v[0] != '\0') ? std::atoi(v) : 0;
        if (x > 0) {
            std::fprintf(stderr, "strata v4_gfx906: wave64 v4 weight repacking enabled (STRATA_V4_REPACK_GFX906=%d)\n", x);
        }
        return x;
    }();
    return m;
}

bool v4_repack_gfx906_enabled() { return v4_repack_gfx906_mode() > 0; }

bool v4_repack_gfx906_experts_enabled() { return v4_repack_gfx906_mode() >= 2; }

bool v4_repack_gfx906_gemm_q8v_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GEMM_Q8V_GFX906");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on && v4_repack_gfx906_enabled();
}

bool v4_repack_gfx906_i8_iq_down_enabled() {
    static const int env_state = [] {
        const char* v = std::getenv("STRATA_I8_IQ_DOWN_GFX906");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (env_state >= 0) return env_state != 0;
    return v4_repack_gfx906_experts_enabled();
}

bool v4_repack_gfx906_qkvz_merge_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_QKVZ_MERGE_GFX906");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on && v4_repack_gfx906_enabled();
}

bool v4_repack_gfx906_supported(int ggml_type) {
    return gfx906::v4::mmvq_supported(ggml_type);
}

bool v4_repack_gfx906_expert_type_supported(int ggml_type) {
    switch (ggml_type) {
        case gfx906::gguf::kTypeQ8_0:
        case gfx906::gguf::kTypeQ4_K:
        case gfx906::gguf::kTypeQ5_K:
        case gfx906::gguf::kTypeQ6_K:
        case gfx906::gguf::kTypeIQ2_XXS:
        case gfx906::gguf::kTypeIQ2_XS:
        case gfx906::gguf::kTypeIQ3_XXS:
        case gfx906::gguf::kTypeIQ4_NL:
        case gfx906::gguf::kTypeIQ3_S:
        case gfx906::gguf::kTypeIQ2_S:
        case gfx906::gguf::kTypeIQ4_XS:
        case gfx906::gguf::kTypeIQ1_M:
        case gfx906::gguf::kTypeQ2_0:
            return true;
        default:
            return false;
    }
}

bool v4_repack_gfx906_expert_layer_eligible(int gu_type, int d_type, int64_t n_embd, int64_t n_ff,
                                            std::size_t up_off, std::size_t down_off, std::size_t tail_off,
                                            int had_block) {
    if (tail_off != 0 || had_block != 0) return false;
    if (!v4_repack_gfx906_expert_type_supported(gu_type) || !v4_repack_gfx906_expert_type_supported(d_type)) return false;
    const gfx906::v4::V4Layout gu_L = gfx906::v4::make_layout(gu_type, n_embd, n_ff, 1);
    const gfx906::v4::V4Layout d_L = gfx906::v4::make_layout(d_type, n_ff, n_embd, 1);
    if (!gu_L.is_inplace_compatible() || !d_L.is_inplace_compatible()) return false;
    return up_off == gu_L.mat_bytes && down_off == 2u * gu_L.mat_bytes;
}

bool v4_repack_gfx906_inplace_eligible(int ggml_type, int64_t n_in, int64_t n_out) {
    // Only Q8_0 is packed in-place (+0 B VRAM) so prefill fallback dequant_f16 / dequant_bf16 / hc_bf16_view
    // can reconstruct FP16/BF16 directly via launch_dequant_q8_0_to_{f16,bf16} with zero extra buffer.
    if (ggml_type != gfx906::gguf::kTypeQ8_0) return false;
    const gfx906::v4::V4Layout L = gfx906::v4::make_layout(ggml_type, n_in, n_out, 1);
    return L.is_inplace_compatible();
}

std::size_t v4_repack_gfx906_bytes(int ggml_type, int64_t n_in, int64_t n_out) {
    const gfx906::v4::V4Layout L = gfx906::v4::make_layout(ggml_type, n_in, n_out, 1);
    return L.valid() ? L.bytes : 0u;
}

bool v4_repack_gfx906_pack_host(int ggml_type, const void* src_gguf, void* dst_v4, int64_t n_in, int64_t n_out) {
    const gfx906::v4::V4Layout L = gfx906::v4::make_layout(ggml_type, n_in, n_out, 1);
    return L.valid() && gfx906::v4::pack_host(L, static_cast<const uint8_t*>(src_gguf), static_cast<uint8_t*>(dst_v4));
}

bool v4_repack_gfx906_pack_gpu(int ggml_type, const void* d_src_gguf, void* d_dst_v4, int64_t n_in, int64_t n_out,
                               void* stream) {
    const gfx906::v4::V4Layout L = gfx906::v4::make_layout(ggml_type, n_in, n_out, 1);
    return L.valid() && gfx906::v4::launch_pack_gpu(L, d_src_gguf, d_dst_v4, static_cast<hipStream_t>(stream));
}

bool v4_repack_gfx906_repack_expert_slot_gpu(int gu_type, int d_type, int64_t n_embd, int64_t n_ff,
                                             std::size_t up_off, std::size_t down_off, void* d_slot,
                                             void* d_tmp, std::size_t tmp_bytes, void* stream) {
    if (d_slot == nullptr || d_tmp == nullptr) return false;
    const gfx906::v4::V4Layout gu_L = gfx906::v4::make_layout(gu_type, n_embd, n_ff, 1);
    const gfx906::v4::V4Layout d_L = gfx906::v4::make_layout(d_type, n_ff, n_embd, 1);
    if (!gu_L.is_inplace_compatible() || !d_L.is_inplace_compatible()) return false;
    if (up_off != gu_L.mat_bytes || down_off != 2u * gu_L.mat_bytes) return false;
    const std::size_t total = down_off + d_L.mat_bytes;
    if (tmp_bytes < total) return false;
    hipStream_t hs = static_cast<hipStream_t>(stream);
    uint8_t* slot = static_cast<uint8_t*>(d_slot);
    uint8_t* tmp = static_cast<uint8_t*>(d_tmp);
    if (!gfx906::v4::launch_pack_gpu(gu_L, slot, tmp, hs)) return false;
    if (!gfx906::v4::launch_pack_gpu(gu_L, slot + up_off, tmp + up_off, hs)) return false;
    if (!gfx906::v4::launch_pack_gpu(d_L, slot + down_off, tmp + down_off, hs)) return false;
    return hipMemcpyAsync(slot, tmp, total, hipMemcpyDeviceToDevice, hs) == hipSuccess;
}

void v4_repack_gfx906_set_expert_layer(int dev, int64_t layer, bool on) {
    if (dev < 0 || dev >= kMaxV4Devs || layer < 0 || layer >= kMaxV4Layers) return;
    const uint8_t prev = g_exp_v4_layer[dev][layer].exchange(on ? 1u : 0u, std::memory_order_acq_rel);
    if (on && !prev) g_exp_v4_count.fetch_add(1, std::memory_order_acq_rel);
    else if (!on && prev) g_exp_v4_count.fetch_sub(1, std::memory_order_acq_rel);
}

bool v4_repack_gfx906_expert_layer(int dev, int64_t layer) {
    if (g_exp_v4_count.load(std::memory_order_acquire) == 0) return false;
    if (dev < 0 || dev >= kMaxV4Devs || layer < 0 || layer >= kMaxV4Layers) return false;
    return g_exp_v4_layer[dev][layer].load(std::memory_order_acquire) != 0;
}

bool v4_repack_gfx906_any_expert_layer() {
    return g_exp_v4_count.load(std::memory_order_acquire) > 0;
}

void v4_repack_gfx906_register(const void* key_ptr, const void* v4_ptr, int ggml_type, int64_t n_in, int64_t n_out,
                               bool inplace) {
    if (key_ptr == nullptr || v4_ptr == nullptr) return;
    const gfx906::v4::V4Layout L = gfx906::v4::make_layout(ggml_type, n_in, n_out, 1);
    if (!L.valid()) return;
    std::lock_guard<std::mutex> lk(g_reg_mu);
    g_reg[key_ptr] = V4RegEntry{v4_ptr, ggml_type, n_in, n_out, L.rg_bytes, inplace};
    g_reg_count.store(g_reg.size(), std::memory_order_release);
}

void v4_repack_gfx906_unregister(const void* key_ptr) {
    if (key_ptr == nullptr || g_reg_count.load(std::memory_order_relaxed) == 0) return;
    std::lock_guard<std::mutex> lk(g_reg_mu);
    g_reg.erase(key_ptr);
    g_reg_count.store(g_reg.size(), std::memory_order_release);
}

bool v4_repack_gfx906_lookup(const void* key_ptr, V4RegEntry& out) {
    if (key_ptr == nullptr || g_reg_count.load(std::memory_order_acquire) == 0) return false;
    std::lock_guard<std::mutex> lk(g_reg_mu);
    const auto it = g_reg.find(key_ptr);
    if (it == g_reg.end()) return false;
    out = it->second;
    return true;
}

bool v4_repack_gfx906_mmvq(int ggml_type, const void* weights_key, const void* x_q8_1, float* y,
                           int n_in, int n_out, int ncols, void* stream) {
    V4RegEntry e;
    if (!v4_repack_gfx906_lookup(weights_key, e)) return false;
    if (e.ggml_type != ggml_type || e.n_in != n_in || e.n_out != n_out) return false;
    const gfx906::v4::V4Layout L = gfx906::v4::make_layout(ggml_type, n_in, n_out, 1);
    if (!L.valid()) return false;
    return gfx906::v4::launch_mmvq(ggml_type, e.v4_ptr, L, static_cast<const gfx906::gguf::Q81Block*>(x_q8_1),
                                   y, ncols, static_cast<hipStream_t>(stream));
}

bool v4_repack_gfx906_mmvq_pair(int ggml_type, const void* w1_key, const void* w2_key, const void* x_q8_1,
                                float* y1, float* y2, int n_in, int n_out1, int n_out2, int ncols, void* stream) {
    if (w1_key == nullptr || w2_key == nullptr || x_q8_1 == nullptr || y1 == nullptr || y2 == nullptr) return false;
    V4RegEntry e1, e2;
    if (!v4_repack_gfx906_lookup(w1_key, e1) || !v4_repack_gfx906_lookup(w2_key, e2)) return false;
    if (e1.ggml_type != ggml_type || e2.ggml_type != ggml_type ||
        e1.n_in != n_in || e2.n_in != n_in ||
        e1.n_out != n_out1 || e2.n_out != n_out2) {
        return false;
    }
    const gfx906::v4::V4Layout L1 = gfx906::v4::make_layout(ggml_type, n_in, n_out1, 1);
    const gfx906::v4::V4Layout L2 = gfx906::v4::make_layout(ggml_type, n_in, n_out2, 1);
    if (!L1.valid() || !L2.valid()) return false;
    return gfx906::v4::launch_mmvq_pair(ggml_type, e1.v4_ptr, L1, y1, e2.v4_ptr, L2, y2,
                                        static_cast<const gfx906::gguf::Q81Block*>(x_q8_1),
                                        ncols, static_cast<hipStream_t>(stream));
}

bool v4_repack_gfx906_dequant_q8_0_f16(const void* weights_key, int64_t row0, int64_t rows, int64_t cols,
                                       int64_t ld, uint16_t* out, void* stream) {
    V4RegEntry e;
    if (!v4_repack_gfx906_lookup(weights_key, e) || !e.inplace || e.ggml_type != gfx906::gguf::kTypeQ8_0) return false;
    if (e.n_in != cols || row0 < 0 || rows <= 0 || row0 + rows > e.n_out) return false;
    const gfx906::v4::V4Layout L = gfx906::v4::make_layout(gfx906::gguf::kTypeQ8_0, e.n_in, e.n_out, 1);
    return gfx906::v4::launch_dequant_q8_0_to_f16(L, e.v4_ptr, row0, rows, ld > 0 ? ld : cols,
                                                  out, static_cast<hipStream_t>(stream));
}

bool v4_repack_gfx906_dequant_q8_0_bf16(const void* weights_key, int64_t row0, int64_t rows, int64_t cols,
                                        int64_t ld, uint16_t* out, void* stream) {
    V4RegEntry e;
    if (!v4_repack_gfx906_lookup(weights_key, e) || !e.inplace || e.ggml_type != gfx906::gguf::kTypeQ8_0) return false;
    if (e.n_in != cols || row0 < 0 || rows <= 0 || row0 + rows > e.n_out) return false;
    const gfx906::v4::V4Layout L = gfx906::v4::make_layout(gfx906::gguf::kTypeQ8_0, e.n_in, e.n_out, 1);
    return gfx906::v4::launch_dequant_q8_0_to_bf16(L, e.v4_ptr, row0, rows, ld > 0 ? ld : cols,
                                                   out, static_cast<hipStream_t>(stream));
}

bool v4_repack_gfx906_dequant_q8_0_bf16_flat(const void* weights_key, int64_t n_blocks, uint16_t* out, void* stream) {
    V4RegEntry e;
    if (!v4_repack_gfx906_lookup(weights_key, e) || !e.inplace || e.ggml_type != gfx906::gguf::kTypeQ8_0) return false;
    if ((e.n_in * e.n_out) / 32 != n_blocks) return false;
    const gfx906::v4::V4Layout L = gfx906::v4::make_layout(gfx906::gguf::kTypeQ8_0, e.n_in, e.n_out, 1);
    return gfx906::v4::launch_dequant_q8_0_to_bf16(L, e.v4_ptr, 0, e.n_out, e.n_in,
                                                   out, static_cast<hipStream_t>(stream));
}

bool v4_repack_gfx906_gemm_q8v_f16(const uint16_t* X_f16, int64_t ldx, const void* W_key, float* Y,
                                   int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                                   void* workspace, std::size_t ws_bytes, void* stream) {
    return run_gemm_q8v_impl<false>(X_f16, ldx, W_key, Y, T, N, K, ldy, beta, workspace, ws_bytes, stream);
}

bool v4_repack_gfx906_gemm_q8v_bf16(const uint16_t* X_bf16, int64_t ldx, const void* W_key, float* Y,
                                    int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                                    void* workspace, std::size_t ws_bytes, void* stream) {
    return run_gemm_q8v_impl<true>(X_bf16, ldx, W_key, Y, T, N, K, ldy, beta, workspace, ws_bytes, stream);
}

}  // namespace strata::kernels

#endif  // STRATA_HIP_GFX906
