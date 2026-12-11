// include/strata/kernels/v4_registry_gfx906.hpp - Opt-in MI50/MI60 (gfx906) wave64 v4 weight registry & dispatchers.
//
// Opt-in switches (all default OFF, keeping baseline byte-identical):
//   STRATA_V4_REPACK_GFX906=1 : repack eligible VRAM-resident dense/HC/head matrices into lossless wave64 v4 layout
//                               (+0 B VRAM for aligned Q8_0 in-place; shadow copy for non-Q8_0 dense matrices).
//   STRATA_V4_REPACK_GFX906=2 : also repack all-resident sealed ExpertCache slots in-place (+0 B VRAM) to wave64 v4
//                               for coalesced MoE decode (v4_moe_gfx906) and prefill (i8_expert v4 loader).
//   STRATA_GEMM_Q8V_GFX906=1  : run prefill Q8_0 dense & HC projections directly on v4 Q8_0 via gfx906-kit Q8V sdot4 GEMM.
//   STRATA_I8_IQ_DOWN_GFX906=1: unlock i8_expert tile-8 sdot4 prefill for IQ2/IQ3/IQ1_M down types (auto-on when REPACK>=2).
//   STRATA_QKVZ_MERGE_GFX906=1: zero-VRAM dual-matrix v4_mmvq_pair for GDN attn_qkv+attn_gate, QSA K+V, shared gate+up.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

struct V4RegEntry {
    const void* v4_ptr = nullptr;
    int ggml_type = -1;
    int64_t n_in = 0;
    int64_t n_out = 0;
    std::size_t rg_bytes = 0;
    bool inplace = false;
};

#if defined(STRATA_HIP_GFX906)

int v4_repack_gfx906_mode();
bool v4_repack_gfx906_enabled();
bool v4_repack_gfx906_experts_enabled();
bool v4_repack_gfx906_gemm_q8v_enabled();
bool v4_repack_gfx906_i8_iq_down_enabled();
bool v4_repack_gfx906_qkvz_merge_enabled();
bool v4_repack_gfx906_supported(int ggml_type);
bool v4_repack_gfx906_expert_type_supported(int ggml_type);
bool v4_repack_gfx906_expert_layer_eligible(int gu_type, int d_type, int64_t n_embd, int64_t n_ff,
                                            std::size_t up_off, std::size_t down_off, std::size_t tail_off,
                                            int had_block);
bool v4_repack_gfx906_inplace_eligible(int ggml_type, int64_t n_in, int64_t n_out);
std::size_t v4_repack_gfx906_bytes(int ggml_type, int64_t n_in, int64_t n_out);

bool v4_repack_gfx906_pack_host(int ggml_type, const void* src_gguf, void* dst_v4, int64_t n_in, int64_t n_out);
bool v4_repack_gfx906_pack_gpu(int ggml_type, const void* d_src_gguf, void* d_dst_v4, int64_t n_in, int64_t n_out,
                               void* stream);
bool v4_repack_gfx906_repack_expert_slot_gpu(int gu_type, int d_type, int64_t n_embd, int64_t n_ff,
                                             std::size_t up_off, std::size_t down_off, void* d_slot,
                                             void* d_tmp, std::size_t tmp_bytes, void* stream);

void v4_repack_gfx906_set_expert_layer(int dev, int64_t layer, bool on);
bool v4_repack_gfx906_expert_layer(int dev, int64_t layer);
bool v4_repack_gfx906_any_expert_layer();

void v4_repack_gfx906_register(const void* key_ptr, const void* v4_ptr, int ggml_type, int64_t n_in, int64_t n_out,
                               bool inplace);
void v4_repack_gfx906_unregister(const void* key_ptr);
bool v4_repack_gfx906_lookup(const void* key_ptr, V4RegEntry& out);

// Decode / verify wave64 v4 MMVQ dispatchers (return false if key is not registered).
bool v4_repack_gfx906_mmvq(int ggml_type, const void* weights_key, const void* x_q8_1, float* y,
                           int n_in, int n_out, int ncols, void* stream);
bool v4_repack_gfx906_mmvq_pair(int ggml_type, const void* w1_key, const void* w2_key, const void* x_q8_1,
                                float* y1, float* y2, int n_in, int n_out1, int n_out2, int ncols, void* stream);

// Fallback dequant bridges for in-place v4 Q8_0 matrices (returns false if key is not registered as inplace v4 Q8_0).
bool v4_repack_gfx906_dequant_q8_0_f16(const void* weights_key, int64_t row0, int64_t rows, int64_t cols,
                                       int64_t ld, uint16_t* out, void* stream);
bool v4_repack_gfx906_dequant_q8_0_bf16(const void* weights_key, int64_t row0, int64_t rows, int64_t cols,
                                        int64_t ld, uint16_t* out, void* stream);
bool v4_repack_gfx906_dequant_q8_0_bf16_flat(const void* weights_key, int64_t n_blocks, uint16_t* out, void* stream);

// Direct-from-v4-Q8_0 INT8 sdot4 prefill GEMM (returns false to fall back to dequant + rocBLAS).
bool v4_repack_gfx906_gemm_q8v_f16(const uint16_t* X_f16, int64_t ldx, const void* W_key, float* Y,
                                   int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                                   void* workspace, std::size_t ws_bytes, void* stream);
bool v4_repack_gfx906_gemm_q8v_bf16(const uint16_t* X_bf16, int64_t ldx, const void* W_key, float* Y,
                                    int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                                    void* workspace, std::size_t ws_bytes, void* stream);

#else

inline int v4_repack_gfx906_mode() { return 0; }
inline bool v4_repack_gfx906_enabled() { return false; }
inline bool v4_repack_gfx906_experts_enabled() { return false; }
inline bool v4_repack_gfx906_gemm_q8v_enabled() { return false; }
inline bool v4_repack_gfx906_i8_iq_down_enabled() { return false; }
inline bool v4_repack_gfx906_qkvz_merge_enabled() { return false; }
inline bool v4_repack_gfx906_supported(int) { return false; }
inline bool v4_repack_gfx906_expert_type_supported(int) { return false; }
inline bool v4_repack_gfx906_expert_layer_eligible(int, int, int64_t, int64_t, std::size_t, std::size_t,
                                                   std::size_t, int) { return false; }
inline bool v4_repack_gfx906_inplace_eligible(int, int64_t, int64_t) { return false; }
inline std::size_t v4_repack_gfx906_bytes(int, int64_t, int64_t) { return 0; }
inline bool v4_repack_gfx906_pack_host(int, const void*, void*, int64_t, int64_t) { return false; }
inline bool v4_repack_gfx906_pack_gpu(int, const void*, void*, int64_t, int64_t, void*) { return false; }
inline bool v4_repack_gfx906_repack_expert_slot_gpu(int, int, int64_t, int64_t, std::size_t, std::size_t,
                                                    void*, void*, std::size_t, void*) { return false; }
inline void v4_repack_gfx906_set_expert_layer(int, int64_t, bool) {}
inline bool v4_repack_gfx906_expert_layer(int, int64_t) { return false; }
inline bool v4_repack_gfx906_any_expert_layer() { return false; }
inline void v4_repack_gfx906_register(const void*, const void*, int, int64_t, int64_t, bool) {}
inline void v4_repack_gfx906_unregister(const void*) {}
inline bool v4_repack_gfx906_lookup(const void*, V4RegEntry&) { return false; }
inline bool v4_repack_gfx906_mmvq(int, const void*, const void*, float*, int, int, int, void*) { return false; }
inline bool v4_repack_gfx906_mmvq_pair(int, const void*, const void*, const void*, float*, float*,
                                       int, int, int, int, void*) { return false; }
inline bool v4_repack_gfx906_dequant_q8_0_f16(const void*, int64_t, int64_t, int64_t, int64_t, uint16_t*, void*) { return false; }
inline bool v4_repack_gfx906_dequant_q8_0_bf16(const void*, int64_t, int64_t, int64_t, int64_t, uint16_t*, void*) { return false; }
inline bool v4_repack_gfx906_dequant_q8_0_bf16_flat(const void*, int64_t, uint16_t*, void*) { return false; }
inline bool v4_repack_gfx906_gemm_q8v_f16(const uint16_t*, int64_t, const void*, float*, int64_t, int64_t, int64_t,
                                          int64_t, float, void*, std::size_t, void*) { return false; }
inline bool v4_repack_gfx906_gemm_q8v_bf16(const uint16_t*, int64_t, const void*, float*, int64_t, int64_t, int64_t,
                                           int64_t, float, void*, std::size_t, void*) { return false; }

#endif

}  // namespace strata::kernels
