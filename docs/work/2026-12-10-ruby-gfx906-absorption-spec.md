# `ruby-gfx906` Comparative Audit & `strata-gfx906` Performance Absorption Specification

Date: `2026-12-10`
Target repositories:
- Layer-1 Hub: `gfx906-kit` (`v0.2.0` -> `v0.3.0`)
- Layer-2 Spoke: `strata-gfx906` (branch `gfx906`, engine `0.1.75.2`, `q4_lite` / `flash_next` / `inkling`)
Reference audited: `G0ldd1/ruby-gfx906` v2.0 (MIT, `2026-12-10`, ~10.5K LOC HIP engine for MI50/MI60).

---

## 1. Benchmark Comparison Record [Canonical]

All numbers below come directly from `ruby-gfx906` published MI50 logs (`README.md`, `bench/README.md`, `models/qwen4-35b-a3b/bench-mi50.txt`) and `strata-gfx906` captured T5810 logs (`docs/gfx906-results/20261207-qwen4-dual-mi50-opt/`, `20261128-ink906-bench/`).

### 1.1 `Qwen4-35B-A3B-UD-Q4_K_XL` (1x MI50 32 GiB)

| Metric | `ruby-gfx906` v2.0 (ROCm 7.14, 190 W, <=40 C) | `strata-gfx906` v0.1.75.2 `q4_lite` (ROCm 7.10, 225 W, T5810) | Delta / Observation |
|---|---|---|---|
| Decode (plain, no spec) | **127.2 tok/s** (`7.86 ms/tok`) | Not measured standalone (~45–55 tok/s [Inference]) | Ruby **~2.3x** faster per forward pass |
| Decode (speculative) | **166.8 chat / 191.4 code / 232.2 edit** (MTP d=3, `blk.40` Q8_0 873 MiB, `gap=4`, 65K vocab); **161.5** (MTP d=1) | **111.2–111.4 prose** / **137.6–138.5 code** (DFlash2 `spec=8`, `conf=0.55`, `20.2–22.7 ms/round`); **99.5–100.2** (old MTP `spec=4`) | Ruby **+50% prose / +38% code** |
| Cold prefill (`pp512`) | **1,720.5 tok/s** real | **186–214** (54–68 tok), **1,300.5** (1.9K) | Ruby **+32%–40%** on short prompts |
| Cold prefill (`4K`–`8K`) | **1,579.3 tok/s** (`pp4096`) | **1,528.3 tok/s** real (`7,919` tok, 1 chunk, `cached_tokens: 0`) | Near parity (`~3%`) |
| Cold prefill (`11K`–`262K`) | **1,205** (`32K`), **943–980** (`64K`–`262K`), **590** (`1M`) | **1,491.7–1,492.5 tok/s** real flat (`11.2K`–`22.5K`) | **Strata wins** sustained long prefill |
| Warm Turn 2 Conversation Cache | Prefix KV reuse in VRAM/host RAM | **43,868.0 tok/s effective** (10,939 tok RAM restore in `28.9 ms`; `112.0 tok/s` real on 28 new tok) | **Strata wins** multi-turn RAM cache (64 GiB, 32 slots) |
| Dual-MI50 throughput | Layer split: `2,320 tok/s` (`pp4096`), `423 tok/s` (8 slots) | 2x independent servers: **3,042.8 tok/s sum** cold 8K prefill; **225.1–256.4 tok/s sum** concurrent decode | Strata wins aggregate independent throughput; Ruby wins single-stream split |
| Long context (`1M`) | **57.8 tok/s** decode at 1M (`--kv-host`, 26.6 GB VRAM + 35.7 GB RAM) | Tested to 128K VRAM + 262K pinned host KV | Ruby proves 1M host-KV viability |

### 1.2 `Inkling-2-Mini` (1x MI50 32 GiB)

| Metric | `ruby-gfx906` v2.0 | `strata-inkling` v0.1.70 (2026-11-28) |
|---|---|---|
| Decode | **84.1 tok/s** (`UD-Q4_K_XL`), **78.1 tok/s** (`GSQ-RCO IQ3_S`) | **24.0–27.6 tok/s** (`16K` ctx), **40.0 tok/s** (short probe) |
| Prefill | **691–855.7 tok/s** | **237.9–277.7 tok/s** (`16K`) |

---

## 2. Six Code-Verified Root Causes [Canonical]

1. **Wave64 `v4` weight repacking + `SMEM` scalar activations (`repack.h`, `mv_fast.inc`, `mv.hip`):**
   - Ruby groups 64 rows per wave (`lane = row`) and interleaves `dwordx4` quads for 1,024-byte contiguous `__builtin_nontemporal_load` (`address_space(1)`).
   - Activations are uniform across 64 lanes and load via `address_space(4)` (`SMEM` -> SGPRs), removing LDS bank conflicts and sub-warp reductions.
   - `amdgpu_waves_per_eu(4)` (1-col) / `(2)` (multi-col) plus runtime `hipFuncGetAttributes().localSizeBytes` spill splitting prevents silent VGPR spills.
2. **Single-launch persistent `sdot4` Hyper-Connection mixer (`qwen4_dec.inc:270-397`, `k_q4_hcf`):**
   - Qwen4 runs 81 HC mixers/token (~364 MB `Q8_0` weights/token, ~18% of active decode BW).
   - Strata's `fused_gr.cu` (`gr_down_q8_gfx906_kernel`, `gr_up_q8_gfx906_kernel`) dequantizes `Q8_0` to FP32 `float4` and runs FP32 `fmaf` over 2–3 launches; `STRATA_HC_PERSIST=1` hard-exits on wave64 (`prop.warpSize != 32`).
   - Ruby runs 1 persistent `sdot4` launch (`<= 60` blocks on 60 CUs) with `Wu` preloaded, 4-lane `q8_1_store8`, `buffer_wbinvl1`, and per-grid-size arrival counters.
3. **Direct-from-`v4`-`Q8_0` `sdot4` dense prefill GEMM (`gemm.hip:756-928`, `k_mmq<1,true,true>`):**
   - Strata's `Gemm::native()` dequantizes dense `Q8_0` to FP16 scratch + calls rocBLAS `f16c` (26.8 TFLOPS ceiling + dequant write/read traffic + `widen_rows_f16`).
   - Ruby reads `v4 Q8_0` directly into 30.7 KiB LDS (2 CTAs/CU, zero temp buffer), runs `sdot4` (53.6 TOPS ceiling), uses 1D token-tile-first grid swizzling (`SWZ`), and auto-splits K on narrow shapes.
4. **3-launch fused MoE + shared expert decode (`qwen4_dec.inc:652-859`):**
   - `k_q4_router` (FP32 router + shared gate + atomic last-block + Wave0 DPP/ballot Top-K), `k_q4_gu` (routed + shared gate/up/SwiGLU/`q8_1`), `k_q4_down` (576 threads = `K+1` wave64s computing 8 routed + 1 shared + weighted sum in LDS).
   - Eliminates `shared_expert_multi` separate launches, `f32_to_bf16_bulk`, and intermediate `parts_out` HBM round-trips when all experts are VRAM-resident.
5. **Merged `attn_qkv_gate` & fused GDN state-prefetch decode + DPP column-split prefill (`qwen35.hip:220-395`, `qwen4_host.inc:540-577`):**
   - Eliminates a matvec launch per GDN layer and hides HBM state latency behind alpha/beta/conv/L2norm.
6. **Lightweight `2026-12-07` `blk.40`-only MTP head (873 MiB) + adaptive depth `gap=4` + 65K draft vocab (`docs/mtp-head.md`):**
   - Shares trunk `output.weight` and halts drafting early when `top1 - top2 < gap`, reducing wasted verify rounds.

### Strata Strengths That MUST Remain Intact

- `STRATA_I8_KQUANT_T8=1` (`128x128` tile-8 MoE prefill, `0` spills) and `STRATA_SELECT_SIMT=3` (`fdot2` QSA scorer) -> flat `1,492–1,528 tok/s` long cold prefill.
- Hybrid VRAM/RAM/SSD expert tiering (`mmap-experts`, adaptive async tiering, 100B+ models).
- 64 GiB host RAM Conversation Cache (`28.9 ms` restore) + DFlash2 + `--batch-mtp` + disjoint CPU core dual-card serving.
- All new features are **opt-in** (default OFF; baseline stays byte-identical).

---

## 3. Layer-2 Implementation Specification (`strata-gfx906`)

All engine-agnostic primitives live in `gfx906-kit v0.3.0` and arrive in `engine/include/gfx906_kit/` via `tools/sync_to_spoke.py`. Layer-2 integrates them behind explicit opt-in switches under `#if defined(STRATA_HIP_GFX906)`.

### 3.1 P0-1 — In-VRAM `v4` Dense & HC Weight Registry (`STRATA_V4_REPACK_GFX906=1`)

**Goal:** Losslessly repack eligible VRAM-resident `Q8_0`, `Q4_0`, `IQ4_NL`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS` dense projections and `hc_q8` projections into wave64 `v4` layout at load time with **zero disk changes** and **`+0 MiB` VRAM overhead** for aligned matrices (`N % 64 == 0 && rem == 0`).

**Files:**
- `engine/include/strata/kernels/v4_registry_gfx906.hpp` (new, `#if defined(STRATA_HIP_GFX906)`)
- `engine/src/kernels/cuda/v4_registry_gfx906.cu` (new, compiled under `STRATA_HIP_GFX906`)
- `engine/src/core/native_dense.cpp` (register/unregister hook alongside `STRATA_Q8_INPLACE` and `hc_q8`)
- `engine/src/kernels/cuda/native_mmvq.cu` (dispatch hook in `native_q8_0_mmvq`, `native_q4_k_mmvq`, `native_q5_k_mmvq`, `native_q6_k_mmvq`, `native_iq4_xs_mmvq`, `native_q4_0_mmvq`, `native_iq4_nl_mmvq`)
- `engine/src/kernels/cuda/dequant_bf16.cu` (bridge `dequant_f16` when a `v4` in-place `Q8_0` weight falls back to FP16 path)

**Exact contract:**
- Env flag: `STRATA_V4_REPACK_GFX906` (`0` = off [default]; `1` = repack eligible dense + `hc_q8` matrices; `2` = also repack `ExpertCache` sealed all-resident slots).
- **Dense matrices in `NativeDense::load`:**
  - When `STRATA_V4_REPACK_GFX906 >= 1` and `v4::is_inplace_compatible(type, ne0, ne1)` (holds for all Qwen4/Flash-Next `Q8_0`/`K-quant` dense weights except `blk.1.ple_key.weight` which stays raw):
    - Pack directly on host into staging buffer (`gfx906::v4::pack_host`) OR upload raw and run `gfx906::v4::launch_pack_gpu` via a single reusable scratch buffer (`max_mat_bytes`, freed immediately after load).
    - Register `(device_ptr -> V4Entry{device_ptr, layout, inplace=true})` in `v4_registry_gfx906`.
    - Release unregisters every key in `NativeDense::release()`.
  - For non-aligned `hc_q8` tensors (specifically `hc_*_inject.weight` with `N=4`, padded to 64 rows = `~280 KiB` total across 40 layers): allocate exact `layout.mat_bytes` and register `v4_ptr` keyed by `ref.hc_q8`.
  - **Fallback safety:** In `dequant_f16()` (and `fused_gr_dequant_q8_0()`), check `v4_registry_lookup(W)`. If found with `inplace == true`, run `gfx906::v4::launch_dequant_to_f16` / `unpack` so non-`Q8V` fallback shapes (`K % 128 != 0`, `beta != 0`, or prefill HC `hc_bf16_view`) remain 100% exact without keeping a duplicate copy!
- **Decode dispatch in `native_mmvq.cu`:**
  - Before `kq906::launch<TYPE>` and `native_q8_0_packed`, if `v4_registry_lookup(weights)` succeeds, invoke `gfx906::v4::launch_mmvq(...)`.
  - Guarantee: `ncols in {1..8}` produces bit-identical output per column to `ncols == 1` (preserving Strata's `multi_exact` contract).

### 3.2 P0-2 — Wave64 Single-Launch Persistent `sdot4` Hyper-Connection Mixer (`STRATA_GR_Q8_GFX906=10`)

**Goal:** Eliminate FP32 dequantization inside Qwen4's 81 HC mixers/token and eliminate the 2–3 kernel launch boundary on `T=1`, using `sdot4` on `v4 Q8_0` weights.

**Files:**
- `engine/src/kernels/cuda/fused_gr.cu` (inside `#if defined(STRATA_HIP_GFX906)`, new mode `STRATA_GR_Q8_GFX906=10`)
- `engine/src/kernels/cuda/gr_multi_parity.cu` (verify parity against default BF16 / `STRATA_GR_Q8_GFX906=9` across `T=1..8`)

**Exact arithmetic & Strata contract (CRITICAL — verified against `fused_gr.cu:5652-5711`):**
- Strata's `FusedGrArgs` defines:
  - `inj_prev[c]` is stored **un-divided** by `HC`; apply uses `2.0f * sigmoidf(inj_prev[c] / (float) HC)`.
  - `lo[r] = silu(dot(w_down[r], xn) / (float) HC)` for `0 <= r < LR`.
  - `inject_out[c] = dot(w_inject[c], xn)` (**NOT divided by `HC`** — differs from `ruby-gfx906`!).
  - `R_out[c, d] = R[c, d] + bo_prev[d] * 2.0f * sigmoidf(inj_prev[c] / (float) HC)` when `apply == true`.
  - `mixed[d] = (1 / HC) * sum_{c=0..HC-1} (R_out[c, d] * w_norm[c, d] * rs[c] * sigmoidf(dot(w_up[c*N + d], lo)))`.
  - When `q8_mixed != nullptr`: write `q8_1` image of `mixed` directly in the epilogue (zero extra launch, zero `q8_cnt` atomics because block `b` owns 64 contiguous elements = 2 complete `Q8_1` blocks!).
- **Geometry parameterization (supports both `q4_lite` `N=2048, HC=4, LR=256` and `flash_next` `N=2560, HC=4, LR=320`):**
  - `v4` `q8_down` (`[LR][HC*N]`) + `q8_up` (`[HC*N][LR]`) looked up via `v4_registry_lookup(m.a[0].q8_down)` and `v4_registry_lookup(m.a[0].q8_up)`.
  - `w_inject` (4 rows): if `q8_inject != nullptr` and registered as `v4`, run `sdot4` on `v4 q8_inject`; otherwise compute 4-row BF16 dot directly inside the down blocks (`bx == n_rg_down` or wave-parallel on `x` before quantization — only `4 * 8192 * 2 = 64 KiB`!).
  - **`T == 1` persistent kernel (`gr_q8_v4_persist_gfx906_kernel<M_SPLIT>`):**
    - Grid size `G = n_rg_down * HC * M_SPLIT` (`<= 60` blocks on MI50 60 CUs: for `LR=256` (`n_rg=4`), `M_SPLIT=3` -> `48` blocks; for `LR=320` (`n_rg=5`), `M_SPLIT=3` -> `60` blocks!).
    - Preloads `wu` (`LR/64` superblocks × 17 dwords) for `blockIdx.x < N / 64` BEFORE `hcdown` executes.
    - Computes `R'`, `ss`, `rs[c]`, `q8_1_store8(xn)` in LDS, `q8v4_dot` into `part`, then runs a **deadlock-guarded grid barrier**:
      - Per-grid-size arrival counter `g_gr_v4_arrive[64]` (`uint64_t`, monotonic target `(a / G + 1) * G`, never reset).
      - Timeout guard via `wall_clock64()` (`kTicksRun` = 2 s, `kTicksCheck` = 50 ms on init probe) + `buffer_wbinvl1()` after barrier.
    - Blocks `b < N / 64` reduce `part`, write `lo` + `inject_out`, quantize `lo` to `q8_1` via `q8_1_store_dpp`, run `q8v4_dot(wu)`, update `R_out`, write `mixed` AND `q8_mixed` in 1 launch!
  - **`T in {2..8}` (verify windows, e.g., DFlash2 `spec=8` / MTP `spec=4`):**
    - 2-launch `v4 sdot4` pipeline (`gr_down_q8_v4_gfx906_kernel<T, M_SPLIT>` + `gr_up_q8_v4_gfx906_kernel<T, 4*M_SPLIT>`): preloads `wv`/`wu` once into registers and loops `t = 0..T-1` over the same weights (eliminates `T`-fold HBM weight re-reads, fuses `lo` + `inject_out` + `q8_mixed` epilogue with zero `q8_cnt` atomics!).
  - **Self-check & fallback:** If `v4` pointers are missing or startup residency probe times out, automatically falls back cleanly to `STRATA_GR_Q8_GFX906=9`.

### 3.3 P0-3 — Direct `v4 Q8_0` `sdot4` Dense Prefill GEMM (`STRATA_GEMM_Q8V_GFX906=1`)

**Goal:** Accelerate dense `Q8_0` projections during prompt prefill (`attn_qkv`, `attn_gate`, `ssm_out`, `attn_q/k/v/output`, `ffn_*_shexp`, `hc_*`) by replacing `dequant_f16` + rocBLAS `f16c` + `widen_rows_f16` with `gfx906::gemm::launch_gemm_q8v`.

**Files:**
- `engine/src/prefill/gemm.cu` (hook at top of `Gemm::native()` under `#if defined(STRATA_HIP_GFX906)`)
- `engine/include/strata/prefill/gemm.hpp` (add lightweight `q8v_xq_`, `q8v_xd_`, `q8v_part_` scratch pointers, grown lazily or carved from `workspace_`)
- `engine/src/prefill/prefill.cpp` (optional: when `STRATA_HC_Q8=1` and `STRATA_GEMM_Q8V_GFX906=1`, route `hc_down`/`hc_up` prefill GEMMs through `Gemm::native(..., 8, w->hc_q8, ...)` instead of `hc_bf16_view` + `Gemm::bf16`, eliminating HC BF16 dequantization during prefill too!)

**Dispatch rules:**
- Enabled when `STRATA_GEMM_Q8V_GFX906=1` (opt-in, default `0`) AND `STRATA_V4_REPACK_GFX906 >= 1`.
- Triggers in `Gemm::native()` when:
  - `ggml_type == 8` (`Q8_0`),
  - `T >= 16` (`T < 16` falls through or uses `v4_mmvq`),
  - `(K % 128) == 0` and `(N % 64) == 0`,
  - `(beta == 0.0f || beta == 1.0f)`,
  - `v4_registry_lookup(W_blocks)` succeeds.
- Scratch allocation: uses `workspace_` (`ws_bytes_`) first for `xq` (`T * K` B) + `xd` (`T * K/32 * 4` B) + `splitk_part`; falls back to lazy device buffer if `ws_bytes_` is smaller; falls back cleanly to `dequant_f16` + `f16_impl` on allocation failure.
- **Activation quantization dedup (P0-3b):** Remember last `(X, T, K, ldx)` quantized in `Gemm` (invalidated on any write/sync or keyed by caller hint when `attn_qkv` + `attn_gate`, `q` + `k` + `v`, or `sh_gate` + `sh_up` share `X`).

### 3.4 P0-4 — Sealed `v4` Resident MoE Decode + Merged `attn_qkv_gate` (`STRATA_MOE_V4_FUSE_GFX906=1`)

**Goal:** Bring `v4` 1,024-byte coalesced reads and 3-launch fused MoE+shared decode to 100%-resident MI50 deployments (`ar_on() == true`, e.g., Qwen4-35B-A3B `10,240/10,240` resident).

**Files:**
- `engine/src/core/expert_cache.cpp` / `engine/src/core/expert_source.cpp` (when `STRATA_V4_REPACK_GFX906=2` and all experts are resident: repack each resident slot's gate/up/down blobs in-place on GPU via `launch_v4_pack_gpu` right before `ExpertCache::seal()`, reusing the exact `STRATA_EXPERT_NIBBLE` safety seal!)
- `engine/src/kernels/cuda/kq_expert_gfx906.cuh` + `iq_kernels.cu` (add `v4` fast-path for `native_expert_grouped` and fused 3-launch `moe_v4_decode_gfx906` combining routed + shared `gu` + `down` when `ar_on()`)
- `engine/src/kernels/cuda/i8_expert.cuh` (add `V4=true` weight loader specialization to `128x128` tile-8 prefill kernel so `STRATA_V4_REPACK_GFX906=2` composes cleanly with `STRATA_I8_KQUANT_T8=1` and improves prefill load coalescing too!)
- `engine/src/core/verify.cpp` (call fused MoE+shared decode when `ar_on() && moe_v4_fuse_on()`, and merge `attn_qkv` + `attn_gate` single-launch when `STRATA_QKVZ_MERGE_GFX906=1`).

### 3.5 P1-1 — Lightweight `blk.40` MTP Loader, Adaptive Depth `STRATA_MTP_GAP`, & 65K Draft Vocab

**Goal:** Enable A/B benchmarking of Qwen4's `2026-12-07` `blk.40`-only `Q8_0` MTP head (`873 MiB`, shared trunk head) + `gap=4` early stopping against DFlash2 `spec=8`.

**Files:**
- `engine/src/core/mtp.cpp` & `engine/include/strata/core/mtp.hpp`:
  - Add `STRATA_MTP_GAP` (`float`, default `0.0f` = disabled; e.g. `4.0f`): after each draft step, stop drafting further tokens when `top1_logit - top2_logit < gap` (reusing `top1`/`top2` already computed in `mtp.cpp:722`!).
  - Support loading single-layer `blk.40`-only MTP GGUF directly sharing trunk `output.weight` and capping draft head rows to `STRATA_MTP_VOCAB_CAP` (e.g., `65536`) when no separate `draft_vocab.bin` is supplied.

### 3.6 P1-2 — GDN State Prefetch Decode & Column-Split DPP Prefill

**Files:**
- `engine/src/kernels/cuda/gdn_decode.cu` (or `verify_kernels.cu` GDN recurrence kernel): hoist GDN state `S` loads before alpha/beta/conv1d/L2norm computation on `gfx906` behind `STRATA_GDN_PREFETCH_GFX906=1`.
- `engine/src/prefill/gdn_chunk.cu`: add `gfx906` wave64 DPP column-split scan kernel behind `STRATA_GDN_SCAN_GFX906=1`.

### 3.7 P1-3 & P2 — Future Spoke Targets (Scoped After P0+P1 Validation)

- **P1-3:** Hybrid short/long MoE prefill dispatcher (`T <= 256` -> 1-wave `NC=8/16` `v4_mmq_items`; `T > 256` -> existing `128x128` tile-8 `i8_expert.cuh`).
- **P1-4:** `strata-inkling` `gfx906` native `v4` + `hipGraph` + `fdot2` attention port (lifting Inkling-2-Mini from `27 tok/s` toward `80+ tok/s`).
- **P2:** Dual-MI50 coherent mapped-host All-Reduce Tensor Split (`tsplit`) for dense models (`27B`–`70B`) and 1M-context `--kv-host` streaming mode.

---

## 4. Phased Delivery & Verification Matrix

| Phase | Deliverables | Host / Static Checks (Mac, `HTTPS_PROXY=http://127.0.0.1:9`) | GPU Verification Gate (T5810 MI50, Owner Approval Required) |
|---|---|---|---|
| **Phase A (Layer-1)** | `gfx906-kit v0.3.0`: `mem_loads.h`, `wave32_on_64.h`, `v4_layout.h`, `v4_repack.cuh`, `v4_mmvq.cuh`, `gguf_gemm_q8v.cuh`, `gguf_q8_fast.cuh`, tests & bench | Header syntax check, `verify_vendored_kit.py` dry run | `ctest` 100% PASS, `llvm-readelf --notes` `0` spills, `bench_v4_gfx906` beats `v0.2.0`; tag `v0.3.0`, sync into `strata-gfx906` |
| **Phase B (P0-1 + P0-2 + P0-3)** | `strata-gfx906`: `v4_registry_gfx906`, `STRATA_V4_REPACK_GFX906=1`, `STRATA_GR_Q8_GFX906=10`, `STRATA_GEMM_Q8V_GFX906=1` | `terminal/tools/test_setup_*.py`, `tools/verify_gfx906_kit.py`, `tools/check_isa_guard.py` | `build-q4lite-rocm10` clean build; `mmvq_multi_parity`, `gr_multi_parity` (`T=1..8`), `gemm_dequant_side_parity` (`Q8V`) PASS; paired A/B live Qwen4 decode + `pp512`/`pp4096`/`8K`/`22.5K` cold prefill + needle recall |
| **Phase C (P0-4 + P1-1 + P1-2)** | Sealed `v4` resident MoE + 3-launch fused MoE decode (`STRATA_V4_REPACK_GFX906=2`, `STRATA_MOE_V4_FUSE_GFX906=1`), `STRATA_MTP_GAP`, GDN state prefetch | Setup & unit tests | `native_grouped_parity`, `native_i8_parity` (`V4=true`), live paired A/B Qwen4 decode & prefill vs Phase B + Ruby 2.0 baseline; archive prior `README.md` result to `docs/GFX906.md` before updating `README.md` |

### Target Performance Envelope (1x MI50 32 GiB, `Qwen4-35B-A3B-UD-Q4_K_XL`) [Inference]

- **Plain decode (no spec):** `~50 -> 115–130 tok/s` (`> 2.2x`)
- **Speculative decode (DFlash2 `spec=8` or MTP d=3 `gap=4`):** `111–138 -> 170–230 tok/s` (`+50%–65%`)
- **Cold prefill (`pp512`..`pp4096`):** `1,300 -> 1,700–1,850 tok/s` real (`cached_tokens: 0`)
- **Cold sustained prefill (`8K`–`22.5K`):** `1,492–1,528 -> 1,750–1,950 tok/s` real (`cached_tokens: 0`, combining `Q8V` dense + `128x128` tile-8 MoE + `fdot2` QSA)
- **Dual-MI50 aggregate (`:8081` + `:8082`):** `~3,600+ tok/s` cold prefill sum, `~350–450 tok/s` concurrent decode sum

---

## 6. Measured Implementation Closeout (2026-12-10 & 2026-12-11 — Canonical)

- **Phase A+B (`gfx906-kit v0.3.0` / `9d0d8ab` + `strata-gfx906` `ec44ea1be`):** `8/8` Layer-1 `ctest` PASS, `65/65` + `17/17` kernels `0` spills, `19/19` `v4_gfx906_parity` PASS; live GPU 1 A/B on `GSQ-RCO-IQ3_XXS` (`B2` vs `A0`): SPSC `+11.0%`, prose `+6.0%`, cold prefill `+4.0..+7.1%`.
- **Phase C (`gfx906-kit v0.4.0` / `be6487b` + `strata-gfx906`):** `8/8` Layer-1 `ctest` PASS, `119/119` Layer-1 + `135/135` Layer-2 kernels `0` VGPR spills / `0` scratch, `61/61` `v4_phase_c_parity` PASS + `19/19` `v4_gfx906_parity` PASS.
  - **Recommended production config (`C1_i8_iq_down`):** `STRATA_V4_REPACK_GFX906=1 STRATA_GR_Q8_GFX906=10 STRATA_GEMM_Q8V_GFX906=1 STRATA_I8_IQ_DOWN_GFX906=1` (`+0.0 MiB` over `B2`). Moves all 40/40 IQ MoE layers off FP16 fallback onto `128x128` tile-8 int8 kernels: 80-tok TTFT `1,018.7 -> 339.5 ms` (**3.00x**), cold ~1K real prefill `486.43 -> 1,159.06 tok/s` (**+138.3% / 2.38x**), cold ~12K `1,263.15 -> 1,486.16 tok/s` (**+17.7%**), cold ~24K `1,279.95 -> 1,478.70 tok/s` (**+15.5%**), warm ~24K `189.60 -> 217.39 real` / `147,413 -> 181,921 effective` (**+23.4%**), SPSC decode `132.52 -> 141.15 tok/s` (**+6.5%**), prose decode `102.86 -> 111.34 tok/s` (**+8.2%**).
  - **Negative ablation findings (`C2a_v4_moe` & `C2b_full`, kept opt-in OFF by default):** `STRATA_V4_REPACK_GFX906=2` (`40/40` layers in-place repacked in `430.0 ms`, `+0 B` VRAM) trailed `C1` (`135.79` SPSC, `1,441.5` 12K real) due to nontemporal (`GLC=1, SLC=1`) loads bypassing L2 in `i8_load_v4` and lower block concurrency (`8` vs `16` blocks/expert) in `v4_moe_gfx906`. `STRATA_GDN_PREFETCH_GFX906=1` split GDN recurrence + output norm into two launches, adding launch and HBM `y` overhead at `T=1..8`.
  - **Phase C.1 Precision Tuning (`gfx906-kit v0.4.1` / `2af5211` — Canonical):**
    - Switched `v4_rd*` & `i8_v4_ld32_span` to L1/L2-cached `load_word_cached`, added `sb_dot_dispatch_indirect` for `NC=1..4` with zero-spill `#pragma unroll 1` `Q4_K`/`IQ4_XS`, parallelized `v4_moe_gu` gate/up waves, capped `v4_moe_down` at `<=109` VGPRs (`0` spills, 2× occupancy), and fused `gdn_out_norm` into single-launch `gdn_step_norm_gfx906_kernel` (`86–106` VGPRs, `0` spills). `201/201` kernels `0` VGPR spills; `61/61` `v4_phase_c_parity` PASS; `19/19` `v4_gfx906_parity` PASS.
    - 7-arm isolated live HTTP A/B on GPU 1 (`GSQ-RCO-IQ3_XXS`, identical prompt lengths, raw JSON `docs/gfx906-results/20261211-phase-c1-tuned/http-bench-ab.json`): **`C1_qkvz_gdn`** (`V4=1, GR=10, Q8V=1, I8_IQ_DOWN=1, QKVZ_MERGE=1, GDN_PREFETCH=1`, bit-identical to `C1_base`) is the overall champion: SPSC **`143.00 tok/s`** (`+8.6%`), prose **`112.88 tok/s`** (`+9.4%`), 80t TTFT **`336.5 ms`** (`2.98×`), cold 1K **`1,140.23`** (`+129.3%`), cold 12K **`1,504.78`** (`+18.4%`), cold 24K **`1,480.77`** (`+15.5%`), warm 24K **`219.70 real` / `174,089 eff`** (`174.22` decode, `+17.9%`). `C2a`/`C2b` (`V4=2`) jumped to `112.06–113.07 tok/s` prose (`+8.5%`) and `1,468.5–1,471.8` 12K real, while remaining opt-in for K-quant / `Q8_0` models.
