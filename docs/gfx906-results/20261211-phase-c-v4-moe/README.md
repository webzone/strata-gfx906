# 2026-12-11 — MI50 (`gfx906`) Phase C: `gfx906-kit v0.4.0`, IQ `i8_expert` Prefill (`STRATA_I8_IQ_DOWN_GFX906=1`), In-Place `v4` MoE, Dual-Matrix `v4_mmvq_pair`, and Wave64 GDN Prefetch

Verified on T5810 (AMD Instinct MI50 32 GiB `gfx906:sramecc+:xnack-`, 60 CUs, Xeon E5-1650 v3 6C/12T, 107 GiB RAM, ROCm 7.10 `/opt/rocm-10.0/core-10.0`). All new switches default OFF.

## 1. Layer-1 `gfx906-kit v0.4.0` (`be6487b`) & Layer-2 Parity + Register Audit

- `gfx906-kit v0.4.0` (`be6487b`, vendored 22 files verified by `tools/verify_gfx906_kit.py`):
  - Added `IQ1_M (29)` `v4` layout (`v4_repack.cuh`), coalesced `v4_rd32`/`v4_rd16`/`v4_rd8` readers (`gguf_q8_fast.cuh`), zero-VRAM dual-matrix `launch_mmvq_pair` (`v4_mmvq.cuh`), and multi-TU-safe `static __global__` kernels.
  - `ctest --output-on-failure` on MI50: **8/8 PASS** (`5.31 s`).
  - `llvm-readelf --notes` spill audit: **119/119 `k_v4_mmvq*` kernels have `0` VGPR spills and `0` bytes scratch** (`max_vgpr=114`).
- `strata-gfx906` (`q4_lite`, `STRATA_HIP_GFX906=ON`, ROCm 7.10, `/data/strata-v4-work/build-q4lite-rocm10`):
  - `tools/verify_gfx906_kit.py --dir engine/include/gfx906_kit`: **OK** (`v0.4.0`, `be6487b04ceb`, 22 files).
  - `tools/check_vendored.py`: **OK** (llama.cpp/ggml pin `3cf03257f`).
  - `ctest -R isa_guard`: **1/1 PASS** (`2.49 s`).
  - `llvm-readelf --notes` spill audit across all new Layer-2 kernels (**135/135 kernels, `0` VGPR spills, `0` bytes scratch**):
    - `v4_moe_gu_kernel`: **13/13** (`0` spills, `max_vgpr=120`, `max_lds=16,384 B`).
    - `v4_moe_down_kernel`: **39/39** (`0` spills, `max_vgpr=134`, `max_lds=13,312 B`).
    - `i8b_kernel` (including newly unlocked IQ down types): **25/25** (`0` spills, `max_vgpr=192`).
    - `gdn_step_split_gfx906_kernel`: **2/2** (`0` spills, `max_vgpr=157`, `max_lds=4,096 B`).
    - `v4_registry_gfx906` `k_v4_mmvq_pair`: **56/56** (`0` spills, `max_vgpr=114`).
  - `v4_phase_c_parity` (`HIP_VISIBLE_DEVICES=1`): **61/61 ALL PASS (`fails=0`)**:
    - `[P0-4a/b]` 15 expert pairs covering all 13 quant types (`8, 12, 13, 14, 16, 17, 18, 20, 21, 22, 23, 29, 42`) with GPU in-place repack and compact `i8_few` scratch: **15/15 PASS** (`rel_L2` `5.75e-8 .. 9.26e-4`).
    - `[P0-4c]` 14 expert pairs × 2 tiles (tile-2 `i8_kernel` + tile-8 `i8b_kernel`, including all 9 live `GSQ-RCO` IQ pairs + K-quant tile-8): **28/28 BIT-EXACT (`v4_vs_raw_diffs=0`, `max=0.00e+00`)**, `i8_vs_grp <= 2.22e-3`.
    - `[P0-4d]` 12 `v4_mmvq_pair` / `native_mmvq_pair` tests (`Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `T=1,4,8`, asymmetric `8192+4096` and symmetric `4096+4096`): **12/12 BIT-EXACT (`diffs=(0,0)`)**.
    - `[P1-2]` 6 `STRATA_GDN_PREFETCH_GFX906=1` cases (verify `T=1,4,8`, partial `t0=4`, self-commit `T=1`, commit `T=4 k=3`, `xq_out`): **6/6 PASS** (`state_max <= 1.21e-7`, `y_max <= 1.13e-6`, `xq_byte_diffs=0`).
  - `v4_gfx906_parity` (Phase A+B regression): **19/19 PASS (`0` failures)**.

## 2. 5-Arm Live HTTP A/B Ablation on GPU 1 (`http-bench-ab.json`)

Back-to-back on T5810 GPU 1 (`HIP_VISIBLE_DEVICES=1`, `taskset -c 3-5,9-11`, `127.0.0.1:18082`; GPU 0 `:8081` untouched; production `:8082` restored and verified healthy afterward), running the live Dec 8 model `Qwen4-35B-A3B-Abliterated-ShortThink-CodeAgent-GSQ-RCO-IQ3_XXS` (`--max-context 327680 --kv fp16 --prefill 16384 --no-prefill-borrow --expert-cache 10240 --ple-io ram`, shared `/dev/shm/qwen4-35b-a3b-ngram-bf16.gguf`, DFlash2 `spec=8` `conf=0.55`, `temperature: 0`, `reasoning_effort: "none"`). All 5 arms use the same Phase C binary (`build-q4lite-rocm10/strata`) with different opt-in env overrides.

| Arm | Env Overrides (on top of live base) | VRAM (MiB) | SPSC Decode (256t) | Prose Decode (256t) | Cold ~1K Real Prefill (`cached=0`) | Cold ~12K Real Prefill (`cached=0`) | Cold ~24K Real Prefill (`cached=0`) | Warm ~24K Real / Effective Prefill |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`A0_baseline`** | *(none; `GR_Q8=9`)* | `27,118.4` | `132.52 tok/s` (`168/216`) | `102.86 tok/s` (`124/167`) | `486.43 tok/s` (`1,032t`, `2,121.6 ms`) | `1,263.15 tok/s` (`11,488t`, `9,094.7 ms`) | `1,279.95 tok/s` (`24,057t`, `18,795.3 ms`) | `189.60` / `147,413 tok/s` (`24,071` cached + `31` new) |
| **`B2_phase_ab`** | `V4=1, GR=10, Q8V=1` | `27,357.0` | `137.94 tok/s` (`+4.1%`) | `110.38 tok/s` (`+7.3%`) | `495.90 tok/s` (`+1.9%`, `1,052t`) | `1,306.59 tok/s` (`+3.4%`, `11,708t`) | `1,313.68 tok/s` (`+2.6%`, `24,517t`) | `217.24` / `172,123 tok/s` (`24,531` cached + `31` new) |
| **`C1_i8_iq_down`** | **`B2 + I8_IQ_DOWN=1`** | **`27,357.0`** | **`141.15 tok/s` (`+6.5%`)** | **`111.34 tok/s` (`+8.2%`)** | **`1,159.06 tok/s` (`+138.3%`, `959.4 ms`)** | **`1,486.16 tok/s` (`+17.7%`, `8,322.1 ms`)** | **`1,478.70 tok/s` (`+15.5%`, `17,513.4 ms`)** | **`217.39` / `181,921 tok/s`** (`25,911` cached + `31` new; decode `167.55 tok/s`) |
| **`C2a_v4_moe`** | `V4=2, GR=10, Q8V=1, I8_IQ_DOWN=1` | `27,357.1` | `135.79 tok/s` (`+2.5%`) | `104.24 tok/s` (`+1.3%`) | `1,039.93 tok/s` (`+113.8%`) | `1,441.48 tok/s` (`+14.1%`) | `1,436.73 tok/s` (`+12.2%`) | `194.36` / `162,646 tok/s` |
| **`C2b_full`** | `C2a + QKVZ_MERGE=1 + GDN_PREFETCH=1` | `27,358.8` | `135.17 tok/s` (`+2.0%`) | `104.22 tok/s` (`+1.3%`) | `1,015.25 tok/s` (`+108.7%`) | `1,457.09 tok/s` (`+15.4%`) | `1,435.98 tok/s` (`+12.2%`) | `193.75` / `153,513 tok/s` |

All 5 arms passed **4/4 exact needle checks** (`MI50-C-PP1K-OK`, `MI50-C-NEEDLE-12K-OK`, `MI50-C-NEEDLE-24K-OK`, `MI50-C-NEEDLE-24K-OK-CONFIRMED`), kept `10,240/10,240` experts 100% resident in VRAM, and captured all `T=1..8` zero-doorbell HIP graphs with `5,518–5,758 MiB` free VRAM. Short-prompt SPSC TTFT (`80` tokens) dropped from `1,018.7 ms` (`A0`) to **`339.5 ms`** (`C1`, **3.00× faster**).

## 3. Ablation Findings

1. **`C1_i8_iq_down` (`STRATA_V4_REPACK_GFX906=1 STRATA_GR_Q8_GFX906=10 STRATA_GEMM_Q8V_GFX906=1 STRATA_I8_IQ_DOWN_GFX906=1`) is the recommended MI50 configuration.**
   - `A0` and `B2` logged `every chunk runs 40 of 40 layers on the FP16 path` because `GSQ-RCO-IQ3_XXS` uses IQ down tensors (`IQ2_XS`/`IQ3_XXS`/`IQ3_S`/`IQ4_XS`).
   - `C1` switched all **40/40 layers to the `128x128` tile-8 `sdot4` int8 MoE kernels** at `+0.0 MiB` extra VRAM over `B2`, cutting 1K prefill latency by **2.38×** (`486.43 -> 1,159.06 tok/s real`), cutting 80-token TTFT by **3.00×** (`1,018.7 -> 339.5 ms`), raising 12K/24K sustained real prefill to **`1,486.16` / `1,478.70 tok/s`**, and delivering the highest decode speed (**`141.15 tok/s`** SPSC, **`111.34 tok/s`** prose).
2. **Why `C2a_v4_moe` (`STRATA_V4_REPACK_GFX906=2`) trailed `C1` despite `+0 B` in-place repacking (`40/40` layers = `10,240` slots in `430.0 ms`):**
   - `gfx906::v4::load_word<W>` issues nontemporal loads (`GLC=1, SLC=1`, bypassing L1/L2). In `i8b_kernel` (`i8_load_v4`), each expert's weights are reused across `T/128` tiles and each 256-value block header is read 8× across sub-blocks `ib=0..7`, so bypassing L2 causes repeated HBM fetches (`-3.0%` 12K/24K prefill). In `v4_moe_gfx906` decode, uncached split-word reads on 2-byte-shifted IQ blocks and half as many blocks per expert (`512/64 = 8` vs `EXP_MODE=8`'s `512/32 = 16`) trailed `EXP_MODE=8` by `-3.8%` SPSC / `-6.4%` prose.
3. **Why `C2b_full` (`+ QKVZ_MERGE=1 + GDN_PREFETCH=1`) trailed `C2a` slightly on decode (`135.79 -> 135.17 tok/s`) while matching bit-for-bit (`sha=2cf0cf55b5bc` SPSC, `04f70dba446e` prose):**
   - `STRATA_GDN_PREFETCH_GFX906=1` splits the GDN recurrence and output RMSNorm into **two kernel launches** (`gdn_step_split_gfx906_kernel` + `gdn_out_norm_kernel`) instead of one fused `gdn_step_norm_multi_kernel`, adding launch and intermediate HBM `y` traffic at `T=1..8`. `STRATA_QKVZ_MERGE_GFX906=1` was not yet ablated alone on top of `C1` without `GDN_PREFETCH`.
4. **Prompt token count note:** `make_haystack` embedded each arm's label inside each record line (`node=MI50-{arm}-12k`), so longer arm names tokenized to slightly more prompt tokens (`11,488..12,368` on `cold_12k`, `24,057..25,897` on `cold_24k`). All `real_prefill_tps` values normalize by `(prompt_tokens - cached_tokens) / (prompt_ms / 1000.0)` with `cached_tokens == 0` on every cold turn.
