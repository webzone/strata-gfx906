# 2026-12-10 — MI50 (`gfx906`) `gfx906-kit v0.3.0` Wave64 `v4` Repack, Persistent `v4` HC Mixer, and Direct `Q8V` Prefill GEMM (P0-1 / P0-2 / P0-3)

Verified on T5810 (AMD Instinct MI50 32 GiB `gfx906:sramecc+:xnack-`, 60 CUs, Xeon E5-1650 v3 6C/12T, 107 GiB RAM, ROCm 7.10 `/opt/rocm-10.0/core-10.0`). All new switches default OFF.

## 1. Phase A — Standalone `gfx906-kit v0.3.0` (`9d0d8ab`) & `strata-gfx906` Parity

- `gfx906-kit v0.3.0` (`ctest --output-on-failure`): **8/8 PASS** (`2.88 s`), including `gfx906_test_v4_repack` (all 13 GGUF formats + `v4 Q8_0 -> FP16/BF16` dequant bridges), `gfx906_test_v4_mmvq` (7 formats `Q8_0`/`Q4_0`/`IQ4_NL`/`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`, FP64 oracle `rel_L2 <= 9.5e-8`, `multi_exact = 0`, Split-K PASS), and `gfx906_test_gemm_q8v` (FP16/BF16/FP32, `beta = 0/1`, `ldx > K`, `ldy > N`, Split-K PASS).
- `llvm-readelf --notes` register & spill audit on `gfx906_test_v4_mmvq` + `gfx906_test_gemm_q8v`: **65/65 audited kernels have `0` VGPR/scratch spills** (`k_gemm_q8v`: `127 VGPR, 34 SGPR, 0 spill`).
- `gfx906_bench_v4_gfx906` microbenchmark on MI50 (not model tok/s):
  - `MMVQ Q8_0 8192x2048`: `T=1` `564.6–577.1 GB/s` (`1.54–1.58x` vs v0.2), `T=4` `652.2 GB/s` (`1.16x`), `T=8` `621.5 GB/s` (`1.44x`).
  - `MMVQ Q4_K / Q5_K / Q6_K / IQ4_XS 2048x2048`: `1.64–2.25x` vs v0.2 at `T=4..8` (`Q4_K T=4` `2.09x`, `IQ4_XS T=8` `2.25x`, `Q6_K T=8` `1.92x`).
  - `Q8V` direct-from-v4-Q8_0 `sdot4` GEMM (`2D SWZ_T=8` swizzle): `attn_qkv`/`attn_q` `T=4096` **23.61 TOPS**, `ssm_out` `T=4096` **22.87 TOPS**, `hc_up` `T=4096` **15.79 TOPS**, `hc_down` `T=4096` **14.54 TOPS**.
- `strata-gfx906` (`q4_lite`, `STRATA_HIP_GFX906=ON`, ROCm 7.10):
  - `verify_gfx906_kit.py`: **OK** (`v0.3.0`, commit `9d0d8ababab2`, 22 files).
  - `ctest -R isa_guard`: **PASS** (`2.51 s`).
  - `v4_gfx906_parity` (`HIP_VISIBLE_DEVICES=1`): **19/19 PASS** (`0` failures) — P0-1 all 7 types `8.87e-8..1.18e-7 rel_L2` vs raw + `multi_exact=0` + `dq_diffs=0`; P0-2 `STRATA_GR_Q8_GFX906=10` `T=1,2,4,8` with/without `inject` (`R=0.00e+00`, `inj<=2.77e-7`, `q8m_exact=1`); P0-3 `Gemm::native` FP16 & `Gemm::bf16_q8v_gfx906` BF16 `beta=0/1` (`rel_L2 <= 5.6e-3`).
  - `llvm-readelf --notes` on all 17 HC v4 kernels (`gr_q8_v4_persist_gfx906_kernel`, `gr_down_q8_v4_gfx906_kernel<1..8>`, `gr_up_q8_v4_gfx906_kernel<1..8>`): **17/17 kernels have `0` VGPR spills and `0` SGPR spills**.
  - Existing parity suites: `native_i8_parity` **all ok**, `gemm_dequant_side_parity` **OK**.

## 2. Phase B — Paired Live HTTP A/B Benchmark on GPU 1 (`http-bench-ab.json`)

Back-to-back on T5810 GPU 1 (`HIP_VISIBLE_DEVICES=1`, `taskset -c 3-5,9-11`, `127.0.0.1:18082`; GPU 0 `:8081` untouched; production `:8082` restored and verified healthy afterward), running the live Dec 8 production model `Qwen4-35B-A3B-Abliterated-ShortThink-CodeAgent-GSQ-RCO-IQ3_XXS` (`--max-context 327680 --kv fp16 --prefill 16384 --expert-cache 10240`, shared `/dev/shm/qwen4-35b-a3b-ngram-bf16.gguf`, DFlash2 `spec=8` `conf=0.55`, `temperature: 0`, `reasoning_effort: "off"`, all requests `cached_tokens: 0`):

| Config | VRAM (GB) | SPSC Decode (256 tok) | Prose Decode (256 tok) | Cold ~1.1K Real Prefill | Cold ~12K Real Prefill | Cold ~26K Real Prefill | Needle Recall |
|---|---:|---:|---:|---:|---:|---:|---|
| **A0** (live prod baseline binary, `GR_Q8=9`) | `28.433` | `139.94 tok/s` (`180/239`) | `101.38 tok/s` (`118/141`) | `491.7 tok/s` | `1,279.6 tok/s` | `1,296.5 tok/s` | 3/3 exact |
| **B0** (new binary, all v4 flags OFF) | `28.429` | `133.70 tok/s` (`177/243`) | `97.22 tok/s` (`115/148`) | `496.7 tok/s` | `1,290.0 tok/s` | `1,301.6 tok/s` | 3/3 exact |
| **B1** (`V4_REPACK=1`, `GR_Q8=10`, `Q8V=0`) | `28.679` | `154.79 tok/s` (`182/248`) | `107.47 tok/s` (`122/143`) | `487.2 tok/s` | `1,277.7 tok/s` | `1,289.3 tok/s` | 3/3 exact |
| **B2** (`V4_REPACK=1`, `GR_Q8=10`, `Q8V=1`) | `28.679` | **`155.39 tok/s`** (`+11.0%` vs A0) | **`107.45 tok/s`** (`+6.0%` vs A0) | **`526.8 tok/s`** (`+7.1%` vs A0) | **`1,337.8 tok/s`** (`+4.5%` vs A0) | **`1,347.8 tok/s`** (`+4.0%` vs A0) | 3/3 exact |

Notes:
- All `250/250` `Q8_0` dense and HC projections (`1,423.8 MiB`) packed in-place (`+0.0 MiB` VRAM); `output.weight` (`Q6_K`) uses a `+397.9 MiB` shadow `v4` buffer (net VRAM delta vs A0: `+246 MB` because A0 allocated `+106.2 MiB` for `STRATA_Q8_PACKED=1`). All `10,240/10,240` experts remain 100% resident in VRAM and all `T=1..8` zero-doorbell HIP graphs capture with zero errors.
- Every prompt in this A/B had `cached_tokens: 0`, so effective prefill equals real prefill; warm multi-turn cache restoration was not re-measured in this pass.
- MoE experts (`10,240` experts) are not yet `v4`-repacked in this pass (planned for P0-4).
