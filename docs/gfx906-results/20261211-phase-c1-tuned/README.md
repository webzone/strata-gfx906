# 2026-12-11 — MI50 (`gfx906`) Phase C.1 Precision Tuning (`gfx906-kit v0.4.1`, Single-Launch Fused GDN, Isolated `QKVZ_MERGE`, Cached `v4` Readers & `<=109`-VGPR `v4_moe`)

Verified on T5810 (AMD Instinct MI50 32 GiB `gfx906:sramecc+:xnack-`, 60 CUs, Xeon E5-1650 v3 6C/12T, 107 GiB RAM, ROCm 7.10 `/opt/rocm-10.0/core-10.0`). All new switches default OFF.

## 1. Phase C.1 Changes & Register/Parity Audit

- **Layer 1 `gfx906-kit v0.4.1`** (`2af5211`, vendored 22 files verified by `tools/verify_gfx906_kit.py`):
  - Added L1/L2-cached `load_word_cached<W>` and `load_quad_cached` (`global_load_dword`/`dwordx4`, `GLC=0, SLC=0`) and switched `v4_rd32`/`v4_rd16`/`v4_rd8` to `load_word_cached`, eliminating 4–6.7× HBM2 cache-line waste when reading sibling words inside a 16 B lane quad.
  - Added `nontemporal_load_f32` (`core/mem_loads.h`) for read-only GDN verify state streaming.
  - Added `sb_dot_dispatch_indirect<TYPE, NT>` (`v4_mmvq.cuh`) so `v4_moe_gu_kernel` uses 128-bit `load_sb`/`load_quad` for all `NC=1..4` (not just `NC=1`), and tuned `Q4_K`/`IQ4_XS` unroll to `#pragma unroll 1` for zero VGPR spills.
  - T5810 MI50 `ctest`: **8/8 PASS** (`2.91 s`).
- **Layer 2 `strata-gfx906`:**
  - `i8_expert.cuh`: switched `i8_v4_ld32_span` to `load_word_cached<W>`.
  - `v4_moe_gfx906.cuh`: cached carry-word IQ loader (`25–26` loads vs `41` nontemporal loads per `IQ3_XXS` block), indirect `sb_dot_dispatch_indirect` for `NC=1..4`, parallel gate (`waves 0..1`) + up (`waves 2..3`) waves + parallel `SwiGLU+Q8_1` waves (`wave < NC`), and `__launch_bounds__(NW*64, 2)` targeting 2 waves/SIMD (`<=128` VGPRs) across all 39 down kernels.
  - `verify_kernels.cu`: fused single-launch `gdn_step_norm_gfx906_kernel<ALL_OUT, Q>` for verify/self-commit (eliminating the second `gdn_out_norm_kernel` launch and intermediate HBM `y` round-trip, streaming read-only verify state via `nontemporal_load_f32`, hoisting the initial `sk`/`sq` barrier, and using `gfx906::xor_f32` DPP reductions), while keeping single-launch 64-block `gdn_step_split_gfx906_kernel<false>` for state-only commit.
- **AMDGPU ELF Register & Spill Audit (`llvm-readelf --notes`, 201/201 kernels -> `0` VGPR spills, `0` B scratch):**
  - `v4_moe_gu_kernel`: **13/13** `0` spills, `0` kernels > 128 VGPR (`max_vgpr=124`; `IQ3_XXS=81`, `IQ4_XS=83`, `max_lds=14,336 B`).
  - `v4_moe_down_kernel`: **39/39** `0` spills, `0` kernels > 128 VGPR (**`max_vgpr=109`**, down from `134` -> 2× CU wave occupancy).
  - `i8b_kernel`: **25/25** `0` spills (`max_vgpr=192`).
  - `gdn_step_(norm|split)_gfx906_kernel`: **5/5** `0` spills (`gdn_step_norm` `86–106` VGPRs, `lds=6,160 B`).
  - `k_v4_mmvq*`: **119/119** `0` VGPR spills, `0` scratch (`max_vgpr=114`).
- **GPU & Static Parity (`HIP_VISIBLE_DEVICES=1`, ROCm 7.10):**
  - `v4_phase_c_parity`: **61/61 ALL PASS (`fails=0`)** — `Q4_K`/`Q5_K` MoE error dropped to `6.2e-8..6.4e-8`, 28/28 `i8_expert` bit-exact, 12/12 `v4_mmvq_pair` bit-exact, 6/6 GDN prefetch PASS (`y_max <= 1.13e-6`, `xq_byte_diffs=0`).
  - `v4_gfx906_parity`: **19/19 PASS**; `ctest -R isa_guard`: **1/1 PASS** (`2.44 s`).

## 2. 7-Arm Isolated Live HTTP A/B on GPU 1 (`http-bench-ab.json`)

Back-to-back on T5810 GPU 1 (`HIP_VISIBLE_DEVICES=1`, `taskset -c 3-5,9-11`, `:8082` auto-restored afterward, `:8081` untouched), running `Qwen4-35B-A3B-Abliterated-ShortThink-CodeAgent-GSQ-RCO-IQ3_XXS` (`--max-context 327680 --kv fp16 --prefill 16384 --no-prefill-borrow --expert-cache 10240 --ple-io ram`, shared `/dev/shm/qwen4-35b-a3b-ngram-bf16.gguf`, DFlash2 `spec=8` `conf=0.55`, `temperature: 0`, `reasoning_effort: "none"`). Every arm uses **100% identical prompt token counts** (`80`, `54`, `1,053`, `11,709`, `24,518`, `24,564` = `24,533` cached + `31` new) and passed **4/4 exact needle checks**.

| Arm | Env Overrides (on top of live base) | VRAM (MiB) | SPSC Decode (256t) | Prose Decode (256t) | 80t TTFT | Cold 1K Real (`1,053t, c=0`) | Cold 12K Real (`11,709t, c=0`) | Cold 24K Real (`24,518t, c=0`) | Warm 24K Real / Effective (decode) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A0_baseline`** | *(none; `GR=9`)* | `27,118.0` | `131.67` (`168/215`) | `103.14` (`124/167`) | `1,003.0 ms` | `497.31` | `1,270.76` | `1,282.15` | `188.79` / `149,598` (`147.82`) |
| `C1_base` | `V4=1, GR=10, Q8V=1, I8_IQ_DOWN=1` | `27,356.5` | `142.20` (`+8.0%`) | `112.23` (`+8.8%`) | `358.1 ms` | `1,137.03` | **`1,506.14`** (`+18.5%`) | **`1,482.06`** (`+15.6%`) | `217.70` / `172,500` (`172.41`) |
| `C1_qkvz` | `C1_base + QKVZ_MERGE=1` | `27,356.2` | `142.69` (`+8.4%`) | `112.98` (`+9.5%`) | **`333.9 ms`** | **`1,141.83`** | `1,505.28` | `1,481.92` | `218.31` / `172,986` (`172.86`) |
| `C1_gdn` | `C1_base + GDN_PREFETCH=1` | `27,358.3` | `142.16` (`+8.0%`) | `112.38` (`+9.0%`) | `335.4 ms` | `1,140.97` | `1,505.21` | `1,480.95` | `218.77` / `173,352` (`173.46`) |
| **`C1_qkvz_gdn`** | **`C1_base + QKVZ_MERGE=1 + GDN_PREFETCH=1`** | **`27,358.1`** | **`143.00` (`+8.6%`)** | **`112.88` (`+9.4%`)** | `336.5 ms` (`2.98×`) | `1,140.23` (`+129.3%`) | `1,504.78` (`+18.4%`) | `1,480.77` (`+15.5%`) | **`219.70` / `174,089` (`174.22`)** |
| `C2a_v4_moe_c1` | `V4=2, GR=10, Q8V=1, I8_IQ_DOWN=1` | `27,356.5` | `135.16` (`+2.6%`) | `112.06` (`+8.6%`) | `383.6 ms` | `1,042.16` | `1,468.54` (`+15.6%`) | `1,447.42` (`+12.9%`) | `209.04` / `165,637` (`164.74`) |
| `C2b_all_c1` | `C2a_v4_moe_c1 + QKVZ_MERGE=1 + GDN_PREFETCH=1` | `27,358.1` | `135.64` (`+3.0%`) | **`113.07` (`+9.6%`)** | `385.9 ms` | `1,034.69` | `1,471.83` (`+15.8%`) | `1,448.74` (`+13.0%`) | `210.17` / `166,536` (`165.84`) |

## 3. Key Phase C.1 Takeaways

1. **`C1_qkvz_gdn` is the new overall champion on `GSQ-RCO-IQ3_XXS`**, producing **bit-identical** outputs (`sha=2b28bc69eb09` SPSC, `dc7335da1cbf` prose, identical `165/223` and `125/168` draft acceptance) across all four `C1_*` arms:
   - `STRATA_QKVZ_MERGE_GFX906=1` added clean decode (`142.20 -> 142.69`, `112.23 -> 112.98`) and short-TTFT (`358.1 -> 333.9 ms`) wins at `-0.3 MiB` VRAM.
   - Single-launch fused `STRATA_GDN_PREFETCH_GFX906=1` eliminated the Phase C 2-launch penalty and pushed combined `C1_qkvz_gdn` to **`143.00 tok/s`** SPSC (`+8.6%`), **`112.88 tok/s`** prose (`+9.4%`), **`1,504.8 tok/s`** cold 12K real prefill (`+18.4%`), and **`174,089 tok/s` warm effective / `174.22 tok/s` warm decode** (`+17.9%` vs `A0`).
2. **Phase C.1 lifted `C2a`/`C2b` (`STRATA_V4_REPACK_GFX906=2`) substantially over Phase C:**
   - Prose decode jumped from `104.22` to **`113.07 tok/s` (`+8.5%`, highest prose decode of all 7 arms)**.
   - Cold 12K real prefill jumped from `1,441.5` to **`1,471.8 tok/s`** (within `2.2%` of `C1`), and warm 24K decode jumped from `151.39` to **`165.84 tok/s` (`+9.5%`)**.
   - On heavy bit-packed 2-byte-unaligned IQ experts (`GSQ-RCO-IQ3_XXS`), keeping `STRATA_V4_REPACK_GFX906=1` (`C1_qkvz_gdn`) remains faster on SPSC decode (`143.00` vs `135.64`) and 12K/24K prefill (`1,504.8` vs `1,471.8`), while `STRATA_V4_REPACK_GFX906=2` stays opt-in and ready for K-quant / `Q8_0` / `IQ4_XS` models (`UD-Q4_K_XL`).
