# `gfx906_kit` — Portable AMD Instinct MI50 / MI60 (`gfx906`) Hardware Optimization Kit

Standalone, header-only Layer-1 toolkit targeting real GCN5 (`gfx906` / Vega 20) silicon.
Depends only on standard C++ and ROCm HIP (`<hip/hip_runtime.h>`, `<hip/hip_fp16.h>`).
Carries zero Strata engine dependencies. Copy this directory into any HIP/ROCm project
(`llama.cpp`, `vLLM`, `SGLang`, `strata-inkling`, PyTorch HIP extensions, or standalone kernels).

## Two-Layer Separation

- **Layer 1 (`engine/include/gfx906_kit/`)**: Engine-agnostic mitigations for MI50 hardware and ROCm
  gaps (missing BF16 ALUs, missing MFMA/WMMA, HIP `__byte_perm` scratch spills, wave64 vs logical
  wave32 shuffles, 2-byte-aligned quantized block reads, compact LDS staging).
- **Layer 2 (Strata `engine/src/...`)**: Strata-specific subsystems (QSA sparse attention/indexer,
  Hyper-Connection `HC=4` residual fusion, DFlash2 drafter, grouped MoE dispatch, prefill `Gemm`
  orchestration) that consume Layer 1 headers.

## Headers

| Header | Contents | MI50 (`gfx906`) Hardware Mechanism |
|---|---|---|
| `gfx906_primitives.h` | `is_gfx906_arch`, `sdot4`, `fdot2`, `fdot2_h2`, `alignbyte`, `byte_perm`, `table16_perm`, `table16_perm_pair`, `iq4nl_lut4`, `ld32_a2`, `ballot32`, `xor_i32/f32`, `subwarp_sum`, `wave32_max`, `u4_pair_to_h2u`, `s8_pair_to_h2u_div128`, `q8_warp_load4`, `q8_hw_load2` | `v_dot4_i32_i8` (53.6 TOPS), `v_dot2_f32_f16` (26.8 TFLOPS FP16→FP32), `v_perm_b32`, `v_alignbyte_b32`, DPP `quad_perm` (`0xB1`/`0x4E`) + `ds_swizzle_b32` BitMode (`(O<<10)\|0x1F`) strictly within 32-lane halves |
| `gfx906_gemm_epilogue.cuh` | `bf16_to_f16_sat_kernel`, `widen_rows_f16_inplace_kernel`, `reduce_widen_f16_kernel<S>`, plus wave64-aligned launch wrappers | Avoids software BF16 GEMM fallback; pairs with FP16-out rocBLAS/hipBLAS GEMM (`uint4`→`float4` single-sync widen, Split-K FP16 reduction) |
| `gfx906_gguf_dot.cuh` | Standard GGUF block structs (`Q8_1`, `Q8_0`, `Q4_0`, `IQ4_NL`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`), compact `int8`+`sd`+`ss16` LDS stager (`<= 48 KiB`), unified `row_dot<TYPE, NCOLS, TPR>`, persistent `mmvq_kernel` + `launch_mmvq` | Native `sdot4` + 3-op `v_perm_b32` LUT + precomputed `int16` activation sums (`ss16`) + 2-byte-aligned 32-bit loads |

## Reuse Checklist for Other Projects

1. Compile for real `gfx906` (`--offload-arch=gfx906` / `-DCMAKE_HIP_ARCHITECTURES=gfx906`). Never set `HSA_OVERRIDE_GFX_VERSION`.
2. Keep launch block sizes exact multiples of 64 (physical wave64).
3. Define `GFX906_KIT_NO_DPP` to disable DPP/`ds_swizzle` and fall back to `__shfl_xor(..., 32)` for A/B verification.
4. Validate numerical parity and clock calibration on real MI50/MI60 hardware before promoting any kernel.
