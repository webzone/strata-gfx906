# `gfx906-kit` — Portable AMD Instinct MI50 / MI60 (`gfx906`) Hardware Optimization Kit

Standalone, header-only Layer-1 toolkit targeting real GCN5 (`gfx906` / Vega 20) silicon.
Depends only on C++20 and ROCm HIP (`<hip/hip_runtime.h>`, `<hip/hip_fp16.h>`).
Carries zero AI-engine dependencies and distributes cleanly into `strata-gfx906`, `llama-gfx906`, `vllm-gfx906`, `maya-gfx906`, or custom PyTorch/HIP extensions.

## Architecture: Hub-and-Spoke

- **Hub (`gfx906-kit`, Layer 1):** Single source of truth for MI50 hardware primitives, GEMM epilogues, quantized dot kernels, and standalone GPU verification tests.
- **Spokes (`*-gfx906`, Layer 2):** Each AI engine fork vendors a tagged `gfx906-kit` release via `tools/sync_to_spoke.py` and enforces zero local drift with `tools/verify_vendored_kit.py`.

## Modules

| Header | Contents | MI50 (`gfx906`) Hardware Mechanism |
|---|---|---|
| `gfx906_kit/core/arch.h` | `is_gfx906_arch`, wave64 constants, `align_wave64_threads` | Pure host+device runtime `gfx906` matching (never use `HSA_OVERRIDE_GFX_VERSION`) |
| `gfx906_kit/core/math_intrinsics.h` | `sdot4`, `sdot4_zero`, `fdot2`, `fdot2_h2`, `alignbyte`, `byte_perm`, `table16_perm*`, `iq4nl_lut4`, `u4_pair_to_h2u`, `s8_pair_to_h2u_div128` | `v_dot4_i32_i8` (53.6 TOPS, 3-op zero-init dot), `v_dot2_f32_f16` (26.8 TFLOPS FP16→FP32), 1-op `v_perm_b32` (avoids HIP `__byte_perm` spills), `v_alignbyte_b32` |
| `gfx906_kit/core/wave32_on_64.h` | `ballot32`, `xor_i32<O>`, `xor_f32<O>`, `subwarp_sum<W>`, `wave32_max` | DPP `quad_perm` (`0xB1`/`0x4E`) + `ds_swizzle_b32` BitMode (`(O<<10)\|0x1F`) strictly within 32-lane halves (`GFX906_KIT_NO_DPP` opt-out) |
| `gfx906_kit/core/mem_loads.h` | `GlobalPtr`, `ConstScalarPtr`, `nontemporal_load_u32x4`, `uniform_ptr`, `buffer_wbinvl1`, `ld32_a2`, `q8_warp_load4`, `q8_hw_load2` | Explicit global/scalar address spaces (`vmcnt`/`lgkmcnt` separation, `SMEM`->SGPR broadcast), nontemporal 128-bit loads, GCN5 2-byte-aligned loads |
| `gfx906_kit/gemm/bf16_compat.cuh` | `bf16_to_f16_sat_kernel`, `widen_rows_f16_inplace_kernel`, `widen_rows_f16_generic_kernel` + unified wave64 launcher | Avoids slow software BF16 GEMM fallback; pairs with FP16-out rocBLAS/hipBLAS GEMM for both aligned (`uint4`→`float4`) and arbitrary narrow (`N >= 1`) shapes |
| `gfx906_kit/gemm/splitk_reduce.cuh` | `reduce_widen_f16_kernel<S>` + `launch_reduce_widen_f16<S>` | Vectorized Split-K FP16 partial reduction to FP32 |
| `gfx906_kit/gemm/rocblas_solution_table.hpp` | `SolutionTable` (`f16c` / `f16o`), optional `F16OutDispatcher`, offline `tools/rocblas_f16c_tuner.cpp` | Bypasses suboptimal MI50 rocBLAS Tensile defaults (up to 2.7x faster on narrow shapes, 23.0 TFLOPS / 86% peak FP16) with canary + numerical + odd-`T` checks |
| `gfx906_kit/quant/gguf_blocks.h` | `Q81Block`..`IQ4XSBlock`, `block_elems`, `block_bytes`, `row_bytes` | Exact ggml/GGUF binary layouts with compile-time size assertions |
| `gfx906_kit/quant/gguf_dot.cuh` | Compact LDS stager (`sx`+`sd`+`ss16`), unified `row_dot<TYPE, NCOLS, TPR>`, persistent `mmvq_kernel`, `launch_mmvq` | Native `sdot4` + 3-op `v_perm_b32` LUT + precomputed `int16` 16-element sums |
| `gfx906_kit/quant/v4_layout.h` & `v4_repack.cuh` | `V4Layout`, `pack_host`, `unpack_host`, `launch_pack_gpu`, `launch_unpack_gpu`, `launch_dequant_q8_0_to_{f16,bf16}` | Lossless 64-row wave64 `v4` layout (`+0 B` VRAM when `N%64==0 && rem==0`) with GPU HBM2 repack and FP16/BF16 fallback bridges |
| `gfx906_kit/quant/gguf_q8_fast.cuh` & `v4_mmvq.cuh` | `q8_1_store8`, `q8_1_store_dpp`, `q8v4_load`/`dot`, `launch_mmvq`, `launch_mmvq_ids` | 1 KiB wave64 nontemporal `dwordx4` weight reads + `SMEM` scalar activations + sub-block quad streaming (`0` VGPR spills) + `hipFuncGetAttributes` spill guard |
| `gfx906_kit/quant/gguf_gemm_q8v.cuh` | `quantize_{f16,f32}_to_q8_split`, `k_gemm_q8v`, `launch_gemm_q8v` | Direct-from-`v4`-`Q8_0` `128x64x128` `sdot4` prefill GEMM (30.7 KiB LDS, 2 CTAs/CU, 1D swizzle, auto Split-K, zero temp dequant buffer) |

Umbrella headers (`gfx906_primitives.h`, `gfx906_gemm_epilogue.cuh`, `gfx906_rocblas.hpp`, `gfx906_gguf_dot.cuh`, `gfx906_v4.cuh`) remain available for single-include callers. See [docs/SPEC_V0.3.0_RUBY_ABSORPTION.md](docs/SPEC_V0.3.0_RUBY_ABSORPTION.md) and [docs/ROADMAP_V0.3.0.md](docs/ROADMAP_V0.3.0.md).

## Build and Test on MI50 (`gfx906`)

```bash
ROC=/opt/rocm
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_ARCHITECTURES=gfx906 \
  -DCMAKE_HIP_COMPILER="$ROC/lib/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROC" \
  -DCMAKE_PREFIX_PATH="$ROC" \
  -DGFX906_KIT_BUILD_TESTS=ON \
  -DGFX906_KIT_BUILD_BENCH=ON \
  -DGFX906_KIT_BUILD_TOOLS=ON
cmake --build build -j
HIP_VISIBLE_DEVICES=0 ctest --test-dir build --output-on-failure
HIP_VISIBLE_DEVICES=0 ./build/gfx906_bench_gguf_mmvq
HIP_VISIBLE_DEVICES=0 ./build/gfx906_rocblas_tuner --compute f16 --preset qwen4 --tuning-out gfx906-f16c.txt
```

## Sync Into Any Spoke Repository

```bash
# Sync pinned kit into a spoke repo and generate GFX906_KIT_MANIFEST.json:
python3 tools/sync_to_spoke.py \
  --spoke /path/to/strata-gfx906 \
  --dest engine/include/gfx906_kit \
  --verifier tools/verify_gfx906_kit.py

# Verify zero local drift inside the spoke:
python3 /path/to/strata-gfx906/tools/verify_gfx906_kit.py \
  --dir /path/to/strata-gfx906/engine/include/gfx906_kit

# Fan out across all registered spokes:
./tools/fanout_sync.sh spokes.local.json --dry-run
```

## Portability Rules

1. Compile for real `gfx906` (`--offload-arch=gfx906`). Never set `HSA_OVERRIDE_GFX_VERSION`.
2. Include `*.cuh` kernel headers at file scope, never inside an anonymous namespace.
3. Keep launch block sizes exact multiples of 64 (physical wave64).
4. Never edit vendored files inside a spoke repo; commit fixes in `gfx906-kit`, validate on MI50, tag, and sync.
5. For multi-MI50 single-host deployments (e.g., two independent inference servers on one CPU socket), pin each GPU service to disjoint physical cores + HT siblings (`taskset -c`) so host launch threads and CPU worker pools never collide on Core 0.
