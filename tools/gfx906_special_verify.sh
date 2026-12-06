#!/usr/bin/env bash
# T5810 (AMD Instinct MI50, gfx906) build, static-guard, A/B parity, and microbenchmark harness
# for the opt-in MI50 special kernels in strata-gfx906.
#
# Rules enforced:
#   - Never sets HSA_OVERRIDE_GFX_VERSION.
#   - Never stops existing services, Docker containers, or GPU workloads.
#   - Requires >= 4 GiB free disk and >= 4096 MiB available RAM before building.
#   - Requires explicit --allow-gpu before executing any GPU parity or benchmark binary.
#   - Builds into an isolated directory (build-gfx906-special) so live binaries stay untouched.
#
# Usage:
#   tools/gfx906_special_verify.sh --build-only
#   tools/gfx906_special_verify.sh --verify --allow-gpu
#   tools/gfx906_special_verify.sh --verify --bench --allow-gpu
#   tools/gfx906_special_verify.sh --no-build --verify --allow-gpu
set -euo pipefail

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
ROC=${STRATA_ROCM_ROOT:-/opt/rocm-10.0/core-10.0}
BUILD_DIR=${STRATA_GFX906_BUILD_DIR:-$ROOT/build-gfx906-special}
JOBS=${STRATA_BUILD_JOBS:-4}
MIN_FREE_GIB=4
MIN_FREE_RAM_MIB=4096

DO_BUILD=1
DO_VERIFY=0
DO_BENCH=0
ALLOW_GPU=0

while [ $# -gt 0 ]; do
  case "$1" in
    --build-only) DO_BUILD=1; DO_VERIFY=0; DO_BENCH=0; shift ;;
    --no-build)   DO_BUILD=0; shift ;;
    --verify)     DO_VERIFY=1; shift ;;
    --bench)      DO_BENCH=1; shift ;;
    --allow-gpu)  ALLOW_GPU=1; shift ;;
    -h|--help)
      sed -n '2,18p' "$0"
      exit 0
      ;;
    *)
      printf 'Unknown argument: %s\n' "$1" >&2
      exit 2
      ;;
  esac
done

unset HSA_OVERRIDE_GFX_VERSION

TS=$(date -u +%Y%m%dT%H%M%SZ)
LOGD="$ROOT/logs/gfx906-special-$TS"
mkdir -p "$LOGD"

say()  { printf '%s\n' "$*" | tee -a "$LOGD/summary.log"; }
fail() { printf 'FAIL: %s\n' "$*" | tee -a "$LOGD/summary.log" >&2; exit 1; }

free_mib() { awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo; }
free_gib() { df -BG --output=avail "$ROOT" | tail -1 | tr -dc '0-9'; }

say "=== 1. Pre-flight machine inspection (read-only; stops nothing) ==="
say "Timestamp: $TS"
say "Repo:      $ROOT ($(git -C "$ROOT" rev-parse --short HEAD))"
say "ROCm root: $ROC"
say "Build dir: $BUILD_DIR"

[ -f /proc/meminfo ] || fail "Run this script on the Linux MI50 host (T5810), not macOS."
MEM_MIB=$(free_mib)
DISK_GIB=$(free_gib)
say "MemAvailable: ${MEM_MIB} MiB | Free disk: ${DISK_GIB} GiB"
[ "$DISK_GIB" -ge "$MIN_FREE_GIB" ] || fail "Free disk ${DISK_GIB} GiB < ${MIN_FREE_GIB} GiB floor."
[ "$MEM_MIB" -ge "$MIN_FREE_RAM_MIB" ] || fail "MemAvailable ${MEM_MIB} MiB < ${MIN_FREE_RAM_MIB} MiB floor."

ss -ltnp 2>/dev/null | grep ':8082' | tee "$LOGD/listeners.txt" || say "Port 8082: no listener"
docker ps --format '{{.Names}} {{.Status}}' 2>/dev/null | tee "$LOGD/docker.txt" || true
if command -v rocm-smi >/dev/null 2>&1; then
  rocm-smi --showuse --showmeminfo vram 2>/dev/null | tee "$LOGD/rocm-smi-before.txt" || true
fi

if [ "$DO_VERIFY" = 1 ] || [ "$DO_BENCH" = 1 ]; then
  [ "$ALLOW_GPU" = 1 ] || fail "GPU execution requested without --allow-gpu. Obtain owner approval and pass --allow-gpu."
  if command -v rocm-smi >/dev/null 2>&1; then
    VRAM_USED=$(rocm-smi --showmeminfo vram 2>/dev/null | awk '/VRAM Total Used Memory/ {print $NF}' | head -1 || echo 0)
    if [ -n "$VRAM_USED" ] && [ "$VRAM_USED" -gt 1073741824 ] 2>/dev/null; then
      fail "GPU VRAM usage is ${VRAM_USED} B (>1 GiB): another GPU workload is active. Stop nothing; aborting GPU tests."
    fi
  fi
fi

PY="$ROOT/terminal/.venv/bin/python"
[ -x "$PY" ] || PY="$ROOT/.venv/bin/python"
[ -x "$PY" ] || PY="$(command -v python3)"

if [ "$DO_BUILD" = 1 ]; then
  say "=== 2. Configure and build MI50 gfx906 compat lane + tests ==="
  [ -x "$ROC/lib/llvm/bin/clang++" ] || fail "Missing ROCm clang++ at $ROC/lib/llvm/bin/clang++"

  cmake -S "$ROOT/engine" -B "$BUILD_DIR" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_HIP_GFX906=ON \
    -DSTRATA_ENABLE_HIP=OFF \
    -DCMAKE_HIP_ARCHITECTURES=gfx906 \
    -DCMAKE_HIP_COMPILER="$ROC/lib/llvm/bin/clang++" \
    -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROC" \
    -DCMAKE_PREFIX_PATH="$ROC" \
    -DSTRATA_PORTABLE=ON \
    -DSTRATA_PREFILL_MMQ=OFF \
    -DSTRATA_BUILD_TESTS=ON \
    > "$LOGD/configure.log" 2>&1 || fail "CMake configure failed (see $LOGD/configure.log)"

  TARGETS=(
    strata
    quant_selftest
    dot_x4_test
    quant_parity
    qsa_pattn_parity
    qsa_select_long_parity
    qsa_scores_parity
    mmvq_multi_parity
    native_dense_parity
    native_dense_types_parity
    native_grouped_parity
    iq_multi_parity
    native_expert_parity
    gr_multi_parity
    fused_gr_bench
    gemm_dequant_side_parity
    dflash2_q4_parity
    dflash2_gemm_bench
    q8_gemv_bench
  )
  cmake --build "$BUILD_DIR" -j "$JOBS" --target "${TARGETS[@]}" \
    > "$LOGD/build.log" 2>&1 || fail "Build failed (see $LOGD/build.log)"
  say "Build succeeded (warnings: $(grep -c 'warning:' "$LOGD/build.log" || true))."
fi

say "=== 3. Static binary and repository guards ==="
"$PY" "$ROOT/tools/check_vendored.py" > "$LOGD/check_vendored.log" 2>&1 \
  || fail "check_vendored.py failed (see $LOGD/check_vendored.log)"
if [ -f "$ROOT/tools/verify_gfx906_kit.py" ]; then
  "$PY" "$ROOT/tools/verify_gfx906_kit.py" --dir "$ROOT/engine/include/gfx906_kit" \
    > "$LOGD/verify_gfx906_kit.log" 2>&1 \
    || fail "verify_gfx906_kit.py failed (see $LOGD/verify_gfx906_kit.log)"
  say "Vendored gfx906-kit guard: PASS"
fi
if [ -f "$BUILD_DIR/libstrata_kernels_cpu.a" ]; then
  "$PY" "$ROOT/tools/check_isa_guard.py" "$BUILD_DIR/libstrata_kernels_cpu.a" \
    > "$LOGD/check_isa_guard.log" 2>&1 \
    || fail "check_isa_guard.py failed (see $LOGD/check_isa_guard.log)"
  say "ISA guard (libstrata_kernels_cpu.a): PASS"
fi
if [ -f "$ROOT/tools/check_no_mmq.py" ] && [ -x "$BUILD_DIR/strata" ]; then
  "$PY" "$ROOT/tools/check_no_mmq.py" "$BUILD_DIR/strata" > "$LOGD/check_no_mmq.log" 2>&1 \
    || say "Note: check_no_mmq.py exited non-zero (see $LOGD/check_no_mmq.log)"
fi

if [ "$DO_VERIFY" = 0 ] && [ "$DO_BENCH" = 0 ]; then
  say "Build-only run complete. Logs: $LOGD"
  exit 0
fi

run_case() {
  local name=$1; shift
  local out="$LOGD/${name}.log"
  say "--- RUN: $name"
  if "$@" > "$out" 2>&1; then
    say "    PASS: $name"
  else
    local rc=$?
    if [ "$rc" -eq 77 ]; then
      say "    SKIP(77): $name (see $out)"
    else
      fail "$name exited $rc (see $out)"
    fi
  fi
}

if [ "$DO_VERIFY" = 1 ]; then
  say "=== 4. CPU AVX2 Q6_K and quant parity ==="
  run_case cpu_quant_selftest      "$BUILD_DIR/quant_selftest"
  run_case cpu_dot_x4_test         "$BUILD_DIR/dot_x4_test"
  run_case cpu_quant_parity        "$BUILD_DIR/quant_parity"
  run_case cpu_kq256_q6k_baseline  env STRATA_KQ256=0 "$BUILD_DIR/native_expert_parity" --synthetic q6_K/q8_0
  run_case cpu_kq256_q6k_enabled   env STRATA_KQ256=1 "$BUILD_DIR/native_expert_parity" --synthetic q6_K/q8_0

  say "=== 5. QSA PAttn, Select SIMT3 (v_dot2_f32_f16), Select Long ==="
  run_case qsa_pattn_gfx906        env STRATA_PATTN_GFX906=1 "$BUILD_DIR/qsa_pattn_parity"
  run_case qsa_select_long_fp32    env STRATA_SCORES_DX=1 STRATA_TOPK_MULTI=1 "$BUILD_DIR/qsa_select_long_parity"
  run_case qsa_select_long_n3      env STRATA_SCORES_DX=1 STRATA_TOPK_MULTI=1 STRATA_TOPK_MULTI_N=3 "$BUILD_DIR/qsa_select_long_parity"
  run_case qsa_scores_thread       env STRATA_SCORES_THREAD=1 "$BUILD_DIR/qsa_scores_parity"
  # Tolerance check for FP16->FP32 v_dot2_f32_f16 scorer (non-bitwise; inspect log if diffs exceed FP16 rounding):
  say "--- RUN: qsa_select_long_fdot2 (FP16-input tolerance diagnostic)"
  env STRATA_SCORES_DX=1 STRATA_TOPK_MULTI=1 STRATA_SCORES_DX_FDOT2=1 "$BUILD_DIR/qsa_select_long_parity" \
    > "$LOGD/qsa_select_long_fdot2.log" 2>&1 || say "    INFO: fdot2 scorer differs from FP32 bits as expected (inspect $LOGD/qsa_select_long_fdot2.log)"

  say "=== 6. Dense MMVQ (Q8_0, Q4_0, IQ4_NL, Q4_K, Q5_K, Q6_K, IQ4_XS) ==="
  run_case mmvq_baseline           "$BUILD_DIR/mmvq_multi_parity"
  run_case mmvq_q8_gfx906          env STRATA_Q8_GFX906=1 "$BUILD_DIR/mmvq_multi_parity"
  run_case mmvq_q8_inplace         env STRATA_Q8_GFX906=1 STRATA_Q8_INPLACE=1 "$BUILD_DIR/mmvq_multi_parity"
  run_case mmvq_kq_dense_tuned     env STRATA_KQ_DENSE_GFX906=1 "$BUILD_DIR/mmvq_multi_parity"
  run_case mmvq_kq_dense_all       env STRATA_KQ_DENSE_GFX906=2 "$BUILD_DIR/mmvq_multi_parity"
  run_case dense_parity_kq_gfx906  env STRATA_KQ_DENSE_GFX906=2 "$BUILD_DIR/native_dense_parity"
  run_case dense_types_kq_gfx906   env STRATA_KQ_DENSE_GFX906=2 "$BUILD_DIR/native_dense_types_parity"

  say "=== 7. Grouped MoE Experts (kq_expert_gfx906 + i8_expert perm) ==="
  run_case expert_grouped_base     "$BUILD_DIR/native_grouped_parity"
  run_case expert_grouped_kq906    env STRATA_KQ_EXPERT_GFX906=1 "$BUILD_DIR/native_grouped_parity"
  run_case expert_grouped_exp8     env STRATA_EXP_MODE=8 "$BUILD_DIR/native_grouped_parity"
  run_case expert_iq_multi_kq906   env STRATA_KQ_EXPERT_GFX906=1 "$BUILD_DIR/iq_multi_parity"
  for pair in q4_K/q8_0 q5_K/q8_0 q8_0/q8_0 iq4_xs/iq4_nl; do
    tag=${pair//\//_}
    run_case "expert_synth_${tag}_kq906" env STRATA_KQ_EXPERT_GFX906=1 "$BUILD_DIR/native_expert_parity" --synthetic "$pair"
  done

  say "=== 8. Hyper-Connection Q8 (fused_gr) ==="
  run_case gr_multi_baseline       "$BUILD_DIR/gr_multi_parity"
  for mode in 1 5 9; do
    run_case "gr_multi_q8_gfx906_m${mode}" env STRATA_GR_Q8_GFX906="$mode" "$BUILD_DIR/gr_multi_parity"
  done

  say "=== 9. DFlash2 Drafter GEMM (sdot4 smem + v_dot2_f32_f16) ==="
  run_case dflash2_q4_baseline     "$BUILD_DIR/dflash2_q4_parity"
  run_case dflash2_q4_gfx906_smem  env STRATA_DF2_GFX906=1 "$BUILD_DIR/dflash2_q4_parity"
  run_case dflash2_q4_gfx906_fdot2 env STRATA_DF2_FDOT2=1 "$BUILD_DIR/dflash2_q4_parity"

  say "=== 10. Prefill GEMM (STRATA_DEQUANT_SIDE + STRATA_HGEMM_GFX906=1|2|3) ==="
  run_case gemm_side_baseline      "$BUILD_DIR/gemm_dequant_side_parity"
  run_case gemm_side_hgemm1        env STRATA_DEQUANT_SIDE=1 STRATA_HGEMM_GFX906=1 STRATA_HGEMM_CHECK=1 "$BUILD_DIR/gemm_dequant_side_parity"
  run_case gemm_side_hgemm2        env STRATA_DEQUANT_SIDE=1 STRATA_HGEMM_GFX906=2 STRATA_HGEMM_CHECK=1 "$BUILD_DIR/gemm_dequant_side_parity"
  run_case gemm_side_hgemm3        env STRATA_DEQUANT_SIDE=1 STRATA_HGEMM_GFX906=3 STRATA_HGEMM_CHECK=1 "$BUILD_DIR/gemm_dequant_side_parity"
fi

if [ "$DO_BENCH" = 1 ]; then
  say "=== 11. Synthetic kernel microbenchmarks (NOT end-to-end tok/s; report separately) ==="
  run_case bench_q8_gemv_base      "$BUILD_DIR/q8_gemv_bench"
  run_case bench_q8_gemv_q8_906    env STRATA_Q8_GFX906=1 "$BUILD_DIR/q8_gemv_bench"
  run_case bench_q8_gemv_kq_906    env STRATA_KQ_DENSE_GFX906=1 "$BUILD_DIR/q8_gemv_bench"
  run_case bench_grouped_base      "$BUILD_DIR/native_grouped_parity" --bench
  run_case bench_grouped_kq906     env STRATA_KQ_EXPERT_GFX906=1 "$BUILD_DIR/native_grouped_parity" --bench
  run_case bench_gr_q8_base        "$BUILD_DIR/fused_gr_bench" 1 1 8
  run_case bench_gr_q8_gfx906_m9   env STRATA_GR_Q8_GFX906=9 "$BUILD_DIR/fused_gr_bench" 1 1 8
  run_case bench_dflash2_base      "$BUILD_DIR/dflash2_gemm_bench"
  run_case bench_dflash2_smem      env STRATA_DF2_GFX906=1 "$BUILD_DIR/dflash2_gemm_bench"
  run_case bench_dflash2_fdot2     env STRATA_DF2_FDOT2=1 "$BUILD_DIR/dflash2_gemm_bench"

  say ""
  say "For real end-to-end tok/s and separated real (cached_tokens: 0) vs effective prefill rates,"
  say "run paired baseline vs opt-in arms against a real model with tools/gfx906_smoke.py and"
  say "archive raw JSON payloads under docs/gfx906-results/."
fi

say "=== Done. Full logs in $LOGD ==="
