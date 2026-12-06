#!/usr/bin/env bash
# T5810 dual-MI50 Qwen4-35B-A3B launcher with one shared RAM n-gram (PLE) table.
# Starts a single per-GPU server on the configured port (8081 for GPU 0, 8082 for GPU 1)
# without disturbing other running services or ports.
#
# Usage:
#   tools/qwen4_dual_mi50_launch.sh CONFIG PORT
set -euo pipefail

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
CONFIG=${1:?usage: qwen4_dual_mi50_launch.sh CONFIG PORT}
PORT=${2:?usage: qwen4_dual_mi50_launch.sh CONFIG PORT}
shift 2

case "$CONFIG" in
    /*) ;;
    *) CONFIG="$ROOT/$CONFIG" ;;
esac

cd "$ROOT"
if [ ! -f "$CONFIG" ]; then
    printf 'Config not found: %s\n' "$CONFIG" >&2
    exit 1
fi
command -v flock >/dev/null 2>&1 || { echo 'flock is required; no server started.' >&2; exit 1; }
command -v ss >/dev/null 2>&1 || { echo 'ss is required; no server started.' >&2; exit 1; }

mkdir -p "$ROOT/logs"

# Stage the shared Qwen4 PLE/n-gram table once into /dev/shm under an exclusive staging lock
# so both :8081 and :8082 mmap the exact same physical tmpfs RAM pages (single 11.52 GB copy).
PLE_SHM="${STRATA_QWEN4_PLE_SHM:-/dev/shm/qwen4-35b-a3b-ple-iq4_nl.gguf}"
PLE_SRC="${STRATA_QWEN4_PLE_SRC:-/mnt/dev/models/qwen4-35b-a3b-ud-q4_k_xl-src/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf}"
PLE_BYTES=11520258240

(
    exec 8>"$ROOT/logs/qwen4-ple-stage.lock"
    flock 8
    need_stage=1
    if [ -f "$PLE_SHM" ]; then
        have_bytes=$(stat -c %s "$PLE_SHM" 2>/dev/null || echo 0)
        if [ "$have_bytes" = "$PLE_BYTES" ]; then
            need_stage=0
        else
            printf 'ERROR: %s size %s != expected %s; refusing to overwrite\n' "$PLE_SHM" "$have_bytes" "$PLE_BYTES" >&2
            exit 1
        fi
    fi
    if [ "$need_stage" = 1 ]; then
        if [ ! -f "$PLE_SRC" ]; then
            printf 'ERROR: PLE source missing: %s\n' "$PLE_SRC" >&2
            exit 1
        fi
        src_bytes=$(stat -c %s "$PLE_SRC")
        if [ "$src_bytes" != "$PLE_BYTES" ]; then
            printf 'ERROR: PLE source %s size %s != expected %s\n' "$PLE_SRC" "$src_bytes" "$PLE_BYTES" >&2
            exit 1
        fi
        printf 'Staging shared Qwen4 PLE n-gram table into %s ...\n' "$PLE_SHM" >&2
        cp "$PLE_SRC" "$PLE_SHM.tmp"
        chmod 444 "$PLE_SHM.tmp"
        mv "$PLE_SHM.tmp" "$PLE_SHM"
    fi
)

# Per-port lock and listener check so 8081 and 8082 run concurrently without touching each other.
exec 9>"$ROOT/logs/qwen4-${PORT}.lock"
if ! flock -n 9; then
    printf 'Qwen4 server on port %s is already running (lock held); nothing stopped or started.\n' "$PORT" >&2
    exit 1
fi
if [ -n "$(ss -H -lnt "sport = :${PORT}")" ]; then
    printf 'Port %s is already occupied; stop the existing service manually first.\n' "$PORT" >&2
    exit 1
fi

# Private-LAN deployment intentionally has no API key. Never set HSA_OVERRIDE_GFX_VERSION.
unset HSA_OVERRIDE_GFX_VERSION STRATA_API_KEY
exec "$ROOT/terminal/.venv/bin/python" "$ROOT/terminal/serve/server.py" \
    --engine strata \
    --config "$CONFIG" \
    --host 0.0.0.0 \
    --port "$PORT" \
    "$@"
