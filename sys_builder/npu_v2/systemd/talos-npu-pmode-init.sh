#!/usr/bin/env bash
set -euo pipefail
MODE="${1:-powersaver}"
AUTOSUSPEND_MS="${2:-15000}"
XRT_LOCAL="${XILINX_XRT:-/opt/talos/xrt_local}"

for d in /sys/class/accel/accel*/device; do
    [[ -d "$d" ]] || continue
    [[ "$(cat "$d/vendor" 2>/dev/null)" == "0x1022" ]] || continue
    if [[ -w "$d/power/autosuspend_delay_ms" ]]; then
        echo "$AUTOSUSPEND_MS" > "$d/power/autosuspend_delay_ms" 2>/dev/null || true
    fi
    BDF="$(basename "$(readlink -f "$d")")"
    if [[ -x "$XRT_LOCAL/bin/xrt-smi" ]]; then
        XILINX_XRT="$XRT_LOCAL" LD_LIBRARY_PATH="$XRT_LOCAL/lib64:$XRT_LOCAL/lib" \
            "$XRT_LOCAL/bin/xrt-smi" configure --device "$BDF" --pmode "$MODE" >/dev/null 2>&1 || \
        XILINX_XRT="$XRT_LOCAL" LD_LIBRARY_PATH="$XRT_LOCAL/lib64:$XRT_LOCAL/lib" \
            "$XRT_LOCAL/bin/xrt-smi" configure --device "$BDF" --pmode low >/dev/null 2>&1 || \
            echo "[WARN] xrt-smi --pmode $MODE skipped on $BDF (non-fatal)" >&2
    fi
done
