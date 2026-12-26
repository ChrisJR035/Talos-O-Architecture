#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HIPCC_BIN="${HIPCC_BIN:-}"
if [[ -z "$HIPCC_BIN" ]]; then
    if [[ -n "${ROCM_PATH:-}" && -x "$ROCM_PATH/bin/hipcc" ]]; then
        HIPCC_BIN="$ROCM_PATH/bin/hipcc"
    elif command -v hipcc >/dev/null 2>&1; then
        HIPCC_BIN="$(command -v hipcc)"
    else
        HIPCC_BIN="/usr/sbin/hipcc"
    fi
fi
exec "$HIPCC_BIN" -include "$SCRIPT_DIR/talos_polyfill.h" "$@"
