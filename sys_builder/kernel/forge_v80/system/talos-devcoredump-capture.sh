#!/usr/bin/env bash
# /usr/local/libexec/talos-devcoredump-capture.sh
set -euo pipefail
DEV="$1"
SRC="/sys/class/devcoredump/${DEV}"
OUT_DIR="/var/lib/talos/coredumps"
mkdir -p "$OUT_DIR"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
FAIL_DEV="$(basename "$(readlink -f "${SRC}/failing_device" 2>/dev/null || echo unknown)")"
OUT_FILE="${OUT_DIR}/devcd_${FAIL_DEV}_${TS}.bin"

if [[ -r "${SRC}/data" ]]; then
    cp "${SRC}/data" "$OUT_FILE"
    SHA="$(sha256sum "$OUT_FILE" | awk '{print $1}')"
    printf '{"ts":"%s","subsystem":"DEVCOREDUMP","device":"%s","path":"%s","sha256":"%s"}\n' \
        "$TS" "$FAIL_DEV" "$OUT_FILE" "$SHA" >> "${OUT_DIR}/coredumps.jsonl"
fi
echo 1 > "${SRC}/data" 2>/dev/null || true
