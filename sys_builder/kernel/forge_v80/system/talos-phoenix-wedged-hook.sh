#!/usr/bin/env bash
# /usr/local/libexec/talos-phoenix-wedged-hook.sh
# Talos-O Wave 20A-2: Non-destructive Phoenix v2 P3 drm_dev_wedged_event supervisor hook.
# Triggered by udev on ACTION=="change", SUBSYSTEM=="drm", ENV{WEDGED}=="*".
# Archives the WEDGED reason, flushes a bounded .A/.B checkpoint, and runs a read-only
# KFD canary probe. NEVER auto-triggers live Tier 3 MODE2 resets or Tier 4 kexec.
set -euo pipefail

DEV_NAME="${1:-unknown}"
WEDGED_REASON="${2:-unknown}"
PHOENIX_BIN="${TALOS_PHOENIX_BIN:-/usr/local/libexec/talos-phoenix-v2.py}"
LOG_DIR="${TALOS_WEDGED_LOG_DIR:-/var/lib/talos/coredumps}"
STATE_DIR="${TALOS_PHOENIX_STATE_DIR:-}"
TS="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/phoenix_wedged.jsonl"

CKPT_RC=1
STATUS_RC=1
STATUS_DECISION="UNAVAILABLE"

if [[ -x "${PHOENIX_BIN}" || -r "${PHOENIX_BIN}" ]]; then
    STATE_ARGS=()
    [[ -n "${STATE_DIR}" ]] && STATE_ARGS=(--state-dir "${STATE_DIR}")

    if timeout 3s python3 "${PHOENIX_BIN}" --checkpoint "drm_wedged:${DEV_NAME}:${WEDGED_REASON}" "${STATE_ARGS[@]}" >/dev/null 2>&1; then
        CKPT_RC=0
    fi

    STATUS_JSON="$(timeout 3s python3 "${PHOENIX_BIN}" --status "${STATE_ARGS[@]}" 2>/dev/null || true)"
    if [[ -n "${STATUS_JSON}" ]]; then
        STATUS_RC=0
        STATUS_DECISION="$(python3 -c 'import json,sys; d=json.loads(sys.stdin.read()); print(d.get("tier3_kfd_canary",{}).get("decision","UNKNOWN"))' <<< "${STATUS_JSON}" 2>/dev/null || echo "PARSE_ERR")"
    fi
fi

printf '{"ts_utc":"%s","subsystem":"PHOENIX_WEDGED_HOOK","device":"%s","wedged_reason":"%s","checkpoint_ok":%s,"canary_ok":%s,"canary_decision":"%s","auto_reset":false}\n' \
    "${TS}" "${DEV_NAME}" "${WEDGED_REASON}" \
    "$([[ "${CKPT_RC}" -eq 0 ]] && echo true || echo false)" \
    "$([[ "${STATUS_RC}" -eq 0 ]] && echo true || echo false)" \
    "${STATUS_DECISION}" >> "${LOG_FILE}"

logger -t talos-phoenix-wedged "DRM WEDGED event dev=${DEV_NAME} reason=${WEDGED_REASON} ckpt_rc=${CKPT_RC} canary=${STATUS_DECISION} (no auto-reset)" 2>/dev/null || true
