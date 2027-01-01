#!/usr/bin/env bash
# /usr/local/libexec/talos-phoenix-wedged-hook.sh
# Talos-O Wave 20C-1c: Hardened, non-destructive Phoenix v2 P3 drm_dev_wedged_event supervisor.
# Invoked via talos-phoenix-wedged@%k.service (SYSTEMD_WANTS, StartLimitBurst=3/60s, TimeoutStartSec=3s).
# Enforces non-blocking flock coalescing, O_NOFOLLOW JSONL append via Python json.dumps(),
# and strict JSON schema allowlist validation. NEVER auto-triggers Tier 3 MODE2 or Tier 4 kexec.
set -euo pipefail

START_NS="$(date +%s%N)"
DEV_NAME="${1:-unknown}"
WEDGED_REASON="${2:-${TALOS_WEDGED_REASON:-}}"
if [[ -z "${WEDGED_REASON}" ]]; then
    if command -v udevadm >/dev/null 2>&1 && [[ -e "/dev/dri/${DEV_NAME}" ]]; then
        WEDGED_REASON="$(udevadm info --query=property --name="/dev/dri/${DEV_NAME}" 2>/dev/null | awk -F= '$1=="WEDGED"{print $2; exit}' || true)"
    fi
    WEDGED_REASON="${WEDGED_REASON:-unknown}"
fi

PHOENIX_BIN="${TALOS_PHOENIX_BIN:-/usr/local/libexec/talos-phoenix-v2.py}"
LOG_DIR="${TALOS_WEDGED_LOG_DIR:-/var/log/talos-phoenix}"
LOCK_FILE="${TALOS_WEDGED_LOCK_FILE:-/run/talos-phoenix/wedged.lock}"
STATE_DIR="${TALOS_PHOENIX_STATE_DIR:-}"
TS="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

mkdir -p -m 0750 "${LOG_DIR}"
mkdir -p -m 0750 "$(dirname "${LOCK_FILE}")"
LOG_FILE="${LOG_DIR}/phoenix_wedged.jsonl"

# Non-blocking mutual exclusion: coalesce overlapping GPU wedged-event storms without interleaving writes.
exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
    logger -t talos-phoenix-wedged "Coalesced overlapping DRM WEDGED event (lock busy)" 2>/dev/null || true
    exit 0
fi

CKPT_RC=1
CKPT_JSON=""
STATUS_RC=1
STATUS_JSON=""

if [[ -x "${PHOENIX_BIN}" || -r "${PHOENIX_BIN}" ]]; then
    STATE_ARGS=()
    [[ -n "${STATE_DIR}" ]] && STATE_ARGS=(--state-dir "${STATE_DIR}")

    if CKPT_JSON="$(timeout 2s python3 "${PHOENIX_BIN}" --checkpoint "drm_wedged:${DEV_NAME}:${WEDGED_REASON}" "${STATE_ARGS[@]}" 2>/dev/null)"; then
        CKPT_RC=0
    else
        CKPT_RC=$?
    fi

    if STATUS_JSON="$(timeout 2s python3 "${PHOENIX_BIN}" --status "${STATE_ARGS[@]}" 2>/dev/null)"; then
        STATUS_RC=0
    else
        STATUS_RC=$?
    fi
fi

END_NS="$(date +%s%N)"
WCET_MS="$(awk -v s="${START_NS}" -v e="${END_NS}" 'BEGIN { printf "%.2f", (e - s) / 1000000.0 }')"

# Zero shell-to-JSON interpolation: validate strict allowlist schemas and append with O_NOFOLLOW via Python stdlib.
PHOENIX_TS="${TS}" \
PHOENIX_DEV="${DEV_NAME}" \
PHOENIX_REASON="${WEDGED_REASON}" \
PHOENIX_CKPT_RC="${CKPT_RC}" \
PHOENIX_CKPT_JSON="${CKPT_JSON}" \
PHOENIX_STATUS_RC="${STATUS_RC}" \
PHOENIX_STATUS_JSON="${STATUS_JSON}" \
PHOENIX_WCET_MS="${WCET_MS}" \
PHOENIX_LOG_FILE="${LOG_FILE}" \
python3 - <<'PY_PHOENIX_EMIT'
import json
import os
import re
import sys

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
ALLOWED_CANARY_DECISIONS = frozenset({"HEALTHY", "DEGRADED", "ESCALATE_TIER4", "UNKNOWN"})

ts = os.environ.get("PHOENIX_TS", "")
dev = os.environ.get("PHOENIX_DEV", "unknown")
reason = os.environ.get("PHOENIX_REASON", "unknown")
ckpt_rc = int(os.environ.get("PHOENIX_CKPT_RC", "1"))
ckpt_raw = os.environ.get("PHOENIX_CKPT_JSON", "")
status_rc = int(os.environ.get("PHOENIX_STATUS_RC", "1"))
status_raw = os.environ.get("PHOENIX_STATUS_JSON", "")
wcet_ms = float(os.environ.get("PHOENIX_WCET_MS", "0.0"))
log_file = os.environ["PHOENIX_LOG_FILE"]

ckpt_ok = False
ckpt_sha = None
ckpt_slot = None
if ckpt_rc == 0 and ckpt_raw.strip():
    try:
        cd = json.loads(ckpt_raw)
        if (
            isinstance(cd, dict)
            and cd.get("ok") is True
            and cd.get("action") == "checkpoint"
            and cd.get("slot") in ("A", "B")
            and isinstance(cd.get("sha256"), str)
            and HEX64_RE.match(cd["sha256"]) is not None
        ):
            ckpt_ok = True
            ckpt_sha = cd["sha256"]
            ckpt_slot = cd["slot"]
    except (ValueError, TypeError):
        ckpt_ok = False

canary_schema_valid = False
canary_healthy = False
canary_decision = "UNAVAILABLE"
ckpt_sha_matched = False
if status_rc == 0 and status_raw.strip():
    try:
        sd = json.loads(status_raw)
        kfd = sd.get("tier3_kfd_canary") if isinstance(sd, dict) else None
        latest = sd.get("latest_checkpoint") if isinstance(sd, dict) else None
        if (
            isinstance(sd, dict)
            and sd.get("schema") == "talos_phoenix_v2_status"
            and isinstance(kfd, dict)
            and isinstance(kfd.get("ok"), bool)
            and isinstance(kfd.get("decision"), str)
            and kfd["decision"] in ALLOWED_CANARY_DECISIONS
        ):
            canary_schema_valid = True
            canary_decision = kfd["decision"]
            canary_healthy = bool(kfd["ok"] is True and canary_decision == "HEALTHY")
            if (
                ckpt_sha is not None
                and isinstance(latest, dict)
                and latest.get("payload_sha256") == ckpt_sha
            ):
                ckpt_sha_matched = True
        else:
            canary_decision = "SCHEMA_REJECTED"
    except (ValueError, TypeError):
        canary_decision = "PARSE_ERR"

record = {
    "ts_utc": ts,
    "subsystem": "PHOENIX_WEDGED_HOOK",
    "device": dev,
    "wedged_reason": reason,
    "checkpoint_ok": ckpt_ok,
    "checkpoint_slot": ckpt_slot,
    "checkpoint_sha256": ckpt_sha,
    "checkpoint_sha_matched": ckpt_sha_matched,
    "canary_schema_valid": canary_schema_valid,
    "canary_healthy": canary_healthy,
    "canary_ok": bool(canary_schema_valid and canary_healthy),
    "canary_decision": canary_decision,
    "wcet_ms": round(wcet_ms, 2),
    "auto_reset": False,
}
line = (json.dumps(record, separators=(",", ":"), ensure_ascii=True) + "\n").encode("utf-8")

flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW
fd = os.open(log_file, flags, 0o640)
try:
    os.write(fd, line)
    os.fsync(fd)
finally:
    os.close(fd)
PY_PHOENIX_EMIT

logger -t talos-phoenix-wedged "DRM WEDGED event handled ckpt_rc=${CKPT_RC} status_rc=${STATUS_RC} wcet_ms=${WCET_MS} (no auto-reset)" 2>/dev/null || true
