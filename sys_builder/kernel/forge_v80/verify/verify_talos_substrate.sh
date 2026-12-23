#!/usr/bin/env bash
set -euo pipefail
CONTRACT="${1:-/etc/talos/contracts/latest.json}"
[[ -f "$CONTRACT" ]] || { echo "[FATAL] Contract file missing: $CONTRACT"; exit 1; }

PASS=0
FAIL=0
ok()  { echo -e "\033[0;32m[PASS]\033[0m $1"; PASS=$((PASS + 1)); }
bad() { echo -e "\033[0;31m[FAIL]\033[0m $1"; FAIL=$((FAIL + 1)); }

EXP_KVER="$(jq -r '.kernel_release' "$CONTRACT")"
CUR_KVER="$(uname -r)"
[[ "$CUR_KVER" == "$EXP_KVER" ]] && ok "Kernel Identity: $CUR_KVER" || bad "Kernel mismatch: running=$CUR_KVER expected=$EXP_KVER"

CMDLINE="$(cat /proc/cmdline)"
while IFS= read -r arg; do
    [[ -z "$arg" ]] && continue
    [[ "$CMDLINE" == *"$arg"* ]] && ok "Cmdline present: $arg" || bad "Cmdline missing: $arg"
done < <(jq -r '.cmdline_required[]' "$CONTRACT")

read -r -a CMDLINE_TOKENS <<< "$CMDLINE"
while IFS= read -r ban; do
    [[ -z "$ban" ]] && continue
    found=0
    for tok in "${CMDLINE_TOKENS[@]}"; do
        if [[ "$ban" == *= ]]; then
            [[ "$tok" == "$ban"* ]] && { found=1; break; }
        else
            [[ "$tok" == "$ban" ]] && { found=1; break; }
        fi
    done
    [[ "$found" -eq 0 ]] && ok "Legacy arg purged: $ban" || bad "Banned legacy arg still present: $ban"
done < <(jq -r '.cmdline_forbidden[]' "$CONTRACT")

if [[ -r /proc/config.gz ]]; then
    CFG_LIVE="$(zcat /proc/config.gz)"
    while IFS= read -r kv; do
        [[ -z "$kv" ]] && continue
        grep -Fxq "$kv" <<< "$CFG_LIVE" && ok "Genotype: $kv" || bad "Genotype missing: $kv"
    done < <(jq -r '.kconfig_required[]' "$CONTRACT")
else
    bad "/proc/config.gz unavailable (CONFIG_IKCONFIG_PROC missing)"
fi

TTM_CUR="$(cat /sys/module/ttm/parameters/pages_limit 2>/dev/null || echo 0)"
TTM_EXP="$(jq -r '.memory_contract.ttm_pages_limit' "$CONTRACT")"
[[ "$TTM_CUR" == "$TTM_EXP" ]] && ok "TTM pages_limit=$TTM_CUR ($((TTM_CUR / 262144)) GiB)" || bad "TTM mismatch: $TTM_CUR != $TTM_EXP"

CMA_TOT_KB="$(awk '/CmaTotal:/ {print $2}' /proc/meminfo)"
[[ "${CMA_TOT_KB:-0}" -ge 1048576 ]] && ok "CMA pool active: $((CMA_TOT_KB / 1024)) MiB" || bad "CMA pool too small: ${CMA_TOT_KB:-0} KiB"

while IFS= read -r dev; do
    [[ -z "$dev" ]] && continue
    [[ -c "$dev" ]] && ok "Device node live: $dev" || bad "Device node missing: $dev"
done < <(jq -r '.devices_required[]' "$CONTRACT")

FAULTS="$(journalctl -k -b 2>/dev/null | grep -c 'IO_PAGE_FAULT' || true)"
[[ "$FAULTS" -eq 0 ]] && ok "IOMMU zero IO_PAGE_FAULT events this boot" || bad "Detected $FAULTS IOMMU IO_PAGE_FAULT events (test talos-npu-iommu-guard.sh)"

echo "=== SUMMARY: PASS=${PASS} FAIL=${FAIL} ==="
[[ "$FAIL" -eq 0 ]]
