#!/usr/bin/env bash
# Talos-O Combined Tri-Engine Thermal Soak & p99/Max Qualification (Axioms 4.12, 10.13, 13.8)
# Usage: ./verify/soak_tri_engine.sh [duration_seconds]   (default: 900s = 15 min; pass 180 for 3-min smoke test)
set -euo pipefail

DURATION="${1:-900}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FORGE_DIR="$(dirname "$SCRIPT_DIR")"
KERNEL_SRC="${TALOS_KERNEL_SRC:-$(dirname "$FORGE_DIR")/linux-chimera}"
LEDGER="/var/lib/talos/evolution_ledger.jsonl"
SELFTEST_BIN="/tmp/talos_unified_selftest"
ISO_CG="/sys/fs/cgroup/talos-soak-iso"

# Ensure mechanic mode is active and settled
sudo talos-mode-switch.sh mechanic
sleep 2

# 1. Build & pre-verify tri-engine zero-copy selftest + ROCm GPU bandwidth tool
gcc -O2 -Wall "$SCRIPT_DIR/talos_unified_selftest.c" -o "$SELFTEST_BIN" -I/usr/include/libdrm -ldrm
SELFTEST_OUT="$("$SELFTEST_BIN")"
grep -q "ALL PASSED" <<< "$SELFTEST_OUT"
ZERO_COPY_NS="$(awk '/stride write latency:/ {for(i=1;i<=NF;i++) if($i=="ns/op") print $(i-1)}' <<< "$SELFTEST_OUT")"

GPU_BW_CMD=(rocm-bandwidth-test -b 0,1 -m 64)
if ! "${GPU_BW_CMD[@]}" >/dev/null 2>&1; then
    GPU_BW_CMD=(rocm-bandwidth-test -a -m 64)
    "${GPU_BW_CMD[@]}" >/dev/null 2>&1
fi
echo "[SOAK] Pre-flight OK | zero_copy=${ZERO_COPY_NS}ns | GPU stress cmd: ${GPU_BW_CMD[*]} | duration=${DURATION}s"

# 2. Setup dynamic cgroup v2 isolated partition on CCD1 pacemaker (14-15,30-31)
echo "+cpuset" | sudo tee /sys/fs/cgroup/cgroup.subtree_control >/dev/null 2>&1 || true
sudo rmdir "$ISO_CG" 2>/dev/null || true
sudo mkdir -p "$ISO_CG"
echo "14-15,30-31" | sudo tee "$ISO_CG/cpuset.cpus" >/dev/null
echo "isolated" | sudo tee "$ISO_CG/cpuset.cpus.partition" >/dev/null 2>&1 || true
PART_STATE="$(cat "$ISO_CG/cpuset.cpus.partition")"

# 3. Locate telemetry sensors
TCTL_SENSOR=""
for lbl in /sys/class/hwmon/hwmon*/temp*_label; do
    if [[ -r "$lbl" ]] && grep -qE '^(Tctl|Tdie)$' "$lbl"; then
        cand="${lbl%_label}_input"
        [[ -r "$cand" ]] && { TCTL_SENSOR="$cand"; break; }
    fi
done
PPT_SENSOR="$(grep -l 'amdgpu' /sys/class/hwmon/hwmon*/name 2>/dev/null | head -n1 | sed 's|/name$|/power1_average|' || true)"

STATS_FILE="$(mktemp)"
CYCLIC_LOG="$(mktemp)"
echo "0.0 0 0.0" > "$STATS_FILE"

PIDS=()
cleanup() {
    sudo systemctl stop talos-soak-stress.scope 2>/dev/null || true
    for p in "${PIDS[@]}"; do
        kill "$p" 2>/dev/null || true
        sudo kill "$p" 2>/dev/null || true
    done
    if [[ -d "$ISO_CG" ]]; then
        echo "member" | sudo tee "$ISO_CG/cpuset.cpus.partition" >/dev/null 2>&1 || true
        sudo rmdir "$ISO_CG" 2>/dev/null || true
    fi
    rm -f "$STATS_FILE" "$CYCLIC_LOG"
}
trap cleanup EXIT

# 4. Background 1Hz thermal/power/fan peak monitor
(
    peak_t=0; peak_rpm=0; peak_w=0
    while true; do
        if [[ -n "$TCTL_SENSOR" && -r "$TCTL_SENSOR" ]]; then
            raw="$(cat "$TCTL_SENSOR" 2>/dev/null || echo 0)"
            (( raw > peak_t )) && peak_t="$raw"
        fi
        if [[ -r /sys/class/ec_su_axb35/fan1/rpm ]]; then
            rpm="$(cat /sys/class/ec_su_axb35/fan1/rpm 2>/dev/null || echo 0)"
            (( rpm > peak_rpm )) && peak_rpm="$rpm"
        fi
        if [[ -n "$PPT_SENSOR" && -r "$PPT_SENSOR" ]]; then
            uw="$(cat "$PPT_SENSOR" 2>/dev/null || echo 0)"
            (( uw > peak_w )) && peak_w="$uw"
        fi
        awk -v t="$peak_t" -v r="$peak_rpm" -v w="$peak_w" 'BEGIN {printf "%.1f %d %.1f\n", t/1000.0, r, w/1000000.0}' > "$STATS_FILE"
        sleep 1
    done
) &
PIDS+=($!)

# 5. Launch concurrent CPU (VM+SLUB), Radeon 8060S GPU, and XDNA 2 NPU stress loops
echo "[SOAK] Igniting concurrent CPU + GPU (gfx1151) + NPU (amdxdna) soak for ${DURATION}s (partition=${PART_STATE})..."
sudo systemctl stop talos-soak-stress.scope 2>/dev/null || true
sudo systemctl reset-failed talos-soak-stress.scope 2>/dev/null || true
sudo systemd-run --quiet --scope --unit=talos-soak-stress \
    -p MemoryMax=24G -p MemorySwapMax=0 -p AllowedCPUs=0-11,16-27 \
    stress-ng --temp-path /tmp --vm 6 --vm-bytes 2G --dentry 4 --malloc 4 --malloc-max 512 --malloc-bytes 256K --timeout "$((DURATION + 5))s" >/dev/null 2>&1 &
PIDS+=($!)

(
    end=$((SECONDS + DURATION))
    while (( SECONDS < end )); do
        taskset -c 0-7 "${GPU_BW_CMD[@]}" >/dev/null 2>&1 || true
    done
) &
PIDS+=($!)

(
    end=$((SECONDS + DURATION))
    while (( SECONDS < end )); do
        taskset -c 8-11 "$SELFTEST_BIN" >/dev/null 2>&1 || true
        sleep 0.2
    done
) &
PIDS+=($!)

# 6. Measure isolated CCD1 pacemaker latency across full soak duration (histogram up to 200us)
sudo bash -c "echo \$\$ > '$ISO_CG/cgroup.procs' && exec cyclictest --mlockall -p 80 -i 1000 -D '${DURATION}s' -t 4 -a 14-15,30-31 -h 200 -q" > "$CYCLIC_LOG"

# Stop background stress workers cleanly
sudo systemctl stop talos-soak-stress.scope 2>/dev/null || true
for p in "${PIDS[@]}"; do
    kill "$p" 2>/dev/null || true
    sudo kill "$p" 2>/dev/null || true
done
wait 2>/dev/null || true
PIDS=()

# 7. Parse exact p99 and Max latencies from cyclictest histogram
read -r CYCLIC_P99_US CYCLIC_MAX_US OVERFLOWS < <(python3 - "$CYCLIC_LOG" <<'PYHIST'
import sys
hist = {}
max_val = 0
overflows = 0
for line in open(sys.argv[1], encoding="utf-8"):
    s = line.strip()
    if s.startswith("# Max Latencies:"):
        vals = [int(x) for x in s.split(":", 1)[1].split()]
        max_val = max(vals) if vals else 0
    elif s.startswith("# Histogram Overflows:"):
        overflows = sum(int(x) for x in s.split(":", 1)[1].split())
    elif s and s[0].isdigit():
        parts = s.split()
        us = int(parts[0])
        hist[us] = sum(int(x) for x in parts[1:])

total = sum(hist.values()) + overflows
p99 = max_val
if total > 0:
    target = int(total * 0.99)
    acc = 0
    for us in sorted(hist):
        acc += hist[us]
        if acc >= target:
            p99 = us
            break
print(f"{p99} {max_val} {overflows}")
PYHIST
)

read -r PEAK_TEMP_C PEAK_FAN1_RPM PEAK_PPT_W < "$STATS_FILE"
FAULTS="$(journalctl -k -b | grep -cE "BUG:|WARNING:|IO_PAGE_FAULT|SVM mapping failed|ring.*timeout|oom-kill:" || true)"

# Evaluate Axiom 4.12 / 10.13 gates (p99 < 150us, Tctl < 88C soak gate, 0 faults)
GATE_STATUS="PASS"
(( CYCLIC_P99_US >= 150 )) && GATE_STATUS="FAIL_LATENCY_P99"
awk -v t="$PEAK_TEMP_C" 'BEGIN {exit !(t >= 88.0)}' && GATE_STATUS="FAIL_THERMAL_SOAK"
(( FAULTS > 0 )) && GATE_STATUS="FAIL_FAULTS"

COMMIT_SHA="$(git -c safe.directory="$KERNEL_SRC" -C "$KERNEL_SRC" rev-parse HEAD 2>/dev/null || echo unknown)"
SCX_STATE="$(cat /sys/kernel/sched_ext/state 2>/dev/null || echo unknown)"
SCX_OPS="$(cat /sys/kernel/sched_ext/root/ops 2>/dev/null || echo none)"
PROFILE="$(jq -r '.profile // "clang-ouroboros"' /etc/talos/contracts/latest.json 2>/dev/null || echo clang-ouroboros)"

jq -nc \
    --arg ts "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    --arg kver "$(uname -r)" \
    --arg sha "$COMMIT_SHA" \
    --arg profile "$PROFILE" \
    --arg test_type "tri_engine_soak_${DURATION}s" \
    --arg gate "$GATE_STATUS" \
    --arg scx_state "$SCX_STATE" \
    --arg scx_ops "$SCX_OPS" \
    --argjson zero_copy_ns "$ZERO_COPY_NS" \
    --argjson cyclictest_p99_us "$CYCLIC_P99_US" \
    --argjson cyclictest_max_us "$CYCLIC_MAX_US" \
    --argjson cyclictest_overflows "$OVERFLOWS" \
    --argjson peak_temp_c "$PEAK_TEMP_C" \
    --argjson peak_ppt_w "$PEAK_PPT_W" \
    --argjson peak_fan1_rpm "$PEAK_FAN1_RPM" \
    --argjson kernel_faults "$FAULTS" \
    '{
        ts_utc: $ts,
        test_type: $test_type,
        kernel_ver: $kver,
        commit_sha: $sha,
        profile: $profile,
        sched_ext_state: $scx_state,
        sched_ext_ops: $scx_ops,
        zero_copy_ns: $zero_copy_ns,
        cyclictest_p99_us: $cyclictest_p99_us,
        cyclictest_max_us: $cyclictest_max_us,
        cyclictest_overflows_gt200us: $cyclictest_overflows,
        peak_temp_c: $peak_temp_c,
        peak_ppt_w: $peak_ppt_w,
        peak_fan1_rpm: $peak_fan1_rpm,
        kernel_faults: $kernel_faults,
        qualification: $gate
    }' | sudo tee -a "$LEDGER"

echo -e "\n=== TRI-ENGINE SOAK (${DURATION}s): ${GATE_STATUS} | scx=${SCX_STATE}(${SCX_OPS}) | p99=${CYCLIC_P99_US}us max=${CYCLIC_MAX_US}us (>200us:${OVERFLOWS}) | Tctl_peak=${PEAK_TEMP_C}C PPT_peak=${PEAK_PPT_W}W Fan1_peak=${PEAK_FAN1_RPM}rpm | faults=${FAULTS} ==="
[[ "$GATE_STATUS" == "PASS" ]]
