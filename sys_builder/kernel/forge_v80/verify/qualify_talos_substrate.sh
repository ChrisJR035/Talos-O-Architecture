#!/usr/bin/env bash
# Talos-O Empirical Kernel Qualification & Evolutionary Ledger Recorder (v2: Dynamic Cgroup Isolation + EC Fan Telemetry)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FORGE_DIR="$(dirname "$SCRIPT_DIR")"
KERNEL_SRC="${TALOS_KERNEL_SRC:-$(dirname "$FORGE_DIR")/linux-chimera}"
LEDGER="/var/lib/talos/evolution_ledger.jsonl"
SELFTEST_BIN="/tmp/talos_unified_selftest"
ISO_CG="/sys/fs/cgroup/talos-qualify-iso"

# Ensure daily mechanic mode (powersave + balance_power + preempt=full + 2400 MHz SCLK cap)
sudo talos-mode-switch.sh mechanic

# 1. Run Tri-Engine Zero-Copy Selftest
gcc -O2 -Wall "$SCRIPT_DIR/talos_unified_selftest.c" -o "$SELFTEST_BIN" -I/usr/include/libdrm -ldrm
SELFTEST_OUT="$("$SELFTEST_BIN")"
echo "$SELFTEST_OUT"
grep -q "ALL PASSED" <<< "$SELFTEST_OUT"
ZERO_COPY_NS="$(awk '/stride write latency:/ {for(i=1;i<=NF;i++) if($i=="ns/op") print $(i-1)}' <<< "$SELFTEST_OUT")"

# 2. Configure dynamic cgroup v2 isolated partition on CCD1 pacemaker cores (14-15,30-31)
echo "+cpuset" | sudo tee /sys/fs/cgroup/cgroup.subtree_control >/dev/null 2>&1 || true
sudo rmdir "$ISO_CG" 2>/dev/null || true
sudo mkdir -p "$ISO_CG"
echo "14-15,30-31" | sudo tee "$ISO_CG/cpuset.cpus" >/dev/null
echo "isolated" | sudo tee "$ISO_CG/cpuset.cpus.partition" >/dev/null 2>&1 || true
PART_STATE="$(cat "$ISO_CG/cpuset.cpus.partition")"
echo -e "\n[QUALIFY] Dynamic cgroup v2 partition ($ISO_CG): cpus=$(cat "$ISO_CG/cpuset.cpus") state=${PART_STATE}"

# 3. Locate Tctl sensor and EC fan1 RPM sensor for background peak logging
TCTL_SENSOR=""
for lbl in /sys/class/hwmon/hwmon*/temp*_label; do
    if [[ -r "$lbl" ]] && grep -qE '^(Tctl|Tdie)$' "$lbl"; then
        cand="${lbl%_label}_input"
        [[ -r "$cand" ]] && { TCTL_SENSOR="$cand"; break; }
    fi
done
[[ -z "$TCTL_SENSOR" && -r /sys/class/thermal/thermal_zone0/temp ]] && TCTL_SENSOR="/sys/class/thermal/thermal_zone0/temp"
FAN1_RPM_PATH="/sys/class/ec_su_axb35/fan1/rpm"

PEAK_FILE="$(mktemp)"
FAN_PEAK_FILE="$(mktemp)"
echo "0.0" > "$PEAK_FILE"
echo "0" > "$FAN_PEAK_FILE"

THERM_PID=""
cleanup() {
    [[ -n "$THERM_PID" ]] && kill "$THERM_PID" 2>/dev/null || true
    if [[ -d "$ISO_CG" ]]; then
        echo "member" | sudo tee "$ISO_CG/cpuset.cpus.partition" >/dev/null 2>&1 || true
        sudo rmdir "$ISO_CG" 2>/dev/null || true
    fi
    rm -f "$PEAK_FILE" "$FAN_PEAK_FILE"
}
trap cleanup EXIT

(
    peak=0
    fan_peak=0
    while true; do
        if [[ -n "$TCTL_SENSOR" && -r "$TCTL_SENSOR" ]]; then
            raw="$(cat "$TCTL_SENSOR" 2>/dev/null || echo 0)"
            (( raw > peak )) && peak="$raw"
            awk -v p="$peak" 'BEGIN {printf "%.1f\n", p/1000.0}' > "$PEAK_FILE"
        fi
        if [[ -r "$FAN1_RPM_PATH" ]]; then
            fr="$(cat "$FAN1_RPM_PATH" 2>/dev/null || echo 0)"
            (( fr > fan_peak )) && fan_peak="$fr"
            echo "$fan_peak" > "$FAN_PEAK_FILE"
        fi
        sleep 1
    done
) &
THERM_PID=$!

# 4. Run 100s CCD1 cyclictest inside isolated partition while stressing CCD0 + housekeeping cores (0-11,16-27)
echo "[QUALIFY] Stressing 24 non-isolated cores (0-11,16-27) while measuring isolated CCD1 pacemaker (14-15,30-31)..."
sudo taskset -c 0-11,16-27 stress-ng --temp-path /tmp --vm 8 --vm-bytes 2G --dentry 4 --malloc 4 --malloc-max 512 --malloc-bytes 256K --timeout 105s >/dev/null 2>&1 &
STRESS_PID=$!

CYCLIC_OUT="$(sudo bash -c "echo \$\$ > '$ISO_CG/cgroup.procs' && exec cyclictest --mlockall -p 80 -i 1000 -l 100000 -t 4 -a 14-15,30-31 -q")"
wait "$STRESS_PID" || true
kill "$THERM_PID" 2>/dev/null || true
wait "$THERM_PID" 2>/dev/null || true
THERM_PID=""

echo "$CYCLIC_OUT"
CYCLIC_MAX_US="$(awk '/Max:/ {for(i=1;i<=NF;i++) if($i=="Max:") {v=$(i+1)+0; if(v>m) m=v}} END {print m+0}' <<< "$CYCLIC_OUT")"
PEAK_TEMP_C="$(cat "$PEAK_FILE")"
PEAK_FAN1_RPM="$(cat "$FAN_PEAK_FILE")"

# 5. Audit kernel logs for zero faults
FAULTS="$(journalctl -k -b | grep -cE "BUG:|WARNING:|IO_PAGE_FAULT|SVM mapping failed|ring.*timeout" || true)"

# 6. Evaluate hard qualification gates
GATE_STATUS="PASS"
(( CYCLIC_MAX_US >= 150 )) && GATE_STATUS="FAIL_LATENCY"
awk -v t="$PEAK_TEMP_C" 'BEGIN {exit !(t >= 90.0)}' && GATE_STATUS="FAIL_THERMAL"
(( FAULTS > 0 )) && GATE_STATUS="FAIL_FAULTS"

COMMIT_SHA="$(git -C "$KERNEL_SRC" rev-parse HEAD 2>/dev/null || echo unknown)"
sudo mkdir -p /var/lib/talos
jq -nc \
    --arg ts "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    --arg kver "$(uname -r)" \
    --arg sha "$COMMIT_SHA" \
    --arg profile "$(jq -r '.profile // "apex-mechanic"' /etc/talos/contracts/latest.json 2>/dev/null || echo apex-mechanic)" \
    --arg selinux "$(getenforce 2>/dev/null || echo unknown)" \
    --arg cgroup_part "$PART_STATE" \
    --arg gate "$GATE_STATUS" \
    --argjson zero_copy_ns "${ZERO_COPY_NS:-0}" \
    --argjson cyclictest_max_us "${CYCLIC_MAX_US:-0}" \
    --argjson peak_temp_c "${PEAK_TEMP_C:-0}" \
    --argjson peak_fan1_rpm "${PEAK_FAN1_RPM:-0}" \
    --argjson kernel_faults "${FAULTS:-0}" \
    '{
        ts_utc: $ts,
        kernel_ver: $kver,
        commit_sha: $sha,
        profile: $profile,
        selinux_mode: $selinux,
        cgroup_partition: $cgroup_part,
        zero_copy_ns: $zero_copy_ns,
        cyclictest_max_us: $cyclictest_max_us,
        peak_temp_c: $peak_temp_c,
        peak_fan1_rpm: $peak_fan1_rpm,
        kernel_faults: $kernel_faults,
        qualification: $gate
    }' | sudo tee -a "$LEDGER"

echo -e "\n=== QUALIFICATION RESULT: ${GATE_STATUS} (part=${PART_STATE}, zero_copy=${ZERO_COPY_NS}ns, cyclictest_max=${CYCLIC_MAX_US}us, peak_tctl=${PEAK_TEMP_C}C, fan1_peak=${PEAK_FAN1_RPM}rpm, faults=${FAULTS}) ==="
[[ "$GATE_STATUS" == "PASS" ]]
