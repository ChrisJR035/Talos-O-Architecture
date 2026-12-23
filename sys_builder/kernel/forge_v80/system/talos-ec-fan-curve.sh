#!/usr/bin/env bash
# /usr/local/libexec/talos-ec-fan-curve.sh
# Programs hysteresis-stabilized EC fan curves on Sixunited AXB35-02 (BIOS 3.07)
# with Level 1 anchored at 20C so all 3 fans maintain positive idle RPM.
set -euo pipefail

BASE="/sys/class/ec_su_axb35"
[[ -d "$BASE/fan1" ]] || modprobe ec_su_axb35 2>/dev/null || exit 0

apply_curve() {
    local fan="$1" up="$2" down="$3"
    local dir="${BASE}/${fan}"
    [[ -d "$dir" ]] || return 0
    echo "$up" > "${dir}/rampup_curve"
    echo "$down" > "${dir}/rampdown_curve"
    echo "curve" > "${dir}/mode"
}

# APU primary blowers (fan1, fan2): L1=20C (always spinning), L2=52C, L3=62C, L4=70C (80%), L5=76C (100%)
apply_curve "fan1" "20,52,62,70,76" "0,47,57,65,71"
apply_curve "fan2" "20,52,62,70,76" "0,47,57,65,71"

# Chassis/VRM/NVMe fan (fan3): L1=20C, scales aggressively above 58C
apply_curve "fan3" "20,45,58,68,76" "0,40,53,63,71"
