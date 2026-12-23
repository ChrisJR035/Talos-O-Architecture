#!/usr/bin/env bash
# /usr/local/bin/talos-mode-switch.sh
# Live runtime Pareto vector switcher for Corsair AI Workstation 300 (AXB35-02 3.07):
# Coordinates EC power_mode, EC fan curve, amd_pstate governor/EPP/freq cap, preempt, and GPU SCLK.
set -euo pipefail
MODE="${1:-mechanic}"

# Auto-discover Strix Halo Radeon 8060S (1002:1586) DRM card dynamically
GPU_CARD=""
for dev in /sys/class/drm/card*/device; do
    if [[ "$(cat "$dev/vendor" 2>/dev/null)" == "0x1002" && "$(cat "$dev/device" 2>/dev/null)" == "0x1586" ]]; then
        GPU_CARD="$dev"
        break
    fi
done

set_apu_power_mode() {
    local pmode="$1"
    local ppath="/sys/class/ec_su_axb35/apu/power_mode"
    if [[ -w "$ppath" ]]; then
        echo "$pmode" > "$ppath" 2>/dev/null || true
        # Re-apply custom EC fan curve in case switching power_mode resets fans to firmware auto
        if [[ -x /usr/local/libexec/talos-ec-fan-curve.sh ]]; then
            /usr/local/libexec/talos-ec-fan-curve.sh || true
        fi
    fi
}

set_cpu_profile() {
    local epp="$1" cap_khz="$2"
    for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
        echo "powersave" > "$g" 2>/dev/null || true
    done
    for f in /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference; do
        echo "$epp" > "$f" 2>/dev/null || true
    done
    for f in /sys/devices/system/cpu/cpu*/cpufreq/scaling_max_freq; do
        local dir="${f%/*}"
        local hw_max hw_min target
        hw_max="$(cat "${dir}/cpuinfo_max_freq" 2>/dev/null || echo "$cap_khz")"
        hw_min="$(cat "${dir}/cpuinfo_min_freq" 2>/dev/null || echo 400000)"
        if [[ "$cap_khz" == "max" ]] || (( cap_khz > hw_max )); then
            target="$hw_max"
        elif (( cap_khz < hw_min )); then
            target="$hw_min"
        else
            target="$cap_khz"
        fi
        echo "$target" > "$f" 2>/dev/null || true
    done
}

set_gpu_sclk_cap() {
    local mhz="$1"
    if [[ -n "$GPU_CARD" && -w "${GPU_CARD}/pp_od_clk_voltage" ]]; then
        echo "manual" > "${GPU_CARD}/power_dpm_force_performance_level"
        echo "s 1 ${mhz}" > "${GPU_CARD}/pp_od_clk_voltage"
        echo "c" > "${GPU_CARD}/pp_od_clk_voltage"
    fi
}

case "$MODE" in
    mechanic)
        # Sustained homeostasis: ~85W EC balanced, 4.2 GHz Zen 5 efficiency knee, preempt=full, 2400 MHz GPU
        set_apu_power_mode "balanced"
        set_cpu_profile "balance_power" 4200000
        echo "full" > /sys/kernel/debug/sched/preempt 2>/dev/null || true
        set_gpu_sclk_cap 2400
        ;;
    architect)
        # Peak burst throughput: ~120W EC performance, uncapped boost, preempt=lazy, 2750 MHz GPU
        set_apu_power_mode "performance"
        set_cpu_profile "balance_performance" "max"
        echo "lazy" > /sys/kernel/debug/sched/preempt 2>/dev/null || true
        set_gpu_sclk_cap 2750
        ;;
    thermal-cage)
        # Boot/emergency containment: ~55W EC quiet, 3.0 GHz cap, EPP=power, 1200 MHz GPU
        set_apu_power_mode "quiet"
        set_cpu_profile "power" 3000000
        set_gpu_sclk_cap 1200
        ;;
    *)
        echo "Usage: $0 <mechanic|architect|thermal-cage>"
        exit 2
        ;;
esac
