#!/usr/bin/env bash
set -euo pipefail
T_MC=0
for hw in /sys/class/hwmon/hwmon*; do
    [[ -r "$hw/name" ]] || continue
    if [[ "$(cat "$hw/name")" == "k10temp" && -r "$hw/temp1_input" ]]; then
        T_MC="$(cat "$hw/temp1_input")"
        break
    fi
done
if [[ "$T_MC" -lt 75000 && -x /usr/local/bin/talos-scx-brake.py ]]; then
    /usr/local/bin/talos-scx-brake.py set 0 npu >/dev/null 2>&1 || true
fi
