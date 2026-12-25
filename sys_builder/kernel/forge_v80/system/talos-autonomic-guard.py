#!/usr/bin/env python3
"""
Talos-O Autonomic Homeostasis Guard (Forge v80.0 / Axioms 10.2, 10.10, 10.11)
- Monitors AXB35-02 EC fan1/fan2 tachometers (2 consecutive 0 RPM @ Tctl > 50C -> HARD_BRAKE)
- Enforces Tctl >= 90C cgroup.freeze brake on talos-cortex.slice with 72C hysteresis thaw
- Listens to /proc/pressure/memory via EPOLLPRI (some 150000 1000000) with zero busy-polling
"""
import glob
import json
import os
import select
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone

CORTEX_FREEZE = "/sys/fs/cgroup/talos.slice/talos-cortex.slice/cgroup.freeze"
FAN_PATHS = [
    "/sys/class/ec_su_axb35/fan1/rpm",
    "/sys/class/ec_su_axb35/fan2/rpm",
]
PSI_MEM_PATH = "/proc/pressure/memory"
EVENT_LOG = "/var/lib/talos/autonomic_events.jsonl"

T_FAN_CHECK_C = 50.0
T_HARD_BRAKE_C = 90.0
T_RELEASE_C = 72.0
PSI_TRIGGER = b"some 150000 1000000\x00"


def log_event(event: str, **fields) -> None:
    os.makedirs(os.path.dirname(EVENT_LOG), exist_ok=True)
    rec = {
        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "subsystem": "TALOS_AUTONOMIC_GUARD",
        "event": event,
        **fields,
    }
    line = json.dumps(rec)
    with open(EVENT_LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    sys.stderr.write(line + "\n")
    sys.stderr.flush()


def find_tctl_sensor() -> str | None:
    for lbl in sorted(glob.glob("/sys/class/hwmon/hwmon*/temp*_label")):
        try:
            if open(lbl, encoding="utf-8").read().strip() in ("Tctl", "Tdie"):
                cand = lbl.replace("_label", "_input")
                if os.path.exists(cand):
                    return cand
        except OSError:
            continue
    return "/sys/class/thermal/thermal_zone0/temp" if os.path.exists("/sys/class/thermal/thermal_zone0/temp") else None


def find_gpu_card() -> str | None:
    for dev in glob.glob("/sys/class/drm/card*/device"):
        try:
            v = open(f"{dev}/vendor", encoding="utf-8").read().strip()
            d = open(f"{dev}/device", encoding="utf-8").read().strip()
            if v == "0x1002" and d == "0x1586":
                return dev
        except OSError:
            continue
    return None


def read_temp_c(sensor: str | None) -> float:
    if not sensor:
        return 0.0
    try:
        return int(open(sensor, encoding="utf-8").read().strip()) / 1000.0
    except (OSError, ValueError):
        return 0.0


def read_fan_rpms() -> list[int]:
    rpms = []
    for p in FAN_PATHS:
        if os.path.exists(p):
            try:
                rpms.append(int(open(p, encoding="utf-8").read().strip()))
            except (OSError, ValueError):
                pass
    return rpms


def write_sysfs(path: str, val: str) -> None:
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(val)
    except OSError:
        pass


def set_scx_brake(level: int) -> None:
    if os.path.exists("/usr/local/bin/talos-scx-brake.py") and os.path.exists("/sys/fs/bpf/talos_scx/talos_brake_state"):
        subprocess.run(["/usr/local/bin/talos-scx-brake.py", "set", str(level), "guard"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


def engage_hard_brake(reason: str, temp_c: float, rpms: list[int], gpu_card: str | None) -> None:
    set_scx_brake(2)
    write_sysfs(CORTEX_FREEZE, "1")
    for p in glob.glob("/sys/devices/system/cpu/cpu*/cpufreq/scaling_governor"):
        write_sysfs(p, "powersave")
    for p in glob.glob("/sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference"):
        write_sysfs(p, "power")
    for p in glob.glob("/sys/devices/system/cpu/cpu*/cpufreq/scaling_max_freq"):
        write_sysfs(p, "3000000")
    if gpu_card and os.path.exists(f"{gpu_card}/pp_od_clk_voltage"):
        write_sysfs(f"{gpu_card}/power_dpm_force_performance_level", "manual")
        write_sysfs(f"{gpu_card}/pp_od_clk_voltage", "s 1 600\n")
        write_sysfs(f"{gpu_card}/pp_od_clk_voltage", "c\n")
    log_event("HARD_BRAKE_ACTIVE", reason=reason, tctl_c=round(temp_c, 1), fan_rpms=rpms)


def release_hard_brake(temp_c: float, rpms: list[int]) -> None:
    set_scx_brake(0)
    write_sysfs(CORTEX_FREEZE, "0")
    if os.path.exists("/usr/local/bin/talos-mode-switch.sh"):
        subprocess.run(["/usr/local/bin/talos-mode-switch.sh", "mechanic"], check=False)
    log_event("HARD_BRAKE_RELEASED", tctl_c=round(temp_c, 1), fan_rpms=rpms)


def main() -> None:
    running = True

    def stop_handler(_sig, _frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, stop_handler)
    signal.signal(signal.SIGINT, stop_handler)

    sensor = find_tctl_sensor()
    gpu_card = find_gpu_card()

    psi_fd = -1
    ep = select.epoll()
    try:
        psi_fd = os.open(PSI_MEM_PATH, os.O_RDWR | os.O_NONBLOCK)
        os.write(psi_fd, PSI_TRIGGER)
        ep.register(psi_fd, select.EPOLLPRI)
        psi_armed = True
    except OSError as exc:
        psi_armed = False
        log_event("PSI_TRIGGER_WARN", error=str(exc))

    log_event(
        "GUARD_ONLINE",
        sensor=sensor,
        gpu_card=gpu_card,
        fan_sensors=[p for p in FAN_PATHS if os.path.exists(p)],
        psi_mem_armed=psi_armed,
    )

    zero_rpm_streak = 0
    brake_active = False

    try:
        while running:
            events = ep.poll(timeout=1.0)
            for fd, ev in events:
                if fd == psi_fd and (ev & select.EPOLLPRI):
                    try:
                        psi_line = open(PSI_MEM_PATH, encoding="utf-8").readline().strip()
                    except OSError:
                        psi_line = "unreadable"
                    log_event("PSI_MEMORY_STALL", psi_memory=psi_line, tctl_c=round(read_temp_c(sensor), 1))

            t_c = read_temp_c(sensor)
            rpms = read_fan_rpms()

            if rpms and t_c > T_FAN_CHECK_C and any(r == 0 for r in rpms):
                zero_rpm_streak += 1
            else:
                zero_rpm_streak = 0

            if not brake_active:
                if zero_rpm_streak >= 2:
                    engage_hard_brake("0_RPM_COOLING_FAILURE", t_c, rpms, gpu_card)
                    brake_active = True
                elif t_c >= T_HARD_BRAKE_C:
                    engage_hard_brake("TCTL_EMERGENCY_CEILING", t_c, rpms, gpu_card)
                    brake_active = True
            else:
                fans_ok = (not rpms) or all(r > 0 for r in rpms)
                if t_c <= T_RELEASE_C and fans_ok:
                    release_hard_brake(t_c, rpms)
                    brake_active = False
    finally:
        if brake_active:
            set_scx_brake(0)
            write_sysfs(CORTEX_FREEZE, "0")
        ep.close()
        if psi_fd >= 0:
            os.close(psi_fd)
        log_event("GUARD_OFFLINE")


if __name__ == "__main__":
    main()
