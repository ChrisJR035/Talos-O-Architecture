#!/usr/bin/env python3
"""
Talos-O Thermal Build Governor (Forge v80.0)
Polls APU Tctl from hwmon (k10temp/zenpower) every 2s and modulates a
GNU Make 4.4+ FIFO jobserver + emergency SIGSTOP hard brake at >=90C.
"""
import errno
import glob
import json
import os
import signal
import subprocess
import sys
import tempfile
import time

T_TARGET = int(os.environ.get("TALOS_BUILD_T_TARGET", "72"))
T_WARN = int(os.environ.get("TALOS_BUILD_T_WARN", "80"))
T_CRIT = int(os.environ.get("TALOS_BUILD_T_CRIT", "86"))
T_HALT = int(os.environ.get("TALOS_BUILD_T_HALT", "90"))
T_RESUME = int(os.environ.get("TALOS_BUILD_T_RESUME", "78"))


def find_tctl_sensor():
    for label_path in sorted(glob.glob("/sys/class/hwmon/hwmon*/temp*_label")):
        try:
            with open(label_path, "r", encoding="utf-8") as f:
                if f.read().strip() in ("Tctl", "Tdie"):
                    inp = label_path.replace("_label", "_input")
                    if os.path.exists(inp):
                        return inp
        except OSError:
            continue
    fallback = "/sys/class/thermal/thermal_zone0/temp"
    return fallback if os.path.exists(fallback) else None


def read_temp_c(sensor_path):
    if not sensor_path:
        return 55.0
    try:
        with open(sensor_path, "r", encoding="utf-8") as f:
            return int(f.read().strip()) / 1000.0
    except OSError:
        return 65.0


def target_tokens(temp_c, max_tokens):
    if temp_c >= T_HALT:
        return 0
    if temp_c >= T_CRIT:
        return 2
    if temp_c >= T_WARN:
        frac = (T_CRIT - temp_c) / max(1, (T_CRIT - T_WARN))
        return max(2, int(2 + frac * 10))
    if temp_c >= T_TARGET:
        frac = (T_WARN - temp_c) / max(1, (T_WARN - T_TARGET))
        return max(12, int(12 + frac * (max_tokens - 12)))
    return max_tokens


def main():
    if len(sys.argv) < 2:
        sys.stderr.write("Usage: thermal_governor.py <make command...>\n")
        sys.exit(2)

    cmd = sys.argv[1:]
    nproc = os.cpu_count() or 16
    max_tokens = min(
        int(os.environ.get("TALOS_MAX_BUILD_JOBS", "24")),
        max(4, (nproc * 3) // 4),
    )

    sensor = find_tctl_sensor()
    tmp_dir = tempfile.mkdtemp(prefix="talos_jobserver_")
    fifo_path = os.path.join(tmp_dir, "jobserver.fifo")
    os.mkfifo(fifo_path, 0o600)
    fifo_fd = os.open(fifo_path, os.O_RDWR | os.O_NONBLOCK)

    cur_tokens = max_tokens - 1
    os.write(fifo_fd, b"+" * cur_tokens)
    held_tokens = 0

    env = os.environ.copy()
    existing_mf = env.get("MAKEFLAGS", "")
    env["MAKEFLAGS"] = f"{existing_mf} -j{max_tokens} --jobserver-auth=fifo:{fifo_path}".strip()

    sys.stderr.write(json.dumps({
        "subsystem": "THERMAL_GOVERNOR",
        "sensor": sensor,
        "max_tokens": max_tokens,
        "t_target": T_TARGET,
        "t_halt": T_HALT,
    }) + "\n")

    proc = subprocess.Popen(cmd, env=env, start_new_session=True)
    paused = False
    peak_temp = 0.0

    def cleanup_and_forward(signum, _frame):
        try:
            if paused:
                os.killpg(proc.pid, signal.SIGCONT)
            os.killpg(proc.pid, signal.SIGTERM)
        except OSError:
            pass
        sys.exit(128 + signum)

    signal.signal(signal.SIGINT, cleanup_and_forward)
    signal.signal(signal.SIGTERM, cleanup_and_forward)

    try:
        while proc.poll() is None:
            t_c = read_temp_c(sensor)
            if t_c > peak_temp:
                peak_temp = t_c

            if t_c >= T_HALT and not paused:
                os.killpg(proc.pid, signal.SIGSTOP)
                paused = True
                sys.stderr.write(f"[THERMAL-BRAKE] Tctl={t_c:.1f}C >= {T_HALT}C -> SIGSTOP build group\n")
            elif paused and t_c <= T_RESUME:
                os.killpg(proc.pid, signal.SIGCONT)
                paused = False
                sys.stderr.write(f"[THERMAL-BRAKE] Tctl={t_c:.1f}C <= {T_RESUME}C -> SIGCONT build group\n")

            desired_extra = max(0, target_tokens(t_c, max_tokens) - 1)
            active_extra = (max_tokens - 1) - held_tokens

            while active_extra > desired_extra:
                try:
                    b = os.read(fifo_fd, 1)
                    if not b:
                        break
                    held_tokens += 1
                    active_extra -= 1
                except OSError as e:
                    if e.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                        break
                    raise

            while active_extra < desired_extra and held_tokens > 0:
                try:
                    os.write(fifo_fd, b"+")
                    held_tokens -= 1
                    active_extra += 1
                except OSError as e:
                    if e.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                        break
                    raise

            time.sleep(2.0)

        rc = proc.wait()
        sys.stderr.write(json.dumps({
            "subsystem": "THERMAL_GOVERNOR",
            "status": "COMPLETE",
            "peak_tctl_c": round(peak_temp, 1),
            "rc": rc,
        }) + "\n")
        sys.exit(rc)
    finally:
        if paused:
            try:
                os.killpg(proc.pid, signal.SIGCONT)
            except OSError:
                pass
        os.close(fifo_fd)
        try:
            os.unlink(fifo_path)
            os.rmdir(tmp_dir)
        except OSError:
            pass


if __name__ == "__main__":
    main()
