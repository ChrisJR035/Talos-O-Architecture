#!/usr/bin/env bash
# TALOS-O SERVICE INSTALLER (Wave 17A / Phase 10E Sovereign Strix Halo)
# Registers talos-omni.service bound to active talos-npu-brainstem.service & talos-cortex.slice.
set -euo pipefail

USER_NAME="${SUDO_USER:-$(whoami)}"
USER_HOME="$(getent passwd "${USER_NAME}" | cut -d: -f6)"
TALOS_ROOT="${TALOS_ROOT:-${USER_HOME}/talos-o}"
TALOS_RUN="${TALOS_ROOT}/bin/talos-run"
VENV_PYTHON="${TALOS_ROOT}/cognitive_plane/venv/bin/python3"
DAEMON_SCRIPT="${TALOS_ROOT}/cognitive_plane/talos_daemon.py"

echo "[-] Validating Phase 10E Sovereign Environment..."
for req in "${TALOS_RUN}" "${VENV_PYTHON}" "${DAEMON_SCRIPT}"; do
    if [ ! -e "${req}" ]; then
        echo "[!] Error: Required sovereign runtime artifact missing: ${req}" >&2
        exit 1
    fi
done

if ! systemctl list-unit-files talos-npu-brainstem.service --no-pager | grep -q "talos-npu-brainstem.service"; then
    echo "[!] Error: talos-npu-brainstem.service not installed. Install sys_builder/npu_v2/systemd units first." >&2
    exit 1
fi

echo "[-] Installing hardened Phase 10E /etc/systemd/system/talos-omni.service..."
sudo tee /etc/systemd/system/talos-omni.service >/dev/null <<UNIT_INNER_EOF
[Unit]
Description=Talos-O Cognitive Daemon (Strix Halo — Phase 10E Qwen4-35B-A3B + MTP-Q8_0)
Documentation=https://github.com/ChrisJR035/Talos-O-Architecture
Requires=talos-npu-brainstem.service
After=network.target talos-npu-brainstem.service talos-autonomic-guard.service talos-dmem-guard.service
Wants=talos-autonomic-guard.service talos-scx.service talos-ec-fan-curve.service

[Service]
Type=notify
NotifyAccess=all
Slice=talos-cortex.slice
KillMode=mixed
User=${USER_NAME}
Group=${USER_NAME}

CapabilityBoundingSet=CAP_SYS_NICE CAP_SYS_RAWIO CAP_SYS_ADMIN CAP_NET_ADMIN
AmbientCapabilities=CAP_SYS_NICE CAP_SYS_RAWIO CAP_SYS_ADMIN CAP_NET_ADMIN

WorkingDirectory=${TALOS_ROOT}/cognitive_plane

TimeoutStartSec=infinity
TimeoutStopSec=300
WatchdogSec=300
LimitMEMLOCK=infinity

# Pre-ignition thermal cage (EPP=power until sd_notify READY=1; never unlink live brainstem /dev/shm/talos_telemetry)
ExecStartPre=+/bin/sh -c 'for f in /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference; do echo power > "\$f" 2>/dev/null || true; done'

# SELinux-safe shell exec through sovereign Phase 8B/10E talos-run launcher (TheRock HIP 7.15.0 + No-GIL + TunableOp)
ExecStart=/bin/sh -c 'exec ${TALOS_RUN} ${VENV_PYTHON} -u ${DAEMON_SCRIPT}'

# Post-ignition thermal release (runs only after READY=1)
ExecStartPost=+/bin/sh -c 'for f in /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference; do echo balance_performance > "\$f" 2>/dev/null || true; done'

Restart=on-failure
RestartSec=5

StandardOutput=journal
StandardError=journal

Environment=HOME=${USER_HOME}
Environment=XDG_CACHE_HOME=${USER_HOME}/.cache
Environment=XDG_RUNTIME_DIR=/run/talos
Environment=TALOS_ROOT=${TALOS_ROOT}
Environment=TALOS_PID_FILE=/run/talos/talos_daemon.pid
Environment=HSA_ASYNC_EVENTS_POLL_US=100
Environment=HSA_BUSY_WAIT_POLL_US=20
Environment=AMDR_WAVEFRONT_SIZE=32
Environment=PYTHONFAULTHANDLER=1
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=multi-user.target
UNIT_INNER_EOF

echo "[-] Reloading systemd & verifying unit..."
sudo systemctl daemon-reload
systemd-analyze verify /etc/systemd/system/talos-omni.service
sudo systemctl enable talos-omni.service
echo "[+] SUCCESS: talos-omni.service installed and bound to talos-npu-brainstem.service & talos-cortex.slice."
