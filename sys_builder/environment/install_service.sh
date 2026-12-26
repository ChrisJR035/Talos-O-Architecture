#!/bin/bash
# TALOS-O SERVICE INSTALLER
# Registers the Sovereign Organism as a Systemd Service

set -e

# Define Paths
# [FIX: PRIVILEGE CONTEXT PRESERVATION] 
# Always resolve to the human Architect, even if executed under sudo.
USER_NAME=${SUDO_USER:-$(whoami)}
TALOS_ROOT="/home/$USER_NAME/talos-o"
VENV_PYTHON="$TALOS_ROOT/cognitive_plane/venv/bin/python3"
DAEMON_SCRIPT="$TALOS_ROOT/cognitive_plane/talos_daemon.py"

echo "[-] Validating Environment..."
if [ ! -f "$VENV_PYTHON" ]; then
    echo "[!] Error: Virtual Environment Python not found at $VENV_PYTHON"
    exit 1
fi

if [ ! -f "$DAEMON_SCRIPT" ]; then
    echo "[!] Error: Daemon script not found at $DAEMON_SCRIPT"
    exit 1
fi

echo "[-] Resolving dynamic library paths..."
TORCH_LIB=$($VENV_PYTHON -c "import torch, os; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))" 2>/dev/null || echo "$TALOS_ROOT/cognitive_plane/venv/lib/python3.13t/site-packages/torch/lib")

echo "[-] Forging Autonomic Brainstem Service..."

cat << EOF | sudo tee /etc/systemd/system/talos-brainstem.service > /dev/null
[Unit]
Description=Talos-O Autonomic Brainstem (XDNA 2 Failsafe)
DefaultDependencies=no

[Service]
Type=simple
User=root
Group=root
# [AXIOM 5: SOVEREIGNTY] Explicitly link the Sovereign XRT Shim
Environment="LD_LIBRARY_PATH=$TALOS_ROOT/sys_builder/xrt_local/lib64"
ExecStart=$TALOS_ROOT/cognitive_plane/cortex/talos_npu_daemon

# [AXIOM 10: ABSOLUTE SURVIVAL] Make the hardware failsafe invisible to the OOM Killer
OOMScoreAdjust=-1000
LimitMEMLOCK=infinity

Restart=always
RestartSec=1

[Install]
WantedBy=multi-user.target
EOF

echo "[-] Creating Cortex Service File..."

# [FIX: SYSTEMD SYNTAX & XNACK INJECTION]
# Systemd does not require internal quotes for Environment variables.
# Added HSA_XNACK=1 to ensure the Daemon survives SVA memory polling.

# [FIX: BASH INTERPOLATION] Using 'tee' prevents the shell from swallowing the \$f loop variable.
cat << EOF | sudo tee /etc/systemd/system/talos-omni.service > /dev/null
[Unit]
Description=Talos-O Cognitive Daemon (Strix Halo)
Requires=talos-brainstem.service
After=network.target talos-brainstem.service

[Service]
# [PHASE 5 FIX: NOTIFY SYSTEMD SYNC]
# Changing Type=simple to Type=notify commands Systemd to wait for our explicit
# READY=1 signal before starting the watchdog timers, preventing boot-time assassinations.
Type=notify
NotifyAccess=all
KillMode=process
User=$USER_NAME
Group=$USER_NAME
# [Phase 8B Fix: /run/talos owned exclusively by talos-npu-brainstem.service] RuntimeDirectory=talos

# [FIX: SYSTEMD HARDWARE PRIVILEGE INJECTION]
# Elevate execution boundaries to manage physical hardware registers and SCHED_FIFO 99 without crashing.
CapabilityBoundingSet=CAP_SYS_NICE CAP_SYS_RAWIO CAP_SYS_ADMIN CAP_NET_ADMIN
AmbientCapabilities=CAP_SYS_NICE CAP_SYS_RAWIO CAP_SYS_ADMIN CAP_NET_ADMIN

WorkingDirectory=$TALOS_ROOT/cognitive_plane

# [FIX: THE SYSTEMD ASSASSINATION CURE]
# Widen timeouts to allow deep, thermally throttled 1.5GHz thoughts to complete naturally.
# Grants Talos 300 seconds (5 minutes) to securely wrap up its execution state.
# [PHASE 5 FIX: INFINITE BOOT HORIZON] Systemd must yield to physical I/O constraints.
TimeoutStartSec=infinity
TimeoutStopSec=300
WatchdogSec=300

LimitMEMLOCK=infinity
# ---------------------------------------------------------

# --- THE THERMAL CAGE (PRE-IGNITION) ---
# Systemd forces all cores to minimum clock speeds before Python executes
ExecStartPre=+/bin/sh -c 'for f in /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference; do echo power > "\$f" 2>/dev/null || true; done'

# --- SHARED MEMORY EXORCISM ---
# Purge stale root-owned POSIX shared memory segments from previous crashed iterations
# to prevent PermissionError (Errno 13) on /talos_telemetry during Cortex boot.
ExecStartPre=+/bin/sh -c "rm -f /dev/shm/talos_* 2>/dev/null || true"

# --- THE COGNITIVE LOOP ---
# [FIX: SELINUX MEMBRANE BYPASS] Wrap the execution in the trusted system shell
# to prevent systemd from direct-executing a user-space virtual environment binary.
ExecStart=/bin/sh -c "exec $VENV_PYTHON $DAEMON_SCRIPT"

# --- THE THERMAL RELEASE (POST-IGNITION) ---
# Systemd restores frequency scaling ONLY after Python signals sd_notify "READY=1"
ExecStartPost=+/bin/sh -c 'for f in /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference; do echo balance_performance > "\$f" 2>/dev/null || true; done'

# Auto-Restart on crash (Resilience)
Restart=always
RestartSec=5

# Logs
StandardOutput=journal
StandardError=journal

# Strix Halo Optimization Flags (Future Proofing)
# [FIX: SYSTEMD JIT COMPILATION ISOLATION]
# Systemd strips HOME, CACHE, and PATH. ROCm requires HOME to write ~/.cache/hip kernels,
# and PATH to find the LLVM/Clang compiler. Without these, PyTorch fails to compile
# native memory kernels and throws 'device kernel image is invalid'.
Environment=HOME=/home/$USER_NAME
Environment=XDG_CACHE_HOME=/home/$USER_NAME/.cache
Environment=PATH=$TALOS_ROOT/cognitive_plane/venv/bin:/home/$USER_NAME/rocm-native/bin:/home/$USER_NAME/rocm-native/llvm/bin:/usr/local/bin:/usr/bin:/bin:/opt/rocm/bin
# [FIX: JIT COMPILER HARDWARE TARGET] Explicitly define the ROCm path and target architecture
# for Strix Halo so the JIT compiler builds a valid device kernel image.
Environment=ROCM_PATH=/home/$USER_NAME/rocm-native
Environment=CMAKE_PREFIX_PATH=/home/$USER_NAME/rocm-native
Environment=PYTORCH_ROCM_ARCH=gfx1151
# [FIX: GHOST MASQUERADE ALIGNMENT] Matches deploy_halo.sh to prevent MIOpen fractures
# [Phase 8B Retired] Environment=HSA_OVERRIDE_GFX_VERSION=11.5.1
Environment=HIP_VISIBLE_DEVICES=0
Environment=HSA_XNACK=1
Environment=HSA_ENABLE_SDMA=0
# [Phase 8B Retired] Environment=HIP_HOST_COHERENT=1
Environment=PYTORCH_HIP_ALLOC_CONF=garbage_collection_threshold:0.8,max_split_size_mb:512

# [FIX: SYSTEMD ENVIRONMENT ISOLATION]
# Injecting the exact ROCm paths and runtime flags from activate_talos.sh
# Ensure the path is explicitly resolved to the home directory of the Architect
Environment=LD_LIBRARY_PATH=$TORCH_LIB:/home/$USER_NAME/rocm-native/lib:/home/$USER_NAME/rocm-native/llvm/lib:/usr/lib64:/usr/lib64/rocm/lib:/usr/local/lib
Environment=HIPBLASLT_DISABLE=1
Environment=GPU_MAX_HW_QUEUES=4
Environment=HSA_ENABLE_INTERRUPT=0
Environment=AMDR_WAVEFRONT_SIZE=32
Environment=PYTHON_GIL=0
Environment=PYTHONFAULTHANDLER=1
# [FIX: THE BUFFER TRAP] Forces Python to stream stdout directly to the journal without 8KB block-buffering.
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=multi-user.target
EOF

echo "[-] Reloading Daemon..."
sudo systemctl daemon-reload
sudo systemctl enable talos-brainstem.service
sudo systemctl enable talos-omni.service

echo "[+] SUCCESS: talos-brainstem.service and talos-omni.service registered and enabled."
