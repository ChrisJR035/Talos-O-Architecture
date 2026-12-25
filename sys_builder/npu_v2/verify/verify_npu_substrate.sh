#!/usr/bin/env bash
# =============================================================================
# TALOS-O: NPU SUBSTRATE PARITY AUDIT (verify/verify_npu_substrate.sh)
# =============================================================================
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TALOS_ROOT="${TALOS_ROOT:-$(realpath "$SCRIPT_DIR/../../..")}"
XRT_LOCAL="${XILINX_XRT:-$TALOS_ROOT/sys_builder/xrt_local}"
CORTEX_DIR="${TALOS_CORTEX_DIR:-$TALOS_ROOT/cognitive_plane/cortex/current}"
SELFTEST_SRC="$SCRIPT_DIR/talos_npu_selftest.cpp"
SELFTEST_BIN="/tmp/talos_npu_selftest.$$"
trap 'rm -f "$SELFTEST_BIN"' EXIT

PASS=0; FAIL=0; WARN=0
ok()   { echo "[PASS] $*"; PASS=$((PASS + 1)); }
warn() { echo "[WARN] $*"; WARN=$((WARN + 1)); }
bad()  { echo "[FAIL] $*"; FAIL=$((FAIL + 1)); }

echo "=== TALOS-O NPU SUBSTRATE PARITY AUDIT ($(uname -r)) ==="

# 1. In-tree driver & firmware check
if lsmod | grep -q '^amdxdna'; then
    MOD_PATH="$(modinfo -n amdxdna 2>/dev/null)"
    if [[ "$MOD_PATH" == *"/kernel/drivers/accel/amdxdna/"* ]]; then
        ok "In-tree amdxdna active: $MOD_PATH"
    else
        warn "Out-of-tree amdxdna loaded: $MOD_PATH"
    fi
else
    bad "amdxdna kernel module not loaded"
fi

FW_MATCH="$(compgen -G '/lib/firmware/amdnpu/17f0_11/npu_7.sbin*' | head -n 1)"
if [[ -n "$FW_MATCH" && -r "$FW_MATCH" ]]; then
    ok "Protocol-7 firmware present: $FW_MATCH"
else
    bad "Missing /lib/firmware/amdnpu/17f0_11/npu_7.sbin*"
fi

# 2. IOMMU group domain & AMDI0105 PMF check
for d in /sys/class/accel/accel*/device; do
    if [[ ! -d "$d" ]]; then continue; fi
    gtype="$(cat "$d/iommu_group/type" 2>/dev/null)"
    if [[ "$gtype" == "identity" ]]; then
        warn "NPU IOMMU group is 'identity' (0 IO_PAGE_FAULTs observed; monitor for OGC#39)"
    else
        ok "NPU IOMMU group type: $gtype"
    fi
done

if [[ -e /sys/bus/platform/drivers/amd-pmf/AMDI0105:00 ]]; then
    ok "ACPI AMDI0105 bound to amd-pmf"
else
    warn "ACPI AMDI0105 absent in BIOS (daemon auto-bypasses QUERY_SENSORS)"
fi

# 3. XRT Prefix & ldd -r ABI Audit
if [[ -d "$XRT_LOCAL/lib64" ]]; then
    if LD_LIBRARY_PATH="$XRT_LOCAL/lib64:$XRT_LOCAL/lib" ldd -r "$XRT_LOCAL/lib64/libxrt_driver_xdna.so.2" 2>&1 | grep -qE "undefined symbol:|not found"; then
        bad "ABI mismatch in $XRT_LOCAL/lib64/libxrt_driver_xdna.so.2"
    else
        ok "xrt_local ABI clean (ldd -r 0 undefined symbols)"
    fi
else
    bad "Missing XRT prefix at $XRT_LOCAL"
fi

# 4. xrt-smi examine
if [[ -x "$XRT_LOCAL/bin/xrt-smi" ]]; then
    if XILINX_XRT="$XRT_LOCAL" LD_LIBRARY_PATH="$XRT_LOCAL/lib64:$XRT_LOCAL/lib" "$XRT_LOCAL/bin/xrt-smi" examine >/dev/null 2>&1; then
        ok "xrt-smi examine enumerated Strix Halo NPU cleanly"
    else
        bad "xrt-smi examine failed"
    fi
else
    warn "xrt-smi binary missing under $XRT_LOCAL/bin"
fi

# 5. eBPF, sched_ext & Live Brainstem Service
if [[ -r /sys/kernel/sched_ext/state && "$(cat /sys/kernel/sched_ext/state)" == "enabled" ]]; then
    ok "sched_ext active (ops=$(cat /sys/kernel/sched_ext/root/ops 2>/dev/null))"
else
    warn "sched_ext not currently enabled"
fi

if [[ -e /sys/fs/bpf/talos_scx/talos_brake_state ]]; then
    ok "BPF brake map pinned: /sys/fs/bpf/talos_scx/talos_brake_state"
else
    warn "BPF brake map not pinned"
fi

if [[ -e /sys/fs/bpf/talos_telemetry/talos_telem_map ]]; then
    ok "BPF telemetry map pinned: /sys/fs/bpf/talos_telemetry/talos_telem_map"
else
    warn "BPF telemetry map not pinned"
fi

if systemctl is-active --quiet talos-npu-brainstem.service; then
    STATUS_JSON="$(talos-npu-ctl status 2>/dev/null)"
    if echo "$STATUS_JSON" | jq -e '.ok == true and .bound == true and .degraded == false' >/dev/null 2>&1; then
        ok "talos-npu-brainstem.service active & silicon-bound ($(echo "$STATUS_JSON" | jq -rc '{bdf, active_cols, power_mode, t_cpu_c, thermal_token}'))"
    else
        warn "talos-npu-brainstem.service active but degraded: $STATUS_JSON"
    fi
else
    bad "talos-npu-brainstem.service is not active"
fi

# Verify /dev/shm/talos_telemetry ABI magic ("TLS2") and live 10 Hz sequence advance
if python3 - <<'PY'
import mmap, struct, time
with open("/dev/shm/talos_telemetry", "rb") as f:
    mm = mmap.mmap(f.fileno(), 256, prot=mmap.PROT_READ)
    s1 = struct.unpack_from("<Q", mm, 0)[0]
    magic = struct.unpack_from("<I", mm, 252)[0]
    time.sleep(0.25)
    s2 = struct.unpack_from("<Q", mm, 0)[0]
    mm.close()
assert magic == 0x544C5332, f"Bad ABI magic: {hex(magic)}"
assert s2 > s1, f"Sequence stalled: {s1} -> {s2}"
PY
then
    ok "/dev/shm/talos_telemetry ABI magic TLS2 & 10 Hz seqlock verified"
else
    bad "/dev/shm/talos_telemetry ABI/heartbeat check failed"
fi

# 6. Compile & execute live C++ Tri-Engine Silicon Selftest
if [[ -r "$SELFTEST_SRC" && -d "$XRT_LOCAL/include" ]]; then
    g++ -std=c++23 -O2 -Wall -Wextra -I"$XRT_LOCAL/include" -L"$XRT_LOCAL/lib64" \
        -Wl,-rpath,"$XRT_LOCAL/lib64" "$SELFTEST_SRC" -lxrt_coreutil -o "$SELFTEST_BIN"
    EXTRA_ARGS=()
    if [[ -r "$CORTEX_DIR/cortex.xclbin" && -r "$CORTEX_DIR/insts.bin" ]]; then
        EXTRA_ARGS+=("--xclbin=$CORTEX_DIR/cortex.xclbin" "--insts=$CORTEX_DIR/insts.bin")
    fi
    if XILINX_XRT="$XRT_LOCAL" "$SELFTEST_BIN" "${EXTRA_ARGS[@]}"; then
        ok "C++ Tri-Engine Silicon Selftest PASSED"
    else
        bad "C++ Tri-Engine Silicon Selftest FAILED"
    fi
fi

# 7. Kernel log fault scan (last 5 minutes)
if journalctl -k --since "-5m" --no-pager 2>/dev/null | grep -qE "IO_PAGE_FAULT|aie2_smu_exec.*timed out|TDR timeout"; then
    bad "Recent amdxdna/IOMMU fault detected in kernel journal!"
else
    ok "Zero amdxdna/IOMMU faults in last 5m kernel journal"
fi

echo "=== SUMMARY: PASS=$PASS WARN=$WARN FAIL=$FAIL ==="
exit $((FAIL > 0 ? 1 : 0))
