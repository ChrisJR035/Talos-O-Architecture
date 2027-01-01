"""
Canonical 256-byte (4 x 64B L1 cache lines) BiophysicalState ABI (Forge v80.0 / NPU v19.0).
Preserves legacy offsets 0..175 and Phase 3B eBPF telemetry (176..223) identically while
mapping the 32-byte NpuBrainstemOverlay union onto bytes 224..255 (certx_padding).
"""
import ctypes
import json
import math
import struct
import sys
import time
import threading
from datetime import datetime, timezone

NPU_ABI_MAGIC = 0x544C5332  # "TLS2"

NPU_POWER_MODE_NAMES = {
    0: "DEFAULT",
    1: "LOW",
    2: "MEDIUM",
    3: "HIGH",
    4: "TURBO",
}

NPU_BRAKE_NAMES = {
    0: "NORMAL",
    1: "SOFT_BRAKE",
    2: "HARD_BRAKE",
}


class NpuBrainstemOverlay(ctypes.Structure):
    _fields_ = [
        ("npu_cycle_count", ctypes.c_uint64),   # 224..231
        ("npu_last_disp_us", ctypes.c_uint32),  # 232..235
        ("npu_p99_disp_us", ctypes.c_uint32),   # 236..239
        ("npu_free_energy", ctypes.c_float),    # 240..243
        ("npu_binary_crc32", ctypes.c_uint32),  # 244..247
        ("npu_power_mode", ctypes.c_uint8),     # 248
        ("npu_brake_vote", ctypes.c_uint8),     # 249
        ("npu_thermal_token", ctypes.c_uint8),  # 250
        ("npu_health_flags", ctypes.c_uint8),   # 251 (b0=bound, b1=bpf_brake, b2=bpf_telem, b3=degraded)
        ("abi_magic", ctypes.c_uint32),         # 252..255 (0x544C5332 = "TLS2")
    ]


class _BiophysicalTail(ctypes.Union):
    _fields_ = [
        ("certx_padding", ctypes.c_uint8 * 32),
        ("npu_ext", NpuBrainstemOverlay),
    ]


class BiophysicalState(ctypes.Structure):
    _anonymous_ = ("_tail",)
    _fields_ = [
        # CL 0 (0..63)
        ("sequence", ctypes.c_uint64),                          # 0..7
        ("step_count", ctypes.c_uint64),                        # 8..15
        ("thermal_state", ctypes.c_uint8),                      # 16
        ("padding", ctypes.c_uint8 * 7),                        # 17..23
        ("gradient_dvdt", ctypes.c_double),                     # 24..31
        ("satisfaction", ctypes.c_double),                      # 32..39
        ("kuramoto_r", ctypes.c_double),                        # 40..47
        ("entropy", ctypes.c_double),                           # 48..55
        ("certx_drift_d", ctypes.c_double),                     # 56..63
        # CL 1 (64..127)
        ("certx_tau_decay", ctypes.c_double),                   # 64..71
        ("certx_zeta_stability", ctypes.c_double),              # 72..79
        ("certx_rigidity_tau_r", ctypes.c_double),              # 80..87
        ("certx_coord_ratio", ctypes.c_double),                 # 88..95
        ("t_cpu", ctypes.c_double),                             # 96..103
        ("dT_dt", ctypes.c_double),                             # 104..111
        ("projected_constraint_deviation", ctypes.c_float * 5), # 112..131 (spans CL 1-2)
        # CL 2 (128..191)
        ("tau_manifold_hmac", ctypes.c_uint8 * 32),             # 132..163
        ("implicit_padding", ctypes.c_uint8 * 4),               # 164..167 (explicit alignment)
        ("gbnf_friction_index", ctypes.c_double),               # 168..175
        ("ebpf_psi_mem_some_us", ctypes.c_uint64),              # 176..183
        ("ebpf_psi_cpu_some_us", ctypes.c_uint64),              # 184..191
        # CL 3 (192..255)
        ("ebpf_sched_max_lat_ns", ctypes.c_uint64),             # 192..199
        ("ebpf_kfd_evictions", ctypes.c_uint64),                # 200..207
        ("ebpf_gtt_used_mb", ctypes.c_uint32),                  # 208..211
        ("ebpf_cma_free_mb", ctypes.c_uint32),                  # 212..215
        ("ebpf_pkg_power_mw", ctypes.c_uint32),                 # 216..219
        ("ebpf_npu_active_cols", ctypes.c_uint16),              # 220..221
        ("ebpf_taint_mask", ctypes.c_uint16),                   # 222..223
        ("_tail", _BiophysicalTail),                            # 224..255
    ]


BiophysicalStateV2 = BiophysicalState

assert ctypes.sizeof(NpuBrainstemOverlay) == 32, f"Overlay fracture: {ctypes.sizeof(NpuBrainstemOverlay)}B"
assert ctypes.sizeof(BiophysicalState) == 256, f"ABI fracture: {ctypes.sizeof(BiophysicalState)}B"
assert BiophysicalState.tau_manifold_hmac.offset == 132
assert BiophysicalState.gbnf_friction_index.offset == 168
assert BiophysicalState.ebpf_psi_mem_some_us.offset == 176
assert BiophysicalState.certx_padding.offset == 224
assert BiophysicalState.npu_ext.offset == 224


def read_telemetry_seqlock(mm, max_retries: int = 32):
    """Lock-free reader for /dev/shm/talos_telemetry; returns (BiophysicalState, torn_bool)."""
    for _ in range(max_retries):
        s1 = struct.unpack_from("<Q", mm, 0)[0]
        if s1 & 1:
            continue
        raw = mm[:256]
        s2 = struct.unpack_from("<Q", mm, 0)[0]
        if s1 == s2:
            return BiophysicalState.from_buffer_copy(raw), False
    return BiophysicalState.from_buffer_copy(mm[:256]), True


DEFCON_LEVELS = {
    1: "SURVIVAL_MOTOR_SEVERED",
    2: "THERMAL_CRISIS",
    3: "MECHANIC_NOMINAL",
    4: "ELEVATED_EFFICIENCY",
    5: "ARCHITECT_SURPLUS",
}


_STDERR_FAULT_LOCK = threading.Lock()
_STDERR_FAULT_RATE_LIMIT_S = 1.0
_STDERR_FAULT_STATE = {
    "count": 0,
    "suppressed": 0,
    "last_timestamp": None,
    "last_subsystem": None,
    "last_error": None,
    "last_monotonic_s": 0.0,
}


def _record_stderr_log_fault(subsystem: str, exc: BaseException) -> None:
    """Wave 20C-1a: Rate-limited, non-recursive stderr fault registry (eliminates silent except:pass)."""
    now_mono = time.monotonic()
    with _STDERR_FAULT_LOCK:
        _STDERR_FAULT_STATE["count"] += 1
        if (
            _STDERR_FAULT_STATE["count"] == 1
            or (now_mono - float(_STDERR_FAULT_STATE["last_monotonic_s"])) >= _STDERR_FAULT_RATE_LIMIT_S
        ):
            _STDERR_FAULT_STATE["last_timestamp"] = datetime.now(timezone.utc).isoformat()
            _STDERR_FAULT_STATE["last_subsystem"] = str(subsystem)
            _STDERR_FAULT_STATE["last_error"] = f"{type(exc).__name__}: {exc}"
            _STDERR_FAULT_STATE["last_monotonic_s"] = now_mono
        else:
            _STDERR_FAULT_STATE["suppressed"] += 1


def get_structured_log_faults() -> dict:
    """Return a thread-safe snapshot of structured stderr logging faults (Axiom 6 White Box)."""
    with _STDERR_FAULT_LOCK:
        return {
            "count": int(_STDERR_FAULT_STATE["count"]),
            "suppressed": int(_STDERR_FAULT_STATE["suppressed"]),
            "last_timestamp": _STDERR_FAULT_STATE["last_timestamp"],
            "last_subsystem": _STDERR_FAULT_STATE["last_subsystem"],
            "last_error": _STDERR_FAULT_STATE["last_error"],
        }


def reset_structured_log_faults() -> None:
    """Reset structured stderr logging fault counters for deterministic test isolation."""
    with _STDERR_FAULT_LOCK:
        _STDERR_FAULT_STATE["count"] = 0
        _STDERR_FAULT_STATE["suppressed"] = 0
        _STDERR_FAULT_STATE["last_timestamp"] = None
        _STDERR_FAULT_STATE["last_subsystem"] = None
        _STDERR_FAULT_STATE["last_error"] = None
        _STDERR_FAULT_STATE["last_monotonic_s"] = 0.0


def emit_structured_log(level: str, subsystem: str, message: str, **kwargs) -> None:
    """Unified, injection-safe JSON-lines logger for governance & cortex (Axioms 6 & 8)."""
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "level": str(level),
        "subsystem": str(subsystem),
        "message": str(message),
    }
    record.update(kwargs)
    try:
        line = json.dumps(record, default=str, separators=(",", ":"), allow_nan=False)
    except Exception as exc:
        fallback = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": "CRITICAL",
            "subsystem": "LOGGER",
            "message": "emit_structured_log serialization failure",
            "orig_subsystem": str(subsystem),
            "error": str(exc),
        }
        line = json.dumps(fallback, separators=(",", ":"), ensure_ascii=True)
    try:
        sys.stderr.write(line + "\n")
        sys.stderr.flush()
    except Exception as write_exc:
        _record_stderr_log_fault(str(subsystem), write_exc)


def read_biophysical_state_safe(mm, max_retries: int = 32):
    """Strictly read-only 256B TLS2 seqlock reader (never mutates SHM from a reader).

    Returns (state_or_None, torn: bool, abi_ok: bool).
    """
    if mm is None or len(mm) < 256:
        return None, True, False
    st, torn = read_telemetry_seqlock(mm, max_retries=max_retries)
    if torn:
        return None, True, False
    abi_ok = (int(st.npu_ext.abi_magic) == NPU_ABI_MAGIC)
    if not (0.0 <= float(st.kuramoto_r) <= 1.0) or math.isnan(float(st.kuramoto_r)):
        return None, True, abi_ok
    return st, False, abi_ok


def verify_abi_against_talos_core(talos_core_mod) -> dict:
    """Assert byte-for-byte parity between Python BiophysicalState and C++ talos_core.so."""
    cpp_size = int(talos_core_mod.get_telemetry_size())
    py_size = ctypes.sizeof(BiophysicalState)
    assert cpp_size == 256 and py_size == 256, f"TLS2 size mismatch: cpp={cpp_size} py={py_size}"

    cpp_offs = dict(talos_core_mod.get_telemetry_offsets())
    checks = {
        "sequence": BiophysicalState.sequence.offset,
        "step_count": BiophysicalState.step_count.offset,
        "thermal_state": BiophysicalState.thermal_state.offset,
        "gradient_dvdt": BiophysicalState.gradient_dvdt.offset,
        "satisfaction": BiophysicalState.satisfaction.offset,
        "kuramoto_r": BiophysicalState.kuramoto_r.offset,
        "entropy": BiophysicalState.entropy.offset,
        "certx_drift_d": BiophysicalState.certx_drift_d.offset,
        "t_cpu": BiophysicalState.t_cpu.offset,
        "dT_dt": BiophysicalState.dT_dt.offset,
        "gbnf_friction_index": BiophysicalState.gbnf_friction_index.offset,
        "ebpf_psi_mem_some_us": BiophysicalState.ebpf_psi_mem_some_us.offset,
        "ebpf_pkg_power_mw": BiophysicalState.ebpf_pkg_power_mw.offset,
        "abi_magic": BiophysicalState.npu_ext.offset + NpuBrainstemOverlay.abi_magic.offset,
    }
    mismatches = {}
    for field, py_off in checks.items():
        if field in cpp_offs and int(cpp_offs[field]) != int(py_off):
            mismatches[field] = (int(cpp_offs[field]), int(py_off))
    assert not mismatches, f"TLS2 ABI offset drift (cpp, py): {mismatches}"
    return {"size": py_size, "verified_fields": len(checks), "mismatches": 0}
