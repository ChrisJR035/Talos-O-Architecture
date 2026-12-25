"""
Canonical 256-byte (4 x 64B L1 cache lines) BiophysicalState ABI (Forge v80.0 / NPU v19.0).
Preserves legacy offsets 0..175 and Phase 3B eBPF telemetry (176..223) identically while
mapping the 32-byte NpuBrainstemOverlay union onto bytes 224..255 (certx_padding).
"""
import ctypes
import struct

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
