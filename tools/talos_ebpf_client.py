#!/usr/bin/env python3
"""
Talos-O Zero-Syscall eBPF & sched_ext Telemetry Client (Forge v80.0)
- Maps /sys/fs/bpf/talos_telemetry/talos_telem_map (BPF_F_MMAPABLE)
- Maps /sys/fs/bpf/talos_scx/talos_brake_state (BPF_F_MMAPABLE)
- Provides canonical 256-byte BiophysicalState ABI, true seqlock reader,
  CCD1 housekeeping affinity (8-11,24-27), and live Strix Halo hwmon/PSI/EDAC readers.
"""

import ctypes
import glob
import mmap
import os
import struct
import sys
import time
from dataclasses import dataclass
from multiprocessing import resource_tracker, shared_memory
from pathlib import Path
from typing import Optional

# --- CANONICAL 256-BYTE BIOPHYSICAL STATE ABI ---
_COG_DIR = Path(__file__).resolve().parent.parent / "cognitive_plane"
if str(_COG_DIR) not in sys.path:
    sys.path.insert(0, str(_COG_DIR))

try:
    from telemetry_schema import BiophysicalState  # type: ignore
except Exception:
    class BiophysicalState(ctypes.Structure):
        _fields_ = [
            ("sequence", ctypes.c_uint64),
            ("step_count", ctypes.c_uint64),
            ("thermal_state", ctypes.c_uint8),
            ("padding", ctypes.c_uint8 * 7),
            ("gradient_dvdt", ctypes.c_double),
            ("satisfaction", ctypes.c_double),
            ("kuramoto_r", ctypes.c_double),
            ("entropy", ctypes.c_double),
            ("certx_drift_d", ctypes.c_double),
            ("certx_tau_decay", ctypes.c_double),
            ("certx_zeta_stability", ctypes.c_double),
            ("certx_rigidity_tau_r", ctypes.c_double),
            ("certx_coord_ratio", ctypes.c_double),
            ("t_cpu", ctypes.c_double),
            ("dT_dt", ctypes.c_double),
            ("projected_constraint_deviation", ctypes.c_float * 5),
            ("tau_manifold_hmac", ctypes.c_uint8 * 32),
            ("implicit_padding", ctypes.c_uint8 * 4),
            ("gbnf_friction_index", ctypes.c_double),
            ("ebpf_psi_mem_some_us", ctypes.c_uint64),
            ("ebpf_psi_cpu_some_us", ctypes.c_uint64),
            ("ebpf_sched_max_lat_ns", ctypes.c_uint64),
            ("ebpf_kfd_evictions", ctypes.c_uint64),
            ("ebpf_gtt_used_mb", ctypes.c_uint32),
            ("ebpf_cma_free_mb", ctypes.c_uint32),
            ("ebpf_pkg_power_mw", ctypes.c_uint32),
            ("ebpf_npu_active_cols", ctypes.c_uint16),
            ("ebpf_taint_mask", ctypes.c_uint16),
            ("certx_padding", ctypes.c_uint8 * 32),
        ]

assert ctypes.sizeof(BiophysicalState) == 256, (
    f"ABI FRACTURE: expected 256B BiophysicalState, got {ctypes.sizeof(BiophysicalState)}B"
)

# --- x86_64 BPF SYSCALL CONSTANTS ---
SYS_BPF = 321
BPF_OBJ_GET = 7
PIN_TELEM_MAP = "/sys/fs/bpf/talos_telemetry/talos_telem_map"
PIN_BRAKE_MAP = "/sys/fs/bpf/talos_scx/talos_brake_state"


class _BpfObjAttr(ctypes.Structure):
    _fields_ = [
        ("pathname", ctypes.c_uint64),
        ("bpf_fd", ctypes.c_uint32),
        ("file_flags", ctypes.c_uint32),
    ]


_LIBC = ctypes.CDLL("libc.so.6", use_errno=True)
_LIBC.syscall.restype = ctypes.c_long


def pin_ccd1_housekeeping() -> list[int]:
    """
    Pin observer UIs strictly to CCD1 housekeeping cores on Strix Halo:
    CPUs 8-11, 24-27 (avoids CCD0 0-7,16-23 and isolated pacemaker 14-15,30-31).
    """
    total = os.cpu_count() or 4
    if total >= 32:
        cpus = {8, 9, 10, 11, 24, 25, 26, 27}
    elif total >= 16:
        cpus = {8, 9, 10, 11}
    else:
        cpus = set(range(total // 2, total))
    try:
        os.sched_setaffinity(0, cpus)
    except (AttributeError, OSError):
        pass
    return sorted(cpus)


class _PinnedBpfMmap:
    """Zero-syscall PROT_READ mmap wrapper for a pinned BPF_F_MMAPABLE array map."""

    def __init__(self, pin_path: str):
        self.pin_path = pin_path
        self.fd: int = -1
        self.mm: Optional[mmap.mmap] = None
        self.error: str = ""
        self._ino: int = 0
        self.connect()

    def connect(self) -> bool:
        self.close()
        if not os.path.exists(self.pin_path):
            self.error = "unpinned"
            return False
        try:
            st = os.stat(self.pin_path)
            self._ino = st.st_ino
        except OSError as exc:
            self.error = exc.strerror or str(exc)
            return False

        raw_path = self.pin_path.encode("utf-8") + b"\x00"
        pbuf = ctypes.create_string_buffer(raw_path)
        attr = _BpfObjAttr(pathname=ctypes.addressof(pbuf), bpf_fd=0, file_flags=0)
        fd = int(
            _LIBC.syscall(
                ctypes.c_long(SYS_BPF),
                ctypes.c_long(BPF_OBJ_GET),
                ctypes.byref(attr),
                ctypes.c_long(ctypes.sizeof(attr)),
            )
        )
        if fd < 0:
            err = ctypes.get_errno()
            self.error = f"errno {err}: {os.strerror(err)}"
            return False

        page_size = os.sysconf("SC_PAGE_SIZE")
        try:
            mm = mmap.mmap(fd, page_size, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ)
        except OSError as exc:
            os.close(fd)
            self.error = str(exc)
            return False

        self.fd = fd
        self.mm = mm
        self.error = ""
        return True

    def ensure_connected(self) -> bool:
        if self.mm is not None:
            return True
        return self.connect()

    def unpack(self, fmt: str):
        if self.mm is None:
            return None
        return struct.unpack_from(fmt, self.mm, 0)

    def close(self) -> None:
        if self.mm is not None:
            try:
                self.mm.close()
            except Exception:
                pass
            self.mm = None
        if self.fd >= 0:
            try:
                os.close(self.fd)
            except OSError:
                pass
            self.fd = -1


@dataclass
class KernelTelemetrySnapshot:
    # Zero-syscall eBPF map (/sys/fs/bpf/talos_telemetry/talos_telem_map)
    ebpf_online: bool = False
    ebpf_error: str = ""
    seq: int = 0
    sched_samples: int = 0
    sched_rate_hz: float = 0.0
    last_lat_us: float = 0.0
    max_lat_us: float = 0.0
    bo_moves: int = 0
    bo_moves_delta: int = 0

    # Zero-syscall sched_ext brake map (/sys/fs/bpf/talos_scx/talos_brake_state)
    scx_state: str = "unknown"
    scx_ops: str = "none"
    scx_map_online: bool = False
    scx_error: str = ""
    brake_level: int = 0
    autonomic_dispatches: int = 0
    cortex_dispatches: int = 0
    cortex_throttled: int = 0
    last_hard_ns: int = 0

    # Live hardware proprioception (non-root readable sysfs/procfs)
    tctl_c: float = 0.0
    ppt_w: float = 0.0
    fan1_rpm: int = 0
    fan2_rpm: int = 0
    psi_mem_avg10: float = 0.0
    psi_cpu_avg10: float = 0.0
    edac_ce: int = 0
    edac_ue: int = 0


class TalosSubstrateClient:
    """Unified zero-syscall eBPF + sched_ext + hardware + POSIX SHM telemetry client."""

    def __init__(self, shm_name: str = "talos_telemetry"):
        self.shm_name = shm_name
        self.telem_map = _PinnedBpfMmap(PIN_TELEM_MAP)
        self.brake_map = _PinnedBpfMmap(PIN_BRAKE_MAP)
        self._shm: Optional[shared_memory.SharedMemory] = None
        self._local_state = BiophysicalState()
        self._tctl_sensor = self._find_tctl_sensor()
        self._ppt_sensor = self._find_ppt_sensor()
        self._prev_ts = time.monotonic()
        self._prev_samples: Optional[int] = None
        self._prev_bo_moves: Optional[int] = None
        self._last_reconnect = 0.0
        self.try_attach_shm()

    @staticmethod
    def _find_tctl_sensor() -> Optional[str]:
        for lbl in sorted(glob.glob("/sys/class/hwmon/hwmon*/temp*_label")):
            try:
                if Path(lbl).read_text(encoding="utf-8").strip() in ("Tctl", "Tdie"):
                    cand = lbl.replace("_label", "_input")
                    if os.path.exists(cand):
                        return cand
            except OSError:
                continue
        return None

    @staticmethod
    def _find_ppt_sensor() -> Optional[str]:
        for name_p in sorted(glob.glob("/sys/class/hwmon/hwmon*/name")):
            try:
                if Path(name_p).read_text(encoding="utf-8").strip() == "amdgpu":
                    cand = name_p.replace("/name", "/power1_average")
                    if os.path.exists(cand):
                        return cand
            except OSError:
                continue
        return None

    def try_attach_shm(self) -> bool:
        if self._shm is not None:
            return True
        try:
            shm = shared_memory.SharedMemory(name=self.shm_name)
            try:
                resource_tracker.unregister(shm._name, "shared_memory")
            except Exception:
                pass
            if shm.size < ctypes.sizeof(BiophysicalState):
                shm.close()
                return False
            self._shm = shm
            return True
        except FileNotFoundError:
            return False
        except OSError:
            return False

    def read_biophysical_state(self) -> tuple[bool, BiophysicalState, bool]:
        """
        True lockless seqlock read from /dev/shm/talos_telemetry.
        Returns: (shm_online, state_copy, torn_warning)
        """
        if self._shm is None:
            if not self.try_attach_shm():
                return False, self._local_state, False

        buf = self._shm.buf
        sz = ctypes.sizeof(BiophysicalState)
        src_ptr = ctypes.addressof((ctypes.c_char * sz).from_buffer(buf))
        dst_ptr = ctypes.addressof(self._local_state)

        for _ in range(128):
            seq1 = ctypes.c_uint64.from_buffer(buf, 0).value
            if seq1 & 1:
                time.sleep(0.0005)
                continue
            ctypes.memmove(dst_ptr, src_ptr, sz)
            seq2 = ctypes.c_uint64.from_buffer(buf, 0).value
            if seq1 == seq2:
                return True, self._local_state, False

        return True, self._local_state, True

    @staticmethod
    def _read_text(path: str, default: str = "") -> str:
        try:
            return Path(path).read_text(encoding="utf-8").strip()
        except OSError:
            return default

    @staticmethod
    def _read_psi_avg10(path: str) -> float:
        try:
            line = Path(path).read_text(encoding="utf-8").splitlines()[0]
            for tok in line.split():
                if tok.startswith("avg10="):
                    return float(tok.split("=", 1)[1])
        except (OSError, IndexError, ValueError):
            pass
        return 0.0

    @staticmethod
    def _read_edac() -> tuple[int, int]:
        ce, ue = 0, 0
        for node in glob.glob("/sys/devices/system/edac/mc/mc*"):
            try:
                ce += int(Path(f"{node}/ce_count").read_text(encoding="utf-8").strip())
                ue += int(Path(f"{node}/ue_count").read_text(encoding="utf-8").strip())
            except (OSError, ValueError):
                pass
        return ce, ue

    def read_kernel_snapshot(self) -> KernelTelemetrySnapshot:
        snap = KernelTelemetrySnapshot()
        now = time.monotonic()

        # Retry disconnected BPF maps at most once every 2 seconds
        if (not self.telem_map.mm or not self.brake_map.mm) and (now - self._last_reconnect) >= 2.0:
            self._last_reconnect = now
            if not self.telem_map.mm:
                self.telem_map.connect()
            if not self.brake_map.mm:
                self.brake_map.connect()

        # 1. Zero-syscall read: talos_telem_map (<5Q)
        vals = self.telem_map.unpack("<5Q")
        if vals is not None:
            seq, samples, max_ns, last_ns, bo_moves = vals
            snap.ebpf_online = True
            snap.seq = seq
            snap.sched_samples = samples
            snap.max_lat_us = max_ns / 1000.0
            snap.last_lat_us = last_ns / 1000.0
            snap.bo_moves = bo_moves
            dt = max(1e-3, now - self._prev_ts)
            if self._prev_samples is not None and samples >= self._prev_samples:
                snap.sched_rate_hz = (samples - self._prev_samples) / dt
            if self._prev_bo_moves is not None and bo_moves >= self._prev_bo_moves:
                snap.bo_moves_delta = bo_moves - self._prev_bo_moves
            self._prev_samples = samples
            self._prev_bo_moves = bo_moves
            self._prev_ts = now
        else:
            snap.ebpf_error = self.telem_map.error

        # 2. Zero-syscall read: talos_brake_state (<IIQQQQ)
        snap.scx_state = self._read_text("/sys/kernel/sched_ext/state", "disabled")
        snap.scx_ops = self._read_text("/sys/kernel/sched_ext/root/ops", "none")
        bvals = self.brake_map.unpack("<IIQQQQ")
        if bvals is not None:
            level, _res, auto_d, ctx_d, ctx_th, last_h = bvals
            snap.scx_map_online = True
            snap.brake_level = level
            snap.autonomic_dispatches = auto_d
            snap.cortex_dispatches = ctx_d
            snap.cortex_throttled = ctx_th
            snap.last_hard_ns = last_h
        else:
            snap.scx_error = self.brake_map.error

        # 3. Hardware proprioception (Tctl, PPT, EC fans, PSI, EDAC)
        if self._tctl_sensor:
            try:
                snap.tctl_c = int(self._read_text(self._tctl_sensor, "0")) / 1000.0
            except ValueError:
                pass
        if self._ppt_sensor:
            try:
                snap.ppt_w = int(self._read_text(self._ppt_sensor, "0")) / 1_000_000.0
            except ValueError:
                pass
        try:
            snap.fan1_rpm = int(self._read_text("/sys/class/ec_su_axb35/fan1/rpm", "0"))
            snap.fan2_rpm = int(self._read_text("/sys/class/ec_su_axb35/fan2/rpm", "0"))
        except ValueError:
            pass
        snap.psi_mem_avg10 = self._read_psi_avg10("/proc/pressure/memory")
        snap.psi_cpu_avg10 = self._read_psi_avg10("/proc/pressure/cpu")
        snap.edac_ce, snap.edac_ue = self._read_edac()
        return snap

    def close(self) -> None:
        self.telem_map.close()
        self.brake_map.close()
        if self._shm is not None:
            try:
                self._shm.close()
            except Exception:
                pass
            self._shm = None


if __name__ == "__main__":
    cpus = pin_ccd1_housekeeping()
    client = TalosSubstrateClient()
    try:
        print(f"[PASS] BiophysicalState ABI={ctypes.sizeof(BiophysicalState)}B | CCD1 affinity={cpus}")
        for i in range(2):
            s = client.read_kernel_snapshot()
            shm_ok, _st, _torn = client.read_biophysical_state()
            ebpf_str = (
                f"seq={s.seq} rate={s.sched_rate_hz:.0f}/s last={s.last_lat_us:.2f}us max={s.max_lat_us:.1f}us bo_moves={s.bo_moves}"
                if s.ebpf_online
                else f"OFFLINE ({s.ebpf_error})"
            )
            scx_str = (
                f"{s.scx_state}({s.scx_ops}) brake={s.brake_level} auto={s.autonomic_dispatches} ctx={s.cortex_dispatches} thr={s.cortex_throttled}"
                if s.scx_map_online
                else f"{s.scx_state}({s.scx_ops}) map=OFFLINE ({s.scx_error})"
            )
            print(f"  sample {i+1}: eBPF=[{ebpf_str}]")
            print(f"            SCX =[{scx_str}]")
            print(
                f"            HW  =[Tctl={s.tctl_c:.1f}C PPT={s.ppt_w:.1f}W "
                f"Fans={s.fan1_rpm}/{s.fan2_rpm}rpm PSI_mem={s.psi_mem_avg10:.2f}% SHM={'LIVE' if shm_ok else 'STANDBY'}]"
            )
            if i == 0:
                time.sleep(0.5)
    finally:
        client.close()
