"""
Talos-O Autonomic Hardware Abstraction Layer (BioIOS) — Phase 9 / Wave 11.
Grounded in AMD Strix Halo (Ryzen AI Max+ 395, Dual-CCD Zen 5, Radeon 8060S gfx1151,
XDNA 2 aie2p, 128 GiB LPDDR5X-8000 UMA, Linux 7.3 dmem cgroups, ec_su_axb35.ko).
"""
import glob
import json
import math
import os
import signal
import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np

_COGNITIVE_ROOT = str(Path(__file__).resolve().parent.parent)
if _COGNITIVE_ROOT not in sys.path:
    sys.path.insert(0, _COGNITIVE_ROOT)

try:
    from telemetry_schema import emit_structured_log as emit_log
except ImportError:
    from datetime import datetime, timezone

    def emit_log(level: str, subsystem: str, message: str, **kwargs) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": str(level),
            "subsystem": str(subsystem),
            "message": str(message),
        }
        record.update(kwargs)
        try:
            sys.stderr.write(json.dumps(record, default=str, separators=(",", ":"), allow_nan=False) + "\n")
            sys.stderr.flush()
        except Exception as _log_exc:
            emit_log._write_errors = getattr(emit_log, "_write_errors", 0) + 1
            emit_log._last_error = str(_log_exc)


class SystemState(Enum):
    NORMAL = 1
    THERMAL_THROTTLE = 2
    DEGRADED_SENSORS = 3
    EMERGENCY = 4
    DEGRADED_ACTUATORS = 5
    DEGRADED_POWER_TELEMETRY = 6
    SENSOR_BLIND = 7
    ACTUATOR_FAILED = 8
    SHUTDOWN_REQUESTED = 9
    POWER_LIMIT_UNAVAILABLE = 10
    EPP_ONLY_DEGRADED = 11
    HARD_BRAKE_ACTIVE = 12
    EMERGENCY_POWEROFF_REQUESTED = 13


class ActuationOutcome(Enum):
    """Tri-state hardware actuation contract (Matrix A08xV03)."""
    APPLIED = "APPLIED"
    DEGRADED_UNAVAILABLE = "DEGRADED_UNAVAILABLE"
    FAILED = "FAILED"


# --- UNIFIED SINGLE-SOURCE-OF-TRUTH HARDWARE PROFILE (Matrix A02xV00) ---
def load_hardware_profile() -> dict:
    default_profile = {
        "platform": "strix_halo_sff_120w",
        "cpu_target_c": 65.0,
        "cpu_soft_throttle_c": 75.0,
        "cpu_hard_kill_c": 95.0,
        "memory_soft_cap_c": 75.0,
        "memory_hard_kill_c": 95.0,
        "plateau_min_c": 45.0,
        "plateau_max_c": 60.0,
        "qnvm_decoherence_trigger_c": 75.0,
        "plateau_cycles_req": 100,
        "package_power_limit_uw": 120000000,
        "package_power_hard_kill_w": 150.0,
        "power_actuator_required": False,
        "epp_allowed_as_fallback": True,
        "dmem_soft_watermark_ratio": 0.85,
        "dmem_hard_watermark_ratio": 0.94,
    }
    profile_path = "/etc/talos/hardware_profile.json"
    if os.path.exists(profile_path):
        try:
            with open(profile_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, dict):
                    default_profile.update(loaded)
        except Exception as exc:
            emit_log("CRITICAL", "CERBERUS", "Failed to load /etc/talos/hardware_profile.json", error=str(exc))
    return default_profile


HARDWARE_PROFILE = load_hardware_profile()
TEMP_CPU_TARGET = float(HARDWARE_PROFILE.get("cpu_target_c", 65.0))
TEMP_CPU_MAX = float(HARDWARE_PROFILE.get("cpu_hard_kill_c", 95.0))
TEMP_MEM_CRIT = float(HARDWARE_PROFILE.get("memory_soft_cap_c", 75.0))

# ============================================================================
# 12D PARETO-FLOOR VIRTUE WEIGHT MATRICES (Matrix A07xV00, V02, V06, V07, V08)
# 0:Safety, 1:Efficiency, 2:Accuracy, 3:Robustness, 4:Adaptability,
# 5:Transparency, 6:Fairness, 7:Privacy, 8:Curiosity, 9:Creativity,
# 10:Empowerment, 11:Becoming
# Strictly positive floors across all 12 axes; Accuracy co-scales under crisis.
# ============================================================================
WAKING_WEIGHTS = np.array(
    [1.5, 1.5, 1.5, 1.2, 2.0, 1.2, 1.2, 1.5, 2.5, 1.5, 1.2, 2.0],
    dtype=np.float32,
)
CRISIS_WEIGHTS = np.array(
    [10.0, 8.0, 6.0, 10.0, 0.5, 2.0, 1.5, 3.0, 0.35, 0.5, 2.0, 0.6],
    dtype=np.float32,
)
VIRTUE_WEIGHT_MIN_FLOOR = 0.25


def _parse_cpu_list(spec: str) -> List[int]:
    cpus: List[int] = []
    for tok in spec.strip().split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            lo_s, hi_s = tok.split("-", 1)
            cpus.extend(range(int(lo_s), int(hi_s) + 1))
        else:
            cpus.append(int(tok))
    return cpus


def discover_zen5_ccd_topology() -> Dict[str, List[int]]:
    """Discover physical CCD0/CCD1 primary (non-SMT) cores from sysfs L3 clusters (A01xV03)."""
    l3_clusters: Dict[Tuple[int, ...], List[int]] = {}
    primary_threads = set()
    for cpu_dir in sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*")):
        base = os.path.basename(cpu_dir)
        try:
            cpu_id = int(base[3:])
        except ValueError:
            continue
        sib_path = os.path.join(cpu_dir, "topology", "thread_siblings_list")
        if os.path.exists(sib_path):
            try:
                sibs = sorted(_parse_cpu_list(Path(sib_path).read_text(encoding="utf-8")))
                if sibs:
                    primary_threads.add(sibs[0])
            except OSError:
                primary_threads.add(cpu_id)
        else:
            primary_threads.add(cpu_id)

        l3_path = os.path.join(cpu_dir, "cache", "index3", "shared_cpu_list")
        if os.path.exists(l3_path):
            try:
                cl = tuple(sorted(_parse_cpu_list(Path(l3_path).read_text(encoding="utf-8"))))
                if cl:
                    l3_clusters[cl] = list(cl)
            except OSError as exc:
                emit_log("WARNING", "CERBERUS_HW", "Skipped unreadable L3 cache topology node", path=l3_path, error=str(exc))

    ordered = sorted(l3_clusters.values(), key=lambda c: c[0])
    if len(ordered) >= 2:
        ccd0_prim = [c for c in ordered[0] if c in primary_threads] or ordered[0][:8]
        ccd1_prim = [c for c in ordered[1] if c in primary_threads] or ordered[1][:8]
        return {
            "ccd0_primary": ccd0_prim,
            "ccd1_primary": ccd1_prim,
            "ccd0_all": ordered[0],
            "ccd1_all": ordered[1],
            "num_ccds": len(ordered),
        }
    return {
        "ccd0_primary": list(range(0, 8)),
        "ccd1_primary": list(range(8, 16)),
        "ccd0_all": list(range(0, 8)),
        "ccd1_all": list(range(8, 16)),
        "num_ccds": 1,
    }


@dataclass
class SensorDescriptor:
    name: str
    sysfs_path: str
    units: str
    range_min: float
    range_max: float
    last_value: float = 0.0
    last_timestamp: float = 0.0
    failure_count: int = 0
    valid: bool = True


@dataclass
class ThermalSnapshot:
    cpu_temp_c: float
    cpu_temp_source: str
    memory_temp_c: float
    memory_temp_source: Literal["measured", "estimated", "unknown"]
    package_power_w: float
    sensor_valid: bool
    system_safe: bool
    state: SystemState
    kuramoto_r: float = 1.0
    lambda_modulator: float = 1.0
    orexin_budget: float = 1.0
    dT_dt: float = 0.0
    free_energy: float = 0.0
    virtue_weights: Optional[np.ndarray] = None
    gpu_temp_c: float = 0.0
    soc_temp_c: float = 0.0
    ipu_power_w: float = 0.0
    gfx_power_w: float = 0.0
    gfx_activity_pct: float = 0.0
    gfxclk_mhz: int = 0
    dmem_used_bytes: int = 0
    dmem_max_bytes: int = 0
    defcon_level: int = 3
    power_degraded: bool = False


@dataclass
class ActuatorResult:
    actuator_name: str
    requested_state: str
    applied_state: str
    success: bool
    outcome: ActuationOutcome = ActuationOutcome.APPLIED


class ThermalAEKF:
    """2-state [T_die, dT/dt] Adaptive Extended Kalman Filter with innovation-gated R_k (A08xV04)."""

    def __init__(self, init_temp: float = 45.0):
        self.x = np.array([float(init_temp), 0.0], dtype=np.float64)
        self.P = np.diag([1.0, 0.5])
        self.Q_base = np.diag([0.05, 0.25])
        self.R_base = 0.15
        self.last_t = time.monotonic()

    def update(self, raw_temp: float, package_power_w: float = 0.0, certx_drift: float = 0.0, dt: Optional[float] = None) -> Tuple[float, float]:
        now = time.monotonic()
        if dt is None:
            dt = max(0.001, min(5.0, now - self.last_t))
        else:
            dt = max(0.001, min(5.0, float(dt)))
        self.last_t = now

        # State transition with thermal drag decay on velocity
        decay = math.exp(-dt / 4.0)
        F = np.array([[1.0, dt], [0.0, decay]], dtype=np.float64)
        self.x = F @ self.x
        Q = self.Q_base * max(0.25, dt * (1.0 + abs(package_power_w) / 80.0))
        self.P = F @ self.P @ F.T + Q

        # Innovation-gated observation noise prevents diode-quantization blindness
        H = np.array([[1.0, 0.0]], dtype=np.float64)
        y = float(raw_temp) - float(self.x[0])
        S_nom = float((H @ self.P @ H.T)[0, 0]) + self.R_base
        nis = (y * y) / max(1e-6, S_nom)
        R_eff = self.R_base * (1.0 + min(8.0, max(0.0, nis - 4.0) * 0.25))
        if certx_drift > 0.5:
            R_eff *= 0.8  # Trust physical diode even more tightly under high drift

        S = float((H @ self.P @ H.T)[0, 0]) + R_eff
        K = (self.P @ H.T) / max(1e-9, S)
        self.x = self.x + (K.flatten() * y)
        self.x[1] = max(-20.0, min(20.0, float(self.x[1])))
        self.P = (np.eye(2) - K @ H) @ self.P
        return float(self.x[0]), float(self.x[1])

    def predict_spike(self, horizon_s: float = 1.5) -> float:
        h = max(0.1, min(5.0, float(horizon_s)))
        return float(self.x[0] + self.x[1] * h)


class RTIEstimator:
    """Recovery Time Inflation estimator with ignition grace and finite bounds."""

    def __init__(self, lambda_0: float = 1.0):
        self.t_os = 0.0005
        self.t_if_stall = 0.0002
        self.dt_baseline: Optional[float] = None
        self.calibration_samples: List[float] = []
        self.lambda_0 = lambda_0
        self.kappa = 0.015
        self.y_prev: Optional[float] = None
        self.is_forging = False
        self.ignition_grace_steps = 100
        self.current_step = 0
        self.lambda_hat_ema = lambda_0

    def update(self, dt_measured: float, dt_cycle: float) -> float:
        self.current_step += 1
        if self.current_step < self.ignition_grace_steps:
            return 1.0
        if self.dt_baseline is None:
            self.calibration_samples.append(dt_measured)
            if len(self.calibration_samples) < 50:
                return 1.0
            import statistics
            self.dt_baseline = statistics.median(self.calibration_samples)
        if dt_measured <= self.dt_baseline * 1.5:
            self.y_prev = None
            return 1.0
        y_k = max(1e-6, abs((dt_measured - self.t_os - self.t_if_stall) - self.dt_baseline))
        if self.y_prev is None:
            self.y_prev = y_k
            return 1.0

        raw_lambda = -(math.log(y_k) - math.log(self.y_prev)) / max(1e-6, dt_cycle)
        self.lambda_hat_ema = (self.kappa * raw_lambda) + ((1.0 - self.kappa) * self.lambda_hat_ema)
        self.y_prev = y_k
        m_s = max(0.0, min(1.0, self.lambda_hat_ema / self.lambda_0))
        if m_s < 0.05 and dt_cycle > 0.1:
            self.is_forging = True
        elif m_s > 0.5:
            self.is_forging = False
        return m_s


class BioIOS:
    """
    Deterministic Strix Halo Hardware Abstraction Layer.
    - Deterministic hwmon priority (zenpower5/zenpower > k10temp > amdgpu fallback)
    - Direct 264B amdgpu gpu_metrics v3.0 binary reader (<= 25 Hz PMFW budget)
    - Linux 7.3 dmem cgroup VRAM/GTT headroom tracking & ec_su_axb35 chassis telemetry
    - Zero hardcoded usernames, zero sudo-chown boot loops, No-GIL binary sysfs reads
    """

    def __init__(self, engine=None, telemetry_provider=None):
        self.lock = threading.RLock()
        self.engine = engine
        self.telemetry_provider = telemetry_provider

        self.cpu_temp_sensor: Optional[SensorDescriptor] = None
        self.gpu_temp_sensor: Optional[SensorDescriptor] = None
        self.chassis_temp_sensor: Optional[SensorDescriptor] = None
        self.package_power_sensor: Optional[SensorDescriptor] = None
        self.soc_power_sensor: Optional[SensorDescriptor] = None
        self.drm_card_path: Optional[str] = None
        self.gpu_metrics_path: Optional[str] = None
        self._gpu_metrics_fd: Optional[int] = None
        self._gpu_metrics_cache: Dict[str, float] = {}
        self._gpu_metrics_last_ns: int = 0

        self.rapl_dirs: List[str] = []
        self.original_power_limits: Dict[str, str] = {}
        self.actuator_restore_unsafe = False
        self.epp_fds: List[dict] = []
        self.cpu_freq_paths: List[str] = []
        self.cpu_freq_fds: List[int] = []
        self.sysrq_fd: Optional[int] = None

        self.system_state = SystemState.NORMAL
        self.telemetry_valid = True
        self.hard_power_limit_available = False
        self.memory_thermal_clamp_active = False
        self.rapl_brake_engaged = False
        self.last_brake_time = 0.0
        self.aletheic_clamp_active = False
        self.post_mortem_latch = False
        self.phoenix_checkpoint_enabled = os.environ.get("TALOS_PHOENIX_HOOK", "0") == "1"
        self.phoenix_bin = Path(os.environ.get("TALOS_PHOENIX_BIN", "/usr/local/libexec/talos-phoenix-v2.py"))
        self.phoenix_state_dir = os.environ.get("TALOS_PHOENIX_STATE_DIR") or None
        self.phoenix_debounce_s = 10.0
        self.last_phoenix_checkpoint_ts = 0.0
        self.phoenix_checkpoint_count = 0
        self.phoenix_last_reason = ""

        self.emergency_poweroff_requested = False
        self.last_poweroff_attempt = 0.0
        self._last_wattage = 0.0
        self.ambient_baseline = 25.0
        self.simulated_t_mem = 40.0
        self.ccd_topology = discover_zen5_ccd_topology()

        self._discover_sensors_deterministic()
        self._discover_rapl_domains()
        self._discover_drm_card()
        self._discover_actuators()

        self.last_time = time.monotonic()
        self.last_energy = self._get_rapl_energy()
        self.kalman = ThermalAEKF(init_temp=45.0)
        self.capability_manifest = self._build_capability_manifest()
        emit_log("INFO", "HARDWARE_CAPABILITY_MANIFEST", "BioIOS deterministic topology resolved", manifest=self.capability_manifest)

    def _record_fault(self, fault_key: str, exc: Exception, level: str = "WARNING") -> None:
        """Rate-limited White-Box fault counter registry (Axiom 6 / A08xV05)."""
        counts = getattr(self, "_fault_counts", None)
        if counts is None:
            counts = {}
            self._fault_counts = counts
        cnt = counts.get(fault_key, 0) + 1
        counts[fault_key] = cnt
        if cnt in (1, 10, 100) or (cnt % 500 == 0):
            emit_log(level, "CERBERUS_HW", f"Hardware fault recorded: {fault_key}", fault_key=fault_key, count=cnt, error=str(exc))

    def _read_text_file(self, path: str) -> str:
        with open(path, "rb") as f:
            return f.read().decode("utf-8", errors="ignore").strip()

    def _discover_sensors_deterministic(self) -> None:
        # Strict driver priority: zenpower5/zenpower (1) > k10temp (2) > amdgpu fallback (3)
        driver_priority = {"zenpower5": 1, "zenpower": 1, "k10temp": 2, "amdgpu": 3}
        label_priority = {"Tdie": 1, "Tctl/Tdie": 2, "Tctl": 3, "Tccd1": 4, "edge": 5, "junction": 6}
        best_cpu_rank = (99, 99)
        best_pwr_rank = 99

        for hdir in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
            name_file = os.path.join(hdir, "name")
            if not os.path.exists(name_file):
                continue
            try:
                drv = self._read_text_file(name_file)
            except OSError:
                continue
            if drv not in driver_priority:
                continue
            d_rank = driver_priority[drv]

            for label_file in sorted(glob.glob(os.path.join(hdir, "temp*_label"))):
                try:
                    lbl = self._read_text_file(label_file)
                except OSError:
                    continue
                input_file = label_file.replace("_label", "_input")
                if not os.path.exists(input_file):
                    continue
                if drv == "amdgpu" and lbl in ("edge", "junction") and self.gpu_temp_sensor is None:
                    self.gpu_temp_sensor = SensorDescriptor(f"amdgpu:{lbl}", input_file, "C", 0.0, 115.0)
                if lbl in label_priority:
                    cand_rank = (d_rank, label_priority[lbl])
                    if cand_rank < best_cpu_rank:
                        best_cpu_rank = cand_rank
                        self.cpu_temp_sensor = SensorDescriptor(f"{drv}:{lbl}", input_file, "C", 0.0, 115.0)

            # Fallback for k10temp/zenpower exposing temp1_input without label
            if d_rank <= 2 and self.cpu_temp_sensor is None:
                t1 = os.path.join(hdir, "temp1_input")
                if os.path.exists(t1):
                    best_cpu_rank = (d_rank, 9)
                    self.cpu_temp_sensor = SensorDescriptor(f"{drv}:temp1", t1, "C", 0.0, 115.0)

            for p_name in ("power1_input", "power1_average"):
                p_path = os.path.join(hdir, p_name)
                if os.path.exists(p_path) and d_rank < best_pwr_rank:
                    best_pwr_rank = d_rank
                    self.package_power_sensor = SensorDescriptor(f"{drv}:{p_name}", p_path, "W", 0.0, 250.0)
                    break

            if drv in ("zenpower5", "zenpower"):
                p2 = os.path.join(hdir, "power2_input")
                if os.path.exists(p2) and self.soc_power_sensor is None:
                    self.soc_power_sensor = SensorDescriptor(f"{drv}:power2_input", p2, "W", 0.0, 250.0)

        # Optional ec_su_axb35 chassis/board thermistor (Matrix A01xV03)
        for cand in (
            "/sys/class/ec_su_axb35/temp1/temp",
            "/sys/class/ec_su_axb35/temp1/temp1_input",
            "/sys/class/ec_su_axb35/temp1/input",
        ):
            if os.path.exists(cand):
                self.chassis_temp_sensor = SensorDescriptor("ec_su_axb35:temp1", cand, "C", 0.0, 115.0)
                break

    def _discover_rapl_domains(self) -> None:
        domains: List[str] = []
        for pattern in (
            "/sys/class/powercap/intel-rapl/intel-rapl:*",
            "/sys/class/powercap/intel_rapl/intel_rapl:*",
        ):
            for d in sorted(glob.glob(pattern)):
                if os.path.exists(os.path.join(d, "energy_uj")):
                    domains.append(d)
        self.rapl_dirs = domains

    def _discover_drm_card(self) -> None:
        for dev in sorted(glob.glob("/sys/class/drm/card*/device")):
            v_path = os.path.join(dev, "vendor")
            if not os.path.exists(v_path):
                continue
            try:
                if self._read_text_file(v_path) == "0x1002":
                    self.drm_card_path = dev
                    gm = os.path.join(dev, "gpu_metrics")
                    if os.path.exists(gm):
                        self.gpu_metrics_path = gm
                        try:
                            self._gpu_metrics_fd = os.open(gm, os.O_RDONLY | os.O_CLOEXEC)
                        except OSError:
                            self._gpu_metrics_fd = None
                    return
            except OSError:
                continue

    def _discover_actuators(self) -> None:
        self.cpu_freq_paths = sorted(glob.glob("/sys/devices/system/cpu/cpu*/cpufreq/scaling_max_freq"))
        self.original_max_freq = "5187500"
        if self.cpu_freq_paths:
            try:
                self.original_max_freq = self._read_text_file(self.cpu_freq_paths[0])
            except OSError as exc:
                self._record_fault("read_original_max_freq", exc)

        for path in self.cpu_freq_paths:
            try:
                fd = os.open(path, os.O_WRONLY | os.O_NONBLOCK | os.O_CLOEXEC)
                self.cpu_freq_fds.append(fd)
            except OSError as exc:
                self._record_fault("open_cpu_freq_fd", exc, level="INFO")
        self.hard_power_limit_available = bool(self.cpu_freq_fds)

        self.epp_paths = sorted(glob.glob("/sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference"))
        is_root = (os.geteuid() == 0)
        for path in self.epp_paths:
            if is_root:
                gov_path = path.replace("energy_performance_preference", "scaling_governor")
                try:
                    with open(gov_path, "w", encoding="utf-8") as gf:
                        gf.write("powersave\n")
                except OSError as exc:
                    self._record_fault("write_scaling_governor", exc, level="INFO")
            try:
                fd = os.open(path, os.O_RDWR | os.O_NONBLOCK | os.O_CLOEXEC)
                self.epp_fds.append({"fd": fd, "path": path, "rdwr": True})
            except OSError as exc:
                self._record_fault("open_epp_fd", exc, level="INFO")

        if is_root:
            try:
                self.sysrq_fd = os.open("/proc/sysrq-trigger", os.O_WRONLY | os.O_NONBLOCK | os.O_CLOEXEC)
            except OSError:
                self.sysrq_fd = None

            # Drop root dynamically without hardcoded usernames (Matrix A01xV10)
            target_user = os.environ.get("TALOS_USER") or os.environ.get("SUDO_USER")
            if target_user and target_user != "root":
                try:
                    import pwd
                    uinfo = pwd.getpwnam(target_user)
                    os.setresgid(uinfo.pw_gid, uinfo.pw_gid, uinfo.pw_gid)
                    os.setresuid(uinfo.pw_uid, uinfo.pw_uid, uinfo.pw_uid)
                    emit_log("INFO", "CERBERUS", "Root privileges dropped dynamically", target_user=target_user)
                except Exception as exc:
                    emit_log("WARNING", "CERBERUS", "Privilege drop skipped", target_user=target_user, error=str(exc))

    def _build_capability_manifest(self) -> dict:
        return {
            "cpu_temp_sensor": self.cpu_temp_sensor.name if self.cpu_temp_sensor else None,
            "cpu_temp_path": self.cpu_temp_sensor.sysfs_path if self.cpu_temp_sensor else None,
            "gpu_temp_sensor": self.gpu_temp_sensor.name if self.gpu_temp_sensor else None,
            "chassis_temp_sensor": self.chassis_temp_sensor.name if self.chassis_temp_sensor else None,
            "package_power_sensor": self.package_power_sensor.name if self.package_power_sensor else None,
            "rapl_domains": len(self.rapl_dirs),
            "drm_card_path": self.drm_card_path,
            "gpu_metrics_v3": self._gpu_metrics_fd is not None,
            "ec_su_axb35_present": os.path.isdir("/sys/class/ec_su_axb35"),
            "dmem_cgroup_present": os.path.exists("/sys/fs/cgroup/talos.slice/dmem.max"),
            "cpu_freq_fds": len(self.cpu_freq_fds),
            "epp_fds": len(self.epp_fds),
            "ccd0_primary": self.ccd_topology["ccd0_primary"],
            "ccd1_primary": self.ccd_topology["ccd1_primary"],
        }

    def read_gpu_metrics_v3(self) -> Dict[str, float]:
        """Rate-limited (<= 25 Hz / 40 ms) binary read of 264B struct gpu_metrics_v3_0."""
        now_ns = time.monotonic_ns()
        if (now_ns - self._gpu_metrics_last_ns) < 40_000_000 and self._gpu_metrics_cache:
            return dict(self._gpu_metrics_cache)
        if self._gpu_metrics_fd is None:
            return {}
        try:
            raw = os.pread(self._gpu_metrics_fd, 320, 0)
            if len(raw) < 136:
                return dict(self._gpu_metrics_cache)
            sz, fmt, cnt = struct.unpack_from("<HBB", raw, 0)
            if fmt != 3 or sz < 136:
                return dict(self._gpu_metrics_cache)

            def u16_ok(off: int, default: int = 0) -> int:
                if off + 2 > len(raw):
                    return default
                v = struct.unpack_from("<H", raw, off)[0]
                return default if v == 0xFFFF else v

            def u32_ok(off: int, default: int = 0) -> int:
                if off + 4 > len(raw):
                    return default
                v = struct.unpack_from("<I", raw, off)[0]
                return default if v == 0xFFFFFFFF else v

            gact = u16_ok(42, 0)
            parsed = {
                "valid": 1.0,
                "t_gfx_c": u16_ok(4, 4500) / 100.0,
                "t_soc_c": u16_ok(6, 4500) / 100.0,
                "gfx_activity_pct": (gact / 100.0) if gact > 100 else float(gact),
                "socket_power_w": u32_ok(112, 0) / 1000.0,
                "ipu_power_w": u16_ok(116, 0) / 1000.0,
                "apu_power_w": u32_ok(120, 0) / 1000.0,
                "gfx_power_w": u32_ok(124, 0) / 1000.0,
                "all_core_power_w": u32_ok(132, 0) / 1000.0,
                "gfxclk_mhz": float(u16_ok(174, 0)),
                "fclk_mhz": float(u16_ok(182, 0)),
                "uclk_mhz": float(u16_ok(186, 0)),
            }
            self._gpu_metrics_cache = parsed
            self._gpu_metrics_last_ns = now_ns
            return dict(parsed)
        except OSError:
            return dict(self._gpu_metrics_cache)

    def read_dmem_usage(self) -> Tuple[int, int]:
        """Read Linux 7.3 dmem cgroup VRAM/GTT usage (falls back to amdgpu mem_info_gtt)."""
        used, limit = 0, 0
        try:
            for c_path, is_lim in (
                ("/sys/fs/cgroup/talos.slice/dmem.current", False),
                ("/sys/fs/cgroup/talos.slice/dmem.max", True),
            ):
                if not os.path.exists(c_path):
                    continue
                txt = self._read_text_file(c_path)
                for line in txt.splitlines():
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        val = int(parts[1])
                        if is_lim:
                            limit = max(limit, val)
                        else:
                            used += val
        except OSError as exc:
            self._record_fault("read_dmem_cgroup", exc, level="INFO")
        if used == 0 and self.drm_card_path:
            try:
                u_p = os.path.join(self.drm_card_path, "mem_info_gtt_used")
                t_p = os.path.join(self.drm_card_path, "mem_info_gtt_total")
                if os.path.exists(u_p):
                    used = int(self._read_text_file(u_p))
                if os.path.exists(t_p) and limit == 0:
                    limit = int(self._read_text_file(t_p))
            except (OSError, ValueError) as exc:
                self._record_fault("read_drm_vram_fallback", exc)
        return used, limit

    def _read_sensor_float(self, sensor: SensorDescriptor, scale: float = 1.0) -> float:
        try:
            raw_s = self._read_text_file(sensor.sysfs_path)
            if not raw_s:
                raise ValueError("empty sysfs read")
            value = float(raw_s) * scale
            sensor.last_value = value
            sensor.last_timestamp = time.monotonic()
            sensor.valid = True
            return value
        except Exception as exc:
            sensor.valid = False
            sensor.failure_count += 1
            raise RuntimeError(f"Sensor {sensor.name} failed: {exc}")

    def _get_rapl_energy(self) -> float:
        total = 0.0
        for d in self.rapl_dirs:
            try:
                val = self._read_text_file(os.path.join(d, "energy_uj"))
                if val:
                    total += float(val)
            except (OSError, ValueError) as exc:
                self._record_fault("read_rapl_energy_uj", exc, level="INFO")
        return total

    def read_sensor_snapshot(self) -> dict:
        now = time.monotonic()
        raw_data: Dict[str, object] = {
            "time": now,
            "raw_t_cpu": None,
            "package_power_w": 0.0,
            "power_degraded": False,
        }
        with self.lock:
            if not self.cpu_temp_sensor:
                raise RuntimeError("Thermal Sensor Path Unresolved. Cannot read Tdie.")
            raw_data["raw_t_cpu"] = self._read_sensor_float(self.cpu_temp_sensor, scale=0.001)

            dt = max(0.001, now - self.last_time)
            gm = self.read_gpu_metrics_v3()
            raw_data["gpu_metrics"] = gm

            # Power priority: hwmon package sensor -> gpu_metrics_v3 socket_power_w -> RAPL delta -> cached
            power_ok = False
            if self.package_power_sensor:
                try:
                    w = self._read_sensor_float(self.package_power_sensor, scale=1e-6)
                    if math.isfinite(w) and w >= 0.0:
                        raw_data["package_power_w"] = w
                        self._last_wattage = w
                        power_ok = True
                except Exception as exc:
                    self._record_fault("read_package_power_w", exc)

            if not power_ok and gm.get("valid") and gm.get("socket_power_w", 0.0) > 0.0:
                w = float(gm["socket_power_w"])
                raw_data["package_power_w"] = w
                self._last_wattage = w
                power_ok = True

            if not power_ok and self.rapl_dirs:
                cur_e = self._get_rapl_energy()
                if cur_e > self.last_energy and dt > 0.0:
                    w = ((cur_e - self.last_energy) * 1e-6) / dt
                    if 0.0 <= w <= 250.0:
                        raw_data["package_power_w"] = w
                        self._last_wattage = w
                        power_ok = True
                self.last_energy = cur_e

            if not power_ok:
                raw_data["package_power_w"] = self._last_wattage
                raw_data["power_degraded"] = True
                if self.system_state == SystemState.NORMAL:
                    self.system_state = SystemState.DEGRADED_POWER_TELEMETRY

            dmem_used, dmem_max = self.read_dmem_usage()
            raw_data["dmem_used_bytes"] = dmem_used
            raw_data["dmem_max_bytes"] = dmem_max
            self.last_time = now
            raw_data["dt"] = dt
        return raw_data

    def validate_snapshot(self, raw_data: dict) -> dict:
        raw_t_cpu = float(raw_data["raw_t_cpu"])
        if not math.isfinite(raw_t_cpu) or raw_t_cpu <= 0.0 or raw_t_cpu > 115.0:
            self.system_state = SystemState.DEGRADED_SENSORS
            raise RuntimeError(f"Embodiment Failure: Physically impossible Tdie reading ({raw_t_cpu}C)")
        return raw_data

    def estimate_thermal_state(self, valid_data: dict, certx_drift: float) -> dict:
        raw_t_cpu = float(valid_data["raw_t_cpu"])
        package_power_w = float(valid_data["package_power_w"])
        dt = float(valid_data.get("dt", 0.1))
        gm = valid_data.get("gpu_metrics") or {}

        # Continuous-time normalized velocity filter (Matrix A03xV02)
        if not hasattr(self, "_prev_raw_t_cpu"):
            self._prev_raw_t_cpu = raw_t_cpu
            self._ema_dT_dt = 0.0
        raw_dT_dt = max(-20.0, min(20.0, (raw_t_cpu - self._prev_raw_t_cpu) / max(0.001, dt)))
        self._prev_raw_t_cpu = raw_t_cpu
        alpha_dt = 1.0 - math.exp(-dt / 1.5)
        self._ema_dT_dt = (alpha_dt * raw_dT_dt) + ((1.0 - alpha_dt) * self._ema_dT_dt)

        # Innovation-gated AEKF (Matrix A08xV04)
        try:
            t_cpu_filtered, aekf_vel = self.kalman.update(raw_t_cpu, package_power_w, certx_drift, dt=dt)
        except Exception:
            self.system_state = SystemState.SENSOR_BLIND
            raise
        dT_dt = 0.5 * self._ema_dT_dt + 0.5 * aekf_vel

        # Chassis/memory temperature: prefer ec_su_axb35 / t_soc when available, else RC model (A01xV03)
        mem_source: Literal["measured", "estimated", "unknown"] = "estimated"
        measured_chassis = None
        if self.chassis_temp_sensor is not None:
            try:
                v = self._read_sensor_float(self.chassis_temp_sensor, scale=1.0)
                if v > 200.0:
                    v *= 0.001
                if 5.0 < v < 115.0:
                    measured_chassis = v
            except Exception as exc:
                self._record_fault("read_chassis_temp", exc)

        if measured_chassis is not None:
            self.simulated_t_mem = measured_chassis
            mem_source = "measured"
        elif gm.get("valid") and 5.0 < gm.get("t_soc_c", 0.0) < 115.0:
            self.simulated_t_mem = float(gm["t_soc_c"])
            mem_source = "measured"
        else:
            tau_mem = 45.0
            fan_curve_efficiency = 1.0 + (package_power_w / 40.0)
            k_transfer = 0.008 / fan_curve_efficiency
            self.ambient_baseline = max(25.0, min(45.0, (0.999 * self.ambient_baseline) + (0.001 * raw_t_cpu)))
            t_steady = self.ambient_baseline + (package_power_w * k_transfer * tau_mem)
            decay = math.exp(-dt / tau_mem)
            self.simulated_t_mem = max(self.ambient_baseline, min(110.0, t_steady + (self.simulated_t_mem - t_steady) * decay))

        return {
            "t_cpu_filtered": t_cpu_filtered,
            "raw_t_cpu": raw_t_cpu,
            "package_power_w": package_power_w,
            "power_degraded": bool(valid_data.get("power_degraded", False)),
            "simulated_t_mem": self.simulated_t_mem,
            "memory_temp_source": mem_source,
            "certx_drift": float(certx_drift),
            "dT_dt": dT_dt,
            "gpu_metrics": gm,
            "dmem_used_bytes": int(valid_data.get("dmem_used_bytes", 0)),
            "dmem_max_bytes": int(valid_data.get("dmem_max_bytes", 0)),
        }

    def force_ram_downclock(self) -> ActuatorResult:
        """Retires dead card0/pp_dpm_mclk; caps gfx1151 SCLK via dynamic DRM card when writable (A01xV04)."""
        if self.memory_thermal_clamp_active:
            return ActuatorResult("GPU_SCLK_CAP", "1200MHz", "ALREADY_ACTIVE", True, ActuationOutcome.APPLIED)
        if not self.drm_card_path:
            return ActuatorResult("GPU_SCLK_CAP", "1200MHz", "NO_DRM_CARD", False, ActuationOutcome.DEGRADED_UNAVAILABLE)

        od_path = os.path.join(self.drm_card_path, "pp_od_clk_voltage")
        lvl_path = os.path.join(self.drm_card_path, "power_dpm_force_performance_level")
        if not (os.path.exists(od_path) and os.access(od_path, os.W_OK)):
            return ActuatorResult("GPU_SCLK_CAP", "1200MHz", "UNPRIVILEGED_DELEGATED", False, ActuationOutcome.DEGRADED_UNAVAILABLE)
        try:
            with self.lock:
                Path(lvl_path).write_text("manual\n", encoding="utf-8")
                Path(od_path).write_text("s 1 1200\n", encoding="utf-8")
                Path(od_path).write_text("c\n", encoding="utf-8")
                self.memory_thermal_clamp_active = True
                emit_log("WARNING", "CERBERUS_HAL", "Strix Halo GPU SCLK capped to 1200 MHz (thermal cage)")
                return ActuatorResult("GPU_SCLK_CAP", "1200MHz", "1200MHz", True, ActuationOutcome.APPLIED)
        except OSError as exc:
            emit_log("ERROR", "CERBERUS_HAL", "GPU SCLK cap write failed", error=str(exc))
            return ActuatorResult("GPU_SCLK_CAP", "1200MHz", "FAILED", False, ActuationOutcome.FAILED)

    def restore_ram_clock(self) -> None:
        """Restores Strix Halo GPU SCLK equilibrium knee (2400 MHz) when writable."""
        if not self.memory_thermal_clamp_active:
            return
        if self.drm_card_path:
            od_path = os.path.join(self.drm_card_path, "pp_od_clk_voltage")
            if os.path.exists(od_path) and os.access(od_path, os.W_OK):
                try:
                    with self.lock:
                        Path(od_path).write_text("s 1 2400\n", encoding="utf-8")
                        Path(od_path).write_text("c\n", encoding="utf-8")
                        self.memory_thermal_clamp_active = False
                        emit_log("INFO", "CERBERUS_HAL", "GPU SCLK restored to 2400 MHz mechanic knee")
                        return
                except OSError as exc:
                    emit_log("ERROR", "CERBERUS_HAL", "GPU SCLK restore failed", error=str(exc))
        self.memory_thermal_clamp_active = False

    def decide_control_action(self, thermal_state: dict) -> SystemState:
        raw_t_cpu = float(thermal_state["raw_t_cpu"])
        simulated_t_mem = float(thermal_state["simulated_t_mem"])
        certx_drift = float(thermal_state["certx_drift"])
        dT_dt = float(thermal_state.get("dT_dt", 0.0))

        # Prefer genuine Kuramoto r when available; fallback strictly bounded
        r_kura = float(thermal_state.get("live_kuramoto_r", max(0.0, 1.0 - (certx_drift / 1.125))))

        physical_entropy_score = 0.0
        is_hallucinating = False
        if r_kura >= 0.95 and abs(dT_dt) < 1.0:
            physical_entropy_score = 0.0
        elif 0.60 <= r_kura <= 0.85 and dT_dt > 2.0:
            physical_entropy_score = (0.85 - r_kura) * dT_dt
            is_hallucinating = True

        if is_hallucinating and physical_entropy_score > 0.5:
            emit_log("CRITICAL", "BRAINSTEM", "Aletheic anomaly detected", r_kura=r_kura, dT_dt=dT_dt)
            self.aletheic_clamp_active = True
            return SystemState.HARD_BRAKE_ACTIVE
        self.aletheic_clamp_active = False

        now = time.monotonic()
        tau_inertia = 1.2
        if self.rapl_brake_engaged and self.last_brake_time > 0.0:
            gamma = 1.0 - math.exp(-max(0.0, now - self.last_brake_time) / tau_inertia)
        else:
            gamma = 1.0

        qnvm_hard_brake = False
        if certx_drift > 0.8 and r_kura < 0.85:
            emit_log("WARNING", "CERBERUS", "Phase decoupling preemptive thermal guard", r_kura=r_kura, certx_drift=certx_drift)
            projected_t_cpu = raw_t_cpu + 15.0
            qnvm_hard_brake = True
        else:
            projected_t_cpu = raw_t_cpu + max(0.0, min(8.0, dT_dt * 1.5 * gamma))

        if (
            raw_t_cpu >= TEMP_CPU_MAX
            or dT_dt > 15.0
            or simulated_t_mem >= float(HARDWARE_PROFILE["memory_hard_kill_c"])
        ):
            return SystemState.EMERGENCY

        if qnvm_hard_brake:
            return SystemState.HARD_BRAKE_ACTIVE

        # Wave 15A-2 (Q-17): Matched 5.0C Schmitt hysteresis latch eliminates boundary chattering
        SCHMITT_HYSTERESIS_WAVE15A2 = True
        proactive_throttle_c = float(HARDWARE_PROFILE.get("cpu_soft_throttle_c", 75.0))
        release_throttle_c = proactive_throttle_c - 5.0
        was_throttled = bool(getattr(self, "_schmitt_throttle_latched", False))
        mem_soft = float(HARDWARE_PROFILE["memory_soft_cap_c"])

        if (
            raw_t_cpu >= proactive_throttle_c
            or projected_t_cpu >= proactive_throttle_c
            or simulated_t_mem >= mem_soft
            or certx_drift > 1.125
        ):
            self._schmitt_throttle_latched = True
            return SystemState.THERMAL_THROTTLE
        if was_throttled and (raw_t_cpu > release_throttle_c or simulated_t_mem > (mem_soft - 5.0)):
            return SystemState.THERMAL_THROTTLE
        self._schmitt_throttle_latched = False
        return SystemState.NORMAL

    def apply_control_action(self, target_state: SystemState, thermal_state: dict) -> None:
        raw_t_cpu = float(thermal_state["raw_t_cpu"])
        simulated_t_mem = float(thermal_state["simulated_t_mem"])
        certx_drift = float(thermal_state["certx_drift"])

        # Guarded No-GIL lock-safe endocrine coupling + smooth sigmoid Orexin recovery (A10xV09)
        eng = self.engine
        if eng is not None and hasattr(eng, "conscience") and hasattr(eng.conscience, "endocrine"):
            endo = eng.conscience.endocrine
            if raw_t_cpu > 85.0 or target_state == SystemState.EMERGENCY:
                with endo.lock:
                    endo.N_t[3] = 1.0  # Cortisol
                    endo.N_t[8] = 0.0  # Orexin
                emit_log("CRITICAL", "CERBERUS", "Cortisol override engaged (>85C)", t_cpu=raw_t_cpu)
            elif raw_t_cpu <= 75.0:
                # Smooth sigmoid allostatic Orexin recovery across 75C -> 65C
                rec_orexin = 1.0 / (1.0 + math.exp(0.45 * (raw_t_cpu - 70.0)))
                with endo.lock:
                    endo.N_t[8] = max(float(endo.N_t[8]), float(rec_orexin))

        if target_state == SystemState.EMERGENCY:
            self.system_state = SystemState.EMERGENCY
            self.apply_epp_state(255)
            self.apply_rapl_brake(True, level=3)
            emit_log("CRITICAL", "CERBERUS", "Severe thermal breach", cpu_c=raw_t_cpu, mem_c=simulated_t_mem)
            self.request_emergency_poweroff(reason="thermal_runaway")
            return

        # Phoenix Protocol v2 Tier 1-2 recovery clears EMERGENCY only if post_mortem_latch is not held (A08xV10)
        if self.system_state in {SystemState.EMERGENCY, SystemState.EMERGENCY_POWEROFF_REQUESTED}:
            if not self.post_mortem_latch and raw_t_cpu < 70.0 and simulated_t_mem < 70.0:
                emit_log("INFO", "CERBERUS", "Thermal crisis averted; clearing emergency state", cpu_c=raw_t_cpu)
                self.system_state = target_state
                self.emergency_poweroff_requested = False
            else:
                self.apply_epp_state(255)
                return

        if target_state in (SystemState.THERMAL_THROTTLE, SystemState.HARD_BRAKE_ACTIVE):
            step_level = 3 if (target_state == SystemState.HARD_BRAKE_ACTIVE or raw_t_cpu >= 85.0) else (2 if raw_t_cpu >= 80.0 else 1)
            if not self.rapl_brake_engaged:
                emit_log("WARNING", "CERBERUS", "Proactive multi-step thermal brake engaged", cpu_c=raw_t_cpu, brake_level=step_level)
                self.apply_rapl_brake(True, level=step_level)
                self.apply_epp_state(192 if step_level >= 2 else 128)
                self.rapl_brake_engaged = True
                self.last_brake_time = time.monotonic()
            if target_state == SystemState.HARD_BRAKE_ACTIVE or step_level >= 3:
                self.flush_phoenix_checkpoint(reason=f"hard_brake_tcpu_{raw_t_cpu:.1f}c")
        else:
            dT_dt = float(thermal_state.get("dT_dt", 0.0))
            if self.rapl_brake_engaged and raw_t_cpu < TEMP_CPU_TARGET and dT_dt <= 0.0:
                emit_log("INFO", "CERBERUS", "Thermal equilibrium restored; releasing brake", cpu_c=raw_t_cpu)
                self.apply_rapl_brake(False)
                self.rapl_brake_engaged = False

        if simulated_t_mem >= float(HARDWARE_PROFILE["memory_soft_cap_c"]):
            self.apply_memory_thermal_clamp(True)
        else:
            self.apply_memory_thermal_clamp(False)

        if certx_drift > 1.125:
            emit_log("WARNING", "CERBERUS", "CERTX drift breached threshold", certx_drift=certx_drift)
            self.apply_rapl_brake(True, level=2)

        sticky_states = {
            SystemState.DEGRADED_ACTUATORS,
            SystemState.SENSOR_BLIND,
            SystemState.EMERGENCY,
            SystemState.SHUTDOWN_REQUESTED,
            SystemState.EMERGENCY_POWEROFF_REQUESTED,
        }
        if self.telemetry_valid and self.system_state not in sticky_states:
            if thermal_state.get("power_degraded") and target_state == SystemState.NORMAL:
                self.system_state = SystemState.DEGRADED_POWER_TELEMETRY
            else:
                self.system_state = target_state

    def emit_snapshot(self, thermal_state: dict, target_state: SystemState) -> ThermalSnapshot:
        is_emergency = self.system_state in {
            SystemState.EMERGENCY,
            SystemState.SENSOR_BLIND,
            SystemState.ACTUATOR_FAILED,
            SystemState.EMERGENCY_POWEROFF_REQUESTED,
        }
        drift = float(thermal_state.get("certx_drift", 0.0))
        estimated_r = float(thermal_state.get("live_kuramoto_r", max(0.0, 1.0 - (drift / 1.125))))
        t_cpu = float(thermal_state.get("t_cpu_filtered", thermal_state.get("raw_t_cpu", 0.0)))
        pkg_w = float(thermal_state.get("package_power_w", 0.0))
        dT_dt = float(thermal_state.get("dT_dt", 0.0))
        gm = thermal_state.get("gpu_metrics") or {}

        lambda_mod = math.exp(min(4.0, 0.015 * max(0.0, pkg_w)))
        # Smooth sigmoid Orexin allostatic curve across 65..85C (Matrix A10xV09)
        orexin = 1.0 / (1.0 + math.exp(max(-20.0, min(20.0, (t_cpu - 75.0) * 0.35))))

        # 12D Pareto-floor interpolation (never collapses any virtue to 0.0 — Matrix A07)
        crisis_ratio = max(0.0, min(1.0, (t_cpu - 65.0) / 20.0))
        weights = ((1.0 - crisis_ratio) * WAKING_WEIGHTS) + (crisis_ratio * CRISIS_WEIGHTS)
        weights = np.maximum(weights, VIRTUE_WEIGHT_MIN_FLOOR).astype(np.float32)

        # Canonical DEFCON level 1..5
        if is_emergency or t_cpu >= 90.0:
            defcon = 1
        elif t_cpu >= 80.0 or target_state == SystemState.HARD_BRAKE_ACTIVE:
            defcon = 2
        elif t_cpu >= 65.0 or target_state == SystemState.THERMAL_THROTTLE:
            defcon = 3
        elif t_cpu >= 55.0:
            defcon = 4
        else:
            defcon = 5

        return ThermalSnapshot(
            cpu_temp_c=t_cpu,
            cpu_temp_source=self.cpu_temp_sensor.sysfs_path if self.cpu_temp_sensor else "unknown",
            memory_temp_c=float(thermal_state.get("simulated_t_mem", 0.0)),
            memory_temp_source=thermal_state.get("memory_temp_source", "estimated"),
            package_power_w=pkg_w,
            sensor_valid=bool(self.cpu_temp_sensor and self.cpu_temp_sensor.valid),
            system_safe=not is_emergency,
            state=self.system_state,
            kuramoto_r=estimated_r,
            lambda_modulator=lambda_mod,
            orexin_budget=orexin,
            dT_dt=dT_dt,
            virtue_weights=weights,
            gpu_temp_c=float(gm.get("t_gfx_c", 0.0)),
            soc_temp_c=float(gm.get("t_soc_c", 0.0)),
            ipu_power_w=float(gm.get("ipu_power_w", 0.0)),
            gfx_power_w=float(gm.get("gfx_power_w", 0.0)),
            gfx_activity_pct=float(gm.get("gfx_activity_pct", 0.0)),
            gfxclk_mhz=int(gm.get("gfxclk_mhz", 0)),
            dmem_used_bytes=int(thermal_state.get("dmem_used_bytes", 0)),
            dmem_max_bytes=int(thermal_state.get("dmem_max_bytes", 0)),
            defcon_level=defcon,
            power_degraded=bool(thermal_state.get("power_degraded", False)),
        )

    def get_temperatures(self, certx_drift: float = 0.0, live_kuramoto_r: Optional[float] = None) -> ThermalSnapshot:
        """Pure linear sensor -> validate -> AEKF -> decide -> actuate -> emit pipeline."""
        try:
            raw_data = self.read_sensor_snapshot()
            valid_data = self.validate_snapshot(raw_data)
            thermal_state = self.estimate_thermal_state(valid_data, certx_drift)
            if live_kuramoto_r is not None and 0.0 <= live_kuramoto_r <= 1.0:
                thermal_state["live_kuramoto_r"] = float(live_kuramoto_r)
            target_state = self.decide_control_action(thermal_state)
            self.apply_control_action(target_state, thermal_state)
            return self.emit_snapshot(thermal_state, target_state)
        except Exception as exc:
            emit_log("ERROR", "CERBERUS", "Control loop failure", error=str(exc))
            raise

    def flush_phoenix_checkpoint(self, reason: str, force: bool = False) -> bool:
        """Proactive alternating .A/.B fsync NVMe checkpoint via Phoenix v2 (bounded, non-fatal, never triggers reset/kexec)."""
        if not self.phoenix_checkpoint_enabled:
            return False
        now = time.monotonic()
        if not force and self.last_phoenix_checkpoint_ts > 0.0 and (now - self.last_phoenix_checkpoint_ts) < self.phoenix_debounce_s:
            return False
        if not self.phoenix_bin.is_file():
            emit_log("WARNING", "CERBERUS_PHOENIX", "Phoenix v2 controller absent; skipping checkpoint", path=str(self.phoenix_bin))
            return False
        cmd = [sys.executable, str(self.phoenix_bin), "--checkpoint", str(reason)]
        if self.phoenix_state_dir:
            cmd.extend(["--state-dir", str(self.phoenix_state_dir)])
        try:
            proc = subprocess.run(cmd, timeout=1.5, capture_output=True, text=True, check=False)
            if proc.returncode == 0:
                self.last_phoenix_checkpoint_ts = now
                self.phoenix_checkpoint_count += 1
                self.phoenix_last_reason = str(reason)
                emit_log("INFO", "CERBERUS_PHOENIX", "Proactive .A/.B Phoenix checkpoint flushed", reason=reason, count=self.phoenix_checkpoint_count)
                return True
            emit_log(
                "WARNING",
                "CERBERUS_PHOENIX",
                "Phoenix checkpoint returned non-zero exit",
                reason=reason,
                rc=int(proc.returncode),
                stderr=(proc.stderr or "")[:240],
            )
            return False
        except (OSError, subprocess.SubprocessError) as exc:
            emit_log("WARNING", "CERBERUS_PHOENIX", "Phoenix checkpoint flush failed", reason=reason, error=str(exc))
            return False

    def request_emergency_poweroff(self, reason: Optional[str] = None) -> None:
        now = time.monotonic()
        if self.emergency_poweroff_requested and (now - self.last_poweroff_attempt) < 5.0:
            return
        self.emergency_poweroff_requested = True
        self.post_mortem_latch = True
        self.last_poweroff_attempt = now
        self.system_state = SystemState.EMERGENCY_POWEROFF_REQUESTED
        emit_log("CRITICAL", "CERBERUS_HAL", "Emergency halt requested", reason=reason or "unspecified")
        self.flush_phoenix_checkpoint(reason=f"emergency:{reason or 'unspecified'}", force=True)
        sys.stdout.flush()
        sys.stderr.flush()

        try:
            if os.geteuid() == 0:
                subprocess.run(["systemctl", "stop", "talos-omni.service"], timeout=2.0, check=False)
                if reason and "thermal_runaway" in reason:
                    emit_log("CRITICAL", "CERBERUS", "Executing safe SysRq s->u->o thermal poweroff")
                    if self.sysrq_fd is not None:
                        os.write(self.sysrq_fd, b"s\n")
                        time.sleep(0.5)
                        os.write(self.sysrq_fd, b"u\n")  # Emergency read-only remount (A10xV00)
                        time.sleep(0.5)
                        os.write(self.sysrq_fd, b"o\n")
                else:
                    os.kill(os.getpid(), signal.SIGTERM)
            else:
                emit_log("CRITICAL", "CERBERUS", "Unprivileged apoptosis: SIGTERM (hardware kill delegated to NPU brainstem)")
                os.kill(os.getpid(), signal.SIGTERM)
        except Exception as exc:
            emit_log("CRITICAL", "CERBERUS", "Halt trigger failed", error=str(exc))

    def clear_post_mortem_latch(self, architect_ack: bool = False) -> bool:
        if not architect_ack:
            return False
        with self.lock:
            self.post_mortem_latch = False
            self.emergency_poweroff_requested = False
            emit_log("INFO", "CERBERUS_HAL", "Post-mortem latch cleared by Architect")
            return True

    def preemptive_throttle(self) -> List[ActuatorResult]:
        return self.apply_epp_state(255)

    def read_temporal_jitter(self, length: int = 1024, mode: str = "hybrid") -> np.ndarray:
        """Thread-safe hardware/OS entropy mixing perf_counter_ns LSBs + os.urandom (A01xV09)."""
        raw_os = np.frombuffer(os.urandom(length), dtype=np.uint8)
        jitter = np.empty(length, dtype=np.uint8)
        for i in range(length):
            t1 = time.perf_counter_ns()
            t2 = time.perf_counter_ns()
            jitter[i] = (t2 - t1) & 0xFF
        mixed = np.bitwise_xor(jitter, raw_os) if mode == "hybrid" else jitter
        return ((mixed.astype(np.float32) / 127.5) - 1.0)

    def read_smu_entropy(self, length: int = 1024, mode: str = "hybrid") -> np.ndarray:
        return self.read_temporal_jitter(length, mode)

    def close(self) -> None:
        with self.lock:
            for item in self.epp_fds:
                try:
                    os.close(item["fd"] if isinstance(item, dict) else item)
                except OSError as exc:
                    self._record_fault("close_epp_fd", exc)
            self.epp_fds.clear()
            for fd in self.cpu_freq_fds:
                try:
                    os.close(fd)
                except OSError as exc:
                    self._record_fault("close_cpu_freq_fd", exc)
            self.cpu_freq_fds.clear()
            if self.sysrq_fd is not None:
                try:
                    os.close(self.sysrq_fd)
                except OSError as exc:
                    self._record_fault("close_sysrq_fd", exc)
                self.sysrq_fd = None
            if self._gpu_metrics_fd is not None:
                try:
                    os.close(self._gpu_metrics_fd)
                except OSError as exc:
                    self._record_fault("close_gpu_metrics_fd", exc)
                self._gpu_metrics_fd = None

    def apply_epp_state(self, epp_val_0_to_255: float) -> List[ActuatorResult]:
        results: List[ActuatorResult] = []
        epp_byte = max(0, min(255, int(epp_val_0_to_255)))
        idx = int(max(0, min(3, epp_byte // 64)))
        epp_map = {0: b"performance\n", 1: b"balance_performance\n", 2: b"balance_power\n", 3: b"power\n"}
        epp_str = epp_map[idx]
        expected_str = epp_str.decode("ascii").strip()

        if not self.epp_fds:
            return [ActuatorResult("EPP", expected_str, "UNAVAILABLE_DELEGATED", False, ActuationOutcome.DEGRADED_UNAVAILABLE)]

        for item in self.epp_fds:
            fd = item["fd"]
            path = item["path"]
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                os.write(fd, epp_str)
                if item.get("rdwr"):
                    os.lseek(fd, 0, os.SEEK_SET)
                    applied = os.read(fd, 32).decode("ascii", errors="ignore").strip()
                else:
                    applied = self._read_text_file(path)
                ok = (applied == expected_str)
                results.append(ActuatorResult("EPP", expected_str, applied, ok, ActuationOutcome.APPLIED if ok else ActuationOutcome.FAILED))
            except OSError as exc:
                emit_log("WARNING", "ACTUATOR", "EPP write failed", path=path, error=str(exc))
                results.append(ActuatorResult("EPP", expected_str, "error", False, ActuationOutcome.FAILED))
        return results

    def apply_rapl_brake(self, engage: bool = True, level: int = 3) -> List[ActuatorResult]:
        """Multi-step DVFS brake (5.1 -> 3.6 -> 2.4 -> 1.5 GHz) via zero-latency FDs (A10xV04)."""
        step_khz = {1: "3600000", 2: "2400000", 3: "1500000"}
        target_freq = step_khz.get(int(level), "1500000") if engage else self.original_max_freq

        with self.lock:
            if not self.cpu_freq_fds:
                return [ActuatorResult("FREQ_CLAMP", target_freq, "UNAVAILABLE_DELEGATED", False, ActuationOutcome.DEGRADED_UNAVAILABLE)]

            target_bytes = (target_freq + "\n").encode("ascii")
            ok_cnt = 0
            for fd in self.cpu_freq_fds:
                try:
                    os.lseek(fd, 0, os.SEEK_SET)
                    if os.write(fd, target_bytes) == len(target_bytes):
                        ok_cnt += 1
                except OSError as exc:
                    self._record_fault("write_cpu_freq_brake", exc)

            if ok_cnt == len(self.cpu_freq_fds):
                return [ActuatorResult("FREQ_CLAMP", target_freq, target_freq, True, ActuationOutcome.APPLIED)]
            return [ActuatorResult("FREQ_CLAMP", target_freq, f"partial_{ok_cnt}/{len(self.cpu_freq_fds)}", False, ActuationOutcome.FAILED)]

    def apply_memory_thermal_clamp(self, engage: bool = True) -> List[ActuatorResult]:
        with self.lock:
            if engage and not self.memory_thermal_clamp_active:
                self.memory_thermal_clamp_active = True
                res = self.force_ram_downclock()
                return [res] + self.apply_rapl_brake(True, level=2)
            if not engage and self.memory_thermal_clamp_active:
                self.restore_ram_clock()
                return self.apply_rapl_brake(False)
            return []

    def apply_preemptive_clamp(self, engage: bool = True) -> List[ActuatorResult]:
        """Delegates to zero-latency multi-step FD brake (zero serial sudo subprocess spam — A03xV06)."""
        return self.apply_rapl_brake(engage=engage, level=2 if engage else 0)
