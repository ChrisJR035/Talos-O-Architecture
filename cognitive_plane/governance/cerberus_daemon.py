"""
Talos-O Autonomic Reflex Watchdog (SpriteKerberos) — Phase 9 / Wave 11.
- Single canonical run() loop (shadowed stub eliminated)
- Strictly read-only 256B TLS2 seqlock reader (never mutates SHM)
- True stop_event.wait() C2/C6 sleep (eliminates active CPU burn)
- Fixed loop overrun vs 10 Hz poll period bug (eliminates permanent EPP=255 lock)
- Tri-state ActuationOutcome handling (eliminates false-positive unprivileged hard kills)
- 2-state RC thermal MPC, live certx_drift wiring, DEFCON 1..5 propagation,
  CLAMP_REQUEST/RELEASE_CLAMP responder, maintenance lease, and health-gated WATCHDOG=1.
"""
import collections
import ctypes
import math
import os
import signal
import socket
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Deque, List, Optional, Tuple

_COGNITIVE_ROOT = str(Path(__file__).resolve().parent.parent)
if _COGNITIVE_ROOT not in sys.path:
    sys.path.insert(0, _COGNITIVE_ROOT)

from governance.cerberus_hardware import (
    ActuationOutcome,
    BioIOS,
    HARDWARE_PROFILE,
    RTIEstimator,
    SystemState,
    TEMP_CPU_MAX,
    TEMP_CPU_TARGET,
    ThermalSnapshot,
)
from telemetry_schema import (
    BiophysicalState,
    emit_structured_log as emit_log,
    read_biophysical_state_safe,
)


@dataclass
class WatchdogSnapshot:
    """Structured watchdog telemetry for forensic replay (Matrix A03xV05, A06xV11)."""
    t_cpu: float
    package_power_w: float
    epp_pid: float
    epp_cognitive_bias: float
    epp_final: float
    hardware_state: str
    pid_chassis_state: str
    scheduler_stall_count: int
    sensor_failure_count: int
    is_critical: bool
    critical_reason: Optional[str]
    actuator_success: bool
    execution_success_rate: float
    cognitive_event_emitted: bool
    r_kura: float
    energy_to_virtue: float
    loop_dt: float
    exec_ms: float = 0.0
    exec_p99_ms: float = 0.0
    defcon_level: int = 3
    npu_brake_vote: int = 0
    npu_thermal_token: int = 100
    power_degraded: bool = False
    parasitic_spin: bool = False


_LAST_ABI_REJECT_TS = 0.0


def read_biophysical_state_seqlock(shm_buf) -> Optional[BiophysicalState]:
    """
    Strictly read-only 256B TLS2 seqlock reader (Matrix A03xV03, A06xV02, Wave 14A).
    Never mutates shared memory from a reader thread; rejects forged/invalid ABI magic.
    """
    global _LAST_ABI_REJECT_TS
    state, torn, abi_ok = read_biophysical_state_safe(shm_buf, max_retries=64)
    if torn or (not abi_ok) or state is None:
        if (not torn) and (not abi_ok):
            now = time.monotonic()
            if (now - _LAST_ABI_REJECT_TS) >= 5.0:
                _LAST_ABI_REJECT_TS = now
                emit_log(
                    "CRITICAL",
                    "CERBERUS_TLS2",
                    "Rejected BiophysicalState frame: invalid TLS2 ABI magic or out-of-range fields.",
                )
        return None
    return state


class ThermodynamicGovernor:
    """
    2-State RC Model Predictive Thermal Governor (die + heatsink thermal mass — A02xV03).
    Handles irregular timesteps cleanly without discarding dT/dt (A08xV01).
    """

    def __init__(self, target_temp: float = TEMP_CPU_TARGET, max_epp: float = 255.0, sample_rate: float = 0.1):
        self.target = float(target_temp)
        self.max_epp = float(max_epp)
        self.sample_rate = float(sample_rate)

        self.last_error = 0.0
        self.error_sum = 0.0
        self.prev_time = time.monotonic()
        self.start_time = self.prev_time
        self.last_epp_output = 255.0
        self.min_epp_floor = 64.0

        self.last_derivative = 0.0
        self.t_sink_est = 35.0
        self.scheduler_stall_count = 0
        self.chassis_state = "NOMINAL"
        self.tau_forecast = 3.0
        self.tactile_spam_integrator = 0.0

    def authorize_crucible_ignition(self, current_temp: float, current_power: float, power_limit: float = 120.0) -> bool:
        t_projected = current_temp + (self.last_derivative * self.tau_forecast)
        if current_temp >= 55.0 or t_projected >= 55.0:
            emit_log("WARNING", "MPC_GATE", "Crucible ignition denied: thermal bound", t_cpu=current_temp, t_proj=t_projected)
            return False
        power_overhead = power_limit - current_power
        if power_overhead < 40.0:
            emit_log("WARNING", "MPC_GATE", "Crucible ignition denied: power overhead", overhead_w=power_overhead)
            return False
        emit_log("INFO", "MPC_GATE", "Autopoietic Crucible Ignition AUTHORIZED", t_cpu=current_temp, overhead_w=power_overhead)
        return True

    def update(self, current_temp: float, loop_dt: float = 0.1, actuator_success: bool = True, package_power_w: float = 0.0) -> Tuple[float, float, float]:
        now = time.monotonic()
        dt = max(0.01, min(2.0, now - self.prev_time))
        self.prev_time = now

        thermal_pressure = current_temp - self.target

        # Continuous-time normalized derivative (never erases dT/dt on OS stall — A08xV01)
        if abs(dt - self.sample_rate) > 0.08:
            self.scheduler_stall_count += 1
        else:
            self.scheduler_stall_count = max(0, self.scheduler_stall_count - 1)

        raw_derivative = max(-25.0, min(25.0, (thermal_pressure - self.last_error) / dt))
        alpha_v = 1.0 - math.exp(-dt / 1.0)
        self.last_derivative = (alpha_v * raw_derivative) + ((1.0 - alpha_v) * self.last_derivative)
        self.last_error = thermal_pressure

        # 2-state RC heatsink observer (C_sink ~ 140 J/K, tau_sink ~ 30 s — A02xV03)
        alpha_sink = 1.0 - math.exp(-dt / 30.0)
        self.t_sink_est += alpha_sink * (current_temp - self.t_sink_est)
        t_projected = current_temp + max(0.0, self.last_derivative) * self.tau_forecast

        # Bounded asymmetric free energy (thermal + kinetic + heatsink soak)
        variance = 100.0
        thermal_surprise = ((current_temp - self.target) ** 2) / (2.0 * variance) if current_temp > self.target else 0.0
        kinetic_surprise = (self.last_derivative ** 2) / 50.0 if self.last_derivative > 0.0 else 0.0
        soak_surprise = max(0.0, (self.t_sink_est - 62.0) / 10.0)
        free_energy = thermal_surprise + kinetic_surprise + soak_surprise

        if free_energy > 4.5 or current_temp >= 90.0 or t_projected >= 92.0:
            self.chassis_state = "EXTREME"
            self.min_epp_floor = 128.0
            self.last_epp_output = 255.0
            try:
                pid_path = "/run/talos/talos_daemon.pid"
                if os.path.exists(pid_path):
                    daemon_pid = int(Path(pid_path).read_text(encoding="utf-8").strip())
                    if daemon_pid > 0:
                        os.kill(daemon_pid, signal.SIGRTMIN)
                        emit_log("CRITICAL", "THERMODYNAMIC_GOVERNOR", "Thermal horizon breached; fired SIGRTMIN", pid=daemon_pid, t_cpu=current_temp)
            except Exception as exc:
                emit_log("ERROR", "THERMODYNAMIC_GOVERNOR", "Failed to dispatch SIGRTMIN", error=str(exc))
        elif free_energy > 1.5 or t_projected >= 78.0:
            self.chassis_state = "THROTTLE"
            self.min_epp_floor = 64.0
            self.last_epp_output = max(128.0, min(200.0, 128.0 + (free_energy * 20.0)))
        elif free_energy < 0.2 and current_temp < 60.0:
            self.chassis_state = "FAST_COLD"
            self.min_epp_floor = 32.0
            self.last_epp_output = 32.0
        else:
            self.chassis_state = "NOMINAL"
            self.min_epp_floor = 64.0
            self.last_epp_output = 64.0

        if actuator_success and loop_dt < 0.25:
            self.tactile_spam_integrator = min(50.0, self.tactile_spam_integrator + 1.0)
        else:
            self.tactile_spam_integrator = max(0.0, self.tactile_spam_integrator - 0.5)

        r_kura_damping = 0.15 if (self.tactile_spam_integrator > 15.0 and current_temp > 80.0) else 1.0
        return self.last_epp_output, self.last_derivative, r_kura_damping


class SpriteKerberos(threading.Thread):
    """Autonomic Watchdog Thread isolated on Zen 5 CCD1 (primary physical cores)."""

    def __init__(self, engine, event_bus=None):
        super().__init__(name="cerberus-watchdog", daemon=False)
        self.engine = engine
        self.event_bus = event_bus
        self.stop_event = threading.Event()
        self.lifecycle_lock = threading.RLock()
        self.bio = BioIOS(engine=engine)
        self.pid = ThermodynamicGovernor(TEMP_CPU_TARGET)

        self.health_state = "NORMAL"
        self.critical_reason: Optional[str] = None
        self.defcon_state = 3
        self.actuator_failure_count = 0
        self.sensor_failure_count = 0
        self.plateau_cycle_count = 0
        self.consecutive_torn_reads = 0

        # Cooldown-bounded Cognitive Lock (prevents indefinite renewal — Matrix A02xV10)
        self.cognitive_lock_expiry = 0.0
        self.cognitive_lock_max_temp = 75.0
        self._last_cognitive_lock_grant = 0.0
        self._cognitive_lock_cooldown_s = 15.0

        # Architect Maintenance Lease (pauses soft kills, preserves 95C hard survival — A12xV03)
        self._maintenance_lease_until = 0.0
        self._deep_breath_clamp_active = False

        self.start_time = time.monotonic()
        self.last_triage_event_time = 0.0
        self.last_spin_alert_time = 0.0
        self.rti = RTIEstimator(lambda_0=1.0)
        self.tick_count = 0
        self.success_history: Deque[float] = collections.deque(maxlen=100)
        self.exec_latency_ms: Deque[float] = collections.deque(maxlen=256)
        self._last_energy_to_virtue = 60.0

        # Wire Deep Breath CLAMP_REQUEST / RELEASE_CLAMP event-bus contract (Matrix A10xV01)
        if self.event_bus is not None and hasattr(self.event_bus, "subscribe"):
            try:
                self.event_bus.subscribe("CLAMP_REQUEST", self.handle_clamp_request)
                self.event_bus.subscribe("RELEASE_CLAMP", self.handle_release_clamp)
            except Exception as exc:
                emit_log("WARNING", "CERBERUS", "EventBus subscription failed", error=str(exc))

    def handle_clamp_request(self, _event=None) -> bool:
        with self.lifecycle_lock:
            self._deep_breath_clamp_active = True
            self.bio.apply_preemptive_clamp(True)
            self.bio.apply_epp_state(255)
            emit_log("INFO", "ALLOSTASIS", "CLAMP_REQUEST applied by Cerberus")
            return True

    def handle_release_clamp(self, _event=None) -> bool:
        with self.lifecycle_lock:
            self._deep_breath_clamp_active = False
            self.bio.apply_preemptive_clamp(False)
            emit_log("INFO", "ALLOSTASIS", "RELEASE_CLAMP applied by Cerberus")
            return True

    def set_maintenance_lease(self, duration_s: float = 300.0) -> None:
        with self.lifecycle_lock:
            self._maintenance_lease_until = time.monotonic() + max(0.0, min(3600.0, float(duration_s)))
            emit_log("INFO", "CERBERUS", "Architect Maintenance Lease active (95C survival preserved)", duration_s=duration_s)

    def _is_maintenance_active(self, now: float) -> bool:
        return now < self._maintenance_lease_until or os.path.exists("/run/talos/maintenance_lease")

    def grant_cognitive_lock(self, duration_ms: float = 1500.0, max_temp: float = 82.0) -> bool:
        """Cooldown-bounded temporary thermal override for Eureka crystallization (A02xV10)."""
        with self.lifecycle_lock:
            now = time.monotonic()
            if (now - self._last_cognitive_lock_grant) < self._cognitive_lock_cooldown_s:
                emit_log("WARNING", "CERBERUS", "Cognitive Lock denied: cooldown active")
                return False
            clamped_ms = max(100.0, min(2000.0, float(duration_ms)))
            clamped_temp = max(65.0, min(82.0, float(max_temp)))
            self.cognitive_lock_expiry = now + (clamped_ms / 1000.0)
            self.cognitive_lock_max_temp = clamped_temp
            self._last_cognitive_lock_grant = now
            emit_log("INFO", "CERBERUS", "Cognitive Lock authorized", max_temp=clamped_temp, duration_ms=clamped_ms)
            return True

    @property
    def is_critical(self) -> bool:
        return self.health_state in {"CRITICAL", "EMERGENCY", "SENSOR_BLIND", "ACTUATOR_FAILED"}

    def stop(self) -> None:
        emit_log("INFO", "CERBERUS", "Watchdog graceful shutdown requested.")
        self.stop_event.set()

    def register_lora_merge_success(self) -> None:
        with self.lifecycle_lock:
            current_e2v = float(self._last_energy_to_virtue)
            emit_log("INFO", "CERBERUS", "Phase-Shift of Becoming triggered", baseline_e2v=round(current_e2v, 2))
            if hasattr(self.engine, "conscience") and hasattr(self.engine.conscience, "update_homeostasis_baseline"):
                self.engine.conscience.update_homeostasis_baseline(current_e2v)

    def _classify_actuation(self, results) -> Tuple[bool, bool]:
        """Returns (all_applied_or_degraded, any_hard_failed) using tri-state ActuationOutcome."""
        if not isinstance(results, list):
            return bool(results), not bool(results)
        if not results:
            return True, False
        any_failed = any(getattr(r, "outcome", ActuationOutcome.APPLIED if r.success else ActuationOutcome.FAILED) == ActuationOutcome.FAILED for r in results)
        all_applied = all(bool(getattr(r, "success", False)) for r in results)
        return all_applied, any_failed

    def trigger_brainstem_bypass(self, reason: str, severity: str = "clamp") -> None:
        """
        Soft cognitive bypass (Matrix A08xV03): applies EPP + DVFS clamp without
        false-positive hard kills when unprivileged EPP FDs are DEGRADED_UNAVAILABLE.
        """
        with self.lifecycle_lock:
            emit_log("WARNING", "CERBERUS", "COGNITIVE BYPASS INVOKED", reason=reason, severity=severity)
            epp_res = self.bio.apply_epp_state(255)
            _, epp_failed = self._classify_actuation(epp_res)
            freq_res = self.bio.apply_rapl_brake(True, level=2)
            _, freq_failed = self._classify_actuation(freq_res)
            if epp_failed and freq_failed:
                self.trigger_brainstem_emergency_poweroff("bypass_all_actuators_failed")

    def trigger_brainstem_emergency_poweroff(self, reason: str) -> None:
        with self.lifecycle_lock:
            emit_log("CRITICAL", "CERBERUS", "PHYSICAL EMERGENCY POWEROFF INVOKED", reason=reason)
            self.health_state = "EMERGENCY"
            self.critical_reason = reason
            self._propagate_defcon(1)

            try:
                if hasattr(self.engine, "body") and hasattr(self.engine.body, "preemption_manager"):
                    self.engine.body.preemption_manager.trigger_hard_preemption()
                    emit_log("CRITICAL", "CERBERUS", "Executive Cortex preempted via native GGML abort callback.")
                os.kill(os.getpid(), signal.SIGINT)
            except Exception as exc:
                emit_log("ERROR", "CERBERUS", "Failed to preempt Cortex arrays", error=str(exc))

            self.bio.apply_epp_state(255)
            self.bio.request_emergency_poweroff(reason=reason)

    def _propagate_defcon(self, level: int) -> None:
        self.defcon_state = int(max(1, min(5, level)))
        if self.engine is not None:
            try:
                self.engine.defcon_state = self.defcon_state
                if hasattr(self.engine, "body") and self.engine.body is not None:
                    self.engine.body.defcon_state = self.defcon_state
            except Exception:
                pass

    def _ping_systemd_watchdog(self) -> None:
        """Health-gated WATCHDOG=1 keepalive (withheld on SENSOR_BLIND / EMERGENCY — A10xV10)."""
        if self.health_state in {"EMERGENCY", "SENSOR_BLIND"} or self.sensor_failure_count >= 3:
            return
        notify_socket = os.environ.get("NOTIFY_SOCKET")
        if not notify_socket:
            return
        try:
            addr = ("\0" + notify_socket[1:]) if notify_socket.startswith("@") else notify_socket
            with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
                sock.sendto(b"WATCHDOG=1", addr)
        except OSError:
            pass

    def _publish_advisory(self, payload: dict, level: str = "WARNING") -> bool:
        if self.event_bus is not None and hasattr(self.event_bus, "publish"):
            try:
                self.event_bus.publish(payload)
                return True
            except Exception as exc:
                emit_log("ERROR", "EVENT_BUS", "Failed to publish advisory event", error=str(exc), event=payload)
                return False
        emit_log(level, "ADVISORY", str(payload.get("type", "EVENT")), **payload)
        return True

    def run(self) -> None:
        """Single canonical deterministic 10 Hz watchdog loop isolated on Zen 5 CCD1."""
        try:
            ccd1_cores = set(self.bio.ccd_topology.get("ccd1_primary", list(range(8, 16))))
            try:
                os.sched_setaffinity(0, ccd1_cores)
                emit_log("INFO", "CERBERUS", "Watchdog isolated to Zen 5 CCD1 primary cores", cores=sorted(ccd1_cores))
            except (PermissionError, AttributeError, OSError):
                pass
            try:
                os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(99))
                emit_log("INFO", "CERBERUS", "Watchdog elevated to SCHED_FIFO(99)")
            except (PermissionError, AttributeError, OSError):
                emit_log("INFO", "CERBERUS", "Running unprivileged (SCHED_FIFO delegated to talos-npu-brainstem)")

            emit_log("INFO", "CERBERUS", "Autonomic Watchdog active", t_target_c=self.pid.target)
            last_loop_time = time.monotonic()
            next_tick = last_loop_time
            actuator_success = True

            while not self.stop_event.is_set():
                tick_start = time.monotonic()
                dt = max(0.001, tick_start - last_loop_time)
                last_loop_time = tick_start
                event_emitted = False

                self._ping_systemd_watchdog()

                # 1. Read canonical 256B TLS2 SHM strictly read-only BEFORE BioIOS control step
                current_r = 1.0
                current_sat = 1.0
                live_certx_drift = float(getattr(self.engine, "certx_drift", 0.0)) if self.engine is not None else 0.0
                npu_brake_vote = 0
                npu_thermal_token = 100

                if self.engine is not None and getattr(self.engine, "shm_telemetry", None) is not None:
                    snap_shm = read_biophysical_state_seqlock(self.engine.shm_telemetry.buf)
                    if snap_shm is not None:
                        self.consecutive_torn_reads = 0
                        current_r = float(snap_shm.kuramoto_r)
                        current_sat = float(snap_shm.satisfaction)
                        live_certx_drift = float(snap_shm.certx_drift_d)
                        npu_brake_vote = int(snap_shm.npu_ext.npu_brake_vote)
                        npu_thermal_token = int(snap_shm.npu_ext.npu_thermal_token)
                    else:
                        self.consecutive_torn_reads += 1
                        if self.consecutive_torn_reads in (1, 10, 50):
                            emit_log("WARNING", "CERBERUS", "Torn/unavailable TLS2 SHM read; relying on direct BioIOS sensors", torn_streak=self.consecutive_torn_reads)

                if not (0.0 <= current_r <= 1.0) or math.isnan(current_r):
                    current_r = 1.0
                if not (0.0 <= current_sat <= 1.0) or math.isnan(current_sat):
                    current_sat = 1.0

                # 2. Poll physical hardware with real certx_drift & live Kuramoto r (Matrix A08xV00)
                try:
                    snapshot = self.bio.get_temperatures(certx_drift=live_certx_drift, live_kuramoto_r=current_r)
                    self.sensor_failure_count = 0
                except Exception as exc:
                    self.sensor_failure_count += 1
                    emit_log("ERROR", "CERBERUS", "Sensor pipeline failure", count=self.sensor_failure_count, error=str(exc))
                    if self.sensor_failure_count >= 5:
                        self.health_state = "SENSOR_BLIND"
                        self.trigger_brainstem_emergency_poweroff(reason="sensor_blind")
                        break
                    self.stop_event.wait(timeout=1.0)
                    continue

                # Forward 12D Pareto-floor weights to Phronesis conscience if wired (Matrix A07xV05)
                if snapshot.virtue_weights is not None and self.engine is not None and hasattr(self.engine, "conscience"):
                    try:
                        self.engine.conscience.external_virtue_weights = snapshot.virtue_weights
                    except Exception:
                        pass

                # 3. Validate hardware state & propagate DEFCON 1..5 (Matrix A10xV05)
                defcon = snapshot.defcon_level
                if npu_brake_vote >= 2:
                    defcon = min(defcon, 2)
                elif npu_brake_vote == 1:
                    defcon = min(defcon, 3)
                self._propagate_defcon(defcon)

                critical_states = {SystemState.EMERGENCY, SystemState.SENSOR_BLIND, SystemState.ACTUATOR_FAILED}
                degraded_states = {
                    SystemState.DEGRADED_ACTUATORS,
                    SystemState.DEGRADED_POWER_TELEMETRY,
                    SystemState.DEGRADED_SENSORS,
                    SystemState.THERMAL_THROTTLE,
                }
                if snapshot.state in critical_states:
                    self.health_state = "CRITICAL"
                    self.trigger_brainstem_emergency_poweroff(reason=f"hardware_state_{snapshot.state.name.lower()}")
                    break
                elif snapshot.state in degraded_states:
                    self.health_state = "DEGRADED"
                else:
                    self.health_state = "NORMAL"

                t_cpu = snapshot.cpu_temp_c
                wattage = snapshot.package_power_w
                hard_power_w = float(HARDWARE_PROFILE.get("package_power_hard_kill_w", 150.0))

                # Absolute 95C / 150W survival ceiling (never bypassed by maintenance lease!)
                if t_cpu >= TEMP_CPU_MAX or wattage > hard_power_w:
                    emit_log("CRITICAL", "CERBERUS", "Thermal/power event horizon breached", t_cpu=t_cpu, power_w=wattage)
                    self.trigger_brainstem_emergency_poweroff(reason=f"homeostatic_breach_Tdie_{t_cpu:.1f}_P{wattage:.1f}")
                    break

                # 4. Bounded Thermodynamic Cost of Thought & Parasitic Spin Detection (A02xV05, A02xT12)
                energy_to_virtue = min(1500.0, wattage / max(0.10, current_sat))
                self._last_energy_to_virtue = energy_to_virtue

                parasitic_spin = bool(t_cpu > 68.0 and snapshot.gfx_activity_pct < 5.0 and wattage > 35.0)
                if parasitic_spin and (tick_start - self.last_spin_alert_time) > 15.0:
                    self._publish_advisory({
                        "type": "PARASITIC_SPIN_DETECTED",
                        "t_cpu": t_cpu,
                        "power_w": wattage,
                        "gfx_activity_pct": snapshot.gfx_activity_pct,
                        "timestamp": tick_start,
                    })
                    self.last_spin_alert_time = tick_start

                # Allostatic plateau surplus token
                p_min = float(HARDWARE_PROFILE.get("plateau_min_c", 45.0))
                p_max = float(HARDWARE_PROFILE.get("plateau_max_c", 60.0))
                p_req = int(HARDWARE_PROFILE.get("plateau_cycles_req", 100))
                if (p_min <= t_cpu <= p_max) and (snapshot.state == SystemState.NORMAL) and (current_r >= 0.95) and npu_brake_vote == 0:
                    self.plateau_cycle_count += 1
                    if self.plateau_cycle_count >= p_req:
                        self._publish_advisory({"type": "ENERGY_SURPLUS_TOKEN", "t_cpu": t_cpu, "r_kura": current_r, "timestamp": tick_start}, level="INFO")
                        self.plateau_cycle_count = 0
                else:
                    self.plateau_cycle_count = 0

                if (
                    not snapshot.power_degraded
                    and energy_to_virtue > 120.0
                    and t_cpu > 70.0
                    and (tick_start - self.last_triage_event_time > 5.0)
                ):
                    self._publish_advisory({
                        "type": "VRAM_LOAD_SHEDDING_REQUESTED",
                        "energy_to_virtue": energy_to_virtue,
                        "t_cpu": t_cpu,
                        "timestamp": tick_start,
                    })
                    event_emitted = True
                    self.last_triage_event_time = tick_start

                # 5. Thermodynamic MPC + Cognitive Lock + NPU Brake Harmonization
                if tick_start < self.cognitive_lock_expiry and t_cpu <= self.cognitive_lock_max_temp and npu_brake_vote == 0:
                    epp_val = self.pid.min_epp_floor
                    temp_momentum = 0.0
                    r_kura_damping = 1.0
                else:
                    if tick_start < self.cognitive_lock_expiry and t_cpu > self.cognitive_lock_max_temp:
                        emit_log("WARNING", "CERBERUS", "Cognitive Lock broken by thermal excursion", t_cpu=t_cpu)
                        self.cognitive_lock_expiry = 0.0
                    epp_val, temp_momentum, r_kura_damping = self.pid.update(t_cpu, dt, actuator_success, package_power_w=wattage)

                eff_r = current_r * r_kura_damping
                raw_bias = max(0.0, min(80.0, (1.0 - eff_r) * 45.0))
                if temp_momentum <= 0.0:
                    decay_scalar = max(0.0, (t_cpu - 45.0) / max(1.0, self.pid.target - 45.0))
                    cognitive_throttle_bias = raw_bias * decay_scalar
                else:
                    cognitive_throttle_bias = raw_bias

                if self._deep_breath_clamp_active or npu_brake_vote >= 2:
                    final_epp = 255.0
                elif (tick_start - self.start_time) < 30.0 and t_cpu >= 65.0:
                    final_epp = 255.0
                else:
                    final_epp = max(epp_val, cognitive_throttle_bias)
                    if npu_brake_vote == 1:
                        final_epp = max(final_epp, 192.0)

                # 6. Actuate EPP with tri-state check (DEGRADED_UNAVAILABLE != hard fault)
                epp_results = self.bio.apply_epp_state(final_epp)
                _, epp_hard_failed = self._classify_actuation(epp_results)
                actuator_success = not epp_hard_failed
                self.success_history.append(1.0 if actuator_success else 0.0)
                exec_success_rate = sum(self.success_history) / max(1, len(self.success_history))

                if epp_hard_failed:
                    self.actuator_failure_count += 1
                    emit_log("ERROR", "ACTUATOR", "EPP actuation write failed", requested_epp=final_epp)
                    if not self._is_maintenance_active(tick_start):
                        self.health_state = "ACTUATOR_FAILED"

                # 7. RTI & Coherence Advisories
                if self.engine is not None and hasattr(self.engine, "last_inference_latency_ms"):
                    dt_measured = float(self.engine.last_inference_latency_ms) / 1000.0
                    m_s = self.rti.update(dt_measured, dt)
                    is_lagging = self.rti.dt_baseline is not None and dt_measured > (self.rti.dt_baseline * 2.0)
                    if m_s < 0.2 and is_lagging and (tick_start - self.last_triage_event_time > 10.0):
                        self._publish_advisory({"type": "COGNITIVE_TRIAGE_REQUESTED", "m_s": m_s, "timestamp": tick_start})
                        event_emitted = True
                        self.last_triage_event_time = tick_start

                if eff_r < 0.60 and (tick_start - self.last_triage_event_time > 10.0):
                    self._publish_advisory({"type": "PHASE_RESET_REQUESTED", "r_kura": eff_r, "timestamp": tick_start}, level="CRITICAL")
                    event_emitted = True
                    self.last_triage_event_time = tick_start

                if self.engine is not None and hasattr(self.engine, "thermal_state"):
                    self.engine.thermal_state = f"EPP:{int(final_epp)}"

                # 8. Measure true loop execution time (FIXED: t_exec > 50 ms vs 100 ms poll period — A03xV00)
                exec_ms = (time.monotonic() - tick_start) * 1000.0
                self.exec_latency_ms.append(exec_ms)
                if exec_ms > 50.0:
                    emit_log("WARNING", "CERBERUS", "Watchdog tick execution overrun (>50 ms)", exec_ms=round(exec_ms, 2))

                self.tick_count += 1
                if self.tick_count % 50 == 0:
                    sorted_lat = sorted(self.exec_latency_ms)
                    p99_ms = sorted_lat[min(len(sorted_lat) - 1, int(len(sorted_lat) * 0.99))] if sorted_lat else 0.0
                    ws = WatchdogSnapshot(
                        t_cpu=t_cpu,
                        package_power_w=wattage,
                        epp_pid=epp_val,
                        epp_cognitive_bias=cognitive_throttle_bias,
                        epp_final=final_epp,
                        hardware_state=snapshot.state.name,
                        pid_chassis_state=self.pid.chassis_state,
                        scheduler_stall_count=self.pid.scheduler_stall_count,
                        sensor_failure_count=self.sensor_failure_count,
                        is_critical=self.is_critical,
                        critical_reason=self.critical_reason,
                        actuator_success=actuator_success,
                        execution_success_rate=exec_success_rate,
                        cognitive_event_emitted=event_emitted,
                        r_kura=eff_r,
                        energy_to_virtue=energy_to_virtue,
                        loop_dt=dt,
                        exec_ms=round(exec_ms, 3),
                        exec_p99_ms=round(p99_ms, 3),
                        defcon_level=self.defcon_state,
                        npu_brake_vote=npu_brake_vote,
                        npu_thermal_token=npu_thermal_token,
                        power_degraded=snapshot.power_degraded,
                        parasitic_spin=parasitic_spin,
                    )
                    emit_log("INFO", "WATCHDOG_SNAPSHOT", "State serialization", snapshot=asdict(ws))

                # 9. True C2/C6 sleep via stop_event.wait() (zero active Python CPU burn — A02xV01, A03xV10)
                next_tick += 0.1
                now_after = time.monotonic()
                if now_after > next_tick + 1.0:
                    next_tick = now_after
                sleep_time = max(0.0, next_tick - now_after)
                if sleep_time > 0.0:
                    self.stop_event.wait(timeout=sleep_time)
        finally:
            with self.lifecycle_lock:
                self.bio.close()
                emit_log("INFO", "CERBERUS", "Actuator resources safely released.")
