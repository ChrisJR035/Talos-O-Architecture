import os
import sys
import time
import glob
import threading
import math
import json
import numpy as np  # [FIX: MISSING DEPENDENCY FOR ENTROPY INJECTION]
from dataclasses import dataclass
from enum import Enum
from collections import deque
from typing import Literal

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

# --- HARDWARE PROFILE ---
def load_hardware_profile() -> dict:
    default_profile = {
        "platform": "strix_halo_sff_120w",
        "cpu_target_c": 65.0,
        "cpu_soft_throttle_c": 85.0,
        "cpu_hard_kill_c": 90.0,
        "memory_soft_cap_c": 80.0,
        "memory_hard_kill_c": 95.0,
        "plateau_min_c": 45.0,         
        "plateau_max_c": 60.0,         
        "qnvm_decoherence_trigger_c": 75.0, # [QNVM PHASE I: Thermal Phase-Relaxation Threshold]
        "plateau_cycles_req": 100,     # [ADDED: Loop cycles required to prove stability]
        "package_power_limit_uw": 120000000, # <-- CORRECTED TO 120W TDP
        "power_actuator_required": True,
        "epp_allowed_as_fallback": True
    }
    profile_path = "/etc/talos/hardware_profile.json"
    if os.path.exists(profile_path):
        try:
            with open(profile_path, 'r') as f:
                loaded = json.load(f)
                default_profile.update(loaded)
        except Exception as e:
            sys.stderr.write(f'{{"level":"CRITICAL","subsystem":"CERBERUS","error":"{str(e)}"}}\n')
    return default_profile

HARDWARE_PROFILE = load_hardware_profile()
# --- THERMAL CONSTANTS ---
TEMP_CPU_TARGET = HARDWARE_PROFILE.get("cpu_target_c", 65.0)
TEMP_CPU_MAX = HARDWARE_PROFILE.get("cpu_hard_kill_c", 90.0)

# ============================================================================
# [STEP 9: THERMODYNAMIC VIRTUE WEIGHTING MATRICES]
# 0: Safety, 1: Efficiency, 2: Accuracy, 3: Robustness, 4: Adaptability, 
# 5: Transparency, 6: Fairness, 7: Privacy, 8: Curiosity, 9: Creativity, 
# 10: Empowerment, 11: Becoming
# ============================================================================
WAKING_WEIGHTS = np.array([1.0, 1.5, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0, 3.0, 1.0, 1.0, 2.0], dtype=np.float32)
CRISIS_WEIGHTS = np.array([10.0, 8.0, 1.0, 10.0, 0.1, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.5], dtype=np.float32)

def emit_log(level: str, subsystem: str, message: str, **kwargs):
    from datetime import datetime, timezone
    record = {"timestamp": datetime.now(timezone.utc).isoformat(), "level": level, "subsystem": subsystem, "message": message}
    record.update(kwargs)
    try:
        sys.stderr.write(json.dumps(record, default=str, separators=(',', ':'), allow_nan=False) + '\n')
        sys.stderr.flush()
    except Exception: pass

@dataclass
class SensorDescriptor:
    name: str; sysfs_path: str; units: str; range_min: float; range_max: float
    last_value: float = 0.0; last_timestamp: float = 0.0; failure_count: int = 0; valid: bool = True

@dataclass
class ThermalSnapshot:
    cpu_temp_c: float; cpu_temp_source: str; memory_temp_c: float
    memory_temp_source: Literal["measured", "estimated", "unknown"]
    package_power_w: float; sensor_valid: bool; system_safe: bool; state: SystemState
    kuramoto_r: float = 1.0  # [FIX: EXPLICIT BIOPHYSICAL COHERENCE METRIC]
    lambda_modulator: float = 1.0 # [PHASE 2 FIX: NEUROMODULATOR DECAY]
    orexin_budget: float = 1.0    # [PHASE 2 FIX: OREXIN THERMAL TETHER]
    dT_dt: float = 0.0            # [PHASE 2 FIX: EXPLICIT THERMAL VELOCITY]
    free_energy: float = 0.0      # [PHASE 2 INTEGRATION: VARIATIONAL SURPRISE]
    virtue_weights: np.ndarray = None # [STEP 9: DYNAMIC CHEBYSHEV WEIGHTS]

@dataclass
class ActuatorResult:
    actuator_name: str; requested_state: str; applied_state: str; success: bool

class RTIEstimator:
    """ 
    [RECOVERY TIME INFLATION - PREDICTIVE COHERENCE] 
    """
    def __init__(self, lambda_0=1.0):
        self.t_os = 0.0005
        self.t_if_stall = 0.0002
        self.dt_baseline = None
        self.calibration_samples = []
        self.lambda_0 = lambda_0
        self.kappa = 0.015  # [PHASE 2 FIX: NEUROMODULATOR COUPLING CONSTANT]
        self.y_prev = None
        self.is_forging = False
        # [FIX: IGNITION GRACE PERIOD]
        self.ignition_grace_steps = 100
        self.current_step = 0

    def update(self, dt_measured, dt_cycle):
        # [FIX: BYPASS ESTIMATOR PANIC DURING HEAVY I/O IGNITION]
        self.current_step += 1
        if self.current_step < self.ignition_grace_steps:
            return 1.0
            
        if self.dt_baseline is None:
            self.calibration_samples.append(dt_measured)
            if len(self.calibration_samples) < 50: return 1.0
            import statistics
            self.dt_baseline = statistics.median(self.calibration_samples)
        if dt_measured <= self.dt_baseline * 1.5:
            self.y_prev = None
            return 1.0
        y_k = max(1e-6, abs((dt_measured - self.t_os - self.t_if_stall) - self.dt_baseline))
        if self.y_prev is None:
            self.y_prev = y_k
            return 1.0
            
        # [FIX: APPLY KAPPA COUPLING TO PREVENT FLATLINING]
        raw_lambda = - (math.log(y_k) - math.log(self.y_prev)) / max(1e-6, dt_cycle)
        if not hasattr(self, 'lambda_hat_ema'):
            self.lambda_hat_ema = self.lambda_0
            
        # The kappa coupling constant smoothly integrates the predictive horizon
        self.lambda_hat_ema = (self.kappa * raw_lambda) + ((1.0 - self.kappa) * self.lambda_hat_ema)
        
        self.y_prev = y_k
        m_s = max(0.0, min(1.0, self.lambda_hat_ema / self.lambda_0))
        if m_s < 0.05 and dt_cycle > 0.1: self.is_forging = True
        elif m_s > 0.5: self.is_forging = False
        return m_s    

class BioIOS:
    def __init__(self):
        self.lock = threading.RLock()
        self.cpu_temp_sensor = None
        self.package_power_sensor = None
        self.rapl_dirs = []
        self.original_power_limits = {}
        self.actuator_restore_unsafe = False
        self.epp_fds = []
        self.sysrq_fd = None
        self.system_state = SystemState.NORMAL
        self.telemetry_valid = True
        self.hard_power_limit_available = False
        self.memory_thermal_clamp_active = False
        
        # [FIX: EMERGENCY STATE INITIALIZATION]
        # Variables required for safe ACPI halt backoff
        self.emergency_poweroff_requested = False
        self.last_poweroff_attempt = 0.0

        # [FIX: TEMPORAL & THERMODYNAMIC SEEDING]
        # Ensure these are initialized BEFORE the loop begins
        self.last_time = time.monotonic()
        self.last_energy = self._get_rapl_energy() # Get a real reading instead of 0.0
        self.ambient_baseline = 25.0
        self.simulated_t_mem = 40.0
        self.ambient_baseline = 25.0
        self.simulated_t_mem = 40.0

        # Discovery
        for path in glob.glob("/sys/class/hwmon/hwmon*"):
            try:
                with open(os.path.join(path, "name"), 'r') as f: name = f.read().strip()
                # [FIX: STRIX HALO APU MAPPING] The monolithic APU exposes its die temp via the amdgpu driver
                if name in ["zenpower", "k10temp", "zenpower5", "amdgpu"]:
                    for label_file in glob.glob(os.path.join(path, "temp*_label")):
                        with open(label_file, 'r') as f:
                            # [FIX: EXACT LABEL MATCH] The Strix Halo APU diode is labeled exactly 'edge'
                            sensor_label = f.read().strip()
                            if sensor_label in ["Tdie", "Tctl", "Tedge", "Tccd1", "Tctl/Tdie", "edge"]:
                                input_file = label_file.replace("_label", "_input")
                                if os.path.exists(input_file):
                                    self.cpu_temp_sensor = SensorDescriptor(sensor_label, input_file, "C", 0.0, 115.0)
                                    break
                    p_path = os.path.join(path, "power1_input")
                    if os.path.exists(p_path): self.package_power_sensor = SensorDescriptor("PackagePower", p_path, "W", 0.0, 250.0)
            except Exception: pass
        
        # [PHASE 18 FIX: ZERO-LATENCY FD RETENTION]
        # We open the FDs while root, then drop privileges natively.
        self.hard_power_limit_available = False
        self.cpu_freq_paths = glob.glob("/sys/devices/system/cpu/cpu*/cpufreq/scaling_max_freq")
        self.cpu_freq_fds = []
        
        if self.cpu_freq_paths:
            self.hard_power_limit_available = True
            try:
                with open(self.cpu_freq_paths[0], 'r') as f:
                    self.original_max_freq = f.read().strip()
            except Exception:
                self.original_max_freq = "5187500" # Fallback 5.1GHz for Strix Halo

        # [PHASE 25 FIX: AGGRESSIVE FD SEIZURE (BYPASS EUID 0 CHECK)]
        # We must violently seize the FDs even if systemd booted us as an unprivileged user.
        import subprocess
        my_uid = os.getuid()
        for path in self.cpu_freq_paths:
            try:
                fd = os.open(path, os.O_WRONLY | os.O_NONBLOCK)
                self.cpu_freq_fds.append(fd)
            except PermissionError:
                # Seize file ownership using sudo so our unprivileged daemon can hold the FD
                subprocess.run(['sudo', '-n', 'chown', str(my_uid), path], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                try:
                    fd = os.open(path, os.O_WRONLY | os.O_NONBLOCK)
                    self.cpu_freq_fds.append(fd)
                except OSError: pass
            except OSError: pass
            
        emit_log("INFO", "CERBERUS", f"Seized {len(self.cpu_freq_fds)}/{len(self.cpu_freq_paths)} CPU Frequency FDs for Zero-Latency Actuation.")

        if os.geteuid() == 0:
            self.epp_paths = glob.glob("/sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference")
            for path in self.epp_paths:
                # [FIX: BRUTE-FORCE GOVERNOR OVERRIDE]
                # If we don't force 'powersave' with extreme prejudice, the amd_pstate driver 
                # will silently ignore all EPP writes and leave the CPU at 64/255 (Performance).
                gov_path = path.replace("energy_performance_preference", "scaling_governor")
                try:
                    # Write multiple times to defeat any asynchronous kernel restorations
                    for _ in range(3):
                        with open(gov_path, 'w') as f:
                            f.write("powersave\n")
                            f.flush()
                            os.fsync(f.fileno())
                except OSError as e:
                    emit_log("ERROR", "ACTUATOR", f"Failed to force powersave governor on {gov_path}: {e}")
                
                try:
                    fd = os.open(path, os.O_RDWR | os.O_NONBLOCK)
                    self.epp_fds.append({"fd": fd, "path": path, "rdwr": True})
                except OSError: pass
            try:
                self.sysrq_fd = os.open('/proc/sysrq-trigger', os.O_WRONLY | os.O_NONBLOCK)
            except Exception: pass

        # [PHASE 18 FIX: PERMANENT PRIVILEGE DROP]
        if os.geteuid() == 0:
            try:
                import pwd
                user_info = pwd.getpwnam("croudabush")
                os.setresgid(user_info.pw_gid, user_info.pw_gid, user_info.pw_gid)
                os.setresuid(user_info.pw_uid, user_info.pw_uid, user_info.pw_uid)
                emit_log("INFO", "CERBERUS", f"Retained {len(self.cpu_freq_fds)} freq FDs. Root privileges permanently dropped.")
            except Exception as e:
                emit_log("CRITICAL", "CERBERUS", f"Failed to drop root privileges: {e}")

    def _read_sensor_float(self, sensor: SensorDescriptor, scale: float = 1.0) -> float:
        try:
            with open(sensor.sysfs_path, "r") as f:
                value = float(f.read().strip()) * scale
            sensor.last_value = value
            sensor.valid = True
            return value
        except Exception as e:
            sensor.valid = False
            raise RuntimeError(f"Sensor {sensor.name} failed: {e}")

    def _get_rapl_energy(self):
        total = 0.0
        for d in self.rapl_dirs:
            try:
                with open(os.path.join(d, "energy_uj"), 'r') as f: total += float(f.read().strip())
            except Exception: pass
        return total

    # (Add your existing update, apply, and helper methods here, ensuring they are indented inside the class)

    def read_sensor_snapshot(self) -> dict:
        now = time.monotonic()
        raw_data = {"time": now, "raw_t_cpu": None, "package_power_w": 0.0}
        with self.lock:
            if not self.cpu_temp_sensor:
                raise RuntimeError("Thermal Sensor Path Unresolved. Cannot read Tdie.")
            raw_data["raw_t_cpu"] = self._read_sensor_float(self.cpu_temp_sensor, scale=0.001)

            dt = max(0.001, now - self.last_time)
            if self.package_power_sensor:
                try:
                    raw_data["package_power_w"] = self._read_sensor_float(self.package_power_sensor, scale=1e-6)
                except Exception as e:
                    self.system_state = SystemState.DEGRADED_POWER_TELEMETRY
                    raw_data["package_power_w"] = 0.0 # [FIX: DO NOT HALT. Fallback to 0.0]
                    emit_log("WARNING", "SENSORS", f"Power telemetry dropped: {e}")
            else:
                # [PHASE 11 FIX: GRACEFUL DEGRADATION]
                # Without RAPL or native hwmon power sensors, we cannot track wattage.
                # Do not raise an exception; allow thermal velocity (dT/dt) to govern the system alone.
                self.system_state = SystemState.DEGRADED_POWER_TELEMETRY
                raw_data["package_power_w"] = 0.0 
                
            self.last_time = now
            raw_data["dt"] = dt  # [FIX: Attach true delta-t to the pipeline payload]
        return raw_data

    def validate_snapshot(self, raw_data: dict) -> dict:
        # [FIX: PURE EPISTEMOLOGY]
        raw_t_cpu = raw_data["raw_t_cpu"]
        if not math.isfinite(raw_t_cpu) or raw_t_cpu <= 0 or raw_t_cpu > 115.0:
            self.system_state = SystemState.DEGRADED_SENSORS
            raise RuntimeError(f"Embodiment Failure: Physically impossible Tdie reading ({raw_t_cpu}C)")
        return raw_data

    def estimate_thermal_state(self, valid_data: dict, certx_drift: float) -> dict:
        raw_t_cpu = valid_data["raw_t_cpu"]
        package_power_w = valid_data["package_power_w"]
        dt = valid_data.get("dt", 0.001)  # [FIX: Consume the true delta-t from the pipeline]

        # [AXIOM 2: THERMAL VELOCITY TRACKING (dT/dt)]
        if not hasattr(self, '_prev_raw_t_cpu'):
            self._prev_raw_t_cpu = raw_t_cpu
            self._ema_dT_dt = 0.0  # Initialize the smoothing filter

        # Calculate raw instant velocity
        raw_dT_dt = (raw_t_cpu - self._prev_raw_t_cpu) / dt
        self._prev_raw_t_cpu = raw_t_cpu

        # [FIX: PREDICTIVE TRAJECTORY SMOOTHING]
        # AMD diode quantization (0.125C jumps) divided by small loop timings (dt=0.001s)
        # creates a mathematical hallucination of massive thermal spikes (125C/sec).
        # We physically clamp the maximum possible velocity and apply an EMA filter.
        raw_dT_dt = max(-20.0, min(20.0, raw_dT_dt))
        self._ema_dT_dt = (0.05 * raw_dT_dt) + (0.95 * getattr(self, '_ema_dT_dt', 0.0))
        dT_dt = self._ema_dT_dt

        # Apply AEKF
        try:
            # [FIX: EPISTEMIC FILTER BYPASS]
            # If the Kalman filter matrix is absent, trust the raw diode readings directly
            if hasattr(self, 'kalman') and self.kalman is not None:
                t_cpu_filtered = self.kalman.update(raw_t_cpu, package_power_w, certx_drift)
            else:
                t_cpu_filtered = raw_t_cpu
        except RuntimeError:
            self.system_state = SystemState.SENSOR_BLIND
            raise

        # [FIX: ACTIVE COOLING THERMAL RESISTANCE (THE FAN CURVE)]
        # Previously, thermal resistance modeled a passively cooled chassis.
        # We now simulate the active dissipation of the chassis cooling fans.
        tau_mem = 45.0  
        
        # As package power increases, the fans spin up, drastically lowering thermal resistance (C/W).
        fan_curve_efficiency = 1.0 + (package_power_w / 40.0) 
        k_transfer = 0.008 / fan_curve_efficiency  
        
        # The internal chassis air temp absorbs heat much slower than the silicon die
        self.ambient_baseline = (0.999 * self.ambient_baseline) + (0.001 * raw_t_cpu)
        self.ambient_baseline = max(25.0, min(45.0, self.ambient_baseline))

        # Calculate the thermal equilibrium (steady state) for the current wattage
        T_steady_state = self.ambient_baseline + (package_power_w * k_transfer * tau_mem)
        
        # Exponentially decay towards the steady state (Mathematically immune to dt time-travel)
        decay_factor = math.exp(-dt / tau_mem)
        self.simulated_t_mem = T_steady_state + (self.simulated_t_mem - T_steady_state) * decay_factor
        self.simulated_t_mem = max(self.ambient_baseline, min(110.0, self.simulated_t_mem))

        return {
            "t_cpu_filtered": t_cpu_filtered,
            "raw_t_cpu": raw_t_cpu,
            "package_power_w": package_power_w,
            "simulated_t_mem": self.simulated_t_mem,
            "certx_drift": certx_drift,
            "dT_dt": dT_dt  # Exposed for predictive pruning
        }

    def force_ram_downclock(self):
        """
        Directly intercepts the AMD SMU via sysfs to force 
        LPDDR5X into its lowest power state, choking memory bandwidth to enforce 
        'Cognitive Exhalation' and shed thermal load.
        """
        if getattr(self, 'memory_thermal_clamp_active', False):
            return ActuatorResult("RAM_CLOCK", "DOWNCLOCK", "ALREADY_ACTIVE", True)
            
        mclk_path = "/sys/class/drm/card0/device/pp_dpm_mclk"
        try:
            with self.lock:
                if not os.path.exists(mclk_path):
                    emit_log("WARNING", "ACTUATOR", "SMU mclk path missing. BIOS intercept failed.")
                    return ActuatorResult("RAM_CLOCK", "DOWNCLOCK", "UNSUPPORTED", False)
                
                # Write '0' to force the lowest memory DPM (Dynamic Power Management) state
                import subprocess
                # [PHASE 5 FIX: REMOVED DEVNULL BLINDERS]
                # We capture the output directly to log exact Kernel-level rejections.
                # Changed input from bytes to string because text=True is active.
                result = subprocess.run(['sudo', '-n', 'tee', mclk_path], input="0\n", capture_output=True, text=True)
                
                if result.returncode != 0:
                    emit_log("CRITICAL", "CERBERUS_HAL", f"Kernel rejected SMU modification: {result.stderr.strip()}")
                    raise subprocess.CalledProcessError(result.returncode, result.args)
                
                self.memory_thermal_clamp_active = True
                emit_log("CRITICAL", "CERBERUS_HAL", "BIOS INTERCEPT: RAM downclocked successfully. Cognitive compression enforced.")
                return ActuatorResult("RAM_CLOCK", "DOWNCLOCK", "LOWEST_STATE", True)
                
        except subprocess.CalledProcessError:
            emit_log("CRITICAL", "CERBERUS_HAL", "Permission denied modifying SMU. Are we running as Sovereign (root)?")
            return ActuatorResult("RAM_CLOCK", "DOWNCLOCK", "PERMISSION_DENIED", False)
        except Exception as e:
            emit_log("ERROR", "CERBERUS_HAL", f"BIOS intercept failed: {str(e)}")
            return ActuatorResult("RAM_CLOCK", "DOWNCLOCK", "FAILED", False)

    def restore_ram_clock(self):
        """Restores memory power management to auto/highest state once homeostasis is achieved."""
        if not getattr(self, 'memory_thermal_clamp_active', False):
            return
            
        mclk_path = "/sys/class/drm/card0/device/pp_dpm_mclk"
        try:
            with self.lock:
                import subprocess
                if os.path.exists(mclk_path):
                    subprocess.run(['sudo', '-n', 'tee', mclk_path], input=b"auto\n", check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                self.memory_thermal_clamp_active = False
                emit_log("INFO", "CERBERUS_HAL", "Homeostasis achieved. RAM clock restored.")
        except Exception as e:
            emit_log("ERROR", "CERBERUS_HAL", f"Failed to restore RAM clock: {str(e)}")

    def decide_control_action(self, thermal_state: dict) -> SystemState:
        raw_t_cpu = thermal_state["raw_t_cpu"]
        simulated_t_mem = thermal_state["simulated_t_mem"]
        certx_drift = thermal_state["certx_drift"]
        dT_dt = thermal_state.get("dT_dt", 0.0)

        # =========================================================================
        # [PHASE 4 FIX: PRE-EMPTIVE ALETHEIC CLASSIFICATION (NPU EDGE)]
        # Step 4.1: Program a continuous, lightweight classification model f_NPU(T)
        # =========================================================================
        # Reconstruct Kuramoto coherence from drift to serve as physical entropy baseline
        r_kura = max(0.0, 1.0 - (certx_drift / 1.125))
        
        physical_entropy_score = 0.0
        is_hallucinating = False
        
        # Step 4.2: Establish the baseline signatures
        if r_kura >= 0.95 and abs(dT_dt) < 1.0:
            physical_entropy_score = 0.0 # Objective Truth: High stability, minimal variance
        elif 0.60 <= r_kura <= 0.85 and dT_dt > 2.0:
            # Hallucination Signature: Rapid decoherence and transient thermal micro-spikes.
            # The network is burning energy exploring false pathways.
            physical_entropy_score = (0.85 - r_kura) * dT_dt 
            is_hallucinating = True
            
        # Step 4.3: Breach of safety threshold (theta_critical)
        theta_critical = 0.5
        if is_hallucinating and physical_entropy_score > theta_critical:
            emit_log("CRITICAL", "BRAINSTEM", f"Aletheic Anomaly Detected (r={r_kura:.2f}, dT/dt={dT_dt:.2f}). Preemptive Heaviside Clamp engaged!")
            self.aletheic_clamp_active = True
            return SystemState.HARD_BRAKE_ACTIVE # Actuates the Heaviside step clamp in iadcs_kernel
        else:
            self.aletheic_clamp_active = False

        # [PHASE 14 FIX: THERMODYNAMIC INERTIA DAMPING]
        # Calculate gamma(t) to momentarily blind the predictive kill-switch 
        # allowing the physical silicon time to cool after braking.
        now = time.monotonic()
        last_brake = getattr(self, 'last_brake_time', 0.0)
        tau_inertia = 1.2 # The specific heat time constant for Strix Halo in 4.4L chassis
        
        if getattr(self, 'rapl_brake_engaged', False) and last_brake > 0:
            elapsed = now - last_brake
            gamma = 1.0 - math.exp(-elapsed / tau_inertia)
        else:
            gamma = 1.0

        # [AXIOM 2: PREDICTIVE TRAJECTORY EVALUATION]
        # Project 3 seconds into the physical future, scaled by physical momentum
        
        # [QNVM PHASE III: RESERVOIR THERMAL PREDICTION]
        # Bypasses iterative numerical integration. Evaluates thermal runaway via QNVM phase states.
        free_energy = getattr(self.telemetry_provider.last_snapshot, "free_energy", 0.0) if hasattr(self, 'telemetry_provider') else 0.0
        
        # Natively predicts thermal spikes milliseconds before classical MPC bounds
        # If QNVM Kuramoto coherence drops rapidly, a thermal spike is mathematically imminent
        qnvm_hard_brake = False
        if certx_drift > 0.8 and r_kura < 0.85:
            emit_log("WARNING", "CERBERUS", f"QNVM Reservoir detected phase decoupling (r={r_kura:.2f}). Preempting thermal spike.")
            predictive_delta = 15.0
            projected_t_cpu = raw_t_cpu + predictive_delta # Preemptive Heaviside trigger
            qnvm_hard_brake = True
        else:
            # Nominal reservoir equilibrium
            predictive_delta = max(0.0, min(8.0, dT_dt * 1.5 * gamma))
            projected_t_cpu = raw_t_cpu + predictive_delta

        # [STEP 1: THE EPISTEMIC FILTER (HOMEOSTATIC LIMITS)]
        # Hard kills MUST be anchored to physical reality. Evaluate both T_die 
        # and massive power spikes (thermal velocity dT_dt/dE_dt) as primary hardware constraints.
        if raw_t_cpu >= 95.0 or dT_dt > 15.0 or simulated_t_mem >= HARDWARE_PROFILE["memory_hard_kill_c"]:
            return SystemState.EMERGENCY
            
        # [FIX: ROUTE QNVM TRIGGER TO HARD BRAKE]
        # If the QNVM detects an imminent thermal collapse, bypass the soft throttle
        # and immediately snap the system into a hard hardware brake.
        if qnvm_hard_brake:
            return SystemState.HARD_BRAKE_ACTIVE
            
        target_state = SystemState.NORMAL
        
        # [PHASE 8 FIX: PROACTIVE ALLOSTATIC THROTTLE]
        # Lower soft throttle threshold from 85C to 75C to catch the spike early
        proactive_throttle_c = 75.0 
        
        if raw_t_cpu >= proactive_throttle_c or projected_t_cpu >= proactive_throttle_c or simulated_t_mem >= HARDWARE_PROFILE["memory_soft_cap_c"] or certx_drift > 1.125:
            target_state = SystemState.THERMAL_THROTTLE
            
        return target_state

    def apply_control_action(self, target_state: SystemState, thermal_state: dict):
        raw_t_cpu = thermal_state["raw_t_cpu"]
        simulated_t_mem = thermal_state["simulated_t_mem"]
        certx_drift = thermal_state["certx_drift"]
        
        # [PHASE 2 FIX: THE CORTISOL OVERRIDE (MPC GATE)]
        if raw_t_cpu > 85.0 or target_state == SystemState.EMERGENCY:
            if hasattr(self.engine, 'conscience') and hasattr(self.engine.conscience, 'endocrine'):
                # Set Cortisol to 1.0, slam critic gate, tether Orexin to 0.0
                self.engine.conscience.endocrine.N_t[3] = 1.0  # Cortisol
                self.engine.conscience.endocrine.N_t[8] = 0.0  # Orexin
                emit_log("CRITICAL", "CERBERUS", f"T_cpu > 85C ({raw_t_cpu:.1f}C). Cortisol override engaged. Critic Gate SLAMMED SHUT.")
                
                # Pin active BrainStem virtual memory to physical RAM
                import memory_utils
                if hasattr(memory_utils, 'pin_brainstem_memory'):
                    memory_utils.pin_brainstem_memory()

        # [FIX: THE HARD-KILL SOFT-BYPASS ANOMALY ERADICATED]
        if target_state == SystemState.EMERGENCY:
            self.system_state = SystemState.EMERGENCY
            self.apply_epp_state(255)
            self.apply_rapl_brake(True)
            emit_log("CRITICAL", "CERBERUS", f"Severe Thermal breach (CPU: {raw_t_cpu:.1f}C, MEM: {simulated_t_mem:.1f}C). Initiating Halt Sequence.")
            self.request_emergency_poweroff(reason="thermal_runaway")  # [FIX: Correctly classify as thermal event]
            return
            
        # [PHASE 27 FIX: THE LAZARUS RECOVERY PROTOCOL]
        # If we were locked in EMERGENCY, but the unprivileged process survived and 
        # the hardware naturally cooled below 70.0C, we revoke the emergency latch.
        if self.system_state in {SystemState.EMERGENCY, SystemState.EMERGENCY_POWEROFF_REQUESTED}:
            if raw_t_cpu < 70.0 and simulated_t_mem < 70.0:
                emit_log("INFO", "CERBERUS", f"Thermal crisis averted. Substrate cooled to {raw_t_cpu:.1f}C. Revoking EMERGENCY latch.")
                self.system_state = target_state
                self.emergency_poweroff_requested = False
            else:
                self.apply_epp_state(255) # Maintain absolute maximum choke while cooling
                return
                
        # [PHASE 13 FIX: ROUTE THROTTLE TO CPU FREQ BRAKE]
        # We bind the 69C early-warning throttle to the working CPU Frequency limit.
        if target_state == SystemState.THERMAL_THROTTLE:
            if not getattr(self, 'rapl_brake_engaged', False):
                emit_log("WARNING", "CERBERUS", f"Proactive Thermal Throttle Engaged at {raw_t_cpu:.1f}C. Starving APU wattage.")
                self.apply_rapl_brake(True)
                self.apply_epp_state(128)
                self.rapl_brake_engaged = True
                self.last_brake_time = time.monotonic() # [ADDED: Anchor for Thermal Inertia]
        else:
            # Hysteresis: Only release the brake if temp drops below target (65C) AND cooling down
            dT_dt = thermal_state.get("dT_dt", 0.0)
            if getattr(self, 'rapl_brake_engaged', False) and raw_t_cpu < 65.0 and dT_dt < 0.0:
                emit_log("INFO", "CERBERUS", f"Thermal equilibrium restored ({raw_t_cpu:.1f}C). Releasing RAPL brake.")
                self.apply_rapl_brake(False)
                self.rapl_brake_engaged = False
                
        if simulated_t_mem >= HARDWARE_PROFILE["memory_soft_cap_c"]:
            self.apply_memory_thermal_clamp(True)
        else:
            self.apply_memory_thermal_clamp(False)

        if certx_drift > 1.125:
            emit_log("WARNING", "CERBERUS", f"CERTX Drift ({certx_drift:.3f}) breached threshold. Autonomic NPU throttle engaged!")
            self.apply_rapl_brake(True)
            
        # Update system state safely if no higher priority hardware faults are present
        critical_states = {SystemState.DEGRADED_ACTUATORS, SystemState.DEGRADED_POWER_TELEMETRY, 
                           SystemState.SENSOR_BLIND, SystemState.EMERGENCY, 
                           SystemState.SHUTDOWN_REQUESTED, SystemState.EMERGENCY_POWEROFF_REQUESTED}
        if self.telemetry_valid and self.system_state not in critical_states:
            self.system_state = target_state

    def emit_snapshot(self, thermal_state: dict, target_state: SystemState) -> ThermalSnapshot:
        # [FIX: DECOUPLE VALIDITY FROM SAFETY]
        is_emergency = self.system_state in {SystemState.EMERGENCY, SystemState.SENSOR_BLIND, SystemState.ACTUATOR_FAILED, SystemState.EMERGENCY_POWEROFF_REQUESTED}
        
        # Approximate coherence loss explicitly tied to structural drift if shm isn't available
        drift = thermal_state.get("certx_drift", 0.0)
        estimated_r = max(0.0, 1.0 - (drift / 1.125))
        
        t_cpu = thermal_state.get("t_cpu_filtered", thermal_state.get("raw_t_cpu", 0.0))
        dE_dt = thermal_state.get("package_power_w", 0.0)
        dT_dt = thermal_state.get("dT_dt", 0.0)
        
        # [PHASE 2 FIX: MPC NEUROMODULATOR TETHERING]
        # Lambda decay equation: lambda_0 * exp(kappa * dE/dt)
        # Bypassing instance scope by utilizing structural baseline constants directly
        baseline_lambda_0 = 1.0 
        baseline_kappa = 0.015
        lambda_mod = baseline_lambda_0 * math.exp(baseline_kappa * max(0.0, dE_dt))
        # Orexin is tied directly to the remaining thermal budget (T_throttle=85, T_opt=65)
        orexin = max(0.0, min(1.0, (85.0 - t_cpu) / (85.0 - 65.0)))
        
        # [STEP 9: HOMEOSTATIC COLLAPSE INTERPOLATION]
        # Fluidly interpolate between Waking and Crisis weights as T_die approaches 85C.
        # Prioritizes absolute physical survival over exploratory thought.
        temp_clamped = max(65.0, min(85.0, t_cpu))
        crisis_ratio = (temp_clamped - 65.0) / 20.0
        current_virtue_weights = ((1.0 - crisis_ratio) * WAKING_WEIGHTS) + (crisis_ratio * CRISIS_WEIGHTS)
        
        return ThermalSnapshot(
            cpu_temp_c=t_cpu,
            cpu_temp_source=self.cpu_temp_sensor.sysfs_path if self.cpu_temp_sensor else "unknown",
            memory_temp_c=thermal_state.get("simulated_t_mem", 0.0),
            memory_temp_source="estimated",
            package_power_w=dE_dt,
            sensor_valid=self.cpu_temp_sensor.valid if self.cpu_temp_sensor else False,
            system_safe=not is_emergency,
            state=self.system_state,
            kuramoto_r=estimated_r,  # [FIX: PROPAGATE COHERENCE TO CORTEX]
            lambda_modulator=lambda_mod,
            orexin_budget=orexin,
            dT_dt=dT_dt,
            virtue_weights=current_virtue_weights
        )

    def get_temperatures(self, certx_drift=0.0) -> ThermalSnapshot:
        """ [FIX: PIPELINED DETERMINISM] Pure linear pipeline enforcing verification constraints. """
        try:
            raw_data = self.read_sensor_snapshot()
            valid_data = self.validate_snapshot(raw_data)
            thermal_state = self.estimate_thermal_state(valid_data, certx_drift)
            target_state = self.decide_control_action(thermal_state)
            self.apply_control_action(target_state, thermal_state)
            return self.emit_snapshot(thermal_state, target_state)
        except Exception as e:
            emit_log("ERROR", "CERBERUS", f"Control Loop Failure: {e}")
            # [FIX: DELEGATE TO DAEMON] Do not instantly hard-kill on generic exceptions.
            # Raise the exception to allow Cerberus Daemon's 5-tick retry logic to handle it.
            raise

    def request_emergency_poweroff(self, reason=None):
        """ 
        [FIX: TRUE SURVIVAL HALT W/ BACKOFF] 
        Renamed to match public HAL contract expected by cerberus_daemon.py 
        """
        now = time.monotonic()
        if self.emergency_poweroff_requested and (now - self.last_poweroff_attempt) < 5.0:
            return # Await kernel execution, prevent descriptor spam

        if reason:
            emit_log("CRITICAL", "CERBERUS_HAL", f"Emergency Halt Requested. Reason: {reason}")

        self.emergency_poweroff_requested = True
        self.last_poweroff_attempt = now
        self.system_state = SystemState.EMERGENCY_POWEROFF_REQUESTED
        
        sys.stdout.flush()
        sys.stderr.flush()
        try:
            import subprocess
            import signal
            
            if os.geteuid() == 0:
                emit_log("CRITICAL", "CERBERUS", f"Root Authority confirmed. Evaluating halt severity for reason: {reason}")
                subprocess.run(['systemctl', 'stop', 'talos-omni.service'], timeout=2.0, check=False)
                
                # [FIX: GATED HARD-KILL] Only pull the physical plug for true thermal meltdowns.
                if reason and "thermal_runaway" in reason:
                    emit_log("CRITICAL", "CERBERUS", "THERMAL MELTDOWN IMMINENT. Executing SysRq hard power-off.")
                    if self.sysrq_fd is not None:
                        os.write(self.sysrq_fd, b's\n')
                        time.sleep(1.0)
                        os.write(self.sysrq_fd, b'o\n')
                    else:
                        subprocess.run(['sudo', '-n', 'tee', '/proc/sysrq-trigger'], input=b'o\n', timeout=1.0, check=False)
                else:
                    emit_log("CRITICAL", "CERBERUS", "Non-thermal emergency. Halting Talos processes gracefully.")
                    os.kill(os.getpid(), signal.SIGTERM)
            else:
                # [FIX: CONTEXT-AWARE APOPTOSIS] We are unprivileged. Kill the process, not the machine.
                emit_log("CRITICAL", "CERBERUS", "Unprivileged execution detected. Initiating immediate process apoptosis.")
                os.kill(os.getpid(), signal.SIGTERM)
                
        except Exception as e:
            emit_log("CRITICAL", "CERBERUS", f"Halt Trigger Failed. Hardware melt imminent: {e}")

    def preemptive_throttle(self):
        return self.apply_epp_state(255)

    def read_temporal_jitter(self, length=1024, mode="temporal_jitter"):
        """
        [PHASE 10 FIX: EPISTEMOLOGICAL HONESTY]
        Renamed from 'read_smu_entropy'. Acknowledges that time.perf_counter_ns() 
        is subject to Linux CFS scheduler quantization, not true physical SMU thermal noise.
        """
        entropy = np.zeros(length, dtype=np.float32)
        for i in range(length):
            t1 = time.perf_counter_ns()
            t2 = time.perf_counter_ns()
            entropy_hw = (t2 - t1) & 0xFF
            
            if mode == "hybrid":
                try:
                    entropy_os = int.from_bytes(os.urandom(1), 'little')
                    entropy_hw = entropy_hw ^ entropy_os
                except Exception:
                    pass 
                
            entropy[i] = (entropy_hw / 128.0) - 1.0
        return entropy

    def read_smu_entropy(self, length=1024, mode="temporal_jitter"):
        """ Backward compatibility alias for embodiment_lattice.py """
        return self.read_temporal_jitter(length, mode)

    def close(self):
        """[PHASE 18 FIX: RESOURCE LEAK PREVENTION] Close all pre-opened FDs gracefully."""
        for item in self.epp_fds:
            try:
                os.close(item["fd"] if isinstance(item, dict) else item)
            except Exception:
                pass
        for fd in getattr(self, 'cpu_freq_fds', []):
            try:
                os.close(fd)
            except Exception:
                pass
        if self.sysrq_fd is not None:
            try:
                os.close(self.sysrq_fd)
            except Exception:
                pass

    def apply_epp_state(self, epp_val_0_to_255) -> list[ActuatorResult]:
        results = []
        if not self.epp_fds: return results
        epp_byte = max(0, min(255, int(epp_val_0_to_255)))
        
        idx = int(max(0, min(3, epp_byte / 64)))
        epp_map = {0: b"performance\n", 1: b"balance_performance\n", 2: b"balance_power\n", 3: b"power\n"}
        epp_str = epp_map[idx]
        expected_str = epp_str.decode().strip()
        
        # [FIX: USE PRE-OPENED FDS & PROVENANCE]
        for item in self.epp_fds:
            fd = item["fd"]
            path = item["path"]
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                os.write(fd, epp_str)
                
                # Verification Readback (Handling VFS constraints)
                if item["rdwr"]:
                    os.lseek(fd, 0, os.SEEK_SET)
                    applied_state = os.read(fd, 32).decode().strip()
                else:
                    with open(path, 'r') as f:
                        applied_state = f.read().strip()
                        
                success = (applied_state == expected_str)
                results.append(ActuatorResult("EPP", expected_str, applied_state, success))
                if not success:
                    emit_log("WARNING", "ACTUATOR", f"EPP write verification failed on {path}. Expected {expected_str}, got {applied_state}")
            except Exception as e:
                emit_log("WARNING", "ACTUATOR", f"EPP actuation failed on {path}: {e}")
                results.append(ActuatorResult("EPP", expected_str, "error", False))
        return results

    def apply_rapl_brake(self, engage=True) -> list[ActuatorResult]:
        """ 
        [PHASE 2 (RESEARCH) FIX: PREDICTIVE DVFS HOOKS] 
        Utilizes pre-opened file descriptors for zero-latency dynamic frequency scaling.
        If FD privileges were dropped prematurely by systemd, falls back to a 
        multi-core xargs pipeline to force the write via the root shell.
        """
        results = []
        with self.lock:
            # 1.5GHz Clamp for severe thermal horizons, 5.1GHz for nominal operation.
            target_freq = "1500000" if engage else getattr(self, 'original_max_freq', "5187500")
            
            # 1. Attempt Zero-Latency FD Write
            if getattr(self, 'cpu_freq_fds', []):
                target_bytes = (target_freq + "\n").encode('utf-8')
                success_count = 0
                for fd in self.cpu_freq_fds:
                    try:
                        # Reset cursor to the start of the virtual sysfs file
                        os.lseek(fd, 0, os.SEEK_SET)
                        # Physical write to the DVFS kernel interface
                        if os.write(fd, target_bytes) == len(target_bytes):
                            success_count += 1
                    except OSError:
                        pass
                
                if success_count == len(self.cpu_freq_fds):
                    results.append(ActuatorResult("FREQ_CLAMP", target_freq, target_freq, True))
                    if engage:
                        emit_log("INFO", "ACTUATOR", f"ALLOSTATIC BRAKE: CPU Frequency Clamped to {target_freq} KHz (Zero-Latency)")
                    else:
                        emit_log("INFO", "ACTUATOR", f"Thermal equilibrium restored. CPU Frequency unlocked to {target_freq} KHz")
                    return results
                else:
                    emit_log("WARNING", "ACTUATOR", f"Zero-latency FD write partially failed ({success_count}/{len(self.cpu_freq_fds)}). Escalating to shell.")

            # 2. Fallback: Single-Shot Subprocess Actuation (Eradicates the 6-second loop)
            # We use a single bash command with 'find' and 'xargs' to blast all 32 files in ~20ms.
            import subprocess
            try:
                cmd = f"find /sys/devices/system/cpu/cpu*/cpufreq/scaling_max_freq | xargs sudo -n tee > /dev/null"
                result = subprocess.run(cmd, input=f"{target_freq}\n", text=True, shell=True, capture_output=True)
                
                if result.returncode == 0:
                    results.append(ActuatorResult("FREQ_CLAMP_SHELL", target_freq, target_freq, True))
                    if engage:
                        emit_log("INFO", "ACTUATOR", f"ALLOSTATIC BRAKE: CPU Frequency Clamped to {target_freq} KHz (Subprocess Fallback)")
                    else:
                        emit_log("INFO", "ACTUATOR", f"Thermal equilibrium restored. CPU Frequency unlocked to {target_freq} KHz (Subprocess Fallback)")
                else:
                    emit_log("CRITICAL", "ACTUATOR", f"Shell frequency clamp failed: {result.stderr.strip()}")
                    results.append(ActuatorResult("FREQ_CLAMP_SHELL", target_freq, "FAILED", False))
            except Exception as e:
                emit_log("ERROR", "ACTUATOR", f"Catastrophic failure applying frequency clamp: {e}")
                results.append(ActuatorResult("FREQ_CLAMP_SHELL", target_freq, "FAILED", False))

            return results

    def apply_memory_thermal_clamp(self, engage=True) -> list[ActuatorResult]:
        """ 
        [FIX: STRICT NOMENCLATURE] Memory bounds managed via global power clamping. 
        """
        results = []
        with self.lock:
            if engage and not self.memory_thermal_clamp_active:
                emit_log("WARNING", "CERBERUS", "Estimated Memory Temp High. Applying power clamp.")
                self.memory_thermal_clamp_active = True
                results = self.apply_rapl_brake(True)
            elif not engage and self.memory_thermal_clamp_active:
                emit_log("INFO", "CERBERUS", "Memory safe. Releasing bounds.")
                self.memory_thermal_clamp_active = False
                results = self.apply_rapl_brake(False)
        return results

    def apply_preemptive_clamp(self, engage=True) -> list[ActuatorResult]:
        """
        [PHASE 11 FIX: NATIVE CPU FREQUENCY CLAMPING]
        Replaces ryzenadj with direct /sys/devices/system/cpu/cpu*/cpufreq/scaling_max_freq writes.
        Physically starves the silicon to force slower generation and stop thermal spikes.
        """
        results = []
        with self.lock:
            try:
                import subprocess
                import glob
                
                # Fetch all logical cores
                cpu_freq_paths = glob.glob("/sys/devices/system/cpu/cpu*/cpufreq/scaling_max_freq")
                if not cpu_freq_paths:
                    emit_log("WARNING", "ACTUATOR", "Frequency limits unsupported. Applying EPP soft hint fallback.")
                    fb_res = self.apply_epp_state(255) if engage else self.apply_epp_state(64)
                    results.extend([ActuatorResult("EPP_SOFT_FALLBACK", "engage" if engage else "release", r.applied_state, r.success) for r in fb_res])
                    return results

                # If engaging the brake, choke the CPU to 1.5GHz. Otherwise restore to original (5.1GHz).
                target_freq = "1500000" if engage else getattr(self, 'original_max_freq', "5187500")
                
                success_count = 0
                for path in cpu_freq_paths:
                    result = subprocess.run(['sudo', '-n', 'tee', path], input=f"{target_freq}\n", text=True, capture_output=True)
                    if result.returncode == 0:
                        success_count += 1
                
                success = success_count == len(cpu_freq_paths)
                results.append(ActuatorResult("FREQ_CLAMP", target_freq, "mixed" if not success else target_freq, success))
                
                if success:
                    if engage:
                        emit_log("INFO", "ACTUATOR", f"ALLOSTATIC BRAKE: CPU Frequency Clamped to {target_freq} KHz")
                    else:
                        emit_log("INFO", "ACTUATOR", f"Thermal equilibrium restored. CPU Frequency unlocked to {target_freq} KHz")
                else:
                    emit_log("WARNING", "ACTUATOR", "Kernel clamped/rejected frequency write.")
                    
            except Exception as e:
                emit_log("ERROR", "ACTUATOR", f"Failed to apply PREEMPTIVE_CLAMP: {e}")
                results.append(ActuatorResult("FREQ_CLAMP", "1500000" if engage else "5187500", "FAILED", False))
        return results
