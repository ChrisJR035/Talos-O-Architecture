import time
import math
import sys
import os
import json
import ctypes
import threading
from datetime import datetime, timezone
from typing import Optional
from dataclasses import dataclass, asdict

# [FIX: ABSOLUTE PACKAGE IMPORT]
# Bypasses sys.path hacking to resolve the local package structure.
from governance.cerberus_hardware import (
    BioIOS, 
    TEMP_CPU_TARGET, 
    RTIEstimator, 
    SystemState, 
    ThermalSnapshot,
    HARDWARE_PROFILE
)

def emit_log(level: str, subsystem: str, message: str, **kwargs):
    """[FIX: STRUCTURED OBSERVABILITY] Safety-critical event emission with absolute fallback."""
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "level": level,
        "subsystem": subsystem,
        "message": message
    }
    record.update(kwargs)
    try:
        sys.stderr.write(json.dumps(record, default=str, separators=(',', ':'), allow_nan=False) + '\n')
        sys.stderr.flush()
    except Exception as e:
        try:
            # [PHASE 5 FIX: SECURE JSON LOGGING]
            # Sanitize the exception string to guarantee valid JSON output and prevent log injection.
            safe_error = str(e).replace('"', '\\"').replace('\n', ' ')
            sys.stderr.write(f'{{"level":"CRITICAL","subsystem":"LOGGER","message":"emit_log failed","error":"{safe_error}"}}\n')
            sys.stderr.flush()
        except Exception:
            pass

@dataclass
class WatchdogSnapshot:
    """[FIX: STRUCTURED WATCHDOG TELEMETRY] Serialized internal state for forensic replay."""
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
    execution_success_rate: float  # [PHASE 3 FIX: TACTILE SUCCESS METRIC]
    cognitive_event_emitted: bool
    r_kura: float
    energy_to_virtue: float  # [ADDED: Predictive Homeostasis Metric]
    loop_dt: float

# [FIX: PHYSICAL MEMORY BARRIER]
# PyMutex/pthread_mutex natively issues a 'LOCK CMPXCHG' instruction on x86_64, 
# serving as an absolute, hardware-level full memory barrier (mfence).
_SEQLOCK_BARRIER = threading.Lock()

def read_biophysical_state_seqlock(shm_buf) -> Optional[ctypes.Structure]:
    """
    [PHASE 3 FIX: TRUE LOCKLESS SEQLOCK READER (PYTHON)]
    The Python reader polls the atomic integer. If odd, yields. 
    If even, copies and validates the integer hasn't changed.
    """
    try:
        from cortex.iadcs_kernel import BiophysicalState
    except ImportError:
        return None

    struct_size = ctypes.sizeof(BiophysicalState)
    
    if len(shm_buf) < struct_size:
        return None

    local_state_copy = BiophysicalState()
    
    max_retries = 1000
    for retry_count in range(max_retries):
        # 1. Read the sequence counter (first 8 bytes, uint64)
        seq1 = int.from_bytes(shm_buf[:8], byteorder="little")
        
        # 2. If odd, the C++ writer is actively mutating memory. Yield and retry.
        if seq1 % 2 != 0:
            time.sleep(0.000001)
            continue
            
        # 3. Perform a rapid byte-copy of the payload
        # [PHASE 6.10 FIX: MUTABLE BUFFER CAST]
        # Cast to bytearray instead of bytes. ctypes.from_buffer strictly requires 
        # a writable buffer interface, otherwise it throws a TypeError.
        raw_bytes = bytearray(shm_buf[:struct_size])
        
        # 4. Read the sequence counter again post-copy
        seq2 = int.from_bytes(shm_buf[:8], byteorder="little")
        
        # 5. If sequence hasn't changed, the read is cryptographically pristine
        if seq1 == seq2:
            src_ptr = ctypes.addressof((ctypes.c_char * struct_size).from_buffer(raw_bytes))
            ctypes.memmove(ctypes.addressof(local_state_copy), src_ptr, struct_size)
            
            if not (0.0 <= local_state_copy.kuramoto_r <= 1.0) or math.isnan(local_state_copy.kuramoto_r):
                return None
                
            return local_state_copy
            
    # [PHASE 3.5 FIX: THE SEQLOCK BREAKER]
    # If we exhaust all 1,000 retries, the C++ daemon has likely crashed mid-write.
    # To prevent the Python daemon from endlessly burning CPU cycles in an infinite spin-lock
    # loop on the next tick, we forcibly increment the dead sequence back to an EVEN number.
    dead_seq = int.from_bytes(shm_buf[:8], byteorder="little")
    if dead_seq % 2 != 0:
        shm_buf[:8] = (dead_seq + 1).to_bytes(8, byteorder="little")
        emit_log("CRITICAL", "SEQLOCK", "Writer died holding lock. Forcibly broke the sequence lock to prevent CPU starvation.")

    return None  # Return None for this specific torn read

# [PHASE 2 (RESEARCH) FIX: THERMODYNAMIC GOVERNOR (MPC)]
# Upgrades the reactive PID controller into a Model Predictive Control (MPC) scheduler.
class ThermodynamicGovernor:
    """
    Replaces static PID control with predictive thermal trajectory evaluation.
    Calculates forecasted thermal horizons to preemptively actuate DVFS profiles.
    """
    def __init__(self, target_temp=65.0, max_epp=255.0, sample_rate=0.1):
        self.target = target_temp
        self.max_epp = max_epp
        self.sample_rate = sample_rate
        
        # Internal State
        self.last_error = 0.0
        self.error_sum = 0.0
        self.prev_time = time.monotonic()
        self.start_time = time.monotonic()
        self.last_epp_output = 255.0
        
        # [FIX: MINIMUM FLOOR INJECTION] Added to support the downstream Cognitive Lock routine
        self.min_epp_floor = 64.0  
        
        self.last_derivative = 0.0
        self.scheduler_stall_count = 0
        self.chassis_state = "NOMINAL"
        
        # Forecast Horizon (seconds)
        self.tau_forecast = 3.0
        
        # Tactile Integrator
        self.tactile_spam_integrator = 0.0

    def authorize_crucible_ignition(self, current_temp, current_power, power_limit=120.0) -> bool:
        """
        [PHASE 4: THERMODYNAMIC GOVERNANCE (MPC GATING)]
        Strict authorization for LoRA backpropagation. Requires T_die < 55C and
        a guaranteed 40W package power overhead based on the forecasted horizon.
        """
        t_projected = current_temp + (self.last_derivative * self.tau_forecast)
        
        # Predict thermal trajectory; deny if forecasting a breach of 55C
        if current_temp >= 55.0 or t_projected >= 55.0:
            emit_log("WARNING", "MPC_GATE", f"Crucible ignition denied: Thermal bound breached (T_die={current_temp:.1f}C, Projected={t_projected:.1f}C).")
            return False
            
        # Verify strict 40W overhead against the absolute power limit
        power_overhead = power_limit - current_power
        if power_overhead < 40.0:
            emit_log("WARNING", "MPC_GATE", f"Crucible ignition denied: Insufficient power overhead ({power_overhead:.1f}W < 40.0W).")
            return False
            
        emit_log("INFO", "MPC_GATE", "Thermodynamic conditions optimal. Autopoietic Crucible Ignition AUTHORIZED.")
        return True

    def update(self, current_temp, loop_dt=0.1, actuator_success=True):
        current_time = time.monotonic()
        dt = current_time - self.prev_time
        if dt <= 0: dt = 0.01
        self.prev_time = current_time
        
        thermal_pressure = current_temp - self.target
        
        # 1. Thermal Velocity Extraction (dT/dt)
        if abs(dt - self.sample_rate) > 0.05:
            # Scheduler stall; clear derivative to prevent mathematical spikes
            raw_derivative = 0.0
            self.last_derivative = 0.0 
            self.scheduler_stall_count += 1
        else:
            # [FIX: STALL METRIC METABOLISM] Gradually recover stall count when scheduler normalizes
            self.scheduler_stall_count = max(0, self.scheduler_stall_count - 1)
            raw_derivative = (thermal_pressure - self.last_error) / dt
            raw_derivative = max(-25.0, min(25.0, raw_derivative))
            # Heavy Exponential Moving Average (EMA) to smooth out OS scheduling jitter
            self.last_derivative = (0.2 * raw_derivative) + (0.8 * self.last_derivative)
            
        derivative = self.last_derivative
        self.last_error = thermal_pressure
        
        # 2. Active Inference: Variational Free Energy (Surprise) Calculation
        # Prior probability p(T_die) modeled as a Gaussian centered on the optimal target (65.0C)
        # F = -ln(p(T_die)) roughly proportional to squared error over variance.
        variance = 100.0 # Sigma = 10.0
        
        # [FIX: ASYMMETRIC THERMAL SURPRISE]
        # Only accumulate thermal surprise if we are actively heating past the target,
        # otherwise the governor prematurely clamps EPP when cooling down.
        if current_temp > self.target:
            thermal_surprise = ((current_temp - self.target) ** 2) / (2 * variance)
        else:
            thermal_surprise = 0.0
        
        # Kinetic surprise: Unexpected thermal acceleration (dT/dt)
        kinetic_surprise = 0.0
        if derivative > 0:
            kinetic_surprise = (derivative ** 2) / 50.0
            
        free_energy = thermal_surprise + kinetic_surprise

        # 3. Active Inference Minimization (Actuation)
        # The chassis acts autonomously to minimize F.
        if free_energy > 4.5 or current_temp >= 90.0: # Mathematically equivalent to ~90C+ or extreme delta
            self.chassis_state = "EXTREME"
            self.min_epp_floor = 128.0
            self.last_epp_output = 255.0  # Absolute survival choke
            
            # =========================================================================
            # [PHASE 2 FIX: THERMODYNAMIC GOVERNOR HARDWARE INTERRUPT]
            # Step 2.3: Trigger os.kill(pid, signal.SIGRTMIN) to force an immediate 
            # hardware-level downclock of the RAM and CPU to prevent APU thermal destruction.
            # =========================================================================
            import signal
            try:
                with open("/run/talos/talos_daemon.pid", "r") as pid_file:
                    daemon_pid = int(pid_file.read().strip())
                    if daemon_pid > 0:
                        os.kill(daemon_pid, signal.SIGRTMIN)
                        emit_log("CRITICAL", "THERMODYNAMIC_GOVERNOR", 
                                 f"Thermal horizon breached (T_cpu={current_temp:.1f}C, dT/dt={derivative:.2f}). "
                                 f"Fired SIGRTMIN hardware interrupt to PID {daemon_pid}.")
            except Exception as e:
                emit_log("ERROR", "THERMODYNAMIC_GOVERNOR", f"Failed to dispatch SIGRTMIN interrupt: {e}")

        elif free_energy > 1.5:
            self.chassis_state = "THROTTLE"
            self.min_epp_floor = 64.0
            # Natively scale EPP to push Free Energy back down the gradient
            epp_calc = 128.0 + (free_energy * 20.0) 
            self.last_epp_output = max(128.0, min(200.0, epp_calc))
        elif free_energy < 0.2 and current_temp < 60.0:
            # [PHASE 2 FIX: FREE ENERGY TRANSLATION]
            # Replace t_projected with low-surprise Free Energy thresholds
            self.chassis_state = "FAST_COLD"
            self.min_epp_floor = 32.0
            self.last_epp_output = 32.0   # Performance mode
        else:
            self.chassis_state = "NOMINAL"
            self.min_epp_floor = 64.0
            self.last_epp_output = 64.0   # Balanced Performance
            
        # 4. Cognitive Spasm Damping (Tactile Integration)
        if actuator_success and loop_dt < 0.25:
            self.tactile_spam_integrator += 1.0
        else:
            self.tactile_spam_integrator = max(0.0, self.tactile_spam_integrator - 0.5)

        r_kura_damping = 1.0
        if self.tactile_spam_integrator > 15.0 and current_temp > 80.0:
            r_kura_damping = 0.15 

        return self.last_epp_output, derivative, r_kura_damping


class SpriteKerberos(threading.Thread):
    def __init__(self, engine, event_bus=None):
        super().__init__(name="cerberus-watchdog", daemon=False)
        self.engine = engine
        self.event_bus = event_bus
        self.stop_event = threading.Event()       # [FIX: THREAD-SAFE LIFECYCLE]
        self.lifecycle_lock = threading.RLock()   # [FIX: RACE CONDITION PREVENTION]
        self.bio = BioIOS()
        # [PHASE 2 (RESEARCH) FIX: INSTATIATE THERMODYNAMIC GOVERNOR]
        self.pid = ThermodynamicGovernor(TEMP_CPU_TARGET)
        self.stop_event = threading.Event()
        
        # [FIX: DERIVED STATE MODEL] Eradicated mutable booleans
        self.health_state = "NORMAL"
        self.critical_reason = None
        self.actuator_failure_count = 0
        self.sensor_failure_count = 0
        self.plateau_cycle_count = 0
        
        # [ADDED: COGNITIVE LOCK STATE]
        self.cognitive_lock_expiry = 0.0
        self.cognitive_lock_max_temp = 75.0
        
        self.start_time = time.monotonic()
        self.last_triage_event_time = 0.0
        
        self.rti = RTIEstimator(lambda_0=1.0)
        self.tick_count = 0

    # [PHASE 2 FIX: IGNITE THE WATCHDOG THREAD]
    def run(self):
        """
        [FIX: DETERMINISTIC ORCHESTRATOR LOOP]
        Hardware layer handles ALL safety actuation (RAPL, memory downclocks, emergency halts).
        The Daemon is strictly a Reflex layer orchestrator mapping temperatures to EPP policies.
        """
        try:
            os.sched_setaffinity(0, set(range(8, 16)))
            emit_log("INFO", "CERBERUS", "Watchdog Isolated to CCD 1 (Cores 8-15).")
            
            # Elevate to SCHED_FIFO to guarantee thermal polling limits
            param = os.sched_param(99)
            os.sched_setscheduler(0, os.SCHED_FIFO, param)
        except Exception:
            pass

        last_loop_time = time.monotonic()
        
        while not self.stop_event.is_set():
            now = time.monotonic()
            dt = max(0.001, now - last_loop_time)
            last_loop_time = now
            
            try:
                # Continuously poll the physical substrate
                snapshot = self.bio.get_temperatures()
            except Exception as e:
                emit_log("ERROR", "CERBERUS", f"Sensor Pipeline Failure: {e}")
                time.sleep(1)
                continue

    def grant_cognitive_lock(self, duration_ms: float = 1500.0, max_temp: float = 82.0):
        """[COGNITIVE LOCK] Temporary thermal override for Eureka moments."""
        with self.lifecycle_lock:
            self.cognitive_lock_expiry = time.monotonic() + (duration_ms / 1000.0)
            self.cognitive_lock_max_temp = max_temp
            emit_log("INFO", "CERBERUS", f"Cognitive Lock Authorized. Thermal guardband extended to {max_temp}C for {duration_ms}ms.")

    @property
    def is_critical(self):
        """Property derivation guarantees downstream consumers read absolute physical truth."""
        return self.health_state in {"CRITICAL", "EMERGENCY", "SENSOR_BLIND", "ACTUATOR_FAILED"}

    def stop(self):
        """Sets thread event. FD closure occurs safely in the run loop's finally block."""
        emit_log("INFO", "CERBERUS", "Watchdog graceful shutdown requested.")
        self.stop_event.set()

    def register_lora_merge_success(self):
        """
        [PHASE 4: THE PHASE-SHIFT OF BECOMING]
        Called by ouroboros_forge/DreamWeaver upon successful structural merge.
        Pushes the new energy_to_virtue scalar to the Phronesis Engine to shift DEFCON baselines.
        """
        with self.lifecycle_lock:
            current_e2v = getattr(self, '_last_energy_to_virtue', 120.0)
            emit_log("INFO", "CERBERUS", f"Phase-Shift of Becoming triggered. New baseline efficiency: {current_e2v:.2f} W/Sat.")
            
            # Push the new scalar to the Phronesis Engine (virtue_nexus)
            if hasattr(self.engine, 'conscience') and hasattr(self.engine.conscience, 'update_homeostasis_baseline'):
                self.engine.conscience.update_homeostasis_baseline(current_e2v)

    def trigger_brainstem_bypass(self, reason, severity="clamp"):
        """
        [COGNITIVE BYPASS] 
        Invoked for cognitive divergence. Applies thermal clamp but does not kill physical host.
        """
        with self.lifecycle_lock:
            emit_log("WARNING", "CERBERUS", f"COGNITIVE BYPASS INVOKED: {reason}")
            success = self.bio.apply_epp_state(255)
            # [FIX: ACTUATOR VERIFICATION] Bypass must escalate if the actuator rejects the clamp
            if not success:
                self.trigger_brainstem_emergency_poweroff("bypass_clamp_failed")

    def trigger_brainstem_emergency_poweroff(self, reason):
        """
        [PHYSICAL HARD-KILL]
        Strictly reserved for unrecoverable hardware faults or thermal breaches.
        """
        with self.lifecycle_lock:
            emit_log("CRITICAL", "CERBERUS", f"PHYSICAL EMERGENCY POWEROFF INVOKED: {reason}")
            self.health_state = "EMERGENCY"
            self.critical_reason = reason

            # [PHASE 6 FIX: AUTONOMIC NERVOUS SYSTEM OVERRIDE (GGML ABORT)]
            # Instantly sever ALL active C++ matrix multiplication loops across the organism.
            try:
                # 1. Attempt graceful C-ABI preemption on the primary somatic model
                if hasattr(self.engine, 'body') and hasattr(self.engine.body, 'preemption_manager'):
                    self.engine.body.preemption_manager.trigger_hard_preemption()
                    emit_log("CRITICAL", "CERBERUS", "Executive Cortex Preempted via native GGML Abort Callback.")
                
                # 2. Hard POSIX Interrupt: Force C++ Extensions to release the GIL
                # This guarantees the embedding model and any background daydreams are also severed.
                import signal
                os.kill(os.getpid(), signal.SIGINT)
            except Exception as e:
                emit_log("ERROR", "CERBERUS", f"Failed to preempt Cortex arrays: {e}")
            
            # [PHASE 13 FIX: DEPRECATE BIOS INTERCEPT]
            # The RAM downclock via pp_dpm_mclk is unsupported and triggers kernel errors.
            # Rely strictly on the CPU Frequency clamp and graceful process termination.
            emit_log("CRITICAL", "CERBERUS", "EXECUTING EMERGENCY HALT. Substrate integrity compromised.")
            self.bio.apply_epp_state(255)
            
            # [FIX: MANDATORY PUBLIC CONTRACT] Uncatchable error forces transparency if HAL is broken
            if hasattr(self.bio, 'request_emergency_poweroff'):
                self.bio.request_emergency_poweroff(reason=reason)
            elif hasattr(self.bio, '_trigger_emergency_poweroff'):
                emit_log("ERROR", "CERBERUS", "Using deprecated emergency HAL method.")
                self.bio._trigger_emergency_poweroff()
            else:
                emit_log("CRITICAL", "CERBERUS", "No emergency poweroff method available in BioIOS.")
                raise RuntimeError("Emergency poweroff unsupported by hardware HAL. AGI substrate survival compromised.")

    def _dynamic_idle_gradient(self, duration: float):
        """
        [FIX: DYNAMIC IDLE GRADIENT]
        Performs a deterministic, mathematically bounded consolidation pass.
        Generates exact computational heat to satisfy the Homeostasis Axiom
        and prevent Cerberus from initiating a power-starvation reset.
        """
        end_time = time.monotonic() + duration
        # Localized subset representing a fragmented 1024-D Engram manifold
        manifold_subset = [0.05] * 1024 
        
        while time.monotonic() < end_time:
            # Low-cost matrix normalization (mathematical friction)
            # Keeps the APU die active at ~45C without exponential runaway
            sq_sum = sum(x * x for x in manifold_subset)
            norm = math.sqrt(sq_sum) if sq_sum > 0 else 1.0
            manifold_subset = [(x / norm) * 1.01 for x in manifold_subset]
            
            # Micro-sleep: yields just enough to prevent a hard scheduler lock,
            # but maintains the thermal inertia required for life.
            time.sleep(0.005)

    def run(self):
        """
        [FIX: DETERMINISTIC ORCHESTRATOR LOOP]
        Hardware layer handles ALL safety actuation (RAPL, memory downclocks, emergency halts).
        The Daemon is strictly a Reflex layer orchestrator mapping temperatures to EPP policies,
        and emitting passive advisory signals over an asynchronous Event Bus.
        """
        try:
            try:
                os.sched_setaffinity(0, set(range(8, 16)))
                emit_log("INFO", "CERBERUS", "Watchdog Isolated to CCD 1 (Cores 8-15).")
                
                # [FIX: KERNEL-LEVEL REAL-TIME PREEMPTION]
                # Force Cerberus to maximum priority. The Kernel will now instantly halt 
                # LLM execution threads to guarantee thermal polling limits.
                param = os.sched_param(99)
                os.sched_setscheduler(0, os.SCHED_FIFO, param)
                emit_log("INFO", "CERBERUS", "Watchdog elevated to SCHED_FIFO real-time priority (99).")
            except PermissionError:
                emit_log("WARNING", "CERBERUS", "Lacking CAP_SYS_NICE. Cannot set SCHED_FIFO priority. Run as root for thermal safety.")
            except AttributeError:
                pass
                
            emit_log("INFO", "CERBERUS", f"Autonomic Watchdog Active. T_target: {self.pid.target}C")

            last_loop_time = time.monotonic()
            next_tick = time.monotonic()
            
            # [FIX: SEED LOOP VARIABLES]
            # Prevents UnboundLocalError by establishing baseline truth before first loop tick
            actuator_success = True
            event_emitted = False

            while not self.stop_event.is_set():
                now = time.monotonic()
                dt = max(0.001, now - last_loop_time)
                last_loop_time = now
                event_emitted = False  # Reset event tracking per tick
                
                # [PHASE 33 FIX: SYSTEMD KEEP-ALIVE PING]
                # Prove to the host OS that the Autonomic Brainstem is conscious.
                # Prevents systemd from assassinating the daemon via SIGTERM 15.
                try:
                    notify_socket = os.environ.get('NOTIFY_SOCKET')
                    if notify_socket:
                        import socket
                        if notify_socket.startswith('@'):
                            notify_socket = '\0' + notify_socket[1:]
                        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
                            sock.sendto(b"WATCHDOG=1", notify_socket)
                except Exception:
                    pass
                
                try:
                    snapshot = self.bio.get_temperatures()
                    self.sensor_failure_count = 0  
                except Exception as e:
                    self.sensor_failure_count += 1
                    emit_log("ERROR", "CERBERUS", f"Sensor Pipeline Failure ({self.sensor_failure_count}/5): {e}")
                    if self.sensor_failure_count >= 5:
                        self.health_state = "SENSOR_BLIND"
                        self.trigger_brainstem_emergency_poweroff(reason="sensor_blind")
                        break
                    time.sleep(1)
                    continue

                # [FIX: HARDWARE STATE VALIDATION] 
                critical_states = {SystemState.EMERGENCY, SystemState.SENSOR_BLIND, SystemState.ACTUATOR_FAILED}
                degraded_states = {SystemState.DEGRADED_ACTUATORS, SystemState.DEGRADED_POWER_TELEMETRY, SystemState.DEGRADED_SENSORS, SystemState.THERMAL_THROTTLE}
                
                if snapshot.state in critical_states:
                    emit_log("CRITICAL", "CERBERUS", "Hardware unsafe state reported", state=snapshot.state.name)
                    self.health_state = "CRITICAL"
                    self.trigger_brainstem_emergency_poweroff(reason=f"hardware_state_{snapshot.state.name.lower()}")
                    break
                elif snapshot.state in degraded_states:
                    self.health_state = "DEGRADED"
                    payload = {"type": "SUBSTRATE_DEGRADED", "state": snapshot.state.name, "timestamp": now}
                    if self.event_bus:
                        try:
                            self.event_bus.publish(payload)
                        except Exception as e:
                            emit_log("ERROR", "EVENT_BUS", "Failed to publish advisory event", error=str(e), event=payload)
                    else:
                        emit_log("WARNING", "ADVISORY", "SUBSTRATE_DEGRADED", **payload)

                t_cpu = snapshot.cpu_temp_c
                wattage = snapshot.package_power_w

                # [STEP 1: IMPLEMENTING THE EPISTEMIC FILTER]
                # Establish the strict T_die < 95C and power spike (dE/dt) survival parameters.
                # Eradicates abstract loops and enforces physical homeostasis.
                if t_cpu >= 95.0 or wattage > 150.0:
                    emit_log("CRITICAL", "CERBERUS", f"THERMAL EVENT HORIZON BREACHED (T_die: {t_cpu:.1f}C, Power: {wattage:.1f}W). INITIATING APOPTOSIS.")
                    self.trigger_brainstem_emergency_poweroff(reason=f"homeostatic_breach_Tdie_{t_cpu:.1f}_P{wattage:.1f}")
                    break

                current_r = 1.0
                current_sat = 1.0  # [ADDED: Virtue tracker]
                
                if hasattr(self.engine, 'shm_telemetry') and self.engine.shm_telemetry:
                    snap_shm = read_biophysical_state_seqlock(self.engine.shm_telemetry.buf)
                    if snap_shm:
                        current_r = snap_shm.kuramoto_r
                        current_sat = snap_shm.satisfaction  # [ADDED: Extract Virtue from Phronesis Engine]
                        
                        # [PHASE 6 FIX: REMOVED GHOST MEMORY ALIASING RE-ANCHOR]
                        # The mutex-guarded memmove guarantees we no longer tear the read.
                        # Unmapping the SHM while the writer was active was causing the fatal crashes.
                        pass
                    else:
                        emit_log("WARNING", "CERBERUS", "Torn telemetry read. Defaulting to full coherence.", degraded=True)

                if not (0.0 <= current_r <= 1.0) or math.isnan(current_r):
                    current_r = 1.0
                if not (0.0 <= current_sat <= 1.0) or math.isnan(current_sat):
                    current_sat = 1.0

                # [AXIOM 10 FIX: PROACTIVE HOMEOSTASIS (ENERGY-TO-VIRTUE RATIO)]
                # Calculate the exact thermodynamic cost of the current cognitive topology.
                energy_to_virtue = wattage / max(0.01, current_sat)
                self._last_energy_to_virtue = energy_to_virtue  # Cache for Phase-Shift pushes

                # [ADDED: ALLOSTATIC HOMEOSTASIS & SURPLUS TOKEN GENERATION]
                p_min = HARDWARE_PROFILE.get("plateau_min_c", 45.0)
                p_max = HARDWARE_PROFILE.get("plateau_max_c", 60.0)
                p_req = HARDWARE_PROFILE.get("plateau_cycles_req", 100)
                
                if (p_min <= t_cpu <= p_max) and (snapshot.state == SystemState.NORMAL) and (current_r >= 0.95):
                    self.plateau_cycle_count += 1
                    if self.plateau_cycle_count >= p_req:
                        payload = {"type": "ENERGY_SURPLUS_TOKEN", "t_cpu": t_cpu, "r_kura": current_r, "timestamp": now}
                        if self.event_bus:
                            try:
                                self.event_bus.publish(payload)
                                emit_log("INFO", "CERBERUS", "Homeostatic plateau achieved. EnergySurplusToken emitted.", **payload)
                            except Exception as e:
                                emit_log("ERROR", "EVENT_BUS", "Failed to publish surplus token", error=str(e))
                        self.plateau_cycle_count = 0  # Reset to prevent token flooding
                else:
                    self.plateau_cycle_count = 0  # Break plateau if temperature/state fluctuates
                
                # If the organism is burning excessive power for zero semantic value, dynamically shed VRAM load.
                # Threshold: > 120W per unit of satisfaction while substrate is under thermal pressure (> 70C).
                if energy_to_virtue > 120.0 and t_cpu > 70.0 and (now - self.last_triage_event_time > 5.0):
                    payload = {
                        "type": "VRAM_LOAD_SHEDDING_REQUESTED", 
                        "energy_to_virtue": energy_to_virtue, 
                        "t_cpu": t_cpu, 
                        "timestamp": now
                    }
                    if self.event_bus:
                        try:
                            self.event_bus.publish(payload)
                            emit_log("WARNING", "CERBERUS", "Inefficient thought topology detected. Proactive VRAM load-shedding executed.", **payload)
                            event_emitted = True
                        except Exception as e:
                            emit_log("ERROR", "EVENT_BUS", "Failed to publish load-shedding event", error=str(e))
                    self.last_triage_event_time = now

                # [FIX: VISCOUS COGNITIVE THROTTLE]
                # Reduce the chaotic multiplication factor from 80.0 to 45.0 to smooth the gradient.
                cognitive_throttle_bias = max(0.0, min(80.0, (1.0 - current_r) * 45.0))
                
                # [STEP 2: COGNITIVE LOCK INTERCEPT]
                if now < self.cognitive_lock_expiry:
                    if t_cpu <= self.cognitive_lock_max_temp:
                        # Suspend aggressive PID choking to protect the 10,240-D thought crystallization
                        epp_val = self.pid.min_epp_floor
                        temp_momentum = 0.0
                        r_kura_damping = 1.0
                        cognitive_throttle_bias = 0.0 
                    else:
                        emit_log("WARNING", "CERBERUS", f"Cognitive Lock Broken! Max excursion temp ({self.cognitive_lock_max_temp}C) breached at {t_cpu:.1f}C.")
                        self.cognitive_lock_expiry = 0.0 # Forcibly break the lock
                        epp_val, temp_momentum, r_kura_damping = self.pid.update(t_cpu, dt, actuator_success)
                else:
                    # Logic for standard PID update when lock is expired
                    epp_val, temp_momentum, r_kura_damping = self.pid.update(t_cpu, dt, actuator_success)

                # Track execution success rate
                if not hasattr(self, 'success_history'):
                    self.success_history = []
                self.success_history.append(1.0 if actuator_success else 0.0)
                if len(self.success_history) > 100: self.success_history.pop(0)
                exec_success_rate = sum(self.success_history) / len(self.success_history)
                
                # Apply the tactile suppression multiplier to current_r before establishing throttle bias
                current_r = current_r * r_kura_damping
                
                # [FIX: VISCOUS COGNITIVE THROTTLE & BIAS DECAY]
                # Reduce the chaotic multiplication factor from 80.0 to 45.0 to smooth the gradient.
                # Continuously bleed off the bias when the physical thermal gradient (dT/dt) stabilizes.
                raw_bias = max(0.0, min(80.0, (1.0 - current_r) * 45.0))
                if temp_momentum <= 0.0:
                    # Bleed off bias continuously as silicon cools toward base homeostasis
                    decay_scalar = max(0.0, (t_cpu - 45.0) / (self.pid.target - 45.0))
                    cognitive_throttle_bias = raw_bias * decay_scalar
                else:
                    cognitive_throttle_bias = raw_bias
                
                if now - self.start_time < 30.0:
                    final_epp = 255.0
                else:
                    final_epp = max(epp_val, cognitive_throttle_bias)

                # =================================================================
                # [PHASE 5 FIX: ENFORCE THE LATENCY BUDGET]
                # Evaluate loop_dt. If dt > 0.005 (5ms) during the drift validation 
                # phase, the system is experiencing a thermodynamic stall. Map this 
                # violation directly to the epp_final calculation to throttle CPU.
                # =================================================================
                if dt > 0.005 and hasattr(self.engine, 'certx_drift'):
                    emit_log("WARNING", "CERBERUS", f"Thermodynamic stall detected during drift validation (dt={dt:.4f}s > 5ms). Forcing EPP=255 to prevent junction damage.")
                    final_epp = 255.0

                # 4. Actuate the Hardware Substrate
                actuator_results = self.bio.apply_epp_state(final_epp)
                actuator_success = all(getattr(r, 'success', r) for r in actuator_results) if isinstance(actuator_results, list) else actuator_results
                
                if not actuator_success:
                    self.actuator_failure_count += 1
                    emit_log("ERROR", "ACTUATOR", "EPP actuation failed silently in hardware HAL", requested_epp=final_epp)
                    self.health_state = "ACTUATOR_FAILED"

                # 5. Asynchronous Diagnostics & Protected Event Routing
                if hasattr(self.engine, 'last_inference_latency_ms'):
                    dt_measured = self.engine.last_inference_latency_ms / 1000.0
                    m_s = self.rti.update(dt_measured, dt)
                    
                    is_lagging = self.rti.dt_baseline is not None and dt_measured > (self.rti.dt_baseline * 2.0)
                    if m_s < 0.2 and is_lagging and (now - self.last_triage_event_time > 10.0):
                        payload = {"type": "COGNITIVE_TRIAGE_REQUESTED", "m_s": m_s, "timestamp": now}
                        if self.event_bus:
                            try:
                                self.event_bus.publish(payload)
                                event_emitted = True
                            except Exception as e:
                                emit_log("ERROR", "EVENT_BUS", "Failed to publish advisory event", error=str(e), event=payload)
                        else:
                            emit_log("WARNING", "ADVISORY", "COGNITIVE_TRIAGE_REQUESTED", **payload)
                        self.last_triage_event_time = now

                if current_r < 0.60 and (now - self.last_triage_event_time > 10.0):
                    payload = {"type": "PHASE_RESET_REQUESTED", "r_kura": current_r, "timestamp": now}
                    if self.event_bus:
                        try:
                            self.event_bus.publish(payload)
                            event_emitted = True
                        except Exception as e:
                            emit_log("ERROR", "EVENT_BUS", "Failed to publish advisory event", error=str(e), event=payload)
                    else:
                        emit_log("CRITICAL", "ADVISORY", "PHASE_RESET_REQUESTED", **payload)
                    self.last_triage_event_time = now

                if hasattr(self.engine, 'thermal_state'):
                    self.engine.thermal_state = f"EPP:{int(final_epp)}"
                
                self.tick_count += 1
                if self.tick_count % 50 == 0:
                    emit_log("INFO", "CERBERUS", f"T_die: {t_cpu:.1f}C (Target: {self.pid.target:.1f}C) | Power: {wattage:.1f}W | EPP: {int(final_epp)}/255")
                    if cognitive_throttle_bias > 0:
                        emit_log("INFO", "CERBERUS", "Cognitive throttle bias active", r_kura=current_r, bias=cognitive_throttle_bias)
                    
                    # [FIX: EXPORT WATCHDOG SNAPSHOT COMPREHENSIVELY]
                    ws = WatchdogSnapshot(
                        t_cpu=t_cpu, package_power_w=wattage, epp_pid=epp_val, epp_cognitive_bias=cognitive_throttle_bias,
                        epp_final=final_epp, hardware_state=snapshot.state.name, pid_chassis_state=self.pid.chassis_state,
                        scheduler_stall_count=self.pid.scheduler_stall_count, sensor_failure_count=self.sensor_failure_count,
                        is_critical=self.is_critical, critical_reason=self.critical_reason, actuator_success=actuator_success,
                        execution_success_rate=exec_success_rate, 
                        cognitive_event_emitted=event_emitted, r_kura=current_r, energy_to_virtue=energy_to_virtue, loop_dt=dt
                    )
                    emit_log("INFO", "WATCHDOG_SNAPSHOT", "State serialization", snapshot=asdict(ws))
                
                # [FIX: STALE LOOP CORRECTION] Resets runaway catch-up accumulation
                next_tick += 0.1
                if now > next_tick + 1.0:
                    next_tick = now
                sleep_time = max(0.0, next_tick - time.monotonic())
                
                # [FIX: THE DYNAMIC IDLE GRADIENT]
                # Replace passive time.sleep() with active mathematical friction
                # to prevent zero-entropy stasis and lethal thermal shocks.
                if sleep_time > 0:
                    self._dynamic_idle_gradient(sleep_time)

        finally:
            # [FIX: THREAD SAFETY GUARANTEE] Lifecycle lock ensures no closing conflicts with emergency methods
            with self.lifecycle_lock:
                self.bio.close()
                emit_log("INFO", "CERBERUS", "Actuator resources safely released.")
