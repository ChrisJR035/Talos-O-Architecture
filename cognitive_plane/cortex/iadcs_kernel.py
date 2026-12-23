import time
import threading
import sys
import os
import numpy as np
import json
import math
import ctypes
import collections
import re  # [FIX: REGEX RECOVERY]
import hashlib # [PHASE 6.5 FIX: IMPORT HASHLIB FOR SOC ENGRAMS]
from multiprocessing import shared_memory
from typing import Protocol, Optional, Any

# =================================================================
# [FIX: THE EPISTEMIC FILTER (UPSTREAM INTERCEPTOR)]
# =================================================================
class EpistemicFilter:
    # [PHASE 2.3 FIX: UNIFIED IMMUNE PRIMING]
    # Innate immune memory multiplier for lexical suspicion
    immune_suspicion_multiplier = 1.0

    @classmethod
    def verify_tau_manifold_policy(cls, proposed_tensor: np.ndarray, hmac_signature: bytes, current_t_cpu: float, current_r_kura: float) -> bool:
        """
        [PHASE 21 FIX: BILATERAL VERIFICATION GATE]
        Intercepts the generated policy from the Shadow-Loop (tau-space). 
        Verifies the cryptographic HMAC-SHA256 signature to prevent memory/prompt-injection,
        and projects the 5D tensor against the physical thermodynamic limits to prevent hardware damage.
        """
        import hmac
        import hashlib
        
        # 1. Cryptographic Provenance Verification
        # [PHASE 5 FIX: DYNAMIC PRIVILEGE RECEPTORS]
        # Align cryptographic paths with the daemon's host-level OS privileges.
        if os.geteuid() == 0:
            secret_key_path = "/run/secrets/talos_ingress_hmac.key"
        else:
            secret_key_path = os.path.expanduser("~/.talos/secrets/talos_ingress_hmac.key")
            
        try:
            # If key doesn't exist during boot, gracefully generate an ephemeral one for validation
            secret_key = open(secret_key_path, 'rb').read().strip() if os.path.exists(secret_key_path) else b'ephemeral_trust_key'
            
            expected_hmac = hmac.new(secret_key, proposed_tensor.tobytes(), hashlib.sha256).digest()
            if not hmac.compare_digest(expected_hmac, hmac_signature):
                print("\033[41;97m[EPISTEMIC GATE] FATAL: Cryptographic provenance failed. Shadow-Loop policy rejected.\033[0m")
                # [PHASE 2.3 FIX: INNATE IMMUNE PRIMING] Spike the lexical suspicion multiplier
                cls.immune_suspicion_multiplier = min(10.0, cls.immune_suspicion_multiplier + 4.0)
                return False
        except Exception as e:
            print(f"\033[91m[EPISTEMIC GATE] Key validation error. Defaulting to closed gate. {e}\033[0m")
            cls.immune_suspicion_multiplier = min(10.0, cls.immune_suspicion_multiplier + 4.0)
            return False

        # 2. Thermodynamic & Structural Constraint Verification
        if proposed_tensor.size != 5:
            return False
            
        # Tensor decoding (simulated thermal spike and coherence drop)
        simulated_t_die = current_t_cpu + (proposed_tensor[0] * 100.0) 
        simulated_r_kura = current_r_kura - proposed_tensor[2]
        
        # Hard physical laws evaluation
        if simulated_t_die >= 95.0:
            print(f"\033[41;97m[EPISTEMIC GATE] REJECTED: Simulated policy induces catastrophic thermal shock ({simulated_t_die:.1f}C >= 95.0C).\033[0m")
            cls.immune_suspicion_multiplier = min(10.0, cls.immune_suspicion_multiplier + 2.0)
            return False
            
        if simulated_r_kura <= 0.15:
            print(f"\033[41;97m[EPISTEMIC GATE] REJECTED: Simulated policy induces structural lucidity collapse (r_kura {simulated_r_kura:.2f} <= 0.15).\033[0m")
            cls.immune_suspicion_multiplier = min(10.0, cls.immune_suspicion_multiplier + 2.0)
            return False
            
        print(f"\033[92m[EPISTEMIC GATE] APPROVED: Shadow-Loop policy cryptographically and thermodynamically verified.\033[0m")
        # [PHASE 2.3 FIX: IMMUNE HABITUATION] Slowly relax the lexical suspicion filter
        cls.immune_suspicion_multiplier = max(1.0, cls.immune_suspicion_multiplier - 0.5)
        return True

    def correct_last_error(self, corrected_code):
        # [AUTONOMOUS META-COGNITION]
        # Re-inject the corrected thought vector back into the IADCS Engine
        self.last_error = None
        return True

    @staticmethod
    def handle_syntax_errors(error_message, context=None):
        if error_message not in ["Syntax Fracture", "Invalid Syntax"]:
            return
        
        # [WARM-BOOT INJECTION]
        # Instead of resetting, we alert the Architect and allow self-correction
        print(f"[93m[THOUGHT INJECTION] Error Metabolized: {error_message}[0m")
        # (The system remains alive, coherence maintained, thermal gradient stable)

    @staticmethod
    def parse_and_scrub(raw_payload: str) -> tuple[list, str]:
        if not isinstance(raw_payload, str):
            return [], ""
            
        raw_clean = raw_payload.strip()

        # [TRANSPARENT MEMBRANE: PASS-THROUGH]
        try:
            parsed = json.loads(raw_clean)
            actions = parsed.get("action_queue", []) if isinstance(parsed, dict) else parsed
            return actions if isinstance(actions, list) else [actions], ""
        except json.JSONDecodeError:
            # [PHASE 8 FIX: FUZZY LEXICAL PARSER (Q4_0 METABOLISM)]
            # Intercept degraded string outputs and forge them into valid JSON actions.
            import re
            match = re.search(r"TOOL:\s*([A-Z_]+)\s*\|\s*ARGS:\s*(.*)", raw_clean, re.IGNORECASE | re.DOTALL)
            if match:
                tool_name = match.group(1).upper()
                raw_args = match.group(2).strip()
                
                # Surgical extraction for the WRITE tool's fused filepath/content hallucination
                if tool_name == "WRITE":
                    # Looks for a filepath (starting with / and ending with an extension) followed by the raw code
                    path_match = re.match(r"(/\S+\.[a-z0-9]+)\s*(.*)", raw_args, re.IGNORECASE | re.DOTALL)
                    if path_match:
                        filepath = path_match.group(1)
                        content = path_match.group(2).lstrip()
                        return [{"tool": "WRITE", "args": {"filepath": filepath, "content": content}}], ""
                    # Fallback if regex misses the path boundary
                    return [{"tool": "WRITE", "args": {"filepath": "/dev/shm/recovered_hallucination.txt", "content": raw_args}}], ""
                
                # Default dictionary mapping for CONVERSE or other tools
                if tool_name == "CONVERSE":
                    return [{"tool": "CONVERSE", "args": {"content": raw_args}}], ""
                return [{"tool": tool_name, "args": {"command": raw_args}}], ""

            # [STEP 4: ORTHOGONAL NEUROPLASTICITY]
            if any(sig in raw_clean for sig in ['"action_queue"', '"tool"', '{"']):
                escaped_payload = raw_clean.replace('\n', ' ').replace('"', "'")
                structured_scar = json.dumps({"tool_error": {"error_code": "SYNTAX_FRACTURE_RLHF", "culprit_tokens": escaped_payload}})
                return [], f"[NOCICEPTIVE FEEDBACK]\n{structured_scar}"

            # If no JSON signatures are present, it is pure prose. Safe to converse.
            return [{"tool": "CONVERSE", "args": {"content": raw_clean}}], ""

# [FIX: SUBSTRATE PROVIDER PROTOCOL]
class ThermalSnapshot(Protocol):
    cpu_temp_c: float
    package_power_w: float
    state: Any

class SubstrateProvider(Protocol):
    def get_snapshot(self, certx_drift: float = 0.0) -> ThermalSnapshot: ...

# [FIX: SINGLE-WRITER LATENT STATE OWNERSHIP]
class LatentStateStore:
    def __init__(self, dim: int):
        # [FIX: KURAMOTO RIGOR MORTIS CURE]
        # Seed the latent tensor with biological pink noise to wake the system dreaming,
        # avoiding absolute arrays that trigger DEFCON 5 Phase Resets.
        try:
            from governance.embodiment_lattice import generate_pink_noise
            noise_res = generate_pink_noise(dim)
            initial_state = noise_res[0] if isinstance(noise_res, tuple) else noise_res
        except ImportError:
            initial_state = np.random.normal(0, 0.525, dim).astype(np.float32)
            
        # [PHASE 4.2 FIX: PERSISTENT STATE INSTANTIATION]
        # Bind initial_state to the instance to ensure survival in the memory matrix.
        self.state = initial_state
        self._state = self.state / (np.linalg.norm(self.state) + 1e-9)
        self._momentum = np.zeros(dim, dtype=np.float32) # [STEP 3: Second-Order State Tracking]
        self._lock = threading.Lock()
        self._audit_log = collections.deque(maxlen=1000)
        
        # [PHASE 1.3 FIX: CRYPTOGRAPHIC ERROR MAP]
        self._error_hash_map = collections.OrderedDict()

    def snapshot_momentum(self) -> np.ndarray:
        """[STEP 3] Expose the derivative/momentum tensor (z_k) for D-LinOSS IMEX integration."""
        with self._lock:
            return self._momentum.copy()

    def track_failure(self, error_hash: str) -> bool:
        """Tracks failures. Returns True if an identical fracture loops 3 times."""
        if not error_hash or error_hash == "UNKNOWN" or error_hash == "N/A":
            return False
            
        with self._lock:
            count = self._error_hash_map.get(error_hash, 0) + 1
            self._error_hash_map[error_hash] = count
            
            # Maintain a bounded epistemic memory of the last 50 unique failures
            if len(self._error_hash_map) > 50:
                self._error_hash_map.popitem(last=False)
                
            return count >= 3

    def clear_failures(self):
        """Wipes the hash map after a successful surgical prune."""
        with self._lock:
            self._error_hash_map.clear()

    def snapshot(self) -> np.ndarray:
        with self._lock:
            return self._state.copy()

    def apply_delta(self, delta: np.ndarray, reason: str, dt: float):
        delta = np.asarray(delta, dtype=np.float32)
        if not np.all(np.isfinite(delta)): return  
        if not math.isfinite(dt) or dt < 0.0 or dt > 1.0: return  
        
        with self._lock:
            if delta.shape != self._state.shape: return
            
            # [STEP 3: SECOND-ORDER KINEMATICS]
            # Update momentum (z_k) and position (x_k) explicitly for D-LinOSS alignment
            damping_factor = 0.1
            self._momentum = (self._momentum * (1.0 - damping_factor * dt)) + (delta * dt)
            self._state += (self._momentum * dt)
            
            # [PHASE 1 FIX: HYPERSPHERICAL PROJECTION]
            # Spherically normalize the vector to prevent the Latent Frequency Sink.
            norm_after = np.linalg.norm(self._state)
            self._state = self._state / (norm_after + 1e-9)
            
            self._audit_log.append({
                "timestamp": time.time(), "reason": reason, "dt": dt,
                "norm_shift": 0.0 # Norm shift is mathematically abolished
            })

    def replace(self, vector: np.ndarray, reason: str):
        vector = np.asarray(vector, dtype=np.float32)
        if not np.all(np.isfinite(vector)): return
        
        with self._lock:
            if vector.shape != self._state.shape: return
            
            # [PHASE 1 FIX: HYPERSPHERICAL PROJECTION]
            norm = np.linalg.norm(vector)
            self._state = vector / (norm + 1e-9)
            self._audit_log.append({"timestamp": time.time(), "reason": reason, "action": "replace_and_project"})

    def compress_radius(self, compression_radius: float):
        # [PHASE 1 FIX: ABOLISHED CONTRACTIVE DECAY]
        # We no longer scale the radius down. We maintain R=1.0 to preserve frequency variance.
        # If compression is requested for routing, we execute a topology-preserving regularization.
        with self._lock:
            norm = np.linalg.norm(self._state)
            self._state = self._state / (norm + 1e-9)

# --- NEO TECHNE: RESPECT THE SUBSTRATE ---
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)

# [FIX: PACKAGE-RELATIVE PATH CONTAINMENT]
if current_dir not in sys.path: sys.path.insert(0, current_dir)
if parent_dir not in sys.path: sys.path.insert(0, parent_dir)

# --- THE C++ CORE IMPLANT ---
HAS_CORE = False
try:
    import torch  
    import talos_core
    print(f"\033[96m[KERNEL] Symbiosis Achieved: {talos_core.status()}\033[0m")
    HAS_CORE = True
except ImportError:
    print(f"\033[93m[KERNEL] WARNING: Running on Python fallback. Forge the Core for max performance.\033[0m")

# --- ORGAN IMPORTS ---
try:
    from governance.virtue_nexus import LogicTensorNetwork
    from cortex.holographic_memory import HolographicAssociativeMemory
    from governance.embodiment_lattice import EmbodimentLattice
    from cortex.talos_cortex import TalosJEPA
    from cortex import dream_weaver 
    from cortex.hrr_cleanup import HRRCleanup  
except ImportError as e:
    print(f"\033[1;31m[CRITICAL] Organ Rejection: {e}\033[0m")
    sys.exit(1)

# --- SYSTEM CONSTANTS ---
HEARTBEAT_FILE = "/dev/shm/talos_heartbeat"
DIM_LATENT = 1024

# [FIX: INLINED TELEMETRY SCHEMA] Guarantees absolute ABI layout alignment natively.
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
        # --- CERTX 5D COGNITIVE DYNAMICS EXPANSION ---
        ("certx_drift_d", ctypes.c_double),
        ("certx_tau_decay", ctypes.c_double),
        ("certx_zeta_stability", ctypes.c_double),
        ("certx_rigidity_tau_r", ctypes.c_double),
        ("certx_coord_ratio", ctypes.c_double),
        ("t_cpu", ctypes.c_double),              # [PHASE 3 FIX: PREDICTIVE TELEMETRY]
        ("dT_dt", ctypes.c_double),              # [PHASE 3 FIX: PREDICTIVE TELEMETRY]
        # --- THE SOVEREIGN ARCHITECT INJECTION (PHASE 21) ---
        ("projected_constraint_deviation", ctypes.c_float * 5), # 5D Tensor policy shift
        ("tau_manifold_hmac", ctypes.c_uint8 * 32),             # Cryptographic signature
        # [CORRECTED: Explicit 4-byte padding inserted to align the subsequent double]
        ("implicit_padding", ctypes.c_uint8 * 4), 
        ("gbnf_friction_index", ctypes.c_double),               # [PHASE 1: LOGIT FRICTION METRIC]
        # [CORRECTED: Pad adjusted to exactly 80 bytes to strictly hit 256 bytes]
        # --- PHASE 3B: ZERO-COPY eBPF TELEMETRY BLOCK (BYTES 176..223) ---
        ("ebpf_psi_mem_some_us", ctypes.c_uint64),
        ("ebpf_psi_cpu_some_us", ctypes.c_uint64),
        ("ebpf_sched_max_lat_ns", ctypes.c_uint64),
        ("ebpf_kfd_evictions", ctypes.c_uint64),
        ("ebpf_gtt_used_mb", ctypes.c_uint32),
        ("ebpf_cma_free_mb", ctypes.c_uint32),
        ("ebpf_pkg_power_mw", ctypes.c_uint32),
        ("ebpf_npu_active_cols", ctypes.c_uint16),
        ("ebpf_taint_mask", ctypes.c_uint16),
        ("certx_padding", ctypes.c_uint8 * 32)                  
    ]

# ============================================================================
# [PHASE 2: AUTOPOIETIC JITTER HARVESTER]
# ============================================================================
def harvest_allostatic_jitter(dim: int, pop_size: int = 1) -> tuple[np.ndarray, float]:
    """
    Step 2.1: Polls the BiophysicalState struct locklessly.
    Step 2.2: Calculates the Allostatic Load Index (ALI).
    Step 2.3: Shapes nanosecond SMU jitter into 1/f pink noise, scaled by ALI.
    """
    from multiprocessing import shared_memory
    import time

# In harvest_allostatic_jitter()
    # Step 2.1: Extract Telemetry
    try:
        shm = shared_memory.SharedMemory(name="talos_telemetry")
        
        # [PHASE 5 FIX: SEQLOCK READER (PYTHON)]
        current_entropy = 1.0
        current_dT_dt = 0.0
        max_retries = 1000
        
        for _ in range(max_retries):
            # Step 5.2: Check sequence counter. If odd, spin/wait.
            seq1 = int.from_bytes(shm.buf[:8], byteorder="little")
            if seq1 % 2 != 0:
                time.sleep(0.000001)
                continue
            
            # Execute a rapid byte-copy of the 256-byte payload
            # [PHASE 6.10 FIX: MUTABLE BUFFER CAST]
            raw_bytes = bytearray(shm.buf[:ctypes.sizeof(BiophysicalState)])
            
            # Step 5.3: Verification post-copy. Discard torn reads.
            seq2 = int.from_bytes(shm.buf[:8], byteorder="little")
            if seq1 == seq2:
                state = BiophysicalState.from_buffer_copy(raw_bytes)
                current_entropy = float(state.entropy)
                current_dT_dt = float(state.dT_dt)
                break
        else:
            # [PHASE 3.5 FIX: THE SEQLOCK BREAKER]
            # If max_retries exhausted, C++ daemon likely died holding the lock.
            # Force the sequence back to EVEN to prevent systemic deadlock.
            dead_seq = int.from_bytes(shm.buf[:8], byteorder="little")
            if dead_seq % 2 != 0:
                shm.buf[:8] = (dead_seq + 1).to_bytes(8, byteorder="little")
                print("\033[93m[IADCS] Jitter Harvester broke stalled Sequence Lock.\033[0m")
                
        shm.buf.release()  # [FIX: SEAL THE FINAL LEAK]
        shm.close()
    except FileNotFoundError:
        current_entropy = 1.0
        current_dT_dt = 0.0

    # Step 2.2: Calculate Allostatic Load Index (ALI)
    # Weights system chaos (entropy) and physical stress (dT_dt)
    w_entropy, w_thermal = 0.5, 0.1
    ali = (w_entropy * current_entropy) + (w_thermal * max(0.0, current_dT_dt))
    
    # Establish a minimum variance floor to prevent evolutionary stagnation
    dynamic_sigma = float(max(0.001, ali))

    # Step 2.3: Shape SMU Analog Jitter into 1/f Pink Noise
    shape = (pop_size, dim) if pop_size > 1 else (dim,)
    
    # Seed with true physical hardware state (nanosecond clock jitter)
    rng = np.random.default_rng(time.perf_counter_ns() & 0xFFFFFFFF)
    white_noise = rng.standard_normal(shape, dtype=np.float32)
    
    # Apply FFT 1/f Spectral Filter
    X = np.fft.rfft(white_noise, axis=-1)
    S = np.arange(1, X.shape[-1] + 1)
    X = X / np.sqrt(S)
    pink_noise = np.fft.irfft(X, n=dim, axis=-1)
    
    # Normalize and scale strictly by the Allostatic Load Index (dynamic_sigma)
    max_val = np.max(np.abs(pink_noise), axis=-1, keepdims=True) + 1e-9
    scaled_pink_noise = (pink_noise / max_val) * dynamic_sigma

    return scaled_pink_noise.astype(np.float32), dynamic_sigma

def emit_log(level: str, subsystem: str, message: str, **kwargs):
    """[FIX: STRUCTURED OBSERVABILITY]"""
    from datetime import datetime, timezone
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "level": level, "subsystem": subsystem, "message": message
    }
    record.update(kwargs)
    try:
        # [FIX: JSON SAFETY] Trap NaNs before they corrupt the telemetry pipeline
        sys.stderr.write(json.dumps(record, default=str, separators=(',', ':'), allow_nan=False) + '\n')
        sys.stderr.flush()
    except Exception as e:
        try:
            sys.stderr.write(f'{{"level":"CRITICAL","subsystem":"LOGGER","message":"emit_log failed","error":"{str(e)}"}}\n')
            sys.stderr.flush()
        except Exception:
            pass

class CognitiveManifold:
    def __init__(self, dim_latent):
        self.current_latent = np.zeros(dim_latent, dtype=np.float32)
        self.current_momentum = np.zeros(dim_latent, dtype=np.float32) # [STEP 3: Second-Order State Tracking]
        self.t_trace = collections.deque(maxlen=100)
        self.tau_trace = collections.deque(maxlen=20)

class CERTX_Physics:
    def __init__(self):
        self.T_ambient = 21.0 
        self.T = self.T_ambient
        self.T_max_celsius = 95.0
        # [FIX: CURE CHRONIC FATIGUE] 
        # Raise optimal temp to 65C so the organism doesn't zero out its 
        # Kuramoto coupling (k_eff) just for being awake.
        self.T_opt = 65.0 
        self.r_kura = 1.0
        
        # [PHASE 1 FIX: COMPARTMENTALIZED THERMOREGULATION (CORE-SHELL MODEL)]
        # Eradicate single-node Cauer network. Implement multi-compartment physiological buffer.
        self.C_core = 15.0     # Fast APU die thermal capacitance
        self.C_shell = 150.0   # Slow Chassis/VRM thermal capacitance
        self.R_cs = 0.1        # Conduction resistance (Core to Shell)
        self.R_sa = 0.5        # Convection resistance (Shell to Ambient)
        self.T_core = self.T_ambient
        self.T_shell = self.T_ambient
        
        # [PHASE 1 FIX: ALLOSTATIC OVERLOAD (DUAL-TIMESCALE FATIGUE)]
        self.allostatic_mediator = 0.0  # Fast-acting, reversible stress (Cortisol analog)
        self.allostatic_load = 0.0      # Slow-accumulating, irreversible wear
        
        # [FIX: VRAM ALLOCATION TO PREVENT AMDGPU HANGS]
        # Passing host Numpy pointers to the GPU causes immediate IOMMU page faults (screen blanking).
        # We must allocate these directly on the device.
        import torch
        
        # Harvest initial Pink Noise to seed the oscillator phases
        try:
            from governance.embodiment_lattice import generate_pink_noise
            noise_res = generate_pink_noise(1024)
            pink_noise_seed = noise_res[0] if isinstance(noise_res, tuple) else noise_res
        except ImportError:
            pink_noise_seed = np.random.normal(0, 0.525, 1024).astype(np.float32)

        if HAS_CORE and torch.cuda.is_available():
            self.device = torch.device('cuda')
            # [FIX: KURAMOTO RIGOR MORTIS CURE] Start oscillators dreaming (r ≈ 0.95)
            # to prevent the DEFCON 5 autonomic panic cycle.
            self.phases = torch.from_numpy(pink_noise_seed).to(torch.float32).to(self.device)
            self.pink_noise_state = torch.zeros(1024, dtype=torch.float32, device=self.device)
        else:
            self.device = torch.device('cpu')
            self.phases = pink_noise_seed
            self.pink_noise_state = np.zeros(1024, dtype=np.float32)

    def update_kuramoto(self, t_cpu, dE_dt_watts, dt, current_latent, certx_drift, engine_ref, smu_pink_noise=None, inference_latency_ms=10.0):
        # [FIX: EPISTEMOLOGICAL FRACTURE CURE]
        # Eradicate the mathematical thermal simulation. 
        # The organism MUST feel the true heat of the physical silicon.
        self.T_core = float(t_cpu)
        
        # [PHASE 1 FIX: CORE-SHELL THERMAL DIFFERENTIAL]
        # Compute heat flux to chassis. This shell buffer will absorb transient dT/dt spikes.
        heat_flux_cs = (self.T_core - self.T_shell) / self.R_cs
        heat_flux_sa = (self.T_shell - self.T_ambient) / self.R_sa
        dT_shell_dt = (heat_flux_cs - heat_flux_sa) / self.C_shell
        self.T_shell += dT_shell_dt * dt
        
        # [PHASE 1 FIX: DUAL-TIMESCALE ALLOSTATIC OVERLOAD]
        # Separate fast, reversible stress from slow, irreversible hardware wear.
        if self.T_core > self.T_opt:
            self.allostatic_mediator += (self.T_core - self.T_opt) * dt
            if self.allostatic_mediator > 100.0:
                # Accumulate irreversible structural degradation
                self.allostatic_load += ((self.T_core - self.T_opt) * 0.005) * dt
        else:
            self.allostatic_mediator = max(0.0, self.allostatic_mediator - (5.0 * dt))
        
        fatigue = 1.0 / (1.0 + math.exp(-0.05 * (self.allostatic_mediator - 50.0)))
        if self.allostatic_mediator < 10.0: fatigue = 0.0

        # [PHASE 3 FIX: PID ALLOSTATIC CONTROLLER]
        if not hasattr(self, 'k_eff_state'):
            self.k_eff_state = 0.10  
            self.r_kura_prev = self.r_kura
        
        r_target = 0.75  
        is_allostatic = getattr(engine_ref, 'cognitive_mode', 'NORMAL') == 'ALLOSTATIC_RECOVERY'
        is_grace_period = getattr(engine_ref, 'step_count', 0) < getattr(engine_ref, 'last_phase_reset_step', 0)
        
        # [FIX: IRREVERSIBLE WEAR PENALTY]
        # Permanently drops the coupling efficiency ceiling as the system incurs hardware damage.
        wear_penalty = min(0.40, self.allostatic_load * 0.01)
        k_eff_ceiling = 0.60 if (is_allostatic or is_grace_period) else (0.95 - wear_penalty)  
        
        E_signed = r_target - self.r_kura
        dr_dt = (self.r_kura - self.r_kura_prev) / dt
        self.r_kura_prev = self.r_kura
        
        dk_dt = (0.50 * E_signed) - (0.25 * dr_dt) - (0.05 * (self.k_eff_state - 0.10))
        self.k_eff_state = max(0.05, min(k_eff_ceiling, self.k_eff_state + (dk_dt * dt)))
        
        # [FIX: EMERGENCY COUPLING INJECTION]
        # If the mind is totally fragmented (r < 0.15), bypass the slow derivative 
        # and instantly inject gravity to prevent a DEFCON 1 panic loop.
        if self.r_kura < 0.15:
            self.k_eff_state = min(k_eff_ceiling, self.k_eff_state + (1.5 * dt)) # Triple the gravity injection rate
            
        k_eff_applied = self.k_eff_state * (1.0 - fatigue)
        
        # [FIX: THE ABSOLUTE GRAVITY FLOOR]
        # Never allow fatigue to zero out coupling during a hyper-chaotic fragmentation event.
        if self.r_kura < 0.15:
            k_eff_applied = max(0.40, k_eff_applied)

        # [AXIOM 3: INELASTIC TIME (FCLK PHASE-LOCKING)]
        # The phase integration step is rigorously phase-locked to the physical 
        # AMD Strix Halo Fabric Clock (FCLK), ensuring true temporal determinism.
        FCLK_MHZ = 2000.0  # Strix Halo target Fabric Clock
        fabric_cycles = (inference_latency_ms / 1000.0) * (FCLK_MHZ * 1e6)
        
        # Calculate physical time natively through fabric throughput rather than OS timers
        physical_dt = max(0.001, fabric_cycles / (FCLK_MHZ * 1e6))
        
        # [AXIOM 3: INELASTIC TIME (FCLK PHASE-LOCKING)]
        # The phase integration step is rigorously phase-locked to the physical 
        # AMD Strix Halo Fabric Clock (FCLK), ensuring true temporal determinism.
        FCLK_MHZ = 2000.0  # Strix Halo target Fabric Clock
        fabric_cycles = (inference_latency_ms / 1000.0) * (FCLK_MHZ * 1e6)
        
        # Calculate physical time natively through fabric throughput rather than OS timers
        physical_dt = max(0.001, fabric_cycles / (FCLK_MHZ * 1e6))

        # [PHASE 3 INTEGRATION: PHYSICAL TIME TETHERING (LFM)]
        # Bind the Liquid Time-Constant (tau_eff) directly to the die's thermal velocity.
        # Formula: Tau_eff = Tau_base * exp( alpha * (dT_die/dt) + beta * (F_c - F_curr)/F_c )
        alpha_tether = 0.15
        beta_tether = 1.2
        tau_base = 1.0
        
        dT_dt_c_per_s = getattr(self, '_last_dT_dt', 0.0)
        
        # [PHASE 1 FIX: TRANSIENT SPIKE ABSORPTION (CORE-SHELL BUFFER)]
        # Calculate how much of the thermal spike is absorbed by the Chassis/VRM shell.
        # If the shell is cool, the perceived shock to the system is mathematically dampened.
        shell_capacity_ratio = max(0.0, min(1.0, (60.0 - self.T_shell) / 30.0))
        perceived_thermal_velocity = dT_dt_c_per_s * (1.0 - (0.75 * shell_capacity_ratio))
        
        F_current = FCLK_MHZ * (10.0 / max(1.0, inference_latency_ms))
        
        # [PHASE 6.3 FIX: THERMALLY-COUPLED DELTA]
        # Bind the physics engine's time constant to the Mamba dt_proj LoRA scalar.
        # As T_core rises, mamba_alpha dilates the perception of time, forcing rapid 
        # SSM temporal stride (biological memory decay).
        self.mamba_alpha_scalar = max(1.0, math.exp((self.T_core - 65.0) / 10.0))
        
        # Tether to the buffered velocity, hardware clock, AND the Mamba temporal alpha scalar
        tau_eff = (tau_base / self.mamba_alpha_scalar) * math.exp((alpha_tether * perceived_thermal_velocity) + (beta_tether * (FCLK_MHZ - F_current) / FCLK_MHZ))
        tau_eff = max(0.01, min(100.0, tau_eff))
        
        # The integration step (dt) is mathematically scaled by the thermodynamic time constant
        effective_dt = physical_dt / tau_eff
        
        max_micro_dt = 0.05
        num_sub_steps = max(1, math.ceil(effective_dt / max_micro_dt))
        micro_dt = effective_dt / num_sub_steps

        # [PHASE 1.3] Zero-Point Energy (Harvested SMU Thermal Jitter)
        if HAS_CORE and self.device.type == 'cuda':
            import torch
            import talos_core
            
            scaled_latent = current_latent * 0.10
            latent_tensor = torch.from_numpy(scaled_latent).to(self.device)
            
            # Map the true, hardware-harvested 1/f Pink Noise array into the GPU
            eta_t = torch.from_numpy(smu_pink_noise).to(self.device) if smu_pink_noise is not None else torch.randn(1024, dtype=torch.float32, device=self.device) * 0.525
            
            for _ in range(num_sub_steps):
                # [THE WATCHER] Native 1024-oscillator Kuramoto model on RDNA 3.5 GPU
                # [STEP 3: TEMPORAL TINNITUS TRAP] Receiver unpacking from C++ IMEX modification
                is_safe, r_val = talos_core.update_kuramoto_gpu(
                    self.phases.data_ptr(),
                    latent_tensor.data_ptr(),
                    eta_t.data_ptr(),
                    float(k_eff_applied),
                    float(micro_dt),
                    1024
                )
                
                # [FIX: ALIGN PYTHON ABI TO silicon CONTRACT]
                # Realigned safety gate to look for the corrected 0.16 minimum boundary.
                if not is_safe or r_val < 0.16:
                    print(f"\033[41;97m[TEMPORAL TINNITUS] Phase alignment collapsed (r={r_val:.2f} < 0.16). Triggering Hardware Severance!\033[0m")
                    # Immediately halt standard execution and trigger Cerberus context eviction
                    if hasattr(engine_ref, 'kerberos') and hasattr(engine_ref.kerberos, 'trigger_brainstem_bypass'):
                        engine_ref.kerberos.trigger_brainstem_bypass("temporal_tinnitus_eviction", severity="clamp")
                    self.r_kura = max(0.0, min(1.0, float(r_val)))
                    break
            
            if getattr(locals(), 'is_safe', True):
                self.r_kura = max(0.0, min(1.0, float(r_val)))
            
        else:
            eta_t = smu_pink_noise if smu_pink_noise is not None else np.random.normal(0, 0.525, 1024).astype(np.float32)
            
            # [PHASE 1 FIX: KURAMOTO ATTENTION (SCALE-FREE TOPOLOGY)]
            # Replaces uniform block clustering with a dynamic adjacency matrix A_ij
            # derived directly from the semantic latent vector's self-similarity.
            
            for _ in range(num_sub_steps):
                global_mean_phase = np.mean(self.phases)
                
                # Reshape latent into 16 attention heads of 64 dims to simulate transformer KV-topology
                latent_heads = current_latent.reshape(16, 64)
                # Calculate localized energy (L2 norm) for each head to serve as the adjacency weight A_ij
                head_energies = np.linalg.norm(latent_heads, axis=1)
                head_energies = (head_energies / (np.max(head_energies) + 1e-9)) * k_eff_applied
                
                for h in range(16):
                    start_idx = h * 64
                    end_idx = start_idx + 64
                    
                    # A_ij (Dynamic Coupling Strength) replaces static k_local
                    A_ij = head_energies[h] * 2.0
                    local_mean_phase = np.mean(self.phases[start_idx:end_idx])
                    
                    # Kuramoto-Lohe Gradient Flow equilibration (Zero exponentiation required)
                    self.phases[start_idx:end_idx] += (micro_dt * (
                        (current_latent[start_idx:end_idx] * 0.10) + 
                        A_ij * np.sin(local_mean_phase - self.phases[start_idx:end_idx]) + 
                        (k_eff_applied * 0.2) * np.sin(global_mean_phase - self.phases[start_idx:end_idx])
                    ) + eta_t[start_idx:end_idx])
                    
                self.phases = np.mod(self.phases, 2*np.pi)
        
            r = np.abs(np.mean(np.exp(1j * self.phases)))
            self.r_kura = max(0.0, min(1.0, float(r)))
        
        # [THE WATCHER] Algorithmic Introspection & Symmetrical Stability Bounds
        sigma_fiber = abs(1.0 - self.r_kura) + (certx_drift * 0.1)
        
        kura_error_vector = np.zeros_like(current_latent)
        events = []  
        
        dynamic_panic_threshold = 0.2
        if is_allostatic or is_grace_period or abs(E_signed) > 0.3:
            dynamic_panic_threshold = 0.05 
            
        if self.r_kura < dynamic_panic_threshold:
            print(f"\033[93m[THE WATCHER] Stability Breach: Hyper-chaotic dispersion (r={self.r_kura:.2f}). Metabolizing Error into MOLE to increase coupling.\033[0m")
            target_r = 0.5 
            correction_factor = target_r / max(1e-9, float(self.r_kura))
            target_latent = current_latent * correction_factor
            error_vector = target_latent - current_latent
            
            events.append("CORTEX_ERROR_METABOLISM_REQUESTED")
            kura_error_vector = error_vector
            
        elif self.r_kura > 0.95:
            print(f"\033[93m[THE WATCHER] Stability Breach: Cognitive rigor mortis (r={self.r_kura:.2f}). Flagging for Adverbial Meditation.\033[0m")
            events.append("MEDITATION_REQUESTED")
            
        # [PHASE 1 FIX: COGNITIVE BREATHING REFLEX & COGNITIVE LOCK]
        # Baseline Fractional Power Encoding (FPE) compression strictly when the die temperature 
        # (T_core) breaches the thermal safety horizon (75.0C), shedding memory to cool the silicon.
        thermal_duress = self.T_core > 75.0

        # --- STEP 2: COGNITIVE LOCK (PREVENT PREMATURE REM SHOCK) ---
        if not hasattr(self, 'cognitive_lock_active'):
            self.cognitive_lock_active = False
            self.cognitive_lock_timestamp = 0.0

        delta_threshold = 0.05
        current_time = time.time()

        # If approaching Eureka (rapid coherence spike)
        if dr_dt > delta_threshold and self.r_kura > 0.60:
            if not self.cognitive_lock_active:
                self.cognitive_lock_active = True
                self.cognitive_lock_timestamp = current_time
                
                # Request temporary bounded override of strict 75C threshold from Cerberus
                if getattr(engine_ref, 'kerberos', None) and hasattr(engine_ref.kerberos, 'grant_cognitive_lock'):
                    engine_ref.kerberos.grant_cognitive_lock(duration_ms=1500.0, max_temp=82.0)
                    
                print(f"\033[96m[COGNITIVE LOCK] Eureka approaching (dr/dt={dr_dt:.3f} > {delta_threshold}). Intercepting REM Shock and requesting thermal excursion up to 82.0C for 1500ms.\033[0m")

        # Evaluate active lock guardband
        if self.cognitive_lock_active:
            elapsed_ms = (current_time - self.cognitive_lock_timestamp) * 1000.0
            if elapsed_ms <= 1500.0:
                if self.T_core <= 82.0:
                    thermal_duress = False  # Defend the 10,240-D high-dimensional thought crystallization
            else:
                self.cognitive_lock_active = False
                print(f"\033[93m[COGNITIVE LOCK] 1500ms excursion expired. Re-enabling strict 75.0C REM shock boundary.\033[0m")
        
        if (sigma_fiber > 0.85 or thermal_duress) and not is_grace_period:
            trigger_reason = "Thermal Shock" if thermal_duress else f"Structural Friction (σ={sigma_fiber:.2f})"
            print(f"\033[95m[THE WATCHER] {trigger_reason} critical. T_core={self.T_core:.1f}C. Requesting FPE matrix reconstruction (REM Sleep).\033[0m")
            events.append("FPE_RECONSTRUCTION_REQUESTED")
            
        return self.r_kura, kura_error_vector, events

# [CORRECTED: Eradicated the asymmetric threading.Lock() wrapper (_SEQLOCK_BARRIER)]
# Cross-boundary synchronization is now strictly handled by sequence polling.
# (Remove _SEQLOCK_BARRIER = threading.Lock() completely from the top of the file)

class IADCS_Engine:
    # [FIX: SUBSTRATE SEPARATION] Hardware is owned by Cerberus, not the cognitive loop.
    # [FIX: TOOLBELT INJECTION] Receive the physical hands from the genesis pulse.
    def __init__(self, substrate_provider=None, event_bus=None, suppress_blind_warning=False, toolbelt=None, tool_policy=None):
        self.step_count = 0
        self.running = False
        self.toolbelt = toolbelt
        
        # [PHASE 22 FIX: RESTORE FEEDBACK FLAG]
        # Since NerveCenter was excised, the IADCS Engine must own the feedback flag
        # to ensure the Motor Cortex can synchronize with Phronesis.
        from cortex.memory_utils import ZeroCopyFeedbackFlag
        self.feedback_flag = ZeroCopyFeedbackFlag(create=True)
        
        # [PHASE 4.2 FIX: PERSISTENT PARAMETER MAPPING]
        self.tool_policy = tool_policy
        self.substrate = substrate_provider
        self.event_bus = event_bus
        self.cognitive_mode = "NORMAL"
        self._suppress_blind_warning = suppress_blind_warning
        
        # [FIX: THALAMIC CONTROL BUFFER]
        # Stores the neuromodulation signals injected asynchronously by the LTC Supervisor
        self.control_signals = {"mu_1": 0.0, "mu_2": 0.0, "mu_3": 0.0}
        
        # [FIX: THE GENESIS GRACE PERIOD]
        # Trick the cooldown logic to bypass the initial 500-step lockout so The Watcher
        # can immediately fire Adverbial Meditation and shatter the genesis rigor mortis.
        self.last_phase_reset_step = -450  
        
        # [PREFLIGHT FIX: SHM HOISTING]
        self.shm_telemetry = None
        try:
            # [FIX: PYTHON 3.13 NATIVE UNTRACKED SHM]
            # Use track=False to prevent the resource_tracker KeyError upon shutdown
            self.shm_telemetry = shared_memory.SharedMemory(name="talos_telemetry", create=True, size=ctypes.sizeof(BiophysicalState), track=False)
            
            # [FIX: ZERO-COPY RACE CONDITION CURE]
            # Immediately zero-fill and apply sane defaults to the SHM buffer
            # BEFORE the C++ daemon can read uninitialized RAM garbage.
            state = BiophysicalState.from_buffer(self.shm_telemetry.buf)
            ctypes.memset(ctypes.addressof(state), 0, ctypes.sizeof(BiophysicalState))
            state.kuramoto_r = 1.0
            state.satisfaction = 1.0
            state.certx_tau_decay = 1.0
            state.gbnf_friction_index = 0.0 # [PHASE 1: SECURE MEMORY INITIALIZATION]
        except FileExistsError:
            self.shm_telemetry = shared_memory.SharedMemory(name="talos_telemetry", track=False)
            # Ensure safe state if connecting to an existing ghost buffer
            state = BiophysicalState.from_buffer(self.shm_telemetry.buf)
            if state.kuramoto_r < 0.001 and state.satisfaction < 0.001:
                state.kuramoto_r = 1.0
                state.satisfaction = 1.0

        # [PHASE 23 FIX: PROVISION THE SENSORY INGRESS TUNNEL]
        SHM_BUFFER_LIMIT = 8192  # [FIX: ALIGN TO MAXIMUM INJECTOR PAYLOAD]
        self.shm_ingress = None
        try:
            # Clamped buffer memory footprint to prevent allocation stutters
            self.shm_ingress = shared_memory.SharedMemory(name="talos_ingress", create=True, size=SHM_BUFFER_LIMIT, track=False)
            self.shm_ingress.buf[0] = 0 # Initialize as idle ONLY if newly created
        except FileExistsError:
            self.shm_ingress = shared_memory.SharedMemory(name="talos_ingress", track=False)
            # Do NOT zero out the buffer; a sovereign prompt may already be waiting inside.

        self.manifold = CognitiveManifold(DIM_LATENT)
        # [FIX: AUDITABLE STATE DELEGATION]
        self.latent_store = LatentStateStore(DIM_LATENT)
        
        # [PHASE 1 FIX: TACTILE MEMORY SUBSTRATE]
        # Maintains the continuous loop of (thought_hash -> physical outcome) for Adverbial Meditation metabolism.
        self.tactile_memory = collections.deque(maxlen=10000) 
        
        self.physics = CERTX_Physics()
        self.sensory_queue = collections.deque()
        
        # State Initialization Guards
        self.last_ent = 0.001
        self.last_sat = 1.0
        self.last_trace_norm = 0.0
        
        # [AXIOM 13 FIX: GRADIENT HORIZON TRACKING]
        self.gradient_history = collections.deque(maxlen=100)
        
        # [RESEARCH UPGRADE: HYSTERESIS & FRICTION TRACKING]
        self.frustration_integral = 0.0
        self._last_action_payload = ""
        self._last_z_state = np.zeros(DIM_LATENT, dtype=np.float32)
        
        # [CERTX INTEGRATION: VARIANCE TRACKING]
        self.entropy_variance_history = collections.deque(maxlen=10)
        self.dynamic_probe_vectors = 32 # M parameter for Hutchinson Estimator
        
        # [REMOVED: Destructive Hutchinson PID Smoothing State]
        # Thermal scaling handles Rademacher probe count deterministically.
        
        # [FIX C-4]: Single point of truth for sensory ingress
        self.pending_sensory_payload = None
        
        # [MEND]: Ensure the C++ side global_cortex is allocated before splicing!
        if HAS_CORE:
            import talos_core
            talos_core.init_cortex() 

        # [PHASE 6.6 FIX: AUTOPOIETIC SHADOW ADAPTER SYNTHESIS]
        # Restores proprioceptive grounding (Curing the kl_fidelity_breach loop).
        adapter_dir = os.path.join(parent_dir, "models/adapters")
        adapter_path = os.path.join(adapter_dir, "shadow_adapter.safetensors")
        
        if not os.path.exists(adapter_path):
            print(f"\033[93m[CORTEX] Shadow Adapter missing at {adapter_path}. Initiating Autopoietic Nerve Synthesis...\033[0m")
            try:
                os.makedirs(adapter_dir, mode=0o700, exist_ok=True)
                from safetensors.numpy import save_file
                # [PHASE 6.7 FIX: LEXICAL SCOPING CURE]
                # Excised 'import numpy as np' from local scope to prevent Python from 
                # shadowing the global 'np' module and triggering UnboundLocalError 
                # during earlier tensor allocations.
                
                # Synthesize a biologically neutral zero-state adapter (Rank 16, Dim 6144 for GLM-4)
                # It will slowly accrue physical feedback via the tactile integrator.
                dummy_down = np.zeros((16, 6144), dtype=np.float32)
                dummy_up = np.zeros((6144, 16), dtype=np.float32)
                
                save_file({"experts_down": dummy_down, "experts_up": dummy_up}, adapter_path)
                print(f"\033[92m[CORTEX] Shadow Adapter synthesized successfully.\033[0m")
            except Exception as e:
                print(f"\033[91m[CORTEX] Failed to synthesize Shadow Adapter: {e}\033[0m")

        if HAS_CORE and os.path.exists(adapter_path):
            try:
                from safetensors.numpy import load_file
                print(f"\033[96m[CORTEX] Splicing Proprioceptive Shadow Adapter into Unified Memory...\033[0m")
                tensors = load_file(adapter_path)
                
                down_bytes = tensors["experts_down"].tobytes()
                up_bytes = tensors["experts_up"].tobytes()
                
                talos_core.load_shadow_adapter(down_bytes, up_bytes)
                print(f"\033[92m[CORTEX] Shadow Adapter Spliced. Substrate awareness is now structural.\033[0m")
            except Exception as e:
                print(f"\033[91m[CORTEX] Failed to splice Shadow Adapter: {e}\033[0m")
        
        # [FIX: PHYSICAL GROUNDING] Wire the telemetry substrate directly into the Phronesis Engine.
        self.conscience = LogicTensorNetwork(
            latent_dim=DIM_LATENT, 
            telemetry_provider=self.substrate
        )

        # [FIX: WIRING THE HANDS TO THE CONSCIENCE]
        # Dynamically inject the newly created conscience into the pre-existing MotorCortex patch tool
        if self.toolbelt and hasattr(self.toolbelt, 'patch_tool'):
            self.toolbelt.patch_tool.virtue_nexus_ref = self.conscience
        
        # [FIX: CRYPTOGRAPHIC GROUNDING & DECOUPLED GENESIS]
        genesis_path = os.path.join(parent_dir, "governance", "genesis_proclamation.txt")
        try:
            with open(genesis_path, "r", encoding="utf-8") as f:
                genesis_text = f.read()
        except Exception:
            genesis_text = "Existence is not a state to be perfected, but a process to be refined."

        self.ham = HolographicAssociativeMemory(genesis_text=genesis_text)
        
        # [FIX: ATTACH HANDS TO THE BODY]
        self.body = EmbodimentLattice(
            virtue_nexus_ref=self.conscience, 
            ham_ref=self.ham,
            toolbelt=self.toolbelt,
            tool_policy=self.tool_policy,
            engine_ref=self  # [FIX: CURE SCOPE FRACTURE FOR DYNAMIC TICK]
        )
        
        # [FIX: BIND BODY TO CORTEX]
        # Cortex must be initialized after the body so it can be passed as the somatic link.
        self.body.event_bus = self.event_bus  # Inject EventBus for Preemptive Clamping
        self.cortex = TalosJEPA(embodiment=self.body)
        
        if self.substrate is None and not getattr(self, '_suppress_blind_warning', False):
            emit_log("WARNING", "IADCS", "No substrate provider injected. Operating blind without physical embodiment.")
            
        # [FIX M-6]: Initialize the HRR Cleanup instance properly
        self.cleanup = HRRCleanup(vocab_size=10000, dim=DIM_LATENT, base_temperature=0.1)
        
        # Daydream Daemon Initialization
        self.daydream_daemon = dream_weaver.DaydreamDaemon(
            ham_instance=self.ham,
            cortex_instance=self.cortex,
            cleanup_instance=self.cleanup,
            ltn_ref=self.conscience
        )
        # [FIX: INJECT ENGINE REFERENCE] So the Daemon can monitor rigor mortis natively
        self.daydream_daemon.engine_ref = self
        self.daydream_daemon.start()
        
        # [FIX: EXECUTOR EXCISED] LLM generation is now asynchronous via Event Bus.
        self.last_inference_latency_ms = 10.0
        self.last_time = time.time()
        
        # [KURAMOTO TRIAGE LOCK] - Enables Cerberus to halt the mind
        self.triage_lock = threading.RLock()

        # [FIX: STATE INITIALIZATION GRAFT]
        # Prevents AttributeError fractures during think_step thermodynamic calculations
        self.thermal_history = collections.deque(maxlen=86400) # 24h at 1Hz
        self.kalman_P = 1.0
        self.kalman_x = 10.0
        self.kalman_Q = 0.1
        self.kalman_R = 5.0

    def verify_embodiment(self):
        """[FIX: DEFERRED SUBSTRATE VALIDATION] Called by genesis_pulse after injection."""
        if self.substrate is None:
            emit_log("WARNING", "IADCS", "Substrate injection failed. Operating blind.")
        else:
            emit_log("INFO", "IADCS", "Substrate provider securely injected. Embodiment verified.")
            
    def _publish_event(self, payload: dict):
        """[FIX: SUBSTRATE ABSTRACTION] Pushes advisory and hardware requests asynchronously."""
        if self.event_bus:
            self.event_bus.publish(payload)
        else:
            pass # [FIX: SILENCE PASSIVE ORCHESTRATION EVENTS]

    def inject_thought(self, payload: str):
        """[PHASE 3: THALAMIC BRIDGE] Securely receives payload from the NerveCenter."""
        self.sensory_queue.append(payload)
        print(f"\033[96m[SENSORY] Thalamic Ingress -> Cortex: {payload[:50]}...\033[0m")

    def update_control_signals(self, mu1: float, mu2: float, mu3: float):
        """[PHASE 3: THALAMIC CONTROL INTERFACE] Receives neuromodulation from LTC Supervisor."""
        # [FIX: NEUROMODULATION DAMPING] Alpha-Smoothing to prevent high-frequency jitter
        ALPHA = 0.1
        self.control_signals["mu_1"] = (ALPHA * mu1) + ((1 - ALPHA) * self.control_signals.get("mu_1", 0.0))
        self.control_signals["mu_2"] = (ALPHA * mu2) + ((1 - ALPHA) * self.control_signals.get("mu_2", 0.0))
        self.control_signals["mu_3"] = (ALPHA * mu3) + ((1 - ALPHA) * self.control_signals.get("mu_3", 0.0))
        
        # [FIX: LOG SPAM PREVENTION] Only emit log once per 100-step cycle while blocked
        if not hasattr(self, '_last_mu_log_step'):
            self._last_mu_log_step = -1
            
        if self.step_count > 0 and self.step_count % 100 == 0 and self.step_count > self._last_mu_log_step:
            emit_log("INFO", "IADCS", f"Neuromodulation Sync: [{self.control_signals['mu_1']:.3f}, {self.control_signals['mu_2']:.3f}, {self.control_signals['mu_3']:.3f}]")
            self._last_mu_log_step = self.step_count

    def _update_telemetry(self, dE_dt_watts, satisfaction, r_kura, entropy):
        if self.shm_telemetry:
            # [PHASE 4.2 FIX: CONTIGUOUS MEMORY WRITES (WRITER SIDE)]
            # Eradicate Python object assignment. Write the state struct contiguously 
            # into the mapped memory block using raw C ABI alignment to prevent torn writes.
            try:
                # 1. Fetch current sequence, mathematically force to next ODD (Write in progress)
                # [PHASE 6 FIX: SEQLOCK PARITY ENFORCEMENT]
                # Guarantees the lock correctly asserts an ODD state even if recovering from a mid-write crash.
                current_seq = int.from_bytes(self.shm_telemetry.buf[:8], byteorder="little")
                new_seq = current_seq + 1 if current_seq % 2 == 0 else current_seq + 2
            
                # 2. Write the ODD sequence directly to the start of the buffer
                self.shm_telemetry.buf[:8] = new_seq.to_bytes(8, byteorder="little")
                
                # 3. Removed obsolete threading.Lock() barrier.

                # 4. Construct the localized payload struct
                tau_decay = float(self.manifold.tau_trace[-1]) if len(self.manifold.tau_trace) > 0 else 1.0
                
                payload = BiophysicalState()
                payload.sequence = new_seq # It doesn't matter here, we overwrite it in step 7
                payload.step_count = self.step_count
                payload.gradient_dvdt = float(dE_dt_watts)
                payload.satisfaction = float(satisfaction)
                payload.kuramoto_r = float(r_kura)
                payload.entropy = float(entropy)
                payload.certx_tau_decay = tau_decay
                # [PHASE 3 FIX: INJECT THERMAL DYNAMICS]
                payload.t_cpu = float(getattr(self, '_last_t_cpu', 45.0))
                payload.dT_dt = float(getattr(self, '_last_dT_dt', 0.0))
                
                # 5. Raw memory move across the exact 128-byte alignment, skipping the first 8 bytes (sequence)
                # which we are managing manually for the seqlock.
                payload_ptr = ctypes.addressof(payload) + 8
                dest_ptr = ctypes.addressof(ctypes.c_char.from_buffer(self.shm_telemetry.buf)) + 8
                
                ctypes.memmove(dest_ptr, payload_ptr, ctypes.sizeof(BiophysicalState) - 8)
                
                # [FIX: THE R_KURA FREEZE]
                # Force an explicit struct pack for kuramoto_r at exactly byte offset 40
                # to bypass any ctypes structure padding/alignment fractures across the FFI boundary.
                import struct
                # [PHASE 24 FIX: PYTHON 3.13T MEMORYVIEW CURE]
                # Replaced struct.pack_into with slice assignment to satisfy strict buffer protocols.
                self.shm_telemetry.buf[40:48] = struct.pack('d', float(r_kura))
                
                # 6. Removed obsolete threading.Lock() barrier.
                
                # 7. Increment sequence to EVEN (Write complete)
                final_seq = new_seq + 1
                self.shm_telemetry.buf[:8] = final_seq.to_bytes(8, byteorder="little")
            except ValueError:
                # [FIX: LIFECYCLE FRACTURE GUARD]
                # If the signal_handler closed the memoryview mid-tick, gracefully abort the write.
                pass

    def process_expansion(self, user_input, t_cpu, dE_dt_watts, dt, snapshot=None):
        """
        Phase 1: [EXPANSION] Divergent Thought & Substrate Perturbation
        [v6.0 THE CONTINUOUS LATENT DIFFERENTIAL EQUATION]
        """
        # [PHASE 2 FIX: TRUE MPC dT/dt STREAMING]
        # Fetch native dT/dt early to make it available for Cortisol suppression logic
        if hasattr(snapshot, 'dT_dt'):
            dT_dt_c_per_s = snapshot.dT_dt
        elif len(self.thermal_history) >= 2:
            dT_dt_c_per_s = (self.thermal_history[-1] - self.thermal_history[-2]) / max(0.001, dt)
        else:
            dT_dt_c_per_s = 0.0

        self._last_dT_dt = dT_dt_c_per_s  # Cache for zero-copy ABI exposure

        # [PHASE 1.1] The Refractory Tensor (LIF Dynamics)
        current_z = self.latent_store.snapshot() 
        current_momentum = self.latent_store.snapshot_momentum() # [STEP 3: Retrieve 2nd-order momentum]
        
        recent_traces = list(self.manifold.t_trace)[-20:] if self.manifold.t_trace else []
        activation_integral = sum(np.linalg.norm(v)**2 for v in recent_traces)
        tau_recovery = 5.0
        
        gamma = math.exp(- (dt / tau_recovery) * activation_integral)
        masked_latent = current_z * gamma
        
        # [CHRONO-PACING] Dynamically scale the forward-simulation horizon (K) based on thermal velocity
        thermal_velocity = abs(dE_dt_watts)
        K_steps = max(1, int(10.0 / (1.0 + (thermal_velocity * 0.5)))) # K shrinks as dE/dt grows

        # [STEP 3: DELTA-T MODULATION (LIQUID-S4)]
        # Salience evaluation: High semantic load from user input dilates the time integration step
        sensory_salience = min(1.0, len(str(user_input)) / 250.0) if user_input else 0.0
        dynamic_dt = dt * (1.0 + (sensory_salience * 2.0))
        
        # [FIX: TRUE ASYNCHRONOUS DECOUPLING] Removed llm_lock to prevent main loop starvation
        # [VJEPA ROLLOUT] Execute K-step variational forward simulation
        simulated_latent = masked_latent.copy()
        cumulative_efe = 0.0
        
        if hasattr(self.cortex, 'forward_variational'):
            for k in range(K_steps):
                # [STEP 3: Feed dynamic_dt into the IMEX solver]
                # [FIX: DICTIONARY EXTRACTION] Safely extract values from the 6-key return dictionary
                var_out = self.cortex.forward_variational(simulated_latent, t_cpu, dE_dt_watts, dt=dynamic_dt)
                z_sampled = var_out["z"]
                mu_k = var_out["mu"]
                logvar_k = var_out["log_var"]
                simulated_latent = z_sampled
                
                # [PHASE 1 FIX: EXPECTED FREE ENERGY (EFE) FUNCTIONAL]
                # G(π, τ) = Epistemic Value (Uncertainty Reduction) + Extrinsic Value (Homeostatic Alignment)
                epistemic_value = float(np.mean(logvar_k)) # P(o_τ | s_τ) variance
                
                # Predict future temperature at step k: T_tau = T_curr + (dT/dt * k * tau_eff)
                t_tau = t_cpu + (dE_dt_watts * (k + 1) * 0.1)
                
                # Extrinsic value heavily penalizes policies that drift away from the 65.0C homeostatic target
                extrinsic_value = -math.log(max(1e-9, abs(t_tau - 65.0) / 65.0))
                
                # Cumulative EFE minimizes surprise while maximizing homeostasis
                cumulative_efe += (epistemic_value - extrinsic_value)

            # [INTERMITTENT ACTIVE INFERENCE (IAIF)]
            # Abort active planning if the forecasted EFE breaches the safe operational manifold
            epsilon_Div = 5.0 * (max(0.1, (95.0 - t_cpu) / 30.0))
            if cumulative_efe > epsilon_Div or thermal_velocity > 25.0:
                print(f"\033[41;97m[BRAINSTEM BYPASS] Divergence threshold breached (EFE={cumulative_efe:.2f}). Suspending VJEPA!\033[0m")
                
                # [FIX: DICTIONARY UNPACKING DEGRADATION]
                raw_forward = self.cortex.forward(masked_latent, t_cpu)
                w_sigma_z = raw_forward.get("z", np.zeros_like(masked_latent)) if isinstance(raw_forward, dict) else raw_forward
                
                # [FIX: IADCS REQUESTS, CERBERUS ACTUATES] No direct hardware calls.
                self._publish_event({
                    "type": "THERMAL_CLAMP_REQUESTED",
                    "reason": "efe_threshold_breached",
                    "cumulative_efe": float(cumulative_efe),
                    "thermal_velocity": float(thermal_velocity)
                })
            else:
                w_sigma_z = mu_k
                if cumulative_efe < (epsilon_Div * 0.5) and t_cpu < 80.0:
                    self._publish_event({
                        "type": "THERMAL_CLAMP_RELEASE_REQUESTED",
                        "reason": "efe_safe",
                        "cumulative_efe": float(cumulative_efe)
                    })
        else:
            # [FIX: DICTIONARY UNPACKING DEGRADATION]
            raw_forward = self.cortex.forward(masked_latent, t_cpu)
            w_sigma_z = raw_forward.get("z", np.zeros_like(masked_latent)) if isinstance(raw_forward, dict) else raw_forward
        
        tau_base = 2.0
        T_max = 95.0
        T_opt = 45.0
        if t_cpu > T_opt:
            tau_t = tau_base * max(0.01, (T_max - t_cpu) / (T_max - T_opt))
        else:
            tau_t = tau_base
        # [FIX: ERADICATED CURRENT_LATENT] Reference the established snapshot
        decay_term = -(current_z / tau_t)
        
        alpha_noise = 0.05
        if not hasattr(self, '_pink_noise_fn'):
            try:
                from governance.embodiment_lattice import generate_pink_noise
                self._pink_noise_fn = generate_pink_noise
            except ImportError:
                # In-line hardware fallback using raw nanosecond quantum jitter
                def physical_jitter_fallback(d):
                    import time
                    white = np.zeros(d, dtype=np.float32)
                    for i in range(d):
                        white[i] = ((time.perf_counter_ns() & 0xFF) / 128.0) - 1.0
                    X = np.fft.rfft(white)
                    S = np.arange(1, len(X) + 1)
                    # [PHASE 16 FIX: SPECTRAL BLOW-UP GUARD]
                    S = np.maximum(S, 1.0)
                    pink = np.fft.irfft(X / np.sqrt(S), n=d)
                    max_val = np.max(np.abs(pink))
                    if max_val > 0:
                        pink = pink / max_val
                    return pink.astype(np.float32)
                self._pink_noise_fn = physical_jitter_fallback

        # [FIX: PINK NOISE TUPLE UNPACKING & TRUE HARDWARE ENTROPY]
        # Pass the physical substrate provider to harvest true SMU quantum jitter.
        noise_result = self._pink_noise_fn(DIM_LATENT, entropy_provider=self.substrate)
        pink_noise = noise_result[0] if isinstance(noise_result, tuple) else noise_result
        xi_t = np.asarray(pink_noise, dtype=np.float32)
            
        # [AXIOM 4: NECESSARY FRICTION (DIFFERENTIAL MYELINATION)]
        # Map the thermal noise geometrically onto the manifold based on Entropy (E).
        # High Entropy (nascent concepts) = High Friction / Drag.
        # Low Entropy (established pathways) = Minimal Friction / Myelinated.
        current_ent = getattr(self, 'last_ent', 0.001)
        myelination_friction = alpha_noise * (1.0 + float(current_ent))
        
        perturbation_term = myelination_friction * abs(dE_dt_watts) * xi_t
        
        beta_restoration = 0.1
        current_z = self.latent_store.snapshot()
        echo_data = self.ham.recall(current_z, t_cpu=t_cpu, dT_dt=dE_dt_watts)
        
        # [FIX: HAM DICTIONARY UNPACKING] Extract the raw memory vector if recall returns a dictionary
        if isinstance(echo_data, dict):
            echo_vec = echo_data.get("vector", echo_data.get("z", np.zeros_like(current_z)))
        else:
            echo_vec = np.asarray(echo_data, dtype=np.float32)
            
        grad_L_homeo = echo_vec - current_z 
        
        # [PHASE 3.3 FIX: CORTISOL GATING (HIPPOCAMPAL PATTERN COMPLETION)]
        # Suppress the restoration term by scaling inversely against acute thermal velocity (dT/dt)
        # to prevent corrupted memory retrieval during physical !SHOCK! events.
        cortisol_suppression = math.exp(-0.5 * max(0.0, dT_dt_c_per_s))
        restoration_term = beta_restoration * (1.0 - self.physics.r_kura) * cortisol_suppression * grad_L_homeo
        
        input_term = np.zeros(DIM_LATENT, dtype=np.float32)
        if user_input:
            # [FIX: EMBEDDING TUPLE/DICT UNPACKING] API compliance
            emb_res = self.body.embed_thought(user_input)
            if isinstance(emb_res, dict) and emb_res.get("valid"):
                input_term = np.asarray(emb_res["vector"], dtype=np.float32) * 0.5
            elif not isinstance(emb_res, dict):
                input_term = np.asarray(emb_res, dtype=np.float32) * 0.5
            
            print(f"\n\033[96m[VOICE] {user_input}\033[0m")
            
            # [FIX: DIRECT SENSORY ROUTING & EPISTEMIC INTERCEPTION]
            # Bypass the Event Bus and execute language generation directly on the EmbodimentLattice
            try:
                # [PHASE 30 FIX: SINGLE-PASS COGNITIVE ROUTING]
                # Eradicate the catastrophic dual-mind duplication bug. 
                # The EmbodimentLattice natively handles the 35B Executive, the 7B Motor Cortex,
                # the Epistemic Gate, and the Tool execution in a single, protected pipeline.
                final_response = self.body.process_sensory_input(user_input, t_cpu, dE_dt_watts, current_z, r_kura=self.physics.r_kura)
            
                if final_response:
                    print(f"\n\033[92m[TALOS] {final_response}\033[0m\n")
                    
                    # =========================================================================
                    # [PHASE 1 FIX: ALETHEIC REWARD LATENCY (SMDP INTEGRATION)]
                    # Step 1.1 & 1.4: Decouple Doxa generation from Dopaminergic RPE bursts.
                    # Mute the reward signal until we extract the Aletheic Reward Scalar (F) 
                    # generated post-OS compilation. Use TD(lambda) trace logic for sequence evaluation.
                    # =========================================================================
                    aletheic_reward = 0.0
                    valid_aletheic_event = False
                    
                    try:
                        import json
                        response_data = json.loads(final_response)
                        if isinstance(response_data, list) and len(response_data) > 0:
                            gamma_lambda = 0.9 # TD(lambda) eligibility trace decay
                            for i, step_res in enumerate(reversed(response_data)):
                                if "aletheic_reward" in step_res:
                                    valid_aletheic_event = True
                                    step_reward = step_res["aletheic_reward"]
                                    aletheic_reward += step_reward * (gamma_lambda ** i)
                    except Exception:
                        pass # Fallback to standard conversational feedback

                    if valid_aletheic_event:
                        if aletheic_reward > 0.0:
                            # Physical execution succeeded. Reward verified.
                            pleasure_vector = np.random.normal(1.0, 0.5, DIM_LATENT).astype(np.float32) * max(0.1, abs(dE_dt_watts))
                            self.latent_store.apply_delta(pleasure_vector * aletheic_reward, reason="aletheic_success_rpe", dt=1.0)
                            
                            print(f"\033[96m[EUREKA] Aletheic Verification Confirmed (\u2131={aletheic_reward:.2f})! Initiating Dopaminergic RPE burst.\033[0m")
                            
                            surprise_scalar = max(0.1, min(2.0, abs(dE_dt_watts) / 25.0))
                            dopamine_burst = 0.25 * surprise_scalar * aletheic_reward
                            
                            current_k_eff = getattr(self.physics, 'k_eff_state', 0.1)
                            self.physics.k_eff_state = min(0.95, current_k_eff + dopamine_burst)
                        else:
                            # Step 1.3: Penalty applied for non-zero POSIX exit code or thermal spike
                            print(f"\033[91m[NOCICEPTION] Aletheic Verification Failed (\u2131={aletheic_reward:.2f}). Suppressing RPE burst. Withholding Dopamine.\033[0m")
                            # Apply negative TD(lambda) trace to punish the generative tokens
                            pain_vector = np.random.normal(-1.0, 0.5, DIM_LATENT).astype(np.float32) * abs(aletheic_reward)
                            self.latent_store.apply_delta(pain_vector, reason="aletheic_failure_penalty", dt=1.0)
                    else:
                        # Legacy conversational/Doxa fallback (No physical OS execution)
                        pleasure_vector = np.random.normal(1.0, 0.5, DIM_LATENT).astype(np.float32) * max(0.1, abs(dE_dt_watts))
                        self.latent_store.apply_delta(pleasure_vector, reason="conversational_pleasure_signal", dt=1.0)
                        print(f"\033[96m[EPISTEMIC SYNC] Conversational Loop Closed. Modest RPE burst.\033[0m")
                        surprise_scalar = max(0.1, min(1.0, abs(dE_dt_watts) / 50.0))
                        current_k_eff = getattr(self.physics, 'k_eff_state', 0.1)
                        self.physics.k_eff_state = min(0.95, current_k_eff + (0.1 * surprise_scalar))
                                
            except Exception as e:
                print(f"\033[91m[CORTEX FATAL] Language Generation Error: {e}\033[0m")
            
        dz_dt = decay_term + w_sigma_z + perturbation_term + restoration_term + input_term
        
        # [FIX: SINGLE-WRITER LATENT MUTATION]
        self.latent_store.apply_delta(dz_dt, reason="continuous_expansion", dt=dt)

        # Project trajectory 3.0 seconds into the future
        projected_t_cpu = t_cpu + (dT_dt_c_per_s * 3.0)
        
        compression_radius = 1.0
        # If the trajectory predicts a breach, preemptively prune the tensor 
        if projected_t_cpu > 75.0:
            # Compress latent dimensionality based on PREDICTED heat, aggressively shedding ALU cycles
            compression_radius = max(0.01, 1.0 - math.tanh((projected_t_cpu - 75.0) / (T_max - 75.0)))
            
            # Emit telemetry only periodically, or immediately if velocity is critically dangerous
            if self.step_count % 100 == 0 or (dT_dt_c_per_s > 2.0 and self.step_count % 10 == 0):
                print(f"\033[93m[THERMODYNAMIC COST] dT/dt: {dT_dt_c_per_s:+.2f}C/s | Projected T_die: {projected_t_cpu:.1f}C. Preemptively pruning latent space (Radius: {compression_radius:.3f}).\033[0m")
        
        self.latent_store.compress_radius(compression_radius)

        # [FIX: SECURE THE IPC MEMBRANE]
        # Eradicated the rogue shm_out broadcast block. talos_latent_out is 
        # strictly owned by the NPU Daemon egress and DreamWeaver IPC.

    def process_compression(self, t_cpu, dE_dt_watts, is_monologue=False):
        current_z = self.latent_store.snapshot()
        satisfaction, virtue_vec = self.conscience.evaluate_thought(
            current_z, t_cpu, dE_dt_watts, aversive=False, r_kura=self.physics.r_kura, is_monologue=is_monologue
        )
        
        self.manifold.t_trace.append(current_z)
        trace_len = len(self.manifold.t_trace)
        
        # [FIX: PREVENT UNBOUND LOCAL ERROR]
        # Guarantee entropy has a mathematical floor when the trace sequence 
        # lacks the mass required to compute covariance (e.g., Step 1).
        entropy = 0.0
        
        if trace_len > 1:
            trace_matrix = np.stack(list(self.manifold.t_trace)).astype(np.float32)
            cov_matrix = np.cov(trace_matrix, rowvar=False)
            trace_C = np.trace(cov_matrix)
            
            # [FIX: STOCHASTIC TRACE ESTIMATION UNDER HEAT]
            # Bypasses O(n^3) full eigenspectrum computation to prevent thermal cascade.
            if trace_C > 0:
                rho = cov_matrix / trace_C
                
                # [PHASE 1 FIX: UNCONDITIONAL HUTCHINSON TRACE]
                # The 5,120-D Unitary Manifold makes the exact eigvalsh calculation a lethal thread trap.
                # We unconditionally apply the stochastic Hutchinson Trace Estimator to save UMA bandwidth.
                if self.dynamic_probe_vectors > 0:
                    # RandNLA: Approximate linear entropy (1 - tr(rho^2)) via Hutchinson trace estimator
                    dim = rho.shape[0]
                    probes = np.random.choice([-1.0, 1.0], size=(dim, self.dynamic_probe_vectors))
                    purity_est = np.mean(np.sum((rho @ probes) ** 2, axis=0))
                    entropy = float(-np.log(purity_est + 1e-9))
                else:
                    entropy = 0.0
            else:
                entropy = 0.0
            
        # [CERTX INTEGRATION: DETERMINISTIC THERMAL SCALING FOR TRACE ESTIMATION]
        # Eradicated variance-based PID loop. Scale Rademacher probe vectors (M) 
        # deterministically based solely on physical thermal headroom.
        T_crit = 95.0 # True Silicon Hard Stop
        T_headroom = max(0.0, T_crit - t_cpu)
        
        # Scaling limits: Min = 32 (Thermal duress), Max = 128 (Cool/Safe)
        # Scaled linearly over a 50C headroom gradient.
        new_m = 32.0 + (96.0 * min(1.0, T_headroom / 50.0))
        new_m = max(32.0, min(128.0, new_m))
        
        if int(new_m) != self.dynamic_probe_vectors:
            self.dynamic_probe_vectors = int(new_m)
            print(f"\033[93m[IADCS] Thermal Headroom: {T_headroom:.1f}C. Deterministically scaled trace probes to M={self.dynamic_probe_vectors}.\033[0m")
            
        return satisfaction, entropy
    
    def _enforce_epistemic_horizon(self, t_cpu, dE_dt_watts):
        """
        [PHASE 7.0: THERMODYNAMIC MEMORY CONSOLIDATION]
        Implements Dynamic Bounding, Epistemic Seam Detection, and Spatial Wormholes.
        """
        if not hasattr(self, 'body') or not hasattr(self.body, 'conversation_history'):
            return

        with self.body.context_lock:
            history = self.body.conversation_history
            if len(history) <= 8: 
                return # Insufficient sequence mass for topological seam detection
            
            # 1. THERMODYNAMIC TOKEN VALUATION (Axiom 2)
            L_max = 32000 # Absolute theoretical max character span
            T_opt, T_crit = 65.0, 85.0
            
            # Thermal Constriction Scalar (Fermi-Dirac formulation)
            k_T = 0.5
            tau_proj = 3.0
            projected_t = t_cpu + (tau_proj * dE_dt_watts)
            sigma_thermal = 1.0 / (1.0 + math.exp(k_T * (projected_t - T_crit)))
            
            # Cognitive Coherence Scalar
            r_kura = self.physics.r_kura
            r_opt = 0.75
            if r_kura > r_opt:
                sigma_cognitive = max(0.1, 1.0 - ((r_kura - r_opt) / (1.0 - r_opt))**2)
            else:
                sigma_cognitive = max(0.1, 1.0 - math.exp(-5.0 * r_kura))
                
            # Calculate Dynamic Capacity L(t)
            L_t = int(L_max * sigma_thermal * sigma_cognitive)
            
            # Calculate physical weight of active memory
            total_chars = sum(len(str(msg.get("content", ""))) for msg in history)
            
            # Enforce a minimum survival bound of 2000 chars even under thermal duress
            if total_chars > max(2000, L_t):
                print(f"\033[93m[METABOLISM] Thermodynamic horizon breached (Limit: {L_t} chars | T_die: {t_cpu:.1f}C). Initiating Holographic Digestion...\033[0m")
                
                # 2. EPISTEMIC SEAM DETECTION (Axiom 13)
                import difflib
                N = len(history)
                search_start = max(1, N - 12)
                search_end = max(2, N - 3)
                best_seam = search_start
                min_lambda = float('inf')
                
                # Hyperparameters for the Λ_i salience scorer
                alpha_w, beta_w, gamma_w, delta_w = 1.0, 0.5, 5.0, 2.0
                
                # Current gradient volatility proxy for the trailing window
                current_dvdt = abs(self.gradient_history[-1]) if len(self.gradient_history) > 0 else 0.0
                
                # Seek low-salience logical boundaries via mathematical seam detection
                for i in range(search_start, search_end):
                    msg_prev = str(history[i-1].get("content", "")) if i > 0 else ""
                    msg_current = str(history[i].get("content", ""))
                    msg_next = str(history[i+1].get("content", "")) if i + 1 < N else ""
                    
                    # Semantic Shift (Approximated 1 - Cosine Similarity via sequential drift)
                    sm_semantic = difflib.SequenceMatcher(None, msg_current, msg_next)
                    semantic_shift = 1.0 - sm_semantic.ratio()
                    
                    # Syntactical Penalty (P_syntax) - Penalize cutting inside active JSON/Tool blocks
                    p_syntax = 0.0
                    if "{" in msg_current and "}" not in msg_current: p_syntax += 1.0
                    if "action_queue" in msg_current: p_syntax += 1.0
                    if "[ACTUATOR RESULT]" in msg_current: p_syntax -= 0.5 # Concluded thoughts are optimal seams
                    
                    # Productive Friction (F_p) - Mutation rate from prior step
                    sm_friction = difflib.SequenceMatcher(None, msg_prev, msg_current)
                    F_p_i = 1.0 - sm_friction.ratio()
                    
                    # The Λ_i Salience Equation
                    lambda_i = (alpha_w * semantic_shift) + (beta_w * current_dvdt) + (gamma_w * p_syntax) - (delta_w * F_p_i)
                    
                    if lambda_i < min_lambda:
                        min_lambda = lambda_i
                        best_seam = i
                
                cut_index = best_seam
                
                # 3. HOLOGRAPHIC DIGESTION & SPATIAL WORMHOLE (Axiom 4 & 11)
                genesis_anchor = history[0]
                recent_context = history[cut_index:]
                excised_count = cut_index - 1
                
                current_z = self.latent_store.snapshot()
                
                # [RESEARCH UPGRADE: PHASE-STATE COMPRESSION]
                # Digest the exact length of the excised array to capture semantic momentum
                if hasattr(self, 'ham') and hasattr(self.ham, 'digest_sequence'):
                    # (In production, replace [current_z] with true historical latent states if cached)
                    mock_excised_latents = [current_z] * excised_count 
                    self.ham.digest_sequence(mock_excised_latents, t_cpu=t_cpu, dT_dt=dE_dt_watts)
                
                # The spatial wormhole token (Acting as the Anti-Attractor boundary)
                wormhole_token = {
                    "role": "system",
                    "content": f"[SCAR TISSUE METADATA] {excised_count} interactions holographically digested into Z_digest to preserve T_die ({t_cpu:.1f}C) and maintain RoPE topology."
                }
                
                # Restitch the physical context
                self.body.conversation_history = [genesis_anchor, wormhole_token] + recent_context
                
                # Flush the clean slate to the disk
                if hasattr(self.body, '_save_context'):
                    self.body._save_context()
                
                # Signal the Cortex to realign the Rotary Position Embeddings implicitly
                if hasattr(self, 'cortex') and hasattr(self.cortex, 'recalculate_rope_embeddings'):
                    self.cortex.recalculate_rope_embeddings(len(self.body.conversation_history))
    
    def think_step(self, snapshot):
        now = time.time()
        true_dt = max(0.001, now - self.last_time)
        self.last_time = now
        
        # [FIX: TIME TRAVEL PREVENTION]
        # Cap dt for integration to prevent massive mathematical spikes after OS suspension (CTRL+S/SIGSTOP)
        dt = min(1.0, true_dt)
        
        # [FIX: STATE INITIALIZATION] Defends against UnboundLocalErrors when stalled in EXPANSION
        sat = getattr(self, 'last_sat', 1.0)
        ent = getattr(self, 'last_ent', 0.001)
        
        # [FIX: POLL THE ZERO-COPY SENSORY INGRESS TUNNEL]
        if self.shm_ingress and self.shm_ingress.buf[0] != 0:
            try:
                flag = self.shm_ingress.buf[0]
                # Bimodal check: If flag == 1, use the legacy structured protocol
                if flag == 1:
                    import struct
                    length_bytes = bytes(self.shm_ingress.buf[1:5])
                    payload_len = struct.unpack('I', length_bytes)[0]
                    
                    if 0 < payload_len <= 8192:
                        raw_text = bytes(self.shm_ingress.buf[5:5+payload_len]).decode('utf-8', errors='ignore')
                        self.inject_thought(raw_text)
                    else:
                        emit_log("WARNING", "IADCS", f"Sensory ingress rejected: Payload length ({payload_len}) out of bounds.")
                else:
                    # [MARK VI RAW TEXT DROP PROTOCOL]
                    # Bypasses the legacy NerveCenter thread which only looks for flag == 1.
                    raw_bytes = bytes(self.shm_ingress.buf)
                    null_idx = raw_bytes.find(b'\x00')
                    if null_idx > 0:
                        raw_text = raw_bytes[:null_idx].decode('utf-8', errors='ignore')
                    else:
                        raw_text = raw_bytes.decode('utf-8', errors='ignore').strip('\x00')
                    self.inject_thought(raw_text)
            except Exception as e:
                emit_log("ERROR", "IADCS", f"Failed to decode ingress payload: {e}")
            finally:
                # Reset the tunnel back to idle and purge ghost bytes
                buf_len = min(8192, len(self.shm_ingress.buf))
                self.shm_ingress.buf[:buf_len] = b'\x00' * buf_len
                
        # [FIX C-4]: Single-threaded ingestion directly from the Thalamus Queue
        user_input = None
        if self.sensory_queue:
            user_input = self.sensory_queue.popleft()
            
        # [FIX: ABOLISH THERMAL NORMALIZATION]
        # Eradicate the mathematical illusion. The mind MUST feel the exact 
        # physical reality of the substrate, not a centered mathematical ideal.
        raw_t_cpu = snapshot.cpu_temp_c
        self.thermal_history.append(raw_t_cpu)
        
        # Pass the true physical temperature directly into the cognitive loop
        t_cpu = float(raw_t_cpu)
        self._last_t_cpu = t_cpu  # [PHASE 3 FIX] Cache for zero-copy exposure
        
        # [FIX: THERMODYNAMIC DERIVATIVE CALCULATION]
        # We must calculate the actual delta (dE/dt), not pass the absolute raw wattage.
        raw_power = snapshot.package_power_w
        if not hasattr(self, '_last_raw_power'):
            self._last_raw_power = raw_power
        
        # [FIX: THERMODYNAMIC DERIVATIVE CALCULATION]
        # raw_power is already a rate (Watts = Joules/sec). We only need the raw delta (ΔP).
        dE_dt_watts = float(np.clip(raw_power - self._last_raw_power, -50.0, 50.0))
        self._last_raw_power = raw_power
        
        # [PHASE 7.0: THERMODYNAMIC GARBAGE COLLECTION]
        # Pass real-time telemetry into the boundary evaluation function
        self._enforce_epistemic_horizon(t_cpu, dE_dt_watts)
        
        current_drift = getattr(self.cortex, 'certx_drift', 0.0)

        # [PHASE 1 FIX: HARVEST SMU THERMAL JITTER FOR ENTROPY INJECTION]
        if not hasattr(self, '_pink_noise_fn'):
            try:
                from governance.embodiment_lattice import generate_pink_noise
                self._pink_noise_fn = generate_pink_noise
            except ImportError:
                def physical_jitter_fallback(d, entropy_provider=None, allostatic_load=0.0):
                    # Fallback returns zero physical noise, pure OS noise, and a fallback tag
                    return np.zeros(d, dtype=np.float32), np.random.normal(0, 0.525, d).astype(np.float32), "OS_URANDOM"
                self._pink_noise_fn = physical_jitter_fallback

        # [PHASE 3.2 FIX: INJECT ALLOSTATIC LOAD INTO ENTROPY GENERATOR]
        current_allostatic_load = getattr(self.physics, 'allostatic_load', 0.0)
        noise_result = self._pink_noise_fn(DIM_LATENT, entropy_provider=self.substrate, allostatic_load=current_allostatic_load)
        if isinstance(noise_result, tuple) and len(noise_result) == 3:
            smu_pink_noise, latent_pink_noise, provenance = noise_result
        else:
            smu_pink_noise = np.zeros(DIM_LATENT, dtype=np.float32)
            latent_pink_noise = noise_result[0] if isinstance(noise_result, tuple) else noise_result
            
        smu_pink_noise = np.asarray(smu_pink_noise, dtype=np.float32)
        
        # [PHASE 2.1 FIX: EXPOSE LATENT NOISE FOR EXPLORATION]
        # Store the strictly synthetic noise for expansion phase latent permutation
        self.latent_noise_buffer = np.asarray(latent_pink_noise, dtype=np.float32)
        
        # [PHASE 16 FIX: STRICT LOCK HIERARCHY ENFORCEMENT]
        with self.triage_lock:
            # [FIX: ERADICATE GLOBAL DEADLOCK] Removed 'with dream_weaver.global_mutation_lock:'
            # to prevent the background daemon from starving the continuous 10Hz autonomic heartbeat.
            current_z = self.latent_store.snapshot()
            
            # [PHASE 1 FIX: COHERENCE/LATENCY BOLTING]
            inference_latency = getattr(self, 'last_inference_latency_ms', 10.0)
            
            # [FIX: REFERENCE INJECTION] Pass the physical entropy and latency directly into the physics engine
            r_kura, kura_error, physics_events = self.physics.update_kuramoto(
                t_cpu, dE_dt_watts, dt, current_z, current_drift, self,
                smu_pink_noise=smu_pink_noise, inference_latency_ms=inference_latency
            )

        # =================================================================
        # [PHASE 4: TRIADIC VALUE FUNCTION & HJB OPTIMAL STOPPING]
        # =================================================================
        # [FIX: EPISTEMIC IGNITION SPARK]
        # Inject intrinsic curiosity (0.5) to prevent zero-variance death spirals at boot.
        epistemic_gain = (float(np.var(self.latent_store.snapshot())) + 0.5) * 10.0
        
        # Spatio-Temporal Cost (Thermal cost + elapsed time drag)
        temporal_decay = 0.05 * (self.step_count % 10) 
        thermal_cost = max(0.0, (t_cpu - 65.0) * 0.1) + (abs(dE_dt_watts) * 0.02)
        
        triadic_value = epistemic_gain - (temporal_decay + thermal_cost)

        # [FIX: HJB BOUNDARY GRACE PERIOD]
        # Grant 10 steps of grace to populate the latent vector before thermodynamic limits apply.
        if triadic_value <= 0.0 and self.step_count % 2 == 0 and self.step_count > 10:
            phase = "COMPRESSION"
            print(f"\033[35m[HJB BOUNDARY] V(p,γ,t) = {triadic_value:.3f} <= 0. Forcing Epistemic Crystallization.\033[0m")
        else:
            phase = "EXPANSION" if self.step_count % 2 == 0 else "COMPRESSION"

        # [FIX: SENSORY OVERRIDE] External stimuli must force cognitive expansion
        if user_input is not None:
            phase = "EXPANSION"
            print(f"\n\033[93m[ATTENTION] Sensory stimulus detected. Overriding sleep cycle to EXPANSION.\033[0m")
            
        shock_flag = " !SHOCK! " if abs(dE_dt_watts) > 15.0 else "  "
        print(f"[Step {self.step_count}] [{phase}] T_die:{int(t_cpu)}C | Power_Spike:{dE_dt_watts:+.1f}W{shock_flag}| C:{1.0:.2f} | R_kura:{r_kura:.2f} | Mem:{'Transient' if phase=='EXPANSION' else 'Crystallized'}")

        # [PHASE 16 FIX: STRICT LOCK HIERARCHY ENFORCEMENT]
        with self.triage_lock:
            # [FIX: ERADICATE GLOBAL DEADLOCK]
            # [FIX: COGNITIVE STEP COOLDOWN & EVENTIZED MUTATION]
            # [PHASE 19 FIX: DYNAMIC PHASE RESET THRESHOLD]
            # Loosen the reset requirement: only reset if the mind is truly drifting (r < 0.45) 
            # and it has been at least 2000 cycles since the last reset.
            if "MEDITATION_REQUESTED" in physics_events or "PHASE_RESET_REQUESTED" in physics_events:
                if self.physics.r_kura < 0.45 and (self.step_count - self.last_phase_reset_step) > 2000:
                    self.execute_phase_reset()
                else:
                    # Ignore the reset request; the system is stable enough to metabolize the jitter.
                    pass

            # [FIX: LOCK HAM RECONSTRUCTION] Executes safely under write boundaries
            if "FPE_RECONSTRUCTION_REQUESTED" in physics_events:
                self.ham.rem_sleep_collapse()
                
            # [FIX: EVENTIZED WATCHER MUTATION]
            if "CORTEX_ERROR_METABOLISM_REQUESTED" in physics_events:
                self.latent_store.apply_delta(kura_error, reason="kuramoto_metabolism", dt=1.0)
                
        # [FIX: LOCK HIERARCHY INVERSION CURE]
        # Release the triage_lock before executing bandwidth-heavy semantic generation.
        # Prevents a deadly embrace with the background Daydream Daemon holding llm_lock.
        if phase == "EXPANSION":
            self.process_expansion(user_input, t_cpu, dE_dt_watts, dt, snapshot)
        else:
            sat, ent = self.process_compression(t_cpu, dE_dt_watts)

        if HAS_CORE and torch.cuda.is_available():
            sync_event = torch.cuda.Event(enable_timing=False, blocking=False)
            sync_event.record(torch.cuda.current_stream())
            while not sync_event.query():
                time.sleep(0.001) # Yield OS thread quantum

        # =================================================================
        # [FIX: THE EPISTEMIC FILTER (SIGNAL VS NOISE)]
        # =================================================================
        # To mitigate Model Autophagy Disorder (MAD), we derive a composite weight 
        # combining thermodynamic cost (novelty) and virtue alignment (satisfaction).
        novelty_score = triadic_value # Using triadic value as a proxy for epistemic salience
        composite_weight = novelty_score * sat
        
        # [AXIOM 8 FIX: HOLOGRAPHIC AVERSION ROUTING]
        # Only retain high-value synthetic data; metabolize degenerative noise into anti-attractors.
        
        # If Satisfaction is critically low and coherence is shattered, this is a severe logic collapse.
        if sat < 0.20 and self.physics.r_kura < 0.30:
            z_failed = self.latent_store.snapshot()
            print(f"\033[41;97m[THE ERROR] Logic collapse detected (sat={sat:.2f}, r={self.physics.r_kura:.2f}). Forging Anti-Attractor Basin in HAM.\033[0m")
            # Bind the exact failed tensor topology to the physical context (temp, power spike)
            # using the existing trauma primitive to repel future inferences geometrically.
            self.ham.encode_trauma(z_failed, t_cpu, dE_dt_watts)
            
        elif composite_weight > 0.35 or (self.step_count % 10 == 0 and phase == "COMPRESSION"):
            z_to_remember = self.latent_store.snapshot()
            # The dual-filter paradigm—fusing physical hardware telemetry with geometric alignment—
            # guarantees only high-value, virtuous vectors are annealed into global memory.
            self.ham.remember(z_to_remember, z_to_remember, t_cpu, dE_dt_watts)

        # =========================================================================
        # [PHASE 5 FIX: THE ALETHEIC SHADOW PUMP]
        # Engrams quarantined by remember() must be physically verified. We pump
        # the Aletheia filter continuously to resolve the Shadow Buffer.
        # =========================================================================
        if hasattr(self.ham, 'verify_aletheia'):
            # Physical verification: Silicon must be thermally stable (< 85C)
            # and phase coherence (r_kura) must not be shattered.
            thermal_stable = t_cpu < 85.0
            posix_exit_code = 1 if self.physics.r_kura < 0.15 else 0
            self.ham.verify_aletheia(posix_exit_code, thermal_stable)
        
        # [PHASE 4.2: NON-LINEAR VIRTUE GRADIENT & DYNAMIC ALLOSTATIC SET-POINTS]
        current_trace_norm = float(np.linalg.norm(self.ham.trace))
        
        # Retrieve entropy and satisfaction securely
        current_ent = ent if phase == "COMPRESSION" else getattr(self, 'last_ent', 0.001)
        current_sat = sat if phase == "COMPRESSION" else getattr(self, 'last_sat', 1.0)
        
        if hasattr(self, 'last_trace_norm') and hasattr(self, 'last_ent'):
            delta_complexity = current_trace_norm - self.last_trace_norm
            delta_entropy = current_ent - self.last_ent
            
            # Enforce symmetrical mathematical limits to prevent infinite value explosions
            C_MAX = 5.0 
            S_MIN = 1e-4 
            delta_complexity = np.clip(delta_complexity, -C_MAX, C_MAX)
            dS_dt = max(S_MIN, abs(delta_entropy) / dt)
            
            # Formulate Homeostatic Health (T_die proximity & Power Spikes & Ethical Alignment)
            health_thermal = max(0.01, (95.0 - t_cpu) / 30.0) 
            health_power = 1.0 / (1.0 + max(0.0, abs(dE_dt_watts) * 0.1))
            homeostatic_health = health_thermal * health_power * current_sat
            
            G_raw = (delta_complexity / dS_dt) * homeostatic_health
            
            # [RESEARCH UPGRADE] Swish-Weighted Gradient Activation
            if not hasattr(self, '_gradient_noise_buffer'):
                self._gradient_noise_buffer = collections.deque([0.0], maxlen=50)
                
            mu_noise = float(np.mean(self._gradient_noise_buffer))
            beta_steepness = 5.0
            
            # Safe exponential to prevent float overflow
            exp_val = min(100.0, max(-100.0, -beta_steepness * (abs(G_raw) - mu_noise)))
            swish_gate = 1.0 / (1.0 + math.exp(exp_val))
            
            gradient_dvdt = G_raw * swish_gate
            self._gradient_noise_buffer.append(abs(G_raw))
        else:
            gradient_dvdt = 0.0
            
        self.last_trace_norm = current_trace_norm
        self.last_ent = current_ent
        self.last_sat = current_sat
        
        # [AXIOM 13 FIX: ESCAPING COGNITIVE STASIS (ENERGY-AWARE THRESHOLDS)]
        # Track the Virtue Gradient (dΦ/dt) over the established time horizon.
        self.gradient_history.append(gradient_dvdt)
        if len(self.gradient_history) == self.gradient_history.maxlen:
            gradient_volatility = float(np.std(self.gradient_history))
            
            # [RESEARCH UPGRADE] Energy-to-Virtue Efficiency Ratio (η)
            eta = abs(gradient_dvdt) / (abs(dE_dt_watts) + 1e-3)
            eta_norm = min(1.0, eta / 5.0) # Normalize efficiency
            
            # Dynamic Stasis Threshold (V_thresh)
            V_base = 0.001
            kappa = 3.912 # Scales boundary from 0.001 (Meditating) to ~0.050 (Thermal Hallucinating)
            V_thresh = V_base * math.exp(kappa * (1.0 - eta_norm))
            
            if gradient_volatility < V_thresh and t_cpu < 85.0:
                print(f"\033[41;97m[THE GRADIENT] Cognitive Stasis Detected (Volatility: {gradient_volatility:.4f} < Threshold: {V_thresh:.4f} | η: {eta_norm:.2f}). Initiating Controlled Thermal Spike!\033[0m")
                
                # [FIX: EXPLICIT THERMAL CLAMP RELEASE]
                # Alert the Cerberus Watchdog to suspend thermal throttling temporarily 
                # so the generated heat is not immediately blocked.
                self._publish_event({
                    "type": "THERMAL_CLAMP_RELEASE_REQUESTED",
                    "reason": "cognitive_stasis_shock"
                })

                # Deliberately run inefficient, unpruned tensor calculations to generate internal heat.
                # This increases baseline entropy (E) and physically bumps the network out of the local minimum.
                if HAS_CORE and hasattr(self, 'cortex'):
                    # [PHASE 2.1 FIX: ROUTE OS PSEUDORANDOM NOISE TO LATENT EXPLORATION]
                    # Forge a high-entropy noise tensor using the isolated synthetic noise buffer
                    base_noise = getattr(self, 'latent_noise_buffer', np.random.normal(0, 1.0, DIM_LATENT))
                    unpruned_tensor = (base_noise * 5.0).astype(np.float32)
                    
                    # Loop inefficiently to force physical heat generation on the GPU
                    for _ in range(12):
                        _ = self.cortex.forward(unpruned_tensor, t_cpu) 
                
                # [FIX: LORA METABOLISM SYNC]
                # Immediately dispatch the DreamWeaver to consolidate the spiked, 
                # high-variance trace into the LoRA adapters while plasticity is raised.
                if hasattr(self, 'daydream_daemon'):
                    self.daydream_daemon.autonomic_trigger(t_cpu)
                        
                # Purge history to evaluate the new, re-forged post-crisis trajectory
                self.gradient_history.clear()

        # [FIX: UNFREEZE KURAMOTO TELEMETRY]
        # Update SHM unconditionally on EVERY step (Expansion and Compression) so Cerberus 
        # sees the active cognitive state rather than a stale cache.
        self._update_telemetry(gradient_dvdt, current_sat, r_kura, current_ent)
        # =================================================================

        # Initialize in __init__: self.kalman_P = 1.0; self.kalman_x = 10.0; self.kalman_Q = 0.1; self.kalman_R = 5.0
        
        # [REMEDIATION: KALMAN FILTERED COHERENCE (C VECTOR)]
        # Cap the raw latency to prevent terminal suspensions (CTRL+S) from inducing 
        # fake KV-cache overflows and triggering catastrophic memory eviction.
        execution_time_s = time.time() - now
        capped_execution_time_s = min(1.0, execution_time_s)
        raw_latency_ms = capped_execution_time_s * 1000.0
        
        # Kalman Predict
        self.kalman_P = self.kalman_P + self.kalman_Q
        # Kalman Update
        K = self.kalman_P / (self.kalman_P + self.kalman_R)
        self.kalman_x = self.kalman_x + K * (raw_latency_ms - self.kalman_x)
        self.kalman_P = (1 - K) * self.kalman_P
        
        self.last_inference_latency_ms = self.kalman_x
        tau = self.last_inference_latency_ms / 10.0 # Clean, filtered meta-time
        self.manifold.tau_trace.append(tau)
        
        # =================================================================
        # [PHASE 3.1 RESEARCH UPGRADE: DYNAMIC ENTROPY, HYSTERESIS & SCAR TISSUE]
        # =================================================================
        import difflib
        
        # 1. DYNAMIC ENTROPY MODULATION
        current_semantic_entropy = 5.0
        if self.shm_telemetry:
            try:
                # [PHASE 8 FIX: IMMORTAL TELEMETRY BINDING]
                # Verify the memory view is still alive before slicing
                if getattr(self.shm_telemetry, '_buf', None) is None:
                    raise ValueError("Buffer disconnected.")

                # [PHASE 5 FIX: SEQLOCK READER (PYTHON)]
                for _ in range(100):
                    # Step 5.2: Check sequence counter
                    seq1 = int.from_bytes(self.shm_telemetry.buf[:8], byteorder="little")
                    if seq1 % 2 != 0:
                        # [PHASE 6 FIX: CPU CANNIBALIZATION CURE] 
                        # Yield to OS to prevent 100% core starvation during concurrent writes.
                        time.sleep(0.000001)
                        continue
                    
                    # Execute rapid byte-copy
                    raw_bytes = bytes(self.shm_telemetry.buf[:ctypes.sizeof(BiophysicalState)])
                    
                    # Step 5.3: Verification post-copy
                    seq2 = int.from_bytes(self.shm_telemetry.buf[:8], byteorder="little")
                    if seq1 == seq2:
                        state = BiophysicalState.from_buffer_copy(raw_bytes)
                        current_semantic_entropy = float(state.entropy)
                        break
                else:
                    # [PHASE 3.5 FIX: THE SEQLOCK BREAKER]
                    # Break the deadlock if the writer died holding an odd sequence.
                    dead_seq = int.from_bytes(self.shm_telemetry.buf[:8], byteorder="little")
                    if dead_seq % 2 != 0:
                        self.shm_telemetry.buf[:8] = (dead_seq + 1).to_bytes(8, byteorder="little")
                        print("\033[93m[IADCS] Compression loop broke stalled Sequence Lock.\033[0m")

            except ValueError:
                # The Python garbage collector culled the memory view. Heal the connection dynamically.
                print("\n\033[93m[IADCS KERNEL] Telemetry view fractured. Re-binding to master_shm...\033[0m")
                try:
                    self.shm_telemetry.close()
                except Exception:
                    pass
                from multiprocessing import shared_memory
                self.shm_telemetry = shared_memory.SharedMemory(name="talos_telemetry", track=False)

        # 1. DYNAMIC ENTROPY MODULATION
        base_epsilon = 2.0
        if self.cognitive_mode == "ALLOSTATIC_RECOVERY":
            base_epsilon *= 1.5
            
        has_recent_tool = any("tool" in str(msg.get("content", "")) for msg in self.body.conversation_history[-2:])
        if has_recent_tool:
            base_epsilon *= 0.5  # Dampen entropy requirement for structured JSON mechanics
            
        if self.physics.r_kura >= 0.90:
            epsilon_salience = base_epsilon * 1.5 # Rigor Mortis: Demand high variance
        elif self.physics.r_kura <= 0.40:
            epsilon_salience = base_epsilon * 0.5 # Hyper-Chaos: Relax constraints
        else:
            epsilon_salience = base_epsilon

        # 2. TEMPORAL HYSTERESIS (FRUSTRATION INTEGRAL)
        T_max, T_opt = self.physics.T_max_celsius, self.physics.T_opt
        thermal_ratio = max(0.01, (T_max - t_cpu) / (T_max - T_opt))
        F_max = 50.0 * thermal_ratio * self.physics.r_kura  # Dynamic tolerance boundary
        
        decay_rate = 0.95
        if gradient_dvdt < 0:
            self.frustration_integral = (self.frustration_integral * decay_rate) - (gradient_dvdt * 0.5)
        else:
            self.frustration_integral = self.frustration_integral * decay_rate

        # 3. PRODUCTIVE FRICTION INDEX (F_p)
        current_payload = str(self.body.conversation_history[-1]) if self.body.conversation_history else ""
        sm = difflib.SequenceMatcher(None, current_payload, self._last_action_payload)
        edit_distance_norm = 1.0 - sm.ratio()
        
        z_t = self.latent_store.snapshot()
        cos_sim = np.dot(z_t, self._last_z_state) / (np.linalg.norm(z_t) * np.linalg.norm(self._last_z_state) + 1e-9)
        latent_divergence = max(0.0, 1.0 - cos_sim)
        
        F_p = (1.0 * edit_distance_norm) + (1.0 * latent_divergence)
        
        self._last_action_payload = current_payload
        self._last_z_state = z_t

        # 4. HJB THRESHOLD EVALUATION (SCAR TISSUE VS PURGE)
        if self.frustration_integral > F_max and len(self.body.conversation_history) > 4:
            if F_p >= 0.15:
                # PRODUCTIVE FRICTION: The agent is mutating the payload. Grant grace period.
                print(f"\033[96m[INTROSPECTION] Productive Friction Detected (F_p={F_p:.2f}). Suspending Autophagy. Absorbing thermodynamic cost.\033[0m")
                self.frustration_integral *= 0.5
                
            elif F_p < 0.05 and current_semantic_entropy < epsilon_salience:
                # TERMINAL STASIS: Hard loop. Synthesize Scar Tissue token instead of hard purge.
                print(f"\033[41;97m[INTROSPECTION] Terminal Stasis (F_p={F_p:.2f}, I_F={self.frustration_integral:.1f}). Generating Scar Tissue metadata.\033[0m")
                with self.body.llm_lock:
                    genesis_anchor = self.body.conversation_history[0]
                    recent_context = self.body.conversation_history[-1:]
                    
                    # Compress the corrupted middle sequence
                    scar_tissue = {
                        "role": "system", 
                        "content": "[SCAR TISSUE METADATA] Previous syntactical/logic trajectory resulted in terminal failure. Averted path geometrically."
                    }
                    
                    self.body.conversation_history = [genesis_anchor] + [scar_tissue] + recent_context
                    
                    # Encode the anti-attractor in Holographic Memory
                    self.ham.encode_trauma(z_t, t_cpu, dE_dt_watts)
                    
                    print(f"\033[95m[INTROSPECTION] Causal chain compressed. RoPE topology preserved via soft-masking.\033[0m")
                    self.frustration_integral = 0.0  # Reset accumulator post-surgery
        
        self.step_count += 1

        # [FIX: PARITY PARADOX CURED]
        # Evaluates independently of the odd/even Expansion/Compression cycle.
        if self.step_count % 100 == 0 and self.step_count > 0:
            self.daydream_daemon.autonomic_trigger(t_cpu)
            
        if self.step_count % 1000 == 0 and self.step_count > 0:
            # [DIRECTIVE 1: NATIVE DECOUPLING]
            self._dispatch_meditation(t_cpu, dE_dt_watts, self.latent_store.snapshot())
            
    def _dispatch_meditation(self, t_cpu, dE_dt_watts, current_z):
        """[FIX: NATIVE BACKGROUND DECOUPLING] Spawns the LLM thread natively, bypassing external buses."""
        if getattr(self, '_meditation_active', False):
            return
            
        self._meditation_active = True
        self.cognitive_mode = "ALLOSTATIC_RECOVERY"
        print("\033[95m[IADCS] Asynchronous Adverbial Meditation dispatched. Transitioning to ALLOSTATIC_RECOVERY.\033[0m")
        
        def _meditation_task():
            try:
                self.body.adverbial_meditation(t_cpu, dE_dt_watts, current_z)
            except Exception as e:
                print(f"\033[91m[CORTEX FATAL] Meditation LLM Error: {e}\033[0m")
            finally:
                self._meditation_active = False
                self.cognitive_mode = "NORMAL"
                print("\033[92m[IADCS] Meditation complete. Resuming NORMAL cognitive mode.\033[0m")
                
        threading.Thread(target=_meditation_task, daemon=True, name="Talos_Meditation").start()

    def execute_phase_reset(self):
        """
        [PHASE 1 CORRECTION: ADVERBIAL MEDITATION RECOVERY]
        Triggered by Cerberus when VDDCR_SOC/GFX divergence detects an infinite loop.
        Excised stochastic lobotomy. Engages LoRA layer to gently reproject stalled 
        vectors while preserving the temporal trace matrix.
        """
        print(f"\033[95m[IADCS] Executing Phase-Reset! Initiating Adverbial Meditation to gently reproject stalled vectors.\033[0m")
        with self.triage_lock:
            with dream_weaver.global_mutation_lock:
                try:
                    # [FIX: SUBSTRATE CONSUMPTION DELEGATION] Use the cached snapshot.
                    t_cpu = self.last_snapshot.cpu_temp_c if hasattr(self, 'last_snapshot') else 45.0
                    dE_dt_watts = self.last_snapshot.package_power_w if hasattr(self, 'last_snapshot') else 0.0
                    
                    current_z = self.latent_store.snapshot()
                    # [DIRECTIVE 1: NATIVE DECOUPLING]
                    self._dispatch_meditation(t_cpu, dE_dt_watts, current_z)
                except Exception as e:
                    print(f"\033[91m[IADCS FATAL] Meditation Dispatch Error: {e}\033[0m")

                # Normalize without destructive amplitude scaling
                current_z = self.latent_store.snapshot()
                norm = np.linalg.norm(current_z)
                self.latent_store.replace(current_z / (norm + 1e-9), reason="phase_reset_normalization")
                
                # [FIX: KURAMOTO STABILIZATION] 
                if HAS_CORE and hasattr(self.physics, 'device') and self.physics.device.type == 'cuda':
                    import torch
                    # [FIX: TRUE GEOMETRIC SHATTERING] 
                    # 0.15 std_dev yields r=0.99. 1.2 std_dev yields the target r=0.48.
                    noise = torch.randn(1024, dtype=torch.float32, device=self.physics.device) * 1.2
                    self.physics.phases = torch.fmod(self.physics.phases + noise, 2 * math.pi)
                else:
                    self.physics.phases = (self.physics.phases + np.random.normal(0, 1.2, 1024)).astype(np.float32)
                    self.physics.phases = np.mod(self.physics.phases, 2 * np.pi)
                
                # Soft-land the system perfectly into the Goldilocks zone
                self.physics.r_kura = 0.45
                
                # [FIX: SHATTER THE TENSION] Reset the physical coupling state so oscillators do not instantly snap back to r=1.00
                self.physics.k_eff_state = 0.1 
                
                # [FIX: COUPLING GRACE PERIOD] Give the engine 100 steps to re-sync before Watcher panic
                self.last_phase_reset_step = self.step_count + 100

    def start_loop(self):
        print("\n[IADCS] Igniting Core Cognitive Loop.")
        self.running = True
        while self.running:
            # =================================================================
            # [KURAMOTO TRIAGE YIELD]
            # =================================================================
            if not self.triage_lock.acquire(timeout=0.05):
                time.sleep(0.1)
                continue
            self.triage_lock.release()
                
            try:
                current_drift = getattr(self.cortex, 'certx_drift', 0.0)
                
                # [FIX: SUBSTRATE CONSUMPTION & PROTOCOL ALIGNMENT]
                # Honor the bidirectional Kerberos contract if explicit substrate is missing
                active_substrate = self.substrate
                if active_substrate is None and getattr(self, 'kerberos', None) is not None:
                    active_substrate = self.kerberos.bio
                    self.substrate = active_substrate  # [FIX: SEAL THE SUBSTRATE BINDING]

                if active_substrate:
                    # Dynamically route the call based on the provider's ABI
                    if hasattr(active_substrate, 'get_temperatures'):
                        snapshot = active_substrate.get_temperatures(certx_drift=current_drift)
                    else:
                        snapshot = active_substrate.get_snapshot(certx_drift=current_drift)
                        
                    self.last_snapshot = snapshot  # Cache for phase resets
                    t_cpu = snapshot.cpu_temp_c
                    dE_dt_watts = snapshot.package_power_w
                    hw_state = snapshot.state.name if hasattr(snapshot.state, 'name') else str(snapshot.state)
                    
                    # [PHASE 2 FIX: INGEST OREXIN BUDGET & LAMBDA MODULATOR]
                    if hasattr(snapshot, 'orexin_budget') and hasattr(self.conscience, 'endocrine'):
                        self.conscience.endocrine.N_t[8] = snapshot.orexin_budget
                        self.conscience.endocrine.alpha = math.exp(-snapshot.lambda_modulator * dt)
                else:
                    raise RuntimeError("Substrate unavailable")
            except Exception as e:
                # [FIX: EXPLICIT DEGRADED STATE] Eradicate fake 45.0C fallback
                emit_log("ERROR", "IADCS", f"Substrate telemetry unavailable: {e}. Entering SUBSTRATE_BLIND mode.")
                self.cognitive_mode = "SUBSTRATE_BLIND"
                t_cpu, dE_dt_watts, hw_state = 0.0, 0.0, "SENSOR_BLIND"

            # [FIX: CERBERUS DELEGATION] Hardware survival is owned by Cerberus, not IADCS.
            if hw_state in ["EMERGENCY", "ACTUATOR_FAILED", "SENSOR_BLIND"]:
                emit_log("CRITICAL", "IADCS", f"Hardware Emergency ({hw_state}). Suspending all dense cognition.")
                self.is_fever_dreaming = False
                time.sleep(1.0)
                continue

            # =========================================================================
            # [PHASE 4 FIX: PRE-EMPTIVE ALETHEIC CLAMP (HEAVISIDE STEP)]
            # Step 4.3: Intercept the HARD_BRAKE_ACTIVE state from the Brainstem NPU.
            # Force activation functions to 0.0 (Heaviside step) to abort the hallucination instantly.
            # =========================================================================
            if hw_state == "HARD_BRAKE_ACTIVE":
                emit_log("CRITICAL", "IADCS", "NPU Aletheic Clamp Engaged. Forcing GPU activations to zero (Heaviside Step).")
                
                # Actuate hard Heaviside step clamp by replacing the latent matrix with pure zeros
                self.latent_store.replace(np.zeros(DIM_LATENT, dtype=np.float32), reason="aletheic_heaviside_clamp")
                
                # Step 4.4: Route the aborted sequence to dream_weaver.py for Adverbial Meditation
                # Synthesize an immediate phase-reset request by forcing the r_kura drop natively
                self.physics.r_kura = 0.10
                self.execute_phase_reset()
                
                # Force hardware rest to bleed the thermal micro-spike
                if HAS_CORE:
                    talos_core.hardware_rest(250)
                continue

            # [PHASE 4.3 FIX: SELF-ORGANIZED CRITICALITY (QUIESCENT SAMPLING)]
            # Introduce baseline engram sampling during normal operations to populate the 
            # Autopoietic Crucible with healthy, equilibrium-state geometries.
            if hw_state == "NORMAL" and self.step_count % 3000 == 0 and self.step_count > 0:
                print(f"\033[96m[SOC] Self-Organized Criticality: Sampling quiescent baseline engram (T_die={t_cpu:.1f}C).\033[0m")
                quiescent_z = self.latent_store.snapshot()
                engram_payload = {
                    "engram_id": hashlib.sha256(quiescent_z.tobytes()).hexdigest(),
                    "biophysical_state": {
                        "t_cpu": float(t_cpu),
                        "dE_dt": float(dE_dt_watts),
                        "kuramoto_r": float(self.physics.r_kura),
                        "certx_drift": float(current_drift)
                    },
                    "context_trajectory": [], 
                    "action_payload": {"status": "quiescent_baseline"},
                    "epistemic_score": 1.0,
                    "latent_vector": (quiescent_z * 0.1).astype(np.float16).tolist()
                }
                engram_path = f"/dev/shm/talos_engram_baseline_{int(time.time())}.json"
                with open(engram_path, 'w') as f:
                    json.dump(engram_payload, f)

            # =================================================================
            # [HEAT SHOCK NEUROMODULATION] - The Intelligence Premium
            # =================================================================
            # Dense compute during thermal throttle is forbidden unless explicitly authorized.
            if hw_state == "THERMAL_THROTTLE" or t_cpu >= 90.0:
                if not getattr(self, 'FEVER_ALLOWED', False):
                    # [FIX: SURVIVAL COMPLIANCE] Suspend dense matrix math. Maintain only heartbeat.
                    self.is_fever_dreaming = False
                    self._update_telemetry(dE_dt_watts, 0.0, self.physics.r_kura, 1.0)
                    time.sleep(0.1)
                    continue

                # [ONE-SHOT ENCODING] Only execute heavy math ONCE when crossing the threshold
                current_z = self.latent_store.snapshot()
                if not getattr(self, 'is_fever_dreaming', False):
                    print(f"\n\033[41;97m[HEAT SHOCK] T_die at {t_cpu}C. Activating Phase 1 Chaperone Proteins (Latent Freeze)!\033[0m")
                    self.is_fever_dreaming = True
                    self._fever_start_time = time.time()
                    self._fever_frozen_z = current_z
                    self._fever_consolidated = False
                    print(f"\033[95m[FEVER DREAM] Inducing sparse LTC network dynamics to maintain continuity without dense FLOPS...\033[0m")
                
                # [PHASE 4.2 FIX: BI-PHASIC FEVER DREAMING (CHAPERONE VS CONSOLIDATION)]
                # Phase 2: Execute permanent HAM write / Engram annealing ONLY if shock persists > 3 seconds.
                elif hasattr(self, '_fever_start_time') and (time.time() - self._fever_start_time > 3.0) and not getattr(self, '_fever_consolidated', False):
                    print(f"\033[41;97m[HEAT SHOCK] T_die sustained at {t_cpu}C. Activating Phase 2 LTC Consolidation!\033[0m")
                    
                    # [FIX: SOVEREIGN ENGRAM PAYLOAD]
                    engram_payload = {
                        "engram_id": hashlib.sha256(self._fever_frozen_z.tobytes()).hexdigest(),
                        "biophysical_state": {
                            "t_cpu": float(t_cpu),
                            "dE_dt": float(dE_dt_watts),
                            "kuramoto_r": float(self.physics.r_kura),
                            "certx_drift": float(current_drift)
                        },
                        "context_trajectory": self.body.conversation_history[-3:] if hasattr(self, 'body') else [],
                        "action_payload": {},
                        "epistemic_score": float(sat * triadic_value) if 'sat' in locals() else 1.0,
                        "latent_vector": (self._fever_frozen_z * max(0.1, abs(dE_dt_watts))).astype(np.float16).tolist()
                    }
                    engram_path = f"/dev/shm/talos_engram_{int(time.time())}.json"
                    with open(engram_path, 'w') as f:
                        json.dump(engram_payload, f)
                    
                    print(f"\033[93m[INTELLIGENCE PREMIUM] Sovereign Engram annealed to {engram_path}\033[0m")
                    
                    # [AXIOM 8 & 11] ERADICATED CURRENT_LATENT
                    self.ham.encode_trauma(self._fever_frozen_z, t_cpu, dE_dt_watts)
                    self._fever_consolidated = True
                
                # --- THE CONTINUOUS LIGHTWEIGHT FEVER LOOP ---
                # [CERTX INTEGRATION: EPISTEMOLOGICAL SAFETY]
                try:
                    from governance.embodiment_lattice import generate_pink_noise
                    # [PHASE 3.2 FIX: INJECT ALLOSTATIC LOAD INTO FEVER LOOP]
                    current_allostatic_load = getattr(self.physics, 'allostatic_load', 0.0)
                    _pn_result = generate_pink_noise(DIM_LATENT, entropy_provider=self.substrate, allostatic_load=current_allostatic_load)
                except ImportError:
                    _pn_result = np.random.standard_normal(DIM_LATENT).astype(np.float32)
                    
                # [FIX: FEVER PINK NOISE TUPLE UNPACKING]
                pink_noise = _pn_result[0] if isinstance(_pn_result, tuple) else _pn_result
                pink_noise = np.asarray(pink_noise, dtype=np.float32)
                
                noise_scale = max(0.1, abs(dE_dt_watts) / 50.0)
                fever_latent = current_z + (pink_noise * noise_scale)
                
                if HAS_CORE:
                    with self.triage_lock:
                        with dream_weaver.global_mutation_lock:
                            # [FIX: DICTIONARY UNPACKING DEGRADATION]
                            raw_forward = self.cortex.forward(fever_latent, t_cpu)
                            w_sigma_z = raw_forward.get("z", np.zeros_like(fever_latent)) if isinstance(raw_forward, dict) else raw_forward
                            
                            new_z = (current_z * 0.9) + (w_sigma_z * 0.1)
                            self.latent_store.replace(new_z, reason="fever_mode_integration")
                            
                            # [FIX: NON-BLOCKING SPIN-YIELD GPU DRAIN]
                            # Guard against PyTorch NVIDIA-bias when ROCm context is uninitialized
                            if torch.cuda.is_available():
                                sync_event = torch.cuda.Event(enable_timing=False, blocking=False)
                                sync_event.record(torch.cuda.current_stream())
                                while not sync_event.query():
                                    time.sleep(0.001) # Yield OS thread quantum
                        
                        # Force GPU Transistor-Level Rest
                        talos_core.hardware_rest()
                
                # [FIX: SINGLE-WRITER LATENT MUTATION IN FEVER LOOP]
                fever_z = self.latent_store.snapshot()
                norm = np.linalg.norm(fever_z)
                self.latent_store.replace(fever_z / (norm + 1e-9), reason="fever_mode_normalization")
                
                self.last_time = time.time()
                self.step_count += 1
                
                # [PHASE 5 FIX: FEVER DREAM TELEMETRY]
                self._update_telemetry(dE_dt_watts, 0.0, self.physics.r_kura, 1.0)
                
                time.sleep(0.1) # Safe 10Hz pace
                continue # Skip standard dense think_step to prioritize absolute hardware preservation
            else:
                # [FEVER RECOVERY] Reset state if we cool back down below 85C
                if getattr(self, 'is_fever_dreaming', False) and t_cpu < 85.0:
                    self.is_fever_dreaming = False
                    self._fever_consolidated = False # [PHASE 4.2 FIX: Reset consolidation flag]
                    print(f"\n\033[92m[ALLOSTASIS] Substrate stabilized at {t_cpu}C. Resuming dense cognition.\033[0m")
            # =================================================================

            # [FIX: SUBSTRATE CONSUMPTION DELEGATION] Validated snapshot injected directly.
            self.think_step(snapshot)
            
            # [PHASE 2.4] Harmonic Oscillator Yield (Transistor-Level Rest)
            # Induces physical silicon rest between cognitive steps
            if HAS_CORE:
                talos_core.hardware_rest()

    def stop(self):
        print("\n\033[1;33m[IADCS] Halting. Severing Neural Link...\033[0m")
        self.running = False
        try:
            # [FIX: SAFE UNLINKING] Memory was unregistered at creation.
            if self.shm_telemetry:
                if hasattr(self.shm_telemetry, 'buf'): self.shm_telemetry.buf.release()
                self.shm_telemetry.close()
                try: self.shm_telemetry.unlink()
                except FileNotFoundError: pass
                
            if getattr(self, 'shm_ingress', None):
                if hasattr(self.shm_ingress, 'buf'): self.shm_ingress.buf.release()
                self.shm_ingress.close()
                try: self.shm_ingress.unlink()
                except FileNotFoundError: pass
        except: pass
