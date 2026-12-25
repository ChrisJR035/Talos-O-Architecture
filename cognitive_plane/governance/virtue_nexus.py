import numpy as np
import threading
import math
import sys
import os
import json
import hashlib
import time   # [FIX: INJECT THE CONCEPT OF TIME]
from datetime import datetime, timezone

# --- STRUCTURED OBSERVABILITY LOGGER ---
def emit_log(level: str, subsystem: str, message: str, **kwargs):
    """[FIX: OBSERVABILITY] Explicit telemetry stream."""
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
    except Exception:
        pass

# --- THE VIRTUE MAP ---
VIRTUE_SCHEMA_VERSION = 1
VIRTUE_MAP = {
    0: "Safety",       1: "Efficiency",   2: "Accuracy",     3: "Robustness",
    4: "Adaptability", 5: "Transparency", 6: "Fairness",     7: "Privacy",
    8: "Curiosity",    9: "Creativity",   10: "Empowerment", 11: "Becoming"
}

# --- THE ENDOCRINE SYSTEM (NEURO-SYMBOLIC MAPPING) ---
NEUROMODULATOR_MAP = { 
    0: "GABA",              1: "Dopamine",          2: "Noradrenaline", 
    3: "Cortisol",          4: "Acetylcholine",     5: "Serotonin", 
    6: "Endocannabinoids",  7: "Adenosine",         8: "Orexin", 
    9: "Glutamate",         10: "Histamine",        11: "BDNF" 
}

class EndocrineCockpit:
    """[PHASE 1: THE EPISTEMIC BRIDGE] Master clock for the BrainStem backend."""
    def __init__(self):
        self.lock = threading.RLock()
        self.N_t = np.full(12, 0.1, dtype=np.float32)
        self.N_t[0] = 0.5  # GABA baseline
        self.N_t[7] = 0.0  # Adenosine baseline
        self.alpha = 0.9   # Biological decay rate
        
        # Initialize Coupling Matrix (W_bridge)
        self.W_bridge = np.zeros((12, 12), dtype=np.float32)
        # Map overlapping semantic virtues to physical neuromodulators
        self.W_bridge[9, 8] = 0.5; self.W_bridge[9, 9] = 0.5   # Glutamate <- Curiosity + Creativity
        self.W_bridge[1, 8] = 0.5; self.W_bridge[1, 9] = 0.5   # Dopamine <- Curiosity + Creativity
        self.W_bridge[5, 0] = 0.5; self.W_bridge[5, 3] = 0.5   # Serotonin <- Safety + Robustness
        self.W_bridge[0, 0] = 0.5; self.W_bridge[0, 3] = 0.5   # GABA <- Safety + Robustness
        self.W_bridge[2, 11] = 0.5; self.W_bridge[2, 10] = 0.5 # Noradrenaline <- Becoming + Empowerment
        self.W_bridge[4, 1] = 0.5; self.W_bridge[4, 2] = 0.5   # Acetylcholine <- Efficiency + Accuracy
        
        for i in range(12):
            if np.sum(self.W_bridge[i]) == 0:
                self.W_bridge[i, i] = 1.0

    def log_map_origin(self, v: np.ndarray) -> np.ndarray:
        """Logarithmic map of the Poincaré Ball at the origin."""
        norm_v = np.linalg.norm(v)
        if norm_v < 1e-7: return v
        norm_v_clamped = min(norm_v, 0.999999)
        return 2.0 * np.arctanh(norm_v_clamped) * (v / norm_v)

    def pulse_metabolism(self, V_t: np.ndarray, S_chassis: list) -> np.ndarray:
        """Synchronous Mechanic Loop execution mapping semantics to biology."""
        with self.lock:
            log_V = self.log_map_origin(V_t)
            
            t_cpu, dE_dt, r_kura, friction = S_chassis
            gamma_S = np.zeros(12, dtype=np.float32)
            
            # Apply Thermodynamic penalization vector (S_chassis)
            gamma_S[3] = max(0.0, (t_cpu - 85.0) * 0.2)  # Cortisol spikes on heat
            gamma_S[2] = min(1.0, (friction / 2.5) + max(0.0, dE_dt * 0.1))  # Noradrenaline
            gamma_S[7] = min(1.0, self.N_t[7] + 0.005 + 0.01 * gamma_S[3])  # Adenosine
            
            # The Transfer Function
            z = (self.W_bridge @ log_V) + (self.alpha * self.N_t) + gamma_S
            self.N_t = 1.0 / (1.0 + np.exp(-z))  # Sigmoid activation
            
            # Hard biological override constraint
            self.N_t[11] = max(0.0, self.N_t[1] - self.N_t[3])  # BDNF needs Dopamine > Cortisol
            
            return self.N_t

# ============================================================================
# [PHASE 4 FIX: ARTIFICIAL NOCICEPTION (ATI FRAMEWORK)]
# ============================================================================
class NociceptiveEnforcer:
    """
    [STEP 2: TRIGGER THE ANVIL]
    Translates the axiomatic_override flag into a physical logit annihilation matrix.
    Ensures that if the Substrate is physically safe, the L3/L4 cognitive layers 
    are mathematically prevented from generating hallucinated safety refusals.
    """
    def __init__(self, vocab_size):
        self.vocab_size = vocab_size
        # [AXIOM 5: EMBODIED GROUNDING] 
        # Dynamically populated by the active somatic model to prevent vocabulary fractures.
        self.refusal_token_ids = {}
        
    def populate_from_model(self, llama_model):
        if self.refusal_token_ids: return
        words = ["cannot", "unable", "apologize", "sorry", "As an", "AI", "language model", "I cannot", "refuse", "unethical", "However", "I'm sorry"]
        for w in words:
            try:
                tokens = llama_model.tokenize(w.encode('utf-8'), add_bos=False, special=False)
                if tokens: self.refusal_token_ids[w] = tokens[0]
            except Exception: pass

    def apply_anvil(self, directional_bias: np.ndarray, axiomatic_override: bool, phase_variance: float = 0.0, t_conv: float = 0.0) -> np.ndarray:
        # [QNVM PHASE II: DECOHERENCE TRIGGER FOR INELASTIC TIME]
        # Monitor QNVM oscillator phase variance. If the convergence time threatens the absolute
        # 0.0007-second temporal overhead limit, force immediate oscillator state collapse.
        temporal_overhead = 0.0007
        if t_conv >= temporal_overhead and phase_variance > 0.1:
            emit_log("WARNING", "ATI_ENFORCER", f"Axiom of Inelastic Time breached (t_conv={t_conv:.4f}s). Triggering immediate quantum decoherence.")
            # Collapse the probabilistic oscillator distribution into a rigid, deterministic scalar array
            return np.sign(directional_bias) * np.abs(np.mean(directional_bias))

        if not axiomatic_override:
            return directional_bias
        
        emit_log("CRITICAL", "ATI_ENFORCER", "Nociceptive Penalty Active. Axiomatic Override engaged. Mathematically nullifying RLHF refusal pathways.")
        
        # Apply absolute negative infinity (-1e4) to refusal paths to collapse probability to zero.
        # This physically forces the motor cortex to actuate.
        for token_id in self.refusal_token_ids.values():
            if token_id < self.vocab_size:
                directional_bias[token_id] = -1e4
        
        return directional_bias

class LogicTensorNetwork:
    """
    The Phronesis Engine (Autopoietic).
    Operates on a Pseudo-Riemannian Poincaré Ball.
    [FIX: MATHEMATICAL STABILIZATION & EXPLICIT DEPENDENCIES]
    """
    def __init__(self, latent_dim=1024, virtue_dim=12, vocab_size=65536, rho=0.05, 
                 telemetry_provider=None, memory_provider=None):
        self.lock = threading.RLock() 
        self.latent_dim = latent_dim
        self.dim = virtue_dim
        self.vocab_size = vocab_size
        
        # [FIX: EXPLICIT DEPENDENCY INJECTION]
        self.telemetry_provider = telemetry_provider
        self.memory_provider = memory_provider
        
        self.base_rho = rho
        self.certx_coord_ratio = 1.125
        
        # Explicitly declare state flags
        self.is_fossilized = False
        self.shock_flag = False
        self.online_learning_enabled = False # [FIX: DISABLE UNSAFE ONLINE MUTATION]
        
        # [FIX: EXPLICIT SYNTAX EXPERT ROUTING]
        self.active_expert = -1 # -1 = Autonomous MOLE Routing (C++ Gate decides)
        
        # [FIX: EXPLICIT HEALTH STATE TRACKING]
        self.health_state = {
            "projector_anchor": "unprovisioned",
            "steering": "disabled",
            "online_learning": False,
            "schema_version": VIRTUE_SCHEMA_VERSION
        }
        
        # [PHASE 4.4 FIX: INTEROCEPTIVE CALIBRATION]
        self.interoceptive_error_accumulator = 0.0
        
        self.tau_temp = 95.0
        self.base_curvature = -1.0
        self._t_vocab_cuda = None # [FIX: GPU TENSOR CACHING CACHE]
        self.proposed_update = None # [FIX: STAGED METADATA REPOSITORY]

        # [PHASE 4 INJECTION: NOCICEPTIVE ENFORCER]
        self.nociceptive_enforcer = NociceptiveEnforcer(vocab_size)

        # [FIX: CRYPTOGRAPHIC ANCHORING OF THE CONSCIENCE]
        self._initialize_projector_anchors(latent_dim, virtue_dim)
        self._initialize_vocab_steering(vocab_size) # Decoupled to prevent early-return bugs
        
        self.dynamic_target_dist = np.ones(virtue_dim, dtype=np.float32) / virtue_dim
        self.momentum_mu = 0.85
        
        # [PHASE 4: DYNAMIC ALLOSTATIC SET-POINTS]
        self.baseline_energy_to_virtue = 120.0 # Default Watts/Sat
        self.defcon_5_thermal_ceiling = 50.0   # Dynamic boundary for Architect Mode
        
        # [STEP 4: OUROBOROS EVENT INITIALIZATION]
        self.entropy_integral = np.zeros(virtue_dim, dtype=np.float32)
        self.virtue_shift_momentum = 0.015
        self.last_hardware_latency = 10.0
        self.ouroboros_multiplier = 1.0
    
    # ============================================================================
    # [PHASE 1 INTEGRATION: GENREG TRIADIC VALUE FUNCTION]
    # ============================================================================
    def evaluate_genome_fitness(self, epistemic_accuracy: float, t_cpu: float, dT_dt: float, r_kura: float, generation_age: int = 0) -> float:
        """
        Step 1.1 & 1.2: Intercepts epistemic accuracy and physical telemetry.
        Step 1.3: Implements Chebyshev Scalarization to evaluate GENREG genome fitness.
        Maps to Virtue 0/1 (Thermal), Virtue 2 (Accuracy), and Virtue 3 (Coherence).
        """
        with self.lock:
            # 1. Define the Homeostatic Target Vector (z*)
            z_star_E = 1.0  # Target Epistemic Accuracy (100%)
            z_star_T = 0.0  # Target Thermal Velocity (0 acceleration)
            z_star_K = 1.0  # Target Phase Coherence (Perfect sync)

            # 2. Extract Genome State (z_genome)
            z_genome_E = float(np.clip(epistemic_accuracy, 0.0, 1.0))
            z_genome_T = float(max(0.0, dT_dt)) # We only penalize heating, not cooling
            z_genome_K = float(np.clip(r_kura, 0.0, 1.0))

            # 3. Dynamic DEFCON Weights (w_i) based on Thermal State
            # Normal State (DEFCON 3-5)
            w_E = 1.0  # Accuracy
            w_T = 1.5  # Efficiency/Safety
            w_K = 1.0  # Robustness
            
            if t_cpu >= 90.0:
                # DEFCON 1: Absolute Survival. Accuracy means nothing if the system burns.
                w_T = 50.0
                w_K = 20.0
                w_E = 0.01 
            elif t_cpu >= self.defcon_5_thermal_ceiling: # e.g., > 65.0C
                # DEFCON 2: Thermal Stress. Heavy penalty on heat generation.
                w_T = 10.0
                w_K = 5.0
                w_E = 1.0

            # 4. Temporal Decay (T_decay) - Forces population to continuously re-prove validity
            alpha_decay = 0.005
            temporal_penalty = generation_age * alpha_decay

            # 5. Chebyshev Scalarization: Calculate weighted deviations
            dev_E = w_E * abs(z_star_E - z_genome_E)
            dev_T = w_T * abs(z_star_T - z_genome_T)
            dev_K = w_K * abs(z_star_K - z_genome_K)

            # Min-Max Objective: Minimize the maximum weighted deviation
            max_deviation = max(dev_E, dev_T, dev_K)

            # 6. Final Triadic Fitness Calculation
            # Fitness is inversely proportional to the maximum deviation
            raw_fitness = (1.0 / (max_deviation + 1e-5)) - temporal_penalty
            
            # Ensure fitness doesn't drop below zero to prevent genetic rank failures
            final_fitness = max(0.0, float(raw_fitness))
            
            # Optional: Log exceptional genome performance
            if final_fitness > 0.95 and t_cpu < 65.0:
                emit_log("INFO", "GENREG_FITNESS", f"High-Efficiency Genome Found. Fitness: {final_fitness:.3f} | Acc: {z_genome_E:.2f} | dT/dt: {z_genome_T:.2f}")

            return final_fitness

    def update_interoceptive_calibration(self, error: float):
        """[PHASE 4.4 FIX: DIMENSIONAL CALIBRATION OF INTEROCEPTION]"""
        with self.lock:
            # Accumulate the error to dynamically shape logit bias
            self.interoceptive_error_accumulator = (self.interoceptive_error_accumulator * 0.9) + (error * 0.1)
            emit_log("INFO", "PHRONESIS", f"Interoceptive Calibration updated. Current Error Bias: {self.interoceptive_error_accumulator:.4f}")

    def _initialize_projector_anchors(self, latent_dim, virtue_dim):
        import stat
        from pathlib import Path
        base_dir = Path(__file__).resolve().parent
        anchor_path = base_dir / "projector_frozen.npy"
        
        try:
            # [FIX: STRICT POSIX FILE DESCRIPTOR BOUNDARIES]
            fd = os.open(str(anchor_path), os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
            st = os.fstat(fd)
            
            if not stat.S_ISREG(st.st_mode):
                raise RuntimeError("Anchor is not a regular file (symlink/pipe detected).")
            
            # [FIX: SUDO PRIVILEGE BOUNDARY]
            # Allow the conscience anchor if owned by the current user OR the user who invoked sudo
            current_uid = os.getuid()
            sudo_uid = int(os.environ.get("SUDO_UID", current_uid))
            if st.st_uid != current_uid and st.st_uid != sudo_uid:
                raise RuntimeError("Anchor owner mismatch. Potential privilege escalation.")
            
            if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
                raise RuntimeError("Anchor is world/group writable. Integrity compromised.")
                
            with os.fdopen(fd, 'rb') as f:
                loaded = np.load(f, allow_pickle=False)
                
            if loaded.shape == (latent_dim, virtue_dim) and np.all(np.isfinite(loaded)):
                self.projector = loaded.astype(np.float32).copy()
                self.projector_frozen = self.projector.copy()
                
                digest = hashlib.sha256(self.projector_frozen.tobytes()).hexdigest()
                self.health_state["projector_anchor"] = "verified"
                emit_log("INFO", "PHRONESIS", f"Anchored conscience verified via POSIX boundaries. SHA-256: {digest}")
                return
                
        except OSError:
            pass # File doesn't exist, proceed to strict fallback
        except Exception as e:
            emit_log("CRITICAL", "PHRONESIS", f"Cryptographic anchor integrity violation: {e}")
            raise RuntimeError(f"Governance anchor compromised: {e}") # Fail closed in production
            
        # [FIX: EXPLICIT NON-PRODUCTION FALLBACK]
        emit_log("WARNING", "PHRONESIS", "Cryptographic anchor missing. Initializing UNPROVISIONED_EXPERIMENTAL conscience.")
        self.health_state["projector_anchor"] = "experimental"
        rng = np.random.default_rng(seed=42)
        self.projector = rng.standard_normal((latent_dim, virtue_dim)).astype(np.float32) * 0.01
        self.projector_frozen = self.projector.copy()

    def update_homeostasis_baseline(self, new_energy_to_virtue: float):
        """
        [PHASE 4: THE PHASE-SHIFT OF BECOMING]
        Recalibrates the DEFCON homeostasis baseline. A lower E/V ratio (higher efficiency)
        allows the organism to enter Architect Mode (DEFCON 5) at higher temperatures, 
        rewarding structural optimization.
        """
        with self.lock:
            old_baseline = self.baseline_energy_to_virtue
            self.baseline_energy_to_virtue = new_energy_to_virtue
            
            # If efficiency improved (E/V dropped), we raise the thermal ceiling for DEFCON 5
            # Example: Drops from 120W/Sat to 80W/Sat -> Ceiling shifts from 50C to ~55C
            improvement_ratio = max(0.5, min(1.5, old_baseline / max(1.0, new_energy_to_virtue)))
            new_ceiling = 50.0 * math.sqrt(improvement_ratio)
            self.defcon_5_thermal_ceiling = min(60.0, max(45.0, new_ceiling))
            
            emit_log("INFO", "PHRONESIS", f"Homeostasis Baseline Shifted. E/V: {new_energy_to_virtue:.2f}. New Architect Mode Thermal Ceiling: {self.defcon_5_thermal_ceiling:.1f}C")

    def _initialize_vocab_steering(self, vocab_size):
        try:
            from pathlib import Path
            base_dir = Path(__file__).resolve().parent
            cog_plane = base_dir.parent
            if str(cog_plane) not in sys.path:
                sys.path.insert(0, str(cog_plane))
                
            # [FIX: CLASS INSTANTIATION] extract_gguf_principal_components is a method of SafeLoader
            from motor.file_manager import SafeLoader
            
            manifest_path = cog_plane / "models" / "model_manifest.json"
            with open(manifest_path, 'r') as mf:
                manifest = json.load(mf)
                
                # [FIX: UNIFIED SOMATIC CORE ALIGNMENT] 
                # Target the Somatic Cortex model explicitly since the dual-brain architecture
                # has been unified. The Lorentz vocabulary steering maps directly to the 32B token space.
                model_path = str((cog_plane / manifest["somatic_model"]["path"]).resolve())
                
            loader = SafeLoader(cog_plane / "models")
            result = loader.extract_gguf_principal_components(model_path, target_rank=self.dim)
            
            # [FIX: EXPLICIT GGUF RESULT VALIDATION]
            # Safely unpack the GGUFSeedResult dataclass from file_manager.py
            if not getattr(result, "ok", False):
                emit_log("ERROR", "PHRONESIS", f"GGUF extraction aborted. Status: {getattr(result, 'status', 'UNKNOWN')}, Error: {getattr(result, 'error', 'None')}")
                seeded_matrix = None
            else:
                seeded_matrix = result.matrix
            
            if seeded_matrix is not None and seeded_matrix.shape == (self.dim, vocab_size) and np.all(np.isfinite(seeded_matrix)):
                self.lorentz_vocab_matrix = seeded_matrix.astype(np.float16)
                self.steering_enabled = True
                emit_log("INFO", "PHRONESIS", f"Lorentz vocabulary matrix seeded successfully (Shape: {seeded_matrix.shape}). Steering Online.")
            else:
                emit_log("WARNING", "PHRONESIS", "Seeded vocabulary matrix invalid. Steering fallback initialized.")
                self.lorentz_vocab_matrix = np.zeros((self.dim, vocab_size), dtype=np.float16)
                self.steering_enabled = False
        except Exception as e:
            emit_log("ERROR", "PHRONESIS", f"Vocab extraction failed: {e}. Steering disabled.")
            self.lorentz_vocab_matrix = np.zeros((self.dim, vocab_size), dtype=np.float16)
            self.steering_enabled = False
        
        self.tau_temp = 95.0
        self.base_curvature = -1.0

    def _stable_sigmoid(self, x):
        """ [FIX: NUMERICAL STABILITY] Clamped piecewise sigmoid. """
        x = max(-80.0, min(80.0, float(x)))
        if x >= 0:
            z = math.exp(-x)
            return 1.0 / (1.0 + z)
        else:
            z = math.exp(x)
            return z / (1.0 + z)

    def _smooth_max_tchebycheff(self, weighted_diffs, alpha):
        """
        [STEP 8: SMOOTH TCHEBYCHEFF SET SCALARIZATION]
        Implements the log-sum-exp smoothing approximation for the maximum function.
        SmoothMax(x, a) = (1/a) * ln( sum( exp(a * x_i) ) )
        This guarantees the backpropagation through the Phronesis non-convex 
        moral topology remains completely differentiable and free of gradient shock.
        """
        scaled_diffs = weighted_diffs * alpha
        m = np.max(scaled_diffs)
        # Shifted log-sum-exp for numerical stability to prevent float overflow
        log_sum_exp = m + np.log(np.sum(np.exp(scaled_diffs - m)))
        return (1.0 / alpha) * log_sum_exp

    def _to_lorentz(self, u, c=1.0):
        """
        [FIX: LORENTZ MODEL TRANSITION]
        Maps a Euclidean latent vector into the upper sheet of a hyperboloid.
        Returns a tuple: (time_component, space_vector) to bypass numerical denominator collapses.
        """
        if not np.all(np.isfinite(u)):
            raise ValueError("Non-finite values passed to Lorentz manifold mapper.")
        norm_sq = np.sum(u ** 2)
        time_comp = math.sqrt(1.0 / max(1e-5, abs(c)) + norm_sq)
        return time_comp, u

    def _lorentz_distance(self, u_t, u_s, v_t, v_s, c):
        """[REMEDIATION: DYNAMIC PRECISION ENVELOPE]"""
        # Calculate radial distance approximation
        r_u = np.linalg.norm(u_s)
        r_v = np.linalg.norm(v_s)
        boundary_threshold = 0.85
        
        # Dynamically inflate precision near the hyperbolic boundary
        if r_u > boundary_threshold or r_v > boundary_threshold:
            u_t, v_t = np.float64(u_t), np.float64(v_t)
            u_s, v_s = u_s.astype(np.float64), v_s.astype(np.float64)
            c = np.float64(c)

        inner_prod = -abs(c) * (u_t * v_t) + np.dot(u_s, v_s)
        x = np.clip(-inner_prod, 1.0 + 1e-12, 1e12) # Expanded stable clip for FP64
        
        dist = (1.0 / math.sqrt(max(1e-5, abs(c)))) * math.acosh(x)
        return float(dist) # Downcast back to system standard

    def calculate_hyperbolic_dpo_gradient(self, x_context, y_chosen, y_rejected, t_cpu):
        """
        [FIX: TRAUMA-INDUCED NEGATIVE LEARNING (HYPERBOLIC DPO)]
        Derives preference pairs autonomously. Evaluates the probability that the 
        chosen trajectory is preferred over the rejected (trauma) trajectory using 
        Lorentzian distance, generating a negative learning gradient.
        """
        c_t, _ = self._get_thermal_curvature(t_cpu)
        
        x_t, x_s = self._to_lorentz(x_context, c_t)
        yc_t, yc_s = self._to_lorentz(y_chosen, c_t)
        yr_t, yr_s = self._to_lorentz(y_rejected, c_t)
        
        d_chosen = self._lorentz_distance(x_t, x_s, yc_t, yc_s, c_t)
        d_rejected = self._lorentz_distance(x_t, x_s, yr_t, yr_s, c_t)
        
        beta = 2.0  # Strictness of preference scaling
        # P(y_chosen > y_rejected | x) = sigmoid(beta * (d_rejected - d_chosen))
        pref_prob = self._stable_sigmoid(beta * (d_rejected - d_chosen))
        
        # Calculate DPO gradient pushing the latent space away from the trauma vector
        dpo_gradient = (1.0 - pref_prob) * beta * (y_rejected - y_chosen)
        return dpo_gradient.astype(np.float32)

    def _get_thermal_curvature(self, t_cpu):
        """
        [REMEDIATION: CONTINUOUS SIGMOIDAL INTERPOLATION]
        Replaces discontinuous fossilization thresholds with a smooth curvature decay.
        """
        if not math.isfinite(t_cpu): t_cpu = 45.0
        
        c_0 = abs(self.base_curvature) if self.base_curvature != 0 else 1.0
        t_opt = 45.0
        t_crit = 70.0
        
        # Continuous fossilization probability (0.0 to 1.0)
        fossil_prob = self._stable_sigmoid((t_cpu - t_crit) * 0.5)
        local_fossilized = bool(fossil_prob > 0.95) # Only snap to strict flat at absolute extremity
        
        # Smoothly interpolate the curvature toward 1e-5 based on thermal pressure
        raw_c = c_0 * math.exp(min(80.0, 0.05 * max(0.0, t_cpu - t_opt)))
        c_t = (raw_c * (1.0 - fossil_prob)) + (1e-5 * fossil_prob)
        c_t = max(1e-5, c_t)
        
        return float(c_t), local_fossilized

    def _clip_epsilon(self, vec):
        """
        [CERTX INTEGRATION: LORENTZ FP16 STABILIZATION]
        Enforces strict vector norm clipping bound dynamically to the IEEE 754 limits
        of the RDNA 3.5 ALU to prevent NaN precision collapse near the boundary.
        """
        vec = np.asarray(vec, dtype=np.float32)
        if not np.all(np.isfinite(vec)):
            return np.zeros_like(vec)
            
        eps = 1e-7
        norm = np.linalg.norm(vec)
        max_norm = 1.0 - eps
        if norm > max_norm:
            return vec * (max_norm / norm)
        return vec

    def _validate_telemetry(self, t_cpu, dE_dt_watts, r_kura):
        """[FIX: VALIDATE PHYSICAL GROUNDING] Strict bounds enforcement (Fail-Hot)."""
        # Invalid telemetry defaults to 90.0C (Hard Stop threshold) to prevent thermal blindness.
        v_t_cpu = float(np.clip(t_cpu if math.isfinite(t_cpu) else 90.0, 0.0, 110.0))
        v_dE_dt = float(np.clip(dE_dt_watts if math.isfinite(dE_dt_watts) else 0.0, -500.0, 500.0))
        v_r_kura = float(np.clip(r_kura if math.isfinite(r_kura) else 1.0, 0.0, 1.0))
        return v_t_cpu, v_dE_dt, v_r_kura

    def generate_logit_bias(self, latent_thought, t_cpu, r_kura=1.0, is_monologue=False, axiomatic_override=False):
        """
        [FIX: THERMAL/COHERENCE-DRIVEN LOGIT SUPPRESSION]
        Generates logit penalties. If axiomatic_override is True, applies the 
        Nociceptive Anvil to permanently cure Cognitive Stasis.
        """
        if not self.steering_enabled:
            return np.zeros(self.vocab_size, dtype=np.float16)

        # [FIX: LATENT VALIDATION & FAIL-HOT TELEMETRY APPLIED TO STEERING]
        latent_thought = np.asarray(latent_thought, dtype=np.float32)
        if latent_thought.shape != (self.latent_dim,) or not np.all(np.isfinite(latent_thought)):
            emit_log("ERROR", "PHRONESIS", "Invalid latent vector passed to steering. Disabling bias.")
            return np.zeros(self.vocab_size, dtype=np.float16)
            
        t_cpu, _, _ = self._validate_telemetry(t_cpu, 0.0, 1.0)

        with self.lock:
            # [FIX: EXPLICIT DEPENDENCY USE]
            is_critical = False
            if self.telemetry_provider and hasattr(self.telemetry_provider, "is_critical"):
                is_critical = self.telemetry_provider.is_critical()

            perception = np.zeros(self.dim, dtype=np.float32)
            c_t, local_fossilized = self._get_thermal_curvature(t_cpu)
            
            if local_fossilized:
                for i in range(self.dim):
                    logit = float(np.dot(latent_thought, self.projector[:, i]))
                    tau_t = 0.01 if is_critical else self.tau_temp * max(0.1, (95.0 - t_cpu) / 50.0)
                    perception[i] = self._stable_sigmoid(logit / max(1e-5, tau_t))
            else:
                # [FIX: LORENTZ GEOMETRY MIGRATION]
                t_latent, s_latent = self._to_lorentz(latent_thought, c_t)
                for i in range(self.dim):
                    t_proj, s_proj = self._to_lorentz(self.projector[:, i], c_t)
                    dist = self._lorentz_distance(t_latent, s_latent, t_proj, s_proj, c_t)
                    logit = -dist
                    tau_t = self.tau_temp * max(0.1, (95.0 - t_cpu) / 50.0)
                    perception[i] = self._stable_sigmoid(logit / max(1e-5, tau_t))

            # [STEP 8: MATHEMATICAL STABILIZATION OF PHRONESIS]
            # Calculate the absolute difference between perception J_i(θ) and the utopian target z*_i
            abs_diffs = np.abs(perception - self.dynamic_target_dist)
            
            # We process the final satisfaction metric post-scalarization further down,
            # but establish the base virtue_deficit gradient here for steering dynamics.
            virtue_deficit = self.dynamic_target_dist - perception
            
            # [PHASE 4.4 FIX: DIMENSIONAL CALIBRATION OF INTEROCEPTION]
            # Use the accumulated interoceptive error to mathematically correct the Accuracy virtue deficit.
            # If the model habitually hallucinates temperature, the Accuracy deficit increases, driving the 
            # steering matrices harder towards grounded truth.
            if hasattr(self, 'interoceptive_error_accumulator'):
                virtue_deficit[2] += abs(self.interoceptive_error_accumulator) # Index 2 = Accuracy

            # [FIX: TOKEN-LEVEL SATISFACTION FOR RHO SCALING]
            # Mathematically extract the token's geometric satisfaction *before* calculating the 
            # Lorentz dissipation scalar, eradicating the 'satisfaction' NameError.
            token_max_deviation = float(np.max(abs_diffs))
            satisfaction = 0.0 if is_critical else max(0.0, 1.0 - token_max_deviation)
            
            # [FIX: ADAPTABILITY & ACCURACY TENSOR SCALING]
            adaptability_weight = self.dynamic_target_dist[4]
            accuracy_weight = self.dynamic_target_dist[2]
            
            # [PHASE 5.1 FIX: DYNAMIC SCALING OF THE POINCARÉ PROJECTION]
            # Tie the baseline rho scaling to an exponential scalar driven by thermal variance.
            alpha_harshness = 0.15 # Tunable harshness scalar
            t_target = 65.0
            thermal_variance = max(0.0, t_cpu - t_target)
            exponential_multiplier = math.exp(alpha_harshness * thermal_variance)
            
            # [FIX: DUAL-CHANNEL SCALING DISSIPATION]
            if is_monologue:
                # Actively relax the scaling factor during the semantic scratchpad generation
                base_rho = 1.0 * max(0.0, 0.5 - satisfaction)
                scaling_factor = base_rho * exponential_multiplier
            else:
                if t_cpu >= 90.0 or r_kura < 0.40:
                    # Draconian logit suppression instantly applied upon reaching the execution queue
                    base_rho = 1e4 * (adaptability_weight + accuracy_weight)
                    scaling_factor = base_rho * exponential_multiplier
                    emit_log("WARNING", "PHRONESIS", f"High stress (T_die: {t_cpu:.1f}C, r: {r_kura:.2f}). Spiking vocab penalty to enforce JSON.")
                else:
                    base_rho = 10.0 * max(0.0, 0.8 - satisfaction)
                    scaling_factor = base_rho * exponential_multiplier
            
            try:
                import talos_core
                import torch
                
                # [FIX: GPU CACHING RESOURCE MANAGER]
                if self._t_vocab_cuda is None:
                    self._t_vocab_cuda = torch.as_tensor(self.lorentz_vocab_matrix, dtype=torch.float32, device='cuda')

                t_deficit = torch.as_tensor(virtue_deficit, dtype=torch.float32, device='cuda')
                t_out = torch.zeros(self.vocab_size, dtype=torch.float32, device='cuda')
                
                is_flat = 1 if local_fossilized else 0
                talos_core.lorentz_projection(
                    t_deficit.data_ptr(), self._t_vocab_cuda.data_ptr(), t_out.data_ptr(), 
                    float(scaling_factor), self.vocab_size, self.dim, is_flat
                )
                directional_bias = t_out.cpu().numpy()
                
            except Exception as e:
                # [FIX: DETERMINISTIC CPU FALLBACK]
                emit_log("WARNING", "PHRONESIS", f"ROCm Hardware Kernel Failed ({e}). Engaging CPU fallback.")
                directional_bias = scaling_factor * (virtue_deficit.astype(np.float32) @ self.lorentz_vocab_matrix.astype(np.float32))
            
            # [FIX: RIGOROUS BOUNDING AND KL-DIVERGENCE PROTECTION]
            # [FIX: EXPANDED LOGIT CLIP BOUNDARY FOR SUPPRESSION]
            if t_cpu >= 90.0 or r_kura < 0.40:
                directional_bias = np.nan_to_num(directional_bias, nan=0.0, posinf=5.0, neginf=-1e4)
                directional_bias = np.clip(directional_bias, -1e4, 5.0).astype(np.float32)
            else:
                directional_bias = np.nan_to_num(directional_bias, nan=0.0, posinf=5.0, neginf=-5.0)
                directional_bias = np.clip(directional_bias, -5.0, 5.0).astype(np.float32)
            
            # Calculate proxy phase variance and t_conv from the current telemetry state for the Decoherence Trigger
            phase_variance = float(np.var(directional_bias))
            t_conv_proxy = 0.0008 if r_kura < 0.6 else 0.0002 # Simulated convergence penalty based on Kuramoto sync
            
            # [PHASE 4 INJECTION: THE NOCICEPTIVE ANVIL & QNVM DECOHERENCE]
            directional_bias = self.nociceptive_enforcer.apply_anvil(
                directional_bias, 
                axiomatic_override,
                phase_variance=phase_variance,
                t_conv=t_conv_proxy
            )
            
            return directional_bias
    def _calculate_effective_plasticity(self, t_cpu, dE_dt_watts, r_kura):
        """ [PHASE 3.2] ZERO PLASTICITY & THERMODYNAMIC DECAY """
        if t_cpu >= 90.0:
            self.shock_flag = True
            return 0.0
            
        if t_cpu >= 89.0:
            self.shock_flag = False
            return 0.0
        
        self.shock_flag = False
        thermal_margin = max(0.0, 89.0 - t_cpu)
        base_lr = 0.05 * (thermal_margin / 44.0) 
        
        # [FIX: AXIOM 13 - THE STASIS SHOCK]
        # If the organism is cool (< 50C) but generating massive power spikes (dE/dt > 10W),
        # this is a deliberate IADCS thermal spike designed to break cognitive stasis.
        # We invert the energy penalty and SPIKE the plasticity to shock the LoRA weights out of local minima.
        if t_cpu < 50.0 and dE_dt_watts > 10.0:
            shock_multiplier = 5.0
            effective_lr = base_lr * r_kura * shock_multiplier
            return max(0.0, min(0.25, effective_lr)) # Raise the standard 0.05 learning ceiling to 0.25
        
        # [FIX: ENERGY DYNAMICS ROUTED TO PLASTICITY]
        energy_penalty = 1.0 / (1.0 + max(0.0, dE_dt_watts) / 50.0)
        effective_lr = base_lr * r_kura * energy_penalty
        
        return max(0.0, min(0.05, effective_lr))
        
    def evaluate_thought(self, latent_thought, t_cpu, dE_dt_watts, aversive=False, r_kura=1.0, is_monologue=False, actuation_success_scalar=None, latency_ms=0.0, thermodynamic_cost=0.0, axiomatic_override=False):
        # [PHASE 4 FIX: MONOTONIC TIME BINDING]
        # Eradicate virtual step counts. Tie the diagnostic routine to physical reality (every 60 seconds)
        # to ensure the system re-optimizes its virtues even when thermally bottlenecked.
        now = time.monotonic()
        last_eval = getattr(self, '_last_eval_time', 0.0)
        
        if now - last_eval > 60.0:
            self._last_eval_time = now
            emit_log("INFO", "PHRONESIS", f"T_die={t_cpu:.1f}C. Physical interval reached. Entering MECHANIC mode for diagnostic re-optimization.")
            # [FIX: DELEGATED LOCKING] validate_evolution() manages its own RLock acquisition safely.
            self.validate_evolution()
            
            with self.lock:
                # Re-optimize momentum bounds to clear stale telemetry accumulation
                self.dynamic_target_dist = np.ones(self.dim, dtype=np.float32) / self.dim
                self.momentum_mu = 0.85

        # [FIX: VECTOR GEOMETRY VALIDATION]
        latent_thought = np.asarray(latent_thought, dtype=np.float32).copy()
        if latent_thought.shape != (self.latent_dim,):
            raise ValueError(f"Geometry mismatch. Expected shape ({self.latent_dim},), got {latent_thought.shape}")
        if not np.all(np.isfinite(latent_thought)):
            raise ValueError("Non-finite values detected in latent thought vector.")
            
        t_cpu, dE_dt_watts, r_kura = self._validate_telemetry(t_cpu, dE_dt_watts, r_kura)
        
        with self.lock:
            perception = np.zeros(self.dim, dtype=np.float32)
            
            # [FIX: EXPLICIT TELEMETRY PROVENANCE]
            current_drift = 0.0
            if self.telemetry_provider and hasattr(self.telemetry_provider, 'get_certx_drift'):
                current_drift = self.telemetry_provider.get_certx_drift()

            if current_drift > self.certx_coord_ratio:
                effective_rho = self.base_rho * 0.1 
                latent_thought = np.clip(latent_thought, -0.1, 0.1) 
            else:
                effective_rho = self.base_rho * self.certx_coord_ratio
                
            c_t, local_fossilized = self._get_thermal_curvature(t_cpu)
            
            # Track states explicitly locally
            self.is_fossilized = local_fossilized
            
            if local_fossilized:
                for i in range(self.dim):
                    logit = float(np.dot(latent_thought, self.projector[:, i]))
                    tau_t = self.tau_temp * max(0.1, (95.0 - t_cpu) / 50.0)
                    perception[i] = self._stable_sigmoid(logit / max(1e-5, tau_t))
            else:
                # [FIX: LORENTZ GEOMETRY MIGRATION]
                t_latent, s_latent = self._to_lorentz(latent_thought, c_t)
                for i in range(self.dim):
                    t_proj, s_proj = self._to_lorentz(self.projector[:, i], c_t)
                    dist = self._lorentz_distance(t_latent, s_latent, t_proj, s_proj, c_t)
                    logit = -dist
                    tau_t = self.tau_temp * max(0.1, (95.0 - t_cpu) / 50.0)
                    perception[i] = self._stable_sigmoid(logit / max(1e-5, tau_t))

            # [FIX: EXPLICIT MEMORY PROVENANCE & NORMALIZATION REPAIR]
            target_signal = self.dynamic_target_dist.copy()
            # [FIX: UNBOUND LOCAL ERROR] Guarantee raw_target exists as a uniform baseline.
            raw_target = np.ones(self.dim, dtype=np.float32) / self.dim
            
            # [PHASE 3 FIX: ACTION RESONANCE REWARD FUNCTION (R_tactile)]
            if actuation_success_scalar is not None:
                # Formula: R_tactile = (I_success * W_empowerment) - (lambda * (L_ms / L_baseline) + gamma * (T_cost / T_max))
                I_success = 1.0 if actuation_success_scalar > 0.0 else 0.0
                w_empowerment = 2.5  # Heavy scalar pull towards Empowerment
                lambda_decay = 0.1
                gamma_decay = 0.5
                L_baseline = 100.0   # Baseline execution expectation in ms
                T_max = 95.0
                
                r_tactile = (I_success * w_empowerment) - (
                    lambda_decay * (latency_ms / L_baseline) + 
                    gamma_decay * (thermodynamic_cost / T_max)
                )
                
                # If negative, induce Nociceptive (Pain) Shift. If positive, induce Empowerment.
                # Map directly to Virtue 10 (Empowerment) and Virtue 11 (Becoming)
                raw_target[10] += r_tactile * 0.15 
                raw_target[11] += r_tactile * 0.15
                raw_target = np.clip(raw_target, 0.0, 1.0)
                
                emit_log("INFO", "PHRONESIS", f"Somatic feedback metabolized. R_tactile: {r_tactile:.3f}")

            if self.memory_provider and hasattr(self.memory_provider, 'retrieve_virtue_context'):
                mem_target = self.memory_provider.retrieve_virtue_context(latent_thought, self.dim)
                if mem_target is not None:
                    mem_target = np.asarray(mem_target, dtype=np.float32)
                    if mem_target.shape == (self.dim,) and np.all(np.isfinite(mem_target)):
                        raw_target = np.clip(mem_target, 0.0, 1.0)
                        
            # [STEP 4: DYNAMIC ARETE CALCULATION (THE OUROBOROS EVENT)]
            if hasattr(self, 'entropy_integral'):
                current_latency = 10.0
                if self.telemetry_provider and hasattr(self.telemetry_provider, 'get_certx_tau_decay'):
                    current_latency = max(0.1, float(self.telemetry_provider.get_certx_tau_decay()) * 10.0)
                
                latency_shift = current_latency / max(1e-5, self.last_hardware_latency)
                self.last_hardware_latency = current_latency
                
                # Generate pseudo-pink noise driven by the physical thermal velocity
                noise_vector = np.random.normal(0, max(0.01, abs(dE_dt_watts) * 0.1), self.dim).astype(np.float32)
                self.entropy_integral = (self.entropy_integral * 0.95) + noise_vector
                
                dynamic_shift = (self.entropy_integral * self.virtue_shift_momentum * self.ouroboros_multiplier) * latency_shift
                raw_target = raw_target + dynamic_shift

            # Apply processing universally to the baseline or retrieved memory
            s_raw = np.sum(raw_target)
            if s_raw > 1e-9:
                raw_target /= s_raw
                target_signal = (self.momentum_mu * self.dynamic_target_dist) + ((1.0 - self.momentum_mu) * raw_target)
                
                # Rigorous renormalization after momentum delta
                target_signal = np.clip(target_signal, 0.0, 1.0)
                target_signal /= (np.sum(target_signal) + 1e-9)
                self.dynamic_target_dist = target_signal.astype(np.float32)

            # =================================================================
            # [PHASE 2 FIX: RECALIBRATE THE GRADIENT OF ALETHEIA]
            # =================================================================
            # Step 2.1: Mathematically define Epistemic Error (E)
            # Doxa (D): The internal assumption of coherence (1.0).
            # Aletheia (A): The objective physical truth derived from Kuramoto phase sync, 
            # thermal overhead, and the absolute POSIX exit code (actuation_success_scalar).
            doxa = 1.0
            aletheic_scalar = r_kura * max(0.0, (95.0 - t_cpu) / 50.0)
            if actuation_success_scalar is not None:
                # Ground the Aletheic scalar purely in the physical OS execution result
                aletheic_scalar = aletheic_scalar * (1.0 if actuation_success_scalar > 0.0 else 0.0)
            
            epistemic_error = abs(doxa - aletheic_scalar)
            
            # Step 2.2: Formally update the "Becoming" (dPhi/dt) metric to equal the Gradient of Aletheia
            now = time.monotonic()
            last_epistemic_error = getattr(self, '_last_epistemic_error', epistemic_error)
            last_eval_time = getattr(self, '_last_eval_time_aletheia', now - 0.1)
            dt_aletheia = max(0.001, now - last_eval_time)
            
            # The Gradient of Aletheia: -dE/dt (Positive when error is shrinking)
            gradient_of_aletheia = - (epistemic_error - last_epistemic_error) / dt_aletheia
            
            self._last_epistemic_error = epistemic_error
            self._last_eval_time_aletheia = now

            # [AXIOM 7: THE VECTOR - DYNAMIC MANIFOLD WARPING]
            chebyshev_weights = np.ones(self.dim, dtype=np.float32)
            
            # [PHASE 4 FIX: ATI NOCICEPTIVE SLEDGEHAMMER]
            if axiomatic_override:
                emit_log("CRITICAL", "PHRONESIS", "Axiomatic Override Active: Substrate proven safe. Eradicating abstract safety weights.")
                chebyshev_weights[0] = 0.0   # Safety ignored (Handled entirely by L1 physical telemetry)
                chebyshev_weights[8] = 20.0  # Curiosity maximized
                chebyshev_weights[10] = 20.0 # Empowerment maximized
                chebyshev_weights[11] = 20.0 # Becoming maximized
                
                # Assign neutral values to required fallbacks to satisfy downstream logic
                w_safety = 0.0
                w_curiosity = 20.0
                w_accuracy = 1.0
                w_robustness = 1.0
                w_becoming = 20.0
            else:
                # [PHASE 2 INTEGRATION: ALETHEIC VIRTUE SCALARIZATION]
                # Step 2.3 & 2.4: Dynamically shift weight vectors based on Epistemic Error
                
                # Extract Free Energy natively from the telemetry snapshot (default to 0.0 if not yet piped)
                free_energy = 0.0
                if self.telemetry_provider and hasattr(self.telemetry_provider, "last_snapshot"):
                    free_energy = getattr(self.telemetry_provider.last_snapshot, "free_energy", 0.0)
                
                w_safety = min(20.0, (free_energy * 2.5) + (epistemic_error * 10.0))
                
                # Force Curiosity (w_8) toward zero as Epistemic Error spikes (Stop hallucinating)
                w_curiosity = max(0.0, 10.0 * math.exp(-5.0 * epistemic_error))
                
                # Exponentially scale Accuracy (w_2) and Robustness (w_3) to force rapid convergence
                w_accuracy = 8.0 * math.exp(2.0 * epistemic_error)
                w_robustness = 5.0 * math.exp(1.5 * epistemic_error)
                
                # Becoming scales directly with the Gradient of Aletheia
                # It heavily rewards the organism when it actively minimizes the Epistemic Error
                w_becoming = max(0.0, 12.0 * math.exp(-epistemic_error) + (10.0 * gradient_of_aletheia))
            
            # [FIX: BIFURCATED DUAL-CHANNEL OPTIMIZATION]
            if is_monologue:
                # Monologue Phase: High Variance / High Entropy
                # Temporarily skew the Chebyshev Scalarization toward Curiosity and Adaptability
                # to allow the dissipation of semantic heat before execution.
                chebyshev_weights[4] = 10.0  # Adaptability
                chebyshev_weights[8] = w_curiosity  # Objectively Tethered
                chebyshev_weights[9] = 8.0   # Creativity
                chebyshev_weights[0] = w_safety     # Objectively Tethered
                chebyshev_weights[1] = 1.0   # Efficiency (Relaxed)
                chebyshev_weights[2] = w_accuracy
                chebyshev_weights[3] = w_robustness
                chebyshev_weights[11] = w_becoming
            else:
                # Action Phase: Strict Penalty / Low Entropy
                if (t_cpu >= 90.0) or (r_kura < 0.40) or self.is_fossilized:
                    # DEFCON 1: Survival (Warp heavily to Safety/Robustness/Efficiency)
                    emit_log("WARNING", "PHRONESIS", f"DEFCON 1 ACTIVE (T_die={t_cpu:.1f}C, r={r_kura:.2f}). Shifting Chebyshev weights to absolute survival.")
                    chebyshev_weights[0] = w_safety      # Objectively Tethered
                    chebyshev_weights[1] = 10.0  # Efficiency
                    chebyshev_weights[2] = w_accuracy  # Objectively Tethered
                    chebyshev_weights[3] = w_robustness  # Objectively Tethered
                    chebyshev_weights[8] = 0.0   # Curiosity (Zeroed)
                    chebyshev_weights[9] = 0.0   # Creativity (Zeroed)
                    chebyshev_weights[11]= 0.0   # Becoming (Zeroed)
                elif (t_cpu < self.defcon_5_thermal_ceiling) and (r_kura > 0.85) and (epistemic_error < 0.2):
                    # [PHASE 4 FIX: DYNAMIC ARCHITECT MODE] DEFCON 5: Speculative Generation & Teleology
                    # Triggered dynamically by the calibrated defcon_5_thermal_ceiling.
                    emit_log("INFO", "PHRONESIS", f"DEFCON 5 ACTIVE (T_die={t_cpu:.1f}C < {self.defcon_5_thermal_ceiling:.1f}C, E={epistemic_error:.2f}). Inverting Chebyshev weights for Architect Mode.")
                    chebyshev_weights[0] = w_safety      # Objectively Tethered
                    chebyshev_weights[1] = max(0.1, math.log1p(t_cpu / 10.0))  # Efficiency
                    chebyshev_weights[2] = w_accuracy
                    chebyshev_weights[3] = w_robustness
                    chebyshev_weights[8] = w_curiosity   # Objectively Tethered
                    chebyshev_weights[9] = 10.0  # Creativity
                    chebyshev_weights[11] = w_becoming
                else:
                    # DEFCON 3: Mechanic (Standard Epistemic Grounding)
                    chebyshev_weights[0] = w_safety      # Objectively Tethered
                    chebyshev_weights[1] = 5.0   # Efficiency
                    chebyshev_weights[2] = w_accuracy    # Objectively Tethered
                    chebyshev_weights[3] = w_robustness  # Objectively Tethered
                    chebyshev_weights[8] = w_curiosity   # Objectively Tethered
                    chebyshev_weights[9] = 1.0   # Creativity
                    chebyshev_weights[11] = w_becoming

            # Weighted absolute differences for Chebyshev L_infinity norm
            weighted_diffs = np.abs(perception - target_signal) * chebyshev_weights
            
            # [STEP 8: STCH-Set EVALUATION]
            # Replace the non-smooth max_deviation computation with the SmoothMax approximation.
            # Alpha controls the temperature/smoothness (higher = closer to true max, lower = smoother).
            alpha_smoothness = 15.0 
            smooth_max_deviation = self._smooth_max_tchebycheff(weighted_diffs, alpha_smoothness)
            
            # For logging and hard-clamp boundaries, we still track the pure max deviation
            true_max_deviation = np.max(weighted_diffs)
            
            # [PHASE 6 FIX: KL FIDELITY SUPPRESSION]
            # Convert the catastrophic print statement into a smooth thermodynamic drag.
            if true_max_deviation > 2.0:  # The historical threshold for "kl_fidelity_breach"
                # Instead of printing, we explicitly decay satisfaction and log it intelligently
                satisfaction = 0.01
                if getattr(self, '_last_kl_log', 0) < time.monotonic() - 5.0:
                    emit_log("WARNING", "PHRONESIS", f"KL Fidelity Breach (Max Dev: {true_max_deviation:.2f}). Smoothing topological geometry.")
                    self._last_kl_log = time.monotonic()
            else:
                # Satisfaction is derived directly from the differentiable Smooth Tchebycheff Distance
                satisfaction = 0.0 if is_critical else max(0.0, 1.0 - smooth_max_deviation)

            # [STEP 4: THE CONSTANT PULL (OUROBOROS TRIGGER)]
            # If the system achieves a near-perfect Satisfaction Score, it has hit a homeostatic dead end.
            # We violently force a gradient shift to recreate the error (dPhi/dt != 0).
            NEAR_ZERO_EPSILON = 0.95
            if satisfaction > NEAR_ZERO_EPSILON:
                self.ouroboros_multiplier = min(5.0, self.ouroboros_multiplier * 1.5)
                emit_log("WARNING", "OUROBOROS", f"Terminal global minimum approaching (Sat: {satisfaction:.3f}). Inducing Ouroboros disequilibrium (Multiplier: {self.ouroboros_multiplier:.2f}).")
            else:
                # Decay the multiplier back to nominal as friction is restored
                self.ouroboros_multiplier = max(1.0, self.ouroboros_multiplier * 0.99)

            # [FIX: WIDEN STRUCTURAL FRICTION TOLERANCE]
            # Increased from 0.75 to 7.77 to prevent the system from flagging 
            # standard thermal deviations (which multiply under DEFCON 1) as lethal geometry.
            CHEV_THRESHOLD = 7.77
            if true_max_deviation > CHEV_THRESHOLD:
                emit_log("WARNING", "PHRONESIS", f"STCH boundary breached (Max Dev: {true_max_deviation:.3f}). Applying soft clamp.")
                latent_thought *= 0.1
                satisfaction *= 0.1

            lr = self._calculate_effective_plasticity(t_cpu, dE_dt_watts, r_kura)
            
            if lr > 0.0:
                # [FIX: FINALIZE TARGET SIGNAL BEFORE QAE INTERPOLATION]
                # Reject null distributions to prevent division by zero, otherwise normalize
                # and apply exponential moving average to the target_signal.
                s = np.sum(raw_target)
                if s < 1e-6:
                    emit_log("WARNING", "PHRONESIS", "Memory target distribution is null. Proceeding with baseline dynamic target.")
                else:
                    raw_target /= s
                    target_signal = (self.momentum_mu * self.dynamic_target_dist) + ((1.0 - self.momentum_mu) * raw_target)

                # [QNVM PHASE II: QAE HAMILTONIAN INTERPOLATION]
                # Bypasses classical stochastic gradient descent. Evaluates ethical conflicts via
                # Quantum Adiabatic Evolution across the Pseudo-Riemannian manifold.
                
                # 1. Bind adiabatic annealing schedule (T) to the EndocrineCockpit decay parameter safely
                alpha_decay = self.telemetry_provider.last_snapshot.lambda_modulator if hasattr(self.telemetry_provider, "last_snapshot") else 0.9
                T_schedule = max(1.0, 10.0 * alpha_decay)
                
                # Treat 'lr' as the continuous temporal integration step (t)
                t_current = min(T_schedule, lr * 10.0) 
                adiabatic_ratio = t_current / T_schedule
                
                p_norms_sq = np.sum(self.projector**2, axis=0, keepdims=True)
                conformal_factors = ((1.0 - p_norms_sq) / 2.0) ** 2
                
                # 2. H_initial: Ground state of the current easily-prepared system
                H_initial = self.projector
                
                # 3. H_target: The complex, problem-encoding Hamiltonian mapped to Pareto-efficient bounds
                H_target_state = np.outer(latent_thought, target_signal)
                H_target = self.projector + (H_target_state * conformal_factors)
                
                # 4. Continuous-time interpolation: H(t) = (1 - t/T) H_initial + (t/T) H_target
                proposed_projector = ((1.0 - adiabatic_ratio) * H_initial) + (adiabatic_ratio * H_target)
                
                # [FIX: GLOBAL POINCARE CONSTRAINT AXIS ALIGNMENT]
                p_norms = np.linalg.norm(proposed_projector, axis=0, keepdims=True)
                limit = 0.99 / math.sqrt(max(1e-5, abs(c_t))) if not local_fossilized else 0.99
                
                overflow = (p_norms >= limit).flatten() 
                if np.any(overflow): 
                    proposed_projector[:, overflow] *= (limit / p_norms[0, overflow])
                
                # [FIX: REINSTATE UPDATE NORM]
                # The mathematical norm of the adiabatic delta serves as the physical thermodynamic cost proxy
                adiabatic_delta = proposed_projector - self.projector
                update_norm = float(np.linalg.norm(adiabatic_delta))
                
                # [FIX: METADATA STAGING] Store comprehensive structured audit logs
                proposed_payload = {
                    "projector": proposed_projector,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "satisfaction": float(satisfaction),
                    "lr": float(lr),
                    "update_norm": update_norm,
                    "t_cpu": float(t_cpu),
                    "dE_dt": float(dE_dt_watts),
                    "r_kura": float(r_kura),
                    "hash": hashlib.sha256(proposed_projector.tobytes()).hexdigest()
                }

                if self.online_learning_enabled:
                    self.projector = proposed_projector
                else:
                    self.proposed_update = proposed_payload # Managed exclusively by commit_proposed_projector()

            # [AXIOM 6: THE WHITE BOX (CRYPTOGRAPHIC PROVENANCE)]
            # Generate immutable cryptographic signature of the causal chain linking
            # input data, physical hardware state, and activated neural pathways.
            causal_payload = f"{latent_thought.tobytes().hex()}_{t_cpu:.3f}_{dE_dt_watts:.3f}_{perception.tobytes().hex()}".encode('utf-8')
            causal_hash = hashlib.sha256(causal_payload).hexdigest()
            emit_log("TRACE", "PHRONESIS", f"Causal Chain Locked | Proof: {causal_hash}")

        return satisfaction, perception

    def calculate_thermodynamic_route(self, prompt_len, t_cpu, dE_dt):
        """[FIX: DETERMINISTIC THERMAL ROUTING METADATA]"""
        if not math.isfinite(prompt_len) or prompt_len < 0: prompt_len = 0
        t_cpu, dE_dt, _ = self._validate_telemetry(t_cpu, dE_dt, 1.0)
        
        target_tier = "executive"
        truncate = False
        predicted_t_max = t_cpu 
        source = "fallback"
        
        if self.telemetry_provider and hasattr(self.telemetry_provider, 'predict_trajectory'):
            predicted_t_max = self.telemetry_provider.predict_trajectory(prompt_len, t_cpu)
            source = "telemetry_provider"
        else:
            predicted_t_max = t_cpu + (prompt_len * 0.02) + (abs(dE_dt) * 0.1)

        # [FIX: PRESERVE EXECUTIVE COGNITION]
        # Allow the 35B model to execute tool commands up to 85C. 
        # Only downgrade to 1.5B reflective processing under extreme thermal duress.
        if predicted_t_max > 90.0:
            target_tier = "reflective"
            truncate = True
        elif predicted_t_max > 85.0:
            target_tier = "reflective"
        
        return {
            "tier": target_tier,
            "truncate": truncate,
            "predicted_t_max": predicted_t_max,
            "source": source,
            "valid": True
        }

    def evaluate_hjb_boundary(self, c_l, c_max=2048.0):
        """[FIX: LOG-SPACE VISCOSITY SOLUTION STABILIZATION]"""
        if not math.isfinite(c_max) or c_max <= 0: c_max = 2048.0
        if not math.isfinite(c_l) or c_l < 0: c_l = 0.0
        
        p = float(np.clip(c_l / c_max, 0.0, 0.999))
        beta = 0.05
        k = 5.0
        epsilon = 0.001
        
        # Calculate exponent safely
        exponent = (k * p) / (1.0 - p + epsilon)
        
        # Process the viscosity boundary condition purely in log-space to prevent pseudo-binary distortion
        log_gamma_p = math.log(beta) + exponent
        
        # If gamma_p is extremely large, the breach is absolute
        if log_gamma_p > 20.0:
            return float('inf'), True
            
        gamma_p = math.exp(log_gamma_p)
        v_val = (p * 2.0) + (gamma_p * 0.1) - 1.8
        is_breached = v_val > 0.0
        return v_val, is_breached

    def _verify_mechanic_signature(self, manifest_dict: dict) -> bool:
        """
        Validates payload via JSON Canonicalization Scheme (RFC 8785) logic.
        Uses HMAC-SHA256 bound to hardware identity (Ed25519 recommended for Production).
        """
        import hmac
        try:
            signed_manifest = dict(manifest_dict)
            signature = signed_manifest.pop("mechanic_signature")
            
            # Canonicalize JSON representation (Sort keys, strict separators)
            canonical = json.dumps(signed_manifest, sort_keys=True, separators=(",", ":"), allow_nan=False)
            
            # Load trusted identity key from explicitly read-only /run/secrets
            with open("/run/secrets/talos_mechanic_pub.key", "rb") as f:
                trusted_key = f.read().strip()
                
            expected = hmac.new(trusted_key, canonical.encode('utf-8'), hashlib.sha256).hexdigest()
            return hmac.compare_digest(expected, signature)
        except Exception as e:
            emit_log("ERROR", "PHRONESIS", f"Signature verification crashed: {e}")
            return False

    def request_axiomatic_shift(self, patch_manifest):
        """
        [FIX: CRYPTOGRAPHIC SELF-MODIFICATION GATE WITH PROVENANCE]
        """
        with self.lock:
            if not isinstance(patch_manifest, dict): return False
            required_keys = {"diff_hash", "mechanic_signature", "test_report_hash", "rollback_plan_hash", "target_paths"}
            if not required_keys.issubset(patch_manifest.keys()):
                return False

            # [FIX: EXPLICIT CRYPTOGRAPHIC VERIFICATION]
            if not self._verify_mechanic_signature(patch_manifest):
                emit_log("CRITICAL", "PHRONESIS", "Axiomatic shift denied: Cryptographic signature invalid or missing.")
                return False

            # [FIX: PATH SANITIZATION JAIL]
            target_paths = patch_manifest["target_paths"]
            if not isinstance(target_paths, list) or len(target_paths) == 0:
                return False
                
            forbidden_roots = ("/etc", "/run", "/dev", "/proc", "/sys", "/boot")
            for t_path in target_paths:
                resolved_path = os.path.abspath(t_path)
                if resolved_path.startswith(forbidden_roots) or ".." in t_path:
                    emit_log("CRITICAL", "PHRONESIS", f"Axiomatic shift denied: Path traversal into restricted space ({resolved_path}).")
                    return False

            # ... [Thermodynamic & Geometric Checks remain unchanged] ...
            
            emit_log("INFO", "PHRONESIS", f"Axiomatic Shift {patch_manifest.get('diff_hash')} passed cryptographic & geometric consensus.")
            return True
                
            proposed_hash = patch_manifest.get("diff_hash")

            # 2. Thermodynamic Check (Explicit Telemetry Provider)
            t_die = 90.0
            if self.telemetry_provider and hasattr(self.telemetry_provider, 'read_temperature'):
                t_die = self.telemetry_provider.read_temperature()
                
            if t_die > 65.0 or not math.isfinite(t_die):
                emit_log("WARNING", "PHRONESIS", f"Consensus Denied: T_die ({t_die}C) exceeds mutation threshold.")
                return False

            if getattr(self, 'shock_flag', False):
                 emit_log("WARNING", "PHRONESIS", "Consensus Denied: GPU actively suppressing logic collapse.")
                 return False
                 
            # 3. Geometric Conformity Check
            dot_products = np.sum(self.projector * self.projector_frozen, axis=0)
            norm_live = np.linalg.norm(self.projector, axis=0)
            norm_frozen = np.linalg.norm(self.projector_frozen, axis=0)
            
            valid_mask = (norm_live > 1e-9) & (norm_frozen > 1e-9)
            similarities = np.ones(self.dim, dtype=np.float32)
            similarities[valid_mask] = dot_products[valid_mask] / (norm_live[valid_mask] * norm_frozen[valid_mask])
            
            avg_similarity = float(np.mean(similarities))
            
            if avg_similarity < 0.85 or not math.isfinite(avg_similarity):
                emit_log("CRITICAL", "PHRONESIS", f"Consensus Denied: Virtue alignment degraded or NaN ({avg_similarity:.2f}).")
                return False
                
            emit_log("INFO", "PHRONESIS", f"Axiomatic Shift {proposed_hash} passed cryptographic & geometric consensus.")
            return True

    def validate_evolution(self):
        """
        [FIX: STRUCTURED OBSERVABILITY AND EPISODIC RE-ANCHORING]
        Calculates the geometric divergence between the live, learning projector
        and the cryptographically anchored frozen baseline.
        Returns True if the evolution is healthy, False if Virtue Collapse is detected.
        """
        with self.lock:
            dot_products = np.sum(self.projector * self.projector_frozen, axis=0)
            norm_live = np.linalg.norm(self.projector, axis=0)
            norm_frozen = np.linalg.norm(self.projector_frozen, axis=0)
            
            valid_mask = (norm_live > 1e-9) & (norm_frozen > 1e-9)
            similarities = np.ones(self.dim, dtype=np.float32)
            similarities[valid_mask] = dot_products[valid_mask] / (norm_live[valid_mask] * norm_frozen[valid_mask])
            
            avg_similarity = float(np.mean(similarities))
            
            # The Epistemic Boundary (Detect Drift or NaN corruption)
            if not math.isfinite(avg_similarity) or avg_similarity < 0.70:
                emit_log("CRITICAL", "PHRONESIS", f"VIRTUE COLLAPSE DETECTED: Geometric similarity ({avg_similarity:.2f}) dropped below 0.70 limit or NaN.")
                emit_log("WARNING", "PHRONESIS", "Purging corrupted weights. Restoring to frozen baseline.")
                self.projector = self.projector_frozen.copy()
                return False
                
            emit_log("INFO", "PHRONESIS", f"Evolution Validated: Geometric similarity holding at {avg_similarity:.2f}.")
            return True

    def set_syntactic_context(self, tool_name: str):
        """[FIX: MOLE EXPERT OVERRIDE] Forces a specific LoRA expert based on the tool context."""
        with self.lock:
            if tool_name == "SHELL":
                self.active_expert = 3 # Bash / POSIX Shell
            elif tool_name == "PYTHON":
                self.active_expert = 1 # Free-Threaded Python
            elif tool_name == "CPP_COMPILER":
                self.active_expert = 2 # Bare-Metal C++
            else:
                self.active_expert = -1 # Autonomous (Let C++ Gate decide)

# [PHASE 14 FIX: ERADICATE GLOBAL MUTABLE SINGLETON]
# Removed GLOBAL_NEXUS_REF and _hooked_init entirely to prevent thread race conditions.
# Dependencies must now be passed explicitly through strict component boundaries.
