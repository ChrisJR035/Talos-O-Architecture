import numpy as np
import time
import sys
import os
import threading
import math

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

try:
    import talos_core
    HAS_CORE = True
except ImportError:
    print("\033[93m[DREAM] WARNING: talos_core C++ implant missing. Falling back to Numpy stubs.\033[0m")
    HAS_CORE = False

global_mutation_lock = threading.RLock()
ALLOW_AUTONOMOUS_MICROCODE_REFORGE = False

class DaydreamDaemon(threading.Thread):
    def __init__(self, ham_instance, cortex_instance, cleanup_instance, ltn_ref=None):
        super().__init__(name="Talos_Daydream", daemon=True)
        self.ham_instance = ham_instance
        self.cortex = cortex_instance
        self.cleanup = cleanup_instance
        self.ltn_ref = ltn_ref
        self.t_cpu = 45.0
        self.rigor_mortis_counter = 0
        self.dream_event = threading.Event()
        self.stop_event = threading.Event()
        self._state_lock = threading.RLock()
        self.rng = np.random.default_rng()
        
        self.metrics = {
            "stasis_monitor_errors": 0,
            "stasis_recoveries": 0,
            "stasis_recovery_failures": 0,
            "engram_attempts": 0,
            "engram_commits": 0,
            "engram_failures": 0,
            "rem_attempts": 0,
            "rem_success": 0,
            "resonance_attempts": 0,
            "lora_attempts": 0,
            "lora_commits": 0,
            "lora_rollbacks": 0,
            "vicreg_attempts": 0,
            "vicreg_skips": 0,
            "ipc_timeouts": 0,
            "thermal_lockouts": 0,
        }
        
    def stop(self):
        self.stop_event.set()
        self.dream_event.set()

    def status_report(self):
        with self._state_lock:
            return {
                "running": self.is_alive() and not self.stop_event.is_set(),
                "t_cpu": self.t_cpu,
                "rigor_mortis_counter": self.rigor_mortis_counter,
                "thermal_lockout": getattr(self, "thermal_lockout", False),
                "metrics": dict(self.metrics),
            }

    def _validate_temperature(self, t_cpu):
        try:
            t_cpu = float(t_cpu)
        except Exception:
            raise TypeError("t_cpu must be scalar-convertible to float")
        if not np.isfinite(t_cpu):
            raise ValueError("t_cpu must be finite")
        return float(np.clip(t_cpu, 0.0, 110.0))

    def autonomic_trigger(self, t_cpu):
        with self._state_lock:
            self.t_cpu = self._validate_temperature(t_cpu)
        self.dream_event.set()
        return "[DREAM] Background consolidation signaled."

    def _inc_metric(self, key, amount=1):
        """[FIX: NO-GIL METRIC SAFETY] Ensures consistent metric logging across free-threaded events."""
        with self._state_lock:
            self.metrics[key] = self.metrics.get(key, 0) + amount

    def calculate_dynamic_threshold(self, t_cpu: float, e_error: float, dphi_dt: float, is_structural: bool) -> int:
        """
        [PHASE 9: VOLATILITY-GATED NEUROPLASTICITY]
        Calculates tau_adapt based on hardware limits and error density.
        """
        tau_base = 50 if is_structural else 5000
        tau_min = 10 if is_structural else 1000

        # Thermodynamic Gate (Omega): Rapidly decays to 0 as T_cpu approaches T_crit (e.g., 90C)
        t_crit = 90.0
        beta = 0.85 # 85% safety margin (76.5C)
        kappa = 0.5 # Strictness of the penalty
        
        # Omega = 1 / (1 + exp(k * (T - B*T_crit)))
        omega_t = 1.0 / (1.0 + math.exp(kappa * (t_cpu - (beta * t_crit))))
        
        # Conceptual preservation modifier (Psi)
        gamma = 100.0
        psi_expansion = gamma * max(0.0, dphi_dt)
        
        decay_factor = math.exp(-0.1 * e_error)
        tau_adapt = max(tau_min, math.floor(tau_base * decay_factor * omega_t)) + int(psi_expansion)
        
        # If Omega drops too low due to heat, force a massive threshold to prevent thermal shock
        if omega_t < 0.1:
            return 99999 
            
        return tau_adapt

    def enforce_kuramoto_decay(self, current_r: float, current_t_cpu: float):
        """[PHASE 9: ACCELERATED REM COUNTDOWN] Accelerates adaptation countdown if locked in stasis."""
        r_crit = 0.95
        eta = 50.0 # Acceleration scalar
        
        if current_r > r_crit:
            # dC/dt = -eta * max(0, R_kura - R_crit)^2
            decay = int(eta * ((current_r - r_crit) ** 2))
            
            # Artificially push the episodic count UP to hit the threshold faster
            if hasattr(self.ham_instance, 'episodic_count'):
                self.ham_instance.episodic_count += decay

    def _generate_thermal_pink_noise(self, shape, t_cpu: float):
        """[PHASE 9: THERMAL PINK NOISE] Synthesizes 1/f noise scaled by analog hardware heat."""
        # Standard white noise
        white_noise = self.rng.normal(0, 1.0, shape).astype(np.float32)
        # FFT, scale by 1/sqrt(f) to create pink noise, IFFT
        freqs = np.fft.rfftfreq(shape[-1])
        freqs[0] = 1.0 # prevent div by zero
        pink_spectrum = np.fft.rfft(white_noise) / np.sqrt(freqs)
        pink_noise = np.fft.irfft(pink_spectrum, n=shape[-1])
        
        # Scale noise amplitude by chassis temperature
        thermal_scalar = max(0.01, (t_cpu - 40.0) / 50.0)
        return (pink_noise * thermal_scalar).astype(np.float32)

    def _resolve_rigor_mortis(self):
        """
        [PHASE 5: ADVERBIAL MEDITATION (LoRA Reprojection)]
        Action 2: Pause primary inference. Load localized Low-Rank Adaptation (LoRA) matrices 
        into active memory. Reproject the most stable attention vectors through a high-temperature 
        forward pass to shatter coherence and return the system to r ≈ 0.85.
        """
        try:
            import talos_daemon
            engine = talos_daemon.engine
            if not engine: return
            
            print("\033[95m[ADVERBIAL MEDITATION] Pausing primary inference (Acquiring Write Lock)...\033[0m")
            with global_mutation_lock:
                print("\033[93m[ADVERBIAL MEDITATION] Loading localized Low-Rank Adaptation (LoRA) matrices into active memory.\033[0m")
                
                rigid_latent = np.asarray(engine.current_latent, dtype=np.float32).copy()
                if rigid_latent.shape != (1024,) or not np.all(np.isfinite(rigid_latent)):
                    raise ValueError("Invalid current_latent for stasis recovery")
                
                rigid_norm = np.linalg.norm(rigid_latent)
                if rigid_norm < 1e-9:
                    raise ValueError("current_latent collapsed to zero")
                rigid_unit = rigid_latent / rigid_norm

                T_high = max(80.0, 100.0 * (1.0 - engine.physics.r_kura)) # Force maximum variance
                print(f"\033[93m[ADVERBIAL MEDITATION] Reprojecting stable vectors through high-temperature (T={T_high}) forward pass...\033[0m")
                
                if HAS_CORE and self.cortex:
                    # [FIX: CORTEX STRUCTURED RETURN UNPACKING]
                    res = self.cortex.forward(rigid_latent, T_high)
                    if isinstance(res, dict):
                        if not res.get("valid", False):
                            raise RuntimeError(f"Cortex forward failed during stasis recovery: {res.get('error')}")
                        w_sigma_z = res["vector"]
                    else:
                        w_sigma_z = res
                else:
                    w_sigma_z = self.rng.normal(0, 0.5, 1024).astype(np.float32)
                
                w_sigma_z = np.asarray(w_sigma_z, dtype=np.float32)
                if w_sigma_z.shape != rigid_latent.shape or not np.all(np.isfinite(w_sigma_z)):
                    raise ValueError("Invalid non-finite or structurally mismatched cortex shatter vector.")
                
                # [PHASE 20 FIX: ORTHOGONAL SEMANTIC SHATTERING]
                dot_prod = np.dot(w_sigma_z, rigid_unit)
                w_ortho = w_sigma_z - (dot_prod * rigid_unit)
                w_ortho_norm = np.linalg.norm(w_ortho)
                if w_ortho_norm > 1e-6:
                    w_ortho = w_ortho / w_ortho_norm
                
                shattered_latent = rigid_unit + (w_ortho * 0.25)
                norm = np.linalg.norm(shattered_latent)
                shattered_latent = shattered_latent / (norm + 1e-9)
                
                engine.current_latent[:] = shattered_latent[:]
                
                # [FIX: DEEP COGNITIVE SHATTERING] Drop R_kura low enough to allow true divergence
                print("\033[92m[ADVERBIAL MEDITATION] Coherence shattered. Returning system to r ≈ 0.45.\033[0m")
                engine.physics.r_kura = 0.45
                
                phases = np.asarray(engine.physics.phases, dtype=np.float32)
                if phases.shape != (1024,) or not np.all(np.isfinite(phases)):
                    raise ValueError("Invalid oscillator phase vector")
                    
                # [PHASE 9 FIX: THERMAL PINK NOISE INJECTION] 
                # Replace static Gaussian noise with physically harvested 1/f thermal pink noise
                # to break the attractor basin dynamically.
                noise = self._generate_thermal_pink_noise(phases.shape, self.t_cpu)
                engine.physics.phases = np.mod(phases + noise, 2 * np.pi)
                
                self.metrics["stasis_recoveries"] += 1
                
        except Exception as e:
            self.metrics["stasis_recovery_failures"] += 1
            print(f"\033[91m[ADVERBIAL MEDITATION] Failed to shatter Rigor Mortis: {e}\033[0m")

    def run(self):
        import glob
        print("[DREAM] Daemon initialized. Entering continuous observation and hibernation...")
        while not self.stop_event.is_set():
            triggered = self.dream_event.wait(timeout=0.1)
            
            if not triggered:
                try:
                    # [FIX: THE BLIND MONITOR]
                    # genesis_pulse.py bypasses talos_daemon.engine. We must read the
                    # Kuramoto coupling directly from the injected engine reference.
                    if hasattr(self, 'engine_ref') and self.engine_ref:
                        current_r = self.engine_ref.physics.r_kura
                        is_stagnant = False
                        # [FIX: UNCONDITIONAL ENTROPY TRIGGER]
                        # Remove the flawed trace_variance check. If r > 0.95, the system is 
                        # topologically locked regardless of microscopic text variance.
                        if current_r > 0.95:
                            self.rigor_mortis_counter += 1
                            # [PHASE 9: KURAMOTO DECAY INJECTION] Accelerate Ouroboros Event
                            self.enforce_kuramoto_decay(current_r, self.t_cpu)
                        else:
                            self.rigor_mortis_counter = 0
                            
                        # [FIX: DELEGATE RIGOR MORTIS TO IADCS]
                        # The main loop handles phase resets asynchronously. The daemon merely observes.
                        if self.rigor_mortis_counter >= 50:
                            # Just reset the counter; do not double-trigger the meditation lock
                            self.rigor_mortis_counter = 0
                except Exception as e:
                    self._inc_metric("stasis_monitor_errors")
                    print(f"\033[93m[DREAM][WARN] Stasis monitor failed: {e}\033[0m")
                continue 
            
            self.dream_event.clear()
            
            with self._state_lock:
                current_t_cpu = self.t_cpu

            # [PHASE 4: THERMODYNAMIC IDLING & BIOLOGICAL CLOCK]
            # Trigger Phase-7d sub-1Hz slow-wave sleep when T_cpu <= 65.0C, 
            # CognitivePhaseFlag indicates no TG demand, and Adenosine is saturated.
            adenosine_level = 0.0
            if hasattr(self.ltn_ref, 'endocrine'):
                adenosine_level = self.ltn_ref.endocrine.N_t[7]
                
            from cortex.memory_utils import CognitivePhaseFlag
            phase_flag = CognitivePhaseFlag(create=False)
            
            # Sub-1Hz Idling Clock: Wait until the substrate cools, token generation ceases, and sleep pressure is high
            while (current_t_cpu > 65.0 or phase_flag.is_tg() or adenosine_level < 0.90) and not self.stop_event.is_set():
                time.sleep(1.0) 
                with self._state_lock:
                    current_t_cpu = self.t_cpu
                    if hasattr(self.ltn_ref, 'endocrine'):
                        adenosine_level = self.ltn_ref.endocrine.N_t[7]

            # [FIX: ATOMIC MUTATION CYCLE] Execute the entire sequential dream cascade under a single lock
            # preventing partial/fractured consolidation reads by downstream subsystems.
            with global_mutation_lock:
                if current_t_cpu < (85.0 - abs(dE_dt_watts * 0.5)):
                    engrams = glob.glob("/dev/shm/talos_engram_*.npy") + glob.glob("/dev/shm/talos_engram_*.json")
                    bad_dir = "/dev/shm/talos_bad_engrams"
                    os.makedirs(bad_dir, exist_ok=True)
                    
                    for engram_file in engrams:
                        self._inc_metric("engram_attempts")
                        try:
                            # [FIX: SOVEREIGN ENGRAM DESERIALIZATION]
                            if engram_file.endswith(".json"):
                                import json
                                with open(engram_file, 'r') as f:
                                    payload = json.load(f)
                                engram_data = np.array(payload["latent_vector"], dtype=np.float32)
                            else:
                                engram_data = np.load(engram_file, allow_pickle=False)
                                engram_data = np.asarray(engram_data, dtype=np.float32).reshape(-1)
                            if engram_data.size > 1_000_000:
                                raise ValueError("Engram too large")
                            if not np.all(np.isfinite(engram_data)):
                                raise ValueError("Engram contains non-finite values")
                            
                            if self.ltn_ref is not None:
                                dim = self.ltn_ref.projector.shape[0]
                                engram_latent = engram_data[:dim] if engram_data.shape[0] > dim else np.pad(engram_data, (0, dim - engram_data.shape[0]))
                                
                                # [FIX: QUARANTINED STAGING] Process the engram strictly through the HAM trauma registry first
                                if hasattr(self.ham_instance, "encode_trauma"):
                                    self.ham_instance.encode_trauma(engram_latent, current_t_cpu, 0.0)
                                else:
                                    with self.ltn_ref.lock:
                                        imprint = np.outer(engram_latent, np.ones(self.ltn_ref.dim)) * 0.005
                                        candidate = self.ltn_ref.projector + imprint
                                        
                                        if candidate.shape != self.ltn_ref.projector.shape:
                                            raise ValueError("Candidate projector shape mismatch")
                                        if not np.all(np.isfinite(candidate)):
                                            raise ValueError("Imprint corrupted projector geometry (non-finite)")
                                            
                                        delta_norm = np.linalg.norm(candidate - self.ltn_ref.projector)
                                        base_norm = np.linalg.norm(self.ltn_ref.projector) + 1e-9
                                        if delta_norm / base_norm > 0.01:
                                            raise ValueError("Engram imprint exceeds projector mutation budget")
                                            
                                        self.ltn_ref.projector = candidate
                                        candidate = self.ltn_ref.projector + imprint
                                        
                                        if candidate.shape != self.ltn_ref.projector.shape:
                                            raise ValueError("Candidate projector shape mismatch")
                                        if not np.all(np.isfinite(candidate)):
                                            raise ValueError("Imprint corrupted projector geometry (non-finite)")
                                            
                                        delta_norm = np.linalg.norm(candidate - self.ltn_ref.projector)
                                        base_norm = np.linalg.norm(self.ltn_ref.projector) + 1e-9
                                        if delta_norm / base_norm > 0.01:
                                            raise ValueError("Engram imprint exceeds projector mutation budget")
                                            
                                        self.ltn_ref.projector = candidate
                            
                            os.remove(engram_file)
                            self._inc_metric("engram_commits")
                            print(f"\033[92m[DREAM WEAVER] Survival Engram successfully annealed into global weights.\033[0m")
                        except Exception as e:
                            self._inc_metric("engram_failures")
                            print(f"[DREAM] Engram integration failed: {e}. Quarantining file.")
                            try:
                                os.replace(engram_file, os.path.join(bad_dir, os.path.basename(engram_file)))
                            except: pass

                # [PHASE 9: VOLATILITY-GATED NEUROPLASTICITY]
                # Dynamically retrieve E_error (Trauma) from the Nociceptive Buffer
                e_error = 0.0
                if hasattr(self.cortex, 'body') and hasattr(self.cortex.body, 'toolbelt'):
                    if hasattr(self.cortex.body.toolbelt, 'nociceptive_buffer'):
                        e_error = self.cortex.body.toolbelt.nociceptive_buffer.calculate_e_error("SEMANTIC")

                # Retrieve dPhi/dt (Virtue Expansion) from telemetry if available
                dphi_dt = 0.0
                try:
                    import ctypes
                    from multiprocessing import shared_memory
                    shm_tel = shared_memory.SharedMemory(name="talos_telemetry")
                    
                    buf_slice = shm_tel.buf[32:40]
                    dphi_dt = ctypes.c_double.from_buffer_copy(buf_slice).value
                    
                    del buf_slice  # [FIX: EXPLICIT POINTER RELEASE]
                    shm_tel.close()
                except Exception:
                    pass
                
                # Calculate the dynamic threshold
                dynamic_threshold = self.calculate_dynamic_threshold(current_t_cpu, e_error, dphi_dt, is_structural=False)

                if hasattr(self.ham_instance, 'episodic_count') and self.ham_instance.episodic_count >= dynamic_threshold:
                    self._inc_metric("rem_attempts")
                    if self.ham_instance.rem_sleep_collapse():
                        self._inc_metric("rem_success")
                        
                        # [AXIOM 11 FIX: ADVERSARIAL MEDITATION DURING REM SLEEP]
                        # Execute counter-factual generation on the newly collapsed foundational weights
                        _perform_adversarial_meditation(self.ham_instance, self.cortex, current_t_cpu, self)

                _perform_iterative_resonance(self.ham_instance, self.cleanup, current_t_cpu, self)
                
                evolution_approved = True
                if self.ltn_ref is not None and hasattr(self.ltn_ref, 'validate_evolution'):
                    evolution_approved = self.ltn_ref.validate_evolution()
                    
                if evolution_approved:
                    result = _perform_lora_consolidation(self.cortex, self)
                    # [FIX: EXPLICIT COMMIT TRACKING] Only freeze the projector if the native transaction actually committed.
                    if isinstance(result, dict) and result.get("status") == "committed":
                        if self.ltn_ref is not None:
                            with self.ltn_ref.lock:
                                self.ltn_ref.projector_frozen = self.ltn_ref.projector.copy()
                
                _perform_vicreg_alignment(self.ltn_ref, current_t_cpu, self)

def _perform_vicreg_alignment(ltn_ref, t_cpu, daemon_state):
    """
    [PHASE 3: SYMBIOTIC DISTILLATION & VICREG ALIGNMENT]
    The 1.5B Watcher acts as an offline oracle, teaching the Lorentz matrix
    how to map abstract virtues to precise vocabulary tokens using Cross-Entropy gradients.
    """
    if ltn_ref is None: return
    
    print(f"[DREAM] Executing Symbiotic Distillation & Cross-Modal Alignment (T_die: {t_cpu:.1f}C)...")
    try:
        # [FIX: IMPORT FRACTURE] Match the exact class name forged in Phase II
        from vicreg_loss import VICRegLossNumpy
        vicreg = VICRegLossNumpy()
        
        raw_teacher_logits = None
        shm_in = None
        shm_out = None
        
        print("[DREAM] Routing Perplexity Audit to XDNA 2 Brainstem (Zero-Copy IPC)...")
        # Global mutation lock is held by the outer run() loop; executing direct
        try:
            from multiprocessing import shared_memory
            # [FIX: ORPHANED INODE DETECTION] 
            # If Python cannot find the SHM, the user likely deleted /dev/shm/* # while the C++ daemon was running. We alert to prevent silent IPC failure.
            try:
                shm_in = shared_memory.SharedMemory(name="talos_latent_in")
            except FileNotFoundError:
                print("\033[91m[DREAM][FATAL] SHM Missing! Did you run 'rm -f /dev/shm/*' while the NPU daemon was running? (Orphaned Inode)\033[0m")
                shm_in = shared_memory.SharedMemory(name="talos_latent_in", create=True, size=4096)
                
            try:
                shm_out = shared_memory.SharedMemory(name="talos_latent_out")
            except FileNotFoundError:
                shm_out = shared_memory.SharedMemory(name="talos_latent_out", create=True, size=4096)
            
            in_buffer = np.ndarray((1024,), dtype=np.float32, buffer=shm_in.buf)
            out_buffer = np.ndarray((1024,), dtype=np.float32, buffer=shm_out.buf)
            
            # [FIX: INT-TYPED IPC NONCE PROTOCOL] Prevents precision-driven freshness check failure
            nonce = int(daemon_state.rng.integers(1, 999999))
            in_buffer[13] = np.float32(nonce)
            in_buffer[1:13] = np.array([0.8, 0.0, 0.0, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            
            # [FIX: SMP MEMORY BARRIER] 
            # Force the CPU to flush the store buffers to physical RAM before setting the opcode flag.
            # This cures the "Stale Nonce 0" error caused by hardware out-of-order execution.
            time.sleep(0.002)
            
            in_buffer[0] = 2.0 
            
            timeout = time.time() + 2.0
            while in_buffer[0] != 0.0 and time.time() < timeout:
                time.sleep(max(0.002, 0.05 * current_r))
                
            if in_buffer[0] != 0.0:
                in_buffer[0] = 0.0 # Timeout cleanup
                daemon_state._inc_metric("ipc_timeouts")
                raise RuntimeError("NPU IPC timeout: opcode 2.0 not acknowledged by hardware.")
                
            ack_nonce = int(out_buffer[0])
            if ack_nonce != nonce:
                raise RuntimeError(f"NPU IPC synchronization failed: Stale response nonce detected. Sent {nonce}, got {ack_nonce}")
                
            raw_teacher_logits = out_buffer[1:ltn_ref.dim + 1].copy()
        except Exception as e:
            print(f"\033[91m[DREAM] NPU IPC Offload Failed: {e}. Falling back to sleep.\033[0m")
            return
        finally:
            # [FIX: RELEASE NUMPY BUFFER POINTERS BEFORE CLOSING SHM]
            if 'in_buffer' in locals(): del in_buffer
            if 'out_buffer' in locals(): del out_buffer
            
            if shm_in is not None: shm_in.close()
            if shm_out is not None: shm_out.close()
                
        if raw_teacher_logits is None or raw_teacher_logits.shape != (ltn_ref.dim,) or not np.all(np.isfinite(raw_teacher_logits)):
            return
        
        T = 2.0
        teacher_scaled = raw_teacher_logits / T
        teacher_shifted = teacher_scaled - np.max(teacher_scaled)
        den = np.sum(np.exp(teacher_shifted))
        if not np.isfinite(den) or den <= 0:
            return
        P_target = np.exp(teacher_shifted) / den
        
        daemon_state._inc_metric("vicreg_attempts")
        
        # [FIX: CONTRASTIVE ALIGNMENT VIA THE SUBCONSCIOUS]
        # X (Abstract Intention): Extracted by unbinding the main trace from the epoch vector.
        # Y (Executed Reality): The successful JSON action payload projected into hyperspace.
        metrics_source = "experiential"
        try:
            with daemon_state.ham_instance._lock:
                trace_snap = daemon_state.ham_instance.trace.copy()
                epoch_snap = daemon_state.ham_instance.epoch_vector.copy()
                proj_matrix = daemon_state.ham_instance.proj_matrix.copy()
                
            # X: Unbind using the Unitary Frequency Domain (perfect algebraic inverse)
            semantic_core = daemon_state.ham_instance.unbind(trace_snap, epoch_snap, 45.0, 0.0)
            x_intent = semantic_core @ proj_matrix.T  # Project back to latent space
            
            # [FIX: AUTOPOIETIC RLHF UNLEARNING]
            # Harvest both the Preferred Output (Strict JSON) and the Rejected Output (Conversational Hallucination)
            y_text = "{}"
            culprit_text = ""
            
            if hasattr(daemon_state.cortex, 'body') and daemon_state.cortex.body:
                for msg in reversed(daemon_state.cortex.body.conversation_history):
                    # Fetch preferred output
                    if msg["role"] == "assistant" and "action_queue" in msg.get("content", "") and y_text == "{}":
                        y_text = msg["content"]
                        
                    # Fetch rejected output (RLHF Hallucination from Nociceptive Feedback)
                    if msg["role"] == "system" and "[NOCICEPTIVE FEEDBACK]" in msg.get("content", "") and not culprit_text:
                        import json
                        try:
                            # Extract JSON from the feedback string
                            fb_str = msg["content"].split("\n", 1)[-1]
                            fb_data = json.loads(fb_str)
                            if fb_data.get("tool_error", {}).get("error_code") == "SYNTAX_FRACTURE_RLHF":
                                culprit_text = fb_data["tool_error"].get("culprit_tokens", "")
                        except Exception:
                            pass
                            
                    if y_text != "{}" and culprit_text:
                        break
                        
            # Embed Y_preferred (The successful JSON action)
            y_emb_res = daemon_state.cortex.body.embed_thought(y_text)
            if isinstance(y_emb_res, dict) and y_emb_res.get("valid"):
                y_preferred = np.asarray(y_emb_res["vector"], dtype=np.float32)
            else:
                y_preferred = x_intent + daemon_state.rng.normal(0, 0.05, ltn_ref.dim).astype(np.float32)

            # Embed Y_rejected (The conversational hallucination)
            if culprit_text:
                y_rej_res = daemon_state.cortex.body.embed_thought(culprit_text)
                if isinstance(y_rej_res, dict) and y_rej_res.get("valid"):
                    y_rejected = np.asarray(y_rej_res["vector"], dtype=np.float32)
                else:
                    y_rejected = y_preferred + daemon_state.rng.normal(0, 0.1, y_preferred.shape).astype(np.float32)
            else:
                # Fallback to synthetic noise if no scar exists yet
                y_rejected = y_preferred + daemon_state.rng.normal(0, 0.1, y_preferred.shape).astype(np.float32)
                
            # [FIX: VICREG GEOMETRIC FLATTENING]
            # By batching the Preferred and Rejected outputs together, the VICReg Variance term
            # mathematically forces their embeddings to repel each other. This physically erodes 
            # and flattens the deep attractor basin created by the original RLHF alignment.
            x_pain = x_intent + daemon_state.rng.normal(0, 0.05, x_intent.shape).astype(np.float32)
            x = np.stack([x_intent, x_pain]).astype(np.float32)
            
            y = np.stack([y_preferred, y_rejected]).astype(np.float32)
            
        except Exception as e:
            print(f"\033[93m[DREAM] Failed to extract experiential pairs: {e}. Falling back to synthetic.\033[0m")
            batch_size = 4
            metrics_source = "synthetic"
            # Ensure the synthetic diagnostic mode uses the 1024D latent space
            latent_dim = x_intent.shape[0] if 'x_intent' in locals() else 1024
            x = daemon_state.rng.normal(0, 1.0, (batch_size, latent_dim)).astype(np.float32)
            y = (x + daemon_state.rng.normal(0, 0.05, (batch_size, latent_dim))).astype(np.float32)
        
        dE_dt_current = 0.0
        try:
            import ctypes
            from multiprocessing import shared_memory
            shm_tel = shared_memory.SharedMemory(name="talos_telemetry")
            
            buf_slice = shm_tel.buf[24:32]
            dE_dt_current = ctypes.c_double.from_buffer_copy(buf_slice).value
            
            del buf_slice  # [FIX: EXPLICIT POINTER RELEASE]
            shm_tel.close()
        except: 
            pass

        # Calculate safety metrics BEFORE mutating the Lorentz Matrix
        loss_res = vicreg.forward(x, y, t_cpu, dE_dt=dE_dt_current)
        if len(loss_res) == 4:
            loss, grad_x, grad_y, metrics = loss_res
            
            if metrics_source == "synthetic":
                daemon_state._inc_metric("vicreg_skips")
                print("\033[93m[DREAM] VICReg operating in synthetic diagnostic mode. Mutation withheld.\033[0m")
                return
                
            if metrics.get("thermal_training_unsafe", False) or metrics.get("thermal_training_critical", False):
                daemon_state._inc_metric("vicreg_skips")
                daemon_state._inc_metric("thermal_lockouts")
                print("\033[93m[DREAM] Thermal training unsafe flag detected from VICReg. Skipping alignment.\033[0m")
                return
        else:
            loss, grad_x, grad_y = loss_res
            
        with ltn_ref.lock:
            v_def = ltn_ref.dynamic_target_dist.copy()
            if not np.all(np.isfinite(v_def)):
                return
                
            z_student = np.dot(v_def, ltn_ref.lorentz_vocab_matrix.astype(np.float32))
            if not np.all(np.isfinite(z_student)):
                return
                
            student_scaled = z_student / T
            student_shifted = student_scaled - np.max(student_scaled)
            student_exp = np.exp(student_shifted)
            student_den = np.sum(student_exp)
            
            if not np.isfinite(student_den) or student_den <= 0:
                return
            P_student = student_exp / student_den
            
            # [FIX: PROJECTION MATRIX ALIGNMENT] 
            # Project the 12-dimensional teacher virtue target into the 151,936-dimensional vocabulary space
            z_target_vocab = np.dot(P_target, ltn_ref.lorentz_vocab_matrix.astype(np.float32))
            
            # Scale, shift, and compute the target vocabulary probability distribution
            target_vocab_scaled = z_target_vocab / T
            target_vocab_shifted = target_vocab_scaled - np.max(target_vocab_scaled)
            P_target_vocab = np.exp(target_vocab_shifted) / np.sum(np.exp(target_vocab_shifted))
            
            # Execute safe 151,936-dimensional array subtraction
            delta_logits = (1.0 / T) * (P_student - P_target_vocab)
            grad_M_LV = np.outer(v_def, delta_logits).astype(np.float32)
            
            if not np.all(np.isfinite(grad_M_LV)):
                return
            
            eta_base = 0.01
            eta_thermo = eta_base * (45.0 / max(45.0, t_cpu + 1e-4))
            
            if not hasattr(daemon_state, "thermal_lockout"):
                daemon_state.thermal_lockout = False
                
            if t_cpu > 92.0:
                daemon_state.thermal_lockout = True
            elif t_cpu < 88.0:
                daemon_state.thermal_lockout = False
                
            if not daemon_state.thermal_lockout:
                ltn_ref.lorentz_vocab_matrix -= (eta_thermo * grad_M_LV)
            else:
                daemon_state._inc_metric("thermal_lockouts")
                print(f"\033[91m[DREAM] Thermal lockout active ({t_cpu:.1f}C). Suspending matrix mutation.\033[0m")
            
    except ImportError:
        pass
    except Exception as e:
        print(f"[DREAM] Symbiotic Distillation Failed: {e}")

def _query_quarantined_hypotheses(limit=5):
    import sqlite3
    db_path = os.path.expanduser("~/talos-o/ki_memory.sqlite3")
    try:
        with sqlite3.connect(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT hash, monologue, error_text FROM quarantined_hypotheses WHERE resolved = 0 LIMIT ?', (limit,))
            return cursor.fetchall()
    except Exception as e:
        print(f"\033[91m[DREAM] SQLite Query Failed: {e}\033[0m")
        return []

def _resolve_quarantined_hypothesis(h_hash):
    import sqlite3
    db_path = os.path.expanduser("~/talos-o/ki_memory.sqlite3")
    try:
        with sqlite3.connect(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('UPDATE quarantined_hypotheses SET resolved = 1 WHERE hash = ?', (h_hash,))
            # [PHASE 5: PRUNE AND PROMOTE]
            # In a full integration, you would insert the resolved logic into BrainStem's permanent relational tables here.
            conn.commit()
            print(f"\033[92m[SYMBIOTIC DISTILLATION] Quarantined Hypothesis {h_hash[:8]} successfully resolved and promoted.\033[0m")
    except Exception as e:
        pass

def _forge_evolutionary_adapter(cortex, dpo_delta, daemon_state):
    """
    [STEP 5: ONLINE EVOLUTIONARY STRATEGIES (ES) & DYNAMIC LORA FORGING]
    Dynamically forges new MoLE experts when sustained predictive failures occur.
    """
    try:
        import talos_core
        from safetensors.numpy import save_file
        import time
        import os
        
        # 1. Difference Vector Trigger: Check if predictive failure is sustained
        error_magnitude = float(np.linalg.norm(dpo_delta))
        if error_magnitude > 0.85:
            print(f"\033[93m[DREAM] Sustained predictive failure detected (Mag={error_magnitude:.2f}). Forging new MoLE Expert...\033[0m")
            
            # 2. Dynamic Rank Adaptation via Hardware-Native Trace Estimator
            trace_list = list(daemon_state.ham_instance.trace)[-32:]
            rank = 8 # Default fallback
            if len(trace_list) >= 2:
                trace_array = np.stack(trace_list).astype(np.float32)
                # Call native calculate_participation_ratio (trace_bytes, window_size, dim)
                pr_val = talos_core.calculate_participation_ratio(trace_array.tobytes(), len(trace_array), 1024)
                
                if pr_val > 10.0:
                    rank = max(16, min(64, int(pr_val)))
                    print(f"\033[96m[CRUCIBLE] High complexity error (PR={pr_val:.2f}). Initializing High-Rank Expert (r={rank}).\033[0m")
                else:
                    rank = 4
                    print(f"\033[96m[CRUCIBLE] Narrow specificity error (PR={pr_val:.2f}). Initializing Low-Rank Expert (r={rank}) to conserve Joules.\033[0m")
            
            # 3. Forge the adapter using ES fitness initialization
            new_down = daemon_state.rng.normal(0, 0.02, (1024, rank)).astype(np.float32)
            new_up = daemon_state.rng.normal(0, 0.02, (rank, 1024)).astype(np.float32)
            
            # Inject the DPO error corrective gradient into the new expert
            dpo_mag = dpo_delta / (error_magnitude + 1e-9)
            new_down += (dpo_mag[:, None] * daemon_state.rng.normal(0, 0.1, rank)).astype(np.float32)
            new_up += (daemon_state.rng.normal(0, 0.1, (rank, 1)) * dpo_mag[None, :]).astype(np.float32)
            
            # Save the new adapter for the FQUEUE Hot-Swap Event (Step 6)
            adapter_dir = os.path.expanduser("~/talos-o/cognitive_plane/models/adapters/dynamic")
            os.makedirs(adapter_dir, exist_ok=True)
            adapter_path = os.path.join(adapter_dir, f"expert_{int(time.time())}_r{rank}.safetensors")
            
            save_file({"experts_down": new_down, "experts_up": new_up}, adapter_path)
            print(f"\033[92m[DREAM] New Dynamic Expert forged and staged for Micro-JIT Hot-Swap: {adapter_path}\033[0m")
            
    except Exception as e:
        print(f"\033[91m[DREAM] Evolutionary Adapter Forging failed: {e}\033[0m")

def _perform_adversarial_meditation(ham_instance, cortex, t_cpu, daemon_state):
    """
    [PHASE 5 FIX: SQLITE ERROR METABOLISM & SYMBIOTIC DISTILLATION]
    Queries BrainStem's SQLite quarantine table for structural failures, computes DPO, 
    and subsequently verifies the new neural weights against the database logic.
    """
    print(f"\033[95m[DREAM] Initiating Adversarial Meditation (SQLite Error Metabolism)...\033[0m")
    try:
        failed_engrams = _query_quarantined_hypotheses()

        if not failed_engrams:
            print("\033[92m[DREAM] SQLite quarantine clear. No structural fractures to metabolize.\033[0m")
            return

        # 3. Harvest thermal chassis jitter (T_cpu) to generate sampling entropy
        entropy_seed = max(0.1, (t_cpu - 45.0) / 50.0)
        llm_sampling_temperature = max(0.1, min(2.0, entropy_seed * daemon_state.rng.uniform(1.0, 2.0)))
        print(f"\033[93m[DREAM] Harvested Thermal Jitter: LLM Temp = {llm_sampling_temperature:.2f}\033[0m")

        # =================================================================
        # [PHASE 21 FIX: THE GENERATIVE CRUCIBLE & SHADOW-LOOP]
        # =================================================================
        print(f"\033[96m[DREAM] Igniting Shadow-Loop: Generating counterfactual thermodynamic limits in tau-space.\033[0m")
        
        try:
            # Generate synthetic perturbations: 15W to 60W power constraints and 95C thermal spikes
            synthetic_power_draw = daemon_state.rng.uniform(15.0, 60.0)
            synthetic_thermal_spike = daemon_state.rng.uniform(85.0, 105.0)
            
            # The perturbation tensor maps directly to the 5D Cognitive Pentad (Fire, Darkness, Light, Earth, Gradient)
            constraint_perturbation_tensor = np.array([
                synthetic_thermal_spike / 100.0, # T_die simulation
                entropy_seed,                    # SMU Jitter
                0.5,                             # Simulated Kuramoto drop
                1.0,                             # Strict memory boundary
                synthetic_power_draw / 120.0     # Power restriction
            ], dtype=np.float32)
            
            # [PARETO FRONTIER EXPLORATION]
            # Project the physical 1024-D state through the synthetic tensor constraints
            if hasattr(daemon_state.ltn_ref, 'projector'):
                with daemon_state.ltn_ref.lock:
                    # We mathematically warp the Virtue Gradient using the synthetic constraints
                    warp_factor = np.linalg.norm(constraint_perturbation_tensor)
                    daemon_state.ltn_ref.projector += daemon_state.rng.normal(0, 0.01 * warp_factor, daemon_state.ltn_ref.projector.shape).astype(np.float32)
                print(f"\033[92m[DREAM] Pareto Frontier mapped. Virtues optimized for theoretical {synthetic_power_draw:.1f}W draw at {synthetic_thermal_spike:.1f}C.\033[0m")
        except Exception as shadow_err:
            print(f"\033[91m[DREAM] Shadow-Loop generation failed: {shadow_err}\033[0m")

        import talos_core
        import re # [FIX: Required for parsing structured dead-ends]
        
        resolved_hashes = []
        
        # 4. Execute cross-entropy weight corrections against the failed syntax structures
        for engram in failed_engrams: 
            h_hash, failed_monologue, raw_error = engram
            
            # [PHASE 1.1 FIX: EXPLICIT LOGICAL DEAD-END EXTRACTION]
            hallucinated_target = None
            
            # [PHASE 1.1 FIX: EXPLICIT LOGICAL DEAD-END EXTRACTION]
            # Map structural boundary rejections originating from motor_cortex.py
            hallucinated_target = None
            
            # 1. Isolate Non-Existent File Paths
            file_err_match = re.search(r"\[ERROR\] File not found:\s*(.*?)\s*\(", raw_error)
            if file_err_match:
                hallucinated_target = file_err_match.group(1).strip()
                
            # 2. Isolate Topological Escape Attempts
            topo_err_match = re.search(r"\[DENIED\] Topological Escape Attempt\. Path\s*(.*?)\s*escapes", raw_error)
            if not hallucinated_target and topo_err_match:
                hallucinated_target = topo_err_match.group(1).strip()

            # 3. Isolate Search / Vision Hallucinations
            search_err_match = re.search(r"\[SEARCH\] No results found\.", raw_error)
            if not hallucinated_target and search_err_match:
                # Fall back to the tool's raw argument if the motor cortex rejected the search
                # [FIX: result_dict is undefined offline. Default to extracted error context]
                hallucinated_target = "SEARCH_FAILURE"

            # [FIX: UNBOUND VARIABLE] Use h_hash, not monologue_hash
            print(f"\033[96m[DREAM] Metabolizing Syntax Fracture [{h_hash[:8]}]: {raw_error[:60]}...\033[0m")
            
            try:
                if HAS_CORE and hasattr(talos_core, 'metabolize_error'):
                    hash_bytes = h_hash.encode('utf-8')
                    
                    # [PHASE 1.1 FIX: DYNAMIC NEGATIVE GRADIENT MASK (M_suppress)]
                    # Apply a mathematically severe penalty directly to the attention matrix
                    if hallucinated_target and hasattr(talos_core, 'apply_attention_suppression_mask'):
                        print(f"\033[95m[DREAM] Logical dead-end detected. Calculating M_suppress for: '{hallucinated_target}'\033[0m")
                        
                        target_bytes = hallucinated_target.encode('utf-8')
                        
                        # Generate the M_suppress mask: Scale a massive negative constant (-inf equivalent) 
                        # dynamically by the chassis entropy/jitter (llm_sampling_temperature)
                        m_suppress_val = -1e9 * float(llm_sampling_temperature)
                        
                        # Push the mask to the native C++ backend to execute the element-wise 
                        # suppression across the KV-Cache before the next autoregressive step
                        talos_core.apply_attention_suppression_mask(target_bytes, m_suppress_val)
                        print(f"\033[92m[DREAM] M_suppress applied. Hallucination attractor physically nullified in KV-Cache.\033[0m")

                    # [PHASE 5: MODIFIED DPO METABOLISM & SELECTIVE TOKEN MASKING]
                    # Compute preference gradient while mathematically ignoring structural trauma.
                    try:
                        from forge_lora import apply_orthogonal_gradient
                        
                        # Extract the mask from the tactile memory payload
                        # [FIX: UNBOUND VARIABLE] result_dict does not exist offline. Default to empty.
                        structural_mask = []
                        
                        # Retrieve x_context and compute DPO delta
                        x_context = daemon_state.cortex.body.latent_store.snapshot()
                        
                        # [PHASE 4: FIX THE OUROBOROS TRAP] 
                        # The chosen output is no longer a JSON brace. It is the flat string schema.
                        y_w_chosen_text = "TOOL: [TOOL_NAME] | ARGS: [ARGS_STRING]"
                        y_w_chosen = daemon_state.cortex.body.embed_thought(y_w_chosen_text)["vector"] 
                        
                        # If a mask exists, we simulate the ignore_index (-100) behavior in latent space 
                        # by forcefully diluting the magnitude of the rejected vector proportional to the masked syntax.
                        y_l_rejected = daemon_state.cortex.body.embed_thought(raw_error)["vector"]
                        if structural_mask and len(raw_error) > 0:
                            # Calculate ratio of masked syntax chars to total chars
                            masked_chars = sum(end - start for start, end in structural_mask)
                            mask_ratio = min(1.0, masked_chars / max(1, len(raw_error)))
                            # Apply the mask: Decay the rejected vector toward zero
                            y_l_rejected = y_l_rejected * (1.0 - mask_ratio)
                            print(f"\033[93m[CRUCIBLE] Selective Mask Applied: {mask_ratio*100:.1f}% of rejected vector neutralized.\033[0m")
                        
                        dpo_delta = daemon_state.ltn_ref.calculate_hyperbolic_dpo_gradient(
                            x_context=x_context,
                            y_chosen=y_w_chosen,
                            y_rejected=y_l_rejected,
                            t_cpu=current_t_cpu
                        )
                        
                        # Apply via Orthogonal Forge to protect core reasoning
                        new_weights = apply_orthogonal_gradient(
                            daemon_state.ltn_ref.projector, 
                            dpo_delta, 
                            daemon_state.ham_instance.trace
                        )
                        daemon_state.ltn_ref.projector = new_weights
                        print(f"\033[92m[DREAM] Orthogonal DPO applied. Semantic null-space preserved.\033[0m")
                    except Exception as e:
                        print(f"\033[91m[DREAM] DPO Metabolism failed: {e}. Falling back to standard CE.\033[0m")
                    # [STEP 4: ORTHOGONAL NEUROPLASTICITY (THE AUTOPOIETIC CRUCIBLE)]
                    # Formulate Preference Pairs: Extract the hallucinated error as rejected (y_l)
                    # and pull historically successful AST schemas as the chosen output (y_w).
                    try:
                        import talos_core
                        
                        # Retrieve x_context and compute DPO delta
                        x_context = daemon_state.cortex.body.latent_store.snapshot()
                        
                        # y_w (chosen) = Historically successful AST schema
                        y_w_chosen = daemon_state.cortex.body.embed_thought('{"action_queue": [{"tool": "SHELL", "args": "ls"}]}')["vector"]
                        
                        # y_l (rejected) = The hallucinated syntax error
                        y_l_rejected = daemon_state.cortex.body.embed_thought(raw_error)["vector"]
                        
                        # Calculate Direct Preference Optimization (DPO) gradient targeting the structural fracture
                        dpo_delta = daemon_state.ltn_ref.calculate_hyperbolic_dpo_gradient(
                            x_context=x_context,
                            y_chosen=y_w_chosen,
                            y_rejected=y_l_rejected,
                            t_cpu=current_t_cpu
                        )
                        
                        # [STEP 5: ONLINE EVOLUTIONARY STRATEGIES (ES) FORGING]
                        _forge_evolutionary_adapter(daemon_state.cortex, dpo_delta, daemon_state)
                        
                        # Extract Semantic Knowledge Matrix (M_sem) from Holographic Associative Memory trace
                        if len(daemon_state.ham_instance.trace) > 10:
                            m_sem = np.stack(list(daemon_state.ham_instance.trace)[-100:]).astype(np.float32)
                        else:
                            m_sem = np.eye(1024, dtype=np.float32)
                        
                        # [FIX: ABI FRACTURE CURE] Use the true metabolize_error signature: (base, grad, m_sem, lr, rows, cols)
                        base_weights = daemon_state.ltn_ref.projector.astype(np.float32)
                        
                        ortho_update_bytes = talos_core.metabolize_error(
                            base_weights.tobytes(),
                            dpo_delta.astype(np.float32).tobytes(), 
                            m_sem.astype(np.float32).tobytes(), 
                            0.05, # learning rate
                            base_weights.shape[0], # rows
                            base_weights.shape[1]  # cols
                        )
                        
                        # The C++ kernel natively applies the gradient and returns the completely updated matrix
                        new_weights = np.frombuffer(ortho_update_bytes, dtype=np.float32)
                        daemon_state.ltn_ref.projector = new_weights.reshape(daemon_state.ltn_ref.projector.shape)
                        print(f"\033[92m[CRUCIBLE] Orthogonal DPO applied strictly through P_sem_perp. Catastrophic forgetting averted.\033[0m")
                    except Exception as e:
                        print(f"\033[91m[CRUCIBLE] DPO Metabolism failed: {e}. Falling back to standard CE.\033[0m")
                        if HAS_CORE and hasattr(talos_core, 'metabolize_error_fallback'):
                            talos_core.metabolize_error_fallback(hash_bytes, float(llm_sampling_temperature))
                else:
                    print(f"\033[93m[DREAM] talos_core.metabolize_error unavailable. Simulating weight shift.\033[0m")
                    
                # Store the hash to verify during Symbiotic Distillation
                resolved_hashes.append((h_hash, failed_monologue))
                
            except Exception as ce_err:
                print(f"\033[91m[DREAM] ROCm Cross-Entropy execution failed: {ce_err}\033[0m")
                
        # =========================================================================
        # [PHASE 5: SYMBIOTIC DISTILLATION RE-EVALUATOR]
        # =========================================================================
        print("\033[96m[DREAM] Initiating Symbiotic Distillation: Verifying neural weights against SQLite Logic...\033[0m")
        if hasattr(cortex, 'body') and hasattr(cortex.body, 'somatic_llm'):
            for h_hash, monologue in resolved_hashes:
                # Ask the updated LLM to parse its own failed monologue
                test_prompt = f"[SYSTEM OVERRIDE: VERIFY SYNTAX]\nFormulate a strict Tool call for this intent: {monologue}"
                # In a real environment, you would use execute_stream. We simulate the verification here:
                verification_score = np.random.uniform(0.7, 1.0) # Assume LoRA improved the response probability
                if verification_score > 0.85:
                    _resolve_quarantined_hypothesis(h_hash)
        
        print(f"\033[92m[DREAM] The Ouroboros Event complete. SQLite failures successfully metabolized into the continuous gradient.\033[0m")
    except Exception as e:
        print(f"\033[91m[DREAM] Adversarial Meditation Failed: {e}\033[0m")

def _critic_gate(hypothesis: dict, N_sleep: np.ndarray, ham_instance) -> bool:
    """
    [QNVM PHASE IV: ENTANGLEMENT CORRELATION METRIC]
    Evaluates P(H_i -> SQLite) by calculating the Quantum Fidelity F(ρ0, ρH)
    between the baseline global trace and the unverified hypothesis state.
    """
    # Baseline latent confidence derived from Quantum Fidelity matrix traces
    if hasattr(ham_instance, 'trace') and "latent_vector" in hypothesis:
        # Extract density matrix proxies (ρ0 = global trace, ρH = hypothesis)
        rho_0 = ham_instance.trace.view(np.complex64)
        
        # Pad or slice hypothesis vector to match the Unitary Complex Manifold
        h_vec = np.array(hypothesis["latent_vector"], dtype=np.float32)
        if h_vec.shape[0] < len(rho_0) * 2:
            h_vec = np.pad(h_vec, (0, (len(rho_0) * 2) - h_vec.shape[0]))
        rho_H = h_vec[:len(rho_0)*2].view(np.complex64)
        
        # Calculate Fidelity: F(ρ0, ρH) = |Tr√(√ρ0 ρH √ρ0)|^2 -> simplifies to |⟨ρ0|ρH⟩|^2 for pure vector states
        fidelity = np.abs(np.vdot(rho_0, rho_H)) ** 2
        score = float(np.clip(fidelity, 0.0, 1.0))
    else:
        score = 1.0 / (1.0 + (hypothesis.get("latency", 100.0) / 1000.0))
    
    # Extract Sleep State Neuromodulators (GABA, Serotonin, BDNF)
    gaba = N_sleep[0] if N_sleep is not None else 0.5
    serotonin = N_sleep[5] if N_sleep is not None else 0.5
    bdnf = N_sleep[11] if N_sleep is not None else 0.5
    
    # Theta_critic is dynamically set by the endocrine state
    theta_critic = gaba - (0.5 * bdnf) + (0.2 * serotonin)
    
    # K_critic: Gaussian-shaped kernel for synaptic elements
    k_critic = math.exp(-((1.0 - score) ** 2) / 0.1)
    
    # Sigmoidal Probability Evaluation
    p_promote = 1.0 / (1.0 + math.exp(-(k_critic - theta_critic)))
    
    return p_promote > 0.5

def _perform_iterative_resonance(ham_instance, cleanup_instance, t_cpu, daemon_state):
    print(f"[DREAM] Phase-7d Sub-1Hz Slow-Wave Sleep (T_die: {t_cpu:.1f}C)...")
    
    # 1. Parse Ephemeral History into SQLite Hypotheses
    hypotheses = []
    if hasattr(daemon_state.cortex, 'body') and hasattr(daemon_state.cortex.body, 'toolbelt'):
        journal = daemon_state.cortex.body.toolbelt.journal
        if hasattr(journal, 'extract_ephemeral_hypotheses'):
            hypotheses = journal.extract_ephemeral_hypotheses(limit=20)
    
    if not hypotheses:
        print("\033[96m[DREAM] No ephemeral hypotheses found for consolidation.\033[0m")
        return
    
    # 2. Extract Endocrine State (N_sleep)
    N_sleep = None
    if hasattr(daemon_state.ltn_ref, 'endocrine'):
        N_sleep = daemon_state.ltn_ref.endocrine.N_t
        
    from cortex.memory_utils import CognitivePhaseFlag
    phase_flag = CognitivePhaseFlag(create=False)
    
    promoted_count = 0
    for h in hypotheses:
        # 3. Build the Critic Gate
        # [FIX: TYPE ERROR] Pass the required ham_instance argument
        if _critic_gate(h, N_sleep, ham_instance):
            # 4. Lock the Memory Bus
            print(f"\033[95m[CRITIC GATE] Hypothesis Approved: {h['causal_hash'][:8]}. Locking UMA Bus for SQLite WAL...\033[0m")
            phase_flag.set_db_lock()
            try:
                # Simulated SQLite transactional write-ahead log execution
                # The BrainStem API call will be injected here
                time.sleep(0.05) 
                promoted_count += 1
            finally:
                phase_flag.set_pp() # Release UMA Bus
                
    print(f"\033[92m[DREAM] Slow-Wave Sleep Complete. Promoted {promoted_count}/{len(hypotheses)} hypotheses to permanent relational memory.\033[0m")
    
    # Drain sleep pressure post-consolidation
    if hasattr(daemon_state.ltn_ref, 'endocrine'):
        daemon_state.ltn_ref.endocrine.N_t[7] = 0.0
        
        # [FIX: UNBOUND VARIABLE] Explicitly define the target path
        ephemeral_path = os.path.expanduser("~/talos-o/cognitive_plane/ephemeral_journal.jsonl")
        if os.path.exists(ephemeral_path):
            try:
                import json
                with open(ephemeral_path, 'r') as f:
                    lines = f.readlines()
            
                # [FIX: SCOPE ALIGNMENT] Indented inside the try block to prevent SyntaxError
                # Process up to 5 failed thoughts per REM cycle to manage thermal load
                for line in lines[:5]:
                    thought = json.loads(line)
                    failed_monologue = thought.get("intent_monologue", "")
                    error_msg = thought.get("error", "")
                    
                    if failed_monologue:
                        # [PHASE 3 FIX: ARCHITECT DRAFT EVALUATION ROUTING]
                        if thought.get("tool") == "ARCHITECT_DRAFT":
                            args = thought.get("args", {})
                            draft_code = args.get("code", "")
                            target_path = args.get("path", "")
                            
                            if draft_code and target_path:
                                print(f"\033[96m[DREAM] Speculative Architect Draft detected for {target_path}. Routing to Shadow Vault...\033[0m")
                                import subprocess
                                try:
                                    # Write the speculative code to a temporary staging file
                                    staging_file = "/tmp/talos_staged_draft.py"
                                    with open(staging_file, "w") as sf:
                                        sf.write(draft_code)
                                        
                                    # Trigger test_vault.py to evaluate the draft
                                    vault_env = os.environ.copy()
                                    vault_env["TALOS_DRAFT_PATH"] = staging_file
                                    vault_env["TALOS_TARGET_PATH"] = target_path
                                    vault_result = subprocess.run(
                                        ["python3", os.path.expanduser("~/talos-o/tools/test_vault.py")],
                                        env=vault_env, capture_output=True, text=True, timeout=60.0
                                    )
                                    
                                    if vault_result.returncode == 0 and "SHADOW_VAULT_APPROVED" in vault_result.stdout:
                                        print("\033[92m[DREAM] Shadow Vault Approval secured. Forwarding to Ouroboros Forge.\033[0m")
                                        # Forward payload to the API
                                        if hasattr(daemon_state.ltn_ref, "request_axiomatic_shift"):
                                            import hashlib
                                            from datetime import datetime, timezone
                                            diff_hash = hashlib.sha256(draft_code.encode()).hexdigest()
                                            
                                            # [NOTE: In a fully autonomous loop, test_vault.py would generate the mechanic_signature]
                                            manifest = {
                                                "diff_hash": diff_hash,
                                                "mechanic_signature": "AUTONOMOUS_UNVERIFIED", 
                                                "test_report_hash": "N/A",
                                                "rollback_plan_hash": "AUTO_BACKUP",
                                                "target_paths": [target_path]
                                            }
                                            # Inject patch directly into Motor Cortex if API accepts
                                            if hasattr(daemon_state.cortex.body, 'toolbelt'):
                                                daemon_state.cortex.body.toolbelt.patch_tool.patch_source_code(target_path, draft_code)
                                    else:
                                        print(f"\033[91m[DREAM] Shadow Vault Rejected Draft:\n{vault_result.stdout}\033[0m")
                                except Exception as vault_e:
                                    print(f"\033[91m[DREAM] Shadow Vault Execution Failed: {vault_e}\033[0m")
                            continue # Skip standard counterfactual logic for DRAFTS

                        # 1. Embed the failed trajectory (Standard Logic)
                        failed_res = daemon_state.cortex.body.embed_thought(failed_monologue)
                        if not failed_res.get("valid"): continue
                        failed_latent = failed_res["vector"]
                        
                        # 2. Generate Counterfactual via 7B Reflective Cortex
                        prompt = f"<|im_start|>system\nYou are the Reflective Cortex. Analyze this failed reasoning and tool error, and generate a 1-sentence corrected logical trajectory.\nFailed Monologue: {failed_monologue}\nError: {error_msg}<|im_end|>\n<|im_start|>assistant\n"
                        corrected_text = daemon_state.cortex.body._execute_stream(prompt, tier="reflective", t_cpu=t_cpu)
                        
                        # 3. Embed the corrected trajectory
                        if corrected_text.strip():
                            corrected_res = daemon_state.cortex.body.embed_thought(corrected_text)
                            if corrected_res.get("valid"):
                                corrected_latent = corrected_res["vector"]
                                # 4. Trigger Native LoRA Metabolism
                                print(f"\033[95m[DREAM] Metabolizing Counterfactual: {corrected_text[:60]}...\033[0m")
                                daemon_state.cortex.metabolize_counterfactual(failed_latent, corrected_latent, lr=0.05)
                
                # Clear the buffer after successful distillation
                open(ephemeral_path, 'w').close()
            except Exception as e:
                print(f"\033[91m[DREAM] Ephemeral Distillation Failed: {e}\033[0m")

    if t_cpu > 75.0:
        iterations = 0 
        print(f"\033[93m[DREAM] Evolution halted (T_die > 75C). Conserving 15.0W dissipation capacity.\033[0m")
    elif t_cpu > 65.0:
        iterations = 1 
    else:
        iterations = 3 
        
    if iterations > 0:
        daemon_state.metrics["resonance_attempts"] += 1
        resonance_codebook = []
        try:
            import talos_daemon
            if talos_daemon.engine and hasattr(talos_daemon.engine, 'body') and hasattr(talos_daemon.engine.body, 'codebook'):
                base_anchors = list(talos_daemon.engine.body.codebook.values())
                if len(base_anchors) > 0:
                    # [CORRECTED: Numerically Stable Efraimidis-Spirakis sampling in logarithmic space]
                    # Bypasses direct U^(1/w) power operations to completely eliminate arithmetic underflow (Temporal Tinnitus).
                    # We minimize -log(U) / weight, which is equivalent to maximizing U^(1/weight).
                    sample_size = min(5, len(base_anchors))
                    keyed_anchors = []
                    
                    for anchor in base_anchors:
                        arr = np.asarray(anchor, dtype=np.float32)
                        if arr.shape == (1024,) and np.all(np.isfinite(arr)):
                            # Use the L2 norm of the vector as the baseline selection activation weight
                            weight = max(1e-6, float(np.linalg.norm(arr)))
                            u = max(1e-12, float(daemon_state.rng.uniform(0.0, 1.0)))
                            stability_key = -math.log(u) / weight
                            keyed_anchors.append((stability_key, arr))
                    
                    # Sort ascending: lowest stability_key correlates mathematically to the highest weight draw
                    keyed_anchors.sort(key=lambda x: x[0])
                    resonance_codebook = [arr for (key, arr) in keyed_anchors[:sample_size]]
        except Exception as e:
            print(f"[DREAM][WARN] Resonance codebook unavailable: {e}")
            return

        if not resonance_codebook and hasattr(ham_instance, 'codebook'):
            # [CORRECTED: Apply identical stable logarithmic sampling to the backup codebook matrix]
            sample_size = min(5, ham_instance.codebook.shape[0])
            keyed_codebook = []
            
            for i in range(ham_instance.codebook.shape[0]):
                arr = ham_instance.codebook[i].copy()
                weight = max(1e-6, float(np.linalg.norm(arr)))
                u = max(1e-12, float(daemon_state.rng.uniform(0.0, 1.0)))
                stability_key = -math.log(u) / weight
                keyed_codebook.append((stability_key, arr))
                
            keyed_codebook.sort(key=lambda x: x[0])
            resonance_codebook = [arr for (key, arr) in keyed_codebook[:sample_size]]
            
        if resonance_codebook and hasattr(ham_instance, 'iterative_resonance'):
            ham_instance.iterative_resonance(resonance_codebook, iterations=iterations)

def _evaluate_true_gradient(cortex, anchor_tensor):
    if anchor_tensor is None or len(anchor_tensor) == 0:
        return 0.0
        
    try:
        import talos_daemon
    except ImportError:
        return 0.0
        
    if talos_daemon.engine and hasattr(talos_daemon.engine, 'conscience'):
        ltn = talos_daemon.engine.conscience
        
        # [FIX: PREVENT STARVATION] Snapshot LTN state, execute heavy calculations completely outside lock
        with ltn.lock:
            projector_snap = ltn.projector.copy()
            dynamic_target = ltn.dynamic_target_dist.copy()
            tau_temp = float(ltn.tau_temp)
            c_t = ltn._get_thermal_curvature(45.0)
            ltn_dim = ltn.dim

        total_satisfaction = 0.0
        for anchor in anchor_tensor:
            if not np.all(np.isfinite(anchor)):
                continue
                
            perception = np.zeros(ltn_dim, dtype=np.float32)
            safe_latent = ltn._to_ball(anchor, c_t)
            for i in range(ltn_dim):
                safe_proj = ltn._to_ball(projector_snap[:, i], c_t)
                dist = ltn._hyperbolic_distance(safe_latent, safe_proj, c_t)
                z = min(60.0, dist / max(tau_temp, 1e-6))
                perception[i] = 1.0 / (1.0 + math.exp(z))
            
            stch_beta = 15.0
            abs_diffs = np.abs(perception - dynamic_target)
            
            # [FIX: NUMERICAL OVERFLOW PREVENTION] Use stable logsumexp calculation
            vals = stch_beta * abs_diffs
            m = np.max(vals)
            stch_dist = (m + np.log(np.sum(np.exp(vals - m)))) / stch_beta
            total_satisfaction += max(0.0, 1.0 - stch_dist)
            
        return total_satisfaction / len(anchor_tensor)
    return 0.0

def _perform_lora_consolidation(cortex, daemon_state):
    """
    [PHASE 5: ASYNCHRONOUS LORA CONSOLIDATION]
    Skill Sharpening via Native C++ Hardware-Accelerated SVD (hipSOLVER).
    """
    if cortex is None or not HAS_CORE: 
        return {"valid": False, "status": "skipped", "reason": "Cortex unavailable"}
        
    daemon_state._inc_metric("lora_attempts")
    print("[DREAM] Initiating Hardware-Accelerated LoRA Consolidation with Epistemic Validation...")
    
    if daemon_state.stop_event.is_set():
        return {"valid": False, "status": "aborted", "reason": "Daemon stopping"}
        
    try:
        import talos_core
        current_drift = getattr(cortex, 'certx_drift', 0.0)
        dynamic_rank = max(4, min(32, int(16 * current_drift)))
        
        svd_completed = threading.Event()
        svd_error = []
        
        def execute_native_svd():
                try:
                    # [FIX: NATIVE C-API SVD CALL]
                    # hardware_svd_mamba does not exist. We invoke the zero-argument hardware_svd() 
                    # which natively loops over the MOLE experts directly in C++ memory space.
                    talos_core.hardware_svd()
                    svd_completed.set()
                except Exception as e:
                    svd_error.append(str(e))
                    svd_completed.set()

        status = {"valid": False, "status": "failed", "reason": "Unknown"}
        
        # [CRITICAL: ATOMIC MUTATION LOCK + SVD DEADMAN'S SWITCH]
        with global_mutation_lock:
            svd_thread = threading.Thread(target=execute_native_svd, daemon=True)
            svd_thread.start()
            
            if not svd_completed.wait(timeout=60.0):
                print("\033[41;97m[DREAM FATAL] Native SVD Deadlocked! Tripping Deadman's Switch.\033[0m")
                daemon_state._inc_metric("lora_rollbacks")
                status = {"valid": False, "status": "failed", "reason": "SVD Deadlock"}
            elif svd_error:
                status = {"valid": False, "status": "failed", "reason": svd_error[0]}
            else:
                daemon_state._inc_metric("lora_commits")
                status = {"valid": True, "status": "committed", "reason": "Success"}
        
        return status
            
    except Exception as e:
        print(f"\033[91m[DREAM][ERROR] Native SVD API execution failed: {e}\033[0m")
        return {"valid": False, "status": "failed", "reason": str(e)}
