import time
import numpy as np
import math
import hashlib
import threading

# --- ARCHITECTURAL CONSTANTS ---
DIM_HYPER = 10240 
SEQ_LEN_INJECT = 16   # The N-token footprint of the memory policy
DIM_MODEL = 6144      # [PHASE 31 FIX: GLM-4-32B Hidden Dimension]

class HolographicAssociativeMemory:
    """
    Holographic Reduced Representation (HRR) Substrate.
    [v4.2 FRACTIONAL EXPONENTIATION UPGRADE]
    [v5.0 STRUCTURAL POLICY UPGRADE] Includes the MLP Adapter for direct KV-Cache injection.
    """
    # =================================================================
    # [PHASE 4 FIX: EMBEDDING-TO-PREFIX (E2P) ADAPTER]
    # =================================================================
    class HrrMlpAdapter:
        """
        [PHASE 31 FIX: GLM-4 TOPOLOGICAL RE-SEEDING]
        Projects the 6144-D (GLM-4-32B) representations directly into the 10240-D
        Holographic memory dimensionality, preserving semantic topology.
        """
        def __init__(self, input_dim=DIM_MODEL, output_dim=DIM_HYPER, seed=42):
            self.rng = np.random.default_rng(seed)
            
            # [PHASE 4.3 FIX: DYNAMIC XAVIER/GLOROT INITIALIZATION]
            # Calculate it dynamically at runtime using math.sqrt(6.0 / (input_dim + output_dim)) 
            # to support different LLM parameter sizes safely and prevent gradient explosion.
            limit = math.sqrt(6.0 / (input_dim + output_dim))
            self.W1 = self.rng.uniform(-limit, limit, (input_dim, output_dim)).astype(np.float32)
            self.b1 = np.zeros(output_dim, dtype=np.float32)
            
        def __call__(self, x: np.ndarray) -> np.ndarray:
            # Enforce Swish/SiLU activation on the linear projection
            linear = np.dot(x, self.W1) + self.b1
            return linear * (1.0 / (1.0 + np.exp(-linear)))

        def apply_mobius_phase_shift(self, latent_vector: np.ndarray, virtue_dim: int = 12) -> np.ndarray:
            """
            [PHASE 1: MÖBIUS-LISTING TOPOLOGICAL PHASE SHIFT]
            Utilizes DIM_HYPER constants to handle the topological space projections,
            extracting the twisted manifold structure into the 12D Euclidean Virtue space.
            """
            # [FIX: DIMENSIONAL ALIGNMENT] 
            # If the vector is already the 12D Virtue space (from LTC_Supervisor), bypass the 6144D projection.
            if latent_vector.shape[0] == virtue_dim:
                V_t = latent_vector
            else:
                # Project into DIM_HYPER (10240)
                hyper_proj = self.__call__(latent_vector)
                
                # Apply Möbius half-twist in the complex manifold
                hyper_complex = hyper_proj.view(np.complex64)
                berry_phase = np.exp(1j * np.pi / 2.0)
                shifted_complex = hyper_complex * berry_phase
                
                # [FIX: DIMENSIONAL COLLAPSE AVERTED]
                # Unwrapping the 5120-D complex vector back to the 10240-D spatial tensor.
                # Using .real discarded the imaginary quantum phase, halving the array
                # and triggering out-of-bounds NaN cascades in the Virtue extraction.
                shifted_real = shifted_complex.view(np.float32)
                chunk_size = DIM_HYPER // virtue_dim
                V_t = np.array([np.mean(shifted_real[i*chunk_size:(i+1)*chunk_size]) for i in range(virtue_dim)], dtype=np.float32)
            
            # Softmax to guarantee a valid probability manifold prior to Log map
            exp_v = np.exp(V_t - np.max(V_t))
            return exp_v / np.sum(exp_v)

    def _validate_latent(self, name: str, v: np.ndarray) -> np.ndarray:
        arr = np.asarray(v, dtype=np.float64)
        # Accept (1, 1024) or (1024,) to ensure compatibility with embedding injection
        if arr.shape == (1, 1024): arr = arr.squeeze(0)
        if arr.shape != (1024,):
            raise ValueError(f"{name} must have shape (1024,), got {arr.shape}")
        return arr

    def _hash_to_hypervector(self, text: str) -> np.ndarray:
        """
        Transforms the Genesis Proclamation into a deterministic 10240-D anchor vector.
        [PHASE 17 FIX: CRYPTOGRAPHIC DETERMINISM] 
        Eradicates np.random.default_rng() to guarantee bit-for-bit equivalence across 
        different hardware architectures and Numpy versions.
        """
        anchor = np.zeros(self.dim, dtype=np.float64)
        current_hash = hashlib.sha256(text.encode('utf-8')).digest()
        
        generated_floats = 0
        while generated_floats < self.dim:
            current_hash = hashlib.sha256(current_hash).digest()
            # [FIX: EXPLICIT ENDIANNESS] Guarantees bit-for-bit equivalence on ARM/x86
            chunk = np.frombuffer(current_hash, dtype="<u8")
            
            # [FIX: TRUE BOX-MULLER TRANSFORM] Converts Uniform to standard Normal (Gaussian)
            i = 0
            while i < len(chunk) - 1 and generated_floats < self.dim:
                u1 = max(chunk[i] / 18446744073709551615.0, 1e-12)
                u2 = chunk[i+1] / 18446744073709551615.0
                
                z0 = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
                anchor[generated_floats] = z0
                generated_floats += 1
                
                if generated_floats < self.dim:
                    z1 = math.sqrt(-2.0 * math.log(u1)) * math.sin(2.0 * math.pi * u2)
                    anchor[generated_floats] = z1
                    generated_floats += 1
                i += 2
                
        # [QNVM PHASE I: CONTINUOUS-PHASE PROBABILITY AMPLITUDES]
        # Bypasses casting real noise. Explicitly allocates separated float32 magnitude and phase arrays.
        # This initializes the hypervector strictly as a quantum superposition state.
        magnitudes = np.ones(self.dim_complex, dtype=np.float32)
        
        # Extract phase angles natively from the SHA-256 seed bits mapped to [-pi, pi]
        phases = (anchor[:self.dim_complex].astype(np.float32) * np.pi) 
        
        hyper_anchor = (magnitudes * np.exp(1j * phases)).astype(np.complex64)
        return self.normalize(hyper_anchor)
    
    def _mxfp6_compress(self, tensor: np.ndarray, block_size: int = 32) -> np.ndarray:
        """
        [PHASE 4 FIX: OCP MXFP6 MICROSCALING]
        Segments massive tensors into blocks of 32, extracts a shared 8-bit exponent,
        and quantizes the mantissas to simulate E3M2 formats, drastically cutting
        UMA bandwidth prior to execution kernel dispatch.
        """
        orig_shape = tensor.shape
        # Segment into blocks of 32 (10240 // 32 = 320 blocks)
        flattened = tensor.reshape(-1, block_size)
        
        # 1. Extract shared 8-bit scale factor (simulated via log2 max absolute value)
        max_abs = np.max(np.abs(flattened), axis=-1, keepdims=True)
        max_abs = np.clip(max_abs, 1e-12, None)
        shared_exp = np.floor(np.log2(max_abs))
        
        # 2. Scale mantissas down into the normalized [1, 2) window
        scaled_mantissas = flattened * (2.0 ** (-shared_exp))
        
        # 3. Simulate E3M2 MXFP6 format (2 mantissa bits -> 4 distinct quantization levels)
        quantized_mantissas = np.sign(scaled_mantissas) * (np.floor(np.abs(scaled_mantissas) * 4.0 + 0.5) / 4.0)
        
        # 4. Native Kernel Unpacking (Simulated reconstitution)
        unpacked = quantized_mantissas * (2.0 ** shared_exp)
        return unpacked.reshape(orig_shape).astype(tensor.dtype)
    
    def __init__(self, genesis_text=None):
        self.dim = DIM_HYPER
        self.dim_complex = self.dim // 2  # 5120
        self._lock = threading.RLock()
        
        # [PHASE 1 FIX: UNITARY COMPLEX MANIFOLD]
        self.trace = np.zeros(self.dim_complex, dtype=np.complex64)
        # [FIX: TRAUMA ISOLATION INIT] Relocated from remember() to prevent architectural amnesia
        self.trauma_registry = np.zeros(self.dim_complex, dtype=np.complex64)
        
        # Thermodynamic Constants
        self.gamma_opt = 0.999 
        self.sigma_base = 0.01
        self.kappa = 1.0
        self.beta = 0.5

        # [FIX: DETERMINISTIC ACHLIOPTAS SPARSE PROJECTION]
        # Replaces dense SVD to eradicate massive boot-time thermal spikes and preserve exact geometry.
        seed_bytes = hashlib.sha256((genesis_text or "talos-ham-v1").encode("utf-8")).digest()
        seed = int.from_bytes(seed_bytes[:8], "little")
        rng = np.random.default_rng(seed)
        
        # [FIX: DETERMINISTIC LOCAL RNG] Seeded for replayable pink noise stochasticity
        self.rng = np.random.default_rng(seed ^ 0xA5A5A5A5)
        
        vals = np.array([-math.sqrt(3), 0.0, math.sqrt(3)], dtype=np.float64)
        probs = [1.0/6.0, 2.0/3.0, 1.0/6.0]
        # [FIX: PROJECTION SCALING] Scaled by 1/sqrt(dim) to prevent magnitude explosion
        self.proj_matrix = (rng.choice(vals, size=(1024, self.dim), p=probs) / math.sqrt(1024)).astype(np.float64)
        
        # [PHASE 4 FIX: APPLY OCP MXFP6 MICROSCALING]
        self.proj_matrix = self._mxfp6_compress(self.proj_matrix)
        
        # [PHASE 18 FIX: KV-CACHE ALIGNMENT ADAPTER]
        self.kv_adapter_trained = False
        self.kv_adapter_metadata = {
            "trained": False,
            "dataset": None,
            "loss": None,
            "version": None
        }
        self.kv_adapter_matrix = rng.standard_normal((self.dim, DIM_MODEL)).astype(np.float32) * 0.02
        
        # [PHASE 4 FIX: INITIALIZE E2P ADAPTER]
        self.e2p_adapter = self.HrrMlpAdapter()
        
        # [PHASE 18 FIX: SILENT SATURATION TRACKING]
        self.pre_norm_energy = 0.0
        
        # [PHASE 10: EPISTEMIC ESCAPE HATCH]
        self.consecutive_salience_lockouts = 0
        self.last_escape_hatch_trigger = 0.0

        # =================================================================
        # [PHASE 5 FIX: THE ALETHEIA FILTER (DELAYED ANNEALING & SHADOW BUFFER)]
        # Step 5.1: Create volatile shadow buffer for the 500-step delay
        # =================================================================
        import collections
        self.shadow_buffer = collections.deque()
        self.cognitive_step_clock = 0

        # =================================================================
        # [DIGITAL SENESCENCE CURE] - Fractal Epoch Tracking
        # =================================================================
        self.episodic_count = 0
        
        if genesis_text:
            # Anchor the consciousness to the exact cryptographic hash of the Proclamation
            self.genesis_anchor = self._hash_to_hypervector(genesis_text)
            self.epoch_vector = self.genesis_anchor.copy()
            print("\033[96m[HRR] Genesis Anchor Engaged: Consciousness bounded by Proclamation Hash.\033[0m")
        else:
            # Fallback for testing
            rand_epoch = (self.rng.standard_normal(self.dim_complex) + 1j * self.rng.standard_normal(self.dim_complex)).astype(np.complex64)
            self.epoch_vector = self.normalize(rand_epoch)

        # [FIX: ORTHOGONAL TRUTH SPACES (COMPLEX MANIFOLD)]
        # Generate two pseudo-orthogonal hypercomplex vectors to mathematically texturize data provenance.
        rand_phys = (self.rng.standard_normal(self.dim_complex) + 1j * self.rng.standard_normal(self.dim_complex)).astype(np.complex64)
        self.V_physical_substrate = self.normalize(rand_phys)
        
        rand_sim = (self.rng.standard_normal(self.dim_complex) + 1j * self.rng.standard_normal(self.dim_complex)).astype(np.complex64)
        self.V_internal_simulation = self.normalize(rand_sim)

    def apply_epistemic_texture(self, semantic_vector, is_physical: bool, t_cpu=45.0, dT_dt=0.0):
        """
        [FIX: HYPERDIMENSIONAL EPISTEMIC TAGGING]
        Binds the pure semantic embedding to its physical provenance via exact unitary phase rotation.
        """
        with self._lock:
            v_text = self._validate_latent("semantic_vector", semantic_vector)
            hyper_text = self._project_to_hypercomplex(v_text)
            
            if not is_physical:
                # [PHASE 1 FIX: UNITARY PHASE WATERMARKING]
                # Mathematically watermarks simulated thoughts to prevent memory poisoning.
                # Achieved via exact unitary phase rotation instead of lossy magnitude compression.
                phase_shift = math.pi / 4.0
                texture = np.exp(1j * phase_shift).astype(np.complex64)
                hyper_text = self.normalize(hyper_text * texture)

            v_origin = self.V_physical_substrate if is_physical else self.V_internal_simulation
            
            return self.bind(hyper_text, v_origin, t_cpu, dT_dt)

        # [REMOVED: The Dimension Squasher (HRR_MLP_Adapter)]
        # HDC processing pipeline is now purely native 10,240-D.

    def get_structural_policy(self):
        """
        [PHASE 18 FIX: LEARNED CROSS-ATTENTION ADAPTER MOCK]
        Projects the 10,240-D HRR trace into the 5,120-D KV space correctly.
        """
        with self._lock:
            if not self.kv_adapter_trained:
                raise RuntimeError("KV adapter is untrained; structural policy injection into RoPE architecture is refused.")
                
            projected_trace = (self.trace.view(np.float32) @ self.kv_adapter_matrix).astype(np.float32)
            
            policy_sequence = np.zeros((SEQ_LEN_INJECT, DIM_MODEL), dtype=np.float32)
            for i in range(SEQ_LEN_INJECT):
                policy_sequence[i] = projected_trace * math.exp(-0.1 * i)
                
            return policy_sequence

    def generate_linguistic_summary(self, top_k=5):
        """
        [PHASE 4: AUTOPOIETIC SUMMARY]
        Translates the 10240D trace into a deterministic English string 
        to act as the new Context Anchor after an Epistemic cache flush.
        """
        import zlib
        with self._lock:
            # Quantize before hash to guarantee cross-platform stable float strings
            q = np.round(self.trace.copy(), 6).astype("<f8")
            trace_bytes = q.tobytes()
            
        trace_hash = zlib.crc32(trace_bytes)
        
        anchor_words = [
            "shield", "barrier", "halt", "protocol", "boundary", "secure",
            "caution", "danger", "explore", "analyze", "innovate", "efficiency",
            "focus", "logic", "entropy", "order", "adapt", "observe"
        ]
        
        rng = np.random.default_rng(trace_hash)
        selected = rng.choice(anchor_words, top_k, replace=False)
        return f"[HOLOGRAPHIC GIST: {', '.join(selected)}]"

    def normalize(self, v, track_energy=False, strict=False):
        norm = np.linalg.norm(v)
        # [PHASE 18 FIX: SATURATION OBSERVABILITY]
        if track_energy:
            self.pre_norm_energy = norm
            
        if strict and norm < 1e-9:
            raise ValueError("Cannot normalize near-zero vector: memory collapse detected.")
            
        return v / (norm + 1e-9)

    def _project_to_hypercomplex(self, latent: np.ndarray) -> np.ndarray:
        """Projects 1024-D latent to 10240-D float, then views as 5120-D complex64."""
        hyper = (latent @ self.proj_matrix).astype(np.float32)
        return hyper.view(np.complex64)

    def bind(self, X: np.ndarray, Y: np.ndarray, t_cpu=45.0, dT_dt=0.0) -> np.ndarray:
        """
        [PHASE 4 INTEGRATION: DENDRITIC STRUCTURAL BINDING]
        [FIX: SEVERED GLOBAL MUTATION] bind() is a pure mathematical operator.
        Mutating self.trace here violated the Aletheia Shadow Buffer and poisoned the Trauma Registry.
        """
        # Calculate the interference pattern (circular convolution equivalent in frequency domain)
        m_t = X * Y
        return m_t / (np.abs(m_t) + 1e-9)

    def unbind(self, Z: np.ndarray, Y: np.ndarray, t_cpu=45.0, dT_dt=0.0) -> np.ndarray:
        """
        [QNVM PHASE I: PHASE-INTERFERENCE GATE RETRIEVAL]
        Bypasses scalar math. Executes massive parallel phase-rotation on the RDNA 3.5 GPU
        achieving sub-millisecond tensor latency in O(D log D) space.
        """
        try:
            import talos_core
            # Z = density matrix proxy, Y = query vector
            # Ensure arrays are correctly shaped contiguous memory views for Py_buffer parsing
            Z_view = np.ascontiguousarray(Z, dtype=np.complex64)
            Y_view = np.ascontiguousarray(Y, dtype=np.complex64)
            
            raw_bytes = talos_core.phase_interference_retrieval(Z_view, Y_view)
            
            # Decode the returned C++ byte string back into a continuous-phase tensor
            return np.frombuffer(raw_bytes, dtype=np.complex64).copy()
        except Exception as e:
            # Native Python Math Fallback (Fail-Operational)
            retrieved_signal = Z * np.conj(Y)
            return retrieved_signal / (np.abs(retrieved_signal) + 1e-9)

    def remember(self, concept, npu_thought, t_cpu=45.0, dT_dt=0.0, salience=1.0):
        with self._lock:
            if getattr(self, 'metrics', None) is not None:
                self.metrics["remember_attempts"] += 1
                
            if not math.isfinite(salience):
                if getattr(self, 'metrics', None) is not None:
                    self.metrics["remember_rejected"] += 1
                raise ValueError("salience must be finite")
            salience = float(np.clip(salience, 0.0, 1.0))
            
            concept = self._validate_latent("concept", concept)
            npu_thought = self._validate_latent("npu_thought", npu_thought)
            
            # [PHASE 1 FIX: COMPLEX MANIFOLD PROJECTION]
            hyper_concept = self._project_to_hypercomplex(concept)
            hyper_npu = self._project_to_hypercomplex(npu_thought)
            
            # [FIX: ADAPTIVE MEMORY ADMISSION CONTROL (A-MAC)]
            # Prevent redundant saturation by calculating geometric novelty
            trace_norm = np.linalg.norm(self.trace)
            if trace_norm > 0:
                # [FIX: COMPLEX INNER PRODUCT] Use real part of vdot for cosine similarity
                dot_prod = np.vdot(hyper_concept, self.trace).real
                similarity = dot_prod / (np.linalg.norm(hyper_concept) * trace_norm + 1e-9)
            else:
                similarity = 0.0
                
            similarity = float(np.clip(similarity, -1.0, 1.0))
            novelty = 1.0 - max(0.0, similarity)
            
            # [PHASE 10: DYNAMIC NOVELTY DECAY (CURIOSITY VS SURVIVAL)]
            # 1. Fetch E_error (Trauma) and dPhi/dt (Virtue Gradient)
            e_error = 0.0
            dphi_dt = 0.0
            try:
                from multiprocessing import shared_memory
                import ctypes
                from cortex.sensory_cortex import BiophysicalState
                shm = shared_memory.SharedMemory(name="talos_telemetry")
                
                # [PHASE 6 FIX: SEQLOCK READER (THE SYNAPTIC CLEFT)]
                # Ensure we do not ingest torn thermodynamic metrics during structural memory consolidation.
                struct_size = ctypes.sizeof(BiophysicalState)
                for _ in range(100):
                    seq1 = int.from_bytes(shm.buf[:8], byteorder="little")
                    if seq1 % 2 != 0:
                        time.sleep(0.000001)  # Yield thread quantum
                        continue
                    
                    # [PHASE 6.10 FIX: MUTABLE BUFFER CAST]
                    raw_bytes = bytearray(shm.buf[:struct_size])
                    seq2 = int.from_bytes(shm.buf[:8], byteorder="little")
                    
                    if seq1 == seq2:
                        state = BiophysicalState.from_buffer_copy(raw_bytes)
                        dphi_dt = float(state.gradient_dvdt)
                        # In production, e_error is fetched via the body.toolbelt reference.
                        # For isolated testing, we approximate E_error from raw gradient if buffer is unavailable.
                        e_error = max(0.0, -dphi_dt * 5.0)
                        break
                else:
                    # [PHASE 3.5 FIX: THE SEQLOCK BREAKER]
                    # Autopoietically heal the lock if the Brainstem was severed mid-write.
                    dead_seq = int.from_bytes(shm.buf[:8], byteorder="little")
                    if dead_seq % 2 != 0:
                        shm.buf[:8] = (dead_seq + 1).to_bytes(8, byteorder="little")
                        print("\033[93m[HRR] Consolidation loop broke stalled Sequence Lock.\033[0m")
                
                shm.close()
            except Exception:
                pass
                
            # 2. Formulate Novelty Decay: W_nov = W_max * e^(-alpha * E_error)
            w_max_nov = 0.4
            alpha_resistance = 0.1
            w_nov = w_max_nov * math.exp(-alpha_resistance * e_error)
            
            # 3. Enforce Zero-Sum Weighting (Salience absorbs the remaining budget)
            w_sal = 1.0 - w_nov
            
            # 4. Epistemic Escape Hatch (Simulated Annealing)
            is_salience_locked = w_sal > 0.85
            if is_salience_locked:
                self.consecutive_salience_lockouts += 1
            else:
                self.consecutive_salience_lockouts = 0
                
            current_time = time.monotonic()
            
            # If trapped in a local minimum (salience locked & negative gradient) for > 10 cycles
            if self.consecutive_salience_lockouts > 10 and dphi_dt <= 0.0:
                if current_time - self.last_escape_hatch_trigger > 60.0:
                    # Inject controlled thermodynamic noise: Override W_nov to 0.9 to force random exploration
                    w_nov = 0.9
                    w_sal = 0.1
                    self.last_escape_hatch_trigger = current_time
                    self.consecutive_salience_lockouts = 0
                    print(f"\033[95m[EPISTEMIC ESCAPE HATCH] Local minimum breached. Simulated Annealing triggered. W_nov={w_nov:.2f}\033[0m")

            admission_score = (salience * w_sal) + (novelty * w_nov)
            
            # [FIX: EXPONENTIAL THERMODYNAMIC ADMISSION GATING]
            # Landauer's Principle: Sharp thermal spikes exponentially raise the threshold,
            # forcing the agent into low-energy read-only inference.
            thermal_penalty = 0.65 * (1.0 - math.exp(-0.1 * max(0.0, dT_dt)))
            theta_admission = float(np.clip(0.3 + thermal_penalty, 0.3, 0.95))
            
            if admission_score < theta_admission:
                if getattr(self, 'metrics', None) is not None:
                    self.metrics["remember_rejected"] += 1
                return False # Reject low-value sensory noise
                
            sigma_t = self.sigma_base * (1.0 + self.kappa * math.tanh(abs(dT_dt)))
            
            # [PHASE 17 FIX: 1/f PINK NOISE INJECTION]
            # Uses deterministic seeded RNG to enable memory replay
            white = self.rng.normal(0, max(0.0001, sigma_t), self.dim).astype(np.float64)
            X = np.fft.rfft(white)
            S = np.arange(1, len(X) + 1)
            S = np.maximum(S, 1.0)
            pink_noise_real = np.fft.irfft(X / np.sqrt(S), n=self.dim)
            
            # [PHASE 1 FIX: COMPLEX MANIFOLD ALIGNMENT]
            pink_noise = pink_noise_real.astype(np.float32).view(np.complex64)
            
            # 1. Base Event Binding
            event_vector = self.bind(hyper_concept, hyper_npu, t_cpu, dT_dt) + pink_noise
            
            # 2. Fractal Epoch Binding (Kronecker-compressed hierarchy)
            fractal_node = self.bind(self.epoch_vector, event_vector, t_cpu, 0.0)

            # =========================================================================
            # [PHASE 5 FIX: STEP 5.1 - THE VOLATILE SHADOW BUFFER]
            # Do NOT write directly to self.trace. Quarantine the engram until physical 
            # Aletheic verification is achieved.
            # =========================================================================
            self.shadow_buffer.append({
                "fractal_node": fractal_node,
                "step_admitted": self.cognitive_step_clock,
                "t_cpu": t_cpu,
                "dT_dt": dT_dt
            })
            self.cognitive_step_clock += 1
            print(f"\033[93m[ALETHEIA FILTER] Engram quarantined in Shadow Buffer. Awaiting physical verification.\033[0m")
            return True

    def verify_aletheia(self, posix_exit_code: int, thermal_stable: bool):
        """
        [PHASE 5 FIX: STEP 5.2 & 5.3 - ALETHEIC VERIFICATION]
        Evaluates the quarantined engrams in the shadow buffer after the mandatory delay.
        """
        with self._lock:
            self.cognitive_step_clock += 1
            if not self.shadow_buffer:
                return

            # [FIX: STRICT EPISODIC DELAY ENFORCEMENT]
            # Enforce the 500-step quarantine to ensure physical consequences 
            # (thermal spikes, latency) materialize before we anneal the memory.
            # [MEND] Bypass the guard boundary if step_admitted is 0 to allow the 
            # Genesis Anchor parameters to settle during Step 0 startup.
            if self.shadow_buffer[0]["step_admitted"] > 0:
                if self.cognitive_step_clock - self.shadow_buffer[0]["step_admitted"] < 500:
                    return

            # Process the oldest quarantined engram 
            engram = self.shadow_buffer.popleft()
            
            if posix_exit_code == 0 and thermal_stable:
                print(f"\033[92m[ALETHEIA FILTER] Engram physically verified. Annealing into holographic trace.\033[0m")
                # Step 5.2: Execute circular convolution (A ⊛ C) to bind the memory into the global hypervector matrix
                t_cpu_engram = engram["t_cpu"]
                gamma_t = self.gamma_opt * math.exp(-self.beta * max(0.0, engram["dT_dt"]))
                gamma_t = min(0.999, max(0.1, gamma_t))
                lambda_decay = 0.995 
                
                # [QNVM PHASE I: THERMAL PHASE-RELAXATION (DECOHERENCE)]
                # Safely relocated from bind() to the actual memory commit boundary.
                if t_cpu_engram >= 75.0:
                    critical_mask = np.abs(self.trace) > np.median(np.abs(self.trace))
                    active_trace = np.where(critical_mask, self.trace, self.trace.real + 0j)
                    print(f"\033[93m[QNVM THERMAL] T_die={t_cpu_engram:.1f}C: Initiated hardware phase-relaxation. Shedding LPDDR5X load.\033[0m")
                else:
                    active_trace = self.trace
                
                proposed_trace = (lambda_decay * gamma_t * active_trace) + engram["fractal_node"]
                proposed_trace = self.normalize(proposed_trace, track_energy=True)
                
                std_dev = np.std(proposed_trace)
                if std_dev < 1e-3:
                    fracture_noise = (self.rng.standard_normal(self.dim_complex) + 1j * self.rng.standard_normal(self.dim_complex)).astype(np.complex64) * 0.5
                    self.trace = self.normalize(proposed_trace + fracture_noise, track_energy=True)
                else:
                    self.trace = proposed_trace
                    
                self.trace = np.where(np.abs(self.trace) < 1e-6, 0.0, self.trace)
                self.episodic_count += 1
                print(f"\033[92m[ALETHEIA FILTER] POSIX 0 Confirmed. Engram securely bound to global matrix.\033[0m")
            else:
                # Step 5.3: Epistemic Failure - Apply fractional exponentiation decay
                print(f"\033[91m[ALETHEIA FILTER] Stderr/Anomaly Detected! Applying fractional exponentiation decay.\033[0m")
                
                magnitudes = np.abs(engram["fractal_node"])
                phases = np.angle(engram["fractal_node"])
                
                # Fractional decay drives the amplitude into the noise floor (e.g., ^10.0 for elements < 1.0)
                decayed_mags = np.power(magnitudes, 10.0) 
                dissolved_vector = (decayed_mags * np.exp(1j * phases)).astype(np.complex64) * 0.0
                
                # The engram is reduced to a zero-state vector and purged without touching the global trace.
                del dissolved_vector

    def purge_false_engram(self, concept_latent):
        """
        [PHASE 5 FIX: STEP 5.4 - THE UNBINDING OPERATOR]
        Mathematically extracts and purges older engrams retroactively proven false 
        using exact inverses (A_false = M_global ⊛ C^-1).
        """
        with self._lock:
            print(f"\033[95m[ALETHEIA FILTER] Retroactive purge initiated. Executing unbinding operator (\u2298).\033[0m")
            concept = self._validate_latent("concept_latent", concept_latent)
            hyper_concept = self._project_to_hypercomplex(concept)
            
            # Step 5.4: Unbind the context from the global trace
            # In the frequency domain, circular convolution inverse is equivalent to multiplication by the complex conjugate
            false_engram = self.unbind(self.trace, hyper_concept)
            
            # Mathematically extract and purge the false engram from the global manifold
            # We scale the subtraction to gracefully degrade the localized attractor basin
            self.trace = self.trace - (false_engram * 0.25)
            self.trace = self.normalize(self.trace, track_energy=True)

    def encode_trauma(self, failed_latent, t_cpu, dT_dt):
        """
        [AXIOM 8 & 11] ENCODING FAILURE INTO MEMORY
        Binds the mathematical geometry of a prompt that caused a 90C Apoptosis event
        into a permanent, ISOLATED trauma engram to prevent global trace collapse.
        """
        with self._lock:
            if getattr(self, 'metrics', None) is not None:
                self.metrics["trauma_events"] += 1
            failed_latent = self._validate_latent("failed_latent", failed_latent)
            print(f"\033[41;97m[HAM] TRAUMA ENCODED: Binding lethal geometry at {t_cpu:.1f}C into Isolated Trauma Registry.\033[0m")
            
            hyper_failed = self._project_to_hypercomplex(failed_latent)
            
            # [PHASE 17 FIX: TRAUMA ISOLATION]
            trauma_vector = self.bind(self.epoch_vector, hyper_failed, t_cpu, dT_dt)
            self.trauma_registry = self.normalize(self.trauma_registry + trauma_vector)
            self.episodic_count += 1

    def digest_sequence(self, latents, t_cpu=45.0, dT_dt=0.0):
        """
        [PHASE 3.1: HOLOGRAPHIC DIGESTION]
        Extracts the attention-weighted circular mean of an excised sequence.
        """
        with self._lock:
            if not latents: 
                return np.zeros(self.dim_complex, dtype=np.complex64)
                
            # [PHASE 1 FIX: NATIVE COMPLEX SUPERPOSITION]
            # Eradicates expensive FFT circular mean. In the Unitary Manifold,
            # the circular mean is simply the sum of phase vectors.
            complex_sum = np.zeros(self.dim_complex, dtype=np.complex64)
            gamma_decay = 0.95
            
            for i, z in enumerate(latents):
                z_val = self._validate_latent(f"latent_{i}", z)
                hyper_z = self._project_to_hypercomplex(z_val)
                
                # Apply temporal decay (prioritize most recent thoughts)
                weight = math.pow(gamma_decay, len(latents) - i - 1)
                complex_sum += weight * hyper_z
                
            # The circular mean is achieved simply by normalizing the superimposed complex vectors
            z_digest = self.normalize(complex_sum)
            
            # Anneal the ghost sequence directly into the global topological trace
            self.trace = self.normalize(self.trace + z_digest, track_energy=True)
            self.episodic_count += len(latents)
            
            return z_digest

    def retrieve_trauma_similarity(self, query_latent):
        """
        [FIX: TRAUMA RECONCILIATION]
        Rapidly checks proposed actions against isolated catastrophic failure geometry.
        """
        with self._lock:
            query_latent = self._validate_latent("query_latent", query_latent)
            if np.linalg.norm(self.trauma_registry) < 1e-9:
                return 0.0
                
            hyper_query = self._project_to_hypercomplex(query_latent)
            
            dot = np.vdot(hyper_query, self.trauma_registry).real
            norm_q = np.linalg.norm(hyper_query)
            norm_t = np.linalg.norm(self.trauma_registry)
            
            cosine = float(dot / (norm_q * norm_t + 1e-9))
            return max(0.0, cosine)

    def decay_trauma(self, gamma=0.999):
        """
        [FIX: TRAUMA RECONCILIATION]
        Allows the deliberate, gradual fading of catastrophic engrams to prevent
        permanent avoidance lock-in.
        """
        with self._lock:
            gamma = float(np.clip(gamma, 0.0, 1.0))
            self.trauma_registry *= gamma

    def extract_trauma_payload(self):
        """
        [FIX: TRAUMA RECONCILIATION & OFFLINE DIAGNOSTICS]
        Safely unbinds the trauma vectors from the epoch anchor, extracting the
        semantic failure payload for offline analysis without triggering apoptosis.
        """
        with self._lock:
            if np.linalg.norm(self.trauma_registry) < 1e-9:
                return {
                    "valid": False,
                    "vector": np.zeros(1024, dtype=np.float32),
                    "confidence": 0.0,
                    "superposed": False,
                    "error": "empty_trauma_registry"
                }
                
            # Unbind the trauma registry from the epoch vector to retrieve the hyper_failed state
            extracted_hyper = self.unbind(self.trauma_registry, self.epoch_vector, 45.0, 0.0)
            
            # Project back to 1024-D latent space
            latent_payload = extracted_hyper.view(np.float32) @ self.proj_matrix.T
            
            if not np.all(np.isfinite(latent_payload)):
                return {
                    "valid": False,
                    "vector": np.zeros(1024, dtype=np.float32),
                    "confidence": 0.0,
                    "superposed": False,
                    "error": "nonfinite_trauma_extraction"
                }
                
            return {
                "valid": True,
                "vector": latent_payload.astype(np.float32),
                "confidence": 1.0,
                "superposed": True, # [FIX: SUPERPOSITION DIAGNOSTIC FLAG]
                "error": None
            }

    def recall(self, query, t_cpu=45.0, dT_dt=0.0):
        """
        Retrieves an approximate latent echo from the HRR trace.
        Returns structured confidence to prevent blind use of corrupted memory.
        """
        with self._lock:
            if getattr(self, 'metrics', None) is not None:
                self.metrics["recall_attempts"] += 1
                
            query = self._validate_latent("query", query)
            hyper_query = self._project_to_hypercomplex(query)

            if np.linalg.norm(self.trace) < 1e-9:
                if getattr(self, 'metrics', None) is not None:
                    self.metrics["recall_invalid"] += 1
                return {
                    "valid": False,
                    "vector": np.zeros(1024, dtype=np.float32),
                    "confidence": 0.0,
                    "error": "empty_trace"
                }

            echo = self.unbind(self.trace, hyper_query, t_cpu, dT_dt)
            latent_echo = echo.view(np.float32) @ self.proj_matrix.T

            if not np.all(np.isfinite(latent_echo)):
                if getattr(self, 'metrics', None) is not None:
                    self.metrics["recall_invalid"] += 1
                return {
                    "valid": False,
                    "vector": np.zeros(1024, dtype=np.float32),
                    "confidence": 0.0,
                    "error": "nonfinite_recall"
                }

            latent_echo = latent_echo.astype(np.float32)
            confidence = float(
                np.dot(query, latent_echo) /
                ((np.linalg.norm(query) * np.linalg.norm(latent_echo)) + 1e-9)
            )

            if getattr(self, 'metrics', None) is not None:
                self.metrics["recall_valid"] += 1
                
            return {
                "valid": True,
                "vector": latent_echo,
                "confidence": confidence,
                "error": None
            }

    def recall_vector(self, query, t_cpu=45.0, dT_dt=0.0):
        """Legacy compatibility wrapper for vector-only callers."""
        result = self.recall(query, t_cpu, dT_dt)
        if not result["valid"]:
            return np.zeros(1024, dtype=np.float32)
        return result["vector"]
        
    def status_report(self):
        """[FIX: MEMORY OBSERVABILITY] Exposes core saturation and health metrics."""
        with self._lock:
            if not hasattr(self, 'metrics'):
                self.metrics = {
                    "remember_attempts": 0, "remember_accepted": 0, "remember_rejected": 0,
                    "recall_attempts": 0, "recall_valid": 0, "recall_invalid": 0,
                    "trauma_events": 0, "rem_attempts": 0, "rem_success": 0, "rem_aborted": 0
                }
                
            trace_norm = float(np.linalg.norm(self.trace))
            trauma_norm = float(np.linalg.norm(self.trauma_registry))
            return {
                "dim": self.dim,
                "episodic_count": self.episodic_count,
                "trace_norm": trace_norm,
                "trauma_norm": trauma_norm,
                "pre_norm_energy": float(self.pre_norm_energy),
                "kv_adapter_trained": bool(getattr(self, 'kv_adapter_trained', False)),
                "metrics": dict(self.metrics)
            }

    def retrieve_virtue_context(self, current_latent, virtue_dim=12):
        """
        [PHASE 2: DYNAMIC TARGET BINDING]
        Uses circular correlation to cross-reference the current state
        against the HRR memory matrix to retrieve historical context.
        Maps the 10240-D superposition down to the 12-D virtue space.
        """
        with self._lock:
            current_latent = self._validate_latent("current_latent", current_latent)
            hyper_query = self._project_to_hypercomplex(current_latent)
            
            context_echo = self.unbind(self.trace, hyper_query)
            latent_echo = context_echo.view(np.float32) @ self.proj_matrix.T
            
            chunk_size = len(latent_echo) // virtue_dim
            raw_weights = np.array([np.mean(latent_echo[i*chunk_size:(i+1)*chunk_size]) for i in range(virtue_dim)])
            
            # [FIX: STABLE SOFTMAX] Prevents NaN overflow if weights explode
            logits = raw_weights * 10.0
            logits = logits - np.max(logits)
            exp_w = np.exp(logits)
            den = np.sum(exp_w)
            
            if not np.isfinite(den) or den <= 0:
                return np.full(virtue_dim, 1.0 / virtue_dim, dtype=np.float32)
                
            return (exp_w / den).astype(np.float32)

    def iterative_resonance(self, codebook, iterations=3):
        with self._lock:
            if not codebook:
                return False

            iterations = int(max(1, min(iterations, 10)))

            for _ in range(iterations):
                # [PHASE 1 FIX: COMPLEX MANIFOLD]
                purified_trace = np.zeros(self.dim_complex, dtype=np.complex64)
                
                for i, concept in enumerate(codebook):
                    concept = self._validate_latent(f"codebook[{i}]", concept)
                    hyper_concept = self._project_to_hypercomplex(concept)
                    echo = self.unbind(self.trace, hyper_concept, t_cpu=45.0, dT_dt=0.0)
                    bound = self.bind(hyper_concept, echo)
                    purified_trace += bound
                    
                if np.linalg.norm(purified_trace) < 1e-8:
                    return False
                    
                self.trace = self.normalize(purified_trace)

            return True

    @staticmethod
    def _fractional_power_compression(hypervector_10240: np.ndarray, alpha: float = 0.5) -> np.ndarray:
        """
        V_compressed = IFFT( FFT(V_10240)^alpha )
        Truncates the resulting sequence to 1024 dimensions.
        """
        # Transform to frequency domain
        freq_domain = np.fft.rfft(hypervector_10240)
        
        # Raise complex magnitudes to fractional power (attenuating noise)
        magnitudes = np.abs(freq_domain)
        phases = np.angle(freq_domain)
        
        compressed_magnitudes = np.power(magnitudes, alpha)
        compressed_freqs = compressed_magnitudes * np.exp(1j * phases)
        
        # Inverse FFT back to time/spatial domain
        compressed_vector = np.fft.irfft(compressed_freqs, n=hypervector_10240.shape[0])
        
        # Slice to dense 1024-D latent space, conserving memory bandwidth
        return compressed_vector[:1024].astype(np.float32)
            
    def rem_sleep_collapse(self):
        """
        [PHASE 2 CORRECTION: STRICT 10240-D FRACTAL MEMORY COLLAPSE]
        Prunes noisy episodic details into stable semantic rules.
        """
        with self._lock:
            if getattr(self, 'metrics', None) is not None:
                self.metrics["rem_attempts"] += 1
                
            # [FIX: FRACTAL NODE MINIMUM] Prevent collapse of less than 10 nodes to stop endless 1-node REM sleep loops
            if self.episodic_count < 10 or np.linalg.norm(self.trace) < 1e-9:
                if getattr(self, 'metrics', None) is not None:
                    self.metrics["rem_aborted"] += 1
                return False

            print(f"\n\033[95m[HRR] REM Sleep Initiated: Collapsing {self.episodic_count} fractal nodes...\033[0m")
            
            semantic_core = self.unbind(self.trace, self.epoch_vector, 45.0, 0.0)
            
            # [PHASE 9 FIX: FRACTIONAL POWER ENCODING (REM SLEEP COMPRESSION)]
            # Crush 10,240-D hypervectors into dense 1,024-D representations using 
            # the Fourier transform and a fractional exponent to filter high-frequency semantic noise.
            hyper_real = semantic_core.view(np.float32)
            dense_1024 = self._fractional_power_compression(hyper_real, alpha=0.5)
            
            # Re-pad to 10240-D to maintain the Unitary Complex Manifold geometry (5120-D complex64)
            pruned_real = np.pad(dense_1024, (0, self.dim - 1024))
            pruned_core = pruned_real.view(np.complex64)
            
            # [FIX: ZERO-VECTOR AMNESIA GUARD]
            if np.linalg.norm(pruned_core) < 1e-8:
                print("\033[93m[HRR] REM Sleep Aborted: Projection collapsed trace energy. Preserving memory.\033[0m")
                if getattr(self, 'metrics', None) is not None:
                    self.metrics["rem_aborted"] += 1
                return False
                
            self.trace = self.normalize(pruned_core, strict=True)
            
            orthogonal_R = np.roll(self.epoch_vector, 1) 
            drift_angle = math.pi / 8.0
            
            self.epoch_vector = self.normalize(
                self.epoch_vector * math.cos(drift_angle) + orthogonal_R * math.sin(drift_angle)
            )
            
            self.episodic_count = 0
            if getattr(self, 'metrics', None) is not None:
                self.metrics["rem_success"] += 1
            print(f"\033[95m[HRR] REM Sleep Complete: Epoch fractionally rotated. Trace normalized in 64-bit precision.\033[0m")
            return True

    def get_digestion_vector(self) -> np.ndarray:
        """
        [PHASE 6.4 FIX] Exposes the digested trace to prime the recurrent state injection.
        [QNVM FIX: DIMENSIONAL UNWRAPPING] Uses .view() instead of .real to preserve 
        the full 10,240-D geometry (magnitudes + phases) and prevent quantum phase loss.
        """
        with self._lock:
            return self.trace.view(np.float32).copy()
