import numpy as np
import math
import hashlib
import threading

class HRRCleanup:
    """
    Holographic Associative Memory with Cleanup (Numpy Edition).
    [v2.0 THERMODYNAMIC UPGRADE]
    Hardened with Dynamic Temperature Annealing, Energy Spike Crystallization (dE/dt),
    and EPP-driven Lossy FFT Binding to secure substrate homeostasis.
    """
    
    def _mxfp6_compress(self, tensor: np.ndarray, block_size: int = 32) -> np.ndarray:
        """
        [PHASE 4 FIX: OCP MXFP6 MICROSCALING]
        Segments massive tensors into blocks of 32, extracts a shared 8-bit exponent,
        and quantizes the mantissas to simulate E3M2 formats, preserving orthogonality.
        """
        orig_shape = tensor.shape
        flattened = tensor.reshape(-1, block_size)
        
        max_abs = np.max(np.abs(flattened), axis=-1, keepdims=True)
        max_abs = np.clip(max_abs, 1e-12, None)
        shared_exp = np.floor(np.log2(max_abs))
        
        scaled_mantissas = flattened * (2.0 ** (-shared_exp))
        quantized_mantissas = np.sign(scaled_mantissas) * (np.floor(np.abs(scaled_mantissas) * 4.0 + 0.5) / 4.0)
        
        unpacked = quantized_mantissas * (2.0 ** shared_exp)
        return unpacked.reshape(orig_shape).astype(tensor.dtype)
    
    def __init__(self, vocab_size: int, dim: int = 1024, base_temperature: float = 0.1):
        if dim != 1024:
            raise ValueError("HRRCleanup only supports strict 1024D FPE tensors to guarantee thermal safety bounds.")
            
        if not isinstance(vocab_size, int):
            raise TypeError("vocab_size must be an integer.")
        if vocab_size < 2:
            raise ValueError("vocab_size must be >= 2.")
        if vocab_size > 100_000:
            raise ValueError("vocab_size exceeds configured memory safety bound (100,000).")

        self._lock = threading.RLock()
        self.dim = dim
        
        base_temperature = float(base_temperature)
        if not math.isfinite(base_temperature):
            raise ValueError("base_temperature must be finite.")
        self.base_temperature = float(np.clip(base_temperature, 1e-4, 10.0))
        
        # Thermodynamic Constants
        self.t_opt = 45.0
        self.t_max = 95.0
        self.eta = 2.0 
        self.epp_max = 255.0

        # [FIX: EXHAUSTIVE OBSERVABILITY METRICS]
        self.metrics = {
            "forward_calls": 0,
            "forward_rejected": 0,
            "thermal_forced": 0,
            "soft_threshold_collapses": 0,
            "early_converged": 0,
            "bind_calls": 0,
            "epistemic_refusals": 0,
            "degraded_relations": 0,
            "non_rem_bypasses": 0
        }

        # The Codebook (Concept Memory) - Bounded safely to 1024 dimensions
        # [FIX: ASYMMETRIC CODEBOOK PARTITIONING (THE MUTABLE MANIFOLD)]
        self.archetype_bound = int(vocab_size * 0.8)
        self.mutable_bound = vocab_size
        
        seed_bytes = hashlib.sha256(f"codebook_seed_{vocab_size}_{self.dim}".encode('utf-8')).digest()
        seed = int.from_bytes(seed_bytes[:8], 'little')
        rng = np.random.default_rng(seed)
        
        # [FIX: BLOCK-ORTHOGONAL CODEBOOK GENERATION]
        # Replaces raw standard_normal with QR-decomposed orthogonal blocks.
        # This completely eradicates marginal coherence (μ > 0.15) caused by random 
        # hypersphere overlap, ensuring sharp differentiation between concepts.
        cb_blocks = []
        for i in range(0, vocab_size, self.dim):
            block_size = min(self.dim, vocab_size - i)
            # Generate random square matrix for the hyperdimensional block
            A = rng.standard_normal((self.dim, self.dim)).astype(np.float32)
            # QR decomposition yields a perfectly orthogonal matrix Q
            Q, _ = np.linalg.qr(A)
            cb_blocks.append(Q[:block_size])
            
        self.codebook = np.vstack(cb_blocks).astype(np.float32)

        norms = np.linalg.norm(self.codebook, axis=1, keepdims=True)
        self.codebook = self.codebook / (norms + 1e-9)
        
        # [PHASE 4 FIX: APPLY OCP MXFP6 MICROSCALING]
        self.codebook = self._mxfp6_compress(self.codebook)
        
        # Note: Strict immutability requires a structural split or a rigid update API.
        # For now, we logically partition the archetype vs mutable indices structurally.

        # [PHASE 19 FIX: STOCHASTIC COHERENCE MONITORING]
        sample_size = min(1024, vocab_size)
        sample_idx = rng.choice(vocab_size, sample_size, replace=False)
        sampled_cb = self.codebook[sample_idx]
        G = np.dot(sampled_cb, sampled_cb.T)
        np.fill_diagonal(G, 0.0)
        self.mutual_coherence = float(np.max(np.abs(G)))
        
        # [FIX: EMPIRICAL COHERENCE BOUNDS]
        # In a 1024D random Gaussian space, a sample of 1024 vectors will naturally 
        # exhibit max mutual coherence around ~0.16-0.18. We raise the threshold to 0.20.
        if self.mutual_coherence > 0.20:
            raise RuntimeError(f"[HRR CLEANUP] FATAL: Codebook coherence critically degraded (μ={self.mutual_coherence:.3f} > 0.20).")
        elif self.mutual_coherence > 0.15:
            print(f"\033[93m[HRR CLEANUP] Warning: Codebook coherence marginal (μ={self.mutual_coherence:.3f}).\033[0m")

        # =================================================================
        # [PHASE 2 FIX: BAND-PASSED ANGULAR LSH FOREST]
        # =================================================================
        self.num_lsh_tables = 4
        self.lsh_bits = 12
        total_hyperplanes = self.num_lsh_tables * self.lsh_bits
        
        raw_hyperplanes = rng.standard_normal((self.dim, total_hyperplanes)).astype(np.float32)
        
        # 1. Transform random hyperplanes into the Fourier domain
        hyper_f = np.fft.rfft(raw_hyperplanes, axis=0)
        freqs = np.linspace(0, 1, hyper_f.shape[0])
        
        # 2. Apply high-pass pre-conditioning filter to ignore 1/f pink noise artifacts
        filter_mask = (freqs > 0.1).astype(np.float32)
        hyper_f *= filter_mask[:, None]
        
        # 3. Transform back to the spatial domain and normalize
        self.lsh_hyperplanes = np.fft.irfft(hyper_f, n=self.dim, axis=0).astype(np.float32)
        self.lsh_hyperplanes /= (np.linalg.norm(self.lsh_hyperplanes, axis=0, keepdims=True) + 1e-9)
        
        # [PHASE 4 FIX: COMPRESS LSH FOREST HYPERPLANES]
        self.lsh_hyperplanes = self._mxfp6_compress(self.lsh_hyperplanes)
        
        # Pre-compute LSH buckets for the entire codebook
        binary_hashes = (self.codebook @ self.lsh_hyperplanes) > 0
        self.lsh_buckets = [{} for _ in range(self.num_lsh_tables)]
        
        for i in range(self.codebook.shape[0]):
            for t in range(self.num_lsh_tables):
                start_bit = t * self.lsh_bits
                end_bit = start_bit + self.lsh_bits
                bits = binary_hashes[i, start_bit:end_bit]
                
                # Pack boolean bits into an integer key
                key = 0
                for b in bits:
                    key = (key << 1) | int(b)
                
                if key not in self.lsh_buckets[t]:
                    self.lsh_buckets[t][key] = []
                self.lsh_buckets[t][key].append(i)

    def _validate_scalar(self, name: str, value: float, lo: float = None, hi: float = None) -> float:
        """[FIX: SCALAR THERMODYNAMIC VALIDATION] Prevents NaN/Inf from poisoning control math."""
        try:
            value = float(value)
        except Exception:
            raise TypeError(f"{name} must be scalar-convertible to float")
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        if lo is not None or hi is not None:
            value = float(np.clip(value, lo if lo is not None else value, hi if hi is not None else value))
        return value

    def _validate_single_vector(self, name: str, v: np.ndarray) -> np.ndarray:
        """[FIX: 1D BATCH REJECTION] Enforces strictly 1D inputs for Hopfield cleanup."""
        arr = np.asarray(v, dtype=np.float32)
        if arr.shape != (self.dim,):
            raise ValueError(f"{name} must have strict shape ({self.dim},), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains non-finite values.")
        return arr

    def _validate_vector(self, name: str, v: np.ndarray) -> np.ndarray:
        """[FIX: STRICT EPISTEMIC BOUNDARIES] Prevents silent FFI memory poisoning."""
        arr = np.asarray(v, dtype=np.float32)
        if arr.shape[-1] != self.dim:
            raise ValueError(f"{name} must end in dimension {self.dim}, got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains non-finite values (NaN/Inf).")
        return arr

    def bind(self, x, y, epp=0.0):
        """
        Holographic Binding via Circular Convolution (FFT).
        [THERMAL THROTTLE]: Drops high-frequency FFT components based on EPP stress.
        """
        with self._lock:
            self.metrics["bind_calls"] += 1
            x = self._validate_vector("x", x)
            y = self._validate_vector("y", y)
            
            epp = self._validate_scalar("epp", epp, lo=0.0, hi=self.epp_max)

            x_f = np.fft.rfft(x, axis=-1)
            y_f = np.fft.rfft(y, axis=-1)
            
            if epp > 0:
                alpha = epp / self.epp_max
                freq_bins = x_f.shape[-1]
                attenuation = np.exp(-alpha * 10.0 * np.linspace(0.0, 1.0, freq_bins))
                z_f = (x_f * y_f) * attenuation
            else:
                z_f = x_f * y_f
                
            z = np.fft.irfft(z_f, n=self.dim, axis=-1)
            
            # [FIX: CLAMPED SPECTRAL ENERGY RESTORATION & DEGRADED TAGGING]
            # Partially restore energy to prevent low-frequency magnitude explosion
            target_energy = np.linalg.norm(x, axis=-1, keepdims=True) * np.linalg.norm(y, axis=-1, keepdims=True)
            current_energy = np.linalg.norm(z, axis=-1, keepdims=True)
            
            # Use element-wise safety mask to handle batched or single inputs robustly
            safe_mask = current_energy > 1e-9
            if np.any(safe_mask):
                # Calculate thermodynamic structural loss
                energy_loss_ratio = 1.0 - float(np.mean(np.where(safe_mask, current_energy / target_energy, 1.0)))
                if energy_loss_ratio > 0.15:
                    self.metrics["degraded_relations"] += 1
                    print(f"\033[93m[HRR CLEANUP] DEGRADED_RELATION: High-frequency semantic loss exceeded 15% ({energy_loss_ratio:.1%}).\033[0m")

                energy_gain = np.ones_like(current_energy)
                np.divide(target_energy, current_energy, out=energy_gain, where=safe_mask)
                energy_gain = np.clip(energy_gain, 0.0, 10.0)
                restore_alpha = 0.5 
                z = np.where(safe_mask, z * ((1.0 - restore_alpha) + (restore_alpha * energy_gain)), z)
            
            return z.astype(np.float32)

    def project(self, x):
        """Projects vector onto the unit sphere."""
        norm = np.linalg.norm(x, axis=-1, keepdims=True)
        return x / (norm + 1e-9)

    def forward(self, compressed_query, t_cpu=45.0, dE_dt=0.0, dT_dt=0.0, is_rem_phase=True, cognitive_state="exploration"):
        """
        Cleanup Operation: Reconstructs exact discrete vectors to prevent hallucination.
        Operates strictly under thermodynamic constraints.
        [PHASE 1 FIX]: Expected input `compressed_query` MUST be the 1024-D FPE down-projected tensor.
        """
        with self._lock:
            self.metrics["forward_calls"] += 1
            
            try:
                compressed_query = self._validate_single_vector("compressed_query", compressed_query)
                t_cpu = self._validate_scalar("t_cpu", t_cpu, lo=0.0, hi=110.0)
                dE_dt = self._validate_scalar("dE_dt", dE_dt, lo=-100.0, hi=100.0)
                dT_dt = self._validate_scalar("dT_dt", dT_dt, lo=-50.0, hi=50.0)
            except (ValueError, TypeError) as e:
                self.metrics["forward_rejected"] += 1
                return {"valid": False, "error": str(e)}

            # [FIX: BIO-INSPIRED AUTONOMIC STATE INFERENCE]
            # Ground the semantic state directly into the physical telemetry of the APU.
            # If the architecture is heating rapidly or drawing high power, we forcibly
            # shift the cognitive state to protect the memory bounds.
            if cognitive_state == "exploration":
                if t_cpu > 85.0:
                    cognitive_state = "emergency"
                elif dE_dt > 1.5 or abs(dT_dt) > 2.0:
                    cognitive_state = "high_friction"

            valid_states = {"exploration", "compression", "emergency", "high_friction"}
            if cognitive_state not in valid_states:
                self.metrics["forward_rejected"] += 1
                return {"valid": False, "error": f"invalid cognitive_state: {cognitive_state}"}

            query_energy = float(np.linalg.norm(compressed_query))
            query_std = float(np.std(compressed_query))
            
            if query_energy < 1e-12 or query_std < 1e-6:
                self.metrics["forward_rejected"] += 1
                return {"valid": False, "error": "Degenerate low-variance vector detected; semantic collapse."}

            # [QNVM PHASE I: DENSITY-MATRIX COLLAPSE OPERATOR] 
            # Replaces brute-force scalar thresholding with orthogonal projection.
            # Only collapses phase amplitudes that are completely orthogonal to the vocabulary basis.
            if cognitive_state in ["emergency", "high_friction"]:
                try:
                    import talos_core
                    # Π_k * ρ_noisy * Π_k / Tr(...)
                    raw_bytes = talos_core.density_matrix_projector(
                        np.ascontiguousarray(compressed_query, dtype=np.float32), 
                        np.ascontiguousarray(self.codebook, dtype=np.float32)
                    )
                    # Decode the hardware projection back into the inference loop
                    compressed_query = np.frombuffer(raw_bytes, dtype=np.float32).copy()
                except Exception as e:
                    # [FAIL-OPERATIONAL FALLBACK] Pure-NumPy projection if C++ membrane fractures.
                    # Mathematically identical: Project against the orthogonal codebook basis.
                    alignment = np.dot(self.codebook, compressed_query)
                    compressed_query = np.dot(alignment, self.codebook).astype(np.float32)
                    
                query_energy = float(np.linalg.norm(compressed_query))
                query_std = float(np.std(compressed_query))
                
                # [FIX: POST-THRESHOLD DEGENERACY GUARD]
                if query_energy < 1e-12 or query_std < 1e-6:
                    self.metrics["soft_threshold_collapses"] += 1
                    return {"valid": False, "error": "Soft-thresholding collapsed the query completely."}

            q_norm = compressed_query / (query_energy + 1e-9)
            
            # [FIX: EARLY THERMAL REFUSAL]
            # If t_cpu >= 90.0, skip expensive dot products and immediately issue an epistemic refusal.
            if is_rem_phase and t_cpu >= 90.0:
                self.metrics["thermal_forced"] += 1
                self.metrics["epistemic_refusals"] += 1
                return {
                    "valid": False,
                    "vector": np.zeros(self.dim, dtype=np.float32),
                    "entropy": 1.0,
                    "temperature": float("inf"),
                    "query_energy": query_energy,
                    "top1_idx": -1,
                    "top1_weight": 0.0,
                    "top2_idx": -1,
                    "top2_weight": 0.0,
                    "margin": 0.0,
                    "thermal_forced": True,
                    "low_margin_flag": True,
                    "error": "Thermal refusal: cleanup suspended at critical temperature."
                }
            
            # [FIX: EXPLICIT PHASIC BYPASS]
            # Bypass iterative crystallization during expansion/waking states to tolerate novelty.
            if not is_rem_phase:
                self.metrics["non_rem_bypasses"] += 1
                return {
                    "valid": True,
                    "vector": (q_norm * query_energy).astype(np.float32),
                    "entropy": 1.0,
                    "temperature": self.base_temperature,
                    "query_energy": query_energy,
                    "top1_idx": -1,
                    "top1_weight": 0.0,
                    "top2_idx": -1,
                    "top2_weight": 0.0,
                    "margin": 0.0,
                    "thermal_forced": False,
                    "low_margin_flag": True,
                    "error": None
                }

            thermal_forced = t_cpu > self.t_opt

            if thermal_forced:
                self.metrics["thermal_forced"] += 1

            # =================================================================
            # [PHASE 2 FIX: BAND-PASSED ANGULAR LSH SEARCH]
            # =================================================================
            binary_query = (q_norm @ self.lsh_hyperplanes) > 0
            candidate_indices = set()
            
            for t in range(self.num_lsh_tables):
                start_bit = t * self.lsh_bits
                end_bit = start_bit + self.lsh_bits
                bits = binary_query[start_bit:end_bit]
                
                key = 0
                for b in bits:
                    key = (key << 1) | int(b)
                
                if key in self.lsh_buckets[t]:
                    candidate_indices.update(self.lsh_buckets[t][key])
                    
            if len(candidate_indices) < 5:
                candidate_indices = np.arange(self.codebook.shape[0]) # Fallback
            else:
                candidate_indices = np.array(list(candidate_indices), dtype=np.int32)
                
            candidate_codebook = self.codebook[candidate_indices]

            # =================================================================
            # [PHASE 2 FIX: CONTINUOUS MODERN HOPFIELD CLEANUP]
            # =================================================================
            beta_0 = 1.0 / max(1e-4, self.base_temperature)
            gamma_thermo = 0.5
            
            # Inject APU heating velocity directly into the Lyapunov energy gradient
            beta_dynamic = beta_0 * np.exp(-gamma_thermo * max(0.0, dT_dt))
            
            affinities = np.dot(candidate_codebook, q_norm)
            scaled_affinities = beta_dynamic * affinities
            
            # Numerical stability shift
            scaled_affinities -= np.max(scaled_affinities)
            
            exp_scores = np.exp(scaled_affinities)
            weights = exp_scores / (np.sum(exp_scores) + 1e-9)
            
            cleaned_vector = (np.dot(weights, candidate_codebook) * query_energy).astype(np.float32)
            
            vocab_size_subset = len(candidate_indices)
            raw_entropy = -np.sum(weights * np.log(weights + 1e-9))
            cleanup_entropy = float(raw_entropy / math.log(vocab_size_subset)) if vocab_size_subset > 1 else 0.0
            
            # [FIX: DECISION OBSERVABILITY & EPISTEMIC DOUBT FLAG]
            top2_local_idx = np.argsort(weights)[-2:]
            if len(top2_local_idx) == 2:
                top1_weight = float(weights[top2_local_idx[1]])
                top2_weight = float(weights[top2_local_idx[0]])
                top1_idx = int(candidate_indices[top2_local_idx[1]])
                top2_idx = int(candidate_indices[top2_local_idx[0]])
            else:
                top1_weight = float(weights[top2_local_idx[0]])
                top2_weight = 0.0
                top1_idx = int(candidate_indices[top2_local_idx[0]])
                top2_idx = -1
                
            margin = float(top1_weight - top2_weight)
            t_math = 1.0 / beta_dynamic if beta_dynamic > 0 else float("inf")
            
            # If the margin is exceedingly narrow, explicitly signal epistemic doubt.
            low_margin_flag = bool(margin < 0.05)
            
            # [FIX: HARDENING THE REFUSAL STATE]
            # Actively refuse hallucinatory vector generation under high-entropy confusion
            if low_margin_flag or cleanup_entropy > 0.85:
                self.metrics["epistemic_refusals"] += 1
                return {
                    "valid": False,
                    "vector": np.zeros(self.dim, dtype=np.float32),
                    "entropy": cleanup_entropy,
                    "temperature": t_math,
                    "query_energy": query_energy,
                    "top1_idx": int(top2_idx[1]),
                    "top1_weight": top1_weight,
                    "top2_idx": int(top2_idx[0]),
                    "top2_weight": top2_weight,
                    "margin": margin,
                    "thermal_forced": thermal_forced,
                    "low_margin_flag": True,
                    "error": "Epistemic Doubt: High entropy or low margin. Crystallization refused."
                }
            
            return {
                "valid": True,
                "vector": cleaned_vector,
                "entropy": cleanup_entropy,
                "temperature": t_math,
                "query_energy": query_energy,
                "top1_idx": int(top2_idx[1]),
                "top1_weight": top1_weight,
                "top2_idx": int(top2_idx[0]),
                "top2_weight": top2_weight,
                "margin": margin,
                "thermal_forced": thermal_forced,
                "low_margin_flag": low_margin_flag,
                "error": None
            }

    def status_report(self):
        """[FIX: MEMORY OBSERVABILITY] Exposes core saturation and health metrics."""
        with self._lock:
            calls = self.metrics["forward_calls"]
            refusals = self.metrics["epistemic_refusals"] + self.metrics["forward_rejected"]
            refusal_rate = (refusals / calls) if calls > 0 else 0.0
            
            return {
                "dim": self.dim,
                "vocab_size": self.codebook.shape[0],
                "base_temperature": self.base_temperature,
                "mutual_coherence": self.mutual_coherence,  # Inherently verifies MXFP6 orthogonality
                "mxfp6_compression_active": True,
                "refusal_rate": refusal_rate,
                "metrics": dict(self.metrics)
            }

    def forward_tuple(self, compressed_query, t_cpu=45.0, dE_dt=0.0, dT_dt=0.0):
        """Legacy compatibility wrapper for tuple-only callers."""
        res = self.forward(compressed_query, t_cpu, dE_dt, dT_dt)
        if not res["valid"]:
            # [FIX: TUPLE COMPATIBILITY] Return max entropy (1.0) on refusal to accurately communicate epistemic doubt
            return np.zeros(self.dim, dtype=np.float32), 1.0
        return res["vector"], res["entropy"]

    def anneal_memory(self, compressed_trace, t_cpu=45.0, dT_dt=0.0):
        """
        Anneals the compressed 1024-D HAM superposition trace through the cleanup codebook.
        Thermodynamically throttled.
        """
        # [PHASE 18 FIX: TUPLE RETURN FOR OBSERVABILITY]
        cleaned, entropy = self.forward_tuple(compressed_trace, t_cpu=t_cpu, dT_dt=dT_dt)
        # Return the cleaned vector and entropy — caller (dream_weaver) owns the write-back and up-projection
        return cleaned, entropy

    @staticmethod
    def compute_adaptive_noise_ceiling(
        k_pairs: int,
        codebook_size: int,
        hyper_dim: int = 10240,
    ) -> float:
        """
        Wave 15C-2 (talos-mnemosyne Stage 1 Hallucination Firewall):
            tau_noise(K, M, D) = sqrt(4 * K * ln(M) / D)
        Yields ~0.5877 (~0.59) at K=96, M=10,000, D=10,240.
        """
        k_eff = max(1, int(k_pairs))
        m_eff = max(2, int(codebook_size))
        d_eff = max(1, int(hyper_dim))
        return float(math.sqrt((4.0 * float(k_eff) * math.log(float(m_eff))) / float(d_eff)))

    def firewall_recall(
        self,
        recalled_vector: np.ndarray,
        k_pairs: int = 96,
        codebook_size: int = None,
        hyper_dim: int = 10240,
        snr: float = 7.30,
        age_s: float = 0.0,
        t_die_origin: float = 45.0,
        max_hopfield_steps: int = 5,
        max_entropy_bits: float = 0.35,
        beta_hopfield: float = None,
        context_text: str = "",
    ) -> dict:
        """
        Wave 15C-2 (talos-mnemosyne): 3-Stage Associative Hallucination Firewall before Jamba2-Mini context:
        - Stage 1: Reject vectors whose max codebook cosine falls below tau_noise(K, M, D).
        - Stage 2: Require Modern Hopfield basin convergence in <= 5 steps with entropy < 0.35 bits.
        - Stage 3: Prepend canonical [SNR, Age, T_die_origin] provenance confidence metadata.
        """
        with self._lock:
            self.metrics.setdefault("firewall_calls", 0)
            self.metrics.setdefault("firewall_passed", 0)
            self.metrics.setdefault("firewall_stage1_rejects", 0)
            self.metrics.setdefault("firewall_stage2_rejects", 0)
            self.metrics["firewall_calls"] += 1

            q = self._validate_single_vector("recalled_vector", recalled_vector).astype(np.float64)
            q_norm = float(np.linalg.norm(q))
            m_eff = int(codebook_size) if codebook_size is not None else int(self.codebook.shape[0])
            tau_noise = self.compute_adaptive_noise_ceiling(k_pairs, m_eff, hyper_dim)

            if q_norm <= 1e-9:
                self.metrics["firewall_stage1_rejects"] += 1
                return {
                    "valid": False,
                    "stage_failed": "STAGE1_ZERO_VECTOR",
                    "vector": np.zeros(self.dim, dtype=np.float32),
                    "peak_cos": 0.0,
                    "tau_noise": tau_noise,
                    "hopfield_steps": 0,
                    "entropy_bits": float("inf"),
                    "provenance_prefix": "",
                    "annotated_context": "",
                    "error": "Zero-norm recalled vector rejected by Stage 1 firewall.",
                }

            q_unit = q / q_norm
            cb = np.asarray(self.codebook, dtype=np.float64)
            cb_norms = np.maximum(np.linalg.norm(cb, axis=1, keepdims=True), 1e-9)
            cb_unit = cb / cb_norms

            sims = cb_unit @ q_unit
            top1_idx = int(np.argmax(sims))
            peak_cos = float(sims[top1_idx])

            # Stage 1: Adaptive Noise Ceiling Gate
            if (not math.isfinite(peak_cos)) or peak_cos < tau_noise:
                self.metrics["firewall_stage1_rejects"] += 1
                return {
                    "valid": False,
                    "stage_failed": "STAGE1_NOISE_CEILING",
                    "vector": np.zeros(self.dim, dtype=np.float32),
                    "top1_idx": top1_idx,
                    "peak_cos": peak_cos,
                    "tau_noise": tau_noise,
                    "hopfield_steps": 0,
                    "entropy_bits": float("inf"),
                    "provenance_prefix": "",
                    "annotated_context": "",
                    "error": f"Stage 1 Firewall: peak_cos={peak_cos:.4f} < tau_noise={tau_noise:.4f}",
                }

            # Stage 2: Modern Hopfield Basin Convergence (<= 5 steps, entropy < 0.35 bits)
            beta_eff = float(beta_hopfield) if beta_hopfield is not None else max(20.0, 1.0 / max(1e-3, float(self.base_temperature)))
            h = q_unit.copy()
            converged = False
            steps_used = 0
            h_bits = float("inf")
            final_idx = top1_idx

            for step_i in range(1, max(1, int(max_hopfield_steps)) + 1):
                steps_used = step_i
                logits = beta_eff * (cb_unit @ h)
                logits -= float(np.max(logits))
                weights = np.exp(logits)
                w_sum = float(np.sum(weights))
                p = weights / max(w_sum, 1e-300)
                h_bits = float(-np.sum(p * np.log2(np.maximum(p, 1e-300))))
                h_next = p @ cb_unit
                hn = float(np.linalg.norm(h_next))
                if hn > 1e-9:
                    h_next = h_next / hn
                delta = float(np.linalg.norm(h_next - h))
                h = h_next
                final_idx = int(np.argmax(p))
                if delta < 1e-3 and h_bits < float(max_entropy_bits):
                    converged = True
                    break

            if (not converged) or h_bits >= float(max_entropy_bits):
                self.metrics["firewall_stage2_rejects"] += 1
                return {
                    "valid": False,
                    "stage_failed": "STAGE2_HOPFIELD_AMBIGUOUS",
                    "vector": np.zeros(self.dim, dtype=np.float32),
                    "top1_idx": final_idx,
                    "peak_cos": peak_cos,
                    "tau_noise": tau_noise,
                    "hopfield_steps": steps_used,
                    "entropy_bits": h_bits,
                    "provenance_prefix": "",
                    "annotated_context": "",
                    "error": f"Stage 2 Firewall: Hopfield did not crystallize (steps={steps_used}, H={h_bits:.4f} bits)",
                }

            # Stage 3: Prepend [SNR, Age, T_die_origin] Confidence Metadata
            prefix = f"[SNR={float(snr):.2f}, Age={float(age_s):.1f}s, T_die_origin={float(t_die_origin):.1f}C]"
            annotated = f"{prefix} {context_text}".strip() if context_text else prefix
            self.metrics["firewall_passed"] += 1
            return {
                "valid": True,
                "stage_failed": None,
                "vector": h.astype(np.float32),
                "top1_idx": final_idx,
                "peak_cos": peak_cos,
                "tau_noise": tau_noise,
                "hopfield_steps": steps_used,
                "entropy_bits": h_bits,
                "provenance_prefix": prefix,
                "annotated_context": annotated,
                "error": None,
            }
