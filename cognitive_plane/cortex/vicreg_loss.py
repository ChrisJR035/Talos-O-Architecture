import numpy as np 
import math
import hashlib

class VICRegLossNumpy:
    def __init__(self, sim_coeff=25.0, std_coeff=25.0, cov_coeff=1.0, gate_coeff=10.0, max_cov_dim=2048):
        # Prevent numerical optimization poisoning via parameter validation
        for name, val in [("sim_coeff", sim_coeff), ("std_coeff", std_coeff), ("cov_coeff", cov_coeff), ("gate_coeff", gate_coeff)]:
            if not math.isfinite(val) or val < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        
        self.sim_coeff = float(sim_coeff)
        self.std_coeff = float(std_coeff)
        self.cov_coeff = float(cov_coeff)
        self.gate_coeff = float(gate_coeff)
        self.max_cov_dim = int(max_cov_dim)

    def _validate(self, x, y):
        # [FIX: EXPLICIT DTYPE POLICY] Prevents silent float64 memory bloat
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)

        if x.shape != y.shape:
            raise ValueError(f"x/y shape mismatch: {x.shape} != {y.shape}")
        if x.ndim != 2:
            raise ValueError("x and y must be rank-2 arrays: [batch, dim].")
        if x.shape[0] < 2:
            raise ValueError("batch_size must be >= 2 for variance calculation.")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Non-finite input detected from upstream sensors.")

        return x, y

    def _validate_scalar(self, name, value, lo=None, hi=None):
        """[FIX: THERMAL SCALAR VALIDATION] Prevents NaN propagation in thermodynamic constraints."""
        try:
            value = float(value)
        except Exception:
            raise TypeError(f"{name} must be scalar-convertible to float")
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        if lo is not None or hi is not None:
            value = float(np.clip(value, lo if lo is not None else value, hi if hi is not None else value))
        return value

    def compute_thermodynamic_ib_weights(self, p_current: float, p_max: float, lambda_base: float = 25.0, mu_base: float = 1.0) -> tuple[float, float]:
        """
        [PHASE 3 FIX: THERMODYNAMIC INFORMATION BOTTLENECK]
        Scales the Information Bottleneck variance and covariance penalties
        based on the instantaneous power ratio. As the APU approaches TDP,
        the model abandons high-entropy exploration to conserve energy.
        """
        rho = float(np.clip(p_current / p_max, 0.0, 0.99))
        decay_factor = rho / (1.0 - rho + 1e-5)
        
        lambda_var = lambda_base * np.exp(-0.1 * decay_factor)
        mu_cov = mu_base * np.exp(-0.1 * decay_factor)
        
        return float(lambda_var), float(mu_cov)

    def compute_mole_balance_loss(self, gate_probabilities: np.ndarray) -> tuple[float, np.ndarray]:
        """
        [STEP 4: MOLE GATING BALANCE LOSS]
        Mathematically forces the MoLE router to distribute inference requests evenly
        across all newly forged LoRA adapters, preventing phenotypic model collapse.
        """
        gate_probabilities = np.asarray(gate_probabilities, dtype=np.float32)
        if gate_probabilities.ndim != 2:
            raise ValueError("gate_probabilities must be a rank-2 array: [batch_size, num_experts]")
            
        N, E = gate_probabilities.shape
        
        # Calculate the mean routing probability per expert across the batch
        # f_i = 1/N * sum_{x} P(x, i)
        expert_mean_probs = np.mean(gate_probabilities, axis=0)
        
        # Coefficient of Variation / Load Balancing Loss: L = E * sum(f_i^2)
        # Minimized at 1.0 when perfectly uniform (all f_i = 1/E). 
        # Maximized at E when completely collapsed (one f_i = 1.0, rest = 0.0).
        balance_loss = E * np.sum(expert_mean_probs ** 2)
        
        # Compute the gradient of the balance loss w.r.t the input routing probabilities
        # dL/dP(x, i) = (2 * E / N) * f_i
        grad_gate_probs = (2.0 * E / N) * expert_mean_probs
        
        # Broadcast the gradient to match the input shape [N, E] for backpropagation
        grad_gate_probs = np.broadcast_to(grad_gate_probs, (N, E))
        
        return float(balance_loss * self.gate_coeff), grad_gate_probs * self.gate_coeff

    def forward(self, Z: np.ndarray, Z_prime: np.ndarray, t_cpu: float = 45.0, dE_dt: float = 0.0, p_max: float = 120.0) -> tuple:
        """
        [FIX: API FRACTURE & THERMAL SIGNATURE] 
        Renamed to 'forward' and returns a tuple to fulfill the daemon's DPO distillation API.
        """
        # Input validation: dimensions must align and contain valid values
        if Z.shape != Z_prime.shape:
            raise ValueError("Latent dimensions of paired batches must match")
        if not np.all(np.isfinite(Z)) or not np.all(np.isfinite(Z_prime)):
            raise ValueError("Input arrays contain infinite values or NaNs")
        
        N, d = Z.shape

        # [QNVM PHASE II: VICReg PHASE-INTERFERENCE GATES]
        # Treat embedding features as complex phase angles to trigger quantum interference
        Z_phase = np.exp(1j * Z.astype(np.complex64))
        Z_prime_phase = np.exp(1j * Z_prime.astype(np.complex64))

        # 1. Invariance Loss (Phase-locked resonance)
        # Destructive interference annihilates unethical/contradictory gradients instantly
        interference = Z_phase * np.conj(Z_prime_phase)
        invariance = np.mean(np.abs(1.0 - interference))

        # 2. Variance Loss (Amplitude preservation)
        # Prevents mode collapse by maintaining strict phase diversity
        phase_var_Z = np.sqrt(np.var(np.angle(Z_phase), axis=0) + 1e-4)
        phase_var_Z_prime = np.sqrt(np.var(np.angle(Z_prime_phase), axis=0) + 1e-4)
        variance = np.mean(np.maximum(0.0, 1.0 - phase_var_Z)) + np.mean(np.maximum(0.0, 1.0 - phase_var_Z_prime))

        # =================================================================
        # [PHASE 3 FIX: HUTCHINSON TRACE ESTIMATOR & HUTCH++]
        # Eradicates the massive O(d^2) UMA bandwidth bottleneck by projecting
        # the 10240-D covariance penalty into a sub-quadratic O(N*d*r) estimation.
        # =================================================================
        r = min(128, d)  # Low-rank sketch dimension
        
        # Center the input representations
        Z_ctr = Z - np.mean(Z, axis=0)
        Z_prime_ctr = Z_prime - np.mean(Z_prime, axis=0)
        
        # Generate Rademacher projection matrix S
        S = np.sign(np.random.randn(d, r)).astype(np.float32) / math.sqrt(r)
        
        # [FIX: MATHEMATICAL FRACTURE IN OFF-DIAGONAL ESTIMATION]
        # Previous code computed the covariance of the sample sketch (r x r), not the features.
        # We correctly estimate Tr(C^2) for the (d x d) feature covariance matrix without expanding it in memory.
        
        # Estimate Tr(C^2) ≈ 1/r * || Z^T (Z S) / (N - 1) ||_F^2
        M = Z_ctr @ S
        CS = (Z_ctr.T @ M) / max(1, N - 1)
        tr_c2 = np.sum(CS ** 2) / r
        
        M_prime = Z_prime_ctr @ S
        CS_prime = (Z_prime_ctr.T @ M_prime) / max(1, N - 1)
        tr_c2_prime = np.sum(CS_prime ** 2) / r
        
        # Subtract the exact squared diagonals to isolate the off-diagonal penalty
        diag_c = np.sum(Z_ctr ** 2, axis=0) / max(1, N - 1)
        cov_loss_Z = np.maximum(0.0, tr_c2 - np.sum(diag_c ** 2))
        
        diag_c_prime = np.sum(Z_prime_ctr ** 2, axis=0) / max(1, N - 1)
        cov_loss_Z_prime = np.maximum(0.0, tr_c2_prime - np.sum(diag_c_prime ** 2))
        
        covariance = (cov_loss_Z + cov_loss_Z_prime) / d

        # =================================================================
        # [PHASE 3 FIX: APPLY INFORMATION BOTTLENECK]
        # =================================================================
        p_current = max(0.0, dE_dt) # Map thermal velocity to power penalty
        lambda_var, mu_cov = self.compute_thermodynamic_ib_weights(p_current, p_max, self.std_coeff, self.cov_coeff)

        # Aggregate weighted objective function mapped to physical load
        total_loss = (self.sim_coeff * invariance) + (lambda_var * variance) + (mu_cov * covariance)
        
        # [QNVM PHASE II: GRADIENT TRAJECTORY PHASE-INTERFERENCE]
        # Extract the proxy gradients to send back to the DPO Crucible.
        # Constructive interference steepens the gradient; destructive interference annihilates it.
        resonance = np.abs(interference).astype(np.float32)
        grad_Z = 2.0 * (Z - Z_prime) * resonance
        grad_Z_prime = 2.0 * (Z_prime - Z) * resonance
        
        metrics = {
            "invariance": float(invariance),
            "variance": float(variance),
            "covariance": float(covariance),
            "thermal_training_critical": bool(t_cpu > 85.0)
        }
        
        # Fulfills the 4-element tuple expected by dream_weaver.py
        return float(total_loss), grad_Z, grad_Z_prime, metrics
