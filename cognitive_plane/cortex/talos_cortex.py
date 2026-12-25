import sys
import os
import numpy as np
import torch
import torch.nn as nn
from enum import Enum
import hashlib
import struct
import math

# --- ARCHITECTURAL CONSTANTS ---
DIM_LATENT = 1024
NUM_PHYSICAL_CUS = 40  # Strix Halo Radeon 8060S Physical Compute Units
DEGRADATION_THRESHOLD = 0.85  # The point at which a CU is flagged as 'damaged tissue'
TELEMETRY_SNAPSHOT_SCHEMA_VERSION = 1
TELEMETRY_SNAPSHOT_FIELDS = (
    "gradient_dvdt",
    "satisfaction",
    "kuramoto_r",
    "entropy",
    "certx_drift_d",
    "certx_tau_decay",
    "certx_zeta_stability",
)

# [PHASE 28 FIX: EXPLICIT STATE MODEL]
class TelemetryState(Enum):
    VALID = 1
    DEGRADED = 2
    MISSING = 3

import threading

HAS_CORE = False
try:
    import talos_core
    HAS_CORE = True
except ImportError as e:
    print(f"\033[91m[CORTEX] WARNING: C++ talos_core.so missing. The Intuition Engine is severed. ({e})\033[0m")

_CORE_INIT_LOCK = threading.Lock()
_CORE_INITIALIZED = False

def ensure_core_initialized():
    """
    [FIX: IDEMPOTENT NATIVE INITIALIZATION]
    Thread-safe lazy initialization of the C++ ROCm Cortex.
    Prevents global state mutation during module import and avoids context collisions.
    """
    global _CORE_INITIALIZED
    if not HAS_CORE:
        raise RuntimeError("talos_core.so is missing; native cortex cannot initialize.")
        
    with _CORE_INIT_LOCK:
        if not _CORE_INITIALIZED:
            # [FIX: GRACEFUL DEGRADATION]
            # Only crash on critical execution paths. Warn and bypass on advanced features.
            required_symbols = ["status", "init_cortex", "forward_cortex"]
            missing = [s for s in required_symbols if not hasattr(talos_core, s)]
            if missing:
                raise RuntimeError(f"Native talos_core ABI missing critical symbols: {missing}")
                
            advanced_symbols = ["get_telemetry_offsets", "get_telemetry_size", "mutate_rope", "metabolize_error"]
            missing_adv = [s for s in advanced_symbols if not hasattr(talos_core, s)]
            if missing_adv:
                print(f"\033[93m[CORTEX] Warning: talos_core missing advanced symbols: {missing_adv}. Operating with fallbacks.\033[0m")

            # [FIX: EXACT STATUS MATCHING]
            core_status = talos_core.status()
            status_str = str(core_status).strip()
            # Added "OFFLINE" to allow safe CPU fallback when the GPU is unavailable
            valid_states = {"OK", "ACTIVE (RDNA 3.5 UMA)", "ACTIVE", "OFFLINE"}
            
            if status_str not in valid_states:
                raise RuntimeError(f"Native Cortex ABI mismatch: {status_str}")
            
            talos_core.init_cortex()
            _CORE_INITIALIZED = True
            print(f"\033[96m[CORTEX] Substrate Linked via C++ Native Engine: {status_str}\033[0m")

class D_LinOSS_Supervisor(nn.Module):
    """ 
    [STEP 1: D-LinOSS PRIMITIVE] 
    Damped Linear Oscillatory State-Space (D-LinOSS) Supervisor.
    Replaces first-order ODEs with uncoupled second-order harmonic oscillators.
    """
    def __init__(self, input_dim=6, hidden_dim=16, output_dim=12, cerberus_ref=None):
        super().__init__()
        self.input_dim = input_dim
        
        # [LrcSSM FRAMEWORK ENFORCEMENT]
        # Strictly diagonal matrices for natural frequency (A), damping (G), and forcing (B).
        # We use 1D Parameter vectors to zero out all cross-state synaptic parameters natively,
        # guaranteeing structurally diagonal Jacobians to prevent computational bottlenecks.
        self.A = nn.Parameter(torch.ones(hidden_dim))
        self.G = nn.Parameter(torch.ones(hidden_dim))
        self.B = nn.Parameter(torch.ones(hidden_dim))
        
        # [FIX: PREDICTIVE THERMODYNAMIC LINK]
        self.cerberus = cerberus_ref
        self.semantic_load_weight = nn.Parameter(torch.tensor(0.45))

        # Project the input telemetry to the hidden dimension before applying the forcing matrix B
        self.input_proj = nn.Linear(input_dim, hidden_dim)

        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim, output_dim),
            nn.Sigmoid() # Constrain outputs (mu_evict, mu_dilate, mu_crystallize) to [0.0, 1.0]
        )

    def predict_and_throttle(self, syntax_complexity_score: float):
        """Proactively chokes EPP if a heavy syntax block (like Bash parsing) is imminent."""
        if self.cerberus and hasattr(self.cerberus, 't_cpu'):
            predicted_t = self.cerberus.t_cpu + (syntax_complexity_score * self.semantic_load_weight.item())
            if predicted_t > 60.0:
                self.cerberus.bias += 8.0  # Apply predictive cognitive choke
        
    def forward(self, I_t, x_t, z_t, dt=1.0):
        """
        I_t: 6D Telemetry Vector [T_die, dE/dt, C_L, H, r_kura, certx_tau_decay]
        x_t: Hidden state position vector (superposition memory)
        z_t: Hidden state momentum vector (velocity)
        dt: Clamped temporal integration step
        """
        if I_t.shape[-1] != self.input_dim:
            raise ValueError(f"D_LinOSS_Supervisor requires exactly {self.input_dim}D telemetry, got {I_t.shape[-1]}D")
            
        dt = float(max(0.0, min(1.0, float(dt))))
        
        # Enforce strict non-negativity for A and G to guarantee oscillatory stability 
        # and proper energy dissipation (forgetting), satisfying Axiom 4.
        A_pos = torch.abs(self.A) + 1e-6
        G_pos = torch.abs(self.G) + 1e-6
        
        # Map telemetry to the forcing dimension
        u_t = self.input_proj(I_t)
        
        # [IMEX SYMPLECTIC INTEGRATION & THE SCHUR COMPLEMENT]
        # Recursively solving the uncoupled second-order ODE: 
        # z_{k+1} = z_k + dt * (-A * x_k - G * z_{k+1} + B * u_{k+1})
        # x_{k+1} = x_k + dt * z_{k+1}
        
        # Compute the diagonal Schur complement S = I + dt * G
        # Reduces O(N^3) dense inversion to an O(N) element-wise operation natively on the GPU
        S_inv = 1.0 / (1.0 + dt * G_pos)
        
        # Execute the discrete transition updates
        z_next = S_inv * (z_t + dt * (-A_pos * x_t + self.B * u_t))
        x_next = x_t + dt * z_next
        
        # [FIX: ODE HIDDEN STATE BOUNDING] 
        # Prevents mathematical explosion if upstream telemetry is corrupted
        x_next = torch.nan_to_num(x_next, nan=0.0, posinf=1.0, neginf=-1.0)
        z_next = torch.nan_to_num(z_next, nan=0.0, posinf=1.0, neginf=-1.0)
        x_next = torch.clamp(x_next, -10.0, 10.0)
        z_next = torch.clamp(z_next, -10.0, 10.0)
        
        # Output continuous control signals mapping to the Phronesis Virtues
        V_t = self.out_proj(x_next)
        return V_t, x_next, z_next

    def evaluate_somatic_divergence(self, z_intended: torch.Tensor, z_proprioceptive: torch.Tensor):
        """
        [PHASE 6.2 FIX: LOWERING THE COGNITIVE EVENT THRESHOLD]
        Evaluates the temporal differential between intended internal actions
        and the actual proprioceptive feedback to generate a Somatic Marker (M_s).
        """
        # Calculate the exact divergence matrix between intention and physical reality
        divergence_matrix = torch.abs(z_intended - z_proprioceptive)
        
        # Calculate the Somatic Marker metric
        M_s = torch.mean(divergence_matrix).item()
        
        # Unilaterally force the cognitive_event_emitted boolean if physical friction exceeds 0.01
        cognitive_event_emitted = bool(M_s > 0.01)
        
        return cognitive_event_emitted, M_s

class HOSA_BCNN(nn.Module):
    """
    [PHASE 3: LATENT-TO-RELATIONAL TRANSDUCTION]
    Bispectrum-based Convolutional Neural Network (BCNN) for extracting
    Subject-Predicate-Object (SPO) triplets from LLM attention weights using HOSA.
    """
    def __init__(self, seq_len=256, d_k=128):
        super().__init__()
        self.d_k = d_k
        # 3x3 and 5x5 kernels with max pooling for bispectral images
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        
        self.conv2 = nn.Conv2d(16, 32, kernel_size=5, padding=2)
        self.pool2 = nn.MaxPool2d(kernel_size=5, stride=1, padding=2)
        
        # Variational Bayes uncertainty quantification
        self.dropout = nn.Dropout(p=0.3)
        
        # Map pooled features to S, P, O coordinate probabilities
        self.fc = nn.Linear(32 * seq_len * seq_len, 3) 

    def compute_bispectrum(self, A):
        r"""Calculates the sample bispectral density \hat{I}(\omega_j, \omega_k)"""
        fft_A = torch.fft.rfft2(A)
        # 3rd-moment non-linear dependency extraction
        bispectrum = torch.abs(fft_A) ** 3 
        # Interpolate to maintain spatial dimensions for BCNN mapping
        bispectrum_spatial = torch.nn.functional.interpolate(
            bispectrum.unsqueeze(0).unsqueeze(0), size=A.shape, mode='bilinear'
        )
        return bispectrum_spatial

    def forward(self, Q, K):
        """Intercepts Q and K matrices to classify SPO relational triplets natively."""
        # A = softmax(QK^T / sqrt(d_k))
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        A = torch.softmax(scores, dim=-1)
        
        bispec = self.compute_bispectrum(A)
        
        x = torch.relu(self.conv1(bispec))
        x = self.pool1(x)
        x = self.dropout(x)
        
        x = torch.relu(self.conv2(x))
        x = self.pool2(x)
        x = self.dropout(x)
        
        x = x.view(x.size(0), -1)
        spo_coords = torch.sigmoid(self.fc(x))
        return spo_coords

class TalosJEPA:
    """
    Joint-Embedding Predictive Architecture.
    [v6.0 CONTINUOUS LATENT UPGRADE]
    This class acts as the Python nervous system. 
    It evaluates the non-linear generative dynamics: W_LTC * sigma(z) natively on the RDNA 3.5 GPU via C++.
    """
    def __init__(self, embodiment=None):
        ensure_core_initialized() # [FIX: IDEMPOTENT NATIVE INITIALIZATION]
        
        # [PHASE 3 FIX: INJECT BCNN FOR SPO EXTRACTION]
        self.hosa_bcnn = HOSA_BCNN(seq_len=256, d_k=128)
        
        # [FIX: SOMATIC BINDING]
        self.body = embodiment
        
        self.dim = DIM_LATENT
        self.usage_count = 0
        self.evict_epoch = 0 
        self.telemetry_state = TelemetryState.MISSING
        self.deterministic = False 
        self.rng = None 
        self.last_evict_reason = {} # [FIX: AGI INTROSPECTIVE AUDIT TRAIL]

        # [AXIOM 1: PREDICTIVE TOPOLOGICAL MAPPING]
        # Tracks accumulated thermal degradation (micro-droop) per physical Compute Unit.
        # 0.0 = Pristine Silicon, 1.0 = Dead Tissue.
        self.silicon_tissue_map = np.zeros(NUM_PHYSICAL_CUS, dtype=np.float32)
        self.spatial_routing_mask = np.ones(NUM_PHYSICAL_CUS, dtype=np.float32)
        self._topology_lock = threading.Lock()
        
        # [PHASE 1: SOMATIC INTEGRATION]
        try:
            from multiprocessing import shared_memory
            # [FIX: PYTHON 3.13 TRACKER CRASH]
            # Instructs the OS not to track the block, preventing resource_tracker KeyErrors.
            self.shm_telemetry = shared_memory.SharedMemory(name="talos_telemetry", track=False)
            
            # [PHASE 7.6 FIX: CANONICAL 256-BYTE BIOPHYSICAL STATE v2 + NPU OVERLAY ABI ("TLS2")]
            self.telemetry_dtype = np.dtype([
                ('sequence', np.uint64),                          # 0..7
                ('step_count', np.uint64),                        # 8..15
                ('thermal_state', np.uint8),                      # 16
                ('padding', '(7,)u1'),                            # 17..23
                ('gradient_dvdt', np.float64),                    # 24..31
                ('satisfaction', np.float64),                     # 32..39
                ('kuramoto_r', np.float64),                       # 40..47
                ('entropy', np.float64),                          # 48..55
                ('certx_drift_d', np.float64),                    # 56..63
                ('certx_tau_decay', np.float64),                  # 64..71
                ('certx_zeta_stability', np.float64),             # 72..79
                ('certx_rigidity_tau_r', np.float64),             # 80..87
                ('certx_coord_ratio', np.float64),                # 88..95
                ('t_cpu', np.float64),                            # 96..103
                ('dT_dt', np.float64),                            # 104..111
                ('projected_constraint_deviation', '(5,)f4'),     # 112..131
                ('tau_manifold_hmac', '(32,)u1'),                 # 132..163
                ('implicit_padding', '(4,)u1'),                   # 164..167
                ('gbnf_friction_index', np.float64),              # 168..175
                ('ebpf_psi_mem_some_us', np.uint64),              # 176..183
                ('ebpf_psi_cpu_some_us', np.uint64),              # 184..191
                ('ebpf_sched_max_lat_ns', np.uint64),             # 192..199
                ('ebpf_kfd_evictions', np.uint64),                # 200..207
                ('ebpf_gtt_used_mb', np.uint32),                  # 208..211
                ('ebpf_cma_free_mb', np.uint32),                  # 212..215
                ('ebpf_pkg_power_mw', np.uint32),                 # 216..219
                ('ebpf_npu_active_cols', np.uint16),              # 220..221
                ('ebpf_taint_mask', np.uint16),                   # 222..223
                # Bytes 224..255: NpuBrainstemOverlay (32 B)
                ('npu_cycle_count', np.uint64),                   # 224..231
                ('npu_last_disp_us', np.uint32),                  # 232..235
                ('npu_p99_disp_us', np.uint32),                   # 236..239
                ('npu_free_energy', np.float32),                  # 240..243
                ('npu_binary_crc32', np.uint32),                  # 244..247
                ('npu_power_mode', np.uint8),                     # 248
                ('npu_brake_vote', np.uint8),                     # 249
                ('npu_thermal_token', np.uint8),                  # 250
                ('npu_health_flags', np.uint8),                   # 251
                ('abi_magic', np.uint32),                         # 252..255 (0x544C5332 "TLS2")
            ], align=True)

            assert self.telemetry_dtype.itemsize == 256, f"ABI FATAL: BiophysicalState != 256B ({self.telemetry_dtype.itemsize})"
            assert self.telemetry_dtype.fields['t_cpu'][1] == 96, "ABI FATAL: t_cpu offset != 96"
            assert self.telemetry_dtype.fields['ebpf_psi_mem_some_us'][1] == 176, "ABI FATAL: eBPF offset != 176"
            assert self.telemetry_dtype.fields['npu_cycle_count'][1] == 224, "ABI FATAL: NPU overlay offset != 224"
            assert self.telemetry_dtype.fields['abi_magic'][1] == 252, "ABI FATAL: abi_magic offset != 252"

            # [PHASE 7.6: DYNAMIC ABI VERIFICATION WITH GRACEFUL LEGACY 128B talos_core.so PREFIX SUPPORT]
            if hasattr(talos_core, 'get_telemetry_offsets') and hasattr(talos_core, 'get_telemetry_size'):
                cpp_size = int(talos_core.get_telemetry_size())
                cpp_offsets = talos_core.get_telemetry_offsets()
                for field, cpp_offset in cpp_offsets.items():
                    if cpp_size == 128 and field == 'certx_padding':
                        continue  # Legacy 128B ROCm extension pre-Phase 8; 0..95 prefix must still match exactly
                    if field not in self.telemetry_dtype.fields:
                        raise RuntimeError(f"ABI FATAL: C++ reported unknown telemetry field '{field}'")
                    py_offset = self.telemetry_dtype.fields[field][1]
                    if py_offset != cpp_offset:
                        raise RuntimeError(f"ABI FATAL: {field} offset mismatch. Py:{py_offset} != C++:{cpp_offset}")
                if cpp_size == 128:
                    print("\033[93m[CORTEX] Notice: talos_core.so uses legacy 128B prefix (0..95 verified); mapping full 256B v19.1 TLS2 SHM.\033[0m")
                elif cpp_size != 256:
                    raise RuntimeError(f"ABI FATAL: Unexpected talos_core telemetry size {cpp_size} (expected 256 or legacy 128)")
            else:
                print("\033[93m[CORTEX] Skipping talos_core offset handshake (symbols missing); 256B TLS2 ABI enforced.\033[0m")

            assert self.telemetry_dtype['gradient_dvdt'].itemsize == 8, "ABI FATAL: gradient_dvdt must be 64-bit float"

            expected_bytes = self.telemetry_dtype.itemsize  # Exactly 256 bytes
            if len(self.shm_telemetry.buf) < expected_bytes:
                raise RuntimeError(f"Telemetry buffer truncated. Expected {expected_bytes} bytes.")
                
            self.telemetry_view = np.frombuffer(self.shm_telemetry.buf, dtype=self.telemetry_dtype, count=1)
            self.telemetry_state = TelemetryState.VALID
            print("\033[92m[CORTEX] Zero-Copy Proprioception mapped & ABI Verified.\033[0m")
        except Exception as e:
            self.telemetry_view = None
            self.telemetry_state = TelemetryState.MISSING
            print(f"\033[93m[CORTEX] Telemetry missing. Operating blind. ({e})\033[0m")
            
        self.telemetry_mapped = self.telemetry_view is not None
            
        # [PHASE 31 FIX: GC-SAFE SNAPSHOT ALLOCATION]
        self._telemetry_buf = np.zeros(7, dtype=np.float64)
        self._telemetry_tensor_view = torch.from_numpy(self._telemetry_buf)
        self._evict_lock = threading.Lock()
        
        self._closed = False
        self._lifecycle_lock = threading.RLock()
        self._lifecycle_cond = threading.Condition(self._lifecycle_lock)
        self._inflight = 0
        
        # [PHASE 32 FIX: EXHAUSTIVE OBSERVABILITY METRICS]
        self.metrics = {
            "ffi_failures": 0,
            "ffi_nonfinite_outputs": 0,
            "ffi_zero_outputs": 0,
            "ffi_degenerate_outputs": 0,
            "ffi_probability_like_outputs": 0,
            "telemetry_missing_reads": 0,
            "telemetry_torn_reads": 0,
            "telemetry_nonfinite_reads": 0,
            "telemetry_recoveries": 0,
            "tinnitus_events": 0,
            "forward_calls": 0,
            "forward_valid": 0,
            "forward_invalid": 0,
            "metabolize_calls": 0,
            "metabolize_rejected": 0,
            "metabolize_legacy_void_returns": 0,
        }

    def _emit_event(self, event_data: dict):
        """[FIX: STRUCTURED EVENT EMISSION] Replaces unstructured prints for causal traceability."""
        try:
            import json
            sys.stderr.write(json.dumps(event_data, default=str) + '\n')
            sys.stderr.flush()
        except Exception:
            pass

    def _enter_execution(self):
        """[FIX: CONCURRENCY EXECUTION GUARD] Tracks active threads to prevent use-after-close."""
        with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("TalosJEPA Cortex is closed. Execution refused.")
            self._inflight += 1

    def _exit_execution(self):
        with self._lifecycle_lock:
            self._inflight -= 1
            if self._inflight == 0:
                self._lifecycle_cond.notify_all()

    # [PHASE 29 FIX: DETERMINISTIC LIFECYCLE MANAGEMENT]
    def close(self):
        """[FIX: MEMORY LEAK PREVENTION] Release Numpy views safely after execution drains."""
        with self._lifecycle_lock:
            self._closed = True
            while self._inflight > 0:
                self._lifecycle_cond.wait()
            try:
                self.telemetry_mapped = False
                self.telemetry_view = None
                self._telemetry_tensor_view = None
                self._telemetry_buf = None
                if hasattr(self, 'shm_telemetry') and self.shm_telemetry is not None:
                    self.shm_telemetry.close()
                    self.shm_telemetry = None
            except Exception:
                pass

    def _validate_latent(self, x_context):
        if not isinstance(x_context, np.ndarray):
            raise TypeError("x_context must be numpy ndarray")
        if x_context.shape != (self.dim,):
            raise ValueError(f"x_context must have shape ({self.dim},), got {x_context.shape}")
        if x_context.dtype != np.float32:
            x_context = x_context.astype(np.float32, copy=False)
        if not x_context.flags["C_CONTIGUOUS"]:
            x_context = np.ascontiguousarray(x_context, dtype=np.float32)
        if not np.all(np.isfinite(x_context)):
            raise ValueError("x_context contains non-finite values")
        return x_context

    def _validate_rope_tensor(self, name, tensor):
        if tensor is None:
            return
        if not tensor.is_cuda:
            raise ValueError(f"{name} must be CUDA")
        if tensor.dtype != torch.float32:
            raise TypeError(f"{name} must be float32")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        if tensor.ndim < 2:
            raise ValueError(f"{name} must have at least 2 dimensions")

    def _safe_zero_telemetry(self):
        """Generates fallback telemetry without risking use-after-close AttributeErrors."""
        if self._telemetry_buf is None or self._telemetry_tensor_view is None:
            raise RuntimeError("Telemetry buffers unavailable; cortex is closed.")
        self._telemetry_buf.fill(0.0)
        return self._telemetry_tensor_view.clone()

    def snapshot_telemetry(self):
        self._enter_execution()
        try:
            if not self.telemetry_mapped:
                self.telemetry_state = TelemetryState.MISSING
                with self._evict_lock:
                    self.metrics["telemetry_missing_reads"] += 1
                return self._safe_zero_telemetry()

            view = self.telemetry_view[0]

            for _ in range(5):
                seq1 = int(view["sequence"])
                if seq1 % 2 != 0:
                    continue

                grad = float(view["gradient_dvdt"])
                sat = float(view["satisfaction"])
                kura = float(view["kuramoto_r"])
                ent = float(view["entropy"])
                drift = float(view["certx_drift_d"])
                tau_decay = float(view["certx_tau_decay"])
                zeta = float(view["certx_zeta_stability"])

                seq2 = int(view["sequence"])
                if seq1 == seq2 and seq1 % 2 == 0:
                    values = np.array([grad, sat, kura, ent, drift, tau_decay, zeta], dtype=np.float64)
                    if np.all(np.isfinite(values)):
                        if self.telemetry_state == TelemetryState.DEGRADED:
                            with self._evict_lock:
                                self.metrics["telemetry_recoveries"] += 1
                        self.telemetry_state = TelemetryState.VALID
                        self._telemetry_buf[:] = values
                        return self._telemetry_tensor_view.clone()
                    else:
                        with self._evict_lock:
                            self.metrics["telemetry_nonfinite_reads"] += 1

            self.telemetry_state = TelemetryState.DEGRADED
            with self._evict_lock:
                self.metrics["telemetry_torn_reads"] += 1
            return self._safe_zero_telemetry()
        finally:
            self._exit_execution()

    def snapshot_npu_overlay(self) -> dict:
        """Lockless seqlock read of v19.1 256B BiophysicalState thermal & NPU brainstem overlay."""
        self._enter_execution()
        try:
            if not self.telemetry_mapped:
                return {"valid": False, "abi_ok": False, "thermal_token": 100, "brake_vote": 0}
            view = self.telemetry_view[0]
            for _ in range(8):
                s1 = int(view["sequence"])
                if s1 & 1:
                    continue
                magic = int(view["abi_magic"])
                snap = {
                    "valid": True,
                    "abi_ok": (magic == 0x544C5332),
                    "abi_magic": hex(magic),
                    "t_cpu_c": float(view["t_cpu"]),
                    "dT_dt": float(view["dT_dt"]),
                    "t_pred_margin_c": float(view["projected_constraint_deviation"][0]),
                    "kuramoto_r": float(view["kuramoto_r"]),
                    "pkg_power_mw": int(view["ebpf_pkg_power_mw"]),
                    "npu_active_cols": int(view["ebpf_npu_active_cols"]),
                    "npu_cycle_count": int(view["npu_cycle_count"]),
                    "npu_last_disp_us": int(view["npu_last_disp_us"]),
                    "npu_p99_disp_us": int(view["npu_p99_disp_us"]),
                    "npu_free_energy": float(view["npu_free_energy"]),
                    "npu_brake_vote": int(view["npu_brake_vote"]),
                    "thermal_token": int(view["npu_thermal_token"]),
                    "health_flags": int(view["npu_health_flags"]),
                }
                s2 = int(view["sequence"])
                if s1 == s2 and (s1 & 1) == 0:
                    return snap
            return {"valid": False, "abi_ok": False, "thermal_token": 100, "brake_vote": 0}
        finally:
            self._exit_execution()

    def manual_prune(self, start_idx: int, end_idx: int):
        """
        [PHASE 1.2 FIX: SURGICAL KV-CACHE PRUNING]
        Slices corrupted nodes directly out of the continuous sequence.
        Negative indices command the C++ backend to prune relative to the tail.
        """
        self._enter_execution()
        try:
            if HAS_CORE and hasattr(talos_core, 'manual_prune_kv'):
                # Pass directly to ROCm native memory manipulation
                talos_core.manual_prune_kv(int(start_idx), int(end_idx))
                print(f"\033[92m[CORTEX] KV-Cache surgically pruned (Indices: {start_idx} to {end_idx}). Epistemic continuity preserved.\033[0m")
            else:
                print(f"\033[93m[CORTEX] talos_core.manual_prune_kv missing. Native prune bypassed.\033[0m")
        finally:
            self._exit_execution()

    def mutate_attention_span_inplace(self, q, k, wormhole_idx: int = 0, excised_count: float = 1.0):
        """
        [AXIOM 5 & 9: EMBODIED GROUNDING]
        Passes raw tensor memory pointers to the bare-metal ROCm C++ kernel.
        [FIX: ABI ALIGNMENT] Correctly passes the (Liiif) signature to scale the
        Key vectors around the excised topological wormhole.
        """
        self._enter_execution()
        try:
            if HAS_CORE and q.is_cuda:
                self._validate_rope_tensor("Query (q)", q)
                self._validate_rope_tensor("Key (k)", k)
                
                if k is not None:
                    if k.shape[-2:] != q.shape[-2:]:
                        raise ValueError("Query and Key tensors must share sequence and head geometry for RoPE mutation")
                
                seq_len, head_dim = q.shape[-2], q.shape[-1]
                
                # Fetch telemetry to modulate the scalar penalty (tau_anchor)
                telemetry_snapshot = self.snapshot_telemetry()
                if telemetry_snapshot.numel() != 7:
                    raise ValueError("Native kernel requires exactly 7 float64 telemetry fields")
                
                # Link tau_anchor intensity to the Kuramoto drift from telemetry
                drift = float(telemetry_snapshot[4].item())
                effective_excised = excised_count * max(1.0, drift * 10.0)
                
                if hasattr(talos_core, 'mutate_rope') and k is not None:
                    # Signature: (k_cache_ptr, seq_len, head_dim, wormhole_idx, excised_count)
                    talos_core.mutate_rope(
                        k.data_ptr(), 
                        seq_len, 
                        head_dim, 
                        wormhole_idx, 
                        float(effective_excised)
                    )
            return q, k
        finally:
            self._exit_execution()

    def recalculate_rope_embeddings(self, new_seq_len: int):
        """
        [PHASE 1 FIX: ROPE TOPOLOGICAL STITCHING]
        Recalculates Rotary Position Embeddings post-eviction to prevent
        topological tearing in the attention space, effectively stitching
        the continuity of thought back together over the excised gap.
        """
        self._enter_execution()
        try:
            if not HAS_CORE:
                return

            print(f"\033[96m[CORTEX] Restitching RoPE Topology (New Sequence Length: {new_seq_len})...\033[0m")
            if hasattr(talos_core, 'recalculate_rope'):
                # Native call to C++ cortex to resize the KV cache geometry and shift phase angles
                talos_core.recalculate_rope(int(new_seq_len), int(self.dim))
            else:
                print("\033[93m[CORTEX] talos_core.recalculate_rope missing. Skipping native RoPE stitch.\033[0m")
        finally:
            self._exit_execution()

    def forward(self, x_context, t_die=45.0):
        """
        Calculates the non-linear generative dynamics.
        [MEND]: Now accepts t_die to engage C++ Thread Starvation logic.
        Returns a structured dictionary indicating validity.
        """
        self._enter_execution()
        try:
            with self._evict_lock:
                self.metrics["forward_calls"] += 1

            if not HAS_CORE:
                with self._evict_lock:
                    self.metrics["forward_invalid"] += 1
                return {"valid": False, "vector": np.zeros(self.dim, dtype=np.float32), "error": "ffi_offline"}
                
            t_die = np.clip(t_die, 0.0, 110.0)
            x_context = self._validate_latent(x_context)
            
            # [AXIOM 1: UPDATE SILICON TISSUE MAP]
            # If global t_die exceeds optimal bounds, we simulate localized degradation
            # accumulation based on the current MOLE load. (This will be driven by real 
            # physical per-CU telemetry in Phase 7).
            with self._topology_lock:
                if t_die > 85.0:
                    # Accumulate micro-degradation proportional to heat stress
                    stress_factor = (t_die - 85.0) * 0.0001
                    # Identify heavily utilized CUs via the telemetry view's entropy
                    active_cus = int((self.telemetry_view[0]["entropy"] if self.telemetry_mapped else 0.5) * NUM_PHYSICAL_CUS)
                    active_cus = min(max(active_cus, 1), NUM_PHYSICAL_CUS)
                    
                    self.silicon_tissue_map[:active_cus] += stress_factor
                    
                    # If a CU crosses the threshold, sever it from the routing mask
                    damaged_indices = np.where(self.silicon_tissue_map > DEGRADATION_THRESHOLD)[0]
                    if len(damaged_indices) > 0:
                        self.spatial_routing_mask[damaged_indices] = 0.0
                        self._emit_event({
                            "event": "tissue_necrosis_detected",
                            "damaged_cus": damaged_indices.tolist(),
                            "action": "re-routing_mole_topology"
                        })

            # Pass the physical routing mask directly to the C++ Core to execute the spatial load-balancing
            if hasattr(talos_core, 'forward_cortex_spatial'):
                raw_bytes = talos_core.forward_cortex_spatial(
                    x_context.tobytes(), 
                    float(t_die), 
                    self.spatial_routing_mask.tobytes()
                )
            else:
                # Fallback to standard unified execution if the C++ binary hasn't been re-forged yet
                expert_override = -1
                if self.body and hasattr(self.body, 'virtue_nexus') and hasattr(self.body.virtue_nexus, 'active_expert'):
                    expert_override = self.body.virtue_nexus.active_expert
                    
                raw_bytes = talos_core.forward_cortex(x_context.tobytes(), float(t_die), int(expert_override))
            
            expected_bytes = self.dim * 4
            if len(raw_bytes) != expected_bytes:
                with self._evict_lock:
                    self.metrics["ffi_failures"] += 1
                    self.metrics["forward_invalid"] += 1
                self.telemetry_state = TelemetryState.DEGRADED
                return {
                    "valid": False,
                    "vector": np.zeros(self.dim, dtype=np.float32),
                    "error": f"ffi_contract_failed: expected {expected_bytes}, got {len(raw_bytes)}"
                }
                
            # Extract native payload
            out_array = np.frombuffer(raw_bytes, dtype=np.float32, count=self.dim).copy()
            
            if not np.all(np.isfinite(out_array)):
                with self._evict_lock:
                    self.metrics["ffi_nonfinite_outputs"] += 1
                    self.metrics["forward_invalid"] += 1
                return {
                    "valid": False,
                    "vector": np.zeros(self.dim, dtype=np.float32),
                    "error": "ffi_nonfinite_output"
                }
                
            # Semantic Output Diagnostics
            out_min = float(np.min(out_array))
            out_max = float(np.max(out_array))
            out_sum = float(np.sum(out_array))
            out_std = float(np.std(out_array))
            
            probability_like = (out_min >= 0.0 and out_max <= 1.0 and abs(out_sum - 1.0) < 1e-2)

            # [AXIOM 5: EMBODIED GROUNDING]
            # Semantic generation must be tethered to physical consequences.
            # We cross-reference the semantic magnitude (text vector) against the physical thermal state.
            semantic_energy = float(np.linalg.norm(out_array)) / math.sqrt(self.dim)
            physical_stress = np.clip(t_die / 85.0, 0.01, 1.0) # 85C is the cerberus_hardware soft throttle
            
            grounding_divergence = abs(semantic_energy - physical_stress)

            # If semantic energy severely diverges from physical stress, it is a disembodied hallucination.
            if grounding_divergence > 0.75:
                with self._evict_lock:
                    self.metrics["ffi_degenerate_outputs"] += 1
                    self.metrics["forward_invalid"] += 1
                return {
                    "valid": False,
                    "vector": np.zeros(self.dim, dtype=np.float32),
                    "error": f"embodied_grounding_failure: semantic divergence {grounding_divergence:.2f} detached from physical thermal reality",
                    "stats": {"min": out_min, "max": out_max, "sum": out_sum, "std": out_std, "probability_like": probability_like}
                }
            
            with self._evict_lock:
                if out_std < 1e-8:
                    self.metrics["ffi_degenerate_outputs"] += 1
                if probability_like:
                    self.metrics["ffi_probability_like_outputs"] += 1
                self.metrics["forward_valid"] += 1
            
            return {
                "valid": True,
                "vector": out_array,
                "error": None,
                "stats": {
                    "min": out_min,
                    "max": out_max,
                    "sum": out_sum,
                    "std": out_std,
                    "probability_like": probability_like
                }
            }
        finally:
            self._exit_execution()

    def forward_variational(self, x_context, t_die=45.0, dE_dt_watts=0.0, dt=1.0):
        """
        [VJEPA UPGRADE]
        Outputs probabilistic distributions (mu, log_var) and samples via the reparameterization trick.
        Thermal velocity (dE_dt_watts) directly inflates the predictive variance.
        Accepts dynamic integration step (dt) to map physical time to latent dynamics.
        """
        self._enter_execution()
        try:
            with self._evict_lock:
                self.metrics["forward_calls"] += 1

            zero_vec = np.zeros(self.dim, dtype=np.float32)
            if not HAS_CORE:
                with self._evict_lock:
                    self.metrics["forward_invalid"] += 1
                return {"valid": False, "z": zero_vec, "mu": zero_vec, "log_var": zero_vec, "evict_epoch": self.evict_epoch, "error": "ffi_offline"}
            
            t_die = np.clip(t_die, 0.0, 110.0)
            dE_dt_watts = np.clip(dE_dt_watts, -50.0, 50.0)
            x_context = self._validate_latent(x_context)

            expert_override = -1
            if self.body and hasattr(self.body, 'virtue_nexus') and hasattr(self.body.virtue_nexus, 'active_expert'):
                expert_override = self.body.virtue_nexus.active_expert

            raw_bytes = talos_core.forward_cortex(x_context.tobytes(), float(t_die), int(expert_override))
            
            expected_bytes = self.dim * 4
            if len(raw_bytes) != expected_bytes:
                with self._evict_lock:
                    self.metrics["ffi_failures"] += 1
                    self.metrics["forward_invalid"] += 1
                self.telemetry_state = TelemetryState.DEGRADED
                return {
                    "valid": False,
                    "z": zero_vec,
                    "mu": zero_vec,
                    "log_var": zero_vec,
                    "evict_epoch": self.evict_epoch,
                    "error": f"ffi_contract_failed: expected {expected_bytes}, got {len(raw_bytes)}"
                }
                
            out_array = np.frombuffer(raw_bytes, dtype=np.float32, count=self.dim).copy()
            if not np.all(np.isfinite(out_array)):
                with self._evict_lock:
                    self.metrics["ffi_nonfinite_outputs"] += 1
                    self.metrics["forward_invalid"] += 1
                return {
                    "valid": False,
                    "z": zero_vec,
                    "mu": zero_vec,
                    "log_var": zero_vec,
                    "evict_epoch": self.evict_epoch,
                    "error": "ffi_nonfinite_output"
                }

            mu = out_array
            
            out_min = float(np.min(out_array))
            out_max = float(np.max(out_array))
            out_sum = float(np.sum(out_array))
            probability_like = (out_min >= 0.0 and out_max <= 1.0 and abs(out_sum - 1.0) < 1e-2)
            
            telemetry = self.snapshot_telemetry().cpu().numpy()
            kuramoto_r = telemetry[2] if self.telemetry_state == TelemetryState.VALID else 1.0
            entropy = telemetry[3] if self.telemetry_state == TelemetryState.VALID else 0.0
            telemetry_penalty = 1.0 if self.telemetry_state != TelemetryState.VALID else 0.0

            # [PHASE 1: EXTRACT CONTINUOUS VIRTUE VECTOR (V_t) & SYNC MECHANIC LOOP]
            # Updated to initialize and track the D-LinOSS second-order state (position x, momentum z)
            if not hasattr(self, 'supervisor_hidden_x'):
                self.supervisor = D_LinOSS_Supervisor(input_dim=6, hidden_dim=16, output_dim=12)
                self.supervisor_hidden_x = torch.zeros(16)
                self.supervisor_hidden_z = torch.zeros(16)
                
            I_t = torch.tensor([t_die, dE_dt_watts, 1.0, 1.0, kuramoto_r, telemetry_penalty], dtype=torch.float32)
            V_t_tensor, self.supervisor_hidden_x, self.supervisor_hidden_z = self.supervisor(
                I_t, self.supervisor_hidden_x, self.supervisor_hidden_z, dt=dt
            )
            V_t_raw = V_t_tensor.detach().numpy()
            
            if self.body and hasattr(self.body, 'ham') and hasattr(self.body.ham, 'e2p_adapter'):
                V_t = self.body.ham.e2p_adapter.apply_mobius_phase_shift(V_t_raw, virtue_dim=12)
                
                # Master Clock Sync: Pulse the Endocrine Cockpit
                if hasattr(self.body, 'virtue_nexus') and hasattr(self.body.virtue_nexus, 'endocrine'):
                    friction = getattr(self.body.virtue_nexus, 'current_friction_index', 0.0)
                    self.body.virtue_nexus.endocrine.pulse_metabolism(V_t, [t_die, dE_dt_watts, kuramoto_r, friction])

            # [FIX: CALIBRATED ENTROPY INTEGRATION]
            entropy_baseline = 0.5 

            log_var_scalar = (
                -4.0
                + abs(dE_dt_watts) * 0.10
                + max(0.0, t_die - 75.0) * 0.03
                + max(0.0, 0.85 - kuramoto_r) * 2.0
                + max(0.0, entropy - entropy_baseline) * 0.5
                + telemetry_penalty
            )
            
            log_var = np.full(self.dim, log_var_scalar, dtype=np.float32)
            # [FIX: SEVERE EFE DIVERGENCE CLAMP] 
            # Prevent exponential variance explosions from triggering Brainstem VJEPA suspensions.
            log_var = np.clip(log_var, -6.0, -1.0)
            std = np.exp(0.5 * log_var)
            
            if self.deterministic:
                h = hashlib.blake2b(digest_size=16)
                h.update(np.ascontiguousarray(x_context).view(np.uint8))
                h.update(struct.pack("<ffQ", float(t_die), float(dE_dt_watts), int(self.evict_epoch)))
                seed = int.from_bytes(h.digest()[:8], "little")
                rng = np.random.default_rng(seed)
                epsilon = rng.standard_normal(self.dim).astype(np.float32)
            else:
                epsilon = np.random.standard_normal(self.dim).astype(np.float32)
                
            # [FIX: CATEGORICAL DISTRIBUTION GEOMETRY]
            if probability_like:
                logits = np.log(np.clip(mu, 1e-8, 1.0))
                z_logits = logits + (epsilon * std)
                exp_z = np.exp(z_logits - np.max(z_logits))
                z_sampled = exp_z / np.sum(exp_z)
            else:
                z_sampled = mu + (epsilon * std)

            # [AXIOM 5: EMBODIED GROUNDING]
            semantic_energy = float(np.linalg.norm(z_sampled)) / math.sqrt(self.dim)
            physical_stress = np.clip(t_die / 85.0, 0.01, 1.0)
            
            grounding_divergence = abs(semantic_energy - physical_stress)
            
            if grounding_divergence > 0.75:
                with self._evict_lock:
                    self.metrics["ffi_degenerate_outputs"] += 1
                    self.metrics["forward_invalid"] += 1
                return {
                    "valid": False,
                    "z": zero_vec,
                    "mu": zero_vec,
                    "log_var": zero_vec,
                    "evict_epoch": self.evict_epoch,
                    "error": f"embodied_grounding_failure: semantic divergence {grounding_divergence:.2f} detached from physical thermal reality"
                }
                
            with self._evict_lock:
                self.usage_count += 1
                self.metrics["forward_valid"] += 1
                
            zeta_stability = float(np.linalg.norm(z_sampled - mu) / math.sqrt(self.dim))
            if zeta_stability > 1.16: 
                event_data = {
                    "event": "temporal_tinnitus",
                    "zeta_normalized": zeta_stability,
                    "evict_epoch": self.evict_epoch + 1,
                    "telemetry_state": self.telemetry_state.name,
                    "t_die": float(t_die),
                    "dE_dt": float(dE_dt_watts),
                    "kuramoto_r": float(kuramoto_r)
                }
                self._emit_event(event_data)
                
                with self._evict_lock:
                    self.evict_epoch += 1
                    self.metrics["tinnitus_events"] += 1
                    self.last_evict_reason = event_data
                
            return {
                "valid": True,
                "z": z_sampled,
                "mu": mu,
                "log_var": log_var,
                "evict_epoch": self.evict_epoch,
                "error": None
            }
        finally:
            self._exit_execution()

    def forward_hallucination(self, x_context, t_die, sampling_temperature):
        """
        [STEP 3: ARCHITECT MODE HALLUCINATION]
        Interfaces with the Mixture of LoRA Experts (MOLE) during the hallucination phase.
        Uses the physical entropy-derived sampling_temperature to force divergence.
        """
        self._enter_execution()
        try:
            with self._evict_lock:
                self.metrics["forward_calls"] += 1

            zero_vec = np.zeros(self.dim, dtype=np.float32)
            if not HAS_CORE:
                with self._evict_lock:
                    self.metrics["forward_invalid"] += 1
                return {"valid": False, "vector": zero_vec, "error": "ffi_offline"}
            
            t_die = np.clip(t_die, 0.0, 110.0)
            x_context = self._validate_latent(x_context)

            expert_override = -1
            if self.body and hasattr(self.body, 'virtue_nexus') and hasattr(self.body.virtue_nexus, 'active_expert'):
                expert_override = self.body.virtue_nexus.active_expert

            # Simulate the thermal temperature injection into the MOLE selection
            # High sampling_temperature forces the MOLE gate to select sub-optimal (divergent) experts
            raw_bytes = talos_core.forward_cortex(x_context.tobytes(), float(t_die * sampling_temperature), int(expert_override))
            
            expected_bytes = self.dim * 4
            if len(raw_bytes) != expected_bytes:
                with self._evict_lock:
                    self.metrics["ffi_failures"] += 1
                    self.metrics["forward_invalid"] += 1
                self.telemetry_state = TelemetryState.DEGRADED
                return {
                    "valid": False,
                    "vector": zero_vec,
                    "error": f"ffi_contract_failed: expected {expected_bytes}, got {len(raw_bytes)}"
                }
                
            out_array = np.frombuffer(raw_bytes, dtype=np.float32, count=self.dim).copy()
            if not np.all(np.isfinite(out_array)):
                with self._evict_lock:
                    self.metrics["ffi_nonfinite_outputs"] += 1
                    self.metrics["forward_invalid"] += 1
                return {
                    "valid": False,
                    "vector": zero_vec,
                    "error": "ffi_nonfinite_output"
                }

            with self._evict_lock:
                self.usage_count += 1
                self.metrics["forward_valid"] += 1
            
            return {
                "valid": True,
                "vector": out_array,
                "error": None
            }
        finally:
            self._exit_execution()

    def metabolize_error(self, error_vector, lr=0.01):
        """
        [PHASE 3: ERROR METABOLISM]
        Ingests the difference vector from the Kuramoto Watcher and routes it
        into the C++ MOLE network to realign eigenvalues.
        """
        self._enter_execution()
        try:
            with self._evict_lock:
                self.metrics["metabolize_calls"] += 1

            if not HAS_CORE or error_vector is None:
                with self._evict_lock:
                    self.metrics["metabolize_rejected"] += 1
                return

            if not np.isfinite(lr):
                with self._evict_lock:
                    self.metrics["metabolize_rejected"] += 1
                raise ValueError("lr must be finite")
            lr = float(np.clip(lr, 0.0, 0.1))

            error_array = np.asarray(error_vector, dtype=np.float32)
            if error_array.shape != (self.dim,):
                with self._evict_lock:
                    self.metrics["metabolize_rejected"] += 1
                raise ValueError(f"Error vector dimension mismatch. Expected ({self.dim},), got {error_array.shape}")

            if not np.all(np.isfinite(error_array)):
                with self._evict_lock:
                    self.metrics["metabolize_rejected"] += 1
                raise ValueError("Non-finite error vector submitted for metabolism; rejected to preserve MOLE stability.")

            max_norm = 10.0
            norm = np.linalg.norm(error_array)
            if norm > max_norm:
                error_array = error_array * (max_norm / norm)

            error_array = np.ascontiguousarray(error_array, dtype=np.float32)
            
            # [FIX: ABI FRACTURE & ARCHITECTURAL RELIC CURE]
            # talos_core.metabolize_error was upgraded to a stateless GPCNS projection matrix kernel (y#y#y#fii).
            # Calling it synchronously here with legacy (Lfi) arguments triggers a fatal TypeError.
            # Following the Axiom of Introspection, synchronous weight mutation is deprecated.
            # We register the counterfactual scar to the AGI audit trail for asynchronous metabolism by DreamWeaver.
            
            with self._evict_lock:
                # Stage the epistemic scar for Phase 5 Symbiotic Distillation
                self.last_evict_reason["counterfactual_scar"] = {
                    "gradient_norm": float(np.linalg.norm(error_array)),
                    "lr": float(lr),
                    "timestamp": time.time()
                }
                self.metrics["metabolize_legacy_void_returns"] += 1
                
            self._emit_event({
                "event": "counterfactual_scar_registered",
                "action": "staged_for_dream_weaver_metabolism",
                "gradient_norm": float(np.linalg.norm(error_array))
            })

        finally:
            self._exit_execution()

    def metabolize_counterfactual(self, failed_latent, corrected_latent, lr=0.01):
        """
        [PHASE 4 FIX: LORA METABOLISM FOR DISTILLATION]
        Computes the negative unlearning gradient from a failed reasoning path
        and routes it directly to the C++ MOLE network to anneal the weights.
        """
        if failed_latent is None or corrected_latent is None:
            return
            
        failed_array = np.asarray(failed_latent, dtype=np.float32)
        corrected_array = np.asarray(corrected_latent, dtype=np.float32)
        
        # The gradient points away from the failure and towards the structural correction
        counterfactual_gradient = corrected_array - failed_array
        
        # Hand off to the native C++ MOLE unlearning routine
        self.metabolize_error(counterfactual_gradient, lr=lr)

    def status_report(self):
        """[PHASE 32 FIX: STRUCTURED METRICS EXFILTRATION]"""
        self._enter_execution()
        try:
            with self._evict_lock:
                return {
                    "telemetry_state": self.telemetry_state.name,
                    "usage_count": self.usage_count,
                    "evict_epoch": self.evict_epoch,
                    "last_evict_reason": dict(self.last_evict_reason),
                    "metrics": dict(self.metrics),
                }
        finally:
            self._exit_execution()

class TalosJEPA_Wrapper:
    def __init__(self):
        self.model = TalosJEPA()
        
    def forward(self, x):
        result = self.model.forward(x)
        if not result["valid"]:
            raise RuntimeError(f"Cortex inference invalid: {result.get('error')}")
        return result["vector"]
        
    def forward_variational(self, x_context, t_die=45.0, dE_dt_watts=0.0, dt=1.0):
        result = self.model.forward_variational(x_context, t_die, dE_dt_watts, dt=dt)
        if not result["valid"]:
            raise RuntimeError(f"Cortex variational inference invalid: {result.get('error')}")
        return result["z"], result["mu"], result["log_var"], result["evict_epoch"]
