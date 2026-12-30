import hashlib
import json
import math
import mmap
import os
import stat
import struct
import sys
import threading
import time
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn

WAVE14B_CORTEX_HARDENED = True

_CORTEX_DIR = Path(__file__).resolve().parent
_COG_ROOT = _CORTEX_DIR.parent
for _p in (str(_COG_ROOT), str(_CORTEX_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from telemetry_schema import (
    BiophysicalState,
    NPU_ABI_MAGIC,
    NpuBrainstemOverlay,
    emit_structured_log as emit_log,
    read_biophysical_state_safe,
)

# --- ARCHITECTURAL CONSTANTS ---
DIM_LATENT = 1024
NUM_PHYSICAL_CUS = 40  # Strix Halo Radeon 8060S Physical Compute Units
DEGRADATION_THRESHOLD = 0.85
TELEMETRY_SNAPSHOT_SCHEMA_VERSION = 2
TELEMETRY_SNAPSHOT_FIELDS = (
    "gradient_dvdt",
    "satisfaction",
    "kuramoto_r",
    "entropy",
    "certx_drift_d",
    "certx_tau_decay",
    "certx_zeta_stability",
)


class TelemetryState(Enum):
    VALID = 1
    DEGRADED = 2
    MISSING = 3


HAS_CORE = False
try:
    import talos_core
    HAS_CORE = True
except ImportError as _tc_err:
    emit_log("WARNING", "CORTEX", "C++ talos_core.so missing; running CPU fallback", error=str(_tc_err))

_CORE_INIT_LOCK = threading.Lock()
_CORE_INITIALIZED = False


def ensure_core_initialized():
    """Thread-safe lazy initialization of the C++ ROCm Cortex."""
    global _CORE_INITIALIZED
    if not HAS_CORE:
        raise RuntimeError("talos_core.so is missing; native cortex cannot initialize.")

    with _CORE_INIT_LOCK:
        if not _CORE_INITIALIZED:
            required_symbols = ["status", "init_cortex", "forward_cortex"]
            missing = [s for s in required_symbols if not hasattr(talos_core, s)]
            if missing:
                raise RuntimeError(f"Native talos_core ABI missing critical symbols: {missing}")

            core_status = str(talos_core.status()).strip()
            valid_states = {"OK", "ACTIVE (RDNA 3.5 UMA)", "ACTIVE", "OFFLINE"}
            if core_status not in valid_states:
                raise RuntimeError(f"Native Cortex ABI mismatch: {core_status}")

            talos_core.init_cortex()
            _CORE_INITIALIZED = True
            emit_log("INFO", "CORTEX", "Native C++ Cortex linked", status=core_status)


class _ReadOnlyTLS2Mapper:
    """OS-enforced O_RDONLY | O_NOFOLLOW 256B TLS2 SHM mapper (zero writes, zero resource_tracker leak)."""

    TLS2_BYTES = 256

    def __init__(self, shm_path: str = "/dev/shm/talos_telemetry"):
        self.shm_path = str(shm_path)
        self._lock = threading.Lock()
        self._fd: Optional[int] = None
        self._mm: Optional[mmap.mmap] = None
        self._ino: Optional[int] = None

    def _ensure_mapped(self) -> bool:
        try:
            st = os.stat(self.shm_path, follow_symlinks=False)
            if not stat.S_ISREG(st.st_mode) or st.st_size < self.TLS2_BYTES:
                return False
            if self._mm is not None and self._ino == st.st_ino:
                return True
            self._close_unlocked()
            fd = os.open(self.shm_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
            try:
                st_fd = os.fstat(fd)
                if not stat.S_ISREG(st_fd.st_mode) or st_fd.st_size < self.TLS2_BYTES:
                    os.close(fd)
                    return False
                mm = mmap.mmap(fd, self.TLS2_BYTES, access=mmap.ACCESS_READ)
            except Exception:
                os.close(fd)
                raise
            self._fd = fd
            self._mm = mm
            self._ino = st_fd.st_ino
            return True
        except FileNotFoundError:
            return False
        except Exception as exc:
            emit_log("WARNING", "CORTEX_TLS2", "Failed to map read-only TLS2 SHM", error=str(exc))
            return False

    def read_verified(self, max_retries: int = 8):
        with self._lock:
            if not self._ensure_mapped() or self._mm is None:
                return None, False, False
            try:
                return read_biophysical_state_safe(self._mm, max_retries=max_retries)
            except Exception as exc:
                emit_log("WARNING", "CORTEX_TLS2", "TLS2 seqlock read failed", error=str(exc))
                return None, True, False

    def _close_unlocked(self):
        if self._mm is not None:
            try:
                self._mm.close()
            except Exception as exc:
                emit_log("WARNING", "CORTEX_TLS2", "TLS2 mmap close failed", error=str(exc))
            self._mm = None
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError as exc:
                emit_log("WARNING", "CORTEX_TLS2", "TLS2 fd close failed", error=str(exc))
            self._fd = None
        self._ino = None

    def close(self):
        with self._lock:
            self._close_unlocked()

    def __del__(self):
        self.close()


class D_LinOSS_Supervisor(nn.Module):
    """Damped Linear Oscillatory State-Space (D-LinOSS) Supervisor."""

    def __init__(self, input_dim: int = 6, hidden_dim: int = 16, output_dim: int = 12, cerberus_ref=None):
        super().__init__()
        self.input_dim = int(input_dim)
        self.A = nn.Parameter(torch.ones(hidden_dim))
        self.G = nn.Parameter(torch.ones(hidden_dim))
        self.B = nn.Parameter(torch.ones(hidden_dim))
        self.cerberus = cerberus_ref
        self.semantic_load_weight = nn.Parameter(torch.tensor(0.45))
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.out_proj = nn.Sequential(nn.Linear(hidden_dim, output_dim), nn.Sigmoid())

    def predict_and_throttle(self, syntax_complexity_score: float):
        if self.cerberus and hasattr(self.cerberus, "t_cpu"):
            predicted_t = self.cerberus.t_cpu + (syntax_complexity_score * self.semantic_load_weight.item())
            if predicted_t > 60.0 and hasattr(self.cerberus, "bias"):
                self.cerberus.bias += 8.0

    def forward(self, I_t, x_t, z_t, dt: float = 1.0):
        if I_t.shape[-1] != self.input_dim:
            raise ValueError(f"D_LinOSS_Supervisor requires {self.input_dim}D telemetry, got {I_t.shape[-1]}D")
        dt = float(max(0.0, min(1.0, float(dt))))
        A_pos = torch.abs(self.A) + 1e-6
        G_pos = torch.abs(self.G) + 1e-6
        u_t = self.input_proj(I_t)
        S_inv = 1.0 / (1.0 + dt * G_pos)
        z_next = S_inv * (z_t + dt * (-A_pos * x_t + self.B * u_t))
        x_next = x_t + dt * z_next
        x_next = torch.clamp(torch.nan_to_num(x_next, nan=0.0, posinf=1.0, neginf=-1.0), -10.0, 10.0)
        z_next = torch.clamp(torch.nan_to_num(z_next, nan=0.0, posinf=1.0, neginf=-1.0), -10.0, 10.0)
        V_t = self.out_proj(x_next)
        return V_t, x_next, z_next

    def evaluate_somatic_divergence(self, z_intended: torch.Tensor, z_proprioceptive: torch.Tensor):
        M_s = float(torch.mean(torch.abs(z_intended - z_proprioceptive)).item())
        return bool(M_s > 0.01), M_s


class HOSA_BCNN(nn.Module):
    """Bispectrum-based CNN for SPO relational extraction."""

    def __init__(self, seq_len: int = 256, d_k: int = 128):
        super().__init__()
        self.d_k = int(d_k)
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=5, padding=2)
        self.pool2 = nn.MaxPool2d(kernel_size=5, stride=1, padding=1)
        self.dropout = nn.Dropout(p=0.3)
        self.fc = nn.Linear(32 * seq_len * seq_len, 3)

    def compute_bispectrum(self, A):
        fft_A = torch.fft.rfft2(A)
        bispectrum = torch.abs(fft_A) ** 3
        return torch.nn.functional.interpolate(
            bispectrum.unsqueeze(0).unsqueeze(0), size=A.shape, mode="bilinear"
        )

    def forward(self, Q, K):
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        A = torch.softmax(scores, dim=-1)
        x = self.dropout(self.pool1(torch.relu(self.conv1(self.compute_bispectrum(A)))))
        x = self.dropout(self.pool2(torch.relu(self.conv2(x))))
        return torch.sigmoid(self.fc(x.view(x.size(0), -1)))


class TalosJEPA:
    """
    Joint-Embedding Predictive Architecture (Wave 14B-3 Hardened).
    - Strictly O_RDONLY 256B TLS2 mapping with abi_ok enforcement.
    - PEP 703 No-GIL per-instance RNG (zero legacy np.random.*).
    - Missing `import time` fixed; zero silent except:pass.
    """

    def __init__(self, embodiment=None, tls2_shm_path: str = "/dev/shm/talos_telemetry", skip_core_init: bool = False):
        if not skip_core_init:
            ensure_core_initialized()

        self.hosa_bcnn = HOSA_BCNN(seq_len=256, d_k=128)
        self.body = embodiment
        self.dim = DIM_LATENT
        self.usage_count = 0
        self.evict_epoch = 0
        self.telemetry_state = TelemetryState.MISSING
        self.deterministic = False
        self._rng = np.random.default_rng()
        self.last_evict_reason: Dict[str, Any] = {}

        self.silicon_tissue_map = np.zeros(NUM_PHYSICAL_CUS, dtype=np.float32)
        self.spatial_routing_mask = np.ones(NUM_PHYSICAL_CUS, dtype=np.float32)
        self._topology_lock = threading.Lock()

        self._tls2_mapper = _ReadOnlyTLS2Mapper(shm_path=tls2_shm_path)
        snap, torn, abi_ok = self._tls2_mapper.read_verified(max_retries=4)
        self.telemetry_mapped = (snap is not None and not torn and abi_ok)
        self.telemetry_state = TelemetryState.VALID if self.telemetry_mapped else TelemetryState.MISSING

        self._telemetry_buf = np.zeros(7, dtype=np.float64)
        self._telemetry_tensor_view = torch.from_numpy(self._telemetry_buf)
        self._evict_lock = threading.Lock()

        self._closed = False
        self._lifecycle_lock = threading.RLock()
        self._lifecycle_cond = threading.Condition(self._lifecycle_lock)
        self._inflight = 0

        self.metrics = {
            "ffi_failures": 0,
            "ffi_nonfinite_outputs": 0,
            "ffi_zero_outputs": 0,
            "ffi_degenerate_outputs": 0,
            "ffi_probability_like_outputs": 0,
            "telemetry_missing_reads": 0,
            "telemetry_torn_reads": 0,
            "telemetry_abi_rejects": 0,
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
        emit_log("INFO", "CORTEX_EVENT", str(event_data.get("event", "cortex_event")), **event_data)

    def _enter_execution(self):
        with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("TalosJEPA Cortex is closed. Execution refused.")
            self._inflight += 1

    def _exit_execution(self):
        with self._lifecycle_lock:
            self._inflight -= 1
            if self._inflight == 0:
                self._lifecycle_cond.notify_all()

    def close(self):
        with self._lifecycle_lock:
            self._closed = True
            while self._inflight > 0:
                self._lifecycle_cond.wait()
            self.telemetry_mapped = False
            self._telemetry_tensor_view = None
            self._telemetry_buf = None
            self._tls2_mapper.close()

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
        if self._telemetry_buf is None or self._telemetry_tensor_view is None:
            raise RuntimeError("Telemetry buffers unavailable; cortex is closed.")
        self._telemetry_buf.fill(0.0)
        return self._telemetry_tensor_view.clone()

    def snapshot_telemetry(self):
        """Strictly O_RDONLY 256B TLS2 read enforcing both seqlock consistency AND abi_ok."""
        self._enter_execution()
        try:
            snap, torn, abi_ok = self._tls2_mapper.read_verified(max_retries=8)
            if snap is None and not torn and not abi_ok:
                self.telemetry_mapped = False
                self.telemetry_state = TelemetryState.MISSING
                with self._evict_lock:
                    self.metrics["telemetry_missing_reads"] += 1
                return self._safe_zero_telemetry()

            if torn:
                self.telemetry_state = TelemetryState.DEGRADED
                with self._evict_lock:
                    self.metrics["telemetry_torn_reads"] += 1
                return self._safe_zero_telemetry()

            if not abi_ok or snap is None:
                self.telemetry_state = TelemetryState.DEGRADED
                with self._evict_lock:
                    self.metrics["telemetry_abi_rejects"] += 1
                return self._safe_zero_telemetry()

            values = np.array([
                float(snap.gradient_dvdt),
                float(snap.satisfaction),
                float(snap.kuramoto_r),
                float(snap.entropy),
                float(snap.certx_drift_d),
                float(snap.certx_tau_decay),
                float(snap.certx_zeta_stability),
            ], dtype=np.float64)
            if not np.all(np.isfinite(values)):
                self.telemetry_state = TelemetryState.DEGRADED
                with self._evict_lock:
                    self.metrics["telemetry_nonfinite_reads"] += 1
                return self._safe_zero_telemetry()

            if self.telemetry_state == TelemetryState.DEGRADED:
                with self._evict_lock:
                    self.metrics["telemetry_recoveries"] += 1
            self.telemetry_mapped = True
            self.telemetry_state = TelemetryState.VALID
            self._telemetry_buf[:] = values
            return self._telemetry_tensor_view.clone()
        finally:
            self._exit_execution()

    def snapshot_npu_overlay(self) -> dict:
        """Strictly O_RDONLY 256B TLS2 read of NpuBrainstemOverlay enforcing abi_ok."""
        self._enter_execution()
        try:
            snap, torn, abi_ok = self._tls2_mapper.read_verified(max_retries=8)
            if torn or (not abi_ok) or snap is None:
                return {"valid": False, "abi_ok": False, "thermal_token": 100, "brake_vote": 0}
            ov = NpuBrainstemOverlay.from_buffer_copy(snap._tail)
            return {
                "valid": True,
                "abi_ok": True,
                "abi_magic": hex(int(ov.abi_magic)),
                "t_cpu_c": float(snap.t_cpu),
                "dT_dt": float(snap.dT_dt),
                # talos_npu_daemon.cpp:1467 writes deviation = t_pred_5s - T_warn (negative = safe);
                # thermal margin is T_warn - t_pred_5s (positive = safe headroom remaining).
                "t_pred_deviation_c": float(snap.projected_constraint_deviation[0]),
                "t_pred_margin_c": -float(snap.projected_constraint_deviation[0]),
                "kuramoto_r": float(snap.kuramoto_r),
                "pkg_power_mw": int(snap.ebpf_pkg_power_mw),
                "npu_active_cols": int(snap.ebpf_npu_active_cols),
                "npu_cycle_count": int(ov.npu_cycle_count),
                "npu_last_disp_us": int(ov.npu_last_disp_us),
                "npu_p99_disp_us": int(ov.npu_p99_disp_us),
                "npu_free_energy": float(ov.npu_free_energy),
                "npu_brake_vote": int(ov.npu_brake_vote),
                "thermal_token": int(ov.npu_thermal_token),
                "health_flags": int(ov.npu_health_flags),
            }
        finally:
            self._exit_execution()

    def manual_prune(self, start_idx: int, end_idx: int):
        self._enter_execution()
        try:
            if HAS_CORE and hasattr(talos_core, "manual_prune_kv"):
                talos_core.manual_prune_kv(int(start_idx), int(end_idx))
                emit_log("INFO", "CORTEX", "KV-Cache surgically pruned", start_idx=start_idx, end_idx=end_idx)
        finally:
            self._exit_execution()

    def mutate_attention_span_inplace(self, q, k, wormhole_idx: int = 0, excised_count: float = 1.0):
        self._enter_execution()
        try:
            if HAS_CORE and q.is_cuda:
                self._validate_rope_tensor("Query (q)", q)
                self._validate_rope_tensor("Key (k)", k)
                if k is not None and k.shape[-2:] != q.shape[-2:]:
                    raise ValueError("Query and Key tensors must share sequence and head geometry")
                seq_len, head_dim = q.shape[-2], q.shape[-1]
                telemetry_snapshot = self.snapshot_telemetry()
                drift = float(telemetry_snapshot[4].item())
                effective_excised = excised_count * max(1.0, drift * 10.0)
                if hasattr(talos_core, "mutate_rope") and k is not None:
                    talos_core.mutate_rope(k.data_ptr(), seq_len, head_dim, wormhole_idx, float(effective_excised))
            return q, k
        finally:
            self._exit_execution()

    def recalculate_rope_embeddings(self, new_seq_len: int):
        self._enter_execution()
        try:
            if HAS_CORE and hasattr(talos_core, "recalculate_rope"):
                talos_core.recalculate_rope(int(new_seq_len), int(self.dim))
        finally:
            self._exit_execution()

    def forward(self, x_context, t_die: float = 45.0):
        self._enter_execution()
        try:
            with self._evict_lock:
                self.metrics["forward_calls"] += 1
            if not HAS_CORE:
                with self._evict_lock:
                    self.metrics["forward_invalid"] += 1
                return {"valid": False, "vector": np.zeros(self.dim, dtype=np.float32), "error": "ffi_offline"}

            t_die = float(np.clip(t_die, 0.0, 110.0))
            x_context = self._validate_latent(x_context)

            with self._topology_lock:
                if t_die > 85.0:
                    stress_factor = (t_die - 85.0) * 0.0001
                    snap_t = self.snapshot_telemetry()
                    ent_val = float(snap_t[3].item()) if self.telemetry_state == TelemetryState.VALID else 0.5
                    active_cus = min(max(int(ent_val * NUM_PHYSICAL_CUS), 1), NUM_PHYSICAL_CUS)
                    self.silicon_tissue_map[:active_cus] += stress_factor
                    damaged = np.where(self.silicon_tissue_map > DEGRADATION_THRESHOLD)[0]
                    if len(damaged) > 0:
                        self.spatial_routing_mask[damaged] = 0.0
                        self._emit_event({"event": "tissue_necrosis_detected", "damaged_cus": damaged.tolist()})

            if hasattr(talos_core, "forward_cortex_spatial"):
                raw_bytes = talos_core.forward_cortex_spatial(
                    x_context.tobytes(), float(t_die), self.spatial_routing_mask.tobytes()
                )
            else:
                expert_override = -1
                if self.body and hasattr(self.body, "virtue_nexus") and hasattr(self.body.virtue_nexus, "active_expert"):
                    expert_override = int(self.body.virtue_nexus.active_expert)
                raw_bytes = talos_core.forward_cortex(x_context.tobytes(), float(t_die), expert_override)

            expected_bytes = self.dim * 4
            if len(raw_bytes) != expected_bytes:
                with self._evict_lock:
                    self.metrics["ffi_failures"] += 1
                    self.metrics["forward_invalid"] += 1
                self.telemetry_state = TelemetryState.DEGRADED
                return {"valid": False, "vector": np.zeros(self.dim, dtype=np.float32), "error": "ffi_contract_failed"}

            out_array = np.frombuffer(raw_bytes, dtype=np.float32, count=self.dim).copy()
            if not np.all(np.isfinite(out_array)):
                with self._evict_lock:
                    self.metrics["ffi_nonfinite_outputs"] += 1
                    self.metrics["forward_invalid"] += 1
                return {"valid": False, "vector": np.zeros(self.dim, dtype=np.float32), "error": "ffi_nonfinite_output"}

            out_min, out_max = float(np.min(out_array)), float(np.max(out_array))
            out_sum, out_std = float(np.sum(out_array)), float(np.std(out_array))
            probability_like = (out_min >= 0.0 and out_max <= 1.0 and abs(out_sum - 1.0) < 1e-2)

            semantic_energy = float(np.linalg.norm(out_array)) / math.sqrt(self.dim)
            physical_stress = float(np.clip(t_die / 85.0, 0.01, 1.0))
            grounding_divergence = abs(semantic_energy - physical_stress)
            if grounding_divergence > 0.75:
                with self._evict_lock:
                    self.metrics["ffi_degenerate_outputs"] += 1
                    self.metrics["forward_invalid"] += 1
                return {
                    "valid": False,
                    "vector": np.zeros(self.dim, dtype=np.float32),
                    "error": f"embodied_grounding_failure:{grounding_divergence:.2f}",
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
                "stats": {"min": out_min, "max": out_max, "sum": out_sum, "std": out_std, "probability_like": probability_like},
            }
        finally:
            self._exit_execution()

    def forward_variational(self, x_context, t_die: float = 45.0, dE_dt_watts: float = 0.0, dt: float = 1.0):
        self._enter_execution()
        try:
            with self._evict_lock:
                self.metrics["forward_calls"] += 1

            zero_vec = np.zeros(self.dim, dtype=np.float32)
            if not HAS_CORE:
                with self._evict_lock:
                    self.metrics["forward_invalid"] += 1
                return {"valid": False, "z": zero_vec, "mu": zero_vec, "log_var": zero_vec, "evict_epoch": self.evict_epoch, "error": "ffi_offline"}

            t_die = float(np.clip(t_die, 0.0, 110.0))
            dE_dt_watts = float(np.clip(dE_dt_watts, -50.0, 50.0))
            x_context = self._validate_latent(x_context)

            expert_override = -1
            if self.body and hasattr(self.body, "virtue_nexus") and hasattr(self.body.virtue_nexus, "active_expert"):
                expert_override = int(self.body.virtue_nexus.active_expert)

            raw_bytes = talos_core.forward_cortex(x_context.tobytes(), float(t_die), expert_override)
            expected_bytes = self.dim * 4
            if len(raw_bytes) != expected_bytes:
                with self._evict_lock:
                    self.metrics["ffi_failures"] += 1
                    self.metrics["forward_invalid"] += 1
                return {"valid": False, "z": zero_vec, "mu": zero_vec, "log_var": zero_vec, "evict_epoch": self.evict_epoch, "error": "ffi_contract_failed"}

            mu = np.frombuffer(raw_bytes, dtype=np.float32, count=self.dim).copy()
            if not np.all(np.isfinite(mu)):
                with self._evict_lock:
                    self.metrics["ffi_nonfinite_outputs"] += 1
                    self.metrics["forward_invalid"] += 1
                return {"valid": False, "z": zero_vec, "mu": zero_vec, "log_var": zero_vec, "evict_epoch": self.evict_epoch, "error": "ffi_nonfinite_output"}

            out_min, out_max, out_sum = float(np.min(mu)), float(np.max(mu)), float(np.sum(mu))
            probability_like = (out_min >= 0.0 and out_max <= 1.0 and abs(out_sum - 1.0) < 1e-2)

            telemetry = self.snapshot_telemetry().cpu().numpy()
            kuramoto_r = float(telemetry[2]) if self.telemetry_state == TelemetryState.VALID else 1.0
            entropy = float(telemetry[3]) if self.telemetry_state == TelemetryState.VALID else 0.0
            telemetry_penalty = 1.0 if self.telemetry_state != TelemetryState.VALID else 0.0

            if not hasattr(self, "supervisor_hidden_x"):
                self.supervisor = D_LinOSS_Supervisor(input_dim=6, hidden_dim=16, output_dim=12)
                self.supervisor_hidden_x = torch.zeros(16)
                self.supervisor_hidden_z = torch.zeros(16)

            I_t = torch.tensor([t_die, dE_dt_watts, 1.0, 1.0, kuramoto_r, telemetry_penalty], dtype=torch.float32)
            V_t_tensor, self.supervisor_hidden_x, self.supervisor_hidden_z = self.supervisor(
                I_t, self.supervisor_hidden_x, self.supervisor_hidden_z, dt=dt
            )
            V_t_raw = V_t_tensor.detach().numpy().astype(np.float32)

            # Direct normalized 12D simplex (excised dead 240 MiB HrrMlpAdapter dependency)
            if self.body and hasattr(self.body, "virtue_nexus") and hasattr(self.body.virtue_nexus, "endocrine"):
                exp_v = np.exp(V_t_raw - float(np.max(V_t_raw)))
                V_t = (exp_v / (float(np.sum(exp_v)) + 1e-9)).astype(np.float32)
                friction = float(getattr(self.body.virtue_nexus, "current_friction_index", 0.0))
                self.body.virtue_nexus.endocrine.pulse_metabolism(V_t, [t_die, dE_dt_watts, kuramoto_r, friction])

            log_var_scalar = (
                -4.0
                + abs(dE_dt_watts) * 0.10
                + max(0.0, t_die - 75.0) * 0.03
                + max(0.0, 0.85 - kuramoto_r) * 2.0
                + max(0.0, entropy - 0.5) * 0.5
                + telemetry_penalty
            )
            log_var = np.clip(np.full(self.dim, log_var_scalar, dtype=np.float32), -6.0, -1.0)
            std = np.exp(0.5 * log_var)

            if self.deterministic:
                h = hashlib.blake2b(digest_size=16)
                h.update(np.ascontiguousarray(x_context).view(np.uint8))
                h.update(struct.pack("<ffQ", float(t_die), float(dE_dt_watts), int(self.evict_epoch)))
                seed = int.from_bytes(h.digest()[:8], "little")
                epsilon = np.random.default_rng(seed).standard_normal(self.dim).astype(np.float32)
            else:
                epsilon = self._rng.standard_normal(self.dim).astype(np.float32)

            if probability_like:
                z_logits = np.log(np.clip(mu, 1e-8, 1.0)) + (epsilon * std)
                exp_z = np.exp(z_logits - float(np.max(z_logits)))
                z_sampled = (exp_z / (float(np.sum(exp_z)) + 1e-9)).astype(np.float32)
            else:
                z_sampled = (mu + (epsilon * std)).astype(np.float32)

            semantic_energy = float(np.linalg.norm(z_sampled)) / math.sqrt(self.dim)
            physical_stress = float(np.clip(t_die / 85.0, 0.01, 1.0))
            if abs(semantic_energy - physical_stress) > 0.75:
                with self._evict_lock:
                    self.metrics["ffi_degenerate_outputs"] += 1
                    self.metrics["forward_invalid"] += 1
                return {"valid": False, "z": zero_vec, "mu": zero_vec, "log_var": zero_vec, "evict_epoch": self.evict_epoch, "error": "embodied_grounding_failure"}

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
                }
                self._emit_event(event_data)
                with self._evict_lock:
                    self.evict_epoch += 1
                    self.metrics["tinnitus_events"] += 1
                    self.last_evict_reason = event_data

            return {"valid": True, "z": z_sampled, "mu": mu, "log_var": log_var, "evict_epoch": self.evict_epoch, "error": None}
        finally:
            self._exit_execution()

    def forward_hallucination(self, x_context, t_die: float, sampling_temperature: float):
        self._enter_execution()
        try:
            with self._evict_lock:
                self.metrics["forward_calls"] += 1
            zero_vec = np.zeros(self.dim, dtype=np.float32)
            if not HAS_CORE:
                with self._evict_lock:
                    self.metrics["forward_invalid"] += 1
                return {"valid": False, "vector": zero_vec, "error": "ffi_offline"}
            t_die = float(np.clip(t_die, 0.0, 110.0))
            x_context = self._validate_latent(x_context)
            expert_override = -1
            if self.body and hasattr(self.body, "virtue_nexus") and hasattr(self.body.virtue_nexus, "active_expert"):
                expert_override = int(self.body.virtue_nexus.active_expert)
            raw_bytes = talos_core.forward_cortex(x_context.tobytes(), float(t_die * sampling_temperature), expert_override)
            if len(raw_bytes) != self.dim * 4:
                with self._evict_lock:
                    self.metrics["ffi_failures"] += 1
                    self.metrics["forward_invalid"] += 1
                return {"valid": False, "vector": zero_vec, "error": "ffi_contract_failed"}
            out_array = np.frombuffer(raw_bytes, dtype=np.float32, count=self.dim).copy()
            if not np.all(np.isfinite(out_array)):
                with self._evict_lock:
                    self.metrics["ffi_nonfinite_outputs"] += 1
                    self.metrics["forward_invalid"] += 1
                return {"valid": False, "vector": zero_vec, "error": "ffi_nonfinite_output"}
            with self._evict_lock:
                self.usage_count += 1
                self.metrics["forward_valid"] += 1
            return {"valid": True, "vector": out_array, "error": None}
        finally:
            self._exit_execution()

    def metabolize_error(self, error_vector, lr: float = 0.01):
        """Stage counterfactual gradient scar for asynchronous DreamWeaver metabolism."""
        self._enter_execution()
        try:
            with self._evict_lock:
                self.metrics["metabolize_calls"] += 1
            if error_vector is None:
                with self._evict_lock:
                    self.metrics["metabolize_rejected"] += 1
                return
            if not math.isfinite(lr):
                with self._evict_lock:
                    self.metrics["metabolize_rejected"] += 1
                raise ValueError("lr must be finite")
            lr = float(np.clip(lr, 0.0, 0.1))

            error_array = np.asarray(error_vector, dtype=np.float32)
            if error_array.shape != (self.dim,) or not np.all(np.isfinite(error_array)):
                with self._evict_lock:
                    self.metrics["metabolize_rejected"] += 1
                raise ValueError(f"Invalid error_vector shape/finiteness: {error_array.shape}")

            norm = float(np.linalg.norm(error_array))
            if norm > 10.0:
                error_array = error_array * np.float32(10.0 / norm)

            with self._evict_lock:
                self.last_evict_reason["counterfactual_scar"] = {
                    "gradient_norm": float(np.linalg.norm(error_array)),
                    "lr": float(lr),
                    "timestamp": time.monotonic(),
                }
                self.metrics["metabolize_legacy_void_returns"] += 1

            self._emit_event({
                "event": "counterfactual_scar_registered",
                "action": "staged_for_dream_weaver_metabolism",
                "gradient_norm": float(np.linalg.norm(error_array)),
            })
        finally:
            self._exit_execution()

    def metabolize_counterfactual(self, failed_latent, corrected_latent, lr: float = 0.01):
        if failed_latent is None or corrected_latent is None:
            return
        self.metabolize_error(
            np.asarray(corrected_latent, dtype=np.float32) - np.asarray(failed_latent, dtype=np.float32),
            lr=lr,
        )

    def status_report(self) -> Dict[str, Any]:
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

    def forward_variational(self, x_context, t_die: float = 45.0, dE_dt_watts: float = 0.0, dt: float = 1.0):
        result = self.model.forward_variational(x_context, t_die, dE_dt_watts, dt=dt)
        if not result["valid"]:
            raise RuntimeError(f"Cortex variational inference invalid: {result.get('error')}")
        return result["z"], result["mu"], result["log_var"], result["evict_epoch"]
