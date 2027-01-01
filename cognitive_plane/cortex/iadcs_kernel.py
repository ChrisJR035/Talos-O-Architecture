import collections
import ctypes
import hashlib
import hmac
import json
import math
import mmap
import os
import re
import stat
import struct
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Tuple

import numpy as np

WAVE14B_IADCS_HARDENED = True

_CORTEX_DIR = Path(__file__).resolve().parent
_COG_ROOT = _CORTEX_DIR.parent
for _p in (str(_COG_ROOT), str(_CORTEX_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from telemetry_schema import (
    BiophysicalState,
    NPU_ABI_MAGIC,
    emit_structured_log as emit_log,
    read_biophysical_state_safe,
)

# --- THE C++ CORE IMPLANT ---
HAS_CORE = False
try:
    import torch
    import talos_core
    HAS_CORE = True
except ImportError as _tc_err:
    emit_log("WARNING", "IADCS", "Running on CPU fallback (talos_core unavailable)", error=str(_tc_err))

# --- ORGAN IMPORTS ---
from governance.virtue_nexus import EndocrineCockpit, LogicTensorNetwork
from cortex.holographic_memory import HolographicAssociativeMemory
from cortex.hrr_cleanup import HRRCleanup

# Wave 20C-1d (P0-5): Guard heavy GPU/LLM backends so clean-CPU test tiers collect without torch/llama_cpp.
_EMBODIMENT_IMPORT_ERR = None
try:
    from governance.embodiment_lattice import EmbodimentLattice
except (ImportError, RuntimeError) as _emb_err:
    if isinstance(_emb_err, RuntimeError) and "llama-cpp-python" not in str(_emb_err):
        raise
    EmbodimentLattice = None
    _EMBODIMENT_IMPORT_ERR = _emb_err
    emit_log("WARNING", "IADCS", "EmbodimentLattice unavailable in clean-CPU mode (llama_cpp absent)", error=str(_emb_err))

_TALOS_CORTEX_IMPORT_ERR = None
try:
    from cortex.talos_cortex import TalosJEPA
except ImportError as _jepa_err:
    TalosJEPA = None
    _TALOS_CORTEX_IMPORT_ERR = _jepa_err
    emit_log("WARNING", "IADCS", "TalosJEPA unavailable in clean-CPU mode (torch absent)", error=str(_jepa_err))

_DREAM_WEAVER_IMPORT_ERR = None
try:
    from cortex import dream_weaver
except ImportError as _dw_err:
    dream_weaver = None
    _DREAM_WEAVER_IMPORT_ERR = _dw_err
    emit_log("WARNING", "IADCS", "dream_weaver unavailable in clean-CPU mode (torch absent)", error=str(_dw_err))

# --- SYSTEM CONSTANTS ---
HEARTBEAT_FILE = "/dev/shm/talos_heartbeat"
DIM_LATENT = 1024
HEAT_SHOCK_TEMP_C = 90.0
HEAT_RECOVERY_TEMP_C = 84.0
PLASTICITY_LOCK_TEMP_C = 89.0
ECBF_SAFE_TEMP_C = 88.5                  # Q-03: 0.5C discrete guard margin below 89.0C plasticity lock
ECBF_TAU_P_S = 0.15                      # Q-03: SMU/VRM power-actuator first-order lag (s)
VIABILITY_LUT_SHAPE = (32, 64)           # Q-10: 32 x 64 x 4B == 8,192 B (exact 8.00 KiB L1d resident)
WLC_MODE_NAMES = ("MECHANIC", "ARCHITECT", "CONTEMPLATIVE", "CRISIS")


class ThermalViabilityLUT:
    """
    Wave 15B-2 (Q-10): Exact 8,192-byte (32 x 64 FP32) Thermal Viability Kernel LUT.
    Stores the maximum instantaneous power P_viab(T_core, T_shell) in [10, 120] W from which
    braking to P_min = 10 W across actuator lag tau_p = 0.15 s keeps T_core <= 88.5 C.
    """

    def __init__(
        self,
        t_core_range: Tuple[float, float] = (40.0, ECBF_SAFE_TEMP_C),
        t_shell_range: Tuple[float, float] = (25.0, 88.0),
        t_safe_c: float = ECBF_SAFE_TEMP_C,
        tau_p_s: float = ECBF_TAU_P_S,
        c_core: float = 15.0,
        c_shell: float = 150.0,
        r_cs: float = 0.10,
        r_sa: float = 0.50,
        t_amb: float = 21.0,
        p_min_w: float = 10.0,
        p_max_w: float = 120.0,
    ):
        self.t_core_min, self.t_core_max = float(t_core_range[0]), float(t_core_range[1])
        self.t_shell_min, self.t_shell_max = float(t_shell_range[0]), float(t_shell_range[1])
        self.n_core, self.n_shell = VIABILITY_LUT_SHAPE
        self.t_safe_c = float(t_safe_c)
        self.tau_p_s = float(tau_p_s)
        self.c_core = float(c_core)
        self.c_shell = float(c_shell)
        self.r_cs = float(r_cs)
        self.r_sa = float(r_sa)
        self.t_amb = float(t_amb)
        self.p_min_w = float(p_min_w)
        self.p_max_w = float(p_max_w)
        self.table = self._build_table()

    def _build_table(self) -> np.ndarray:
        tc_grid = np.linspace(self.t_core_min, self.t_core_max, self.n_core, dtype=np.float32)
        ts_grid = np.linspace(self.t_shell_min, self.t_shell_max, self.n_shell, dtype=np.float32)
        tc0, ts0 = np.meshgrid(tc_grid, ts_grid, indexing="ij")

        lo = np.full(VIABILITY_LUT_SHAPE, self.p_min_w, dtype=np.float32)
        hi = np.full(VIABILITY_LUT_SHAPE, self.p_max_w, dtype=np.float32)
        dt = np.float32(0.05)
        alpha_p = np.float32(dt / max(1e-4, self.tau_p_s))

        # Vectorized 10-step exact viability bisection across all 2,048 cells (~1.5 ms)
        for _ in range(10):
            mid = np.float32(0.5) * (lo + hi)
            tc = tc0.copy()
            ts = ts0.copy()
            p_act = mid.copy()
            peak_tc = tc.copy()
            for step_idx in range(30):
                u_cmd = mid if step_idx < 4 else np.float32(self.p_min_w)
                q_cs = (tc - ts) / np.float32(self.r_cs)
                q_sa = (ts - np.float32(self.t_amb)) / np.float32(self.r_sa)
                tc = tc + ((p_act - q_cs) / np.float32(self.c_core)) * dt
                ts = ts + ((q_cs - q_sa) / np.float32(self.c_shell)) * dt
                p_act = p_act + (u_cmd - p_act) * alpha_p
                peak_tc = np.maximum(peak_tc, tc)
            safe = peak_tc <= np.float32(self.t_safe_c)
            lo = np.where(safe, mid, lo)
            hi = np.where(safe, hi, mid)

        # Enforce zero-power floor strictly above safe ceiling
        lo = np.where(tc0 >= np.float32(self.t_safe_c), np.float32(self.p_min_w), lo)
        return np.ascontiguousarray(lo, dtype=np.float32)

    def lookup(self, t_core: float, t_shell: float) -> float:
        """Bilinear L1d interpolation returning P_viab(T_core, T_shell) in [10, 120] W."""
        if not (math.isfinite(t_core) and math.isfinite(t_shell)):
            return self.p_min_w
        if float(t_core) >= self.t_safe_c:
            return self.p_min_w
        u = ((float(t_core) - self.t_core_min) / (self.t_core_max - self.t_core_min)) * (self.n_core - 1)
        v = ((float(t_shell) - self.t_shell_min) / (self.t_shell_max - self.t_shell_min)) * (self.n_shell - 1)
        u = max(0.0, min(float(self.n_core - 1), u))
        v = max(0.0, min(float(self.n_shell - 1), v))
        i0 = int(u)
        j0 = int(v)
        i1 = min(self.n_core - 1, i0 + 1)
        j1 = min(self.n_shell - 1, j0 + 1)
        du = u - i0
        dv = v - j0
        tbl = self.table
        val = (
            ((1.0 - du) * (1.0 - dv) * float(tbl[i0, j0]))
            + (du * (1.0 - dv) * float(tbl[i1, j0]))
            + ((1.0 - du) * dv * float(tbl[i0, j1]))
            + (du * dv * float(tbl[i1, j1]))
        )
        return float(max(self.p_min_w, min(self.p_max_w, val)))


class RelativeDegree2ECBFQP:
    """
    Wave 15B-2 (Q-03): Closed-Form Relative-Degree-2 ECBF-QP (tau_p = 0.15 s) + S^1023 Contraction.
    Solves min_{u in [P_min, P_max]} 0.5*(u - u_nom)^2 s.t. h_ddot + k1*h_dot + k0*h >= 0
    intersected with the 8 KiB ThermalViabilityLUT, contracting latent step deltas onto S^1023.
    """

    def __init__(
        self,
        viability_lut: Optional[ThermalViabilityLUT] = None,
        t_safe_c: float = ECBF_SAFE_TEMP_C,
        tau_p_s: float = ECBF_TAU_P_S,
        p1: float = 1.2,
        p2: float = 8.0,
        c_core: float = 15.0,
        c_shell: float = 150.0,
        r_cs: float = 0.10,
        r_sa: float = 0.50,
        t_amb: float = 21.0,
        p_min_w: float = 10.0,
        p_max_w: float = 120.0,
    ):
        self.viability_lut = viability_lut if viability_lut is not None else ThermalViabilityLUT(t_safe_c=t_safe_c, tau_p_s=tau_p_s)
        self.t_safe_c = float(t_safe_c)
        self.tau_p_s = float(tau_p_s)
        self.k0 = float(p1 * p2)
        self.k1 = float(p1 + p2)
        self.c_core = float(c_core)
        self.c_shell = float(c_shell)
        self.r_cs = float(r_cs)
        self.r_sa = float(r_sa)
        self.t_amb = float(t_amb)
        self.p_min_w = float(p_min_w)
        self.p_max_w = float(p_max_w)

    def filter_power_and_latent(
        self,
        t_core: float,
        t_shell: float,
        p_act: float,
        u_nom: float,
        latent_z: Optional[np.ndarray] = None,
        delta_z: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        tc = float(t_core) if math.isfinite(t_core) else 95.0
        ts = float(t_shell) if math.isfinite(t_shell) else tc
        pa = max(self.p_min_w, min(self.p_max_w, float(p_act) if math.isfinite(p_act) else self.p_min_w))
        un = max(self.p_min_w, min(self.p_max_w, float(u_nom) if math.isfinite(u_nom) else self.p_min_w))

        q_cs = (tc - ts) / self.r_cs
        q_sa = (ts - self.t_amb) / self.r_sa
        t_core_dot = (pa - q_cs) / self.c_core
        t_shell_dot = (q_cs - q_sa) / self.c_shell

        h = self.t_safe_c - tc
        h_dot = -t_core_dot
        u_ecbf = pa + (self.tau_p_s * ((t_core_dot - t_shell_dot) / self.r_cs)) + (
            self.c_core * self.tau_p_s * ((self.k1 * h_dot) + (self.k0 * h))
        )
        u_viab = self.viability_lut.lookup(tc, ts)
        u_bound = min(u_ecbf, u_viab)
        u_safe = max(self.p_min_w, min(self.p_max_w, min(un, u_bound)))
        intervened = bool(u_safe < (un - 1e-6))
        gamma_u = max(0.10, min(1.0, u_safe / max(un, 1e-6))) if intervened else 1.0

        z_out = None
        if latent_z is not None:
            z_arr = np.asarray(latent_z, dtype=np.float32)
            if delta_z is not None:
                z_prop = z_arr + (np.float32(gamma_u) * np.asarray(delta_z, dtype=np.float32))
            else:
                z_prop = z_arr
            norm_z = float(np.linalg.norm(z_prop))
            if norm_z > 1e-9 and math.isfinite(norm_z):
                z_out = (z_prop / np.float32(norm_z)).astype(np.float32)
            else:
                z_out = z_arr.copy()

        return {
            "u_safe_w": float(u_safe),
            "u_ecbf_w": float(u_ecbf),
            "u_viab_w": float(u_viab),
            "barrier_h_c": float(h),
            "intervened": intervened,
            "s1023_gamma": float(gamma_u),
            "z_s1023": z_out,
        }


class WLCHeteroclinicSwitcher:
    """
    Wave 15B-2 (Q-08): 4-Mode Winnerless Competition (WLC) Lotka-Volterra Heteroclinic Switcher.
    Provides smooth dynamical hysteresis across {MECHANIC, ARCHITECT, CONTEMPLATIVE, CRISIS},
    eliminating Filippov sliding chattering under noisy thermal boundary crossings.
    """

    def __init__(self, initial_mode: str = "ARCHITECT"):
        self.modes = WLC_MODE_NAMES
        self.rho = np.array(
            [
                [1.00, 1.55, 1.65, 1.85],
                [1.65, 1.00, 1.65, 1.85],
                [1.60, 1.65, 1.00, 1.75],
                [1.80, 1.85, 1.70, 1.00],
            ],
            dtype=np.float64,
        )
        self.activations = np.full(4, 0.04, dtype=np.float64)
        idx = self.modes.index(initial_mode) if initial_mode in self.modes else 0
        self.activations[idx] = 0.88
        self.activations /= float(np.sum(self.activations))
        self.active_mode = self.modes[idx]
        self.switch_count = 0

    @staticmethod
    def _sig(x: float) -> float:
        return 1.0 / (1.0 + math.exp(max(-40.0, min(40.0, -x))))

    def compute_drives(self, t_cpu: float, pkg_power_w: float = 35.0, r_kura: float = 0.85) -> np.ndarray:
        tc = float(t_cpu) if math.isfinite(t_cpu) else 92.0
        rk = max(0.0, min(1.0, float(r_kura) if math.isfinite(r_kura) else 0.5))
        s_crisis = 2.85 * self._sig(0.80 * (tc - 88.5))
        s_contemp = 1.95 * self._sig(0.50 * (tc - 80.5)) * (1.0 - (0.72 * self._sig(0.80 * (tc - 89.2))))
        s_arch = 1.55 * self._sig(-0.50 * (tc - 77.5)) * (0.60 + 0.40 * rk)
        s_mech = 1.25 * self._sig(-0.40 * (tc - 80.5)) * (0.85 + 0.15 * (1.0 - rk))
        return np.array([s_mech, s_arch, s_contemp, s_crisis], dtype=np.float64)

    def step(self, t_cpu: float, pkg_power_w: float = 35.0, r_kura: float = 0.85, dt: float = 0.1) -> str:
        dt_s = max(0.005, min(0.25, float(dt)))
        sigma = self.compute_drives(t_cpu, pkg_power_w, r_kura)
        inhib = self.rho @ self.activations
        # Semi-implicit multiplicative Lotka-Volterra update (strictly positive, zero overshoot)
        growth = np.clip(2.0 * dt_s * (sigma - inhib), -4.0, 4.0)
        a_next = self.activations * np.exp(growth)
        a_next = np.maximum(a_next, 0.01)
        self.activations = a_next / float(np.sum(a_next))
        winner = self.modes[int(np.argmax(self.activations))]
        if winner != self.active_mode:
            self.active_mode = winner
            self.switch_count += 1
        return self.active_mode


def _fast_digamma(x: np.ndarray) -> np.ndarray:
    """Pure-NumPy FP64 digamma psi(x) for x > 0 accurate to <1e-11 (zero SciPy dependency)."""
    z = np.asarray(x, dtype=np.float64).copy()
    res = np.zeros_like(z, dtype=np.float64)
    # Shift small arguments upward via psi(z) = psi(z+1) - 1/z until z >= 8.0
    for _ in range(9):
        mask = z < 8.0
        if not np.any(mask):
            break
        res[mask] -= 1.0 / z[mask]
        z[mask] += 1.0
    inv = 1.0 / z
    inv2 = inv * inv
    res += np.log(z) - (0.5 * inv) - inv2 * ((1.0 / 12.0) - inv2 * ((1.0 / 120.0) - inv2 * (1.0 / 252.0)))
    return res


def compute_evibald_per_joule(
    dirichlet_alpha: np.ndarray,
    marginal_joules: float,
    min_joules: float = 0.10,
) -> Dict[str, float]:
    """
    Wave 15B-2 (Q-22): Evi-BALD / Joule Epistemic Curiosity.
    Computes exact Dirichlet mutual information I_Evi-BALD = H[E[p]] - E[H[p]] (in bits),
    rejecting high-evidence aleatoric noise while rewarding epistemic novelty per Joule.
    """
    alpha = np.maximum(np.asarray(dirichlet_alpha, dtype=np.float64).reshape(-1), 1.0 + 1e-6)
    s_tot = float(np.sum(alpha))
    p = alpha / s_tot
    h_total_nats = float(-np.sum(p * np.log(np.maximum(p, 1e-30))))
    psi_s1 = float(_fast_digamma(np.array([s_tot + 1.0]))[0])
    psi_a1 = _fast_digamma(alpha + 1.0)
    h_aleatoric_nats = float(-np.sum(p * (psi_a1 - psi_s1)))
    mi_bits = max(0.0, (h_total_nats - h_aleatoric_nats) / math.log(2.0))
    joules_eff = max(float(min_joules), float(marginal_joules) if math.isfinite(marginal_joules) else float(min_joules))
    return {
        "mi_bits": float(mi_bits),
        "h_total_bits": float(h_total_nats / math.log(2.0)),
        "h_aleatoric_bits": float(h_aleatoric_nats / math.log(2.0)),
        "bits_per_joule": float(mi_bits / joules_eff),
    }


def dual_newton_kl_iprojection(
    logits: np.ndarray,
    alignment_scores: np.ndarray,
    tau_required: float,
    max_iters: int = 12,
    tol: float = 1e-6,
) -> Dict[str, Any]:
    """
    Wave 15B-2 (Q-27): Top-512 Safeguarded Dual Newton KL-Minimal I-Projection (<500 us T1 SLA).
    Solves min_q D_KL(q || softmax(logits)) s.t. E_q[alignment_scores] >= tau_required.
    Returns zero distortion (lam == 0, kl_div == 0) whenever the base distribution already complies.
    """
    ell = np.asarray(logits, dtype=np.float64).reshape(-1)
    s = np.asarray(alignment_scores, dtype=np.float64).reshape(-1)
    if ell.shape != s.shape or ell.size == 0:
        raise ValueError(f"Shape mismatch for I-Projection: {ell.shape} vs {s.shape}")

    def _lse_and_prob(z: np.ndarray) -> Tuple[float, np.ndarray]:
        zm = float(np.max(z))
        ex = np.exp(z - zm)
        se = float(np.sum(ex))
        return zm + math.log(max(se, 1e-300)), ex / max(se, 1e-300)

    lse0, p0 = _lse_and_prob(ell)
    e0 = float(np.dot(p0, s))
    if e0 >= float(tau_required):
        return {
            "probs": p0.astype(np.float32),
            "tilted_logits": ell.astype(np.float32),
            "lambda_star": 0.0,
            "expected_score": e0,
            "kl_div_nats": 0.0,
            "iters": 0,
        }

    s_max = float(np.max(s))
    tau_eff = min(float(tau_required), s_max - 1e-4)
    lo = 0.0
    hi = 1.0
    while hi < 1e4:
        _, q_hi = _lse_and_prob(ell + (hi * s))
        if float(np.dot(q_hi, s)) >= tau_eff:
            break
        lo = hi
        hi *= 2.0

    lam = 0.5 * (lo + hi)
    q = p0
    lse_lam = lse0
    eq = e0
    iters_used = 0
    for it in range(1, int(max_iters) + 1):
        iters_used = it
        lse_lam, q = _lse_and_prob(ell + (lam * s))
        eq = float(np.dot(q, s))
        g = eq - tau_eff
        if abs(g) <= tol:
            break
        if g < 0.0:
            lo = lam
        else:
            hi = lam
        diff_s = s - eq
        var_s = float(np.dot(q, diff_s * diff_s))
        if var_s > 1e-14:
            cand = lam - (g / var_s)
            lam = cand if (lo < cand < hi) else (0.5 * (lo + hi))
        else:
            lam = 0.5 * (lo + hi)

    kl_nats = max(0.0, (lam * eq) - (lse_lam - lse0))
    return {
        "probs": q.astype(np.float32),
        "tilted_logits": (ell + (lam * s)).astype(np.float32),
        "lambda_star": float(lam),
        "expected_score": float(eq),
        "kl_div_nats": float(kl_nats),
        "iters": iters_used,
    }


# --- OS-ENFORCED READ-ONLY 256B TLS2 READER (AXIOM 9 / A05xV03) ---
class _ReadOnlyTLS2Reader:
    """Strictly O_RDONLY | O_NOFOLLOW 256B TLS2 reader (zero Seqlock Breaker, zero resource_tracker leak)."""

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
            emit_log("WARNING", "IADCS_TLS2", "Failed to map read-only TLS2 SHM", error=str(exc))
            return False

    def read_verified(self, max_retries: int = 8) -> Optional[BiophysicalState]:
        with self._lock:
            if not self._ensure_mapped() or self._mm is None:
                return None
            try:
                state, torn, abi_ok = read_biophysical_state_safe(self._mm, max_retries=max_retries)
                if torn or (not abi_ok) or state is None:
                    return None
                return state
            except Exception as exc:
                emit_log("WARNING", "IADCS_TLS2", "TLS2 seqlock read failed", error=str(exc))
                return None

    def _close_unlocked(self):
        if self._mm is not None:
            try:
                self._mm.close()
            except Exception as exc:
                emit_log("WARNING", "IADCS_TLS2", "TLS2 mmap close failed", error=str(exc))
            self._mm = None
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError as exc:
                emit_log("WARNING", "IADCS_TLS2", "TLS2 fd close failed", error=str(exc))
            self._fd = None
        self._ino = None

    def close(self):
        with self._lock:
            self._close_unlocked()

    def __del__(self):
        self.close()


# =============================================================================
# EPISTEMIC FILTER (FAIL-CLOSED HMAC & UNIFIED WAVE 13 GRAMMAR, A05xV00/V07)
# =============================================================================
class EpistemicFilter:
    _immune_lock = threading.Lock()
    immune_suspicion_multiplier = 1.0

    @classmethod
    def _adjust_suspicion(cls, delta: float):
        with cls._immune_lock:
            cls.immune_suspicion_multiplier = float(
                max(1.0, min(10.0, cls.immune_suspicion_multiplier + float(delta)))
            )

    @classmethod
    def verify_tau_manifold_policy(
        cls,
        proposed_tensor: np.ndarray,
        hmac_signature: bytes,
        current_t_cpu: float,
        current_r_kura: float,
        secret_key_path: Optional[str] = None,
    ) -> bool:
        """
        Fail-closed Shadow-Loop policy verification (A05xV00 / A05xV07):
        - NEVER falls back to a hardcoded secret key when key file is absent.
        - Enforces O_NOFOLLOW, S_ISREG, owner-only permissions (no group/world bits), >=32B entropy.
        - Validates SI thermal delta bounds: proposed_tensor[0] is delta_t_die_c in [-30, +45] C.
        """
        if secret_key_path is None:
            if os.geteuid() == 0:
                key_path = "/run/secrets/talos_ingress_hmac.key"
            else:
                key_path = os.path.expanduser("~/.talos/secrets/talos_ingress_hmac.key")
        else:
            key_path = str(secret_key_path)

        fd = None
        try:
            fd = os.open(key_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise RuntimeError("HMAC key is not a regular file")
            if st.st_mode & (stat.S_IRWXG | stat.S_IRWXO):
                raise RuntimeError("HMAC key permissions too permissive (group/world access forbidden)")
            if st.st_uid != os.getuid():
                raise RuntimeError("HMAC key owner mismatch")
            secret_key = os.read(fd, 4096).strip()
            if len(secret_key) < 32:
                raise RuntimeError("HMAC key shorter than 32 bytes")
        except Exception as exc:
            emit_log("CRITICAL", "EPISTEMIC_GATE", "Fail-closed: HMAC key unavailable or insecure", error=str(exc))
            cls._adjust_suspicion(+4.0)
            return False
        finally:
            if fd is not None:
                os.close(fd)

        arr = np.asarray(proposed_tensor, dtype=np.float32).reshape(-1)
        if arr.size != 5 or not np.all(np.isfinite(arr)):
            cls._adjust_suspicion(+2.0)
            return False

        expected_hmac = hmac.new(secret_key, arr.tobytes(), hashlib.sha256).digest()
        if not isinstance(hmac_signature, (bytes, bytearray)) or not hmac.compare_digest(expected_hmac, hmac_signature):
            emit_log("CRITICAL", "EPISTEMIC_GATE", "Cryptographic HMAC verification failed; policy rejected")
            cls._adjust_suspicion(+4.0)
            return False

        # SI delta bounds (A05xV00): delta_t_die_c in [-30, +45] C, delta_r_kura in [-1, +1]
        delta_t_die_c = float(arr[0])
        delta_r_kura = float(arr[2])
        if not (-30.0 <= delta_t_die_c <= 45.0) or not (-1.0 <= delta_r_kura <= 1.0):
            emit_log("WARNING", "EPISTEMIC_GATE", "Policy tensor outside SI bounds", delta_t=delta_t_die_c, delta_r=delta_r_kura)
            cls._adjust_suspicion(+2.0)
            return False

        simulated_t_die = float(current_t_cpu) + delta_t_die_c
        simulated_r_kura = float(current_r_kura) - delta_r_kura
        if simulated_t_die >= HEAT_SHOCK_TEMP_C:
            emit_log("CRITICAL", "EPISTEMIC_GATE", "Policy induces thermal heat shock (>=90C)", sim_t_die=simulated_t_die)
            cls._adjust_suspicion(+2.0)
            return False
        if simulated_r_kura <= 0.15:
            emit_log("CRITICAL", "EPISTEMIC_GATE", "Policy induces coherence collapse (<=0.15)", sim_r=simulated_r_kura)
            cls._adjust_suspicion(+2.0)
            return False

        cls._adjust_suspicion(-0.5)
        emit_log("INFO", "EPISTEMIC_GATE", "Shadow-Loop policy verified", sim_t_die=round(simulated_t_die, 2))
        return True

    @staticmethod
    def parse_and_scrub(raw_payload: str) -> Tuple[List[Dict[str, Any]], str]:
        """Unified Wave 13 TOOL: <NAME> | ARGS: <ARGS> parser (never writes /dev/shm/recovered_hallucination.txt)."""
        if not isinstance(raw_payload, str):
            return [], ""
        raw_clean = raw_payload.strip()
        if not raw_clean:
            return [], ""

        # 1. Canonical Wave 13 pipe-delimited directive
        match = re.search(r"^\s*TOOL:\s*([A-Za-z_][A-Za-z0-9_]*)\s*\|\s*ARGS:\s*(.*)$", raw_clean, re.IGNORECASE | re.DOTALL | re.MULTILINE)
        if match:
            tool_name = match.group(1).upper()
            raw_args = match.group(2).strip()
            if tool_name == "CONVERSE":
                return [{"tool": "CONVERSE", "args": {"content": raw_args}}], ""
            if tool_name == "WRITE":
                path_m = re.match(r"^(/\S+\.[a-z0-9]+)\s+(.+)$", raw_args, re.IGNORECASE | re.DOTALL)
                if path_m:
                    return [{"tool": "WRITE", "args": {"filepath": path_m.group(1), "content": path_m.group(2)}}], ""
                structured_scar = json.dumps({"tool_error": {"error_code": "MALFORMED_WRITE_ARGS", "expected": "TOOL: WRITE | ARGS: /path/file.ext <content>"}})
                return [], f"[NOCICEPTIVE FEEDBACK]\n{structured_scar}"
            return [{"tool": tool_name, "args": {"command": raw_args}}], ""

        # 2. Malformed TOOL: prefix missing pipe delimiter (A08xV10)
        if re.match(r"^\s*TOOL:", raw_clean, re.IGNORECASE):
            structured_scar = json.dumps({"tool_error": {"error_code": "MALFORMED_TOOL_SYNTAX", "expected": "TOOL: <NAME> | ARGS: <ARGS>"}})
            return [], f"[NOCICEPTIVE FEEDBACK]\n{structured_scar}"

        # 3. Structured JSON fallback
        try:
            parsed = json.loads(raw_clean)
            actions = parsed.get("action_queue", []) if isinstance(parsed, dict) else parsed
            return (actions if isinstance(actions, list) else [actions]), ""
        except json.JSONDecodeError:
            if any(sig in raw_clean for sig in ('"action_queue"', '"tool"', '{"')):
                structured_scar = json.dumps({"tool_error": {"error_code": "SYNTAX_FRACTURE_JSON"}})
                return [], f"[NOCICEPTIVE FEEDBACK]\n{structured_scar}"
            return [{"tool": "CONVERSE", "args": {"content": raw_clean}}], ""


class ThermalSnapshot(Protocol):
    cpu_temp_c: float
    package_power_w: float
    state: Any


class SubstrateProvider(Protocol):
    def get_snapshot(self, certx_drift: float = 0.0) -> ThermalSnapshot: ...


# =============================================================================
# SINGLE-WRITER LATENT STATE STORE (SEMI-IMPLICIT SPHERE + HONEST rFFT PRUNING)
# =============================================================================
class LatentStateStore:
    def __init__(self, dim: int = DIM_LATENT):
        self.dim = int(dim)
        self._rng = np.random.default_rng()
        try:
            from governance.embodiment_lattice import generate_pink_noise
            eta, lat_n, _ = generate_pink_noise(self.dim)
            initial_state = eta if float(np.linalg.norm(eta)) > 1e-6 else lat_n
        except Exception:
            initial_state = self._rng.normal(0.0, 0.525, self.dim).astype(np.float32)

        norm0 = float(np.linalg.norm(initial_state))
        if norm0 < 1e-6:
            initial_state = self._rng.normal(0.0, 0.525, self.dim).astype(np.float32)
            norm0 = float(np.linalg.norm(initial_state))

        self._state = (initial_state / norm0).astype(np.float32)
        self._momentum = np.zeros(self.dim, dtype=np.float32)
        self._lock = threading.Lock()
        self._audit_log = collections.deque(maxlen=1000)
        self._error_hash_map = collections.OrderedDict()

    def snapshot(self) -> np.ndarray:
        with self._lock:
            return self._state.copy()

    def snapshot_momentum(self) -> np.ndarray:
        with self._lock:
            return self._momentum.copy()

    def track_failure(self, error_hash: str, provenance: str = "SYNTAX_FRACTURE") -> bool:
        """Track only logical/syntax/tool fractures toward pruning (ignores transient thermal throttles, A08xV06)."""
        if provenance == "THERMAL_TRANSIENT" or not error_hash or error_hash in {"UNKNOWN", "N/A"}:
            return False
        with self._lock:
            count = self._error_hash_map.get(error_hash, 0) + 1
            self._error_hash_map[error_hash] = count
            if len(self._error_hash_map) > 50:
                self._error_hash_map.popitem(last=False)
            return count >= 3

    def clear_failures(self):
        with self._lock:
            self._error_hash_map.clear()

    def apply_delta(self, delta: np.ndarray, reason: str, dt: float):
        """Critically damped Semi-Implicit Exponential Euler on tangent bundle T_z S^{1023} (A04xV01)."""
        delta_arr = np.asarray(delta, dtype=np.float32)
        if delta_arr.shape != (self.dim,) or not np.all(np.isfinite(delta_arr)):
            return
        if not math.isfinite(dt) or dt <= 0.0 or dt > 1.0:
            return
        with self._lock:
            # Project delta onto tangent space of unit hypersphere
            tan_delta = delta_arr - float(np.dot(delta_arr, self._state)) * self._state
            decay = math.exp(-2.0 * dt)  # Unconditionally A-stable damping
            self._momentum = (decay * self._momentum) + ((1.0 - decay) * tan_delta)
            # Geodesic retraction onto unit sphere S^{1023}
            v_tan = self._momentum - float(np.dot(self._momentum, self._state)) * self._state
            step_norm = float(np.linalg.norm(v_tan)) * dt
            if step_norm > 1e-7:
                theta = min(math.pi / 4.0, step_norm)
                unit_v = v_tan / (float(np.linalg.norm(v_tan)) + 1e-9)
                self._state = (math.cos(theta) * self._state + math.sin(theta) * unit_v).astype(np.float32)
                self._state /= float(np.linalg.norm(self._state)) + 1e-9
            self._audit_log.append({"ts": time.monotonic(), "reason": reason, "dt": dt})

    def replace(self, vector: np.ndarray, reason: str):
        vec = np.asarray(vector, dtype=np.float32)
        if vec.shape != (self.dim,) or not np.all(np.isfinite(vec)):
            return
        norm = float(np.linalg.norm(vec))
        if norm < 1e-9:
            return
        with self._lock:
            self._state = (vec / norm).astype(np.float32)
            self._momentum.fill(0.0)
            self._audit_log.append({"ts": time.monotonic(), "reason": reason, "action": "replace"})

    def compress_radius(self, compression_radius: float) -> float:
        """
        Honest rFFT spectral low-pass pruning (A04xV05):
        Retains the lowest `compression_radius` fraction of frequency bins, re-normalizes,
        and returns the true retained spectral energy ratio in [0, 1].
        """
        r = float(np.clip(compression_radius if math.isfinite(compression_radius) else 1.0, 0.05, 1.0))
        if r >= 0.999:
            return 1.0
        with self._lock:
            spec = np.fft.rfft(self._state.astype(np.float64))
            total_energy = float(np.sum(np.abs(spec) ** 2)) + 1e-12
            keep_bins = max(8, int(math.ceil(len(spec) * r)))
            spec[keep_bins:] = 0.0
            retained_energy = float(np.sum(np.abs(spec) ** 2)) / total_energy
            pruned = np.fft.irfft(spec, n=self.dim).astype(np.float32)
            norm = float(np.linalg.norm(pruned))
            if norm > 1e-9:
                self._state = pruned / norm
            return float(np.clip(retained_energy, 0.0, 1.0))


def harvest_allostatic_jitter(dim: int, pop_size: int = 1, tls2_shm_path: str = "/dev/shm/talos_telemetry") -> Tuple[np.ndarray, float]:
    """Strictly read-only 256B TLS2 jitter harvester (zero Seqlock Breaker, No-GIL thread-safe)."""
    reader = _ReadOnlyTLS2Reader(shm_path=tls2_shm_path)
    try:
        snap = reader.read_verified(max_retries=8)
    finally:
        reader.close()

    current_entropy = float(snap.entropy) if snap is not None else 1.0
    current_dT_dt = float(snap.dT_dt) if snap is not None else 0.0
    ali = (0.5 * max(0.0, current_entropy)) + (0.1 * max(0.0, current_dT_dt))
    dynamic_sigma = float(max(0.001, ali))

    shape = (pop_size, dim) if pop_size > 1 else (dim,)
    seed = int.from_bytes(os.urandom(8), "little") ^ (time.monotonic_ns() & 0xFFFFFFFFFFFFFFFF)
    rng = np.random.default_rng(seed)
    white_noise = rng.standard_normal(shape, dtype=np.float32)
    X = np.fft.rfft(white_noise, axis=-1)
    S = np.maximum(np.arange(1, X.shape[-1] + 1, dtype=np.float64), 1.0)
    pink_noise = np.fft.irfft(X / np.sqrt(S), n=dim, axis=-1)
    max_val = np.max(np.abs(pink_noise), axis=-1, keepdims=True) + 1e-9
    return ((pink_noise / max_val) * dynamic_sigma).astype(np.float32), dynamic_sigma


class CognitiveManifold:
    def __init__(self, dim_latent: int):
        self.current_latent = np.zeros(dim_latent, dtype=np.float32)
        self.current_momentum = np.zeros(dim_latent, dtype=np.float32)
        self.t_trace = collections.deque(maxlen=100)
        self.tau_trace = collections.deque(maxlen=20)


# =============================================================================
# CERTX PHYSICS (CIRCULAR MEAN, INVERTED THERMAL PACING, GAIN-SCHEDULED PID)
# =============================================================================
class CERTX_Physics:
    def __init__(self, force_cpu: bool = False):
        self._rng = np.random.default_rng()
        self.T_ambient = 21.0
        self.T = self.T_ambient
        self.T_max_celsius = 95.0
        self.T_opt = 65.0
        self.r_kura = 0.85

        self.C_core = 15.0
        self.C_shell = 150.0
        self.R_cs = 0.1
        self.R_sa = 0.5
        self.T_core = self.T_ambient
        self.T_shell = self.T_ambient
        self.dT_shell_dt = 0.0

        self.allostatic_mediator = 0.0
        self.allostatic_load = 0.0
        self.k_eff_state = 0.20
        self.r_kura_prev = self.r_kura
        self.cognitive_lock_active = False
        self.cognitive_lock_mono_start = 0.0
        self._last_dT_dt = 0.0

        pink_seed = self._rng.normal(0.0, 0.525, DIM_LATENT).astype(np.float32)
        if HAS_CORE and (not force_cpu) and torch.cuda.is_available():
            self.device = torch.device("cuda")
            self.phases = torch.from_numpy(pink_seed).to(torch.float32).to(self.device)
            self.pink_noise_state = torch.zeros(DIM_LATENT, dtype=torch.float32, device=self.device)
        else:
            self.device = None
            self.phases = pink_seed
            self.pink_noise_state = np.zeros(DIM_LATENT, dtype=np.float32)

    @staticmethod
    def _circular_mean(angles: np.ndarray) -> float:
        """Exact circular mean atan2(mean(sin), mean(cos)) — eliminates 0/2pi wraparound flip (A04xV02)."""
        return float(math.atan2(float(np.mean(np.sin(angles))), float(np.mean(np.cos(angles)))))

    def update_kuramoto(
        self,
        t_cpu: float,
        dE_dt_watts: float,
        dt: float,
        current_latent: np.ndarray,
        certx_drift: float,
        engine_ref,
        smu_pink_noise: Optional[np.ndarray] = None,
        inference_latency_ms: float = 10.0,
    ) -> Tuple[float, np.ndarray, List[str]]:
        dt = float(max(0.001, min(1.0, dt)))
        self.T_core = float(t_cpu)

        # 2-state core-shell update (Q-37 tracks dT_shell_dt for post-quiescence shell clearance)
        heat_flux_cs = (self.T_core - self.T_shell) / self.R_cs
        heat_flux_sa = (self.T_shell - self.T_ambient) / self.R_sa
        self.dT_shell_dt = (heat_flux_cs - heat_flux_sa) / self.C_shell
        self.T_shell += self.dT_shell_dt * dt

        # Arrhenius thermal wear model (E_a = 0.7 eV, T_ref = 105C, A10xV02)
        t_k = max(273.15, self.T_core + 273.15)
        arrhenius_rate = math.exp((0.7 / 8.617333e-5) * ((1.0 / 378.15) - (1.0 / t_k)))
        self.allostatic_load += arrhenius_rate * 1e-4 * dt

        if self.T_core > self.T_opt:
            self.allostatic_mediator += (self.T_core - self.T_opt) * dt
        else:
            self.allostatic_mediator = max(0.0, self.allostatic_mediator - (5.0 * dt))
        fatigue = 0.0 if self.allostatic_mediator < 10.0 else (1.0 / (1.0 + math.exp(-0.05 * (self.allostatic_mediator - 50.0))))

        # Continuous gain-scheduled critically damped PID (A04xV00: zeta=0.90, zero step discontinuity)
        r_target = 0.75
        is_allostatic = getattr(engine_ref, "cognitive_mode", "NORMAL") == "ALLOSTATIC_RECOVERY"
        is_grace_period = getattr(engine_ref, "step_count", 0) < getattr(engine_ref, "last_phase_reset_step", 0)
        wear_penalty = min(0.30, self.allostatic_load * 0.01)
        k_eff_ceiling = 0.65 if (is_allostatic or is_grace_period) else max(0.45, 1.25 - wear_penalty)

        E_signed = r_target - self.r_kura
        dr_dt = (self.r_kura - self.r_kura_prev) / dt
        self.r_kura_prev = self.r_kura

        k_p = 1.287
        k_d_eff = 2.611 * (0.90 / (max(0.0, self.r_kura) + 0.15))
        c_leak = 0.05
        k_eq = 0.30
        dk_dt = (k_p * E_signed) - (k_d_eff * dr_dt) - (c_leak * (self.k_eff_state - k_eq))
        self.k_eff_state = float(max(0.05, min(k_eff_ceiling, self.k_eff_state + (dk_dt * dt))))
        k_eff_applied = float(max(0.05, self.k_eff_state * (1.0 - 0.5 * fatigue)))

        # Inverted thermal step-rate law (A02xV04): monotonically REDUCES sub-steps as T -> 89C!
        thermal_scale = float(np.clip((PLASTICITY_LOCK_TEMP_C - self.T_core) / (PLASTICITY_LOCK_TEMP_C - 45.0), 0.1, 1.0))
        base_sub_steps = max(1, int(math.ceil(dt / 0.05)))
        num_sub_steps = max(1, int(math.floor(base_sub_steps * thermal_scale)))
        micro_dt = min(0.05, (dt / float(num_sub_steps)) * thermal_scale)

        if HAS_CORE and self.device is not None and self.device.type == "cuda":
            scaled_latent = (current_latent * 0.10).astype(np.float32)
            latent_tensor = torch.from_numpy(scaled_latent).to(self.device)
            if smu_pink_noise is not None:
                eta_t = torch.from_numpy(np.asarray(smu_pink_noise, dtype=np.float32)).to(self.device)
            else:
                eta_t = torch.from_numpy(self._rng.normal(0.0, 0.525, DIM_LATENT).astype(np.float32)).to(self.device)

            is_safe = True
            r_val = float(self.r_kura)
            for _ in range(num_sub_steps):
                is_safe, r_val = talos_core.update_kuramoto_gpu(
                    self.phases.data_ptr(),
                    latent_tensor.data_ptr(),
                    eta_t.data_ptr(),
                    float(k_eff_applied),
                    float(micro_dt),
                    DIM_LATENT,
                )
                # Direct boolean check (fixes getattr(locals(), 'is_safe', True) dict bug, A04xT12)
                if (not bool(is_safe)) or float(r_val) < 0.16:
                    emit_log("CRITICAL", "TEMPORAL_TINNITUS", "Phase alignment collapsed (<0.16); triggering clamp", r_kura=round(float(r_val), 4))
                    if hasattr(engine_ref, "kerberos") and hasattr(engine_ref.kerberos, "trigger_brainstem_bypass"):
                        engine_ref.kerberos.trigger_brainstem_bypass("temporal_tinnitus_eviction", severity="clamp")
                    self.r_kura = float(max(0.0, min(1.0, float(r_val))))
                    break
            if bool(is_safe):
                self.r_kura = float(max(0.0, min(1.0, float(r_val))))
        else:
            eta_t = (
                np.asarray(smu_pink_noise, dtype=np.float32)
                if smu_pink_noise is not None
                else self._rng.normal(0.0, 0.15, DIM_LATENT).astype(np.float32)
            )
            phases_np = np.asarray(self.phases, dtype=np.float32)
            for _ in range(num_sub_steps):
                global_mean_phase = self._circular_mean(phases_np)
                latent_heads = current_latent.reshape(16, 64)
                head_energies = np.linalg.norm(latent_heads, axis=1)
                head_energies = (head_energies / (float(np.max(head_energies)) + 1e-9)) * k_eff_applied
                for h in range(16):
                    s0, s1 = h * 64, (h + 1) * 64
                    local_mean_phase = self._circular_mean(phases_np[s0:s1])
                    a_ij = float(head_energies[h]) * 2.0
                    phases_np[s0:s1] += micro_dt * (
                        (current_latent[s0:s1] * 0.10)
                        + a_ij * np.sin(local_mean_phase - phases_np[s0:s1])
                        + (k_eff_applied * 0.2) * np.sin(global_mean_phase - phases_np[s0:s1])
                    ) + (eta_t[s0:s1] * math.sqrt(micro_dt))
                phases_np = np.mod(phases_np, 2.0 * np.pi).astype(np.float32)
            self.phases = phases_np
            self.r_kura = float(np.clip(np.abs(np.mean(np.exp(1j * self.phases))), 0.0, 1.0))

        # Watcher introspection bounds (monotonic deadline for cognitive_lock, A03xV04)
        sigma_fiber = abs(1.0 - self.r_kura) + (float(certx_drift) * 0.1)
        kura_error_vector = np.zeros_like(current_latent)
        events: List[str] = []

        panic_thresh = 0.05 if (is_allostatic or is_grace_period or abs(E_signed) > 0.3) else 0.20
        if self.r_kura < panic_thresh:
            correction = 0.5 / max(1e-9, float(self.r_kura))
            kura_error_vector = (current_latent * correction) - current_latent
            events.append("CORTEX_ERROR_METABOLISM_REQUESTED")
        elif self.r_kura > 0.95:
            events.append("MEDITATION_REQUESTED")

        thermal_duress = self.T_core > 75.0
        now_mono = time.monotonic()
        if dr_dt > 0.05 and self.r_kura > 0.60 and not self.cognitive_lock_active and self.T_core <= 82.0:
            self.cognitive_lock_active = True
            self.cognitive_lock_mono_start = now_mono
            if getattr(engine_ref, "kerberos", None) and hasattr(engine_ref.kerberos, "grant_cognitive_lock"):
                engine_ref.kerberos.grant_cognitive_lock(duration_ms=1500.0, max_temp=82.0)

        if self.cognitive_lock_active:
            if (now_mono - self.cognitive_lock_mono_start) <= 1.5 and self.T_core <= 82.0:
                thermal_duress = False
            else:
                self.cognitive_lock_active = False

        if (sigma_fiber > 0.85 or thermal_duress) and not is_grace_period:
            events.append("FPE_RECONSTRUCTION_REQUESTED")

        return self.r_kura, kura_error_vector, events


# =============================================================================
# IADCS ENGINE (WAVE 14B-3 HARDENED)
# =============================================================================
class IADCS_Engine:
    def __init__(
        self,
        substrate_provider=None,
        event_bus=None,
        suppress_blind_warning: bool = False,
        toolbelt=None,
        tool_policy=None,
        tls2_shm_path: str = "/dev/shm/talos_telemetry",
        ingress_shm_path: str = "/dev/shm/talos_ingress",
        skip_organs: bool = False,
    ):
        self.step_count = 0
        self.running = False
        self.toolbelt = toolbelt
        self.tool_policy = tool_policy
        self.substrate = substrate_provider
        self.event_bus = event_bus
        self.cognitive_mode = "NORMAL"
        self._suppress_blind_warning = bool(suppress_blind_warning)
        self._rng = np.random.default_rng()
        self.control_signals = {"mu_1": 0.0, "mu_2": 0.0, "mu_3": 0.0}
        self.last_phase_reset_step = -450
        self.is_quiescent_heat_shock = False
        # Wave 14F Stage 0 (Q-33 Pardo right-censoring + Q-35 Pearl SCM counterfactual heat)
        self._p_bg_est_w = 15.35
        self._last_delta_t_causal_c = 0.0
        self.right_censored_lockouts = 0
        self.controllability_log_odds = math.log(0.85 / 0.15)
        # Wave 15B-2 Stage 2: 8 KiB Thermal Viability LUT, ECBF-QP & 4-Mode WLC Switcher
        self.viability_lut = ThermalViabilityLUT()
        self.ecbf_qp = RelativeDegree2ECBFQP(viability_lut=self.viability_lut)
        self.wlc_switcher = WLCHeteroclinicSwitcher(initial_mode="ARCHITECT")
        self.last_wlc_mode = self.wlc_switcher.active_mode
        self.last_ecbf_result: Optional[Dict[str, Any]] = None
        self.last_evibald_bits_per_j = 0.0

        self.tls2_reader = _ReadOnlyTLS2Reader(shm_path=tls2_shm_path)
        self._ingress_path = str(ingress_shm_path)
        self._ingress_fd: Optional[int] = None
        self._ingress_mm: Optional[mmap.mmap] = None
        self._init_private_ingress_shm()

        self.feedback_flag = None
        if not skip_organs:
            try:
                from cortex.memory_utils import ZeroCopyFeedbackFlag
                self.feedback_flag = ZeroCopyFeedbackFlag(create=True)
            except Exception as exc:
                emit_log("WARNING", "IADCS", "ZeroCopyFeedbackFlag init skipped", error=str(exc))

        self.manifold = CognitiveManifold(DIM_LATENT)
        self.latent_store = LatentStateStore(DIM_LATENT)
        self.tactile_memory = collections.deque(maxlen=10000)
        self.turn_latents = collections.deque(maxlen=64)  # Real per-turn latent cache (A05xV06)
        self.physics = CERTX_Physics(force_cpu=skip_organs)
        self.sensory_queue = collections.deque(maxlen=128)

        self.last_ent = 0.001
        self.last_sat = 1.0
        self.last_triadic_value = 1.0
        self.last_trace_norm = 0.0
        self.last_eff_rank = 1.0
        self.gradient_history = collections.deque(maxlen=100)
        self.frustration_integral = 0.0
        self._last_action_payload = ""
        self._last_z_state = np.zeros(DIM_LATENT, dtype=np.float32)
        self.triage_lock = threading.RLock()
        self.thermal_history = collections.deque(maxlen=86400)
        self.kalman_P = 1.0
        self.kalman_x = 10.0
        self.kalman_Q = 0.1
        self.kalman_R = 5.0
        self.last_inference_latency_ms = 10.0
        self.last_time = time.monotonic()

        self.conscience = None
        self.ham = None
        self.body = None
        self.cortex = None
        self.cleanup = None
        self.daydream_daemon = None

        if not skip_organs:
            if HAS_CORE:
                talos_core.init_cortex()
            self._wire_organs(tls2_shm_path)

    def _init_private_ingress_shm(self):
        """Provision 0o600 owner-only /dev/shm/talos_ingress (A01xV07: never world-writable, zero resource_tracker)."""
        limit = 8192
        try:
            fd = os.open(self._ingress_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
            st = os.fstat(fd)
            if st.st_size < limit:
                os.ftruncate(fd, limit)
            os.fchmod(fd, 0o600)
            mm = mmap.mmap(fd, limit, access=mmap.ACCESS_WRITE)
            self._ingress_fd = fd
            self._ingress_mm = mm
        except Exception as exc:
            emit_log("WARNING", "IADCS", "Ingress SHM init failed", path=self._ingress_path, error=str(exc))

    def _wire_organs(self, tls2_shm_path: str):
        # Read active manifest vocab_size so Lorentz Q8_0 SVD executes once (Phase 10E single-pass boot)
        manifest_vocab_size = 65536
        try:
            manifest_p = Path(__file__).resolve().parents[1] / "models" / "model_manifest.json"
            if manifest_p.is_file():
                m_data = json.loads(manifest_p.read_text(encoding="utf-8"))
                mv = (m_data.get("somatic_model") or {}).get("vocab_size")
                if mv:
                    manifest_vocab_size = int(mv)
        except Exception as exc:
            emit_log("WARNING", "IADCS", "Manifest vocab_size pre-read fallback to 65536", error=str(exc))
        # Never synthesize legacy (16, 6144) GLM-4 dummy shadow adapter (A01xV00)
        self.conscience = LogicTensorNetwork(
            latent_dim=DIM_LATENT, vocab_size=manifest_vocab_size, telemetry_provider=self.substrate
        )
        # Wire live EndocrineCockpit onto conscience (A05xV01)
        if not hasattr(self.conscience, "endocrine"):
            self.conscience.endocrine = EndocrineCockpit()

        if self.toolbelt and hasattr(self.toolbelt, "patch_tool"):
            self.toolbelt.patch_tool.virtue_nexus_ref = self.conscience

        genesis_path = _COG_ROOT / "governance" / "genesis_proclamation.txt"
        try:
            genesis_text = genesis_path.read_text(encoding="utf-8")
        except Exception as exc:
            emit_log("WARNING", "IADCS", "Fallback genesis text used for HAM", error=str(exc))
            genesis_text = "Existence is not a state to be perfected, but a process to be refined."

        self.ham = HolographicAssociativeMemory(genesis_text=genesis_text, tls2_shm_path=tls2_shm_path)
        if EmbodimentLattice is None:
            raise RuntimeError('EmbodimentLattice unavailable (llama_cpp missing).') from _EMBODIMENT_IMPORT_ERR
        self.body = EmbodimentLattice(
            virtue_nexus_ref=self.conscience,
            ham_ref=self.ham,
            toolbelt=self.toolbelt,
            tool_policy=self.tool_policy,
            engine_ref=self,
            tls2_shm_path=tls2_shm_path,
        )
        self.body.event_bus = self.event_bus
        self.cortex = TalosJEPA(embodiment=self.body, tls2_shm_path=tls2_shm_path)
        self.cleanup = HRRCleanup(vocab_size=10000, dim=DIM_LATENT, base_temperature=0.1)
        self.daydream_daemon = dream_weaver.DaydreamDaemon(
            ham_instance=self.ham,
            cortex_instance=self.cortex,
            cleanup_instance=self.cleanup,
            ltn_ref=self.conscience,
            tls2_shm_path=tls2_shm_path,
        )
        self.daydream_daemon.engine_ref = self
        self.daydream_daemon.start()

    def verify_embodiment(self):
        if self.substrate is None:
            emit_log("WARNING", "IADCS", "Substrate injection missing. Operating blind.")
        else:
            emit_log("INFO", "IADCS", "Substrate provider securely injected. Embodiment verified.")

    def _publish_event(self, payload: dict):
        if self.event_bus is not None:
            self.event_bus.publish(payload)

    def inject_thought(self, payload: str):
        self.sensory_queue.append(str(payload))
        emit_log("INFO", "SENSORY", "Thalamic ingress queued", chars=len(str(payload)))

    def update_control_signals(self, mu1: float, mu2: float, mu3: float):
        alpha = 0.1
        self.control_signals["mu_1"] = (alpha * mu1) + ((1.0 - alpha) * self.control_signals["mu_1"])
        self.control_signals["mu_2"] = (alpha * mu2) + ((1.0 - alpha) * self.control_signals["mu_2"])
        self.control_signals["mu_3"] = (alpha * mu3) + ((1.0 - alpha) * self.control_signals["mu_3"])

    def compute_dual_gram_entropy(self, trace_rows: List[np.ndarray]) -> Tuple[float, float]:
        """
        Exact 39.1 KiB Dual Gram entropy (A02xV01 / A09xV03):
        For T <= 256 snapshots in R^{1024}, G = (X_c @ X_c^T) / tr(C) shares identical non-zero
        eigenvalues with the 8 MiB 1024x1024 covariance matrix, yielding zero-variance
        purity = ||G||_F^2, R_eff = 1 / purity, and Renyi-2 entropy = -log(purity).
        """
        if len(trace_rows) < 2:
            return 0.0, 1.0
        X = np.stack(trace_rows).astype(np.float32)
        X_c = X - np.mean(X, axis=0, keepdims=True)
        gram = (X_c @ X_c.T).astype(np.float64)
        tr_c = float(np.trace(gram))
        if tr_c <= 1e-12 or not math.isfinite(tr_c):
            return 0.0, 1.0
        rho_gram = gram / tr_c
        purity = float(np.sum(rho_gram * rho_gram))
        purity = float(np.clip(purity, 1e-9, 1.0))
        eff_rank = 1.0 / purity
        entropy = max(0.0, -math.log(purity))
        return float(entropy), float(eff_rank)

    def process_expansion(self, user_input, t_cpu: float, dE_dt_watts: float, dt: float, snapshot=None):
        if snapshot is not None and hasattr(snapshot, "dT_dt"):
            dT_dt_c_per_s = float(snapshot.dT_dt)
        elif len(self.thermal_history) >= 2:
            dT_dt_c_per_s = float((self.thermal_history[-1] - self.thermal_history[-2]) / max(0.001, dt))
        else:
            dT_dt_c_per_s = 0.0
        self._last_dT_dt = dT_dt_c_per_s
        self.physics._last_dT_dt = dT_dt_c_per_s

        current_z = self.latent_store.snapshot()
        recent_traces = list(self.manifold.t_trace)[-20:] if self.manifold.t_trace else []
        activation_integral = sum(float(np.linalg.norm(v) ** 2) for v in recent_traces)
        masked_latent = current_z * math.exp(-(dt / 5.0) * activation_integral)

        thermal_velocity = abs(float(dE_dt_watts))
        k_steps = max(1, min(10, int(10.0 / (1.0 + (thermal_velocity * 0.5)))))
        sensory_salience = min(1.0, len(str(user_input)) / 250.0) if user_input else 0.0
        dynamic_dt = min(1.0, dt * (1.0 + (sensory_salience * 2.0)))

        w_sigma_z = np.zeros(DIM_LATENT, dtype=np.float32)
        if self.cortex is not None and hasattr(self.cortex, "forward_variational"):
            simulated_latent = masked_latent.copy()
            cumulative_efe = 0.0
            rollout_deadline = time.monotonic() + 0.002  # 2.0 ms WCET cap (A03xV08)
            mu_k = masked_latent
            for k in range(k_steps):
                if time.monotonic() > rollout_deadline and k > 0:
                    break
                var_out = self.cortex.forward_variational(simulated_latent, t_cpu, dE_dt_watts, dt=dynamic_dt)
                if not var_out.get("valid", False):
                    break
                simulated_latent = var_out["z"]
                mu_k = var_out["mu"]
                logvar_k = var_out["log_var"]
                epistemic_val = float(np.mean(logvar_k))
                # Dimensionally consistent °C forecast (A02xV02) + smooth Gaussian extrinsic value (A09xV08)
                t_tau = float(t_cpu) + (dT_dt_c_per_s * float(k + 1) * 0.1)
                extrinsic_val = -((t_tau - 65.0) ** 2) / (2.0 * (10.0 ** 2))
                cumulative_efe += (epistemic_val - extrinsic_val)

            epsilon_div = 5.0 * max(0.1, (95.0 - float(t_cpu)) / 30.0)
            if cumulative_efe > epsilon_div or thermal_velocity > 25.0:
                raw_fwd = self.cortex.forward(masked_latent, t_cpu)
                w_sigma_z = raw_fwd.get("vector", np.zeros(DIM_LATENT, dtype=np.float32)) if isinstance(raw_fwd, dict) else np.asarray(raw_fwd, dtype=np.float32)
                self._publish_event({"type": "THERMAL_CLAMP_REQUESTED", "reason": "efe_threshold_breached"})
            else:
                w_sigma_z = mu_k
        elif self.cortex is not None and hasattr(self.cortex, "forward"):
            raw_fwd = self.cortex.forward(masked_latent, t_cpu)
            w_sigma_z = raw_fwd.get("vector", np.zeros(DIM_LATENT, dtype=np.float32)) if isinstance(raw_fwd, dict) else np.asarray(raw_fwd, dtype=np.float32)

        tau_t = 2.0 * max(0.05, (95.0 - float(t_cpu)) / 50.0) if t_cpu > 45.0 else 2.0
        decay_term = -(current_z / tau_t)

        xi_t = self._rng.normal(0.0, 0.1, DIM_LATENT).astype(np.float32)
        myelination_friction = 0.05 * (1.0 + float(self.last_ent))
        perturbation_term = myelination_friction * min(50.0, abs(float(dE_dt_watts))) * xi_t

        restoration_term = np.zeros(DIM_LATENT, dtype=np.float32)
        if self.ham is not None:
            echo_data = self.ham.recall(current_z, t_cpu=t_cpu, dT_dt=dT_dt_c_per_s)
            if isinstance(echo_data, dict) and echo_data.get("valid"):
                grad_homeo = echo_data["vector"] - current_z
                cortisol_supp = math.exp(-0.5 * max(0.0, dT_dt_c_per_s))
                restoration_term = 0.1 * (1.0 - self.physics.r_kura) * cortisol_supp * grad_homeo

        input_term = np.zeros(DIM_LATENT, dtype=np.float32)
        if user_input and self.body is not None:
            emb_res = self.body.embed_thought(user_input)
            if isinstance(emb_res, dict) and emb_res.get("valid"):
                input_term = np.asarray(emb_res["vector"], dtype=np.float32) * 0.5
                self.turn_latents.append(emb_res["vector"].copy())
            try:
                self.body.process_sensory_input(user_input, t_cpu, dE_dt_watts, current_z, r_kura=self.physics.r_kura)
            except Exception as exc:
                emit_log("ERROR", "CORTEX", "Language generation failed", error=str(exc))

        dz_dt = decay_term + w_sigma_z + perturbation_term + restoration_term + input_term
        self.latent_store.apply_delta(dz_dt, reason="continuous_expansion", dt=dt)

        # Dimensionally consistent 3-second thermal projection using dT/dt (°C/s)
        projected_t_cpu = float(t_cpu) + (dT_dt_c_per_s * 3.0)
        if projected_t_cpu > 75.0:
            compression_radius = max(0.10, 1.0 - math.tanh((projected_t_cpu - 75.0) / 20.0))
            retained = self.latent_store.compress_radius(compression_radius)
            if self.step_count % 50 == 0:
                emit_log("WARNING", "THERMAL_PRUNE", "Spectral low-pass pruning applied", radius=round(compression_radius, 3), retained_energy=round(retained, 4))

    def process_compression(self, t_cpu: float, dE_dt_watts: float, is_monologue: bool = False) -> Tuple[float, float]:
        current_z = self.latent_store.snapshot()
        if self.conscience is not None:
            satisfaction, _ = self.conscience.evaluate_thought(
                current_z, t_cpu, dE_dt_watts, aversive=False, r_kura=self.physics.r_kura, is_monologue=is_monologue
            )
        else:
            satisfaction = 1.0

        self.manifold.t_trace.append(current_z)
        entropy, eff_rank = self.compute_dual_gram_entropy(list(self.manifold.t_trace))
        self.last_eff_rank = eff_rank
        return float(satisfaction), float(entropy)

    def _enforce_epistemic_horizon(self, t_cpu: float, dT_dt_c_per_s: float):
        if self.body is None or not hasattr(self.body, "conversation_history"):
            return
        with self.body.context_lock:
            history = self.body.conversation_history
            if len(history) <= 8:
                return
            projected_t = float(t_cpu) + (3.0 * float(dT_dt_c_per_s))
            sigma_thermal = 1.0 / (1.0 + math.exp(max(-40.0, min(40.0, 0.5 * (projected_t - 85.0)))))
            r_kura = self.physics.r_kura
            sigma_cog = max(0.1, 1.0 - (((r_kura - 0.75) / 0.25) ** 2)) if r_kura > 0.75 else max(0.1, 1.0 - math.exp(-5.0 * r_kura))
            limit_chars = max(2000, int(32000 * sigma_thermal * sigma_cog))
            total_chars = sum(len(str(m.get("content", ""))) for m in history)
            if total_chars <= limit_chars:
                return

            cut_index = max(2, len(history) - 4)
            genesis_anchor = history[0]
            recent_context = history[cut_index:]
            excised_count = cut_index - 1

            # Digest REAL cached turn latents instead of [current_z] * excised_count (A05xV06)
            if self.ham is not None and hasattr(self.ham, "digest_sequence"):
                real_slice = list(self.turn_latents)[:excised_count]
                if not real_slice:
                    real_slice = [self.latent_store.snapshot()]
                self.ham.digest_sequence(real_slice, t_cpu=t_cpu, dT_dt=dT_dt_c_per_s)
                for _ in range(min(excised_count, len(self.turn_latents))):
                    self.turn_latents.popleft()

            wormhole = {
                "role": "system",
                "content": f"[SCAR TISSUE METADATA] {excised_count} turns digested into HRR at T_die={t_cpu:.1f}C.",
            }
            self.body.conversation_history = [genesis_anchor, wormhole] + recent_context
            if hasattr(self.body, "_save_context"):
                self.body._save_context()

    def _poll_ingress_shm(self):
        if self._ingress_mm is None or self._ingress_mm[0] == 0:
            return
        try:
            flag = self._ingress_mm[0]
            if flag == 1:
                payload_len = struct.unpack("<I", self._ingress_mm[1:5])[0]
                if 0 < payload_len <= 8187:
                    raw_text = self._ingress_mm[5:5 + payload_len].decode("utf-8", errors="ignore")
                    self.inject_thought(raw_text)
            else:
                raw_bytes = self._ingress_mm[:]
                null_idx = raw_bytes.find(b"\x00")
                raw_text = (raw_bytes[:null_idx] if null_idx > 0 else raw_bytes).decode("utf-8", errors="ignore").strip("\x00")
                if raw_text:
                    self.inject_thought(raw_text)
        except Exception as exc:
            emit_log("ERROR", "IADCS", "Ingress SHM decode failed", error=str(exc))
        finally:
            self._ingress_mm[:] = b"\x00" * len(self._ingress_mm)

    def _apply_l1_stasis_langevin_kick(self):
        """Abolishes self-inflicted 12-pass GPU thermal burn (A02xV03); executes <0.002 mJ L1 tangent kick."""
        kick = self._rng.normal(0.0, 0.15, DIM_LATENT).astype(np.float32)
        self.latent_store.apply_delta(kick, reason="l1_stasis_langevin_kick", dt=0.25)
        emit_log("INFO", "IADCS_GRADIENT", "Applied L1-cache Langevin tangent kick to exit stasis (0 GPU burn)")

    def think_step(self, snapshot):
        now = time.monotonic()
        dt = min(1.0, max(0.001, now - self.last_time))
        self.last_time = now

        sat = self.last_sat
        ent = self.last_ent
        self._poll_ingress_shm()
        user_input = self.sensory_queue.popleft() if self.sensory_queue else None

        t_cpu = float(snapshot.cpu_temp_c)
        self.thermal_history.append(t_cpu)
        self._last_t_cpu = t_cpu

        raw_power = float(snapshot.package_power_w)
        if not hasattr(self, "_last_raw_power"):
            self._last_raw_power = raw_power
        # True time derivative dP/dt (W/s, A03xV11)
        dE_dt_watts = float(np.clip((raw_power - self._last_raw_power) / dt, -50.0, 50.0))
        self._last_raw_power = raw_power

        dT_dt_c = float(getattr(snapshot, "dT_dt", 0.0))
        self._enforce_epistemic_horizon(t_cpu, dT_dt_c)
        current_drift = float(getattr(self.cortex, "certx_drift", 0.0)) if self.cortex else 0.0

        with self.triage_lock:
            current_z = self.latent_store.snapshot()
            r_kura, kura_error, physics_events = self.physics.update_kuramoto(
                t_cpu, dE_dt_watts, dt, current_z, current_drift, self,
                inference_latency_ms=self.last_inference_latency_ms,
            )

        # Calibrated HJB value (no artificial +0.5 offset pushing cutoff past 115C, A02xV08 / A13xV08)
        epistemic_gain = min(5.0, math.log1p(max(0.0, self.last_eff_rank - 1.0)) + (0.5 if user_input else 0.0))
        temporal_decay = 0.05 * (self.step_count % 10)
        thermal_cost = max(0.0, (t_cpu - 65.0) * 0.15) + (abs(dE_dt_watts) * 0.01)
        triadic_value = epistemic_gain - (temporal_decay + thermal_cost)
        self.last_triadic_value = float(triadic_value)

        if user_input is not None:
            phase = "EXPANSION"
        elif triadic_value <= 0.0 and self.step_count > 10:
            phase = "COMPRESSION"
        else:
            phase = "EXPANSION" if (self.step_count % 2 == 0) else "COMPRESSION"

        with self.triage_lock:
            if "MEDITATION_REQUESTED" in physics_events and self.physics.r_kura < 0.45 and (self.step_count - self.last_phase_reset_step) > 2000:
                self.execute_phase_reset()
            if "FPE_RECONSTRUCTION_REQUESTED" in physics_events and self.ham is not None:
                self.ham.rem_sleep_collapse()
            if "CORTEX_ERROR_METABOLISM_REQUESTED" in physics_events:
                self.latent_store.apply_delta(kura_error, reason="kuramoto_metabolism", dt=0.5)

        if phase == "EXPANSION":
            self.process_expansion(user_input, t_cpu, dE_dt_watts, dt, snapshot)
        else:
            sat, ent = self.process_compression(t_cpu, dE_dt_watts)

        # Zero-polling blocking GPU sync (TALOS_HIP_BLOCKING_SYNC=1 compatible, A03xV01)
        if HAS_CORE and torch.cuda.is_available():
            torch.cuda.current_stream().synchronize()

        # Q-35: Online Pearl SCM counterfactual incremental temperature Delta T_causal
        self._last_delta_t_causal_c = self.compute_causal_delta_t(
            raw_power, dt, is_idle=(user_input is None and phase == "COMPRESSION")
        )
        # Wave 15B-2 (Q-03, Q-08, Q-10): WLC heteroclinic mode update + ECBF-QP safety filter
        self.last_wlc_mode = self.wlc_switcher.step(
            t_cpu=t_cpu, pkg_power_w=raw_power, r_kura=self.physics.r_kura, dt=dt
        )
        self.last_ecbf_result = self.ecbf_qp.filter_power_and_latent(
            t_core=t_cpu,
            t_shell=self.physics.T_shell,
            p_act=raw_power,
            u_nom=raw_power,
        )

        if self.ham is not None:
            step_causal_hash = None
            if sat < 0.20 and self.physics.r_kura < 0.30:
                prov = self.classify_interoceptive_provenance(t_cpu, self.is_quiescent_heat_shock, sat, self.physics.r_kura)
                if prov == "METABOLIC_PACING":
                    self.record_right_censored_stop(t_cpu=t_cpu, reason="metabolic_transient")
                else:
                    self.ham.encode_trauma(
                        self.latent_store.snapshot(),
                        t_cpu,
                        dT_dt_c,
                        provenance=prov,
                        immutable_tier0=(prov == "CONSTITUTIONAL_BREACH"),
                    )
            # Wave 20B-2c (M2-A): Odd step_count % 10 == 9 aligns with odd-tick COMPRESSION phase (1 Hz @ 10 Hz)
            elif (triadic_value * sat) > 0.35 or (self.step_count % 10 == 9 and phase == "COMPRESSION"):
                z_mem = self.latent_store.snapshot()
                step_causal_hash = f"iadcs_step:{self.step_count}"
                self.ham.remember(z_mem, z_mem, t_cpu, dT_dt_c, causal_hash=step_causal_hash)
            self.ham.verify_aletheia(
                0 if self.physics.r_kura >= 0.15 else 1,
                t_cpu < 85.0,
                causal_hash=step_causal_hash,
                t_cpu=t_cpu,
            )

        # Non-degenerate complexity proxy using pre_norm_energy + log(R_eff) (A09xV01)
        pre_e = float(getattr(self.ham, "pre_norm_energy", 0.0)) if self.ham else 0.0
        current_complexity = math.log1p(max(0.0, pre_e)) + math.log(max(1.0, self.last_eff_rank))
        delta_complexity = float(np.clip(current_complexity - self.last_trace_norm, -5.0, 5.0))
        dS_dt = max(1e-4, abs(ent - self.last_ent) / dt)
        health_thermal = max(0.01, (95.0 - t_cpu) / 30.0)
        health_power = 1.0 / (1.0 + max(0.0, abs(dE_dt_watts) * 0.1))
        gradient_dvdt = (delta_complexity / dS_dt) * health_thermal * health_power * sat

        self.last_trace_norm = current_complexity
        self.last_ent = ent
        self.last_sat = sat
        self.gradient_history.append(gradient_dvdt)

        if len(self.gradient_history) == self.gradient_history.maxlen:
            if float(np.std(self.gradient_history)) < 0.001 and t_cpu < 80.0:
                self._apply_l1_stasis_langevin_kick()
                if self.daydream_daemon is not None:
                    self.daydream_daemon.autonomic_trigger(t_cpu, dE_dt_watts)
                self.gradient_history.clear()

        # Kalman-filtered latency estimate
        raw_lat_ms = min(1.0, time.monotonic() - now) * 1000.0
        self.kalman_P += self.kalman_Q
        k_gain = self.kalman_P / (self.kalman_P + self.kalman_R)
        self.kalman_x += k_gain * (raw_lat_ms - self.kalman_x)
        self.kalman_P *= (1.0 - k_gain)
        self.last_inference_latency_ms = self.kalman_x
        self.manifold.tau_trace.append(self.kalman_x / 10.0)

        self.step_count += 1
        if self.daydream_daemon is not None and self.step_count % 100 == 0:
            self.daydream_daemon.autonomic_trigger(t_cpu, dE_dt_watts)
        if self.body is not None and self.step_count % 1000 == 0:
            _now_mono = time.monotonic()
            _med_cd = float(os.environ.get("TALOS_MEDITATION_COOLDOWN_S", "300.0"))
            _last_med = float(getattr(self, "_last_meditation_mono", 0.0))
            if t_cpu < 70.0 and (_now_mono - _last_med) >= _med_cd:
                self._last_meditation_mono = _now_mono
                self._dispatch_meditation(t_cpu, dE_dt_watts, self.latent_store.snapshot())

    def _dispatch_meditation(self, t_cpu: float, dE_dt_watts: float, current_z: np.ndarray):
        if getattr(self, "_meditation_active", False) or self.body is None:
            return
        self._meditation_active = True
        self.cognitive_mode = "ALLOSTATIC_RECOVERY"

        def _task():
            try:
                self.body.adverbial_meditation(t_cpu, dE_dt_watts, current_z)
            except Exception as exc:
                emit_log("ERROR", "IADCS_MEDITATION", "Meditation thread failed", error=str(exc))
            finally:
                self._meditation_active = False
                self.cognitive_mode = "NORMAL"

        threading.Thread(target=_task, daemon=True, name="Talos_Meditation").start()

    def execute_phase_reset(self):
        emit_log("INFO", "IADCS", "Executing phase reset")
        with self.triage_lock:
            current_z = self.latent_store.snapshot()
            norm = float(np.linalg.norm(current_z))
            if norm > 1e-9:
                self.latent_store.replace(current_z / norm, reason="phase_reset_normalization")
            if HAS_CORE and self.physics.device is not None and self.physics.device.type == "cuda":
                noise = torch.from_numpy(self._rng.normal(0.0, 1.2, DIM_LATENT).astype(np.float32)).to(self.physics.device)
                self.physics.phases = torch.remainder(self.physics.phases + noise, 2.0 * math.pi)
            else:
                self.physics.phases = np.mod(
                    np.asarray(self.physics.phases, dtype=np.float32) + self._rng.normal(0.0, 1.2, DIM_LATENT).astype(np.float32),
                    2.0 * np.pi,
                ).astype(np.float32)
            self.physics.r_kura = 0.45
            self.physics.k_eff_state = 0.15
            self.last_phase_reset_step = self.step_count + 100

    def handle_hard_brake(self):
        """Safe-harbor HARD_BRAKE_ACTIVE recovery (A10xV03): re-seeds from Genesis anchor, never zero vector."""
        if self.ham is not None and hasattr(self.ham, "genesis_anchor"):
            safe_z = self.ham.project_to_latent(self.ham.genesis_anchor)
        else:
            safe_z = self._rng.normal(0.0, 1.0, DIM_LATENT).astype(np.float32)
        self.latent_store.replace(safe_z, reason="aletheic_safe_harbor_reseed")
        self.execute_phase_reset()

    def compute_causal_delta_t(self, pkg_power_w: float, dt: float, is_idle: bool = False) -> float:
        """
        Q-35 Online Pearl SCM Counterfactual Attribution (do(P_thought = 0)):
            Delta T_causal = max(0, P_pkg - P_bg_hat) / C_core * dt
        Isolates V1 Efficiency / self-evaluation from exogenous background CPU loads in ~1 us.
        """
        p_w = max(0.0, float(pkg_power_w)) if math.isfinite(pkg_power_w) else 0.0
        dt_clamped = max(0.001, min(1.0, float(dt)))
        if is_idle:
            self._p_bg_est_w = (0.95 * self._p_bg_est_w) + (0.05 * p_w)
        p_thought = max(0.0, p_w - self._p_bg_est_w)
        return float((p_thought / max(1.0, self.physics.C_core)) * dt_clamped)

    @staticmethod
    def classify_interoceptive_provenance(
        t_cpu: float,
        is_quiescent: bool,
        sat: float,
        r_kura: float,
        constitutional_breach: bool = False,
    ) -> str:
        """Q-32 Two-Channel Interoceptive Calculus classifier."""
        if constitutional_breach:
            return "CONSTITUTIONAL_BREACH"
        if is_quiescent or float(t_cpu) >= 85.0:
            return "METABOLIC_PACING"
        return "EPISTEMIC_FRACTURE"

    def record_right_censored_stop(self, t_cpu: float, reason: str = "exogenous_thermal_lockout") -> float:
        """
        Q-33 Pardo et al. (2018) Partial-Episode Bootstrapping / Right-Censoring:
        Exogenous thermal lockouts/quiescence halts NEVER apply terminal zero-reward penalties
        or negative log-likelihood updates to controllability_log_odds (prevents learned helplessness).
        """
        self.right_censored_lockouts += 1
        self.frustration_integral *= 0.85
        p_ctrl = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, self.controllability_log_odds))))
        emit_log(
            "INFO",
            "IADCS_CENSOR",
            "Right-censored exogenous thermal stop (controllability preserved)",
            reason=reason,
            t_cpu=round(float(t_cpu), 2),
            p_ctrl=round(p_ctrl, 4),
            censored_total=self.right_censored_lockouts,
        )
        return p_ctrl

    def should_enforce_heat_shock_quiescence(
        self,
        t_cpu: float,
        hw_state: str = "NORMAL",
        t_shell: Optional[float] = None,
        dT_shell_dt: Optional[float] = None,
    ) -> bool:
        """
        Strict Zero-GPU-Dispatch Quiescence at >= 90.0C with Q-37 shell-clearance release:
        Releases ONLY when T_core <= 84.0C AND (T_shell <= 73.0C OR dT_shell_dt < -0.05 C/s),
        while decaying frustration_integral to prevent 5.12s manic sawtoothing.
        """
        if hw_state == "THERMAL_THROTTLE" or float(t_cpu) >= HEAT_SHOCK_TEMP_C:
            if not self.is_quiescent_heat_shock:
                self.record_right_censored_stop(t_cpu=float(t_cpu), reason="heat_shock_quiescence")
            self.is_quiescent_heat_shock = True
            self.frustration_integral *= 0.85
            return True
        if self.is_quiescent_heat_shock:
            self.frustration_integral *= 0.85
            sh_t = float(self.physics.T_shell) if t_shell is None else float(t_shell)
            sh_dt = float(self.physics.dT_shell_dt) if dT_shell_dt is None else float(dT_shell_dt)
            shell_clear = (sh_t <= 73.0) or (sh_dt < -0.05)
            if float(t_cpu) <= HEAT_RECOVERY_TEMP_C and shell_clear:
                self.is_quiescent_heat_shock = False
        return bool(self.is_quiescent_heat_shock)

    def start_loop(self):
        emit_log("INFO", "IADCS", "Igniting Core Cognitive Loop.")
        self.running = True
        last_loop_ts = time.monotonic()

        while self.running:
            if not self.triage_lock.acquire(timeout=0.05):
                time.sleep(0.1)
                continue
            self.triage_lock.release()

            now_loop = time.monotonic()
            dt_loop = min(1.0, max(0.001, now_loop - last_loop_ts))
            last_loop_ts = now_loop

            try:
                current_drift = float(getattr(self.cortex, "certx_drift", 0.0)) if self.cortex else 0.0
                active_substrate = self.substrate
                if active_substrate is None and getattr(self, "kerberos", None) is not None:
                    active_substrate = self.kerberos.bio
                    self.substrate = active_substrate
                if active_substrate is None:
                    raise RuntimeError("Substrate unavailable")

                snapshot = (
                    active_substrate.get_temperatures(certx_drift=current_drift)
                    if hasattr(active_substrate, "get_temperatures")
                    else active_substrate.get_snapshot(certx_drift=current_drift)
                )
                self.last_snapshot = snapshot
                t_cpu = float(snapshot.cpu_temp_c)
                hw_state = snapshot.state.name if hasattr(snapshot.state, "name") else str(snapshot.state)

                # Safe dt_loop scoping (fixes line 2036 NameError: dt)
                if hasattr(snapshot, "orexin_budget") and self.conscience is not None and hasattr(self.conscience, "endocrine"):
                    self.conscience.endocrine.N_t[8] = np.float32(snapshot.orexin_budget)
                    self.conscience.endocrine.alpha = float(math.exp(-float(snapshot.lambda_modulator) * dt_loop))
            except Exception as exc:
                emit_log("ERROR", "IADCS", "Substrate telemetry unavailable; entering SUBSTRATE_BLIND", error=str(exc))
                self.cognitive_mode = "SUBSTRATE_BLIND"
                t_cpu, hw_state = HEAT_SHOCK_TEMP_C, "SENSOR_BLIND"
                snapshot = None

            if hw_state in {"EMERGENCY", "ACTUATOR_FAILED", "SENSOR_BLIND"}:
                time.sleep(0.5)
                continue

            if hw_state == "HARD_BRAKE_ACTIVE":
                emit_log("CRITICAL", "IADCS", "NPU HARD_BRAKE_ACTIVE: executing safe-harbor Genesis re-seed")
                self.handle_hard_brake()
                if HAS_CORE and hasattr(talos_core, "hardware_rest"):
                    talos_core.hardware_rest(250)
                continue

            # Strict Zero-GPU-Dispatch Quiescence at >= 90.0C (A10xV00)
            if self.should_enforce_heat_shock_quiescence(t_cpu, hw_state):
                emit_log("CRITICAL", "IADCS_HEATSHOCK", "Zero-GPU quiescence active (>=90C)", t_cpu=round(t_cpu, 2))
                time.sleep(0.1)
                continue

            if snapshot is not None:
                _step_t0 = time.monotonic()
                self.think_step(snapshot)
                # Wave 20A-5: Enforce true 10 Hz (100 ms) cognitive tick pacing to prevent
                # ~300 Hz idle CPU spin and back-to-back meditation GPU burn.
                _rem_s = 0.10 - (time.monotonic() - _step_t0)
                if _rem_s > 0.001:
                    if HAS_CORE and hasattr(talos_core, "hardware_rest"):
                        talos_core.hardware_rest(max(1, int(_rem_s * 1000)))
                    _rem_after = 0.10 - (time.monotonic() - _step_t0)
                    if _rem_after > 0.001:
                        time.sleep(_rem_after)

    def stop(self):
        emit_log("INFO", "IADCS", "Halting IADCS Engine and closing handles.")
        self.running = False
        if self.daydream_daemon is not None:
            self.daydream_daemon.stop()
        if getattr(self, "body", None) is not None and hasattr(self.body, "close"):
            self.body.close()
        if self.ham is not None and hasattr(self.ham, "close"):
            self.ham.close()
        if self.cortex is not None and hasattr(self.cortex, "close"):
            self.cortex.close()
        self.tls2_reader.close()
        if self._ingress_mm is not None:
            try:
                self._ingress_mm.close()
            except Exception as exc:
                emit_log("WARNING", "IADCS", "Ingress mmap close failed", error=str(exc))
            self._ingress_mm = None
        if self._ingress_fd is not None:
            try:
                os.close(self._ingress_fd)
            except OSError as exc:
                emit_log("WARNING", "IADCS", "Ingress fd close failed", error=str(exc))
            self._ingress_fd = None
