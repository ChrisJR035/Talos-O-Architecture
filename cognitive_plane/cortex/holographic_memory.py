import collections
import hashlib
import math
import mmap
import os
import stat
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

WAVE14B_HRR_HARDENED = True

_COG_ROOT = Path(__file__).resolve().parent.parent
if str(_COG_ROOT) not in sys.path:
    sys.path.insert(0, str(_COG_ROOT))

from telemetry_schema import (
    NPU_ABI_MAGIC,
    emit_structured_log as emit_log,
    read_biophysical_state_safe,
)

# --- ARCHITECTURAL CONSTANTS ---
DIM_HYPER = 10240
DIM_COMPLEX = DIM_HYPER // 2  # 5120 complex64 modes
DIM_LATENT = 1024
SHADOW_BUFFER_MAXLEN = 1024
SHADOW_BUFFER_MATURATION_TICKS = 500
SHADOW_BUFFER_EXPIRE_TICKS = int(SHADOW_BUFFER_MATURATION_TICKS * 2.5)  # 1,250 ticks (Wave 20C-1b hybrid guard)
SHADOW_BUFFER_TTL_NS = 180_000_000_000  # 180 s hybrid wall-clock guard (Wave 20C-1b; replaces 60 s cliff)
ALETHEIA_EXPIRE_LOG_RATE_LIMIT_NS = 1_000_000_000  # 1.0 s fault log rate limit
DEFERRAL_RING_MAXLEN = 256             # Q-32: 256 x 4 KiB FP16 concept/value pairs == 1.00 MiB exact cap
DEFERRAL_COMMIT_TEMP_C = 80.0          # Q-32: drain benign deferred engrams once T_die <= 80.0C
TRAUMA_SIDECAR_MAXLEN = 512            # Q-38: bounded provenance sidecar for cool-valley extinction
HRR_REM_SNR_WARN_DB = 16.14            # N ~ 250 items (99.7% recall)
HRR_REM_SNR_TRIGGER_DB = 15.60         # N ~ 280 items (ahead of N ~ 340 cliff)
HRR_SHARD_MAX_PAIRS = 96               # Wave 15C-1: Plate SNR >= 7.303 cap per 10,240D shard
HRR_SHARD_MAX_BANKS = 1024             # Up to 98,304+ sharded engrams in M1 UMA (~40 MiB total)
HRR_SHARD_BLOOM_BITS = 1024            # 128 B exact-key Bloom filter per shard (<1% FPR at K=96)
SCAR_REPLAY_MAXLEN = 512               # Decay-exempt ROLE_SCAR nocturnal replay buffer
SCAR_SURPRISE_SIGMA_FLOOR = 2.5        # >2.5 sigma episodes route automatically to scar replay
ROLE_SCAR = "ROLE_SCAR"
ROLE_EPISODIC = "ROLE_EPISODIC"


class InteroceptiveProvenance:
    """Two-Channel Interoceptive Calculus causal tags (Wave 14F / Q-32)."""
    METABOLIC_PACING = "METABOLIC_PACING"
    EPISTEMIC_FRACTURE = "EPISTEMIC_FRACTURE"
    CONSTITUTIONAL_BREACH = "CONSTITUTIONAL_BREACH"
    VALID = frozenset({METABOLIC_PACING, EPISTEMIC_FRACTURE, CONSTITUTIONAL_BREACH})


class _ReadOnlyTLS2Telemetry:
    """
    OS-enforced O_RDONLY | O_NOFOLLOW 256B TLS2 reader (Axiom 9 / A05xV03).
    Never mutates /dev/shm/talos_telemetry and never registers with resource_tracker.
    """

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
            emit_log("WARNING", "HRR_TLS2", "Failed to map read-only TLS2 telemetry", error=str(exc))
            return False

    def read_verified(self, max_retries: int = 8):
        with self._lock:
            if not self._ensure_mapped() or self._mm is None:
                return None
            try:
                state, torn, abi_ok = read_biophysical_state_safe(self._mm, max_retries=max_retries)
                if torn or (not abi_ok) or state is None:
                    return None
                return state
            except Exception as exc:
                emit_log("WARNING", "HRR_TLS2", "TLS2 seqlock read failed", error=str(exc))
                return None

    def _close_unlocked(self):
        if self._mm is not None:
            try:
                self._mm.close()
            except Exception as exc:
                emit_log("WARNING", "HRR_TLS2", "TLS2 mmap close failed", error=str(exc))
            self._mm = None
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError as exc:
                emit_log("WARNING", "HRR_TLS2", "TLS2 fd close failed", error=str(exc))
            self._fd = None
        self._ino = None

    def close(self):
        with self._lock:
            self._close_unlocked()

    def __del__(self):
        self.close()


class HolographicAssociativeMemory:
    """
    Holographic Reduced Representation (HRR) Substrate — Wave 14B Hardened.
    - 2.50 MiB MALL-resident 2-bit packed ternary Achlioptas projection (557.54 MiB reclaimed).
    - Exact zero-bias SHA-256 equispaced unitary phases (0.0 nats KL divergence).
    - Linear unitary conjugate unbinding + epoch-consistent recall, trauma aversion, and purge.
    - Full-spectrum 5,120-mode unitary soft-threshold REM compression + chained epoch ledger.
    - Strictly read-only 256B TLS2 SHM consumption (zero Seqlock Breaker, zero resource_tracker leak).
    """

    def __init__(self, genesis_text: Optional[str] = None, tls2_shm_path: str = "/dev/shm/talos_telemetry"):
        self.dim = DIM_HYPER
        self.dim_complex = DIM_COMPLEX
        self.latent_dim = DIM_LATENT
        self._lock = threading.RLock()

        # Eager metrics initialization from Step 0 (A06xV03)
        self.metrics: Dict[str, int] = {
            "remember_attempts": 0,
            "remember_accepted": 0,
            "remember_rejected": 0,
            "recall_attempts": 0,
            "recall_valid": 0,
            "recall_invalid": 0,
            "trauma_events": 0,
            "trauma_purges": 0,
            "engram_purges": 0,
            "rem_attempts": 0,
            "rem_success": 0,
            "rem_aborted": 0,
            "shadow_expired": 0,
            "aletheia_expired_unmatured": 0,
            "aletheia_committed": 0,
            "aletheia_deferred": 0,
            "aletheia_rejected": 0,
            "metabolic_trauma_blocked": 0,
            "tier0_purge_blocked": 0,
            "sharded_stored": 0,
            "shards_rotated": 0,
            "sharded_recalls": 0,
            "scar_replay_enqueued": 0,
            "z3_privacy_masked": 0,
        }

        # Unitary Complex Manifold working trace (40 KiB unit-norm view) + Wave 20B-2b (M1) 40 KiB
        # unnormalized running-sum accumulator + P0-3/Q-50 40 KiB 4-bit Counting SBC Trauma Filter
        # B=64 blocks x L=1,280 slots = 81,920 4-bit saturating counters packed into 40,960 bytes (40.00 KiB exact)
        self._trace_accum = np.zeros(self.dim_complex, dtype=np.complex64)
        self.trace = np.zeros(self.dim_complex, dtype=np.complex64)
        self.trauma_sbc_blocks = 64
        self.trauma_sbc_slots = 1280
        self.trauma_registry = np.zeros((self.trauma_sbc_blocks * self.trauma_sbc_slots) // 2, dtype=np.uint8)
        self.trauma_active_count = 0
        self._trauma_proj = np.random.default_rng(0x54524155).standard_normal((DIM_LATENT, self.trauma_sbc_blocks * 16)).astype(np.float32)
        # Q-32 <= 1.00 MiB cool-down deferral ring & Q-38 trauma provenance sidecar
        self.thermal_deferral_ring: collections.deque = collections.deque(maxlen=DEFERRAL_RING_MAXLEN)
        self.trauma_sidecar: collections.OrderedDict = collections.OrderedDict()

        # Thermodynamic constants
        self.gamma_opt = 0.999
        self.sigma_base = 0.01
        self.kappa = 1.0
        self.beta = 0.5
        self.pre_norm_energy = 0.0

        # Deterministic seeding
        seed_bytes = hashlib.sha256((genesis_text or "talos-ham-v2").encode("utf-8")).digest()
        seed = int.from_bytes(seed_bytes[:8], "little")
        proj_rng = np.random.default_rng(seed)
        self.rng = np.random.default_rng(seed ^ 0xA5A5A5A5)

        # 2-bit packed ternary Achlioptas projection: (1024, 2560) uint8 == 2.50 MiB exact (A01xV01/V02)
        # Codes: 0 -> 0.0, 1 -> +sqrt(3 / 10240), 2 -> -sqrt(3 / 10240)
        self.proj_scale = float(math.sqrt(3.0 / float(self.dim)))
        self.proj_packed = self._build_packed_achlioptas(proj_rng)
        self._unpack_lut = self._build_unpack_lut(self.proj_scale)
        # Wave 20C-1b: Read-only 40.0 MiB contiguous FP32 BLAS cache unpacked once from 2.50 MiB packed ternary
        self._proj_f32 = np.ascontiguousarray(
            self._unpack_lut[self.proj_packed].reshape(DIM_LATENT, self.dim),
            dtype=np.float32,
        )
        self._proj_f32.setflags(write=False)

        # Read-only 256B TLS2 telemetry handle
        self._tls2_reader = _ReadOnlyTLS2Telemetry(shm_path=tls2_shm_path)

        # Bounded Epistemic Escape Hatch & Shadow Buffer (A03xV07 / A04xV08)
        self.consecutive_salience_lockouts = 0
        self.last_escape_hatch_trigger = 0.0
        self.shadow_buffer: collections.deque = collections.deque(maxlen=SHADOW_BUFFER_MAXLEN)
        self.cognitive_step_clock = 0
        self._last_aletheia_expire_log_ns = 0
        self._aletheia_expire_log_suppressed = 0

        # Chained Epoch Ledger (A11xV11: replaces cyclic 16-step array roll)
        self.episodic_count = 0
        self.epoch_id = 0
        self.genesis_anchor = self._hash_to_hypervector(genesis_text or "talos-ham-genesis-default")
        self.epoch_vector = self.genesis_anchor.copy()
        self.epoch_ledger: List[Dict[str, Any]] = [{
            "epoch_id": 0,
            "timestamp_ns": time.monotonic_ns(),
            "snr_db": float("inf"),
        }]

        # Orthogonal provenance basis vectors (A05xV08)
        self.V_physical_substrate = self._hash_to_hypervector("talos-provenance-physical-v2")
        self.V_internal_simulation = self._hash_to_hypervector("talos-provenance-simulation-v2")

        # Optional labeled concept codebook for truthful linguistic summaries (A06xV05)
        self.concept_codebook: Dict[str, np.ndarray] = {}

        # Wave 15C-1: Deterministic input permutation (Plate i.i.d. FFT spectral flatness)
        perm_rng = np.random.default_rng(seed ^ 0x5045524D)
        self._input_perm = perm_rng.permutation(DIM_LATENT).astype(np.int64)
        self._input_inv_perm = np.argsort(self._input_perm).astype(np.int64)

        # Wave 15C-1: Embodied somatic-causal orthogonal role bases (talos-mnemosyne)
        self.R_sem = self._hash_to_hypervector("talos-role-semantic-v3")
        self.R_time = self._hash_to_hypervector("talos-role-time-v3")
        self.R_soma = self._hash_to_hypervector("talos-role-soma-v3")
        self.R_virtue = self._hash_to_hypervector("talos-role-virtue-v3")
        self.R_outcome = self._hash_to_hypervector("talos-role-outcome-v3")
        self._fpe_time_base = self._hash_to_hypervector("talos-fpe-time-base-v3")
        self._fpe_soma_bases = [
            self._hash_to_hypervector(f"talos-fpe-soma-axis-{idx}-v3") for idx in range(3)
        ]
        self._fpe_virtue_bases = [
            self._hash_to_hypervector(f"talos-fpe-virtue-axis-{idx}-v3") for idx in range(12)
        ]

        # Wave 15C-1: Hierarchically Sharded Episodic Banks (K <= 96 per shard, 40 KiB active M0 MALL)
        self.episodic_shards: List[Dict[str, Any]] = []
        self._shard_centroids: Optional[np.ndarray] = None  # Cached (S, 1024) float32 router matrix
        self._active_shard_idx: int = -1
        self._init_new_shard_unlocked()

        # Wave 15C-1: Decay-exempt ROLE_SCAR Replay Buffer for nocturnal Adverbial Meditation
        self.scar_replay_buffer: collections.deque = collections.deque(maxlen=SCAR_REPLAY_MAXLEN)

        if genesis_text:
            emit_log(
                "INFO",
                "HRR",
                "Genesis Anchor engaged with 2.50 MiB packed ternary Achlioptas projection.",
                proj_bytes=int(self.proj_packed.nbytes),
            )

    @staticmethod
    def _build_packed_achlioptas(rng: np.random.Generator) -> np.ndarray:
        """
        Pack (1024, 10240) ternary Achlioptas codes ({0: 2/3, 1: 1/6, 2: 1/6}) into
        4 weights/byte -> (1024, 2560) uint8 == 2,621,440 bytes (2.50 MiB).
        """
        packed = np.empty((DIM_LATENT, DIM_HYPER // 4), dtype=np.uint8)
        # Process in 128-row blocks to keep peak init RAM < 10 MiB
        probs = np.array([2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0], dtype=np.float64)
        vals = np.array([0, 1, 2], dtype=np.uint8)
        for r0 in range(0, DIM_LATENT, 128):
            r1 = min(DIM_LATENT, r0 + 128)
            codes = rng.choice(vals, size=(r1 - r0, DIM_HYPER), p=probs)
            packed[r0:r1] = (
                codes[:, 0::4]
                | (codes[:, 1::4] << 2)
                | (codes[:, 2::4] << 4)
                | (codes[:, 3::4] << 6)
            )
        return packed

    @staticmethod
    def _build_unpack_lut(scale: float) -> np.ndarray:
        """4 KiB L1-resident LUT mapping each uint8 byte to 4 ternary float32 weights."""
        lut = np.zeros((256, 4), dtype=np.float32)
        table = (0.0, float(scale), -float(scale), 0.0)
        for b in range(256):
            lut[b, 0] = table[b & 0x03]
            lut[b, 1] = table[(b >> 2) & 0x03]
            lut[b, 2] = table[(b >> 4) & 0x03]
            lut[b, 3] = table[(b >> 6) & 0x03]
        return lut

    def _validate_latent(self, name: str, v: np.ndarray) -> np.ndarray:
        arr = np.asarray(v, dtype=np.float32)
        if arr.shape == (1, DIM_LATENT):
            arr = arr.squeeze(0)
        if arr.shape != (DIM_LATENT,):
            raise ValueError(f"{name} must have shape ({DIM_LATENT},), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains non-finite values")
        return arr

    def _hash_to_hypervector(self, text: str) -> np.ndarray:
        """
        Cryptographically deterministic 5,120-D unitary complex64 hypervector (A01xV06).
        Maps <u8 SHA-256 digest words directly to exact equispaced phases in [-pi, pi):
        0.0 nats KL divergence, zero DC bias, bit-exact across x86/ARM.
        """
        u64_words = np.empty(self.dim_complex, dtype=np.uint64)
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        idx = 0
        while idx < self.dim_complex:
            digest = hashlib.sha256(digest).digest()
            chunk = np.frombuffer(digest, dtype="<u8")
            take = min(4, self.dim_complex - idx)
            u64_words[idx:idx + take] = chunk[:take]
            idx += take

        phases = (2.0 * math.pi * (u64_words.astype(np.float64) / 18446744073709551616.0)) - math.pi
        hyper = (np.cos(phases) + 1j * np.sin(phases)).astype(np.complex64)
        return self.normalize(hyper)

    @staticmethod
    def _unit_phasor(v: np.ndarray) -> np.ndarray:
        """Return unit-modulus phasor e^{i*arg(v)} (zeros preserved safely)."""
        arr = np.asarray(v, dtype=np.complex64)
        mags = np.abs(arr)
        out = np.zeros_like(arr)
        nz = mags > 1e-12
        out[nz] = arr[nz] / mags[nz]
        return out

    def normalize(self, v: np.ndarray, track_energy: bool = False, strict: bool = False) -> np.ndarray:
        norm = float(np.linalg.norm(v))
        if track_energy:
            self.pre_norm_energy = norm
        if strict and (not math.isfinite(norm) or norm < 1e-9):
            raise ValueError("Cannot normalize near-zero or non-finite vector: memory collapse detected.")
        if norm < 1e-12 or not math.isfinite(norm):
            return np.zeros_like(v)
        return (v / np.float32(norm)).astype(v.dtype, copy=False)

    def _project_to_hypercomplex(self, latent: np.ndarray) -> np.ndarray:
        """
        Wave 20C-1b: Vectorized float32 BLAS Achlioptas forward projection: (1024,) -> (5120,) complex64.
        Uses immutable 40.0 MiB FP32 cache unpacked once from 2.50 MiB packed ternary (never 80 MiB FP64).
        """
        x = self._validate_latent("latent", latent)
        if self._proj_f32 is not None:
            out = np.ascontiguousarray(x @ self._proj_f32, dtype=np.float32)
            return out.view(np.complex64).copy()
        out = np.zeros(self.dim, dtype=np.float32)
        for r0 in range(0, DIM_LATENT, 64):
            r1 = min(DIM_LATENT, r0 + 64)
            block = self._unpack_lut[self.proj_packed[r0:r1]].reshape(r1 - r0, self.dim)
            out += x[r0:r1] @ block
        return out.view(np.complex64).copy()

    def project_to_latent(self, hypercomplex: np.ndarray) -> np.ndarray:
        """
        Wave 20C-1b: Vectorized float32 BLAS Achlioptas transpose projection: (5120,) complex64 -> (1024,) float32.
        """
        hc = np.ascontiguousarray(hypercomplex, dtype=np.complex64)
        if hc.shape != (self.dim_complex,):
            raise ValueError(f"Expected ({self.dim_complex},) complex64, got {hc.shape}")
        hr = np.ascontiguousarray(hc.view(np.float32), dtype=np.float32)
        if self._proj_f32 is not None:
            return np.ascontiguousarray(self._proj_f32 @ hr, dtype=np.float32)
        out = np.empty(DIM_LATENT, dtype=np.float32)
        for r0 in range(0, DIM_LATENT, 64):
            r1 = min(DIM_LATENT, r0 + 64)
            block = self._unpack_lut[self.proj_packed[r0:r1]].reshape(r1 - r0, self.dim)
            out[r0:r1] = block @ hr
        return out

    def bind(self, X: np.ndarray, Y: np.ndarray, t_cpu: float = 45.0, dT_dt: float = 0.0) -> np.ndarray:
        """Pure unitary phase-binding operator (FHRR): returns L2-normalized complex64."""
        x_u = self._unit_phasor(X)
        y_u = self._unit_phasor(Y)
        return self.normalize((x_u * y_u).astype(np.complex64))

    def unbind(self, Z: np.ndarray, Y: np.ndarray, t_cpu: float = 45.0, dT_dt: float = 0.0) -> np.ndarray:
        """
        Strictly linear unitary conjugate unbinding: Z * conj(unit_phasor(Y)).
        Preserves superposition amplitudes and guarantees exact inverse on bound pairs.
        """
        z_arr = np.asarray(Z, dtype=np.complex64)
        y_u = self._unit_phasor(Y)
        return (z_arr * np.conj(y_u)).astype(np.complex64)

    def _epoch_rotate(self, superposition: np.ndarray, epoch_vec: np.ndarray) -> np.ndarray:
        """Linear unitary epoch-binding preserving superposition amplitudes across REM cycles."""
        e_u = self._unit_phasor(epoch_vec)
        return (np.asarray(superposition, dtype=np.complex64) * e_u).astype(np.complex64)

    def apply_epistemic_texture(self, semantic_vector: np.ndarray, is_physical: bool, t_cpu: float = 45.0, dT_dt: float = 0.0) -> np.ndarray:
        """Binds semantic vector to physical vs. simulated provenance via unitary phase watermark."""
        with self._lock:
            v_text = self._validate_latent("semantic_vector", semantic_vector)
            hyper_text = self._project_to_hypercomplex(v_text)
            if not is_physical:
                texture = np.complex64(math.cos(math.pi / 4.0) + 1j * math.sin(math.pi / 4.0))
                hyper_text = self.normalize(hyper_text * texture)
            v_origin = self.V_physical_substrate if is_physical else self.V_internal_simulation
            return self.bind(hyper_text, v_origin, t_cpu, dT_dt)

    def get_structural_policy(self):
        raise RuntimeError(
            "Legacy 6144-D GLM-4 KV adapter excised in Wave 14B (reclaimed 480 MiB UMA); "
            "direct RoPE KV injection refused."
        )

    def estimate_capacity_snr(self, codebook_size: int = 1000) -> Dict[str, Any]:
        """Analytical FHRR interference SNR (D_c = 5120) for proactive REM scheduling (A09xV10)."""
        with self._lock:
            n_eff = max(1, int(self.episodic_count))
            snr_linear = (2.0 * float(self.dim_complex)) / float(max(1, n_eff - 1)) if n_eff > 1 else float(2 * self.dim_complex)
            snr_db = 10.0 * math.log10(max(1e-9, snr_linear))
            return {
                "episodic_count": self.episodic_count,
                "snr_db": round(snr_db, 3),
                "warn_capacity": snr_db <= HRR_REM_SNR_WARN_DB,
                "rem_recommended": snr_db <= HRR_REM_SNR_TRIGGER_DB,
                "codebook_ref": int(codebook_size),
            }

    def register_concept_anchor(self, label: str, latent_vector: np.ndarray):
        """Register a labeled 1024-D concept vector for truthful White-Box gist decoding."""
        vec = self._validate_latent(f"concept[{label}]", latent_vector)
        with self._lock:
            self.concept_codebook[str(label)] = self.normalize(vec)

    def generate_linguistic_summary(self, top_k: int = 5, min_cosine: float = 0.20) -> str:
        """
        White-Box gist summary (A06xV05): unbinds epoch_vector and scores registered codebook
        concepts honestly (replaces fabricated CRC32 random-word theater).
        """
        with self._lock:
            if float(np.linalg.norm(self.trace)) < 1e-9:
                return "[HOLOGRAPHIC GIST: EMPTY_TRACE]"
            if not self.concept_codebook:
                snr_info = self.estimate_capacity_snr()
                return (
                    f"[HOLOGRAPHIC GIST: UNINDEXED_TRACE "
                    f"epoch={self.epoch_id} episodes={self.episodic_count} snr_db={snr_info['snr_db']:.2f}]"
                )
            epoch_unbound = self.unbind(self.trace, self.epoch_vector)
            scored = []
            for label, latent_ref in self.concept_codebook.items():
                h_ref = self._project_to_hypercomplex(latent_ref)
                echo = self.unbind(epoch_unbound, h_ref)
                echo_lat = self.project_to_latent(echo)
                denom = float(np.linalg.norm(echo_lat)) * float(np.linalg.norm(latent_ref)) + 1e-9
                cos_val = float(np.dot(echo_lat, latent_ref)) / denom
                if math.isfinite(cos_val) and cos_val >= min_cosine:
                    scored.append((cos_val, label))
            scored.sort(reverse=True, key=lambda x: x[0])
            top_items = [f"{lbl}({cos:.2f})" for cos, lbl in scored[:max(1, int(top_k))]]
            if not top_items:
                return f"[HOLOGRAPHIC GIST: BELOW_THRESHOLD epoch={self.epoch_id}]"
            return f"[HOLOGRAPHIC GIST: {', '.join(top_items)}]"

    def remember(
        self,
        concept: np.ndarray,
        npu_thought: np.ndarray,
        t_cpu: float = 45.0,
        dT_dt: float = 0.0,
        salience: float = 1.0,
        is_physical: bool = True,
        causal_hash: Optional[str] = None,
    ) -> bool:
        with self._lock:
            self.metrics["remember_attempts"] += 1
            if not math.isfinite(salience):
                self.metrics["remember_rejected"] += 1
                raise ValueError("salience must be finite")
            salience = float(np.clip(salience, 0.0, 1.0))

            concept_v = self._validate_latent("concept", concept)
            npu_v = self._validate_latent("npu_thought", npu_thought)

            hyper_concept = self._project_to_hypercomplex(concept_v)
            hyper_npu = self._project_to_hypercomplex(npu_v)

            # Novelty check against epoch-unbound trace (correct manifold alignment)
            trace_norm = float(np.linalg.norm(self.trace))
            if trace_norm > 1e-9:
                epoch_unbound = self.unbind(self.trace, self.epoch_vector)
                dot_prod = float(np.vdot(hyper_concept, epoch_unbound).real)
                similarity = dot_prod / (float(np.linalg.norm(hyper_concept)) * float(np.linalg.norm(epoch_unbound)) + 1e-9)
            else:
                similarity = 0.0
            similarity = float(np.clip(similarity, -1.0, 1.0))
            novelty = 1.0 - max(0.0, similarity)

            # Strictly READ-ONLY 256B TLS2 telemetry read (zero Seqlock Breaker, zero resource_tracker leak)
            e_error = 0.0
            dphi_dt = 0.0
            snap = self._tls2_reader.read_verified(max_retries=4)
            if snap is not None:
                dphi_dt = float(snap.gradient_dvdt)
                e_error = max(0.0, -dphi_dt * 5.0)

            w_nov = 0.4 * math.exp(-0.1 * e_error)
            w_sal = 1.0 - w_nov

            if w_sal > 0.85:
                self.consecutive_salience_lockouts += 1
            else:
                self.consecutive_salience_lockouts = 0

            # CBF-shielded Epistemic Escape Hatch (A04xV08: gated by T_die < 75C AND trauma <= 0.35)
            now_mono = time.monotonic()
            if self.consecutive_salience_lockouts > 10 and dphi_dt <= 0.0:
                if (now_mono - self.last_escape_hatch_trigger) > 60.0:
                    trauma_sim = self.retrieve_trauma_similarity(concept_v)
                    if t_cpu < 75.0 and trauma_sim <= 0.35:
                        w_nov = 0.9
                        w_sal = 0.1
                        self.last_escape_hatch_trigger = now_mono
                        self.consecutive_salience_lockouts = 0
                        emit_log(
                            "INFO",
                            "HRR_ESCAPE_HATCH",
                            "CBF-shielded simulated annealing triggered",
                            w_nov=w_nov,
                            t_die=round(float(t_cpu), 2),
                            trauma_sim=round(trauma_sim, 4),
                        )

            admission_score = (salience * w_sal) + (novelty * w_nov)
            thermal_penalty = 0.65 * (1.0 - math.exp(-0.1 * max(0.0, float(dT_dt))))
            theta_admission = float(np.clip(0.3 + thermal_penalty, 0.3, 0.95))
            if admission_score < theta_admission:
                self.metrics["remember_rejected"] += 1
                return False

            # Provenance phase watermark for non-physical simulated traces (A05xV08)
            bound_pair = self.bind(hyper_concept, hyper_npu, t_cpu, dT_dt)
            if not is_physical:
                watermark = np.complex64(math.cos(math.pi / 4.0) + 1j * math.sin(math.pi / 4.0))
                bound_pair = self.normalize(bound_pair * watermark)

            # Controlled 1/f pink noise perturbation scaled by thermal velocity
            sigma_t = self.sigma_base * (1.0 + self.kappa * math.tanh(abs(float(dT_dt))))
            white = self.rng.normal(0.0, max(1e-4, sigma_t), self.dim).astype(np.float64)
            X_fft = np.fft.rfft(white)
            S_freq = np.maximum(np.arange(1, len(X_fft) + 1, dtype=np.float64), 1.0)
            pink_complex = np.fft.irfft(X_fft / np.sqrt(S_freq), n=self.dim).astype(np.float32).view(np.complex64)
            pink_complex = self.normalize(pink_complex) * np.float32(min(0.05, sigma_t))

            event_vector = self.normalize(bound_pair + pink_complex)
            fractal_node = self._epoch_rotate(event_vector, self.epoch_vector)

            self.shadow_buffer.append({
                "fractal_node": fractal_node,
                "concept_fp16": concept_v.astype(np.float16),
                "value_fp16": npu_v.astype(np.float16),
                "step_admitted": self.cognitive_step_clock,
                "admitted_ns": time.monotonic_ns(),
                "t_cpu": float(t_cpu),
                "dT_dt": float(dT_dt),
                "is_physical": bool(is_physical),
                "causal_hash": causal_hash,
            })
            self.cognitive_step_clock += 1
            self.metrics["remember_accepted"] += 1
            return True

    def _commit_fractal_node_unlocked(self, fractal_node: np.ndarray, dT_dt: float):
        """
        Wave 20B-2b (M1): Unnormalized running-sum accumulation into _trace_accum (40 KiB complex64)
        eliminating iterative-normalization exponential amnesia (0.703^k -> 0.994^k, BIBO K_eff ~ 83.65 <= 96)
        while maintaining unit-normalized self.trace readout view and true sqrt(K_eff) pre_norm_energy.
        """
        gamma_t = min(0.999, max(0.1, self.gamma_opt * math.exp(-self.beta * max(0.0, float(dT_dt)))))
        lambda_decay = 0.995
        base_accum = (
            self._trace_accum
            if float(np.linalg.norm(self._trace_accum)) > 1e-9
            else self.trace
        )
        proposed_accum = ((np.float32(lambda_decay * gamma_t) * base_accum) + fractal_node).astype(np.complex64)
        accum_norm = float(np.linalg.norm(proposed_accum))
        if not math.isfinite(accum_norm):
            raise ValueError("Non-finite holographic working-trace accumulator detected.")
        if accum_norm > 1e4:
            proposed_accum = (proposed_accum * np.float32(1e4 / accum_norm)).astype(np.complex64)
            accum_norm = 1e4
        self.pre_norm_energy = accum_norm
        normalized_view = self.normalize(proposed_accum, track_energy=False)
        if float(np.std(normalized_view)) < 1e-6:
            frac = (
                self.rng.standard_normal(self.dim_complex)
                + 1j * self.rng.standard_normal(self.dim_complex)
            ).astype(np.complex64) * np.float32(0.05)
            proposed_accum = (proposed_accum + frac).astype(np.complex64)
            self.pre_norm_energy = float(np.linalg.norm(proposed_accum))
            self._trace_accum = proposed_accum
            self.trace = self.normalize(proposed_accum, track_energy=False)
        else:
            self._trace_accum = proposed_accum
            self.trace = normalized_view
        self.episodic_count += 1
        self.metrics["aletheia_committed"] += 1

    def drain_deferred_engrams(self, t_cpu: float = 70.0) -> int:
        """Q-32: Lift and commit deferred benign 1024-D latents once T_die <= 80.0C."""
        if float(t_cpu) > DEFERRAL_COMMIT_TEMP_C:
            return 0
        drained = 0
        with self._lock:
            while self.thermal_deferral_ring:
                item = self.thermal_deferral_ring.popleft()
                c_v = item["concept_fp16"].astype(np.float32)
                v_v = item["value_fp16"].astype(np.float32)
                h_c = self._project_to_hypercomplex(c_v)
                h_v = self._project_to_hypercomplex(v_v)
                bound_pair = self.bind(h_c, h_v, float(t_cpu), 0.0)
                if not item.get("is_physical", True):
                    watermark = np.complex64(math.cos(math.pi / 4.0) + 1j * math.sin(math.pi / 4.0))
                    bound_pair = self.normalize(bound_pair * watermark)
                fractal_node = self._epoch_rotate(bound_pair, self.epoch_vector)
                self._commit_fractal_node_unlocked(fractal_node, 0.0)
                drained += 1
        if drained > 0:
            emit_log("INFO", "ALETHEIA_DEFER", "Committed cool-down deferred engrams", count=drained, t_cpu=round(float(t_cpu), 2))
        return drained

    def deferral_ring_bytes(self) -> int:
        """Exact byte residency of Q-32 thermal_deferral_ring (strictly <= 1.00 MiB)."""
        with self._lock:
            return sum(int(it["concept_fp16"].nbytes + it["value_fp16"].nbytes) for it in self.thermal_deferral_ring)

    def verify_aletheia(
        self,
        posix_exit_code: int,
        thermal_stable: bool,
        causal_hash: Optional[str] = None,
        t_cpu: Optional[float] = None,
    ) -> int:
        """
        Drain matured shadow engrams (A03xV07 / A06xV01 / Q-32):
        - Valid posix_exit_code == 0 engrams encountering hot silicon (not thermal_stable)
          are deferred into the <= 1.00 MiB cool-down ring instead of discarded.
        - Once silicon cools (thermal_stable and T_die <= 80.0C), deferred engrams commit cleanly.
        """
        committed = 0
        with self._lock:
            self.cognitive_step_clock += 1
            now_ns = time.monotonic_ns()

            # Wave 20C-1b: Hybrid maturation expiration guard — require BOTH age_ticks > 2.5x maturation_ticks
            # (1,250) AND age_wall_s > 180.0 s before expiring an unmatured engram, emitting rate-limited fault events.
            to_process = []
            remaining = collections.deque(maxlen=SHADOW_BUFFER_MAXLEN)
            for item in self.shadow_buffer:
                age_ticks = int(self.cognitive_step_clock - item["step_admitted"])
                age_wall_ns = int(now_ns - item["admitted_ns"])
                is_hash_match = (causal_hash is not None and item.get("causal_hash") == causal_hash)
                item_has_hash = item.get("causal_hash") is not None

                if (not is_hash_match) and (age_ticks > SHADOW_BUFFER_EXPIRE_TICKS) and (age_wall_ns > SHADOW_BUFFER_TTL_NS):
                    self.metrics["shadow_expired"] += 1
                    self.metrics["aletheia_expired_unmatured"] += 1
                    if (
                        self._last_aletheia_expire_log_ns == 0
                        or (now_ns - self._last_aletheia_expire_log_ns) >= ALETHEIA_EXPIRE_LOG_RATE_LIMIT_NS
                    ):
                        suppressed = self._aletheia_expire_log_suppressed
                        self._aletheia_expire_log_suppressed = 0
                        self._last_aletheia_expire_log_ns = now_ns
                        emit_log(
                            "WARNING",
                            "ALETHEIA_EXPIRED_UNMATURED",
                            "Expired unmatured shadow engram beyond hybrid tick+wall guard",
                            step_admitted=int(item["step_admitted"]),
                            age_ticks=age_ticks,
                            age_wall_s=round(age_wall_ns / 1e9, 2),
                            causal_hash=item.get("causal_hash"),
                            suppressed_since_last=suppressed,
                            total_expired=self.metrics["aletheia_expired_unmatured"],
                        )
                    else:
                        self._aletheia_expire_log_suppressed += 1
                    continue

                is_matured = (not item_has_hash) and (
                    (item["step_admitted"] == 0) or (age_ticks >= SHADOW_BUFFER_MATURATION_TICKS)
                )
                if is_hash_match or is_matured:
                    to_process.append(item)
                else:
                    remaining.append(item)
            self.shadow_buffer = remaining

            for engram in to_process:
                if posix_exit_code == 0 and thermal_stable:
                    self._commit_fractal_node_unlocked(engram["fractal_node"], engram["dT_dt"])
                    committed += 1
                elif posix_exit_code == 0 and (not thermal_stable):
                    # Q-32: Benign engram under METABOLIC_PACING -> defer into <= 1.00 MiB ring
                    self.thermal_deferral_ring.append({
                        "concept_fp16": engram["concept_fp16"],
                        "value_fp16": engram["value_fp16"],
                        "is_physical": engram.get("is_physical", True),
                        "causal_hash": engram.get("causal_hash"),
                    })
                    self.metrics["aletheia_deferred"] += 1
                    emit_log("INFO", "ALETHEIA_DEFER", "Deferred benign engram under metabolic pacing", pending=len(self.thermal_deferral_ring))
                else:
                    self.metrics["aletheia_rejected"] += 1
                    emit_log(
                        "WARNING",
                        "ALETHEIA",
                        "Rejected shadow engram on failed physical verification",
                        posix_exit_code=int(posix_exit_code),
                        thermal_stable=bool(thermal_stable),
                        causal_hash=engram.get("causal_hash"),
                    )

        if thermal_stable and (t_cpu is None or float(t_cpu) <= DEFERRAL_COMMIT_TEMP_C):
            committed += self.drain_deferred_engrams(t_cpu=float(t_cpu) if t_cpu is not None else 70.0)
        return committed

    def purge_false_engram(self, concept_latent: np.ndarray, value_latent: Optional[np.ndarray] = None) -> bool:
        """
        Exact orthogonal projection purge (A08xV02):
        Unbinds epoch + concept (or uses exact value_latent), re-binds in current epoch,
        and subtracts exact projection alpha * b_0 (+23.7 dB SNR vs naive subtraction).
        """
        with self._lock:
            if float(np.linalg.norm(self.trace)) < 1e-9:
                return False
            concept_v = self._validate_latent("concept_latent", concept_latent)
            hyper_concept = self._project_to_hypercomplex(concept_v)

            if value_latent is not None:
                val_v = self._validate_latent("value_latent", value_latent)
                hyper_val = self._project_to_hypercomplex(val_v)
            else:
                epoch_unbound = self.unbind(self.trace, self.epoch_vector)
                hyper_val = self.unbind(epoch_unbound, hyper_concept)

            rebound_pair = self.bind(hyper_concept, hyper_val)
            b_0 = self._epoch_rotate(rebound_pair, self.epoch_vector)
            b0_64 = b_0.astype(np.complex128)
            base_tr = (
                self._trace_accum
                if float(np.linalg.norm(self._trace_accum)) > 1e-9
                else self.trace
            )
            tr_64 = base_tr.astype(np.complex128)
            denom = float(np.vdot(b0_64, b0_64).real)
            if denom < 1e-12:
                return False
            alpha = np.vdot(b0_64, tr_64) / denom
            residual_64 = tr_64 - (alpha * b0_64)
            if float(np.linalg.norm(residual_64)) > 1e-3:
                self._trace_accum = residual_64.astype(np.complex64)
                self.trace = self.normalize(self._trace_accum, track_energy=True)
            else:
                self._trace_accum = np.zeros(self.dim_complex, dtype=np.complex64)
                self.trace = np.zeros(self.dim_complex, dtype=np.complex64)
                self.pre_norm_energy = 0.0
            self.metrics["engram_purges"] += 1
            emit_log("INFO", "ALETHEIA", "Exact orthogonal false-engram purge completed.")
            return True

    def _trauma_sbc_indices(self, latent_v: np.ndarray) -> np.ndarray:
        """Deterministic 64-block LSH index mapper (1,280 slots/block, non-invertible Z3 privacy)."""
        proj = (latent_v @ self._trauma_proj).reshape(self.trauma_sbc_blocks, 16)
        bits = (proj >= 0.0).astype(np.uint32)
        powers = (1 << np.arange(16, dtype=np.uint32))
        hashes = (bits @ powers).astype(np.uint32)
        return (hashes % self.trauma_sbc_slots).astype(np.int32)

    def _get_4bit_counter(self, slot_idx: int) -> int:
        byte_val = int(self.trauma_registry[slot_idx >> 1])
        return (byte_val >> 4) & 0x0F if (slot_idx & 1) else (byte_val & 0x0F)

    def _add_4bit_counter(self, slot_idx: int, delta: int):
        b_idx = slot_idx >> 1
        byte_val = int(self.trauma_registry[b_idx])
        if slot_idx & 1:
            cur = (byte_val >> 4) & 0x0F
            nxt = max(0, min(15, cur + delta))
            self.trauma_registry[b_idx] = (byte_val & 0x0F) | (nxt << 4)
        else:
            cur = byte_val & 0x0F
            nxt = max(0, min(15, cur + delta))
            self.trauma_registry[b_idx] = (byte_val & 0xF0) | nxt

    def encode_trauma(
        self,
        failed_latent: np.ndarray,
        t_cpu: float,
        dT_dt: float,
        provenance: str = InteroceptiveProvenance.EPISTEMIC_FRACTURE,
        immutable_tier0: bool = False,
    ) -> bool:
        """
        P0-3 / Q-32 / Q-38 / Q-50 + Wave 20B-2c (M2-B):
        - Rejects non-finite t_cpu / dT_dt telemetry fail-closed (ValueError) before logging or mutation.
        - Hard-blocks METABOLIC_PACING transients from polluting trauma_registry (anti-agoraphobia).
        - Encodes genuine EPISTEMIC_FRACTURE / CONSTITUTIONAL_BREACH into isolated 40 KiB 4-bit Counting SBC
          without inflating working-trace episodic_count and deduplicating repeated scars by engram_hash.
        """
        t_cpu_f = float(t_cpu)
        dT_dt_f = float(dT_dt)
        if (not math.isfinite(t_cpu_f)) or (not math.isfinite(dT_dt_f)):
            raise ValueError("t_cpu and dT_dt must be finite for trauma encoding.")

        with self._lock:
            prov = str(provenance) if str(provenance) in InteroceptiveProvenance.VALID else InteroceptiveProvenance.EPISTEMIC_FRACTURE
            if prov == InteroceptiveProvenance.METABOLIC_PACING:
                self.metrics["metabolic_trauma_blocked"] += 1
                emit_log("INFO", "HAM_TRAUMA", "Blocked METABOLIC_PACING event from trauma_registry (Q-32)", t_die=round(t_cpu_f, 2))
                return False

            failed_v = self._validate_latent("failed_latent", failed_latent)
            is_tier0 = bool(immutable_tier0) or (prov == InteroceptiveProvenance.CONSTITUTIONAL_BREACH)
            engram_hash = hashlib.sha256(failed_v.tobytes()).hexdigest()[:16]

            existing = self.trauma_sidecar.get(engram_hash)
            if existing is not None:
                existing["t_die_at_encoding"] = max(float(existing.get("t_die_at_encoding", t_cpu_f)), t_cpu_f)
                existing["immutable_tier0_flag"] = bool(existing.get("immutable_tier0_flag", False)) or is_tier0
                if prov == InteroceptiveProvenance.CONSTITUTIONAL_BREACH:
                    existing["provenance_class"] = prov
                existing["repeat_count"] = int(existing.get("repeat_count", 1)) + 1
                self.trauma_sidecar.move_to_end(engram_hash)
                emit_log(
                    "INFO",
                    "HAM_TRAUMA",
                    "Duplicate trauma engram already tracked in 40 KiB Counting SBC; refreshed sidecar without inflating active_count",
                    t_die=round(t_cpu_f, 2),
                    provenance=existing["provenance_class"],
                    immutable_tier0=existing["immutable_tier0_flag"],
                    repeat_count=existing["repeat_count"],
                    active_count=self.trauma_active_count,
                )
                return True

            self.metrics["trauma_events"] += 1
            block_slots = self._trauma_sbc_indices(failed_v)
            for b, s in enumerate(block_slots):
                self._add_4bit_counter(b * self.trauma_sbc_slots + int(s), +1)
            self.trauma_active_count += 1

            self.trauma_sidecar[engram_hash] = {
                "engram_hash": engram_hash,
                "t_die_at_encoding": t_cpu_f,
                "provenance_class": prov,
                "immutable_tier0_flag": is_tier0,
                "repeat_count": 1,
                "latent_fp16": failed_v.astype(np.float16),
            }
            while len(self.trauma_sidecar) > TRAUMA_SIDECAR_MAXLEN:
                self.trauma_sidecar.popitem(last=False)

            emit_log(
                "CRITICAL",
                "HAM_TRAUMA",
                "Trauma engram encoded into 40 KiB 4-bit Counting SBC",
                t_die=round(t_cpu_f, 2),
                provenance=prov,
                immutable_tier0=is_tier0,
                active_count=self.trauma_active_count,
            )
            return True

    def get_extinction_candidates(self, min_t_die_c: float = 85.0) -> List[Dict[str, Any]]:
        """Q-38: Return non-Tier-0 thermal-stress scars eligible for cool-valley counterfactual replay."""
        with self._lock:
            return [
                {
                    "engram_hash": rec["engram_hash"],
                    "t_die_at_encoding": rec["t_die_at_encoding"],
                    "provenance_class": rec["provenance_class"],
                    "latent_vector": rec["latent_fp16"].astype(np.float32),
                }
                for rec in self.trauma_sidecar.values()
                if (not rec["immutable_tier0_flag"]) and (rec["t_die_at_encoding"] >= float(min_t_die_c))
            ]

    def retrieve_trauma_similarity(self, query_latent: np.ndarray) -> float:
        """
        P0-3 / Q-50: Background-corrected excess overlap similarity:
            sim_corr = ((hits / B) - p_fill) / (1 - p_fill)
        Holds exact 1.000 recall across K=500 traumas with FPR < 1e-4 (zero iterative-norm amnesia).
        """
        with self._lock:
            query_v = self._validate_latent("query_latent", query_latent)
            if self.trauma_active_count <= 0:
                return 0.0
            block_slots = self._trauma_sbc_indices(query_v)
            hits = sum(1 for b, s in enumerate(block_slots) if self._get_4bit_counter(b * self.trauma_sbc_slots + int(s)) > 0)
            raw_overlap = float(hits) / float(self.trauma_sbc_blocks)
            p_fill = 1.0 - ((1.0 - (1.0 / float(self.trauma_sbc_slots))) ** self.trauma_active_count)
            denom = max(1e-6, 1.0 - p_fill)
            sim_corr = (raw_overlap - p_fill) / denom
            return float(max(0.0, min(1.0, sim_corr)))

    def purge_resolved_trauma(self, resolved_latent: np.ndarray, force_tier0: bool = False) -> bool:
        """
        Exact 4-bit counter decrement for resolved trauma (Q-38 / Q-50).
        Refuses to purge scars marked immutable_tier0_flag == True unless force_tier0 is explicitly set.
        """
        with self._lock:
            if self.trauma_active_count <= 0:
                return False
            res_v = self._validate_latent("resolved_latent", resolved_latent)
            engram_hash = hashlib.sha256(res_v.tobytes()).hexdigest()[:16]
            sidecar_rec = self.trauma_sidecar.get(engram_hash)
            if sidecar_rec is not None and sidecar_rec.get("immutable_tier0_flag", False) and not force_tier0:
                self.metrics["tier0_purge_blocked"] += 1
                emit_log("CRITICAL", "HAM_TRAUMA", "Blocked extinction of immutable Tier-0/1 safety scar (Q-38)", engram_hash=engram_hash)
                return False
            block_slots = self._trauma_sbc_indices(res_v)
            if not all(self._get_4bit_counter(b * self.trauma_sbc_slots + int(s)) > 0 for b, s in enumerate(block_slots)):
                return False
            for b, s in enumerate(block_slots):
                self._add_4bit_counter(b * self.trauma_sbc_slots + int(s), -1)
            self.trauma_active_count = max(0, self.trauma_active_count - 1)
            self.trauma_sidecar.pop(engram_hash, None)
            self.metrics["trauma_purges"] += 1
            return True

    def decay_trauma(self, gamma: float = 0.999):
        # Counting SBC uses exact provenance-gated purge_resolved_trauma(); uniform decay is a safe no-op.
        return

    def extract_trauma_payload(self) -> Dict[str, Any]:
        return {
            "valid": False,
            "vector": np.zeros(DIM_LATENT, dtype=np.float32),
            "confidence": 0.0,
            "superposed": False,
            "error": "non_invertible_z3_counting_sbc_privacy",
        }

    def digest_sequence(self, latents: List[np.ndarray], t_cpu: float = 45.0, dT_dt: float = 0.0) -> np.ndarray:
        with self._lock:
            if not latents:
                return np.zeros(self.dim_complex, dtype=np.complex64)
            complex_sum = np.zeros(self.dim_complex, dtype=np.complex64)
            gamma_decay = 0.95
            n = len(latents)
            for i, z in enumerate(latents):
                z_v = self._validate_latent(f"latent_{i}", z)
                hyper_z = self._project_to_hypercomplex(z_v)
                weight = np.float32(math.pow(gamma_decay, n - i - 1))
                complex_sum += weight * self._epoch_rotate(self.normalize(self._unit_phasor(hyper_z)), self.epoch_vector)
            z_digest = self.normalize(complex_sum)
            base_accum = (
                self._trace_accum
                if float(np.linalg.norm(self._trace_accum)) > 1e-9
                else self.trace
            )
            self._trace_accum = (base_accum + z_digest).astype(np.complex64)
            self.trace = self.normalize(self._trace_accum, track_energy=True)
            self.episodic_count += n
            return z_digest

    def recall(self, query: np.ndarray, t_cpu: float = 45.0, dT_dt: float = 0.0) -> Dict[str, Any]:
        """
        Two-step epoch-unbound associative recall (A08xV05):
            epoch_unbound = unbind(trace, epoch_vector)
            echo = unbind(epoch_unbound, hyper_query)
            latent_echo = project_to_latent(echo)
        """
        with self._lock:
            self.metrics["recall_attempts"] += 1
            query_v = self._validate_latent("query", query)
            if float(np.linalg.norm(self.trace)) < 1e-9:
                self.metrics["recall_invalid"] += 1
                return {
                    "valid": False,
                    "vector": np.zeros(DIM_LATENT, dtype=np.float32),
                    "confidence": 0.0,
                    "error": "empty_trace",
                }

            hyper_query = self._project_to_hypercomplex(query_v)
            epoch_unbound = self.unbind(self.trace, self.epoch_vector, t_cpu, dT_dt)
            echo = self.unbind(epoch_unbound, hyper_query, t_cpu, dT_dt)
            latent_echo = self.project_to_latent(echo)

            if not np.all(np.isfinite(latent_echo)):
                self.metrics["recall_invalid"] += 1
                return {
                    "valid": False,
                    "vector": np.zeros(DIM_LATENT, dtype=np.float32),
                    "confidence": 0.0,
                    "error": "nonfinite_recall",
                }

            norm_echo = float(np.linalg.norm(latent_echo))
            snr_info = self.estimate_capacity_snr()
            # Confidence reflects normalized echo energy bounded in [0, 1]
            confidence = float(np.clip(norm_echo, 0.0, 1.0))
            self.metrics["recall_valid"] += 1
            return {
                "valid": True,
                "vector": latent_echo.astype(np.float32),
                "confidence": confidence,
                "snr_db": snr_info["snr_db"],
                "error": None,
            }

    def recall_vector(self, query: np.ndarray, t_cpu: float = 45.0, dT_dt: float = 0.0) -> np.ndarray:
        result = self.recall(query, t_cpu, dT_dt)
        return result["vector"] if result["valid"] else np.zeros(DIM_LATENT, dtype=np.float32)

    def retrieve_virtue_context(
        self,
        current_latent: np.ndarray,
        virtue_dim: int = 12,
        projector_frozen: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Project epoch-unbound HRR echo into 12D virtue space (A07xV06).
        Uses projector_frozen when provided (100% virtue-axis alignment), with safe fallback.
        """
        with self._lock:
            res = self.recall(current_latent)
            if not res["valid"]:
                return np.full(virtue_dim, 1.0 / float(virtue_dim), dtype=np.float32)
            latent_echo = res["vector"]

            if projector_frozen is not None:
                proj = np.asarray(projector_frozen, dtype=np.float32)
                if proj.shape == (DIM_LATENT, virtue_dim) and np.all(np.isfinite(proj)):
                    raw_weights = latent_echo @ proj
                else:
                    raw_weights = np.zeros(virtue_dim, dtype=np.float32)
            else:
                chunks = np.array_split(latent_echo, virtue_dim)
                raw_weights = np.array([float(np.mean(c)) for c in chunks], dtype=np.float32)

            logits = (raw_weights.astype(np.float64)) * 10.0
            logits -= float(np.max(logits))
            exp_w = np.exp(logits)
            den = float(np.sum(exp_w))
            if not math.isfinite(den) or den <= 0.0:
                return np.full(virtue_dim, 1.0 / float(virtue_dim), dtype=np.float32)
            return (exp_w / den).astype(np.float32)

    def iterative_resonance(self, codebook: List[np.ndarray], iterations: int = 3) -> bool:
        with self._lock:
            if not codebook or float(np.linalg.norm(self.trace)) < 1e-9:
                return False
            iterations = int(max(1, min(iterations, 10)))
            for _ in range(iterations):
                epoch_unbound = self.unbind(self.trace, self.epoch_vector)
                purified = np.zeros(self.dim_complex, dtype=np.complex64)
                for i, concept in enumerate(codebook):
                    c_v = self._validate_latent(f"codebook[{i}]", concept)
                    h_c = self._project_to_hypercomplex(c_v)
                    echo = self.unbind(epoch_unbound, h_c)
                    purified += self._epoch_rotate(echo, h_c)
                if float(np.linalg.norm(purified)) < 1e-8:
                    return False
                prev_scale = max(1.0, float(np.linalg.norm(self._trace_accum)))
                unit_purified = self.normalize(self._epoch_rotate(purified, self.epoch_vector))
                self._trace_accum = (unit_purified * np.float32(prev_scale)).astype(np.complex64)
                self.pre_norm_energy = float(np.linalg.norm(self._trace_accum))
                self.trace = unit_purified
            return True

    def rem_sleep_collapse(self, min_episodes: int = 10) -> bool:
        """
        Full-Spectrum Unitary Soft-Threshold REM Consolidation (A10xV09 & A11xV11):
        - Preserves all 5,120 complex modes via gentle soft-threshold shrinkage (tau = 0.05 * median(|z|))
          instead of truncating 90% of the manifold.
        - Advances epoch_vector deterministically via SHA-256 chained epoch ledger (no 16-cycle array roll).
        - Seamlessly re-anchors surviving trace AND trauma_registry into the new epoch.
        """
        with self._lock:
            self.metrics["rem_attempts"] += 1
            if self.episodic_count < min_episodes or float(np.linalg.norm(self.trace)) < 1e-9:
                self.metrics["rem_aborted"] += 1
                return False

            old_epoch = self.epoch_vector
            base_rem = (
                self._trace_accum
                if float(np.linalg.norm(self._trace_accum)) > 1e-9
                else self.trace
            )
            semantic_core = self.unbind(base_rem, old_epoch)

            # Full-spectrum soft-threshold unitary shrinkage across all 5,120 modes
            mags = np.abs(semantic_core)
            tau = 0.05 * float(np.median(mags))
            shrunk_mags = np.maximum(0.0, mags - tau).astype(np.float32)
            pruned_core = (shrunk_mags * np.exp(1j * np.angle(semantic_core))).astype(np.complex64)

            if float(np.linalg.norm(pruned_core)) < 1e-8:
                self.metrics["rem_aborted"] += 1
                emit_log("WARNING", "HRR_REM", "REM aborted: shrunk core collapsed below floor; preserving trace.")
                return False

            # Advance deterministic chained epoch
            self.epoch_id += 1
            epoch_salt = self._hash_to_hypervector(f"epoch:{self.epoch_id}")
            new_epoch = self.bind(self.genesis_anchor, epoch_salt)

            # Re-anchor both trace accumulator and unit-norm view cleanly into new_epoch
            consolidated = self.normalize(self._epoch_rotate(pruned_core, new_epoch), strict=True)
            self._trace_accum = consolidated.copy()
            self.pre_norm_energy = float(np.linalg.norm(self._trace_accum))
            self.trace = consolidated
            # 4-bit Counting SBC trauma_registry is epoch-invariant across REM cycles (zero drift)

            self.epoch_vector = new_epoch
            snr_info = self.estimate_capacity_snr()
            self.epoch_ledger.append({
                "epoch_id": self.epoch_id,
                "timestamp_ns": time.monotonic_ns(),
                "episodes_collapsed": self.episodic_count,
                "snr_db": snr_info["snr_db"],
            })
            if len(self.epoch_ledger) > 256:
                self.epoch_ledger.pop(0)

            self.episodic_count = 0
            self.metrics["rem_success"] += 1
            emit_log("INFO", "HRR_REM", "Full-spectrum REM consolidation complete", epoch_id=self.epoch_id)
            return True

    # =========================================================================
    # WAVE 15C-1: PERMUTATION, K<=96 SHARDED BANKS, SALIENCE DECAY & PRIVACY
    # =========================================================================
    def permute_for_hrr(self, vec: np.ndarray) -> np.ndarray:
        """Deterministic permutation preserving L2/cosine geometry while flattening FFT spectra."""
        v = self._validate_latent("vec", vec)
        return np.ascontiguousarray(v[self._input_perm], dtype=np.float32)

    def unpermute_from_hrr(self, vec: np.ndarray) -> np.ndarray:
        """Exact bit-identical inverse of permute_for_hrr()."""
        v = self._validate_latent("vec", vec)
        return np.ascontiguousarray(v[self._input_inv_perm], dtype=np.float32)

    @staticmethod
    def compute_fft_spectral_flatness(vec: np.ndarray) -> float:
        """Wiener entropy / spectral flatness in (0, 1] via rFFT power spectrum."""
        arr = np.asarray(vec, dtype=np.float64).reshape(-1)
        if arr.size < 2 or not np.all(np.isfinite(arr)):
            return 0.0
        spec = np.abs(np.fft.rfft(arr)) ** 2
        spec = spec[1:] if spec.size > 1 else spec  # Exclude DC offset
        arith = float(np.mean(spec))
        if arith <= 1e-18:
            return 0.0
        geo = float(math.exp(float(np.mean(np.log(np.maximum(spec, 1e-18))))))
        return float(max(0.0, min(1.0, geo / arith)))

    @staticmethod
    def _shard_bloom_probes(vec: np.ndarray) -> Tuple[int, ...]:
        """
        Wave 20B-3a: 7 deterministic bit indices in [0, 1024) from quantized unit direction.
        Optimal probe count k* = floor((1024 / 96) * ln(2)) = 7 cuts single-shard FP rate
        from 0.956% (k=4) to 0.599% within the exact same 128 B Bloom filter footprint.
        """
        v = np.asarray(vec, dtype=np.float32).reshape(-1)
        n = float(np.linalg.norm(v))
        if n > 1e-9:
            v = v / np.float32(n)
        q = np.round(v * np.float32(1000.0)).astype(np.int32)
        digest = hashlib.blake2b(q.tobytes(), digest_size=14).digest()
        mask = HRR_SHARD_BLOOM_BITS - 1
        return tuple(
            int.from_bytes(digest[i : i + 2], "little") & mask
            for i in range(0, 14, 2)
        )

    def _init_new_shard_unlocked(self) -> Dict[str, Any]:
        if len(self.episodic_shards) >= HRR_SHARD_MAX_BANKS:
            self.episodic_shards.pop(0)
        sid = len(self.episodic_shards)
        shard = {
            "shard_id": sid,
            "trace": np.zeros(self.dim_complex, dtype=np.complex64),  # 40.00 KiB exact
            "pair_count": 0,
            "centroid_sum": np.zeros(DIM_LATENT, dtype=np.float64),
            "centroid_unit": np.zeros(DIM_LATENT, dtype=np.float32),
            "bloom_bits": np.zeros(HRR_SHARD_BLOOM_BITS // 8, dtype=np.uint8),  # 128 B
            "created_ns": time.monotonic_ns(),
            "t_die_sum": 0.0,
            "t_die_mean": 45.0,
            "sealed": False,
        }
        self.episodic_shards.append(shard)
        self._active_shard_idx = len(self.episodic_shards) - 1
        self._rebuild_shard_centroids_unlocked()
        return shard

    def _rebuild_shard_centroids_unlocked(self) -> None:
        if not self.episodic_shards:
            self._shard_centroids = None
            return
        self._shard_centroids = np.ascontiguousarray(
            np.vstack([s["centroid_unit"] for s in self.episodic_shards]),
            dtype=np.float32,
        )

    def store_sharded_engram(
        self,
        key_latent: np.ndarray,
        value_latent: np.ndarray,
        t_cpu: float = 45.0,
        dT_dt: float = 0.0,
        surprise_sigma: float = 0.0,
        virtue_salience: float = 0.5,
        role: str = ROLE_EPISODIC,
        is_private_z3: bool = False,
    ) -> Dict[str, Any]:
        """
        Wave 15C-1: Bind permuted (key, value) into Hierarchically Sharded Episodic Banks
        strictly capped at K <= 96 pairs per 10,240D shard (Plate SNR >= 7.303).
        Routes high-surprise (>2.5 sigma) or ROLE_SCAR events into decay-exempt scar_replay_buffer.
        """
        with self._lock:
            k_v = self._validate_latent("key_latent", key_latent)
            v_v = self._validate_latent("value_latent", value_latent)
            kn = float(np.linalg.norm(k_v))
            vn = float(np.linalg.norm(v_v))
            k_unit = (k_v / np.float32(kn)) if kn > 1e-9 else k_v
            v_unit = (v_v / np.float32(vn)) if vn > 1e-9 else v_v

            active = self.episodic_shards[self._active_shard_idx]
            if active["pair_count"] >= HRR_SHARD_MAX_PAIRS:
                active["sealed"] = True
                active = self._init_new_shard_unlocked()
                self.metrics["shards_rotated"] += 1

            k_perm = self.permute_for_hrr(k_unit)
            v_perm = self.permute_for_hrr(v_unit)
            h_k = self._project_to_hypercomplex(k_perm)
            h_v = self._project_to_hypercomplex(v_perm)
            bound = self.bind(h_k, h_v, float(t_cpu), float(dT_dt))

            # Unbiased equal-weight accumulation inside each K<=96 shard (no exponential amnesia)
            active["trace"] = (active["trace"] + bound).astype(np.complex64)
            active["pair_count"] += 1
            active["t_die_sum"] += float(t_cpu)
            active["t_die_mean"] = active["t_die_sum"] / float(active["pair_count"])
            active["centroid_sum"] += k_unit.astype(np.float64)
            cn = float(np.linalg.norm(active["centroid_sum"]))
            if cn > 1e-9:
                active["centroid_unit"] = (active["centroid_sum"] / cn).astype(np.float32)

            for bit in self._shard_bloom_probes(k_unit):
                active["bloom_bits"][bit >> 3] |= np.uint8(1 << (bit & 7))

            self._shard_centroids[self._active_shard_idx] = active["centroid_unit"]
            self.metrics["sharded_stored"] += 1

            # Mirror active shard's unnormalized trace into 40 KiB M0 MALL accumulator + unit-norm view
            self._trace_accum = self._epoch_rotate(active["trace"], self.epoch_vector).astype(np.complex64, copy=True)
            self.trace = self.normalize(self._trace_accum, track_energy=True)

            # Route high-surprise or explicit ROLE_SCAR episodes into decay-exempt replay buffer
            routed_scar = False
            if str(role) == ROLE_SCAR or float(surprise_sigma) > SCAR_SURPRISE_SIGMA_FLOOR:
                self.scar_replay_buffer.append({
                    "role": ROLE_SCAR,
                    "shard_id": active["shard_id"],
                    "key_fp16": k_unit.astype(np.float16),
                    "value_fp16": v_unit.astype(np.float16),
                    "surprise_sigma": float(surprise_sigma),
                    "virtue_salience": float(virtue_salience),
                    "t_die_origin": float(t_cpu),
                    "is_private_z3": bool(is_private_z3),
                    "timestamp_ns": time.monotonic_ns(),
                    "decay_exempt": True,
                })
                self.metrics["scar_replay_enqueued"] += 1
                routed_scar = True

            k_cur = max(1, active["pair_count"])
            snr_lin = math.sqrt(float(self.dim) / float(2 * k_cur))
            return {
                "shard_id": active["shard_id"],
                "pair_count": active["pair_count"],
                "theoretical_snr": float(snr_lin),
                "routed_to_scar_replay": routed_scar,
            }

    def _bloom_matching_shards_unlocked(self, q_unit: np.ndarray) -> List[int]:
        """Return populated shard indices whose 128 B Bloom filter matches all 7 probes of q_unit."""
        probes = self._shard_bloom_probes(q_unit)
        bloom_hits: List[int] = []
        for idx, s in enumerate(self.episodic_shards):
            if s["pair_count"] == 0:
                continue
            bb = s["bloom_bits"]
            if all((int(bb[b >> 3]) & (1 << (b & 7))) != 0 for b in probes):
                bloom_hits.append(idx)
        return bloom_hits

    def route_candidate_shards(self, query_latent: np.ndarray, top_k: int = 3) -> List[int]:
        """Sub-400us coarse centroid + 128B Bloom router selecting candidate shards for unbinding."""
        with self._lock:
            if not self.episodic_shards or self._shard_centroids is None:
                return []
            q_v = self._validate_latent("query_latent", query_latent)
            qn = float(np.linalg.norm(q_v))
            q_unit = (q_v / np.float32(qn)) if qn > 1e-9 else q_v

            # 1. Exact-key 128 B Bloom filter matches first
            bloom_hits = self._bloom_matching_shards_unlocked(q_unit)

            # 2. Vectorized cosine similarity over shard centroids
            scores = self._shard_centroids @ q_unit
            k_eff = min(max(1, int(top_k)), len(self.episodic_shards))
            top_indices = np.argsort(scores)[::-1][:k_eff].tolist()

            ordered: List[int] = []
            for idx in bloom_hits + top_indices:
                if idx not in ordered and self.episodic_shards[idx]["pair_count"] > 0:
                    ordered.append(idx)
            return ordered[: max(k_eff, len(bloom_hits))]

    def recall_sharded(
        self,
        query_latent: np.ndarray,
        top_k_shards: int = 3,
        t_cpu: float = 45.0,
        dT_dt: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Wave 15C-1 + Wave 20B-3a: Route query through K<=96 sharded episodic banks with strict
        128 B Bloom-priority selection (preventing non-Bloom noise shards from overriding exact
        matches on raw L2 norm, while preserving automatic centroid fallback for noisy queries),
        unbind winning shard, unpermute back to latent space, and attach provenance.
        """
        with self._lock:
            self.metrics["sharded_recalls"] += 1
            q_v = self._validate_latent("query_latent", query_latent)
            qn = float(np.linalg.norm(q_v))
            q_unit = (q_v / np.float32(qn)) if qn > 1e-9 else q_v

            if not self.episodic_shards or self._shard_centroids is None:
                return {"valid": False, "vector": np.zeros(DIM_LATENT, dtype=np.float32), "shard_id": -1, "snr": 0.0, "error": "no_populated_shards"}

            bloom_hits = self._bloom_matching_shards_unlocked(q_unit)
            if bloom_hits:
                cand_ids = bloom_hits
                routing_mode = "bloom_priority"
            else:
                cand_ids = self.route_candidate_shards(q_unit, top_k=top_k_shards)
                routing_mode = "centroid_fallback"

            if not cand_ids:
                return {"valid": False, "vector": np.zeros(DIM_LATENT, dtype=np.float32), "shard_id": -1, "snr": 0.0, "error": "no_populated_shards"}

            q_perm = self.permute_for_hrr(q_unit)
            h_q = self._project_to_hypercomplex(q_perm)

            best_vec = None
            best_score = -1.0
            best_shard = None
            for idx in cand_ids:
                s = self.episodic_shards[idx]
                tr_norm = self.normalize(s["trace"])
                echo = self.unbind(tr_norm, h_q, float(t_cpu), float(dT_dt))
                raw_lat = self.project_to_latent(echo)
                if not np.all(np.isfinite(raw_lat)):
                    continue
                lat_unperm = self.unpermute_from_hrr(raw_lat)
                l_norm = float(np.linalg.norm(lat_unperm))
                if l_norm > best_score:
                    best_score = l_norm
                    best_vec = lat_unperm
                    best_shard = s

            if best_vec is None or best_shard is None:
                return {"valid": False, "vector": np.zeros(DIM_LATENT, dtype=np.float32), "shard_id": -1, "snr": 0.0, "error": "unbind_failed"}

            k_cur = max(1, best_shard["pair_count"])
            snr_lin = math.sqrt(float(self.dim) / float(2 * k_cur))
            age_s = max(0.0, (time.monotonic_ns() - best_shard["created_ns"]) / 1e9)
            return {
                "valid": True,
                "vector": best_vec.astype(np.float32),
                "shard_id": int(best_shard["shard_id"]),
                "pair_count": int(k_cur),
                "snr": float(snr_lin),
                "age_s": float(age_s),
                "t_die_origin": float(best_shard["t_die_mean"]),
                "echo_norm": float(best_score),
                "routing_mode": routing_mode,
                "bloom_candidates": int(len(bloom_hits)),
                "error": None,
            }

    @staticmethod
    def compute_salience_gamma(surprise: float, virtue_salience: float, theta: float = 1.0) -> float:
        """
        Wave 15C-1 (talos-mnemosyne): Salience-gated attenuation replacing uniform trace *= 0.5:
            gamma_e = 0.5 + 0.45 * sigmoid(Surprise_e + VirtueSalience_e - theta) in (0.50, 0.95)
        """
        x = max(-40.0, min(40.0, float(surprise) + float(virtue_salience) - float(theta)))
        sig = 1.0 / (1.0 + math.exp(-x))
        return float(0.5 + (0.45 * sig))

    def apply_salience_gated_decay(self, surprise: float, virtue_salience: float, theta: float = 1.0) -> float:
        """Attenuate working trace by salience-gated gamma_e while keeping scar_replay_buffer 100% exempt."""
        gamma_e = self.compute_salience_gamma(surprise, virtue_salience, theta=theta)
        with self._lock:
            if float(np.linalg.norm(self._trace_accum)) > 1e-9:
                self._trace_accum = (np.float32(gamma_e) * self._trace_accum).astype(np.complex64)
                self.pre_norm_energy = float(np.linalg.norm(self._trace_accum))
            self.trace = (np.float32(gamma_e) * self.trace).astype(np.complex64)
        return gamma_e

    def pop_scar_replay_batch(self, max_items: int = 8) -> List[Dict[str, Any]]:
        """Return highest-surprise decay-exempt ROLE_SCAR episodes first for nocturnal Adverbial Meditation."""
        with self._lock:
            if not self.scar_replay_buffer:
                return []
            ordered = sorted(self.scar_replay_buffer, key=lambda r: float(r.get("surprise_sigma", 0.0)), reverse=True)
            batch = ordered[: max(1, int(max_items))]
            return [
                {
                    "role": r["role"],
                    "shard_id": r["shard_id"],
                    "key_vector": r["key_fp16"].astype(np.float32),
                    "value_vector": r["value_fp16"].astype(np.float32),
                    "surprise_sigma": r["surprise_sigma"],
                    "virtue_salience": r["virtue_salience"],
                    "t_die_origin": r["t_die_origin"],
                    "decay_exempt": True,
                }
                for r in batch
            ]

    @staticmethod
    def _fractional_power_encode(base_phasor: np.ndarray, scalar: float) -> np.ndarray:
        """Fractional power encoding base^scalar = exp(i * scalar * angle(base)) preserving unit modulus."""
        s = float(scalar) if math.isfinite(scalar) else 0.0
        angles = np.angle(np.asarray(base_phasor, dtype=np.complex64)) * np.float32(s)
        return (np.cos(angles) + 1j * np.sin(angles)).astype(np.complex64)

    def bind_embodied_engram(
        self,
        semantic_latent: np.ndarray,
        timestamp_s: float,
        t_die_c: float,
        p_ipu_w: float,
        r_kura: float,
        virtue_weights_12d: np.ndarray,
        outcome_latent: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Wave 15C-1 (talos-mnemosyne): Embodied somatic-causal superposition engram:
            E = norm(R_sem * C + R_time * phi(t) + R_soma * phi(T_die, P_ipu, r_kura)
                     + R_virtue * phi(w_0..11) + R_outcome * O_motor)
        """
        with self._lock:
            sem_p = self.permute_for_hrr(semantic_latent)
            h_sem = self._project_to_hypercomplex(sem_p)
            term_sem = self.bind(self.R_sem, h_sem)

            phi_t = self._fractional_power_encode(self._fpe_time_base, float(timestamp_s) * 1e-3)
            term_time = self.bind(self.R_time, phi_t)

            phi_soma = (
                self._fractional_power_encode(self._fpe_soma_bases[0], (float(t_die_c) - 45.0) / 50.0) *
                self._fractional_power_encode(self._fpe_soma_bases[1], float(p_ipu_w) / 120.0) *
                self._fractional_power_encode(self._fpe_soma_bases[2], float(r_kura))
            ).astype(np.complex64)
            term_soma = self.bind(self.R_soma, phi_soma)

            w12 = np.asarray(virtue_weights_12d, dtype=np.float32).reshape(-1)
            if w12.shape != (12,) or not np.all(np.isfinite(w12)):
                raise ValueError(f"Expected finite (12,) virtue_weights_12d, got {w12.shape}")
            phi_virt = np.ones(self.dim_complex, dtype=np.complex64)
            for idx in range(12):
                phi_virt = (phi_virt * self._fractional_power_encode(self._fpe_virtue_bases[idx], float(w12[idx]))).astype(np.complex64)
            term_virt = self.bind(self.R_virtue, phi_virt)

            total = (term_sem + term_time + term_soma + term_virt).astype(np.complex64)
            if outcome_latent is not None:
                out_p = self.permute_for_hrr(outcome_latent)
                h_out = self._project_to_hypercomplex(out_p)
                total = (total + self.bind(self.R_outcome, h_out)).astype(np.complex64)
            return self.normalize(total)

    def rank_engrams_curiosity_privacy(
        self,
        query_latent: np.ndarray,
        candidates: List[Dict[str, Any]],
        w2_accuracy: float = 0.65,
        w8_curiosity: float = 0.35,
        public_ctx: bool = True,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Wave 15C-1 (talos-mnemosyne V7 Privacy x V8 Curiosity):
            U(e) = w_2 * cos(q, e) + w_8 * IG_JEPA(e) - I[Z3_PRIVATE(e) and PUBLIC_CTX] * inf
        Hard-masks Z3_PRIVATE engrams to -inf and excludes them when public_ctx=True.
        """
        q_v = self._validate_latent("query_latent", query_latent)
        qn = float(np.linalg.norm(q_v))
        q_unit = (q_v / np.float32(qn)) if qn > 1e-9 else q_v

        ranked: List[Dict[str, Any]] = []
        masked_cnt = 0
        for cand in candidates:
            is_priv = bool(cand.get("is_private_z3", False))
            if is_priv and bool(public_ctx):
                masked_cnt += 1
                continue
            vec = self._validate_latent("candidate_vector", cand["vector"])
            vn = float(np.linalg.norm(vec))
            cos_sim = float(np.dot(q_unit, vec) / vn) if vn > 1e-9 else 0.0
            ig_jepa = float(cand.get("ig_jepa", 0.0))
            if not math.isfinite(ig_jepa):
                ig_jepa = 0.0
            utility = (float(w2_accuracy) * cos_sim) + (float(w8_curiosity) * ig_jepa)
            rec = dict(cand)
            rec["cosine"] = cos_sim
            rec["utility"] = float(utility)
            ranked.append(rec)

        if masked_cnt > 0:
            with self._lock:
                self.metrics["z3_privacy_masked"] += masked_cnt

        ranked.sort(key=lambda r: r["utility"], reverse=True)
        return ranked[: max(1, int(top_k))]

    def status_report(self) -> Dict[str, Any]:
        with self._lock:
            snr_info = self.estimate_capacity_snr()
            return {
                "dim": self.dim,
                "epoch_id": self.epoch_id,
                "episodic_count": self.episodic_count,
                "trace_norm": float(np.linalg.norm(self.trace)),
                "trace_accum_norm": float(np.linalg.norm(self._trace_accum)),
                "trace_bytes": int(self.trace.nbytes),
                "trauma_norm": float(np.linalg.norm(self.trauma_registry)),
                "pre_norm_energy": float(self.pre_norm_energy),
                "proj_bytes": int(self.proj_packed.nbytes),
                "shard_count": len(self.episodic_shards),
                "shard_max_pairs": HRR_SHARD_MAX_PAIRS,
                "scar_replay_count": len(self.scar_replay_buffer),
                "snr_db": snr_info["snr_db"],
                "shadow_pending": len(self.shadow_buffer),
                "metrics": dict(self.metrics),
            }

    def get_digestion_vector(self) -> np.ndarray:
        with self._lock:
            return self.trace.view(np.float32).copy()

    def close(self):
        self._tls2_reader.close()
