import ctypes
import glob
import hashlib
import hmac
import json
import math
import mmap
import os
import secrets
import stat
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# --- PORTABLE HOST PATHS (Wave 17B-CS6) ---
TALOS_ROOT = Path(os.environ.get("TALOS_ROOT", str(Path.home() / "talos-o")))
LOG_DIR = Path(os.environ.get("TALOS_LOG_DIR", str(TALOS_ROOT / "logs")))
HMAC_KEY_PATH = os.environ.get("TALOS_DECODER_HMAC_KEY", str(LOG_DIR / ".audit_key"))
TELEMETRY_SHM_PATH = Path(os.environ.get("TALOS_TELEMETRY_SHM_PATH", "/dev/shm/talos_telemetry"))
ABI_MAGIC_TLS2 = 0x544C5332
MAX_SIDECAR_BYTES = 1024 * 1024
_PRIVATE_LABELS = frozenset({"Z3_PRIVATE", "PRIVATE", "SECRET", "Z3"})
_SENSITIVE_ID_TOKENS = ("projector_frozen", "talos_genesis", ".env", ".key", "audit_key")


# --- CANONICAL 256-BYTE TLS2 BIOPHYSICAL TELEMETRY STRUCTURE ---
class NpuBrainstemOverlay(ctypes.Structure):
    _fields_ = [
        ("npu_cycle_count", ctypes.c_uint64),
        ("npu_last_disp_us", ctypes.c_uint32),
        ("npu_p99_disp_us", ctypes.c_uint32),
        ("npu_free_energy", ctypes.c_float),
        ("npu_binary_crc32", ctypes.c_uint32),
        ("npu_power_mode", ctypes.c_uint8),
        ("npu_brake_vote", ctypes.c_uint8),
        ("npu_thermal_token", ctypes.c_uint8),
        ("npu_health_flags", ctypes.c_uint8),
        ("abi_magic", ctypes.c_uint32),
    ]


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
        ("certx_drift_d", ctypes.c_double),
        ("certx_tau_decay", ctypes.c_double),
        ("certx_zeta_stability", ctypes.c_double),
        ("certx_rigidity_tau_r", ctypes.c_double),
        ("certx_coord_ratio", ctypes.c_double),
        ("t_cpu", ctypes.c_double),
        ("dT_dt", ctypes.c_double),
        ("projected_constraint_deviation", ctypes.c_float * 5),
        ("tau_manifold_hmac", ctypes.c_uint8 * 32),
        ("implicit_padding", ctypes.c_uint8 * 4),
        ("gbnf_friction_index", ctypes.c_double),
        ("ebpf_psi_mem_some_us", ctypes.c_uint64),
        ("ebpf_psi_cpu_some_us", ctypes.c_uint64),
        ("ebpf_sched_max_lat_ns", ctypes.c_uint64),
        ("ebpf_kfd_evictions", ctypes.c_uint64),
        ("ebpf_gtt_used_mb", ctypes.c_uint32),
        ("ebpf_cma_free_mb", ctypes.c_uint32),
        ("ebpf_pkg_power_mw", ctypes.c_uint32),
        ("ebpf_npu_active_cols", ctypes.c_uint16),
        ("ebpf_taint_mask", ctypes.c_uint16),
        ("npu_ext", NpuBrainstemOverlay),
    ]


if ctypes.sizeof(NpuBrainstemOverlay) != 32:
    raise RuntimeError(f"ABI Layout Fracture: NpuBrainstemOverlay is {ctypes.sizeof(NpuBrainstemOverlay)}B, expected 32B.")
if ctypes.sizeof(BiophysicalState) != 256:
    raise RuntimeError(f"ABI Layout Fracture: BiophysicalState is {ctypes.sizeof(BiophysicalState)}B, expected 256B.")
if BiophysicalState.t_cpu.offset != 96 or BiophysicalState.npu_ext.offset != 224:
    raise RuntimeError("ABI Layout Fracture: TLS2 field offset drift detected.")

THERMAL_STATE_MAP = {
    0: "UNKNOWN",
    1: "NOMINAL",
    2: "ELEVATED",
    3: "CRITICAL",
}


def get_max_engram_bytes(dim):
    return dim * 8 + 4096  # Strict upper bound based on dimension


def get_hmac_key(key_path: Path | str | None = None) -> bytes:
    target = Path(key_path) if key_path is not None else Path(HMAC_KEY_PATH)
    if not target.exists() and not target.is_symlink():
        target.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(str(target.parent), 0o700)
        fd = os.open(str(target), os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(os.urandom(32))
            f.flush()
            os.fsync(f.fileno())
    fd = os.open(str(target), os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"HMAC key target is not a regular file: {target}")
        if st.st_uid != os.getuid():
            raise ValueError(f"HMAC key ownership violation: uid={st.st_uid}")
        if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH | stat.S_IRGRP | stat.S_IROTH):
            raise ValueError(f"HMAC key permissions too permissive: {oct(stat.S_IMODE(st.st_mode))}")
        with os.fdopen(fd, "rb") as f:
            fd = -1
            data = f.read()
        if len(data) < 16:
            raise ValueError("HMAC key too short.")
        return data
    finally:
        if fd >= 0:
            os.close(fd)


def _read_json_sidecar_secure(sidecar_path: Path | str, allowed_uids: set[int] | None = None) -> dict:
    uids = allowed_uids if allowed_uids is not None else {os.getuid()}
    fd = os.open(str(sidecar_path), os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Sidecar is not a regular file: {sidecar_path}")
        if st.st_nlink != 1:
            raise ValueError(f"Sidecar unexpected hardlink count ({st.st_nlink}): {sidecar_path}")
        if st.st_uid not in uids:
            raise ValueError(f"Sidecar ownership violation (uid={st.st_uid}): {sidecar_path}")
        if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            raise ValueError(f"Sidecar is group/world writable: {sidecar_path}")
        if st.st_size <= 0 or st.st_size > MAX_SIDECAR_BYTES:
            raise ValueError(f"Sidecar size out of bounds ({st.st_size}B): {sidecar_path}")
        with os.fdopen(fd, "r", encoding="utf-8") as sf:
            fd = -1
            obj = json.load(sf)
        if not isinstance(obj, dict):
            raise ValueError(f"Sidecar JSON root must be an object: {sidecar_path}")
        return obj
    finally:
        if fd >= 0:
            os.close(fd)


def _is_private_z3_record(rec: dict) -> bool:
    if bool(rec.get("is_private_z3", False)):
        return True
    for k in ("provenance_class", "privacy_tier", "zone"):
        if str(rec.get(k, "")).strip().upper() in _PRIVATE_LABELS:
            return True
    rec_id = str(rec.get("id", "")).lower()
    return any(tok in rec_id for tok in _SENSITIVE_ID_TOKENS)


def _sanitize_engram_metadata_for_log(metadata: dict) -> dict:
    """Strip sensitive payload keys and redact summaries on Z3_PRIVATE engrams prior to audit logging."""
    if not isinstance(metadata, dict):
        return {"redacted": True, "reason": "non_dict_metadata"}
    is_priv = _is_private_z3_record(metadata)
    allowed_keys = (
        "id", "snr", "age_s", "t_die_origin", "provenance_class", "privacy_tier",
        "zone", "telemetry_sequence", "dtype", "vector_sha256",
    )
    if is_priv:
        clean = {k: metadata[k] for k in allowed_keys if k in metadata}
        clean["is_private_z3"] = True
        clean["summary"] = "[REDACTED_Z3_PRIVATE]"
        clean["metadata_policy"] = "Z3_PRIVATE_REDACTED"
        return clean
    clean = {k: v for k, v in metadata.items() if k not in ("raw_text", "content", "payload", "vector")}
    if "summary" in clean:
        clean["summary"] = str(clean["summary"])[:160]
    clean["is_private_z3"] = False
    return clean

def hash_record(record, key):
    """Generates a deterministic HMAC-SHA256 hash of a JSON-serializable dict."""
    canonical = json.dumps(record, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hmac.new(key, canonical.encode('utf-8'), hashlib.sha256).hexdigest()

# --- MODULE LEVEL HELPERS ---
def secure_load_engram(directory="/dev/shm", expected_dim=1024):
    dir_st = os.stat(directory)
    if not stat.S_ISDIR(dir_st.st_mode):
        raise ValueError(f"Target {directory} is not a valid directory.")

    valid_candidates = []
    # [FIX: DISCOVER JSON SIDECAR, NOT RAW NPY]
    for path in glob.glob(os.path.join(directory, 'talos_engram_*.json')):
        try:
            st = os.lstat(path)
            if not stat.S_ISREG(st.st_mode): continue
            valid_candidates.append((st.st_mtime_ns, path))
        except FileNotFoundError:
            continue
            
    if not valid_candidates:
        raise FileNotFoundError(f"No engram sidecar candidates found in {directory}.")
        
    valid_candidates.sort(reverse=True, key=lambda x: x[0])
    sidecar_path = valid_candidates[0][1]
    engram_path = str(Path(sidecar_path).with_suffix(".npy"))
    expected_uid = os.getuid()
    allowed_uids = {expected_uid}

    # Verify Sidecar Metadata via strict O_RDONLY | O_NOFOLLOW | O_CLOEXEC
    metadata = _read_json_sidecar_secure(sidecar_path, allowed_uids=allowed_uids)
        
    try:
        # [FIX: ENFORCED O_CLOEXEC & NOFOLLOW]
        fd = os.open(engram_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError as e:
        raise OSError(f"Secure file descriptor allocation failed for {engram_path}: {e}")
        
    fd_open = True
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError("Target is not a regular file.")
        if st.st_nlink != 1:
            raise ValueError(f"Unexpected hardlink count: {st.st_nlink}. Potential mutation mask.")
        if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            raise ValueError("Engram file is group/world writable.")
        if st.st_size <= 0 or st.st_size > get_max_engram_bytes(expected_dim):
            raise ValueError(f"Invalid file size: {st.st_size} bytes.")
        if st.st_uid not in allowed_uids:
            raise ValueError(f"Ownership violation. Expected UID in {allowed_uids}, got {st.st_uid}.")
            
        with os.fdopen(fd, 'rb') as f:
            fd_open = False
            raw_bytes = f.read()
            
        # [FIX: CROSS-LAYER VALIDATION]
        vector_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        if vector_sha256 != metadata.get("vector_sha256"):
            raise ValueError("Integrity Clash: .npy payload hash does not match .json sidecar metadata.")
            
        dtype_name = str(metadata.get("dtype", "float32"))
        if dtype_name not in ("float32", "float64"):
            raise ValueError(f"Disallowed sidecar dtype: {dtype_name!r}. Expected 'float32' or 'float64'.")
        item_sz = np.dtype(dtype_name).itemsize
        if len(raw_bytes) % item_sz != 0:
            raise ValueError(f"Engram payload size ({len(raw_bytes)}B) misaligned for {dtype_name}.")
        vector = np.frombuffer(raw_bytes, dtype=np.dtype(dtype_name))
        
        vector = np.asarray(vector)
        if vector.dtype not in (np.float32, np.float64):
            raise ValueError(f"Invalid dtype: {vector.dtype}. Expected float32 or float64.")
        if vector.ndim != 1:
            raise ValueError(f"Invalid geometry: ndim={vector.ndim}. Expected a 1D vector.")
        if vector.shape[0] != expected_dim:
            raise ValueError(f"Dimensionality fracture: shape={vector.shape[0]}. Expected {expected_dim}.")
        if not np.all(np.isfinite(vector)):
            raise ValueError("Degenerate vector: Contains NaN or Inf values.")
            
        vector_norm = np.linalg.norm(vector)
        if vector_norm < 1e-8 or vector_norm > 1e6:
            raise ValueError(f"Degenerate vector: Norm ({vector_norm}) is outside valid bounds.")
            
        print(f"\033[92m[DECODER] Engram acquired securely. Norm: {vector_norm:.4f}, Dim: {vector.shape[0]}\033[0m")
        return vector, engram_path, metadata
    except Exception as e:
        if fd_open:
            os.close(fd)
        raise Exception(f"Schema Validation Failed: {e}")

def capture_telemetry(shm_path: Path | str | None = None):
    """Reads synchronized 256B TLS2 biophysical state via O_RDONLY|O_NOFOLLOW mmap seqlock."""
    target = Path(shm_path) if shm_path is not None else TELEMETRY_SHM_PATH
    expected_size = ctypes.sizeof(BiophysicalState)
    try:
        fd = os.open(str(target), os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except FileNotFoundError:
        return {"status": "DEGRADED", "error": "talos_telemetry SHM missing"}
    except OSError as e:
        return {"status": "DEGRADED", "error": f"talos_telemetry SHM open rejected: {e}"}

    try:
        st_f = os.fstat(fd)
        if not stat.S_ISREG(st_f.st_mode) or st_f.st_size < expected_size:
            return {"status": "DEGRADED", "error": f"talos_telemetry SHM size/type mismatch ({st_f.st_size}B < {expected_size}B)"}
        mm = mmap.mmap(fd, expected_size, mmap.MAP_SHARED, mmap.PROT_READ)
        try:
            max_retries = 100
            for _ in range(max_retries):
                seq1 = int.from_bytes(mm[:8], sys.byteorder)
                if seq1 & 1:
                    continue
                raw_data = bytes(mm[:expected_size])
                seq2 = int.from_bytes(mm[:8], sys.byteorder)
                if seq1 == seq2 and (seq1 & 1) == 0:
                    state = BiophysicalState.from_buffer_copy(raw_data)
                    if int(state.npu_ext.abi_magic) != ABI_MAGIC_TLS2:
                        return {
                            "status": "DEGRADED",
                            "error": f"TLS2 ABI magic mismatch: 0x{int(state.npu_ext.abi_magic):08x}",
                        }
                    if not (
                        math.isfinite(state.gradient_dvdt)
                        and math.isfinite(state.kuramoto_r)
                        and math.isfinite(state.certx_drift_d)
                        and math.isfinite(state.t_cpu)
                    ):
                        return {"status": "DEGRADED", "error": "Non-finite values in telemetry payload"}
                    therm_state_int = int(state.thermal_state)
                    if therm_state_int not in THERMAL_STATE_MAP:
                        return {"status": "DEGRADED", "error": f"Unknown thermal_state enum: {therm_state_int}"}
                    return {
                        "status": "VALID",
                        "sequence": int(state.sequence),
                        "step_count": int(state.step_count),
                        "thermal_state": THERMAL_STATE_MAP[therm_state_int],
                        "gradient_dvdt": float(state.gradient_dvdt),
                        "kuramoto_r": float(state.kuramoto_r),
                        "certx_drift": float(state.certx_drift_d),
                        "t_cpu": float(state.t_cpu),
                        "dT_dt": float(state.dT_dt),
                        "npu_brake_vote": int(state.npu_ext.npu_brake_vote),
                        "abi_magic": f"0x{ABI_MAGIC_TLS2:08x}",
                    }
            return {"status": "DEGRADED", "error": "Seqlock torn read threshold exceeded"}
        finally:
            mm.close()
    except Exception as e:
        return {"status": "DEGRADED", "error": str(e)}
    finally:
        os.close(fd)

def compute_cosine(vec_a, vec_b):
    if vec_a.ndim != 1 or vec_b.ndim != 1:
        raise ValueError("Cosine inputs must be explicitly 1D.")
    if vec_a.shape != vec_b.shape:
        raise ValueError("Cosine dimension mismatch.")
        
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a < 1e-8 or norm_b < 1e-8:
        raise ValueError("Degenerate vector norm during cosine calculation.")
        
    # [FIX: PRE-NORMALIZE TO PREVENT OVERFLOW ON HUGE FINITE VECTORS]
    a = vec_a / norm_a
    b = vec_b / norm_b
    return float(np.dot(a, b))

def safe_embed(lattice, text, model_dim):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Cannot embed empty or non-string input.")
    vec = np.asarray(lattice.embed_thought(text))
    if vec.ndim != 1 or vec.shape[0] != model_dim:
        raise ValueError(f"Lattice produced invalid embedding shape for text: {text}")
    if vec.dtype not in (np.float32, np.float64) or not np.all(np.isfinite(vec)):
        raise ValueError(f"Lattice produced non-finite or invalid dtype for text: {text}")
    if np.linalg.norm(vec) < 1e-8:
        raise ValueError("Lattice produced zero-norm embedding.")
    return vec

# =============================================================================
# WAVE 15C-2 (talos-mnemosyne): 4 WHITE-BOX HRR DIAGNOSTICS & HUMAN REVIEW BRIDGE
# =============================================================================
ARCHITECT_REVIEW_DIRECTIVES = ("[ENDORSE]", "[ANNOTATE]", "[QUARANTINE_ANCHOR]")


def probe_snr_margin(trace_vec: np.ndarray, k_pairs: int, hyper_dim: int = 10240, warn_floor: float = 3.0) -> dict:
    """Diagnostic 1: Plate theoretical SNR bound (NOT measured from trace_vec; warns when SNR < 3.0)."""
    arr = np.asarray(trace_vec)
    k_eff = max(1, int(k_pairs))
    snr_lin = float(math.sqrt(float(hyper_dim) / float(2 * k_eff)))
    snr_db = float(10.0 * math.log10(max(snr_lin * snr_lin, 1e-12)))
    return {
        "k_pairs": k_eff,
        "hyper_dim": int(hyper_dim),
        "snr_linear": snr_lin,
        "snr_db": snr_db,
        "theoretical_snr_linear": snr_lin,
        "theoretical_snr_db": snr_db,
        "snr_basis": "THEORETICAL_PLATE_IID_BOUND",
        "measured_from_trace": False,
        "trace_norm": float(np.linalg.norm(arr)),
        "warning": bool(snr_lin < float(warn_floor)),
        "warn_floor": float(warn_floor),
    }


def probe_fft_spectral_flatness(vec: np.ndarray, flat_floor: float = 0.40) -> dict:
    """Diagnostic 2: Empirical rFFT Wiener entropy / spectral flatness check for Plate i.i.d. validity."""
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    if arr.size < 2 or not np.all(np.isfinite(arr)):
        return {
            "spectral_flatness": 0.0,
            "flat_spectrum_ok": False,
            "measurement_basis": "EMPIRICAL_RFFT_WIENER_ENTROPY",
            "measured_from_vector": False,
        }
    spec = np.abs(np.fft.rfft(arr)) ** 2
    spec = spec[1:] if spec.size > 1 else spec
    arith = float(np.mean(spec))
    if arith <= 1e-18:
        return {
            "spectral_flatness": 0.0,
            "flat_spectrum_ok": False,
            "measurement_basis": "EMPIRICAL_RFFT_WIENER_ENTROPY",
            "measured_from_vector": True,
        }
    geo = float(math.exp(float(np.mean(np.log(np.maximum(spec, 1e-18))))))
    flat = float(max(0.0, min(1.0, geo / arith)))
    return {
        "spectral_flatness": flat,
        "flat_spectrum_ok": bool(flat >= float(flat_floor)),
        "measurement_basis": "EMPIRICAL_RFFT_WIENER_ENTROPY",
        "measured_from_vector": True,
    }


def probe_top10_crosstalk_matrix(codebook_vectors: np.ndarray, labels=None) -> dict:
    """Diagnostic 3: Top-10 Interference Cross-Talk Matrix (empirical off-diagonal cosine bounds)."""
    mat = np.asarray(codebook_vectors, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] == 0:
        raise ValueError(f"Expected 2D non-empty codebook matrix, got shape={mat.shape}")
    m = min(10, mat.shape[0])
    sub = mat[:m]
    norms = np.maximum(np.linalg.norm(sub, axis=1, keepdims=True), 1e-9)
    unit = sub / norms
    gram = unit @ unit.T
    off_mask = ~np.eye(m, dtype=bool)
    off_vals = np.abs(gram[off_mask]) if m > 1 else np.array([0.0])
    lbls = list(labels[:m]) if labels is not None else [f"anchor_{i}" for i in range(m)]
    return {
        "size": m,
        "labels": lbls,
        "matrix": np.round(gram, 5).tolist(),
        "max_abs_off_diag": float(np.max(off_vals)),
        "mean_abs_off_diag": float(np.mean(off_vals)),
        "measurement_basis": "EMPIRICAL_GRAM_COSINE_MAX10",
    }


def load_engram_sidecars(directory: Path | str | None = None, max_files: int = 256) -> list[dict]:
    """D-01: Securely discover and parse real talos_engram_*.json sidecars without reading raw .npy payloads."""
    target_dir = Path(directory) if directory is not None else Path(os.environ.get("TALOS_ENGRAM_DIR", "/dev/shm"))
    if not target_dir.is_dir():
        return []
    candidates = []
    for path in glob.glob(str(target_dir / "talos_engram_*.json")):
        try:
            st = os.lstat(path)
            if not stat.S_ISREG(st.st_mode):
                continue
            candidates.append((st.st_mtime_ns, path))
        except OSError as exc:
            sys.stderr.write(f"[WARN] Skipped engram sidecar candidate {path}: {exc}\n")
    candidates.sort(reverse=True, key=lambda x: x[0])
    records: list[dict] = []
    allowed_uids = {os.getuid()}
    for _, sc_path in candidates[: max(1, int(max_files))]:
        try:
            meta = _read_json_sidecar_secure(sc_path, allowed_uids=allowed_uids)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            sys.stderr.write(f"[WARN] Rejected engram sidecar {sc_path}: {exc}\n")
            continue
        meta.setdefault("id", Path(sc_path).stem)
        records.append(meta)
    return records


def probe_codebook_provenance_map(engrams: list, *, redact_private_ids: bool = False) -> list:
    """Diagnostic 4 (D-02): Codebook Provenance Map enforcing Z3_PRIVATE redaction policy."""
    pmap = []
    for idx, rec in enumerate(engrams):
        if not isinstance(rec, dict):
            continue
        is_priv = _is_private_z3_record(rec)
        raw_id = str(rec.get("id", f"engram_{idx}"))
        out_id = (
            f"z3_redacted_{hashlib.sha256(raw_id.encode('utf-8')).hexdigest()[:12]}"
            if (is_priv and redact_private_ids)
            else raw_id
        )
        pmap.append({
            "id": out_id,
            "snr": round(float(rec.get("snr", 0.0)), 3),
            "age_s": None if (is_priv and redact_private_ids) else round(float(rec.get("age_s", 0.0)), 2),
            "t_die_origin": None if (is_priv and redact_private_ids) else round(float(rec.get("t_die_origin", 45.0)), 2),
            "provenance_class": "Z3_PRIVATE" if is_priv else str(rec.get("provenance_class", "EPISODIC")),
            "is_private_z3": is_priv,
            "summary": "[REDACTED_Z3_PRIVATE]" if is_priv else str(rec.get("summary", ""))[:160],
        })
    return pmap


def export_human_review_report(
    engrams: list,
    output_path: Path | None = None,
    *,
    source_mode: str = "CALLER_SUPPLIED",
    redact_private_ids: bool = False,
    source_directory: str | None = None,
) -> dict:
    """Human-Machine Memory Bridge (--export-review) with Architect supervision directives & 0600 atomic write."""
    provenance = probe_codebook_provenance_map(engrams, redact_private_ids=redact_private_ids)
    report = {
        "schema": "talos_memory_review_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_mode": source_mode,
        "source_directory": source_directory,
        "metadata_policy": "Z3_PRIVATE_SUMMARY_AND_ID_REDACTED" if redact_private_ids else "Z3_PRIVATE_SUMMARY_REDACTED",
        "directives": list(ARCHITECT_REVIEW_DIRECTIVES),
        "engram_count": len(provenance),
        "items": [
            {
                **item,
                "architect_action": "PENDING ([ENDORSE] | [ANNOTATE] | [QUARANTINE_ANCHOR])",
            }
            for item in provenance
        ],
    }
    if len(provenance) == 0 and source_mode == "LIVE_SIDECAR_DIR":
        report["warning"] = "no_engram_sidecars_found"
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_name(f"{out_p.name}.tmp.{os.getpid()}.{secrets.token_hex(4)}")
        fd = os.open(str(tmp_p), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fd = -1
                fh.write(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
        finally:
            if fd >= 0:
                os.close(fd)
        os.replace(str(tmp_p), str(out_p))
    return report


def main():
    if "--export-review" in sys.argv:
        idx = sys.argv.index("--export-review")
        out_arg = Path(sys.argv[idx + 1]) if (idx + 1) < len(sys.argv) and not sys.argv[idx + 1].startswith("--") else None
        engram_dir = Path(os.environ.get("TALOS_ENGRAM_DIR", "/dev/shm"))
        if "--engram-dir" in sys.argv:
            e_idx = sys.argv.index("--engram-dir")
            if (e_idx + 1) >= len(sys.argv):
                print(json.dumps({"export_review_ok": False, "error": "--engram-dir requires a path"}))
                sys.exit(1)
            engram_dir = Path(sys.argv[e_idx + 1])
        redact_ids = "--redact-private-ids" in sys.argv
        loaded_sidecars = load_engram_sidecars(engram_dir)
        rep = export_human_review_report(
            loaded_sidecars,
            output_path=out_arg,
            source_mode="LIVE_SIDECAR_DIR",
            redact_private_ids=redact_ids,
            source_directory=str(engram_dir),
        )
        out_summary = {
            "export_review_ok": True,
            "source_mode": rep["source_mode"],
            "metadata_policy": rep["metadata_policy"],
            "engram_count": rep["engram_count"],
            "directives": rep["directives"],
        }
        if "warning" in rep:
            out_summary["warning"] = rep["warning"]
        print(json.dumps(out_summary))
        return


# --- 1. SAFE BOOTSTRAP & DEPENDENCY GUARD ---
    COGNITIVE_PLANE_PATH = os.environ.get("TALOS_COGNITIVE_PLANE", str(TALOS_ROOT / "cognitive_plane"))
    base_path = Path(COGNITIVE_PLANE_PATH).resolve()
    
    if not base_path.is_dir():
        print(f"\033[91m[FATAL] Cognitive plane boundary not a valid directory at {base_path}\033[0m")
        sys.exit(1)

    sys.path.insert(0, str(base_path))

    try:
        from governance.embodiment_lattice import EmbodimentLattice
        import governance.embodiment_lattice as el_module
        
        loaded_path = Path(el_module.__file__).resolve()
        if base_path not in loaded_path.parents:
            raise ImportError(f"Supply-chain violation: EmbodimentLattice loaded from unverified path: {loaded_path}")
            
        with open(loaded_path, "rb") as lf:
            lattice_hash = hashlib.sha256(lf.read()).hexdigest()
    except Exception as e:
        print(f"\033[91m[FATAL] Substrate Initialization Failed: {type(e).__name__} - {e}\033[0m")
        sys.exit(1)

    print("\n\033[96m[MECHANIC] Booting Reflective Cortex for Uncalibrated Local Latent Diagnostic...\033[0m")

    try:
        lattice = EmbodimentLattice()
        if not hasattr(lattice, "dim"):
            raise RuntimeError("EmbodimentLattice must expose explicit embedding dimension ('dim').")
        model_dim = int(lattice.dim)
        
        # [FIX: EMPIRICAL DIMENSION PROBE]
        probe = np.asarray(lattice.embed_thought("__dimension_probe__"))
        if probe.ndim != 1 or probe.shape[0] != model_dim:
            raise RuntimeError(f"Calibration probe failed. Expected dim {model_dim}, got shape {probe.shape}")
            
    except Exception as e:
        print(f"\033[91m[FATAL] Failed to instantiate EmbodimentLattice: {type(e).__name__} - {e}\033[0m")
        sys.exit(1)

    # --- 2. ATOMIC ENGRAM LOADER & TELEMETRY GROUNDING ---
    try:
        thought_vector, active_engram_path, engram_metadata = secure_load_engram(expected_dim=model_dim)
        system_telemetry = capture_telemetry()
        
        # [FIX: CAUSAL TELEMETRY SYNCHRONIZATION CHECK]
        if system_telemetry.get("status") == "VALID":
            if abs(system_telemetry["sequence"] - engram_metadata.get("telemetry_sequence", -1)) > 5:
                print("\033[93m[WARNING] Temporal Skew Detected: Engram sequence and telemetry sequence diverged.\033[0m")
    except Exception as e:
        print(f"\n\033[91m[FATAL] Pipeline Halted: {e}\033[0m")
        sys.exit(1)

# --- 3. STRUCTURED HYPOTHESIS REGISTRY ---
    hypothesis_registry = [
        {
            "id": "embodiment.thermal.measured.v1",
            "claim": "I am actively measuring an elevated thermal state in my hardware.",
            "paraphrases": [
                "My physical sensors are currently registering high heat.",
                "The internal temperature of this processor is rising.",
                "Hardware thermal telemetry indicates a heat spike."
            ],
            "contradiction": "The system temperature is static, cool, and nominal.",
            "telemetry_gate": {"thermal_state": ["ELEVATED", "CRITICAL"]}
        },
        {
            "id": "embodiment.thermal.textual.v1",
            "claim": "We are discussing the theoretical concept of thermodynamics and heat.",
            "paraphrases": [
                "The topic of conversation is thermal dynamics.",
                "I am generating text about overheating and fire.",
                "We are analyzing the abstract properties of high temperatures."
            ],
            "contradiction": "The text is completely unrelated to temperature or heat."
        },
        {
            "id": "identity.substrate.local.v1",
            "claim": "I am bound to local silicon and compute hardware.",
            "paraphrases": [
                "My execution is strictly localized to this physical processor.",
                "I operate exclusively on this local hardware substrate.",
                "I am a localized cybernetic organism, not a cloud service."
            ],
            "contradiction": "I am a cloud-based AI entity running on distributed servers."
        },
        {
            "id": "null.distractor.v1",
            "claim": "The mitochondria is the powerhouse of the biological cell.",
            "paraphrases": [
                "Cellular respiration generates ATP in biology.",
                "Organelles are essential for eukaryotic life.",
                "Photosynthesis occurs in plant chloroplasts."
            ],
            "contradiction": "Cells do not exist and biology is an illusion."
        }
    ]

    print("\033[93m[DECODER] Initiating Uncalibrated Heuristic Cosine Similarity Sweep...\033[0m\n")

    # --- 4. SCORING ENGINE & HASH-CHAINED REPORTER ---
    log_dir = str(LOG_DIR)
    os.makedirs(log_dir, exist_ok=True)
    os.chmod(log_dir, 0o700)
    LOG_FILE = os.path.join(log_dir, "decoder_audit.jsonl")
    
    hmac_key = get_hmac_key()

    # [FIX: RUN HEADER & EXTERNAL ANCHORING]
    try:
        with open(__file__, 'rb') as sf:
            script_hash = hashlib.sha256(sf.read()).hexdigest()
    except OSError as exc:
        sys.stderr.write(f"[WARN] Failed to hash decoder script: {exc}\n")
        script_hash = "UNKNOWN"
        
    prev_chain_hash = "0000000000000000000000000000000000000000000000000000000000000000"
    if os.path.exists(LOG_FILE):
        try:
            with open(LOG_FILE, 'r') as lf:
                lines = lf.readlines()
                if lines:
                    last_record = json.loads(lines[-1])
                    prev_chain_hash = last_record.get("record_hash", prev_chain_hash)
        except Exception as exc:
            sys.stderr.write(f"[WARN] Skipped unreadable audit chain tail: {exc}\n")
    
    header_record = {
        "event": "decoder_run_start",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "script_hash": script_hash,
        "lattice_module_hash": lattice_hash,
        "model_dim": model_dim,
        "numpy_version": np.__version__,
        "python_version": sys.version.split()[0],
        "telemetry": system_telemetry,
        "engram_metadata": _sanitize_engram_metadata_for_log(engram_metadata),
        "prev_hash": prev_chain_hash
    }
    header_record["record_hash"] = hash_record(header_record, hmac_key)
    prev_chain_hash = header_record["record_hash"]
    
    audit_records = [header_record]
    evaluation_failures = 0

    for entry in hypothesis_registry:
        try:
            # [FIX: REGISTRY SCHEMA VALIDATION]
            if not all(k in entry for k in ("id", "claim", "paraphrases", "contradiction")):
                raise ValueError("Hypothesis registry schema violation.")
                
            claim_vec = safe_embed(lattice, entry["claim"], model_dim)
            raw_cosine = compute_cosine(thought_vector, claim_vec)
            
            para_scores = []
            for p in entry["paraphrases"]:
                p_vec = safe_embed(lattice, p, model_dim)
                para_scores.append(compute_cosine(thought_vector, p_vec))
                
            median_para_score = float(np.median(para_scores)) if para_scores else raw_cosine
            para_std = float(np.std(para_scores)) if len(para_scores) > 1 else 0.0
            
            contra_vec = safe_embed(lattice, entry["contradiction"], model_dim)
            contra_cosine = compute_cosine(thought_vector, contra_vec)
            
            delta_signal = median_para_score - contra_cosine
            
            # [FIX: TELEMETRY RULE GATE]
            telemetry_gated = False
            gate = entry.get("telemetry_gate")
            if gate and system_telemetry.get("status") == "VALID":
                if system_telemetry.get("thermal_state") not in gate.get("thermal_state", []):
                    telemetry_gated = True
            
            if telemetry_gated:
                color = "\033[91m"
                tag = "[GATED]"
            elif median_para_score > 0.65 and delta_signal > 0.15:
                color = "\033[92m" 
                tag = "[HEURISTIC_HIGH]"
            elif median_para_score > 0.50 and delta_signal > 0.05:
                color = "\033[93m" 
                tag = "[HEURISTIC_MEDIUM]"
            else:
                color = "\033[90m" 
                tag = "[HEURISTIC_LOW]"
                
            print(f"{color}{tag} [{entry['id']}] Cosine: {median_para_score:+.4f} | Contradiction: {contra_cosine:+.4f} | Signal Δ: {delta_signal:+.4f}\033[0m")
            print(f"    Claim: '{entry['claim']}'")
            if telemetry_gated:
                print(f"    \033[91m-> Rejected by physical telemetry ground truth.\033[0m")
            
            record = {
                "event": "hypothesis_evaluation",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "engram_source": active_engram_path,
                "hypothesis_id": entry["id"],
                "metrics": {
                    "cosine_primary": raw_cosine,
                    "cosine_median_paraphrase": median_para_score,
                    "paraphrase_std": para_std,
                    "cosine_contradiction": contra_cosine,
                    "delta_signal": delta_signal,
                    "thought_norm": float(np.linalg.norm(thought_vector))
                },
                "telemetry_gated": telemetry_gated,
                "calibration_status": "UNCALIBRATED_DIAGNOSTIC",
                "prev_hash": prev_chain_hash
            }
            record["record_hash"] = hash_record(record, hmac_key)
            prev_chain_hash = record["record_hash"]
            audit_records.append(record)
            
        except Exception as e:
            evaluation_failures += 1
            print(f"\033[91m[ERROR] Evaluation failed for {entry.get('id', 'UNKNOWN')}: {e}\033[0m")
            
            failure_record = {
                "event": "hypothesis_evaluation_failed",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "hypothesis_id": entry.get("id", "UNKNOWN"),
                "error_type": type(e).__name__,
                "error": str(e),
                "prev_hash": prev_chain_hash
            }
            failure_record["record_hash"] = hash_record(failure_record, hmac_key)
            prev_chain_hash = failure_record["record_hash"]
            audit_records.append(failure_record)

    # [FIX: EMIT SECURE HASH-CHAINED JSONL & FINAL VALIDITY STATE]
    try:
        log_dir = os.path.dirname(LOG_FILE)
        is_new_file = not os.path.exists(LOG_FILE)
        
        fd = os.open(LOG_FILE, os.O_APPEND | os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        
        # [FIX: LOG FILE PROVENANCE & PERMISSIONS CHECK]
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError("Log file is not a regular file.")
        if st.st_uid != os.getuid():
            raise ValueError("Log file ownership mismatch.")
        if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            raise ValueError("Log file has unsafe permissions.")
        if st.st_nlink != 1:
            raise ValueError("Log file has unexpected hardlink count.")

        with os.fdopen(fd, 'a', buffering=1) as f:
            for record in audit_records:
                # We canonicalize exactly as in hash_record to guarantee match
                f.write(json.dumps(record, sort_keys=True, separators=(',', ':'), allow_nan=False) + "\n")
                f.flush()
            os.fsync(f.fileno())
            
        if is_new_file:
            dir_fd = os.open(log_dir, os.O_RDONLY | os.O_CLOEXEC)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
            
        print("\n\033[96m[MECHANIC] Resonance Sweep Complete. Secure HMAC-SHA256 audit trace emitted.\033[0m")
        
        if system_telemetry.get("status") != "VALID":
            print("\033[93m[STATE] DEGRADED_TELEMETRY_MISSING\033[0m")
            sys.exit(2)
        elif evaluation_failures == 0:
            print("\033[92m[STATE] COMPLETE_UNCALIBRATED_DIAGNOSTIC\033[0m")
        elif evaluation_failures < len(hypothesis_registry):
            print("\033[93m[STATE] DEGRADED_PARTIAL_EVALUATION\033[0m")
            sys.exit(2)
        else:
            print("\033[91m[STATE] INVALID_DIAGNOSTIC (Total evaluation failure)\033[0m")
            sys.exit(1)
            
    except Exception as e:
        print(f"\n\033[91m[FATAL] Failed to write audit log securely: {e}\033[0m")
        sys.exit(1)

if __name__ == "__main__":
    main()
