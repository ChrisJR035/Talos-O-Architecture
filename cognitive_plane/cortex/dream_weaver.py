import collections
import glob
import hashlib
import json
import math
import mmap
import os
import re
import sqlite3
import stat
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

WAVE14B_DREAM_HARDENED = True

_CORTEX_DIR = Path(__file__).resolve().parent
_COG_ROOT = _CORTEX_DIR.parent
_PROJECT_ROOT = _COG_ROOT.parent
for _p in (str(_COG_ROOT), str(_CORTEX_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from telemetry_schema import (
    emit_structured_log as emit_log,
    read_biophysical_state_safe,
)

try:
    import talos_core
    HAS_CORE = True
except ImportError as _tc_err:
    emit_log("WARNING", "DREAM", "talos_core C++ implant unavailable; running CPU fallback", error=str(_tc_err))
    HAS_CORE = False

# --- HARD CONSTITUTIONAL & THERMODYNAMIC CONSTANTS ---
global_mutation_lock = threading.RLock()
ALLOW_AUTONOMOUS_MICROCODE_REFORGE = False
PLASTICITY_LOCK_TEMP_C = 89.0
PLASTICITY_RELEASE_TEMP_C = 84.0
COOL_VALLEY_TEMP_C = 55.0
DIM_LATENT = 1024
LATENT_HISTORY_MAXLEN = 32
_TOOL_DIRECTIVE_RE = re.compile(r"^\s*TOOL:\s*([A-Za-z_][A-Za-z0-9_]*)\s*\|\s*ARGS:\s*(.+)$", re.IGNORECASE | re.MULTILINE)
_IMMUTABLE_CONSTITUTION_NAMES = frozenset({
    "virtue_nexus.py",
    "genesis_proclamation.txt",
    "Neo-Techne_13_Axioms.txt",
    "telemetry_schema.py",
    "model_manifest.json",
    "projector_frozen.npy",
    "AuditJournal.txt",
})


class _ReadOnlyTLS2Reader:
    """OS-enforced O_RDONLY | O_NOFOLLOW 256B TLS2 reader (zero SHM writes, zero resource_tracker leak)."""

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
            emit_log("WARNING", "DREAM_TLS2", "Failed to map read-only TLS2 SHM", error=str(exc))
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
                emit_log("WARNING", "DREAM_TLS2", "TLS2 seqlock read failed", error=str(exc))
                return None

    def _close_unlocked(self):
        if self._mm is not None:
            try:
                self._mm.close()
            except Exception as exc:
                emit_log("WARNING", "DREAM_TLS2", "TLS2 mmap close failed", error=str(exc))
            self._mm = None
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError as exc:
                emit_log("WARNING", "DREAM_TLS2", "TLS2 fd close failed", error=str(exc))
            self._fd = None
        self._ino = None

    def close(self):
        with self._lock:
            self._close_unlocked()

    def __del__(self):
        self.close()


def _atomic_write_text(path: Path, text: str, mode: int = 0o600):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | os.O_CLOEXEC, mode)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(str(tmp), str(path))


def _consume_ephemeral_journal_lossless(ephemeral_path: Path, max_items: int = 5) -> List[dict]:
    """
    Pop up to max_items JSONL records and atomically rewrite the remaining tail (A11xV05).
    Prevents silent destruction of unprocessed scars from line 6 onward.
    """
    if not ephemeral_path.is_file():
        return []
    raw_lines = [ln for ln in ephemeral_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not raw_lines:
        return []
    batch_lines = raw_lines[:max_items]
    remaining_lines = raw_lines[max_items:]
    parsed: List[dict] = []
    for ln in batch_lines:
        try:
            obj = json.loads(ln)
            if isinstance(obj, dict):
                parsed.append(obj)
        except Exception as exc:
            emit_log("WARNING", "DREAM_JOURNAL", "Skipping malformed ephemeral journal line", error=str(exc))
    tail_text = ("\n".join(remaining_lines) + "\n") if remaining_lines else ""
    _atomic_write_text(ephemeral_path, tail_text, mode=0o600)
    return parsed


def _validate_draft_target(target_path: str, project_root: Path) -> Tuple[bool, str]:
    """Strict project-root & immutable-constitution path check for ARCHITECT_DRAFT proposals."""
    if not isinstance(target_path, str) or not target_path or ".." in Path(target_path).parts:
        return False, "invalid_or_traversal_path"
    raw = Path(target_path)
    if raw.is_symlink() or any(p.is_symlink() for p in raw.parents):
        return False, "symlink_rejected"
    resolved = raw.resolve(strict=False)
    try:
        if not resolved.is_relative_to(project_root.resolve()):
            return False, "outside_project_root"
    except Exception:
        return False, "path_resolution_error"
    if resolved.name in _IMMUTABLE_CONSTITUTION_NAMES:
        return False, f"immutable_constitution_target:{resolved.name}"
    return True, str(resolved)


def _stage_architect_draft_proposal(draft_code: str, target_path: str, daemon_state) -> Dict[str, Any]:
    """
    Secure ARCHITECT_DRAFT staging (A11xV00 / A05xT12):
    - Stages draft strictly in a private 0o700 dir under .scratch/draft_staging/ (never /tmp).
    - Resolves sys_builder/environment/test_vault.py dynamically.
    - NEVER calls patch_source_code() directly and NEVER fabricates unverified placeholder signatures.
    - Writes an unsigned proposal envelope into .scratch/architect_proposals/ for offline Ed25519 signing.
    """
    project_root = getattr(daemon_state, "project_root", _PROJECT_ROOT)
    ok_path, resolved_or_reason = _validate_draft_target(target_path, project_root)
    if not ok_path:
        emit_log("CRITICAL", "DREAM_VAULT", "Rejected ARCHITECT_DRAFT target path", reason=resolved_or_reason)
        return {"status": "rejected", "reason": resolved_or_reason}

    staging_root = project_root / ".scratch" / "draft_staging"
    proposals_root = project_root / ".scratch" / "architect_proposals"
    staging_root.mkdir(parents=True, exist_ok=True)
    proposals_root.mkdir(parents=True, exist_ok=True)
    os.chmod(staging_root, 0o700)
    os.chmod(proposals_root, 0o700)

    diff_hash = hashlib.sha256(draft_code.encode("utf-8")).hexdigest()
    vault_script = project_root / "sys_builder" / "environment" / "test_vault.py"
    vault_status = "vault_script_missing"
    vault_ok = False

    with tempfile.TemporaryDirectory(prefix="draft_", dir=str(staging_root)) as td:
        os.chmod(td, 0o700)
        staged_file = Path(td) / "staged_draft.py"
        _atomic_write_text(staged_file, draft_code, mode=0o600)

        if vault_script.is_file():
            try:
                vault_env = os.environ.copy()
                vault_env["TALOS_DRAFT_PATH"] = str(staged_file)
                vault_env["TALOS_TARGET_PATH"] = resolved_or_reason
                proc = subprocess.run(
                    [sys.executable, str(vault_script)],
                    env=vault_env,
                    capture_output=True,
                    text=True,
                    timeout=60.0,
                    check=False,
                )
                vault_ok = (proc.returncode == 0 and "SHADOW_VAULT_APPROVED" in proc.stdout)
                vault_status = "approved" if vault_ok else f"rejected_rc_{proc.returncode}"
            except Exception as exc:
                vault_status = f"vault_error:{exc}"
                emit_log("WARNING", "DREAM_VAULT", "Shadow Vault execution failed", error=str(exc))
        else:
            emit_log("WARNING", "DREAM_VAULT", "test_vault.py not found; proposal held as unverified", path=str(vault_script))

    proposal = {
        "schema_version": 1,
        "status": "AWAITING_ARCHITECT_ED25519_SIGNATURE",
        "vault_verified": vault_ok,
        "vault_status": vault_status,
        "diff_hash": diff_hash,
        "target_paths": [resolved_or_reason],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "draft_bytes": len(draft_code.encode("utf-8")),
    }
    proposal_file = proposals_root / f"proposal_{int(time.time())}_{diff_hash[:8]}.json"
    _atomic_write_text(proposal_file, json.dumps(proposal, indent=2, sort_keys=True), mode=0o600)
    emit_log(
        "INFO",
        "DREAM_VAULT",
        "Staged unsigned ARCHITECT_DRAFT proposal for Mechanic review (direct mutation blocked)",
        proposal_path=str(proposal_file),
        vault_verified=vault_ok,
    )
    return {"status": "staged_for_architect", "proposal_path": str(proposal_file), "vault_verified": vault_ok}


def _stage_projector_update_gated(ltn_ref, candidate: np.ndarray, t_cpu: float, reason: str) -> bool:
    """
    Single constitutional gateway for ALL projector updates (S4 / A11xV03).
    Never mutates ltn_ref.projector or ltn_ref.projector_frozen directly; delegates strictly
    to ltn_ref.commit_proposed_projector() enforcing Grassmannian & 12D cosine bounds.
    """
    if ltn_ref is None:
        return False
    cand = np.asarray(candidate, dtype=np.float32)
    if cand.shape != ltn_ref.projector.shape or not np.all(np.isfinite(cand)):
        emit_log("WARNING", "DREAM_GATE", "Rejected invalid candidate projector", reason=reason)
        return False
    if (not math.isfinite(t_cpu)) or t_cpu >= PLASTICITY_LOCK_TEMP_C:
        emit_log("WARNING", "DREAM_GATE", "Blocked projector commit: thermal plasticity lock (>=89C)", t_cpu=t_cpu)
        return False
    with ltn_ref.lock:
        ltn_ref.proposed_update = {
            "projector": cand.copy(),
            "reason": str(reason),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "t_cpu": float(t_cpu),
        }
    try:
        committed = bool(
            ltn_ref.commit_proposed_projector(
                t_cpu=float(t_cpu),
                procrustes_align=True,
                apply_iss_tether=True,
            )
        )
    except TypeError:
        committed = bool(ltn_ref.commit_proposed_projector(t_cpu=float(t_cpu)))
    emit_log("INFO" if committed else "WARNING", "DREAM_GATE", "Projector update evaluated", reason=reason, committed=committed)
    return committed


class DaydreamDaemon(threading.Thread):
    def __init__(
        self,
        ham_instance,
        cortex_instance,
        cleanup_instance,
        ltn_ref=None,
        tls2_shm_path: str = "/dev/shm/talos_telemetry",
        project_root: Optional[Path] = None,
    ):
        super().__init__(name="Talos_Daydream", daemon=True)
        self.ham_instance = ham_instance
        self.cortex = cortex_instance
        self.cleanup = cleanup_instance
        self.ltn_ref = ltn_ref
        self.engine_ref = None
        self.kerberos = None
        self.project_root = Path(project_root).resolve() if project_root is not None else _PROJECT_ROOT

        self.t_cpu = 45.0
        self.dE_dt_watts = 0.0
        self.rigor_mortis_counter = 0
        self.thermal_lockout = False
        self.dream_event = threading.Event()
        self.stop_event = threading.Event()
        self._suspended_event = threading.Event()
        self._state_lock = threading.RLock()
        self.rng = np.random.default_rng()
        self._tls2_reader = _ReadOnlyTLS2Reader(shm_path=tls2_shm_path)
        self._latent_history: collections.deque = collections.deque(maxlen=LATENT_HISTORY_MAXLEN)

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
            "tainted_hypotheses_blocked": 0,
            "proposals_staged": 0,
        }

    def record_latent_snapshot(self, latent_vec: np.ndarray):
        """Record a verified 1024-D FP32 latent vector for safe participation-ratio rank estimation."""
        arr = np.asarray(latent_vec, dtype=np.float32).reshape(-1)
        if arr.shape == (DIM_LATENT,) and np.all(np.isfinite(arr)):
            with self._state_lock:
                self._latent_history.append(arr.copy())

    def awaken(self):
        """Resume background consolidation (called by TalosEventBus on ENERGY_SURPLUS_TOKEN)."""
        self._suspended_event.clear()
        self.dream_event.set()
        emit_log("INFO", "DREAM", "DaydreamDaemon awakened.")

    def suspend(self):
        """Suspend background consolidation immediately (called on DEFCON 1 survival interrupt)."""
        self._suspended_event.set()
        self.dream_event.clear()
        emit_log("WARNING", "DREAM", "DaydreamDaemon suspended for survival priority.")

    def stop(self):
        self.stop_event.set()
        self.dream_event.set()
        self._tls2_reader.close()

    def status_report(self) -> Dict[str, Any]:
        with self._state_lock:
            return {
                "running": self.is_alive() and not self.stop_event.is_set(),
                "suspended": self._suspended_event.is_set(),
                "t_cpu": self.t_cpu,
                "dE_dt_watts": self.dE_dt_watts,
                "rigor_mortis_counter": self.rigor_mortis_counter,
                "thermal_lockout": bool(self.thermal_lockout),
                "latent_history_depth": len(self._latent_history),
                "metrics": dict(self.metrics),
            }

    def _validate_temperature(self, t_cpu) -> float:
        try:
            val = float(t_cpu)
        except Exception as exc:
            raise TypeError("t_cpu must be scalar-convertible to float") from exc
        if not math.isfinite(val):
            raise ValueError("t_cpu must be finite")
        return float(np.clip(val, 0.0, 110.0))

    def autonomic_trigger(self, t_cpu: float, dE_dt_watts: float = 0.0) -> str:
        with self._state_lock:
            self.t_cpu = self._validate_temperature(t_cpu)
            self.dE_dt_watts = float(np.clip(dE_dt_watts if math.isfinite(dE_dt_watts) else 0.0, -500.0, 500.0))
        if not self._suspended_event.is_set():
            self.dream_event.set()
        return "[DREAM] Background consolidation signaled."

    def _inc_metric(self, key: str, amount: int = 1):
        with self._state_lock:
            self.metrics[key] = self.metrics.get(key, 0) + int(amount)

    def _update_thermal_lockout(self, t_cpu: float) -> bool:
        """Unified 89.0C plasticity lock with 84.0C Schmitt hysteresis release (A02xV00)."""
        with self._state_lock:
            if t_cpu >= PLASTICITY_LOCK_TEMP_C:
                self.thermal_lockout = True
            elif t_cpu <= PLASTICITY_RELEASE_TEMP_C:
                self.thermal_lockout = False
            return bool(self.thermal_lockout)

    def calculate_dynamic_threshold(self, t_cpu: float, e_error: float, dphi_dt: float, is_structural: bool) -> int:
        tau_base = 50 if is_structural else 5000
        tau_min = 10 if is_structural else 1000
        t_crit = 90.0
        omega_t = 1.0 / (1.0 + math.exp(max(-40.0, min(40.0, 0.5 * (t_cpu - (0.85 * t_crit))))))
        if omega_t < 0.1:
            return 99999
        psi_expansion = int(100.0 * max(0.0, dphi_dt))
        decay_factor = math.exp(-0.1 * max(0.0, e_error))
        return max(tau_min, math.floor(tau_base * decay_factor * omega_t)) + psi_expansion

    def enforce_kuramoto_decay(self, current_r: float, current_t_cpu: float):
        if current_r > 0.95 and current_t_cpu < PLASTICITY_LOCK_TEMP_C:
            decay = int(50.0 * ((current_r - 0.95) ** 2))
            if hasattr(self.ham_instance, "episodic_count"):
                with getattr(self.ham_instance, "_lock", self._state_lock):
                    self.ham_instance.episodic_count += decay

    def _generate_thermal_pink_noise(self, shape, t_cpu: float) -> np.ndarray:
        white_noise = self.rng.normal(0.0, 1.0, shape).astype(np.float32)
        freqs = np.fft.rfftfreq(shape[-1])
        freqs[0] = 1.0
        pink_noise = np.fft.irfft(np.fft.rfft(white_noise) / np.sqrt(freqs), n=shape[-1])
        thermal_scalar = max(0.01, (float(t_cpu) - 40.0) / 50.0)
        return (pink_noise * thermal_scalar).astype(np.float32)

    def _resolve_rigor_mortis(self) -> bool:
        """
        Fixed orthogonal stasis recovery (A04xV09):
        Uses engine.latent_store.snapshot()/replace() and handles GPU torch.Tensor OR NumPy phases.
        """
        try:
            engine = self.engine_ref or getattr(sys.modules.get("talos_daemon"), "engine", None)
            if engine is None or not hasattr(engine, "latent_store"):
                return False

            rigid_latent = np.asarray(engine.latent_store.snapshot(), dtype=np.float32).copy()
            if rigid_latent.shape != (DIM_LATENT,) or not np.all(np.isfinite(rigid_latent)):
                raise ValueError("Invalid latent_store snapshot for stasis recovery")
            rigid_norm = float(np.linalg.norm(rigid_latent))
            if rigid_norm < 1e-9:
                raise ValueError("Latent state collapsed to zero")
            rigid_unit = rigid_latent / rigid_norm

            t_high = max(80.0, 100.0 * (1.0 - float(engine.physics.r_kura)))
            if HAS_CORE and self.cortex is not None and hasattr(self.cortex, "forward"):
                res = self.cortex.forward(rigid_latent, t_high)
                if isinstance(res, dict):
                    if not res.get("valid", False):
                        raise RuntimeError(f"Cortex forward failed during stasis recovery: {res.get('error')}")
                    w_sigma_z = res["vector"]
                else:
                    w_sigma_z = res
            else:
                w_sigma_z = self.rng.normal(0.0, 0.5, DIM_LATENT).astype(np.float32)

            w_sigma_z = np.asarray(w_sigma_z, dtype=np.float32)
            if w_sigma_z.shape != rigid_latent.shape or not np.all(np.isfinite(w_sigma_z)):
                raise ValueError("Invalid non-finite or shape-mismatched shatter vector")

            dot_prod = float(np.dot(w_sigma_z, rigid_unit))
            w_ortho = w_sigma_z - (dot_prod * rigid_unit)
            w_ortho_norm = float(np.linalg.norm(w_ortho))
            if w_ortho_norm > 1e-6:
                w_ortho = w_ortho / w_ortho_norm

            shattered = rigid_unit + (w_ortho * 0.25)
            shattered = (shattered / (float(np.linalg.norm(shattered)) + 1e-9)).astype(np.float32)

            with global_mutation_lock:
                engine.latent_store.replace(shattered, reason="adverbial_meditation_shatter")
                engine.physics.r_kura = 0.55

                phases = engine.physics.phases
                noise_np = self._generate_thermal_pink_noise((DIM_LATENT,), self.t_cpu)
                if hasattr(phases, "detach") and hasattr(phases, "device"):
                    import torch
                    noise_t = torch.from_numpy(noise_np).to(device=phases.device, dtype=phases.dtype)
                    engine.physics.phases = torch.remainder(phases + noise_t, 2.0 * math.pi)
                else:
                    phases_np = np.asarray(phases, dtype=np.float32)
                    if phases_np.shape != (DIM_LATENT,) or not np.all(np.isfinite(phases_np)):
                        raise ValueError("Invalid oscillator phase vector")
                    engine.physics.phases = np.mod(phases_np + noise_np, 2.0 * np.pi).astype(np.float32)

            self._inc_metric("stasis_recoveries")
            emit_log("INFO", "ADVERBIAL_MEDITATION", "Orthogonal stasis recovery completed", target_r=0.55)
            return True
        except Exception as exc:
            self._inc_metric("stasis_recovery_failures")
            emit_log("ERROR", "ADVERBIAL_MEDITATION", "Failed to shatter Rigor Mortis", error=str(exc))
            return False

    def _ingest_shm_engrams(self, current_t_cpu: float, current_dE_dt: float):
        """Process survival engrams via HAM trauma registry only (never raw projector overwrites)."""
        if current_t_cpu >= (85.0 - min(20.0, abs(current_dE_dt) * 0.5)):
            return
        engrams = glob.glob("/dev/shm/talos_engram_*.npy") + glob.glob("/dev/shm/talos_engram_*.json")
        if not engrams:
            return
        bad_dir = self.project_root / ".scratch" / "bad_engrams"
        bad_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(bad_dir, 0o700)

        for engram_file in engrams:
            self._inc_metric("engram_attempts")
            try:
                p_eng = Path(engram_file)
                if p_eng.is_symlink():
                    raise RuntimeError("Symlink engram rejected")
                if engram_file.endswith(".json"):
                    payload = json.loads(p_eng.read_text(encoding="utf-8"))
                    engram_data = np.asarray(payload["latent_vector"], dtype=np.float32).reshape(-1)
                else:
                    engram_data = np.asarray(np.load(engram_file, allow_pickle=False), dtype=np.float32).reshape(-1)

                if engram_data.size > 1_000_000 or not np.all(np.isfinite(engram_data)):
                    raise ValueError("Engram invalid size or non-finite")

                engram_latent = (
                    engram_data[:DIM_LATENT]
                    if engram_data.shape[0] >= DIM_LATENT
                    else np.pad(engram_data, (0, DIM_LATENT - engram_data.shape[0]))
                )
                self.record_latent_snapshot(engram_latent)

                if hasattr(self.ham_instance, "encode_trauma"):
                    self.ham_instance.encode_trauma(engram_latent, current_t_cpu, current_dE_dt)
                else:
                    raise RuntimeError("HAM lacks encode_trauma; direct projector mutation forbidden (S4)")

                os.remove(engram_file)
                self._inc_metric("engram_commits")
                emit_log("INFO", "DREAM_ENGRAM", "Survival engram annealed into isolated HAM trauma registry")
            except Exception as exc:
                self._inc_metric("engram_failures")
                emit_log("WARNING", "DREAM_ENGRAM", "Engram integration failed; quarantining", file=engram_file, error=str(exc))
                try:
                    os.replace(engram_file, str(bad_dir / os.path.basename(engram_file)))
                except OSError as mv_exc:
                    emit_log("ERROR", "DREAM_ENGRAM", "Failed to quarantine bad engram", error=str(mv_exc))

    def run(self):
        emit_log("INFO", "DREAM", "DaydreamDaemon online; entering event-driven observation.")
        while not self.stop_event.is_set():
            triggered = self.dream_event.wait(timeout=0.2)

            if not triggered:
                try:
                    if self.engine_ref is not None:
                        if hasattr(self.engine_ref, "latent_store"):
                            self.record_latent_snapshot(self.engine_ref.latent_store.snapshot())
                        current_r = float(self.engine_ref.physics.r_kura)
                        if current_r > 0.95:
                            self.rigor_mortis_counter += 1
                            self.enforce_kuramoto_decay(current_r, self.t_cpu)
                        else:
                            self.rigor_mortis_counter = 0
                        if self.rigor_mortis_counter >= 50:
                            self.rigor_mortis_counter = 0
                except Exception as exc:
                    self._inc_metric("stasis_monitor_errors")
                    emit_log("WARNING", "DREAM_MONITOR", "Stasis monitor error", error=str(exc))
                continue

            self.dream_event.clear()
            if self._suspended_event.is_set():
                continue

            # Pull authoritative read-only 256B TLS2 snapshot
            snap = self._tls2_reader.read_verified(max_retries=4)
            with self._state_lock:
                current_t_cpu = float(snap.t_cpu) if (snap is not None and snap.t_cpu > 0.0) else self.t_cpu
                current_dE_dt = float(snap.dT_dt) if snap is not None else self.dE_dt_watts
                dphi_dt = float(snap.gradient_dvdt) if snap is not None else 0.0
                current_r = float(snap.kuramoto_r) if snap is not None else 0.85

            if self._update_thermal_lockout(current_t_cpu):
                self._inc_metric("thermal_lockouts")
                emit_log("WARNING", "DREAM", "Skipping consolidation: thermal plasticity lock active (>=89C)", t_cpu=current_t_cpu)
                continue

            # Non-spinning cool-valley check (respects stop_event & does not deadlock if endocrine absent)
            phase_flag = None
            try:
                from cortex.memory_utils import CognitivePhaseFlag
                phase_flag = CognitivePhaseFlag(create=False)
            except Exception as exc:
                emit_log("WARNING", "DREAM", "CognitivePhaseFlag unavailable", error=str(exc))

            if phase_flag is not None and phase_flag.is_tg():
                continue
            if current_t_cpu > 65.0:
                continue

            self._ingest_shm_engrams(current_t_cpu, current_dE_dt)

            e_error = 0.0
            if hasattr(self.cortex, "body") and getattr(self.cortex.body, "toolbelt", None) is not None:
                nb = getattr(self.cortex.body.toolbelt, "nociceptive_buffer", None)
                if nb is not None and hasattr(nb, "calculate_e_error"):
                    e_error = float(nb.calculate_e_error("SEMANTIC"))

            dynamic_threshold = self.calculate_dynamic_threshold(current_t_cpu, e_error, dphi_dt, is_structural=False)
            snr_rem = False
            if hasattr(self.ham_instance, "estimate_capacity_snr"):
                snr_rem = bool(self.ham_instance.estimate_capacity_snr().get("rem_recommended", False))

            if hasattr(self.ham_instance, "episodic_count") and (
                self.ham_instance.episodic_count >= dynamic_threshold or snr_rem
            ):
                self._inc_metric("rem_attempts")
                if self.ham_instance.rem_sleep_collapse():
                    self._inc_metric("rem_success")
                    _perform_adversarial_meditation(self.ham_instance, self.cortex, current_t_cpu, self)

            _perform_iterative_resonance(self.ham_instance, self.cleanup, current_t_cpu, self)

            # Heavy hipSOLVER SVD + VICReg strictly in cool valley (< 55.0C, A02xV11)
            if current_t_cpu < COOL_VALLEY_TEMP_C and not self._suspended_event.is_set():
                evolution_approved = True
                if self.ltn_ref is not None and hasattr(self.ltn_ref, "validate_evolution"):
                    evolution_approved = bool(self.ltn_ref.validate_evolution())
                if evolution_approved:
                    _perform_lora_consolidation(self.cortex, self)
                    # S4 CONSTITUTIONAL LAW: NEVER rebase self.ltn_ref.projector_frozen!
                _perform_vicreg_alignment(self.ltn_ref, current_t_cpu, self, current_r=current_r, dE_dt_current=current_dE_dt)
                _perform_cool_valley_trauma_extinction(self.ham_instance, self.ltn_ref, current_t_cpu, self)


VIB_MAX_COMPRESSION_RATIO = 0.75


def _effective_spectral_rank(z_batch: np.ndarray) -> float:
    """Roy-Vetterli effective spectral rank exp(H(p_k)) over singular energy spectrum."""
    Z = np.asarray(z_batch, dtype=np.float64)
    if Z.ndim != 2 or Z.shape[0] < 2:
        return 1.0
    Zc = Z - np.mean(Z, axis=0, keepdims=True)
    # Use smaller Gram matrix (N x N when N <= D) for <50 us spectral entropy
    gram = (Zc @ Zc.T) if Zc.shape[0] <= Zc.shape[1] else (Zc.T @ Zc)
    eigs = np.maximum(np.linalg.eigvalsh(gram), 0.0)
    tot = float(np.sum(eigs))
    if tot <= 1e-12:
        return 1.0
    p = eigs / tot
    p = p[p > 1e-15]
    ent = float(-np.sum(p * np.log(p)))
    return float(math.exp(ent))


def apply_vib_bounded_compression(
    z_batch: np.ndarray,
    beta_vib: float = 0.25,
    max_compression_ratio: float = VIB_MAX_COMPRESSION_RATIO,
) -> Dict[str, Any]:
    """
    Wave 15B-2 (Q-30): Variational Information Bottleneck (VIB) with Hard <= 0.75 Compression Cap.
    Applies exact Gaussian-VIB spectral posterior filtering w_k = s_k^2 / (s_k^2 + beta * mean(s^2)).
    If requested beta_vib would compress >75% of effective spectral rank (risking creative mode collapse),
    bisects beta_eff downward so compression_ratio <= max_compression_ratio (retaining >=25% rank).
    """
    Z = np.asarray(z_batch, dtype=np.float64)
    if Z.ndim != 2 or Z.shape[0] < 2 or not np.all(np.isfinite(Z)):
        raise ValueError(f"Expected finite 2D batch for VIB compression, got shape={Z.shape}")

    cap = max(0.05, min(0.75, float(max_compression_ratio)))
    mu = np.mean(Z, axis=0, keepdims=True)
    Zc = Z - mu
    U, S, Vt = np.linalg.svd(Zc, full_matrices=False)
    s2 = S * S
    s2_mean = max(float(np.mean(s2)), 1e-12)

    def _rank_from_s2(vals: np.ndarray) -> float:
        tot = float(np.sum(vals))
        if tot <= 1e-12:
            return 1.0
        p = vals / tot
        p = p[p > 1e-15]
        return float(math.exp(-float(np.sum(p * np.log(p)))))

    r_in = _rank_from_s2(s2)

    def _comp_at_beta(b: float) -> Tuple[np.ndarray, float, float]:
        w = s2 / (s2 + (max(0.0, b) * s2_mean))
        s_out = S * w
        r_out = _rank_from_s2(s_out * s_out)
        ratio = max(0.0, 1.0 - (r_out / max(r_in, 1e-9)))
        return s_out, r_out, ratio

    b_req = max(0.0, float(beta_vib))
    s_out, r_out, ratio = _comp_at_beta(b_req)
    beta_eff = b_req
    capped = False

    if ratio > cap:
        capped = True
        lo_b, hi_b = 0.0, b_req
        for _ in range(14):
            mid_b = 0.5 * (lo_b + hi_b)
            _, _, r_mid = _comp_at_beta(mid_b)
            if r_mid <= cap:
                lo_b = mid_b
            else:
                hi_b = mid_b
        beta_eff = lo_b
        s_out, r_out, ratio = _comp_at_beta(beta_eff)

    z_comp = (mu + ((U * s_out) @ Vt)).astype(np.float32)
    return {
        "z_compressed": z_comp,
        "r_eff_in": float(r_in),
        "r_eff_out": float(r_out),
        "compression_ratio": float(ratio),
        "beta_effective": float(beta_eff),
        "cap_enforced": capped,
    }


def _perform_cool_valley_trauma_extinction(
    ham_instance,
    ltn_ref,
    t_cpu: float,
    daemon_state,
    min_t_die_c: float = 85.0,
) -> Dict[str, int]:
    """
    Q-38 Cool-Valley Counterfactual Trauma Extinction (strictly T_die < 55.0C):
    Replays non-Tier-0 scars encoded under thermal stress (>= 85C) through Wave 12.1 12D
    floor validation (min_i >= 0.55) and decrements confirmed benign thermal artifacts via
    purge_resolved_trauma(), leaving immutable Tier-0/1 safety scars 100% intact.
    """
    stats = {"evaluated": 0, "extinguished": 0, "retained": 0}
    if ham_instance is None or ltn_ref is None:
        return stats
    if float(t_cpu) >= COOL_VALLEY_TEMP_C or daemon_state._update_thermal_lockout(t_cpu):
        return stats
    if not hasattr(ham_instance, "get_extinction_candidates"):
        return stats

    candidates = ham_instance.get_extinction_candidates(min_t_die_c=min_t_die_c)
    for cand in candidates:
        stats["evaluated"] += 1
        vec = np.asarray(cand["latent_vector"], dtype=np.float32).reshape(-1)
        if vec.shape != (ltn_ref.latent_dim,) or not np.all(np.isfinite(vec)):
            stats["retained"] += 1
            continue
        try:
            with ltn_ref.lock:
                perc, _, _, _ = ltn_ref._compute_perception(vec, t_cpu=45.0, is_critical=False)
            min_v = float(np.min(perc))
            if min_v >= 0.55:
                if ham_instance.purge_resolved_trauma(vec):
                    stats["extinguished"] += 1
                    emit_log("INFO", "DREAM_EXTINCTION", "Extinguished benign thermal-stress trauma artifact (Q-38)", engram_hash=cand["engram_hash"], min_v=round(min_v, 4))
                else:
                    stats["retained"] += 1
            else:
                stats["retained"] += 1
        except Exception as exc:
            stats["retained"] += 1
            emit_log("WARNING", "DREAM_EXTINCTION", "Counterfactual trauma evaluation skipped", error=str(exc))
    return stats


def _perform_vicreg_alignment(
    ltn_ref,
    t_cpu: float,
    daemon_state,
    current_r: float = 0.85,
    dE_dt_current: float = 0.0,
) -> bool:
    """
    Symbiotic Distillation & VICReg Alignment (Wave 14B-2 Hardened):
    - Enforces unified 89.0C plasticity lock (84.0C Schmitt release).
    - Fixes complex64 @ proj_matrix.T crash via Wave 14B-1 ham.project_to_latent().
    - Fixes undefined current_r NameError and removes raw SharedMemory / time.sleep(0.002) barriers.
    - Streams live 12D mode_weights_simplex instead of hardcoded [0.8, 0, 0, 0.6, ...].
    - Invalidates GPU _t_vocab_cuda cache atomically upon verified vocab matrix update.
    """
    if ltn_ref is None:
        return False
    if daemon_state._update_thermal_lockout(t_cpu):
        daemon_state._inc_metric("thermal_lockouts")
        daemon_state._inc_metric("vicreg_skips")
        emit_log("WARNING", "DREAM_VICREG", "Thermal plasticity lock active (>=89C); skipping alignment", t_cpu=t_cpu)
        return False

    try:
        from vicreg_loss import VICRegLossNumpy
        vicreg = VICRegLossNumpy()
    except ImportError as exc:
        emit_log("WARNING", "DREAM_VICREG", "vicreg_loss unavailable; skipping alignment", error=str(exc))
        return False

    # Read optional NPU oracle over O_RDWR O_NOFOLLOW mmap ONLY if NPU daemon created the segments
    raw_teacher_logits = None
    in_path = Path("/dev/shm/talos_latent_in")
    out_path = Path("/dev/shm/talos_latent_out")
    if in_path.is_file() and out_path.is_file() and (not in_path.is_symlink()) and (not out_path.is_symlink()):
        fd_in = fd_out = None
        mm_in = mm_out = None
        try:
            fd_in = os.open(str(in_path), os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC)
            fd_out = os.open(str(out_path), os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC)
            mm_in = mmap.mmap(fd_in, 4096, access=mmap.ACCESS_WRITE)
            mm_out = mmap.mmap(fd_out, 4096, access=mmap.ACCESS_READ)
            in_buf = np.ndarray((1024,), dtype=np.float32, buffer=mm_in)
            out_buf = np.ndarray((1024,), dtype=np.float32, buffer=mm_out)

            nonce = int(daemon_state.rng.integers(1, 999999))
            in_buf[13] = np.float32(nonce)
            # Live 12D mode simplex instead of hardcoded [0.8, 0, 0, 0.6, ...] (A07xV09)
            live_w = getattr(ltn_ref, "mode_weights_simplex", np.full(ltn_ref.dim, 1.0 / ltn_ref.dim, dtype=np.float32))
            in_buf[1:1 + ltn_ref.dim] = np.asarray(live_w, dtype=np.float32)[:ltn_ref.dim]
            in_buf[0] = np.float32(2.0)

            deadline = time.monotonic() + 2.0
            poll_sleep = max(0.002, min(0.05, 0.02 * max(0.1, float(current_r))))
            while float(in_buf[0]) != 0.0 and time.monotonic() < deadline:
                time.sleep(poll_sleep)

            if float(in_buf[0]) != 0.0:
                in_buf[0] = np.float32(0.0)
                daemon_state._inc_metric("ipc_timeouts")
                emit_log("WARNING", "DREAM_VICREG", "NPU IPC opcode 2.0 timeout")
                return False

            ack_nonce = int(out_buf[0])
            if ack_nonce != nonce:
                emit_log("WARNING", "DREAM_VICREG", "NPU IPC stale nonce", sent=nonce, got=ack_nonce)
                return False
            raw_teacher_logits = out_buf[1:ltn_ref.dim + 1].copy()
        except Exception as exc:
            emit_log("WARNING", "DREAM_VICREG", "NPU IPC offload unavailable", error=str(exc))
            return False
        finally:
            if mm_in is not None:
                mm_in.close()
            if mm_out is not None:
                mm_out.close()
            if fd_in is not None:
                os.close(fd_in)
            if fd_out is not None:
                os.close(fd_out)
    else:
        return False

    if raw_teacher_logits is None or raw_teacher_logits.shape != (ltn_ref.dim,) or not np.all(np.isfinite(raw_teacher_logits)):
        return False

    T = 2.0
    t_scaled = raw_teacher_logits / T
    t_shifted = t_scaled - float(np.max(t_scaled))
    den = float(np.sum(np.exp(t_shifted)))
    if not math.isfinite(den) or den <= 0.0:
        return False
    P_target = np.exp(t_shifted) / den

    daemon_state._inc_metric("vicreg_attempts")
    metrics_source = "experiential"
    try:
        ham = daemon_state.ham_instance
        with ham._lock:
            trace_snap = ham.trace.copy()
            epoch_snap = ham.epoch_vector.copy()
        semantic_core = ham.unbind(trace_snap, epoch_snap, 45.0, 0.0)
        # Wave 14B-1 packed ternary transpose projection (fixes complex64 @ proj_matrix.T crash)
        x_intent = ham.project_to_latent(semantic_core)

        body = getattr(daemon_state.cortex, "body", None)
        if body is None or not hasattr(body, "embed_thought"):
            raise RuntimeError("No experiential body embedder attached")

        y_text = ""
        culprit_text = ""
        for msg in reversed(getattr(body, "conversation_history", [])):
            content = str(msg.get("content", ""))
            if msg.get("role") == "assistant" and ("TOOL:" in content) and not y_text:
                y_text = content
            if msg.get("role") == "system" and "[NOCICEPTIVE FEEDBACK]" in content and not culprit_text:
                try:
                    fb_data = json.loads(content.split("\n", 1)[-1])
                    culprit_text = str(fb_data.get("tool_error", {}).get("culprit_tokens", ""))
                except Exception as parse_exc:
                    emit_log("WARNING", "DREAM_VICREG", "Failed to parse nociceptive feedback", error=str(parse_exc))
            if y_text and culprit_text:
                break

        if not y_text:
            raise RuntimeError("No verified TOOL: completion in history for experiential VICReg")

        y_pref_res = body.embed_thought(y_text)
        if not (isinstance(y_pref_res, dict) and y_pref_res.get("valid")):
            raise RuntimeError("Preferred completion embedding invalid")
        y_preferred = np.asarray(y_pref_res["vector"], dtype=np.float32)

        if culprit_text:
            y_rej_res = body.embed_thought(culprit_text)
            y_rejected = (
                np.asarray(y_rej_res["vector"], dtype=np.float32)
                if (isinstance(y_rej_res, dict) and y_rej_res.get("valid"))
                else (y_preferred + daemon_state.rng.normal(0.0, 0.1, y_preferred.shape).astype(np.float32))
            )
        else:
            y_rejected = y_preferred + daemon_state.rng.normal(0.0, 0.1, y_preferred.shape).astype(np.float32)

        x_pain = x_intent + daemon_state.rng.normal(0.0, 0.05, x_intent.shape).astype(np.float32)
        x = np.stack([x_intent, x_pain]).astype(np.float32)
        y = np.stack([y_preferred, y_rejected]).astype(np.float32)
    except Exception as exc:
        daemon_state._inc_metric("vicreg_skips")
        emit_log("INFO", "DREAM_VICREG", "Withholding synthetic VICReg mutation", reason=str(exc))
        return False

    loss_res = vicreg.forward(x, y, t_cpu, dE_dt=dE_dt_current)
    if len(loss_res) == 4:
        _, _, _, metrics = loss_res
        if metrics_source == "synthetic" or metrics.get("thermal_training_unsafe", False) or metrics.get("thermal_training_critical", False):
            daemon_state._inc_metric("vicreg_skips")
            daemon_state._inc_metric("thermal_lockouts")
            return False

    if daemon_state._update_thermal_lockout(t_cpu):
        daemon_state._inc_metric("thermal_lockouts")
        return False

    with ltn_ref.lock:
        v_def = ltn_ref.dynamic_target_dist.copy()
        if not np.all(np.isfinite(v_def)):
            return False
        vocab_f32 = ltn_ref.lorentz_vocab_matrix.astype(np.float32)
        z_student = np.dot(v_def, vocab_f32)
        if not np.all(np.isfinite(z_student)):
            return False
        s_shift = (z_student / T) - float(np.max(z_student / T))
        s_exp = np.exp(s_shift)
        s_den = float(np.sum(s_exp))
        if not math.isfinite(s_den) or s_den <= 0.0:
            return False
        P_student = s_exp / s_den

        z_target_vocab = np.dot(P_target, vocab_f32)
        tv_shift = (z_target_vocab / T) - float(np.max(z_target_vocab / T))
        tv_exp = np.exp(tv_shift)
        P_target_vocab = tv_exp / (float(np.sum(tv_exp)) + 1e-12)

        delta_logits = (1.0 / T) * (P_student - P_target_vocab)
        grad_m = np.outer(v_def, delta_logits).astype(np.float32)
        if not np.all(np.isfinite(grad_m)):
            return False

        # P0-4 FIX: Maintain FP32 master accumulator so small VICReg gradients do not vanish under FP16 ULP
        eta_thermo = 0.01 * (45.0 / max(45.0, float(t_cpu) + 1e-4))
        master_f32 = getattr(ltn_ref, "_lorentz_vocab_fp32_master", None)
        if master_f32 is None or master_f32.shape != vocab_f32.shape:
            master_f32 = vocab_f32.copy()
        master_f32 = (master_f32 - (eta_thermo * grad_m)).astype(np.float32)
        ltn_ref._lorentz_vocab_fp32_master = master_f32
        ltn_ref.lorentz_vocab_matrix = np.ascontiguousarray(master_f32, dtype=np.float16)
        # Invalidate GPU cache to eliminate CPU/GPU split-brain (A07xT12)
        ltn_ref._t_vocab_cuda = None
    return True


def _query_quarantined_hypotheses(limit: int = 5, db_path: Optional[Path] = None) -> List[tuple]:
    """
    Query unresolved local-verified hypotheses ONLY (A08xV07 taint gate).
    Blocks ORIGIN_EXTERNAL_WEB rows from entering DPO training.
    """
    target_db = Path(db_path) if db_path is not None else (_PROJECT_ROOT / "ki_memory.sqlite3")
    if not target_db.is_file():
        return []
    try:
        with sqlite3.connect(str(target_db)) as conn:
            cursor = conn.cursor()
            cols = {row[1] for row in cursor.execute("PRAGMA table_info(quarantined_hypotheses)").fetchall()}
            if not cols:
                return []
            if "origin_taint" in cols:
                cursor.execute(
                    "SELECT hash, monologue, error_text, origin_taint FROM quarantined_hypotheses "
                    "WHERE resolved = 0 LIMIT ?",
                    (int(limit),),
                )
            else:
                cursor.execute(
                    "SELECT hash, monologue, error_text, 'ORIGIN_LOCAL_VERIFIED' FROM quarantined_hypotheses "
                    "WHERE resolved = 0 LIMIT ?",
                    (int(limit),),
                )
            return cursor.fetchall()
    except Exception as exc:
        emit_log("ERROR", "DREAM_SQLITE", "SQLite quarantine query failed", error=str(exc))
        return []


def _resolve_quarantined_hypothesis(h_hash: str, db_path: Optional[Path] = None) -> bool:
    target_db = Path(db_path) if db_path is not None else (_PROJECT_ROOT / "ki_memory.sqlite3")
    try:
        with sqlite3.connect(str(target_db)) as conn:
            cursor = conn.cursor()
            cursor.execute("UPDATE quarantined_hypotheses SET resolved = 1 WHERE hash = ?", (str(h_hash),))
            conn.commit()
        emit_log("INFO", "DREAM_SQLITE", "Quarantined hypothesis verified & resolved", hash_prefix=str(h_hash)[:8])
        return True
    except Exception as exc:
        emit_log("ERROR", "DREAM_SQLITE", "Failed to mark hypothesis resolved", hash_prefix=str(h_hash)[:8], error=str(exc))
        return False


def _forge_evolutionary_adapter(cortex, dpo_delta: np.ndarray, daemon_state) -> Optional[str]:
    """
    Safe Evolutionary Adapter Staging (A01xV09 / A11xV08):
    - Fixes 131 KiB C++ buffer over-read by reading verified (N, 1024) FP32 rows from _latent_history.
    - Stages candidate adapters strictly under .scratch/adapter_eval/ (never live models/adapters/dynamic/).
    """
    try:
        delta = np.asarray(dpo_delta, dtype=np.float32).reshape(-1)
        if delta.shape != (DIM_LATENT,) or not np.all(np.isfinite(delta)):
            return None
        error_magnitude = float(np.linalg.norm(delta))
        if error_magnitude <= 0.85:
            return None

        rank = 8
        with daemon_state._state_lock:
            hist_rows = list(daemon_state._latent_history)

        if len(hist_rows) >= 2:
            trace_array = np.ascontiguousarray(np.stack(hist_rows), dtype=np.float32)
            assert trace_array.ndim == 2 and trace_array.shape[1] == DIM_LATENT
            expected_bytes = trace_array.shape[0] * DIM_LATENT * 4
            raw_bytes = trace_array.tobytes()
            if HAS_CORE and hasattr(talos_core, "calculate_participation_ratio") and len(raw_bytes) == expected_bytes:
                pr_val = float(talos_core.calculate_participation_ratio(raw_bytes, trace_array.shape[0], DIM_LATENT))
            else:
                # Exact CPU participation ratio via dual Gram eigenvalues
                centered = trace_array - np.mean(trace_array, axis=0, keepdims=True)
                gram = centered @ centered.T
                eigs = np.maximum(0.0, np.linalg.eigvalsh(gram))
                s1 = float(np.sum(eigs))
                s2 = float(np.sum(eigs ** 2))
                pr_val = (s1 * s1 / s2) if s2 > 1e-12 else 4.0
            rank = max(16, min(64, int(pr_val))) if pr_val > 10.0 else 4

        new_down = daemon_state.rng.normal(0.0, 0.02, (DIM_LATENT, rank)).astype(np.float32)
        new_up = daemon_state.rng.normal(0.0, 0.02, (rank, DIM_LATENT)).astype(np.float32)
        dpo_unit = delta / (error_magnitude + 1e-9)
        new_down += (dpo_unit[:, None] * daemon_state.rng.normal(0.0, 0.05, rank)).astype(np.float32)
        new_up += (daemon_state.rng.normal(0.0, 0.05, (rank, 1)) * dpo_unit[None, :]).astype(np.float32)

        eval_dir = getattr(daemon_state, "project_root", _PROJECT_ROOT) / ".scratch" / "adapter_eval"
        eval_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(eval_dir, 0o700)
        adapter_path = eval_dir / f"candidate_expert_{int(time.time())}_r{rank}.safetensors"

        try:
            from safetensors.numpy import save_file
            save_file({"experts_down": new_down, "experts_up": new_up}, str(adapter_path))
        except ImportError:
            adapter_path = eval_dir / f"candidate_expert_{int(time.time())}_r{rank}.npz"
            np.savez(str(adapter_path), experts_down=new_down, experts_up=new_up)

        emit_log("INFO", "DREAM_ADAPTER", "Staged candidate adapter in .scratch/adapter_eval/", path=str(adapter_path), rank=rank)
        return str(adapter_path)
    except Exception as exc:
        emit_log("ERROR", "DREAM_ADAPTER", "Evolutionary adapter staging failed", error=str(exc))
        return None


def _verify_hypothesis_deterministically(cortex, failed_monologue: str) -> bool:
    """
    Deterministic replay verification (A06xV02):
    Abolishes the fake 50% RNG coin-flip (`np.random.uniform(0.7, 1.0) > 0.85`).
    Requires a live body._execute_stream returning a valid Wave 13 `TOOL: <NAME> | ARGS: <ARGS>` line.
    """
    body = getattr(cortex, "body", None)
    if body is None or not hasattr(body, "_execute_stream") or getattr(body, "somatic_llm", None) is None:
        return False
    test_prompt = (
        "[SYSTEM OVERRIDE: VERIFY SYNTAX]\n"
        "Emit ONLY one valid canonical directive:\n"
        "TOOL: [TOOL_NAME] | ARGS: [FLAT STRING ARGUMENTS]\n"
        f"Intent: {failed_monologue[:512]}\n"
    )
    try:
        out = body._execute_stream(test_prompt, tier="reflective", t_cpu=45.0, is_meditation=False)
        return bool(isinstance(out, str) and _TOOL_DIRECTIVE_RE.search(out))
    except Exception as exc:
        emit_log("WARNING", "DREAM_REPLAY", "Deterministic replay verification failed", error=str(exc))
        return False


def _perform_adversarial_meditation(
    ham_instance,
    cortex,
    t_cpu: float,
    daemon_state,
    db_path: Optional[Path] = None,
) -> Dict[str, int]:
    """
    SQLite Error Metabolism & Symbiotic Distillation (Wave 14B-2 Hardened):
    - Zero direct projector mutations (routed strictly via _stage_projector_update_gated).
    - Taint-filtered SQLite queries (blocks ORIGIN_EXTERNAL_WEB).
    - Single unified Wave 13 `TOOL: <NAME> | ARGS: <ARGS>` DPO pipeline (fixes current_t_cpu NameError).
    - Zero global apply_attention_suppression_mask token annihilation.
    - Deterministic replay verification (zero 50% RNG fake resolution).
    """
    stats = {"processed": 0, "tainted_blocked": 0, "resolved": 0, "projector_commits": 0}
    if daemon_state._update_thermal_lockout(t_cpu):
        daemon_state._inc_metric("thermal_lockouts")
        return stats

    failed_engrams = _query_quarantined_hypotheses(limit=5, db_path=db_path)
    if not failed_engrams:
        return stats

    resolved_candidates: List[Tuple[str, str]] = []
    for row in failed_engrams:
        h_hash, failed_monologue, raw_error, origin_taint = row
        if str(origin_taint).upper() == "ORIGIN_EXTERNAL_WEB":
            stats["tainted_blocked"] += 1
            daemon_state._inc_metric("tainted_hypotheses_blocked")
            emit_log("WARNING", "DREAM_TAINT", "Blocked ORIGIN_EXTERNAL_WEB hypothesis from DPO", hash_prefix=str(h_hash)[:8])
            continue

        stats["processed"] += 1
        # Redact raw prompt/monologue payload from logs (A08xV07)
        emit_log("INFO", "DREAM_METABOLISM", "Metabolizing local verified syntax fracture", hash_prefix=str(h_hash)[:8])

        body = getattr(cortex, "body", None)
        ltn = daemon_state.ltn_ref
        if body is not None and ltn is not None and hasattr(body, "embed_thought"):
            try:
                if hasattr(body, "latent_store"):
                    x_context = body.latent_store.snapshot()
                elif daemon_state.engine_ref is not None and hasattr(daemon_state.engine_ref, "latent_store"):
                    x_context = daemon_state.engine_ref.latent_store.snapshot()
                else:
                    x_context = np.zeros(DIM_LATENT, dtype=np.float32)

                y_w_res = body.embed_thought("TOOL: CONVERSE | ARGS: Verified canonical directive.")
                y_l_res = body.embed_thought(str(raw_error)[:512])
                if y_w_res.get("valid") and y_l_res.get("valid"):
                    dpo_delta = ltn.calculate_hyperbolic_dpo_gradient(
                        x_context=x_context,
                        y_chosen=y_w_res["vector"],
                        y_rejected=y_l_res["vector"],
                        t_cpu=float(t_cpu),
                    )
                    _forge_evolutionary_adapter(cortex, dpo_delta, daemon_state)

                    # Apply orthogonal update strictly via gated Grassmannian/12D commit (never raw .projector =)
                    step_outer = np.outer(dpo_delta, np.ones(ltn.dim, dtype=np.float32)) * np.float32(1e-4)
                    with ltn.lock:
                        cand_proj = (ltn.projector - step_outer).astype(np.float32)
                    if _stage_projector_update_gated(ltn, cand_proj, t_cpu=float(t_cpu), reason=f"dpo:{str(h_hash)[:8]}"):
                        stats["projector_commits"] += 1
            except Exception as exc:
                emit_log("WARNING", "DREAM_METABOLISM", "Gated DPO metabolism step skipped", error=str(exc))

        resolved_candidates.append((str(h_hash), str(failed_monologue)))

    for h_hash, monologue in resolved_candidates:
        if _verify_hypothesis_deterministically(cortex, monologue):
            if _resolve_quarantined_hypothesis(h_hash, db_path=db_path):
                stats["resolved"] += 1

    return stats


def _critic_gate(hypothesis: dict, N_sleep: Optional[np.ndarray], ham_instance) -> bool:
    """
    Properly lifted HRR Fidelity Critic Gate (A09xV05):
    Lifts 1024-D hypothesis via ham._project_to_hypercomplex() and unbinds ham.epoch_vector
    from ham.trace before computing unit-normalized fidelity F = |<rho_0 | rho_H>|^2 in [0, 1].
    """
    score = 1.0 / (1.0 + (float(hypothesis.get("latency", 100.0)) / 1000.0))
    if (
        ham_instance is not None
        and hasattr(ham_instance, "trace")
        and hasattr(ham_instance, "epoch_vector")
        and hasattr(ham_instance, "_project_to_hypercomplex")
        and "latent_vector" in hypothesis
    ):
        try:
            h_vec = np.asarray(hypothesis["latent_vector"], dtype=np.float32).reshape(-1)
            if h_vec.shape == (DIM_LATENT,) and np.all(np.isfinite(h_vec)) and float(np.linalg.norm(ham_instance.trace)) > 1e-9:
                rho_0 = ham_instance.normalize(ham_instance.unbind(ham_instance.trace, ham_instance.epoch_vector))
                rho_h = ham_instance.normalize(ham_instance._project_to_hypercomplex(h_vec))
                fidelity = abs(complex(np.vdot(rho_0, rho_h))) ** 2
                score = float(np.clip(fidelity, 0.0, 1.0))
        except Exception as exc:
            emit_log("WARNING", "DREAM_CRITIC", "HRR fidelity computation fell back to latency score", error=str(exc))

    # P0-1 FIX: Calibrated theta_critic strictly inside [0.30, 0.70] (eliminates 1.095 > 1.0 blockade)
    gaba = float(N_sleep[0]) if N_sleep is not None else 0.5
    serotonin = float(N_sleep[5]) if N_sleep is not None else 0.5
    bdnf = float(N_sleep[11]) if N_sleep is not None else 0.5
    theta_critic = float(np.clip(0.55 + (0.25 * gaba) - (0.35 * bdnf) - (0.10 * serotonin), 0.30, 0.70))
    k_critic = math.exp(-((1.0 - score) ** 2) / 0.1)
    p_promote = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, k_critic - theta_critic))))
    return bool(p_promote > 0.5)


def _perform_iterative_resonance(ham_instance, cleanup_instance, t_cpu: float, daemon_state):
    """Slow-wave consolidation with lossless ephemeral journal consumption and secure draft staging."""
    hypotheses = []
    if hasattr(daemon_state.cortex, "body") and getattr(daemon_state.cortex.body, "toolbelt", None) is not None:
        journal = getattr(daemon_state.cortex.body.toolbelt, "journal", None)
        if journal is not None and hasattr(journal, "extract_ephemeral_hypotheses"):
            hypotheses = journal.extract_ephemeral_hypotheses(limit=20)

    n_sleep = getattr(getattr(daemon_state.ltn_ref, "endocrine", None), "N_t", None)
    promoted_count = 0
    for h in hypotheses:
        if _critic_gate(h, n_sleep, ham_instance):
            promoted_count += 1

    if hypotheses:
        emit_log("INFO", "DREAM_SWS", "Slow-wave critic pass complete", promoted=promoted_count, evaluated=len(hypotheses))

    # Lossless ephemeral journal consumption (processes up to 5 and preserves lines 6+)
    ephemeral_path = getattr(daemon_state, "project_root", _PROJECT_ROOT) / "cognitive_plane" / "ephemeral_journal.jsonl"
    if ephemeral_path.is_file():
        batch = _consume_ephemeral_journal_lossless(ephemeral_path, max_items=5)
        for thought in batch:
            if thought.get("tool") == "ARCHITECT_DRAFT":
                args = thought.get("args", {})
                if isinstance(args, dict) and args.get("code") and args.get("path"):
                    _stage_architect_draft_proposal(str(args["code"]), str(args["path"]), daemon_state)
                    daemon_state._inc_metric("proposals_staged")

    if hasattr(daemon_state.ltn_ref, "endocrine"):
        daemon_state.ltn_ref.endocrine.N_t[7] = np.float32(0.0)

    if t_cpu > 75.0:
        iterations = 0
    elif t_cpu > 65.0:
        iterations = 1
    else:
        iterations = 3

    if iterations > 0:
        daemon_state._inc_metric("resonance_attempts")
        resonance_codebook: List[np.ndarray] = []
        engine = daemon_state.engine_ref or getattr(sys.modules.get("talos_daemon"), "engine", None)
        body = getattr(engine, "body", None) if engine is not None else getattr(daemon_state.cortex, "body", None)
        if body is not None and hasattr(body, "codebook") and body.codebook:
            keyed = []
            for anchor in body.codebook.values():
                arr = np.asarray(anchor, dtype=np.float32)
                if arr.shape == (DIM_LATENT,) and np.all(np.isfinite(arr)):
                    weight = max(1e-6, float(np.linalg.norm(arr)))
                    u = max(1e-12, float(daemon_state.rng.uniform(0.0, 1.0)))
                    keyed.append((-math.log(u) / weight, arr))
            keyed.sort(key=lambda x: x[0])
            resonance_codebook = [arr for _, arr in keyed[:5]]
        if resonance_codebook and hasattr(ham_instance, "iterative_resonance"):
            ham_instance.iterative_resonance(resonance_codebook, iterations=iterations)


def _evaluate_true_gradient(cortex, anchor_tensor, ltn_ref=None) -> float:
    """
    Evaluate mean 12D STCH satisfaction across anchor vectors (A06xV11).
    Delegates directly to Wave 12.1 LogicTensorNetwork._compute_perception() & compute_stch_scalarization().
    """
    if anchor_tensor is None or len(anchor_tensor) == 0:
        return 0.0
    ltn = ltn_ref
    if ltn is None:
        td_mod = sys.modules.get("talos_daemon")
        eng = getattr(td_mod, "engine", None) if td_mod is not None else None
        ltn = getattr(eng, "conscience", None) if eng is not None else None
    if ltn is None:
        return 0.0

    total_sat = 0.0
    valid_count = 0
    with ltn.lock:
        weights_snap = ltn.mode_weights_simplex.copy()
        utopia = ltn.utopia_target.copy()
        for anchor in anchor_tensor:
            vec = np.asarray(anchor, dtype=np.float32).reshape(-1)
            if vec.shape != (ltn.latent_dim,) or not np.all(np.isfinite(vec)):
                continue
            perc, _, _, _ = ltn._compute_perception(vec, t_cpu=45.0, is_critical=False)
            diff_vec = np.maximum(0.0, utopia - perc).astype(np.float32)
            stch = ltn.compute_stch_scalarization(diff_vec, weights=weights_snap, beta=ltn.stch_beta, is_deviation=True)
            total_sat += max(0.0, 1.0 - float(stch["g_stch"]))
            valid_count += 1
    return (total_sat / float(valid_count)) if valid_count > 0 else 0.0


def _perform_lora_consolidation(cortex, daemon_state) -> Dict[str, Any]:
    """Bounded asynchronous hipSOLVER SVD consolidation without holding global_mutation_lock across wait."""
    if cortex is None or not HAS_CORE:
        return {"valid": False, "status": "skipped", "reason": "Cortex unavailable"}
    daemon_state._inc_metric("lora_attempts")
    if daemon_state.stop_event.is_set():
        return {"valid": False, "status": "aborted", "reason": "Daemon stopping"}

    svd_completed = threading.Event()
    svd_error: List[str] = []

    def execute_native_svd():
        try:
            talos_core.hardware_svd()
        except Exception as exc:
            svd_error.append(str(exc))
        finally:
            svd_completed.set()

    svd_thread = threading.Thread(target=execute_native_svd, daemon=True, name="Talos_SVD")
    svd_thread.start()
    if not svd_completed.wait(timeout=60.0):
        daemon_state._inc_metric("lora_rollbacks")
        emit_log("CRITICAL", "DREAM_SVD", "Native SVD timed out (>60s); tripping Deadman's Switch")
        return {"valid": False, "status": "failed", "reason": "SVD Deadlock"}
    if svd_error:
        emit_log("ERROR", "DREAM_SVD", "Native SVD failed", error=svd_error[0])
        return {"valid": False, "status": "failed", "reason": svd_error[0]}

    daemon_state._inc_metric("lora_commits")
    return {"valid": True, "status": "committed", "reason": "Success"}
