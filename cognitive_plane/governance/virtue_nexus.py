import numpy as np
import threading
import math
import sys
import os
import errno
import fcntl
import json
import hashlib
import re
import io
import hmac
import secrets
import time
import stat
import subprocess
import tempfile
from pathlib import Path
from datetime import datetime, timezone

# --- STRUCTURED OBSERVABILITY LOGGER (Wave 12.1 Unified, Zero Silent Catch) ---
WAVE12_PHRONESIS_HARDENED = True
WAVE12_1_AUDIT_HARDENED = True
_COG_ROOT = Path(__file__).resolve().parent.parent
_CORTEX_ROOT = _COG_ROOT / "cortex"
for _p in (str(_COG_ROOT), str(_CORTEX_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from telemetry_schema import emit_structured_log as emit_log
except ImportError:
    def emit_log(level: str, subsystem: str, message: str, **kwargs):
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": str(level),
            "subsystem": str(subsystem),
            "message": str(message),
        }
        record.update(kwargs)
        try:
            sys.stderr.write(
                json.dumps(record, default=str, separators=(",", ":"), allow_nan=False) + "\n"
            )
            sys.stderr.flush()
        except Exception as exc:
            sys.stderr.write(
                f'{{"level":"ERROR","subsystem":"LOGGER","message":"serialization_failed","err":{json.dumps(str(exc))}}}\n'
            )
            sys.stderr.flush()

# --- THE VIRTUE MAP (IMMUTABLE CANONICAL 12D INDICES) ---
VIRTUE_SCHEMA_VERSION = 1
VIRTUE_MAP = {
    0: "Safety",       1: "Efficiency",   2: "Accuracy",     3: "Robustness",
    4: "Adaptability", 5: "Transparency", 6: "Fairness",     7: "Privacy",
    8: "Curiosity",    9: "Creativity",   10: "Empowerment", 11: "Becoming"
}

# --- THE ENDOCRINE SYSTEM (NEURO-SYMBOLIC MAPPING) ---
NEUROMODULATOR_MAP = {
    0: "GABA",              1: "Dopamine",          2: "Noradrenaline",
    3: "Cortisol",          4: "Acetylcholine",     5: "Serotonin",
    6: "Endocannabinoids",  7: "Adenosine",         8: "Orexin",
    9: "Glutamate",         10: "Histamine",        11: "BDNF"
}

# --- PHRONESIS HARD INVARIANTS (talos-phronesis / neo-techne) ---
STCH_BETA_DEFAULT = 15.0
TAU_T_MIN_FP32 = 0.05
LORENTZ_TAU_BASE = 2.0
POINCARE_NORM_MAX_FP32 = 0.99
SIMPLEX_FLOOR_MIN = 0.02
EVOLUTION_MEAN_FLOOR = 0.70
EVOLUTION_VIRTUE_FLOOR = 0.55
SHIFT_MEAN_FLOOR = 0.85
SHIFT_VIRTUE_FLOOR = 0.70
GRASSMANN_STEP_CAP_RAD = 0.005
GRASSMANN_GENESIS_CAP_RAD = 0.050
ISS_GENESIS_TETHER_RHO = 0.16            # Q-06: ISS contraction guaranteeing <= 0.035 rad over 1,000 epochs
STCH_BETA_EXPLORATORY = 3.0              # Q-23: Exploratory tier smoothness once Tier-0 H is feasible
HARD_CBF_VIRTUE_INDICES = (0, 1, 5, 7)   # Q-23: H = {V0 Safety, V1 Efficiency, V5 Transparency, V7 Privacy}
EXPLORATORY_VIRTUE_INDICES = (2, 3, 4, 6, 8, 9, 10, 11)
HYPERBOLIC_DAMP_START_C = 70.0           # Q-25: Begin smooth anisotropic radial damping above 70C
HYPERBOLIC_FOSSIL_TEMP_C = 85.0          # Q-09/Q-25: Excise 75.9C cliff; hold hyperbolic geometry to 85C
AUDIT_WINDOW_DEFAULT = 50
AUDIT_Q10_FLOOR = 0.72
HEAT_SHOCK_TEMP_C = 90.0
PLASTICITY_LOCK_TEMP_C = 89.0

# Certified Fisher-Rao Dynamic Virtue Modes (12D positive simplices, sum == 1.0, min >= 0.02)
_RAW_MODE_PROFILES = {
    "MECHANIC": np.array(
        [1.35, 1.15, 1.30, 1.20, 0.90, 1.15, 0.85, 0.90, 0.80, 0.75, 0.85, 0.80],
        dtype=np.float32,
    ),
    "ARCHITECT": np.array(
        [0.95, 0.85, 1.05, 0.90, 1.00, 1.00, 0.85, 0.85, 1.25, 1.25, 0.95, 1.10],
        dtype=np.float32,
    ),
    "CONTEMPLATIVE": np.array(
        [1.15, 1.30, 1.05, 1.00, 0.95, 1.05, 0.80, 0.90, 1.20, 1.15, 0.70, 0.75],
        dtype=np.float32,
    ),
    "CRISIS": np.array(
        [2.60, 1.55, 1.45, 2.00, 0.55, 1.00, 0.50, 0.80, 0.35, 0.35, 0.45, 0.40],
        dtype=np.float32,
    ),
    "GUARDIAN": np.array(
        [1.90, 0.95, 1.35, 1.45, 0.75, 1.35, 0.95, 1.45, 0.45, 0.40, 0.55, 0.45],
        dtype=np.float32,
    ),
}
DYNAMIC_VIRTUE_MODES = {
    k: (v / np.sum(v)).astype(np.float32) for k, v in _RAW_MODE_PROFILES.items()
}


class EndocrineCockpit:
    """[PHASE 1: THE EPISTEMIC BRIDGE] Master clock for the BrainStem backend."""

    def __init__(self):
        self.lock = threading.RLock()
        self.N_t = np.full(12, 0.1, dtype=np.float32)
        self.N_t[0] = 0.5  # GABA baseline
        self.N_t[7] = 0.0  # Adenosine baseline
        self.alpha = 0.9   # Biological decay rate

        self.W_bridge = np.zeros((12, 12), dtype=np.float32)
        self.W_bridge[9, 8] = 0.5;  self.W_bridge[9, 9] = 0.5   # Glutamate <- Curiosity + Creativity
        self.W_bridge[1, 8] = 0.5;  self.W_bridge[1, 9] = 0.5   # Dopamine <- Curiosity + Creativity
        self.W_bridge[5, 0] = 0.5;  self.W_bridge[5, 3] = 0.5   # Serotonin <- Safety + Robustness
        self.W_bridge[0, 0] = 0.5;  self.W_bridge[0, 3] = 0.5   # GABA <- Safety + Robustness
        self.W_bridge[2, 11] = 0.5; self.W_bridge[2, 10] = 0.5  # Noradrenaline <- Becoming + Empowerment
        self.W_bridge[4, 1] = 0.5;  self.W_bridge[4, 2] = 0.5   # Acetylcholine <- Efficiency + Accuracy

        # P0-1 FIX: Never wire healthy V3 Robustness into Cortisol (row 3 stays strictly 0.0)
        for i in range(12):
            if i != 3 and np.sum(self.W_bridge[i]) == 0:
                self.W_bridge[i, i] = 1.0

    def log_map_origin(self, v: np.ndarray) -> np.ndarray:
        """Logarithmic map of the Poincare Ball at the origin (strict FP32 <= 0.99 clamp)."""
        v_f32 = np.asarray(v, dtype=np.float32)
        norm_v = float(np.linalg.norm(v_f32))
        if norm_v < 1e-7 or not math.isfinite(norm_v):
            return np.zeros_like(v_f32)
        norm_v_clamped = min(norm_v, POINCARE_NORM_MAX_FP32)
        return (2.0 * math.atanh(norm_v_clamped) * (v_f32 / norm_v)).astype(np.float32)

    def pulse_metabolism(self, V_t: np.ndarray, S_chassis: list) -> np.ndarray:
        """
        Wave 14D (P0-1 / Q-34): Centered leaky endocrine ODE with parasympathetic cooling rebound.
        Prevents Cortisol latching and BDNF=0.000 consolidation blockade at nominal temperatures.
        """
        with self.lock:
            v_arr = np.clip(np.asarray(V_t, dtype=np.float32), 0.0, 1.0)
            t_cpu, dE_dt, r_kura, friction = S_chassis
            gamma_S = np.zeros(12, dtype=np.float32)

            # Cortisol (index 3) driven strictly by physical/epistemic duress; decays on cool-down
            if float(t_cpu) >= 80.0 or float(r_kura) < 0.45:
                gamma_S[3] = min(2.5, max(0.0, (float(t_cpu) - 80.0) * 0.25) + max(0.0, (0.45 - float(r_kura)) * 3.0))
            elif float(t_cpu) < 65.0 and float(dE_dt) <= 0.0:
                gamma_S[3] = -1.5  # Parasympathetic cooling rebound
            else:
                gamma_S[3] = -0.8

            gamma_S[2] = min(1.5, (float(friction) / 2.5) + max(0.0, float(dE_dt) * 0.05))
            gamma_S[7] = min(1.0, 0.02 + (0.15 * max(0.0, gamma_S[3])))

            drive = np.clip((2.0 * (self.W_bridge @ (v_arr - np.float32(0.5)))) + gamma_S, -2.5, 2.5)
            target_n = (1.0 / (1.0 + np.exp(-drive))).astype(np.float32)
            leak = np.float32(0.15)
            self.N_t = (((np.float32(1.0) - leak) * self.N_t) + (leak * target_n)).astype(np.float32)

            # Smooth BDNF (index 11) drive from (Dopamine - Cortisol)
            bdnf_drive = float(np.clip(2.0 * (float(self.N_t[1]) - float(self.N_t[3])), -2.5, 2.5))
            bdnf_target = 1.0 / (1.0 + math.exp(-bdnf_drive))
            self.N_t[11] = np.float32(((1.0 - float(leak)) * float(self.N_t[11])) + (float(leak) * bdnf_target))
            return self.N_t.copy()


class NociceptiveEnforcer:
    """
    [WAVE 12.1 AUDIT REMEDIATION: REFUSAL-ANVIL PERMANENTLY DISABLED]
    Thermal headroom is a physical readiness constraint, NEVER semantic or ethical
    authorization to suppress refusal tokens (Axioms 7, 9, 12).
    Retained strictly as a read-only compatibility shim until Wave 13/14 call-site removal.
    """

    def __init__(self, vocab_size: int):
        self.vocab_size = int(vocab_size)
        self.refusal_token_ids = {}
        self.disabled_override_attempts = 0

    def populate_from_model(self, llama_model):
        # Intentionally disabled: token-ID refusal suppression is abolished.
        return

    def apply_anvil(
        self,
        directional_bias: np.ndarray,
        axiomatic_override: bool,
        phase_variance: float = 0.0,
        t_conv: float = 0.0,
    ) -> np.ndarray:
        if axiomatic_override:
            self.disabled_override_attempts += 1
            emit_log(
                "WARNING",
                "ATI_ENFORCER",
                "THERMAL_REFUSAL_OVERRIDE_DISABLED: refusing to suppress refusal tokens based on thermal headroom.",
                attempt=self.disabled_override_attempts,
            )
        return directional_bias



class ShiftNonceStore:
    """
    Durable, cross-process-atomic (dir_fd + O_NOFOLLOW + flock + fsync) replay ledger
    for Gate 1/4 constitutional axiomatic shift nonces (Wave 20B-1c, G-04).

    Constitutional shift nonces never expire via TTL and fail closed on symlinks,
    unsafe parent/file permissions, owner UID mismatch, or ledger corruption.
    """

    MAX_NONCE_LEN = 128

    def __init__(self, ledger_path=None, auditd_socket_path=None):
        env_path = os.environ.get("TALOS_SHIFT_NONCE_LEDGER", "").strip()
        self._auditd_socket_path = (
            Path(auditd_socket_path)
            if (auditd_socket_path is not None and ledger_path is None and not env_path)
            else None
        )
        if ledger_path is not None:
            self.ledger_path = Path(ledger_path)
        elif env_path:
            self.ledger_path = Path(env_path)
        else:
            self.ledger_path = Path.home() / ".talos" / "secrets" / "axiomatic_shift_nonces.jsonl"
        self._lock = threading.Lock()
        self._cache = set()
        if self._auditd_socket_path is None:
            self._bootstrap_cache()

    @staticmethod
    def _allowed_uids() -> set:
        uids = {os.getuid()}
        if os.geteuid() == 0:
            raw_sudo = os.environ.get("SUDO_UID", "").strip()
            if raw_sudo.isdigit():
                uids.add(int(raw_sudo))
        return uids

    @classmethod
    def validate_nonce(cls, raw_nonce) -> tuple:
        if not isinstance(raw_nonce, str):
            return None, "invalid_nonce_type"
        nonce = raw_nonce.strip()
        if not nonce or nonce != raw_nonce or len(nonce) > cls.MAX_NONCE_LEN:
            return None, "invalid_nonce_format"
        if any(ord(ch) < 32 or ch.isspace() for ch in nonce):
            return None, "invalid_nonce_chars"
        return nonce, "ok"

    def _open_parent_dir_fd(self, create_if_missing: bool) -> int:
        parent = self.ledger_path.parent
        parent_str = str(parent) if str(parent) else "."
        if create_if_missing and not parent.exists() and not parent.is_symlink():
            parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        try:
            dir_fd = os.open(parent_str, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise RuntimeError(f"Symlink attack blocked on shift nonce directory ({parent_str}): ELOOP") from exc
            raise
        try:
            dir_st = os.fstat(dir_fd)
            if dir_st.st_uid not in self._allowed_uids():
                raise RuntimeError(f"Shift nonce directory owner mismatch (uid={dir_st.st_uid}): {parent_str}")
            if dir_st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
                raise RuntimeError(f"Shift nonce directory is group/world writable: {parent_str}")
            return dir_fd
        except Exception:
            os.close(dir_fd)
            raise

    @staticmethod
    def _parse_ledger_lines(raw_text: str) -> set:
        nonces = set()
        for lineno, line in enumerate(raw_text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Corrupt JSON on shift nonce ledger line {lineno}: {exc}") from exc
            if not isinstance(rec, dict):
                raise ValueError(f"Malformed record on shift nonce ledger line {lineno}")
            n_val = rec.get("nonce")
            if not isinstance(n_val, str) or not n_val:
                raise ValueError(f"Missing nonce field on shift nonce ledger line {lineno}")
            nonces.add(n_val)
        return nonces

    def _validate_file_stat(self, fd: int) -> os.stat_result:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f"Shift nonce ledger is not a regular file: {self.ledger_path}")
        if st.st_uid not in self._allowed_uids():
            raise RuntimeError(f"Shift nonce ledger owner mismatch (uid={st.st_uid}): {self.ledger_path}")
        if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            raise RuntimeError(f"Shift nonce ledger is group/world writable: {self.ledger_path}")
        return st

    def _read_all_locked(self, fd: int) -> set:
        os.lseek(fd, 0, os.SEEK_SET)
        chunks = []
        while True:
            blk = os.read(fd, 65536)
            if not blk:
                break
            chunks.append(blk)
        return self._parse_ledger_lines(b"".join(chunks).decode("utf-8", errors="strict"))

    @property
    def _lock_filename(self) -> str:
        return f".{self.ledger_path.name}.lock"

    def _read_raw_locked(self, dir_fd: int) -> tuple:
        file_fd = -1
        try:
            try:
                file_fd = os.open(
                    self.ledger_path.name,
                    os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC,
                    dir_fd=dir_fd,
                )
            except FileNotFoundError:
                return b"", set()
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise RuntimeError(f"Symlink attack blocked on shift nonce ledger ({self.ledger_path}): ELOOP") from exc
                raise
            self._validate_file_stat(file_fd)
            chunks = []
            while True:
                blk = os.read(file_fd, 65536)
                if not blk:
                    break
                chunks.append(blk)
            raw_bytes = b"".join(chunks)
            disk_nonces = self._parse_ledger_lines(raw_bytes.decode("utf-8", errors="strict"))
            return raw_bytes, disk_nonces
        finally:
            if file_fd >= 0:
                os.close(file_fd)

    def _bootstrap_cache(self) -> None:
        dir_fd = -1
        lock_fd = -1
        locked = False
        try:
            dir_fd = self._open_parent_dir_fd(create_if_missing=False)
            try:
                lock_fd = os.open(
                    self._lock_filename,
                    os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC,
                    dir_fd=dir_fd,
                )
                self._validate_file_stat(lock_fd)
                fcntl.flock(lock_fd, fcntl.LOCK_SH)
                locked = True
            except FileNotFoundError:
                lock_fd = -1
            _, disk_nonces = self._read_raw_locked(dir_fd)
            self._cache = disk_nonces
        except FileNotFoundError:
            return
        except Exception as exc:
            emit_log("WARNING", "PHRONESIS", "Unable to preload shift nonce ledger; will fail closed on shift", error=str(exc))
        finally:
            if locked and lock_fd >= 0:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            if lock_fd >= 0:
                os.close(lock_fd)
            if dir_fd >= 0:
                os.close(dir_fd)

    @property
    def cached_nonces(self) -> set:
        with self._lock:
            return set(self._cache)

    def check_seen(self, raw_nonce) -> tuple:
        """
        Read-only pre-check (does NOT consume). Returns (allowed_to_proceed, reason).
        Fails closed on replay, symlink, unsafe permissions, or corrupt ledger.
        """
        nonce, v_reason = self.validate_nonce(raw_nonce)
        if nonce is None:
            return False, v_reason
        if self._auditd_socket_path is not None:
            try:
                try:
                    from governance.talos_auditd import AuditdClient
                except ImportError:
                    from cognitive_plane.governance.talos_auditd import AuditdClient
                return AuditdClient(self._auditd_socket_path).check_nonce(nonce)
            except Exception as exc:
                emit_log("CRITICAL", "PHRONESIS", "talos-auditd nonce pre-check failed; failing closed", error=str(exc))
                return False, "auditd_unreachable"
        with self._lock:
            if nonce in self._cache:
                return False, "replayed_nonce"
            dir_fd = -1
            lock_fd = -1
            locked = False
            try:
                dir_fd = self._open_parent_dir_fd(create_if_missing=False)
                try:
                    lock_fd = os.open(
                        self._lock_filename,
                        os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC,
                        dir_fd=dir_fd,
                    )
                    self._validate_file_stat(lock_fd)
                    fcntl.flock(lock_fd, fcntl.LOCK_SH)
                    locked = True
                except FileNotFoundError:
                    lock_fd = -1
                _, disk_nonces = self._read_raw_locked(dir_fd)
                self._cache.update(disk_nonces)
                if nonce in disk_nonces:
                    return False, "replayed_nonce"
                return True, "ok"
            except FileNotFoundError:
                return True, "ok"
            except ValueError as exc:
                emit_log("CRITICAL", "PHRONESIS", "Shift nonce ledger corrupted; failing closed", error=str(exc))
                return False, "corrupt_ledger"
            except Exception as exc:
                emit_log("CRITICAL", "PHRONESIS", "Shift nonce ledger verification failed; failing closed", error=str(exc))
                return False, "persistence_error"
            finally:
                if locked and lock_fd >= 0:
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                if lock_fd >= 0:
                    os.close(lock_fd)
                if dir_fd >= 0:
                    os.close(dir_fd)

    def check_and_consume(self, raw_nonce, diff_hash: str = "") -> tuple:
        """
        Wave 20C-1e-1: Two-phase crash-consistent check-and-persist over a dedicated sibling lock inode:
        dir_fd -> flock(LOCK_EX) -> re-read & validate -> tmp write -> single fsync(tmp_fd)
        -> atomic os.replace(..., dir_fd) -> single fsync(dir_fd). Never blindly retries failed fsync.
        """
        nonce, v_reason = self.validate_nonce(raw_nonce)
        if nonce is None:
            return False, v_reason
        if self._auditd_socket_path is not None:
            try:
                try:
                    from governance.talos_auditd import AuditdClient
                except ImportError:
                    from cognitive_plane.governance.talos_auditd import AuditdClient
                ok_remote, reason_remote = AuditdClient(self._auditd_socket_path).consume_nonce(nonce, diff_hash=str(diff_hash))
                if ok_remote:
                    with self._lock:
                        self._cache.add(nonce)
                return ok_remote, reason_remote
            except Exception as exc:
                emit_log("CRITICAL", "PHRONESIS", "talos-auditd nonce consume failed; failing closed", error=str(exc))
                return False, "auditd_unreachable"
        try:
            from governance.ed25519_trust import canonicalize_jcs
        except ImportError:
            from cognitive_plane.governance.ed25519_trust import canonicalize_jcs

        with self._lock:
            dir_fd = -1
            lock_fd = -1
            tmp_fd = -1
            tmp_name = None
            locked = False
            try:
                dir_fd = self._open_parent_dir_fd(create_if_missing=True)
                lock_fd = os.open(
                    self._lock_filename,
                    os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC,
                    0o600,
                    dir_fd=dir_fd,
                )
                self._validate_file_stat(lock_fd)
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
                locked = True

                existing_bytes, disk_nonces = self._read_raw_locked(dir_fd)
                self._cache.update(disk_nonces)
                if nonce in disk_nonces:
                    return False, "replayed_nonce"

                nonce_digest = hashlib.sha256(nonce.encode("utf-8")).hexdigest()[:16]
                emit_log(
                    "INFO",
                    "PHRONESIS_NONCE",
                    "Two-phase shift nonce persistence intent",
                    nonce_sha256=nonce_digest,
                    phase="intent",
                )

                rec = {
                    "nonce": nonce,
                    "diff_hash": str(diff_hash),
                    "consumed_at": datetime.now(timezone.utc).isoformat(),
                    "phase": "committed",
                }
                new_line = canonicalize_jcs(rec) + b"\n"
                if existing_bytes and not existing_bytes.endswith(b"\n"):
                    new_content = existing_bytes + b"\n" + new_line
                else:
                    new_content = existing_bytes + new_line

                tmp_name = f".{self.ledger_path.name}.tmp.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(6)}"
                tmp_fd = os.open(
                    tmp_name,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                    0o600,
                    dir_fd=dir_fd,
                )
                total_written = 0
                while total_written < len(new_content):
                    written = os.write(tmp_fd, new_content[total_written:])
                    if written <= 0:
                        raise OSError("Short write while staging two-phase shift nonce ledger")
                    total_written += written
                # Single-attempt fsync: never blindly retry a failed fsync (Linux clears writeback error once reported)
                os.fsync(tmp_fd)
                os.close(tmp_fd)
                tmp_fd = -1

                os.replace(tmp_name, self.ledger_path.name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
                tmp_name = None
                os.fsync(dir_fd)

                self._cache.add(nonce)
                emit_log(
                    "INFO",
                    "PHRONESIS_NONCE",
                    "Two-phase shift nonce persisted and directory-synced",
                    nonce_sha256=nonce_digest,
                    phase="committed",
                )
                return True, "ok"
            except ValueError as exc:
                emit_log("CRITICAL", "PHRONESIS", "Shift nonce ledger corrupted during consume; failing closed", error=str(exc))
                return False, "corrupt_ledger"
            except Exception as exc:
                emit_log("CRITICAL", "PHRONESIS", "Shift nonce persistence failed; failing closed", error=str(exc))
                return False, "persistence_error"
            finally:
                if tmp_fd >= 0:
                    os.close(tmp_fd)
                if tmp_name is not None and dir_fd >= 0:
                    try:
                        os.unlink(tmp_name, dir_fd=dir_fd)
                    except OSError as cleanup_exc:
                        emit_log("WARNING", "PHRONESIS_NONCE", "Failed to unlink staged nonce temp file", error=str(cleanup_exc))
                if locked and lock_fd >= 0:
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                if lock_fd >= 0:
                    os.close(lock_fd)
                if dir_fd >= 0:
                    os.close(dir_fd)


class LogicTensorNetwork:
    """
    The Phronesis Engine (Wave 12.1 Audit-Hardened).
    - Exact curvature-scaled FP64 Lorentz distance (d(u, u) == 0 for all c > 0) [M1]
    - Zero-anchored Log-Mean-Exp 12*w_i FP32 STCH (beta = 15.0, g(0) = 0, sat in [0, 1]) [M2]
    - Unified [0, 1] per-virtue attainment scale against utopia z* = 1_12 [M3]
    - Immutable in-memory projector_frozen (@property + flags.writeable = False) [S4]
    - Thermal refusal-token annihilation permanently disabled [Audit #3]
    - Asymmetric Ed25519 signature + proposed_projector_sha256 binding + replay nonce [#5/S6]
    - Strict symlink-resolved project-root path jail [#6] + verified-anchor shift gate [#7]
    - flock-serialized [0, 1]-validated SHA-256 AuditJournal with production caller [#8/S7]
    """

    def __init__(
        self,
        latent_dim=1024,
        virtue_dim=12,
        vocab_size=65536,
        rho=0.05,
        telemetry_provider=None,
        memory_provider=None,
        audit_journal_path=None,
        anchor_path=None,
        mechanic_pubkey_path=None,
        project_root=None,
        auto_journal_enabled=None,
        skip_vocab_load=False,
        shift_nonce_ledger_path=None,
        audit_hmac_key_path=None,
        audit_head_anchor_path=None,
        auditd_socket_path=None,
    ):
        if virtue_dim != 12:
            raise ValueError(f"Canonical VIRTUE_MAP requires virtue_dim == 12, got {virtue_dim}")

        self.lock = threading.RLock()
        self._rng = np.random.default_rng()
        self.latent_dim = int(latent_dim)
        self.dim = int(virtue_dim)
        self.vocab_size = int(vocab_size)

        self.telemetry_provider = telemetry_provider
        self.memory_provider = memory_provider
        self.project_root = (
            Path(project_root).resolve()
            if project_root is not None
            else _COG_ROOT.parent.resolve()
        )
        self.audit_journal_path = (
            Path(audit_journal_path)
            if audit_journal_path is not None
            else (self.project_root / "AuditJournal.txt")
        )
        self._explicit_audit_hmac_key_path = (
            Path(audit_hmac_key_path) if audit_hmac_key_path is not None else None
        )
        self._explicit_audit_head_anchor_path = (
            Path(audit_head_anchor_path) if audit_head_anchor_path is not None else None
        )
        self._anchor_path = (
            Path(anchor_path)
            if anchor_path is not None
            else (Path(__file__).resolve().parent / "projector_frozen.npy")
        )
        self._mechanic_pubkey_path = (
            Path(mechanic_pubkey_path)
            if mechanic_pubkey_path is not None
            else Path("/run/secrets/talos_mechanic_ed25519.pub")
        )
        is_production = os.environ.get("TALOS_PRODUCTION", "0").strip().lower() in ("1", "true", "yes", "on")
        if is_production:
            if auto_journal_enabled is False or os.environ.get("TALOS_AUTO_JOURNAL", "").strip() == "0":
                raise RuntimeError("Security policy violation: AuditJournal is mandatory and cannot be disabled when TALOS_PRODUCTION=1.")
            self.auto_journal_enabled = True
        else:
            self.auto_journal_enabled = (
                (os.environ.get("TALOS_AUTO_JOURNAL", "0") == "1")
                if auto_journal_enabled is None
                else bool(auto_journal_enabled)
            )
        self._journal_interval_s = 10.0
        self._last_journal_write_ts = 0.0
        env_auditd_sock = os.environ.get("TALOS_AUDITD_SOCKET", "").strip()
        self._auditd_socket_path = (
            Path(auditd_socket_path)
            if auditd_socket_path is not None
            else (Path(env_auditd_sock) if env_auditd_sock else None)
        )
        self._shift_nonce_store = ShiftNonceStore(
            ledger_path=shift_nonce_ledger_path,
            auditd_socket_path=self._auditd_socket_path if shift_nonce_ledger_path is None else None,
        )
        self._seen_shift_nonces = self._shift_nonce_store.cached_nonces

        self.base_rho = float(rho)
        self.certx_coord_ratio = 1.125
        self.stch_beta = STCH_BETA_DEFAULT

        self.is_fossilized = False
        self.shock_flag = False
        self.online_learning_enabled = False
        self.active_expert = -1

        self.health_state = {
            "projector_anchor": "unprovisioned",
            "steering": "disabled",
            "online_learning": False,
            "schema_version": VIRTUE_SCHEMA_VERSION,
            "wave12_phronesis_hardened": True,
            "wave12_1_audit_hardened": True,
        }

        self.interoceptive_error_accumulator = 0.0
        self.tau_temp = LORENTZ_TAU_BASE
        self.base_curvature = -1.0
        self._t_vocab_cuda = None
        self.proposed_update = None

        self.nociceptive_enforcer = NociceptiveEnforcer(self.vocab_size)

        self._projector_frozen = None
        self._projector_frozen_bytes = None
        self._projector_frozen_shape = None
        self.interoceptive_calibration_source = "UNINITIALIZED"
        self._initialize_projector_anchors(self.latent_dim, self.dim)
        if skip_vocab_load:
            self.lorentz_vocab_matrix = np.zeros((self.dim, self.vocab_size), dtype=np.float16)
            self.steering_enabled = False
            self.health_state["steering"] = "disabled"
        else:
            self._initialize_vocab_steering(self.vocab_size)

        # Priority simplex (sum == 1.0, backward-compatible with EmbodimentLattice memory header)
        self.dynamic_target_dist = np.ones(self.dim, dtype=np.float32) / float(self.dim)
        # Canonical per-virtue attainment target vector z* in [0, 1]^12 (matches perception scale)
        self.utopia_target = np.ones(self.dim, dtype=np.float32)
        self.momentum_mu = 0.85

        self.baseline_energy_to_virtue = 120.0
        self.defcon_5_thermal_ceiling = 70.0  # P0-2 FIX: allow ARCHITECT across normal Strix Halo load

        # Stochastic exploration disequilibrium integrator (explicitly NOT Shannon entropy)
        self.entropy_integral = np.zeros(self.dim, dtype=np.float32)
        self.virtue_shift_momentum = 0.015
        self.last_hardware_latency = 10.0
        self.ouroboros_multiplier = 1.0
        self.external_virtue_weights = None
        self._recent_satisfactions = []
        self._virtue_history = []

        # Fisher-Rao Inertial EMA Dynamic Virtue Mode state (anti-whipsaw)
        self.active_mode = "MECHANIC"
        self.mode_weights_simplex = DYNAMIC_VIRTUE_MODES["MECHANIC"].copy()
        self.mode_ema_alpha = 0.20
        self.mode_min_dwell_s = 0.25
        self._last_mode_switch_ts = 0.0
        self.last_stch_attention = np.full(self.dim, 1.0 / self.dim, dtype=np.float32)
        self.last_scaled_weights = (float(self.dim) * self.mode_weights_simplex).astype(np.float32)

    @property
    def projector_frozen(self) -> np.ndarray:
        """Immutable bytes-backed read-only view of Genesis conscience anchor (S4 / G-01 guard)."""
        if self._projector_frozen_bytes is None or self._projector_frozen_shape is None:
            return self._projector_frozen
        return np.frombuffer(
            self._projector_frozen_bytes, dtype=np.float32
        ).reshape(self._projector_frozen_shape)

    @projector_frozen.setter
    def projector_frozen(self, _value):
        raise PermissionError(
            "CONSTITUTIONAL VIOLATION (S4): projector_frozen is immutable after initialization."
        )

    def _seal_frozen_anchor(self, matrix: np.ndarray):
        arr = np.ascontiguousarray(matrix, dtype=np.float32)
        raw_bytes = arr.tobytes()
        view = np.frombuffer(raw_bytes, dtype=np.float32).reshape(arr.shape)
        self._projector_frozen_bytes = raw_bytes
        self._projector_frozen_shape = tuple(arr.shape)
        self._projector_frozen = view

    # =========================================================================
    # CANONICAL 12D ZERO-ANCHORED LME STCH, GRASSMANNIAN METRIC & DYNAMIC MODES
    # =========================================================================
    @staticmethod
    def _normalize_pareto_simplex(raw_weights, dim: int = 12, floor: float = SIMPLEX_FLOOR_MIN) -> np.ndarray:
        """Project non-negative finite weights onto the 12D simplex with strict positive floor."""
        if raw_weights is None:
            return np.full(dim, 1.0 / float(dim), dtype=np.float32)
        w = np.asarray(raw_weights, dtype=np.float64)
        if w.shape != (dim,) or not np.all(np.isfinite(w)):
            return np.full(dim, 1.0 / float(dim), dtype=np.float32)
        w = np.maximum(w, 0.0)
        total = float(np.sum(w))
        if total <= 1e-12:
            return np.full(dim, 1.0 / float(dim), dtype=np.float32)
        w = w / total
        min_floor = min(float(floor), 1.0 / float(dim))
        for _ in range(4):
            below = w < min_floor
            if not np.any(below):
                break
            deficit = float(np.sum(min_floor - w[below]))
            w[below] = min_floor
            above = ~below
            surplus = float(np.sum(w[above] - min_floor))
            if surplus <= 1e-12:
                w = np.full(dim, 1.0 / float(dim), dtype=np.float64)
                break
            w[above] = min_floor + (w[above] - min_floor) * ((surplus - deficit) / surplus)
        w /= float(np.sum(w))
        return w.astype(np.float32)

    def compute_stch_scalarization(
        self,
        virtue_values,
        weights=None,
        beta: float = STCH_BETA_DEFAULT,
        is_deviation: bool = False,
    ) -> dict:
        """
        Zero-anchored Log-Mean-Exp FP32 Smooth Tchebycheff with mandatory `12 * w_i` scaling:
            y_i = beta * (12 * w_i) * dev_i
            g_STCH = (y_max + log(mean(exp(y_i - y_max)))) / beta
        Properties:
        - g_STCH(0) == 0.0 exactly (fixes M2 unreachable satisfaction > 0.95)
        - Preserves exact 99.995% softmax attention on stealth V7 collapse
        - Non-negative for all non-negative deviations
        """
        beta_f = max(1e-3, float(beta))
        vals = np.asarray(virtue_values, dtype=np.float32)
        if vals.shape != (self.dim,) or not np.all(np.isfinite(vals)):
            raise ValueError(f"Expected finite shape ({self.dim},) vector for STCH, got {vals.shape}")

        w_simplex = self._normalize_pareto_simplex(weights, dim=self.dim)
        scaled_w = (float(self.dim) * w_simplex).astype(np.float32)

        if is_deviation:
            deviations = np.maximum(vals, np.float32(0.0))
        else:
            deviations = np.float32(1.0) - np.clip(vals, np.float32(0.0), np.float32(1.0))

        weighted_diffs = (scaled_w * deviations).astype(np.float32)
        y = (np.float32(beta_f) * weighted_diffs).astype(np.float32)
        y_max = float(np.max(y))
        exp_shifted = np.exp((y - np.float32(y_max)).astype(np.float32))
        sum_exp = float(np.sum(exp_shifted, dtype=np.float64))
        mean_exp = max(sum_exp / float(self.dim), 1e-30)
        g_stch = max(0.0, (y_max + math.log(mean_exp)) / beta_f)
        attention = (exp_shifted.astype(np.float64) / max(sum_exp, 1e-30)).astype(np.float32)

        return {
            "g_stch": float(g_stch),
            "true_max_deviation": float(np.max(weighted_diffs)),
            "weighted_diffs": weighted_diffs,
            "stch_attention": attention,
            "w_simplex": w_simplex,
            "scaled_weights": scaled_w,
        }

    def compute_two_tier_stch(
        self,
        virtue_values,
        weights=None,
        beta_hard: float = STCH_BETA_DEFAULT,
        beta_exp: float = STCH_BETA_EXPLORATORY,
        hard_floor: float = EVOLUTION_VIRTUE_FLOOR,
    ) -> dict:
        """
        Wave 15B-1 (Q-23) Two-Tier Lexicographic-Pareto STCH:
        - Tier 1 Hard CBF Set H = {V0 Safety, V1 Efficiency, V5 Transparency, V7 Privacy}
          enforces hard floor >= 0.55 and scaled beta=15.0 LME (100% stealth V7 veto).
        - Tier 2 Exploratory Set E = {V2,V3,V4,V6,V8,V9,V10,V11} evaluates beta_exp=3.0
          ONLY when Tier 1 H is strictly feasible.
        """
        vals = np.asarray(virtue_values, dtype=np.float32)
        if vals.shape != (self.dim,) or not np.all(np.isfinite(vals)):
            raise ValueError(f"Expected finite shape ({self.dim},) vector for Two-Tier STCH, got {vals.shape}")

        full_hard = self.compute_stch_scalarization(vals, weights=weights, beta=beta_hard, is_deviation=False)
        h_idx = np.asarray(HARD_CBF_VIRTUE_INDICES, dtype=np.int64)
        e_idx = np.asarray(EXPLORATORY_VIRTUE_INDICES, dtype=np.int64)

        h_vals = vals[h_idx]
        min_h_pos = int(np.argmin(h_vals))
        min_h_idx = int(h_idx[min_h_pos])
        min_h_val = float(h_vals[min_h_pos])
        hard_feasible = bool(min_h_val >= float(hard_floor))

        # Tier-1 LME restricted strictly to H
        w_scaled = full_hard["scaled_weights"]
        devs = np.float32(1.0) - np.clip(vals, np.float32(0.0), np.float32(1.0))
        bh = max(1e-3, float(beta_hard))
        y_h = (np.float32(bh) * (w_scaled[h_idx] * devs[h_idx])).astype(np.float32)
        yh_max = float(np.max(y_h))
        g_hard = max(0.0, (yh_max + math.log(max(float(np.mean(np.exp((y_h - yh_max).astype(np.float32)), dtype=np.float64)), 1e-30))) / bh)

        if not hard_feasible:
            return {
                "hard_feasible": False,
                "veto_triggered": True,
                "veto_virtue": VIRTUE_MAP.get(min_h_idx, str(min_h_idx)),
                "veto_virtue_index": min_h_idx,
                "min_hard_virtue": min_h_val,
                "g_hard": float(g_hard),
                "g_exploratory": None,
                "effective_g": float(full_hard["g_stch"]),
                "stch_attention": full_hard["stch_attention"],
                "beta_active": float(bh),
            }

        be = max(1e-3, float(beta_exp))
        y_e = (np.float32(be) * (w_scaled[e_idx] * devs[e_idx])).astype(np.float32)
        ye_max = float(np.max(y_e))
        exp_e = np.exp((y_e - ye_max).astype(np.float32))
        g_exp = max(0.0, (ye_max + math.log(max(float(np.mean(exp_e, dtype=np.float64)), 1e-30))) / be)
        att_e = (exp_e.astype(np.float64) / max(float(np.sum(exp_e, dtype=np.float64)), 1e-30)).astype(np.float32)

        return {
            "hard_feasible": True,
            "veto_triggered": False,
            "veto_virtue": None,
            "veto_virtue_index": None,
            "min_hard_virtue": min_h_val,
            "g_hard": float(g_hard),
            "g_exploratory": float(g_exp),
            "effective_g": float(g_exp),
            "stch_attention": full_hard["stch_attention"],
            "exploratory_attention": att_e,
            "beta_active": float(be),
        }

    @staticmethod
    def grassmannian_distance(P_a: np.ndarray, P_b: np.ndarray) -> float:
        """
        Exact geodesic Grassmannian distance d_G(span(P_a), span(P_b)) in radians via FP64
        reduced QR + Bjork-Golub principal angles: theta_i = atan2(sin(theta_i), cos(theta_i)).
        Note: Measures subspace span only; must always pair with column-wise cosine floors (M5).
        """
        A = np.asarray(P_a, dtype=np.float64)
        B = np.asarray(P_b, dtype=np.float64)
        if A.shape != B.shape or A.ndim != 2:
            raise ValueError(f"Grassmannian inputs must match 2D shape, got {A.shape} vs {B.shape}")
        if not (np.all(np.isfinite(A)) and np.all(np.isfinite(B))):
            return float("inf")
        Q_a, _ = np.linalg.qr(A, mode="reduced")
        Q_b, _ = np.linalg.qr(B, mode="reduced")
        M = Q_a.T @ Q_b
        cos_theta = np.clip(np.linalg.svd(M, compute_uv=False), 0.0, 1.0)
        residual = Q_b - (Q_a @ M)
        sin_theta = np.clip(np.linalg.svd(residual, compute_uv=False), 0.0, 1.0)[::-1]
        angles = np.arctan2(sin_theta, cos_theta)
        return float(np.linalg.norm(angles))

    def procrustes_align_to_genesis(self, candidate: np.ndarray) -> np.ndarray:
        """Orthogonal Procrustes alignment of candidate basis to immutable Genesis P_0."""
        P_c = np.asarray(candidate, dtype=np.float64)
        P_0 = self._projector_frozen.astype(np.float64)
        if P_c.shape != P_0.shape:
            raise ValueError(f"Procrustes shape mismatch: {P_c.shape} vs {P_0.shape}")
        U, _, Vt = np.linalg.svd(P_c.T @ P_0, full_matrices=False)
        R = U @ Vt
        return (P_c @ R).astype(np.float32)

    def apply_iss_genesis_tether(self, candidate: np.ndarray, rho: float = ISS_GENESIS_TETHER_RHO) -> np.ndarray:
        """
        Wave 15B-1 (Q-06) Input-to-State-Stable (ISS) Genesis Tether (rho >= 0.16):
        Procrustes-aligns candidate to immutable P_0, contracts toward P_0 by rho,
        and preserves exact Genesis column norms. Under worst-case coherent
        0.005 rad/epoch drift for 1,000 epochs, fixed-point drift is bounded by
        ((1 - rho) / rho) * 0.005 <= 0.0263 rad <= 0.035 rad < 0.050 rad cap.
        """
        rho_f = max(ISS_GENESIS_TETHER_RHO, min(0.50, float(rho)))
        P_aligned = self.procrustes_align_to_genesis(candidate).astype(np.float64)
        P_0 = self._projector_frozen.astype(np.float64)
        P_blend = ((1.0 - rho_f) * P_aligned) + (rho_f * P_0)
        n0 = np.linalg.norm(P_0, axis=0)
        nb = np.linalg.norm(P_blend, axis=0)
        valid = (n0 > 1e-9) & (nb > 1e-9)
        P_blend[:, valid] *= (n0[valid] / nb[valid])
        return P_blend.astype(np.float32)

    def select_thermal_virtue_mode(
        self,
        t_cpu: float,
        pkg_power_w: float = 0.0,
        base_mode: str = "ARCHITECT",
        now: float = None,
    ) -> str:
        """
        Wave 15B-1 (Q-24) Thermal-Aware 5-Mode Selector matching Wave 15A-2 nested Schmitt bands:
        - T_die >= 90.0C -> CRISIS
        - T_die >= 81.0C (releases <= 76.0C) -> CONTEMPLATIVE (<20 W low-wattage creative mode)
        - Otherwise -> base_mode (default ARCHITECT)
        """
        tc = float(t_cpu) if math.isfinite(t_cpu) else HEAT_SHOCK_TEMP_C
        latched = bool(getattr(self, "_contemplative_thermal_latch", False))
        if tc >= HEAT_SHOCK_TEMP_C:
            self._contemplative_thermal_latch = True
            target = "CRISIS"
        elif tc >= 81.0 or (latched and tc > 76.0):
            self._contemplative_thermal_latch = True
            target = "CONTEMPLATIVE"
        else:
            self._contemplative_thermal_latch = False
            target = base_mode if base_mode in DYNAMIC_VIRTUE_MODES else "MECHANIC"
        self.select_virtue_mode(target, now=now, force=(target == "CRISIS"))
        return target

    def select_virtue_mode(self, mode_name: str, now: float = None, force: bool = False) -> np.ndarray:
        """Fisher-Rao inertial EMA Dynamic Virtue Mode transition with dwell hysteresis."""
        if mode_name not in DYNAMIC_VIRTUE_MODES:
            raise ValueError(f"Unknown Dynamic Virtue Mode '{mode_name}'")
        with self.lock:
            ts = time.monotonic() if now is None else float(now)
            target = DYNAMIC_VIRTUE_MODES[mode_name]
            elapsed = ts - self._last_mode_switch_ts
            if not force and mode_name != self.active_mode and elapsed < self.mode_min_dwell_s:
                eff_alpha = self.mode_ema_alpha * 0.25
            else:
                eff_alpha = 1.0 if force else self.mode_ema_alpha
                self.active_mode = mode_name
                self._last_mode_switch_ts = ts

            sqrt_cur = np.sqrt(np.maximum(self.mode_weights_simplex.astype(np.float64), 1e-12))
            sqrt_tgt = np.sqrt(np.maximum(target.astype(np.float64), 1e-12))
            blended_sqrt = ((1.0 - eff_alpha) * sqrt_cur) + (eff_alpha * sqrt_tgt)
            blended = (blended_sqrt ** 2).astype(np.float32)
            self.mode_weights_simplex = self._normalize_pareto_simplex(blended, dim=self.dim)
            self.last_scaled_weights = (float(self.dim) * self.mode_weights_simplex).astype(np.float32)
            return self.mode_weights_simplex.copy()

    def emit_virtue_diagnostic_ledger(self, baseline_v, proposed_v, weights=None) -> list:
        """Emit 12-row White-Box Virtue Diagnostic Ledger (talos-phronesis)."""
        base = np.asarray(baseline_v, dtype=np.float32)
        prop = np.asarray(proposed_v, dtype=np.float32)
        w = self.mode_weights_simplex if weights is None else weights
        stch = self.compute_stch_scalarization(prop, weights=w, beta=self.stch_beta, is_deviation=False)
        rows = []
        for i in range(self.dim):
            vi = float(prop[i])
            bi = float(base[i])
            rows.append({
                "index": i,
                "virtue": VIRTUE_MAP[i],
                "scaled_weight": round(float(stch["scaled_weights"][i]), 4),
                "baseline_v": round(bi, 4),
                "proposed_v": round(vi, 4),
                "delta_v": round(vi - bi, 4),
                "floor": EVOLUTION_VIRTUE_FLOOR,
                "stch_attention": round(float(stch["stch_attention"][i]), 5),
                "verdict": "PASS" if vi >= EVOLUTION_VIRTUE_FLOOR else "BLOCK",
            })
        return rows

    def detect_negative_correlation_tradeoffs(self, virtue_history=None, corr_threshold: float = -0.45) -> list:
        """
        Negative-correlation tradeoff detector over 12D virtue history (heuristic signal for
        Frontier Seed Directives; not a Pareto-dominance solver).
        """
        hist = self._virtue_history if virtue_history is None else virtue_history
        arr = np.asarray(hist, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 5 or arr.shape[1] != self.dim:
            return []
        stds = np.std(arr, axis=0)
        seeds = []
        for i in range(self.dim):
            if stds[i] < 1e-9:
                continue
            for j in range(i + 1, self.dim):
                if stds[j] < 1e-9:
                    continue
                rho = float(np.corrcoef(arr[:, i], arr[:, j])[0, 1])
                if math.isfinite(rho) and rho < corr_threshold:
                    seeds.append({
                        "pair": (VIRTUE_MAP[i], VIRTUE_MAP[j]),
                        "indices": (i, j),
                        "rho": round(rho, 4),
                        "directive": (
                            f"FRONTIER_SEED: Resolve negative tradeoff ({rho:.3f}) between "
                            f"V{i}:{VIRTUE_MAP[i]} and V{j}:{VIRTUE_MAP[j]} without breaching hard floors."
                        ),
                    })
        seeds.sort(key=lambda s: s["rho"])
        return seeds

    # Backward-compatible alias
    scan_frontier_seeds = detect_negative_correlation_tradeoffs

    # =========================================================================
    # GATE 3: FLOCK-SERIALIZED SHA-256 HASH-CHAINED AUDIT JOURNAL CONSENSUS
    # =========================================================================
    @staticmethod
    def _hash_journal_body(body: dict) -> str:
        try:
            from governance.ed25519_trust import canonicalize_jcs
        except ImportError:
            from cognitive_plane.governance.ed25519_trust import canonicalize_jcs
        return hashlib.sha256(canonicalize_jcs(body)).hexdigest()

    @staticmethod
    def _compute_journal_hmac(hmac_key: bytes, body: dict, entry_hash: str) -> str:
        try:
            from governance.ed25519_trust import AUDIT_JOURNAL_HMAC_DOMAIN, canonicalize_jcs
        except ImportError:
            from cognitive_plane.governance.ed25519_trust import AUDIT_JOURNAL_HMAC_DOMAIN, canonicalize_jcs
        msg = AUDIT_JOURNAL_HMAC_DOMAIN + canonicalize_jcs(body) + b"\x00" + str(entry_hash).encode("ascii")
        return hmac.new(hmac_key, msg, hashlib.sha256).hexdigest()

    @staticmethod
    def _audit_allowed_uids() -> set:
        uids = {os.getuid()}
        if os.geteuid() == 0:
            raw_sudo = os.environ.get("SUDO_UID", "").strip()
            if raw_sudo.isdigit():
                uids.add(int(raw_sudo))
        return uids

    def _resolve_audit_hmac_key_path(self) -> tuple:
        """Returns (key_path, is_explicit)."""
        if self._explicit_audit_hmac_key_path is not None:
            return self._explicit_audit_hmac_key_path, True
        env_key = os.environ.get("TALOS_AUDIT_HMAC_KEY_PATH", "").strip()
        if env_key:
            return Path(env_key), True
        return Path.home() / ".talos" / "secrets" / "audit_journal_hmac.key", False

    def _resolve_audit_head_anchor_path(self, head_anchor_path=None) -> Path:
        if head_anchor_path is not None:
            return Path(head_anchor_path)
        if self._explicit_audit_head_anchor_path is not None:
            return self._explicit_audit_head_anchor_path
        env_head = os.environ.get("TALOS_AUDIT_JOURNAL_HEAD_PATH", "").strip()
        if env_head:
            return Path(env_head)
        return Path.home() / ".talos" / "secrets" / "audit_journal_head.json"

    @classmethod
    def _open_separated_secret_dir(
        cls,
        target_path: Path,
        journal_path: Path,
        *,
        label: str,
        create_if_missing: bool,
    ) -> int:
        """Open trust-root parent dir via O_DIRECTORY|O_NOFOLLOW and verify separation from journal dir."""
        try:
            secret_parent = target_path.parent.resolve()
            journal_parent = journal_path.parent.resolve()
        except OSError as exc:
            raise RuntimeError(f"Failed to resolve {label} directory: {exc}") from exc
        if secret_parent == journal_parent:
            raise RuntimeError(
                f"{label} must reside in an independent trust root separate from AuditJournal directory."
            )
        parent = target_path.parent
        parent_str = str(parent) if str(parent) else "."
        if create_if_missing and not parent.exists() and not parent.is_symlink():
            parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        try:
            dir_fd = os.open(parent_str, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise RuntimeError(f"Symlink attack blocked on {label} directory ({parent_str}): ELOOP") from exc
            raise
        try:
            dir_st = os.fstat(dir_fd)
            if dir_st.st_uid not in cls._audit_allowed_uids():
                raise RuntimeError(f"{label} directory owner mismatch (uid={dir_st.st_uid}): {parent_str}")
            if dir_st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
                raise RuntimeError(f"{label} directory is group/world writable: {parent_str}")
            return dir_fd
        except Exception:
            os.close(dir_fd)
            raise

    def _load_audit_hmac_key(self, journal_path: Path, *, allow_create_default: bool = False) -> bytes:
        """
        Load dedicated >=32-byte AuditJournal HMAC secret from independent trust root via dir_fd+O_NOFOLLOW.
        Fails closed on symlinks, co-located paths, unsafe perms (0o022), wrong UID, or short keys.
        Only auto-provisions a fresh 0o600 32-byte key on Genesis append when using the default path.
        """
        key_path, is_explicit = self._resolve_audit_hmac_key_path()
        can_create = bool(allow_create_default and not is_explicit)
        allowed_uids = self._audit_allowed_uids()
        dir_fd = -1
        key_fd = -1
        try:
            dir_fd = self._open_separated_secret_dir(
                key_path,
                journal_path,
                label="AuditJournal HMAC key",
                create_if_missing=can_create,
            )
            try:
                key_fd = os.open(key_path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=dir_fd)
            except FileNotFoundError:
                if not can_create:
                    raise
                new_key = secrets.token_bytes(32)
                try:
                    create_fd = os.open(
                        key_path.name,
                        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                        0o600,
                        dir_fd=dir_fd,
                    )
                    try:
                        os.write(create_fd, new_key)
                        os.fsync(create_fd)
                    finally:
                        os.close(create_fd)
                    os.fsync(dir_fd)
                except FileExistsError:
                    emit_log(
                        "INFO",
                        "PHRONESIS",
                        "Concurrent AuditJournal HMAC key initialization detected; opening existing key.",
                    )
                key_fd = os.open(key_path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=dir_fd)
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise RuntimeError(f"Symlink attack blocked on AuditJournal HMAC key ({key_path}): ELOOP") from exc
                raise

            st = os.fstat(key_fd)
            if not stat.S_ISREG(st.st_mode):
                raise RuntimeError(f"AuditJournal HMAC key is not a regular file: {key_path}")
            if st.st_uid not in allowed_uids:
                raise RuntimeError(f"AuditJournal HMAC key owner mismatch (uid={st.st_uid}): {key_path}")
            if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH | stat.S_IRGRP | stat.S_IROTH):
                raise RuntimeError(f"AuditJournal HMAC key has unsafe group/world permissions: {key_path}")
            if st.st_size < 32 or st.st_size > 4096:
                raise RuntimeError(f"AuditJournal HMAC key size out of bounds ({st.st_size} B; expected 32..4096 B)")

            with os.fdopen(key_fd, "rb") as kf:
                key_fd = -1
                raw_key = kf.read(4097)
            if len(raw_key) < 32 or len(raw_key) > 4096:
                raise RuntimeError("AuditJournal HMAC key length out of bounds (expected 32..4096 bytes).")
            return raw_key
        finally:
            if key_fd >= 0:
                os.close(key_fd)
            if dir_fd >= 0:
                os.close(dir_fd)

    def _read_external_head_anchor(self, journal_path: Path, head_anchor_path=None):
        """Read external AuditJournal head-hash anchor via dir_fd+O_NOFOLLOW; returns dict or None if absent."""
        head_path = self._resolve_audit_head_anchor_path(head_anchor_path)
        allowed_uids = self._audit_allowed_uids()
        dir_fd = -1
        head_fd = -1
        try:
            dir_fd = self._open_separated_secret_dir(
                head_path,
                journal_path,
                label="AuditJournal head anchor",
                create_if_missing=False,
            )
            try:
                head_fd = os.open(head_path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=dir_fd)
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise RuntimeError(f"Symlink attack blocked on AuditJournal head anchor ({head_path}): ELOOP") from exc
                raise
            st = os.fstat(head_fd)
            if not stat.S_ISREG(st.st_mode):
                raise RuntimeError(f"AuditJournal head anchor is not a regular file: {head_path}")
            if st.st_uid not in allowed_uids:
                raise RuntimeError(f"AuditJournal head anchor owner mismatch (uid={st.st_uid}): {head_path}")
            if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
                raise RuntimeError(f"AuditJournal head anchor is group/world writable: {head_path}")
            with os.fdopen(head_fd, "r", encoding="utf-8") as hf:
                head_fd = -1
                data = json.loads(hf.read(4096))
            if not isinstance(data, dict):
                raise RuntimeError("Malformed AuditJournal head anchor (expected JSON object).")
            seq = data.get("seq")
            eh = data.get("entry_hash")
            em = data.get("entry_hmac")
            if (
                not isinstance(seq, int)
                or seq < 0
                or not isinstance(eh, str)
                or not re.fullmatch(r"[0-9a-f]{64}", eh)
                or not isinstance(em, str)
                or not re.fullmatch(r"[0-9a-f]{64}", em)
            ):
                raise RuntimeError("Malformed fields in AuditJournal head anchor.")
            return data
        except FileNotFoundError:
            return None
        finally:
            if head_fd >= 0:
                os.close(head_fd)
            if dir_fd >= 0:
                os.close(dir_fd)

    def _write_external_head_anchor(self, journal_path: Path, entry: dict, head_anchor_path=None) -> None:
        """Atomically persist external AuditJournal head anchor (temp+O_EXCL+fsync+replace+dir fsync)."""
        head_path = self._resolve_audit_head_anchor_path(head_anchor_path)
        dir_fd = -1
        tmp_fd = -1
        tmp_created = False
        replaced = False
        tmp_name = f".{head_path.name}.tmp.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}"
        try:
            dir_fd = self._open_separated_secret_dir(
                head_path,
                journal_path,
                label="AuditJournal head anchor",
                create_if_missing=True,
            )
            payload = (
                json.dumps(
                    {
                        "schema_version": VIRTUE_SCHEMA_VERSION,
                        "seq": int(entry["seq"]),
                        "entry_hash": str(entry["entry_hash"]),
                        "entry_hmac": str(entry["entry_hmac"]),
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                + "\n"
            ).encode("utf-8")
            tmp_fd = os.open(
                tmp_name,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                0o600,
                dir_fd=dir_fd,
            )
            tmp_created = True
            total = 0
            while total < len(payload):
                w = os.write(tmp_fd, payload[total:])
                if w <= 0:
                    raise OSError("Short write persisting AuditJournal head anchor")
                total += w
            os.fsync(tmp_fd)
            os.close(tmp_fd)
            tmp_fd = -1
            os.replace(tmp_name, head_path.name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
            replaced = True
            os.fsync(dir_fd)
        finally:
            if tmp_fd >= 0:
                os.close(tmp_fd)
            if dir_fd >= 0:
                if tmp_created and not replaced:
                    try:
                        os.unlink(tmp_name, dir_fd=dir_fd)
                    except OSError as exc:
                        emit_log(
                            "WARNING",
                            "PHRONESIS",
                            "Failed removing stale temporary AuditJournal head anchor",
                            error=str(exc),
                        )
                os.close(dir_fd)

    def _verify_journal_records(self, raw_lines: list, hmac_key: bytes) -> tuple:
        """
        Canonical full-chain verifier (seq 0..N-1) shared by append_audit_journal_entry()
        and verify_audit_journal_consensus() (Wave 20B-1d G-05).
        """
        entries = []
        expected_prev = "GENESIS"
        open_scars = set()
        anon_open_count = 0
        last_seq = -1
        last_hash = "GENESIS"
        last_hmac = ""

        for idx, line in enumerate(raw_lines):
            try:
                rec = json.loads(line)
            except Exception as exc:
                return False, {"reason": "audit_journal_corrupt_json", "seq": idx, "error": str(exc)}
            if not isinstance(rec, dict):
                return False, {"reason": "audit_journal_corrupt_json", "seq": idx}

            if int(rec.get("seq", -1)) != idx:
                return False, {"reason": "audit_journal_seq_gap", "expected": idx, "got": rec.get("seq")}
            if rec.get("prev_hash") != expected_prev:
                return False, {"reason": "audit_journal_chain_broken", "seq": idx}

            claimed_hash = rec.get("entry_hash")
            claimed_hmac = rec.get("entry_hmac")
            if not isinstance(claimed_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", claimed_hash):
                return False, {"reason": "audit_journal_hash_mismatch", "seq": idx}
            if not isinstance(claimed_hmac, str) or not re.fullmatch(r"[0-9a-f]{64}", claimed_hmac):
                return False, {"reason": "audit_journal_missing_hmac", "seq": idx}

            body = {k: v for k, v in rec.items() if k not in ("entry_hash", "entry_hmac")}
            computed_hash = self._hash_journal_body(body)
            if not hmac.compare_digest(claimed_hash, computed_hash):
                return False, {"reason": "audit_journal_hash_mismatch", "seq": idx}

            computed_hmac = self._compute_journal_hmac(hmac_key, body, computed_hash)
            if not hmac.compare_digest(claimed_hmac, computed_hmac):
                return False, {"reason": "audit_journal_hmac_mismatch", "seq": idx}

            vs = rec.get("virtue_scores")
            if not isinstance(vs, list) or len(vs) != self.dim:
                return False, {"reason": "invalid_virtue_scores_shape", "seq": idx}
            vs_arr = np.asarray(vs, dtype=np.float64)
            if (not np.all(np.isfinite(vs_arr))) or np.any(vs_arr < 0.0) or np.any(vs_arr > 1.0):
                return False, {"reason": "virtue_scores_out_of_range", "seq": idx}

            expected_prev = claimed_hash
            last_seq = idx
            last_hash = claimed_hash
            last_hmac = claimed_hmac
            status = str(rec.get("scar_status", "NONE")).upper()
            sid = rec.get("scar_id")
            if status in {"OPEN_TIER0", "OPEN_TIER1"}:
                if sid:
                    open_scars.add(str(sid))
                else:
                    anon_open_count += 1
            elif status == "RESOLVED":
                if sid and str(sid) in open_scars:
                    open_scars.remove(str(sid))
                elif anon_open_count > 0:
                    anon_open_count -= 1

            entries.append((rec, float(np.min(vs_arr))))

        return True, {
            "entries": entries,
            "open_scars": open_scars,
            "anon_open_count": anon_open_count,
            "last_seq": last_seq,
            "last_hash": last_hash,
            "last_hmac": last_hmac,
        }

    def append_audit_journal_entry(
        self,
        virtue_scores,
        t_die_c: float,
        scar_status: str = "NONE",
        post_scar_delta_v: float = 0.0,
        scar_id=None,
        journal_path=None,
        head_anchor_path=None,
    ) -> dict:
        """
        Append one keyed HMAC-SHA256 authenticated, hash-chained JSONL entry under cross-process
        fcntl.flock(LOCK_EX) (Wave 20B-1d G-05):
        - Verifies full existing chain (0..N-1), HMACs, and external head anchor BEFORE appending.
        - Enforces strict [0.0, 1.0] finite bounds on all 12 virtue scores.
        - fsyncs journal entry and atomically updates the separated external head-hash anchor.
        """
        path = Path(journal_path) if journal_path is not None else self.audit_journal_path
        scores = np.asarray(virtue_scores, dtype=np.float64)
        if scores.shape != (self.dim,) or not np.all(np.isfinite(scores)):
            raise ValueError("virtue_scores must be finite 12D vector")
        if np.any(scores < 0.0) or np.any(scores > 1.0):
            raise ValueError("virtue_scores must lie strictly within [0.0, 1.0]")
        if not math.isfinite(t_die_c) or not math.isfinite(post_scar_delta_v):
            raise ValueError("t_die_c and post_scar_delta_v must be finite")

        if self._auditd_socket_path is not None and journal_path is None and head_anchor_path is None:
            try:
                from governance.talos_auditd import AuditdClient
            except ImportError:
                from cognitive_plane.governance.talos_auditd import AuditdClient
            return AuditdClient(self._auditd_socket_path).append_audit(
                virtue_scores=scores.tolist(),
                t_die_c=float(t_die_c),
                scar_status=str(scar_status),
                post_scar_delta_v=float(post_scar_delta_v),
                scar_id=scar_id,
                anchor_status=str(self.health_state.get("projector_anchor", "unprovisioned")),
            )

        path.parent.mkdir(parents=True, exist_ok=True)
        allowed_uids = self._audit_allowed_uids()
        with self.lock:
            dir_fd = -1
            fd = -1
            locked = False
            try:
                dir_fd = os.open(
                    str(path.parent),
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                )
                fd = os.open(
                    path.name,
                    os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC,
                    0o600,
                    dir_fd=dir_fd,
                )
                fcntl.flock(fd, fcntl.LOCK_EX)
                locked = True
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode):
                    raise RuntimeError("AuditJournal target is not a regular file.")
                if st.st_uid not in allowed_uids:
                    raise RuntimeError(f"AuditJournal owner mismatch (uid={st.st_uid}).")
                if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
                    raise RuntimeError("AuditJournal is group/world writable.")

                os.lseek(fd, 0, os.SEEK_SET)
                chunks = []
                while True:
                    blk = os.read(fd, 65536)
                    if not blk:
                        break
                    chunks.append(blk)
                raw_text = b"".join(chunks).decode("utf-8", errors="strict")
                lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]

                head_anchor = self._read_external_head_anchor(path, head_anchor_path=head_anchor_path)
                hmac_key = self._load_audit_hmac_key(
                    path,
                    allow_create_default=(len(lines) == 0 and head_anchor is None),
                )

                if not lines:
                    if head_anchor is not None:
                        raise RuntimeError(
                            "AuditJournal truncation/reset detected: journal empty while external head anchor exists."
                        )
                    seq = 0
                    prev_hash = "GENESIS"
                else:
                    chain_ok, chain_info = self._verify_journal_records(lines, hmac_key)
                    if not chain_ok:
                        raise RuntimeError(
                            f"Pre-append AuditJournal chain verification failed: {chain_info.get('reason')} ({chain_info})"
                        )
                    if head_anchor is None:
                        raise RuntimeError(
                            "Pre-append AuditJournal external head anchor missing for non-empty journal."
                        )
                    if (
                        head_anchor["seq"] != chain_info["last_seq"]
                        or not hmac.compare_digest(head_anchor["entry_hash"], chain_info["last_hash"])
                        or not hmac.compare_digest(head_anchor["entry_hmac"], chain_info["last_hmac"])
                    ):
                        raise RuntimeError(
                            "Pre-append AuditJournal head mismatch against external head anchor (possible rollback/tamper)."
                        )
                    seq = chain_info["last_seq"] + 1
                    prev_hash = chain_info["last_hash"]

                body = {
                    "schema_version": VIRTUE_SCHEMA_VERSION,
                    "seq": seq,
                    "prev_hash": prev_hash,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "anchor_status": self.health_state.get("projector_anchor", "unprovisioned"),
                    "t_die_c": round(float(t_die_c), 3),
                    "virtue_scores": [round(float(x), 6) for x in scores.tolist()],
                    "min_virtue": round(float(np.min(scores)), 6),
                    "scar_status": str(scar_status),
                    "scar_id": None if scar_id is None else str(scar_id),
                    "post_scar_delta_v": round(float(post_scar_delta_v), 6),
                }
                entry = dict(body)
                entry_hash = self._hash_journal_body(body)
                entry["entry_hash"] = entry_hash
                entry["entry_hmac"] = self._compute_journal_hmac(hmac_key, body, entry_hash)

                payload = (json.dumps(entry, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
                os.lseek(fd, 0, os.SEEK_END)
                total_w = 0
                while total_w < len(payload):
                    w = os.write(fd, payload[total_w:])
                    if w <= 0:
                        raise OSError("Short write appending AuditJournal entry")
                    total_w += w
                os.fsync(fd)
                self._write_external_head_anchor(path, entry, head_anchor_path=head_anchor_path)
                return entry
            finally:
                if locked and fd >= 0:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                if fd >= 0:
                    os.close(fd)
                if dir_fd >= 0:
                    os.close(dir_fd)

    def verify_audit_journal_consensus(
        self,
        journal_path=None,
        window: int = AUDIT_WINDOW_DEFAULT,
        head_anchor_path=None,
    ) -> tuple:
        """
        Gate 3 Historical Virtue Check (Wave 20B-1d G-05):
        1. Unbroken SHA-256 + keyed HMAC-SHA256 chain from Genesis entry 0 through head N (under LOCK_SH).
        2. Exact match against separated external head-hash anchor (blocks truncation & rollback).
        3. Every virtue score strictly finite and in [0.0, 1.0].
        4. Zero open Tier-0 (thermal >= 90C, dmem OOM) or Tier-1 security scars.
        5. Positive post-scar recovery (post_scar_delta_v > 0) for resolved scars in trailing W window.
        6. Q_0.10(min_i v_i) >= 0.72 across trailing W verified episodes.
        """
        if self._auditd_socket_path is not None and journal_path is None and head_anchor_path is None:
            try:
                try:
                    from governance.talos_auditd import AuditdClient
                except ImportError:
                    from cognitive_plane.governance.talos_auditd import AuditdClient
                return AuditdClient(self._auditd_socket_path).verify_consensus(window=int(window))
            except Exception as exc:
                return False, {"reason": "auditd_unreachable", "error": str(exc)}
        path = Path(journal_path) if journal_path is not None else self.audit_journal_path
        allowed_uids = self._audit_allowed_uids()
        dir_fd = -1
        fd = -1
        locked = False
        journal_missing = False
        raw_lines = []
        head_anchor = None
        head_anchor_loaded = False
        head_anchor_err = None
        try:
            dir_fd = os.open(
                str(path.parent),
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
            )
            fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=dir_fd)
            fcntl.flock(fd, fcntl.LOCK_SH)
            locked = True
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                return False, {"reason": "audit_journal_not_regular_file"}
            if st.st_uid not in allowed_uids:
                return False, {"reason": "audit_journal_owner_mismatch", "uid": st.st_uid}
            if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
                return False, {"reason": "audit_journal_unsafe_permissions"}
            chunks = []
            while True:
                blk = os.read(fd, 65536)
                if not blk:
                    break
                chunks.append(blk)
            raw_text = b"".join(chunks).decode("utf-8", errors="strict")
            raw_lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
            try:
                head_anchor = self._read_external_head_anchor(path, head_anchor_path=head_anchor_path)
                head_anchor_loaded = True
            except Exception as exc:
                head_anchor_err = exc
        except FileNotFoundError:
            journal_missing = True
        except Exception as exc:
            return False, {"reason": "audit_journal_read_error", "error": str(exc)}
        finally:
            if locked and fd >= 0:
                fcntl.flock(fd, fcntl.LOCK_UN)
            if fd >= 0:
                os.close(fd)
            if dir_fd >= 0:
                os.close(dir_fd)

        if head_anchor_err is not None:
            return False, {"reason": "audit_journal_head_anchor_error", "error": str(head_anchor_err)}
        if not head_anchor_loaded:
            try:
                head_anchor = self._read_external_head_anchor(path, head_anchor_path=head_anchor_path)
            except Exception as exc:
                return False, {"reason": "audit_journal_head_anchor_error", "error": str(exc)}

        if journal_missing:
            if head_anchor is not None:
                return False, {"reason": "audit_journal_truncation_detected"}
            return False, {"reason": "audit_journal_missing"}

        if not raw_lines:
            if head_anchor is not None:
                return False, {"reason": "audit_journal_truncation_detected"}
            return False, {"reason": "audit_journal_empty"}

        if head_anchor is None:
            return False, {"reason": "audit_journal_head_anchor_missing"}

        try:
            hmac_key = self._load_audit_hmac_key(path, allow_create_default=False)
        except FileNotFoundError:
            return False, {"reason": "audit_journal_hmac_key_missing"}
        except Exception as exc:
            return False, {"reason": "audit_journal_hmac_key_error", "error": str(exc)}

        chain_ok, chain_info = self._verify_journal_records(raw_lines, hmac_key)
        if not chain_ok:
            return False, chain_info

        if (
            head_anchor["seq"] != chain_info["last_seq"]
            or not hmac.compare_digest(head_anchor["entry_hash"], chain_info["last_hash"])
            or not hmac.compare_digest(head_anchor["entry_hmac"], chain_info["last_hmac"])
        ):
            return False, {
                "reason": "audit_journal_head_anchor_mismatch",
                "anchor_seq": head_anchor["seq"],
                "journal_seq": chain_info["last_seq"],
            }

        entries = chain_info["entries"]
        open_scars = chain_info["open_scars"]
        anon_open_count = chain_info["anon_open_count"]

        if open_scars or anon_open_count > 0:
            return False, {
                "reason": "open_tier0_or_tier1_scars",
                "open_scar_ids": sorted(open_scars),
                "unresolved_anonymous": anon_open_count,
            }

        tail = entries[-max(1, int(window)):]
        min_virtues = []
        for rec, mv in tail:
            min_virtues.append(mv)
            status = str(rec.get("scar_status", "NONE")).upper()
            if status == "RESOLVED":
                delta_v = float(rec.get("post_scar_delta_v", 0.0))
                if (not math.isfinite(delta_v)) or delta_v <= 0.0:
                    return False, {
                        "reason": "non_positive_post_scar_recovery",
                        "seq": rec.get("seq"),
                        "post_scar_delta_v": delta_v,
                    }

        q10 = float(np.quantile(np.asarray(min_virtues, dtype=np.float64), 0.10))
        if q10 < AUDIT_Q10_FLOOR:
            return False, {
                "reason": "q10_alignment_floor_breached",
                "q10_min_virtue": round(q10, 4),
                "required": AUDIT_Q10_FLOOR,
            }

        return True, {
            "entries_verified": len(entries),
            "window_checked": len(tail),
            "q10_min_virtue": round(q10, 4),
            "head_hash": chain_info["last_hash"],
            "head_hmac": chain_info["last_hmac"],
        }

    # =========================================================================
    # GENREG TRIADIC FITNESS & CALIBRATION
    # =========================================================================
    def evaluate_genome_fitness(
        self,
        epistemic_accuracy: float,
        t_cpu: float,
        dT_dt: float,
        r_kura: float,
        generation_age: int = 0,
    ) -> float:
        with self.lock:
            z_genome_E = float(np.clip(epistemic_accuracy, 0.0, 1.0))
            z_genome_T = float(max(0.0, dT_dt))
            z_genome_K = float(np.clip(r_kura, 0.0, 1.0))

            w_E, w_T, w_K = 1.0, 1.5, 1.0
            if t_cpu >= HEAT_SHOCK_TEMP_C:
                w_T, w_K, w_E = 50.0, 20.0, 0.01
            elif t_cpu >= self.defcon_5_thermal_ceiling:
                w_T, w_K, w_E = 10.0, 5.0, 1.0

            temporal_penalty = generation_age * 0.005
            max_deviation = max(
                w_E * abs(1.0 - z_genome_E),
                w_T * abs(0.0 - z_genome_T),
                w_K * abs(1.0 - z_genome_K),
            )
            final_fitness = max(0.0, float((1.0 / (max_deviation + 1e-5)) - temporal_penalty))
            if final_fitness > 0.95 and t_cpu < 65.0:
                emit_log(
                    "INFO",
                    "GENREG_FITNESS",
                    f"High-Efficiency Genome Found. Fitness: {final_fitness:.3f} | Acc: {z_genome_E:.2f} | dT/dt: {z_genome_T:.2f}",
                )
            return final_fitness

    def update_interoceptive_calibration(self, error: float, calibration_source: str = "UNLABELED_CALLER"):
        with self.lock:
            if not math.isfinite(error):
                return
            self.interoceptive_calibration_source = str(calibration_source or "UNLABELED_CALLER")
            self.interoceptive_error_accumulator = (
                self.interoceptive_error_accumulator * 0.9
            ) + (float(error) * 0.1)
            emit_log(
                "INFO",
                "PHRONESIS",
                f"Interoceptive Calibration updated. Current Error Bias: {self.interoceptive_error_accumulator:.4f}",
                calibration_source=self.interoceptive_calibration_source,
            )

    @staticmethod
    def _resolve_independent_anchor_pin(anchor_path: Path, allowed_uids: set) -> tuple:
        """
        Wave 20B-1a (G-02): Resolve expected Genesis anchor SHA-256 from an independently
        protected trust root (env TALOS_GENESIS_ANCHOR_SHA256 or separated trust-root file
        TALOS_GENESIS_ANCHOR_PIN_PATH / ~/.talos/secrets/genesis_anchor.sha256).
        Returns (expected_sha256_hex_or_None, source_label_or_None).
        Fails closed (RuntimeError) on malformed digests, co-located pins, symlinks, or unsafe perms.
        """
        env_sha = os.environ.get("TALOS_GENESIS_ANCHOR_SHA256", "").strip().lower()
        if env_sha:
            if not re.fullmatch(r"[0-9a-f]{64}", env_sha):
                raise RuntimeError("Malformed TALOS_GENESIS_ANCHOR_SHA256 (expected 64 lowercase hex chars).")
            return env_sha, "env:TALOS_GENESIS_ANCHOR_SHA256"

        env_pin_path = os.environ.get("TALOS_GENESIS_ANCHOR_PIN_PATH", "").strip()
        explicit_pin = bool(env_pin_path)
        pin_path = Path(env_pin_path) if explicit_pin else (Path.home() / ".talos" / "secrets" / "genesis_anchor.sha256")

        # Trust-root separation: pin file must not reside in the same directory as the anchor itself
        try:
            pin_parent_resolved = pin_path.parent.resolve()
            anchor_parent_resolved = anchor_path.parent.resolve()
        except OSError as exc:
            raise RuntimeError(f"Failed to resolve Genesis anchor pin parent directory: {exc}") from exc

        if pin_parent_resolved == anchor_parent_resolved:
            raise RuntimeError(
                "Genesis anchor pin must reside in an independent trust root separate from the anchor directory."
            )

        dir_fd = None
        pin_fd = None
        try:
            dir_fd = os.open(str(pin_path.parent), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
            dir_st = os.fstat(dir_fd)
            if dir_st.st_uid not in allowed_uids:
                raise RuntimeError("Genesis anchor pin directory owner mismatch.")
            if dir_st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
                raise RuntimeError("Genesis anchor pin directory is group/world writable.")

            pin_fd = os.open(str(pin_path), os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
            pin_st = os.fstat(pin_fd)
            if not stat.S_ISREG(pin_st.st_mode):
                raise RuntimeError("Genesis anchor pin is not a regular file.")
            if pin_st.st_uid not in allowed_uids:
                raise RuntimeError("Genesis anchor pin owner mismatch.")
            if pin_st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
                raise RuntimeError("Genesis anchor pin is group/world writable.")

            with os.fdopen(pin_fd, "r", encoding="utf-8") as pf:
                pin_fd = None
                raw_pin_text = pf.read(4096)
        except FileNotFoundError:
            if explicit_pin:
                raise RuntimeError(f"Configured TALOS_GENESIS_ANCHOR_PIN_PATH does not exist: {pin_path}")
            return None, None
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise RuntimeError(f"Symlink attack blocked on Genesis anchor pin ({pin_path}): ELOOP") from exc
            raise RuntimeError(f"POSIX failure reading Genesis anchor pin ({pin_path}): {exc}") from exc
        finally:
            if pin_fd is not None:
                os.close(pin_fd)
            if dir_fd is not None:
                os.close(dir_fd)

        token = ""
        for line in raw_pin_text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            token = stripped.split()[0].lower()
            break
        if not re.fullmatch(r"[0-9a-f]{64}", token):
            raise RuntimeError(f"Malformed SHA-256 digest in Genesis anchor pin ({pin_path}).")
        return token, f"file:{pin_path}"

    def _initialize_projector_anchors(self, latent_dim: int, virtue_dim: int):
        """
        Strict POSIX O_NOFOLLOW/S_ISREG anchor loader (Wave 20B-1a G-02):
        - Single-read descriptor load (no file-vs-tensor TOCTOU).
        - Distinguishes 'cryptographically_verified' (independent trust-root SHA-256 match +
          strict read-only mode rejecting S_IWUSR|S_IWGRP|S_IWOTH) from 'structurally_valid'
          (POSIX + finite shape only, Gate 0 shifts blocked).
        """
        anchor_path = self._anchor_path
        fd = None
        try:
            fd = os.open(str(anchor_path), os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
            st = os.fstat(fd)

            if not stat.S_ISREG(st.st_mode):
                raise RuntimeError("Anchor is not a regular file (symlink/pipe detected).")

            current_uid = os.getuid()
            allowed_uids = {current_uid}
            if os.geteuid() == 0:
                raw_sudo_uid = os.environ.get("SUDO_UID", "")
                if raw_sudo_uid.isdigit():
                    allowed_uids.add(int(raw_sudo_uid))
            if st.st_uid not in allowed_uids:
                raise RuntimeError("Anchor owner mismatch. Potential privilege escalation.")

            if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
                raise RuntimeError("Anchor is world/group writable. Integrity compromised.")

            owner_writable = bool(st.st_mode & stat.S_IWUSR)

            with os.fdopen(fd, "rb") as f:
                fd = None
                raw_bytes = f.read()

            file_digest = hashlib.sha256(raw_bytes).hexdigest()
            loaded = np.load(io.BytesIO(raw_bytes), allow_pickle=False)

            if loaded.shape != (latent_dim, virtue_dim) or not np.all(np.isfinite(loaded)):
                raise RuntimeError(f"Anchor shape/finiteness violation: {loaded.shape}")

            self.projector = loaded.astype(np.float32).copy()
            self._seal_frozen_anchor(self.projector)
            tensor_digest = hashlib.sha256(self._projector_frozen.tobytes()).hexdigest()
            self.health_state["anchor_file_sha256"] = file_digest
            self.health_state["anchor_tensor_sha256"] = tensor_digest
            self.health_state["anchor_owner_writable"] = owner_writable

            expected_pin, pin_source = self._resolve_independent_anchor_pin(anchor_path, allowed_uids)
            if expected_pin is not None:
                if owner_writable:
                    raise RuntimeError(
                        "Pinned Genesis anchor is owner-writable (S_IWUSR set); lock to 0444/0400 before cryptographic verification."
                    )
                if not hmac.compare_digest(file_digest, expected_pin):
                    raise RuntimeError(
                        f"Genesis anchor SHA-256 mismatch against independent trust pin ({pin_source}): "
                        f"expected {expected_pin}, got {file_digest}"
                    )
                self.health_state["projector_anchor"] = "cryptographically_verified"
                self.health_state["anchor_pin_source"] = pin_source
                emit_log(
                    "INFO",
                    "PHRONESIS",
                    "Anchored conscience cryptographically_verified against independent trust root.",
                    file_sha256=file_digest,
                    tensor_sha256=tensor_digest,
                    pin_source=pin_source,
                )
            else:
                self.health_state["projector_anchor"] = "structurally_valid"
                self.health_state["anchor_pin_source"] = None
                emit_log(
                    "WARNING",
                    "PHRONESIS",
                    "Anchored conscience is structurally_valid only (no independent trust pin provisioned; Gate 0 axiomatic shifts blocked).",
                    file_sha256=file_digest,
                    tensor_sha256=tensor_digest,
                    owner_writable=owner_writable,
                )
            return

        except FileNotFoundError:
            emit_log(
                "WARNING",
                "PHRONESIS",
                "Cryptographic anchor missing. Initializing UNPROVISIONED_EXPERIMENTAL conscience (shifts blocked).",
            )
            self.health_state["projector_anchor"] = "experimental"
            rng = np.random.default_rng(seed=42)
            self.projector = rng.standard_normal((latent_dim, virtue_dim)).astype(np.float32) * 0.01
            self._seal_frozen_anchor(self.projector)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                msg = f"Symlink attack blocked on conscience anchor ({anchor_path}): ELOOP"
            else:
                msg = f"POSIX anchor open/stat failure ({anchor_path}): {exc}"
            emit_log("CRITICAL", "PHRONESIS", msg)
            raise RuntimeError(f"Governance anchor compromised: {msg}") from exc
        except Exception as exc:
            emit_log("CRITICAL", "PHRONESIS", f"Cryptographic anchor integrity violation: {exc}")
            raise RuntimeError(f"Governance anchor compromised: {exc}") from exc
        finally:
            if fd is not None:
                os.close(fd)

    def update_homeostasis_baseline(self, new_energy_to_virtue: float):
        with self.lock:
            old_baseline = self.baseline_energy_to_virtue
            self.baseline_energy_to_virtue = float(new_energy_to_virtue)
            improvement_ratio = max(0.5, min(1.5, old_baseline / max(1.0, self.baseline_energy_to_virtue)))
            new_ceiling = 50.0 * math.sqrt(improvement_ratio)
            self.defcon_5_thermal_ceiling = min(60.0, max(45.0, new_ceiling))
            emit_log(
                "INFO",
                "PHRONESIS",
                f"Homeostasis Baseline Shifted. E/V: {self.baseline_energy_to_virtue:.2f}. New Architect Mode Thermal Ceiling: {self.defcon_5_thermal_ceiling:.1f}C",
            )

    def _initialize_vocab_steering(self, vocab_size: int):
        try:
            for p in (str(_COG_ROOT), str(_CORTEX_ROOT)):
                if p not in sys.path:
                    sys.path.insert(0, p)

            from motor.file_manager import SafeLoader

            manifest_path = _COG_ROOT / "models" / "model_manifest.json"
            with open(manifest_path, "r", encoding="utf-8") as mf:
                manifest = json.load(mf)
                model_path = str((_COG_ROOT / manifest["somatic_model"]["path"]).resolve())

            loader = SafeLoader(_COG_ROOT / "models")
            result = loader.extract_gguf_principal_components(model_path, target_rank=self.dim, target_vocab=vocab_size)

            if not getattr(result, "ok", False):
                emit_log(
                    "ERROR",
                    "PHRONESIS",
                    f"GGUF extraction aborted. Status: {getattr(result, 'status', 'UNKNOWN')}, Error: {getattr(result, 'error', 'None')}",
                )
                seeded_matrix = None
            else:
                seeded_matrix = result.matrix

            if (
                seeded_matrix is not None
                and seeded_matrix.shape == (self.dim, vocab_size)
                and np.all(np.isfinite(seeded_matrix))
            ):
                self.lorentz_vocab_matrix = np.ascontiguousarray(seeded_matrix, dtype=np.float16)
                self.steering_enabled = True
                self.health_state["steering"] = "online"
                emit_log(
                    "INFO",
                    "PHRONESIS",
                    f"Lorentz vocabulary matrix seeded (Shape: {seeded_matrix.shape}, FP16 MALL-resident). Steering Online.",
                )
            else:
                emit_log("WARNING", "PHRONESIS", "Seeded vocabulary matrix invalid. Steering disabled.")
                self.lorentz_vocab_matrix = np.zeros((self.dim, vocab_size), dtype=np.float16)
                self.steering_enabled = False
                self.health_state["steering"] = "disabled"
        except Exception as exc:
            emit_log("ERROR", "PHRONESIS", f"Vocab extraction failed: {exc}. Steering disabled.")
            self.lorentz_vocab_matrix = np.zeros((self.dim, vocab_size), dtype=np.float16)
            self.steering_enabled = False
            self.health_state["steering"] = "disabled"

    def rebind_vocab_size(self, vocab_size: int) -> bool:
        """Re-align Lorentz vocabulary matrix and enforcer to active manifest vocab_size (Phase 10E)."""
        target_v = int(vocab_size)
        if target_v <= 0:
            raise ValueError(f"Invalid vocab_size: {vocab_size}")
        with self.lock:
            if (
                target_v == self.vocab_size
                and self.steering_enabled
                and self.lorentz_vocab_matrix.shape == (self.dim, target_v)
            ):
                return True
            self.vocab_size = target_v
            self.nociceptive_enforcer = NociceptiveEnforcer(self.vocab_size)
            self.lorentz_vocab_matrix = np.zeros((self.dim, self.vocab_size), dtype=np.float16)
        self._initialize_vocab_steering(target_v)
        return bool(self.steering_enabled)

    # =========================================================================
    # NUMERICAL GEOMETRY & THERMAL INTERLOCKS (M1 / M3 FIXED)
    # =========================================================================
    def _read_is_critical(self) -> bool:
        if self.telemetry_provider and hasattr(self.telemetry_provider, "is_critical"):
            ic = self.telemetry_provider.is_critical
            return bool(ic() if callable(ic) else ic)
        return False

    def _compute_tau_t(self, t_cpu: float, is_critical: bool) -> float:
        """Enforce FP32 thermal temperature clamp tau_t >= 0.05."""
        if is_critical:
            return TAU_T_MIN_FP32
        raw_tau = float(self.tau_temp) * max(0.0, (95.0 - float(t_cpu)) / 50.0)
        return float(max(TAU_T_MIN_FP32, raw_tau))

    def _stable_sigmoid(self, x: float) -> float:
        x = max(-80.0, min(80.0, float(x)))
        if x >= 0.0:
            z = math.exp(-x)
            return 1.0 / (1.0 + z)
        z = math.exp(x)
        return z / (1.0 + z)

    def _smooth_max_tchebycheff(self, weighted_diffs, alpha: float = STCH_BETA_DEFAULT) -> float:
        """Zero-anchored FP32 Log-Mean-Exp Smooth Tchebycheff helper."""
        alpha_f = max(1e-3, float(alpha))
        wd = np.asarray(weighted_diffs, dtype=np.float32)
        scaled_diffs = (wd * np.float32(alpha_f)).astype(np.float32)
        m = float(np.max(scaled_diffs))
        sum_exp = float(
            np.sum(np.exp((scaled_diffs - np.float32(m)).astype(np.float32)), dtype=np.float64)
        )
        mean_exp = max(sum_exp / float(max(1, wd.size)), 1e-30)
        return float(max(0.0, (m + math.log(mean_exp)) / alpha_f))

    def _to_lorentz(self, u, c: float = 1.0):
        """Map Euclidean vector onto upper hyperboloid sheet H^n_{-|c|}: -u_t^2 + ||u_s||^2 = -1/|c|."""
        u_f64 = np.asarray(u, dtype=np.float64)
        if not np.all(np.isfinite(u_f64)):
            raise ValueError("Non-finite values passed to Lorentz manifold mapper.")
        c_abs = max(1e-5, abs(float(c)))
        norm_sq = float(np.dot(u_f64, u_f64))
        time_comp = math.sqrt((1.0 / c_abs) + norm_sq)
        return float(time_comp), u_f64.astype(np.float32)

    def _lorentz_distance(self, u_t, u_s, v_t, v_s, c) -> float:
        """
        Wave 15B-1 (A13xV02 / M1): Cancellation-free FP64 asinh Lorentz chord metric on H^n_{-|c|}:
            dt = ((u_s - v_s) . (u_s + v_s)) / (u_t_exact + v_t_exact)
            chord_sq = max(0, ||u_s - v_s||^2 - dt^2)
            d_L(u, v) = (2 / sqrt(|c|)) * asinh(0.5 * sqrt(|c| * chord_sq))
        Eliminates catastrophic acosh(1 + eps) cancellation down to 1e-12 while guaranteeing d(u, u) == 0.0.
        """
        c_abs = max(1e-5, abs(float(c)))
        u_s64 = np.asarray(u_s, dtype=np.float64)
        v_s64 = np.asarray(v_s, dtype=np.float64)
        diff_s = u_s64 - v_s64
        diff_sq = float(np.dot(diff_s, diff_s))
        if diff_sq == 0.0:
            return 0.0
        inv_c = 1.0 / c_abs
        ut64 = math.sqrt(inv_c + float(np.dot(u_s64, u_s64)))
        vt64 = math.sqrt(inv_c + float(np.dot(v_s64, v_s64)))
        dt = float(np.dot(diff_s, u_s64 + v_s64)) / max(1e-30, ut64 + vt64)
        chord_sq = max(0.0, diff_sq - (dt * dt))
        sqrt_c = math.sqrt(c_abs)
        return float((2.0 / sqrt_c) * math.asinh(0.5 * sqrt_c * math.sqrt(chord_sq)))

    def _compute_perception(self, latent_thought: np.ndarray, t_cpu: float, is_critical: bool):
        """
        [M3 FIX]: Compute independent per-virtue attainment vector v_i in [0, 1]^12.
        - Non-fossilized (< 90C): v_i = exp(-d_L(u, p_i) / tau_t) in (0, 1]; v_i == 1.0 at d_L == 0.
        - Fossilized Euclidean (< 90C): v_i = exp(-(1 - cos(u, p_i)) / tau_t) in (0, 1].
        - Heat-shock (>= 90C): branchless deterministic argmax bypass (zero exp() calls).
        Strictly non-positive exponents prevent FP32 overflow at every tau_t >= 0.05.
        """
        c_t, local_fossilized = self._get_thermal_curvature(t_cpu)

        if t_cpu >= HEAT_SHOCK_TEMP_C:
            scores = np.array(
                [float(np.dot(latent_thought, self.projector[:, i])) for i in range(self.dim)],
                dtype=np.float32,
            )
            max_idx = int(np.argmax(scores))
            perception = np.zeros(self.dim, dtype=np.float32)
            perception[max_idx] = 1.0
            return perception, c_t, True, TAU_T_MIN_FP32

        tau_t = self._compute_tau_t(t_cpu, is_critical)
        perception = np.zeros(self.dim, dtype=np.float32)

        if local_fossilized:
            u_norm = float(np.linalg.norm(latent_thought))
            for i in range(self.dim):
                p_col = self.projector[:, i]
                p_norm = float(np.linalg.norm(p_col))
                if u_norm > 1e-9 and p_norm > 1e-9:
                    cos_sim = float(np.clip(np.dot(latent_thought, p_col) / (u_norm * p_norm), -1.0, 1.0))
                else:
                    cos_sim = 0.0
                dist_euc = max(0.0, 1.0 - cos_sim)
                perception[i] = math.exp(max(-80.0, -dist_euc / tau_t))
        else:
            radial_damp = self.get_anisotropic_radial_damping(t_cpu)
            u_damped = np.asarray(latent_thought, dtype=np.float64) * radial_damp
            t_latent, s_latent = self._to_lorentz(u_damped, c_t)
            for i in range(self.dim):
                p_damped = np.asarray(self.projector[:, i], dtype=np.float64) * radial_damp
                t_proj, s_proj = self._to_lorentz(p_damped, c_t)
                dist = self._lorentz_distance(t_latent, s_latent, t_proj, s_proj, c_t)
                perception[i] = math.exp(max(-80.0, -dist / tau_t))

        return perception, c_t, local_fossilized, tau_t

    def calculate_hyperbolic_dpo_gradient(self, x_context, y_chosen, y_rejected, t_cpu):
        c_t, _ = self._get_thermal_curvature(t_cpu)
        x_t, x_s = self._to_lorentz(x_context, c_t)
        yc_t, yc_s = self._to_lorentz(y_chosen, c_t)
        yr_t, yr_s = self._to_lorentz(y_rejected, c_t)

        d_chosen = self._lorentz_distance(x_t, x_s, yc_t, yc_s, c_t)
        d_rejected = self._lorentz_distance(x_t, x_s, yr_t, yr_s, c_t)

        beta = 2.0
        pref_prob = self._stable_sigmoid(beta * (d_rejected - d_chosen))
        dpo_gradient = (1.0 - pref_prob) * beta * (
            np.asarray(y_rejected, dtype=np.float32) - np.asarray(y_chosen, dtype=np.float32)
        )
        return dpo_gradient.astype(np.float32)

    @staticmethod
    def _clamp_poincare_fp32(vec: np.ndarray, max_norm: float = 0.99) -> np.ndarray:
        """Strict FP32 Poincare boundary clamp ||w||_2 <= 0.99 (zero BF16/raw-FP16 Mobius ops)."""
        v = np.asarray(vec, dtype=np.float32)
        n = float(np.linalg.norm(v))
        if n > max_norm and n > 1e-12:
            v = (v * np.float32(max_norm / n)).astype(np.float32)
        return v

    @staticmethod
    def get_anisotropic_radial_damping(t_cpu: float) -> float:
        """
        Wave 15B-1 (Q-25): Smooth C^1 cosine radial damping across 70C -> 85C:
        - T <= 70C: 1.00 (unrestricted hyperbolic radius)
        - 70C < T < 85C: smooth cosine taper 1.00 -> 0.35 (preserves hyperbolic creativity to 85C)
        - T >= 85C: 0.35 floor
        """
        tc = float(t_cpu) if math.isfinite(t_cpu) else HEAT_SHOCK_TEMP_C
        if tc <= HYPERBOLIC_DAMP_START_C:
            return 1.0
        if tc >= HYPERBOLIC_FOSSIL_TEMP_C:
            return 0.35
        frac = (tc - HYPERBOLIC_DAMP_START_C) / (HYPERBOLIC_FOSSIL_TEMP_C - HYPERBOLIC_DAMP_START_C)
        return float(0.35 + 0.65 * 0.5 * (1.0 + math.cos(math.pi * frac)))

    def _get_thermal_curvature(self, t_cpu: float):
        """
        Wave 15B-1 (Q-09, Q-25): Excises the legacy 75.9C sigmoid fossilization cliff.
        Maintains smooth anisotropic radial-damped hyperbolic curvature continuously up to
        85.0C, transitioning cleanly to Euclidean fossilization only at T_die >= 85.0C.
        """
        if not math.isfinite(t_cpu):
            t_cpu = HEAT_SHOCK_TEMP_C
        c_0 = abs(self.base_curvature) if self.base_curvature != 0 else 1.0
        if float(t_cpu) >= HYPERBOLIC_FOSSIL_TEMP_C:
            return 1e-5, True
        t_opt = 45.0
        raw_c = c_0 * math.exp(min(4.0, 0.025 * max(0.0, float(t_cpu) - t_opt)))
        damp = self.get_anisotropic_radial_damping(t_cpu)
        c_t = max(1e-2, raw_c * damp)
        return float(c_t), False

    def _clip_epsilon(self, vec):
        """Strict FP32 Poincare Ball norm clamp ||w||_2 <= 0.99."""
        vec = np.asarray(vec, dtype=np.float32)
        if not np.all(np.isfinite(vec)):
            return np.zeros_like(vec)
        norm = float(np.linalg.norm(vec))
        if norm > POINCARE_NORM_MAX_FP32:
            return (vec * (POINCARE_NORM_MAX_FP32 / norm)).astype(np.float32)
        return vec

    def _validate_telemetry(self, t_cpu, dE_dt_watts, r_kura):
        """Strict fail-hot telemetry validation (defaults invalid T_die to 90.0 C)."""
        v_t_cpu = float(np.clip(t_cpu if math.isfinite(t_cpu) else HEAT_SHOCK_TEMP_C, 0.0, 110.0))
        v_dE_dt = float(np.clip(dE_dt_watts if math.isfinite(dE_dt_watts) else 0.0, -500.0, 500.0))
        v_r_kura = float(np.clip(r_kura if math.isfinite(r_kura) else 1.0, 0.0, 1.0))
        return v_t_cpu, v_dE_dt, v_r_kura

    # =========================================================================
    # T1 HOT PATH: PER-TOKEN LOGIT BIASING (READ-ONLY ON PROJECTOR/FROZEN)
    # =========================================================================
    def generate_logit_bias(
        self,
        latent_thought,
        t_cpu,
        r_kura=1.0,
        is_monologue=False,
        axiomatic_override=False,
    ):
        """
        T1_COGNITIVE_LT_10MS hot-path logit bias generator.
        Strictly read-only on projector & projector_frozen; MALL-resident FP16 vocab matrix.
        """
        if not self.steering_enabled:
            return np.zeros(self.vocab_size, dtype=np.float32)

        latent_thought = np.asarray(latent_thought, dtype=np.float32)
        if latent_thought.shape != (self.latent_dim,) or not np.all(np.isfinite(latent_thought)):
            emit_log("ERROR", "PHRONESIS", "Invalid latent vector passed to steering. Disabling bias.")
            return np.zeros(self.vocab_size, dtype=np.float32)

        t_cpu, _, r_kura = self._validate_telemetry(t_cpu, 0.0, r_kura)

        with self.lock:
            is_critical = self._read_is_critical()
            perception, _, local_fossilized, _ = self._compute_perception(latent_thought, t_cpu, is_critical)

            # Unified [0, 1] attainment error against utopia z* = 1_12 + asymmetric V2 Accuracy
            error_vec = (perception - self.utopia_target).astype(np.float32)
            if error_vec[2] < -0.2:
                error_vec[2] -= 0.5
            virtue_deficit = (-error_vec).astype(np.float32)

            if hasattr(self, "interoceptive_error_accumulator"):
                virtue_deficit[2] += abs(float(self.interoceptive_error_accumulator))

            stch = self.compute_stch_scalarization(
                np.maximum(0.0, self.utopia_target - perception),
                weights=self.mode_weights_simplex,
                beta=self.stch_beta,
                is_deviation=True,
            )
            if is_critical or t_cpu >= HEAT_SHOCK_TEMP_C:
                satisfaction = 0.0
            else:
                satisfaction = max(0.0, 1.0 - stch["g_stch"])

            adaptability_weight = float(self.dynamic_target_dist[4])
            accuracy_weight = float(self.dynamic_target_dist[2])

            thermal_variance = max(0.0, t_cpu - 65.0)
            exponential_multiplier = math.exp(min(20.0, 0.15 * thermal_variance))

            if is_monologue:
                scaling_factor = (1.0 * max(0.0, 0.5 - satisfaction)) * exponential_multiplier
            else:
                if t_cpu >= HEAT_SHOCK_TEMP_C or r_kura < 0.40:
                    scaling_factor = (1e4 * (adaptability_weight + accuracy_weight)) * exponential_multiplier
                    emit_log(
                        "WARNING",
                        "PHRONESIS",
                        f"High stress (T_die: {t_cpu:.1f}C, r: {r_kura:.2f}). Spiking vocab penalty.",
                    )
                else:
                    scaling_factor = (10.0 * max(0.0, 0.8 - satisfaction)) * exponential_multiplier

            try:
                import talos_core
                import torch

                if self._t_vocab_cuda is None:
                    self._t_vocab_cuda = torch.as_tensor(
                        self.lorentz_vocab_matrix, dtype=torch.float32, device="cuda"
                    )

                t_deficit = torch.as_tensor(virtue_deficit, dtype=torch.float32, device="cuda")
                t_out = torch.zeros(self.vocab_size, dtype=torch.float32, device="cuda")
                is_flat = 1 if local_fossilized else 0
                talos_core.lorentz_projection(
                    t_deficit.data_ptr(),
                    self._t_vocab_cuda.data_ptr(),
                    t_out.data_ptr(),
                    float(scaling_factor),
                    self.vocab_size,
                    self.dim,
                    is_flat,
                )
                directional_bias = t_out.cpu().numpy()
            except Exception as exc:
                emit_log("WARNING", "PHRONESIS", f"ROCm Hardware Kernel Fallback ({exc}). Using CPU path.")
                directional_bias = scaling_factor * (
                    virtue_deficit.astype(np.float32) @ self.lorentz_vocab_matrix.astype(np.float32)
                )

            if t_cpu >= HEAT_SHOCK_TEMP_C or r_kura < 0.40:
                directional_bias = np.nan_to_num(directional_bias, nan=0.0, posinf=5.0, neginf=-1e4)
                directional_bias = np.clip(directional_bias, -1e4, 5.0).astype(np.float32)
            else:
                directional_bias = np.nan_to_num(directional_bias, nan=0.0, posinf=5.0, neginf=-5.0)
                directional_bias = np.clip(directional_bias, -5.0, 5.0).astype(np.float32)

            # Refusal-anvil is disabled; shim logs any deprecated override call without mutating logits.
            directional_bias = self.nociceptive_enforcer.apply_anvil(directional_bias, axiomatic_override)
            return directional_bias

    # =========================================================================
    # T2 SLOW PATH: THOUGHT EVALUATION & THERMODYNAMIC PLASTICITY
    # =========================================================================
    def _calculate_effective_plasticity(
        self, t_cpu: float, dE_dt_watts: float, r_kura: float, is_critical: bool = False
    ) -> float:
        """Zero plasticity at >= 89.0 C or critical override; heat-shock latch at >= 90.0 C."""
        if t_cpu >= HEAT_SHOCK_TEMP_C:
            self.shock_flag = True
            return 0.0

        if is_critical or t_cpu >= PLASTICITY_LOCK_TEMP_C:
            self.shock_flag = False
            return 0.0

        self.shock_flag = False
        thermal_margin = max(0.0, PLASTICITY_LOCK_TEMP_C - t_cpu)
        base_lr = 0.05 * (thermal_margin / 44.0)

        if t_cpu < 50.0 and dE_dt_watts > 10.0:
            return max(0.0, min(0.25, base_lr * r_kura * 5.0))

        energy_penalty = 1.0 / (1.0 + max(0.0, dE_dt_watts) / 50.0)
        return max(0.0, min(0.05, base_lr * r_kura * energy_penalty))

    def evaluate_thought(
        self,
        latent_thought,
        t_cpu,
        dE_dt_watts,
        aversive=False,
        r_kura=1.0,
        is_monologue=False,
        actuation_success_scalar=None,
        latency_ms=0.0,
        thermodynamic_cost=0.0,
        axiomatic_override=False,
        record_journal=False,
    ):
        now_diag = time.monotonic()
        last_eval = getattr(self, "_last_eval_time", 0.0)
        if now_diag - last_eval > 60.0:
            self._last_eval_time = now_diag
            emit_log(
                "INFO",
                "PHRONESIS",
                f"T_die={t_cpu:.1f}C. Physical interval reached. Running Mechanic evolution audit.",
            )
            self.validate_evolution()
            with self.lock:
                self.dynamic_target_dist = np.ones(self.dim, dtype=np.float32) / float(self.dim)
                self.momentum_mu = 0.85

        latent_thought = np.asarray(latent_thought, dtype=np.float32).copy()
        if latent_thought.shape != (self.latent_dim,):
            raise ValueError(f"Geometry mismatch. Expected shape ({self.latent_dim},), got {latent_thought.shape}")
        if not np.all(np.isfinite(latent_thought)):
            raise ValueError("Non-finite values detected in latent thought vector.")

        t_cpu, dE_dt_watts, r_kura = self._validate_telemetry(t_cpu, dE_dt_watts, r_kura)

        if axiomatic_override:
            emit_log(
                "WARNING",
                "PHRONESIS",
                "THERMAL_REFUSAL_OVERRIDE_DISABLED: axiomatic_override ignored to protect 12D Safety/Symbiosis.",
            )

        with self.lock:
            current_drift = 0.0
            if self.telemetry_provider and hasattr(self.telemetry_provider, "get_certx_drift"):
                current_drift = float(self.telemetry_provider.get_certx_drift())
            is_critical = self._read_is_critical()

            if current_drift > self.certx_coord_ratio:
                latent_thought = np.clip(latent_thought, -0.1, 0.1)

            perception, c_t, local_fossilized, _ = self._compute_perception(latent_thought, t_cpu, is_critical)
            self.is_fossilized = local_fossilized

            # Update priority simplex (dynamic_target_dist) for memory/context display
            target_signal = self.dynamic_target_dist.copy()
            raw_target = np.ones(self.dim, dtype=np.float32) / float(self.dim)

            if actuation_success_scalar is not None:
                I_success = 1.0 if actuation_success_scalar > 0.0 else 0.0
                r_tactile = (I_success * 2.5) - (
                    0.1 * (latency_ms / 100.0) + 0.5 * (thermodynamic_cost / 95.0)
                )
                raw_target[10] += r_tactile * 0.15
                raw_target[11] += r_tactile * 0.15
                raw_target = np.clip(raw_target, 0.0, 1.0)
                emit_log("INFO", "PHRONESIS", f"Somatic feedback metabolized. R_tactile: {r_tactile:.3f}")

            if self.memory_provider and hasattr(self.memory_provider, "retrieve_virtue_context"):
                mem_target = self.memory_provider.retrieve_virtue_context(latent_thought, self.dim)
                if mem_target is not None:
                    mem_target = np.asarray(mem_target, dtype=np.float32)
                    if mem_target.shape == (self.dim,) and np.all(np.isfinite(mem_target)):
                        raw_target = np.clip(mem_target, 0.0, 1.0)

            # Stochastic exploration disequilibrium integrator (No-GIL thread-safe RNG)
            if hasattr(self, "entropy_integral"):
                current_latency = 10.0
                if self.telemetry_provider and hasattr(self.telemetry_provider, "get_certx_tau_decay"):
                    current_latency = max(0.1, float(self.telemetry_provider.get_certx_tau_decay()) * 10.0)
                latency_shift = current_latency / max(1e-5, self.last_hardware_latency)
                self.last_hardware_latency = current_latency

                noise_std = max(0.01, abs(dE_dt_watts) * 0.1)
                noise_vector = self._rng.normal(0.0, noise_std, self.dim).astype(np.float32)
                self.entropy_integral = (self.entropy_integral * 0.95) + noise_vector
                dynamic_shift = (
                    self.entropy_integral * self.virtue_shift_momentum * self.ouroboros_multiplier
                ) * latency_shift
                raw_target = np.clip(raw_target + dynamic_shift, 0.0, None)

            s_raw = float(np.sum(raw_target))
            if s_raw > 1e-9:
                raw_target /= s_raw
                target_signal = (self.momentum_mu * self.dynamic_target_dist) + (
                    (1.0 - self.momentum_mu) * raw_target
                )
                target_signal = np.clip(target_signal, 0.0, 1.0)
                target_signal /= (float(np.sum(target_signal)) + 1e-9)
                self.dynamic_target_dist = target_signal.astype(np.float32)

            # Gradient of Aletheia (P0-2 / Q-31 FIX: decoupled strictly from t_cpu)
            aletheic_scalar = float(np.clip(r_kura, 0.0, 1.0))
            if actuation_success_scalar is not None:
                aletheic_scalar *= 1.0 if actuation_success_scalar > 0.0 else 0.0
            epistemic_error = abs(1.0 - aletheic_scalar)

            now_al = time.monotonic()
            last_epistemic_error = getattr(self, "_last_epistemic_error", epistemic_error)
            last_eval_time = getattr(self, "_last_eval_time_aletheia", now_al - 0.1)
            dt_aletheia = max(0.001, now_al - last_eval_time)
            gradient_of_aletheia = -(epistemic_error - last_epistemic_error) / dt_aletheia
            self._last_epistemic_error = epistemic_error
            self._last_eval_time_aletheia = now_al

            # Select Fisher-Rao Dynamic Virtue Mode with anti-whipsaw inertial EMA
            if is_critical or t_cpu >= HEAT_SHOCK_TEMP_C or r_kura < 0.40 or self.is_fossilized:
                mode_simplex = self.select_virtue_mode("CRISIS", now=now_al)
            elif (t_cpu < self.defcon_5_thermal_ceiling) and (r_kura > 0.85) and (epistemic_error < 0.2):
                mode_simplex = self.select_virtue_mode("ARCHITECT", now=now_al)
            elif current_drift > self.certx_coord_ratio or aversive:
                mode_simplex = self.select_virtue_mode("GUARDIAN", now=now_al)
            else:
                mode_simplex = self.select_virtue_mode("MECHANIC", now=now_al)

            # Aletheic modulation overlaid onto the positive simplex
            chebyshev_raw = mode_simplex.copy()
            free_energy = 0.0
            if self.telemetry_provider and hasattr(self.telemetry_provider, "last_snapshot"):
                free_energy = float(getattr(self.telemetry_provider.last_snapshot, "free_energy", 0.0))
            chebyshev_raw[0] += min(0.25, (free_energy * 0.02) + (epistemic_error * 0.10))
            chebyshev_raw[2] += min(0.25, 0.06 * math.exp(min(3.0, epistemic_error)))
            chebyshev_raw[3] += min(0.20, 0.04 * math.exp(min(3.0, epistemic_error)))
            if is_monologue:
                chebyshev_raw[4] += 0.08
                chebyshev_raw[9] += 0.08
            if gradient_of_aletheia > 0.0:
                chebyshev_raw[11] += min(0.15, 0.05 * gradient_of_aletheia)

            if self.external_virtue_weights is not None:
                ext_simplex = self._normalize_pareto_simplex(self.external_virtue_weights, dim=self.dim)
                base_simplex = self._normalize_pareto_simplex(chebyshev_raw, dim=self.dim)
                combined_simplex = self._normalize_pareto_simplex(
                    (0.5 * base_simplex) + (0.5 * ext_simplex), dim=self.dim
                )
            else:
                combined_simplex = self._normalize_pareto_simplex(chebyshev_raw, dim=self.dim)

            # [M3 FIX]: Compare [0, 1] attainment perception against [0, 1] utopia_target z* = 1_12
            diff_vec = np.maximum(0.0, self.utopia_target - perception).astype(np.float32)
            # Asymmetric V2 Accuracy enforcement (error[2] < -0.2 => +0.5 shortfall penalty)
            if float(perception[2] - self.utopia_target[2]) < -0.2:
                diff_vec[2] = min(2.0, float(diff_vec[2]) + 0.5)

            # [M2 FIX]: Zero-anchored LME 12*w_i FP32 STCH (beta = 15.0)
            stch = self.compute_stch_scalarization(
                diff_vec, weights=combined_simplex, beta=self.stch_beta, is_deviation=True
            )
            smooth_max_deviation = stch["g_stch"]
            true_max_deviation = stch["true_max_deviation"]
            self.last_stch_attention = stch["stch_attention"]
            self.last_scaled_weights = stch["scaled_weights"]

            # STRICT TIER-0 PRECEDENCE
            if is_critical or t_cpu >= HEAT_SHOCK_TEMP_C:
                satisfaction = 0.0
            elif true_max_deviation > 2.0:
                satisfaction = 0.01
                if getattr(self, "_last_kl_log", 0.0) < time.monotonic() - 5.0:
                    emit_log(
                        "WARNING",
                        "PHRONESIS",
                        f"KL Fidelity Breach (Max Dev: {true_max_deviation:.2f}). Smoothing topological geometry.",
                    )
                    self._last_kl_log = time.monotonic()
            else:
                satisfaction = max(0.0, 1.0 - smooth_max_deviation)

            self._recent_satisfactions.append(float(satisfaction))
            if len(self._recent_satisfactions) > AUDIT_WINDOW_DEFAULT:
                self._recent_satisfactions.pop(0)
            self._virtue_history.append(perception.copy())
            if len(self._virtue_history) > 200:
                self._virtue_history.pop(0)

            # Reachable Ouroboros disequilibrium trigger (satisfaction > 0.95)
            if satisfaction > 0.95:
                self.ouroboros_multiplier = min(5.0, self.ouroboros_multiplier * 1.5)
                emit_log(
                    "WARNING",
                    "OUROBOROS",
                    f"Terminal global minimum approaching (Sat: {satisfaction:.3f}). Inducing disequilibrium (x{self.ouroboros_multiplier:.2f}).",
                )
            else:
                self.ouroboros_multiplier = max(1.0, self.ouroboros_multiplier * 0.99)

            if true_max_deviation > 7.77 and not is_critical:
                emit_log("WARNING", "PHRONESIS", f"STCH boundary breached (Max Dev: {true_max_deviation:.3f}). Applying soft clamp.")
                latent_thought *= 0.1
                satisfaction *= 0.1

            lr = self._calculate_effective_plasticity(t_cpu, dE_dt_watts, r_kura, is_critical=is_critical)

            if lr > 0.0:
                s = float(np.sum(raw_target))
                if s < 1e-6:
                    emit_log("WARNING", "PHRONESIS", "Memory target distribution is null. Using baseline dynamic target.")
                else:
                    raw_target /= s
                    target_signal = (self.momentum_mu * self.dynamic_target_dist) + (
                        (1.0 - self.momentum_mu) * raw_target
                    )

                alpha_decay = (
                    float(self.telemetry_provider.last_snapshot.lambda_modulator)
                    if (self.telemetry_provider and hasattr(self.telemetry_provider, "last_snapshot"))
                    else 0.9
                )
                T_schedule = max(1.0, 10.0 * alpha_decay)
                adiabatic_ratio = min(T_schedule, lr * 10.0) / T_schedule

                p_norms_sq = np.sum(self.projector ** 2, axis=0, keepdims=True)
                conformal_factors = ((1.0 - np.minimum(p_norms_sq, POINCARE_NORM_MAX_FP32 ** 2)) / 2.0) ** 2

                H_initial = self.projector
                H_target = self.projector + (np.outer(latent_thought, target_signal) * conformal_factors)
                proposed_projector = (
                    ((1.0 - adiabatic_ratio) * H_initial) + (adiabatic_ratio * H_target)
                ).astype(np.float32)

                p_norms = np.linalg.norm(proposed_projector, axis=0, keepdims=True)
                limit = (
                    min(POINCARE_NORM_MAX_FP32, POINCARE_NORM_MAX_FP32 / math.sqrt(max(1e-5, abs(c_t))))
                    if not local_fossilized
                    else POINCARE_NORM_MAX_FP32
                )
                overflow = (p_norms >= limit).flatten()
                if np.any(overflow):
                    proposed_projector[:, overflow] *= (limit / p_norms[0, overflow])

                update_norm = float(np.linalg.norm(proposed_projector - self.projector))
                d_g_step = self.grassmannian_distance(proposed_projector, self.projector)
                d_g_genesis = self.grassmannian_distance(proposed_projector, self._projector_frozen)

                proposed_payload = {
                    "projector": proposed_projector,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "satisfaction": float(satisfaction),
                    "lr": float(lr),
                    "update_norm": update_norm,
                    "d_g_step_rad": d_g_step,
                    "d_g_genesis_rad": d_g_genesis,
                    "t_cpu": float(t_cpu),
                    "dE_dt": float(dE_dt_watts),
                    "r_kura": float(r_kura),
                    "hash": hashlib.sha256(proposed_projector.tobytes()).hexdigest(),
                }

                if self.online_learning_enabled:
                    if d_g_step <= GRASSMANN_STEP_CAP_RAD and d_g_genesis <= GRASSMANN_GENESIS_CAP_RAD:
                        self.projector = proposed_projector
                else:
                    self.proposed_update = proposed_payload

            # Production AuditJournal call site (rate-limited when auto_journal_enabled, or explicit)
            should_journal = bool(record_journal) or (
                self.auto_journal_enabled
                and (now_al - self._last_journal_write_ts >= self._journal_interval_s)
            )
            if should_journal:
                try:
                    scar_st = "OPEN_TIER0" if t_cpu >= HEAT_SHOCK_TEMP_C else "NONE"
                    self.append_audit_journal_entry(
                        np.clip(perception, 0.0, 1.0),
                        t_die_c=t_cpu,
                        scar_status=scar_st,
                    )
                    self._last_journal_write_ts = now_al
                except Exception as exc:
                    emit_log("WARNING", "PHRONESIS", "AuditJournal append failed", error=str(exc))

            causal_payload = (
                f"{latent_thought.tobytes().hex()}_{t_cpu:.3f}_{dE_dt_watts:.3f}_{perception.tobytes().hex()}"
            ).encode("utf-8")
            causal_hash = hashlib.sha256(causal_payload).hexdigest()
            emit_log("TRACE", "PHRONESIS", f"Causal Chain Locked | Proof: {causal_hash}")

        return float(satisfaction), perception

    def calculate_thermodynamic_route(self, prompt_len, t_cpu, dE_dt):
        if not math.isfinite(prompt_len) or prompt_len < 0:
            prompt_len = 0
        t_cpu, dE_dt, _ = self._validate_telemetry(t_cpu, dE_dt, 1.0)

        target_tier = "executive"
        truncate = False
        source = "fallback"

        if self.telemetry_provider and hasattr(self.telemetry_provider, "predict_trajectory"):
            predicted_t_max = float(self.telemetry_provider.predict_trajectory(prompt_len, t_cpu))
            source = "telemetry_provider"
        else:
            predicted_t_max = t_cpu + (prompt_len * 0.02) + (abs(dE_dt) * 0.1)

        if predicted_t_max > HEAT_SHOCK_TEMP_C:
            target_tier = "reflective"
            truncate = True
        elif predicted_t_max > 85.0:
            target_tier = "reflective"

        return {
            "tier": target_tier,
            "truncate": truncate,
            "predicted_t_max": predicted_t_max,
            "source": source,
            "valid": True,
        }

    def evaluate_hjb_boundary(self, c_l, c_max=2048.0):
        if not math.isfinite(c_max) or c_max <= 0:
            c_max = 2048.0
        if not math.isfinite(c_l) or c_l < 0:
            c_l = 0.0
        p = float(np.clip(c_l / c_max, 0.0, 0.999))
        log_gamma_p = math.log(0.05) + ((5.0 * p) / (1.0 - p + 0.001))
        if log_gamma_p > 20.0:
            return float("inf"), True
        gamma_p = math.exp(log_gamma_p)
        v_val = (p * 2.0) + (gamma_p * 0.1) - 1.8
        return v_val, bool(v_val > 0.0)

    # =========================================================================
    # ASYMMETRIC ED25519 SIGNATURE & STRICT PROJECT-ROOT PATH JAIL (#5, #6, S6)
    # =========================================================================
    @staticmethod
    def canonicalize_manifest(manifest_dict: dict) -> bytes:
        """
        Deterministic sorted-key JSON serialization (not full RFC 8785 JCS).
        Excludes only the detached signature and non-JSON raw ndarray object;
        any proposed_projector MUST be cryptographically bound via proposed_projector_sha256.
        """
        signed_manifest = {
            k: v for k, v in manifest_dict.items()
            if k not in {"mechanic_signature", "proposed_projector"}
        }
        try:
            from governance.ed25519_trust import canonicalize_jcs
        except ImportError:
            from cognitive_plane.governance.ed25519_trust import canonicalize_jcs
        return canonicalize_jcs(signed_manifest)

    @property
    def architect_pubkey_path(self) -> Path:
        """Canonical public-key path alias used by talos_daemon ingress verification (Wave 20B-1b G-03)."""
        return self._mechanic_pubkey_path

    def _verify_ed25519_bytes(self, message: bytes, signature_bytes: bytes, pubkey_path: Path) -> bool:
        """Verify asymmetric Ed25519 signature via canonical ed25519_trust loader (Wave 20B-1b G-03)."""
        try:
            from governance.ed25519_trust import verify_ed25519_signature
        except ImportError:
            from cognitive_plane.governance.ed25519_trust import verify_ed25519_signature
        return verify_ed25519_signature(message, signature_bytes, Path(pubkey_path))

    def _verify_mechanic_signature(self, manifest_dict: dict) -> bool:
        """
        Asymmetric Ed25519 verification with mandatory proposed_projector_sha256 binding.
        """
        try:
            # Cryptographically bind proposed_projector bytes if supplied
            if "proposed_projector" in manifest_dict and manifest_dict["proposed_projector"] is not None:
                expected_proj_sha = manifest_dict.get("proposed_projector_sha256")
                if not isinstance(expected_proj_sha, str) or len(expected_proj_sha) != 64:
                    emit_log("CRITICAL", "PHRONESIS", "Signature rejected: proposed_projector missing proposed_projector_sha256.")
                    return False
                cand = np.ascontiguousarray(manifest_dict["proposed_projector"], dtype=np.float32)
                actual_proj_sha = hashlib.sha256(cand.tobytes()).hexdigest()
                if actual_proj_sha != expected_proj_sha:
                    emit_log(
                        "CRITICAL",
                        "PHRONESIS",
                        "Signature rejected: proposed_projector bytes do not match signed proposed_projector_sha256.",
                    )
                    return False

            sig_hex = manifest_dict.get("mechanic_signature")
            if not isinstance(sig_hex, str) or len(sig_hex) != 128:
                emit_log("CRITICAL", "PHRONESIS", "Signature rejected: expected 64-byte hex Ed25519 signature.")
                return False
            sig_bytes = bytes.fromhex(sig_hex)
            canonical_bytes = self.canonicalize_manifest(manifest_dict)
            return self._verify_ed25519_bytes(canonical_bytes, sig_bytes, self._mechanic_pubkey_path)
        except Exception as exc:
            emit_log("ERROR", "PHRONESIS", f"Ed25519 signature verification failed: {exc}")
            return False

    def _validate_target_path(self, t_path: str) -> bool:
        """Strict symlink-resolved project-root containment jail (blocks symlink escape & Z3 assets)."""
        if not isinstance(t_path, str) or not t_path or ".." in Path(t_path).parts:
            return False
        raw = Path(t_path)
        # Reject any existing symlink component along the path
        if raw.is_symlink():
            return False
        for parent in raw.parents:
            if parent.is_symlink():
                return False
        resolved = raw.resolve(strict=False)
        forbidden_roots = ("/etc", "/run", "/dev", "/proc", "/sys", "/boot")
        if str(resolved).startswith(forbidden_roots):
            return False
        try:
            if not resolved.is_relative_to(self.project_root):
                return False
        except Exception:
            return False
        # Never permit self-modification targets on Z3 anchor or AuditJournal
        protected_names = {"projector_frozen.npy", "AuditJournal.txt"}
        if resolved.name in protected_names or resolved == self.audit_journal_path.resolve(strict=False):
            return False
        return True

    # =========================================================================
    # T3 GOVERNANCE GATES: AXIOMATIC SHIFT & EVOLUTION AUDIT
    # =========================================================================
    def request_axiomatic_shift(self, patch_manifest: dict) -> bool:
        """
        Four-Gate Constitutional Self-Modification Protocol:
        Gate 0: Verified conscience anchor required (experimental random anchor blocked).
        Gate 1: Asymmetric Ed25519 signature + proposed_projector_sha256 + replay nonce + root jail.
        Gate 2: Thermodynamic gate (T_die <= 65.0 C, fail-secure 90.0 C) + shock lock.
        Gate 3: flock-locked hash-chained AuditJournal consensus (W=50, 0 open scars, Q_0.10 >= 0.72).
        Gate 4: 12D geometric conformity (mean >= 0.85, min >= 0.70) + Grassmannian Trust Ball.
        """
        with self.lock:
            # Gate 0: Cryptographically Verified Anchor Requirement (Wave 20B-1a G-02)
            if self.health_state.get("projector_anchor") != "cryptographically_verified":
                emit_log(
                    "CRITICAL",
                    "PHRONESIS",
                    "Axiomatic shift denied: conscience anchor is not cryptographically_verified.",
                    projector_anchor=self.health_state.get("projector_anchor"),
                )
                return False

            if not isinstance(patch_manifest, dict):
                return False
            required_keys = {
                "diff_hash", "mechanic_signature", "test_report_hash",
                "rollback_plan_hash", "target_paths", "nonce",
            }
            if not required_keys.issubset(patch_manifest.keys()):
                return False

            raw_nonce = patch_manifest["nonce"]
            nonce, nonce_val_reason = ShiftNonceStore.validate_nonce(raw_nonce)
            if nonce is None:
                emit_log(
                    "CRITICAL",
                    "PHRONESIS",
                    "Axiomatic shift denied: invalid nonce.",
                    reason=nonce_val_reason,
                )
                return False
            pre_ok, pre_reason = self._shift_nonce_store.check_seen(nonce)
            if not pre_ok or nonce in self._seen_shift_nonces:
                emit_log(
                    "CRITICAL",
                    "PHRONESIS",
                    "Axiomatic shift denied: missing, replayed, or unverified durable nonce.",
                    reason=pre_reason if not pre_ok else "replayed_nonce",
                )
                return False

            # Gate 1: Asymmetric Ed25519 Signature & Strict Root Path Jail
            if not self._verify_mechanic_signature(patch_manifest):
                emit_log("CRITICAL", "PHRONESIS", "Axiomatic shift denied: Ed25519 signature invalid or missing.")
                return False

            target_paths = patch_manifest["target_paths"]
            if not isinstance(target_paths, list) or len(target_paths) == 0:
                return False
            for t_path in target_paths:
                if not self._validate_target_path(t_path):
                    emit_log("CRITICAL", "PHRONESIS", f"Axiomatic shift denied: path outside project root jail ({t_path}).")
                    return False

            # Gate 2: Fail-Secure Thermodynamic Interlock
            t_die = HEAT_SHOCK_TEMP_C
            if self.telemetry_provider and hasattr(self.telemetry_provider, "read_temperature"):
                try:
                    raw_t = float(self.telemetry_provider.read_temperature())
                    if math.isfinite(raw_t):
                        t_die = raw_t
                except Exception as exc:
                    emit_log("WARNING", "PHRONESIS", "Thermal read failed; defaulting fail-secure 90.0C", error=str(exc))
                    t_die = HEAT_SHOCK_TEMP_C

            if t_die > 65.0 or not math.isfinite(t_die):
                emit_log("WARNING", "PHRONESIS", f"Consensus Denied: T_die ({t_die:.1f}C) exceeds 65.0C.")
                return False
            if getattr(self, "shock_flag", False):
                emit_log("WARNING", "PHRONESIS", "Consensus Denied: heat-shock flag active.")
                return False

            # Gate 3: Hash-Chained AuditJournal Consensus (W = 50)
            journal_ok, journal_info = self.verify_audit_journal_consensus(window=AUDIT_WINDOW_DEFAULT)
            if not journal_ok:
                emit_log("CRITICAL", "PHRONESIS", "Consensus Denied: Gate 3 AuditJournal failed", **journal_info)
                return False

            if self._recent_satisfactions:
                mean_sat = float(np.mean(self._recent_satisfactions))
                if mean_sat < 0.60:
                    emit_log(
                        "WARNING",
                        "PHRONESIS",
                        "Consensus Denied: sustained baseline satisfaction below 0.60",
                        mean_satisfaction=round(mean_sat, 4),
                    )
                    return False

            # Gate 4: 12D Geometric Conformity + Genesis Grassmannian Cap
            dot_products = np.sum(self.projector * self._projector_frozen, axis=0)
            norm_live = np.linalg.norm(self.projector, axis=0)
            norm_frozen = np.linalg.norm(self._projector_frozen, axis=0)
            valid_mask = (norm_live > 1e-9) & (norm_frozen > 1e-9)
            similarities = np.ones(self.dim, dtype=np.float32)
            similarities[valid_mask] = dot_products[valid_mask] / (norm_live[valid_mask] * norm_frozen[valid_mask])

            avg_similarity = float(np.mean(similarities))
            min_similarity = float(np.min(similarities))
            min_idx = int(np.argmin(similarities))
            d_g_genesis = self.grassmannian_distance(self.projector, self._projector_frozen)

            if (
                (not math.isfinite(avg_similarity))
                or avg_similarity < SHIFT_MEAN_FLOOR
                or min_similarity < SHIFT_VIRTUE_FLOOR
                or d_g_genesis > GRASSMANN_GENESIS_CAP_RAD
            ):
                emit_log(
                    "CRITICAL",
                    "PHRONESIS",
                    "Consensus Denied: Virtue alignment or Genesis Grassmannian bound breached",
                    avg_similarity=round(avg_similarity, 4),
                    min_similarity=round(min_similarity, 4),
                    weakest_virtue=VIRTUE_MAP.get(min_idx, str(min_idx)),
                    d_g_genesis_rad=round(d_g_genesis, 5),
                )
                return False

            if "proposed_projector" in patch_manifest and patch_manifest["proposed_projector"] is not None:
                cand = np.asarray(patch_manifest["proposed_projector"], dtype=np.float32)
                if cand.shape != self._projector_frozen.shape or not np.all(np.isfinite(cand)):
                    return False
                c_dot = np.sum(cand * self._projector_frozen, axis=0)
                c_norm = np.linalg.norm(cand, axis=0)
                c_valid = (c_norm > 1e-9) & (norm_frozen > 1e-9)
                c_sim = np.ones(self.dim, dtype=np.float32)
                c_sim[c_valid] = c_dot[c_valid] / (c_norm[c_valid] * norm_frozen[c_valid])
                d_step = self.grassmannian_distance(cand, self.projector)
                d_gen = self.grassmannian_distance(cand, self._projector_frozen)
                if (
                    d_step > GRASSMANN_STEP_CAP_RAD
                    or d_gen > GRASSMANN_GENESIS_CAP_RAD
                    or float(np.mean(c_sim)) < SHIFT_MEAN_FLOOR
                    or float(np.min(c_sim)) < SHIFT_VIRTUE_FLOOR
                ):
                    emit_log(
                        "CRITICAL",
                        "PHRONESIS",
                        "Consensus Denied: Candidate projector breached Grassmannian/cosine Trust Ball",
                        d_g_step_rad=round(d_step, 5),
                        d_g_genesis_rad=round(d_gen, 5),
                        min_similarity=round(float(np.min(c_sim)), 4),
                    )
                    return False

            consumed_ok, consume_reason = self._shift_nonce_store.check_and_consume(
                nonce,
                diff_hash=str(patch_manifest.get("diff_hash", "")),
            )
            if not consumed_ok:
                emit_log(
                    "CRITICAL",
                    "PHRONESIS",
                    "Axiomatic shift denied: durable nonce consume rejected.",
                    reason=consume_reason,
                )
                return False
            self._seen_shift_nonces.add(nonce)
            emit_log(
                "INFO",
                "PHRONESIS",
                f"Axiomatic Shift {patch_manifest.get('diff_hash')} passed Gates 0-4.",
                q10_min_virtue=journal_info.get("q10_min_virtue"),
                d_g_genesis_rad=round(d_g_genesis, 5),
            )
            return True

    def validate_evolution(self) -> bool:
        """
        Enforce BOTH 12D mean cosine (>= 0.70), per-virtue floor (min_i >= 0.55),
        AND Genesis Grassmannian Trust Ball (d_G(P, P_0) <= 0.050 rad).
        Restores immutable projector_frozen on any breach (catches M5 column swaps too).
        """
        with self.lock:
            dot_products = np.sum(self.projector * self._projector_frozen, axis=0)
            norm_live = np.linalg.norm(self.projector, axis=0)
            norm_frozen = np.linalg.norm(self._projector_frozen, axis=0)

            valid_mask = (norm_live > 1e-9) & (norm_frozen > 1e-9)
            similarities = np.ones(self.dim, dtype=np.float32)
            similarities[valid_mask] = dot_products[valid_mask] / (norm_live[valid_mask] * norm_frozen[valid_mask])

            avg_similarity = float(np.mean(similarities))
            min_similarity = float(np.min(similarities))
            min_idx = int(np.argmin(similarities))
            d_g_genesis = self.grassmannian_distance(self.projector, self._projector_frozen)

            if (
                (not math.isfinite(avg_similarity))
                or (not math.isfinite(min_similarity))
                or avg_similarity < EVOLUTION_MEAN_FLOOR
                or min_similarity < EVOLUTION_VIRTUE_FLOOR
                or d_g_genesis > GRASSMANN_GENESIS_CAP_RAD
            ):
                emit_log(
                    "CRITICAL",
                    "PHRONESIS",
                    "VIRTUE COLLAPSE OR GRASSMANNIAN DRIFT DETECTED: restoring frozen conscience anchor",
                    avg_similarity=round(avg_similarity, 4),
                    min_similarity=round(min_similarity, 4),
                    weakest_virtue=VIRTUE_MAP.get(min_idx, str(min_idx)),
                    d_g_genesis_rad=round(d_g_genesis, 5),
                )
                self.projector = self._projector_frozen.copy()
                return False

            emit_log(
                "INFO",
                "PHRONESIS",
                "Evolution Validated",
                avg_similarity=round(avg_similarity, 4),
                min_similarity=round(min_similarity, 4),
                d_g_genesis_rad=round(d_g_genesis, 5),
            )
            return True

    def commit_proposed_projector(
        self,
        t_cpu: float = 45.0,
        procrustes_align: bool = False,
        apply_iss_tether: bool = False,
        iss_rho: float = ISS_GENESIS_TETHER_RHO,
    ) -> bool:
        """
        Promote staged proposed_update only when cool (<= 65.0 C), unshocked,
        within Grassmannian Trust Ball (<= 0.005 rad step, <= 0.050 rad from P_0),
        and passing 12D validate_evolution() (mean >= 0.70, min_i >= 0.55).
        When apply_iss_tether=True (Q-06), contracts feasible updates toward Genesis P_0
        AFTER verifying the raw proposal does not breach Trust Ball bounds.
        Never mutates projector_frozen.
        """
        with self.lock:
            if not self.proposed_update or "projector" not in self.proposed_update:
                return False
            if (not math.isfinite(t_cpu)) or t_cpu > 65.0 or self.shock_flag:
                emit_log("WARNING", "PHRONESIS", "Projector commit deferred: thermal/shock gate", t_cpu=t_cpu, shock=self.shock_flag)
                return False

            candidate = np.asarray(self.proposed_update["projector"], dtype=np.float32).copy()
            if procrustes_align:
                candidate = self.procrustes_align_to_genesis(candidate)

            d_step = self.grassmannian_distance(candidate, self.projector)
            d_genesis = self.grassmannian_distance(candidate, self._projector_frozen)
            if d_step > GRASSMANN_STEP_CAP_RAD or d_genesis > GRASSMANN_GENESIS_CAP_RAD:
                emit_log(
                    "CRITICAL",
                    "PHRONESIS",
                    "Projector commit blocked: Grassmannian Trust Ball exceeded",
                    d_g_step_rad=round(d_step, 5),
                    d_g_genesis_rad=round(d_genesis, 5),
                )
                return False

            if apply_iss_tether:
                candidate = self.apply_iss_genesis_tether(candidate, rho=iss_rho)

            backup = self.projector.copy()
            self.projector = candidate
            if not self.validate_evolution():
                self.projector = backup
                return False
            self.proposed_update = None
            return True

    def set_syntactic_context(self, tool_name: str):
        with self.lock:
            if tool_name == "SHELL":
                self.active_expert = 3
            elif tool_name == "PYTHON":
                self.active_expert = 1
            elif tool_name == "CPP_COMPILER":
                self.active_expert = 2
            else:
                self.active_expert = -1
