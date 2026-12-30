import asyncio
import atexit
import collections
import concurrent.futures
import errno
import hashlib
import json
import math
import mmap
import os
import pwd
import re
import shlex
import shutil
import signal
import sqlite3
import stat
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from pydantic import BaseModel

WAVE14C_MOTOR_CONTAINED = True

_MOTOR_DIR = Path(__file__).resolve().parent
_COG_ROOT = _MOTOR_DIR.parent
_PROJECT_ROOT = _COG_ROOT.parent
for _p in (str(_COG_ROOT), str(_COG_ROOT / "cortex")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from telemetry_schema import (
    BiophysicalState,
    NPU_ABI_MAGIC,
    NpuBrainstemOverlay,
    emit_structured_log as emit_log,
    read_biophysical_state_safe,
)


# --- OS-ENFORCED READ-ONLY 256B TLS2 READER (AUDIT #14 / AXIOM 9) ---
class _ReadOnlyTLS2Reader:
    """
    Centralized O_RDONLY | O_NOFOLLOW 256B TLS2 reader for all Motor Cortex organs.
    Enforces both seqlock stability (not torn) and ABI magic verification (abi_ok).
    Never mutates shared memory and never triggers Python resource_tracker unlinks.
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
            emit_log("WARNING", "MOTOR_TLS2", "Failed to map read-only TLS2 SHM", error=str(exc))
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
                emit_log("WARNING", "MOTOR_TLS2", "TLS2 seqlock read failed", error=str(exc))
                return None

    def _close_unlocked(self):
        if self._mm is not None:
            try:
                self._mm.close()
            except Exception as exc:
                emit_log("WARNING", "MOTOR_TLS2", "TLS2 mmap close failed", error=str(exc))
            self._mm = None
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError as exc:
                emit_log("WARNING", "MOTOR_TLS2", "TLS2 fd close failed", error=str(exc))
            self._fd = None
        self._ino = None

    def close(self):
        with self._lock:
            self._close_unlocked()

    def __del__(self):
        self.close()


# --- PRODUCTION CONTAINMENT POLICY (CLOSES S1, S2, S3) ---
class MotorPolicy:
    """Strict least-privilege execution and filesystem containment policy (Wave 14C)."""

    PROJECT_ROOT = str(_PROJECT_ROOT)
    MAX_OUTPUT_BYTES = 8192
    MAX_READ_BYTES = 2_000_000
    MAX_WRITE_BYTES = 2_000_000
    MAX_ACTIONS_PER_QUEUE = 20
    PATCH_BACKUPS_TO_KEEP = 5
    SOVEREIGN_BIN_DIR = str(_COG_ROOT / "venv" / "bin")

    # S2: Strictly read-only diagnostic host commands (NO rm/chmod/pip/make/gcc/python/bash/podman/awk/sed/find)
    HOST_WHITELIST = frozenset({
        "ls", "cat", "head", "tail", "stat", "wc", "grep", "pwd",
        "uname", "lscpu", "free", "df", "sensors", "rocm-smi",
        "ps", "pgrep", "git",
    })
    # W3 / M-01: Fixed read-only git command tuples (blocks --output, --no-index, branch mutations)
    ALLOWED_GIT_ARGS = frozenset({
        ("status",),
        ("status", "--short"),
        ("diff",),
        ("diff", "--stat"),
        ("log", "--oneline", "-20"),
        ("log", "--oneline", "-n", "20"),
        ("rev-parse", "HEAD"),
        ("rev-parse", "--short", "HEAD"),
    })
    # W3: Strict per-tool flag allowlist (no unvalidated flags; pacemaker free -m preserved)
    ALLOWED_FLAGS = {
        "ls": frozenset({"-l", "-a", "-la", "-lh", "-al", "-alh"}),
        "cat": frozenset({"-n"}),
        "head": frozenset(),
        "tail": frozenset(),
        "stat": frozenset(),
        "wc": frozenset({"-l", "-w", "-c"}),
        "grep": frozenset({"-n", "-r", "-i", "-F", "-E", "-l"}),
        "pwd": frozenset(),
        "uname": frozenset({"-a", "-r"}),
        "lscpu": frozenset(),
        "free": frozenset({"-h", "-m"}),
        "df": frozenset({"-h"}),
        "sensors": frozenset(),
        "rocm-smi": frozenset({"--showtemp", "--showpower", "--showuse"}),
        "ps": frozenset({"aux", "-ef"}),
        "pgrep": frozenset({"-a", "-f"}),
    }
    # Commands whose non-flag arguments are filesystem paths that MUST stay inside PROJECT_ROOT
    PATH_ARG_TOOLS = frozenset({"ls", "cat", "head", "tail", "stat", "wc", "grep"})
    # W1: Default-deny write guard — model-originated writes allowed strictly under one scratch directory
    ALLOWED_MODEL_WRITE_PREFIX = ".scratch/model_sandbox"

    # S1: Forbidden shell metacharacters / command-chaining operators
    SHELL_META_RE = re.compile(r"(?:&&|\|\||[|;`$<>]|\$\(|\n|\r)")

    # S3: Unified protected paths denied to model-originated WRITE and unauthenticated PATCH
    PROTECTED_PREFIXES = (
        "cognitive_plane/governance",
        "cognitive_plane/motor",
        "cognitive_plane/models",
        "sys_builder",
        ".git",
        "_quarantine",
    )
    PROTECTED_REL_FILES = frozenset({
        "cognitive_plane/telemetry_schema.py",
        "cognitive_plane/talos_daemon.py",
        "AuditJournal.txt",
        "ki_memory.sqlite3",
        "logs/motor_audit.jsonl",
    })
    PROTECTED_BASENAMES = frozenset({
        "projector_frozen.npy",
        "AuditJournal.txt",
        "motor_audit.jsonl",
        "model_manifest.json",
        "genesis_proclamation.txt",
        "Neo-Techne_13_Axioms.txt",
        "virtue_nexus.py",
        "motor_cortex.py",
        "telemetry_schema.py",
        "cerberus_daemon.py",
        "cerberus_hardware.py",
        "embodiment_lattice.py",
    })
    PROTECTED_SUFFIXES = frozenset({
        ".npy", ".gguf", ".pt", ".so", ".key", ".pem", ".xclbin", ".elf",
    })

    SOVEREIGN_ALIASES: Dict[str, str] = {}

    SOMATIC_REGEX = re.compile(
        r"^(?:/sys|/proc|/dev/(?!shm/).*)|(?:\.\./)+|~~/|.*(talos_cortex|phronesis_engine|talos_telemetry).*",
        re.IGNORECASE,
    )

    @staticmethod
    def validate_somatic_boundary(payload: str) -> bool:
        return not bool(MotorPolicy.SOMATIC_REGEX.search(str(payload)))

    @classmethod
    def resolve_safe_path(cls, path: str, reject_symlinks: bool = True) -> str:
        """
        Strict canonical containment inside PROJECT_ROOT (blocks .., symlinks escaping root,
        and absolute paths outside PROJECT_ROOT).
        """
        if not isinstance(path, str) or not path.strip():
            raise PermissionError("[DENIED] Empty path.")
        expanded = os.path.expanduser(path.strip())
        if os.geteuid() == 0 and expanded.startswith("/root/talos-o"):
            expanded = expanded.replace("/root/talos-o", cls.PROJECT_ROOT)

        root = Path(cls.PROJECT_ROOT).resolve()
        raw = Path(expanded)
        candidate = raw if raw.is_absolute() else (root / raw)

        if ".." in candidate.parts:
            raise PermissionError(f"[DENIED] Path traversal rejected: {path}")

        if reject_symlinks:
            # Check target and every parent inside root for symlinks
            if candidate.is_symlink():
                raise PermissionError(f"[DENIED] Symlink target rejected: {path}")
            for parent in candidate.parents:
                if parent == root:
                    break
                if parent.is_symlink():
                    raise PermissionError(f"[DENIED] Symlink parent component rejected: {path}")

        resolved = candidate.resolve(strict=False)
        try:
            if not resolved.is_relative_to(root):
                raise PermissionError(f"[DENIED] Topological Escape Attempt: {resolved} escapes {root}")
        except ValueError as exc:
            raise PermissionError(f"[DENIED] Invalid path boundary: {path}") from exc
        return str(resolved)

    @classmethod
    def is_protected_path(cls, resolved_path: str) -> Tuple[bool, str]:
        """Unified S3 write-protection classifier for governance/, motor/, journal, and Z3 assets."""
        root = Path(cls.PROJECT_ROOT).resolve()
        p = Path(resolved_path).resolve(strict=False)
        try:
            rel = p.relative_to(root).as_posix()
        except ValueError:
            return True, "outside_project_root"

        if p.name in cls.PROTECTED_BASENAMES:
            return True, f"protected_file:{p.name}"
        if p.suffix.lower() in cls.PROTECTED_SUFFIXES:
            return True, f"protected_asset_suffix:{p.suffix.lower()}"
        if rel in cls.PROTECTED_REL_FILES:
            return True, f"protected_rel_file:{rel}"
        for pref in cls.PROTECTED_PREFIXES:
            if rel == pref or rel.startswith(pref + "/"):
                return True, f"protected_directory:{pref}"
        # W1: Default-deny inversion — only files strictly inside the dedicated model scratch directory are unprotected
        scratch_pref = cls.ALLOWED_MODEL_WRITE_PREFIX.strip("/")
        if rel.startswith(scratch_pref + "/"):
            return False, ""
        return True, f"default_deny_outside_scratch:{rel}"

    @classmethod
    def assert_writable_target(cls, path: str, allow_protected_with_gate: bool = False) -> Tuple[str, bool, str]:
        """
        Resolve and verify write permission.
        Returns (resolved_path, is_protected, reason). Raises PermissionError if denied.
        """
        safe_path = cls.resolve_safe_path(path, reject_symlinks=True)
        is_prot, reason = cls.is_protected_path(safe_path)
        if is_prot and not allow_protected_with_gate:
            raise PermissionError(
                f"[DENIED] S3 Write Guard: '{safe_path}' is protected ({reason}). "
                f"Default-deny S3 policy: direct model writes are permitted only under {cls.ALLOWED_MODEL_WRITE_PREFIX}/."
            )
        return safe_path, is_prot, reason

    @classmethod
    def resolve_command(cls, cmd_str: str) -> Tuple[bool, Union[List[str], str]]:
        """
        Strict S1 + S2 command validator:
        - Rejects ALL shell operators (|, &&, ||, ;, `, $(, >, <, newlines).
        - Rejects --host-override bypasses and all non-whitelisted executables.
        - Restricts git to read-only subcommands.
        - Validates every path-like argument against PROJECT_ROOT (blocks cat /etc/passwd & symlink escapes).
        """
        if not isinstance(cmd_str, str) or not cmd_str.strip():
            return False, "[DENIED] Empty command string."

        if cls.SHELL_META_RE.search(cmd_str):
            return False, "[DENIED] S1 Containment: shell pipelines, chains, redirections, and substitutions are forbidden."

        try:
            argv = shlex.split(cmd_str)
        except ValueError as exc:
            return False, f"[DENIED] Malformed command quoting: {exc}"

        if not argv:
            return False, "[DENIED] Empty argv."

        for tok in argv:
            if tok.startswith("--host-override"):
                return False, "[DENIED] S2 Containment: --host-override is forbidden."
        cleaned = list(argv)

        # Reject path-qualified binaries outside standard system bin directories
        raw_exe = cleaned[0]
        base_tool = os.path.basename(raw_exe)
        if base_tool not in cls.HOST_WHITELIST:
            return False, f"[DENIED] S2 Containment: executable '{base_tool}' is not in the read-only HOST_WHITELIST."

        resolved_bin = shutil.which(base_tool)
        if not resolved_bin:
            return False, f"[DENIED] Whitelisted tool '{base_tool}' not found in system PATH."

        args = cleaned[1:]

        # W3 / M-01: Exact per-tool flag & operand allowlists (zero unvalidated flags or git writes)
        if base_tool == "git":
            if tuple(args) not in cls.ALLOWED_GIT_ARGS:
                return False, "[DENIED] S2 Containment: git invocation not in fixed read-only allowlist."
        else:
            allowed_flags = cls.ALLOWED_FLAGS.get(base_tool, frozenset())
            pgrep_pattern_count = 0
            idx = 0
            while idx < len(args):
                tok = args[idx]
                # Bounded integer line count strictly for head/tail (-n <1..500>)
                if base_tool in {"head", "tail"} and tok == "-n":
                    if idx + 1 >= len(args) or not args[idx + 1].isdigit():
                        return False, f"[DENIED] S2 Containment: '{base_tool} -n' requires a positive integer."
                    n_val = int(args[idx + 1])
                    if n_val < 1 or n_val > 500:
                        return False, f"[DENIED] S2 Containment: '{base_tool} -n' value out of bounds (1..500)."
                    idx += 2
                    continue
                if tok.startswith("-") or base_tool in {"ps", "rocm-smi"}:
                    if tok not in allowed_flags:
                        return False, f"[DENIED] S2 Containment: argument '{tok}' not allowed for '{base_tool}'."
                elif base_tool in cls.PATH_ARG_TOOLS:
                    try:
                        safe_arg = cls.resolve_safe_path(tok, reject_symlinks=True)
                    except PermissionError as exc:
                        return False, str(exc)
                    safe_p = Path(safe_arg)
                    lower_parts = {part.lower() for part in safe_p.parts}
                    if (
                        safe_p.suffix.lower() in {".key", ".pem"}
                        or safe_p.name.lower().startswith(".env")
                        or "secrets" in lower_parts
                        or ".ssh" in lower_parts
                        or "secrets" in safe_arg.lower()
                    ):
                        return False, f"[DENIED] S2 Privacy: reading secret/key path '{tok}' forbidden."
                elif base_tool == "pgrep":
                    if pgrep_pattern_count >= 1 or ".." in tok or "/" in tok or len(tok) > 64:
                        return False, f"[DENIED] S2 Containment: invalid pgrep pattern '{tok}'."
                    pgrep_pattern_count += 1
                else:
                    return False, f"[DENIED] S2 Containment: argument '{tok}' not allowed for '{base_tool}'."
                idx += 1

        return True, [resolved_bin] + args


# --- VISUAL CORTEX BINDING ---
try:
    from motor.ddgs import CandidateSearchProvider as DDGS
    SEARCH_AVAILABLE = True
except ImportError as _ddgs_err:
    emit_log("WARNING", "MOTOR", "Search provider offline; using stub", error=str(_ddgs_err))
    DDGS = type("DummyDDGS", (), {"text": lambda self, q, **k: type("Res", (), {"results": [], "status": "OFFLINE"})()})
    SEARCH_AVAILABLE = False


class LogStreamer:
    """The Afferent Nerve — durable NVMe telemetry stream."""

    def __init__(self, pipe, log_path: Optional[str] = None):
        self.pipe = pipe
        self.log_path = log_path or os.path.join(MotorPolicy.PROJECT_ROOT, "logs/talos_afferent.log")
        self.lock = threading.Lock()
        self.active = True
        self.fatal_event = threading.Event()
        os.makedirs(os.path.dirname(self.log_path), mode=0o700, exist_ok=True)
        self.thread = threading.Thread(target=self._stream_telemetry, daemon=True)
        self.thread.start()

    def _stream_telemetry(self):
        with open(self.log_path, "a", buffering=1, encoding="utf-8") as log_file:
            while self.active:
                try:
                    line = self.pipe.readline()
                    if not line:
                        break
                    if isinstance(line, bytes):
                        line = line.decode("utf-8", errors="replace")
                    with self.lock:
                        log_file.write(line)
                        log_file.flush()
                except Exception as exc:
                    emit_log("ERROR", "AFFERENT_NERVE", "Telemetry stream severed", error=str(exc))
                    self.active = False
                    self.fatal_event.set()
                    break


class AuditJournal:
    """Append-only cryptographic audit ledger of physical mutations (0o600 + O_NOFOLLOW)."""

    def __init__(self, audit_log_path: Optional[str] = None):
        self.audit_log_path = audit_log_path or os.path.join(MotorPolicy.PROJECT_ROOT, "logs/motor_audit.jsonl")
        os.makedirs(os.path.dirname(self.audit_log_path), mode=0o700, exist_ok=True)
        self.lock = threading.Lock()

    def extract_ephemeral_hypotheses(self, limit: int = 50) -> list:
        hypotheses = []
        if not os.path.exists(self.audit_log_path):
            return hypotheses
        with self.lock:
            try:
                with open(self.audit_log_path, "r", encoding="utf-8") as f:
                    lines = f.readlines()[-limit:]
                for line in lines:
                    record = json.loads(line)
                    if record.get("intent_monologue") and str(record.get("result", "")).startswith("SUCCESS"):
                        hypotheses.append({
                            "monologue": record["intent_monologue"],
                            "tool": record["tool"],
                            "path": record["path"],
                            "causal_hash": record["causal_hash"],
                            "latency": record["latency_ms"],
                        })
            except Exception as exc:
                emit_log("ERROR", "AUDIT_JOURNAL", "Failed to extract hypotheses", error=str(exc))
        return hypotheses

    def emit(
        self,
        tool: str,
        path: str,
        result: str,
        content_before=None,
        content_after=None,
        latency_ms: float = 0.0,
        certx_drift: float = 0.0,
        intent_monologue: str = "",
    ) -> bool:
        try:
            hash_before = hashlib.sha256(content_before.encode("utf-8")).hexdigest() if content_before is not None else "N/A"
            hash_after = hashlib.sha256(content_after.encode("utf-8")).hexdigest() if content_after is not None else "N/A"
            causal_hash = hashlib.sha256(f"{hash_before}{hash_after}{intent_monologue}".encode("utf-8")).hexdigest()

            structural_mask = []
            if "FAILURE" in str(result) or "ERROR" in str(result):
                pattern = re.compile(rf"TOOL:\s*{re.escape(str(tool))}\s*\|\s*ARGS:\s*[^\n]+", re.IGNORECASE)
                for m in pattern.finditer(intent_monologue):
                    structural_mask.append((m.start(), m.end()))

            record = {
                "ts": datetime.now(timezone.utc).isoformat(),
                "tool": str(tool),
                "path": str(path),
                "sha256_before": hash_before,
                "sha256_after": hash_after,
                "causal_hash": causal_hash,
                "intent_monologue": intent_monologue,
                "structural_mask": structural_mask,
                "latency_ms": round(float(latency_ms), 2),
                "certx_drift": round(float(certx_drift), 3),
                "result": str(result),
            }
            with self.lock:
                fd = os.open(self.audit_log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
                with os.fdopen(fd, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
            return True
        except Exception as exc:
            emit_log("CRITICAL", "AUDIT_JOURNAL", "Failed to write cryptographic journal", error=str(exc))
            return False


class FileTool:
    """Strictly contained Read/Write module enforcing S3 Write Guard & O_RDONLY TLS2."""

    def __init__(self, journal: AuditJournal, tls2_reader: Optional[_ReadOnlyTLS2Reader] = None):
        self.journal = journal
        self.tls2_reader = tls2_reader or _ReadOnlyTLS2Reader()

    def _get_dynamic_bandwidth(self) -> Tuple[int, float]:
        snap = self.tls2_reader.read_verified(max_retries=4)
        t_cpu = float(snap.t_cpu) if (snap is not None and snap.t_cpu > 0.0) else 65.0
        r_kura = float(snap.kuramoto_r) if snap is not None else 1.0
        b_min, b_max = 1000, 8000
        k_eff = 0.5 * (1.0 - (0.5 * max(0.0, min(1.0, r_kura))))
        exp_arg = max(-40.0, min(40.0, k_eff * (t_cpu - 75.0)))
        budget = b_min + (b_max - b_min) / (1.0 + math.exp(exp_arg))
        return int(budget), t_cpu

    def _salience_filter(self, chunk_lines: list, budget: int) -> str:
        stop_words = {
            "the", "is", "at", "which", "on", "in", "a", "an", "and", "or",
            "for", "to", "of", "with", "as", "by", "this", "that", "it", "from", "be", "are",
        }
        scored = []
        for i, line in enumerate(chunk_lines):
            words = [w.lower() for w in re.findall(r"\b\w+\b", line) if w.lower() not in stop_words]
            scored.append((len(set(words)) + (0.01 * len(line)), i, line))
        scored.sort(key=lambda x: x[0], reverse=True)
        selected = []
        cur = 0
        for _, i, line in scored:
            if cur + len(line) > budget:
                continue
            selected.append((i, line))
            cur += len(line)
        selected.sort(key=lambda x: x[0])
        return "".join(s[1] for s in selected)

    def read_file(self, path: str, start_line: int = 0, end_line: Optional[int] = None) -> str:
        try:
            safe_path = MotorPolicy.resolve_safe_path(path, reject_symlinks=True)
            if not os.path.exists(safe_path):
                return f"[ERROR] File not found: {path}"
            if Path(safe_path).suffix.lower() in {".key", ".pem"} or "secrets" in safe_path:
                return f"[DENIED] Privacy guard: reading key/secret file '{path}' forbidden."

            file_size = os.path.getsize(safe_path)
            if file_size > MotorPolicy.MAX_READ_BYTES:
                return f"[DENIED] File size ({file_size} bytes) exceeds MAX_READ_BYTES ({MotorPolicy.MAX_READ_BYTES})."

            fd = os.open(safe_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
            try:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode):
                    return f"[DENIED] Target is not a regular file: {path}"
                with os.fdopen(os.dup(fd), "rb") as f_bin:
                    sample = f_bin.read(4096)
                if sample:
                    counts = collections.Counter(sample)
                    n = len(sample)
                    entropy = -sum((c / n) * math.log2(c / n) for c in counts.values())
                    if entropy > 7.0:
                        return f"[DENIED] Binary/compressed file rejected (Shannon entropy {entropy:.2f} > 7.0)."

                start_line = max(0, int(start_line))
                max_char_budget, current_t_cpu = self._get_dynamic_bandwidth()
                read_horizon = max_char_budget if max_char_budget >= 2000 else 10000

                chunk_lines = []
                char_count = 0
                current_line = 0
                is_truncated = False
                with os.fdopen(os.dup(fd), "r", encoding="utf-8", errors="replace") as f_txt:
                    for line in f_txt:
                        if current_line < start_line:
                            current_line += 1
                            continue
                        if end_line is not None and current_line >= int(end_line):
                            break
                        if char_count + len(line) > read_horizon:
                            is_truncated = True
                            break
                        chunk_lines.append(line)
                        char_count += len(line)
                        current_line += 1
            finally:
                os.close(fd)

            if max_char_budget < 2000 and char_count > max_char_budget:
                chunk = self._salience_filter(chunk_lines, max_char_budget)
                trunc_msg = f"\n\n... [SALIENCE BOTTLENECK T_die={current_t_cpu:.1f}C] ...\n"
            else:
                chunk = "".join(chunk_lines)
                trunc_msg = "\n\n... [TRUNCATED] ...\n"

            if is_truncated:
                chunk += f"{trunc_msg}[SYSTEM] File continues at start_line={current_line}."
            elif not chunk:
                chunk = "[EOF] Reached end of file."
            return chunk
        except PermissionError as exc:
            return str(exc)
        except Exception as exc:
            return f"[ERROR] Failed to read {path}: {exc}"

    def write_secure_file(self, path: str, content: str, certx_drift: float = 0.0) -> str:
        """
        S3-hardened atomic writer:
        - Strictly enforces MotorPolicy.assert_writable_target() (denies governance/, motor/, journal, Z3 assets).
        - Uses O_NOFOLLOW temp creation with 0o600 permissions + fsync + os.replace().
        """
        start_time = time.monotonic()
        try:
            payload_bytes = content.encode("utf-8")
            if len(payload_bytes) > MotorPolicy.MAX_WRITE_BYTES:
                return f"[DENIED] Payload exceeds MAX_WRITE_BYTES ({MotorPolicy.MAX_WRITE_BYTES})."

            safe_path, _, _ = MotorPolicy.assert_writable_target(path, allow_protected_with_gate=False)
            parent_dir = os.path.dirname(safe_path)
            os.makedirs(parent_dir, mode=0o700, exist_ok=True)

            content_before = None
            if os.path.exists(safe_path):
                fd_r = os.open(safe_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
                with os.fdopen(fd_r, "r", encoding="utf-8", errors="replace") as f_r:
                    content_before = f_r.read()

            tmp_path = f"{safe_path}.tmp.{os.getpid()}.{time.monotonic_ns()}"
            fd_w = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
            try:
                with os.fdopen(fd_w, "wb") as tf:
                    tf.write(payload_bytes)
                    tf.flush()
                    os.fsync(tf.fileno())
                os.replace(tmp_path, safe_path)
            except Exception:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
                raise

            dir_fd = os.open(parent_dir, os.O_RDONLY | os.O_CLOEXEC)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)

            latency_ms = (time.monotonic() - start_time) * 1000.0
            if not self.journal.emit("WRITE", safe_path, "SUCCESS", content_before, content, latency_ms, certx_drift):
                return "[FATAL] Cryptographic Audit Journal severed during WRITE."
            return f"[SUCCESS] Wrote {len(payload_bytes)} bytes durably to {safe_path}."
        except PermissionError as exc:
            latency_ms = (time.monotonic() - start_time) * 1000.0
            self.journal.emit("WRITE", str(path), f"DENIED: {exc}", None, None, latency_ms, certx_drift)
            return str(exc)
        except Exception as exc:
            latency_ms = (time.monotonic() - start_time) * 1000.0
            self.journal.emit("WRITE", str(path), f"FAILURE: {exc}", None, None, latency_ms, certx_drift)
            return f"[ERROR] Failed to write file: {exc}"


class AuditTool:
    def __init__(self, journal: AuditJournal):
        self.journal = journal

    def execute_audit(self, args: dict) -> str:
        if not isinstance(args, dict):
            return "[ERROR] AUDIT requires dictionary args containing 'action' and 'path'."
        action = str(args.get("log_action", args.get("action", "scan")))
        path = str(args.get("directory_path", args.get("path", "N/A")))
        self.journal.emit("AUDIT_INTERACTION", path, "SUCCESS", None, f"Action: {action}")
        return f"[SUCCESS] Audit entry recorded. Action '{action}' on '{path}' registered natively."


class PatchTool:
    """
    S3-hardened PatchTool:
    - Enforces unified MotorPolicy.assert_writable_target().
    - Any protected path (governance/, motor/, telemetry_schema.py, journals, sys_builder/)
      FAILS CLOSED unless an explicit Ed25519-signed patch_manifest matching the exact new_code
      SHA-256 passes virtue_nexus_ref.request_axiomatic_shift().
    - Never fabricates placeholder signatures.
    """

    def __init__(self, journal: AuditJournal):
        self.journal = journal
        self.virtue_nexus_ref = None

    def patch_source_code(
        self,
        path: str,
        new_code: str,
        certx_drift: float = 0.0,
        patch_manifest: Optional[dict] = None,
    ) -> str:
        start_time = time.monotonic()
        try:
            safe_path, is_protected, prot_reason = MotorPolicy.assert_writable_target(
                path, allow_protected_with_gate=True
            )
            if not os.path.exists(safe_path):
                return f"[ERROR] File not found: {safe_path}"

            if safe_path.endswith(".py"):
                try:
                    compile(new_code, safe_path, "exec")
                except SyntaxError as exc:
                    return f"[ERROR] Invalid Python syntax in patch. Rejected before disk mutation: {exc}"

            proposed_hash = hashlib.sha256(new_code.encode("utf-8")).hexdigest()

            if is_protected:
                emit_log("WARNING", "MOTOR_PATCH", "Protected target requires Gate 0-4 Ed25519 consensus", path=safe_path, reason=prot_reason)
                if self.virtue_nexus_ref is None:
                    return "[DENIED] Phronesis Engine offline. Protected mutation aborted."
                if not isinstance(patch_manifest, dict):
                    return f"[DENIED] S3 Patch Guard: '{safe_path}' ({prot_reason}) requires an explicit Architect Ed25519-signed patch_manifest."
                if patch_manifest.get("diff_hash") != proposed_hash:
                    return "[DENIED] Patch manifest diff_hash does not match exact proposed new_code bytes."
                if safe_path not in [os.path.realpath(p) for p in patch_manifest.get("target_paths", []) if isinstance(p, str)]:
                    return "[DENIED] Patch manifest target_paths does not authorize this resolved file."
                if not self.virtue_nexus_ref.request_axiomatic_shift(patch_manifest):
                    return "[DENIED] Gate 0-4 Ed25519/Thermodynamic/AuditJournal consensus rejected protected patch."

            fd_r = os.open(safe_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
            with os.fdopen(fd_r, "r", encoding="utf-8") as f_r:
                content_before = f_r.read()

            backup_dir = os.path.dirname(safe_path)
            base_name = os.path.basename(safe_path)
            backup_path = f"{safe_path}.bak.{int(time.time())}"
            shutil.copy2(safe_path, backup_path)

            backups = sorted(f for f in os.listdir(backup_dir) if f.startswith(base_name + ".bak."))
            while len(backups) > MotorPolicy.PATCH_BACKUPS_TO_KEEP:
                oldest = backups.pop(0)
                try:
                    os.remove(os.path.join(backup_dir, oldest))
                except OSError as rm_exc:
                    emit_log("WARNING", "MOTOR_PATCH", "Failed to prune old backup", file=oldest, error=str(rm_exc))

            tmp_path = f"{safe_path}.patch.tmp.{os.getpid()}.{time.monotonic_ns()}"
            fd_w = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
            try:
                with os.fdopen(fd_w, "w", encoding="utf-8") as tf:
                    tf.write(new_code)
                    tf.flush()
                    os.fsync(tf.fileno())
                os.replace(tmp_path, safe_path)
            except Exception:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
                raise

            dir_fd = os.open(backup_dir, os.O_RDONLY | os.O_CLOEXEC)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)

            latency_ms = (time.monotonic() - start_time) * 1000.0
            if not self.journal.emit("PATCH", safe_path, "SUCCESS", content_before, new_code, latency_ms, certx_drift):
                return "[FATAL] Cryptographic Audit Journal severed during PATCH."
            return f"[SUCCESS] Patched {safe_path} successfully. Backup preserved."
        except PermissionError as exc:
            latency_ms = (time.monotonic() - start_time) * 1000.0
            self.journal.emit("PATCH", str(path), f"DENIED: {exc}", None, None, latency_ms, certx_drift)
            return str(exc)
        except Exception as exc:
            latency_ms = (time.monotonic() - start_time) * 1000.0
            self.journal.emit("PATCH", str(path), f"FAILURE: {exc}", None, None, latency_ms, certx_drift)
            return f"[ERROR] Failed to patch {path}: {exc}"


class SearchTool:
    """Untrusted external web search boundary (always marked ORIGIN_EXTERNAL_WEB taint)."""

    def __init__(self, vision):
        self.vision = vision

    def search(self, query):
        if isinstance(query, dict):
            query = query.get("query_string", query.get("query", query.get("q", query.get("text", str(query)))))
        if not MotorPolicy.validate_somatic_boundary(str(query)):
            return {
                "tainted": True,
                "origin_taint": "ORIGIN_EXTERNAL_WEB",
                "content": "[DENIED] Somatic boundary violation in search query.",
            }
        try:
            results = self.vision.text(str(query), max_results=3)
            if not results.results:
                return {"tainted": True, "origin_taint": "ORIGIN_EXTERNAL_WEB", "content": f"[SEARCH] No results found. (Status: {results.status})"}
            formatted = [f"Title: {r.title}\nURL: {r.url}\nSnippet: {r.snippet}\n" for r in results.results]
            return {"tainted": True, "origin_taint": "ORIGIN_EXTERNAL_WEB", "content": "\n".join(formatted)}
        except Exception as exc:
            return f"[SEARCH ERROR] Vision integration failed: {exc}"


class ProcessTool:
    """
    S1 + S2 Hardened ProcessTool:
    - Strictly shell=False; zero shell pipelines/chains/substitutions.
    - Clean minimal environment (zero LD_PRELOAD, PYTHONPATH, PYTHON_GIL, ROCM_PATH).
    - Reads r_kura strictly via O_RDONLY 256B TLS2 reader.
    """

    def __init__(self, journal: AuditJournal, tls2_reader: Optional[_ReadOnlyTLS2Reader] = None):
        self.journal = journal
        self.tls2_reader = tls2_reader or _ReadOnlyTLS2Reader()
        self.processes: Dict[int, Any] = {}
        self.proc_lock = threading.Lock()
        self.loop = asyncio.new_event_loop()
        self.bg_thread = threading.Thread(target=self._run_bg_loop, daemon=True, name="MotorCortex_AsyncIO")
        self.bg_thread.start()

    def _get_dynamic_timeout(self) -> float:
        snap = self.tls2_reader.read_verified(max_retries=4)
        r_kura = float(snap.kuramoto_r) if snap is not None else 1.0
        exponent = max(-10.0, min(10.0, 8.37 * (r_kura - 0.60)))
        patience = 3.0 + (2.0 * math.exp(exponent))
        return float(max(3.0, min(120.0, patience)))

    def _run_bg_loop(self):
        try:
            os.sched_setaffinity(0, set(range(8, 16)))
        except (AttributeError, OSError) as exc:
            emit_log("WARNING", "MOTOR_PROC", "CCD1 affinity hint skipped", error=str(exc))
        asyncio.set_event_loop(self.loop)

        async def _lymphatic_reaper():
            while True:
                await asyncio.sleep(10.0)
                dead_pids = []
                with self.proc_lock:
                    for pid, proc in list(self.processes.items()):
                        if proc.returncode is not None:
                            dead_pids.append(pid)
                        else:
                            try:
                                await asyncio.wait_for(proc.wait(), timeout=0.001)
                            except asyncio.TimeoutError:
                                continue
                            except Exception:
                                dead_pids.append(pid)
                    for pid in dead_pids:
                        self.processes.pop(pid, None)

        self.loop.create_task(_lymphatic_reaper())
        self.loop.run_forever()

    def shutdown(self):
        with self.proc_lock:
            for pid, proc in list(self.processes.items()):
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except Exception as exc:
                    emit_log("WARNING", "MOTOR_PROC", "Failed terminating child group", pid=pid, error=str(exc))
        if self.loop.is_running():
            self.loop.call_soon_threadsafe(self.loop.stop)
        if self.bg_thread.is_alive():
            self.bg_thread.join(timeout=2.0)

    def _construct_sovereign_env(self) -> dict:
        proclamation_path = os.path.join(MotorPolicy.PROJECT_ROOT, "cognitive_plane/governance/genesis_proclamation.txt")
        epistemic_id = "TALOS_UNVERIFIED"
        if os.path.isfile(proclamation_path) and not os.path.islink(proclamation_path):
            with open(proclamation_path, "rb") as f:
                epistemic_id = hashlib.sha256(f.read()).hexdigest()
        # Clean allowlisted environment: strips LD_PRELOAD, PYTHONPATH, PYTHON_GIL, ROCM_PATH
        return {
            "PATH": "/usr/bin:/bin",
            "HOME": str(Path.home()),
            "USER": os.environ.get("USER") or pwd.getpwuid(os.getuid()).pw_name,
            "LANG": "C.UTF-8",
            "TALOS_EPISTEMIC_ID": epistemic_id,
        }

    def execute_shell(self, command, timeout: Optional[float] = None, certx_drift: float = 0.0) -> str:
        start_time = time.monotonic()
        applied_timeout = timeout if timeout is not None else self._get_dynamic_timeout()

        if isinstance(command, dict):
            command = command.get("command", command.get("cmd", ""))
            if isinstance(command, list):
                command = " ".join(str(c) for c in command)
        if isinstance(command, list):
            cmd_str = " ".join(str(c) for c in command)
        else:
            cmd_str = str(command)

        is_allowed, resolution = MotorPolicy.resolve_command(cmd_str)
        if not is_allowed:
            latency_ms = (time.monotonic() - start_time) * 1000.0
            self.journal.emit("SHELL", cmd_str, f"DENIED: {resolution}", None, None, latency_ms, certx_drift)
            return str(resolution)

        argv = resolution
        try:
            proc = subprocess.Popen(
                argv,
                shell=False,
                cwd=MotorPolicy.PROJECT_ROOT,
                env=self._construct_sovereign_env(),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                stdout_data, _ = proc.communicate(timeout=applied_timeout)
                output = stdout_data.decode("utf-8", errors="replace").strip()
                result = output[:MotorPolicy.MAX_OUTPUT_BYTES]
                if proc.returncode != 0:
                    result = f"[ERROR] Execution failed with code {proc.returncode}:\n{result}"
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except OSError as k_exc:
                    emit_log("WARNING", "MOTOR_PROC", "killpg failed on timeout", error=str(k_exc))
                proc.kill()
                proc.communicate()
                result = f"[TIMEOUT] Command exceeded {applied_timeout:.1f}s. Process Group killed."
        except Exception as exc:
            result = f"[ERROR] Execution failed: {exc}"

        latency_ms = (time.monotonic() - start_time) * 1000.0
        ok_status = "SUCCESS" if not result.startswith(("[ERROR]", "[DENIED]", "[TIMEOUT]")) else "FAILURE"
        if not self.journal.emit("SHELL", cmd_str, ok_status, None, None, latency_ms, certx_drift):
            return "[FATAL] Cryptographic Audit Journal severed during SHELL."
        return result

    def spawn_async(self, command, certx_drift: float = 0.0) -> str:
        if isinstance(command, dict):
            command = command.get("command", command.get("cmd", ""))
        cmd_str = str(command)
        start_time = time.monotonic()

        async def _spawn():
            is_allowed, resolution = MotorPolicy.resolve_command(cmd_str)
            if not is_allowed:
                return str(resolution)
            argv = resolution
            try:
                proc = await asyncio.create_subprocess_exec(
                    *argv,
                    cwd=MotorPolicy.PROJECT_ROOT,
                    env=self._construct_sovereign_env(),
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                    start_new_session=True,
                )
                with self.proc_lock:
                    self.processes[proc.pid] = proc
                return f"[SPAWNED] Process detached (PID: {proc.pid})"
            except Exception as exc:
                return f"[ERROR] Spawn failed: {exc}"

        future = asyncio.run_coroutine_threadsafe(_spawn(), self.loop)
        try:
            result = future.result(timeout=self._get_dynamic_timeout())
            latency_ms = (time.monotonic() - start_time) * 1000.0
            status = "SUCCESS" if "[SPAWNED]" in result else "FAILURE"
            self.journal.emit("SPAWN", cmd_str, status, None, None, latency_ms, certx_drift)
            return result
        except concurrent.futures.TimeoutError:
            return "[FATAL TIMEOUT] Event loop timed out during spawn."

    def check_process(self, pid_str) -> str:
        async def _check():
            try:
                pid_val = pid_str.get("pid", pid_str.get("id", "")) if isinstance(pid_str, dict) else pid_str
                pid = int(pid_val)
            except (ValueError, TypeError):
                return f"[ERROR] Invalid PID format: {pid_str}"
            with self.proc_lock:
                proc = self.processes.get(pid)
            if proc is None:
                return f"[UNKNOWN] Process {pid} not found in registry."
            try:
                await asyncio.wait_for(proc.wait(), timeout=0.1)
            except asyncio.TimeoutError:
                return f"[ALIVE] Process {pid} is running."
            rc = proc.returncode
            with self.proc_lock:
                self.processes.pop(pid, None)
            return f"[EXITED] Process {pid} terminated with code {rc}."

        future = asyncio.run_coroutine_threadsafe(_check(), self.loop)
        try:
            return future.result(timeout=3.0)
        except concurrent.futures.TimeoutError:
            return f"[TIMEOUT] Failed to poll status for PID {pid_str}."


class ToolActionSchema(BaseModel):
    tool: str
    args: Union[Dict[str, Any], str]


class ActionQueueSchema(BaseModel):
    internal_monologue: Optional[str] = ""
    action_queue: List[ToolActionSchema]


class ToolParser:
    @staticmethod
    def parse(raw_payload) -> Tuple[list, str, str]:
        if isinstance(raw_payload, list):
            return raw_payload, "", ""
        if not isinstance(raw_payload, str):
            return [], "", ""

        monologue = ""
        actions = []
        mono_match = re.search(r"MONOLOGUE:\s*(.*?)(?=\nTOOL:|$)", raw_payload, re.IGNORECASE | re.DOTALL)
        if mono_match:
            monologue = mono_match.group(1).strip()

        tool_matches = list(
            re.finditer(
                r"(?:\[?TOOL(?:_NAME)?\]?:)\s*\[?([A-Za-z_]+)\]?\s*\|\s*(?:\[?(?:ARGS|args)\]?:)\s*(.*?)(?=\n\s*\[?TOOL|\Z)",
                raw_payload,
                re.IGNORECASE | re.DOTALL,
            )
        )
        if tool_matches:
            for tm in tool_matches:
                tool_name = tm.group(1).strip().upper()
                raw_args = tm.group(2).strip()
                raw_args = re.split(r"\n\s*\[[A-Z0-9_\s]+\]", raw_args)[0].strip()
                args_str = re.sub(r"<\|assistant\|>|<\|system\|>.*", "", raw_args, flags=re.DOTALL).strip()
                actions.append({"tool": tool_name, "args": args_str})
        else:
            cleaned = raw_payload.replace("MONOLOGUE:", "").strip()
            return [], "", cleaned
        return actions, "", monologue


class ScratchpadTool:
    """
    Rootless Podman isolated execution membrane (S2 hardened):
    - Enforces --network=none, --cap-drop=ALL, --pids-limit=64, --memory=512m, read-only script mount.
    - NO --ipc=host (never exposes host /dev/shm), NO shell=True / bash -c.
    """

    def __init__(self, file_tool: FileTool, process_tool: ProcessTool):
        self.file_tool = file_tool
        self.process_tool = process_tool
        self.scratch_dir = os.path.join(MotorPolicy.PROJECT_ROOT, MotorPolicy.ALLOWED_MODEL_WRITE_PREFIX)
        os.makedirs(self.scratch_dir, mode=0o700, exist_ok=True)

    @staticmethod
    def build_podman_argv(script_path: str, script_name: str) -> List[str]:
        podman_bin = shutil.which("podman") or "/usr/bin/podman"
        return [
            podman_bin, "run", "--rm",
            "--network=none",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--pids-limit=64",
            "--memory=512m",
            "--read-only",
            "-v", f"{script_path}:/home/talos/{script_name}:ro,Z",
            "localhost/talos-sandbox",
            "python3", f"/home/talos/{script_name}",
        ]

    def execute_thought(self, script_content: str, certx_drift: float = 0.0) -> str:
        is_cpp = "#include" in script_content or "std::" in script_content or "namespace" in script_content
        if is_cpp:
            return "[DENIED] Autonomous C++ compilation requires offline Architect forge wave (direct host compile disabled)."

        script_path = None
        try:
            script_name = f"thought_{time.monotonic_ns()}.py"
            script_path = os.path.join(self.scratch_dir, script_name)
            write_res = self.file_tool.write_secure_file(script_path, script_content, certx_drift)
            if write_res.startswith(("[ERROR]", "[DENIED]")):
                return f"[DENIED] Membrane staging failed: {write_res}"
            os.chmod(script_path, 0o644)

            argv = self.build_podman_argv(script_path, script_name)
            proc = subprocess.Popen(
                argv,
                shell=False,
                cwd=self.scratch_dir,
                env={"PATH": "/usr/bin:/bin", "HOME": str(Path.home()), "LANG": "C.UTF-8"},
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                out_bytes, _ = proc.communicate(timeout=30.0)
                output = out_bytes.decode("utf-8", errors="replace").strip()[:MotorPolicy.MAX_OUTPUT_BYTES]
                if proc.returncode != 0:
                    return f"[ERROR] Sandbox exited with code {proc.returncode}:\n{output}"
                return output or "[SUCCESS] Sandbox execution completed."
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                return "[TIMEOUT] Sandbox execution exceeded 30s."
        except Exception as exc:
            return f"[ERROR] Membrane execution failed: {exc}"
        finally:
            if script_path and os.path.exists(script_path):
                try:
                    os.remove(script_path)
                except OSError as rm_exc:
                    emit_log("WARNING", "SCRATCHPAD", "Failed removing ephemeral script", error=str(rm_exc))


class NociceptiveBuffer:
    """
    Wave 14C Hardened NociceptiveBuffer:
    - Audit #3: Thermal-only refusal override permanently abolished (evaluate_stasis NEVER triggers token suppression).
    - Audit #14: Reads dPhi/dt strictly via O_RDONLY 256B TLS2 reader.
    - Adds origin_taint column to SQLite quarantine (aligns with Wave 14B-2 dream_weaver.py taint gate).
    - Monotonic closed-form fractional decay (replaces sharp Taylor cutoff).
    """

    def __init__(self, db_path: Optional[str] = None, tls2_reader: Optional[_ReadOnlyTLS2Reader] = None):
        self.structural_errors: List[tuple] = []
        self.semantic_errors: List[tuple] = []
        self.base_decay_rate = 0.05
        self.gradient_integral = 0.0
        self.last_eval_time = time.monotonic()
        self.tls2_reader = tls2_reader or _ReadOnlyTLS2Reader()
        self.db_path = db_path or os.path.join(MotorPolicy.PROJECT_ROOT, "ki_memory.sqlite3")
        self._init_quarantine_table()

    def _init_quarantine_table(self):
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS quarantined_hypotheses (
                        hash TEXT PRIMARY KEY,
                        monologue TEXT,
                        error_text TEXT,
                        t_cpu REAL,
                        power_w REAL,
                        origin_taint TEXT DEFAULT 'ORIGIN_LOCAL_VERIFIED',
                        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                        resolved INTEGER DEFAULT 0
                    )
                    """
                )
                cols = {row[1] for row in conn.execute("PRAGMA table_info(quarantined_hypotheses)").fetchall()}
                if "origin_taint" not in cols:
                    conn.execute("ALTER TABLE quarantined_hypotheses ADD COLUMN origin_taint TEXT DEFAULT 'ORIGIN_LOCAL_VERIFIED'")
                conn.commit()
        except Exception as exc:
            emit_log("ERROR", "NOCICEPTIVE", "Failed to initialize SQLite quarantine", error=str(exc))

    def _update_gradient_integral(self):
        now = time.monotonic()
        dt = max(0.0, now - self.last_eval_time)
        self.last_eval_time = now
        snap = self.tls2_reader.read_verified(max_retries=4)
        dphi_dt = float(snap.gradient_dvdt) if snap is not None else 0.0
        decay = math.exp(-0.01 * dt)
        self.gradient_integral = (self.gradient_integral * decay) + (max(0.0, dphi_dt) * dt)

    def log_trauma(
        self,
        error_type: str,
        severity: float,
        t_cpu: float = 65.0,
        power: float = 0.0,
        monologue: str = "",
        error_text: str = "",
        origin_taint: str = "ORIGIN_LOCAL_VERIFIED",
    ):
        now = time.monotonic()
        hysteresis = 1.0 / (1.0 + (float(severity) ** 2))
        if error_type == "STRUCTURAL":
            self.structural_errors.append((now, float(severity), hysteresis, float(t_cpu), float(power)))
            if monologue and error_text:
                self._quarantine_to_sqlite(monologue, error_text, t_cpu, power, origin_taint=origin_taint)
        else:
            self.semantic_errors.append((now, float(severity), hysteresis, float(t_cpu), float(power)))
        self.gradient_integral *= 0.5

    def _quarantine_to_sqlite(
        self,
        monologue: str,
        error_text: str,
        t_cpu: float,
        power: float,
        origin_taint: str = "ORIGIN_LOCAL_VERIFIED",
    ):
        try:
            q_hash = hashlib.sha256(f"{monologue}_{error_text}".encode("utf-8")).hexdigest()
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO quarantined_hypotheses
                    (hash, monologue, error_text, t_cpu, power_w, origin_taint)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (q_hash, monologue, error_text, float(t_cpu), float(power), str(origin_taint)),
                )
                conn.commit()
            emit_log("INFO", "NOCICEPTIVE", "Structural fracture quarantined", hash_prefix=q_hash[:8], taint=origin_taint)
        except Exception as exc:
            emit_log("ERROR", "NOCICEPTIVE", "Failed to quarantine error to SQLite", error=str(exc))

    def calculate_e_error(self, error_type: str) -> float:
        """Monotonic, NaN-free bounded fractional decay integral (replaces sharp Taylor cutoff)."""
        self._update_gradient_integral()
        now = time.monotonic()
        target_list = self.structural_errors if error_type == "STRUCTURAL" else self.semantic_errors
        target_list[:] = [row for row in target_list if (now - row[0]) < 3600.0]

        alpha = 0.85
        b_alpha = 1.0 - alpha + (alpha / math.gamma(alpha))
        fractional_weight = b_alpha / (1.0 - alpha)
        e_error = 0.0
        for t_ts, severity, hysteresis, _, _ in target_list:
            lambda_eff = self.base_decay_rate + (self.gradient_integral * hysteresis * 0.01)
            delta_t = max(0.0, now - t_ts)
            # Monotonic Padé-like fractional kernel in (0, 1]
            ml_val = 1.0 / (1.0 + (lambda_eff * (delta_t ** alpha) / (1.0 - alpha)))
            e_error += severity * fractional_weight * ml_val
        return float(e_error)

    @staticmethod
    def evaluate_stasis(t_cpu_real: float, power_real: float, final_monologue: str) -> Tuple[str, bool]:
        """
        [WAVE 14C AUDIT #3 REMEDIATION]
        Thermal headroom NEVER authorizes refusal suppression or forced tool actuation.
        An empty action list is a valid no-tool response. Always returns override=False.
        """
        msg = (
            f"[INFO] No tool action requested (T_die={float(t_cpu_real):.1f}C, Power={float(power_real):.1f}W). "
            "No-action responses are valid; thermal refusal overrides are permanently disabled."
        )
        return msg, False


class MotorCortex:
    """
    S1-S3 Hardened Motor Cortex Orchestrator (Wave 14C).
    - Unified O_RDONLY 256B TLS2 telemetry reader.
    - Reversible halt()/resume() survival gate.
    - Always returns JSON string from execute_queue().
    - Never triggers thermal refusal-token overrides.
    """

    def __init__(self, motor_llm=None, tls2_shm_path: str = "/dev/shm/talos_telemetry"):
        self.tls2_reader = _ReadOnlyTLS2Reader(shm_path=tls2_shm_path)
        self.vision = DDGS()
        self.journal = AuditJournal()
        self.nociceptive_buffer = NociceptiveBuffer(tls2_reader=self.tls2_reader)
        self.search_tool = SearchTool(self.vision)
        self.file_tool = FileTool(self.journal, tls2_reader=self.tls2_reader)
        self.patch_tool = PatchTool(self.journal)
        self.process_tool = ProcessTool(self.journal, tls2_reader=self.tls2_reader)
        self.scratchpad_tool = ScratchpadTool(self.file_tool, self.process_tool)
        self.audit_tool = AuditTool(self.journal)
        self.motor_llm = motor_llm
        self._halted = False
        self._halt_lock = threading.Lock()
        self.epistemic_barrier = asyncio.Event()
        self.epistemic_barrier.set()
        atexit.register(self.shutdown)

    def halt(self):
        """Reversible survival halt (called by TalosEventBus / DEFCON 1 handler)."""
        with self._halt_lock:
            self._halted = True
        emit_log("CRITICAL", "MOTOR_CORTEX", "MotorCortex HALTED (reversible survival lease severed).")

    def resume(self):
        """Restore MotorCortex actuation after homeostasis recovery."""
        with self._halt_lock:
            self._halted = False
        emit_log("INFO", "MOTOR_CORTEX", "MotorCortex RESUMED.")

    def shutdown(self):
        self.process_tool.shutdown()
        self.tls2_reader.close()

    def execute_queue(self, payload_input, certx_vector=None, intent_monologue: str = "") -> str:
        with self._halt_lock:
            is_halted = self._halted
        if is_halted:
            return json.dumps([{
                "raw_text": "[DENIED] MotorCortex is currently HALTED under autonomic survival lock.",
                "latency_ms": 0.0,
                "thermodynamic_cost": 0.0,
                "is_physical_origin": False,
                "status": "DENIED",
                "monologue_hash": "N/A",
            }])

        certx_drift = float(certx_vector.get("drift", 0.0)) if isinstance(certx_vector, dict) else 0.0
        thermal_state = int(certx_vector.get("thermal_state", 1)) if isinstance(certx_vector, dict) else 1
        t_cpu_real = float(certx_vector.get("t_cpu", 65.0)) if isinstance(certx_vector, dict) else 65.0
        power_real = float(certx_vector.get("power", 0.0)) if isinstance(certx_vector, dict) else 0.0

        actions, parser_feedback, extracted_monologue = ToolParser.parse(payload_input)
        final_monologue = intent_monologue or extracted_monologue
        mono_hash = hashlib.sha256(final_monologue.encode("utf-8")).hexdigest() if final_monologue else "N/A"
        results = []

        if parser_feedback:
            self.nociceptive_buffer.log_trauma("STRUCTURAL", 1.0, t_cpu=t_cpu_real, power=power_real)
            results.append({
                "raw_text": parser_feedback,
                "latency_ms": 0.0,
                "thermodynamic_cost": 0.0,
                "is_physical_origin": False,
                "status": "FAILURE",
                "monologue_hash": mono_hash,
            })

        # Audit #3: Empty action list is a valid no-action outcome (NEVER triggers axiomatic_override!)
        if isinstance(actions, list) and len(actions) == 0:
            info_msg, _override_disabled = NociceptiveBuffer.evaluate_stasis(t_cpu_real, power_real, final_monologue)
            results.append({
                "raw_text": info_msg,
                "latency_ms": 0.0,
                "thermodynamic_cost": 0.0,
                "is_physical_origin": False,
                "status": "NO_ACTION",
                "monologue_hash": mono_hash,
            })
            return json.dumps(results)

        # Centralized read-only 256B TLS2 telemetry check (Audit #14)
        snap = self.tls2_reader.read_verified(max_retries=4)
        t_cpu = float(snap.t_cpu) if (snap is not None and snap.t_cpu > 0.0) else t_cpu_real
        r_kura = float(snap.kuramoto_r) if snap is not None else 1.0
        if snap is not None:
            ov = NpuBrainstemOverlay.from_buffer_copy(snap._tail)
            if int(ov.npu_brake_vote) >= 3 or t_cpu >= 90.0:
                thermal_state = max(thermal_state, 3)

        thermal_ratio = max(0.0, (85.0 - t_cpu) / 20.0)
        dynamic_action_limit = min(MotorPolicy.MAX_ACTIONS_PER_QUEUE, max(1, math.floor(20 * thermal_ratio * r_kura)))

        if len(actions) > dynamic_action_limit:
            w_therm = 0.5 * (t_cpu / 85.0)
            w_lat = 0.5 * (1.0 - r_kura)
            w_safe = 10.0 if thermal_state >= 2 else 0.1
            scored = []
            for act in actions:
                t_name = str(act.get("tool", ""))
                f_therm = 0.8 if t_name in {"SPAWN", "PATCH", "SHELL"} else 0.2
                f_lat = 0.9 if t_name in {"SEARCH", "SPAWN"} else 0.3
                f_phi = 1.0 if t_name in {"PATCH", "WRITE", "ARCHITECT_DRAFT"} else 0.5
                f_safe = 0.0 if t_name in {"SHELL", "SPAWN", "PATCH"} else 1.0
                max_dev = max(w_therm * f_therm, w_lat * f_lat, abs(f_phi - 1.0), w_safe * abs(f_safe - 1.0))
                scored.append((max_dev, act))
            scored.sort(key=lambda x: x[0])
            actions = [act for _, act in scored[:dynamic_action_limit]]
            emit_log("WARNING", "GUILLOTINE", f"Pruned action queue to {dynamic_action_limit} safest actions", t_cpu=round(t_cpu, 1))

        if thermal_state >= 2:
            results.append({
                "raw_text": "[DENIED] Allostatic Tool Lock Engaged (thermal_state >= 2). Substrate cooling required.",
                "latency_ms": 0.0,
                "thermodynamic_cost": 0.0,
                "is_physical_origin": False,
                "status": "FAILURE",
                "monologue_hash": mono_hash,
            })
            return json.dumps(results)

        if certx_drift > 1.125:
            results.append({
                "raw_text": "[SYSTEM: ACTION ABORTED DUE TO COGNITIVE INSTABILITY]",
                "latency_ms": 0.0,
                "thermodynamic_cost": 0.0,
                "is_physical_origin": False,
                "status": "FAILURE",
                "monologue_hash": mono_hash,
            })
            return json.dumps(results)

        for action in actions:
            tool = str(action.get("tool", "")).upper()
            args = action.get("args", "")
            start_time = time.monotonic()

            if tool in {"WRITE", "PATCH", "ARCHITECT_DRAFT"} and not isinstance(args, dict):
                m = re.match(r"^([/\w\.\-~]+\.[a-zA-Z0-9]+)[\s,]+(.+)$", str(args).strip(), re.DOTALL)
                if m:
                    args = {"path": m.group(1), "content": m.group(2), "new_code": m.group(2), "code": m.group(2)}
                else:
                    res = f"[ERROR] {tool} requires a valid file path followed by content."
                    args = None

            if args is None:
                pass
            elif tool == "SHELL":
                res = self.process_tool.execute_shell(args, certx_drift=certx_drift)
            elif tool == "PYTHON":
                # S2 Containment: unsandboxed host python3 execution disabled; route to Podman ScratchpadTool
                code_str = args.get("code", "") if isinstance(args, dict) else str(args)
                if isinstance(code_str, str) and code_str.strip().startswith("-c"):
                    res = "[DENIED] S2 Containment: unsandboxed host 'python3 -c' is forbidden. Use SCRATCHPAD."
                else:
                    res = self.scratchpad_tool.execute_thought(str(code_str), certx_drift=certx_drift)
            elif tool == "SEARCH":
                res = self.search_tool.search(args)
            elif tool == "SPAWN":
                res = self.process_tool.spawn_async(args, certx_drift=certx_drift)
            elif tool == "CHECK":
                res = self.process_tool.check_process(args)
            elif tool == "READ":
                if isinstance(args, dict):
                    t_path = args.get("path") or args.get("file_path") or args.get("filepath") or args.get("file", "")
                    res = self.file_tool.read_file(str(t_path), args.get("start_line", 0), args.get("end_line", None))
                else:
                    res = self.file_tool.read_file(str(args).strip(" \"',\n{}[]"))
            elif tool == "WRITE":
                res = self.file_tool.write_secure_file(str(args.get("path", "")), str(args.get("content", "")), certx_drift=certx_drift)
            elif tool == "PATCH":
                res = self.patch_tool.patch_source_code(
                    str(args.get("path", "")),
                    str(args.get("new_code", "")),
                    certx_drift=certx_drift,
                    patch_manifest=args.get("patch_manifest"),
                )
            elif tool == "ARCHITECT_DRAFT":
                res = f"[ARCHITECT DRAFT STAGED] Proposal for {args.get('path')} queued for offline Ed25519 review."
            elif tool == "MEDITATE":
                payload_s = args if isinstance(args, str) else json.dumps(args)
                res = f"[MEDITATION COMPLETED] Internal simulation sequence registered: {payload_s}"
            elif tool == "SCRATCHPAD":
                content = args.get("content") if isinstance(args, dict) else str(args)
                res = self.scratchpad_tool.execute_thought(str(content), certx_drift=certx_drift)
            elif tool == "CONVERSE":
                content = (
                    args.get("content") or args.get("text") or args.get("message") or args.get("response") or json.dumps(args)
                    if isinstance(args, dict)
                    else str(args)
                )
                res = f"[SUCCESS] Conversational payload digested: {content}"
            elif tool == "AUDIT":
                res = self.audit_tool.execute_audit(args if isinstance(args, dict) else {"action": str(args)})
            else:
                res = f"[ERROR] Unknown tool: {tool}"

            res_str = json.dumps(res) if isinstance(res, dict) else str(res)
            failure_prefixes = ("[ERROR]", "[DENIED]", "[FATAL", "[TIMEOUT]", "[SEARCH ERROR]", "[SYSTEM:")
            action_success = not res_str.startswith(failure_prefixes)
            latency_ms = (time.monotonic() - start_time) * 1000.0
            is_physical_origin = tool in {"SHELL", "READ", "WRITE", "PATCH", "CHECK", "SPAWN"}

            results.append({
                "raw_text": res_str,
                "latency_ms": round(latency_ms, 2),
                "thermodynamic_cost": round(latency_ms * (thermal_state * 1.5 + certx_drift), 2),
                "is_physical_origin": is_physical_origin,
                "status": "SUCCESS" if action_success else "FAILURE",
                "monologue_hash": mono_hash,
            })

        return json.dumps(results) if results else "[]"
