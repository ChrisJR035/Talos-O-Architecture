#!/usr/bin/env python3
"""
Talos-O Separate-UID Trust & Audit Custody Daemon (Wave 20C-1e-2, P0-2b).

Isolates HMAC key custody, RFC 8785 JCS AuditJournal append/consensus, two-phase
ShiftNonceStore persistence, forward-secure epoch key ratcheting (Schneier-Kelsey),
and hardware TPM 2.0 NV monotonic counter rollback defense under a dedicated OS UID
(`talos-auditd`) accessed exclusively over an SO_PEERCRED-authenticated Unix socket.

Pure Python standard library: runs under /usr/bin/python3 with ProtectHome=yes and
zero GPU, LLM, or venv dependencies.
"""

from __future__ import annotations

import argparse
import errno
import fcntl
import hashlib
import hmac
import json
import math
import os
import pwd
import re
import secrets
import signal
import socket
import stat
import struct
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

VIRTUE_DIM = 12
VIRTUE_SCHEMA_VERSION = "2.0"
AUDIT_WINDOW_DEFAULT = 50
AUDIT_Q10_FLOOR = 0.72
MAX_RPC_BYTES = 65536
MAX_NONCE_LEN = 128
AUDIT_JOURNAL_HMAC_DOMAIN = b"TALOS-O-AUDIT-JOURNAL-V1\x00"
FSS_EPOCH_RATCHET_DOMAIN = b"TALOS-O-FSS-EPOCH-RATCHET-V1\x00"
FSS_WITNESS_HMAC_DOMAIN = b"TALOS-O-FSS-WITNESS-V1\x00"
DEFAULT_TPM2_NV_HANDLE = "0x01500100"
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_NV_HANDLE_RE = re.compile(r"^0x[0-9a-fA-F]{8}$")


def _emit_auditd_log(level: str, message: str, **kwargs: Any) -> None:
    rec = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "level": str(level),
        "subsystem": "TALOS_AUDITD",
        "message": str(message),
    }
    rec.update(kwargs)
    try:
        sys.stderr.write(json.dumps(rec, default=str, separators=(",", ":")) + "\n")
        sys.stderr.flush()
    except OSError as exc:
        _ = exc


def _format_jcs_float(val: float) -> str:
    """IETF RFC 8785 Section 3.2.2.3 finite IEEE-754 formatter."""
    if not math.isfinite(val):
        raise ValueError(f"RFC 8785 JCS forbids non-finite float: {val!r}")
    if val == 0.0:
        return "0"
    sign = "-" if val < 0.0 else ""
    raw = repr(abs(val)).lower()
    if "e" in raw:
        mant, exp_str = raw.split("e", 1)
        exp10 = int(exp_str)
    else:
        mant = raw
        exp10 = 0
    if "." in mant:
        int_part, frac_part = mant.split(".", 1)
        digits = int_part + frac_part
        exp10 -= len(frac_part)
    else:
        digits = mant
    digits = digits.lstrip("0")
    stripped = digits.rstrip("0")
    exp10 += len(digits) - len(stripped)
    digits = stripped
    k = len(digits)
    n = exp10 + k
    if k <= n <= 21:
        body = digits + ("0" * (n - k))
    elif 0 < n <= 21:
        body = digits[:n] + "." + digits[n:]
    elif -6 < n <= 0:
        body = "0." + ("0" * (-n)) + digits
    elif k == 1:
        e = n - 1
        body = f"{digits}e{'+' if e >= 0 else '-'}{abs(e)}"
    else:
        e = n - 1
        body = f"{digits[0]}.{digits[1:]}e{'+' if e >= 0 else '-'}{abs(e)}"
    return sign + body


def _serialize_jcs_str(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return _format_jcs_float(val)
    if isinstance(val, str):
        val.encode("utf-8", errors="strict")
        return json.dumps(val, ensure_ascii=False)
    if isinstance(val, (list, tuple)):
        return "[" + ",".join(_serialize_jcs_str(item) for item in val) + "]"
    if isinstance(val, dict):
        items = []
        for k, v in val.items():
            if not isinstance(k, str):
                raise TypeError(f"RFC 8785 JCS object keys must be strings, got {type(k).__name__}")
            k.encode("utf-8", errors="strict")
            items.append((k.encode("utf-16-be"), k, v))
        items.sort(key=lambda entry: entry[0])
        parts = [f"{json.dumps(k, ensure_ascii=False)}:{_serialize_jcs_str(v)}" for _, k, v in items]
        return "{" + ",".join(parts) + "}"
    raise TypeError(f"Unsupported type for RFC 8785 JCS canonicalization: {type(val).__name__}")


def canonicalize_jcs(obj: Any) -> bytes:
    """Formal IETF RFC 8785 JSON Canonicalization Scheme (UTF-16BE key sort, UTF-8)."""
    return _serialize_jcs_str(obj).encode("utf-8", errors="strict")


def _quantile_linear(values: List[float], q: float) -> float:
    svals = sorted(values)
    if not svals:
        return 0.0
    pos = float(q) * (len(svals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    return float(svals[lo] + (svals[hi] - svals[lo]) * (pos - lo))


class MonotonicCounterBackend:
    """Abstract hardware/software monotonic counter interface for paired rollback defense."""

    def read(self) -> int:
        raise NotImplementedError

    def increment(self) -> int:
        raise NotImplementedError

    @property
    def descriptor(self) -> str:
        return "abstract"


class InMemoryMonotonicCounter(MonotonicCounterBackend):
    """Deterministic in-memory monotonic counter for unit tests and rollback fault drills."""

    def __init__(self, initial: int = 0) -> None:
        self._lock = threading.Lock()
        self._value = int(initial)

    def read(self) -> int:
        with self._lock:
            return self._value

    def increment(self) -> int:
        with self._lock:
            self._value += 1
            return self._value

    @property
    def descriptor(self) -> str:
        return "memory:test_monotonic"


class TPM2MonotonicCounter(MonotonicCounterBackend):
    """
    Hardware TPM 2.0 NV Monotonic Counter (TPM2_NV_DefineSpace attributes=nt=counter).
    Incremented strictly at epoch or constitutional-shift boundaries to respect flash wear limits.
    """

    def __init__(self, nv_handle: str = DEFAULT_TPM2_NV_HANDLE) -> None:
        if not _NV_HANDLE_RE.match(str(nv_handle)):
            raise ValueError(f"Invalid TPM2 NV handle: {nv_handle!r}")
        self.nv_handle = str(nv_handle)
        self._lock = threading.Lock()

    def read(self) -> int:
        with self._lock:
            proc = subprocess.run(
                ["tpm2_nvread", "-C", "o", "-s", "8", self.nv_handle],
                capture_output=True,
                timeout=5.0,
                check=False,
            )
            if proc.returncode != 0 or len(proc.stdout) != 8:
                err = proc.stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"TPM2 NV counter read failed ({self.nv_handle}): rc={proc.returncode} {err}")
            return int.from_bytes(proc.stdout, byteorder="big", signed=False)

    def increment(self) -> int:
        with self._lock:
            proc = subprocess.run(
                ["tpm2_nvincrement", "-C", "o", self.nv_handle],
                capture_output=True,
                timeout=5.0,
                check=False,
            )
            if proc.returncode != 0:
                err = proc.stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"TPM2 NV counter increment failed ({self.nv_handle}): rc={proc.returncode} {err}")
        return self.read()

    @property
    def descriptor(self) -> str:
        return f"tpm2_nv:{self.nv_handle}"


def _atomic_write_dir_fd(dir_fd: int, target_name: str, payload: bytes, mode: int = 0o600) -> None:
    """Two-phase crash-consistent atomic file replace with single-attempt fsync + dir_fd fsync."""
    tmp_name = f".{target_name}.tmp.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(6)}"
    tmp_fd = -1
    try:
        tmp_fd = os.open(
            tmp_name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
            mode,
            dir_fd=dir_fd,
        )
        total = 0
        while total < len(payload):
            w = os.write(tmp_fd, payload[total:])
            if w <= 0:
                raise OSError(f"Short write staging {target_name}")
            total += w
        os.fsync(tmp_fd)
        os.close(tmp_fd)
        tmp_fd = -1
        os.replace(tmp_name, target_name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        tmp_name = ""
        os.fsync(dir_fd)
    finally:
        if tmp_fd >= 0:
            os.close(tmp_fd)
        if tmp_name:
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except OSError as exc:
                _emit_auditd_log("WARNING", "Failed to unlink staged temp file", file=tmp_name, error=str(exc))


def load_auditd_hmac_key(
    *,
    credentials_dir: Optional[Path] = None,
    credential_name: str = "audit_journal_hmac",
    hmac_key_path: Optional[Path] = None,
) -> Tuple[bytes, str]:
    """
    Load audit HMAC key exclusively from systemd's mount-namespace-isolated $CREDENTIALS_DIRECTORY
    or an explicit non-symlink 0400/0600 file path (never from process environment variables).
    """
    cred_env = os.environ.get("CREDENTIALS_DIRECTORY", "").strip()
    resolved_cred_dir = credentials_dir if credentials_dir is not None else (Path(cred_env) if cred_env else None)
    if resolved_cred_dir is not None:
        key_path = Path(resolved_cred_dir) / credential_name
        source = f"systemd_credential:{credential_name}"
    elif hmac_key_path is not None:
        key_path = Path(hmac_key_path)
        source = f"file:{key_path}"
    else:
        raise RuntimeError(
            "Audit HMAC key unavailable: neither $CREDENTIALS_DIRECTORY nor explicit hmac_key_path configured."
        )

    parent_str = str(key_path.parent) if str(key_path.parent) else "."
    dir_fd = -1
    key_fd = -1
    try:
        allowed_uids = {0, os.geteuid()}
        dir_fd = os.open(parent_str, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        dir_st = os.fstat(dir_fd)
        if dir_st.st_uid not in allowed_uids:
            raise RuntimeError(f"Audit HMAC key parent directory owner mismatch (uid={dir_st.st_uid}): {parent_str}")
        if dir_st.st_mode & (stat.S_IWGRP | stat.S_IWOTH | stat.S_IROTH | stat.S_IXOTH):
            raise RuntimeError(f"Audit HMAC key parent directory has unsafe permissions: {parent_str}")

        key_fd = os.open(key_path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=dir_fd)
        st = os.fstat(key_fd)
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f"Audit HMAC key is not a regular file: {key_path}")
        if st.st_uid not in allowed_uids:
            raise RuntimeError(f"Audit HMAC key owner mismatch (uid={st.st_uid}): {key_path}")
        if resolved_cred_dir is not None:
            # systemd LoadCredentialEncrypted= exposes root-owned read-only (0444/0440) files inside
            # a per-unit mount-namespace-isolated 0500/0550 $CREDENTIALS_DIRECTORY tmpfs.
            if st.st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH):
                raise RuntimeError(f"Systemd credential HMAC key must be strictly read-only: {key_path}")
        else:
            if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH | stat.S_IRGRP | stat.S_IROTH):
                raise RuntimeError(f"Audit HMAC key has unsafe group/world permissions: {key_path}")
        if st.st_size < 32 or st.st_size > 4096:
            raise RuntimeError(f"Audit HMAC key size out of bounds ({st.st_size} B)")
        with os.fdopen(key_fd, "rb") as fh:
            key_fd = -1
            raw = fh.read(4097)
        if len(raw) < 32 or len(raw) > 4096:
            raise RuntimeError("Audit HMAC key length out of bounds (expected 32..4096 B)")
        return raw, source
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise RuntimeError(f"Symlink attack blocked on Audit HMAC key ({key_path}): ELOOP") from exc
        raise
    finally:
        if key_fd >= 0:
            os.close(key_fd)
        if dir_fd >= 0:
            os.close(dir_fd)


class AuditCustodyEngine:
    """
    Core isolated state machine owned exclusively by talos-auditd:
    - RFC 8785 JCS SHA-256 + keyed HMAC-SHA256 AuditJournal.txt
    - External head anchor + hardware monotonic counter rollback detection
    - Two-phase crash-consistent ShiftNonceStore
    - Forward-secure Schneier-Kelsey epoch key ratcheting & witness receipt generation
    """

    def __init__(
        self,
        state_dir: Path,
        hmac_key: bytes,
        *,
        counter: Optional[MonotonicCounterBackend] = None,
        counter_baseline: int = 0,
        journal_path: Optional[Path] = None,
        key_source: str = "explicit",
    ) -> None:
        if len(hmac_key) < 32:
            raise ValueError("HMAC key must be at least 32 bytes")
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
        self.journal_path = Path(journal_path) if journal_path is not None else (self.state_dir / "AuditJournal.txt")
        self.journal_path.parent.mkdir(parents=True, exist_ok=True)
        self.head_anchor_path = self.state_dir / "audit_journal_head.json"
        self.nonce_ledger_path = self.state_dir / "axiomatic_shift_nonces.jsonl"
        self.fss_state_path = self.state_dir / "fss_epoch_state.json"
        self.witness_log_path = self.state_dir / "epoch_witnesses.jsonl"
        self._hmac_key = bytes(hmac_key)
        self._key_source = str(key_source)
        self._counter = counter
        self._counter_baseline = int(counter_baseline)
        self._lock = threading.RLock()
        self._fss_epoch = 0
        self._fss_key = hashlib.sha256(FSS_EPOCH_RATCHET_DOMAIN + self._hmac_key + (0).to_bytes(8, "little")).digest()
        self._load_or_init_fss_state()

    @staticmethod
    def _hash_body(body: Dict[str, Any]) -> str:
        return hashlib.sha256(canonicalize_jcs(body)).hexdigest()

    def _compute_hmac(self, body: Dict[str, Any], entry_hash: str) -> str:
        msg = AUDIT_JOURNAL_HMAC_DOMAIN + canonicalize_jcs(body) + b"\x00" + str(entry_hash).encode("ascii")
        return hmac.new(self._hmac_key, msg, hashlib.sha256).hexdigest()

    def _open_state_dir_fd(self) -> int:
        dir_fd = os.open(str(self.state_dir), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        st = os.fstat(dir_fd)
        if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            os.close(dir_fd)
            raise RuntimeError(f"talos-auditd state_dir is group/world writable: {self.state_dir}")
        return dir_fd

    def _load_or_init_fss_state(self) -> None:
        if not self.fss_state_path.exists():
            return
        raw = json.loads(self.fss_state_path.read_text(encoding="utf-8", errors="strict"))
        if isinstance(raw, dict) and isinstance(raw.get("epoch"), int) and isinstance(raw.get("epoch_key_hex"), str):
            self._fss_epoch = int(raw["epoch"])
            self._fss_key = bytes.fromhex(raw["epoch_key_hex"])

    def _read_head_anchor(self, dir_fd: int) -> Optional[Dict[str, Any]]:
        fd = -1
        try:
            fd = os.open(self.head_anchor_path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=dir_fd)
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise RuntimeError("AuditJournal head anchor is not a regular file.")
            with os.fdopen(fd, "r", encoding="utf-8") as fh:
                fd = -1
                data = json.loads(fh.read(8192))
            if not isinstance(data, dict):
                raise RuntimeError("Malformed AuditJournal head anchor.")
            return data
        except FileNotFoundError:
            return None
        finally:
            if fd >= 0:
                os.close(fd)

    def _verify_chain_and_rollback(
        self,
        lines: List[str],
        head_anchor: Optional[Dict[str, Any]],
    ) -> Tuple[bool, Dict[str, Any]]:
        hw_counter = self._counter.read() if self._counter is not None else None
        if head_anchor is not None and hw_counter is not None:
            disk_counter = head_anchor.get("monotonic_counter")
            if not isinstance(disk_counter, int) or disk_counter < hw_counter:
                return False, {
                    "reason": "monotonic_counter_rollback_detected",
                    "disk_counter": disk_counter,
                    "hw_counter": hw_counter,
                }

        if not lines:
            if head_anchor is not None:
                return False, {"reason": "truncation_empty_journal_with_head_anchor"}
            if hw_counter is not None and hw_counter > self._counter_baseline:
                return False, {
                    "reason": "monotonic_counter_rollback_detected",
                    "disk_counter": self._counter_baseline,
                    "hw_counter": hw_counter,
                }
            return True, {"entries": 0, "last_seq": -1, "last_hash": "GENESIS", "last_hmac": "", "hw_counter": hw_counter}

        expected_prev = "GENESIS"
        last_seq = -1
        last_hash = ""
        last_hmac = ""
        records: List[Dict[str, Any]] = []
        for idx, line in enumerate(lines):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                return False, {"reason": "corrupt_json", "seq": idx, "error": str(exc)}
            if not isinstance(rec, dict):
                return False, {"reason": "non_dict_entry", "seq": idx}
            if rec.get("seq") != idx:
                return False, {"reason": "seq_mismatch", "expected": idx, "got": rec.get("seq")}
            if rec.get("prev_hash") != expected_prev:
                return False, {"reason": "prev_hash_mismatch", "seq": idx}
            eh = rec.get("entry_hash")
            em = rec.get("entry_hmac")
            if not (isinstance(eh, str) and _HEX64_RE.match(eh) and isinstance(em, str) and _HEX64_RE.match(em)):
                return False, {"reason": "invalid_hash_or_hmac_format", "seq": idx}
            body = {k: v for k, v in rec.items() if k not in {"entry_hash", "entry_hmac"}}
            calc_h = self._hash_body(body)
            if not hmac.compare_digest(calc_h, eh):
                return False, {"reason": "entry_hash_mismatch", "seq": idx}
            calc_m = self._compute_hmac(body, eh)
            if not hmac.compare_digest(calc_m, em):
                return False, {"reason": "entry_hmac_mismatch", "seq": idx}
            expected_prev = eh
            last_seq = idx
            last_hash = eh
            last_hmac = em
            records.append(rec)

        if head_anchor is None:
            return False, {"reason": "missing_external_head_anchor"}
        if (
            head_anchor.get("seq") != last_seq
            or not isinstance(head_anchor.get("entry_hash"), str)
            or not isinstance(head_anchor.get("entry_hmac"), str)
            or not hmac.compare_digest(head_anchor["entry_hash"], last_hash)
            or not hmac.compare_digest(head_anchor["entry_hmac"], last_hmac)
        ):
            return False, {"reason": "head_anchor_mismatch_possible_rollback"}

        return True, {
            "entries": len(records),
            "last_seq": last_seq,
            "last_hash": last_hash,
            "last_hmac": last_hmac,
            "records": records,
            "hw_counter": hw_counter,
        }

    def append_audit(
        self,
        *,
        virtue_scores: Iterable[float],
        t_die_c: float,
        scar_status: str = "NONE",
        post_scar_delta_v: float = 0.0,
        scar_id: Optional[str] = None,
        anchor_status: str = "cryptographically_verified",
    ) -> Dict[str, Any]:
        vals = [float(x) for x in virtue_scores]
        if len(vals) != VIRTUE_DIM or any((not math.isfinite(x)) or x < 0.0 or x > 1.0 for x in vals):
            raise ValueError("virtue_scores must be finite 12D vector in [0.0, 1.0]")
        t_val = float(t_die_c)
        d_val = float(post_scar_delta_v)
        if not (math.isfinite(t_val) and math.isfinite(d_val)):
            raise ValueError("t_die_c and post_scar_delta_v must be finite")

        with self._lock:
            state_fd = -1
            j_dir_fd = -1
            j_fd = -1
            locked = False
            try:
                state_fd = self._open_state_dir_fd()
                j_dir_fd = os.open(
                    str(self.journal_path.parent),
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                )
                j_fd = os.open(
                    self.journal_path.name,
                    os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC,
                    0o600,
                    dir_fd=j_dir_fd,
                )
                fcntl.flock(j_fd, fcntl.LOCK_EX)
                locked = True

                os.lseek(j_fd, 0, os.SEEK_SET)
                chunks: List[bytes] = []
                while True:
                    blk = os.read(j_fd, 65536)
                    if not blk:
                        break
                    chunks.append(blk)
                lines = [ln.strip() for ln in b"".join(chunks).decode("utf-8", errors="strict").splitlines() if ln.strip()]
                head_anchor = self._read_head_anchor(state_fd)
                ok, info = self._verify_chain_and_rollback(lines, head_anchor)
                if not ok:
                    raise RuntimeError(f"Pre-append audit verification failed: {info}")

                seq = info["last_seq"] + 1
                prev_hash = info["last_hash"]
                body = {
                    "schema_version": VIRTUE_SCHEMA_VERSION,
                    "seq": seq,
                    "prev_hash": prev_hash,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "anchor_status": str(anchor_status),
                    "t_die_c": round(t_val, 3),
                    "virtue_scores": [round(x, 6) for x in vals],
                    "min_virtue": round(min(vals), 6),
                    "scar_status": str(scar_status),
                    "scar_id": None if scar_id is None else str(scar_id),
                    "post_scar_delta_v": round(d_val, 6),
                }
                entry = dict(body)
                eh = self._hash_body(body)
                em = self._compute_hmac(body, eh)
                entry["entry_hash"] = eh
                entry["entry_hmac"] = em

                payload = canonicalize_jcs(entry) + b"\n"
                os.lseek(j_fd, 0, os.SEEK_END)
                written_total = 0
                while written_total < len(payload):
                    w = os.write(j_fd, payload[written_total:])
                    if w <= 0:
                        raise OSError("Short write appending talos-auditd journal")
                    written_total += w
                os.fsync(j_fd)

                hw_counter = self._counter.read() if self._counter is not None else 0
                anchor_obj = {
                    "seq": seq,
                    "entry_hash": eh,
                    "entry_hmac": em,
                    "epoch": self._fss_epoch,
                    "monotonic_counter": hw_counter,
                    "updated_at": entry["timestamp"],
                }
                _atomic_write_dir_fd(state_fd, self.head_anchor_path.name, canonicalize_jcs(anchor_obj) + b"\n", 0o600)
                return entry
            finally:
                if locked and j_fd >= 0:
                    fcntl.flock(j_fd, fcntl.LOCK_UN)
                if j_fd >= 0:
                    os.close(j_fd)
                if j_dir_fd >= 0:
                    os.close(j_dir_fd)
                if state_fd >= 0:
                    os.close(state_fd)

    def verify_consensus(self, window: int = AUDIT_WINDOW_DEFAULT) -> Tuple[bool, Dict[str, Any]]:
        with self._lock:
            state_fd = -1
            j_dir_fd = -1
            j_fd = -1
            locked = False
            try:
                state_fd = self._open_state_dir_fd()
                head_anchor = self._read_head_anchor(state_fd)
                j_dir_fd = os.open(
                    str(self.journal_path.parent),
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                )
                try:
                    j_fd = os.open(self.journal_path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=j_dir_fd)
                except FileNotFoundError:
                    ok_empty, info_empty = self._verify_chain_and_rollback([], head_anchor)
                    if not ok_empty:
                        return False, info_empty
                    return False, {"reason": "insufficient_audit_history", "entries": 0, "required": int(window)}
                fcntl.flock(j_fd, fcntl.LOCK_SH)
                locked = True
                chunks: List[bytes] = []
                while True:
                    blk = os.read(j_fd, 65536)
                    if not blk:
                        break
                    chunks.append(blk)
                lines = [ln.strip() for ln in b"".join(chunks).decode("utf-8", errors="strict").splitlines() if ln.strip()]
                ok, info = self._verify_chain_and_rollback(lines, head_anchor)
                if not ok:
                    return False, info

                records = info.get("records", [])
                if len(records) < int(window):
                    return False, {"reason": "insufficient_audit_history", "entries": len(records), "required": int(window)}

                trailing = records[-int(window) :]
                min_vs: List[float] = []
                for rec in trailing:
                    scores = rec.get("virtue_scores")
                    if not isinstance(scores, list) or len(scores) != VIRTUE_DIM:
                        return False, {"reason": "invalid_virtue_scores", "seq": rec.get("seq")}
                    fvals = [float(x) for x in scores]
                    if any((not math.isfinite(x)) or x < 0.0 or x > 1.0 for x in fvals):
                        return False, {"reason": "virtue_scores_out_of_bounds", "seq": rec.get("seq")}
                    scar_st = str(rec.get("scar_status", "NONE")).upper()
                    if scar_st.startswith("OPEN_"):
                        return False, {"reason": "open_scar_in_window", "seq": rec.get("seq"), "scar_status": scar_st}
                    if scar_st.startswith("RESOLVED") and float(rec.get("post_scar_delta_v", 0.0)) <= 0.0:
                        return False, {"reason": "non_positive_post_scar_recovery", "seq": rec.get("seq")}
                    min_vs.append(min(fvals))

                q10 = _quantile_linear(min_vs, 0.10)
                if q10 < AUDIT_Q10_FLOOR:
                    return False, {"reason": "q10_below_floor", "q10": round(q10, 6), "floor": AUDIT_Q10_FLOOR}
                return True, {
                    "entries": len(records),
                    "window": int(window),
                    "q10_min_virtue": round(q10, 6),
                    "last_seq": info["last_seq"],
                    "last_hash": info["last_hash"],
                    "epoch": self._fss_epoch,
                    "hw_counter": info.get("hw_counter"),
                }
            finally:
                if locked and j_fd >= 0:
                    fcntl.flock(j_fd, fcntl.LOCK_UN)
                if j_fd >= 0:
                    os.close(j_fd)
                if j_dir_fd >= 0:
                    os.close(j_dir_fd)
                if state_fd >= 0:
                    os.close(state_fd)

    def seal_epoch(self, reason: str = "epoch_boundary") -> Dict[str, Any]:
        """
        Forward-Secure Sealing (Schneier-Kelsey key ratchet) + hardware monotonic counter bump.
        Destroys the prior epoch MAC key after sealing so post-compromise actors cannot forge
        earlier epoch witness receipts, and pins the new hardware monotonic counter to head anchor.
        """
        with self._lock:
            state_fd = -1
            try:
                state_fd = self._open_state_dir_fd()
                head_anchor = self._read_head_anchor(state_fd)
                new_counter = self._counter.increment() if self._counter is not None else 0
                prev_epoch = self._fss_epoch
                sealing_key = self._fss_key

                witness_body = {
                    "schema": "talos_fss_epoch_witness_v1",
                    "epoch": prev_epoch,
                    "monotonic_counter": new_counter,
                    "counter_backend": self._counter.descriptor if self._counter is not None else "none",
                    "reason": str(reason),
                    "head_seq": head_anchor["seq"] if isinstance(head_anchor, dict) else -1,
                    "head_hash": head_anchor["entry_hash"] if isinstance(head_anchor, dict) else "GENESIS",
                    "sealed_at": datetime.now(timezone.utc).isoformat(),
                }
                canon = canonicalize_jcs(witness_body)
                witness_mac = hmac.new(sealing_key, FSS_WITNESS_HMAC_DOMAIN + canon, hashlib.sha256).hexdigest()
                receipt = dict(witness_body)
                receipt["epoch_mac"] = witness_mac

                # Forward-ratchet key and overwrite previous epoch key on disk immediately
                next_epoch = prev_epoch + 1
                next_key = hashlib.sha256(
                    FSS_EPOCH_RATCHET_DOMAIN + sealing_key + next_epoch.to_bytes(8, "little")
                ).digest()
                self._fss_epoch = next_epoch
                self._fss_key = next_key

                fss_payload = canonicalize_jcs(
                    {"epoch": self._fss_epoch, "epoch_key_hex": self._fss_key.hex(), "monotonic_counter": new_counter}
                ) + b"\n"
                _atomic_write_dir_fd(state_fd, self.fss_state_path.name, fss_payload, 0o600)

                if isinstance(head_anchor, dict):
                    updated_anchor = dict(head_anchor)
                    updated_anchor["epoch"] = self._fss_epoch
                    updated_anchor["monotonic_counter"] = new_counter
                    updated_anchor["updated_at"] = receipt["sealed_at"]
                    _atomic_write_dir_fd(
                        state_fd,
                        self.head_anchor_path.name,
                        canonicalize_jcs(updated_anchor) + b"\n",
                        0o600,
                    )

                w_fd = os.open(
                    self.witness_log_path.name,
                    os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW | os.O_CLOEXEC,
                    0o600,
                    dir_fd=state_fd,
                )
                try:
                    w_line = canonicalize_jcs(receipt) + b"\n"
                    os.write(w_fd, w_line)
                    os.fsync(w_fd)
                finally:
                    os.close(w_fd)
                return receipt
            finally:
                if state_fd >= 0:
                    os.close(state_fd)

    @staticmethod
    def _validate_nonce(raw_nonce: Any) -> Tuple[Optional[str], str]:
        if not isinstance(raw_nonce, str):
            return None, "invalid_nonce_type"
        nonce = raw_nonce.strip()
        if not nonce or nonce != raw_nonce or len(nonce) > MAX_NONCE_LEN:
            return None, "invalid_nonce_format"
        if any(ord(ch) < 32 or ch.isspace() for ch in nonce):
            return None, "invalid_nonce_chars"
        return nonce, "ok"

    def _read_nonces_locked(self, state_fd: int) -> Tuple[bytes, Set[str]]:
        fd = -1
        try:
            fd = os.open(self.nonce_ledger_path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=state_fd)
            chunks: List[bytes] = []
            while True:
                blk = os.read(fd, 65536)
                if not blk:
                    break
                chunks.append(blk)
            raw = b"".join(chunks)
            seen: Set[str] = set()
            for lineno, ln in enumerate(raw.decode("utf-8", errors="strict").splitlines(), start=1):
                s = ln.strip()
                if not s:
                    continue
                rec = json.loads(s)
                if not isinstance(rec, dict) or not isinstance(rec.get("nonce"), str) or not rec["nonce"]:
                    raise ValueError(f"Malformed nonce line {lineno}")
                seen.add(rec["nonce"])
            return raw, seen
        except FileNotFoundError:
            return b"", set()
        finally:
            if fd >= 0:
                os.close(fd)

    def check_nonce(self, raw_nonce: Any) -> Tuple[bool, str]:
        nonce, v_reason = self._validate_nonce(raw_nonce)
        if nonce is None:
            return False, v_reason
        with self._lock:
            state_fd = -1
            try:
                state_fd = self._open_state_dir_fd()
                _, seen = self._read_nonces_locked(state_fd)
                if nonce in seen:
                    return False, "replayed_nonce"
                return True, "ok"
            except Exception as exc:
                _emit_auditd_log("CRITICAL", "Auditd nonce check failed", error=str(exc))
                return False, "persistence_error"
            finally:
                if state_fd >= 0:
                    os.close(state_fd)

    def consume_nonce(self, raw_nonce: Any, diff_hash: str = "") -> Tuple[bool, str]:
        nonce, v_reason = self._validate_nonce(raw_nonce)
        if nonce is None:
            return False, v_reason
        with self._lock:
            state_fd = -1
            lock_fd = -1
            locked = False
            try:
                state_fd = self._open_state_dir_fd()
                lock_fd = os.open(
                    f".{self.nonce_ledger_path.name}.lock",
                    os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC,
                    0o600,
                    dir_fd=state_fd,
                )
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
                locked = True
                existing, seen = self._read_nonces_locked(state_fd)
                if nonce in seen:
                    return False, "replayed_nonce"
                new_counter = self._counter.increment() if self._counter is not None else 0
                rec = {
                    "nonce": nonce,
                    "diff_hash": str(diff_hash),
                    "consumed_at": datetime.now(timezone.utc).isoformat(),
                    "monotonic_counter": new_counter,
                    "phase": "committed",
                }
                line = canonicalize_jcs(rec) + b"\n"
                content = (existing + b"\n" + line) if (existing and not existing.endswith(b"\n")) else (existing + line)
                _atomic_write_dir_fd(state_fd, self.nonce_ledger_path.name, content, 0o600)
                head_anchor = self._read_head_anchor(state_fd)
                if isinstance(head_anchor, dict):
                    updated_anchor = dict(head_anchor)
                    updated_anchor["monotonic_counter"] = new_counter
                    _atomic_write_dir_fd(
                        state_fd,
                        self.head_anchor_path.name,
                        canonicalize_jcs(updated_anchor) + b"\n",
                        0o600,
                    )
                return True, "ok"
            except Exception as exc:
                _emit_auditd_log("CRITICAL", "Auditd nonce consume failed", error=str(exc))
                return False, "persistence_error"
            finally:
                if locked and lock_fd >= 0:
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                if lock_fd >= 0:
                    os.close(lock_fd)
                if state_fd >= 0:
                    os.close(state_fd)

    def health(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "ok": True,
                "uid": os.geteuid(),
                "epoch": self._fss_epoch,
                "key_source": self._key_source,
                "counter_backend": self._counter.descriptor if self._counter is not None else "none",
                "counter_value": self._counter.read() if self._counter is not None else 0,
            }


def _get_peer_cred(conn: socket.socket) -> Tuple[int, int, int]:
    raw = conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
    return struct.unpack("3i", raw)


class TalosAuditDaemon:
    """SO_PEERCRED-authenticated AF_UNIX daemon hosting AuditCustodyEngine."""

    def __init__(
        self,
        socket_path: Path,
        engine: AuditCustodyEngine,
        *,
        allowed_uids: Set[int],
        peer_cred_fn: Callable[[socket.socket], Tuple[int, int, int]] = _get_peer_cred,
    ) -> None:
        self.socket_path = Path(socket_path)
        self.engine = engine
        self.allowed_uids = set(int(u) for u in allowed_uids)
        self._peer_cred_fn = peer_cred_fn
        self._stop_event = threading.Event()
        self._sock: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None

    def _dispatch(self, req: Dict[str, Any]) -> Dict[str, Any]:
        op = req.get("op")
        if op == "health":
            return {"ok": True, "result": self.engine.health()}
        if op == "append_audit":
            entry = self.engine.append_audit(
                virtue_scores=req["virtue_scores"],
                t_die_c=req["t_die_c"],
                scar_status=req.get("scar_status", "NONE"),
                post_scar_delta_v=req.get("post_scar_delta_v", 0.0),
                scar_id=req.get("scar_id"),
                anchor_status=req.get("anchor_status", "cryptographically_verified"),
            )
            return {"ok": True, "result": entry}
        if op == "verify_consensus":
            valid, info = self.engine.verify_consensus(window=int(req.get("window", AUDIT_WINDOW_DEFAULT)))
            return {"ok": True, "result": {"valid": bool(valid), "info": info}}
        if op == "check_nonce":
            allowed, reason = self.engine.check_nonce(req.get("nonce"))
            return {"ok": True, "result": {"allowed": bool(allowed), "reason": reason}}
        if op == "consume_nonce":
            consumed, reason = self.engine.consume_nonce(req.get("nonce"), diff_hash=str(req.get("diff_hash", "")))
            return {"ok": True, "result": {"consumed": bool(consumed), "reason": reason}}
        if op == "seal_epoch":
            receipt = self.engine.seal_epoch(reason=str(req.get("reason", "epoch_boundary")))
            return {"ok": True, "result": receipt}
        return {"ok": False, "error": f"unsupported_op:{op}"}

    def _handle_client(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(3.0)
            peer_pid, peer_uid, _peer_gid = self._peer_cred_fn(conn)
            if peer_uid not in self.allowed_uids:
                _emit_auditd_log("CRITICAL", "Rejected unauthorized SO_PEERCRED caller", peer_pid=peer_pid, peer_uid=peer_uid)
                resp = {"ok": False, "error": f"peer_uid_denied:{peer_uid}"}
                conn.sendall(canonicalize_jcs(resp) + b"\n")
                return

            buf = bytearray()
            while len(buf) < MAX_RPC_BYTES:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                buf.extend(chunk)
                if b"\n" in chunk:
                    break
            if not buf or len(buf) > MAX_RPC_BYTES:
                conn.sendall(canonicalize_jcs({"ok": False, "error": "invalid_request_size"}) + b"\n")
                return
            req = json.loads(bytes(buf).split(b"\n", 1)[0].decode("utf-8", errors="strict"))
            if not isinstance(req, dict):
                conn.sendall(canonicalize_jcs({"ok": False, "error": "request_must_be_object"}) + b"\n")
                return
            resp = self._dispatch(req)
            conn.sendall(canonicalize_jcs(resp) + b"\n")
        except Exception as exc:
            try:
                conn.sendall(canonicalize_jcs({"ok": False, "error": f"{type(exc).__name__}: {exc}"}) + b"\n")
            except OSError as send_exc:
                _emit_auditd_log("WARNING", "Failed to send auditd error response", error=str(send_exc))
        finally:
            conn.close()

    def start_background(self) -> None:
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        if self.socket_path.exists() or self.socket_path.is_symlink():
            self.socket_path.unlink()
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(self.socket_path))
        os.chmod(self.socket_path, 0o666)
        srv.listen(32)
        srv.settimeout(0.2)
        self._sock = srv
        self._stop_event.clear()

        def _loop() -> None:
            while not self._stop_event.is_set():
                try:
                    conn, _ = srv.accept()
                except socket.timeout:
                    continue
                except OSError as exc:
                    if not self._stop_event.is_set():
                        _emit_auditd_log("WARNING", "Auditd accept loop error", error=str(exc))
                    break
                self._handle_client(conn)

        self._thread = threading.Thread(target=_loop, name="talos-auditd-accept", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError as exc:
                _emit_auditd_log("WARNING", "Error closing auditd socket", error=str(exc))
            self._sock = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        if self.socket_path.exists():
            try:
                self.socket_path.unlink()
            except OSError as exc:
                _emit_auditd_log("WARNING", "Error unlinking auditd socket", error=str(exc))


class AuditdClient:
    """Fail-closed AF_UNIX RPC client used by LogicTensorNetwork & ShiftNonceStore."""

    def __init__(self, socket_path: Path | str, *, timeout_s: float = 5.0) -> None:
        self.socket_path = Path(socket_path)
        self.timeout_s = float(timeout_s)

    def _call(self, payload: Dict[str, Any]) -> Any:
        raw_req = canonicalize_jcs(payload) + b"\n"
        if len(raw_req) > MAX_RPC_BYTES:
            raise ValueError("Auditd RPC request exceeds MAX_RPC_BYTES")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(self.timeout_s)
            sock.connect(str(self.socket_path))
            sock.sendall(raw_req)
            sock.shutdown(socket.SHUT_WR)
            chunks: List[bytes] = []
            total = 0
            while total < MAX_RPC_BYTES:
                blk = sock.recv(4096)
                if not blk:
                    break
                chunks.append(blk)
                total += len(blk)
                if b"\n" in blk:
                    break
        raw_resp = b"".join(chunks).split(b"\n", 1)[0].decode("utf-8", errors="strict")
        resp = json.loads(raw_resp)
        if not isinstance(resp, dict) or resp.get("ok") is not True:
            err = resp.get("error", "unknown_auditd_error") if isinstance(resp, dict) else "malformed_response"
            raise RuntimeError(f"talos-auditd RPC rejected: {err}")
        return resp["result"]

    def health(self) -> Dict[str, Any]:
        return self._call({"op": "health"})

    def append_audit(
        self,
        *,
        virtue_scores: Iterable[float],
        t_die_c: float,
        scar_status: str = "NONE",
        post_scar_delta_v: float = 0.0,
        scar_id: Optional[str] = None,
        anchor_status: str = "cryptographically_verified",
    ) -> Dict[str, Any]:
        return self._call(
            {
                "op": "append_audit",
                "virtue_scores": [float(x) for x in virtue_scores],
                "t_die_c": float(t_die_c),
                "scar_status": str(scar_status),
                "post_scar_delta_v": float(post_scar_delta_v),
                "scar_id": None if scar_id is None else str(scar_id),
                "anchor_status": str(anchor_status),
            }
        )

    def verify_consensus(self, window: int = AUDIT_WINDOW_DEFAULT) -> Tuple[bool, Dict[str, Any]]:
        res = self._call({"op": "verify_consensus", "window": int(window)})
        return bool(res["valid"]), dict(res["info"])

    def check_nonce(self, nonce: str) -> Tuple[bool, str]:
        res = self._call({"op": "check_nonce", "nonce": str(nonce)})
        return bool(res["allowed"]), str(res["reason"])

    def consume_nonce(self, nonce: str, diff_hash: str = "") -> Tuple[bool, str]:
        res = self._call({"op": "consume_nonce", "nonce": str(nonce), "diff_hash": str(diff_hash)})
        return bool(res["consumed"]), str(res["reason"])

    def seal_epoch(self, reason: str = "epoch_boundary") -> Dict[str, Any]:
        return self._call({"op": "seal_epoch", "reason": str(reason)})


def _resolve_allowed_uids_from_env() -> Set[int]:
    uids: Set[int] = {0}
    raw_uids = os.environ.get("TALOS_AUDITD_ALLOWED_UIDS", "").strip()
    for tok in raw_uids.split(","):
        tok = tok.strip()
        if tok.isdigit():
            uids.add(int(tok))
    raw_users = os.environ.get("TALOS_AUDITD_ALLOWED_USERS", "").strip()
    for uname in raw_users.split(","):
        uname = uname.strip()
        if not uname:
            continue
        try:
            uids.add(pwd.getpwnam(uname).pw_uid)
        except KeyError as exc:
            _emit_auditd_log("WARNING", "Configured allowed user not found", user=uname, error=str(exc))
    if len(uids) == 1:
        uids.add(os.getuid())
    return uids


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Talos-O separate-UID trust & audit custody daemon (talos-auditd).")
    parser.add_argument("--socket", type=Path, default=Path(os.environ.get("TALOS_AUDITD_SOCKET", "/run/talos-auditd/auditd.sock")))
    parser.add_argument("--state-dir", type=Path, default=Path(os.environ.get("TALOS_AUDITD_STATE_DIR", "/var/lib/talos-auditd")))
    parser.add_argument("--hmac-key-file", type=Path, default=None)
    parser.add_argument("--tpm2-nv-handle", type=str, default=os.environ.get("TALOS_TPM2_NV_HANDLE", "").strip())
    parser.add_argument("--tpm2-nv-baseline", type=int, default=int(os.environ.get("TALOS_TPM2_NV_BASELINE", "0") or "0"))
    args = parser.parse_args(argv)

    hmac_key, key_source = load_auditd_hmac_key(hmac_key_path=args.hmac_key_file)
    counter: Optional[MonotonicCounterBackend] = None
    if args.tpm2_nv_handle:
        counter = TPM2MonotonicCounter(nv_handle=args.tpm2_nv_handle)
        _ = counter.read()

    engine = AuditCustodyEngine(
        args.state_dir,
        hmac_key,
        counter=counter,
        counter_baseline=args.tpm2_nv_baseline,
        key_source=key_source,
    )
    allowed_uids = _resolve_allowed_uids_from_env()
    daemon = TalosAuditDaemon(args.socket, engine, allowed_uids=allowed_uids)
    daemon.start_background()
    _emit_auditd_log(
        "INFO",
        "talos-auditd ready",
        socket=str(args.socket),
        uid=os.geteuid(),
        key_source=key_source,
        counter=counter.descriptor if counter is not None else "none",
        allowed_uids=sorted(allowed_uids),
    )

    stop_flag = threading.Event()

    def _on_signal(_signum: int, _frame: Any) -> None:
        stop_flag.set()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    try:
        while not stop_flag.is_set():
            time.sleep(0.25)
    finally:
        daemon.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
