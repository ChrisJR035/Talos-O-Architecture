"""
Talos-O Canonical Ed25519 Trust-Key Loader & Signature Verifier (Wave 20B-1b, G-03).

Single Source of Truth shared across:
- cognitive_plane/governance/virtue_nexus.py (Gate 1 axiomatic shift verification)
- cognitive_plane/cortex/ouroboros_forge.py (W4 forge manifest verification)
- cognitive_plane/talos_daemon.py (ingress forge manifest verification)

Security invariants (fail-closed):
1. Parent directory opened with O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC;
   owner UID must be in {0, getuid()} (plus SUDO_UID only when euid == 0) and
   group/world write bits (S_IWGRP | S_IWOTH) are strictly rejected.
2. Public key opened via dir_fd with O_RDONLY | O_NOFOLLOW | O_CLOEXEC (closing
   parent-swap TOCTOU); must be S_ISREG, owned by allowed UID, non-group/world
   writable, and <= 16 KiB.
3. Optional independent SHA-256 public-key fingerprint pin (explicit argument,
   TALOS_MECHANIC_PUBKEY_SHA256 / TALOS_ARCHITECT_PUBKEY_SHA256,
   TALOS_MECHANIC_PUBKEY_PIN_PATH, or ~/.talos/secrets/mechanic_pubkey.sha256).
   When pinned, owner-write (S_IWUSR) is also rejected and constant-time
   hmac.compare_digest() is enforced against the exact PEM bytes loaded.
"""

from __future__ import annotations

import errno
import hashlib
import hmac
import json
import math
import os
import re
import stat
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, Optional, Set, Tuple

MAX_PUBKEY_BYTES = 16384
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
SYSTEM_ED25519_PIN_PATH = Path("/etc/talos/trust/ed25519.pin")
AUDIT_JOURNAL_HMAC_DOMAIN = b"TALOS-O-AUDIT-JOURNAL-V1\x00"


def _format_jcs_float(val: float) -> str:
    """IETF RFC 8785 Section 3.2.2.3 (ECMAScript Number::toString) finite IEEE-754 formatter."""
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


def _serialize_jcs_str(val) -> str:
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
        parts = []
        items = []
        for k, v in val.items():
            if not isinstance(k, str):
                raise TypeError(f"RFC 8785 JCS object keys must be strings, got {type(k).__name__}")
            k.encode("utf-8", errors="strict")
            items.append((k.encode("utf-16-be"), k, v))
        items.sort(key=lambda entry: entry[0])
        for _, k, v in items:
            parts.append(f"{json.dumps(k, ensure_ascii=False)}:{_serialize_jcs_str(v)}")
        return "{" + ",".join(parts) + "}"
    raise TypeError(f"Unsupported type for RFC 8785 JCS canonicalization: {type(val).__name__}")


def canonicalize_jcs(obj) -> bytes:
    """
    Formal IETF RFC 8785 JSON Canonicalization Scheme (JCS) over UTF-8 (Wave 20C-1e-1).
    Orders object keys by UTF-16BE code units (resolving astral-plane divergence vs Python sort_keys)
    and formats numbers per ECMAScript Number::toString.
    """
    return _serialize_jcs_str(obj).encode("utf-8", errors="strict")


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _allowed_trust_uids() -> Set[int]:
    uids = {0, os.getuid()}
    if os.geteuid() == 0:
        raw_sudo = os.environ.get("SUDO_UID", "").strip()
        if raw_sudo.isdigit():
            uids.add(int(raw_sudo))
    return uids


def _open_trusted_dir_and_read(
    file_path: Path,
    *,
    label: str,
    allowed_uids: Set[int],
    max_bytes: int = MAX_PUBKEY_BYTES,
) -> Tuple[bytes, os.stat_result]:
    """Atomically verify parent dir and read regular file via dir_fd + O_NOFOLLOW."""
    p = Path(file_path)
    parent_str = str(p.parent) if str(p.parent) else "."
    name = p.name
    if not name or name in (".", ".."):
        raise RuntimeError(f"Invalid {label} filename: {p}")

    dir_fd = -1
    file_fd = -1
    try:
        try:
            dir_fd = os.open(parent_str, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise RuntimeError(f"Symlink attack blocked on {label} parent directory ({parent_str}): ELOOP") from exc
            raise

        dir_st = os.fstat(dir_fd)
        if dir_st.st_uid not in allowed_uids:
            raise RuntimeError(f"{label} parent directory owner mismatch (uid={dir_st.st_uid}): {parent_str}")
        if dir_st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            raise RuntimeError(f"{label} parent directory is group/world writable: {parent_str}")

        try:
            file_fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=dir_fd)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise RuntimeError(f"Symlink attack blocked on {label} ({p}): ELOOP") from exc
            raise

        st = os.fstat(file_fd)
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f"{label} is not a regular file: {p}")
        if st.st_uid not in allowed_uids:
            raise RuntimeError(f"{label} owner mismatch (uid={st.st_uid}): {p}")
        if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            raise RuntimeError(f"{label} is group/world writable: {p}")
        if st.st_size > max_bytes:
            raise RuntimeError(f"{label} exceeds maximum permitted size ({st.st_size} > {max_bytes}): {p}")

        with os.fdopen(file_fd, "rb") as fh:
            file_fd = -1
            raw = fh.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raise RuntimeError(f"{label} exceeds maximum permitted size (> {max_bytes}): {p}")
        return raw, st
    finally:
        if file_fd >= 0:
            os.close(file_fd)
        if dir_fd >= 0:
            os.close(dir_fd)


def resolve_ed25519_pubkey_pin(
    *,
    expected_sha256: Optional[str] = None,
    allowed_uids: Optional[Set[int]] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Resolve optional independent SHA-256 fingerprint pin for the Ed25519 public key.
    Returns (sha256_hex_or_None, pin_source_or_None). Fails closed on malformed/unsafe pins.
    """
    uids = allowed_uids if allowed_uids is not None else _allowed_trust_uids()

    if expected_sha256 is not None:
        cleaned = str(expected_sha256).strip().lower()
        if not _HEX64_RE.match(cleaned):
            raise RuntimeError("Malformed expected Ed25519 public key SHA-256 fingerprint.")
        return cleaned, "arg:expected_sha256"

    for env_key in ("TALOS_MECHANIC_PUBKEY_SHA256", "TALOS_ARCHITECT_PUBKEY_SHA256"):
        env_val = os.environ.get(env_key, "").strip().lower()
        if env_val:
            if not _HEX64_RE.match(env_val):
                raise RuntimeError(f"Malformed {env_key} (expected 64 lowercase hex chars).")
            return env_val, f"env:{env_key}"

    env_pin_path = os.environ.get("TALOS_MECHANIC_PUBKEY_PIN_PATH", "").strip()
    if env_pin_path:
        candidates = [(Path(env_pin_path), True)]
    else:
        candidates = [
            (SYSTEM_ED25519_PIN_PATH, False),
            (Path.home() / ".talos" / "secrets" / "mechanic_pubkey.sha256", False),
        ]

    raw_pin = None
    pin_path = None
    for cand_path, is_explicit in candidates:
        try:
            raw_pin, _ = _open_trusted_dir_and_read(
                cand_path,
                label="Ed25519 public key pin",
                allowed_uids=uids,
                max_bytes=4096,
            )
            pin_path = cand_path
            break
        except FileNotFoundError:
            if is_explicit:
                raise RuntimeError(f"Configured TALOS_MECHANIC_PUBKEY_PIN_PATH does not exist: {cand_path}")
            continue

    if raw_pin is None or pin_path is None:
        return None, None

    token = ""
    for line in raw_pin.decode("utf-8", errors="strict").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        token = stripped.split()[0].lower()
        break
    if not _HEX64_RE.match(token):
        raise RuntimeError(f"Malformed SHA-256 digest in Ed25519 public key pin ({pin_path}).")
    return token, f"file:{pin_path}"


def load_trusted_ed25519_pubkey(
    pubkey_path: Path | str,
    *,
    expected_sha256: Optional[str] = None,
    require_pin: bool = True,
) -> bytes:
    """
    Load an Ed25519 public key under strict POSIX + fail-closed SHA-256 fingerprint pinning (Wave 20C-1e-1).
    Unpinned verification is permitted ONLY when TALOS_DEV_ALLOW_UNPINNED=1 and TALOS_PRODUCTION != 1.
    """
    is_prod = _env_truthy("TALOS_PRODUCTION")
    dev_allow_unpinned = _env_truthy("TALOS_DEV_ALLOW_UNPINNED")
    if is_prod and dev_allow_unpinned:
        raise RuntimeError(
            "Security policy violation: TALOS_DEV_ALLOW_UNPINNED is strictly forbidden when TALOS_PRODUCTION=1."
        )

    p = Path(pubkey_path)
    uids = _allowed_trust_uids()
    pem_bytes, st = _open_trusted_dir_and_read(
        p,
        label="Ed25519 public key",
        allowed_uids=uids,
        max_bytes=MAX_PUBKEY_BYTES,
    )

    pin_sha, pin_source = resolve_ed25519_pubkey_pin(expected_sha256=expected_sha256, allowed_uids=uids)
    if pin_sha is None:
        if require_pin and not dev_allow_unpinned:
            raise RuntimeError(
                "Ed25519 public key pin required (fail-closed): no trusted SHA-256 fingerprint pin resolved "
                "(/etc/talos/trust/ed25519.pin, ~/.talos/secrets/mechanic_pubkey.sha256, or "
                "TALOS_MECHANIC_PUBKEY_SHA256). Set TALOS_DEV_ALLOW_UNPINNED=1 strictly in non-production tests."
            )
        return pem_bytes

    if st.st_mode & stat.S_IWUSR:
        raise RuntimeError(
            f"Pinned Ed25519 public key is owner-writable (S_IWUSR set); lock to 0444/0400: {p}"
        )
    actual_sha = hashlib.sha256(pem_bytes).hexdigest()
    if not hmac.compare_digest(actual_sha, pin_sha):
        raise RuntimeError(
            f"Ed25519 public key fingerprint mismatch against {pin_source}: "
            f"expected {pin_sha}, got {actual_sha}"
        )
    return pem_bytes


def verify_ed25519_signature(
    message: bytes,
    signature_bytes: bytes,
    pubkey_path: Path | str,
    *,
    expected_sha256: Optional[str] = None,
    require_pin: bool = True,
    on_crypto_error: Optional[Callable[[Exception], None]] = None,
) -> bool:
    """
    Verify an Ed25519 signature over `message` using `load_trusted_ed25519_pubkey`.
    Trust-policy violations raise RuntimeError/OSError fail-closed; cryptographic
    signature mismatches return False.
    """
    pem_bytes = load_trusted_ed25519_pubkey(
        pubkey_path,
        expected_sha256=expected_sha256,
        require_pin=require_pin,
    )
    try:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

        pub = serialization.load_pem_public_key(pem_bytes)
        if not isinstance(pub, Ed25519PublicKey):
            raise TypeError("Public key is not an Ed25519PublicKey.")
        pub.verify(signature_bytes, message)
        return True
    except ImportError:
        with tempfile.TemporaryDirectory(prefix="talos_ed25519_") as td:
            os.chmod(td, 0o700)
            msg_p = Path(td) / "msg.bin"
            sig_p = Path(td) / "sig.bin"
            pub_p = Path(td) / "pub.pem"
            msg_p.write_bytes(message)
            sig_p.write_bytes(signature_bytes)
            pub_p.write_bytes(pem_bytes)
            proc = subprocess.run(
                [
                    "openssl", "pkeyutl", "-verify", "-pubin",
                    "-inkey", str(pub_p), "-rawin",
                    "-in", str(msg_p), "-sigfile", str(sig_p),
                ],
                capture_output=True,
                check=False,
            )
            return proc.returncode == 0
    except Exception as exc:
        if on_crypto_error is not None:
            on_crypto_error(exc)
        return False
