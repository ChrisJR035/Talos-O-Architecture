#!/usr/bin/env python3
"""
Talos-O Standalone Zero-Talos-Dependency Offline Constellation & Trust Verifier (Wave 20C-1e-1).

Mechanically validates without importing any Talos-O runtime module:
1. CONSTELLATION_LOCK.yaml constitutional & tracked artifact SHA-256 digests.
2. Independent Genesis anchor file vs SHA-256 pin & read-only mode (0444/0400).
3. Ed25519 public key vs independent SHA-256 pin + RFC 8785 JCS signed manifest via openssl.
4. ShiftNonceStore JSONL ledger schema & zero-duplicate replay invariants.
5. AuditJournal.txt full 0..N-1 RFC 8785 JCS SHA-256 + keyed HMAC-SHA256 chain & external head anchor.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import math
import os
import re
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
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


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            blk = fh.read(65536)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def _parse_pin_file(pin_path: Path) -> str:
    raw = pin_path.read_text(encoding="utf-8", errors="strict")
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        tok = s.split()[0].lower()
        if HEX64_RE.match(tok):
            return tok
        raise ValueError(f"Malformed 64-hex SHA-256 pin in {pin_path}")
    raise ValueError(f"Empty SHA-256 pin file: {pin_path}")


def _load_yaml_or_kv(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="strict")
    yaml_fallback_reason: Optional[str] = None
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text)
        if isinstance(data, dict):
            return data
        yaml_fallback_reason = "yaml_root_not_mapping"
    except ImportError as exc:
        yaml_fallback_reason = f"pyyaml_unavailable:{exc}"
    # Minimal stdlib fallback extracting key: "value" pairs for zero-wheel environments
    kv: Dict[str, Any] = {}
    for line in text.splitlines():
        m = re.match(r'^\s*([A-Za-z0-9_]+):\s*"([^"]+)"\s*$', line)
        if m:
            kv[m.group(1)] = m.group(2)
    return {"_flat": kv, "_yaml_fallback": yaml_fallback_reason}


def verify_constellation_lock(repo_root: Path, lock_path: Path) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []
    if not lock_path.is_file():
        return {"ok": False, "error": f"lock_missing:{lock_path}", "checks": checks}

    parsed = _load_yaml_or_kv(lock_path)
    root = parsed.get("constellation_lock_v1", {}) if isinstance(parsed, dict) else {}
    flat = parsed.get("_flat", {}) if isinstance(parsed, dict) else {}

    def _get(nested_keys: Tuple[str, ...], flat_key: str) -> Optional[str]:
        cur: Any = root
        for k in nested_keys:
            if isinstance(cur, dict) and k in cur:
                cur = cur[k]
            else:
                cur = None
                break
        if isinstance(cur, str):
            return cur
        val = flat.get(flat_key)
        return val if isinstance(val, str) else None

    # 1. NEO_TECHNE_CODEX.md 16-hex digest
    codex_exp = _get(("constitutional_digests", "neo_techne_codex_sha256_16"), "neo_techne_codex_sha256_16")
    codex_p = repo_root / "NEO_TECHNE_CODEX.md"
    if codex_exp and codex_p.is_file():
        actual = _sha256_file(codex_p)
        ok = actual.startswith(codex_exp.lower())
        checks.append({"artifact": "NEO_TECHNE_CODEX.md", "expected": codex_exp.lower(), "actual": actual[: len(codex_exp)], "ok": ok})
    else:
        checks.append({"artifact": "NEO_TECHNE_CODEX.md", "ok": False, "error": "missing_artifact_or_digest"})

    # 2. Forge provenance manifest 64-hex digest
    fm_rel = _get(("sovereign_repositories", "linux_chimera", "forge_manifest"), "forge_manifest")
    fm_exp = _get(("sovereign_repositories", "linux_chimera", "forge_manifest_sha256"), "forge_manifest_sha256")
    if fm_rel and fm_exp:
        fm_p = repo_root / fm_rel
        if fm_p.is_file():
            actual = _sha256_file(fm_p)
            ok = hmac.compare_digest(actual, fm_exp.lower())
            checks.append({"artifact": fm_rel, "expected": fm_exp.lower(), "actual": actual, "ok": ok})
        else:
            checks.append({"artifact": fm_rel, "ok": False, "error": "file_missing"})

    # 3. Frozen cognitive baseline eval digest
    eval_spec = _get(("verified_runtime_artifacts", "frozen_cognitive_eval"), "frozen_cognitive_eval")
    if eval_spec:
        m = re.match(r"^\s*([^\s(]+)\s*\(sha256=([0-9a-fA-F]{16,64})\)", eval_spec)
        if m:
            ev_rel, ev_exp = m.group(1), m.group(2).lower()
            ev_p = repo_root / ev_rel
            if ev_p.is_file():
                actual = _sha256_file(ev_p)
                ok = actual.startswith(ev_exp)
                checks.append({"artifact": ev_rel, "expected": ev_exp, "actual": actual[: len(ev_exp)], "ok": ok})
            else:
                checks.append({"artifact": ev_rel, "ok": False, "error": "file_missing"})
        else:
            checks.append({"artifact": "frozen_cognitive_eval", "ok": False, "error": "unparseable_spec"})

    return {"ok": bool(checks) and all(c.get("ok") is True for c in checks), "lock_sha256": _sha256_file(lock_path), "checks": checks}


def verify_pinned_file(file_path: Path, pin_path: Path, *, require_readonly: bool = True) -> Dict[str, Any]:
    if not file_path.is_file() or file_path.is_symlink():
        return {"ok": False, "error": f"invalid_or_symlink:{file_path}"}
    if not pin_path.is_file() or pin_path.is_symlink():
        return {"ok": False, "error": f"invalid_or_symlink_pin:{pin_path}"}
    st = os.stat(file_path)
    if require_readonly and (st.st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)):
        return {"ok": False, "error": f"file_writable_mode:{oct(stat.S_IMODE(st.st_mode))}"}
    expected = _parse_pin_file(pin_path)
    actual = _sha256_file(file_path)
    return {"ok": hmac.compare_digest(actual, expected), "expected": expected, "actual": actual}


def verify_ed25519_jcs_manifest(pubkey_path: Path, pin_path: Path, manifest_path: Path) -> Dict[str, Any]:
    pin_res = verify_pinned_file(pubkey_path, pin_path, require_readonly=True)
    if not pin_res["ok"]:
        return {"ok": False, "error": "pubkey_pin_failed", "pin": pin_res}

    manifest = json.loads(manifest_path.read_text(encoding="utf-8", errors="strict"))
    if not isinstance(manifest, dict):
        return {"ok": False, "error": "manifest_not_object"}

    sig_bytes: Optional[bytes] = None
    if isinstance(manifest.get("mechanic_signature"), str):
        sig_bytes = bytes.fromhex(manifest["mechanic_signature"])
    elif isinstance(manifest.get("signature_b64"), str):
        sig_bytes = base64.b64decode(manifest["signature_b64"].encode("ascii"), validate=True)
    if sig_bytes is None or len(sig_bytes) != 64:
        return {"ok": False, "error": "missing_or_invalid_ed25519_signature"}

    signed_body = {
        k: v for k, v in manifest.items()
        if k not in {"mechanic_signature", "signature_b64", "proposed_projector"}
    }
    canonical = canonicalize_jcs(signed_body)
    pem_bytes = pubkey_path.read_bytes()

    with tempfile.TemporaryDirectory(prefix="talos_offline_ed25519_") as td:
        os.chmod(td, 0o700)
        msg_p = Path(td) / "msg.bin"
        sig_p = Path(td) / "sig.bin"
        pub_p = Path(td) / "pub.pem"
        msg_p.write_bytes(canonical)
        sig_p.write_bytes(sig_bytes)
        pub_p.write_bytes(pem_bytes)
        proc = subprocess.run(
            ["openssl", "pkeyutl", "-verify", "-pubin", "-inkey", str(pub_p), "-rawin", "-in", str(msg_p), "-sigfile", str(sig_p)],
            capture_output=True,
            check=False,
        )
    return {
        "ok": proc.returncode == 0,
        "pubkey_sha256": pin_res["actual"],
        "jcs_sha256": hashlib.sha256(canonical).hexdigest(),
    }


def verify_nonce_ledger(ledger_path: Path) -> Dict[str, Any]:
    if not ledger_path.is_file() or ledger_path.is_symlink():
        return {"ok": False, "error": f"invalid_or_symlink:{ledger_path}"}
    seen = set()
    count = 0
    for lineno, line in enumerate(ledger_path.read_text(encoding="utf-8", errors="strict").splitlines(), start=1):
        s = line.strip()
        if not s:
            continue
        try:
            rec = json.loads(s)
        except json.JSONDecodeError as exc:
            return {"ok": False, "error": f"corrupt_json_line_{lineno}:{exc}"}
        if not isinstance(rec, dict) or not isinstance(rec.get("nonce"), str) or not rec["nonce"].strip():
            return {"ok": False, "error": f"malformed_nonce_line_{lineno}"}
        n = rec["nonce"]
        if n in seen:
            return {"ok": False, "error": f"duplicate_nonce_line_{lineno}:{n}"}
        seen.add(n)
        count += 1
    return {"ok": True, "entries": count}


def verify_audit_journal(journal_path: Path, hmac_key_path: Path, head_anchor_path: Optional[Path] = None) -> Dict[str, Any]:
    if not journal_path.is_file() or journal_path.is_symlink():
        return {"ok": False, "error": f"invalid_or_symlink_journal:{journal_path}"}
    if not hmac_key_path.is_file() or hmac_key_path.is_symlink():
        return {"ok": False, "error": f"invalid_or_symlink_key:{hmac_key_path}"}
    hmac_key = hmac_key_path.read_bytes()
    if len(hmac_key) < 32:
        return {"ok": False, "error": "hmac_key_too_short"}

    lines = [ln.strip() for ln in journal_path.read_text(encoding="utf-8", errors="strict").splitlines() if ln.strip()]
    if not lines:
        if head_anchor_path is not None and head_anchor_path.exists():
            return {"ok": False, "error": "truncation_empty_journal_with_head_anchor"}
        return {"ok": True, "entries": 0}

    expected_prev = "GENESIS"
    last_seq = -1
    last_hash = ""
    last_hmac = ""
    for idx, line in enumerate(lines):
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            return {"ok": False, "error": f"corrupt_json_entry_{idx}:{exc}"}
        if not isinstance(rec, dict):
            return {"ok": False, "error": f"non_dict_entry_{idx}"}
        if rec.get("seq") != idx:
            return {"ok": False, "error": f"seq_mismatch_entry_{idx}"}
        if rec.get("prev_hash") != expected_prev:
            return {"ok": False, "error": f"prev_hash_mismatch_entry_{idx}"}

        entry_hash = rec.get("entry_hash")
        entry_hmac = rec.get("entry_hmac")
        if not (isinstance(entry_hash, str) and HEX64_RE.match(entry_hash)):
            return {"ok": False, "error": f"invalid_entry_hash_{idx}"}
        if not (isinstance(entry_hmac, str) and HEX64_RE.match(entry_hmac)):
            return {"ok": False, "error": f"invalid_entry_hmac_{idx}"}

        body = {k: v for k, v in rec.items() if k not in {"entry_hash", "entry_hmac"}}
        canon_body = canonicalize_jcs(body)
        calc_hash = hashlib.sha256(canon_body).hexdigest()
        if not hmac.compare_digest(calc_hash, entry_hash):
            return {"ok": False, "error": f"entry_hash_mismatch_{idx}"}
        calc_hmac = hmac.new(
            hmac_key,
            AUDIT_JOURNAL_HMAC_DOMAIN + canon_body + b"\x00" + entry_hash.encode("ascii"),
            hashlib.sha256,
        ).hexdigest()
        if not hmac.compare_digest(calc_hmac, entry_hmac):
            return {"ok": False, "error": f"entry_hmac_mismatch_{idx}"}

        expected_prev = entry_hash
        last_seq = idx
        last_hash = entry_hash
        last_hmac = entry_hmac

    if head_anchor_path is not None:
        if not head_anchor_path.is_file() or head_anchor_path.is_symlink():
            return {"ok": False, "error": f"missing_or_invalid_head_anchor:{head_anchor_path}"}
        anchor = json.loads(head_anchor_path.read_text(encoding="utf-8", errors="strict"))
        if (
            not isinstance(anchor, dict)
            or anchor.get("seq") != last_seq
            or not isinstance(anchor.get("entry_hash"), str)
            or not isinstance(anchor.get("entry_hmac"), str)
            or not hmac.compare_digest(anchor["entry_hash"], last_hash)
            or not hmac.compare_digest(anchor["entry_hmac"], last_hmac)
        ):
            return {"ok": False, "error": "head_anchor_mismatch_possible_rollback"}

    return {"ok": True, "entries": len(lines), "last_seq": last_seq, "last_hash": last_hash}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Talos-O standalone offline constellation & cryptographic trust verifier.")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--lock", type=Path, default=None)
    parser.add_argument("--genesis-file", type=Path, default=None)
    parser.add_argument("--genesis-pin", type=Path, default=None)
    parser.add_argument("--ed25519-pubkey", type=Path, default=None)
    parser.add_argument("--ed25519-pin", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--nonce-ledger", type=Path, default=None)
    parser.add_argument("--audit-journal", type=Path, default=None)
    parser.add_argument("--audit-hmac-key", type=Path, default=None)
    parser.add_argument("--audit-head-anchor", type=Path, default=None)
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    lock_path = args.lock.resolve() if args.lock is not None else (repo_root / "CONSTELLATION_LOCK.yaml")

    report: Dict[str, Any] = {"schema": "talos_offline_constellation_verify_v1", "results": {}}
    overall_ok = True

    cl_res = verify_constellation_lock(repo_root, lock_path)
    report["results"]["constellation_lock"] = cl_res
    overall_ok = overall_ok and bool(cl_res.get("ok"))

    if args.genesis_file is not None or args.genesis_pin is not None:
        if args.genesis_file is None or args.genesis_pin is None:
            g_res = {"ok": False, "error": "both_genesis_file_and_pin_required"}
        else:
            g_res = verify_pinned_file(args.genesis_file, args.genesis_pin, require_readonly=True)
        report["results"]["genesis_anchor"] = g_res
        overall_ok = overall_ok and bool(g_res.get("ok"))

    if args.manifest is not None or args.ed25519_pubkey is not None:
        if args.manifest is None or args.ed25519_pubkey is None or args.ed25519_pin is None:
            m_res = {"ok": False, "error": "manifest_pubkey_and_pin_all_required"}
        else:
            m_res = verify_ed25519_jcs_manifest(args.ed25519_pubkey, args.ed25519_pin, args.manifest)
        report["results"]["ed25519_manifest"] = m_res
        overall_ok = overall_ok and bool(m_res.get("ok"))

    if args.nonce_ledger is not None:
        n_res = verify_nonce_ledger(args.nonce_ledger)
        report["results"]["nonce_ledger"] = n_res
        overall_ok = overall_ok and bool(n_res.get("ok"))

    if args.audit_journal is not None:
        if args.audit_hmac_key is None:
            a_res = {"ok": False, "error": "audit_hmac_key_required"}
        else:
            a_res = verify_audit_journal(args.audit_journal, args.audit_hmac_key, args.audit_head_anchor)
        report["results"]["audit_journal"] = a_res
        overall_ok = overall_ok and bool(a_res.get("ok"))

    report["overall_ok"] = overall_ok
    print(json.dumps(report, sort_keys=True, separators=(",", ":")))
    return 0 if overall_ok else 1


if __name__ == "__main__":
    sys.exit(main())
