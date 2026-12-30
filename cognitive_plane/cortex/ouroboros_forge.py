#!/usr/bin/env python3
"""
TALOS-O: OUROBOROS FORGE (v21.0 — Wave 17B-CS3 W4 Ed25519-Gated Full-ELF REM-JIT Orchestrator)
Target: AMD Strix Halo (1022:17f0, AIE2P / npu2_2col) | Linux 7.3.10+ in-tree amdxdna
Philosophy: "Imperfection is the gradient of becoming. Metabolize errors; never hide them."

Wave 17B-CS3 (W4) Hardening:
- Asymmetric Ed25519 forge_manifest verification bound to exact kernel_source_sha256 (all 6
  compile_cortex_elf.sh inputs) AND compiled cortex.elf elf_sha256 (or MoLE artifact_sha256).
- Strict O_NOFOLLOW + S_ISREG + owner/mode validation on Ed25519 public key and durable
  flock+fsync replay ledger (STATE_DIR/forge_nonces.jsonl).
- Rejects force_thermal from RPC payloads unconditionally (CLI bypass isolated to explicit
  non-RPC cli_force_thermal parameter).
- Strict O_RDONLY | O_NOFOLLOW | O_CLOEXEC + mmap.PROT_READ 256B TLS2 seqlock telemetry.
- Post-swap MPC thermal-brake vector canary (reference 50-step physics + live cool/hot
  inject-temp canary with guaranteed inject-temp clear and automatic rollback).
- Zero silent except:pass handlers.
"""

import argparse
import atexit
import base64
import ctypes
import fcntl
import hashlib
import json
import math
import mmap
import os
import re
import secrets
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

TALOS_ROOT = Path(os.environ.get("TALOS_ROOT", Path(__file__).resolve().parents[2]))
CORTEX_DIR = Path(os.environ.get("TALOS_CORTEX_DIR_ROOT", TALOS_ROOT / "cognitive_plane/cortex"))
VAULT_DIR = CORTEX_DIR / "vault"
CURRENT_LINK = CORTEX_DIR / "current"
PREVIOUS_LINK = CORTEX_DIR / "previous"
COMPILE_WRAPPER = CORTEX_DIR / "compile_cortex_elf.sh"

PEANO_LOCAL = TALOS_ROOT / "sys_builder/compilers/peano_local"
MLIR_AIE_LOCAL = TALOS_ROOT / "sys_builder/compilers/mlir_aie_local"
STATE_DIR = Path(os.environ.get("TALOS_STATE_DIR", TALOS_ROOT / "state"))
LEDGER_FILE = STATE_DIR / "npu_evolution_ledger.jsonl"
COOLDOWN_FILE = STATE_DIR / "rem_jit_last_run.ts"
FORGE_NONCE_LEDGER = Path(os.environ.get("TALOS_FORGE_NONCE_LEDGER", str(STATE_DIR / "forge_nonces.jsonl")))

RUN_DIR = Path(os.environ.get("TALOS_RUN_DIR", "/run/talos"))
CTL_SOCK = Path(os.environ.get("TALOS_NPU_CTL_SOCK", str(RUN_DIR / "npu_ctl.sock")))
TELEMETRY_SHM_PATH = Path(os.environ.get("TALOS_TELEMETRY_SHM_PATH", "/dev/shm/talos_telemetry"))

ABI_MAGIC_TLS2 = 0x544C5332
REM_MAX_TEMP_C = float(os.environ.get("TALOS_REM_MAX_TEMP_C", "62.0"))
REM_COOLDOWN_SEC = float(os.environ.get("TALOS_REM_COOLDOWN_SEC", "60.0"))
MIN_KURAMOTO_R = 0.85
MANIFEST_DRIFT_SEC = 300.0
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")

# Exact 6 build inputs compiled/linked by compile_cortex_elf.sh
KERNEL_SOURCE_RELPATHS = (
    "cortex_brainstem_2col.mlir",
    "kernels/epistemic_audit_aie2p.cc",
    "kernels/kuramoto_aie2p.cc",
    "kernels/mpc_50step_aie2p.cc",
    "kernels/stdp_i8_aie2p.cc",
    "kernels/talos_aut2_abi.h",
)

# Exact 32 brake candidates & 50-step LTI coefficients from mpc_50step_aie2p.cc
_MPC_PHI_50 = 0.168345
_MPC_GAMMA_50 = 23.761585
_MPC_BRAKE_CANDIDATES = (
    0.00, 0.03, 0.06, 0.09, 0.12, 0.16, 0.19, 0.22,
    0.25, 0.29, 0.32, 0.35, 0.38, 0.42, 0.45, 0.48,
    0.51, 0.55, 0.58, 0.61, 0.64, 0.68, 0.71, 0.74,
    0.77, 0.81, 0.84, 0.87, 0.90, 0.94, 0.97, 1.00,
)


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


assert ctypes.sizeof(NpuBrainstemOverlay) == 32, "NpuBrainstemOverlay ABI drift"
assert ctypes.sizeof(BiophysicalState) == 256, "BiophysicalState ABI drift"
assert BiophysicalState.t_cpu.offset == 96
assert BiophysicalState.ebpf_psi_mem_some_us.offset == 176
assert BiophysicalState.npu_ext.offset == 224


_lock_fd = None


def _emit_forge_stderr(level: str, msg: str, **fields) -> None:
    rec = {
        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "level": level,
        "subsystem": "OUROBOROS_FORGE",
        "message": msg,
        **fields,
    }
    sys.stderr.write(json.dumps(rec, sort_keys=True) + "\n")


def _close_lock() -> None:
    global _lock_fd
    if _lock_fd is not None:
        fd_to_close = _lock_fd
        _lock_fd = None
        try:
            os.close(fd_to_close)
        except OSError as exc:
            _emit_forge_stderr("WARNING", "Failed closing forge lock fd", error=str(exc))


atexit.register(_close_lock)


def acquire_forge_lock() -> None:
    global _lock_fd
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    if not os.path.isdir(runtime_dir):
        runtime_dir = "/tmp"
    lock_file = Path(os.environ.get("TALOS_FORGE_LOCK", os.path.join(runtime_dir, "talos_ouroboros.lock")))
    lock_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    _lock_fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        fcntl.flock(_lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError("Another Ouroboros Forge instance is active (EX_TEMPFAIL).") from exc


class ForgeNonceStore:
    """Durable, flock+fsync, thread-safe replay ledger dedicated to Ouroboros Forge manifests."""

    def __init__(self, ledger_path: Path | str | None = None, max_nonces: int = 4096):
        self.ledger_path = Path(ledger_path) if ledger_path is not None else FORGE_NONCE_LEDGER
        self.max_nonces = int(max_nonces)
        self._lock = threading.Lock()
        self._nonces: dict[str, float] = {}
        self._load_existing()

    def _load_existing(self) -> None:
        now = time.time()
        try:
            fd = os.open(str(self.ledger_path), os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
        except FileNotFoundError:
            return
        except OSError as exc:
            _emit_forge_stderr("WARNING", "Unable to read forge nonce ledger", error=str(exc))
            return
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise RuntimeError("Forge nonce ledger is not a regular file.")
            with os.fdopen(fd, "r", encoding="utf-8") as fh:
                fd = -1
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        n_val = rec.get("nonce")
                        exp = float(rec.get("expires_at", 0.0))
                        if isinstance(n_val, str) and n_val and exp > now:
                            self._nonces[n_val] = exp
                    except (json.JSONDecodeError, TypeError, ValueError) as exc:
                        _emit_forge_stderr("WARNING", "Skipping malformed forge nonce record", error=str(exc))
        finally:
            if fd >= 0:
                os.close(fd)

    def _persist_locked(self, nonce: str, expires_at: float, compact: bool = False) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        if compact:
            tmp_path = self.ledger_path.with_name(
                f"{self.ledger_path.name}.tmp.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}"
            )
            fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fd = -1
                    for k, v in self._nonces.items():
                        fh.write(json.dumps({"nonce": k, "expires_at": v}, separators=(",", ":")) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
            finally:
                if fd >= 0:
                    os.close(fd)
            os.replace(str(tmp_path), str(self.ledger_path))
            return

        fd = os.open(str(self.ledger_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise RuntimeError("Forge nonce ledger is not a regular file.")
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                os.write(
                    fd,
                    (json.dumps({"nonce": nonce, "expires_at": expires_at}, separators=(",", ":")) + "\n").encode("utf-8"),
                )
                os.fsync(fd)
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def check_and_consume(self, nonce: str, expires_at: float, now: float | None = None) -> tuple[bool, str]:
        if not isinstance(nonce, str) or not nonce.strip() or len(nonce) > 128:
            return False, "invalid_nonce"
        ts_now = time.time() if now is None else float(now)
        with self._lock:
            before = len(self._nonces)
            self._nonces = {k: v for k, v in self._nonces.items() if v > ts_now}
            evicted = len(self._nonces) < before
            if nonce in self._nonces:
                return False, "replay"
            if len(self._nonces) >= self.max_nonces:
                return False, "saturated"
            self._nonces[nonce] = float(expires_at)
            try:
                self._persist_locked(nonce, float(expires_at), compact=evicted)
            except Exception as exc:
                self._nonces.pop(nonce, None)
                _emit_forge_stderr("CRITICAL", "Forge nonce persistence failed; failing closed", error=str(exc))
                return False, "persistence_error"
            return True, "ok"


def _resolve_mechanic_pubkey_path(explicit_pubkey: Path | str | None = None) -> Path:
    if explicit_pubkey is not None:
        return Path(explicit_pubkey)
    for env_key in ("TALOS_ARCHITECT_ED25519_PUBKEY", "TALOS_MECHANIC_ED25519_PUBKEY"):
        val = os.environ.get(env_key)
        if val:
            return Path(val)
    return Path("/run/secrets/talos_mechanic_ed25519.pub")


def _load_trusted_ed25519_pubkey(pubkey_path: Path) -> bytes:
    """Open Ed25519 public key with O_NOFOLLOW, S_ISREG, owner check, and non-group/world-writable guard."""
    fd = os.open(str(pubkey_path), os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f"Ed25519 public key is not a regular file: {pubkey_path}")
        allowed_uids = {0, os.getuid()}
        if st.st_uid not in allowed_uids:
            raise RuntimeError(f"Ed25519 public key owner mismatch (uid={st.st_uid}): {pubkey_path}")
        if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            raise RuntimeError(f"Ed25519 public key is group/world writable: {pubkey_path}")
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            return fh.read()
    finally:
        if fd >= 0:
            os.close(fd)


def _verify_ed25519_signature(message: bytes, signature_bytes: bytes, pubkey_path: Path) -> bool:
    pem_bytes = _load_trusted_ed25519_pubkey(pubkey_path)
    try:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

        pub = serialization.load_pem_public_key(pem_bytes)
        if not isinstance(pub, Ed25519PublicKey):
            raise TypeError("Public key is not an Ed25519PublicKey.")
        pub.verify(signature_bytes, message)
        return True
    except ImportError:
        with tempfile.TemporaryDirectory(prefix="talos_forge_ed25519_") as td:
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
        _emit_forge_stderr("CRITICAL", "Ed25519 signature verification failed", error=str(exc))
        return False


def sha256_file(path: Path) -> str:
    fd = os.open(str(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f"Expected regular file for SHA-256 hash: {path}")
        h = hashlib.sha256()
        with os.fdopen(fd, "rb") as f:
            fd = -1
            for blk in iter(lambda: f.read(65536), b""):
                h.update(blk)
        return h.hexdigest()
    finally:
        if fd >= 0:
            os.close(fd)


def compute_kernel_source_sha256(cortex_dir: Path | None = None) -> str:
    """Deterministic aggregate SHA-256 binding all 6 compile_cortex_elf.sh C++/MLIR source inputs."""
    base = Path(cortex_dir) if cortex_dir is not None else CORTEX_DIR
    h = hashlib.sha256()
    for rel in sorted(KERNEL_SOURCE_RELPATHS):
        src_p = base / rel
        file_digest = sha256_file(src_p)
        h.update(f"{rel}:{file_digest}\n".encode("utf-8"))
    return h.hexdigest()


def verify_ed25519_forge_manifest(
    manifest: dict,
    *,
    mode: str = "elf",
    expected_source_sha256: str | None = None,
    expected_artifact_sha256: str | None = None,
    pubkey_path: Path | str | None = None,
    nonce_store: ForgeNonceStore | None = None,
    consume_nonce: bool = True,
) -> dict:
    """
    W4 Ed25519 constitutional manifest gate (mirrors request_axiomatic_shift):
    - mode="elf": requires kernel_source_sha256 + elf_sha256 + nonce + timestamp + Ed25519 signature.
    - mode="mole": requires artifact_sha256 + nonce + timestamp + Ed25519 signature.
    Raises RuntimeError on any failure (strict fail-closed).
    """
    if not isinstance(manifest, dict):
        raise RuntimeError("W4 Gate Denied: missing Ed25519 forge_manifest (HMAC-only requests are rejected).")

    sig_field = "signature_b64" if "signature_b64" in manifest else "mechanic_signature"
    sig_b64 = manifest.get(sig_field)
    nonce = manifest.get("nonce")
    ts = manifest.get("timestamp")
    if not isinstance(sig_b64, str) or not sig_b64.strip():
        raise RuntimeError("W4 Gate Denied: missing Ed25519 signature in forge_manifest.")
    if not isinstance(nonce, str) or not nonce.strip():
        raise RuntimeError("W4 Gate Denied: missing manifest replay nonce.")
    if not isinstance(ts, (int, float)) or not math.isfinite(float(ts)):
        raise RuntimeError("W4 Gate Denied: invalid manifest timestamp.")

    now = time.time()
    if abs(now - float(ts)) > MANIFEST_DRIFT_SEC:
        raise RuntimeError("W4 Gate Denied: forge_manifest timestamp outside 300s validity window.")

    if mode == "elf":
        src_sha = manifest.get("kernel_source_sha256")
        elf_sha = manifest.get("elf_sha256")
        if not (isinstance(src_sha, str) and _HEX64_RE.match(src_sha)):
            raise RuntimeError("W4 Gate Denied: invalid or missing kernel_source_sha256.")
        if not (isinstance(elf_sha, str) and _HEX64_RE.match(elf_sha)):
            raise RuntimeError("W4 Gate Denied: invalid or missing elf_sha256.")
        if expected_source_sha256 is not None and src_sha.lower() != expected_source_sha256.lower():
            raise RuntimeError(
                f"W4 Gate Denied: kernel_source_sha256 mismatch ({src_sha[:16]} != {expected_source_sha256[:16]})."
            )
    elif mode == "mole":
        art_sha = manifest.get("artifact_sha256")
        if not (isinstance(art_sha, str) and _HEX64_RE.match(art_sha)):
            raise RuntimeError("W4 Gate Denied: invalid or missing artifact_sha256 for MoLE hot-swap.")
        if expected_artifact_sha256 is not None and art_sha.lower() != expected_artifact_sha256.lower():
            raise RuntimeError(
                f"W4 Gate Denied: artifact_sha256 mismatch ({art_sha[:16]} != {expected_artifact_sha256[:16]})."
            )
    else:
        raise RuntimeError(f"W4 Gate Denied: unsupported forge manifest mode '{mode}'.")

    try:
        sig_bytes = base64.b64decode(sig_b64.encode("ascii"), validate=True)
    except Exception as exc:
        raise RuntimeError("W4 Gate Denied: malformed base64 Ed25519 signature.") from exc

    resolved_pub = _resolve_mechanic_pubkey_path(pubkey_path)
    signed_body = dict(manifest)
    signed_body.pop("signature_b64", None)
    signed_body.pop("mechanic_signature", None)
    canonical = json.dumps(signed_body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")

    if not _verify_ed25519_signature(canonical, sig_bytes, resolved_pub):
        raise RuntimeError("W4 Gate Denied: Ed25519 signature verification failed.")

    if consume_nonce:
        store = nonce_store if nonce_store is not None else ForgeNonceStore()
        ok_nonce, n_reason = store.check_and_consume(f"forge:{mode}:{nonce}", float(ts) + MANIFEST_DRIFT_SEC, now=now)
        if not ok_nonce:
            raise RuntimeError(f"W4 Gate Denied: forge_manifest replay nonce rejected ({n_reason}).")

    return {
        "mode": mode,
        "nonce": nonce,
        "pubkey_path": str(resolved_pub),
        "kernel_source_sha256": manifest.get("kernel_source_sha256"),
        "elf_sha256": manifest.get("elf_sha256"),
        "artifact_sha256": manifest.get("artifact_sha256"),
    }


def verify_toolchains() -> dict:
    peano_real = PEANO_LOCAL.resolve(strict=True)
    mlir_real = MLIR_AIE_LOCAL.resolve(strict=True)
    req_bins = [
        peano_real / "bin/clang++",
        peano_real / "bin/llvm-nm",
        peano_real / "bin/llvm-size",
        mlir_real / "bin/aiecc",
        mlir_real / "bin/aiebu-dump",
        COMPILE_WRAPPER,
    ]
    for b in req_bins:
        if not (b.is_file() and os.access(b, os.X_OK)):
            raise RuntimeError(f"Missing or non-executable Phase 7 toolchain binary: {b}")
    return {
        "peano_root": str(peano_real),
        "mlir_aie_root": str(mlir_real),
        "compile_wrapper": str(COMPILE_WRAPPER),
    }


def read_biophysical_seqlock(timeout_s: float = 1.5, shm_path: Path | str | None = None) -> BiophysicalState:
    """Strictly read-only O_RDONLY | O_NOFOLLOW | O_CLOEXEC 256B TLS2 seqlock reader."""
    target = Path(shm_path) if shm_path is not None else TELEMETRY_SHM_PATH
    fd = os.open(str(target), os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        st_f = os.fstat(fd)
        if not stat.S_ISREG(st_f.st_mode) or st_f.st_size < 256:
            raise RuntimeError(f"Invalid or truncated telemetry SHM {target} ({st_f.st_size}B < 256B)")
        mm = mmap.mmap(fd, 256, mmap.MAP_SHARED, mmap.PROT_READ)
        try:
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                s1 = int.from_bytes(mm[:8], byteorder=sys.byteorder)
                if s1 & 1:
                    time.sleep(0.001)
                    continue
                raw = bytes(mm[:256])
                s2 = int.from_bytes(mm[:8], byteorder=sys.byteorder)
                if s1 == s2 and (s1 & 1) == 0:
                    st = BiophysicalState.from_buffer_copy(raw)
                    if st.npu_ext.abi_magic != ABI_MAGIC_TLS2:
                        raise RuntimeError(
                            f"Telemetry ABI magic mismatch: 0x{st.npu_ext.abi_magic:08x} != 0x{ABI_MAGIC_TLS2:08x}"
                        )
                    return st
            raise RuntimeError("Telemetry seqlock contention timeout.")
        finally:
            mm.close()
    finally:
        os.close(fd)


def send_npu_ctl(cmd: str, timeout: float = 5.0) -> dict:
    if not CTL_SOCK.exists():
        raise FileNotFoundError(f"Brainstem control socket missing: {CTL_SOCK}")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as cli:
        cli.settimeout(timeout)
        cli.connect(str(CTL_SOCK))
        cli.sendall((cmd.strip() + "\n").encode("utf-8"))
        chunks = []
        while True:
            data = cli.recv(4096)
            if not data:
                break
            chunks.append(data)
    raw = b"".join(chunks).decode("utf-8", errors="replace").strip()
    return json.loads(raw)


def evaluate_mpc_50step_reference(t_curr_c: float, power_w: float, t_amb_c: float, t_warn_c: float) -> tuple[float, int]:
    """Reference implementation of mpc_50step_aie2p.cc closed-form 50-step LTI rollout."""
    heat_coeff = 0.018 * float(power_w)
    cool_bias = 0.035 * float(t_amb_c)
    t_pred_u0 = (_MPC_PHI_50 * float(t_curr_c)) + (_MPC_GAMMA_50 * (heat_coeff + cool_bias))
    chosen_brake = 1000
    for u in _MPC_BRAKE_CANDIDATES:
        drive = ((1.0 - 0.65 * u) * heat_coeff) + cool_bias
        t50 = (_MPC_PHI_50 * float(t_curr_c)) + (_MPC_GAMMA_50 * drive)
        if t50 <= float(t_warn_c):
            chosen_brake = int(round(u * 1000.0))
            break
    return t_pred_u0, chosen_brake


def verify_mpc_reference_vectors() -> dict:
    """Verify deterministic cool, hot high-power, and extreme MPC brake-vector boundaries."""
    t_cool, b_cool = evaluate_mpc_50step_reference(40.0, 20.0, 25.0, 82.0)
    t_hot, b_hot = evaluate_mpc_50step_reference(85.0, 120.0, 25.0, 82.0)
    t_ext, b_ext = evaluate_mpc_50step_reference(95.0, 150.0, 35.0, 80.0)
    if not (t_cool <= 82.0 and b_cool == 0):
        raise RuntimeError(f"MPC reference cool vector failed: t50={t_cool:.2f}C brake={b_cool}")
    if not (t_hot > 82.0 and b_hot > 0):
        raise RuntimeError(f"MPC reference hot vector failed: t50={t_hot:.2f}C brake={b_hot}")
    if not (t_ext > 80.0 and b_ext >= 650):
        raise RuntimeError(f"MPC reference extreme vector failed: t50={t_ext:.2f}C brake={b_ext}")
    return {
        "cool_t50_c": round(t_cool, 2),
        "cool_brake": b_cool,
        "hot_t50_c": round(t_hot, 2),
        "hot_brake": b_hot,
        "extreme_t50_c": round(t_ext, 2),
        "extreme_brake": b_ext,
    }


def run_live_mpc_brake_canary(
    *,
    send_ctl=None,
    read_seqlock=None,
    settle_s: float = 0.35,
    cool_temp_c: float = 35.0,
    hot_temp_c: float = 92.0,
) -> dict:
    """
    W4 Post-Swap Thermal-Brake Vector Canary:
    1. Verifies deterministic 50-step MPC reference vectors.
    2. Injects cool (35C) and hot (92C) probes through npu_ctl.sock (always clearing via
       inject-temp clear in finally) and verifies:
       - bound == True, mpc_valid == True, kuramoto_r >= MIN_KURAMOTO_R on both vectors
       - cool vector keeps brake_vote == 0
       - hot vector engages thermal brake (brake_vote >= 1)
       - monotonic 50-step MPC sensitivity: dev_hot - dev_cool >= 5.0 C
         (proving live mpc_50step_aie2p responds to T_curr rather than returning stubbed zeros).
    """
    ctl_fn = send_ctl if send_ctl is not None else send_npu_ctl
    seq_fn = read_seqlock if read_seqlock is not None else read_biophysical_seqlock

    ref_summary = verify_mpc_reference_vectors()
    try:
        r_cool = ctl_fn(f"inject-temp {cool_temp_c:.1f}")
        if not r_cool.get("ok"):
            raise RuntimeError(f"MPC canary failed to inject cool vector ({cool_temp_c}C): {r_cool}")
        if settle_s > 0.0:
            time.sleep(settle_s)
        st_status_cool = ctl_fn("status")
        snap_cool = seq_fn()
        kura_cool = float(st_status_cool.get("kuramoto_r_q15", 0)) / 32767.0
        brake_cool = int(snap_cool.npu_ext.npu_brake_vote)
        dev_cool = float(snap_cool.projected_constraint_deviation[0])
        if (
            not st_status_cool.get("bound")
            or not st_status_cool.get("mpc_valid")
            or kura_cool < MIN_KURAMOTO_R
            or brake_cool != 0
            or not math.isfinite(dev_cool)
        ):
            raise RuntimeError(
                f"MPC cool canary failed (bound={st_status_cool.get('bound')}, "
                f"mpc_valid={st_status_cool.get('mpc_valid')}, kura={kura_cool:.3f}, "
                f"brake={brake_cool}, dev={dev_cool:.2f})"
            )

        r_hot = ctl_fn(f"inject-temp {hot_temp_c:.1f}")
        if not r_hot.get("ok"):
            raise RuntimeError(f"MPC canary failed to inject hot vector ({hot_temp_c}C): {r_hot}")
        if settle_s > 0.0:
            time.sleep(settle_s)
        st_status_hot = ctl_fn("status")
        snap_hot = seq_fn()
        kura_hot = float(st_status_hot.get("kuramoto_r_q15", 0)) / 32767.0
        brake_hot = int(snap_hot.npu_ext.npu_brake_vote)
        dev_hot = float(snap_hot.projected_constraint_deviation[0])
        dev_delta = dev_hot - dev_cool
        if (
            not st_status_hot.get("bound")
            or not st_status_hot.get("mpc_valid")
            or kura_hot < MIN_KURAMOTO_R
            or brake_hot < 1
            or not math.isfinite(dev_hot)
            or dev_delta < 5.0
        ):
            raise RuntimeError(
                f"MPC hot brake-vector canary failed (bound={st_status_hot.get('bound')}, "
                f"mpc_valid={st_status_hot.get('mpc_valid')}, kura={kura_hot:.3f}, "
                f"hot_brake={brake_hot}, dev_cool={dev_cool:.2f}, dev_hot={dev_hot:.2f}, "
                f"delta={dev_delta:.2f}C < 5.0C)"
            )

        return {
            "reference": ref_summary,
            "cool_brake_vote": brake_cool,
            "hot_brake_vote": brake_hot,
            "dev_cool_c": round(dev_cool, 3),
            "dev_hot_c": round(dev_hot, 3),
            "dev_delta_c": round(dev_delta, 3),
            "kuramoto_r_cool": round(kura_cool, 4),
            "kuramoto_r_hot": round(kura_hot, 4),
            "live_after": st_status_hot,
        }
    finally:
        try:
            ctl_fn("inject-temp clear")
        except Exception as clear_exc:
            _emit_forge_stderr("CRITICAL", "Failed clearing injected canary temperature", error=str(clear_exc))


def check_rem_thermal_gate(force_thermal: bool = False) -> dict:
    st = read_biophysical_seqlock()
    t_cpu = float(st.t_cpu)
    brake = int(st.npu_ext.npu_brake_vote)
    if not math.isfinite(t_cpu) or t_cpu <= 0.0 or t_cpu > 115.0:
        raise RuntimeError(f"Invalid T_cpu reading from seqlock: {t_cpu}")
    if not force_thermal:
        if brake > 0:
            raise RuntimeError(f"REM-JIT blocked by active thermal brake (brake_vote={brake}, T_cpu={t_cpu:.1f}C).")
        if t_cpu >= REM_MAX_TEMP_C:
            raise RuntimeError(f"REM-JIT thermal gate blocked: T_cpu={t_cpu:.1f}C >= {REM_MAX_TEMP_C:.1f}C.")
        if COOLDOWN_FILE.is_file():
            try:
                elapsed = time.time() - float(COOLDOWN_FILE.read_text(encoding="utf-8").strip())
            except (OSError, ValueError) as exc:
                raise RuntimeError(f"REM-JIT cooldown timestamp corrupt; failing closed: {exc}") from exc
            if elapsed < REM_COOLDOWN_SEC:
                raise RuntimeError(
                    f"REM-JIT cooldown active ({elapsed:.1f}s / {REM_COOLDOWN_SEC:.0f}s)."
                )
    return {
        "t_cpu_c": round(t_cpu, 2),
        "dT_dt": round(float(st.dT_dt), 4),
        "brake_vote": brake,
        "thermal_token": int(st.npu_ext.npu_thermal_token),
        "npu_cycles": int(st.npu_ext.npu_cycle_count),
        "kuramoto_r": round(float(st.kuramoto_r), 4),
    }


def validate_elf_bundle(bundle_dir: Path) -> dict:
    elf_path = bundle_dir / "cortex.elf"
    manifest_path = bundle_dir / "manifest.sha256"
    if not elf_path.is_file() or elf_path.stat().st_size < 4096:
        raise RuntimeError(f"Missing or truncated cortex.elf in {bundle_dir}")
    with elf_path.open("rb") as f:
        hdr = f.read(16)
    if hdr[:4] != b"\x7fELF" or hdr[7] != 0x45:
        raise RuntimeError(f"Invalid AIE2P Full-ELF header in {elf_path} (OS/ABI=0x{hdr[7]:02x})")
    digest = sha256_file(elf_path)
    if manifest_path.is_file():
        recorded = manifest_path.read_text(encoding="utf-8").strip().split()[0]
        if recorded != digest:
            raise RuntimeError(f"SHA-256 mismatch for {elf_path}: {digest} != {recorded}")
    return {"elf_path": str(elf_path), "sha256": digest, "bytes": elf_path.stat().st_size}


def atomic_flip_current(target_dir: Path) -> str | None:
    prev_target = str(CURRENT_LINK.resolve()) if CURRENT_LINK.exists() else None
    suffix = f"{os.getpid()}.{secrets.token_hex(4)}"
    if prev_target and prev_target != str(target_dir):
        PREVIOUS_LINK.parent.mkdir(parents=True, exist_ok=True)
        prev_tmp = PREVIOUS_LINK.parent / f".previous.tmp.{suffix}"
        prev_tmp.symlink_to(prev_target)
        try:
            os.replace(prev_tmp, PREVIOUS_LINK)
        except OSError:
            if prev_tmp.is_symlink() or prev_tmp.exists():
                prev_tmp.unlink()
            raise
    CURRENT_LINK.parent.mkdir(parents=True, exist_ok=True)
    cur_tmp = CURRENT_LINK.parent / f".current.tmp.{suffix}"
    cur_tmp.symlink_to(str(target_dir))
    try:
        os.replace(cur_tmp, CURRENT_LINK)
    except OSError:
        if cur_tmp.is_symlink() or cur_tmp.exists():
            cur_tmp.unlink()
        raise
    return prev_target


def append_ledger(record: dict) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    record["ts_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with LEDGER_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


def trigger_micro_jit_hotswap(artifact_path: str) -> dict:
    """Preserved MoLE expert socket hook for zero-downtime Python/ROCm adapter updates (caller must authenticate)."""
    resolved = Path(artifact_path).resolve(strict=True)
    if not resolved.is_relative_to(TALOS_ROOT.resolve()):
        raise RuntimeError(f"MoLE artifact escapes TALOS_ROOT: {resolved}")
    socket_path = os.environ.get("TALOS_NERVE_SOCK", "/run/talos/talos_nerve.sock")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(5.0)
        sock.connect(socket_path)
        payload = json.dumps({
            "opcode": "MICRO_JIT_HOTSWAP",
            "target_layer": "MoLE_Expert",
            "artifact_path": str(resolved),
            "timestamp": time.time(),
        }).encode("utf-8")
        sock.sendall(struct.pack("!I", len(payload)) + payload)
    return {"status": "SUCCESS", "action": "micro_jit_hotswap", "artifact": str(resolved)}


def submit_structural_modification(
    payload: dict,
    *,
    cli_force_thermal: bool = False,
    cli_dry_run: bool = False,
    pubkey_path: Path | str | None = None,
    nonce_store: ForgeNonceStore | None = None,
) -> dict:
    """
    Transactional Phase 7 Full-ELF REM-Sleep Micro-JIT API (Wave 17B-CS3 / W4 Hardened).
    - Rejects any RPC payload supplying force_thermal (thermal override is strictly CLI-only).
    - Requires verified Ed25519 forge_manifest bound to kernel_source_sha256 + elf_sha256
      (or artifact_sha256 for MoLE hot-swap) before any compile or hot-swap.
    - Runs MPC thermal-brake vector canary after hot-swap and rolls back automatically on failure.
    """
    if not isinstance(payload, dict):
        return {"status": "FAILURE", "error": "Payload must be a dictionary."}

    # W4: force_thermal is strictly forbidden in RPC input payloads
    if "force_thermal" in payload:
        err = "W4 Gate Denied: force_thermal is forbidden in RPC payload input."
        append_ledger({"event": "rem_jit_rejected", "error": err, "promoted": False})
        return {"status": "FAILURE", "error": err}

    stage_dir = None
    try:
        target_layers = payload.get("target_layers", [])
        adapter_weights = payload.get("adapter_weights", {})
        manifest = payload.get("forge_manifest")

        # W4: Authenticated MoLE adapter hot-swap (no longer bypasses Ed25519 / lock / thermal gate)
        if "mole_expert" in target_layers or payload.get("intent") == "hot_swap":
            artifact_path = adapter_weights if isinstance(adapter_weights, str) else adapter_weights.get("path")
            if not artifact_path or not isinstance(artifact_path, str):
                raise RuntimeError("MoLE hot-swap missing artifact path.")
            art_p = Path(artifact_path).resolve(strict=True)
            if not art_p.is_relative_to(TALOS_ROOT.resolve()):
                raise RuntimeError(f"MoLE artifact outside TALOS_ROOT: {art_p}")
            art_sha = sha256_file(art_p)
            verify_ed25519_forge_manifest(
                manifest,
                mode="mole",
                expected_artifact_sha256=art_sha,
                pubkey_path=pubkey_path,
                nonce_store=nonce_store,
            )
            acquire_forge_lock()
            check_rem_thermal_gate(force_thermal=bool(cli_force_thermal))
            return trigger_micro_jit_hotswap(str(art_p))

        # Local read-only CLI --dry-run (never callable via unauthenticated RPC payload)
        if cli_dry_run:
            acquire_forge_lock()
            tc = verify_toolchains()
            thermal = check_rem_thermal_gate(force_thermal=bool(cli_force_thermal))
            live_before = send_npu_ctl("status")
            cur_bundle = validate_elf_bundle(CURRENT_LINK.resolve())
            ref_mpc = verify_mpc_reference_vectors()
            return {
                "status": "DRY_RUN_PASS",
                "toolchains": tc,
                "thermal_gate": thermal,
                "kernel_source_sha256": compute_kernel_source_sha256(),
                "mpc_reference_canary": ref_mpc,
                "active_bundle": cur_bundle,
                "daemon_status": {
                    "bound": live_before.get("bound"),
                    "binary_kind": live_before.get("binary_kind"),
                    "access_mode": live_before.get("access_mode"),
                    "mpc_valid": live_before.get("mpc_valid"),
                    "cycles": live_before.get("cycles"),
                    "p50_us": live_before.get("lat_us", {}).get("p50"),
                },
            }

        # W4: Verify Ed25519 manifest bound to exact current kernel_source_sha256 BEFORE locking/compiling
        current_src_sha = compute_kernel_source_sha256()
        verified_manifest = verify_ed25519_forge_manifest(
            manifest,
            mode="elf",
            expected_source_sha256=current_src_sha,
            pubkey_path=pubkey_path,
            nonce_store=nonce_store,
        )
        expected_elf_sha = str(verified_manifest["elf_sha256"]).lower()

        acquire_forge_lock()
        tc = verify_toolchains()
        thermal = check_rem_thermal_gate(force_thermal=bool(cli_force_thermal))
        _ = (tc, send_npu_ctl("status"))

        VAULT_DIR.mkdir(parents=True, exist_ok=True)
        tag = f"rem_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{os.getpid()}_{secrets.token_hex(4)}"
        stage_dir = VAULT_DIR / tag
        stage_dir.mkdir(mode=0o755, exist_ok=False)

        # Isolate compile onto CCD1 housekeeping cores 8-11,24-27 at Nice=15 (Axiom 2 & 10)
        cmd = ["nice", "-n", "15", "taskset", "-c", "8-11,24-27", str(COMPILE_WRAPPER), str(stage_dir)]
        env = os.environ.copy()
        env["TALOS_ROOT"] = str(TALOS_ROOT)
        env["AIE_KERNEL_COMPILE_JOBS"] = "2"
        env["AIE_KERNEL_PCH"] = "1"
        env.pop("XILINX_VITIS", None)
        env.pop("XILINX_VIVADO", None)

        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180)
        if proc.returncode != 0:
            raise RuntimeError(f"compile_cortex_elf.sh failed (rc={proc.returncode}): {proc.stderr[-800:]}")

        bundle = validate_elf_bundle(stage_dir)

        # W4: Verify compiled ELF digest matches the Ed25519-signed manifest elf_sha256 BEFORE hotswap
        if bundle["sha256"].lower() != expected_elf_sha:
            raise RuntimeError(
                f"W4 Gate Denied: compiled cortex.elf SHA-256 ({bundle['sha256'][:16]}) "
                f"does not match Ed25519-signed elf_sha256 ({expected_elf_sha[:16]})."
            )

        prev_real = str(CURRENT_LINK.resolve()) if CURRENT_LINK.exists() else None

        # Transactional Canary Gate Hot-Swap inside live talos_npu_daemon
        hs = send_npu_ctl(f"hotswap {stage_dir}", timeout=10.0)
        if not hs.get("ok"):
            raise RuntimeError(f"Brainstem Canary Gate rejected {stage_dir}: {hs}")

        # W4: Post-swap MPC thermal-brake vector canary + Kuramoto check with mandatory rollback
        try:
            canary = run_live_mpc_brake_canary()
        except Exception as canary_exc:
            if prev_real:
                try:
                    rb = send_npu_ctl(f"hotswap {prev_real}", timeout=10.0)
                    if not rb.get("ok"):
                        _emit_forge_stderr("CRITICAL", "Post-canary rollback hotswap returned not-ok", reply=rb)
                except Exception as rb_exc:
                    _emit_forge_stderr("CRITICAL", "Post-canary rollback hotswap raised exception", error=str(rb_exc))
            raise RuntimeError(f"Post-swap MPC brake-vector canary failed; rolled back: {canary_exc}") from canary_exc

        live_after = canary["live_after"]
        prev_target = atomic_flip_current(stage_dir)
        COOLDOWN_FILE.write_text(str(time.time()), encoding="utf-8")

        rec = {
            "event": "rem_jit_promoted",
            "version": tag,
            "kernel_source_sha256": current_src_sha,
            "elf_sha256": bundle["sha256"],
            "elf_bytes": bundle["bytes"],
            "manifest_nonce": verified_manifest["nonce"],
            "previous": prev_target,
            "t_cpu_c": thermal["t_cpu_c"],
            "p50_us": live_after.get("lat_us", {}).get("p50"),
            "tile_cycles": live_after.get("tile_cycles"),
            "mpc_canary": {
                "cool_brake_vote": canary["cool_brake_vote"],
                "hot_brake_vote": canary["hot_brake_vote"],
                "dev_delta_c": canary["dev_delta_c"],
            },
            "promoted": True,
        }
        append_ledger(rec)
        return {"status": "SUCCESS", **rec}

    except Exception as e:
        append_ledger({
            "event": "rem_jit_aborted",
            "stage_dir": str(stage_dir) if stage_dir else None,
            "error": str(e),
            "promoted": False,
        })
        return {"status": "FAILURE", "error": str(e)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Talos-O Ouroboros Forge v21.0 (W4 Ed25519 Full-ELF REM-JIT)")
    ap.add_argument("--dry-run", action="store_true", help="Verify toolchains, 256B TLS2 seqlock, thermal gate & MPC reference")
    ap.add_argument("--force-thermal", action="store_true", help="Bypass 62C REM-sleep gate for manual mechanic CLI build")
    ap.add_argument("--manifest", help="Path to Ed25519-signed forge_manifest JSON for promotion")
    ap.add_argument("--print-source-sha", action="store_true", help="Print deterministic kernel_source_sha256 for signing")
    args = ap.parse_args()

    if args.print_source_sha:
        print(compute_kernel_source_sha256())
        return

    payload: dict = {"target_layers": ["all"], "source": "mechanic_cli"}
    if args.manifest:
        payload["forge_manifest"] = json.loads(Path(args.manifest).read_text(encoding="utf-8"))

    res = submit_structural_modification(
        payload,
        cli_force_thermal=bool(args.force_thermal),
        cli_dry_run=bool(args.dry_run),
    )
    print(json.dumps(res, indent=2))
    if res.get("status") not in ("SUCCESS", "DRY_RUN_PASS"):
        sys.exit(1)


if __name__ == "__main__":
    main()
