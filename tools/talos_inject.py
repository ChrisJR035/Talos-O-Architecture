#!/usr/bin/env python3
"""
TALOS-O: AUTHENTICATED AF_UNIX SENSORY INJECTOR (WAVE 17A — HMAC-SHA256 + READ-ONLY TLS2)
Connects to NerveCenter over AF_UNIX with SO_PEERCRED, canonical HMAC-SHA256 signing,
anti-replay nonces, and strict O_RDONLY | O_NOFOLLOW 256B TLS2 thermal gating.
"""
import argparse
import ctypes
import hashlib
import hmac
import json
import mmap
import os
import pwd
import secrets
import socket
import stat
import struct
import sys
import time
from pathlib import Path

BASE_TOOLS_DIR = Path(__file__).resolve().parent
CANDIDATE_COG_DIRS = (
    Path(os.environ.get("TALOS_ROOT", BASE_TOOLS_DIR.parent)) / "cognitive_plane",
    BASE_TOOLS_DIR.parent / "cognitive_plane",
)
for _cog in CANDIDATE_COG_DIRS:
    if (_cog / "telemetry_schema.py").is_file() and str(_cog) not in sys.path:
        sys.path.insert(0, str(_cog))
        break

from telemetry_schema import BiophysicalState, read_biophysical_state_safe

MAX_PAYLOAD_CHARS = 8192


def _pin_ccd1_housekeeping() -> None:
    try:
        total_cores = os.cpu_count() or 4
        target = set(range(8, 16)) if total_cores >= 16 else set(range(total_cores // 2, total_cores))
        os.sched_setaffinity(0, target)
    except (AttributeError, OSError) as exc:
        sys.stderr.write(f"[WARN] CCD1 affinity skipped: {exc}\n")


def _load_hmac_key() -> bytes:
    if os.geteuid() == 0:
        key_path = Path("/run/secrets/talos_ingress_hmac.key")
    else:
        home_dir = Path(pwd.getpwuid(os.geteuid()).pw_dir)
        key_path = home_dir / ".talos" / "secrets" / "talos_ingress_hmac.key"

    fd = os.open(str(key_path), os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f"HMAC key is not a regular file: {key_path}")
        if st.st_mode & (stat.S_IRWXG | stat.S_IRWXO):
            raise RuntimeError(f"HMAC key permissions too open: {key_path}")
        if st.st_uid != os.getuid():
            raise RuntimeError(f"HMAC key owner mismatch: {key_path}")
        key = os.read(fd, 4096)
        if len(key) < 32:
            raise RuntimeError("HMAC key too short (<32 bytes).")
        return key
    finally:
        os.close(fd)


def _resolve_socket_path(explicit_socket: str | None = None) -> str:
    if explicit_socket:
        return explicit_socket
    env_sock = os.environ.get("TALOS_INGRESS_SOCKET")
    if env_sock:
        return env_sock

    candidates = ["/run/talos/talos_ingress.sock"]
    xdg = os.environ.get("XDG_RUNTIME_DIR")
    if xdg:
        candidates.append(os.path.join(xdg, "talos_ingress.sock"))
    candidates.append(f"/run/user/{os.getuid()}/talos_ingress.sock")
    candidates.append("/tmp/talos_ingress.sock")

    for path in candidates:
        try:
            if stat.S_ISSOCK(os.lstat(path).st_mode):
                return path
        except OSError:
            continue
    return candidates[0]


def _check_thermal_gate(is_pacemaker: bool) -> tuple[bool, str]:
    """Strictly read-only O_RDONLY | O_NOFOLLOW 256B TLS2 thermal gate."""
    shm_path = "/dev/shm/talos_telemetry"
    try:
        fd = os.open(shm_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError as exc:
        return False, f"Telemetry SHM unreadable ({shm_path}): {exc}"

    try:
        st = os.fstat(fd)
        required = ctypes.sizeof(BiophysicalState)
        if not stat.S_ISREG(st.st_mode) or st.st_size < required:
            return False, f"Telemetry SHM invalid size ({st.st_size} < {required})"
        mm = mmap.mmap(fd, required, mmap.MAP_SHARED, mmap.PROT_READ)
        try:
            snap, torn, abi_ok = read_biophysical_state_safe(memoryview(mm), max_retries=64)
            if torn or not abi_ok or snap is None:
                return False, "Telemetry seqlock torn or ABI magic mismatch."
            if not is_pacemaker:
                if float(snap.t_cpu) >= 89.0:
                    return False, f"Organism at thermal plasticity ceiling (T_die={snap.t_cpu:.1f}C >= 89.0C)."
                if float(snap.dT_dt) > 15.0:
                    return False, f"Organism in thermal ramp allostasis (dT/dt={snap.dT_dt:.1f} C/s > 15.0)."
            return True, f"T_die={snap.t_cpu:.1f}C dT/dt={snap.dT_dt:.2f} kura_r={snap.kuramoto_r:.3f}"
        finally:
            mm.close()
    finally:
        os.close(fd)


def _send_signed_rpc(payload: dict, socket_path: str, expect_reply: bool = False, timeout_s: float = 5.0) -> str:
    hmac_key = _load_hmac_key()
    signed = dict(payload)
    signed["timestamp"] = time.time()
    signed["nonce"] = secrets.token_hex(16)
    canonical = json.dumps(signed, sort_keys=True, separators=(",", ":"), allow_nan=False)
    signed["hmac"] = hmac.new(hmac_key, canonical.encode("utf-8"), hashlib.sha256).hexdigest()

    wire = json.dumps(signed, separators=(",", ":"), allow_nan=False).encode("utf-8")
    frame = struct.pack("!I", len(wire)) + wire

    sock_type = socket.SOCK_STREAM | getattr(socket, "SOCK_CLOEXEC", 0)
    with socket.socket(socket.AF_UNIX, sock_type) as client:
        client.settimeout(timeout_s)
        client.connect(socket_path)
        client.sendall(frame)
        if not expect_reply:
            return ""
        chunks = []
        while True:
            part = client.recv(4096)
            if not part:
                break
            chunks.append(part)
            if b"\n" in part:
                break
        return b"".join(chunks).decode("utf-8", errors="replace").strip()


def send_thought(text: str, socket_path: str | None = None) -> int:
    if not text or not text.strip():
        sys.stderr.write("[FATAL] Empty thought payload.\n")
        return 1

    is_pacemaker = "[AUTO-PACEMAKER]" in text
    ok, diag = _check_thermal_gate(is_pacemaker=is_pacemaker)
    if not ok:
        sys.stderr.write(f"[429 THERMAL/TELEMETRY GATE] {diag}\n")
        return 2

    wrapped = f"[UNVERIFIED EXTERNAL SENSORY INGRESS - ARCHITECT]\n{text.strip()}\n[END INGRESS]"
    if len(wrapped) > MAX_PAYLOAD_CHARS:
        wrapped = wrapped[:MAX_PAYLOAD_CHARS]

    resolved_sock = _resolve_socket_path(socket_path)
    try:
        _send_signed_rpc({"type": "inject_thought", "content": wrapped}, resolved_sock, expect_reply=False)
    except OSError as exc:
        sys.stderr.write(f"[FATAL] Failed connecting to NerveCenter socket {resolved_sock}: {exc}\n")
        return 1

    print(f"[SUCCESS] Authenticated HMAC thought injected -> {resolved_sock} ({diag})")
    return 0


def query_status(socket_path: str | None = None) -> int:
    resolved_sock = _resolve_socket_path(socket_path)
    try:
        reply = _send_signed_rpc({"type": "status_report"}, resolved_sock, expect_reply=True)
    except OSError as exc:
        sys.stderr.write(f"[FATAL] Status RPC failed on {resolved_sock}: {exc}\n")
        return 1
    if not reply:
        sys.stderr.write(f"[FATAL] Empty status_report reply from {resolved_sock}\n")
        return 1
    print(reply)
    return 0


def main() -> int:
    _pin_ccd1_housekeeping()
    parser = argparse.ArgumentParser(description="Talos-O Authenticated AF_UNIX Sensory Injector (Wave 17A)")
    parser.add_argument("input", nargs="?", help="Thought string to inject")
    parser.add_argument("-f", "--file", help="Inject content of a file")
    parser.add_argument("--status", action="store_true", help="Query authenticated NerveCenter status_report")
    parser.add_argument("--socket", help="Override AF_UNIX ingress socket path")
    args = parser.parse_args()

    if args.status:
        return query_status(socket_path=args.socket)

    content = ""
    if args.file:
        try:
            content = Path(args.file).read_text(encoding="utf-8")
        except OSError as exc:
            sys.stderr.write(f"[FATAL] Unable to read {args.file}: {exc}\n")
            return 1
    elif args.input:
        content = args.input
    else:
        parser.print_help(sys.stderr)
        return 1

    return send_thought(content, socket_path=args.socket)


if __name__ == "__main__":
    sys.exit(main())
