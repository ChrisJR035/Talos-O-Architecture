import base64
import concurrent.futures
import ctypes
import fcntl
import hashlib
import hmac
import json
import math
import mmap
import os
import pwd
import random
import re
import secrets
import select
import signal
import socket
import stat
import struct
import subprocess
import sys
import sysconfig
import threading
import time
import traceback
from datetime import datetime, timezone
from multiprocessing import shared_memory
from pathlib import Path

# --- STRUCTURED OBSERVABILITY LOGGER (AXIOM A05 / V5 TRANSPARENCY) ---
LOG_LOCK = threading.Lock()
_LOG_DROP_COUNT = 0


def emit_log(level: str, subsystem: str, message: str, **kwargs):
    """Structured JSON audit trail to stderr (zero bare prints, zero silent drops)."""
    global _LOG_DROP_COUNT
    if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        level = "INFO"
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "level": level,
        "subsystem": subsystem,
        "message": message,
    }
    record.update(kwargs)
    with LOG_LOCK:
        try:
            sys.stderr.write(json.dumps(record, default=str, separators=(",", ":"), allow_nan=False) + "\n")
            sys.stderr.flush()
        except Exception as exc:
            try:
                safe_error = str(exc).replace('"', '\\"').replace("\n", " ")
                sys.stderr.write(
                    f'{{"level":"CRITICAL","subsystem":"LOGGER","message":"emit_log failed","error":"{safe_error}"}}\n'
                )
                sys.stderr.flush()
            except OSError:
                _LOG_DROP_COUNT += 1


# --- SECURE DAEMON SUBPROCESS ANCHORING ---
def invoke_sovereign_subprocess(module_path: str, payload_args: list) -> str:
    """Spawns a subprocess strictly anchored to the active Python interpreter."""
    if not os.path.exists(module_path):
        raise FileNotFoundError(f"Subprocess module missing: {module_path}")

    invocation_vector = [sys.executable, module_path] + list(payload_args)
    try:
        result = subprocess.run(invocation_vector, check=True, capture_output=True, text=True)
        return result.stdout
    except subprocess.CalledProcessError as exc:
        emit_log("CRITICAL", "SUBPROCESS", "Subprocess execution failure", stderr=str(exc.stderr)[:400])
        raise RuntimeError("Epistemic routing failed during sovereign subprocess invocation.") from exc


# --- CRYPTOGRAPHIC BASELINE ---
def get_hmac_key() -> bytes:
    """Hardened O_NOFOLLOW HMAC key loader with autopoietic 0600 provisioning."""
    if os.geteuid() == 0:
        hmac_key_path = "/run/secrets/talos_ingress_hmac.key"
    else:
        current_user_dir = pwd.getpwuid(os.geteuid()).pw_dir
        hmac_key_path = os.path.join(current_user_dir, ".talos", "secrets", "talos_ingress_hmac.key")

    if not os.path.exists(hmac_key_path):
        try:
            os.makedirs(os.path.dirname(hmac_key_path), mode=0o700, exist_ok=True)
            fd_new = os.open(hmac_key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
            try:
                os.write(fd_new, secrets.token_bytes(32))
            finally:
                os.close(fd_new)
            os.chmod(hmac_key_path, 0o600)
        except FileExistsError:
            emit_log("DEBUG", "CRYPTO", "HMAC key provisioned concurrently", path=hmac_key_path)
        except Exception as exc:
            emit_log("WARNING", "CRYPTO", "Failed to auto-provision HMAC key; using ephemeral key", error=str(exc))
            return secrets.token_bytes(32)

    try:
        fd = os.open(hmac_key_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError as exc:
        raise RuntimeError(f"Cryptographic identity missing or inaccessible at {hmac_key_path}: {exc}") from exc

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError("HMAC key is not a regular file.")
        if st.st_mode & (stat.S_IRWXG | stat.S_IRWXO):
            raise RuntimeError("HMAC key must not be group/world accessible.")
        if st.st_uid != os.getuid():
            raise RuntimeError("HMAC key owner mismatch.")
        key = os.read(fd, 4096)
        if len(key) < 32:
            raise RuntimeError("HMAC key too short. Insufficient entropy.")
        return key
    finally:
        os.close(fd)


# --- I-02: THREAD-SAFE & RESTART-DURABLE REPLAY NONCE STORE ---
def _default_nonce_ledger_path() -> Path:
    env_path = os.environ.get("TALOS_NONCE_LEDGER")
    if env_path:
        return Path(env_path)
    if os.geteuid() == 0:
        return Path("/run/secrets/talos_ingress_nonces.jsonl")
    home_dir = Path(pwd.getpwuid(os.geteuid()).pw_dir)
    return home_dir / ".talos" / "secrets" / "talos_ingress_nonces.jsonl"


class DurableNonceStore:
    """
    Atomic, thread-safe, restart-durable nonce replay ledger (Wave 17B-CS2 / I-02).
    - Serializes concurrent No-GIL check-and-insert with threading.Lock().
    - Persists accepted nonces via O_NOFOLLOW 0600 + flock(LOCK_EX) + fsync so
      replays remain blocked across daemon restarts.
    """

    def __init__(self, ledger_path: Path | str | None = None, max_nonces: int = 4096):
        self.ledger_path = Path(ledger_path) if ledger_path is not None else _default_nonce_ledger_path()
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
            emit_log("WARNING", "REPLAY", "Unable to read durable nonce ledger on startup", error=str(exc))
            return
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise RuntimeError("Durable nonce ledger is not a regular file.")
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
                    except (json.JSONDecodeError, TypeError, ValueError) as parse_exc:
                        emit_log("WARNING", "REPLAY", "Skipping malformed nonce ledger entry", error=str(parse_exc))
        finally:
            if fd >= 0:
                os.close(fd)

    def _persist_locked(self, nonce: str, expires_at: float, compact: bool = False) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.ledger_path.parent, 0o700)
        except OSError as exc:
            emit_log("DEBUG", "REPLAY", "Parent chmod skipped on nonce ledger directory", error=str(exc))

        if compact:
            tmp_path = self.ledger_path.with_name(f"{self.ledger_path.name}.tmp.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}")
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
                raise RuntimeError("Durable nonce ledger is not a regular file.")
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                line = (json.dumps({"nonce": nonce, "expires_at": expires_at}, separators=(",", ":")) + "\n").encode("utf-8")
                os.write(fd, line)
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
            before_len = len(self._nonces)
            self._nonces = {k: v for k, v in self._nonces.items() if v > ts_now}
            evicted = len(self._nonces) < before_len
            if nonce in self._nonces:
                return False, "replay"
            if len(self._nonces) >= self.max_nonces:
                return False, "saturated"
            self._nonces[nonce] = float(expires_at)
            try:
                self._persist_locked(nonce, float(expires_at), compact=evicted)
            except Exception as exc:
                self._nonces.pop(nonce, None)
                emit_log("CRITICAL", "REPLAY", "Durable nonce persistence failed; failing closed", error=str(exc))
                return False, "persistence_error"
            return True, "ok"


# --- W2: DEFAULT-DENY ORIGIN-TAGGED TOOL AUTHORIZATION POLICY ---
class SovereignToolPolicy:
    """
    Default-deny ToolPolicyGate replacing pass-through BasicToolPolicy (Wave 17B-CS2 / W2).
    - Sticky taint precedence: WEB_TAINTED > PACEMAKER > DEFAULT_UNAPPROVED.
    - WEB_TAINTED contexts receive strictly non-shell, non-mutating read-only tools.
    - PACEMAKER contexts receive strictly read-only + search tools (never WRITE/PATCH/SHELL/SPAWN).
    - WRITE, PATCH, SHELL, and SPAWN require either a replay-protected HMAC-SHA256
      architect_approval bound to (tool, args_sha256, nonce, timestamp) or an explicit
      interactive Architect approval callback (never granted on WEB_TAINTED or PACEMAKER).
    """

    READONLY_SAFE_TOOLS = frozenset({"READ", "MEDITATE", "AUDIT", "INSPECT", "STATUS"})
    PACEMAKER_READONLY_TOOLS = READONLY_SAFE_TOOLS | frozenset({"SEARCH"})
    PRIVILEGED_TOOLS = frozenset({"WRITE", "PATCH", "SHELL", "SPAWN"})
    WEB_TAINT_MARKERS = ("DATA_UNTRUSTED", "ORIGIN_EXTERNAL_WEB", "[WEB_SEARCH]")
    PACEMAKER_MARKER = "[AUTO-PACEMAKER]"

    def __init__(
        self,
        hmac_key: bytes | None = None,
        nonce_store: DurableNonceStore | None = None,
        interactive_approver=None,
    ):
        self._hmac_key = hmac_key
        self._nonce_store = nonce_store
        self._interactive_approver = interactive_approver

    @staticmethod
    def _args_sha256(args) -> str:
        canonical = json.dumps(args, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @classmethod
    def sign_action_approval(
        cls,
        hmac_key: bytes,
        tool: str,
        args,
        operator_id: str = "architect",
        nonce: str | None = None,
        timestamp: float | None = None,
    ) -> dict:
        """Create a replay-protected per-action approval token bound to exact tool + args."""
        approval = {
            "operator_id": str(operator_id),
            "tool": str(tool).strip().upper(),
            "args_sha256": cls._args_sha256(args),
            "nonce": nonce or secrets.token_hex(16),
            "timestamp": time.time() if timestamp is None else float(timestamp),
        }
        canonical = json.dumps(approval, sort_keys=True, separators=(",", ":"), allow_nan=False)
        approval["hmac"] = hmac.new(hmac_key, canonical.encode("utf-8"), hashlib.sha256).hexdigest()
        return approval

    @classmethod
    def classify_origin(cls, context) -> str:
        """Classify turn origin with sticky taint precedence (WEB_TAINTED always wins)."""
        has_web_taint = False
        has_pacemaker = False

        def _scan_text(text: str) -> None:
            nonlocal has_web_taint, has_pacemaker
            if any(marker in text for marker in cls.WEB_TAINT_MARKERS):
                has_web_taint = True
            if cls.PACEMAKER_MARKER in text:
                has_pacemaker = True

        if isinstance(context, dict):
            if context.get("tainted") or str(context.get("origin", "")).lower() in {"web", "web_tainted", "external_web"}:
                has_web_taint = True
            if str(context.get("origin", "")).lower() == "pacemaker":
                has_pacemaker = True
            for val in context.values():
                if isinstance(val, str):
                    _scan_text(val)
                elif isinstance(val, list):
                    for item in val:
                        _scan_text(json.dumps(item, default=str))
        elif isinstance(context, list):
            for entry in context:
                if isinstance(entry, dict):
                    if entry.get("tainted") or str(entry.get("origin", "")).lower() in {"web", "web_tainted", "external_web"}:
                        has_web_taint = True
                    if str(entry.get("origin", "")).lower() == "pacemaker":
                        has_pacemaker = True
                    _scan_text(str(entry.get("content", "")))
                else:
                    _scan_text(str(entry))
        elif isinstance(context, str):
            _scan_text(context)

        if has_web_taint:
            return "WEB_TAINTED"
        if has_pacemaker:
            return "PACEMAKER"
        return "DEFAULT_UNAPPROVED"

    def _verify_signed_approval(self, tool_name: str, args, approval: dict) -> tuple[bool, str]:
        if not isinstance(approval, dict):
            return False, "missing_approval"
        if not self._hmac_key or self._nonce_store is None:
            return False, "approval_verifier_unconfigured"
        provided_hmac = approval.get("hmac")
        ts = approval.get("timestamp")
        nonce = approval.get("nonce")
        if not isinstance(provided_hmac, str) or not isinstance(ts, (int, float)) or not isinstance(nonce, str):
            return False, "malformed_approval"
        now = time.time()
        if abs(now - float(ts)) > 300.0:
            return False, "approval_expired"
        if str(approval.get("tool", "")).upper() != tool_name:
            return False, "tool_mismatch"
        if approval.get("args_sha256") != self._args_sha256(args):
            return False, "args_hash_mismatch"

        signed = dict(approval)
        signed.pop("hmac", None)
        canonical = json.dumps(signed, sort_keys=True, separators=(",", ":"), allow_nan=False)
        expected = hmac.new(self._hmac_key, canonical.encode("utf-8"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, provided_hmac):
            return False, "invalid_approval_hmac"

        ok_nonce, nonce_reason = self._nonce_store.check_and_consume(f"tool:{nonce}", float(ts) + 300.0, now=now)
        if not ok_nonce:
            return False, f"approval_nonce_{nonce_reason}"
        return True, f"signed_architect_approval:{approval.get('operator_id', 'architect')}"

    def validate_and_authorize(self, actions: list, context=None) -> list:
        if not isinstance(actions, list):
            return []
        origin = self.classify_origin(context)
        approved = []

        for act in actions:
            if not isinstance(act, dict) or "tool" not in act or "args" not in act:
                emit_log("WARNING", "TOOL_POLICY", "Malformed action dropped by default-deny policy", origin=origin)
                continue

            tool_name = str(act.get("tool", "")).strip().upper()
            args = act.get("args")

            if origin == "WEB_TAINTED":
                if tool_name in self.READONLY_SAFE_TOOLS:
                    tagged = dict(act)
                    tagged["_policy_origin"] = origin
                    tagged["_policy_rule"] = "web_tainted_readonly_allow"
                    approved.append(tagged)
                    emit_log("INFO", "TOOL_POLICY", "Authorized read-only tool under web taint", tool=tool_name, origin=origin)
                else:
                    emit_log("WARNING", "TOOL_POLICY", "DENIED tool under WEB_TAINTED context", tool=tool_name, origin=origin)
                continue

            if origin == "PACEMAKER":
                if tool_name in self.PACEMAKER_READONLY_TOOLS:
                    tagged = dict(act)
                    tagged["_policy_origin"] = origin
                    tagged["_policy_rule"] = "pacemaker_readonly_allow"
                    approved.append(tagged)
                    emit_log("INFO", "TOOL_POLICY", "Authorized read-only tool for pacemaker", tool=tool_name, origin=origin)
                else:
                    emit_log("WARNING", "TOOL_POLICY", "DENIED privileged tool for autonomous PACEMAKER", tool=tool_name, origin=origin)
                continue

            # Non-tainted, non-pacemaker context
            if tool_name in self.PACEMAKER_READONLY_TOOLS:
                tagged = dict(act)
                tagged["_policy_origin"] = origin
                tagged["_policy_rule"] = "default_readonly_allow"
                approved.append(tagged)
                continue

            if tool_name in self.PRIVILEGED_TOOLS:
                ok_sig, sig_reason = self._verify_signed_approval(tool_name, args, act.get("architect_approval"))
                if ok_sig:
                    tagged = dict(act)
                    tagged["_policy_origin"] = "ARCHITECT_SIGNED"
                    tagged["_policy_rule"] = sig_reason
                    approved.append(tagged)
                    emit_log("INFO", "TOOL_POLICY", "Authorized privileged tool via signed Architect approval", tool=tool_name, rule=sig_reason)
                    continue
                if callable(self._interactive_approver) and bool(self._interactive_approver(act, origin, context)):
                    tagged = dict(act)
                    tagged["_policy_origin"] = "ARCHITECT_INTERACTIVE"
                    tagged["_policy_rule"] = "interactive_architect_approval"
                    approved.append(tagged)
                    emit_log("INFO", "TOOL_POLICY", "Authorized privileged tool via interactive Architect approval", tool=tool_name)
                    continue
                emit_log(
                    "WARNING",
                    "TOOL_POLICY",
                    "DENIED privileged tool (default-deny: signed or interactive Architect approval required)",
                    tool=tool_name,
                    origin=origin,
                    reason=sig_reason,
                )
                continue

            emit_log("WARNING", "TOOL_POLICY", "DENIED unknown tool (default-deny)", tool=tool_name, origin=origin)

        return approved


# --- GLOBAL SHUTDOWN & ASYNC-SIGNAL-SAFE SURVIVAL PRIMITIVES ---
shutdown_event = threading.Event()
_survival_event = threading.Event()
received_signal = None
engine = None


def _watchdog_heartbeat():
    """Continuous systemd watchdog pulse (interrupted immediately on shutdown_event)."""
    while not shutdown_event.wait(30.0):
        systemd_notify("WATCHDOG=1")


def _survival_dispatcher_loop():
    """
    Executes Hierarchical Agent Unbinding outside POSIX signal context (eliminates LOG_LOCK deadlock).
    Triggered by atomic _survival_event.set() from autonomic_survival_handler.
    """
    while not shutdown_event.is_set():
        if not _survival_event.wait(timeout=0.5):
            continue
        _survival_event.clear()
        emit_log(
            "CRITICAL",
            "BRAINSTEM",
            "Hardware Interrupt Dispatched! Free Energy critical. Executing Hierarchical Agent Unbinding.",
        )
        eng = engine
        if eng is None:
            continue
        eng.defcon_state = 1
        if hasattr(eng, "body") and getattr(eng.body, "preemption_manager", None) is not None:
            try:
                eng.body.preemption_manager.trigger_hard_preemption()
            except Exception as exc:
                emit_log("ERROR", "BRAINSTEM", "Hard somatic preemption failed", error=str(exc))
        if hasattr(eng, "toolbelt") and hasattr(eng.toolbelt, "halt"):
            try:
                eng.toolbelt.halt()
            except Exception as exc:
                emit_log("ERROR", "BRAINSTEM", "MotorCortex halt failed", error=str(exc))
        if hasattr(eng, "kerberos") and getattr(eng.kerberos, "bio", None) is not None:
            if hasattr(eng.kerberos.bio, "apply_preemptive_clamp"):
                try:
                    eng.kerberos.bio.apply_preemptive_clamp(engage=True)
                except Exception as exc:
                    emit_log("ERROR", "BRAINSTEM", "Preemptive thermal clamp failed", error=str(exc))
        if hasattr(eng, "daydream_daemon") and getattr(eng.daydream_daemon, "suspend", None) is not None:
            try:
                eng.daydream_daemon.suspend()
            except Exception as exc:
                emit_log("ERROR", "BRAINSTEM", "Daydream suspend failed", error=str(exc))


# --- SINGLETON ENFORCEMENT ---
class DaemonSingleton:
    """OS-level flock singleton lockfile with unprivileged runtime fallback and O_NOFOLLOW."""

    def __init__(self, lock_path: str | None = None):
        env_lock = os.environ.get("TALOS_PID_FILE")
        if lock_path:
            self.candidates = [lock_path]
        elif env_lock:
            self.candidates = [env_lock]
        else:
            xdg = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
            self.candidates = [
                "/run/talos/talos_daemon.pid",
                os.path.join(xdg, "talos", "talos_daemon.pid"),
                os.path.join("/tmp", f"talos_daemon_{os.getuid()}.pid"),
            ]
        self.lock_path = self.candidates[0]
        self.fd = None

    def acquire(self) -> bool:
        last_os_err = None
        for candidate in self.candidates:
            fd = None
            try:
                os.makedirs(os.path.dirname(candidate), mode=0o700, exist_ok=True)
                fd = os.open(candidate, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                os.ftruncate(fd, 0)
                os.write(fd, f"{os.getpid()}\n".encode("utf-8"))
                self.lock_path = candidate
                self.fd = fd
                return True
            except BlockingIOError:
                emit_log("CRITICAL", "BOOTSTRAP", "Daemon already executing; singleton lock held", lock_path=candidate)
                if fd is not None:
                    os.close(fd)
                return False
            except OSError as exc:
                last_os_err = exc
                if fd is not None:
                    os.close(fd)
                continue
        emit_log("CRITICAL", "BOOTSTRAP", "Unable to acquire singleton lockfile", error=str(last_os_err))
        return False

    def release(self) -> None:
        if self.fd is not None:
            try:
                fcntl.flock(self.fd, fcntl.LOCK_UN)
                os.close(self.fd)
            except OSError as exc:
                emit_log("WARNING", "BOOTSTRAP", "Singleton lock release warning", error=str(exc))
            finally:
                self.fd = None


# --- SYSTEMD WATCHDOG PROTOCOL ---
def systemd_notify(state: str):
    """Native sd_notify utilizing $NOTIFY_SOCKET."""
    notify_socket = os.environ.get("NOTIFY_SOCKET")
    if not notify_socket:
        return
    try:
        if notify_socket.startswith("@"):
            notify_socket = "\0" + notify_socket[1:]
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
            sock.sendto(state.encode("utf-8"), notify_socket)
    except Exception as exc:
        emit_log("CRITICAL", "SYSTEMD", "systemd_notify failed", error=str(exc))


# --- PATH CONTAINMENT & DEPENDENCY VERIFICATION ---
BASE_DIR = Path(__file__).resolve().parent
TALOS_ROOT = Path(os.environ.get("TALOS_ROOT", BASE_DIR.parent)).resolve()
_TRUSTED_IMPORT_ROOTS = tuple(
    {
        BASE_DIR,
        Path(sys.prefix).resolve(),
        Path(sys.base_prefix).resolve(),
        Path(sys.exec_prefix).resolve(),
    }
)


def talos_import_audit_hook(event, args):
    """PEP 578 import containment hook: permits cognitive_plane + sovereign Python runtime, blocks shadows."""
    if event == "import":
        module_name = args[0]
        if module_name in sys.modules:
            module = sys.modules[module_name]
            origin = getattr(module, "__file__", None)
            if origin and "talos-o" in str(origin):
                resolved_origin = Path(origin).resolve()
                allowed = any(
                    root == resolved_origin or root in resolved_origin.parents for root in _TRUSTED_IMPORT_ROOTS
                )
                if not allowed:
                    emit_log("CRITICAL", "IMPORT_AUDIT", "Path shadowing attempt detected", origin=str(resolved_origin))
                    raise ImportError(f"Unauthorized path escape for module {module_name}")


sys.addaudithook(talos_import_audit_hook)

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

try:
    from cortex.iadcs_kernel import IADCS_Engine
    from governance.cerberus_daemon import SpriteKerberos
except ImportError as exc:
    emit_log("CRITICAL", "BOOTSTRAP", "Dependency load failure", error=str(exc))
    sys.exit(1)


def verify_runtime_nogil(strict: bool = True) -> dict:
    """Wave 20C-1d (P0-5): Fail closed if a Py_GIL_DISABLED=1 runtime silently re-enabled the GIL."""
    py_gil_disabled = int(sysconfig.get_config_var("Py_GIL_DISABLED") or 0)
    is_gil_enabled_fn = getattr(sys, "_is_gil_enabled", None)
    gil_enabled = bool(is_gil_enabled_fn()) if callable(is_gil_enabled_fn) else True
    status = {
        "py_gil_disabled": py_gil_disabled,
        "gil_enabled": gil_enabled,
        "python_version": sys.version.split()[0],
    }
    if py_gil_disabled == 1 and gil_enabled:
        emit_log("CRITICAL", "RUNTIME_GIL", "Free-threaded runtime silently re-enabled the GIL after imports", **status)
        if strict:
            raise RuntimeError("PEP 703 violation: C extension silently re-enabled the GIL on a Py_GIL_DISABLED=1 runtime.")
    return status


_RUNTIME_NOGIL_STATUS = verify_runtime_nogil(strict=True)

# --- CONFIGURATION ---
TELEMETRY_SHM_NAME = "talos_telemetry"
XDG_RUNTIME_DIR = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
if not os.path.isdir(XDG_RUNTIME_DIR):
    XDG_RUNTIME_DIR = "/tmp"
INGRESS_SOCKET_PATH = os.path.join(XDG_RUNTIME_DIR, "talos_ingress.sock")


def resolve_allowed_uids() -> set[int]:
    """Authorize root + sovereign operator UID."""
    valid_uids = {0, os.getuid()}
    try:
        valid_uids.add(pwd.getpwnam("talos").pw_uid)
    except KeyError:
        emit_log("DEBUG", "AUTH", "No dedicated 'talos' user; authorizing active operator UID", uid=os.getuid())
    return valid_uids


# [WAVE 14A: CANONICAL 256B TLS2 ABI & LEAST-PRIVILEGE SHM HELPER]
WAVE14A_SHM_HARDENED = True
from telemetry_schema import BiophysicalState, NPU_ABI_MAGIC, read_biophysical_state_safe


def _harden_shm_permissions(shm_name: str, mode: int = 0o640) -> None:
    """Align SHM owner to configured service user when root and enforce least-privilege permissions."""
    shm_path = f"/dev/shm/{shm_name}"
    if os.geteuid() == 0:
        target_user = os.environ.get("TALOS_USER") or os.environ.get("SUDO_USER") or pwd.getpwuid(os.getuid()).pw_name
        try:
            pw = pwd.getpwnam(target_user)
            os.chown(shm_path, pw.pw_uid, pw.pw_gid)
        except KeyError as exc:
            emit_log("WARNING", "SHM", "Configured TALOS_USER not found for chown", user=target_user, error=str(exc))
    os.chmod(shm_path, mode)


def unregister_shared_memory_from_tracker(shm) -> bool:
    """No-op under Python 3.13t: SHM objects created with track=False are detached from resource_tracker."""
    _ = shm
    return False


class _ReadOnlyTLS2Mapping:
    """OS-enforced O_RDONLY | O_NOFOLLOW mmap over /dev/shm/talos_telemetry (Axiom 9 zero Actor writes)."""

    def __init__(self, shm_name: str = TELEMETRY_SHM_NAME):
        self.path = f"/dev/shm/{shm_name}"
        self._fd = os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            st = os.fstat(self._fd)
            required = ctypes.sizeof(BiophysicalState)
            if not stat.S_ISREG(st.st_mode) or st.st_size < required:
                raise RuntimeError(f"Telemetry SHM truncated or non-regular: size={st.st_size} < {required}")
            self._mm = mmap.mmap(self._fd, required, mmap.MAP_SHARED, mmap.PROT_READ)
            self.buf = memoryview(self._mm)
        except Exception:
            os.close(self._fd)
            self._fd = -1
            raise

    def close(self) -> None:
        buf = getattr(self, "buf", None)
        if buf is not None:
            try:
                buf.release()
            except BufferError as exc:
                emit_log("WARNING", "THALAMUS", "TLS2 buffer release warning", error=str(exc))
            self.buf = None
        mm = getattr(self, "_mm", None)
        if mm is not None:
            try:
                mm.close()
            except Exception as exc:
                emit_log("WARNING", "THALAMUS", "TLS2 mmap close warning", error=str(exc))
            self._mm = None
        fd = getattr(self, "_fd", -1)
        if fd >= 0:
            try:
                os.close(fd)
            except OSError as exc:
                emit_log("WARNING", "THALAMUS", "TLS2 fd close warning", error=str(exc))
            self._fd = -1


class NerveCenter(threading.Thread):
    TIPC_PROTOCOL_VERSION = 1
    TIPC_ALLOWED_DTYPES = frozenset({2})
    MAX_TIPC_PAYLOAD_BYTES = 65536
    MAX_TIPC_BATCH = 64
    MAX_TIPC_DIM = 65536
    _HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
    """
    The Thalamus (Wave 16B Hardened):
    - Blocking select() AF_UNIX ingress with SO_PEERCRED + HMAC-SHA256 + replay nonce cache.
    - Strictly OS-enforced read-only 256B TLS2 seqlock reader.
    - Repaired inject_thought / autopoietic_modification / status_report / state_stitch routing.
    """

    def __init__(self, engine_ref):
        super().__init__(name="talos-nerve-center", daemon=False)
        self.engine = engine_ref
        self.supervisor = None
        self.shm_telemetry = None

        self.hmac_key = get_hmac_key()
        self.hmac_key_loaded_at = time.time()
        self.hmac_key_id = hashlib.sha256(self.hmac_key).hexdigest()[:12]
        emit_log("INFO", "THALAMUS", "HMAC identity loaded", key_id=self.hmac_key_id)

        self.allowed_uids = resolve_allowed_uids()
        self.last_supervisor_ok = 0.0
        self.last_telemetry_ok = 0.0
        self.last_control_update_ok = 0.0
        self.supervisor_error_count = 0
        self.last_step_count = None
        self.last_step_advance = 0.0

        try:
            import torch
            from cortex.talos_cortex import D_LinOSS_Supervisor

            self.supervisor = D_LinOSS_Supervisor()
            self.supervisor_hidden_x = torch.zeros((1, 16), dtype=torch.float32)
            self.supervisor_hidden_z = torch.zeros((1, 16), dtype=torch.float32)
            self.shm_telemetry = _ReadOnlyTLS2Mapping(TELEMETRY_SHM_NAME)
        except Exception as exc:
            emit_log("WARNING", "THALAMUS", "Supervisor/Telemetry linkage degraded", error=str(exc))
            raise RuntimeError("Telemetry mapping is absolutely required for Daemon boot.") from exc

        try:
            st = os.lstat(INGRESS_SOCKET_PATH)
            if stat.S_ISSOCK(st.st_mode):
                os.unlink(INGRESS_SOCKET_PATH)
        except FileNotFoundError:
            emit_log("DEBUG", "THALAMUS", "No stale ingress socket to unlink", path=INGRESS_SOCKET_PATH)
        except OSError as exc:
            emit_log("ERROR", "THALAMUS", "Failed to inspect/unlink socket path", error=str(exc))

        os.makedirs(os.path.dirname(INGRESS_SOCKET_PATH), mode=0o700, exist_ok=True)
        sock_type = socket.SOCK_STREAM | getattr(socket, "SOCK_CLOEXEC", 0)
        self.server = socket.socket(socket.AF_UNIX, sock_type)
        self.server.bind(INGRESS_SOCKET_PATH)
        os.chmod(INGRESS_SOCKET_PATH, 0o600)

        st_path = os.lstat(INGRESS_SOCKET_PATH)
        self.server_path_inode = st_path.st_ino
        self.server_path_dev = st_path.st_dev

        try:
            backlog = max(1, min(int(os.environ.get("TALOS_INGRESS_BACKLOG", "16")), 128))
        except ValueError:
            backlog = 16

        self.server.listen(backlog)
        self.server.setblocking(False)

        self.MAX_NONCES = 4096
        self.nonce_store = DurableNonceStore(max_nonces=self.MAX_NONCES)
        self.client_timeout_s = 0.5
        self._client_semaphore = threading.BoundedSemaphore(16)
        self.client_pool: concurrent.futures.ThreadPoolExecutor | None = None

    def _read_seqlock_telemetry(self):
        """Strictly read-only 256B TLS2 seqlock reader (enforces abi_ok, never mutates SHM)."""
        if self.shm_telemetry is None or self.shm_telemetry.buf is None:
            return None

        snap, torn, abi_ok = read_biophysical_state_safe(self.shm_telemetry.buf, max_retries=64)
        if torn or (not abi_ok) or snap is None:
            if (not torn) and (not abi_ok):
                emit_log("CRITICAL", "TELEMETRY", "NerveCenter rejected frame: invalid TLS2 ABI magic or range.")
            else:
                emit_log("WARNING", "TELEMETRY", "Seqlock max retries exceeded. Torn read avoided.")
            return None

        now = time.monotonic()
        self.last_telemetry_ok = now
        if self.last_step_count is None or snap.step_count > self.last_step_count:
            self.last_step_count = snap.step_count
            self.last_step_advance = now
        return snap

    def run(self):
        import asyncio
        import concurrent.futures
        from cortex.memory_utils import ZeroCopyFeedbackFlag

        self.phronesis_pool = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="Talos_LookAhead")
        self.client_pool = concurrent.futures.ThreadPoolExecutor(max_workers=8, thread_name_prefix="Talos_Ingress")
        self.feedback_flag = ZeroCopyFeedbackFlag(create=True)

        try:
            asyncio.run(self._async_run_loop())
        except Exception as exc:
            emit_log(
                "CRITICAL",
                "THALAMUS",
                f"NerveCenter fatal loop fracture: {exc}",
                traceback=traceback.format_exc(),
            )
        finally:
            try:
                self.feedback_flag.close()
            except Exception as exc:
                emit_log("WARNING", "THALAMUS", "Feedback flag close warning", error=str(exc))
            if self.client_pool is not None:
                self.client_pool.shutdown(wait=False)
                self.client_pool = None
            self.phronesis_pool.shutdown(wait=False)
            try:
                self.server.close()
            except OSError as exc:
                emit_log("WARNING", "THALAMUS", "Ingress server close warning", error=str(exc))
            if self.shm_telemetry is not None:
                self.shm_telemetry.close()

    def dispatch_lookahead_evaluation(self, next_action, t_die: float, dE_dt_watts: float):
        """Dispatches N+1 action to No-GIL thread pool while Motor Cortex executes N."""
        def _evaluate_background():
            try:
                action_str = json.dumps(next_action)
                embed_res = self.engine.body.embed_thought(action_str)
                if isinstance(embed_res, dict) and embed_res.get("valid"):
                    latent_vector = embed_res["vector"]
                    sat, _ = self.engine.conscience.evaluate_thought(latent_vector, t_die, dE_dt_watts)
                    if sat < 0.30:
                        emit_log(
                            "WARNING",
                            "PHRONESIS",
                            f"Look-Ahead Evaluation failed (sat={sat:.2f} < 0.30). Triggering Neuro-Interrupt.",
                        )
                        self.feedback_flag.set_red()
                        return
            except Exception as exc:
                emit_log("ERROR", "PHRONESIS", "Look-Ahead evaluation execution error", error=str(exc))
            self.feedback_flag.set_green()

        if hasattr(self, "phronesis_pool"):
            self.phronesis_pool.submit(_evaluate_background)

    async def _async_run_loop(self):
        import asyncio

        try:
            os.sched_setaffinity(0, set(range(8, 16)))
        except (AttributeError, OSError) as exc:
            emit_log("WARNING", "THALAMUS", "CCD1 CPU affinity unavailable; continuing on inherited mask", error=str(exc))

        emit_log("INFO", "THALAMUS", "Nerve Center Online. Asynchronous Markov Blanket Active.")

        error_count = 0
        last_error_time = 0.0
        loop = asyncio.get_running_loop()

        while not shutdown_event.is_set():
            snap = await loop.run_in_executor(None, self._read_seqlock_telemetry)

            dynamic_timeout = 0.05
            if snap is not None:
                r_kura = float(snap.kuramoto_r)
                t_die_hint = float(getattr(snap, "cpu_temp_c", getattr(snap, "t_cpu", 45.0)))
                if r_kura > 0.85 and t_die_hint < 75.0:
                    dynamic_timeout = 0.05 + (0.45 * r_kura)
                elif r_kura < 0.30 or t_die_hint >= 85.0:
                    dynamic_timeout = 0.01

            if self.supervisor is not None and snap is not None:
                try:
                    import torch

                    t_die = float("nan")
                    if getattr(self.engine, "last_snapshot", None) is not None:
                        t_die = float(getattr(self.engine.last_snapshot, "cpu_temp_c", float("nan")))
                    if not math.isfinite(t_die) and getattr(self.engine, "kerberos", None) is not None:
                        bio = getattr(self.engine.kerberos, "bio", None)
                        sensor = getattr(bio, "cpu_temp_sensor", None) if bio is not None else None
                        if sensor is not None and getattr(sensor, "last_value", None) is not None:
                            t_die = float(sensor.last_value)
                    if not math.isfinite(t_die):
                        t_die = float(getattr(snap, "t_cpu", float("nan")))

                    if not math.isfinite(t_die) or t_die < 0.0 or t_die > 120.0:
                        raise RuntimeError(f"Temperature out of physical bounds: {t_die}")

                    c_l = float(
                        self.engine.get_context_length_estimate()
                        if hasattr(self.engine, "get_context_length_estimate")
                        else 0.0
                    )
                    tau_decay = float(snap.certx_tau_decay)
                    if not math.isfinite(tau_decay):
                        raise ValueError("certx_tau_decay non-finite")
                    tau_decay = max(0.1, min(10.0, tau_decay))

                    i_t = torch.tensor(
                        [[t_die, snap.gradient_dvdt, c_l, snap.entropy, snap.kuramoto_r, tau_decay]],
                        dtype=torch.float32,
                    )
                    if not torch.all(torch.isfinite(i_t)):
                        raise ValueError("Non-finite values detected in telemetry tensor.")

                    u_t, self.supervisor_hidden_x, self.supervisor_hidden_z = self.supervisor(
                        i_t, self.supervisor_hidden_x, self.supervisor_hidden_z
                    )
                    mu = torch.clamp(u_t, min=0.0, max=1.0)
                    if hasattr(self.engine, "update_control_signals"):
                        self.engine.update_control_signals(mu[0, 0].item(), mu[0, 1].item(), mu[0, 2].item())
                    else:
                        raise NotImplementedError("Engine lacks explicit update_control_signals interface.")

                    now = time.monotonic()
                    self.last_supervisor_ok = now
                    self.last_control_update_ok = now
                    error_count = 0
                    self.supervisor_error_count = 0
                except Exception as exc:
                    current_time = time.time()
                    if current_time - last_error_time > 5.0 or error_count < 3:
                        emit_log("ERROR", "LTC_SUPERVISOR", f"Inference/Telemetry Failed: {exc}", health_state="DEGRADED")
                        last_error_time = current_time
                    error_count += 1
                    self.supervisor_error_count += 1

            try:
                ready, _, _ = await loop.run_in_executor(None, select.select, [self.server], [], [], dynamic_timeout)
            except InterruptedError:
                continue
            except (OSError, ValueError) as exc:
                if shutdown_event.is_set():
                    break
                emit_log("CRITICAL", "THALAMUS", f"Fatal socket polling collapse: {exc}")
                raise

            if self.server in ready:
                try:
                    client, _ = self.server.accept()
                except BlockingIOError:
                    continue
                if not self._client_semaphore.acquire(blocking=False):
                    emit_log("WARNING", "THALAMUS", "Ingress worker concurrency cap reached; shedding client.")
                    client.close()
                    continue
                pool = self.client_pool
                if pool is not None:
                    pool.submit(self._handle_client, client, True)
                else:
                    loop.run_in_executor(None, self._handle_client, client, True)

    def _recv_exact(self, sock, n: int, deadline: float) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise socket.timeout("recv_exact deadline exceeded")
            sock.settimeout(remaining)
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise RuntimeError("Client disconnected prematurely")
            buf.extend(chunk)
        return bytes(buf)

    def _dispatch_inject_thought(self, content: str) -> None:
        if not hasattr(self.engine, "inject_thought"):
            emit_log("WARNING", "THALAMUS", "Engine lacks inject_thought method. Ingestion dropped.")
            return
        if hasattr(self.engine, "sensory_queue"):
            max_q = getattr(self.engine.sensory_queue, "maxlen", 128) or 128
            current_load = len(self.engine.sensory_queue) / max_q
            if current_load > 0.80:
                emit_log("WARNING", "THALAMUS", f"Sensory Buffer at {current_load * 100:.1f}%. Applying backpressure.")
            if current_load >= 1.0:
                emit_log("CRITICAL", "THALAMUS", "Sensory Buffer saturated. Dropping thought to prevent OOM panic.")
                return
        threading.Thread(
            target=self.engine.inject_thought,
            args=(content,),
            daemon=True,
            name="Talos-Inject-Worker",
        ).start()

    def _verify_autopoietic_ed25519(self, structural_payload: dict) -> tuple[bool, str]:
        """W4: Require Ed25519-signed forge_manifest bound to kernel source + ELF hashes; forbid force_thermal."""
        if "force_thermal" in structural_payload:
            return False, "force_thermal_forbidden_in_rpc"
        manifest = structural_payload.get("forge_manifest")
        if not isinstance(manifest, dict):
            return False, "missing_ed25519_forge_manifest"

        src_sha = manifest.get("kernel_source_sha256")
        elf_sha = manifest.get("elf_sha256")
        sig_b64 = manifest.get("signature_b64")
        m_nonce = manifest.get("nonce")
        m_ts = manifest.get("timestamp")
        if not (isinstance(src_sha, str) and self._HEX64_RE.match(src_sha)):
            return False, "invalid_kernel_source_sha256"
        if not (isinstance(elf_sha, str) and self._HEX64_RE.match(elf_sha)):
            return False, "invalid_elf_sha256"
        if not isinstance(sig_b64, str) or not sig_b64.strip():
            return False, "missing_ed25519_signature"
        if not isinstance(m_nonce, str) or not m_nonce.strip() or not isinstance(m_ts, (int, float)):
            return False, "invalid_manifest_nonce_or_timestamp"
        now = time.time()
        if abs(now - float(m_ts)) > 300.0:
            return False, "manifest_timestamp_expired"

        conscience = getattr(self.engine, "conscience", None)
        verifier = getattr(conscience, "_verify_ed25519_bytes", None)
        if not callable(verifier):
            return False, "ed25519_verifier_unavailable"

        pubkey_env = os.environ.get("TALOS_ARCHITECT_ED25519_PUBKEY") or os.environ.get("TALOS_MECHANIC_ED25519_PUBKEY")
        pubkey_path = (
            Path(pubkey_env)
            if pubkey_env
            else (getattr(conscience, "architect_pubkey_path", None) or getattr(conscience, "_mechanic_pubkey_path", None))
        )
        if pubkey_path is None or (not Path(pubkey_path).exists() and not Path(pubkey_path).is_symlink()):
            return False, "architect_ed25519_pubkey_missing"

        try:
            sig_bytes = base64.b64decode(sig_b64.encode("ascii"), validate=True)
        except Exception:
            return False, "malformed_signature_base64"

        signed_body = dict(manifest)
        signed_body.pop("signature_b64", None)
        canonical = json.dumps(signed_body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        try:
            verified = bool(verifier(canonical, sig_bytes, Path(pubkey_path)))
        except Exception as exc:
            emit_log("CRITICAL", "OUROBOROS", "Ed25519 verification raised exception", error=str(exc))
            return False, "ed25519_verification_error"
        if not verified:
            return False, "ed25519_signature_invalid"

        ok_nonce, n_reason = self.nonce_store.check_and_consume(f"forge:{m_nonce}", float(m_ts) + 300.0, now=now)
        if not ok_nonce:
            return False, f"manifest_nonce_{n_reason}"
        return True, "ok"

    def _handle_client(self, client, release_sem: bool = False):
        try:
            # I-03: Apply socket deadline immediately after accept, strictly BEFORE MSG_PEEK / recv.
            timeout_s = float(getattr(self, "client_timeout_s", 0.5))
            deadline = time.monotonic() + timeout_s
            client.settimeout(timeout_s)

            creds = client.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
            pid, uid, _gid = struct.unpack("3i", creds)

            if uid not in self.allowed_uids:
                emit_log("CRITICAL", "THALAMUS", f"Unauthorized socket connection rejected from UID {uid} PID {pid}")
                return

            magic_peek = client.recv(4, socket.MSG_PEEK)
            if not magic_peek:
                return

            if magic_peek == b"TIPC":
                # I-01: Strictly validate TIPC header, 64 KiB cap, fstat bounds, durable replay nonce, and keyed HMAC.
                header_fmt = "<4s H H I I I I Q 32s"
                header_size = struct.calcsize(header_fmt)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise socket.timeout("TIPC header deadline exceeded")
                client.settimeout(remaining)
                msg, ancdata, _flags, _addr = client.recvmsg(header_size, socket.CMSG_LEN(struct.calcsize("i")))

                shm_fd = -1
                for cmsg_level, cmsg_type, cmsg_data in ancdata:
                    if cmsg_level == socket.SOL_SOCKET and cmsg_type == socket.SCM_RIGHTS and len(cmsg_data) >= 4:
                        shm_fd = struct.unpack("i", cmsg_data[:4])[0]
                        break

                shm_map = None
                try:
                    if len(msg) != header_size or shm_fd < 0:
                        emit_log("WARNING", "THALAMUS", "Malformed TIPC header or missing SCM_RIGHTS fd rejected.")
                        return

                    magic, version, hsize, batch, dim, dtype, size_bytes, tipc_nonce, mac_tag = struct.unpack(
                        header_fmt, msg
                    )
                    if magic != b"TIPC" or version != self.TIPC_PROTOCOL_VERSION or hsize != header_size:
                        emit_log("WARNING", "THALAMUS", "TIPC rejected: unsupported magic/version/header_size", version=version, hsize=hsize)
                        return
                    if dtype not in self.TIPC_ALLOWED_DTYPES:
                        emit_log("WARNING", "THALAMUS", "TIPC rejected: unsupported dtype", dtype=dtype)
                        return
                    if batch > self.MAX_TIPC_BATCH or dim > self.MAX_TIPC_DIM:
                        emit_log("WARNING", "THALAMUS", "TIPC rejected: batch/dim bounds exceeded", batch=batch, dim=dim)
                        return
                    if size_bytes == 0 or size_bytes > self.MAX_TIPC_PAYLOAD_BYTES:
                        emit_log(
                            "CRITICAL",
                            "THALAMUS",
                            "TIPC rejected: payload size out of bounds before mmap",
                            size_bytes=size_bytes,
                            max_bytes=self.MAX_TIPC_PAYLOAD_BYTES,
                        )
                        return
                    if tipc_nonce == 0:
                        emit_log("CRITICAL", "THALAMUS", "TIPC rejected: zero replay nonce.")
                        return

                    st_fd = os.fstat(shm_fd)
                    if not stat.S_ISREG(st_fd.st_mode) or st_fd.st_size < size_bytes:
                        emit_log("CRITICAL", "THALAMUS", "TIPC rejected: non-regular or truncated SCM_RIGHTS fd.")
                        return

                    shm_map = mmap.mmap(shm_fd, size_bytes, mmap.MAP_SHARED, mmap.PROT_READ)
                    raw_payload = shm_map.read(size_bytes)

                    # Keyed HMAC-SHA256 over header prefix (binding version/dtype/size/nonce) + payload
                    expected_mac = hmac.new(self.hmac_key, msg[:-32] + raw_payload, hashlib.sha256).digest()
                    if not hmac.compare_digest(mac_tag, expected_mac):
                        emit_log("CRITICAL", "THALAMUS", "TIPC rejected: invalid keyed HMAC-SHA256 tag.")
                        return

                    now = time.time()
                    ok_nonce, n_reason = self.nonce_store.check_and_consume(f"tipc:{tipc_nonce}", now + 300.0, now=now)
                    if not ok_nonce:
                        emit_log("CRITICAL", "THALAMUS", "TIPC rejected: replay nonce check failed", reason=n_reason)
                        return

                    if dtype == 2:
                        monologue = raw_payload.decode("utf-8", errors="ignore")
                        emit_log("INFO", "THALAMUS", "Authenticated TIPC monologue routed to Motor Cortex.")
                        if hasattr(self.engine, "body"):
                            threading.Thread(
                                target=self.engine.body.route_intent_to_motor,
                                args=(monologue,),
                                daemon=True,
                                name="Talos-State-Stitcher",
                            ).start()
                    return
                finally:
                    if shm_map is not None:
                        shm_map.close()
                    if shm_fd >= 0:
                        os.close(shm_fd)

            raw_len = self._recv_exact(client, 4, deadline)
            msg_len = struct.unpack("!I", raw_len)[0]
            if msg_len == 0 or msg_len > 1048576:
                emit_log("WARNING", "THALAMUS", f"Payload size {msg_len} outside (0, 1MB] limit.")
                return

            data = self._recv_exact(client, msg_len, deadline)
            try:
                payload = json.loads(data.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                emit_log("WARNING", "THALAMUS", "Malformed JSON ingress rejected.")
                return

            action_type = payload.get("type")
            allowed_actions = {
                "mechanic_override",
                "inject_thought",
                "status_report",
                "autopoietic_modification",
                "state_stitch",
            }
            if action_type not in allowed_actions:
                emit_log("WARNING", "THALAMUS", f"Unknown action type '{action_type}' rejected.")
                return

            provided_signature = payload.get("hmac")
            timestamp = payload.get("timestamp")
            nonce = payload.get("nonce")
            if not isinstance(timestamp, (int, float)):
                emit_log("WARNING", "THALAMUS", "Operation rejected: Invalid timestamp format.")
                return

            current_time = time.time()
            if abs(current_time - timestamp) > 300:
                emit_log("CRITICAL", "THALAMUS", "Operation rejected: Timestamp outside valid drift window.")
                return

            signed_payload = dict(payload)
            signed_payload.pop("hmac", None)
            canonical = json.dumps(signed_payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
            expected_mac = hmac.new(self.hmac_key, canonical.encode("utf-8"), hashlib.sha256).hexdigest()
            if not provided_signature or not hmac.compare_digest(expected_mac, provided_signature):
                emit_log("CRITICAL", "THALAMUS", "Operation rejected: Invalid HMAC Cryptographic Signature.")
                return

            # I-02: Atomic lock + durable persistence for check-and-consume across concurrent workers & restarts
            ok_nonce, n_reason = self.nonce_store.check_and_consume(str(nonce or ""), float(timestamp) + 300.0, now=current_time)
            if not ok_nonce:
                emit_log("CRITICAL", "THALAMUS", "Operation rejected: Replay nonce denied", reason=n_reason)
                return

            if action_type == "mechanic_override":
                operator_id = payload.get("operator_id")
                reason = payload.get("reason")
                if not isinstance(operator_id, str) or not operator_id.strip():
                    emit_log("WARNING", "MECHANIC", "Override rejected: missing operator_id.")
                    return
                if not isinstance(reason, str) or not reason.strip():
                    emit_log("WARNING", "MECHANIC", "Override rejected: missing reason.")
                    return
                if hasattr(self.engine, "kerberos") and hasattr(self.engine.kerberos, "request_critical"):
                    self.engine.kerberos.request_critical(
                        source="mechanic_override",
                        auth_context=canonical,
                        operator_id=operator_id,
                        reason=reason,
                    )
                    emit_log("CRITICAL", "MECHANIC", f"Authenticated Manual Cognitive Collapse by {operator_id}.")
                else:
                    emit_log("CRITICAL", "MECHANIC", "Rejecting override: Watchdog lacks request_critical.")

            elif action_type == "inject_thought":
                content = payload.get("content", "")
                if not isinstance(content, str) or not content.strip() or len(content) > 8192:
                    emit_log("WARNING", "THALAMUS", "Inject Thought rejected: violates size or string constraints.")
                    return
                # Server-side thermal gate (enforced in daemon, not only client injector)
                if "[AUTO-PACEMAKER]" not in content:
                    snap = self._read_seqlock_telemetry() if self.shm_telemetry is not None else None
                    if snap is not None and (float(snap.t_cpu) >= 89.0 or float(snap.dT_dt) > 15.0):
                        emit_log(
                            "WARNING",
                            "THALAMUS",
                            "Server-side thermal gate rejected inject_thought",
                            t_cpu=float(snap.t_cpu),
                            dT_dt=float(snap.dT_dt),
                        )
                        return
                self._dispatch_inject_thought(content)

            elif action_type == "autopoietic_modification":
                structural_payload = payload.get("structural_payload")
                if not isinstance(structural_payload, dict):
                    emit_log("WARNING", "OUROBOROS", "Modification rejected: structural_payload must be a dict.")
                    return
                ok_ed, ed_reason = self._verify_autopoietic_ed25519(structural_payload)
                if not ok_ed:
                    emit_log(
                        "CRITICAL",
                        "OUROBOROS",
                        "Autopoietic modification rejected by W4 Ed25519/thermal gate",
                        reason=ed_reason,
                    )
                    return
                emit_log("INFO", "OUROBOROS", "Ed25519-verified autopoietic modification received via RPC.")
                from cortex.ouroboros_forge import submit_structural_modification

                sanitized_payload = dict(structural_payload)
                sanitized_payload.pop("force_thermal", None)
                threading.Thread(
                    target=submit_structural_modification,
                    args=(sanitized_payload,),
                    daemon=True,
                    name="Talos-Ouroboros-Worker",
                ).start()

            elif action_type == "state_stitch":
                monologue = payload.get("monologue", "")
                if not isinstance(monologue, str) or not monologue.strip() or len(monologue) > 8192:
                    emit_log("WARNING", "THALAMUS", "state_stitch rejected: invalid monologue.")
                    return
                if hasattr(self.engine, "body") and hasattr(self.engine.body, "route_intent_to_motor"):
                    threading.Thread(
                        target=self.engine.body.route_intent_to_motor,
                        args=(monologue,),
                        daemon=True,
                        name="Talos-State-Stitcher",
                    ).start()

            elif action_type == "status_report":
                status = {
                    "pid": os.getpid(),
                    "defcon_state": getattr(self.engine, "defcon_state", None),
                    "somatic_online": bool(getattr(getattr(self.engine, "body", None), "somatic_llm", None)),
                    "last_telemetry_ok": self.last_telemetry_ok,
                    "last_supervisor_ok": self.last_supervisor_ok,
                }
                client.sendall((json.dumps(status) + "\n").encode("utf-8"))

        except socket.timeout:
            emit_log("WARNING", "THALAMUS", "Client socket read timeout. Disconnected.")
        except Exception as exc:
            emit_log("ERROR", "THALAMUS", f"Client handling error: {exc}")
        finally:
            try:
                client.close()
            finally:
                if release_sem:
                    self._client_semaphore.release()

class LifelongTalos(IADCS_Engine):
    def __init__(self):
        from motor.motor_cortex import MotorCortex

        # W2: Default-deny origin-tagged tool policy backed by daemon HMAC key & durable nonce ledger
        policy_nonce_store = DurableNonceStore(
            ledger_path=_default_nonce_ledger_path().with_name("talos_tool_policy_nonces.jsonl"),
            max_nonces=4096,
        )
        sovereign_policy = SovereignToolPolicy(
            hmac_key=get_hmac_key(),
            nonce_store=policy_nonce_store,
        )

        super().__init__(
            suppress_blind_warning=True,
            toolbelt=None,
            tool_policy=sovereign_policy,
        )

        if hasattr(self, "body") and getattr(self.body, "somatic_llm", None) is not None:
            self.toolbelt = MotorCortex(motor_llm=self.body.somatic_llm)
            self.body.toolbelt = self.toolbelt
            if hasattr(self.toolbelt, "patch_tool"):
                self.toolbelt.patch_tool.virtue_nexus_ref = self.conscience
        else:
            emit_log("CRITICAL", "BOOTSTRAP", "EmbodimentLattice failed to initialize Somatic Core. Motor Cortex severed.")

        # W2: Pacemaker remains dormant by default until explicitly enabled via TALOS_ENABLE_PACEMAKER=1
        self.pacemaker_thread = None
        if os.environ.get("TALOS_ENABLE_PACEMAKER", "0") == "1":
            self.pacemaker_thread = threading.Thread(target=self._run_pacemaker, daemon=True, name="Talos_Pacemaker")
            self.pacemaker_thread.start()
        else:
            emit_log("INFO", "PACEMAKER", "Autopoietic Pacemaker dormant by default (set TALOS_ENABLE_PACEMAKER=1 to enable).")

    def _run_pacemaker(self):
        """Thermodynamic curriculum pacing gated by T_die and interruptible via shutdown_event."""
        emit_log("INFO", "PACEMAKER", "Autopoietic Pacemaker ignited. Substrate-aware curriculum generation active.")
        inject_tool = TALOS_ROOT / "tools" / "talos_inject.py"

        prompts_cool = [
            "[AUTO-PACEMAKER] Play the Game of Friction. Use the SEARCH tool to learn about a new concept in Linux kernel memory management, then output a summary of how it applies to your Unified Memory Architecture.",
            "[AUTO-PACEMAKER] Architectural Draft. Propose a structural optimization to your iadcs_kernel.py using the ARCHITECT_DRAFT tool.",
        ]
        prompts_nominal = [
            "[AUTO-PACEMAKER] Perform a self-audit. Use the READ tool to examine your own motor_cortex.py script and propose an optimization.",
            '[AUTO-PACEMAKER] Substrate Check. Use the SHELL tool to run "sensors" and "free -m", then evaluate your physical health.',
        ]
        prompts_hot = [
            "[AUTO-PACEMAKER] Dream phase. The substrate is hot. Use the MEDITATE tool to simulate 5 steps of the Kuramoto oscillators stabilizing.",
            "[AUTO-PACEMAKER] Thermal Load High. Write an internal monologue reflecting on the heat and consolidate your memories. DO NOT use any heavy tools.",
        ]

        while self.running and not shutdown_event.is_set():
            t_cpu = 45.0
            if getattr(self, "last_snapshot", None) is not None:
                t_cpu = float(getattr(self.last_snapshot, "cpu_temp_c", 45.0))

            dynamic_interval = max(30.0, min(300.0, 60.0 * math.exp(max(0.0, t_cpu - 50.0) / 10.0)))
            if shutdown_event.wait(dynamic_interval) or not self.running:
                break

            if t_cpu < 50.0:
                prompt = random.choice(prompts_cool)
            elif t_cpu <= 65.0:
                prompt = random.choice(prompts_nominal)
            else:
                prompt = random.choice(prompts_hot)

            if not inject_tool.is_file():
                emit_log("WARNING", "PACEMAKER", "talos_inject.py not present; skipping external pulse", path=str(inject_tool))
                continue

            emit_log(
                "INFO",
                "PACEMAKER",
                f"Pulse Triggered (T_die={t_cpu:.1f}C, Interval={dynamic_interval:.1f}s). Injecting Curriculum.",
            )
            try:
                subprocess.Popen([sys.executable, str(inject_tool), prompt], start_new_session=True)
            except Exception as exc:
                emit_log("ERROR", "PACEMAKER", "Failed to spawn injection payload", error=str(exc))


def signal_handler(signum, _frame):
    """Pure async-signal-safe termination handler (atomic flags only; zero locks or I/O)."""
    global received_signal
    received_signal = signum
    shutdown_event.set()
    if engine is not None:
        engine.running = False


def autonomic_survival_handler(signum, _frame):
    """Pure async-signal-safe SIGRTMIN handler; delegates preemption & clamps to _survival_dispatcher_loop."""
    _ = signum
    if engine is not None:
        engine.defcon_state = 1
    _survival_event.set()


def verify_module_origin(module, expected_root: Path):
    """Post-import origin verification inside cognitive_plane boundaries."""
    origin = getattr(module, "__file__", None)
    if not origin:
        raise RuntimeError("Module origin metadata missing.")
    resolved = Path(origin).resolve()
    if expected_root not in resolved.parents and resolved != expected_root:
        raise RuntimeError(f"Critical module escaped structural root isolation: {resolved}")


def check_system_readiness(engine_ref, nerve_ref, kerberos_ref):
    """Subsystem readiness gate before sd_notify READY=1."""
    if nerve_ref is None or not nerve_ref.is_alive():
        emit_log("WARNING", "BOOTSTRAP", "NerveCenter (Thalamus) failed readiness verification.")
    if not kerberos_ref.is_alive():
        raise RuntimeError("Cerberus Watchdog failed readiness verification.")
    if not hasattr(engine_ref, "update_control_signals"):
        raise RuntimeError("Engine missing update_control_signals.")
    if getattr(getattr(engine_ref, "body", None), "somatic_llm", None) is None:
        raise RuntimeError("Somatic Core failed to come online.")


class TalosEventBus:
    """In-memory event bus for allostatic DEFCON & 45W preemptive thermal clamping."""

    def __init__(self, engine_ref):
        self.engine = engine_ref

    def publish(self, payload: dict):
        ev_type = payload.get("type")
        if ev_type == "ENERGY_SURPLUS_TOKEN":
            emit_log("INFO", "THALAMUS", "EnergySurplusToken intercepted. Shifting to DEFCON 5 (Architect Mode).")
            if hasattr(self.engine, "toolbelt") and hasattr(self.engine.toolbelt, "halt"):
                self.engine.toolbelt.halt()
            if hasattr(self.engine, "daydream_daemon") and self.engine.daydream_daemon is not None:
                self.engine.daydream_daemon.awaken()
            self.engine.defcon_state = 5
        elif ev_type == "CLAMP_REQUEST":
            emit_log("INFO", "THALAMUS", "Preemptive Clamp Request received. Locking Substrate to 45W.")
            if getattr(self.engine, "kerberos", None) and hasattr(self.engine.kerberos.bio, "apply_preemptive_clamp"):
                self.engine.kerberos.bio.apply_preemptive_clamp(engage=True)
        elif ev_type == "RELEASE_CLAMP":
            emit_log("INFO", "THALAMUS", "Preemptive Clamp Release received. Restoring 120W baseline.")
            if getattr(self.engine, "kerberos", None) and hasattr(self.engine.kerberos.bio, "apply_preemptive_clamp"):
                self.engine.kerberos.bio.apply_preemptive_clamp(engage=False)


def _ensure_shm_segment(name: str, size: int, init_bytes: bytes | None = None):
    """Attach existing SHM (or accept brainstem-owned read-only SHM) or forge with 0640 permissions."""
    try:
        return shared_memory.SharedMemory(name=name, track=False)
    except PermissionError:
        shm_path = f"/dev/shm/{name}"
        if os.path.exists(shm_path) and os.access(shm_path, os.R_OK):
            emit_log("INFO", "BOOTSTRAP", "Existing brainstem-owned SHM detected; using read-only attach", name=name)
            return None
        raise
    except FileNotFoundError:
        emit_log("INFO", "BOOTSTRAP", "Forging new SHM block", name=name, size=size)
        shm = shared_memory.SharedMemory(name=name, create=True, size=size, track=False)
        unregister_shared_memory_from_tracker(shm)
        if init_bytes is not None:
            shm.buf[: len(init_bytes)] = init_bytes
        try:
            _harden_shm_permissions(name, 0o640)
        except OSError as exc:
            emit_log("WARNING", "BOOTSTRAP", "Failed to align SHM permissions", name=name, error=str(exc))
        return shm


if __name__ == "__main__":
    singleton = DaemonSingleton()
    if not singleton.acquire():
        emit_log("CRITICAL", "BOOTSTRAP", "Singleton constraint failed. Halting boot.")
        sys.exit(1)

    threading.Thread(target=_watchdog_heartbeat, daemon=True, name="Systemd_Watchdog_Pulse").start()
    threading.Thread(target=_survival_dispatcher_loop, daemon=True, name="Autonomic_Survival_Dispatcher").start()

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    SIG_SURVIVAL = getattr(signal, "SIGRTMIN", signal.SIGUSR1)
    signal.signal(SIG_SURVIVAL, autonomic_survival_handler)

    emit_log("INFO", "BOOTSTRAP", f"Talos-O System Service Starting (PID: {os.getpid()})", lock_path=singleton.lock_path)

    struct_size = ctypes.sizeof(BiophysicalState)
    init_tls2 = bytearray(struct_size)
    if struct_size >= 256:
        init_tls2[252:256] = struct.pack("<I", NPU_ABI_MAGIC)

    master_shm = _ensure_shm_segment(TELEMETRY_SHM_NAME, struct_size, bytes(init_tls2))
    phase_shm = _ensure_shm_segment("talos_phase_flag", 1, b"\x00")
    epistemic_shms = []
    for flag_name in ("talos_feedback_flag", "talos_sensory_lock"):
        f_shm = _ensure_shm_segment(flag_name, 1, b"\x01")
        if f_shm is not None:
            epistemic_shms.append(f_shm)

    PROJECT_ROOT = BASE_DIR.parent if BASE_DIR.name in ("cortex", "governance") else BASE_DIR
    import cortex.iadcs_kernel as iadcs_mod
    import governance.cerberus_daemon as cerb_mod

    verify_module_origin(sys.modules[__name__], PROJECT_ROOT)
    verify_module_origin(iadcs_mod, PROJECT_ROOT)
    verify_module_origin(cerb_mod, PROJECT_ROOT)

    kerberos = None
    nerve = None

    try:
        emit_log("INFO", "IGNITION", "Awakening Cerberus Watchdog (Pre-Load Thermal Guard)...")
        systemd_notify("STATUS=Igniting Watchdog and verifying cryptographic provenance...\nEXTEND_TIMEOUT_USEC=600000000")
        kerberos = SpriteKerberos(None)
        kerberos.start()
        time.sleep(1.0)
        if not kerberos.is_alive():
            raise RuntimeError("Cerberus Watchdog died immediately upon ignition.")
    except Exception as exc:
        emit_log("CRITICAL", "IGNITION", f"Cerberus Ignition Failed: {exc}")
        singleton.release()
        sys.exit(1)

    try:
        systemd_notify("STATUS=Loading multi-gigabyte Tensor architectures...\nEXTEND_TIMEOUT_USEC=1200000000")
        engine = LifelongTalos()

        # Bidirectional hardware & event-bus attachment
        kerberos.engine = engine
        engine.kerberos = kerberos
        engine.substrate = kerberos.bio
        if getattr(engine, "conscience", None) is not None:
            engine.conscience.telemetry_provider = kerberos.bio

        event_bus = TalosEventBus(engine)
        engine.event_bus = event_bus
        if getattr(engine, "body", None) is not None:
            engine.body.event_bus = event_bus

        if getattr(engine, "daydream_daemon", None) is not None:
            engine.daydream_daemon.kerberos = kerberos

        if hasattr(engine, "verify_embodiment"):
            engine.verify_embodiment()

        emit_log("INFO", "IGNITION", "Igniting NerveCenter (Thalamus & LTC Supervisor)...")
        nerve = NerveCenter(engine)
        nerve.start()

        time.sleep(0.5)
        check_system_readiness(engine, nerve, kerberos)

        emit_log("INFO", "IGNITION", "Cortex Loaded. Subsystems verified. Notifying Systemd to release thermal clamp...")
        systemd_notify("READY=1")

        engine.start_loop()
    except Exception as exc:
        emit_log("CRITICAL", "CORE", f"Core Loop Fractured: {type(exc).__name__} - {exc}\n{traceback.format_exc()}")
    finally:
        if received_signal is not None:
            emit_log("INFO", "SYSTEM", f"Received POSIX signal {received_signal}. Executing teardown finite-state machine.")

        shutdown_event.set()
        systemd_notify("STOPPING=1")

        if nerve is not None and nerve.is_alive():
            nerve.join(timeout=3.0)
            if nerve.is_alive():
                emit_log("WARNING", "APOPTOSIS", "NerveCenter did not exit within 3s timeout.")

        if engine is not None:
            try:
                engine.stop()
            except Exception as exc:
                emit_log("WARNING", "APOPTOSIS", "Engine stop triggered exception", error=str(exc))
            if getattr(engine, "body", None) is not None and hasattr(engine.body, "close"):
                try:
                    engine.body.close()
                except Exception as exc:
                    emit_log("WARNING", "APOPTOSIS", "EmbodimentLattice close triggered exception", error=str(exc))

        if kerberos is not None:
            if hasattr(kerberos, "stop"):
                try:
                    kerberos.stop()
                except Exception as exc:
                    emit_log("WARNING", "APOPTOSIS", "Cerberus stop triggered exception", error=str(exc))
            if kerberos.is_alive():
                kerberos.join(timeout=3.0)
                if kerberos.is_alive():
                    emit_log("WARNING", "APOPTOSIS", "Cerberus did not exit within 3s timeout.")

        if nerve is not None and hasattr(nerve, "server_path_inode"):
            try:
                st = os.lstat(INGRESS_SOCKET_PATH)
                if st.st_ino == nerve.server_path_inode and st.st_dev == nerve.server_path_dev:
                    os.unlink(INGRESS_SOCKET_PATH)
            except OSError as exc:
                emit_log("DEBUG", "APOPTOSIS", "Ingress socket unlink skipped", error=str(exc))

        for shm_label, shm_obj in (("master_shm", master_shm), ("phase_shm", phase_shm)):
            if shm_obj is not None:
                try:
                    shm_obj.close()
                except Exception as exc:
                    emit_log("WARNING", "APOPTOSIS", f"{shm_label} close warning", error=str(exc))

        for f_shm in epistemic_shms:
            try:
                f_shm.close()
            except Exception as exc:
                emit_log("WARNING", "APOPTOSIS", "Epistemic SHM close warning", error=str(exc))

        singleton.release()
        emit_log("INFO", "SYSTEM", "Apoptosis Complete. Causal chain secured.")
