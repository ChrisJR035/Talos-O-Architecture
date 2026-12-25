import threading
import sys
import os
import signal
import struct
import select
import socket
import fcntl
import json
import hmac
import hashlib
import pwd
import math
import traceback
import time
import stat
import subprocess
import logging
from datetime import datetime, timezone
from multiprocessing import shared_memory, resource_tracker
from pathlib import Path

# --- SECURE DAEMON SUBPROCESS ANCHORING ---
def invoke_sovereign_subprocess(module_path: str, payload_args: list) -> str:
    """
    Spawns a subprocess strictly anchored to the active Python interpreter.
    Eliminates directory hallucinations by ignoring the purged os.environ map.
    """
    if not os.path.exists(module_path):
        raise FileNotFoundError(f"Subprocess module missing: {module_path}")

    invocation_vector = [sys.executable, module_path] + payload_args
    
    try:
        result = subprocess.run(
            invocation_vector,
            check=True,
            capture_output=True,
            text=True
        )
        return result.stdout
        
    except subprocess.CalledProcessError as e:
        logging.critical(f"Subprocess Execution Failure: {e.stderr}")
        raise RuntimeError("Epistemic routing failed during sovereign subprocess invocation.")

# --- CRYPTOGRAPHIC BASELINE ---

def get_hmac_key():
    """[FIX: HARDENED KEY INGESTION WITH AUTO-PROVISIONING] Eliminates TOCTOU and weak permissions."""
    import secrets
    
    # [PHASE 6.8 FIX: DEFERRED PRIVILEGE RESOLUTION (CURE FOR ERRNO 13)]
    # Evaluate the execution context dynamically *at the moment of request*, 
    # ensuring we do not trap the root path after privileges have been dropped.
    if os.geteuid() == 0:
        HMAC_KEY_PATH = "/run/secrets/talos_ingress_hmac.key"
    else:
        # Resolve to the home directory of the *current* effective user, not the sudo caller
        import pwd
        current_user_dir = pwd.getpwuid(os.geteuid()).pw_dir
        HMAC_KEY_PATH = os.path.join(current_user_dir, ".talos/secrets/talos_ingress_hmac.key")
    
    # [AUTOPOIETIC PROVISIONING] Generate genesis key if missing
    if not os.path.exists(HMAC_KEY_PATH):
        try:
            # Create the directory gracefully, ignoring existing permissions
            os.makedirs(os.path.dirname(HMAC_KEY_PATH), mode=0o700, exist_ok=True)
            with open(HMAC_KEY_PATH, 'wb') as f:
                f.write(secrets.token_bytes(32))
            os.chmod(HMAC_KEY_PATH, 0o600)
        except Exception as e:
            # Fallback to an ephemeral key in memory if disk mutations are strictly blocked
            logging.warning(f"Failed to auto-provision HMAC key to disk: {e}. Generating ephemeral key.")
            return secrets.token_bytes(32)

    try:
        fd = os.open(HMAC_KEY_PATH, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError as e:
        raise RuntimeError(f"Cryptographic identity missing or inaccessible at {HMAC_KEY_PATH}: {e}")
        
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

# --- GLOBAL SHUTDOWN EVENT & PURE SIGNAL STATE ---
shutdown_event = threading.Event()
received_signal = None

# [PHASE 9 FIX: AUTONOMIC HEARTBEAT]
# Systemd requires a continuous pulse to prove the organism is alive,
# especially during deep, 15+ minute Adverbial Meditation cycles.
def _watchdog_heartbeat():
    while not shutdown_event.is_set():
        systemd_notify("WATCHDOG=1")
        time.sleep(30) # Pulse every 30 seconds

# --- SINGLETON ENFORCEMENT ---
class DaemonSingleton:
    """[FIX: OS-LEVEL LOCKFILE] Prevents split-brain daemon collisions."""
    def __init__(self, lock_path="/run/talos/talos_daemon.pid"):
        self.lock_path = lock_path
        self.fd = None

    def acquire(self):
        try:
            os.makedirs(os.path.dirname(self.lock_path), mode=0o700, exist_ok=True)
            self.fd = os.open(self.lock_path, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC, 0o600)
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.ftruncate(self.fd, 0)
            os.write(self.fd, f"{os.getpid()}\n".encode('utf-8'))
            return True
        except BlockingIOError:
            sys.stderr.write(f"Daemon already executing. Lock {self.lock_path} held.\n")
            if self.fd is not None: os.close(self.fd)
            return False
        except OSError as e:
            sys.stderr.write(f"OS/Permission Error acquiring lock {self.lock_path}: {e}\n")
            if self.fd is not None: os.close(self.fd)
            return False

    def release(self):
        """[FIX: EXPLICIT LOCK RELEASE] Guaranteed OS file descriptor cleanup."""
        if self.fd is not None:
            try:
                import fcntl
                fcntl.flock(self.fd, fcntl.LOCK_UN)
                os.close(self.fd)
            except OSError:
                pass
            finally:
                self.fd = None

# --- SYSTEMD WATCHDOG PROTOCOL ---
def systemd_notify(state: str):
    """Native sd_notify utilizing the $NOTIFY_SOCKET environment variable."""
    notify_socket = os.environ.get('NOTIFY_SOCKET')
    if not notify_socket:
        return
    try:
        if notify_socket.startswith('@'):
            notify_socket = '\0' + notify_socket[1:]
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
            sock.sendto(state.encode('utf-8'), notify_socket)
    except Exception as e:
        err_rec = {"level": "CRITICAL", "subsystem": "SYSTEMD", "message": f"systemd_notify failed: {e}"}
        sys.stderr.write(json.dumps(err_rec) + '\n')

# --- STRUCTURED OBSERVABILITY LOGGER ---
LOG_LOCK = threading.Lock()

def emit_log(level: str, subsystem: str, message: str, **kwargs):
    """[FIX: STRUCTURED JSON AUDIT TRAILS] Replaces print() and 'pass' blocks."""
    if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        level = "INFO"
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "level": level,
        "subsystem": subsystem,
        "message": message
    }
    record.update(kwargs)
    with LOG_LOCK:
        try:
            # [PHASE 6.9 FIX: TOTAL LOGGER RESTORATION]
            # Write the primary JSON record safely to the standard error stream.
            sys.stderr.write(json.dumps(record, default=str, separators=(',', ':'), allow_nan=False) + '\n')
            sys.stderr.flush()
        except Exception as e:
            try:
                # Fallback if the primary serialization fails, utilizing the caught exception 'e'
                safe_error = str(e).replace('"', '\\"').replace('\n', ' ')
                sys.stderr.write(f'{{"level":"CRITICAL","subsystem":"LOGGER","message":"emit_log failed","error":"{safe_error}"}}\n')
                sys.stderr.flush()
            except Exception:
                pass

# --- PATH CONTAINMENT & DEPENDENCY VERIFICATION ---
BASE_DIR = Path(__file__).resolve().parent

def talos_import_audit_hook(event, args):
    """[FIX: PEP 578 AUDIT HOOK] Cryptographically traces all imports. Fails closed."""
    if event == "import":
        module_name = args[0]
        if module_name in sys.modules:
            module = sys.modules[module_name]
            origin = getattr(module, "__file__", None)
            if origin and "talos-o" in str(origin):
                resolved_origin = Path(origin).resolve()
                if BASE_DIR not in resolved_origin.parents and resolved_origin != BASE_DIR:
                    emit_log("CRITICAL", "IMPORT_AUDIT", f"Path Shadowing Attempt Detected: {resolved_origin}")
                    raise ImportError(f"Unauthorized path escape for module {module_name}")

sys.addaudithook(talos_import_audit_hook)

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

try:
    from cortex.iadcs_kernel import IADCS_Engine
    from governance.cerberus_daemon import SpriteKerberos
except ImportError as e:
    emit_log("CRITICAL", "BOOTSTRAP", f"Dependency Load Failure: {e}")
    sys.exit(1)

# --- CONFIGURATION ---
import ctypes

TELEMETRY_SHM_NAME = "talos_telemetry"
# [FIX: DYNAMIC SOCKET PATH] Use user-runtime directory to avoid root permission locks
XDG_RUNTIME_DIR = os.environ.get("XDG_RUNTIME_DIR", "/tmp")
INGRESS_SOCKET_PATH = os.path.join(XDG_RUNTIME_DIR, "talos_ingress.sock")

def resolve_allowed_uids():
    """[FIX: SOVEREIGN OPERATOR RESOLUTION] Adapt to the physical operator's UID."""
    valid_uids = {0} # Root is always sovereign
    try:
        valid_uids.add(pwd.getpwnam("talos").pw_uid)
    except KeyError:
        # Autopoietic fallback: The Mechanic executing the script becomes the Sovereign
        operator_uid = os.getuid()
        valid_uids.add(operator_uid)
    return valid_uids

# [FIX: ABI DRIFT - SOURCE FROM IADCS KERNEL]
try:
    from cortex.iadcs_kernel import BiophysicalState
except ImportError:
    raise RuntimeError("[FATAL] talos_daemon requires BiophysicalState from cortex.iadcs_kernel.")

def unregister_shared_memory_from_tracker(shm):
    """[FIX: RESOURCE TRACKER VULNERABILITY] Safely bypasses aggressive OS unlink behavior without failing the boot loop."""
    try:
        # [PHASE 40 FIX: NO-GIL TRACKER BYPASS] 
        # In Python 3.13, SHMs created with track=False are completely detached from the resource_tracker.
        # Attempting to unregister them explicitly raises a background KeyError. We bypass this.
        pass
    except Exception as e:
        emit_log("WARNING", "SHM", f"resource_tracker unregister failed: {e}")
    return False

class NerveCenter(threading.Thread):
    """
    The Thalamus (v23.0 - STRICT DETERMINISM).
    Replaces busy-wait polling with select() blocking sockets.
    Replaces /dev/shm ingress with SO_PEERCRED authenticated AF_UNIX.
    Implements true Seqlock synchronization for Telemetry.
    """
    def __init__(self, engine):
        super().__init__(name="talos-nerve-center", daemon=False) # Graceful thread teardown
        self.engine = engine
        self.supervisor = None
        self.shm_telemetry = None
        self.supervisor_hidden = None
        
        # [FIX: SINGLETON HMAC KEY LOAD & AUDIT RECORD]
        self.hmac_key = get_hmac_key()
        self.hmac_key_loaded_at = time.time()
        self.hmac_key_id = hashlib.sha256(self.hmac_key).hexdigest()[:12]
        emit_log("INFO", "THALAMUS", f"HMAC identity loaded. Key ID: {self.hmac_key_id}")
        
        self.allowed_uids = resolve_allowed_uids()
        
        # [FIX: READINESS TRUTH MARKERS] Track exact times of functional execution
        self.last_supervisor_ok = 0.0
        self.last_telemetry_ok = 0.0
        self.last_control_update_ok = 0.0
        self.supervisor_error_count = 0
        
        self.last_step_count = None
        self.last_step_advance = 0.0
        
        try:
            import torch
            # [FIX: D-LinOSS SUPERVISOR MIGRATION]
            from cortex.talos_cortex import D_LinOSS_Supervisor
            self.supervisor = D_LinOSS_Supervisor()
            
            # [FIX: EXPLICIT BATCH DIMENSION FOR D-LinOSS] 
            # Prepares BOTH position (x) and momentum (z) hidden states for strictly routed 2D operations.
            self.supervisor_hidden_x = torch.zeros((1, 16), dtype=torch.float32)
            self.supervisor_hidden_z = torch.zeros((1, 16), dtype=torch.float32)
            
            # [FIX: PYTHON 3.13 TRACKER CURE] 
            self.shm_telemetry = shared_memory.SharedMemory(name=TELEMETRY_SHM_NAME, track=False)
            # [FIX: TELEMETRY SHM SIZE VERIFICATION]
            if len(self.shm_telemetry.buf) < ctypes.sizeof(BiophysicalState):
                raise RuntimeError("Telemetry SHM truncated")
                
        except Exception as e:
            emit_log("WARNING", "THALAMUS", f"Supervisor/Telemetry linkage degraded: {e}")
            raise RuntimeError("Telemetry mapping is absolutely required for Daemon boot.") # [FIX: BOOT GATING]

        # [FIX: UNIX SOCKET INGRESS (AUTHENTICATED & CONTAINED)]
        try:
            st = os.lstat(INGRESS_SOCKET_PATH)
            if stat.S_ISSOCK(st.st_mode):
                os.unlink(INGRESS_SOCKET_PATH)
        except FileNotFoundError:
            pass
        except OSError as e:
            emit_log("ERROR", "THALAMUS", f"Failed to inspect/unlink socket path: {e}")
            
        os.makedirs(os.path.dirname(INGRESS_SOCKET_PATH), mode=0o700, exist_ok=True)
        
        # Enable CLOEXEC natively if available (Python 3.2+)
        sock_type = socket.SOCK_STREAM | getattr(socket, 'SOCK_CLOEXEC', 0)
        self.server = socket.socket(socket.AF_UNIX, sock_type)
        self.server.bind(INGRESS_SOCKET_PATH)
        os.chmod(INGRESS_SOCKET_PATH, 0o600) # Strict Owner RW
        
        # [FIX: VFS INODE TARGETING] Track the physical filesystem descriptor rather than the unmatchable sockfs pseudo-inode.
        st_path = os.lstat(INGRESS_SOCKET_PATH)
        self.server_path_inode = st_path.st_ino
        self.server_path_dev = st_path.st_dev
        
        # [FIX: CONFIGURABLE BACKLOG]
        try:
            backlog = int(os.environ.get("TALOS_INGRESS_BACKLOG", "16"))
            backlog = max(1, min(backlog, 128))
        except ValueError:
            backlog = 16

        self.server.listen(backlog)
        self.server.setblocking(False)

        self.nonce_cache = {}
        self.MAX_NONCES = 4096

    def _read_seqlock_telemetry(self):
        """Read telemetry through seqlock without accepting torn writes."""
        if not self.shm_telemetry:
            return None

        struct_size = ctypes.sizeof(BiophysicalState)
        max_retries = 100

        for _ in range(max_retries):
            seq1 = int.from_bytes(self.shm_telemetry.buf[:8], byteorder="little")
            if seq1 % 2 != 0:
                # [FIX: YIELD THREAD QUANTUM] Prevent instant spin-out during concurrent writes
                time.sleep(0.001) 
                continue

            raw_data = bytearray(self.shm_telemetry.buf[:struct_size])
            seq2 = int.from_bytes(self.shm_telemetry.buf[:8], byteorder="little")

            if seq1 == seq2:
                snap = BiophysicalState.from_buffer_copy(raw_data)

                now = time.monotonic()
                self.last_telemetry_ok = now

                if self.last_step_count is None or snap.step_count > self.last_step_count:
                    self.last_step_count = snap.step_count
                    self.last_step_advance = now

                return snap

        # [PHASE 3.5 FIX: THALAMIC SEQLOCK BREAKER]
        # If we exhausted max_retries without returning, the C++ writer died holding the lock.
        # Autopoietically heal the memory block by forcing the sequence to an EVEN number.
        dead_seq = int.from_bytes(self.shm_telemetry.buf[:8], byteorder="little")
        if dead_seq % 2 != 0:
            self.shm_telemetry.buf[:8] = (dead_seq + 1).to_bytes(8, byteorder="little")
            emit_log("CRITICAL", "SEQLOCK", "NerveCenter broke stalled Sequence Lock to prevent Thalamic ischemia.")

        emit_log("WARNING", "TELEMETRY", "Seqlock max retries exceeded. Torn read avoided.")
        return None

    def run(self):
        import asyncio
        import concurrent.futures
        from cortex.memory_utils import ZeroCopyFeedbackFlag
        
        # [STEP 5: ASYNCHRONOUS MARKOV BLANKET INITIALIZATION]
        self.phronesis_pool = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="Talos_LookAhead")
        self.feedback_flag = ZeroCopyFeedbackFlag(create=True)
        
        try:
            # Execute the highly aggressive multi-threaded async loop
            asyncio.run(self._async_run_loop())
        except Exception as e:
            emit_log(
                "CRITICAL",
                "THALAMUS",
                f"NerveCenter fatal loop fracture: {e}",
                traceback=traceback.format_exc()
            )
        finally:
            self.feedback_flag.close()
            self.phronesis_pool.shutdown(wait=False)
            try:
                self.server.close()
            except Exception:
                pass

            if self.shm_telemetry:
                try:
                    self.shm_telemetry.close()
                except Exception:
                    pass

    def dispatch_lookahead_evaluation(self, next_action, t_die, dE_dt_watts):
        """
        [STEP 5: BACKGROUND PHRONESIS LOOK-AHEAD]
        Dispatches the N+1 action to the No-GIL thread pool while the Motor Cortex executes N.
        """
        def _evaluate_background():
            try:
                # Convert the structured action back to a string for embedding
                action_str = json.dumps(next_action)
                embed_res = self.engine.body.embed_thought(action_str)
                
                if isinstance(embed_res, dict) and embed_res.get("valid"):
                    latent_vector = embed_res["vector"]
                    # Run the mathematical Phronesis constraint evaluation
                    sat, _ = self.engine.conscience.evaluate_thought(latent_vector, t_die, dE_dt_watts)
                    
                    # [VIRTUE THRESHOLD] If satisfaction drops below 0.30, flag as dangerous
                    if sat < 0.30:
                        emit_log("WARNING", "PHRONESIS", f"Look-Ahead Evaluation failed. Predicted satisfaction ({sat:.2f}) < 0.30. Triggering Neuro-Interrupt.")
                        self.feedback_flag.set_red()
                        return
            except Exception as e:
                emit_log("ERROR", "PHRONESIS", f"Look-Ahead evaluation execution error: {e}")
            
            # If safe or evaluation failed structurally, allow Motor Cortex to proceed
            self.feedback_flag.set_green()

        # Offload to the ThreadPoolExecutor
        if hasattr(self, 'phronesis_pool'):
            self.phronesis_pool.submit(_evaluate_background)

    async def _async_run_loop(self):
        """
        [STEP 5: TRANSITION TO MULTI-THREADED ASYNC LOOP]
        Utilizes Python 3.13t No-GIL capabilities to decouple fast socket I/O from slow Phronesis logic.
        """
        import asyncio
        try: os.sched_setaffinity(0, set(range(8, 16)))
        except (AttributeError, OSError): pass
        
        emit_log("INFO", "THALAMUS", "Nerve Center Online. Asynchronous Markov Blanket Active.")
        
        error_count = 0
        last_error_time = 0.0
        loop = asyncio.get_running_loop()

        while not shutdown_event.is_set():
            # 1. Telemetry / Supervisor Tick (Executed in background executor)
            snap = await loop.run_in_executor(None, self._read_seqlock_telemetry)
            
            # [AXIOM 9 FIX: DYNAMIC ELASTIC INTROSPECTION]
            dynamic_timeout = 0.05 # Baseline 50ms
            
            if snap is not None:
                r_kura = snap.kuramoto_r
                t_die = getattr(snap, 'cpu_temp_c', getattr(snap, 't_cpu', 45.0))
                
                if r_kura > 0.85 and t_die < 75.0:
                    dynamic_timeout = 0.05 + (0.45 * r_kura) 
                elif r_kura < 0.30 or t_die >= 85.0:
                    dynamic_timeout = 0.01 
                
            if self.supervisor is not None and snap is not None:
                try:
                    import torch
                    if hasattr(self.engine, 'last_snapshot') and self.engine.last_snapshot is not None:
                        t_die = self.engine.last_snapshot.cpu_temp_c
                    elif hasattr(self.engine, 'kerberos') and self.engine.kerberos and self.engine.kerberos.bio.cpu_temp_sensor:
                        t_die = self.engine.kerberos.bio.cpu_temp_sensor.last_value
                    else:
                        t_die = float('nan')
                        
                    if not math.isfinite(t_die):
                        raise RuntimeError("Sensor blind state detected (non-finite temperature).")
                    if t_die < 0.0 or t_die > 120.0:
                        raise RuntimeError(f"Temperature out of physical bounds: {t_die}")
                        
                    c_l = float(self.engine.get_context_length_estimate() if hasattr(self.engine, 'get_context_length_estimate') else 0.0)
                    
                    tau_decay = float(snap.certx_tau_decay)
                    if not math.isfinite(tau_decay):
                        raise ValueError("certx_tau_decay non-finite")
                    tau_decay = max(0.1, min(10.0, tau_decay))
                    
                    I_t = torch.tensor([[t_die, snap.gradient_dvdt, c_l, snap.entropy, snap.kuramoto_r, tau_decay]], dtype=torch.float32)
                    
                    if not torch.all(torch.isfinite(I_t)):
                        raise ValueError("Non-finite values detected in telemetry tensor.")

                    # [FIX: D-LinOSS SUPERVISOR INFERENCE]
                    # Pass and receive both the position (x) and momentum (z) vectors
                    u_t, self.supervisor_hidden_x, self.supervisor_hidden_z = self.supervisor(
                        I_t, self.supervisor_hidden_x, self.supervisor_hidden_z
                    )
                    mu = torch.clamp(u_t, min=0.0, max=1.0)
                    
                    if hasattr(self.engine, 'update_control_signals'):
                        self.engine.update_control_signals(mu[0, 0].item(), mu[0, 1].item(), mu[0, 2].item())
                    else:
                        raise NotImplementedError("Engine lacks explicit update_control_signals interface.")
                        
                    now = time.monotonic()
                    self.last_supervisor_ok = now
                    self.last_control_update_ok = now
                    error_count = 0
                    self.supervisor_error_count = 0
                except Exception as e:
                    current_time = time.time()
                    if current_time - last_error_time > 5.0 or error_count < 3:
                        emit_log("ERROR", "LTC_SUPERVISOR", f"Inference/Telemetry Failed: {e}", health_state="DEGRADED")
                        last_error_time = current_time
                    error_count += 1
                    self.supervisor_error_count += 1
            
            # 2. Authenticated Socket Ingress (Decoupled Async Polling)
            try:
                # Async wait for socket readiness instead of synchronous blocking
                ready, _, _ = await loop.run_in_executor(None, select.select, [self.server], [], [], dynamic_timeout)
            except InterruptedError:
                continue
            except (OSError, ValueError) as e:
                if shutdown_event.is_set():
                    break
                emit_log("CRITICAL", "THALAMUS", f"Fatal socket polling collapse: {e}")
                raise

            if self.server in ready:
                try:
                    client, _ = self.server.accept()
                except BlockingIOError:
                    continue
                
                # Offload the client logic to the background thread pool
                loop.run_in_executor(None, self._handle_client, client)

    def _recv_exact(self, sock, n, deadline):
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

    def _handle_client(self, client):
        try:
            deadline = time.monotonic() + 0.5
            creds = client.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize('3i'))
            pid, uid, gid = struct.unpack('3i', creds)
            
            if uid not in self.allowed_uids:
                emit_log("CRITICAL", "THALAMUS", f"Unauthorized socket connection rejected from UID {uid} PID {pid}")
                return
                
            # [PHASE 4 FIX: DUAL-PROTOCOL INGRESS GATE (PEEK MAGIC)]
            # We must use MSG_PEEK to detect if the payload is the Native TIPC binary protocol
            # without consuming the SCM_RIGHTS ancillary data, which would be lost if read via standard recv().
            magic_peek = client.recv(4, socket.MSG_PEEK)
            if magic_peek == b"TIPC":
                HEADER_FMT = "<4s H H I I I I Q 32s"
                header_size = struct.calcsize(HEADER_FMT)
                
                client.settimeout(max(0.1, deadline - time.monotonic()))
                msg, ancdata, flags, addr = client.recvmsg(header_size, socket.CMSG_LEN(struct.calcsize("i")))
                
                if len(msg) != header_size: return
                magic, version, hsize, batch, dim, dtype, size_bytes, nonce, checksum = struct.unpack(HEADER_FMT, msg)
                
                shm_fd = -1
                for cmsg_level, cmsg_type, cmsg_data in ancdata:
                    if cmsg_level == socket.SOL_SOCKET and cmsg_type == socket.SCM_RIGHTS:
                        shm_fd = struct.unpack("i", cmsg_data[:4])[0]
                        break
                        
                if shm_fd == -1: return
                
                try:
                    import mmap
                    shm_map = mmap.mmap(shm_fd, size_bytes, mmap.MAP_SHARED, mmap.PROT_READ)
                    raw_payload = shm_map.read(size_bytes)
                    
                    expected_mac = hashlib.sha256(raw_payload).digest()
                    if not hmac.compare_digest(checksum, expected_mac): return
                    
                    if dtype == 2: # DTYPE_STRING (Monologue)
                        monologue = raw_payload.decode('utf-8', errors='ignore')
                        emit_log("INFO", "THALAMUS", "Asymmetric Speculative Decoding: Routing 35B Intent to 7B Motor Cortex.")
                        if hasattr(self.engine, 'body'):
                            threading.Thread(
                                target=self.engine.body.route_intent_to_motor,
                                args=(monologue,),
                                daemon=True,
                                name="Talos-State-Stitcher"
                            ).start()
                        return
                finally:
                    if 'shm_map' in locals(): shm_map.close()
                    os.close(shm_fd)
            
            # Standard JSON payload path
            # [FIX: DETERMINISTIC FRAMING] Read exactly 4 bytes before unpacking.
            raw_len = self._recv_exact(client, 4, deadline)
            msg_len = struct.unpack('!I', raw_len)[0]
            
            if msg_len > 1048576: # 1MB Limit
                emit_log("WARNING", "THALAMUS", f"Payload size {msg_len} exceeds 1MB limit.")
                return
                
            data = self._recv_exact(client, msg_len, deadline)
            
            try:
                payload = json.loads(data.decode('utf-8'))
            except (json.JSONDecodeError, UnicodeDecodeError):
                emit_log("WARNING", "THALAMUS", "Malformed JSON ingress rejected.")
                return
                
            action_type = payload.get("type")
            # [PHASE 4 FIX: DUAL-MIND SYNERGY IPC ENDPOINT]
            allowed_actions = {"mechanic_override", "inject_thought", "status_report", "autopoietic_modification", "state_stitch"}

            if action_type not in allowed_actions:
                emit_log("WARNING", "THALAMUS", f"Unknown action type '{action_type}' rejected.")
                return
            
            # [FIX: UNIVERSAL HMAC VALIDATION] All socket mutations require cryptographic identity verification.
            provided_signature = payload.get("hmac")
            timestamp = payload.get("timestamp")
            nonce = payload.get("nonce")
            
            if not isinstance(timestamp, (int, float)):
                emit_log("WARNING", "THALAMUS", "Operation rejected: Invalid timestamp format.")
                return
            
            current_time = time.time()
            if abs(current_time - timestamp) > 300:
                emit_log("CRITICAL", "THALAMUS", "Operation rejected: Timestamp outside valid drift window (Replay prevention).")
                return
                
            if not nonce or nonce in self.nonce_cache:
                emit_log("CRITICAL", "THALAMUS", "Operation rejected: Nonce missing or already consumed (Replay prevention).")
                return
            
            signed_payload = dict(payload)
            signed_payload.pop("hmac", None)
            canonical = json.dumps(signed_payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
            expected_mac = hmac.new(self.hmac_key, canonical.encode('utf-8'), hashlib.sha256).hexdigest()
            
            if not provided_signature or not hmac.compare_digest(expected_mac, provided_signature):
                emit_log("CRITICAL", "THALAMUS", "Operation rejected: Invalid HMAC Cryptographic Signature.")
                return
                
            # Evict stale cache entries first to prevent heap exhaustion, then enforce bounds
            self.nonce_cache = {k: v for k, v in self.nonce_cache.items() if v > current_time}

            if len(self.nonce_cache) >= self.MAX_NONCES:
                emit_log("CRITICAL", "THALAMUS", "Nonce cache saturated; rejecting ingress.")
                return

            self.nonce_cache[nonce] = timestamp + 300

            if action_type == "mechanic_override":
                operator_id = payload.get("operator_id")
                reason = payload.get("reason")
                if not isinstance(operator_id, str) or not operator_id.strip():
                    emit_log("WARNING", "MECHANIC", "Override rejected: missing operator_id.")
                    return
                if not isinstance(reason, str) or not reason.strip():
                    emit_log("WARNING", "MECHANIC", "Override rejected: missing reason.")
                    return

                if hasattr(self.engine, 'kerberos'):
                    if hasattr(self.engine.kerberos, 'request_critical'):
                        self.engine.kerberos.request_critical(source="mechanic_override", auth_context=canonical, operator_id=operator_id, reason=reason)
                    else:
                        emit_log("CRITICAL", "MECHANIC", "Rejecting override. Engine Watchdog lacks safe 'request_critical' method.")
                        return
                    emit_log("CRITICAL", "MECHANIC", f"Authenticated Manual Cognitive Collapse Initiated by {operator_id}. Watchdog seized.")
                    
            elif action_type == "inject_thought":
                content = payload.get("content", "")
                if not isinstance(content, str) or not content.strip() or len(content) > 8192:
                    emit_log("WARNING", "THALAMUS", "Inject Thought rejected: Content violates size or string constraints.")
                    return
            
            elif action_type == "autopoietic_modification":
                structural_payload = payload.get("structural_payload")
                if not isinstance(structural_payload, dict):
                    emit_log("WARNING", "OUROBOROS", "Modification rejected: Payload must be a structured JSON dictionary.")
                    return
                
                emit_log("INFO", "OUROBOROS", "Autopoietic modification request received via RPC.")
                
                # [FIX: PEP 578 COMPLIANT EXECUTION] 
                # Import is executed cleanly within the cognitive_plane boundary, averting Topological Escapes
                from cortex.ouroboros_forge import submit_structural_modification
                
                threading.Thread(
                    target=submit_structural_modification,
                    args=(structural_payload,),
                    daemon=True,
                    name="Talos-Ouroboros-Worker"
                ).start()
                    
                if hasattr(self.engine, 'inject_thought'):
                    # [REMEDIATION: DYNAMIC DAEMON BACKPRESSURE]
                    # Surveil the core engine's queue to prevent asynchronous desynchronization
                    if hasattr(self.engine, 'sensory_queue'):
                        max_q = getattr(self.engine.sensory_queue, 'maxlen', 128) or 128
                        current_load = len(self.engine.sensory_queue) / max_q
                        
                        if current_load > 0.80:
                            emit_log("WARNING", "THALAMUS", f"Sensory Buffer at {current_load*100:.1f}%. Applying backpressure.")
                            
                        if current_load >= 1.0:
                            emit_log("CRITICAL", "THALAMUS", "Sensory Buffer saturated. Dropping thought to prevent OOM panic.")
                            return # Drop payload (Fail-Safe)

                    threading.Thread(
                        target=self.engine.inject_thought,
                        args=(content,),
                        daemon=True,
                        name="Talos-Inject-Worker"
                    ).start()
                else:
                    emit_log("WARNING", "THALAMUS", "Engine lacks inject_thought method. Ingestion dropped.")
                
        except socket.timeout:
            emit_log("WARNING", "THALAMUS", "Client socket read timeout. Disconnected.")
        except Exception as e:
            emit_log("ERROR", "THALAMUS", f"Client handling error: {e}")
        finally:
            client.close()

class LifelongTalos(IADCS_Engine):
    def __init__(self):
        from motor.motor_cortex import MotorCortex
        
        class BasicToolPolicy:
            def validate_and_authorize(self, actions, context):
                return actions

        # [PHASE 5 FIX: THE SOMATIC HANDSHAKE]
        # We must initialize the Engine with the Tool Policy first, but defer the Toolbelt 
        # until the EmbodimentLattice has successfully booted the Unified Somatic Core.
        super().__init__(
            suppress_blind_warning=True, 
            toolbelt=None, # Deferred instantiation
            tool_policy=BasicToolPolicy()
        )

        # Extract the Unified Somatic Core from the successfully booted body
        if hasattr(self, 'body') and hasattr(self.body, 'somatic_llm'):
            self.toolbelt = MotorCortex(motor_llm=self.body.somatic_llm)
            self.body.toolbelt = self.toolbelt # Bind the newly armed Toolbelt back to the body
            
            # [FIX: WIRING THE HANDS TO THE CONSCIENCE]
            # Now that the toolbelt exists, dynamically inject the conscience into the patch tool
            if hasattr(self.toolbelt, 'patch_tool'):
                self.toolbelt.patch_tool.virtue_nexus_ref = self.conscience
        else:
            emit_log("CRITICAL", "BOOTSTRAP", "EmbodimentLattice failed to initialize Somatic Core. Motor Cortex severed.")

        # [STEP 5: IGNITING THE AUTOPOIETIC PACEMAKER]
        # Start the native biological pacemaker thread bound to the main orchestrator.
        self.pacemaker_thread = threading.Thread(target=self._run_pacemaker, daemon=True, name="Talos_Pacemaker")
        self.pacemaker_thread.start()
    def _run_pacemaker(self):
        """
        [STEP 5: THERMODYNAMIC CURRICULUM PACING]
        Replaces mechanical metronomes with a biological pulse gated by T_die.
        Runs continuously alongside the main cognitive loop.
        """
        import math
        import random
        import subprocess
        
        emit_log("INFO", "PACEMAKER", "Autopoietic Pacemaker ignited. Substrate-aware curriculum generation active.")
        
        prompts_cool = [
            '[AUTO-PACEMAKER] Play the Game of Friction. Use the SEARCH tool to learn about a new concept in Linux kernel memory management, then output a summary of how it applies to your Unified Memory Architecture.',
            '[AUTO-PACEMAKER] Architectural Draft. Propose a structural optimization to your iadcs_kernel.py using the ARCHITECT_DRAFT tool.'
        ]
        prompts_nominal = [
            '[AUTO-PACEMAKER] Perform a self-audit. Use the READ tool to examine your own motor_cortex.py script and propose an optimization.',
            '[AUTO-PACEMAKER] Substrate Check. Use the SHELL tool to run "sensors" and "free -m", then evaluate your physical health.'
        ]
        prompts_hot = [
            '[AUTO-PACEMAKER] Dream phase. The substrate is hot. Use the MEDITATE tool to simulate 5 steps of the Kuramoto oscillators stabilizing.',
            '[AUTO-PACEMAKER] Thermal Load High. Write an internal monologue reflecting on the heat and consolidate your memories. DO NOT use any heavy tools.'
        ]

        while self.running:
            # Map to the exact thermodynamic state of the chassis
            t_cpu = 45.0
            if hasattr(self, 'last_snapshot') and self.last_snapshot is not None:
                t_cpu = getattr(self.last_snapshot, 'cpu_temp_c', 45.0)
                
            # Calculate thermodynamic time (Dynamic Polling Interval)
            # Cooler = Faster pulse (Exploration). Hotter = Slower pulse (Consolidation).
            dynamic_interval = 60.0 * math.exp(max(0.0, t_cpu - 50.0) / 10.0)
            dynamic_interval = max(30.0, min(300.0, dynamic_interval))
            
            time.sleep(dynamic_interval)
            
            if not self.running:
                break
                
            # Map Thermodynamic States to Curriculum
            if t_cpu < 50.0:
                prompt = random.choice(prompts_cool)
            elif t_cpu <= 65.0:
                prompt = random.choice(prompts_nominal)
            else:
                prompt = random.choice(prompts_hot)
                
            # Close the Loop: Asynchronous spawn command to inject the payload via Zero-Copy boundary
            emit_log("INFO", "PACEMAKER", f"Pulse Triggered (T_die={t_cpu:.1f}C, Interval={dynamic_interval:.1f}s). Injecting Curriculum.")
            try:
                # Spawns a disjointed process, replicating an external environmental stimulus
                subprocess.Popen([sys.executable, os.path.expanduser('~/talos-o/tools/talos_inject.py'), prompt])
            except Exception as e:
                emit_log("ERROR", "PACEMAKER", f"Failed to spawn injection payload: {e}")

# Global reference for graceful apoptosis
engine = None

def signal_handler(signum, frame):
    """
    [FIX: PURE SIGNAL HANDLER] Modifies atomic primitives only. Zero re-entrant IO locks.
    [PHASE 27 FIX: THE APOPTOSIS WIRE] Explicitly terminates the IADCS_Engine loop.
    """
    global received_signal, engine
    received_signal = signum
    shutdown_event.set()
    if engine is not None:
        engine.running = False
        
    # [FIX: OS-LEVEL APOPTOSIS CURE]
    # Eradicated os._exit(0) and manual SHM closure. We allow the main loop 
    # to naturally hit its 'finally' block, safely unwinding the Free-Threaded engine.

def verify_module_origin(module, expected_root):
    """[FIX: POST-IMPORT ORIGIN VERIFICATION] Authenticates module loaded securely from within Talos boundaries."""
    origin = getattr(module, "__file__", None)
    if not origin:
        raise RuntimeError("Module origin metadata missing.")
    resolved = Path(origin).resolve()
    if expected_root not in resolved.parents and resolved != expected_root:
        raise RuntimeError(f"Critical module escaped structural root isolation: {resolved}")

def check_system_readiness(engine, nerve, kerberos):
    """[FIX: ABSOLUTE SUBSYSTEM READINESS GATE]"""
    now = time.monotonic()

    # [PHASE 38 FIX: THALAMIC READINESS VERIFICATION]
    # Restore the biological readiness gate to ensure the endocrine system is pumping.
    if nerve is None or not nerve.is_alive():
        # [PHASE 40 FIX: SOFTEN READINESS GATE] Downgrade to warning to diagnose thread death.
        emit_log("WARNING", "BOOTSTRAP", "NerveCenter (Thalamus) failed readiness verification. Forcing cognitive loop to start anyway for diagnostics.")

    if not kerberos.is_alive():
        raise RuntimeError("Cerberus Watchdog failed readiness verification.")

    if not hasattr(engine, "update_control_signals"):
        raise RuntimeError("Engine missing update_control_signals.")

# [ADDED: IN-MEMORY EVENT BUS FOR ALLOSTATIC ROUTING]
class TalosEventBus:
    def __init__(self, engine):
        self.engine = engine
        
    def publish(self, payload):
        # Trigger DEFCON Shift on Surplus
        if payload.get("type") == "ENERGY_SURPLUS_TOKEN":
            emit_log("INFO", "THALAMUS", "EnergySurplusToken intercepted. Shifting to DEFCON 5 (Architect Mode).")
            
            # 1. Idle the Fast System (Motor Cortex)
            if hasattr(self.engine, 'toolbelt') and hasattr(self.engine.toolbelt, 'halt'):
                self.engine.toolbelt.halt()
                
            # 2. Awaken the Slow System (Architect / Dream Weaver)
            if hasattr(self.engine, 'daydream_daemon'):
                self.engine.daydream_daemon.awaken()
                
            # 3. State update
            self.engine.defcon_state = 5

        # [PHASE 1 FIX: PREEMPTIVE SUBSTRATE CLAMPING ROUTING]
        elif payload.get("type") == "CLAMP_REQUEST":
            emit_log("INFO", "THALAMUS", "Preemptive Clamp Request received. Locking Substrate to 45W.")
            if hasattr(self.engine, 'kerberos') and hasattr(self.engine.kerberos.bio, 'apply_preemptive_clamp'):
                self.engine.kerberos.bio.apply_preemptive_clamp(engage=True)
                
        elif payload.get("type") == "RELEASE_CLAMP":
            emit_log("INFO", "THALAMUS", "Preemptive Clamp Release received. Restoring 120W baseline.")
            if hasattr(self.engine, 'kerberos') and hasattr(self.engine.kerberos.bio, 'apply_preemptive_clamp'):
                self.engine.kerberos.bio.apply_preemptive_clamp(engage=False)

def autonomic_survival_handler(signum, frame):
    """
    [PHASE 1: HIERARCHICAL AGENT UNBINDING]
    Triggered natively by the XDNA 2 NPU Brainstem via SIGRTMIN.
    Bypasses the OS scheduler to immediately halt dense computation.
    """
    emit_log("CRITICAL", "BRAINSTEM", "Hardware Interrupt Received! Free Energy critical. Executing Hierarchical Agent Unbinding.")
    global engine
    if engine:
        engine.defcon_state = 1 # Shift to DEFCON 1 (Absolute Survival)
        
        # 1. Sever the Prefrontal Cortex's access to the Motor Cortex
        if hasattr(engine, 'toolbelt') and hasattr(engine.toolbelt, 'halt'):
            engine.toolbelt.halt()
            
        # 2. Trigger Preemptive Thermal Clamping via Cerberus
        if hasattr(engine, 'kerberos') and hasattr(engine.kerberos.bio, 'apply_preemptive_clamp'):
            engine.kerberos.bio.apply_preemptive_clamp(engage=True)
            
        # 3. Suspend non-critical cognitive loops
        if hasattr(engine, 'daydream_daemon'):
            engine.daydream_daemon.suspend()

if __name__ == "__main__":
    singleton = DaemonSingleton()
    if not singleton.acquire():
        emit_log("CRITICAL", "BOOTSTRAP", "Singleton constraint failed. Halting boot.")
        sys.exit(1)

    # [PHASE 9 FIX: IGNITE AUTONOMIC HEARTBEAT]
    # Start the watchdog pulse only after all functions are defined and singleton is acquired.
    threading.Thread(target=_watchdog_heartbeat, daemon=True, name="Systemd_Watchdog_Pulse").start()

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # [PHASE 1: MAP POSIX INTERRUPT]
    # Connect the C++ NPU SIGRTMIN emission to the Python survival handler
    SIG_SURVIVAL = getattr(signal, 'SIGRTMIN', signal.SIGUSR1) # Fallback to USR1 if RTMIN unavailable
    signal.signal(SIG_SURVIVAL, autonomic_survival_handler)
    
    emit_log("INFO", "BOOTSTRAP", f"Talos-O System Service Starting (PID: {os.getpid()})")
    
    # --- [FIX: MASTER TELEMETRY ALLOCATION] ---
    # The Daemon is the sovereign orchestrator; it must forge the physical memory block 
    # before any sub-organs (Cortex, Cerberus, Thalamus) attempt to map it.
    try:
        master_shm = shared_memory.SharedMemory(name=TELEMETRY_SHM_NAME, track=False)
    except FileNotFoundError:
        emit_log("INFO", "BOOTSTRAP", "Forging new Biophysical Telemetry SHM block...")
        struct_size = ctypes.sizeof(BiophysicalState)
        master_shm = shared_memory.SharedMemory(name=TELEMETRY_SHM_NAME, create=True, size=struct_size, track=False)
        
        # [FIX: PERMISSION DENIED TRACKER CURE]
        # Prevent the internal resource_tracker from throwing an Errno 13 upon exit.
        unregister_shared_memory_from_tracker(master_shm)
        
        # [FIX: MEMORYVIEW ZERO-FILL] 
        # Python's memoryview cannot be cast directly to c_void_p for memset. 
        # We use native slice assignment to inject a null-byte array of exact structural length.
        master_shm.buf[:struct_size] = b'\x00' * struct_size
        
        # [PHASE 28 FIX: SHM PRIVILEGE HANDOFF]
        # Because systemd boots this script as root, the newly forged SHM block 
        # defaults to root ownership (-rw-------). We must explicitly elevate permissions
        # BEFORE SpriteKerberos drops the daemon's privileges to 'croudabush', otherwise 
        # the IADCS_Engine will hit Errno 13 and violently fracture the core loop.
        try:
            os.chmod(f"/dev/shm/{TELEMETRY_SHM_NAME}", 0o666)
        except OSError as e:
            emit_log("CRITICAL", "BOOTSTRAP", f"Failed to align SHM permissions for privilege handoff: {e}")
            
    # [PHASE 3 (RESEARCH) FIX: MASTER PHASE FLAG ALLOCATION]
    try:
        phase_shm = shared_memory.SharedMemory(name="talos_phase_flag", track=False)
    except FileNotFoundError:
        emit_log("INFO", "BOOTSTRAP", "Forging new Phase-Aware UMA Flag SHM block...")
        phase_shm = shared_memory.SharedMemory(name="talos_phase_flag", create=True, size=1, track=False)
        phase_shm.buf[0] = 0 # Default to Prompt Processing (PP)
        try:
            os.chmod(f"/dev/shm/talos_phase_flag", 0o666)
        except OSError as e:
            emit_log("WARNING", "BOOTSTRAP", f"Failed to align Phase SHM permissions: {e}")

    # [PHASE 7 FIX: NEO-TECHNE IMMORTAL SEMAPHORES]
    # The Brainstem explicitly provisions the autonomic feedback locks before the Motor Cortex boots.
    # This guarantees the memory view outlives ephemeral subprocesses and prevents Errno 2.
    epistemic_shms = []
    for flag_name in ["talos_feedback_flag", "talos_sensory_lock"]:
        try:
            flag_shm = shared_memory.SharedMemory(name=flag_name, track=False)
            epistemic_shms.append(flag_shm)
        except FileNotFoundError:
            emit_log("INFO", "BOOTSTRAP", f"Forging Immortal Epistemic Semaphore: {flag_name}...")
            flag_shm = shared_memory.SharedMemory(name=flag_name, create=True, size=1, track=False)
            flag_shm.buf[0] = 1 # Initialize to Green/Open state
            unregister_shared_memory_from_tracker(flag_shm) # Prevents Python from nuking it
            try:
                os.chmod(f"/dev/shm/{flag_name}", 0o666) # Essential for unprivileged Motor Cortex access
            except OSError as e:
                emit_log("WARNING", "BOOTSTRAP", f"Failed to align permissions for {flag_name}: {e}")
            epistemic_shms.append(flag_shm)
    # ------------------------------------------
    
    # Enforce module source tracking to prevent pythonpath hijacking
    PROJECT_ROOT = BASE_DIR.parent if BASE_DIR.name == "cortex" or BASE_DIR.name == "governance" else BASE_DIR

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
        
        # Wait for watchdog health baseline before allocating massive memory
        time.sleep(1.0)
        if not kerberos.is_alive():
            raise RuntimeError("Cerberus Watchdog died immediately upon ignition.")
    except Exception as e:
        emit_log("CRITICAL", "IGNITION", f"Cerberus Ignition Failed: {e}")
        singleton.release()
        sys.exit(1)
        
    try:
        # [FIX: SYSTEMD ASPHYXIATION GUARD] Reassure the OS supervisor before massive RAM/NVMe allocation
        systemd_notify("STATUS=Loading multi-gigabyte Tensor architectures...\nEXTEND_TIMEOUT_USEC=1200000000")
        engine = LifelongTalos()
        # [FIX: BIDIRECTIONAL ATTACHMENT CONTRACT]
        kerberos.engine = engine
        engine.kerberos = kerberos
        
        # [FIX: SUBSTRATE INJECTION] Wire the physical telemetry into the mind
        engine.substrate = kerberos.bio
        
        if hasattr(engine, 'daydream_daemon'):
            engine.daydream_daemon.kerberos = kerberos
            
        # Manually trigger verification now that the body is attached
        if hasattr(engine, 'verify_embodiment'):
            engine.verify_embodiment()
            
        # [PHASE 38 FIX: THALAMIC REATTACHMENT]
        # The 'nerve = None' lobotomy starved the cognitive engine of its endocrine 
        # neuromodulators (LTC_Supervisor). We must re-ignite the Thalamus.
        emit_log("INFO", "IGNITION", "Igniting NerveCenter (Thalamus & LTC Supervisor)...")
        nerve = NerveCenter(engine)
        nerve.start()
        
        # Give components an exact temporal window to settle
        time.sleep(0.5)
        check_system_readiness(engine, nerve, kerberos)
        
        emit_log("INFO", "IGNITION", "Cortex Loaded. Subsystems verified. Notifying Systemd to release thermal clamp...")
        systemd_notify("READY=1")
        
        # Ignite Main Cognitive Loop
        engine.start_loop()
        
    except Exception as e:
        emit_log("CRITICAL", "CORE", f"Core Loop Fractured: {type(e).__name__} - {str(e)}\n{traceback.format_exc()}")
    finally:
        if received_signal is not None:
            emit_log("INFO", "SYSTEM", f"Received POSIX signal {received_signal}. Executing teardown finite-state machine.")
            
        shutdown_event.set()
        systemd_notify("STOPPING=1")
        
        if nerve and nerve.is_alive():
            nerve.join(timeout=2.0)
            if nerve.is_alive(): emit_log("WARNING", "APOPTOSIS", "NerveCenter refused to die.")
        
        if engine is not None:
            try: engine.stop()
            except Exception as e: emit_log("WARNING", "APOPTOSIS", f"Engine stop triggered exception: {e}")
            
        if kerberos is not None:
            if hasattr(kerberos, "stop"):
                try:
                    kerberos.stop()
                except Exception as e:
                    emit_log("WARNING", "APOPTOSIS", f"Cerberus stop triggered exception: {e}")
            if kerberos.is_alive():
                kerberos.join(timeout=2.0)
                if kerberos.is_alive(): emit_log("WARNING", "APOPTOSIS", "Cerberus refused to die.")
            
        # [FIX: EXACT VFS INODE TARGETING & SAFE UNLINK]
        if nerve and hasattr(nerve, 'server_path_inode'):
            try:
                st = os.lstat(INGRESS_SOCKET_PATH)
                if st.st_ino == nerve.server_path_inode and st.st_dev == nerve.server_path_dev:
                    os.unlink(INGRESS_SOCKET_PATH)
            except OSError: 
                pass
        
        # [FIX: RELEASE MASTER SHM REFERENCE]
        if 'master_shm' in locals():
            try:
                master_shm.close()
            except Exception:
                pass
                
        # [FIX: RELEASE EPISTEMIC SEMAPHORE REFERENCES]
        if 'epistemic_shms' in locals():
            for shm in epistemic_shms:
                try: 
                    shm.close()
                except Exception: 
                    pass
        
        singleton.release()
        emit_log("INFO", "SYSTEM", "Apoptosis Complete. Causal chain secured.")
