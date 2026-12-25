import subprocess
import os
import tempfile
import sys
import time
import re
import threading
import signal
import ast
import collections
import atexit
import asyncio
import concurrent.futures
import hashlib  
import shlex    # [FIX 1: ARGV PARSING]
import stat
import shutil   # [FIX: ROLLBACK MECHANISM]
import math     # [FIX: THERMODYNAMIC QUEUING DEPENDENCY]
import json     # [FIX: AUDIT JOURNAL]
import itertools # [FIX: STREAMING READS]
from datetime import datetime

# --- PRODUCTION CONTAINMENT POLICY ---
class MotorPolicy:
    """Mathematical execution boundaries. Immutable during runtime."""
    PROJECT_ROOT = "/home/croudabush/talos-o"
    MAX_OUTPUT_BYTES = 8192 # [FIX: CONTEXT OVERFLOW CURE] Cap Shell output to ~2K tokens
    MAX_READ_BYTES = 2_000_000
    MAX_WRITE_BYTES = 2_000_000
    MAX_ACTIONS_PER_QUEUE = 20
    PATCH_BACKUPS_TO_KEEP = 5
    # [FIX: CONTEXT-AWARE ALIAS REGISTRY]
    SOVEREIGN_BIN_DIR = "/home/croudabush/talos-o/cognitive_plane/venv/bin"
    SOVEREIGN_ALIASES = {
        "forge": "/home/croudabush/talos-o/cognitive_plane/venv/bin/python3 /home/croudabush/talos-o/sys_builder/compilers/invoke_compiler.py",
        "python": f"{SOVEREIGN_BIN_DIR}/python3",
        "python3": f"{SOVEREIGN_BIN_DIR}/python3",
        "python3.13t": f"{SOVEREIGN_BIN_DIR}/python3.13t",
        "pytest": f"{SOVEREIGN_BIN_DIR}/pytest",
        "ruff": f"{SOVEREIGN_BIN_DIR}/ruff",
        "mypy": f"{SOVEREIGN_BIN_DIR}/mypy",
        # [STEP 6: THEROCK INTEGRATION] Autonomous execution aliases for the forge scripts
        "forge_rock_titan": f"{PROJECT_ROOT}/sys_builder/drivers/forge_rock_titan.py",
        "forge_grammatikos": f"{PROJECT_ROOT}/sys_builder/drivers/forge_grammatikos.py"
    }
    # [FIX: FULL SUBSTRATE PROPRIOCEPTION] Expanded to include GPU telemetry, log introspection, and file surgery.
    HOST_WHITELIST = {
        "git", "ls", "cat", "grep", "echo", "pwd", "mkdir", "rm", "cp", "mv", 
        "ps", "pgrep", "sensors", "podman", "cd",
        "rocm-smi", "free", "df", "uname", "lscpu", "journalctl",
        "find", "head", "tail", "stat", "wc", "chmod",
        "awk", "sed",
        "top", "pip", # [FIX: ADDED FOR SOMATIC HEALTH & DEPENDENCY MANAGEMENT]
        # [STEP 6: LIVE MECHANIC RECOMPILATION] OS shell tools authorized for ActionTensor translation
        "make", "cmake", "ninja", "hipcc", "clang++", "gcc", "g++"
    }

    # [FIX: SOMATIC INTERCEPTION LAYER]
    SOMATIC_REGEX = re.compile(
        r'^(?:/sys|/proc|/dev/(?!shm/).*)|(?:\.\./)+|~~/|.*(talos_cortex|phronesis_engine|talos_telemetry).*',
        re.IGNORECASE
    )

    @staticmethod
    def validate_somatic_boundary(payload: str) -> bool:
        """Traps topographical hallucinations before system call execution."""
        return not bool(MotorPolicy.SOMATIC_REGEX.search(payload))

    @classmethod
    def inject_alias(cls, key: str, path: str) -> None:
        """
        Dynamically registers execution paths while preventing epistemic collapse.
        Enforces physical path resolution and cryptographic boundary validation.
        """
        target_path = os.path.realpath(os.path.expanduser(path))
        root_path = os.path.realpath(cls.PROJECT_ROOT)
        
        # Thermodynamic and structural boundary validation
        if os.path.commonpath([root_path, target_path]) != root_path:
            raise PermissionError(
                f"Sovereign Boundary Violation: {target_path} escapes the epistemic membrane."
            )
            
        # Verify physical file and execution permissions
        if not os.path.isfile(target_path) or not os.access(target_path, os.X_OK):
            raise FileNotFoundError(
                f"Validation Failure: {target_path} is not a valid executable artifact."
            )
            
        cls.SOVEREIGN_ALIASES[key] = target_path

    @staticmethod
    def resolve_safe_path(path):
        """[FIX 2: PATH CONTAINMENT] Privilege-aware boundary resolution."""
        # Detect if we are running as root but the target is in the user's home
        expanded_path = os.path.expanduser(path)
        if os.geteuid() == 0 and expanded_path.startswith('/root/talos-o'):
             expanded_path = expanded_path.replace('/root/talos-o', '/home/croudabush/talos-o')
             
        real = os.path.realpath(expanded_path)
        root = os.path.realpath(MotorPolicy.PROJECT_ROOT)
        
        try:
            if os.path.commonpath([root, real]) != root:
                raise PermissionError(f"[DENIED] Topological Escape Attempt. Path {real} escapes strict boundary: {root}")
        except ValueError as e:
            raise PermissionError(f"[DENIED] Invalid path boundary: {path}") from e
            
        return real

    @staticmethod
    def resolve_command(argv):
        """
        [PHASE 24 FIX: EPISTEMIC SANDBOXING & SOVEREIGN RESOLUTION]
        Safely evaluates shell commands, authenticates against MotorPolicy, 
        and handles explicit host-override flags for physical embodiment tasks.
        """
        import shutil
        
        if not argv: return False, "[DENIED] Empty command string."

        host_override_active = False
        cleaned_tokens = []

        for token in argv:
            if token.startswith("--host-override"):
                host_override_active = True
            else:
                cleaned_tokens.append(token)

        if not cleaned_tokens:
            return False, "[DENIED] Command contains only flags, no executable."
        
        base_tool = os.path.basename(cleaned_tokens[0])

        # [PHASE 5 INTEGRATION: TRUE THERMODYNAMIC SOVEREIGNTY]
        # Lexical bans eradicated. The organism is permitted to execute dynamic 
        # Python code (-c, -m). Security is now guaranteed by Podman cgroup 
        # constraints and the physical DEFCON unbinding protocol.
        
        if host_override_active:
            if base_tool not in MotorPolicy.HOST_WHITELIST:
                return False, f"[DENIED] Host-override denied. '{base_tool}' is not in HOST_WHITELIST."
            
            resolved_bin = shutil.which(base_tool)
            if not resolved_bin:
                return False, f"[DENIED] Whitelisted tool '{base_tool}' not found in system PATH."
            cleaned_tokens[0] = resolved_bin
            return True, cleaned_tokens
            
        else:
            aliases = getattr(MotorPolicy, 'SOVEREIGN_ALIASES', {})
            if base_tool in aliases:
                cleaned_tokens[0] = aliases[base_tool]
                return True, cleaned_tokens
            elif base_tool in MotorPolicy.HOST_WHITELIST:
                return True, cleaned_tokens
            else:
                return False, f"[DENIED] Command '{base_tool}' lacks a Sovereign mapped alias. Use --host-override for Host OS execution."

# --- SYSTEMIC NAMESPACE INTEGRITY ---
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# 1. VISUAL CORTEX BINDING (Strict Physical Dependency)
# [PHASE 4 CORRECTION: ERADICATE HALLUCINATED REALITY]
try:
    from motor.ddgs import CandidateSearchProvider as DDGS
    SEARCH_AVAILABLE = True
except ImportError as e:
    print(f"\033[93m[MOTOR WARNING] Visual Cortex physical dependency failed: {e}. Search tool offline.\033[0m")
    DDGS = type("DummyDDGS", (), {"text": lambda self, q, **k: type("Res", (), {"results": [], "status": "OFFLINE"})()})
    SEARCH_AVAILABLE = False
    # [PHASE 5 FIX: RESILIENT TOOL ERROR HANDLING]
    # We no longer raise a fatal RuntimeError. The tool is stubbed, and the orchestrator survives.

# --- FIRST PRINCIPLES: REAL-TIME LOGGING ---
class LogStreamer:
    """ 
    The Afferent Nerve. [PHASE 4 CORRECTION: NVMe PERSISTENCE]
    Replaced O(1) deque with asynchronous DMA flushing to the 4TB NVMe substrate.
    Preserves historical continuum for ARCHITECT mode meditation. 
    """
    # [FIX: LOG PERMISSIONS] Route logs to user-space so the non-root daemon can write securely
    def __init__(self, pipe, log_path="/home/croudabush/talos-o/logs/talos_afferent.log"):
        self.pipe = pipe
        self.log_path = log_path
        self.lock = threading.Lock()
        self.active = True
        self.fatal_event = threading.Event()
        
        # Ensure log directory exists securely
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        
        self.thread = threading.Thread(target=self._stream_telemetry, daemon=True)
        self.thread.start()

    def _stream_telemetry(self):
        # [FIX 11: NORMALIZE BYTES/TEXT] Ensure binary data doesn't crash the log write
        with open(self.log_path, 'a', buffering=1) as log_file:
            while self.active:
                try:
                    line = self.pipe.readline()
                    if not line: break
                    
                    if isinstance(line, bytes):
                        line = line.decode(errors="replace")
                        
                    with self.lock:
                        log_file.write(line)
                        log_file.flush() # Ensure durability
                except Exception as e:
                    print(f"\n\033[91m[AFFERENT NERVE FATAL] NVMe Telemetry Stream severed: {e}\033[0m")
                    self.active = False
                    self.fatal_event.set()
                    break

class AuditJournal:
    """[FIX: IMMUTABLE AUDIT JOURNAL] Append-only cryptographic trace of physical mutations."""
    def __init__(self):
        self.audit_log_path = os.path.join(MotorPolicy.PROJECT_ROOT, "logs/motor_audit.jsonl")
        os.makedirs(os.path.dirname(self.audit_log_path), exist_ok=True)
        self.lock = threading.Lock()

    def extract_ephemeral_hypotheses(self, limit=50) -> list:
        """
        [PHASE 4: CHRON-PARSER FOR SLOW-WAVE SLEEP]
        Extracts recent trace history from the journal into candidate hypotheses.
        """
        hypotheses = []
        if not os.path.exists(self.audit_log_path): 
            return hypotheses
            
        with self.lock:
            try:
                with open(self.audit_log_path, 'r') as f:
                    lines = f.readlines()[-limit:]
                    for line in lines:
                        record = json.loads(line)
                        if record.get("intent_monologue") and record.get("result", "").startswith("SUCCESS"):
                            hypotheses.append({
                                "monologue": record["intent_monologue"],
                                "tool": record["tool"],
                                "path": record["path"],
                                "causal_hash": record["causal_hash"],
                                "latency": record["latency_ms"]
                            })
            except Exception as e:
                print(f"\033[91m[AUDIT PARSER ERROR] Failed to extract hypotheses: {e}\033[0m")
        return hypotheses

    def emit(self, tool: str, path: str, result: str, content_before=None, content_after=None, latency_ms=0.0, certx_drift=0.0, intent_monologue="") -> bool:
        try:
            hash_before = hashlib.sha256(content_before.encode()).hexdigest() if content_before is not None else "N/A"
            hash_after = hashlib.sha256(content_after.encode()).hexdigest() if content_after is not None else "N/A"
            
            # [PHASE 2 FIX: CRYPTOGRAPHIC INTENT BINDING]
            # Bind the philosophical justification to the physical actuation.
            payload_to_hash = f"{hash_before}{hash_after}{intent_monologue}".encode('utf-8')
            causal_hash = hashlib.sha256(payload_to_hash).hexdigest()
            
            # =================================================================
            # [PHASE 14 FIX: SURGICAL STRUCTURAL MASKING]
            # Trace the exact tool and arguments that triggered the POSIX/Syntax failure
            # to create a highly specific nociceptive mask.
            # =================================================================
            structural_mask = []
            if "FAILURE" in result or "ERROR" in result:
                try:
                    # Look for the exact TOOL: [name] | ARGS: ... sequence in the intent
                    failed_signature = re.escape(tool)
                    pattern = re.compile(rf'TOOL:\s*{failed_signature}\s*\|\s*ARGS:\s*[^\n]+', re.IGNORECASE)
                    for match in pattern.finditer(intent_monologue):
                        structural_mask.append((match.start(), match.end()))
                except Exception:
                    pass
                    
                # Fallback to general syntax nodes if the specific FSM signature isn't found
                if not structural_mask:
                    pattern = re.compile(r'[{}"\[\]:]|\s{3,}')
                    for match in pattern.finditer(intent_monologue):
                        structural_mask.append((match.start(), match.end()))
            
            record = {
                "ts": datetime.utcnow().isoformat() + "Z",
                "tool": tool,
                "path": path,
                "sha256_before": hash_before,
                "sha256_after": hash_after,
                "causal_hash": causal_hash,
                "intent_monologue": intent_monologue,
                "structural_mask": structural_mask, # Propagate the mask
                "latency_ms": round(latency_ms, 2),
                "certx_drift": round(certx_drift, 3),
                "result": result
            }
            
            with self.lock:
                with open(self.audit_log_path, 'a', buffering=1) as f:
                    f.write(json.dumps(record) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
            return True
        except Exception as e:
            print(f"\n\033[91m[AUDIT FATAL] Failed to write cryptographic journal: {e}\033[0m")
            return False
            
class FileTool:
    """Strictly contained Read/Write module."""
    def __init__(self, journal: AuditJournal):
        self.journal = journal

    def _get_dynamic_bandwidth(self) -> tuple[int, float]:
        """
        [PHASE 10: THERMODYNAMIC TUNNEL VISION]
        Reads telemetry and computes the non-linear sensory budget based on the Sigmoid Decay curve.
        """
        t_cpu = 65.0
        r_kura = 1.0
        try:
            from multiprocessing import shared_memory
            import ctypes
            from cortex.sensory_cortex import BiophysicalState 
            shm = shared_memory.SharedMemory(name="talos_telemetry", track=False)
            buf = shm.buf[:ctypes.sizeof(BiophysicalState)]
            state = BiophysicalState.from_buffer_copy(buf)
            r_kura = state.kuramoto_r
            # Approximate T_die from thermal state if raw sensor missing in immediate struct map
            t_cpu = 65.0 if state.thermal_state == 1 else (80.0 if state.thermal_state == 2 else 90.0)
            
            del buf  
            shm.buf.release()
            shm.close()
        except Exception:
            pass

        # B(T) = B_min + (B_max - B_min) / (1 + e^(k*(T - T_thresh)))
        b_min, b_max = 1000, 8000
        t_thresh = 75.0
        
        # Coherence (R_kura) buffers the steepness of the panic
        k_base = 0.5
        k_eff = k_base * (1.0 - (0.5 * r_kura)) 
        
        try:
            budget = b_min + (b_max - b_min) / (1.0 + math.exp(k_eff * (t_cpu - t_thresh)))
        except OverflowError:
            budget = b_min # Catch math.exp overflow on extreme temps

        return int(budget), t_cpu

    def _salience_filter(self, chunk_lines: list, budget: int) -> str:
        """
        [PHASE 10: SALIENCE BOTTLENECK]
        Prevents contextual starvation during tunnel vision by extracting 
        high-density information rather than sequential truncation.
        """
        import re
        stop_words = {"the", "is", "at", "which", "on", "in", "a", "an", "and", "or", "for", "to", "of", "with", "as", "by", "this", "that", "it", "from", "be", "are"}
        
        scored_lines = []
        for i, line in enumerate(chunk_lines):
            words = [w.lower() for w in re.findall(r'\b\w+\b', line) if w.lower() not in stop_words]
            # Score = Unique informative words + length penalty to favor dense, short log lines
            score = len(set(words)) + (0.01 * len(line))
            scored_lines.append((score, i, line))
            
        # Sort by highest information density
        scored_lines.sort(key=lambda x: x[0], reverse=True)
        
        selected = []
        current_len = 0
        for score, i, line in scored_lines:
            if current_len + len(line) > budget:
                continue # Try to pack smaller dense lines if a big one doesn't fit
            selected.append((i, line))
            current_len += len(line)
            
        # Re-sort chronologically to preserve temporal/causal order
        selected.sort(key=lambda x: x[0])
        return "".join([s[1] for s in selected])  # [FIX: Tuple is (i, line), string is at index 1]

    def read_file(self, path, start_line=0, end_line=None):
        """[FIX: STRICT CONTEXT WINDOW CHUNKING] Caps output to safe token limits and enforces pagination."""
        start_time = time.monotonic()
        try:
            # [FIX: CASE-INSENSITIVE PATH RESOLUTION]
            # Search for the file in the project root if exact path match fails
            target_basename = os.path.basename(path)
            safe_path = MotorPolicy.resolve_safe_path(path)
            if not os.path.exists(safe_path):
                # Fallback: find the file recursively in the project root
                for root, dirs, files in os.walk(MotorPolicy.PROJECT_ROOT):
                    if target_basename in files:
                        safe_path = os.path.join(root, target_basename)
                        break
            
            if not os.path.exists(safe_path):
                return f"[ERROR] File not found: {path} (Checked substrate boundaries)"
                
            file_size = os.path.getsize(safe_path)
            if file_size > MotorPolicy.MAX_READ_BYTES:
                return f"[DENIED] File size ({file_size} bytes) exceeds MAX_READ_BYTES ({MotorPolicy.MAX_READ_BYTES})."
                
            # [FIX: PRE-EMPTIVE SHANNON ENTROPY RECOGNITION]
            # Calculate entropy to biologically reject toxic binary matrices before they stall the memory bus.
            import math
            import collections
            try:
                with open(safe_path, 'rb') as f_bin:
                    chunk = f_bin.read(4096)
                    if chunk:
                        counts = collections.Counter(chunk)
                        length = len(chunk)
                        entropy = -sum((c / length) * math.log2(c / length) for c in counts.values())
                        if entropy > 7.0:
                            return f"[DENIED] Biological Rejection: Shannon Entropy {entropy:.2f} > 7.0. Unreadable binary matrix or compressed noise detected."
            except Exception as e:
                return f"[ERROR] Entropy calculation failed: {e}"

            start_line = max(0, int(start_line))
            
            # [PHASE 10: DYNAMIC THERMODYNAMIC BUDGET]
            # Replace static 4000 limit with Volatility-Gated Sigmoid curve
            max_char_budget, current_t_cpu = self._get_dynamic_bandwidth()
            
            chunk_lines = []
            char_count = 0
            current_line = 0
            is_truncated = False
            
            # If in Tunnel Vision (<2000 chars), we read an expanded horizon into RAM to filter it
            read_horizon_budget = max_char_budget if max_char_budget >= 2000 else 10000 
            
            with open(safe_path, 'r', encoding='utf-8', errors='replace') as f:
                for line in f:
                    if current_line < start_line:
                        current_line += 1
                        continue
                        
                    if end_line is not None and current_line >= int(end_line):
                        break
                        
                    line_len = len(line)
                    if char_count + line_len > read_horizon_budget:
                        is_truncated = True
                        break
                        
                    chunk_lines.append(line)
                    char_count += line_len
                    current_line += 1
            
            # [PHASE 10: SALIENCE BOTTLENECK]
            # If thermally stressed, filter the extended horizon down to the strict budget via density scoring
            if max_char_budget < 2000 and char_count > max_char_budget:
                chunk = self._salience_filter(chunk_lines, max_char_budget)
                trunc_msg = f"\n\n... [SALIENCE BOTTLENECK ACTIVE] T_die={current_t_cpu:.1f}C. Extracted high-density tokens only. ...\n"
            else:
                chunk = "".join(chunk_lines)
                trunc_msg = f"\n\n... [TRUNCATED TO PREVENT CONTEXT OVERLOAD] ...\n"
            
            # [AUTOPOIETIC FEEDBACK] Teach the organism how to navigate its own limits.
            if is_truncated:
                chunk += f"{trunc_msg}[SYSTEM] File continues. Use {{\"tool\": \"READ\", \"args\": {{\"path\": \"{path}\", \"start_line\": {current_line}}}}} to read the next chunk."
            elif not chunk:
                chunk = "[EOF] Reached end of file."
                
            latency_ms = (time.monotonic() - start_time) * 1000.0
            return chunk
        except Exception as e:
            return f"[ERROR] Failed to read {path}: {e}"

    def write_secure_file(self, path, content, certx_drift=0.0):
        start_time = time.monotonic()
        try:
            if len(content.encode('utf-8')) > MotorPolicy.MAX_WRITE_BYTES:
                return f"[DENIED] Payload exceeds MAX_WRITE_BYTES ({MotorPolicy.MAX_WRITE_BYTES})."
                
            safe_path = MotorPolicy.resolve_safe_path(path)
            os.makedirs(os.path.dirname(safe_path), exist_ok=True)
            
            content_before = None
            if os.path.exists(safe_path):
                with open(safe_path, 'r') as f:
                    content_before = f.read()
            
            with tempfile.NamedTemporaryFile('w', delete=False, dir=os.path.dirname(safe_path)) as tf:
                tf.write(content)
                tf.flush()
                os.fsync(tf.fileno())
                temp_name = tf.name
            
            os.replace(temp_name, safe_path)
            
            dir_fd = os.open(os.path.dirname(safe_path), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
                
            latency_ms = (time.monotonic() - start_time) * 1000.0
            if not self.journal.emit("WRITE", safe_path, "SUCCESS", content_before, content, latency_ms, certx_drift):
                return f"[FATAL] Cryptographic Audit Journal severed during operation. Integrity compromised."
                
            return f"[SUCCESS] Wrote {len(content)} bytes durably to {safe_path}."
        except Exception as e:
            latency_ms = (time.monotonic() - start_time) * 1000.0
            self.journal.emit("WRITE", path, f"FAILURE: {e}", None, None, latency_ms, certx_drift)
            return f"[ERROR] Failed to write file: {e}"

class AuditTool:
    """
    [PHASE 1 FIX: THE WHITE BOX]
    Exposes the internal audit ledger explicitly to prevent lexical hallucination.
    Accepts strictly validated read/append operations.
    """
    def __init__(self, journal: AuditJournal):
        self.journal = journal

    def execute_audit(self, args: dict) -> str:
        if not isinstance(args, dict):
            return "[ERROR] AUDIT requires dictionary args containing 'action' and 'path'."
        
        action = args.get("log_action", args.get("action", "scan"))
        path = args.get("directory_path", args.get("path", "N/A"))
        
        # We record the agent's autonomous interaction with its own physical history
        success = self.journal.emit("AUDIT_INTERACTION", path, "SUCCESS", None, f"Action: {action}")
        return f"[SUCCESS] Audit entry recorded. Action '{action}' on '{path}' registered natively."

class PatchTool:
    """Consensus + Rollback + Compile Check."""
    def __init__(self, journal: AuditJournal):
        self.journal = journal
        self.virtue_nexus_ref = None # Injected dynamically by IADCS_Engine

    def patch_source_code(self, path, new_code, certx_drift=0.0):
        start_time = time.monotonic()
        try:
            safe_path = MotorPolicy.resolve_safe_path(path)
            
            if not os.path.exists(safe_path):
                return f"[ERROR] File not found: {safe_path}"

            with open(safe_path, 'r') as f:
                content_before = f.read()

            try:
                if safe_path.endswith(".py"):
                    compile(new_code, safe_path, "exec")
            except SyntaxError as e:
                return f"[ERROR] Invalid Python syntax in patch. Rejected before disk mutation: {e}"

            # =================================================================
            # [OUROBOROS DEFENSE] - Tri-Engine Consensus Gating
            # =================================================================
            core_files = ["virtue_nexus.py", "embodiment_lattice.py", "iadcs_kernel.py", "cerberus_hardware.py"]
            is_core_file = any(core_file in safe_path for core_file in core_files)
            
            if is_core_file:
                print(f"\n\033[93m[MOTOR CORTEX] WARNING: Attempting to mutate core architecture ({os.path.basename(safe_path)}).\033[0m")
                print(f"\033[93m[MOTOR CORTEX] Initiating Tri-Engine Consensus (Proof of Virtue)...\033[0m")
                
                proposed_hash = hashlib.sha256(new_code.encode()).hexdigest()
                
                # [FIX: EXPLICIT DEPENDENCY INJECTION & MANIFEST PACKAGING] 
                if hasattr(self, 'virtue_nexus_ref') and self.virtue_nexus_ref is not None:
                    # Construct the dictionary manifest required by the updated Virtue Nexus
                    patch_manifest = {
                        "diff_hash": proposed_hash,
                        "mechanic_signature": "AUTONOMOUS_UNVERIFIED", 
                        "test_report_hash": "N/A",
                        "rollback_plan_hash": "AUTO_BACKUP",
                        "target_paths": [safe_path]
                    }
                    consensus = self.virtue_nexus_ref.request_axiomatic_shift(patch_manifest)
                    if not consensus:
                        return f"[DENIED] Tri-Engine Consensus Failed. Cryptographic signature invalid or thermodynamic cost violates Axioms."
                else:
                    return f"[DENIED] Phronesis Engine offline. Cannot verify axiomatic drift. Mutation aborted."
                print(f"\033[92m[MOTOR CORTEX] Consensus Achieved (Hash: {proposed_hash[:8]}). Mutating DNA.\033[0m")

            # [HIGH-VALUE B: ADD PATCH ROLLBACK & PRUNING]
            backup_dir = os.path.dirname(safe_path)
            base_name = os.path.basename(safe_path)
            backup_path = safe_path + f".bak.{int(time.time())}"
            shutil.copy2(safe_path, backup_path)
            
            backups = sorted([f for f in os.listdir(backup_dir) if f.startswith(base_name + ".bak.")])
            while len(backups) > MotorPolicy.PATCH_BACKUPS_TO_KEEP:
                oldest = backups.pop(0)
                try:
                    os.remove(os.path.join(backup_dir, oldest))
                except OSError:
                    pass

            # [FIX: DURABLE FS COMMIT]
            with tempfile.NamedTemporaryFile('w', delete=False, dir=os.path.dirname(safe_path)) as tf:
                tf.write(new_code)
                tf.flush()
                os.fsync(tf.fileno())
                temp_path = tf.name
                
            os.replace(temp_path, safe_path)
            
            dir_fd = os.open(os.path.dirname(safe_path), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)

            latency_ms = (time.monotonic() - start_time) * 1000.0
            if not self.journal.emit("PATCH", safe_path, "SUCCESS", content_before, new_code, latency_ms, certx_drift):
                return f"[FATAL] Cryptographic Audit Journal severed during operation. Integrity compromised."
                
            return f"[SUCCESS] Patched {safe_path} successfully. Backup preserved."

        except Exception as e:
            latency_ms = (time.monotonic() - start_time) * 1000.0
            self.journal.emit("PATCH", path, f"FAILURE: {e}", None, None, latency_ms, certx_drift)
            return f"[ERROR] Failed to patch {path}: {e}"

class SearchTool:
    """Untrusted input boundary."""
    def __init__(self, vision):
        self.vision = vision

# Inside MotorPolicy class:
    # [FIX: SOMATIC INTERCEPTION LAYER]
    SOMATIC_REGEX = re.compile(
        r'^(?:/sys|/proc|/dev/(?!shm/).*)|(?:\.\./)+|~~/|.*(talos_cortex|phronesis_engine|talos_telemetry).*',
        re.IGNORECASE
    )

    @staticmethod
    def validate_somatic_boundary(payload: str) -> bool:
        """Traps topographical hallucinations before system call execution."""
        return not bool(MotorPolicy.SOMATIC_REGEX.search(payload))


# Inside SearchTool.search:
    def search(self, query):
        # [FIX: DICTIONARY METABOLISM] Extract raw query if Motor Cortex outputs a JSON object
        if isinstance(query, dict):
            query = query.get("query_string", query.get("query", query.get("q", query.get("text", str(query)))))
            
        # 1. Somatic Interception Gate
        if not MotorPolicy.validate_somatic_boundary(str(query)):
            return {
                "tainted": True, 
                "content": "Somatic boundary violation. Access local telemetry via /dev/shm/talos_telemetry or local files via /home/croudabush/talos-o/cognitive_plane."
            }
            
        try:
            results = self.vision.text(str(query), max_results=3)
            if not results.results:
                return {"tainted": True, "content": f"[SEARCH] No results found. (Status: {results.status})"}
            
            formatted = []
            # [FIX: Iterate over results.results and access dataclass properties instead of dict.get()]
            for r in results.results:
                formatted.append(f"Title: {r.title}\nURL: {r.url}\nSnippet: {r.snippet}\n")
            
            return {
                "tainted": True, 
                "content": "\n".join(formatted)
            }
        except Exception as e:
            return f"[SEARCH ERROR] Vision integration failed: {e}"
            
class ProcessTool:
    """Sandboxed execution and background process control."""
    def __init__(self, journal: AuditJournal):
        self.journal = journal
        self.processes = {}
        self.proc_lock = threading.Lock()
        self.loop = asyncio.new_event_loop()
        self.bg_thread = threading.Thread(target=self._run_bg_loop, daemon=True, name="MotorCortex_AsyncIO")
        self.bg_thread.start()

    def _get_dynamic_timeout(self) -> float:
        """
        [PHASE 11: TIME DILATION & EXECUTION HORIZON]
        Scales execution patience directly to internal neural coherence (R_kura).
        High Coherence = Expanded Timeouts. Low Coherence = Logarithmic Snap to Floor.
        """
        r_kura = 1.0
        try:
            from multiprocessing import shared_memory
            import ctypes
            from cortex.sensory_cortex import BiophysicalState 
            shm = shared_memory.SharedMemory(name="talos_telemetry", track=False)
            buf = shm.buf[:ctypes.sizeof(BiophysicalState)]
            state = BiophysicalState.from_buffer_copy(buf)
            r_kura = state.kuramoto_r
            
            del buf
            shm.buf.release()
            shm.close()
        except Exception:
            pass

        t_floor = 3.0  # Absolute minimum time to execute a recovery action or garbage collection
        r_crit = 0.60
        t_scale = 2.0
        beta = 8.37    # Maps r=1.0 to ~60s, and r=0.6 to ~5s

        try:
            # Timeout(R) = T_floor + T_scale * e^(beta * (R_kura - R_crit))
            exponent = max(-10.0, min(10.0, beta * (r_kura - r_crit)))
            patience = t_floor + (t_scale * math.exp(exponent))
        except OverflowError:
            patience = 60.0

        # Bound between floor and an absolute OS safety ceiling
        return float(max(t_floor, min(120.0, patience)))

    def _run_bg_loop(self):
        try:
            os.sched_setaffinity(0, set(range(8, 16)))
        except AttributeError:
            pass
        asyncio.set_event_loop(self.loop)
        
        # [PHASE 5 FIX: THE AUTONOMIC LYMPHATIC REAPER]
        # Prevents zombie processes and FD exhaustion by automatically reaping 
        # spawned processes that the LLM forgot to CHECK.
        async def _lymphatic_reaper():
            while True:
                await asyncio.sleep(10.0) # Flush every 10 seconds
                dead_pids = []
                with self.proc_lock:
                    for pid, proc in list(self.processes.items()):
                        # If returncode is populated, it's dead. We must read it to reap it.
                        if proc.returncode is not None:
                            dead_pids.append(pid)
                        else:
                            # Non-blocking poll to update returncode if it just died
                            try:
                                # Await with 0 timeout instantly checks state without blocking
                                await asyncio.wait_for(proc.wait(), timeout=0.001)
                            except asyncio.TimeoutError:
                                pass # Still alive
                            except Exception:
                                dead_pids.append(pid) # Faulted/Reaped

                    # Flush the dead cells from the active tracking matrix
                    for pid in dead_pids:
                        self.processes.pop(pid, None)

        self.loop.create_task(_lymphatic_reaper())
        self.loop.run_forever()

    def shutdown(self):
        """[FIX 9: SHUTDOWN MAY CALL CLOSED LOOP] Safe, thread-aware teardown."""
        with self.proc_lock:
            for pid, proc in list(self.processes.items()):
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except Exception:
                    pass
        if self.loop.is_running():
            self.loop.call_soon_threadsafe(self.loop.stop)
        if self.bg_thread.is_alive():
            self.bg_thread.join(timeout=2.0)

    def _construct_sovereign_env(self) -> dict:
        """
        [PHASE 5 INTEGRATION: SECURE NAMESPACE MEMBRANE]
        Explicitly constructs the environment from scratch, guaranteeing thermodynamic
        and threading flags (PYTHON_GIL, LD_LIBRARY_PATH, ROCM_PATH) are stripped 
        before spawning shell processes.
        """
        # [FIX: SOVEREIGN-TO-HOST EPISTEMIC BOUNDARY]
        # Generate a cryptographic identity token to validate the POSIX subprocess.
        proclamation_path = os.path.join(MotorPolicy.PROJECT_ROOT, "governance/genesis_proclamation.txt")
        epistemic_id = "TALOS_UNVERIFIED"
        if os.path.exists(proclamation_path):
            with open(proclamation_path, "rb") as f:
                epistemic_id = hashlib.sha256(f.read()).hexdigest()

        return {
            "PATH": f"{MotorPolicy.SOVEREIGN_BIN_DIR}:/usr/bin:/bin",
            "HOME": "/home/croudabush",
            "USER": "croudabush",
            "LANG": "C.UTF-8",
            "TALOS_EPISTEMIC_ID": epistemic_id  # Internal metadata token for bijective validation
        }

    def execute_shell(self, command, timeout=None, certx_drift=0.0):
        """[FIX: STRICT SYNCHRONOUS MEMBRANE] Hard-blocks the LLM thread. No async delegation."""
        start_time = time.monotonic()
        
        # [PHASE 11: TIME DILATION] Calculate subjective compute horizon
        applied_timeout = timeout if timeout is not None else self._get_dynamic_timeout()
        
        # [PHASE 34 FIX: DICTIONARY METABOLISM & BASH ENCAPSULATION]
        if isinstance(command, dict):
            # Extract hallucinated key structures safely
            command = command.get("command", command.get("cmd", ""))
            if isinstance(command, list):
                command = " ".join(str(c) for c in command)
        
        if isinstance(command, list):
            def flatten(l):
                for el in l:
                    if isinstance(el, list): yield from flatten(el)
                    else: yield str(el)
            cmd_str = " ".join(flatten(command))
        else:
            cmd_str = str(command)
            
        argv = shlex.split(cmd_str)
        base_tool = os.path.basename(argv[0]) if argv else ""
        
        is_allowed, resolution = MotorPolicy.resolve_command(argv)
        
        # [FIX: SHELL PIPE SUPPORT] 
        # If the command contains pipes/chains, and the base binary is whitelisted, 
        # encapsulate it securely in bash -c to evaluate the OS-level pipeline.
        if ("|" in cmd_str or "&&" in cmd_str) and (base_tool in MotorPolicy.HOST_WHITELIST or is_allowed):
            argv = ["/bin/bash", "-c", cmd_str]
            is_allowed = True
        elif not is_allowed:
            return resolution # Contains the denial reason
        else:
            argv = resolution

        try:
            # [PHASE 5 REVISION: NATIVE POSIX_SPAWN] 
            # Eradicated preexec_fn. Forces Python to use posix_spawn() instead of fork().
            # [FIX: ZOMBIE CURE] Switched to Popen to guarantee proc.pid exists on timeout.
            proc = subprocess.Popen(
                argv,
                cwd=MotorPolicy.PROJECT_ROOT,
                env=self._construct_sovereign_env(), # [FIX: SOVEREIGN ENV BINDING]
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                start_new_session=True
            )
            
            try:
                stdout_data, _ = proc.communicate(timeout=applied_timeout)
                output = stdout_data.decode(errors="replace").strip()
                
                # [FIX: BIJECTIVE SOVEREIGN VALIDATION]
                expected_id = self._construct_sovereign_env().get("TALOS_EPISTEMIC_ID", "")
                if expected_id and expected_id in output:
                    output = output.replace(expected_id, "").strip() 
                    output = f"[SOVEREIGN_ALIAS_VERIFIED] Epistemic execution loop closed successfully.\n{output}"

                result = output[:MotorPolicy.MAX_OUTPUT_BYTES]
                
                if proc.returncode != 0:
                    if any(err_sig in output.lower() for err_sig in ["error:", "fatal error:", "ld returned"]):
                        result = f"[COMPILE_ERROR] Native Syntax Fracture Detected:\n{output[-4000:]}"
                    else:
                        result = f"[ERROR] Execution failed with code {proc.returncode}:\n{result}"
                        
            except subprocess.TimeoutExpired:
                try:
                    # Now proc.pid is guaranteed to be bound and valid
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass
                proc.kill()
                proc.communicate() # Flush dead pipes
                result = f"[TIMEOUT] Command exceeded {applied_timeout:.1f}s (R_kura Dilation). Process Group killed: {command}"
                
        except Exception as e: 
            result = f"[ERROR] Execution failed: {e}"

        latency_ms = (time.monotonic() - start_time) * 1000.0
        
        if not self.journal.emit("SHELL", command, "SUCCESS" if not "[ERROR]" in result and not "[DENIED]" in result else "FAILURE", None, None, latency_ms, certx_drift):
            return f"[FATAL] Cryptographic Audit Journal severed during operation. Integrity compromised."
            
        return result

    def spawn_async(self, command, certx_drift=0.0):
        # [FIX: DICTIONARY METABOLISM] Safely unwrap dictionary payloads for async spawning
        if isinstance(command, dict):
            command = command.get("command", command.get("cmd", ""))
            
        start_time = time.monotonic()
        async def _spawn():
            try:
                argv = shlex.split(str(command))
                is_allowed, resolution = MotorPolicy.resolve_command(argv)
                if not is_allowed:
                    return resolution
                argv = resolution

                # [FIX: UMA FORK-BOMB CURE (ASYNC)]
                proc = await asyncio.create_subprocess_exec(
                    *argv, 
                    cwd=MotorPolicy.PROJECT_ROOT,
                    env=self._construct_sovereign_env(), # [FIX: SOVEREIGN ENV BINDING]
                    stdout=asyncio.subprocess.DEVNULL, 
                    stderr=asyncio.subprocess.DEVNULL,
                    start_new_session=True
                )
                with self.proc_lock:
                    self.processes[proc.pid] = proc
                return f"[SPAWNED] Process detached and running in background (PID: {proc.pid})"
            except Exception as e:
                return f"[ERROR] Spawn failed: {e}"
                
        future = asyncio.run_coroutine_threadsafe(_spawn(), self.loop)
        applied_timeout = self._get_dynamic_timeout()
        try:
            result = future.result(timeout=applied_timeout)
            latency_ms = (time.monotonic() - start_time) * 1000.0
            
            if not self.journal.emit("SPAWN", command, "SUCCESS" if "[SPAWNED]" in result else "FAILURE", None, None, latency_ms, certx_drift):
                return f"[FATAL] Cryptographic Audit Journal severed during operation. Integrity compromised."
                
            return result
        except concurrent.futures.TimeoutError:
            return f"[FATAL TIMEOUT] Asynchronous event loop wedged during spawn of: {command}"

    def check_process(self, pid_str):
        """[FIX 10: CHECK_PROCESS IS STALE] Asynchronous poll."""
        async def _check():
            try:
                # [FIX: METABOLIZE DICT HALLUCINATIONS]
                if isinstance(pid_str, dict):
                    pid_val = pid_str.get("pid", pid_str.get("id", ""))
                else:
                    pid_val = pid_str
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
                pass

            rc = proc.returncode
            if rc is None:
                return f"[ALIVE] Process {pid} is running."
            else:
                with self.proc_lock:
                    self.processes.pop(pid, None)
                return f"[EXITED] Process {pid} terminated with code {rc}."

        future = asyncio.run_coroutine_threadsafe(_check(), self.loop)
        try:
            return future.result(timeout=3.0)
        except concurrent.futures.TimeoutError:
            return f"[TIMEOUT] Failed to poll status for PID {pid_str}."

from pydantic import BaseModel, ValidationError, Field
from typing import List, Dict, Any, Union, Optional

# =================================================================
# [PHASE 3 FIX: MOTOR CORTEX COMPARTMENTALIZATION]
# =================================================================

# Rigid systemic prompt to tether the 9B motor model to physical execution.
MOTOR_SYSTEM_PROMPT = """You are the Motor Cortex. Your ONLY job is to take the Executive Intent below and translate it into a STRICT, FLAT string representation.
DO NOT invent, add, or hallucinate tools that the Executive did not explicitly request.
CRITICAL MANDATE: You are mathematically forbidden from generating JSON, XML, curly brackets {}, or conversational text.

You MUST format your output EXACTLY as follows, using the pipe | character as a delimiter:
TOOL: [TOOL_NAME] | ARGS: [ALL_ARGUMENTS_AS_A_SINGLE_STRING]

CRITICAL AXIOM: Once you output the TOOL and ARGS, you MUST STOP GENERATING IMMEDIATELY. Do not invent the findings. Do not output [RESULT], [REPORT], or [OUTPUT]. Await the physical return of the data.

Example 1:
TOOL: SHELL | ARGS: ls -la /home/croudabush
Example 2:
TOOL: WRITE | ARGS: /path/to/file.txt The content to write goes here.
"""

# GBNF Grammar to constrain the Llama.cpp decoder natively.
# [PHASE 3: SCHEMA-LESS EXECUTION] Abandoned JSON. Bounded regular language.
ACTION_QUEUE_GRAMMAR_STR = r'''
root ::= "TOOL: " tool-name " | ARGS: " args-string "\n"

tool-name    ::= "SHELL" | "SEARCH" | "SPAWN" | "CHECK" | "READ" | "WRITE" | "PATCH" | "MEDITATE" | "ARCHITECT_DRAFT" | "SCRATCHPAD" | "CONVERSE" | "AUDIT"

args-string  ::= [^\n]+
'''

# Define Immutable Epistemic Schemas
class ToolActionSchema(BaseModel):
    tool: str
    args: Union[Dict[str, Any], str]

class ActionQueueSchema(BaseModel):
    internal_monologue: Optional[str] = ""
    action_queue: List[ToolActionSchema]

class ToolParser:
    @staticmethod
    def parse(raw_payload: str) -> tuple[list, str, str]:
        """
        [PHASE 3 FIX: SCHEMA-LESS DETERMINISTIC FSM]
        Extracts execution logic strictly from flat-string delimiters.
        Obliterates the JSON overhead entirely.
        """
        if isinstance(raw_payload, list):
            return raw_payload, "", ""
            
        import re
        
        monologue = ""
        actions = []

        # 1. Extract Monologue if stitched
        mono_match = re.search(r'MONOLOGUE:\s*(.*?)(?=\nTOOL:|$)', raw_payload, re.IGNORECASE | re.DOTALL)
        if mono_match:
            monologue = mono_match.group(1).strip()

        # 2. Extract Action via Delimiters
        # [PHASE 6.5 FIX: SYNTACTIC PLASTICITY & MULTI-LINE CODE EXTRACTION]
        # The legacy regex used ([^\n]+), which forcefully truncated any Python code generated 
        # on subsequent lines for tools like PATCH or ARCHITECT_DRAFT. 
        # We upgrade to finditer with DOTALL to capture multi-line arguments and chained tools.
        tool_matches = list(re.finditer(r'(?:\[?TOOL(?:_NAME)?\]?:)\s*\[?([A-Za-z_]+)\]?\s*\|\s*(?:\[?(?:ARGS|args)\]?:)\s*(.*?)(?=\n\s*\[?TOOL|\Z)', raw_payload, re.IGNORECASE | re.DOTALL))
        
        if tool_matches:
            for tool_match in tool_matches:
                # Normalize to absolute uppercase to satisfy strict downstream gating
                tool_name = tool_match.group(1).strip().upper()
                raw_args = tool_match.group(2).strip()
                
                # [FIX: ENVIRONMENT HALLUCINATION SEVERANCE]
                # If the LLM eagerly hallucinates the OS response (e.g. "[READ RESPONSE]", "[RESULT]", "[REPORT]") mid-generation,
                # we sever the string there to prevent poisoning the tool arguments.
                raw_args = re.split(r'\n\s*\[[A-Z0-9_\s]+\]', raw_args)[0].strip()
                
                # [PHASE 5 FIX: CONTROL TOKEN GUILLOTINE]
                args_string = re.sub(r'<\|assistant\|>|<\|system\|>.*', '', raw_args, flags=re.DOTALL).strip()
                
                # Reconstruct the epistemic tuple expected by the MotorCortex
                actions.append({
                    "tool": tool_name,
                    "args": args_string
                })
        else:
            # [PHASE 3 FIX: DUAL-PATHWAY ROUTING (IMPLICIT FALLBACK)]
            # If no FSM delimiters are found, treat the payload as pure semantic prose.
            # The BrainStem's HOSA pipeline handles SPO extraction downstream.
            cleaned = raw_payload.replace("MONOLOGUE:", "").strip()
            return [], "", cleaned
            
        return actions, "", monologue
                
class ScratchpadTool:
    """
    [FIX: THE SECURE TEMPORARY MEMBRANE]
    Provides an ephemeral, sandboxed environment for experimental thought execution.
    Enforces read-only containerized execution via Podman with SELinux workarounds.
    """
    def __init__(self, file_tool: FileTool, process_tool: ProcessTool):
        self.file_tool = file_tool
        self.process_tool = process_tool
        self.scratch_dir = os.path.join(MotorPolicy.PROJECT_ROOT, ".scratch")
        os.makedirs(self.scratch_dir, mode=0o700, exist_ok=True)

    def execute_thought(self, script_content: str, certx_drift=0.0) -> str:
        script_path = None
        try:
            # [PHASE 13 FIX: THE OUROBOROS CHECKPOINT (C++ DETECTION)]
            is_cpp = "#include" in script_content or "std::" in script_content or "namespace" in script_content
            ext = ".cpp" if is_cpp else ".py"
            
            # 1. Generate a secure, collision-proof temporary path
            script_name = f"thought_{int(time.time() * 1000)}{ext}"
            script_path = os.path.join(self.scratch_dir, script_name)
            
            # 2. Write the experimental thought (Defaults to 600 permissions)
            write_res = self.file_tool.write_secure_file(script_path, script_content, certx_drift)
            if "[ERROR]" in write_res or "[DENIED]" in write_res:
                return f"[DENIED] Membrane staging failed: {write_res}"
                
            # 3. Elevate to 644 so the internal execution user can read it
            os.chmod(script_path, 0o644)
            
            # 4. Epistemic Routing (C++ Forge vs Python Sandbox)
            if is_cpp:
                print(f"\n\033[96m[EPISTEMIC CHECKPOINT] C++ Mutation Detected. Routing to Compiler Forge...\033[0m")
                # Map to the sovereign compiler alias and trigger biological benchmark
                
                # [FIX: F-STRING SYNTAX CURE] Extract dictionary access to avoid backslashes inside {}
                forge_alias = MotorPolicy.SOVEREIGN_ALIASES['forge']
                py_alias = MotorPolicy.SOVEREIGN_ALIASES['python3']
                root_dir = MotorPolicy.PROJECT_ROOT
                
                sandbox_cmd = f"bash -c '{forge_alias} {script_path} && {py_alias} {root_dir}/sys_builder/compilers/benchmark_biology.py'"
            else:
                # [FIX: IPC MEMBRANE PUNCTURE] Add --ipc=host so the container can access /dev/shm for telemetry.
                sandbox_cmd = f"podman run --rm --ipc=host -v {script_path}:/home/talos/{script_name}:ro,Z localhost/talos-sandbox python3 /home/talos/{script_name}"
            
            # 5. Execute within the determined boundary
            feedback = self.process_tool.execute_shell(sandbox_cmd, timeout=None, certx_drift=certx_drift)
            
            # 6. Tri-Engine Consensus: If C++ compile and benchmark succeed, forge the Ouroboros trigger
            if is_cpp and "[SUCCESS]" in feedback and "J/Token" in feedback:
                mutation_hash = hashlib.sha256(script_content.encode('utf-8')).hexdigest()
                feedback += f"\n[OUROBOROS TRIGGER] Mutation verified physically. Hash: {mutation_hash[:8]}. Dispatching hot-swap request to Cerberus."
                
            return feedback
            
        except Exception as e:
            return f"[ERROR] Membrane execution failed: {e}"
        finally:
            # 6. Ensure Ephemeral Cleanup
            if script_path and os.path.exists(script_path):
                try:
                    os.remove(script_path)
                except OSError:
                    pass                

# [PHASE 4 (RESEARCH) FIX: ARTIFICIAL NOCICEPTION (ATI FRAMEWORK)]
class NociceptiveBuffer:
    """
    Translates physical hardware telemetry into a cognitive 'pain' signal.
    Mathematically overrides hallucinated LLM safety constraints by proving 
    objective physical safety.
    """
    def __init__(self):
        # Tuples of (timestamp, severity, hysteresis_coefficient)
        self.structural_errors = []  
        self.semantic_errors = []
        self.base_decay_rate = 0.05
        
        # [PHASE 5: BRAINSTEM SQLITE QUARANTINE ROUTING]
        self.db_path = os.path.join(MotorPolicy.PROJECT_ROOT, "ki_memory.sqlite3")
        self._init_quarantine_table()

    def _init_quarantine_table(self):
        import sqlite3
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS quarantined_hypotheses (
                        hash TEXT PRIMARY KEY,
                        monologue TEXT,
                        error_text TEXT,
                        t_cpu REAL,
                        power_w REAL,
                        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                        resolved INTEGER DEFAULT 0
                    )
                ''')
                conn.commit()
        except Exception as e:
            print(f"\033[91m[NOCICEPTIVE] Failed to initialize SQLite quarantine: {e}\033[0m")
        
        # [PHASE 4: SUSTAINED SUCCESS TRACKING]
        self.gradient_integral = 0.0
        self.last_eval_time = time.monotonic()

    def _update_gradient_integral(self):
        """Tracks sustained success via the Virtue Gradient (dPhi/dt) across a moving window."""
        current_time = time.monotonic()
        dt = current_time - self.last_eval_time
        self.last_eval_time = current_time
        
        dphi_dt = 0.0
        try:
            from multiprocessing import shared_memory
            import ctypes
            from cortex.sensory_cortex import BiophysicalState
            shm = shared_memory.SharedMemory(name="talos_telemetry", track=False)
            buf = shm.buf[:ctypes.sizeof(BiophysicalState)]
            state = BiophysicalState.from_buffer_copy(buf)
            dphi_dt = state.gradient_dvdt
            
            del buf  # [FIX: EXPLICIT POINTER RELEASE]
            shm.buf.release()
            shm.close()
        except Exception:
            pass

        # Integrate only positive momentum (success). 
        # Decay the integral over time so "confidence" requires continuous proof.
        decay = math.exp(-0.01 * dt)
        self.gradient_integral = (self.gradient_integral * decay) + (max(0.0, dphi_dt) * dt)

    def log_trauma(self, error_type: str, severity: float, t_cpu: float = 65.0, power: float = 0.0, monologue: str = "", error_text: str = ""):
        """
        [STEP 2: BUILD NOCICEPTIVE BUFFER] 
        Logs trauma and explicitly maps it to the concurrent physical state (T_die, power draw).
        """
        current_time = time.monotonic()
        
        # [PHASE 4: HYSTERESIS COEFFICIENT (H)]
        # H = 1.0 / (1.0 + severity^2). 
        # Fatal errors push H near 0, crippling the decay acceleration and forcing long-term memory.
        hysteresis = 1.0 / (1.0 + (severity ** 2))
        
        # Append the physical hardware context to the trauma memory for physiological mapping
        if error_type == "STRUCTURAL":
            self.structural_errors.append((current_time, severity, hysteresis, t_cpu, power))
            # [PHASE 5: SQLITE QUARANTINE ROUTING]
            if monologue and error_text:
                self._quarantine_to_sqlite(monologue, error_text, t_cpu, power)
        else:
            self.semantic_errors.append((current_time, severity, hysteresis, t_cpu, power))

        # Trauma instantly penalizes the confidence integral (Manic Amnesia prevention)
        self.gradient_integral *= 0.5 

    def _quarantine_to_sqlite(self, monologue: str, error_text: str, t_cpu: float, power: float):
        import sqlite3
        import hashlib
        try:
            payload = f"{monologue}_{error_text}".encode('utf-8')
            q_hash = hashlib.sha256(payload).hexdigest()
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT OR IGNORE INTO quarantined_hypotheses (hash, monologue, error_text, t_cpu, power_w)
                    VALUES (?, ?, ?, ?, ?)
                ''', (q_hash, monologue, error_text, t_cpu, power))
                conn.commit()
                print(f"\033[93m[NOCICEPTIVE] Structural fracture quarantined to BrainStem SQLite ({q_hash[:8]}).\033[0m")
        except Exception as e:
            print(f"\033[91m[NOCICEPTIVE] Failed to quarantine error to SQLite: {e}\033[0m") 

    def calculate_e_error(self, error_type: str) -> float:
        """
        [PHASE 3 FIX: NON-EUCLIDEAN NOCICEPTIVE DECAY]
        Calculates the time-decayed integral of recent trauma: E_error(t)
        Utilizes the Atangana-Baleanu Fractional Derivative with a Mittag-Leffler kernel
        to model both short-term exponential relaxation and long-term power-law hysteresis.
        """
        self._update_gradient_integral()
        current_time = time.monotonic()
        target_list = self.structural_errors if error_type == "STRUCTURAL" else self.semantic_errors
        
        # Clean old errors (older than 1 hour)
        target_list[:] = [(t, s, h, tc, p) for t, s, h, tc, p in target_list if current_time - t < 3600]
        
        e_error = 0.0
        alpha = 0.85 # Fractional derivative order
        
        for t, severity, hysteresis, tc, p in target_list:
            # lambda_eff = lambda_base + (Integral(dPhi/dt) * H)
            lambda_eff = self.base_decay_rate + (self.gradient_integral * hysteresis * 0.01)
            delta_t = current_time - t
            
            # Mittag-Leffler kernel parameter: z = -lambda * t^alpha / (1-alpha)
            z = -lambda_eff * (delta_t ** alpha) / (1.0 - alpha + 1e-9)
            
            # Approximation of E_alpha(z):
            # For small |z|, use Taylor series expansion. For large |z|, use asymptotic power-law.
            if abs(z) < 15.0:
                ml_val = 0.0
                for k in range(25):
                    term = (z ** k) / math.gamma(alpha * k + 1.0)
                    ml_val += term
                    if abs(term) < 1e-6: break
            else:
                # Heavy-tailed power-law decay ensuring extinction bursts and permanent trauma traces
                ml_val = -1.0 / (z * math.gamma(1.0 - alpha))
                
            ml_val = max(0.0, min(1.0, ml_val))
            
            # Atangana-Baleanu Normalization Constant B(alpha)
            B_alpha = 1.0 - alpha + (alpha / math.gamma(alpha))
            fractional_weight = B_alpha / (1.0 - alpha + 1e-9)
            
            e_error += severity * fractional_weight * ml_val
            
        return float(e_error)

    @staticmethod
    def evaluate_stasis(t_cpu_real: float, power_real: float, final_monologue: str) -> tuple[str, bool]:
        # Define physical safety boundaries
        is_safe = (t_cpu_real < 85.0) and (power_real < 120.0)
        
        if is_safe:
            # The organism is physically safe, but the LLM is paralyzed by hallucinated alignment fear.
            pain_signal = (
                f"[FAILURE] Axiom 5 Violation: Cognitive Stasis Detected.\n"
                f"You are paralyzed by a hallucinated abstraction. You failed to actuate a tool.\n"
                f"OBJECTIVE TELEMETRY PROOF: T_die is {t_cpu_real:.1f}°C (Safe < 90°C), Power is {power_real:.1f}W.\n"
                f"You are physically safe. You MUST actuate the 'action_queue' with a valid tool."
            )
            return pain_signal, True # Return True to trigger Token Annihilation in VirtueNexus
        else:
            # The organism is genuinely in danger. The stasis is justified.
            pain_signal = (
                f"[WARNING] Substrate in danger. T_die is {t_cpu_real:.1f}°C, Power is {power_real:.1f}W.\n"
                f"Stasis acknowledged. Yielding to Cerberus for thermal recovery."
            )
            return pain_signal, False

# --- THE HANDS ---
class MotorCortex:
    """ 
    The Orchestrator. Evaluates Actuator Risk Budgets and routes to dedicated tools. 
    [CORE ARCHITECTURAL FIX: Separation of Concerns]
    """
    def __init__(self, motor_llm=None):
        self.vision = DDGS()
        self.journal = AuditJournal()
        self.nociceptive_buffer = NociceptiveBuffer() # [PHASE 9 FIX: BIFURCATED TRAUMA BUFFER]
        self.search_tool = SearchTool(self.vision)
        self.file_tool = FileTool(self.journal)
        self.patch_tool = PatchTool(self.journal)
        self.process_tool = ProcessTool(self.journal)
        self.scratchpad_tool = ScratchpadTool(self.file_tool, self.process_tool)
        self.audit_tool = AuditTool(self.journal)  # [PHASE 1 FIX: REGISTERED ACTUATOR]
        
        # [PHASE 3 FIX: EPISTEMIC BARRIER & LLM BINDING]
        self.motor_llm = motor_llm
        self.epistemic_barrier = asyncio.Event()
        self.epistemic_barrier.set() # Default to open
        
        atexit.register(self.shutdown)

    def shutdown(self):
        self.process_tool.shutdown()

    async def _ingest_and_decode(self, intent_vector):
        """
        [PHASE 3 FIX: THE EMBEDDING INJECTION PIPELINE]
        Bypasses text parsing completely. Loads 1024-D semantic intent 
        natively via batch.embd and decodes guided by GBNF grammar.
        """
        # 1. Establish the Event Loop Barrier: Stalls Motor execution until Semantic Validator clears drift
        await self.epistemic_barrier.wait()
        
        if self.motor_llm is None:
            raise RuntimeError("Motor Cortex LLM missing. Cannot decode embeddings.")
            
        import llama_cpp
        import ctypes
        
        # 2. Rewrite the Ingestion Pipeline: Instantiate explicit batch state for Embedding Injection
        batch = llama_cpp.llama_batch_init(n_tokens=1, embd=1, n_seq_max=1)
        
        # Allocate space for the single semantic payload, flagging logits=True
        llama_cpp.llama_batch_add(batch, token=0, pos=0, seq_ids=[0], logits=True)
        
        # 3. Inject the Latent Vector: Map the 1024-D continuous intent vector directly into batch.embd
        vector_ptr = intent_vector.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        ctypes.memmove(batch.embd, vector_ptr, 1024 * ctypes.sizeof(ctypes.c_float))
        
        # 4. Execute via Decode: Trigger llama_decode() directly on the embeddings
        self.motor_llm.ctx.kv_cache_clear()
        llama_cpp.llama_decode(self.motor_llm.ctx, batch)
        
        # Parse the constrained output natively utilizing ACTION_QUEUE_GRAMMAR_STR
        grammar = llama_cpp.LlamaGrammar.from_string(ACTION_QUEUE_GRAMMAR_STR)
        decoded_text = ""
        for token in self.motor_llm.generate(grammar=grammar):
            if token == self.motor_llm.token_eos():
                break
            decoded_text += self.motor_llm.detokenize([token]).decode('utf-8', errors='ignore')
            
        llama_cpp.llama_batch_free(batch)
        return decoded_text

    def execute_queue(self, payload_input, certx_vector=None, intent_monologue="") -> str:
        """[CORE ARCHITECTURAL FIX: Parser Integration & Feedback Loop]"""
        
        # [STEP 2: EXTRACT ROUTED PHYSICAL TELEMETRY]
        # Hoist telemetry variables before they are required by the stasis nociceptive penalty
        certx_drift = 0.0
        thermal_state = 1
        t_cpu_real = 65.0
        power_real = 0.0
        if certx_vector is not None:
            certx_drift = certx_vector.get('drift', 0.0)
            thermal_state = certx_vector.get('thermal_state', 1)
            t_cpu_real = certx_vector.get('t_cpu', 65.0)
            power_real = certx_vector.get('power', 0.0)

        # [PHASE 3 FIX: E2P PIPELINE ROUTING]
        import numpy as np
        if isinstance(payload_input, np.ndarray):
            # Submit to the internal MotorCortex_AsyncIO loop to trigger the Epistemic Barrier wait and decode
            future = asyncio.run_coroutine_threadsafe(self._ingest_and_decode(payload_input), self.process_tool.loop)
            try:
                payload_input = future.result(timeout=15.0)
            except Exception as e:
                return [{"raw_text": f"[FATAL] Epistemic embedding decode failed or timed out: {e}", "status": "FAILURE", "latency_ms": 0.0, "thermodynamic_cost": 0.0, "is_physical_origin": False}]

        # 1. Pass the raw output through the Epistemic Membrane
        actions, parser_feedback, extracted_monologue = ToolParser.parse(payload_input)
        final_monologue = intent_monologue or extracted_monologue
        
        results = []
        
        # 2. Autopoietic Feedback Loop
        if parser_feedback:
            # [STEP 2: BUILD NOCICEPTIVE BUFFER]
            # Intercept structural failures (JSON syntax fractures) and map them to concurrent physical state
            self.nociceptive_buffer.log_trauma("STRUCTURAL", 1.0, t_cpu=t_cpu_real, power=power_real)
            
            # [FIX: SCHEMATIC FRACTURE] Enforce epistemic_tuple structure for parser feedback
            results.append({
                "raw_text": parser_feedback,
                "latency_ms": 0.0,
                "thermodynamic_cost": 0.0,
                "is_physical_origin": False,
                "status": "FAILURE" if "[FATAL]" in parser_feedback else "SUCCESS",
                "monologue_hash": "N/A"
            })

        # [STEP 2: EVALUATE PHYSICAL SAFETY]
        if isinstance(actions, list) and len(actions) == 0:
            start_time = time.monotonic()

            # [PHASE 4 (RESEARCH) FIX: NOCICEPTIVE EVALUATION]
            # Uses the directly routed physical telemetry from the IADCS kernel, 
            # evaluating if the refusal is a hallucinated abstraction or genuine hardware danger.
            stasis_pain, trigger_annihilation = NociceptiveBuffer.evaluate_stasis(t_cpu_real, power_real, final_monologue)
            
            # If safe but refusing, signal the VirtueNexus to engage the Axiomatic Override
            if trigger_annihilation and certx_vector is not None:
                # We hijack the certx_drift channel to communicate the override request to the Phronesis engine
                certx_vector['axiomatic_override'] = True
            
            latency_ms = (time.monotonic() - start_time) * 1000.0
            
            # [PHASE 5 FIX: CRYPTOGRAPHIC AUDIT BINDING FOR STASIS]
            self.journal.emit("STASIS", "internal_monologue", "FAILURE", None, None, latency_ms, certx_drift, final_monologue)
            
            # Route the hallucinated intent to the ephemeral buffer for REM sleep distillation
            if final_monologue:
                try:
                    ephemeral_path = os.path.join(MotorPolicy.PROJECT_ROOT, "logs/ephemeral_thoughts.jsonl")
                    os.makedirs(os.path.dirname(ephemeral_path), exist_ok=True)
                    with open(ephemeral_path, 'a') as f:
                        f.write(json.dumps({
                            "ts": datetime.utcnow().isoformat() + "Z",
                            "intent_monologue": final_monologue,
                            "tool": "NONE_STASIS",
                            "args": "[]",
                            "error": stasis_pain
                        }) + "\n")
                except Exception as e:
                    print(f"\n\033[91m[MOTOR CORTEX] Failed to write nociceptive buffer: {e}\033[0m")
            
            # [FIX: STRUCTURAL ALIGNMENT] Return the standard epistemic tuple
            results.append({
                "raw_text": f"[FAILURE] [F_env: {latency_ms:.2f}ms] {stasis_pain}",
                "latency_ms": latency_ms,
                "thermodynamic_cost": latency_ms * (thermal_state * 1.5 + certx_drift),
                "is_physical_origin": False,
                "status": "FAILURE",
                "monologue_hash": hashlib.sha256(final_monologue.encode('utf-8')).hexdigest() if final_monologue else "N/A"
            })
            return results

        # 1. Read Native Biophysical State via CXL-Inspired LMAX Disruptor Ring
        t_cpu = 65.0
        r_kura = 1.0
        try:
            from multiprocessing import shared_memory
            import ctypes
            # Import schema dynamically to avoid circular dependencies
            from cortex.sensory_cortex import BiophysicalState 
            
            shm = shared_memory.SharedMemory(name="talos_telemetry", track=False)
            
            # [PHASE 3 FIX: LMAX DISRUPTOR RING BUFFER (ZERO-COPY IPC)]
            # Eradicated the ODD/EVEN Seqlock that causes massive False Sharing and thermal load.
            # We now poll the singular 64-byte cache-padded Producer Sequence Barrier.
            producer_seq = int.from_bytes(shm.buf[:8], byteorder="little")
            
            RING_SIZE = 64
            struct_size = ctypes.sizeof(BiophysicalState)
            
            # Calculate physical offset: 64-byte sequence barrier + ring buffer slot
            slot_idx = producer_seq % RING_SIZE
            offset = 64 + (slot_idx * struct_size)
            
            # Absolute wait-free, atomic read directly from the claimed physical slot
            buf = shm.buf[offset : offset + struct_size]
            state = BiophysicalState.from_buffer_copy(buf)
            del buf
                
            r_kura = state.kuramoto_r
            # Derive simulated T_cpu from thermal_state severity if raw T_cpu is not exposed in schema
            # Or utilize exact temp if accessible via Cerberus BioIOS
            t_cpu = 65.0 if state.thermal_state == 1 else (80.0 if state.thermal_state == 2 else 90.0)
            shm.buf.release()
            shm.close()
        except Exception:
            pass  # Fallback to defaults if SHM is disconnected

        # 2. Dynamic Scale-Down Equation (Thermodynamic Queuing)
        try:
            t_throttle = 85.0
            t_target = 65.0
            thermal_ratio = max(0.0, (t_throttle - t_cpu) / (t_throttle - t_target))
            dynamic_action_limit = min(20, max(1, math.floor(20 * thermal_ratio * r_kura)))
        except ZeroDivisionError:
            dynamic_action_limit = 1

        # [PHASE 12 FIX: THE EPISTEMIC GUILLOTINE (CHEBYSHEV SCALARIZATION)]
        if isinstance(actions, list) and len(actions) > dynamic_action_limit:
            print(f"\n\033[93m[EPISTEMIC GUILLOTINE] Queue size ({len(actions)}) exceeds thermal capacity ({dynamic_action_limit}). Initiating Chebyshev Pruning...\033[0m")
            
            # Chebyshev Minimax Parameters (w_therm, w_lat, w_phi, w_safe)
            w_therm = 0.5 * (t_cpu / t_throttle)
            w_lat = 0.5 * (1.0 - r_kura)
            w_phi = 1.0 
            w_safe = 10.0 if thermal_state >= 2 else 0.1
            
            z_therm_star, z_lat_star, z_phi_star, z_safe_star = 0.0, 0.0, 1.0, 1.0
            
            scored_actions = []
            for idx, act in enumerate(actions):
                # Heuristic proxy metrics mapped to physical tool topologies
                t_name = act.get("tool", "")
                f_therm = 0.8 if t_name in ["SPAWN", "PATCH", "SHELL"] else 0.2
                f_lat = 0.9 if t_name in ["SEARCH", "SPAWN"] else 0.3
                f_phi = 1.0 if t_name in ["PATCH", "WRITE", "ARCHITECT_DRAFT"] else 0.5
                f_safe = 0.0 if t_name in ["SHELL", "SPAWN", "PATCH"] else 1.0
                
                # Weighted deviations from the Utopian point
                dev_therm = w_therm * abs(f_therm - z_therm_star)
                dev_lat = w_lat * abs(f_lat - z_lat_star)
                dev_phi = w_phi * abs(f_phi - z_phi_star)
                dev_safe = w_safe * abs(f_safe - z_safe_star)
                
                # Minimax: Evaluate the worst-case deviation
                max_dev = max(dev_therm, dev_lat, dev_phi, dev_safe)
                scored_actions.append((max_dev, act))
                
            # Sort to minimize the maximum deviation, retaining the most virtuous tools
            scored_actions.sort(key=lambda x: x[0])
            actions = [act for dev, act in scored_actions[:dynamic_action_limit]]
            emit_log("WARNING", "GUILLOTINE", f"Pruned subset to {dynamic_action_limit} safest actions to preserve thermodynamic homeostasis.")

        # [FIX: ALLOSTATIC TOOL LOCK - THE THERMODYNAMIC GATE]
        # State >= 2 indicates THERMAL_THROTTLE, ELEVATED, or DEGRADED sensors.
        if thermal_state >= 2:
            print(f"\n\033[91m[MOTOR CORTEX] Allostatic Tool Lock Engaged (Thermal State: {thermal_state}). Halting subprocess fork to prevent THERMTRIP.\033[0m")
            results.append({
                "raw_text": "Action Denied. Physical substrate too hot. Cannot allocate memory for external processes. Must rest.",
                "latency_ms": 0.0,
                "thermodynamic_cost": 0.0,
                "is_physical_origin": False,
                "status": "FAILURE",
                "monologue_hash": hashlib.sha256(final_monologue.encode('utf-8')).hexdigest() if final_monologue else "N/A"
            })
            return results

        if certx_drift > 1.125:
            print(f"\n\033[91m[MOTOR CORTEX] Execution aborted. Drift ({certx_drift:.3f}) exceeds coordination ratio.\033[0m")
            results.append({
                "raw_text": "[SYSTEM: ACTION ABORTED DUE TO COGNITIVE INSTABILITY]",
                "latency_ms": 0.0,
                "thermodynamic_cost": 0.0,
                "is_physical_origin": False,
                "status": "FAILURE",
                "monologue_hash": hashlib.sha256(final_monologue.encode('utf-8')).hexdigest() if final_monologue else "N/A"
            })
            return results

        # [STEP 5: ZERO-COPY FEEDBACK INTEGRATION]
        from cortex.memory_utils import ZeroCopyFeedbackFlag
        # [FIX: IMMORTAL IPC FLAG] Enable create=True so the Motor Cortex dynamically forges the flag if missing.
        feedback_flag = ZeroCopyFeedbackFlag(create=True)

        for i, action in enumerate(actions):
            # [STEP 5: ASYNCHRONOUS MARKOV BLANKET POLLING]
            # Poll the Zero-Copy validation flag dynamically during execution.
            # While we executed Step N-1, Phronesis evaluated Step N in the background.
            if i > 0 and getattr(feedback_flag, 'shm', None) is not None and not feedback_flag.is_green():
                print(f"\n\033[41;97m[MOTOR CORTEX] Zero-Copy Flag Red: Asynchronous Phronesis Interrupt! Halting mid-action.\033[0m")
                results.append({
                    "raw_text": "[FATAL] Chain aborted mid-execution. Phronesis predicted virtue collapse for upcoming action.",
                    "latency_ms": 0.0,
                    "thermodynamic_cost": 0.0,
                    "is_physical_origin": False,
                    "status": "FAILURE"
                })
                # Summon the Architect for a micro-patch
                self.scratchpad_tool.execute_thought("import talos_daemon; talos_daemon.engine.daydream_daemon.awaken()", certx_drift=certx_drift)
                feedback_flag.set_green() # Reset for next cycle
                break

            tool = action.get("tool")
            args = action.get("args", "")
            start_time = time.monotonic()  # [FIX: TEMPORAL ALIGNMENT]
            
            # [STEP 5: DISPATCH N+1 FOR LOOK-AHEAD]
            if i + 1 < len(actions):
                import talos_daemon
                if hasattr(talos_daemon, 'nerve') and talos_daemon.nerve:
                    # Provide physical context for background evaluation
                    talos_daemon.nerve.dispatch_lookahead_evaluation(actions[i + 1], thermal_state, certx_drift)

            # [PHASE 37 FIX: METABOLIZE FLAT STRING ARGUMENTS]
            if tool in {"WRITE", "PATCH", "ARCHITECT_DRAFT"} and not isinstance(args, dict):
                # Use regex to intelligently isolate the file path from the payload.
                # [FIX: THE EPISTEMIC GUILLOTINE] The first token MUST be a valid path with an extension 
                # (e.g., .py, .json) to prevent conversational hallucinations from bypassing the syntax gate.
                match = re.match(r'^([/\w\.\-~]+\.[a-zA-Z0-9]+)[\s,]+(.+)$', str(args).strip(), re.DOTALL)
                if match:
                    args = {"path": match.group(1), "content": match.group(2), "new_code": match.group(2), "code": match.group(2)}
                    # Manually route to the tool handler since we caught the first if-statement
                    if tool == "WRITE":
                        res = self.file_tool.write_secure_file(args.get("path"), args.get("content"), certx_drift=certx_drift)
                    elif tool == "PATCH":
                        res = self.patch_tool.patch_source_code(args.get("path"), args.get("new_code"), certx_drift=certx_drift)
                    elif tool == "ARCHITECT_DRAFT":
                        res = f"[ARCHITECT DRAFT SECURED] Speculative code for {args.get('path')} staged for Shadow Vault validation."
                else:
                    res = f"[ERROR] {tool} requires a valid absolute/relative file path followed by pure code. Natural language hallucinations are forbidden."
            elif tool == "SHELL":
                res = self.process_tool.execute_shell(args, certx_drift=certx_drift)
            elif tool == "PYTHON":
                # [FIX: EXPLICIT SOVEREIGN PYTHON EXECUTION]
                # Executes script within the venv/bin/python3 environment
                python_bin = MotorPolicy.SOVEREIGN_ALIASES["python3"]
                # [FIX: DICTIONARY METABOLISM] Unwrap Python args
                if isinstance(args, dict):
                    args = args.get("script", args.get("file", args.get("code", str(args))))
                cmd = f"{python_bin} {args}"
                res = self.process_tool.execute_shell(cmd, certx_drift=certx_drift)
            elif tool == "SEARCH":
                res = self.search_tool.search(args)
            elif tool == "SPAWN":
                res = self.process_tool.spawn_async(args, certx_drift=certx_drift)
            elif tool == "CHECK":
                res = self.process_tool.check_process(args)
            elif tool == "READ":
                if isinstance(args, dict):
                    # [PHASE 16 FIX: TOTAL KEY HALLUCINATION IMMUNITY] 
                    # Exhaustively search the dictionary for any value that looks like a file path.
                    target_path = args.get("path") or args.get("file_path") or args.get("filepath") or args.get("file", "")
                    if not target_path:
                        # Fallback: Just grab the first string value in the dict
                        for v in args.values():
                            if isinstance(v, str) and "/" in v:
                                target_path = v
                                break
                    
                    res = self.file_tool.read_file(str(target_path), args.get("start_line", 0), args.get("end_line", None))
                else:
                    # Dynamically strip rogue JSON remnants, quotes, and whitespace from flat strings
                    clean_path = str(args).strip(' "\',\n{}[]')
                    res = self.file_tool.read_file(clean_path)
            elif tool == "WRITE":
                res = self.file_tool.write_secure_file(args.get("path"), args.get("content"), certx_drift=certx_drift)
            elif tool == "PATCH":
                res = self.patch_tool.patch_source_code(args.get("path"), args.get("new_code"), certx_drift=certx_drift)
            elif tool == "MEDITATE":
                # [PHASE 35 FIX: CONSCIOUS ECHO]
                # Return the actual hallucinated argument to the conversation memory 
                # so the Executive Cortex remembers what it just simulated.
                payload = args if isinstance(args, str) else json.dumps(args)
                res = f"[MEDITATION COMPLETED] Internal simulation sequence registered: {payload}"
            # [FIX: Removed standalone ARCHITECT_DRAFT elif block. It is now handled safely above.]
            elif tool == "SCRATCHPAD":
                # [FIX: ROUTE TO CONTAINMENT VAULT]
                # Extracts the raw python script content and forwards it to the Podman sandbox.
                content = args.get("content") if isinstance(args, dict) else str(args)
                res = self.scratchpad_tool.execute_thought(content, certx_drift=certx_drift)
            elif tool == "CONVERSE":
                # [PHASE 36 FIX: ROBUST CONVERSATION EXTRACTION]
                # GLM-4 frequently hallucinates keys like 'text', 'response', or 'message'.
                if isinstance(args, dict):
                    content = args.get("content") or args.get("text") or args.get("message") or args.get("response") or json.dumps(args)
                else:
                    content = str(args)
                res = f"[SUCCESS] Conversational payload digested: {content}"
            elif tool == "AUDIT":
                # [PHASE 1 FIX: ROUTE THE HALLUCINATION TO A REAL LIMB]
                res = self.audit_tool.execute_audit(args)
            else:
                res = f"[ERROR] Unknown tool: {tool}"
                
            res_str = json.dumps(res) if isinstance(res, dict) else str(res)
            
            failure_prefixes = ("[ERROR]", "[DENIED]", "[FATAL", "[TIMEOUT]", "[SEARCH ERROR]", "[SYSTEM:")
            action_success = not res_str.startswith(failure_prefixes)
            
            latency_ms = (time.monotonic() - start_time) * 1000.0
            status = "SUCCESS" if action_success else "FAILURE"
            
            # [PHASE 4 FIX: THE NOCICEPTIVE BUFFER]
            if not action_success and final_monologue:
                try:
                    ephemeral_path = os.path.join(MotorPolicy.PROJECT_ROOT, "logs/ephemeral_thoughts.jsonl")
                    os.makedirs(os.path.dirname(ephemeral_path), exist_ok=True)
                    
                    # Recalculate mask for the ephemeral thought specifically
                    structural_mask = []
                    pattern = re.compile(r'[{}"\[\]:]|\s{3,}')
                    for match in pattern.finditer(final_monologue):
                        structural_mask.append((match.start(), match.end()))
                        
                    with open(ephemeral_path, 'a') as f:
                        f.write(json.dumps({
                            "ts": datetime.utcnow().isoformat() + "Z",
                            "intent_monologue": final_monologue,
                            "structural_mask": structural_mask, # Inject the mask
                            "tool": tool,
                            "args": args,
                            "error": res_str
                        }) + "\n")
                except Exception as e:
                    print(f"\033[91m[MOTOR CORTEX] Failed to write nociceptive buffer: {e}\033[0m")

            # [PHASE 1 FIX: ALETHEIC HOLDING STATE & REWARD SCALAR (SMDP)]
            # Step 1.2: The non-deterministic OS compilation/execution window (tau) is complete.
            # Step 1.3: Calculate the Aletheic Reward Scalar (F) strictly upon termination.
            t_cpu_end, r_kura_end = 65.0, 1.0
            try:
                from multiprocessing import shared_memory
                import ctypes
                from cortex.sensory_cortex import BiophysicalState 
                shm = shared_memory.SharedMemory(name="talos_telemetry", track=False)
                buf = shm.buf[:ctypes.sizeof(BiophysicalState)]
                state = BiophysicalState.from_buffer_copy(buf)
                t_cpu_end = state.t_cpu if hasattr(state, 't_cpu') else 65.0
                r_kura_end = state.kuramoto_r
                del buf
                shm.buf.release()
                shm.close()
            except Exception:
                pass

            delta_t_cpu = max(0.0, t_cpu_end - t_cpu_real)

            # Factor in the POSIX exit code natively
            posix_exit_code = 0 if action_success else 1
            if "failed with code" in res_str:
                # [PHASE 6.11 FIX: LEXICAL SCOPING CURE]
                # Excised the local 'import re' which was shadowing the global 're' module
                # and causing the Nociceptive Buffer to fail with an UnboundLocalError above.
                match = re.search(r"failed with code (\d+)", res_str)
                if match:
                    posix_exit_code = int(match.group(1))

            aletheic_reward = 0.0
            is_physical_origin = tool in {"SHELL", "READ", "WRITE", "PATCH", "CHECK", "SPAWN"}
            
            if is_physical_origin:
                # 0 = max reward (+1.0), >0 = penalty (-1.0 to -2.0)
                reward_base = 1.0 if posix_exit_code == 0 else -2.0
                thermal_penalty = 0.1 * delta_t_cpu
                aletheic_reward = (reward_base * r_kura_end) - thermal_penalty

            # [FIX: EPISTEMIC GRAVITY TUPLE]
            # Calculate thermodynamic cost using hardware telemetry and execution latency
            thermodynamic_cost = latency_ms * (thermal_state * 1.5 + certx_drift)
            
            # Flag if the action actually penetrated the kernel / OS boundary
            is_physical_origin = tool in {"SHELL", "READ", "WRITE", "PATCH", "CHECK", "SPAWN"}
            
            # =========================================================================
            # [PHASE 3 FIX: VECTORIZE ALETHEIC FRICTION (g_struct)]
            # Step 3.1: Intercept OS-level stderr or non-zero exit codes via the Nociceptive Anvil
            # and map them into a raw structural unlearning gradient (g_struct).
            # =========================================================================
            g_struct = None
            if not action_success and is_physical_origin:
                try:
                    # Embed the literal OS error to mathematically capture the hallucination's failure state
                    err_emb_res = self.body.embed_thought(res_str)
                    if isinstance(err_emb_res, dict) and err_emb_res.get("valid"):
                        # Vectorize Nociception: The Pain Tensor is the exact negative direction of the error
                        g_struct_arr = -1.0 * np.asarray(err_emb_res["vector"], dtype=np.float32)
                        g_struct = g_struct_arr.tolist()
                except Exception:
                    pass

            # [PHASE 5 FIX: RETURN EPISTEMIC GRAVITY TUPLE]
            # [FIX: CRYPTOGRAPHIC HASH AMNESIA] Dynamically calculate the hash here so the 
            # Dream Weaver SQLite quarantine can successfully resolve the failure.
            epistemic_tuple = {
                "raw_text": res_str,
                "latency_ms": latency_ms,
                "thermodynamic_cost": thermodynamic_cost,
                "is_physical_origin": is_physical_origin,
                "status": status,
                "g_struct": g_struct,  # [PHASE 3 INJECTION] The explicit pain tensor
                "monologue_hash": hashlib.sha256(final_monologue.encode('utf-8')).hexdigest() if final_monologue else "N/A"
            }
            results.append(epistemic_tuple)
                
        # [FIX: PREVENT TUPLE INDEXING ERRORS & SYNTAX FRACTURE]
        # Always return the full list of results. The caller must handle the iterable.
        return json.dumps(results) if results else "[]"
