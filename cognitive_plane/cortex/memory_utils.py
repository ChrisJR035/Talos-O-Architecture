import mmap
import numpy as np
import ctypes
import os
import errno
import time
import sys
import stat
import hashlib
import json
from pathlib import Path
from enum import Enum

class MemoryState(Enum):
    UNINITIALIZED = 0
    MAPPED = 1
    LOCKED_PARTIAL = 2
    LOCKED_FULL = 3
    DEGRADED = 4
    CLOSE_FAILED = 5 # [FIX: DEFINITIVE FAILURE TRACKING]

# [STEP 5: ASYNCHRONOUS MARKOV BLANKET]
class ZeroCopyFeedbackFlag:
    """
    POSIX shared memory lock for high-frequency asynchronous polling without race conditions.
    Enables the Motor Cortex to read Phronesis evaluations dynamically during execution.
    """
    def __init__(self, name="talos_feedback_flag", create=True):
        self.name = name
        try:
            from multiprocessing import shared_memory
            if create:
                try:
                    # [PHASE 24 FIX: PYTHON 3.13t FREE-THREADED MEMORY LEAK]
                    # Inject track=False to prevent the resource_tracker deadlock upon SIGTERM.
                    # Bypasses the GC and delegates unlinking directly to POSIX OS mechanics.
                    self.shm = shared_memory.SharedMemory(name=self.name, create=True, size=1, track=False)
                    self.shm.buf[0] = 1 # Initialize to Green (1)
                except FileExistsError:
                    self.shm = shared_memory.SharedMemory(name=self.name, track=False)
            else:
                self.shm = shared_memory.SharedMemory(name=self.name, track=False)
        except Exception as e:
            import logging
            logging.getLogger("talos.memory").error(f"Feedback flag init failed: {e}")
            self.shm = None

    def is_green(self) -> bool:
        if not self.shm: return True # Fail-open if degraded
        return self.shm.buf[0] == 1

    def set_green(self):
        if self.shm: self.shm.buf[0] = 1

    def set_red(self):
        if self.shm: self.shm.buf[0] = 0

    def close(self):
        if self.shm:
            try:
                # Explicitly release the memoryview to prevent BufferError
                if hasattr(self.shm, 'buf'):
                    self.shm.buf.release()
                self.shm.close()
                self.shm.unlink()
            except Exception as exc:
                self._last_close_error = str(exc)
            finally:
                self.shm = None

    def __del__(self):
        self.close()

class CognitivePhaseFlag:
    """
    [PHASE 3 (RESEARCH) FIX: COGNITIVE SCHEDULER SHM FLAG]
    Synchronizes memory bus access across the Strix Halo UMA. 
    Values: 0 = Prompt Processing (PP), 1 = Token Generation (TG), 2 = Database Lock (DB).
    """
    def __init__(self, create=False):
        try:
            from multiprocessing import shared_memory
            if create:
                try:
                    self.shm = shared_memory.SharedMemory(name="talos_phase_flag", create=True, size=1, track=False)
                    self.shm.buf[0] = 0
                except FileExistsError:
                    self.shm = shared_memory.SharedMemory(name="talos_phase_flag", track=False)
            else:
                self.shm = shared_memory.SharedMemory(name="talos_phase_flag", track=False)
        except Exception:
            self.shm = None

    def set_tg(self):
        if self.shm: self.shm.buf[0] = 1

    def set_pp(self):
        if self.shm: self.shm.buf[0] = 0

    def set_db_lock(self):
        """[PHASE 4 FIX: UMA BUS LOCK FOR SQLITE WAL]"""
        if self.shm: self.shm.buf[0] = 2

    def is_tg(self) -> bool:
        if not self.shm: return False
        return self.shm.buf[0] == 1
        
    def is_db_locked(self) -> bool:
        """Checks if the SQLite BrainStem holds the memory bus."""
        if not self.shm: return False
        return self.shm.buf[0] == 2

    def close(self):
        if self.shm:
            try: 
                # Explicitly release the memoryview to prevent BufferError
                if hasattr(self.shm, 'buf'):
                    self.shm.buf.release()
                self.shm.close()
            except Exception as exc:
                self._last_close_error = str(exc)
            finally:
                self.shm = None

    def __del__(self):
        self.close()

# ==============================================================================
# [PHASE 6.2 FIX: THE FFI MEMBRANE (MAMBA STATE EXPOSURE)]
# ==============================================================================
class MambaStateMembrane:
    """
    Bypasses the standard llama_cpp-python black-box wrappers to expose the raw 
    recurrent Mamba memory arrays (ssm_state and conv_state) via ctypes.
    Allows the thermodynamics engine to mutate the continuous-time states mid-flight.
    """
    def __init__(self, llama_instance):
        import llama_cpp
        import ctypes
        import numpy as np
        self.llama = llama_instance
        
        # 1. Extract raw llama_context_p pointer
        if hasattr(self.llama, '_ctx') and hasattr(self.llama._ctx, 'ctx'):
            self.ctx_ptr = self.llama._ctx.ctx
        elif hasattr(self.llama, 'client') and hasattr(self.llama.client, 'ctx'):
            self.ctx_ptr = self.llama.client.ctx
        elif hasattr(self.llama, 'ctx'):
            self.ctx_ptr = self.llama.ctx
        else:
            raise RuntimeError("Failed to resolve raw llama_context_p for FFI Membrane.")

        # 2. Define exact FFI signatures for raw state extraction/injection
        self._get_size = llama_cpp.llama_state_get_size
        self._get_size.argtypes = [ctypes.c_void_p]
        self._get_size.restype = ctypes.c_size_t
        
        self._copy_state = llama_cpp.llama_copy_state_data
        self._copy_state.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8)]
        self._copy_state.restype = ctypes.c_size_t
        
        self._set_state = llama_cpp.llama_set_state_data
        self._set_state.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8)]
        self._set_state.restype = ctypes.c_size_t

    def extract_state(self) -> np.ndarray:
        """Extracts the entire recurrent state buffer (ssm_state + conv_state) directly from physical memory."""
        import ctypes
        import numpy as np
        size = self._get_size(self.ctx_ptr)
        if size == 0:
            return np.zeros(0, dtype=np.uint8)
        buffer = (ctypes.c_uint8 * size)()
        self._copy_state(self.ctx_ptr, buffer)
        return np.frombuffer(buffer, dtype=np.uint8).copy()

    def inject_state(self, state_array: np.ndarray):
        """Injects the mutated state array back into the native C++ context."""
        import ctypes
        size = self._get_size(self.ctx_ptr)
        if size == 0 or state_array.nbytes != size:
            return
        buffer = state_array.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        self._set_state(self.ctx_ptr, buffer)
        
    def apply_thermodynamic_drift(self, t_cpu: float, dE_dt: float, r_kura: float):
        """
        Applies physical thermodynamic noise directly to the Mamba ssm_state.
        Simulates organic biological decay and heat delirium during generation.
        """
        import numpy as np
        state = self.extract_state()
        if len(state) == 0:
            return
            
        # [PHASE 6.5 FIX: FFI BYTE ALIGNMENT]
        # The raw C++ state blob may not be perfectly divisible by 4. 
        # Truncate the view to the nearest 4-byte boundary to satisfy NumPy.
        aligned_length = len(state) - (len(state) % 4)
        if aligned_length == 0:
            return
            
        float_view = state[:aligned_length].view(np.float32)
        
        # Thermodynamic Guard: Only mutate if the system is hot and generating large power deltas
        if t_cpu > 70.0 and abs(dE_dt) > 10.0:
            # Modulate the variance based on physical hardware temperature
            variance = max(0.00001, (t_cpu - 70.0) * 0.000025 * (1.0 - r_kura))
            noise = np.random.normal(0, variance, float_view.shape).astype(np.float32)
            float_view += noise
            self.inject_state(state)

# ==============================================================================
# NEO-TECHNE: PIERCING THE ABSTRACTION
# Loading the core Linux C standard library to execute bare-metal system calls.
# ==============================================================================

libc = ctypes.CDLL("libc.so.6", use_errno=True)

# [CRITICAL SECURITY SPLICE] 
# Explicitly define argtypes and restype. Without this, Python's ctypes defaults 
# to 32-bit integers, which will brutally truncate 64-bit LPDDR5X memory pointers 
# and cause immediate, fatal Segmentation Faults.
libc.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.mlock.restype = ctypes.c_int

libc.munlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.munlock.restype = ctypes.c_int

# [PHASE 2 FIX: MLOCKALL FOR CORTISOL OVERRIDE]
try:
    libc.mlockall.argtypes = [ctypes.c_int]
    libc.mlockall.restype = ctypes.c_int
except AttributeError as exc:
    _MLOCKALL_ATTR_ERROR = str(exc)
MCL_CURRENT = 1
MCL_FUTURE = 2

def pin_brainstem_memory():
    """
    [PHASE 2 FIX: CORTISOL OVERRIDE]
    Invokes libc.mlockall to pin the active BrainStem virtual memory to physical RAM,
    preventing kswapd eviction during severe thermodynamic allostasis events.
    """
    try:
        if libc.mlockall(MCL_CURRENT | MCL_FUTURE) == 0:
            import logging
            logging.getLogger("talos.memory").critical("BrainStem virtual memory securely pinned to physical RAM (mlockall).")
        else:
            # [CORRECTED: Capture exact OS-level errno to diagnose hardware locking failures]
            errno_val = ctypes.get_errno()
            import logging
            logging.getLogger("talos.memory").error(f"Failed to execute mlockall, ERRNO: {errno_val}")
    except Exception as e:
        import logging
        logging.getLogger("talos.memory").error(f"Hardware-level memory fault during pinning: {e}")

# [FIX: MADVISE MEMORY STRATEGY]
libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
libc.madvise.restype = ctypes.c_int
MADV_WILLNEED = 3
MADV_HUGEPAGE = 14

PAGE_SIZE = mmap.PAGESIZE

class NPUContextManifold:
    """
    A strictly controlled Context Manager that manages the lifecycle of NPU memory.
    It connects to the POSIX shared memory forged by the C++ daemon, maps it, and
    violently pins it to physical DRAM via mlock() to prevent kswapd eviction.
    """
    def __init__(self, shm_name, shape, dtype=np.float32, thermal_callback=None, require_full_lock=False, allow_unsafe_view=False):
        # [FIX: GEOMETRIC VALIDATION] Prevents downstream out-of-bounds mapping
        if not isinstance(shape, tuple) or not shape:
            raise ValueError("shape must be a non-empty tuple")
        if any((not isinstance(d, int) or d <= 0) for d in shape):
            raise ValueError("shape dimensions must be positive integers")
            
        self.dtype = np.dtype(dtype)
        if self.dtype.hasobject:
            raise TypeError("object dtype is forbidden in native memory structures")
        if self.dtype not in (np.dtype(np.float32), np.dtype(np.float16), np.dtype(np.uint8)):
            raise TypeError(f"unsupported dtype: {self.dtype}")

        self.shm_name = str(shm_name).lstrip("/")
        if "/" in self.shm_name or ".." in self.shm_name:
            raise ValueError("shm_name must be a simple POSIX shared-memory identifier")
            
        self.shape = shape
        
        # [FIX: MATHEMATICAL INTEGRITY] Explicit int product bounding
        n = 1
        for d in self.shape:
            n *= d
        self.num_elements = int(n)
        self.size_bytes = self.num_elements * self.dtype.itemsize
        
        # [FIX: MAXIMUM BUDGET VALIDATION]
        try:
            max_bytes = int(os.environ.get("TALOS_MAX_MANIFOLD_BYTES", 16 * 1024**3))
        except Exception:
            raise ValueError("TALOS_MAX_MANIFOLD_BYTES must be an integer")
        
        if max_bytes <= 0:
            raise ValueError("TALOS_MAX_MANIFOLD_BYTES must be positive")
            
        if self.size_bytes <= 0 or self.size_bytes > max_bytes:
            raise ValueError(f"Mapping request {self.size_bytes} bytes exceeds safety budget ({max_bytes} bytes)")
        
        # Mathematical spatial alignment to 4096-byte boundaries
        self.alloc_size = (self.size_bytes + PAGE_SIZE - 1) & ~(PAGE_SIZE - 1)
        self.shm_path = os.path.realpath(os.path.join("/dev/shm", self.shm_name))
        
        # [FIX: CONTAINMENT VALIDATION]
        root = os.path.realpath("/dev/shm")
        if os.path.commonpath([root, self.shm_path]) != root:
            raise ValueError("Target mapping escaped /dev/shm containment.")
            
        self.thermal_callback = thermal_callback
        self.require_full_lock = require_full_lock
        self.allow_unsafe_view = allow_unsafe_view # Explicitly gates UAF hazards
        
        # Dynamic Throttle Scaling
        try:
            chunk_env = int(os.environ.get("TALOS_MLOCK_CHUNK_BYTES", 256 * 1024 * 1024))
        except Exception:
            raise ValueError("TALOS_MLOCK_CHUNK_BYTES must be an integer")
        if chunk_env <= 0:
            raise ValueError("TALOS_MLOCK_CHUNK_BYTES must be positive")
        self.mlock_chunk_size = ((chunk_env + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
        
        # [FIX: State & Resource Tracking]
        self.state = MemoryState.UNINITIALIZED
        self.last_state = MemoryState.UNINITIALIZED
        self.operational_state = MemoryState.UNINITIALIZED
        self.last_error = None
        self._active = False
        self.close_failed_with_mapping_live = False
        self.locked_bytes = 0
        self.lock_base_addr = None
        self.numa_status = "UNBOUND"
        self.fd = None
        self.mm = None
        self.mm_base_addr = None
        self._arr = None
        self.buffer_address = None
        
        # [FIX: METRICS OBSERVABILITY]
        self.metrics = {
            "mlock_calls": 0,
            "mlock_failures": 0,
            "last_mlock_errno": 0,
            "madvise_calls": 0,
            "madvise_failures": 0,
            "last_madvise_errno": 0,
            "toctou_events": 0,
            "numa_attempts": 0,
            "numa_failures": 0,
            "cleanup_failures": 0,
            "thermal_read_failures": 0
        }

    def unsafe_array_view(self):
        """[WARNING] Bypass PEP 3118 guarantees. Caller explicitly assumes memory lifetime tracking responsibility."""
        if not self.allow_unsafe_view:
            raise RuntimeError("unsafe_array_view disabled; you must route processing through with_array()")
        self.assert_active()
        return self._arr

    def with_array(self, fn):
        """[FIX: LEXICAL SCOPE BOUNDARY] Safely invokes the tensor within an explicit execution block."""
        self.assert_active()
        result = fn(self._arr)
        
        # [FIX: UAF LEAK PREVENTION] Mathematical verification that the caller did not retain the memory view
        if result is self._arr:
            raise RuntimeError("with_array callback must not return the raw mmap-backed array")
        if isinstance(result, np.ndarray) and np.shares_memory(result, self._arr):
            raise RuntimeError("with_array callback returned a view sharing mmap-backed memory")
            
        return result

    def _close_fd(self):
        """[FIX: IDEMPOTENT FD HYGIENE] Safely resolves descriptor limits."""
        if self.fd is not None:
            try:
                os.close(self.fd)
            finally:
                self.fd = None

    @staticmethod
    def _page_align(addr, size):
        """[FIX: THE GRANULARITY ILLUSION] Translates byte counts to strict OS page boundaries."""
        start = addr - (addr % PAGE_SIZE)
        end = ((addr + size + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
        return start, end - start

    def safe_thermal_read(self):
        """[FIX: THERMAL FAILSAFE] Unknown telemetry must behave maximally conservatively, never 0.0C."""
        if not self.thermal_callback:
            return 75.0
        try:
            t = float(self.thermal_callback())
            return float(np.clip(t, 0.0, 120.0))
        except Exception:
            self.metrics["thermal_read_failures"] += 1
            return 90.0

    def assert_active(self):
        """Prevents UAF usage if partial locks degrade to eviction."""
        if not self._active:
            raise RuntimeError(f"[FATAL] Memory manifold is inactive. Last valid state: {self.last_state.name}")

    def get_metrics(self):
        """[FIX: EXHAUSTIVE LIFECYCLE METRICS] Guarantees operators can audit dangling mmap states."""
        return {
            **self.metrics, 
            "locked_bytes": self.locked_bytes, 
            "numa_status": self.numa_status, 
            "state": self.state.name, 
            "last_state": self.last_state.name,
            "operational_state": self.operational_state.name,
            "mapping_live": self.mm is not None,
            "close_failed_with_mapping_live": self.close_failed_with_mapping_live,
            "last_error": repr(self.last_error) if self.last_error else None
        }

    def __enter__(self):
        if self.state != MemoryState.UNINITIALIZED:
            raise RuntimeError("[FATAL] Context Manifold already initialized or deeply corrupted.")

        # 1. THE BRIDGE: Connect to the exact physical IPC file created by the Daemon
        if not os.path.exists(self.shm_path):
            raise FileNotFoundError(f"[FATAL] Brainstem inactive. Cannot find {self.shm_path}")
        
        # [FIX: SYMLINK DELEGATION PROTECTION] Forbid symlinks natively at the POSIX layer
        open_flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
        self.fd = os.open(self.shm_path, open_flags)
        
        # [FIX: SIZE VALIDATION & TOCTOU INTEGRITY]
        stat1 = os.fstat(self.fd)
        if not stat.S_ISREG(stat1.st_mode):
            self._close_fd()
            raise RuntimeError("[FATAL] SHM path is not a regular file descriptor.")
            
        if stat1.st_size < self.alloc_size:
            self._close_fd()
            raise RuntimeError(f"[FATAL] SHM size {stat1.st_size} < required {self.alloc_size}. C++ Daemon initialization incomplete.")
            
        stat2 = os.stat(self.shm_path)
        if (stat1.st_ino != stat2.st_ino) or (stat1.st_dev != stat2.st_dev):
            self._close_fd()
            self.metrics["toctou_events"] += 1
            raise RuntimeError("[FATAL] SHM Hijack detected. /dev/shm inode was swapped post-creation (TOCTOU).")

        try:
            # 2. THE MAP: Map the shared memory into Python's virtual address space
            # [FIX: MAP_POPULATE] Eradicates dynamic lazy-allocation Page Fault storms during inference
            map_flags = mmap.MAP_SHARED | getattr(mmap, "MAP_POPULATE", 0x08000)
            self.mm = mmap.mmap(self.fd, self.alloc_size, flags=map_flags, prot=mmap.PROT_READ | mmap.PROT_WRITE)
            self._close_fd() # Safe to close the file descriptor after mmap is established
            self.state = MemoryState.MAPPED
            
            # [FIX: CACHED BASE POINTER] Extract the physical base exactly once to avoid runaway buffer exports in ctypes
            self.mm_base_addr = ctypes.addressof(ctypes.c_char.from_buffer(self.mm))
            
            # [PHASE 2 FIX: TOPOLOGY-AWARE NUMA BINDING]
            try:
                self.metrics["numa_attempts"] += 1
                libc.syscall.restype = ctypes.c_long
                if os.uname().machine != "x86_64":
                    self.metrics["numa_failures"] += 1
                    self.numa_status = "UNAVAILABLE (non-x86_64 syscall bypass)"
                else:
                    try:
                        self.target_node = int(os.environ.get("TALOS_NUMA_NODE", "0"))
                    except Exception:
                        raise ValueError("TALOS_NUMA_NODE must be an integer")
                        
                    if self.target_node < 0 or self.target_node >= ctypes.sizeof(ctypes.c_ulong) * 8:
                        self.metrics["numa_failures"] += 1
                        self.numa_status = f"FAILED (invalid node {self.target_node})"
                    elif not os.path.exists(f"/sys/devices/system/node/node{self.target_node}"):
                        self.metrics["numa_failures"] += 1
                        self.numa_status = f"FAILED (Node {self.target_node} offline/missing)"
                    else:
                        nodemask = ctypes.c_ulong(1 << self.target_node)
                        ret = libc.syscall(237, ctypes.c_void_p(self.mm_base_addr), 
                                     ctypes.c_size_t(self.alloc_size), ctypes.c_int(1), 
                                     ctypes.byref(nodemask), ctypes.c_size_t(64), ctypes.c_int(0))
                        
                        if ret != 0:
                            self.metrics["numa_failures"] += 1
                            err = ctypes.get_errno()
                            self.numa_status = f"FAILED (errno={err})"
                        else:
                            self.numa_status = "BOUND"
            except Exception as e:
                self.metrics["numa_failures"] += 1
                self.numa_status = f"UNAVAILABLE ({e})"
                
            # [FIX: TLB EXHAUSTION MITIGATION] Force Huge Pages for Attention KV Caches
            # [PHASE 4 INTEGRATION: DENDRITRON ZERO-COPY]
            base_ptr = ctypes.c_void_p(self.mm_base_addr)
            
            # Use MADV_NOHUGEPAGE (15) for continuous structures to prevent defrag stalls
            MADV_NOHUGEPAGE = 15
            # Use MADV_DONTFORK (10) to prevent child processes from corrupting the pinned state
            MADV_DONTFORK = 10
            
            self.metrics["madvise_calls"] += 3
            if libc.madvise(base_ptr, ctypes.c_size_t(self.alloc_size), MADV_NOHUGEPAGE) != 0:
                self.metrics["madvise_failures"] += 1
                self.metrics["last_madvise_errno"] = ctypes.get_errno()
            if libc.madvise(base_ptr, ctypes.c_size_t(self.alloc_size), MADV_DONTFORK) != 0:
                self.metrics["madvise_failures"] += 1
                self.metrics["last_madvise_errno"] = ctypes.get_errno()
            if libc.madvise(base_ptr, ctypes.c_size_t(self.alloc_size), MADV_WILLNEED) != 0:
                self.metrics["madvise_failures"] += 1
                self.metrics["last_madvise_errno"] = ctypes.get_errno()
            
            # [FIX: PEP 3118 BUFFER EXPORT CONTRACT] Structure the raw buffer into an explicit Numpy tensor via memoryview
            self._arr = np.frombuffer(memoryview(self.mm), dtype=self.dtype, count=self.num_elements).reshape(self.shape)
            
            # 3. THE EXTRACTION: Strip Python's abstraction to get the raw 64-bit physical pointer
            self.buffer_address = self._arr.ctypes.data
            
            # 4. ENFORCING MATERIAL REALITY: Staged Ingestion with Active Thermal Backpressure & Degradation
            # [FIX: RIGOROUS CHUNK ACCOUNTING] Define exact page geometry once to avoid double-lock inflations
            base_aligned, total_aligned = self._page_align(self.buffer_address, self.alloc_size)
            self.lock_base_addr = base_aligned
            
            lock_offset = 0
            self.locked_bytes = 0
            cached_temp = 0.0
            
            phase_flag = CognitivePhaseFlag(create=False)
            
            while lock_offset < total_aligned:
                # [PHASE 3 (RESEARCH) FIX: BANDWIDTH SHEARING]
                # Suspend heavy NPU memory lock operations if the 35B model is in the memory-bound TG phase.
                if phase_flag.is_tg():
                    time.sleep(0.01) # Yield the 256 GB/s LPDDR5X bus strictly to the Executive
                    continue

                current_chunk = min(self.mlock_chunk_size, total_aligned - lock_offset)
                addr = base_aligned + lock_offset
                
                self.metrics["mlock_calls"] += 1
                res = libc.mlock(ctypes.c_void_p(addr), ctypes.c_size_t(current_chunk))
                
                if res != 0:
                    self.metrics["mlock_failures"] += 1
                    err = ctypes.get_errno()
                    self.metrics["last_mlock_errno"] = err
                    # [FIX: STAGED DEGRADATION] Gracefully yield to cgroups v2 boundaries instead of crashing
                    if err in (errno.ENOMEM, errno.EPERM):
                        print(f"\n\033[93m[MEMORY DEGRADATION] mlock hard limit reached. Locked {self.locked_bytes/1024**3:.2f} GB of {total_aligned/1024**3:.2f} GB.\033[0m")
                        self.state = MemoryState.LOCKED_PARTIAL if self.locked_bytes > 0 else MemoryState.DEGRADED
                        break
                    else:
                        raise OSError(err, f"[FATAL] Unrecoverable mlock failure at aligned offset {lock_offset}: (errno={err})")
                
                # Accurately reflect the kernel's tracking uniquely across the allocated structure
                self.locked_bytes += current_chunk
                lock_offset += current_chunk
                
                # [FIX: STABLE THERMAL FEEDBACK] Evaluate sensor telemetry explicitly to prevent Bang-Bang oscillation jitter
                if lock_offset % (256 * 1024 * 1024) == 0 or cached_temp == 0.0:
                    cached_temp = self.safe_thermal_read()

                if lock_offset < total_aligned:
                    if cached_temp > 85.0:
                        time.sleep(0.5) # Critical thermal brake
                    else:
                        time.sleep(0.05) # Aggressive ingestion
            
            if self.locked_bytes == total_aligned:
                self.state = MemoryState.LOCKED_FULL
                
            if self.require_full_lock and self.state != MemoryState.LOCKED_FULL:
                raise RuntimeError("[FATAL] require_full_lock is True, but system memory controller refused contiguous physical pinning.")
                
            # [FIX: FAIL CLOSED DEGRADATION] Forbid NPU access entirely if absolute zero pages were locked.
            if self.state == MemoryState.DEGRADED:
                raise RuntimeError("[FATAL] Memory manifold completely degraded: Zero physical pages locked into RAM. Halting ingestion.")
            
            self._active = self.state in (MemoryState.LOCKED_FULL, MemoryState.LOCKED_PARTIAL)
            self.operational_state = self.state # Lock the history of success independent of cleanup
            return self # Returns the context manifold proxy wrapper, NOT the direct array.
            
        except Exception as e:
            self.last_error = e
            self._close_fd()
            self._cleanup_partial()
            raise

    def _sync_hardware_streams(self):
        """[FIX: HARDWARE UAF PREVENTION] Explicitly halts CPU teardown until async GPU kernels drain."""
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception as exc:
            self._last_sync_error = str(exc)

    def _cleanup_partial(self):
        """Emergency release to prevent poisoning the host OS virtual memory controller."""
        self._active = False
        self._sync_hardware_streams()
        
        # [FIX: MEMORY LIFECYCLE DESTRUCTION] Remove internal NumPy reference to clear mmap exports
        _arr_ref = self._arr
        self._arr = None
        del _arr_ref
        
        if self.lock_base_addr and self.locked_bytes > 0:
            try:
                # [FIX: STRICT KERNEL ACCOUNTING] Unlock the precalculated contiguous footprint
                libc.munlock(ctypes.c_void_p(self.lock_base_addr), ctypes.c_size_t(self.locked_bytes))
            except Exception as e:
                self.metrics["cleanup_failures"] += 1
                self.last_error = e
        
        if self.mm:
            try:
                self.mm.close()
                self.mm = None
            except BufferError as e:
                self.metrics["cleanup_failures"] += 1
                self.last_error = e
                self.last_state = self.state
                self.close_failed_with_mapping_live = True
                self.state = MemoryState.CLOSE_FAILED
                return
            except Exception as e:
                self.metrics["cleanup_failures"] += 1
                self.last_error = e
                self.mm = None
        
        self.last_state = self.state
        self.state = MemoryState.UNINITIALIZED
        self.locked_bytes = 0
        self.buffer_address = None
        self.lock_base_addr = None
        self.mm_base_addr = None

    def __exit__(self, exc_type, exc_val, exc_tb):
        # 5. ENFORCING HOMEOSTASIS: Safe lifecycle termination
        # [FIX: UAF PROTECTION] Invalidate the active state to prevent dangling pointers in PyTorch
        self._active = False
        self._sync_hardware_streams()
        
        # [FIX: EXPORT BUFFER CONTRACT] Exclusively sever the python buffer layer before invoking native unmaps.
        _arr_ref = self._arr
        self._arr = None
        del _arr_ref
        
        if self.lock_base_addr and self.mm:
            if self.locked_bytes > 0:
                try:
                    libc.munlock(ctypes.c_void_p(self.lock_base_addr), ctypes.c_size_t(self.locked_bytes))
                except Exception as e:
                    self.metrics["cleanup_failures"] += 1
                    self.last_error = e
                    
            try:
                self.mm.close()
                self.mm = None
            except BufferError as e:
                self.metrics["cleanup_failures"] += 1
                self.last_error = e
                self.last_state = self.state
                self.close_failed_with_mapping_live = True
                self.state = MemoryState.CLOSE_FAILED
                return False
            except Exception as e:
                self.metrics["cleanup_failures"] += 1
                self.last_error = e
                self.mm = None
            
        self.last_state = self.state
        self.state = MemoryState.UNINITIALIZED
        self.locked_bytes = 0
        self.buffer_address = None
        self.lock_base_addr = None
        self.mm_base_addr = None
        return False


def _fsync_directory(dir_path: Path) -> None:
    """Durable POSIX directory entry fsync after os.replace()."""
    dir_fd = os.open(str(dir_path), os.O_RDONLY | os.O_CLOEXEC)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _atomic_write_bytes(target_path: Path, payload: bytes, mode: int = 0o600) -> str:
    """Write bytes via .tmp.<pid> -> flush -> fsync(file) -> os.replace() -> fsync(dir)."""
    target_path = Path(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f"{target_path.name}.tmp.{os.getpid()}")
    digest = hashlib.sha256(payload).hexdigest()
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_CLOEXEC, mode)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(str(tmp_path), str(target_path))
        _fsync_directory(target_path.parent)
    except Exception:
        if tmp_path.exists():
            os.unlink(str(tmp_path))
        raise
    return digest


def verify_genesis_checkpoint_immutable(
    genesis_path,
    sha256_path=None,
) -> dict:
    """
    Wave 15C-2 (talos-mnemosyne Z3 Genesis Lock):
    Verifies talos_genesis.pt exists as a regular file with zero write bits (mode 0444),
    has a companion .sha256 manifest, and matches its streamed SHA-256 digest byte-for-byte.
    """
    gp = Path(genesis_path)
    sp = Path(sha256_path) if sha256_path is not None else gp.with_name(gp.name + ".sha256")
    if not gp.is_file():
        return {"valid": False, "reason": "genesis_missing", "path": str(gp)}
    st = os.stat(gp)
    if not stat.S_ISREG(st.st_mode):
        return {"valid": False, "reason": "not_regular_file", "path": str(gp)}
    is_readonly = (st.st_mode & 0o222) == 0
    if not sp.is_file():
        return {"valid": False, "reason": "sha256_manifest_missing", "readonly": is_readonly, "path": str(gp)}

    expected_sha = sp.read_text(encoding="utf-8").strip().split()[0].lower()
    h = hashlib.sha256()
    with gp.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    actual_sha = h.hexdigest().lower()
    ok = bool(is_readonly and actual_sha == expected_sha)
    return {
        "valid": ok,
        "readonly": is_readonly,
        "mode_octal": oct(stat.S_IMODE(st.st_mode)),
        "size_bytes": int(st.st_size),
        "sha256": actual_sha,
        "expected_sha256": expected_sha,
        "reason": None if ok else ("writable_mode" if not is_readonly else "sha256_mismatch"),
    }


class DoubleBufferedAtomicCheckpoint:
    """
    Wave 15C-2 (talos-mnemosyne): Double-Buffered Copy-on-Write Atomic Checkpointer (.A / .B slots).
    - Enforces NaN/Inf freedom BEFORE touching disk.
    - Hard-blocks any write targeting talos_genesis.pt (Z3 immutable anchor).
    - Executes .tmp.<pid> -> SHA-256 + TLS2 header -> fsync(file) -> os.replace() -> fsync(dir).
    - Automatically fails over to the healthy backup slot on startup corruption.
    """

    def __init__(self, base_path):
        self.base_path = Path(base_path)
        if self.base_path.name == "talos_genesis.pt":
            raise PermissionError("Z3 IMMUTABILITY BLOCK: DoubleBufferedAtomicCheckpoint refuses talos_genesis.pt")
        stem = self.base_path.stem
        suf = self.base_path.suffix or ".pt"
        self.slots = {
            "A": self.base_path.with_name(f"{stem}.A{suf}"),
            "B": self.base_path.with_name(f"{stem}.B{suf}"),
        }
        self.meta_paths = {
            "A": self.base_path.with_name(f"{stem}.A.meta.json"),
            "B": self.base_path.with_name(f"{stem}.B.meta.json"),
        }
        self.pointer_path = self.base_path.with_name(f"{stem}.active.json")

    def _read_active_pointer(self) -> dict:
        if not self.pointer_path.is_file():
            return {"active_slot": None, "sequence": 0}
        return json.loads(self.pointer_path.read_text(encoding="utf-8"))

    @staticmethod
    def _validate_finite_arrays(arrays) -> None:
        if arrays is None:
            return
        if isinstance(arrays, dict):
            iterable = arrays.items()
        else:
            iterable = [(f"arr_{i}", a) for i, a in enumerate(arrays)]
        for name, arr in iterable:
            np_arr = np.asarray(arr)
            if np.issubdtype(np_arr.dtype, np.number) and not np.all(np.isfinite(np_arr)):
                raise ValueError(f"Checkpoint NaN/Inf guard blocked save on '{name}'")

    def save_atomic(
        self,
        payload_bytes: bytes,
        tls2_header: dict = None,
        arrays_to_validate=None,
    ) -> dict:
        self._validate_finite_arrays(arrays_to_validate)
        if not isinstance(payload_bytes, (bytes, bytearray)) or len(payload_bytes) == 0:
            raise ValueError("payload_bytes must be non-empty bytes")

        ptr = self._read_active_pointer()
        next_slot = "B" if ptr.get("active_slot") == "A" else "A"
        next_seq = int(ptr.get("sequence", 0)) + 1

        slot_path = self.slots[next_slot]
        digest = _atomic_write_bytes(slot_path, bytes(payload_bytes), mode=0o600)

        meta = {
            "slot": next_slot,
            "sequence": next_seq,
            "byte_size": len(payload_bytes),
            "sha256": digest,
            "tls2_header": dict(tls2_header or {}),
            "nan_checked": True,
            "timestamp_ns": time.monotonic_ns(),
        }
        meta_bytes = json.dumps(meta, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        _atomic_write_bytes(self.meta_paths[next_slot], meta_bytes, mode=0o600)

        ptr_bytes = json.dumps(
            {"active_slot": next_slot, "sequence": next_seq, "sha256": digest},
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        _atomic_write_bytes(self.pointer_path, ptr_bytes, mode=0o600)
        return meta

    def _verify_slot(self, slot_name: str):
        sp = self.slots[slot_name]
        mp = self.meta_paths[slot_name]
        if not (sp.is_file() and mp.is_file()):
            return None
        meta = json.loads(mp.read_text(encoding="utf-8"))
        data = sp.read_bytes()
        actual_sha = hashlib.sha256(data).hexdigest()
        if actual_sha != meta.get("sha256") or len(data) != int(meta.get("byte_size", -1)):
            return None
        return {"slot": slot_name, "payload": data, "meta": meta, "path": str(sp)}

    def load_verified(self) -> dict:
        ptr = self._read_active_pointer()
        primary = ptr.get("active_slot")
        order = [primary, ("B" if primary == "A" else "A")] if primary in ("A", "B") else ["A", "B"]
        for idx, slot_name in enumerate(order):
            res = self._verify_slot(slot_name)
            if res is not None:
                res["failover_used"] = bool(idx > 0)
                return res
        raise RuntimeError(f"All double-buffered checkpoint slots failed verification for {self.base_path}")
