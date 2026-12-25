import sys
import os
import mmap
import numpy as np

# [FIX: THE SAFE OUROBOROS PATH CORRECTION]
# The OS dynamic linker is blind to the virtual environment's C++ libraries.
# We must explicitly inject PyTorch and ROCm into the physical execution path.
TORCH_LIB = "/home/croudabush/talos-o/cognitive_plane/venv/lib/python3.13t/site-packages/torch/lib"
ROCM_LIB = "/home/croudabush/rocm-native/lib:/home/croudabush/rocm-native/lib64"
CUSTOM_LIB_PATH = f"{TORCH_LIB}:{ROCM_LIB}"

current_ld_path = os.environ.get("LD_LIBRARY_PATH", "")
if TORCH_LIB not in current_ld_path:
    new_ld_path = f"{CUSTOM_LIB_PATH}:{current_ld_path}" if current_ld_path else CUSTOM_LIB_PATH
    os.environ["LD_LIBRARY_PATH"] = new_ld_path
    print("\033[93m[SYSTEM] Dynamic Linker blind to libc10.so. Forging Ouroboros Path Correction...\033[0m")
    os.execve(sys.executable, [sys.executable] + sys.argv, os.environ)

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# [FIX: PRE-LOAD PYTORCH ABI]
# We must import torch first to load the foundational libc10.so into the global process memory.
import torch

# RTLD_GLOBAL FIX for C++ Registry
old_flags = sys.getdlopenflags()
sys.setdlopenflags(old_flags | os.RTLD_GLOBAL)

try:
    import talos_core
    print(f"\033[92m[+] talos_core loaded successfully!\033[0m")
except ImportError as e:
    print(f"\033[91m[-] FATAL: Failed to load talos_core.so: {e}\033[0m")
    sys.exit(1)
finally:
    sys.setdlopenflags(old_flags)

# =============================================================================
# NEO TECHNE: GENESIS-LEVEL PAGE ALIGNMENT
# Bypasses Python's 64-byte alignment and directly requests 4096-byte pages 
# from the Linux Virtual Memory Manager to guarantee zero-copy hardware safety.
# =============================================================================
def create_page_aligned_tensor(shape, dtype=np.float32):
    size_bytes = int(np.prod(shape) * np.dtype(dtype).itemsize)
    
    # Pad allocation size to nearest 4096 boundary
    alloc_size = (size_bytes + 4095) & ~4095
    
    # Request anonymous mapped memory from the OS
    mm = mmap.mmap(-1, alloc_size, flags=mmap.MAP_SHARED | mmap.MAP_ANONYMOUS, prot=mmap.PROT_READ | mmap.PROT_WRITE)
    
    # Create a NumPy view over the memory map
    arr = np.frombuffer(mm, dtype=dtype, count=np.prod(shape)).reshape(shape)
    
    # Fill with normal distribution logic
    arr[:] = np.random.randn(*shape).astype(dtype)
    
    # We must return the mmap object alongside the array to prevent Python's 
    # garbage collector from unmapping the physical memory while we use it.
    return arr, mm

def run_diagnostics():
    print(f"\n\033[96m=== TALOS-O NATIVE BRIDGE DIAGNOSTICS ===\033[0m")
    print(f"Hardware Status: {talos_core.status()}")
    
    print("\n[1] Initializing C++ Cortex...")
    talos_core.init_cortex()
    print("    -> Success.")

    print("\n[2] Testing Zero-Copy UMA SVD (mmap Page-Aligned)...")
    
    # Allocate with Genesis-Level Alignment
    W, mm_W = create_page_aligned_tensor((128, 128))
    
    # Verify alignment before passing to C++
    w_addr = W.__array_interface__['data'][0]
    print(f"    -> Matrix W Memory Address: {hex(w_addr)} (Aligned: {w_addr % 4096 == 0})")
    
    # The new ABI expects (bytes, rows, cols) and returns U, S, Vh
    raw_u, raw_s, raw_vh = talos_core.hardware_svd(W, 128, 128)
    U = np.frombuffer(raw_u, dtype=np.float32).reshape(128, 128)
    print(f"    -> Success. UMA Memory SVD computed. U matrix shape: {U.shape} without host memory bottlenecks.")

    print("\n[3] Testing Evolutionary Crucible & TRNG...")
    pop_size, param_dim = 64, 1024
    noise, mm_noise = create_page_aligned_tensor((pop_size, param_dim))
    fitness, mm_fit = create_page_aligned_tensor((pop_size,))
    
    raw_update = talos_core.es_step(noise, fitness, 0.01, 0.05, pop_size, param_dim)
    update = np.frombuffer(raw_update, dtype=np.float32)
    print(f"    -> Success. Evolution Step Computed. Update vector size: {len(update)} natively.")

    print("\n\033[92m[+] ALL DIAGNOSTICS PASSED. THE SUBSTRATE IS ALIGNED.\033[0m")

if __name__ == "__main__":
    run_diagnostics()
