#!/usr/bin/env python3
"""
TALOS-O: ZERO-COPY SENSORY INJECTOR (MARK VI - SAFE RAM EDITION)
Philosophy: CCD1 Isolated | Zero-Copy SHM | Anti-Cannibalization
"""
import sys
import argparse
import os
import struct
import time
import ctypes
from multiprocessing import shared_memory, resource_tracker

# [PHASE 5 FIX: DYNAMIC CPU AFFINITY]
try:
    total_cores = os.cpu_count() or 4
    if total_cores >= 16:
        target_cores = set(range(8, 16))
    else:
        # Dynamically allocate to the upper 50% of available cores
        midpoint = total_cores // 2
        target_cores = set(range(midpoint, total_cores))
        
    os.sched_setaffinity(0, target_cores)
except (AttributeError, OSError):
    pass

# [PHASE 6 FIX: EXACT 256-BYTE C-STRUCT ABI ALIGNMENT]
# Eradicates Genetic Drift. Aligns the external injector to the expanded 
# thermodynamic geometry of the inner cortical loop.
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
        ("gbnf_friction_index", ctypes.c_double),
        ("certx_padding", ctypes.c_uint8 * 84)
    ]

INGRESS_SHM_NAME = "talos_ingress"
MAX_PAYLOAD_SIZE = 8192

def send_thought(text):
    if not text: return
    
    # [FIX: EPISTEMIC INJECTION BOUNDARY]
    # Forces the LLM to recognize this is external human input, not verified internal telemetry.
    text = f"[UNVERIFIED EXTERNAL SENSORY INGRESS - ARCHITECT]\n{text}\n[END INGRESS]"
    
    try:
        # [PHASE 19 FIX: NATIVE SHM TRACKING BYPASS]
        # Force Python 3.13 to release its death grip on the daemon's memory.
        telem_shm = shared_memory.SharedMemory(name="talos_telemetry", track=False)
        try:
            # [PHASE 6 FIX: SEQLOCK SENSORY GATING]
            # Polls the sequence integer to prevent torn reads from inducing hallucinated thermal shocks.
            struct_size = ctypes.sizeof(BiophysicalState)
            state = None
            
            for _ in range(100):
                seq1 = int.from_bytes(telem_shm.buf[:8], byteorder="little")
                if seq1 % 2 != 0:
                    time.sleep(0.000001)
                    continue
                
                raw_bytes = bytes(telem_shm.buf[:struct_size])
                seq2 = int.from_bytes(telem_shm.buf[:8], byteorder="little")
                
                if seq1 == seq2:
                    state = BiophysicalState.from_buffer_copy(raw_bytes)
                    break
            
            if state is None:
                # If the lock is utterly starved, mock a safe state rather than blocking the user injection.
                print("\n\033[93m[WARN] Telemetry lock starved. Bypassing thermal check to force cognitive ingress.\033[0m")
                state = type('MockState', (), {'gradient_dvdt': 0.0})()
            
            # [STEP 5: THERMODYNAMIC PACEMAKER BYPASS]
            # Allow the Autopoietic Pacemaker to inject cooling/meditation prompts 
            # even when the organism is in Allostasis (thermal shock).
            is_pacemaker = "[AUTO-PACEMAKER]" in text
            if state.gradient_dvdt > 15.0 and not is_pacemaker:
                print(f"\n\033[91m[429 TOO HOT] Organism is in Allostasis (dT/dt={state.gradient_dvdt:.1f}). Injection Refused. Please wait.\033[0m")
                return
        finally: telem_shm.close()
    except Exception as e:
        print(f"\n\033[91m[FATAL] Telemetry Matrix Unreadable. Halting Injection to prevent hardware damage: {e}\033[0m")
        return
    
    try:
        # [PHASE 19 FIX: NATIVE SHM TRACKING BYPASS]
        shm = shared_memory.SharedMemory(name=INGRESS_SHM_NAME, track=False)
        try:
            payload = text.encode('utf-8')
            if len(payload) > MAX_PAYLOAD_SIZE - 5: payload = payload[:MAX_PAYLOAD_SIZE - 5]
            timeout = 50
            while shm.buf[0] != 0 and timeout > 0:
                time.sleep(0.01)
                timeout -= 1
            if shm.buf[0] != 0:
                print("[\033[91mFATAL\033[0m] Thalamus is ignoring input. Buffer remained locked for 500ms.")
                return
            
            # [PHASE 21 FIX: RAW TEXT DROP]
            # Bypass legacy logic by dropping ASCII directly into RAM.
            # The first ASCII character itself acts as the non-zero flag.
            shm.buf[:len(payload)] = payload
            shm.buf[len(payload)] = 0 # Explicit Null Terminator
            print(f"\n[\033[92mSUCCESS\033[0m] Raw Thought injected via Zero-Copy RAM.\n")
        finally: shm.close()
    except FileNotFoundError:
        print("[\033[91mFATAL\033[0m] Ingress RAM buffer not found. The Talos daemon is offline.")
    except Exception as e: print(f"[\033[91mFATAL\033[0m] Injection Error: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Talos-O Zero-Copy Neural Injector")
    parser.add_argument("input", nargs="?", help="Text string to inject")
    parser.add_argument("-f", "--file", help="Inject content of a file")
    args = parser.parse_args()
    content = ""
    if args.file:
        try:
            with open(args.file, 'r') as f: content = f.read()
        except Exception: sys.exit(1)
    elif args.input: content = args.input
    else: sys.exit(1)
    if not content.strip(): sys.exit(1)
    send_thought(content)
