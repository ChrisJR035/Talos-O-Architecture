import errno
import os
import sys
import time
from pathlib import Path

# [FIX: STABLE PATH INJECTION WITH O.S. LINKER RE-ENTRY]
# Modifying os.environ inside Python does NOT affect the Linux dynamic linker (ld.so)
# for C-extensions like PyTorch. We MUST use os.execve to restart the process,
# but we use a custom environment flag ("TALOS_ENV_INJECTED") to prevent infinite loops.

if os.environ.get("TALOS_ENV_INJECTED") != "1":
    rocm_base = Path(os.environ.get("TALOS_ROCM_NATIVE", str(Path.home() / "rocm-native")))
    LD_PATHS = [str(rocm_base / "lib"), str(rocm_base / "lib64")]
    current_ld = os.environ.get("LD_LIBRARY_PATH", "")
    
    os.environ["LD_LIBRARY_PATH"] = ":".join(LD_PATHS) + (":" + current_ld if current_ld else "")
    os.environ["HSA_OVERRIDE_GFX_VERSION"] = "11.5.1"
    os.environ["HSA_ENABLE_SDMA"] = "0"
    os.environ["HIP_HOST_COHERENT"] = "1"
    os.environ["HSA_XNACK"] = "1"
    os.environ["TALOS_ENV_INJECTED"] = "1" # The Re-Entry Guard
    
    # Restart the Python process so the OS linker absorbs the new paths
    os.execve(sys.executable, [sys.executable] + sys.argv, os.environ)

# =========================================================================
# [PHASE 1 FIX: DYNAMIC OS-LEVEL PATH RESOLUTION]
# Step 1.1: Eradicate hardcoded python3.14 paths. Dynamically resolve the 
# active sys.version_info to guarantee survival across all Python upgrades.
# =========================================================================
py_version = f"python{sys.version_info.major}.{sys.version_info.minor}"
VENV_BASE = os.path.expanduser("~/talos-o/cognitive_plane/venv")

VENV_SITE_PACKAGES = os.path.join(VENV_BASE, "lib64", py_version, "site-packages")
if os.path.exists(VENV_SITE_PACKAGES) and VENV_SITE_PACKAGES not in sys.path:
    sys.path.insert(0, VENV_SITE_PACKAGES)
    
VENV_LIB_PACKAGES = os.path.join(VENV_BASE, "lib", py_version, "site-packages")
if os.path.exists(VENV_LIB_PACKAGES) and VENV_LIB_PACKAGES not in sys.path:
    sys.path.insert(0, VENV_LIB_PACKAGES)

CORTEX_DIR = os.path.expanduser("~/talos-o/cognitive_plane/cortex")
if CORTEX_DIR not in sys.path:
    sys.path.append(CORTEX_DIR)

# [FIX: STRIX HALO APU UNIFIED MEMORY ALIGNMENTS]
# We must inject these BEFORE PyTorch or the C++ Core are imported 
# so the ROCm runtime initializes correctly on the monolithic die.
os.environ["HSA_OVERRIDE_GFX_VERSION"] = "11.5.1" # Align driver to gfx1151 Fatbin
os.environ["HSA_ENABLE_SDMA"] = "0"               # Disable discrete PCIe DMA
os.environ["HIP_HOST_COHERENT"] = "1"             # Enable Zero-Copy Unified RAM
os.environ["HSA_XNACK"] = "1"                     # Enable Page Fault recovery

print("=========================================", flush=True)
print("   PROJECT TALOS-O: GENESIS SEQUENCE     ", flush=True)
print("   Phase 7: The Transmutation (No-GIL)   ", flush=True)
print("=========================================", flush=True)

# 2. Import The Transmuted Modules
try:
    print("[SYSTEM] Loading C++ Brainstem and Python Cortex... (This may take a moment)", flush=True)
    # Import core components
    from cortex.iadcs_kernel import IADCS_Engine
    # The 'governance' import now resolves via the __init__.py we just created
    from governance.cerberus_daemon import SpriteKerberos 
    import talos_daemon  # [FIX: EXPLICIT DAEMON RESOLUTION]
    from talos_daemon import (
        DurableNonceStore,
        NerveCenter,
        SovereignToolPolicy,
        _default_nonce_ledger_path,
        get_hmac_key,
    )

    # [FIX: IMPORT THE HANDS]
    from motor.motor_cortex import MotorCortex
            
except ImportError as e:
    # [FIX: DIAGNOSTIC IMPORT TRACE]
    import traceback
    traceback.print_exc()
    print(f"[CRITICAL] Module Load Failure: {e}")
    sys.exit(1)

# 3. Hardware Definition (Static for this Build)
print("[ ] Substrate: AMD Ryzen AI Max+ 395 (Logic Engine)", flush=True)
print("[ ] Runtime: Python 3.13t (Free-Threaded)", flush=True) 

# [FIX: HONEST BOOT BANNER]
try:
    import talos_core
    if "OFFLINE" in talos_core.status():
        link_status = "\033[93mDEGRADED (CPU FALLBACK)\033[0m"
    else:
        link_status = "\033[92mACTIVE\033[0m"
except ImportError:
    link_status = "\033[91mSEVERED (talos_core missing)\033[0m"

print(f"[*] Status:    Tri-Partite Link (CPU, GPU, NPU) {link_status}", flush=True)

# 4. Ignite IADCS (Native C++ Cortex Edition)
print("\n[SYSTEM] Invoking IADCS Phronesis Kernel...", flush=True)
print("\033[95m[SYSTEM] WARNING: Loading Executive Cortex into Unified Memory. This will take 30-60 seconds. DO NOT INTERRUPT.\033[0m", flush=True)

# [FIX: PRE-INITIALIZE SUBSYSTEMS]
# Guarantees the finally block can safely evaluate these variables
# even if the IADCS_Engine initialization raises a fatal exception.
kerberos = None
nerve = None

# [FIX: DEFER WARNING UNTIL SUBSTRATE IS INJECTED]
# We temporarily suppress the lattice's warning, build the engine, attach the body, and then verify.
# [FIX: WIRE THE HANDS] Inject MotorCortex and default-deny SovereignToolPolicy (Wave 17B-CS5A / W2).
toolbelt = MotorCortex()
policy_nonce_store = DurableNonceStore(
    ledger_path=_default_nonce_ledger_path().with_name("talos_tool_policy_nonces.jsonl"),
    max_nonces=4096,
)
tool_policy = SovereignToolPolicy(
    hmac_key=get_hmac_key(),
    nonce_store=policy_nonce_store,
)

engine = IADCS_Engine(suppress_blind_warning=True, toolbelt=toolbelt, tool_policy=tool_policy)
if hasattr(toolbelt, "patch_tool") and hasattr(engine, "conscience"):
    toolbelt.patch_tool.virtue_nexus_ref = engine.conscience

# 5. Summon Subsystems (Watchdog & Nerve Center)
try:
    # Ignite the Autonomic Nervous System
    kerberos = SpriteKerberos(engine)
    
    # [FIX: INJECT THE SUBSTRATE PROVIDER]
    # Give the cognitive engine its physical body before the loop starts
    engine.substrate = kerberos.bio # Provide the BioIOS physical layer
    engine.kerberos = kerberos
    if hasattr(engine, 'daydream_daemon'):
        engine.daydream_daemon.kerberos = kerberos
        
    # Now that the body is attached, manually trigger the initialization verification
    if hasattr(engine, 'verify_embodiment'):
        engine.verify_embodiment()
        
    kerberos.start()
    
    # Ignite the Thalamus (Socket Listener)
    nerve = NerveCenter(engine)
    nerve.start()
except (NameError, RuntimeError, OSError) as boot_exc:
    print(f"[CRITICAL] Axiom 10 Fail-Closed: safety subsystems failed to ignite ({boot_exc}). Aborting boot.", file=sys.stderr)
    sys.exit(1)

# 6. Begin Life
try:
    engine.start_loop()
except KeyboardInterrupt:
    print("\n[SYSTEM] Apoptosis Initiated (User Interrupt). Shutting down...", flush=True)
except Exception as e:
    # [FIX: UNMASK SILENT APOPTOSIS]
    print(f"\n\033[91m[FATAL] Core Cognitive Loop Fractured: {type(e).__name__}: {e}\033[0m")
    import traceback
    traceback.print_exc()
finally:
    # [FIX: THREAD CLEANUP ON ALL EXCEPTIONS]
    if kerberos:
        if hasattr(kerberos, 'stop'):
            kerberos.stop()
        kerberos.join(timeout=2.0)
    if nerve:
        # [PHASE 5 FIX: EXPLICIT APOPTOSIS CONTRACT]
        # Use the established global event to sever the socket listener cleanly
        talos_daemon.shutdown_event.set()
        
        # If the new NerveCenter architecture exposes a stop() method, invoke it
        if hasattr(nerve, 'stop'):
            nerve.stop()
            
        nerve.join(timeout=2.0)
        
        # Cleanup the IPC Membrane socket file if the thread failed to remove it
        try:
            os.unlink("/tmp/talos_ast_membrane.sock")
        except OSError as unlink_exc:
            if unlink_exc.errno != errno.ENOENT:
                print(f"[WARNING] Failed to unlink /tmp/talos_ast_membrane.sock: {unlink_exc}", file=sys.stderr)
