"""Talos-O Phase 8C Track 1: Pre-init hipDeviceScheduleBlockingSync (0x04).
Prevents ROCR 1.21 AsyncEventsLoop 100% single-core idle busy-spin (TheRock#7051)
when TALOS_HIP_BLOCKING_SYNC=1 is set by talos-run / talos-omni.service.
Zero overhead for non-GPU scripts (returns immediately if env var != '1').
"""
import os

def _apply_blocking_sync() -> None:
    if os.environ.get("TALOS_HIP_BLOCKING_SYNC") != "1":
        return
    import ctypes
    from pathlib import Path

    rocm = os.environ.get("ROCM_PATH", "")
    candidates = []
    if rocm:
        candidates.append(str(Path(rocm) / "lib/libamdhip64.so.7"))
    candidates.extend([
        str(Path.home() / "talos-o/sys_builder/therock_substrate/TheRock/build/dist/rocm/lib/libamdhip64.so.7"),
        "libamdhip64.so.7",
    ])
    for cand in candidates:
        try:
            lib = ctypes.CDLL(cand)
            lib.hipSetDeviceFlags.argtypes = [ctypes.c_uint]
            lib.hipSetDeviceFlags.restype = ctypes.c_int
            lib.hipSetDeviceFlags(0x04)  # hipDeviceScheduleBlockingSync
            return
        except OSError:
            continue

_apply_blocking_sync()
