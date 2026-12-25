#!/usr/bin/env python3
"""
Zero-syscall mmap() Max-Vote controller/inspector for /sys/fs/bpf/talos_scx/talos_brake_state.
Usage:
  talos-scx-brake.py status
  talos-scx-brake.py set <0|1|2> [manual|guard|npu]
"""
import ctypes
import mmap
import os
import struct
import sys
import time

SYS_BPF = 321
BPF_OBJ_GET = 7
PIN_PATH = b"/sys/fs/bpf/talos_scx/talos_brake_state\x00"
STALE_NS = 5_000_000_000  # Ignore peer timed votes older than 5 seconds
FMT = "<IIQQQQIIQQ"


class BpfObjAttr(ctypes.Structure):
    _fields_ = [("pathname", ctypes.c_uint64), ("bpf_fd", ctypes.c_uint32), ("file_flags", ctypes.c_uint32)]


def open_brake_map() -> int:
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.syscall.restype = ctypes.c_long
    pbuf = ctypes.create_string_buffer(PIN_PATH)
    attr = BpfObjAttr(pathname=ctypes.addressof(pbuf), bpf_fd=0, file_flags=0)
    fd = libc.syscall(ctypes.c_long(SYS_BPF), ctypes.c_long(BPF_OBJ_GET), ctypes.byref(attr), ctypes.c_long(ctypes.sizeof(attr)))
    if fd < 0:
        err = ctypes.get_errno()
        raise OSError(err, f"Cannot open {PIN_PATH.decode().rstrip(chr(0))}: {os.strerror(err)}")
    return int(fd)


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    fd = open_brake_map()
    page = os.sysconf("SC_PAGE_SIZE")
    prot = mmap.PROT_READ | (mmap.PROT_WRITE if cmd == "set" else 0)
    try:
        mm = mmap.mmap(fd, page, flags=mmap.MAP_SHARED, prot=prot)
        try:
            if cmd == "set":
                if len(sys.argv) < 3:
                    raise SystemExit("Usage: talos-scx-brake.py set <0|1|2> [manual|guard|npu]")
                level = int(sys.argv[2])
                voter = sys.argv[3] if len(sys.argv) > 3 else "manual"
                if level not in (0, 1, 2) or voter not in ("manual", "guard", "npu"):
                    raise SystemExit("Usage: talos-scx-brake.py set <0|1|2> [manual|guard|npu]")

                _cur, v_npu, _ad, _cd, _ct, _lh, v_guard, v_man, npu_ts, guard_ts = struct.unpack_from(FMT, mm, 0)
                now_ns = time.monotonic_ns()

                # Update ONLY the caller's own vote + timestamp (never overwrite kernel counters at 8..39)
                if voter == "npu":
                    v_npu, npu_ts = level, now_ns
                    struct.pack_into("<I", mm, 4, v_npu)
                    struct.pack_into("<Q", mm, 48, npu_ts)
                elif voter == "guard":
                    v_guard, guard_ts = level, now_ns
                    struct.pack_into("<I", mm, 40, v_guard)
                    struct.pack_into("<Q", mm, 56, guard_ts)
                else:
                    v_man = level
                    struct.pack_into("<I", mm, 44, v_man)

                eff_npu = v_npu if (npu_ts > 0 and (now_ns - npu_ts) <= STALE_NS) else 0
                eff_guard = v_guard if (guard_ts > 0 and (now_ns - guard_ts) <= STALE_NS) else 0
                eff_level = max(eff_npu, eff_guard, v_man)
                struct.pack_into("<I", mm, 0, eff_level)

            level, v_npu, auto_d, ctx_d, ctx_th, last_h, v_guard, v_man, npu_ts, guard_ts = struct.unpack_from(FMT, mm, 0)
            print(
                f"brake_level={level} votes(npu={v_npu},guard={v_guard},manual={v_man}) "
                f"autonomic_dispatches={auto_d} cortex_dispatches={ctx_d} "
                f"cortex_throttled={ctx_th} last_hard_ns={last_h}"
            )
        finally:
            mm.close()
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()
