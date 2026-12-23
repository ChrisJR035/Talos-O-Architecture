#!/usr/bin/env python3
"""Zero-syscall mmap() controller/inspector for /sys/fs/bpf/talos_scx/talos_brake_state."""
import ctypes
import mmap
import os
import struct
import sys

SYS_BPF = 321
BPF_OBJ_GET = 7
PIN_PATH = b"/sys/fs/bpf/talos_scx/talos_brake_state\x00"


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
                level = int(sys.argv[2])
                if level not in (0, 1, 2):
                    raise SystemExit("Usage: talos-scx-brake.py set <0|1|2>")
                struct.pack_into("<I", mm, 0, level)
            level, _res, auto_d, ctx_d, ctx_th, last_h = struct.unpack_from("<IIQQQQ", mm, 0)
            print(
                f"brake_level={level} autonomic_dispatches={auto_d} "
                f"cortex_dispatches={ctx_d} cortex_throttled={ctx_th} last_hard_ns={last_h}"
            )
        finally:
            mm.close()
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()
