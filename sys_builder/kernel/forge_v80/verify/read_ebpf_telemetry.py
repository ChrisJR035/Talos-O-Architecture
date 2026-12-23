#!/usr/bin/env python3
"""Zero-syscall mmap() reader for Talos-O's BPF_F_MMAPABLE telemetry array."""
import ctypes
import mmap
import os
import struct
import time

SYS_BPF = 321        # x86_64 __NR_bpf
BPF_OBJ_GET = 7
BPF_F_RDONLY = 1 << 3
MAP_FAILED = ctypes.c_void_p(-1).value
PIN_PATH = b"/sys/fs/bpf/talos_telemetry/talos_telem_map\x00"


class BpfObjAttr(ctypes.Structure):
    _fields_ = [
        ("pathname", ctypes.c_uint64),
        ("bpf_fd", ctypes.c_uint32),
        ("file_flags", ctypes.c_uint32),
    ]


libc = ctypes.CDLL("libc.so.6", use_errno=True)
libc.syscall.restype = ctypes.c_long
libc.mmap.argtypes = [
    ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_longlong,
]
libc.mmap.restype = ctypes.c_void_p
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.munmap.restype = ctypes.c_int


def open_pinned_map(path: bytes, file_flags: int) -> int:
    path_buf = ctypes.create_string_buffer(path)
    attr = BpfObjAttr(
        pathname=ctypes.addressof(path_buf),
        bpf_fd=0,
        file_flags=file_flags,
    )
    fd = libc.syscall(
        ctypes.c_long(SYS_BPF),
        ctypes.c_long(BPF_OBJ_GET),
        ctypes.byref(attr),
        ctypes.c_long(ctypes.sizeof(attr)),
    )
    if fd < 0:
        err = ctypes.get_errno()
        raise OSError(err, f"bpf(BPF_OBJ_GET, flags={file_flags}) failed: {os.strerror(err)}")
    return int(fd)


def try_mmap_and_read(file_flags: int, label: str) -> bool:
    page_size = os.sysconf("SC_PAGE_SIZE")
    fd = open_pinned_map(PIN_PATH, file_flags)
    try:
        target = os.readlink(f"/proc/self/fd/{fd}")
        print(f"[INFO] {label}: fd={fd} -> {target}")

        # Attempt 1: standard Python mmap.mmap
        try:
            mm = mmap.mmap(fd, page_size, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ)
            try:
                print(f"[PASS] Python mmap.mmap succeeded ({label}, {page_size}B page)")
                for i in range(4):
                    seq, samples, max_ns, last_ns, bo_moves = struct.unpack_from("<5Q", mm, 0)
                    print(
                        f"  t={i * 0.5:3.1f}s | seq={seq:<8d} sched_samples={samples:<8d} "
                        f"last_lat={last_ns/1000.0:6.2f}us max_lat={max_ns/1000.0:7.2f}us bo_moves={bo_moves}"
                    )
                    time.sleep(0.5)
                return True
            finally:
                mm.close()
        except OSError as e:
            print(f"[WARN] Python mmap.mmap ({label}) failed: {e}")

        # Attempt 2: direct libc.mmap (bypasses CPython mmapmodule.c checks)
        ptr = libc.mmap(None, page_size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        if ptr == MAP_FAILED:
            err = ctypes.get_errno()
            print(f"[WARN] direct libc.mmap ({label}) failed: [Errno {err}] {os.strerror(err)}")
            return False

        try:
            print(f"[PASS] direct libc.mmap succeeded ({label}, ptr=0x{ptr:x}, {page_size}B page)")
            buf = (ctypes.c_uint64 * 5).from_address(ptr)
            for i in range(4):
                seq, samples, max_ns, last_ns, bo_moves = buf[0], buf[1], buf[2], buf[3], buf[4]
                print(
                    f"  t={i * 0.5:3.1f}s | seq={seq:<8d} sched_samples={samples:<8d} "
                    f"last_lat={last_ns/1000.0:6.2f}us max_lat={max_ns/1000.0:7.2f}us bo_moves={bo_moves}"
                )
                time.sleep(0.5)
            return True
        finally:
            libc.munmap(ptr, page_size)
    finally:
        os.close(fd)


def main() -> None:
    # Kernel bpf_map_mmap requires file_flags=0 with PROT_READ
    if False:
        return
    if try_mmap_and_read(0, "RW_OPEN_RO_MMAP"):
        return
    raise SystemExit("[FAIL] All mmap attempts failed; check bpftool map show output above.")


if __name__ == "__main__":
    main()
