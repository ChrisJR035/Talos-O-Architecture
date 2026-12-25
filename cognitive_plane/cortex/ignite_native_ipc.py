"""
Talos-O Sovereign Zero-Copy NPU IPC Bridge (v19.0)
Protocol: 8192B POSIX SHM (/dev/shm/talos_latent_{in,out}) + 64B SynapsePacketHeader
          + AF_UNIX SOCK_DGRAM doorbell (/run/talos/npu_doorbell.sock)
          + F_SEAL_SHRINK memfd/DMA-BUF slot registration (/run/talos/npu_dmabuf.sock).
"""
import array
import fcntl
import getpass
import logging
import mmap
import os
import secrets
import socket
import struct
import subprocess
import sys
import time
import numpy as np

RUN_DIR = os.environ.get("TALOS_RUN_DIR", "/run/talos")
DOORBELL_SOCK = os.path.join(RUN_DIR, "npu_doorbell.sock")
DMABUF_SOCK = os.path.join(RUN_DIR, "npu_dmabuf.sock")
SHM_INGRESS_PATH = "/dev/shm/talos_latent_in"
SHM_EGRESS_PATH = "/dev/shm/talos_latent_out"

TENSOR_BYTES = 8192
HEADER_BYTES = 64
MAX_PAYLOAD_BYTES = TENSOR_BYTES - HEADER_BYTES  # 8128 B
SYNAPSE_HDR_FMT = "<QQIIQ32s"  # req_gen, submit_ts_ns, opcode, payload_bytes, nonce, reserved
assert struct.calcsize(SYNAPSE_HDR_FMT) == HEADER_BYTES

DIM_LATENT = 1024  # 1024 float32 amplitude values = 4096 B (fits cleanly in 8128 B payload)
OPCODE_STDP = 3
OPCODE_EPISTEMIC = 4
OPCODE_MPC = 5


def invoke_sovereign_subprocess(module_path: str, payload_args: list) -> str:
    """Spawns a subprocess anchored to sys.executable with a clean, portable environment."""
    if not os.path.exists(module_path):
        raise FileNotFoundError(f"Subprocess module missing: {module_path}")

    clean_env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": os.path.expanduser("~"),
        "USER": getpass.getuser(),
        "LANG": "C.UTF-8",
        "TALOS_RUN_DIR": RUN_DIR,
    }
    try:
        result = subprocess.run(
            [sys.executable, module_path] + payload_args,
            env=clean_env,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout
    except subprocess.CalledProcessError as e:
        logging.critical("Subprocess Execution Failure: %s", e.stderr)
        raise RuntimeError("Epistemic routing failed during sovereign subprocess invocation.")


def create_sealed_memfd(size_bytes: int, name: str = "talos_npu_slot") -> int:
    """Allocates a page-aligned memfd sealed with F_SEAL_SHRINK|F_SEAL_GROW|F_SEAL_SEAL."""
    if size_bytes < 4096 or (size_bytes % 4096) != 0:
        raise ValueError("size_bytes must be a positive multiple of 4096.")
    fd = os.memfd_create(name, os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    os.ftruncate(fd, size_bytes)
    seals = fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SEAL
    fcntl.fcntl(fd, fcntl.F_ADD_SEALS, seals)
    return fd


def register_dmabuf_slot(fd: int, slot_id: int = 0, socket_path: str = DMABUF_SOCK, timeout: float = 2.0) -> None:
    """Transfers a sealed memfd or DMA-BUF FD to talos_npu_daemon via SCM_RIGHTS."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as cli:
        cli.settimeout(timeout)
        cli.connect(socket_path)
        payload = struct.pack("<I", int(slot_id) & 0xFFFFFFFF)
        ancillary = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [fd]))]
        sent = cli.sendmsg([payload], ancillary)
        if sent != len(payload):
            raise RuntimeError(f"Partial SCM_RIGHTS sendmsg: {sent}/{len(payload)}")


def send_tensor_zero_copy(
    tensor: np.ndarray,
    socket_path: str = DOORBELL_SOCK,
    timeout: float = 1.0,
    nonce: int | None = None,
    opcode: int = OPCODE_STDP,
) -> dict:
    """
    Zero-copy synaptic pulse into talos_npu_daemon v19.0 over 8192B SHM + SOCK_DGRAM doorbell.
    Payload occupies bytes 64..8191; SynapsePacketHeader occupies bytes 0..63.
    """
    if tensor.dtype not in (np.float32, np.complex64, np.uint8):
        raise TypeError("Tensor must be float32, complex64, or uint8.")
    if tensor.dtype != np.uint8 and not np.all(np.isfinite(tensor)):
        raise ValueError("Tensor contains non-finite values.")

    arr = np.ascontiguousarray(tensor)
    if arr.dtype == np.complex64:
        payload_arr = np.abs(arr).astype(np.float32)
    else:
        payload_arr = arr

    raw_bytes = payload_arr.tobytes()
    if len(raw_bytes) > MAX_PAYLOAD_BYTES:
        raise ValueError(f"Payload {len(raw_bytes)}B exceeds {MAX_PAYLOAD_BYTES}B SHM ceiling.")

    nonce_val = (secrets.randbits(64) or 1) if nonce is None else int(nonce)
    if nonce_val <= 0 or nonce_val > 0xFFFFFFFFFFFFFFFF:
        raise ValueError("nonce must be a positive uint64.")

    if not os.path.exists(SHM_INGRESS_PATH) or not os.path.exists(SHM_EGRESS_PATH):
        raise RuntimeError("Brainstem SHM tunnels missing (is talos-npu-brainstem.service active?).")

    with open(SHM_INGRESS_PATH, "r+b") as fin, open(SHM_EGRESS_PATH, "r+b") as fout:
        mm_in = mmap.mmap(fin.fileno(), TENSOR_BYTES, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        mm_out = mmap.mmap(fout.fileno(), TENSOR_BYTES, prot=mmap.PROT_READ)
        try:
            in_gen = struct.unpack_from("<Q", mm_in, 0)[0]
            out_gen = struct.unpack_from("<Q", mm_out, 0)[0]
            req_gen = max(in_gen, out_gen) + 1

            # 1. Write payload strictly into bytes 64..8191 BEFORE publishing header
            mm_in[HEADER_BYTES : HEADER_BYTES + len(raw_bytes)] = raw_bytes

            # 2. Publish 64-byte SynapsePacketHeader with CLOCK_MONOTONIC lease timestamp
            t0_ns = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
            struct.pack_into(
                SYNAPSE_HDR_FMT,
                mm_in,
                0,
                req_gen,
                t0_ns,
                int(opcode),
                len(raw_bytes),
                nonce_val,
                b"\x00" * 32,
            )

            # 3. Ring non-blocking AF_UNIX SOCK_DGRAM doorbell (syscall memory barrier)
            with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as db:
                db.sendto(struct.pack("<I", 0), socket_path)

            # 4. Wait for daemon release-ordered req_gen + nonce echo in egress header
            deadline_ns = t0_ns + int(timeout * 1_000_000_000)
            while True:
                ack_gen, _, _, _, ack_nonce, _ = struct.unpack_from(SYNAPSE_HDR_FMT, mm_out, 0)
                if ack_gen == req_gen and ack_nonce == nonce_val:
                    t1_ns = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
                    out_payload = bytes(mm_out[HEADER_BYTES : HEADER_BYTES + len(raw_bytes)])
                    return {
                        "ack": True,
                        "req_gen": req_gen,
                        "nonce": nonce_val,
                        "opcode": int(opcode),
                        "bytes": len(raw_bytes),
                        "rtt_us": round((t1_ns - t0_ns) / 1000.0, 2),
                        "out_payload": out_payload,
                        "protocol_version": 2,
                    }
                if time.clock_gettime_ns(time.CLOCK_MONOTONIC) >= deadline_ns:
                    raise TimeoutError(
                        f"Timeout waiting for NPU brainstem ack (req_gen={req_gen}, last_out={ack_gen})"
                    )
                time.sleep(0.00005)
        finally:
            mm_in.close()
            mm_out.close()


def try_send_tensor_zero_copy(
    tensor: np.ndarray,
    socket_path: str = DOORBELL_SOCK,
    timeout: float = 1.0,
    nonce: int | None = None,
    opcode: int = OPCODE_STDP,
) -> dict:
    """Structured failure wrapper for zero-copy NPU IPC."""
    try:
        return send_tensor_zero_copy(tensor, socket_path=socket_path, timeout=timeout, nonce=nonce, opcode=opcode)
    except TimeoutError as e:
        raise RuntimeError(f"IPC doorbell timeout: {e}") from e
    except Exception as e:
        return {"ack": False, "error": str(e)}


def main() -> None:
    print("[v19.0 NPU IPC] Dispatching 5 live synaptic pulses via /run/talos/npu_doorbell.sock...")
    rng = np.random.default_rng(42)
    rtts = []
    for i in range(5):
        tensor = (
            rng.standard_normal((1, DIM_LATENT), dtype=np.float32)
            + 1j * rng.standard_normal((1, DIM_LATENT), dtype=np.float32)
        ).astype(np.complex64)
        res = send_tensor_zero_copy(tensor)
        rtts.append(res["rtt_us"])
        print(
            f"  pulse {i + 1}: ack={res['ack']} req_gen={res['req_gen']} "
            f"bytes={res['bytes']} rtt={res['rtt_us']:.1f} us"
        )
    print(f"[PASS] 5/5 live Python -> Brainstem -> AIE2P pulses completed (median={sorted(rtts)[2]:.1f} us)")


if __name__ == "__main__":
    main()
