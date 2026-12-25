#!/usr/bin/env python3
"""
TALOS-O: OUROBOROS FORGE (v20.0 — Sovereign Phase 7 Full-ELF REM-JIT Orchestrator)
Target: AMD Strix Halo (1022:17f0, AIE2P / npu2_2col) | Linux 7.3.10+ in-tree amdxdna
Philosophy: "Imperfection is the gradient of becoming. Metabolize errors; never hide them."

Upgrades from legacy v19.0:
- Canonical promoted compiler symlinks (peano_local, mlir_aie_local) — zero Vitis, zero PEANO_PROXY.
- Full-ELF 5-gate build delegation via compile_cortex_elf.sh -> vault/rem_<ts>_<pid>/cortex.elf.
- Exact 256-byte BiophysicalState + NpuBrainstemOverlay ("TLS2") seqlock telemetry verification.
- Axiom 2/10 REM-Sleep thermal gate (T_cpu < 62C, brake_vote == 0, 60s cooldown) & CCD1 cgroup throttling.
- Transactional Canary Gate hot-swap over /run/talos/npu_ctl.sock (`hotswap <dir>`), atomic symlink flip
  (current / previous), Kuramoto phase & MPC verification, and evolution ledger recording.
"""

import argparse
import atexit
import ctypes
import fcntl
import hashlib
import json
import math
import os
import shutil
import socket
import struct
import subprocess
import sys
import time
from datetime import datetime, timezone
from multiprocessing import shared_memory
from pathlib import Path

TALOS_ROOT = Path(os.environ.get("TALOS_ROOT", Path(__file__).resolve().parents[2]))
CORTEX_DIR = Path(os.environ.get("TALOS_CORTEX_DIR_ROOT", TALOS_ROOT / "cognitive_plane/cortex"))
VAULT_DIR = CORTEX_DIR / "vault"
CURRENT_LINK = CORTEX_DIR / "current"
PREVIOUS_LINK = CORTEX_DIR / "previous"
COMPILE_WRAPPER = CORTEX_DIR / "compile_cortex_elf.sh"

PEANO_LOCAL = TALOS_ROOT / "sys_builder/compilers/peano_local"
MLIR_AIE_LOCAL = TALOS_ROOT / "sys_builder/compilers/mlir_aie_local"
STATE_DIR = Path(os.environ.get("TALOS_STATE_DIR", TALOS_ROOT / "state"))
LEDGER_FILE = STATE_DIR / "npu_evolution_ledger.jsonl"
COOLDOWN_FILE = STATE_DIR / "rem_jit_last_run.ts"

RUN_DIR = Path(os.environ.get("TALOS_RUN_DIR", "/run/talos"))
CTL_SOCK = Path(os.environ.get("TALOS_NPU_CTL_SOCK", str(RUN_DIR / "npu_ctl.sock")))

ABI_MAGIC_TLS2 = 0x544C5332
REM_MAX_TEMP_C = float(os.environ.get("TALOS_REM_MAX_TEMP_C", "62.0"))
REM_COOLDOWN_SEC = float(os.environ.get("TALOS_REM_COOLDOWN_SEC", "60.0"))
MIN_KURAMOTO_R = 0.85


class NpuBrainstemOverlay(ctypes.Structure):
    _fields_ = [
        ("npu_cycle_count", ctypes.c_uint64),
        ("npu_last_disp_us", ctypes.c_uint32),
        ("npu_p99_disp_us", ctypes.c_uint32),
        ("npu_free_energy", ctypes.c_float),
        ("npu_binary_crc32", ctypes.c_uint32),
        ("npu_power_mode", ctypes.c_uint8),
        ("npu_brake_vote", ctypes.c_uint8),
        ("npu_thermal_token", ctypes.c_uint8),
        ("npu_health_flags", ctypes.c_uint8),
        ("abi_magic", ctypes.c_uint32),
    ]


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
        ("implicit_padding", ctypes.c_uint8 * 4),
        ("gbnf_friction_index", ctypes.c_double),
        ("ebpf_psi_mem_some_us", ctypes.c_uint64),
        ("ebpf_psi_cpu_some_us", ctypes.c_uint64),
        ("ebpf_sched_max_lat_ns", ctypes.c_uint64),
        ("ebpf_kfd_evictions", ctypes.c_uint64),
        ("ebpf_gtt_used_mb", ctypes.c_uint32),
        ("ebpf_cma_free_mb", ctypes.c_uint32),
        ("ebpf_pkg_power_mw", ctypes.c_uint32),
        ("ebpf_npu_active_cols", ctypes.c_uint16),
        ("ebpf_taint_mask", ctypes.c_uint16),
        ("npu_ext", NpuBrainstemOverlay),
    ]


assert ctypes.sizeof(NpuBrainstemOverlay) == 32, "NpuBrainstemOverlay ABI drift"
assert ctypes.sizeof(BiophysicalState) == 256, "BiophysicalState ABI drift"
assert BiophysicalState.t_cpu.offset == 96
assert BiophysicalState.ebpf_psi_mem_some_us.offset == 176
assert BiophysicalState.npu_ext.offset == 224


_lock_fd = None


def _close_lock() -> None:
    global _lock_fd
    if _lock_fd is not None:
        try:
            os.close(_lock_fd)
        except OSError:
            pass
        _lock_fd = None


atexit.register(_close_lock)


def acquire_forge_lock() -> None:
    global _lock_fd
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    if not os.path.isdir(runtime_dir):
        runtime_dir = "/tmp"
    lock_file = Path(os.environ.get("TALOS_FORGE_LOCK", os.path.join(runtime_dir, "talos_ouroboros.lock")))
    lock_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    _lock_fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(_lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("Another Ouroboros Forge instance is active (EX_TEMPFAIL).")


def verify_toolchains() -> dict:
    peano_real = PEANO_LOCAL.resolve(strict=True)
    mlir_real = MLIR_AIE_LOCAL.resolve(strict=True)
    req_bins = [
        peano_real / "bin/clang++",
        peano_real / "bin/llvm-nm",
        peano_real / "bin/llvm-size",
        mlir_real / "bin/aiecc",
        mlir_real / "bin/aiebu-dump",
        COMPILE_WRAPPER,
    ]
    for b in req_bins:
        if not (b.is_file() and os.access(b, os.X_OK)):
            raise RuntimeError(f"Missing or non-executable Phase 7 toolchain binary: {b}")
    return {
        "peano_root": str(peano_real),
        "mlir_aie_root": str(mlir_real),
        "compile_wrapper": str(COMPILE_WRAPPER),
    }


def read_biophysical_seqlock(timeout_s: float = 1.5) -> BiophysicalState:
    shm = shared_memory.SharedMemory(name="talos_telemetry", track=False)
    try:
        if len(shm.buf) < 256:
            raise RuntimeError(f"Truncated /dev/shm/talos_telemetry ({len(shm.buf)}B < 256B)")
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            s1 = int.from_bytes(shm.buf[:8], byteorder=sys.byteorder)
            if s1 & 1:
                time.sleep(0.001)
                continue
            raw = bytes(shm.buf[:256])
            s2 = int.from_bytes(shm.buf[:8], byteorder=sys.byteorder)
            if s1 == s2 and (s1 & 1) == 0:
                st = BiophysicalState.from_buffer_copy(raw)
                if st.npu_ext.abi_magic != ABI_MAGIC_TLS2:
                    raise RuntimeError(
                        f"Telemetry ABI magic mismatch: 0x{st.npu_ext.abi_magic:08x} != 0x{ABI_MAGIC_TLS2:08x}"
                    )
                return st
        raise RuntimeError("Telemetry seqlock contention timeout.")
    finally:
        shm.close()


def send_npu_ctl(cmd: str, timeout: float = 5.0) -> dict:
    if not CTL_SOCK.exists():
        raise FileNotFoundError(f"Brainstem control socket missing: {CTL_SOCK}")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as cli:
        cli.settimeout(timeout)
        cli.connect(str(CTL_SOCK))
        cli.sendall((cmd.strip() + "\n").encode("utf-8"))
        chunks = []
        while True:
            data = cli.recv(4096)
            if not data:
                break
            chunks.append(data)
    raw = b"".join(chunks).decode("utf-8", errors="replace").strip()
    return json.loads(raw)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(65536), b""):
            h.update(blk)
    return h.hexdigest()


def check_rem_thermal_gate(force_thermal: bool = False) -> dict:
    st = read_biophysical_seqlock()
    t_cpu = float(st.t_cpu)
    brake = int(st.npu_ext.npu_brake_vote)
    if not math.isfinite(t_cpu) or t_cpu <= 0.0 or t_cpu > 115.0:
        raise RuntimeError(f"Invalid T_cpu reading from seqlock: {t_cpu}")
    if not force_thermal:
        if brake > 0:
            raise RuntimeError(f"REM-JIT blocked by active thermal brake (brake_vote={brake}, T_cpu={t_cpu:.1f}C).")
        if t_cpu >= REM_MAX_TEMP_C:
            raise RuntimeError(f"REM-JIT thermal gate blocked: T_cpu={t_cpu:.1f}C >= {REM_MAX_TEMP_C:.1f}C.")
        if COOLDOWN_FILE.is_file():
            try:
                elapsed = time.time() - float(COOLDOWN_FILE.read_text(encoding="utf-8").strip())
                if elapsed < REM_COOLDOWN_SEC:
                    raise RuntimeError(
                        f"REM-JIT cooldown active ({elapsed:.1f}s / {REM_COOLDOWN_SEC:.0f}s)."
                    )
            except ValueError:
                pass
    return {
        "t_cpu_c": round(t_cpu, 2),
        "dT_dt": round(float(st.dT_dt), 4),
        "brake_vote": brake,
        "thermal_token": int(st.npu_ext.npu_thermal_token),
        "npu_cycles": int(st.npu_ext.npu_cycle_count),
        "kuramoto_r": round(float(st.kuramoto_r), 4),
    }


def validate_elf_bundle(bundle_dir: Path) -> dict:
    elf_path = bundle_dir / "cortex.elf"
    manifest_path = bundle_dir / "manifest.sha256"
    if not elf_path.is_file() or elf_path.stat().st_size < 4096:
        raise RuntimeError(f"Missing or truncated cortex.elf in {bundle_dir}")
    with elf_path.open("rb") as f:
        hdr = f.read(16)
    if hdr[:4] != b"\x7fELF" or hdr[7] != 0x45:
        raise RuntimeError(f"Invalid AIE2P Full-ELF header in {elf_path} (OS/ABI=0x{hdr[7]:02x})")
    digest = sha256_file(elf_path)
    if manifest_path.is_file():
        recorded = manifest_path.read_text(encoding="utf-8").strip().split()[0]
        if recorded != digest:
            raise RuntimeError(f"SHA-256 mismatch for {elf_path}: {digest} != {recorded}")
    return {"elf_path": str(elf_path), "sha256": digest, "bytes": elf_path.stat().st_size}


def atomic_flip_current(target_dir: Path) -> str | None:
    prev_target = str(CURRENT_LINK.resolve()) if CURRENT_LINK.exists() else None
    if prev_target and prev_target != str(target_dir):
        prev_tmp = CORTEX_DIR / ".previous.tmp"
        if prev_tmp.is_symlink() or prev_tmp.exists():
            prev_tmp.unlink()
        prev_tmp.symlink_to(prev_target)
        os.replace(prev_tmp, PREVIOUS_LINK)
    cur_tmp = CORTEX_DIR / ".current.tmp"
    if cur_tmp.is_symlink() or cur_tmp.exists():
        cur_tmp.unlink()
    cur_tmp.symlink_to(str(target_dir))
    os.replace(cur_tmp, CURRENT_LINK)
    return prev_target


def append_ledger(record: dict) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    record["ts_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with LEDGER_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


def trigger_micro_jit_hotswap(artifact_path: str) -> dict:
    """Preserved MoLE expert socket hook for zero-downtime Python/ROCm adapter updates."""
    socket_path = "/tmp/talos_nerve.sock"
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(5.0)
        sock.connect(socket_path)
        payload = json.dumps({
            "opcode": "MICRO_JIT_HOTSWAP",
            "target_layer": "MoLE_Expert",
            "artifact_path": artifact_path,
            "timestamp": time.time(),
        }).encode("utf-8")
        sock.sendall(struct.pack("!I", len(payload)) + payload)
    return {"status": "SUCCESS", "action": "micro_jit_hotswap", "artifact": artifact_path}


def submit_structural_modification(payload: dict) -> dict:
    """
    Transactional Phase 7 Full-ELF REM-Sleep Micro-JIT API.
    Supports:
      - target_layers=["mole_expert"] / intent="hot_swap" -> MoLE nerve socket
      - dry_run=True -> full pre-flight audit (toolchains, 256B TLS2 seqlock, thermal gate, live daemon status)
      - force_thermal=True -> bypass 62C REM-sleep gate for explicit mechanic CLI builds
    """
    target_layers = payload.get("target_layers", [])
    adapter_weights = payload.get("adapter_weights", {})
    if "mole_expert" in target_layers or payload.get("intent") == "hot_swap":
        artifact_path = adapter_weights if isinstance(adapter_weights, str) else adapter_weights.get("path")
        if artifact_path and os.path.exists(artifact_path):
            try:
                return trigger_micro_jit_hotswap(artifact_path)
            except Exception as e:
                return {"status": "FAILURE", "error": str(e)}

    dry_run = bool(payload.get("dry_run", False))
    force_thermal = bool(payload.get("force_thermal", False))
    stage_dir = None

    try:
        acquire_forge_lock()
        tc = verify_toolchains()
        thermal = check_rem_thermal_gate(force_thermal=force_thermal)
        live_before = send_npu_ctl("status")

        if dry_run:
            cur_bundle = validate_elf_bundle(CURRENT_LINK.resolve())
            return {
                "status": "DRY_RUN_PASS",
                "toolchains": tc,
                "thermal_gate": thermal,
                "active_bundle": cur_bundle,
                "daemon_status": {
                    "bound": live_before.get("bound"),
                    "binary_kind": live_before.get("binary_kind"),
                    "access_mode": live_before.get("access_mode"),
                    "mpc_valid": live_before.get("mpc_valid"),
                    "cycles": live_before.get("cycles"),
                    "p50_us": live_before.get("lat_us", {}).get("p50"),
                },
            }

        VAULT_DIR.mkdir(parents=True, exist_ok=True)
        tag = f"rem_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{os.getpid()}"
        stage_dir = VAULT_DIR / tag
        stage_dir.mkdir(mode=0o755, exist_ok=False)

        # Isolate compile onto CCD1 housekeeping cores 8-11,24-27 at Nice=15 (Axiom 2 & 10)
        cmd = ["nice", "-n", "15", "taskset", "-c", "8-11,24-27", str(COMPILE_WRAPPER), str(stage_dir)]
        env = os.environ.copy()
        env["TALOS_ROOT"] = str(TALOS_ROOT)
        env["AIE_KERNEL_COMPILE_JOBS"] = "2"
        env["AIE_KERNEL_PCH"] = "1"
        env.pop("XILINX_VITIS", None)
        env.pop("XILINX_VIVADO", None)

        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180)
        if proc.returncode != 0:
            raise RuntimeError(f"compile_cortex_elf.sh failed (rc={proc.returncode}): {proc.stderr[-800:]}")

        bundle = validate_elf_bundle(stage_dir)

        # Transactional Canary Gate Hot-Swap inside live talos_npu_daemon v19.1
        hs = send_npu_ctl(f"hotswap {stage_dir}", timeout=10.0)
        if not hs.get("ok"):
            raise RuntimeError(f"Brainstem Canary Gate rejected {stage_dir}: {hs}")

        # Post-swap Kuramoto & MPC verification
        time.sleep(0.25)
        live_after = send_npu_ctl("status")
        kura_r = float(live_after.get("kuramoto_r_q15", 0)) / 32767.0
        if not live_after.get("bound") or not live_after.get("mpc_valid") or kura_r < MIN_KURAMOTO_R:
            prev_real = str(CURRENT_LINK.resolve())
            try:
                send_npu_ctl(f"hotswap {prev_real}", timeout=10.0)
            except Exception:
                pass
            raise RuntimeError(
                f"Post-swap verification failed (bound={live_after.get('bound')}, "
                f"mpc_valid={live_after.get('mpc_valid')}, kuramoto_r={kura_r:.3f}); rolled back."
            )

        prev_target = atomic_flip_current(stage_dir)
        COOLDOWN_FILE.write_text(str(time.time()), encoding="utf-8")

        rec = {
            "event": "rem_jit_promoted",
            "version": tag,
            "elf_sha256": bundle["sha256"],
            "elf_bytes": bundle["bytes"],
            "previous": prev_target,
            "t_cpu_c": thermal["t_cpu_c"],
            "p50_us": live_after.get("lat_us", {}).get("p50"),
            "tile_cycles": live_after.get("tile_cycles"),
            "promoted": True,
        }
        append_ledger(rec)
        return {"status": "SUCCESS", **rec}

    except Exception as e:
        append_ledger({
            "event": "rem_jit_aborted",
            "stage_dir": str(stage_dir) if stage_dir else None,
            "error": str(e),
            "promoted": False,
        })
        return {"status": "FAILURE", "error": str(e)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Talos-O Ouroboros Forge v20.0 (Full-ELF REM-JIT)")
    ap.add_argument("--dry-run", action="store_true", help="Verify toolchains, 256B TLS2 seqlock, thermal gate & daemon")
    ap.add_argument("--force-thermal", action="store_true", help="Bypass 62C REM-sleep gate for manual mechanic build")
    args = ap.parse_args()
    res = submit_structural_modification({
        "target_layers": ["all"],
        "source": "mechanic_cli",
        "dry_run": args.dry_run,
        "force_thermal": args.force_thermal,
    })
    print(json.dumps(res, indent=2))
    if res.get("status") not in ("SUCCESS", "DRY_RUN_PASS"):
        sys.exit(1)


if __name__ == "__main__":
    main()
