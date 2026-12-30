#!/usr/bin/env python3
"""
Talos-O Phoenix Protocol v2 — 5-Tier Survival & Cognitive-Continuity Controller (Wave 18C-1)

Replaces deprecated Lazarus module-reload recovery with an explicit, dry-run-safe escalation ladder:
  - Tier 1: Preventive UMA / dmem.min (512 MiB) & PSI EPOLLPRI / 90C thermal guards (active)
  - Tier 2: Per-queue AMDGPU soft resets (amdgpu.gpu_recovery=1, lockup_timeout)
  - Tier 3: MODE2 ASIC reset (/sys/kernel/debug/dri/<id>/amdgpu_gpu_recover) + KFD Canary Probe
  - Tier 4: Fast kexec -s kernel rebirth (SHA-256 manifest-verified vmlinuz/initramfs + DMA quiescence)
  - Tier 5: Hardware watchdog cold reset (sp5100_tco /dev/watchdog0, panic=10, ramoops)
  - State:  Proactive alternating .A/.B fsync atomic NVMe checkpoints (0600, O_NOFOLLOW, SHA-256)

Constitutional Safety Invariants (Neo Techne A01, A04, A06, A10):
  - Default mode is strictly --dry-run (zero live GPU resets, zero live kexec).
  - Live Tier 3 reset requires: root + --execute --confirm-live-reset.
  - Live Tier 4 kexec requires: root + --execute --confirm-live-kexec.
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import hashlib
import json
import math
import mmap
import os
import pwd
import secrets
import shutil
import stat
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

def _resolve_default_talos_root() -> Path:
    env_root = os.environ.get("TALOS_ROOT")
    if env_root:
        return Path(env_root)
    sudo_user = os.environ.get("SUDO_USER")
    if sudo_user and os.geteuid() == 0:
        try:
            return Path(pwd.getpwnam(sudo_user).pw_dir) / "talos-o"
        except KeyError as exc:
            sys.stderr.write(f"[WARN] SUDO_USER passwd lookup failed ({sudo_user!r}): {exc}\n")
    return Path.home() / "talos-o"


TALOS_ROOT = _resolve_default_talos_root()
DEFAULT_STATE_DIR = Path(os.environ.get("TALOS_PHOENIX_STATE_DIR", str(TALOS_ROOT / "state" / "phoenix")))
DEFAULT_TELEMETRY_SHM = Path(os.environ.get("TALOS_TELEMETRY_SHM_PATH", "/dev/shm/talos_telemetry"))
DEFAULT_LLAMA_URL = os.environ.get("TALOS_LLAMA_URL", "http://127.0.0.1:18090")
DEFAULT_ARTIFACTS_DIR = Path(os.environ.get("TALOS_ARTIFACTS_DIR", str(TALOS_ROOT / "artifacts" / "kernels")))
ABI_MAGIC_TLS2 = 0x544C5332
MAX_JSON_BYTES = 1024 * 1024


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


if ctypes.sizeof(BiophysicalState) != 256 or BiophysicalState.npu_ext.offset != 224:
    raise RuntimeError("ABI Layout Fracture: Phoenix BiophysicalState must be 256B with npu_ext at offset 224.")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file_nofollow(path: Path) -> str:
    fd = os.open(str(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Not a regular file: {path}")
        h = hashlib.sha256()
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    finally:
        if fd >= 0:
            os.close(fd)


def _fsync_dir(directory: Path) -> None:
    dir_fd = os.open(str(directory), os.O_RDONLY | os.O_CLOEXEC)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _canonical_json_bytes(obj: dict[str, Any]) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def capture_tls2_snapshot(shm_path: Path | str | None = None) -> dict[str, Any]:
    """Read-only O_RDONLY | O_NOFOLLOW seqlock snapshot of 256B TLS2 biophysical SHM."""
    target = Path(shm_path) if shm_path is not None else DEFAULT_TELEMETRY_SHM
    expected = ctypes.sizeof(BiophysicalState)
    try:
        fd = os.open(str(target), os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError as exc:
        return {"status": "DEGRADED", "error": str(exc)}
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size < expected:
            return {"status": "DEGRADED", "error": f"shm_size_invalid:{st.st_size}"}
        mm = mmap.mmap(fd, expected, mmap.MAP_SHARED, mmap.PROT_READ)
        try:
            for _ in range(64):
                seq1 = int.from_bytes(mm[:8], sys.byteorder)
                if seq1 & 1:
                    continue
                raw = bytes(mm[:expected])
                seq2 = int.from_bytes(mm[:8], sys.byteorder)
                if seq1 == seq2 and (seq1 & 1) == 0:
                    state = BiophysicalState.from_buffer_copy(raw)
                    if int(state.npu_ext.abi_magic) != ABI_MAGIC_TLS2:
                        return {"status": "DEGRADED", "error": f"bad_magic:0x{int(state.npu_ext.abi_magic):08x}"}
                    if not (math.isfinite(state.t_cpu) and math.isfinite(state.kuramoto_r)):
                        return {"status": "DEGRADED", "error": "non_finite_telemetry"}
                    return {
                        "status": "VALID",
                        "sequence": int(state.sequence),
                        "thermal_state": int(state.thermal_state),
                        "t_cpu": round(float(state.t_cpu), 3),
                        "dT_dt": round(float(state.dT_dt), 4),
                        "kuramoto_r": round(float(state.kuramoto_r), 5),
                        "npu_brake_vote": int(state.npu_ext.npu_brake_vote),
                        "npu_thermal_token": int(state.npu_ext.npu_thermal_token),
                    }
            return {"status": "DEGRADED", "error": "seqlock_torn_read"}
        finally:
            mm.close()
    finally:
        os.close(fd)


def capture_thermal_snapshot() -> dict[str, Any]:
    """Read live Tctl/Tdie and AXB35-02 EC power/fan telemetry (read-only)."""
    tctl_c: float | None = None
    for lbl in sorted(glob.glob("/sys/class/hwmon/hwmon*/temp*_label")):
        try:
            if Path(lbl).read_text(encoding="utf-8").strip() in ("Tctl", "Tdie"):
                inp = Path(lbl.replace("_label", "_input"))
                if inp.is_file():
                    tctl_c = round(int(inp.read_text(encoding="utf-8").strip()) / 1000.0, 2)
                    break
        except (OSError, ValueError):
            continue
    ec_mode = "unknown"
    ec_p = Path("/sys/class/ec_su_axb35/apu/power_mode")
    if ec_p.is_file():
        try:
            ec_mode = ec_p.read_text(encoding="utf-8").strip()
        except OSError:
            ec_mode = "unreadable"
    return {"tctl_c": tctl_c, "ec_power_mode": ec_mode}


def capture_llama_health(base_url: str = DEFAULT_LLAMA_URL, timeout_s: float = 2.0) -> dict[str, Any]:
    """Query local llama-server /health (read-only, bounded timeout)."""
    url = f"{base_url.rstrip('/')}/health"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = resp.read(8192).decode("utf-8", errors="replace")
            parsed = json.loads(body) if body.strip().startswith("{") else {"raw": body.strip()}
            return {"reachable": True, "http_status": int(resp.status), "payload": parsed}
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        return {"reachable": False, "error": str(exc)}


class PhoenixCheckpointStore:
    """
    Proactive alternating .A/.B fsync NVMe checkpointing store.
    Guarantees at least one intact SHA-256-verified checkpoint survives power loss or crash
    mid-write via 0600 O_NOFOLLOW temp write -> fsync(file) -> os.replace -> fsync(dir).
    """

    SLOTS = ("A", "B")

    def __init__(self, state_dir: Path | str | None = None):
        self.state_dir = Path(state_dir) if state_dir is not None else DEFAULT_STATE_DIR
        self.state_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(str(self.state_dir), 0o700)
        self.ledger_path = self.state_dir / "phoenix_events.jsonl"

    def slot_path(self, slot: str) -> Path:
        if slot not in self.SLOTS:
            raise ValueError(f"Invalid Phoenix checkpoint slot: {slot!r}")
        return self.state_dir / f"checkpoint_slot_{slot}.json"

    def _read_verified_slot(self, slot: str) -> dict[str, Any] | None:
        p = self.slot_path(slot)
        if not p.exists() and not p.is_symlink():
            return None
        try:
            fd = os.open(str(p), os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
        except OSError:
            return None
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_size <= 0 or st.st_size > MAX_JSON_BYTES:
                return None
            with os.fdopen(fd, "r", encoding="utf-8") as fh:
                fd = -1
                env = json.load(fh)
        except (OSError, ValueError, json.JSONDecodeError):
            return None
        finally:
            if fd >= 0:
                os.close(fd)

        if not isinstance(env, dict):
            return None
        payload = env.get("payload")
        recorded_sha = env.get("payload_sha256")
        if not isinstance(payload, dict) or not isinstance(recorded_sha, str):
            return None
        calc_sha = hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()
        if calc_sha != recorded_sha:
            return None
        return env

    def load_latest_valid(self) -> dict[str, Any] | None:
        valid: list[dict[str, Any]] = []
        for s in self.SLOTS:
            rec = self._read_verified_slot(s)
            if rec is not None:
                valid.append(rec)
        if not valid:
            return None
        valid.sort(key=lambda r: int(r.get("generation", -1)), reverse=True)
        return valid[0]

    def write_checkpoint(self, reason: str, payload: dict[str, Any]) -> dict[str, Any]:
        latest = self.load_latest_valid()
        next_gen = (int(latest["generation"]) + 1) if latest is not None else 1
        next_slot = "B" if (latest is not None and latest.get("slot") == "A") else "A"
        payload_sha = hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()
        envelope = {
            "schema": "talos_phoenix_checkpoint_v2",
            "slot": next_slot,
            "generation": next_gen,
            "timestamp_utc": _utc_now(),
            "reason": str(reason),
            "payload_sha256": payload_sha,
            "payload": payload,
        }
        dest = self.slot_path(next_slot)
        tmp = dest.with_name(f"{dest.name}.tmp.{os.getpid()}.{secrets.token_hex(4)}")
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fd = -1
                fh.write(json.dumps(envelope, indent=2, sort_keys=True, allow_nan=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
        finally:
            if fd >= 0:
                os.close(fd)
        os.replace(str(tmp), str(dest))
        _fsync_dir(self.state_dir)
        self.append_event("CHECKPOINT_FLUSHED", slot=next_slot, generation=next_gen, reason=reason, sha256=payload_sha[:16])
        return envelope

    def append_event(self, event: str, **fields: Any) -> dict[str, Any]:
        rec = {"ts_utc": _utc_now(), "subsystem": "TALOS_PHOENIX_V2", "event": event, **fields}
        line = json.dumps(rec, sort_keys=True, allow_nan=False) + "\n"
        fd = os.open(str(self.ledger_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError("Phoenix ledger is not a regular file.")
            with os.fdopen(fd, "a", encoding="utf-8") as fh:
                fd = -1
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())
        finally:
            if fd >= 0:
                os.close(fd)
        return rec


def run_kfd_canary(
    *,
    kfd_dev: Path = Path("/dev/kfd"),
    render_dev: Path = Path("/dev/dri/renderD128"),
    kfd_nodes_dir: Path = Path("/sys/class/kfd/kfd/topology/nodes"),
    card_dir: Path = Path("/sys/class/drm/card1/device"),
    check_llama: bool = True,
    llama_url: str = DEFAULT_LLAMA_URL,
) -> dict[str, Any]:
    """
    Phoenix Protocol v2 Tier 3 KFD Canary Probe (100% read-only).
    Verifies KFD char devices, GPU topology node (simd_count > 0, drm_render_minor > 0),
    AMDGPU VRAM sysfs responsiveness, and optional llama-server health.
    """
    checks: dict[str, Any] = {}
    kfd_ok = kfd_dev.exists() and stat.S_ISCHR(kfd_dev.stat().st_mode)
    render_ok = render_dev.exists() and stat.S_ISCHR(render_dev.stat().st_mode)
    checks["dev_kfd_chr"] = kfd_ok
    checks["dev_render_chr"] = render_ok

    gpu_nodes: list[dict[str, int]] = []
    if kfd_nodes_dir.is_dir():
        for node_dir in sorted(kfd_nodes_dir.iterdir()):
            prop_p = node_dir / "properties"
            if not prop_p.is_file():
                continue
            props: dict[str, int] = {}
            try:
                for line in prop_p.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if len(parts) == 2 and parts[1].isdigit():
                        props[parts[0]] = int(parts[1])
            except OSError:
                continue
            if props.get("simd_count", 0) > 0 and props.get("drm_render_minor", 0) > 0:
                gpu_nodes.append({
                    "simd_count": props["simd_count"],
                    "drm_render_minor": props["drm_render_minor"],
                })
    checks["kfd_gpu_nodes"] = gpu_nodes
    topo_ok = len(gpu_nodes) >= 1

    vram_total = 0
    vram_p = card_dir / "mem_info_vram_total"
    if vram_p.is_file():
        try:
            vram_total = int(vram_p.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            vram_total = 0
    vram_ok = vram_total > 0
    checks["vram_total_bytes"] = vram_total

    llama_info = capture_llama_health(llama_url) if check_llama else {"skipped": True}
    checks["llama_health"] = llama_info

    # Core silicon canary requires char devs + live KFD GPU topology + VRAM sysfs
    silicon_ok = bool(kfd_ok and render_ok and topo_ok and vram_ok)
    return {
        "ok": silicon_ok,
        "decision": "HEALTHY" if silicon_ok else "ESCALATE_TIER4",
        "checks": checks,
    }


def _safe_path_exists(path: Path) -> bool:
    try:
        return path.exists()
    except OSError:
        return False


def probe_mode2_recover_path(candidates: tuple[Path, ...] | None = None) -> dict[str, Any]:
    paths = candidates or (
        Path("/sys/kernel/debug/dri/1/amdgpu_gpu_recover"),
        Path("/sys/kernel/debug/dri/128/amdgpu_gpu_recover"),
    )
    saw_eperm = False
    eperm_path: Path | None = None
    for cand in paths:
        try:
            if cand.exists():
                return {"path": str(cand), "status": "ACCESSIBLE"}
        except PermissionError:
            saw_eperm = True
            if eperm_path is None:
                eperm_path = cand
        except OSError:
            continue
    if saw_eperm:
        return {"path": str(eperm_path), "status": "REQUIRES_ROOT_DEBUGFS"}
    return {"path": None, "status": "ABSENT"}


def resolve_mode2_recover_path(candidates: tuple[Path, ...] | None = None) -> Path | None:
    info = probe_mode2_recover_path(candidates)
    if info["status"] == "ACCESSIBLE" and info["path"] is not None:
        return Path(info["path"])
    return None


def tier3_mode2_recovery(
    store: PhoenixCheckpointStore,
    *,
    reason: str = "manual_tier3_drill",
    execute: bool = False,
    confirm_live_reset: bool = False,
    recover_path: Path | None = None,
    canary_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Phoenix Protocol v2 Tier 3:
      1. Proactive .A/.B fsync NVMe checkpoint flush.
      2. MODE2 ASIC reset via amdgpu_gpu_recover (ONLY if root + execute + confirm_live_reset).
      3. Post-reset KFD Canary Probe -> HEALTHY or ESCALATE_TIER4.
    """
    ckpt = store.write_checkpoint(
        reason=f"pre_tier3:{reason}",
        payload={
            "tier": 3,
            "tls2": capture_tls2_snapshot(),
            "thermal": capture_thermal_snapshot(),
            "llama": capture_llama_health(),
        },
    )
    mode2_probe = (
        {"path": str(recover_path), "status": "ACCESSIBLE" if _safe_path_exists(recover_path) else "ABSENT"}
        if recover_path is not None
        else probe_mode2_recover_path()
    )
    rec_p = recover_path if recover_path is not None else resolve_mode2_recover_path()
    result: dict[str, Any] = {
        "tier": 3,
        "mode": "DRY_RUN" if not execute else "LIVE",
        "checkpoint_slot": ckpt["slot"],
        "checkpoint_generation": ckpt["generation"],
        "recover_path": str(rec_p) if rec_p is not None else None,
        "mode2_probe": mode2_probe,
        "reset_triggered": False,
    }

    if execute:
        if not confirm_live_reset:
            raise PermissionError("Refusing live Tier 3 MODE2 reset without --confirm-live-reset.")
        if os.geteuid() != 0:
            raise PermissionError("Live Tier 3 MODE2 reset requires root privileges.")
        if rec_p is None or not _safe_path_exists(rec_p):
            raise FileNotFoundError("amdgpu_gpu_recover debugfs path unavailable.")
        fd = os.open(str(rec_p), os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            _ = os.read(fd, 4096)
        finally:
            os.close(fd)
        result["reset_triggered"] = True
        store.append_event("TIER3_MODE2_TRIGGERED", reason=reason, recover_path=str(rec_p))

    canary = run_kfd_canary(**(canary_kwargs or {}))
    result["kfd_canary"] = canary
    result["decision"] = canary["decision"]
    store.append_event(
        "TIER3_COMPLETE",
        mode=result["mode"],
        reset_triggered=result["reset_triggered"],
        decision=result["decision"],
    )
    return result


def find_build_manifest_for_kernel(kver: str, artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR) -> Path | None:
    if not artifacts_dir.is_dir():
        return None
    matches = sorted(artifacts_dir.glob(f"{kver}*/build_manifest.json"))
    return matches[-1] if matches else None


def verify_kexec_target(
    *,
    kver: str | None = None,
    boot_dir: Path = Path("/boot"),
    kexec_disabled_path: Path = Path("/proc/sys/kernel/kexec_load_disabled"),
    kexec_bin: str | None = None,
    manifest_path: Path | None = None,
    require_manifest_sha: bool = True,
) -> dict[str, Any]:
    """Verify Phoenix v2 Tier 4 kexec -s preconditions and SHA-256 kernel/initramfs integrity."""
    target_kver = kver or os.uname().release
    vmlinuz = boot_dir / f"vmlinuz-{target_kver}"
    initramfs = boot_dir / f"initramfs-{target_kver}.img"
    kexec_exe = kexec_bin if kexec_bin is not None else shutil.which("kexec")

    errors: list[str] = []
    if not kexec_exe:
        errors.append("kexec_binary_missing")

    kexec_disabled = None
    if kexec_disabled_path.is_file():
        try:
            kexec_disabled = int(kexec_disabled_path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            kexec_disabled = -1
    if kexec_disabled != 0:
        errors.append(f"kexec_load_disabled={kexec_disabled}")

    vmlinuz_sha = None
    initramfs_sha = None
    try:
        vmlinuz_sha = _sha256_file_nofollow(vmlinuz)
    except (OSError, ValueError) as exc:
        errors.append(f"vmlinuz_invalid:{exc}")
    try:
        initramfs_sha = _sha256_file_nofollow(initramfs)
    except (OSError, ValueError) as exc:
        errors.append(f"initramfs_invalid:{exc}")

    mf_p = manifest_path if manifest_path is not None else find_build_manifest_for_kernel(target_kver)
    manifest_verified = False
    if mf_p is not None and mf_p.is_file():
        try:
            bm = json.loads(mf_p.read_text(encoding="utf-8"))
            exp_v = bm.get("sha256", {}).get("vmlinuz")
            exp_i = bm.get("sha256", {}).get("initramfs")
            if vmlinuz_sha != exp_v:
                errors.append("vmlinuz_sha256_manifest_mismatch")
            if initramfs_sha != exp_i:
                errors.append("initramfs_sha256_manifest_mismatch")
            if vmlinuz_sha == exp_v and initramfs_sha == exp_i:
                manifest_verified = True
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            errors.append(f"manifest_unreadable:{exc}")
    elif require_manifest_sha:
        errors.append("build_manifest_missing")

    quiescence_plan = [
        ["systemctl", "stop", "talos-omni.service"],
        ["systemctl", "stop", "talos-npu-brainstem.service"],
        ["sync"],
        [kexec_exe or "/usr/bin/kexec", "-s", "-l", str(vmlinuz), f"--initrd={initramfs}", "--reuse-cmdline"],
        ["systemctl", "kexec"],
    ]

    return {
        "ok": len(errors) == 0,
        "kernel_release": target_kver,
        "kexec_bin": kexec_exe,
        "kexec_load_disabled": kexec_disabled,
        "vmlinuz": str(vmlinuz),
        "initramfs": str(initramfs),
        "vmlinuz_sha256": vmlinuz_sha,
        "initramfs_sha256": initramfs_sha,
        "manifest_path": str(mf_p) if mf_p is not None else None,
        "manifest_verified": manifest_verified,
        "quiescence_plan": quiescence_plan,
        "errors": errors,
    }


def tier4_kexec_rebirth(
    store: PhoenixCheckpointStore,
    *,
    reason: str = "manual_tier4_drill",
    execute: bool = False,
    confirm_live_kexec: bool = False,
    verify_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Phoenix Protocol v2 Tier 4:
      1. Verify kexec -s preconditions and SHA-256 of vmlinuz & initramfs.
      2. Flush proactive .A/.B fsync NVMe checkpoint.
      3. Execute deterministic DMA quiescence + kexec -s -l + systemctl kexec ONLY if explicitly armed.
    """
    verification = verify_kexec_target(**(verify_kwargs or {}))
    ckpt = store.write_checkpoint(
        reason=f"pre_tier4:{reason}",
        payload={
            "tier": 4,
            "kernel_release": verification["kernel_release"],
            "tls2": capture_tls2_snapshot(),
            "thermal": capture_thermal_snapshot(),
            "kexec_verified": verification["ok"],
        },
    )
    out = {
        "tier": 4,
        "mode": "DRY_RUN" if not execute else "LIVE",
        "checkpoint_slot": ckpt["slot"],
        "checkpoint_generation": ckpt["generation"],
        "verification": verification,
        "kexec_triggered": False,
    }

    if not verification["ok"]:
        store.append_event("TIER4_BLOCKED", reason=reason, errors=verification["errors"])
        return out

    if execute:
        if not confirm_live_kexec:
            raise PermissionError("Refusing live Tier 4 kexec -s rebirth without --confirm-live-kexec.")
        if os.geteuid() != 0:
            raise PermissionError("Live Tier 4 kexec -s rebirth requires root privileges.")
        store.append_event("TIER4_KEXEC_INITIATED", reason=reason, kernel=verification["kernel_release"])
        for cmd in verification["quiescence_plan"]:
            subprocess.run(cmd, check=True)
        out["kexec_triggered"] = True
    else:
        store.append_event("TIER4_DRY_RUN_READY", reason=reason, kernel=verification["kernel_release"])
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Talos-O Phoenix Protocol v2 Survival Controller (Dry-Run Default)")
    parser.add_argument("--status", action="store_true", help="Read-only Tier 3 KFD canary + Tier 4 kexec readiness check")
    parser.add_argument("--checkpoint", metavar="REASON", help="Flush a proactive .A/.B fsync NVMe checkpoint")
    parser.add_argument("--tier3", action="store_true", help="Run Tier 3 MODE2 + KFD canary workflow (dry-run unless --execute)")
    parser.add_argument("--tier4", action="store_true", help="Run Tier 4 kexec -s rebirth workflow (dry-run unless --execute)")
    parser.add_argument("--execute", action="store_true", help="Arm live execution (requires explicit --confirm-live-* flag & root)")
    parser.add_argument("--confirm-live-reset", action="store_true", help="Explicit confirmation for live Tier 3 MODE2 GPU reset")
    parser.add_argument("--confirm-live-kexec", action="store_true", help="Explicit confirmation for live Tier 4 kexec -s rebirth")
    parser.add_argument("--state-dir", type=Path, default=None, help="Override Phoenix .A/.B checkpoint state directory")
    parser.add_argument("--kernel", type=str, default=None, help="Override target kernel release for Tier 4 verification")
    args = parser.parse_args(argv)

    store = PhoenixCheckpointStore(args.state_dir)

    if args.checkpoint:
        ckpt = store.write_checkpoint(
            reason=args.checkpoint,
            payload={"tls2": capture_tls2_snapshot(), "thermal": capture_thermal_snapshot(), "llama": capture_llama_health()},
        )
        print(json.dumps({"ok": True, "action": "checkpoint", "slot": ckpt["slot"], "generation": ckpt["generation"], "sha256": ckpt["payload_sha256"]}))
        return 0

    if args.tier3:
        res = tier3_mode2_recovery(store, execute=args.execute, confirm_live_reset=args.confirm_live_reset)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res["decision"] == "HEALTHY" else 2

    if args.tier4:
        res = tier4_kexec_rebirth(
            store,
            execute=args.execute,
            confirm_live_kexec=args.confirm_live_kexec,
            verify_kwargs={"kver": args.kernel} if args.kernel else None,
        )
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res["verification"]["ok"] else 2

    # Default / --status: 100% read-only Phoenix v2 readiness report
    status_report = {
        "schema": "talos_phoenix_v2_status",
        "timestamp_utc": _utc_now(),
        "tier1_dmem_and_guard": {
            "dmem_min": Path("/sys/fs/cgroup/user.slice/dmem.min").read_text(encoding="utf-8").strip()
            if Path("/sys/fs/cgroup/user.slice/dmem.min").is_file() else "unavailable",
        },
        "tier3_kfd_canary": run_kfd_canary(),
        "tier3_mode2_probe": probe_mode2_recover_path(),
        "tier3_mode2_path": probe_mode2_recover_path()["path"],
        "tier4_kexec_readiness": verify_kexec_target(kver=args.kernel),
        "tier5_watchdog_present": _safe_path_exists(Path("/dev/watchdog0")),
        "latest_checkpoint": store.load_latest_valid(),
        "tls2": capture_tls2_snapshot(),
        "thermal": capture_thermal_snapshot(),
    }
    print(json.dumps(status_report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
