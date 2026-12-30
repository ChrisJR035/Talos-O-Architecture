"""Standalone CPU-only regression suite for Wave 18C-1 Phoenix Protocol v2 (zero live resets/kexec)."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import pwd
import re
import stat
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PHOENIX_PATH = REPO_ROOT / "sys_builder/kernel/forge_v80/system/talos-phoenix-v2.py"


def _load_phoenix():
    spec = importlib.util.spec_from_file_location("talos_phoenix_v2", str(PHOENIX_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["talos_phoenix_v2"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_t1_ab_fsync_checkpoint_alternation_and_corruption_fallback(tmp_path: Path) -> None:
    phx = _load_phoenix()
    store = phx.PhoenixCheckpointStore(tmp_path / "phoenix_state")

    c1 = store.write_checkpoint("boot_nominal", {"step": 1, "t_cpu": 45.0})
    assert c1["slot"] == "A" and c1["generation"] == 1
    assert stat.S_IMODE(store.slot_path("A").stat().st_mode) == 0o600

    c2 = store.write_checkpoint("pre_tier3", {"step": 2, "t_cpu": 79.5})
    assert c2["slot"] == "B" and c2["generation"] == 2
    assert store.load_latest_valid()["generation"] == 2

    # Corrupt slot B (simulated mid-crash truncation) -> must fall back seamlessly to intact slot A
    store.slot_path("B").write_text('{"corrupt": true', encoding="utf-8")
    recovered = store.load_latest_valid()
    assert recovered is not None and recovered["slot"] == "A" and recovered["generation"] == 1

    # Symlink on slot B must be rejected by O_NOFOLLOW
    store.slot_path("B").unlink()
    store.slot_path("B").symlink_to(store.slot_path("A"))
    assert store._read_verified_slot("B") is None


def test_t2_tier3_kfd_canary_healthy_and_escalate_tier4(tmp_path: Path) -> None:
    phx = _load_phoenix()
    nodes_dir = tmp_path / "nodes"
    (nodes_dir / "0").mkdir(parents=True)
    (nodes_dir / "0" / "properties").write_text("cpu_cores_count 32\nsimd_count 0\ndrm_render_minor 0\n", encoding="utf-8")
    (nodes_dir / "1").mkdir(parents=True)
    (nodes_dir / "1" / "properties").write_text("cpu_cores_count 0\nsimd_count 160\ndrm_render_minor 128\n", encoding="utf-8")

    card_dir = tmp_path / "card1"
    card_dir.mkdir()
    (card_dir / "mem_info_vram_total").write_text("1073741824\n", encoding="utf-8")

    # Use real /dev/null as a safe char device proxy for char-device S_ISCHR check
    res_ok = phx.run_kfd_canary(
        kfd_dev=Path("/dev/null"),
        render_dev=Path("/dev/null"),
        kfd_nodes_dir=nodes_dir,
        card_dir=card_dir,
        check_llama=False,
    )
    assert res_ok["ok"] is True and res_ok["decision"] == "HEALTHY"

    # Wedged GPU: simd_count drops to 0 -> must escalate to Tier 4
    (nodes_dir / "1" / "properties").write_text("simd_count 0\ndrm_render_minor 0\n", encoding="utf-8")
    res_bad = phx.run_kfd_canary(
        kfd_dev=Path("/dev/null"),
        render_dev=Path("/dev/null"),
        kfd_nodes_dir=nodes_dir,
        card_dir=card_dir,
        check_llama=False,
    )
    assert res_bad["ok"] is False and res_bad["decision"] == "ESCALATE_TIER4"


def test_t3_tier3_dry_run_safety_and_confirm_gate(tmp_path: Path) -> None:
    phx = _load_phoenix()
    store = phx.PhoenixCheckpointStore(tmp_path / "state")
    fake_rec = tmp_path / "amdgpu_gpu_recover"
    fake_rec.write_text("SHOULD_NOT_BE_TRIGGERED", encoding="utf-8")

    nodes_dir = tmp_path / "nodes"
    (nodes_dir / "1").mkdir(parents=True)
    (nodes_dir / "1" / "properties").write_text("simd_count 160\ndrm_render_minor 128\n", encoding="utf-8")
    card_dir = tmp_path / "card1"
    card_dir.mkdir()
    (card_dir / "mem_info_vram_total").write_text("1073741824\n", encoding="utf-8")

    res = phx.tier3_mode2_recovery(
        store,
        execute=False,
        recover_path=fake_rec,
        canary_kwargs={
            "kfd_dev": Path("/dev/null"),
            "render_dev": Path("/dev/null"),
            "kfd_nodes_dir": nodes_dir,
            "card_dir": card_dir,
            "check_llama": False,
        },
    )
    assert res["mode"] == "DRY_RUN" and res["reset_triggered"] is False
    assert res["checkpoint_slot"] == "A" and res["decision"] == "HEALTHY"

    # Execute without --confirm-live-reset must fail closed
    with pytest.raises(PermissionError, match="confirm-live-reset"):
        phx.tier3_mode2_recovery(store, execute=True, confirm_live_reset=False, recover_path=fake_rec)


def test_t4_tier4_kexec_manifest_sha_and_quiescence_plan(tmp_path: Path) -> None:
    phx = _load_phoenix()
    boot = tmp_path / "boot"
    boot.mkdir()
    kver = "7.3.10-talos-test"
    vm = boot / f"vmlinuz-{kver}"
    ini = boot / f"initramfs-{kver}.img"
    vm.write_bytes(b"FAKE_VMLINUZ_BYTES")
    ini.write_bytes(b"FAKE_INITRAMFS_BYTES")
    kexec_dis = tmp_path / "kexec_load_disabled"
    kexec_dis.write_text("0\n", encoding="utf-8")

    mf = tmp_path / "build_manifest.json"
    mf.write_text(
        json.dumps({
            "sha256": {
                "vmlinuz": hashlib.sha256(vm.read_bytes()).hexdigest(),
                "initramfs": hashlib.sha256(ini.read_bytes()).hexdigest(),
            }
        }),
        encoding="utf-8",
    )

    ver = phx.verify_kexec_target(
        kver=kver,
        boot_dir=boot,
        kexec_disabled_path=kexec_dis,
        kexec_bin="/usr/bin/kexec",
        manifest_path=mf,
    )
    assert ver["ok"] is True and ver["manifest_verified"] is True
    plan = ver["quiescence_plan"]
    assert plan[0] == ["systemctl", "stop", "talos-omni.service"]
    assert plan[1] == ["systemctl", "stop", "talos-npu-brainstem.service"]
    assert plan[2] == ["sync"]
    assert plan[3][:3] == ["/usr/bin/kexec", "-s", "-l"] and "--reuse-cmdline" in plan[3]
    assert plan[4] == ["systemctl", "kexec"]

    # Tampered vmlinuz must fail SHA verification
    vm.write_bytes(b"TAMPERED_VMLINUZ")
    ver_bad = phx.verify_kexec_target(
        kver=kver, boot_dir=boot, kexec_disabled_path=kexec_dis, kexec_bin="/usr/bin/kexec", manifest_path=mf
    )
    assert ver_bad["ok"] is False and "vmlinuz_sha256_manifest_mismatch" in ver_bad["errors"]

    # kexec_load_disabled=1 must fail
    kexec_dis.write_text("1\n", encoding="utf-8")
    ver_dis = phx.verify_kexec_target(
        kver=kver, boot_dir=boot, kexec_disabled_path=kexec_dis, kexec_bin="/usr/bin/kexec", manifest_path=mf
    )
    assert ver_dis["ok"] is False and any("kexec_load_disabled=1" in e for e in ver_dis["errors"])


def test_t5_static_ast_portability_and_f821_gates() -> None:
    tools_dir = str(REPO_ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import test_security_cpu as tsc

    host_user = pwd.getpwuid(os.getuid()).pw_name
    for target in (PHOENIX_PATH, Path(__file__).resolve()):
        src = target.read_text(encoding="utf-8")
        assert target.stat().st_size <= 524288
        assert not re.findall(r"/home/(?!talos(?:/|$))[A-Za-z0-9._-]+", src)
        if host_user not in {"root", "talos", "runner", "ci", "user"}:
            assert host_user not in src, f"Host username leaked in {target}"
        tree = ast.parse(src, filename=str(target))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                assert node.type is not None, f"Bare except at {target}:{node.lineno}"
                assert not (len(node.body) == 1 and isinstance(node.body[0], ast.Pass)), (
                    f"Silent except:pass at {target}:{node.lineno}"
                )
        undef = tsc._find_undefined_names(target)
        assert not undef, f"Undefined names in {target}: {sorted(undef)}"


def test_t6_mode2_debugfs_permission_error_handled_cleanly() -> None:
    phx = _load_phoenix()

    class _LockedDebugfsPath:
        def __str__(self) -> str:
            return "/sys/kernel/debug/dri/1/amdgpu_gpu_recover"

        def exists(self) -> bool:
            raise PermissionError(13, "Permission denied", str(self))

    info = phx.probe_mode2_recover_path((_LockedDebugfsPath(),))
    assert info["status"] == "REQUIRES_ROOT_DEBUGFS"
    assert info["path"] == "/sys/kernel/debug/dri/1/amdgpu_gpu_recover"
    assert phx.resolve_mode2_recover_path((_LockedDebugfsPath(),)) is None
