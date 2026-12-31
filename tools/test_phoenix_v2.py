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
    cerb_path = REPO_ROOT / "cognitive_plane/governance/cerberus_hardware.py"
    for target in (PHOENIX_PATH, cerb_path, Path(__file__).resolve()):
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


def test_t7_cerberus_phoenix_checkpoint_hook_and_debounce(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    phx = _load_phoenix()
    cog_root = str(REPO_ROOT / "cognitive_plane")
    if cog_root not in sys.path:
        sys.path.insert(0, cog_root)
    from governance import cerberus_hardware as ch

    assert Path(ch.__file__).resolve().is_relative_to(REPO_ROOT)

    # 1. Default opt-in isolation: TALOS_PHOENIX_HOOK unset -> disabled, writes nothing
    monkeypatch.delenv("TALOS_PHOENIX_HOOK", raising=False)
    bio_off = ch.BioIOS(engine=None, telemetry_provider=None)
    assert bio_off.phoenix_checkpoint_enabled is False
    assert bio_off.flush_phoenix_checkpoint("should_skip", force=True) is False
    assert bio_off.phoenix_checkpoint_count == 0

    # 2. Opt-in active with isolated tmp_path state_dir -> Slot A flushed, debounced, then force=True flushes Slot B
    state_dir = tmp_path / "cerb_phoenix"
    monkeypatch.setenv("TALOS_PHOENIX_HOOK", "1")
    monkeypatch.setenv("TALOS_PHOENIX_BIN", str(PHOENIX_PATH))
    monkeypatch.setenv("TALOS_PHOENIX_STATE_DIR", str(state_dir))
    bio_on = ch.BioIOS(engine=None, telemetry_provider=None)
    assert bio_on.phoenix_checkpoint_enabled is True

    assert bio_on.flush_phoenix_checkpoint("hard_brake_tcpu_86.0c") is True
    assert bio_on.phoenix_checkpoint_count == 1
    assert bio_on.phoenix_last_reason == "hard_brake_tcpu_86.0c"

    # Immediate non-forced call must be debounced (10s window)
    assert bio_on.flush_phoenix_checkpoint("hard_brake_tcpu_86.5c") is False
    assert bio_on.phoenix_checkpoint_count == 1

    # Emergency forced call must bypass debounce and write Slot B
    assert bio_on.flush_phoenix_checkpoint("emergency:thermal_runaway", force=True) is True
    assert bio_on.phoenix_checkpoint_count == 2
    assert bio_on.phoenix_last_reason == "emergency:thermal_runaway"

    store = phx.PhoenixCheckpointStore(state_dir)
    latest = store.load_latest_valid()
    assert latest is not None and latest["slot"] == "B" and latest["generation"] == 2
    assert store.slot_path("A").is_file() and store.slot_path("B").is_file()

    # 3. Missing controller fails safely without raising
    bio_on.phoenix_bin = tmp_path / "missing_phoenix.py"
    assert bio_on.flush_phoenix_checkpoint("missing_test", force=True) is False


def test_t8_phoenix_wedged_udev_hook_dry_run_and_safety(tmp_path: Path) -> None:
    import subprocess

    hook = REPO_ROOT / "sys_builder/kernel/forge_v80/system/talos-phoenix-wedged-hook.sh"
    rules = REPO_ROOT / "sys_builder/kernel/forge_v80/system/99-talos-substrate.rules"
    assert hook.is_file() and rules.is_file()
    rtxt = rules.read_text(encoding="utf-8")
    assert 'ENV{WEDGED}=="*"' in rtxt
    assert "/usr/local/libexec/talos-phoenix-wedged-hook.sh" in rtxt

    # Ensure hook never invokes --execute, --tier3, or --tier4
    htxt = hook.read_text(encoding="utf-8")
    for forbidden in ("--execute", "--confirm-live-reset", "--confirm-live-kexec", "--tier3", "--tier4"):
        assert forbidden not in htxt, f"Forbidden live-reset flag in udev hook: {forbidden}"

    log_dir = tmp_path / "coredumps"
    state_dir = tmp_path / "phoenix_state"
    env = os.environ.copy()
    env["TALOS_PHOENIX_BIN"] = str(PHOENIX_PATH)
    env["TALOS_WEDGED_LOG_DIR"] = str(log_dir)
    env["TALOS_PHOENIX_STATE_DIR"] = str(state_dir)

    proc = subprocess.run(
        ["bash", str(hook), "card1", "rebind"],
        env=env,
        capture_output=True,
        text=True,
        timeout=10.0,
        check=False,
    )
    assert proc.returncode == 0, f"Hook failed: {proc.stderr}"
    ledger = log_dir / "phoenix_wedged.jsonl"
    assert ledger.is_file()
    rec = json.loads(ledger.read_text(encoding="utf-8").strip().splitlines()[-1])
    assert rec["device"] == "card1"
    assert rec["wedged_reason"] == "rebind"
    assert rec["checkpoint_ok"] is True
    assert rec["auto_reset"] is False
    assert (state_dir / "checkpoint_slot_A.json").is_file()
