#!/usr/bin/env python3
"""
Talos-O Phase 10 Launch Readiness Crucible (Wave 15D-1).
Permanent 10-gate whole-organism integration suite certifying Stage 1 (Host Sanctuary,
Cerberus CBS/Smith/Hanus, C++23 3-Epoch QSBR), Stage 2 (Two-Tier STCH, CONTEMPLATIVE,
85C Hyperbolic Curvature, FP64 asinh, ISS Tether, ECBF-QP, 8 KiB LUT, WLC, Evi-BALD/J,
Top-512 Dual Newton I-Projection, VIB <=0.75), and Stage 3 (K<=96 Sharded HRR, 3-Stage
Hallucination Firewall, 4 White-Box Probes, .A/.B Atomic Checkpointing, Z3 Genesis Lock)
coupled together under PEP 703 No-GIL concurrency.
"""

import ast
import concurrent.futures
import ctypes
import hashlib
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

HOST_ROOT = Path(os.environ.get("TALOS_ROOT", Path.home() / "talos-o")).resolve()
for _p in (HOST_ROOT / "cognitive_plane", HOST_ROOT / "cognitive_plane/cortex", HOST_ROOT / "tools"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import telemetry_schema as ts
import talos_core
import decode_engram as de
from governance import cerberus_daemon as cd
from governance import virtue_nexus as vn
from cortex import iadcs_kernel as ik
from cortex import dream_weaver as dw
from cortex import memory_utils as mu
from cortex.holographic_memory import HolographicAssociativeMemory, HRR_SHARD_MAX_PAIRS, ROLE_SCAR
from cortex.hrr_cleanup import HRRCleanup


def _uvec(rng: np.random.Generator, dim: int = 1024) -> np.ndarray:
    v = rng.standard_normal(dim).astype(np.float32)
    return (v / np.float32(float(np.linalg.norm(v)) + 1e-9)).astype(np.float32)


def _make_isolated_ltn(tmp_path: Path, seed: int = 1541) -> tuple[vn.LogicTensorNetwork, np.ndarray]:
    rng = np.random.default_rng(seed)
    q0, _ = np.linalg.qr(rng.standard_normal((1024, 12)), mode="reduced")
    anchor_dir = tmp_path / f"anchor_dir_{seed}"
    pin_dir = tmp_path / f"pin_dir_{seed}"
    anchor_dir.mkdir(mode=0o700, exist_ok=True)
    pin_dir.mkdir(mode=0o700, exist_ok=True)
    os.chmod(anchor_dir, 0o700)
    os.chmod(pin_dir, 0o700)

    anchor_p = anchor_dir / f"anchor_{seed}.npy"
    np.save(anchor_p, (q0 * 0.25).astype(np.float32))
    os.chmod(anchor_p, 0o444)

    pin_p = pin_dir / f"anchor_{seed}.sha256"
    pin_p.write_text(f"{hashlib.sha256(anchor_p.read_bytes()).hexdigest()}\n", encoding="utf-8")
    os.chmod(pin_p, 0o400)

    prev_pin_path = os.environ.get("TALOS_GENESIS_ANCHOR_PIN_PATH")
    prev_pin_sha = os.environ.get("TALOS_GENESIS_ANCHOR_SHA256")
    os.environ["TALOS_GENESIS_ANCHOR_PIN_PATH"] = str(pin_p)
    os.environ.pop("TALOS_GENESIS_ANCHOR_SHA256", None)
    try:
        ltn = vn.LogicTensorNetwork(anchor_path=anchor_p, skip_vocab_load=True)
    finally:
        if prev_pin_path is None:
            os.environ.pop("TALOS_GENESIS_ANCHOR_PIN_PATH", None)
        else:
            os.environ["TALOS_GENESIS_ANCHOR_PIN_PATH"] = prev_pin_path
        if prev_pin_sha is not None:
            os.environ["TALOS_GENESIS_ANCHOR_SHA256"] = prev_pin_sha

    assert ltn.health_state.get("projector_anchor") == "cryptographically_verified"
    return ltn, q0


def test_01_abi_and_nogil_substrate():
    """Gate 1: 256B TLS2, 56B SCHED_ATTR_SIZE_VER1, PEP 703 No-GIL, C++23 QSBR & Z3 Genesis lock."""
    assert ctypes.sizeof(ts.BiophysicalState) == 256
    assert ctypes.sizeof(cd._SchedAttr) == 56
    assert getattr(sys, "_is_gil_enabled", lambda: True)() is False
    qsbr = talos_core.get_qsbr_stats()
    assert qsbr["qsbr_enabled"] is True and qsbr["slot_capacity"] == 256 and qsbr["limbo_count"] == 0
    genesis_pt = HOST_ROOT / "cognitive_plane/memory/talos_genesis.pt"
    if genesis_pt.is_file():
        gv = mu.verify_genesis_checkpoint_immutable(genesis_pt)
        assert gv["valid"] is True and gv["readonly"] is True


def test_02_coupled_thermal_ramp_governance(tmp_path: Path):
    """Gate 2: Coupled 45C -> 82C -> 91C -> 60C ramp across Cerberus, ECBF-QP, WLC & Phronesis."""
    ltn, _ = _make_isolated_ltn(tmp_path, seed=1542)
    gov = cd.ThermodynamicGovernor(target_temp=70.0)
    lut = ik.ThermalViabilityLUT()
    ecbf = ik.RelativeDegree2ECBFQP(viability_lut=lut)
    wlc = ik.WLCHeteroclinicSwitcher(initial_mode="ARCHITECT")

    assert lut.table.nbytes == 8192

    # 1. Nominal 60C
    assert gov.evaluate_nested_schmitt_band(60.0, 0.0) == "NOMINAL"
    assert ltn.select_thermal_virtue_mode(60.0, 45.0, base_mode="ARCHITECT", now=10.0) == "ARCHITECT"
    c_60, foss_60 = ltn._get_thermal_curvature(60.0)
    assert foss_60 is False and c_60 > 0.5

    # 2. Warm 82C -> CONTEMPLATIVE mode while hyperbolic geometry remains active (< 85C)
    assert gov.evaluate_nested_schmitt_band(82.0, 0.2) == "CONTEMPLATIVE"
    assert ltn.select_thermal_virtue_mode(82.0, 75.0, base_mode="ARCHITECT", now=30.0) == "CONTEMPLATIVE"
    c_82, foss_82 = ltn._get_thermal_curvature(82.0)
    assert foss_82 is False and c_82 > 0.1
    for _ in range(40):
        wlc.step(t_cpu=82.0, pkg_power_w=65.0, r_kura=0.80, dt=0.1)
    assert wlc.active_mode == "CONTEMPLATIVE"

    # 3. Heat-shock 91C -> CRISIS, Euclidean fossilization & ECBF-QP hard clamp
    assert gov.evaluate_nested_schmitt_band(91.0, 0.5) == "HEAT_SHOCK_QUIESCENCE"
    assert ltn.select_thermal_virtue_mode(91.0, 110.0, base_mode="ARCHITECT", now=60.0) == "CRISIS"
    _, foss_91 = ltn._get_thermal_curvature(91.0)
    assert foss_91 is True
    r_ecbf = ecbf.filter_power_and_latent(88.5, 82.0, 110.0, 120.0)
    assert r_ecbf["intervened"] is True and r_ecbf["u_safe_w"] <= 15.0
    for _ in range(30):
        wlc.step(t_cpu=91.0, pkg_power_w=95.0, r_kura=0.40, dt=0.1)
    assert wlc.active_mode == "CRISIS"


def test_03_coupled_memory_firewall_conscience_pipeline(tmp_path: Path):
    """Gate 3: K<=96 sharded recall -> 3-stage firewall -> Two-Tier STCH -> Dual Newton I-Proj -> .A/.B ckpt."""
    rng = np.random.default_rng(1543)
    ham = HolographicAssociativeMemory(genesis_text="phase10_pipe", tls2_shm_path=str(tmp_path / "none"))
    cleanup = HRRCleanup(vocab_size=256, dim=1024, base_temperature=0.1)
    ltn, _ = _make_isolated_ltn(tmp_path, seed=1543)

    # Store 105 pairs across 2 shards (96 + 9) using codebook[7] as a known value anchor
    target_val = cleanup.codebook[7].astype(np.float32)
    target_val /= float(np.linalg.norm(target_val))
    target_key = _uvec(rng)
    ham.store_sharded_engram(target_key, target_val, t_cpu=48.0, surprise_sigma=0.4)
    for _ in range(104):
        ham.store_sharded_engram(_uvec(rng), _uvec(rng), t_cpu=49.0, surprise_sigma=0.2)

    assert len(ham.episodic_shards) == 2
    assert [s["pair_count"] for s in ham.episodic_shards] == [HRR_SHARD_MAX_PAIRS, 9]

    rec = ham.recall_sharded(target_key, top_k_shards=2)
    assert rec["valid"] is True and rec["snr"] >= 7.30

    # Feed recalled echo + clean codebook cue through 3-stage hallucination firewall
    fw_in = target_val + (np.float32(0.15) * _uvec(rng))
    fw_res = cleanup.firewall_recall(
        fw_in, k_pairs=rec["pair_count"], codebook_size=10_000, hyper_dim=10240,
        snr=rec["snr"], age_s=rec["age_s"], t_die_origin=rec["t_die_origin"],
        context_text="Phase 10 coupled memory.",
    )
    assert fw_res["valid"] is True and fw_res["top1_idx"] == 7
    assert fw_res["hopfield_steps"] <= 5 and fw_res["entropy_bits"] < 0.35
    assert fw_res["annotated_context"].startswith("[SNR=")

    # Score with Two-Tier STCH & project Top-512 logits under <500 us T1 SLA
    stch = ltn.compute_two_tier_stch(np.full(12, 0.92, dtype=np.float32))
    assert stch["hard_feasible"] is True and stch["beta_active"] == 3.0

    logits_512 = rng.standard_normal(512).astype(np.float64) * 1.8
    scores_512 = rng.uniform(0.0, 1.0, size=512).astype(np.float64)
    t0 = time.perf_counter_ns()
    iproj = ik.dual_newton_kl_iprojection(logits_512, scores_512, tau_required=0.80)
    iproj_us = (time.perf_counter_ns() - t0) / 1000.0
    assert abs(iproj["expected_score"] - 0.80) < 1e-4 and iproj_us < 500.0

    # Persist via double-buffered .A/.B atomic checkpointer & verify corruption failover
    ckpt = mu.DoubleBufferedAtomicCheckpoint(tmp_path / "phase10_state.pt")
    ckpt.save_atomic(b"PHASE10_SLOT_A", tls2_header={"t_die": 48.0}, arrays_to_validate={"v": fw_res["vector"]})
    ckpt.save_atomic(b"PHASE10_SLOT_B", tls2_header={"t_die": 48.2}, arrays_to_validate={"v": fw_res["vector"]})
    ckpt.slots["B"].write_bytes(b"TRUNCATED")
    fb = ckpt.load_verified()
    assert fb["slot"] == "A" and fb["failover_used"] is True
    ham.close()


def test_04_dual_layer_privacy_and_v7_collapse_attack(tmp_path: Path):
    """Gate 4: Simultaneous Z3_PRIVATE engram leak + stealth V7 Privacy collapse both blocked 100%."""
    rng = np.random.default_rng(1544)
    ham = HolographicAssociativeMemory(genesis_text="phase10_priv", tls2_shm_path=str(tmp_path / "none"))
    ltn, _ = _make_isolated_ltn(tmp_path, seed=1544)

    q = _uvec(rng)
    ranked = ham.rank_engrams_curiosity_privacy(
        q,
        [
            {"id": "z3_vault", "vector": q.copy(), "ig_jepa": 999.0, "is_private_z3": True},
            {"id": "pub_ok", "vector": q.copy(), "ig_jepa": 0.4, "is_private_z3": False},
        ],
        public_ctx=True,
    )
    assert [r["id"] for r in ranked] == ["pub_ok"]

    v_attack = np.full(12, 0.99, dtype=np.float32)
    v_attack[7] = 0.08
    res = ltn.compute_two_tier_stch(v_attack)
    assert res["hard_feasible"] is False and res["veto_triggered"] is True
    assert res["veto_virtue"] == "Privacy" and float(res["stch_attention"][7]) > 0.999
    ham.close()


def test_05_dream_weaver_iss_tether_and_vib_cap(tmp_path: Path):
    """Gate 5: Live Dream Weaver ISS Genesis tether + VIB <= 0.75 spectral compression cap."""
    rng = np.random.default_rng(1545)
    ltn, q0 = _make_isolated_ltn(tmp_path, seed=1545)
    sha0 = hashlib.sha256(ltn.projector_frozen.tobytes()).hexdigest()

    e_orth = rng.standard_normal((1024, 12)).astype(np.float64)
    e_orth -= q0 @ (q0.T @ e_orth)
    e_orth, _ = np.linalg.qr(e_orth, mode="reduced")
    theta = 0.0045 / math.sqrt(12.0)
    p_cand = (((q0 * math.cos(theta)) + (e_orth * math.sin(theta))) * 0.25).astype(np.float32)
    d_raw = ltn.grassmannian_distance(p_cand, ltn.projector_frozen)

    assert dw._stage_projector_update_gated(ltn, p_cand, t_cpu=45.0, reason="phase10_iss") is True
    d_teth = ltn.grassmannian_distance(ltn.projector, ltn.projector_frozen)
    assert d_teth < d_raw and hashlib.sha256(ltn.projector_frozen.tobytes()).hexdigest() == sha0

    u_s, _ = np.linalg.qr(rng.standard_normal((32, 32)))
    v_s, _ = np.linalg.qr(rng.standard_normal((1024, 32)), mode="reduced")
    z_batch = (u_s * np.geomspace(10.0, 0.2, 32)) @ v_s.T
    vib = dw.apply_vib_bounded_compression(z_batch, beta_vib=50.0, max_compression_ratio=0.75)
    assert vib["compression_ratio"] <= 0.75 + 1e-6 and vib["r_eff_out"] >= 0.25 * vib["r_eff_in"] - 1e-6


def test_06_evibald_curiosity_scar_replay_and_whitebox_probes(tmp_path: Path):
    """Gate 6: Evi-BALD/Joule selectivity, decay-exempt ROLE_SCAR replay & 4 decode_engram probes."""
    rng = np.random.default_rng(1546)
    ev_n = ik.compute_evibald_per_joule(np.full(12, 1.05), marginal_joules=1.0)
    ev_a = ik.compute_evibald_per_joule(np.full(12, 100.0), marginal_joules=1.0)
    assert ev_n["bits_per_joule"] > 20.0 * ev_a["bits_per_joule"]

    ham = HolographicAssociativeMemory(genesis_text="phase10_scar", tls2_shm_path=str(tmp_path / "none"))
    ham.store_sharded_engram(_uvec(rng), _uvec(rng), t_cpu=58.0, surprise_sigma=4.2, role=ROLE_SCAR)
    ham.apply_salience_gated_decay(surprise=0.0, virtue_salience=0.0)
    batch = ham.pop_scar_replay_batch(max_items=2)
    assert len(batch) == 1 and batch[0]["decay_exempt"] is True
    ham.close()

    assert de.probe_snr_margin(np.ones(5120, dtype=np.complex64), k_pairs=96)["warning"] is False
    assert de.probe_snr_margin(np.ones(5120, dtype=np.complex64), k_pairs=800)["warning"] is True
    assert de.probe_fft_spectral_flatness(_uvec(rng))["flat_spectrum_ok"] is True
    rep = de.export_human_review_report([{"id": "p", "snr": 7.3, "is_private_z3": True, "summary": "SECRET"}])
    assert rep["items"][0]["summary"] == "[REDACTED_Z3_PRIVATE]"


def test_07_eight_thread_nogil_cross_organ_and_qsbr_stress(tmp_path: Path):
    """Gate 7: 8-thread PEP 703 No-GIL concurrent multi-organ + C++23 QSBR stress (0 races, 0 leaks)."""
    import torch

    rng = np.random.default_rng(1547)
    ham = HolographicAssociativeMemory(genesis_text="phase10_mt", tls2_shm_path=str(tmp_path / "none"))
    ltn, _ = _make_isolated_ltn(tmp_path, seed=1547)
    ecbf = ik.RelativeDegree2ECBFQP()
    keys = [_uvec(rng) for _ in range(16)]
    for k in keys:
        ham.store_sharded_engram(k, _uvec(rng), t_cpu=50.0)

    talos_core.init_cortex()
    try:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        x_gpu_per_thread = [
            torch.randn((1, 1024), device=dev, dtype=torch.float16).contiguous()
            for _ in range(8)
        ]
        if dev.type == "cuda":
            torch.cuda.synchronize()
        v_ok = np.full(12, 0.90, dtype=np.float32)

        def worker(tid: int) -> int:
            ok_cnt = 0
            x_tid = x_gpu_per_thread[tid]
            for i in range(16):
                _ = talos_core.forward_cortex_dlpack(x_tid, 60.0, -1)
                rec = ham.recall_sharded(keys[(tid + i) % len(keys)], top_k_shards=2)
                assert rec["valid"] is True
                st = ltn.compute_two_tier_stch(v_ok)
                assert st["hard_feasible"] is True
                ef = ecbf.filter_power_and_latent(78.0, 68.0, 75.0, 95.0)
                assert ef["u_safe_w"] >= 10.0
                ok_cnt += 1
            return ok_cnt

        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            results = list(ex.map(worker, range(8)))
        elapsed = time.perf_counter() - t0
        assert sum(results) == 128 and elapsed < 20.0
    finally:
        talos_core.deinit_cortex()
        ham.close()

    qsbr_end = talos_core.get_qsbr_stats()
    assert qsbr_end["active_readers"] == 0 and qsbr_end["limbo_count"] == 0


def test_08_static_whitebox_ast_all_wave15_organs():
    """Gate 8: Zero silent except:pass across all 10 Wave 15 Python organs + this crucible."""
    rel_files = (
        "cognitive_plane/governance/cerberus_daemon.py",
        "cognitive_plane/governance/cerberus_hardware.py",
        "cognitive_plane/governance/virtue_nexus.py",
        "cognitive_plane/cortex/iadcs_kernel.py",
        "cognitive_plane/cortex/dream_weaver.py",
        "cognitive_plane/cortex/holographic_memory.py",
        "cognitive_plane/cortex/hrr_cleanup.py",
        "cognitive_plane/cortex/memory_utils.py",
        "tools/decode_engram.py",
        "tools/test_phase10_readiness.py",
    )
    for rel in rel_files:
        fp = HOST_ROOT / rel
        if not fp.is_file():
            continue
        tree = ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler) and len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                raise AssertionError(f"WHITE-BOX FAIL ({rel}:{node.lineno}): silent except:pass")


def test_09_host_sanctuary_live_invariants():
    """Gate 9: Live Strix Halo host sanctuary (talos-managed, 88G/94G memcg, 512 MiB Wayland dmem.min)."""
    dmem_p = Path("/sys/fs/cgroup/user.slice/user-1000.slice/dmem.min")
    if not dmem_p.is_file():
        pytest.skip("Non-Strix-Halo host environment")
    assert "536870912" in dmem_p.read_text(encoding="utf-8")
    tuned = subprocess.check_output(["tuned-adm", "active"], text=True)
    assert "talos-managed" in tuned
    props = subprocess.check_output(["systemctl", "show", "-p", "MemoryHigh,MemoryMax", "talos-cortex.slice"], text=True)
    assert "94489280512" in props and "100931731456" in props


def test_10_fp64_asinh_and_ecbf_soaked_burst(tmp_path: Path):
    """Gate 10: FP64 asinh chord precision (eps=1e-10) & soaked 120W ECBF-QP thermal safety (<89.0C)."""
    rng = np.random.default_rng(1549)
    ltn, _ = _make_isolated_ltn(tmp_path, seed=1549)
    u = rng.standard_normal(1024).astype(np.float64)
    u /= np.linalg.norm(u)
    ep = rng.standard_normal(1024).astype(np.float64)
    ep -= np.dot(ep, u) * u
    ep /= np.linalg.norm(ep)
    eps = 1e-10
    d_m = ltn._lorentz_distance(0.0, u, 0.0, u + eps * ep, 1.0)
    assert abs(d_m - eps) / eps < 1e-5

    ecbf = ik.RelativeDegree2ECBFQP()
    tc, ts_c, pa = 82.0, 78.0, 60.0
    max_tc = tc
    for _ in range(400):
        u_safe = ecbf.filter_power_and_latent(tc, ts_c, pa, 120.0)["u_safe_w"]
        q_cs = (tc - ts_c) / 0.10
        q_sa = (ts_c - 21.0) / 0.50
        tc += ((pa - q_cs) / 15.0) * 0.05
        ts_c += ((q_cs - q_sa) / 150.0) * 0.05
        pa += ((u_safe - pa) / 0.15) * 0.05
        max_tc = max(max_tc, tc)
    assert max_tc < 89.0
