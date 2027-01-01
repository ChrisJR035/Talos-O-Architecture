"""Pytest regression & determinism gate for Wave 20B-2a Frozen Held-Out Cognitive Baseline Harness."""

from __future__ import annotations

import ast
import math
import re
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_TOOLS_ROOT = _REPO_ROOT / "tools"
if str(_TOOLS_ROOT) not in sys.path:
    sys.path.insert(0, str(_TOOLS_ROOT))

import eval_cognitive_baseline as ecb  # noqa: E402


def test_wave20b2a_baseline_harness_deterministic_and_finite() -> None:
    """Verify held-out baseline harness executes cleanly on CPU and yields deterministic finite metrics."""
    r1 = ecb.eval_e1_working_trace_retention(ks=(8, 16))
    r2 = ecb.eval_e1_working_trace_retention(ks=(8, 16))
    for k_lbl in ("K8", "K16"):
        for field in ("top1_accuracy", "oldest_cos", "newest_cos", "early_q1_cos", "late_q4_cos", "empirical_snr"):
            assert math.isfinite(r1[k_lbl][field])
            assert r1[k_lbl][field] == r2[k_lbl][field], f"Non-deterministic metric {k_lbl}.{field}"
        assert r1[k_lbl]["admitted"] == r1[k_lbl]["k"]
        assert r1[k_lbl]["committed"] == r1[k_lbl]["k"]
        assert r1[k_lbl]["valid_recalls"] == r1[k_lbl]["k"]


def test_wave20b2a_sharded_plate_reference_ceiling() -> None:
    """Verify single-shard K=96 Plate reference ceiling & 2-shard rotation determinism."""
    e2 = ecb.eval_e2_sharded_reference(ks=(96, 104))
    assert e2["K96"]["top1_accuracy"] >= 0.98
    assert e2["K96"]["early_to_late_ratio"] >= 0.80
    assert e2["K96"]["shard_count"] == 1
    assert e2["K104"]["top1_accuracy"] >= 0.80
    assert e2["K104"]["shard_count"] == 2
    assert e2["K104"]["shards_rotated"] == 1


def test_wave20b2a_iadcs_parity_and_trauma_sbc_probes() -> None:
    """Verify live AST parity probe (E3) and Counting SBC trauma recall/FPR probe (E4) execute cleanly."""
    e3 = ecb.eval_e3_iadcs_admission_parity()
    assert e3["ticks_evaluated"] == 100
    assert e3["expansion_steps"] + e3["compression_steps"] == 100
    assert isinstance(e3["periodic_admission_hits"], int)

    e4 = ecb.eval_e4_trauma_sbc_hygiene()
    assert e4["tp_min_sim"] >= 0.99
    assert e4["fpr_above_035"] <= 0.01
    assert e4["metabolic_pacing_blocked_ok"] is True


def test_wave20b2a_static_ast_and_portability_hygiene() -> None:
    """Enforce Axiom 6 (zero silent except:pass) and zero hardcoded host home paths on eval harness."""
    for rel in ("tools/eval_cognitive_baseline.py", "tools/test_cognitive_baseline.py"):
        p = _REPO_ROOT / rel
        src = p.read_text(encoding="utf-8")
        assert p.stat().st_size <= 524288
        compile(src, str(p), "exec")
        bad_home = re.findall(r"/home/(?!talos(?:/|$))[A-Za-z0-9._-]+", src)
        assert not bad_home, f"Hardcoded host home path in {rel}: {bad_home}"
        tree = ast.parse(src, filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                assert node.type is not None, f"Bare except in {rel}:{node.lineno}"
                assert not (len(node.body) == 1 and isinstance(node.body[0], ast.Pass)), (
                    f"Silent except:pass in {rel}:{node.lineno}"
                )


def test_wave20b2b_m1_unnormalized_running_sum_retention() -> None:
    """Wave 20B-2b (M1): verify unnormalized running-sum trace eliminates iterative-norm amnesia."""
    import numpy as _np

    e1 = ecb.eval_e1_working_trace_retention(ks=(32, 96))

    # K=32: jumped from 6e424d8 baseline (Top1=37.50%, oldest=-0.0224, ratio=-0.007, empSNR=4.45)
    assert e1["K32"]["top1_accuracy"] >= 0.98
    assert e1["K32"]["oldest_cos"] >= 0.25
    assert e1["K32"]["early_to_late_ratio"] >= 0.70
    assert e1["K32"]["empirical_snr"] >= 10.0

    # K=96: jumped from 6e424d8 baseline (Top1=10.42%, oldest=-0.0826, earlyQ1=-0.0036, ratio=-0.018, empSNR=1.55)
    assert e1["K96"]["top1_accuracy"] >= 0.98
    assert e1["K96"]["early_q1_cos"] >= 0.18
    assert e1["K96"]["oldest_cos"] >= 0.12
    assert e1["K96"]["early_to_late_ratio"] >= 0.60
    assert e1["K96"]["empirical_snr"] >= 7.30

    # Verify unit-norm self.trace view + growing pre_norm_energy + orthogonal purge stability
    rng = _np.random.default_rng(20260505)
    keys = ecb._sample_unit_matrix(rng, 20)
    vals = ecb._sample_unit_matrix(rng, 20)
    ham = ecb.HolographicAssociativeMemory(
        genesis_text="Wave20B2b_M1_Invariants",
        tls2_shm_path=ecb.ISOLATED_TLS2_PATH,
    )
    for i in range(20):
        tag = f"m1_inv_{i}"
        assert ham.remember(keys[i], vals[i], t_cpu=45.0, dT_dt=0.0, salience=1.0, causal_hash=tag) is True
        assert ham.verify_aletheia(posix_exit_code=0, thermal_stable=True, causal_hash=tag, t_cpu=45.0) == 1

    rep = ham.status_report()
    assert abs(rep["trace_norm"] - 1.0) < 1e-4
    assert rep["trace_accum_norm"] > 3.5
    assert abs(rep["pre_norm_energy"] - rep["trace_accum_norm"]) < 1e-4

    # Purge item 10 and verify item 0 (oldest) & item 19 (newest) remain cleanly recalled
    assert ham.purge_false_engram(keys[10], vals[10]) is True
    r0 = ham.recall(keys[0])
    r10 = ham.recall(keys[10])
    r19 = ham.recall(keys[19])
    assert r0["valid"] and r10["valid"] and r19["valid"]
    cos0 = float(_np.dot(r0["vector"], vals[0]) / (_np.linalg.norm(r0["vector"]) + 1e-9))
    cos10 = float(_np.dot(r10["vector"], vals[10]) / (_np.linalg.norm(r10["vector"]) + 1e-9))
    cos19 = float(_np.dot(r19["vector"], vals[19]) / (_np.linalg.norm(r19["vector"]) + 1e-9))
    assert cos0 > 0.35 and cos19 > 0.40
    assert abs(cos10) < 0.12


def test_wave20b2c_m2_admission_parity_and_trauma_hygiene() -> None:
    """Wave 20B-2c (M2): verify 2 Hz/10 Hz compression admission parity & encode_trauma hygiene/dedup."""
    import numpy as _np
    import pytest as _pytest

    # M2-A: Live AST parity audit confirms 10/100 periodic compression admissions (1 Hz @ 10 Hz)
    e3 = ecb.eval_e3_iadcs_admission_parity()
    assert e3["ticks_evaluated"] == 100
    assert e3["expansion_steps"] == 50
    assert e3["compression_steps"] == 50
    assert e3["periodic_admission_hits"] == 10
    assert e3["parity_dead_code_detected"] is False
    assert e3["periodic_hit_steps"] == [9, 19, 29, 39, 49, 59, 69, 79, 89, 99]

    # M2-B: Frozen E4 trauma probe confirms 0 episodic_count leak, 0 duplicate inflation & NaN/inf rejection
    e4 = ecb.eval_e4_trauma_sbc_hygiene()
    assert e4["tp_min_sim"] >= 0.99
    assert e4["fpr_above_035"] <= 0.01
    assert e4["metabolic_pacing_blocked_ok"] is True
    assert e4["episodic_count_delta_on_25_traumas"] == 0
    assert e4["duplicate_5x_active_count_delta"] == 0
    assert e4["nonfinite_telemetry_rejected"] is True

    # Verify single purge clears a 5x-re-encoded non-Tier0 scar cleanly, and duplicate Tier-0 escalation sticks
    rng = _np.random.default_rng(20260606)
    vecs = ecb._sample_unit_matrix(rng, 2)
    ham = ecb.HolographicAssociativeMemory(
        genesis_text="Wave20B2c_M2_Trauma_Dedup",
        tls2_shm_path=ecb.ISOLATED_TLS2_PATH,
    )
    for _ in range(5):
        assert ham.encode_trauma(vecs[0], t_cpu=86.0, dT_dt=1.2) is True
    assert ham.trauma_active_count == 1
    assert ham.episodic_count == 0
    assert ham.retrieve_trauma_similarity(vecs[0]) >= 0.99
    assert ham.purge_resolved_trauma(vecs[0]) is True
    assert ham.trauma_active_count == 0
    assert ham.retrieve_trauma_similarity(vecs[0]) == 0.0

    # Escalate non-Tier0 scar to immutable CONSTITUTIONAL_BREACH via duplicate refresh -> purge blocked
    assert ham.encode_trauma(vecs[1], t_cpu=86.0, dT_dt=1.0) is True
    assert ham.encode_trauma(
        vecs[1],
        t_cpu=89.0,
        dT_dt=1.5,
        provenance=ecb.InteroceptiveProvenance.CONSTITUTIONAL_BREACH,
    ) is True
    assert ham.trauma_active_count == 1
    assert ham.purge_resolved_trauma(vecs[1], force_tier0=False) is False

    # Non-finite telemetry raises ValueError even for METABOLIC_PACING
    with _pytest.raises(ValueError, match="finite"):
        ham.encode_trauma(vecs[1], t_cpu=float("nan"), dT_dt=0.0, provenance=ecb.InteroceptiveProvenance.METABOLIC_PACING)
    with _pytest.raises(ValueError, match="finite"):
        ham.encode_trauma(vecs[1], t_cpu=50.0, dT_dt=float("-inf"))


def test_wave20b3a_sharded_bloom_priority_routing() -> None:
    """Wave 20B-3a: verify Bloom-priority routing lifts 2-shard K=192 recall & preserves noisy centroid fallback."""
    import numpy as _np

    # 1. Held-out 2-shard K=192 recall (baseline 6e424d8 was 88.02% due to non-Bloom noise-shard override)
    e2 = ecb.eval_e2_sharded_reference(ks=(192,))
    assert e2["K192"]["shard_count"] == 2
    assert e2["K192"]["shards_rotated"] == 1
    assert e2["K192"]["top1_accuracy"] >= 0.99
    assert e2["K192"]["early_to_late_ratio"] >= 0.85
    assert e2["K192"]["empirical_snr"] >= 8.0

    # 2. Exact key uses bloom_priority; perturbed noisy key seamlessly falls back to centroid_fallback
    rng = _np.random.default_rng(20260707)
    keys = ecb._sample_unit_matrix(rng, 10)
    vals = ecb._sample_unit_matrix(rng, 10)
    ham = ecb.HolographicAssociativeMemory(
        genesis_text="Wave20B3a_BloomFallback",
        tls2_shm_path=ecb.ISOLATED_TLS2_PATH,
    )
    for i in range(10):
        ham.store_sharded_engram(keys[i], vals[i], t_cpu=45.0, dT_dt=0.0)

    exact = ham.recall_sharded(keys[0], top_k_shards=3)
    assert exact["valid"] is True
    assert exact["routing_mode"] == "bloom_priority"
    assert exact["bloom_candidates"] >= 1

    noise = rng.standard_normal(ecb.DIM_LATENT).astype(_np.float32)
    noise /= float(_np.linalg.norm(noise)) + 1e-9
    noisy_q = (keys[0] + _np.float32(0.25) * noise).astype(_np.float32)
    noisy_q /= float(_np.linalg.norm(noisy_q)) + 1e-9
    fb = ham.recall_sharded(noisy_q, top_k_shards=3)
    assert fb["valid"] is True
    assert fb["routing_mode"] == "centroid_fallback"
    assert fb["bloom_candidates"] == 0
    fb_cos = float(_np.dot(fb["vector"], vals[0]) / (_np.linalg.norm(fb["vector"]) + 1e-9))
    assert fb_cos > 0.45
