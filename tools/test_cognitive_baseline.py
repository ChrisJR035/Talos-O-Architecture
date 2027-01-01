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
