#!/usr/bin/env python3
"""
Talos-O Frozen Held-Out Cognitive Baseline Evaluation Harness (Wave 20B-2a).

Deterministic, CPU-only, zero-side-effect benchmark suite using held-out seeds
(20260101..20260404, strictly disjoint from tools/test_ham.py seeds 42/99).

Measures four ground-truth cognitive axes before & after Wave 20B-2b (M1) and 20B-2c (M2):
  E1. Working-trace sequential retention (remember -> verify_aletheia -> recall) across K in {8, 16, 32, 64, 96}:
      quantifies Top-1 accuracy, oldest/early-Q1 vs late-Q4 cosine balance, empirical SNR vs Plate bound, and latency.
  E2. Sharded episodic bank reference (store_sharded_engram -> recall_sharded) at K=96 & K=192 (2-shard rotation):
      unbiased accumulation reference ceiling.
  E3. iadcs_kernel.py live AST 2 Hz/10 Hz phase & periodic admission parity audit across 100 nominal idle ticks.
  E4. encode_trauma Counting SBC recall, false-positive rate (200 distractors), METABOLIC_PACING block,
      episodic_count accounting isolation, duplicate inflation, and non-finite telemetry validation.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
_COG_ROOT = _REPO_ROOT / "cognitive_plane"
_CORTEX_ROOT = _COG_ROOT / "cortex"
for _p in (str(_COG_ROOT), str(_CORTEX_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cortex.holographic_memory import (  # noqa: E402
    DIM_HYPER,
    DIM_LATENT,
    HolographicAssociativeMemory,
    InteroceptiveProvenance,
)

HELD_OUT_SEED_E1 = 20260101
HELD_OUT_SEED_E2 = 20260202
HELD_OUT_SEED_E4 = 20260404
ISOLATED_TLS2_PATH = "/nonexistent/talos_wave20b2_isolated_tls2"


def _sample_unit_matrix(rng: np.random.Generator, count: int, dim: int = DIM_LATENT) -> np.ndarray:
    mat = rng.standard_normal((count, dim)).astype(np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return (mat / np.maximum(norms, np.float32(1e-9))).astype(np.float32)


def _score_recall_matrix(
    recalled: np.ndarray,
    targets: np.ndarray,
    dim_hyper: int = DIM_HYPER,
) -> Dict[str, float]:
    k_items = targets.shape[0]
    rec_norms = np.linalg.norm(recalled, axis=1, keepdims=True)
    rec_unit = recalled / np.maximum(rec_norms, np.float32(1e-9))
    sim_mat = rec_unit @ targets.T  # (K, K)

    true_sims = np.diag(sim_mat)
    top1_hits = (np.argmax(sim_mat, axis=1) == np.arange(k_items))
    off_mask = ~np.eye(k_items, dtype=bool)
    distractors = sim_mat[off_mask]

    q_len = max(1, k_items // 4)
    early_q1 = float(np.mean(true_sims[:q_len]))
    late_q4 = float(np.mean(true_sims[-q_len:]))
    distractor_std = float(np.std(distractors)) if distractors.size > 0 else 1e-9
    emp_snr = float(np.mean(true_sims)) / max(1e-9, distractor_std)
    plate_snr = math.sqrt(float(dim_hyper) / float(2 * k_items))

    return {
        "k": int(k_items),
        "top1_accuracy": round(float(np.mean(top1_hits)), 4),
        "mean_true_cos": round(float(np.mean(true_sims)), 4),
        "oldest_cos": round(float(true_sims[0]), 4),
        "newest_cos": round(float(true_sims[-1]), 4),
        "early_q1_cos": round(early_q1, 4),
        "late_q4_cos": round(late_q4, 4),
        "early_to_late_ratio": round(early_q1 / late_q4, 4) if late_q4 > 1e-4 else 0.0,
        "distractor_std": round(distractor_std, 5),
        "empirical_snr": round(emp_snr, 3),
        "plate_theoretical_snr": round(plate_snr, 3),
    }


def eval_e1_working_trace_retention(ks: Tuple[int, ...] = (8, 16, 32, 64, 96)) -> Dict[str, Any]:
    """E1 (M1 Target): Sequential remember -> verify_aletheia -> recall retention across K."""
    results: Dict[str, Any] = {}
    for k_items in ks:
        rng = np.random.default_rng(HELD_OUT_SEED_E1 + k_items)
        keys = _sample_unit_matrix(rng, k_items)
        vals = _sample_unit_matrix(rng, k_items)

        ham = HolographicAssociativeMemory(
            genesis_text=f"Wave20B2a_E1_K{k_items}",
            tls2_shm_path=ISOLATED_TLS2_PATH,
        )
        admitted_count = 0
        for i in range(k_items):
            tag = f"e1_k{k_items}_{i}"
            ok = ham.remember(keys[i], vals[i], t_cpu=45.0, dT_dt=0.0, salience=1.0, causal_hash=tag)
            if ok:
                admitted_count += 1
            ham.verify_aletheia(posix_exit_code=0, thermal_stable=True, causal_hash=tag, t_cpu=45.0)

        recalled = np.zeros((k_items, DIM_LATENT), dtype=np.float32)
        lat_us: List[float] = []
        valid_count = 0
        for i in range(k_items):
            t0 = time.perf_counter_ns()
            res = ham.recall(keys[i], t_cpu=45.0, dT_dt=0.0)
            lat_us.append((time.perf_counter_ns() - t0) / 1000.0)
            if res.get("valid"):
                valid_count += 1
                recalled[i] = res["vector"]

        metrics = _score_recall_matrix(recalled, vals)
        metrics["admitted"] = int(admitted_count)
        metrics["committed"] = int(ham.metrics["aletheia_committed"])
        metrics["valid_recalls"] = int(valid_count)
        metrics["recall_p50_us"] = round(float(np.percentile(lat_us, 50)), 1)
        metrics["recall_p99_us"] = round(float(np.percentile(lat_us, 99)), 1)
        results[f"K{k_items}"] = metrics
    return results


def eval_e2_sharded_reference(ks: Tuple[int, ...] = (96, 192)) -> Dict[str, Any]:
    """E2 (Plate Reference): Unbiased sharded episodic banks at K=96 & K=192 (2 shards)."""
    results: Dict[str, Any] = {}
    for k_items in ks:
        rng = np.random.default_rng(HELD_OUT_SEED_E2 + k_items)
        keys = _sample_unit_matrix(rng, k_items)
        vals = _sample_unit_matrix(rng, k_items)

        ham = HolographicAssociativeMemory(
            genesis_text=f"Wave20B2a_E2_K{k_items}",
            tls2_shm_path=ISOLATED_TLS2_PATH,
        )
        for i in range(k_items):
            ham.store_sharded_engram(keys[i], vals[i], t_cpu=45.0, dT_dt=0.0)

        recalled = np.zeros((k_items, DIM_LATENT), dtype=np.float32)
        lat_us: List[float] = []
        for i in range(k_items):
            t0 = time.perf_counter_ns()
            res = ham.recall_sharded(keys[i], top_k_shards=3, t_cpu=45.0, dT_dt=0.0)
            lat_us.append((time.perf_counter_ns() - t0) / 1000.0)
            if res.get("valid"):
                recalled[i] = res["vector"]

        metrics = _score_recall_matrix(recalled, vals)
        metrics["shard_count"] = int(len(ham.episodic_shards))
        metrics["shards_rotated"] = int(ham.metrics["shards_rotated"])
        metrics["recall_p50_us"] = round(float(np.percentile(lat_us, 50)), 1)
        metrics["recall_p99_us"] = round(float(np.percentile(lat_us, 99)), 1)
        results[f"K{k_items}"] = metrics
    return results


def eval_e3_iadcs_admission_parity(iadcs_path: Path | None = None) -> Dict[str, Any]:
    """
    E3 (M2-A Target): Directly extract & evaluate the live phase-selection and
    periodic-admission AST expressions inside IADCS_Engine.think_step across
    100 nominal idle steps (triadic_value=0.25, sat=0.80 -> product 0.20 <= 0.35).
    """
    src_path = Path(iadcs_path) if iadcs_path is not None else (_CORTEX_ROOT / "iadcs_kernel.py")
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))

    think_fn = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "think_step":
            think_fn = node
            break
    if think_fn is None:
        raise RuntimeError(f"Could not locate IADCS_Engine.think_step in {src_path}")

    _NESTED_BLOCKS = (
        ast.If,
        ast.For,
        ast.AsyncFor,
        ast.While,
        ast.With,
        ast.AsyncWith,
        ast.Try,
        ast.FunctionDef,
        ast.AsyncFunctionDef,
        ast.ClassDef,
    )

    def _direct_stmt_calls_attr(stmt: ast.stmt, attr_name: str) -> bool:
        if isinstance(stmt, _NESTED_BLOCKS):
            return False
        return any(
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and sub.func.attr == attr_name
            for sub in ast.walk(stmt)
        )

    phase_if_node = None
    admission_if_node = None
    for node in ast.walk(think_fn):
        if isinstance(node, ast.If):
            # Locate phase assignment block (if user_input is not None: phase = ... else: phase = ...)
            assigns_phase = any(
                isinstance(stmt, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "phase" for t in stmt.targets)
                for stmt in node.body
            )
            if assigns_phase and phase_if_node is None:
                phase_if_node = node

            # Locate the INNERMOST If whose direct body calls self.ham.remember(...)
            if any(_direct_stmt_calls_attr(stmt, "remember") for stmt in node.body):
                admission_if_node = node

    if phase_if_node is None or admission_if_node is None:
        raise RuntimeError("Could not locate phase or direct periodic admission AST nodes in think_step")

    admission_test_node = admission_if_node.test
    admission_src_preview = ast.unparse(admission_test_node)
    if "step_count" not in admission_src_preview and "phase" not in admission_src_preview:
        raise RuntimeError(f"Matched unexpected admission AST guard: {admission_src_preview}")

    phase_mod = ast.Module(body=[phase_if_node], type_ignores=[])
    ast.fix_missing_locations(phase_mod)
    phase_code = compile(phase_mod, str(src_path), "exec")

    admit_expr = ast.Expression(body=admission_test_node)
    ast.fix_missing_locations(admit_expr)
    admit_code = compile(admit_expr, str(src_path), "eval")

    class _DummyEngine:
        def __init__(self, step: int):
            self.step_count = step

    expansion_steps = 0
    compression_steps = 0
    periodic_hits = 0
    periodic_hit_steps: List[int] = []
    for step in range(100):
        ns = {
            "self": _DummyEngine(step),
            "user_input": None,
            "triadic_value": 0.25,
            "sat": 0.80,
            "phase": "UNKNOWN",
        }
        exec(phase_code, {}, ns)
        if ns["phase"] == "EXPANSION":
            expansion_steps += 1
        elif ns["phase"] == "COMPRESSION":
            compression_steps += 1
        if bool(eval(admit_code, {}, ns)):
            periodic_hits += 1
            periodic_hit_steps.append(step)

    return {
        "ticks_evaluated": 100,
        "expansion_steps": expansion_steps,
        "compression_steps": compression_steps,
        "periodic_admission_hits": periodic_hits,
        "periodic_hit_steps": periodic_hit_steps,
        "phase_lineno": int(getattr(phase_if_node, "lineno", -1)),
        "admission_lineno": int(getattr(admission_if_node, "lineno", -1)),
        "admission_condition_src": admission_src_preview,
        "parity_dead_code_detected": (periodic_hits == 0),
    }


def eval_e4_trauma_sbc_hygiene() -> Dict[str, Any]:
    """E4 (M2-B Target): Counting SBC trauma recall, FPR, episodic_count isolation & NaN safety."""
    rng = np.random.default_rng(HELD_OUT_SEED_E4)
    k_trauma = 25
    k_distractors = 200
    traumas = _sample_unit_matrix(rng, k_trauma)
    distractors = _sample_unit_matrix(rng, k_distractors)

    ham = HolographicAssociativeMemory(
        genesis_text="Wave20B2a_E4_Trauma",
        tls2_shm_path=ISOLATED_TLS2_PATH,
    )
    ep_before = int(ham.episodic_count)
    for i in range(k_trauma):
        assert ham.encode_trauma(
            traumas[i],
            t_cpu=88.0,
            dT_dt=1.5,
            provenance=InteroceptiveProvenance.EPISTEMIC_FRACTURE,
        ) is True
    ep_after = int(ham.episodic_count)
    ep_delta = ep_after - ep_before

    tp_sims = [ham.retrieve_trauma_similarity(traumas[i]) for i in range(k_trauma)]
    fp_sims = [ham.retrieve_trauma_similarity(distractors[i]) for i in range(k_distractors)]
    fpr_over_035 = float(sum(1 for s in fp_sims if s > 0.35)) / float(k_distractors)

    # METABOLIC_PACING block check
    active_pre_meta = int(ham.trauma_active_count)
    meta_res = ham.encode_trauma(
        distractors[0],
        t_cpu=87.0,
        dT_dt=2.0,
        provenance=InteroceptiveProvenance.METABOLIC_PACING,
    )
    meta_blocked_ok = (
        meta_res is False
        and int(ham.trauma_active_count) == active_pre_meta
        and int(ham.metrics["metabolic_trauma_blocked"]) == 1
    )

    # Duplicate re-encode inflation check
    active_pre_dup = int(ham.trauma_active_count)
    for _ in range(5):
        ham.encode_trauma(traumas[0], t_cpu=88.0, dT_dt=1.5)
    dup_active_delta = int(ham.trauma_active_count) - active_pre_dup

    # Non-finite telemetry hygiene check (t_cpu=NaN, dT_dt=inf)
    ham_nan = HolographicAssociativeMemory(
        genesis_text="Wave20B2a_E4_NaN",
        tls2_shm_path=ISOLATED_TLS2_PATH,
    )
    nonfinite_rejected = False
    try:
        res_nan = ham_nan.encode_trauma(traumas[0], t_cpu=float("nan"), dT_dt=float("inf"))
        nonfinite_rejected = (res_nan is False)
    except ValueError:
        nonfinite_rejected = True

    return {
        "k_trauma": k_trauma,
        "k_distractors": k_distractors,
        "tp_min_sim": round(float(min(tp_sims)), 4),
        "tp_mean_sim": round(float(np.mean(tp_sims)), 4),
        "fp_max_sim": round(float(max(fp_sims)), 4),
        "fpr_above_035": round(fpr_over_035, 5),
        "metabolic_pacing_blocked_ok": bool(meta_blocked_ok),
        "episodic_count_delta_on_25_traumas": int(ep_delta),
        "duplicate_5x_active_count_delta": int(dup_active_delta),
        "nonfinite_telemetry_rejected": bool(nonfinite_rejected),
    }


def run_frozen_baseline_eval() -> Dict[str, Any]:
    t0 = time.perf_counter()
    report = {
        "suite": "wave20b2a_frozen_held_out_cognitive_baseline",
        "seeds": {
            "E1": HELD_OUT_SEED_E1,
            "E2": HELD_OUT_SEED_E2,
            "E4": HELD_OUT_SEED_E4,
        },
        "E1_working_trace_retention": eval_e1_working_trace_retention(),
        "E2_sharded_reference": eval_e2_sharded_reference(),
        "E3_iadcs_admission_parity": eval_e3_iadcs_admission_parity(),
        "E4_trauma_sbc_hygiene": eval_e4_trauma_sbc_hygiene(),
    }
    report["elapsed_s"] = round(time.perf_counter() - t0, 3)
    return report


def print_scorecard(report: Dict[str, Any]) -> None:
    print("================================================================================")
    print("TALOS-O FROZEN HELD-OUT COGNITIVE BASELINE SCORECARD (Wave 20B-2a)")
    print("================================================================================")
    print("E1. Working-Trace Sequential Retention (remember -> verify_aletheia -> recall) [M1 Target]:")
    for k_lbl, m in report["E1_working_trace_retention"].items():
        print(
            f"  {k_lbl:>3s} | Top1={m['top1_accuracy']*100:6.2f}% | oldest={m['oldest_cos']:+.4f} "
            f"| earlyQ1={m['early_q1_cos']:+.4f} | lateQ4={m['late_q4_cos']:+.4f} "
            f"| ratio={m['early_to_late_ratio']:6.3f} | empSNR={m['empirical_snr']:5.2f} "
            f"(Plate={m['plate_theoretical_snr']:5.2f}) | p99={m['recall_p99_us']:6.1f}us"
        )
    print("E2. Sharded Episodic Bank Reference (store_sharded_engram -> recall_sharded) [Plate Ceiling]:")
    for k_lbl, m in report["E2_sharded_reference"].items():
        print(
            f"  {k_lbl:>4s} | Top1={m['top1_accuracy']*100:6.2f}% | oldest={m['oldest_cos']:+.4f} "
            f"| earlyQ1={m['early_q1_cos']:+.4f} | lateQ4={m['late_q4_cos']:+.4f} "
            f"| ratio={m['early_to_late_ratio']:6.3f} | empSNR={m['empirical_snr']:5.2f} "
            f"| shards={m['shard_count']} | p99={m['recall_p99_us']:6.1f}us"
        )
    e3 = report["E3_iadcs_admission_parity"]
    print("E3. IADCS 2 Hz/10 Hz Admission Parity [M2-A Target]:")
    print(
        f"  ticks={e3['ticks_evaluated']} | EXP={e3['expansion_steps']} | CMP={e3['compression_steps']} "
        f"| periodic_hits={e3['periodic_admission_hits']} | dead_code={e3['parity_dead_code_detected']}"
    )
    print(f"  live_expr (L{e3['phase_lineno']} -> L{e3['admission_lineno']}): {e3['admission_condition_src']}")
    e4 = report["E4_trauma_sbc_hygiene"]
    print("E4. Trauma 4-bit Counting SBC Recall & Hygiene [M2-B Target]:")
    print(
        f"  TP(min={e4['tp_min_sim']:.4f}, mean={e4['tp_mean_sim']:.4f}) | FP(max={e4['fp_max_sim']:.4f}, "
        f"FPR>0.35={e4['fpr_above_035']:.5f}) | meta_blocked={e4['metabolic_pacing_blocked_ok']}"
    )
    print(
        f"  episodic_count_delta(25 traumas)={e4['episodic_count_delta_on_25_traumas']} "
        f"| dup5x_active_delta={e4['duplicate_5x_active_count_delta']} "
        f"| nonfinite_rejected={e4['nonfinite_telemetry_rejected']}"
    )
    print(f"Elapsed: {report['elapsed_s']:.3f}s")
    print("================================================================================")


def main() -> int:
    parser = argparse.ArgumentParser(description="Talos-O Frozen Held-Out Cognitive Baseline Eval (Wave 20B-2a)")
    parser.add_argument("--json-out", type=str, default="", help="Optional path to write JSON scorecard")
    args = parser.parse_args()

    report = run_frozen_baseline_eval()
    print_scorecard(report)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"WROTE_JSON: {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
