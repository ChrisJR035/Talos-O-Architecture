#!/usr/bin/env python3
"""
Talos-O Composite Kernel Fitness Evaluator (Axiom 13.8: Phi(K) & dPhi/dt)
Scores PASS epochs in /var/lib/talos/evolution_ledger.jsonl against the first
verified baseline using the Forge v80.0 Pareto equation.
"""
import json
import sys
from pathlib import Path

LEDGER = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/var/lib/talos/evolution_ledger.jsonl")
T_LIM = 90.0
T_TARGET = 68.0
WEIGHTS = {"tzc": 0.25, "lat": 0.25, "etok": 0.20, "hfence": 0.15, "therm": 0.15}


def load_pass_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if rec.get("qualification") == "PASS":
            rows.append(rec)
    return rows


def latency_metric(rec: dict) -> float:
    return float(rec.get("cyclictest_p99_us") or rec.get("cyclictest_max_us") or 150.0)


def score_epoch(rec: dict, base: dict) -> tuple[float, list[str]]:
    active = {}
    missing = []

    if rec.get("zero_copy_ns") and base.get("zero_copy_ns"):
        active["tzc"] = float(base["zero_copy_ns"]) / float(rec["zero_copy_ns"])
    else:
        missing.append("T_zc")

    if latency_metric(rec) > 0 and latency_metric(base) > 0:
        active["lat"] = latency_metric(base) / latency_metric(rec)
    else:
        missing.append("L_p99")

    if rec.get("joules_per_tok") and base.get("joules_per_tok"):
        active["etok"] = float(base["joules_per_tok"]) / float(rec["joules_per_tok"])
    else:
        missing.append("E_tok")

    if rec.get("dma_fence_us") and base.get("dma_fence_us"):
        active["hfence"] = float(base["dma_fence_us"]) / float(rec["dma_fence_us"])
    else:
        missing.append("H_fence")

    if rec.get("peak_temp_c") is not None:
        t_soak = float(rec["peak_temp_c"])
        active["therm"] = max(0.0, (T_LIM - t_soak) / (T_LIM - T_TARGET))
    else:
        missing.append("T_soak")

    w_sum = sum(WEIGHTS[k] for k in active)
    phi = sum((WEIGHTS[k] / w_sum) * v for k, v in active.items()) if w_sum > 0 else 0.0
    return phi, missing


def main() -> None:
    rows = load_pass_rows(LEDGER)
    if not rows:
        raise SystemExit(f"No PASS records found in {LEDGER}")

    base = rows[0]
    base_phi, missing = score_epoch(base, base)
    print(f"Baseline Epoch: {base['kernel_ver']} ({base['profile']}) @ {base['ts_utc']}")
    if missing:
        print(f"Normalized over active telemetry (pending optional metrics: {', '.join(missing)})\n")

    print(f"{'Timestamp (UTC)':22} {'Kernel / Test':38} {'Tzc':>6} {'Lat(us)':>8} {'Tctl':>6} {'Phi(K)':>8} {'dPhi/dt':>9}")
    print("-" * 103)
    prev_phi = None
    for r in rows:
        phi, _ = score_epoch(r, base)
        dphi = 0.0 if prev_phi is None else (phi - prev_phi)
        label = r["kernel_ver"]
        if r.get("test_type"):
            label += f" [{r['test_type']}]"
        lat_str = f"{latency_metric(r):.0f}" + ("p99" if "cyclictest_p99_us" in r else "max")
        print(
            f"{r['ts_utc']:22} {label[:38]:38} {float(r['zero_copy_ns']):5.1f}n "
            f"{lat_str:>8} {float(r['peak_temp_c']):5.1f}C {phi:8.4f} {dphi:+9.4f}"
        )
        prev_phi = phi


if __name__ == "__main__":
    main()
