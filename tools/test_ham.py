"""Pytest-compatible Holographic Associative Memory (HAM) verification suite (Wave 14A)."""
from pathlib import Path
import sys
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
_COG_ROOT = _REPO_ROOT / "cognitive_plane"
_CORTEX_ROOT = _COG_ROOT / "cortex"
for _p in (str(_COG_ROOT), str(_CORTEX_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cortex.holographic_memory import HolographicAssociativeMemory


def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    """Real/complex-safe cosine similarity."""
    v1_a = np.asarray(v1)
    v2_a = np.asarray(v2)
    dot = float(np.vdot(v1_a, v2_a).real)
    norm1 = float(np.linalg.norm(v1_a))
    norm2 = float(np.linalg.norm(v2_a))
    return dot / (norm1 * norm2 + 1e-9)


def _unit_vec(rng: np.random.Generator, dim: int = 1024) -> np.ndarray:
    v = rng.standard_normal(dim).astype(np.float32)
    return v / (float(np.linalg.norm(v)) + 1e-9)


def test_hrr_unitary_bind_unbind_analogy():
    """Verify exact unitary HRR binding/unbinding: Mechanic->Wrench, Talos->Code."""
    ham = HolographicAssociativeMemory(genesis_text="Wave 14A deterministic HAM test")
    rng = np.random.default_rng(42)

    mechanic = _unit_vec(rng)
    wrench = _unit_vec(rng)
    talos = _unit_vec(rng)
    code = _unit_vec(rng)

    h_mech = ham._project_to_hypercomplex(mechanic)
    h_wrench = ham._project_to_hypercomplex(wrench)
    h_talos = ham._project_to_hypercomplex(talos)
    h_code = ham._project_to_hypercomplex(code)

    superposed = ham.normalize(ham.bind(h_mech, h_wrench) + ham.bind(h_talos, h_code))
    recovered_code = ham.unbind(superposed, h_talos)

    sim_code = cosine_similarity(recovered_code, h_code)
    sim_wrench = cosine_similarity(recovered_code, h_wrench)
    assert sim_code > 0.50, f"Expected strong Talos->Code recovery (>0.50), got {sim_code:.4f}"
    assert sim_code > sim_wrench + 0.30, f"Analogy separation failed: code={sim_code:.4f}, wrench={sim_wrench:.4f}"


def test_ham_recall_structured_contract_and_shadow_buffer():
    """Verify remember() -> verify_aletheia() -> recall() structured dict contract."""
    ham = HolographicAssociativeMemory(genesis_text="Wave 14A deterministic HAM test")
    rng = np.random.default_rng(99)
    talos = _unit_vec(rng)
    code = _unit_vec(rng)

    empty_res = ham.recall(talos)
    assert isinstance(empty_res, dict) and empty_res["valid"] is False

    admitted = ham.remember(talos, code, t_cpu=45.0, dT_dt=0.0, salience=1.0)
    assert admitted is True
    ham.verify_aletheia(posix_exit_code=0, thermal_stable=True)

    res = ham.recall(talos, t_cpu=45.0, dT_dt=0.0)
    assert isinstance(res, dict)
    assert {"valid", "vector", "confidence", "error"}.issubset(res.keys())
    assert res["valid"] is True
    assert res["vector"].shape == (1024,)
    assert np.all(np.isfinite(res["vector"]))

    vec = ham.recall_vector(talos, t_cpu=45.0, dT_dt=0.0)
    assert vec.shape == (1024,) and np.all(np.isfinite(vec))

    report = ham.status_report()
    assert report["dim"] == 10240 and report["episodic_count"] >= 1


def main() -> int:
    test_hrr_unitary_bind_unbind_analogy()
    test_ham_recall_structured_contract_and_shadow_buffer()
    print("[SUCCESS] HAM unitary analogy ('Mechanic:Wrench :: Talos:Code') and contract checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
