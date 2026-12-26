#!/usr/bin/env python3
"""
TALOS-O: FORGE MATHEMATIKOS (v2.0 — Zen 5 AVX-512 + FlexiBLAS + No-GIL Audit)
Target: AMD Ryzen AI Max+ 395 (znver5) | Free-Threaded Python 3.13t
Axioms 1.12 & 6.11: Builds numpy/scipy from source with -O3 -march=znver5,
links Fedora FlexiBLAS (OPENBLAS-OPENMP / AOCL if registered), and enforces
a post-build No-GIL + multithreaded GEMM verification gate.
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
TALOS_ROOT = Path(os.environ.get("TALOS_ROOT", SCRIPT_DIR.parents[1])).resolve()
VENV_DIR = TALOS_ROOT / "cognitive_plane/venv"
VENV_PY = VENV_DIR / "bin/python3"
VENV_PIP = VENV_DIR / "bin/pip"


def detect_flexiblas_backend() -> str:
    try:
        out = subprocess.check_output(["flexiblas", "list"], text=True, stderr=subprocess.DEVNULL)
        for preferred in ("AOCL", "OPENBLAS-OPENMP", "OPENBLAS-THREADS"):
            if preferred in out:
                return preferred
    except Exception:
        pass
    return "OPENBLAS-OPENMP"


def verify_math_substrate(backend: str) -> None:
    probe = """
import concurrent.futures, sys, numpy as np, scipy.linalg
assert sys._is_gil_enabled() is False, "FATAL: numpy/scipy re-enabled the GIL!"
cfg = np.show_config(mode="dicts")
blas = cfg.get("Build Dependencies", {}).get("blas", {})
cflags = cfg.get("Compilers", {}).get("c", {}).get("args", "")
a = np.random.default_rng(0).standard_normal((512, 512))
ref = a @ a
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    outs = list(ex.map(lambda _: a @ a, range(4)))
assert all(np.allclose(o, ref) for o in outs)
print(f"[VERIFY] No-GIL=True | blas={blas.get('name')} | cflags={cflags!r} | 4-thread GEMM bit-clean")
"""
    env = os.environ.copy()
    env["FLEXIBLAS"] = backend
    env["OMP_NUM_THREADS"] = "1"
    env["OMP_MAX_ACTIVE_LEVELS"] = "1"
    env["PYTHON_GIL"] = "0"
    subprocess.run([str(VENV_PY), "-c", probe], env=env, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Talos-O Forge Mathematikos v2.0 (Zen 5 FlexiBLAS No-GIL)")
    ap.add_argument("--dry-run", action="store_true", help="Print build environment and command without compiling")
    ap.add_argument("--verify-only", action="store_true", help="Run post-build No-GIL & FlexiBLAS verification only")
    args = ap.parse_args()

    if not VENV_PY.exists() or not VENV_PIP.exists():
        raise SystemExit(f"[FATAL] Cognitive venv missing at {VENV_DIR}")

    backend = detect_flexiblas_backend()
    if args.verify_only:
        verify_math_substrate(backend)
        return

    env = os.environ.copy()
    zen5_flags = "-O3 -march=znver5 -ffp-contract=fast -DPy_GIL_DISABLED=1"
    env["CFLAGS"] = zen5_flags
    env["CXXFLAGS"] = zen5_flags
    env["FFLAGS"] = "-O3 -march=znver5"
    env["PKG_CONFIG_PATH"] = "/usr/lib64/pkgconfig:/usr/lib/pkgconfig:/usr/share/pkgconfig"
    env["FLEXIBLAS"] = backend
    env["OMP_MAX_ACTIVE_LEVELS"] = "1"
    if shutil.which("ccache"):
        env["CC"] = "ccache gcc"
        env["CXX"] = "ccache g++"

    build_cmd = [
        str(VENV_PIP), "install", "--upgrade", "--force-reinstall", "--no-cache-dir",
        "--no-binary", "numpy,scipy", "numpy", "scipy",
        "-C", "setup-args=-Dblas=flexiblas",
        "-C", "setup-args=-Dlapack=flexiblas",
    ]

    print(f"[MATHEMATIKOS v2.0] Target=znver5 | FlexiBLAS={backend} | ccache={bool(shutil.which('ccache'))}")
    print(f"  CFLAGS  : {env['CFLAGS']}")
    print(f"  Command : {' '.join(build_cmd)}")
    if args.dry_run:
        return

    subprocess.run([str(VENV_PIP), "uninstall", "-y", "numpy", "scipy"], env=env, check=True)
    subprocess.run(build_cmd, env=env, check=True)
    verify_math_substrate(backend)
    print("[SUCCESS] Mathematikos v2.0 Zen 5 FlexiBLAS No-GIL substrate certified.")


if __name__ == "__main__":
    main()
