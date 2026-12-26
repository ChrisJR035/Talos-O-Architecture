#!/usr/bin/env python3
"""
TALOS-O: FORGE ROCK TITAN (v100.0 — Clean Native gfx1151 TheRock Foundry)
Target: AMD Strix Halo (Radeon 8060S gfx1151) | Fedora 45 | Linux 7.3+
Axioms 1, 2, 4, 6, 7, 11, 12:
  - Retired splice_tensile_dna() (native gfx1151 Tensile catalogs, zero gfx1100 spoof).
  - Retired :xnack+, HSA_OVERRIDE_GFX_VERSION=11.0.0, HIP_HOST_COHERENT=1, and -Wl,--strip-all.
  - Preserves full rocprofiler-sdk + rocpd + Composable Kernel (-DTHEROCK_ENABLE_COMPOSABLE_KERNEL=ON).
  - Incremental builds by default (destructive git clean -fdx / rmtree gated behind --clean).
  - Auto-wires sccache or ccache + thermal_governor.py under Strix Halo thermal guardbands.
"""

import argparse
import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
TALOS_ROOT = Path(os.environ.get("TALOS_ROOT", SCRIPT_DIR.parents[1])).resolve()
SRC_ROOT = TALOS_ROOT / "sys_builder/therock_substrate"
THEROCK_DIR = SRC_ROOT / "TheRock"
INSTALL_PREFIX = Path(os.environ.get("ROCM_INSTALL_PREFIX", Path.home() / "rocm-native")).resolve()
THERMAL_GOV = TALOS_ROOT / "sys_builder/kernel/forge_v80/lib/thermal_governor.py"
FOUNDATION_TARGET = "gfx1151"

GREEN, YELLOW, RED, CYAN, NC = "\033[0;32m", "\033[1;33m", "\033[0;31m", "\033[0;36m", "\033[0m"


def log(msg: str, level: str = "INFO") -> None:
    color = GREEN if level == "INFO" else (YELLOW if level == "WARN" else RED)
    print(f"{color}[FORGE-ROCK] {msg}{NC}", flush=True)


def run_cmd(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    log(f"EXEC: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=True)


def amputate_flang_only(therock_dir: Path) -> None:
    hook = therock_dir / "compiler/pre_hook_amd-llvm.cmake"
    if not hook.is_file():
        return
    txt = hook.read_text(encoding="utf-8")
    orig = txt
    txt = txt.replace('"clang;lld;clang-tools-extra;flang"', '"clang;lld;clang-tools-extra"')
    txt = txt.replace('"compiler-rt;libunwind;libcxx;libcxxabi;openmp;offload"', '"compiler-rt;libunwind;libcxx;libcxxabi;openmp"')
    txt = txt.replace("set(LIBOMPTARGET_BUILD_DEVICE_FORTRT ON)", "set(LIBOMPTARGET_BUILD_DEVICE_FORTRT OFF)")
    if txt != orig:
        hook.write_text(txt, encoding="utf-8")
        log("Excised Flang/Offload from pre_hook_amd-llvm.cmake (single-node UMA).", "INFO")


def build_cmake_args(py_inc: str, install_prefix: Path) -> list[str]:
    args = [
        "cmake", "..", "-G", "Ninja",
        "-DCMAKE_SYSTEM_NAME=Linux",
        "-DCMAKE_SYSTEM_PROCESSOR=x86_64",
        "-DTHEROCK_TARGET_PLATFORM=Linux",
        f"-DCMAKE_INSTALL_PREFIX={install_prefix}",
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DTHEROCK_AMDGPU_FAMILIES={FOUNDATION_TARGET}",
        "-DCMAKE_HIP_FLAGS=--offload-arch=gfx1151 -fno-math-errno",
        "-DTensile_ARCHITECTURE=gfx1151",
        "-DTensile_LOGIC=asm_full",
        "-DCMAKE_INSTALL_DOCDIR=share/doc",
        f"-DPython3_INCLUDE_DIR={py_inc}",
        f"-DPython_INCLUDE_DIR={py_inc}",
        "-DBUILD_OFFLOAD_COMPRESS=ON",
        "-DTHEROCK_ENABLE_ALL=OFF",
        "-DTHEROCK_ENABLE_COMPILER=ON",
        "-DTHEROCK_ENABLE_CORE_RUNTIME=ON",
        "-DTHEROCK_ENABLE_HIP_RUNTIME=ON",
        "-DTHEROCK_ENABLE_HIPIFY=ON",
        "-DTHEROCK_ENABLE_BLAS=ON",
        "-DTHEROCK_ENABLE_SPARSE=ON",
        "-DTHEROCK_ENABLE_SOLVER=ON",
        "-DTHEROCK_ENABLE_HIPBLASLTPROVIDER=ON",
        "-DTHEROCK_ENABLE_COMPOSABLE_KERNEL=ON",
        "-DTHEROCK_ENABLE_ROCPROFV3=ON",
        "-DTHEROCK_ENABLE_FFT=ON",
        "-DTHEROCK_ENABLE_RAND=ON",
        "-DTHEROCK_ENABLE_MIOPEN=ON",
        "-DBUILD_TESTING=OFF",
        "-DBUILD_CLIENTS_TESTS=OFF",
        "-DWITH_TESTS=OFF",
        "-DROCTRACER_BUILD_TESTS=OFF",
        "-DTHEROCK_ENABLE_RCCL=OFF",
        "-DTHEROCK_ENABLE_COMM_LIBS=OFF",
        "-DBUILD_WITH_TENSILE=ON",
        "-DLLVM_ENABLE_PROJECTS=clang;lld;compiler-rt",
        "-DBUILD_FLANG=OFF",
    ]
    if shutil.which("sccache"):
        args.extend([
            "-DCMAKE_C_COMPILER_LAUNCHER=sccache",
            "-DCMAKE_CXX_COMPILER_LAUNCHER=sccache",
            "-DCMAKE_HIP_COMPILER_LAUNCHER=sccache",
        ])
    elif shutil.which("ccache"):
        args.extend([
            "-DCMAKE_C_COMPILER_LAUNCHER=ccache",
            "-DCMAKE_CXX_COMPILER_LAUNCHER=ccache",
        ])
    return args


def main() -> None:
    ap = argparse.ArgumentParser(description="Talos-O Forge Rock Titan v100.0 (Clean Native gfx1151)")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved CMake/Ninja contract without mutating disk")
    ap.add_argument("--clean", action="store_true", help="Reset TheRock tree and wipe build/ (destructive)")
    ap.add_argument("--skip-fetch", action="store_true", help="Skip git fetch & fetch_sources.py")
    ap.add_argument("--max-jobs", type=int, default=8, help="Max Ninja jobs (default 8; safe for CK on 128GiB UMA)")
    args = ap.parse_args()

    py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    py_inc = f"/usr/include/{py_ver}" if Path(f"/usr/include/{py_ver}").is_dir() else sysconfig.get_path("include")
    cmake_cmd = build_cmake_args(py_inc, INSTALL_PREFIX)

    env = os.environ.copy()
    for banned in ("HSA_OVERRIDE_GFX_VERSION", "HIP_HOST_COHERENT", "HIPBLASLT_DISABLE", "HSA_XNACK"):
        env.pop(banned, None)
    # Axiom 6.1: Preserve -g1 + GNU Build-ID (no -Wl,--strip-all)
    env["CFLAGS"] = f"-march=znver5 -O3 -g1 -fno-math-errno -ffp-contract=fast {env.get('CFLAGS', '')}".strip()
    env["CXXFLAGS"] = f"-march=znver5 -O3 -g1 -fno-math-errno -ffp-contract=fast -Wno-error=deprecated-declarations {env.get('CXXFLAGS', '')}".strip()
    env["HIPCXXFLAGS"] = f"--offload-arch=gfx1151 -fno-math-errno {env.get('HIPCXXFLAGS', '')}".strip()
    env["LDFLAGS"] = f"-Wl,--build-id=sha1 {env.get('LDFLAGS', '')}".strip()

    log(f"Target={FOUNDATION_TARGET} (native, zero gfx1100 spoof, zero :xnack+) | Prefix={INSTALL_PREFIX} | Jobs={args.max_jobs}")
    log(f"CK=ON | rocprofiler-sdk/rocpd=PRESERVED | FFT=ON | Clean={args.clean}")
    if args.dry_run:
        print(f"{CYAN}CMAKE: {' '.join(cmake_cmd)}{NC}")
        print(f"{YELLOW}GRUB Contract: ttm.pages_limit=25165824 ttm.page_pool_size=4194304 iommu=pt{NC}")
        return

    SRC_ROOT.mkdir(parents=True, exist_ok=True)
    if not THEROCK_DIR.exists():
        run_cmd(["git", "clone", "https://github.com/ChrisJR035/TheRock.git", str(THEROCK_DIR)])

    if args.clean:
        log("Executing --clean reset on TheRock tree...", "WARN")
        run_cmd(["git", "fetch", "--all", "--tags", "--force"], cwd=THEROCK_DIR)
        run_cmd(["git", "reset", "--hard", "origin/main"], cwd=THEROCK_DIR)
        run_cmd(["git", "clean", "-fdx"], cwd=THEROCK_DIR)

    amputate_flang_only(THEROCK_DIR)
    fetch_py = THEROCK_DIR / "build_tools/fetch_sources.py"
    if not args.skip_fetch and fetch_py.is_file():
        run_cmd([sys.executable, str(fetch_py)], cwd=THEROCK_DIR, env=env)

    build_dir = THEROCK_DIR / "build"
    if args.clean and build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)

    run_cmd(cmake_cmd, cwd=build_dir, env=env)

    ninja_cmd = ["ninja", f"-j{args.max_jobs}"]
    if THERMAL_GOV.is_file():
        env["TALOS_MAX_BUILD_JOBS"] = str(args.max_jobs)
        env["TALOS_BUILD_T_TARGET"] = "72"
        env["TALOS_BUILD_T_WARN"] = "78"
        ninja_cmd = ["python3", str(THERMAL_GOV), *ninja_cmd]

    run_cmd(ninja_cmd, cwd=build_dir, env=env)
    run_cmd(["ninja", "install"], cwd=build_dir, env=env)
    log("TheRock native gfx1151 foundry complete. GRUB contract: ttm.pages_limit=25165824 ttm.page_pool_size=4194304 iommu=pt")


if __name__ == "__main__":
    main()
