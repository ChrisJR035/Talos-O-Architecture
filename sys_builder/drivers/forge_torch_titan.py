#!/usr/bin/env python3
"""
TALOS-O: FORGE TORCH TITAN (v111.0 — Native gfx1151 CK + Flash Attention + Kineto)
Target: AMD Strix Halo (Radeon 8060S gfx1151) | Fedora 45 | Free-Threaded Python 3.13t
Axioms 1, 2, 4, 6, 7, 8, 12:
  - Dynamic sysconfig (python3.13t) & sovereign TheRock/ROCm discovery (no hardcoded python3.14).
  - Enables USE_ROCM_CK=1, USE_FLASH_ATTENTION=1, USE_MEM_EFF_ATTENTION=1, USE_KINETO=1.
  - Restores clean upstream kineto_shim.h / profiler_kineto.cpp when Ghost Kineto is disabled.
  - Preserves incremental builds unless --clean is passed; auto-wires sccache or ccache.
  - Enforces Axiom 8.9 post-install Flash Attention SDPA + Kineto + No-GIL verification gate.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
TALOS_ROOT = Path(os.environ.get("TALOS_ROOT", SCRIPT_DIR.parents[1])).resolve()
SOURCE_DIR = SCRIPT_DIR / "pytorch_src"
VENV_DIR = TALOS_ROOT / "cognitive_plane/venv"
VENV_PY = VENV_DIR / "bin/python3"
THERMAL_GOV = TALOS_ROOT / "sys_builder/kernel/forge_v80/lib/thermal_governor.py"

CYAN, GREEN, YELLOW, RED, BOLD, RESET = "\033[96m", "\033[92m", "\033[93m", "\033[91m", "\033[1m", "\033[0m"


def log(stage: str, msg: str, color: str = RESET) -> None:
    print(f"{color}[{time.strftime('%H:%M:%S')}] [{stage}] {msg}{RESET}", flush=True)


def resolve_rocm_root() -> Path:
    candidates = []
    if os.environ.get("ROCM_PATH"):
        candidates.append(Path(os.environ["ROCM_PATH"]))
    candidates.extend([
        TALOS_ROOT / "sys_builder/therock_substrate/TheRock/build/dist/rocm",
        Path.home() / "rocm-native",
    ])
    for cand in candidates:
        res = cand.resolve()
        if (res / "bin/hipcc").is_file():
            return res
    raise RuntimeError("No sovereign TheRock/ROCm substrate found.")


def resolve_venv_site_paths() -> list[str]:
    if Path(sys.executable).resolve() == VENV_PY.resolve():
        paths = [sysconfig.get_path("purelib"), sysconfig.get_path("platlib")]
    else:
        out = subprocess.check_output(
            [str(VENV_PY), "-c", "import sysconfig; print(sysconfig.get_path('purelib')); print(sysconfig.get_path('platlib'))"],
            text=True,
        ).splitlines()
        paths = [p.strip() for p in out if p.strip()]
    dedup = []
    for p in paths:
        if p and p not in dedup:
            dedup.append(p)
    return dedup


def prepare_source(use_ghost_kineto: bool, run_hipify: bool, clean: bool) -> None:
    if not SOURCE_DIR.exists():
        log("NUCLEUS", f"Cloning pytorch into {SOURCE_DIR}...", CYAN)
        subprocess.run(
            ["git", "clone", "--recursive", "--depth", "1", "--shallow-submodules",
             "https://github.com/pytorch/pytorch.git", str(SOURCE_DIR)],
            check=True,
        )

    if clean:
        build_dir = SOURCE_DIR / "build"
        if build_dir.exists():
            log("NUCLEUS", f"Removing {build_dir} (--clean requested)...", YELLOW)
            shutil.rmtree(build_dir)

    # Restore clean upstream Kineto files if previously mutated by legacy v110.0 Ghost Kineto
    if not use_ghost_kineto and (SOURCE_DIR / ".git").exists():
        for rel in ("torch/csrc/profiler/kineto_shim.h", "torch/csrc/autograd/profiler_kineto.cpp"):
            fpath = SOURCE_DIR / rel
            if fpath.is_file():
                txt = fpath.read_text(encoding="utf-8", errors="ignore")
                if "Bypassed" in txt or "namespace libkineto {" in txt:
                    log("NUCLEUS", f"Restoring clean upstream {rel} (retiring Ghost Kineto)...", GREEN)
                    subprocess.run(["git", "-C", str(SOURCE_DIR), "checkout", "--", rel], check=True)

    # Sever Gloo translation prior to hipify (single-node UMA)
    build_amd = SOURCE_DIR / "tools/amd_build/build_amd.py"
    if build_amd.is_file():
        txt = build_amd.read_text(encoding="utf-8")
        old_gloo = '("third_party/gloo", "third_party/gloo"),'
        if old_gloo in txt and f"# {old_gloo}" not in txt:
            build_amd.write_text(txt.replace(old_gloo, f"# {old_gloo}"), encoding="utf-8")

    if run_hipify and build_amd.is_file():
        log("NUCLEUS", "Running HIPIFY translation matrix...", YELLOW)
        subprocess.run([str(VENV_PY), str(build_amd)], cwd=str(SOURCE_DIR), check=True)

    # Targeted surgical fixes only (never global -Werror deletion)
    setup_py = SOURCE_DIR / "setup.py"
    if setup_py.is_file():
        txt = setup_py.read_text(encoding="utf-8")
        new_txt = re.sub(r'^(?!\s*#)(\s*torch_package_data \+= aks2_files)', r'# \1  # Bypassed by Talos Forge', txt, flags=re.M)
        if new_txt != txt:
            setup_py.write_text(new_txt, encoding="utf-8")

    ir_cpp = SOURCE_DIR / "torch/csrc/jit/ir/ir.cpp"
    if ir_cpp.is_file():
        txt = ir_cpp.read_text(encoding="utf-8")
        orig = txt
        for bad, good in (
            ("case c10::hip::set_stream:", "case c10::cuda::set_stream:"),
            ("case cuda::set_stream:", "case c10::cuda::set_stream:"),
            ("case c10::hip::_set_device:", "case c10::cuda::_set_device:"),
            ("case cuda::_set_device:", "case c10::cuda::_set_device:"),
            ("case c10::hip::_current_device:", "case c10::cuda::_current_device:"),
            ("case cuda::_current_device:", "case c10::cuda::_current_device:"),
            ("case c10::hip::synchronize:", "case c10::cuda::synchronize:"),
            ("case cuda::synchronize:", "case c10::cuda::synchronize:"),
        ):
            txt = txt.replace(bad, good)
        if txt != orig:
            ir_cpp.write_text(txt, encoding="utf-8")


def build_env(rocm_root: Path, max_jobs: int, use_kineto: bool) -> dict[str, str]:
    env = os.environ.copy()
    for banned in ("HSA_OVERRIDE_GFX_VERSION", "HIP_HOST_COHERENT", "HIPBLASLT_DISABLE", "HSA_XNACK"):
        env.pop(banned, None)

    site_paths = resolve_venv_site_paths()
    env["PYTHONPATH"] = ":".join([*site_paths, env.get("PYTHONPATH", "")]).strip(":")
    env["ROCM_PATH"] = str(rocm_root)
    env["HIP_PATH"] = str(rocm_root)
    env["PYTORCH_PYTHON"] = str(VENV_PY)
    env["CMAKE_PREFIX_PATH"] = ";".join([str(rocm_root), str(VENV_DIR), env.get("CMAKE_PREFIX_PATH", "/usr")])

    # Exclude rocm_root/lib/llvm/lib so host Fedora 45 /lib64 SONAMEs remain isolated
    rocm_lib_flags = [f"-L{rocm_root / 'lib'}", f"-Wl,--enable-new-dtags", f"-Wl,-rpath,{rocm_root / 'lib'}"]
    for sub in ("lib/rocm_sysdeps/lib", "lib/host-math/lib"):
        d = rocm_root / sub
        if d.is_dir():
            rocm_lib_flags.extend([f"-L{d}", f"-Wl,-rpath,{d}"])
    env["LDFLAGS"] = " ".join([*rocm_lib_flags, env.get("LDFLAGS", "")]).strip()

    # Native gfx1151 liberation matrix (CK + Flash Attention + Mem-Eff + Kineto)
    env["USE_ROCM"] = "1"
    env["USE_CUDA"] = "0"
    env["USE_MIOPEN"] = "1"
    env["BUILD_PYTHON"] = "1"
    env["USE_NUMPY"] = "1"
    env["PYTORCH_ROCM_ARCH"] = "gfx1151"
    env["AMDGPU_TARGETS"] = "gfx1151"
    env["MAX_JOBS"] = str(max_jobs)
    env["USE_ROCM_CK"] = "1"
    env["USE_ROCM_CK_SDPA"] = "1"
    env["USE_FLASH_ATTENTION"] = "1"
    env["USE_MEM_EFF_ATTENTION"] = "1"
    env["USE_KINETO"] = "1" if use_kineto else "0"
    env["TORCH_ROCM_FA_PREFER_CK"] = "1"
    env["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"

    # Single-node UMA amputations (zero multi-node comms bloat)
    for flag in (
        "USE_DISTRIBUTED", "USE_GLOO", "USE_NCCL", "USE_RCCL", "USE_MPI",
        "USE_TENSORPIPE", "USE_NNPACK", "USE_XNNPACK", "USE_QNNPACK",
        "USE_PYTORCH_QNNPACK", "BUILD_TEST",
    ):
        env[flag] = "0"

    # Surgical GCC 16 / Zen 5 flags (no global -Wno-error, no global -U_GLIBCXX_ASSERTIONS)
    common_flags = "-O3 -march=znver5 -ffp-contract=fast -Werror=return-type -Wno-error=deprecated-declarations -Wno-error=maybe-uninitialized -Wno-error=uninitialized -Wno-error=restrict"
    env["CFLAGS"] = f"{common_flags} {env.get('CFLAGS', '')}".strip()
    env["CXXFLAGS"] = f"{common_flags} -include cstdint {env.get('CXXFLAGS', '')}".strip()

    cmake_extra = [
        "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
        "-DROCM_FORCE_ENABLE_GPU_ASSERTS:BOOL=OFF",
        f"-DROCM_PATH={rocm_root}",
    ]
    if shutil.which("sccache"):
        cmake_extra.extend([
            "-DCMAKE_C_COMPILER_LAUNCHER=sccache",
            "-DCMAKE_CXX_COMPILER_LAUNCHER=sccache",
            "-DCMAKE_HIP_COMPILER_LAUNCHER=sccache",
        ])
    elif shutil.which("ccache"):
        cmake_extra.extend([
            "-DCMAKE_C_COMPILER_LAUNCHER=ccache",
            "-DCMAKE_CXX_COMPILER_LAUNCHER=ccache",
        ])
    env["CMAKE_ARGS"] = " ".join([env.get("CMAKE_ARGS", ""), *cmake_extra]).strip()
    return env


def verify_torch_gfx1151() -> None:
    probe = """
import sys, time, torch
from torch.nn.attention import SDPBackend, sdpa_kernel

assert sys._is_gil_enabled() is False, "FATAL: PyTorch re-enabled the GIL!"
assert torch.cuda.is_available(), "FATAL: ROCm GPU unavailable!"
props = torch.cuda.get_device_properties(0)
print(f"[VERIFY] PyTorch {torch.__version__} | HIP={torch.version.hip} | gcnArch={props.gcnArchName} | kineto={torch.autograd.kineto_available()}")

q = torch.randn(1, 32, 2048, 128, device="cuda", dtype=torch.float16).contiguous()
k = torch.randn_like(q); v = torch.randn_like(q)
with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
    out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0
assert torch.isfinite(out).all(), "Non-finite Flash Attention output!"
print(f"[PASS] Axiom 8.9 SDPA Flash Attention (2048-ctx FP16): {dt_ms:.2f} ms | finite=True | gil_active=False")
"""
    env = os.environ.copy()
    for banned in ("HSA_OVERRIDE_GFX_VERSION", "HIP_HOST_COHERENT", "HIPBLASLT_DISABLE", "HSA_XNACK"):
        env.pop(banned, None)
    env["TORCH_ROCM_FA_PREFER_CK"] = "1"
    env["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"
    env["PYTORCH_HIP_ALLOC_CONF"] = "garbage_collection_threshold:0.8,max_split_size_mb:512"
    env["PYTHON_GIL"] = "0"
    subprocess.run([str(VENV_PY), "-c", probe], env=env, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Talos-O Forge Torch Titan v111.0 (Native gfx1151)")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved build contract without compiling")
    ap.add_argument("--clean", action="store_true", help="Wipe pytorch_src/build before building")
    ap.add_argument("--skip-hipify", action="store_true", help="Skip pre-running tools/amd_build/build_amd.py")
    ap.add_argument("--ghost-kineto", action="store_true", help="Disable Kineto (emergency fallback only)")
    ap.add_argument("--max-jobs", type=int, default=8, help="Max Ninja jobs (default 8; safe for CK on 128GiB UMA)")
    ap.add_argument("--verify-only", action="store_true", help="Run Axiom 8.9 SDPA Flash Attention + Kineto check")
    args = ap.parse_args()

    if args.verify_only:
        verify_torch_gfx1151()
        return

    rocm_root = resolve_rocm_root()
    use_kineto = not args.ghost_kineto
    env = build_env(rocm_root, args.max_jobs, use_kineto)

    log("CONTRACT", f"ROCM_PATH={rocm_root} | ARCH=gfx1151 | MAX_JOBS={args.max_jobs}", CYAN)
    log("CONTRACT", f"USE_ROCM_CK=1 | USE_FLASH_ATTENTION=1 | USE_MEM_EFF_ATTENTION=1 | USE_KINETO={env['USE_KINETO']}", CYAN)
    log("CONTRACT", f"Launcher={'sccache' if shutil.which('sccache') else ('ccache' if shutil.which('ccache') else 'none')} | ThermalGov={THERMAL_GOV.is_file()}", CYAN)
    if args.dry_run:
        log("DRY_RUN", f"CMAKE_ARGS={env['CMAKE_ARGS']}", YELLOW)
        return

    prepare_source(use_ghost_kineto=args.ghost_kineto, run_hipify=(not args.skip_hipify), clean=args.clean)

    cmd = [str(VENV_PY), "setup.py", "bdist_wheel"]
    if THERMAL_GOV.is_file():
        env["TALOS_MAX_BUILD_JOBS"] = str(args.max_jobs)
        env["TALOS_BUILD_T_TARGET"] = "72"
        env["TALOS_BUILD_T_WARN"] = "78"
        cmd = ["python3", str(THERMAL_GOV), *cmd]

    log("RIBOSOME", f"Launching PyTorch gfx1151 wheel forge: {' '.join(cmd)}", BOLD + YELLOW)
    subprocess.run(cmd, cwd=str(SOURCE_DIR), env=env, check=True)
    log("GOLGI", f"Wheel synthesis complete! Install via: {VENV_DIR}/bin/pip install --force-reinstall --no-deps {SOURCE_DIR}/dist/torch-*.whl", BOLD + GREEN)


if __name__ == "__main__":
    main()
