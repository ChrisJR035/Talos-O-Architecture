#!/usr/bin/env python3
"""
TALOS-O: FORGE GRAMMATIKOS (v2.0 — Decoupled Self-Negotiating gfx1151 C++/HIP Driver)
Target: AMD Strix Halo (Radeon 8060S gfx1151, Zero XNACK, Zero gfx1100 Spoofing)

Architectural Rules (Neo Techne Axioms 1, 4, 6, 11):
- NEVER overwrites standalone sys_builder/drivers/talos_core.cpp.
- Dynamically resolves TheRock/ROCm hipcc, Python sysconfig (cpython-313t No-GIL),
  PyTorch CXX11 ABI, and canonical 256-byte TLS2 header (sys_builder/npu_v2/include).
- Emits DT_RUNPATH (--enable-new-dtags) covering ROCm lib/rocm_sysdeps/host-math while
  explicitly EXCLUDING lib/llvm/lib to protect Fedora 45 /lib64 SONAMEs.
- Enforces post-build readelf, ldd -r, and live GIL-disabled import verification gates.
"""

import argparse
import os
import re
import tempfile
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
TALOS_ROOT = Path(os.environ.get("TALOS_ROOT", SCRIPT_DIR.parents[1])).resolve()
CORTEX_DIR = TALOS_ROOT / "cognitive_plane/cortex"
NPU_INC_DIR = TALOS_ROOT / "sys_builder/npu_v2/include"
DEFAULT_CPP = SCRIPT_DIR / "talos_core.cpp"
DEFAULT_OUT = CORTEX_DIR / "talos_core.so"


def resolve_rocm_root() -> Path:
    candidates = []
    if os.environ.get("ROCM_PATH"):
        candidates.append(Path(os.environ["ROCM_PATH"]))
    candidates.extend([
        TALOS_ROOT / "sys_builder/therock_substrate/TheRock/build/dist/rocm",
        Path.home() / "rocm-native",
    ])
    for cand in candidates:
        resolved = cand.resolve()
        if (resolved / "bin/hipcc").is_file() and os.access(resolved / "bin/hipcc", os.X_OK):
            return resolved
    raise RuntimeError(
        "No sovereign TheRock/ROCm hipcc found. Checked ROCM_PATH, "
        "sys_builder/therock_substrate/TheRock/build/dist/rocm, and ~/rocm-native."
    )


def build_compile_cmd(cpp_path: Path, out_path: Path, rocm_root: Path, arch: str, std_ver: str) -> tuple[list[str], dict]:
    import torch

    hipcc = rocm_root / "bin/hipcc"
    hipcc_ver = subprocess.check_output([str(hipcc), "--version"], text=True).splitlines()[0].strip()

    is_nogil = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
    gil_flag = "-DPy_GIL_DISABLED=1" if is_nogil else "-UPy_GIL_DISABLED"
    cxx11_abi = 1 if torch._C._GLIBCXX_USE_CXX11_ABI else 0
    abi_flag = f"-D_GLIBCXX_USE_CXX11_ABI={cxx11_abi}"

    torch_dir = Path(torch.__path__[0]).resolve()
    torch_inc = torch_dir / "include"
    torch_api_inc = torch_inc / "torch/csrc/api/include"
    torch_lib = torch_dir / "lib"

    py_incs = [sysconfig.get_path("include"), sysconfig.get_path("platinclude")]
    inc_flags = []
    for inc in [*py_incs, str(torch_inc), str(torch_api_inc), str(NPU_INC_DIR), str(SCRIPT_DIR)]:
        if inc and Path(inc).is_dir() and f"-I{inc}" not in inc_flags:
            inc_flags.append(f"-I{inc}")

    llama_dir = SCRIPT_DIR / "llama_cpp"
    for extra_inc in (llama_dir / "include", llama_dir / "ggml/include", Path("/usr/include/libdrm")):
        if extra_inc.is_dir():
            inc_flags.append(f"-I{extra_inc}")

    # Strictly exclude rocm_root/lib/llvm/lib so Fedora 45 /lib64 libLLVM is never shadowed
    lib_dirs = [
        torch_lib,
        rocm_root / "lib",
        rocm_root / "lib64",
        rocm_root / "lib/rocm_sysdeps/lib",
        rocm_root / "lib/host-math/lib",
        llama_dir / "build/bin",
    ]
    valid_lib_dirs = []
    for d in lib_dirs:
        if d.is_dir() and str(d) not in valid_lib_dirs:
            valid_lib_dirs.append(str(d))

    torch_libs = ["-ltorch", "-ltorch_cpu", "-lc10"]
    for lib_name in ("libc10_hip.so", "libtorch_hip.so"):
        if (torch_lib / lib_name).exists():
            torch_libs.append(f"-l{lib_name[3:-3]}")

    cmd = [
        str(hipcc),
        "-O3",
        "-march=znver5",
        "-ffp-contract=fast",
        "-shared",
        "-fPIC",
        f"-std={std_ver}",
        "-Werror=return-type",
        gil_flag,
        abi_flag,
        "-D__HIP_PLATFORM_AMD__=1",
        f"--offload-arch={arch}",
        str(cpp_path),
        "-o",
        str(out_path),
        *inc_flags,
        "-Wl,--enable-new-dtags",
        "-Wl,--build-id=sha1",
    ]
    for d in valid_lib_dirs:
        cmd.append(f"-L{d}")
        cmd.append(f"-Wl,-rpath,{d}")
    cmd.extend([
        *torch_libs,
        "-lamdhip64",
        "-lhsa-runtime64",
        "-lrocsparse",
        "-lhipsparse",
        "-lrocblas",
        "-lhipblas",
        "-lrt",
    ])

    meta = {
        "python": sys.version.split()[0],
        "py_gil_disabled": is_nogil,
        "torch_version": torch.__version__,
        "torch_hip": torch.version.hip,
        "torch_cxx11_abi": cxx11_abi,
        "rocm_root": str(rocm_root),
        "hipcc_version": hipcc_ver,
        "arch": arch,
        "cpp_path": str(cpp_path),
        "out_path": str(out_path),
    }
    return cmd, meta


def verify_artifact(out_path: Path, rocm_root: Path) -> None:
    # 1. DT_RUNPATH & llvm/lib exclusion gate
    re_out = subprocess.check_output(["readelf", "-d", str(out_path)], text=True)
    if "RUNPATH" not in re_out:
        raise RuntimeError(f"Missing DT_RUNPATH in {out_path}")
    if "lib/llvm/lib" in re_out:
        raise RuntimeError(f"FORBIDDEN lib/llvm/lib leaked into RUNPATH of {out_path}!")

    # 2. ldd -r gate: reject ANY missing DSO or non-CPython undefined symbol
    # (Linux C-extensions resolve Py*/_Py* from the hosting python3.13t binary, verified eagerly in gate 3)
    ldd = subprocess.run(["ldd", "-r", str(out_path)], capture_output=True, text=True)
    bad = []
    for ln in (ldd.stdout + "\n" + ldd.stderr).splitlines():
        if "not found" in ln:
            bad.append(ln)
        elif "undefined symbol:" in ln:
            m = re.search(r"undefined symbol:\s+([^\s\t(]+)", ln)
            sym = m.group(1) if m else ""
            if not (sym.startswith("Py") or sym.startswith("_Py")):
                bad.append(ln)
    if bad:
        raise RuntimeError(f"ldd -r gate failed for {out_path}:\n" + "\n".join(bad[:20]))

    # 3. Live isolated Python RTLD_NOW import + No-GIL + ABI gate (eagerly resolves every symbol)
    probe = (
        "import os, sys; "
        "sys.setdlopenflags(os.RTLD_NOW | os.RTLD_LOCAL); "
        "sys.path.insert(0, sys.argv[1]); import talos_core; "
        "gil_on = getattr(sys, '_is_gil_enabled', lambda: True)(); "
        "print(f'[VERIFY] RTLD_NOW ok | status={talos_core.status()!r} | telem_size={talos_core.get_telemetry_size()}B | gil_active={gil_on}'); "
    )
    if sysconfig.get_config_var("Py_GIL_DISABLED"):
        probe += "assert gil_on is False, 'FATAL: talos_core re-enabled the GIL!'; "
    res = subprocess.run(
        [sys.executable, "-c", probe, str(out_path.parent)],
        capture_output=True, text=True, check=True,
    )
    print(res.stdout.strip())


def main() -> None:
    ap = argparse.ArgumentParser(description="Talos-O Forge Grammatikos v2.0 (Decoupled gfx1151 Builder)")
    ap.add_argument("--src", type=Path, default=DEFAULT_CPP, help="Path to talos_core.cpp")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output path for talos_core.so")
    ap.add_argument("--arch", default="gfx1151", help="Target AMDGPU arch (default: gfx1151, no :xnack+)")
    ap.add_argument("--std", default="c++20", help="C++ standard (default: c++20 for TLS2 atomic_ref & PyTorch 2.13)")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved ABI & compile command without building")
    args = ap.parse_args()

    if not args.src.is_file():
        raise SystemExit(f"[FATAL] Source file missing: {args.src}")
    if ":xnack+" in args.arch:
        raise SystemExit("[FATAL] Refusing :xnack+ on Strix Halo gfx1151 (no hardware XNACK replay).")

    rocm_root = resolve_rocm_root()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=".stage_grammatikos_", dir=str(args.out.parent)))
    staged_out = stage_dir / args.out.name
    try:
        cmd, meta = build_compile_cmd(args.src, staged_out, rocm_root, args.arch, args.std)

        print("[GRAMMATIKOS v2.0.1] Resolved Build Contract:")
        for k, v in meta.items():
            print(f"  {k:16s}: {v}")
        if str(meta["torch_hip"]) not in meta["hipcc_version"]:
            print(f"  [NOTICE] PyTorch HIP ({meta['torch_hip']}) != TheRock hipcc ({meta['hipcc_version']}); relying on ABI + RTLD_NOW gate.")

        if args.dry_run:
            print("  command         :", " ".join(cmd))
            return

        env = os.environ.copy()
        env.pop("HSA_OVERRIDE_GFX_VERSION", None)
        env.pop("HIP_HOST_COHERENT", None)
        env["ROCM_PATH"] = str(rocm_root)

        print(f"[FORGE] Compiling {args.src.name} -> {staged_out} ({args.arch})...")
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"[FATAL] NATIVE_COMPILATION_FRACTURE (rc={proc.returncode}):\n{proc.stderr}", file=sys.stderr)
            sys.exit(proc.returncode)

        if proc.stderr.strip():
            print("[WARN] Compiler diagnostics:\n" + proc.stderr.strip())

        # Axiom 8: Certify staged artifact BEFORE atomic promotion
        verify_artifact(staged_out, rocm_root)
        os.replace(staged_out, args.out)
        print(f"[SUCCESS] Verified native {args.arch} bridge promoted atomically: {args.out}")
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
