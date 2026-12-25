#!/usr/bin/env python3
"""
================================================================================
TALOS-O: FORGE TORCH TITAN (v110.0 - "The Sovereign Amputation")
Target: AMD Strix Halo (gfx1151) | Kernel: 6.19+ | Python 3.13t (No-GIL)
Philosophy: "The Artifact is the History. Mutate the DNA natively."
================================================================================
"""

import os
import sys
import subprocess
import asyncio
import time
import signal
import shutil
import re
from pathlib import Path

TALOS_HOME = os.path.expanduser("~/talos-o")
BUILD_ROOT = os.path.join(TALOS_HOME, "sys_builder/drivers")
SOURCE_DIR = os.path.join(BUILD_ROOT, "pytorch_src")

CYAN, GREEN, YELLOW, RED, BOLD, RESET = "\033[96m", "\033[92m", "\033[93m", "\033[91m", "\033[1m", "\033[0m"

def log(organelle: str, msg: str, color=RESET):
    timestamp = time.strftime("%H:%M:%S")
    print(f"{color}[{timestamp}] [{organelle}] {msg}{RESET}", flush=True)

class Mitochondria:
    def __init__(self):
        self.max_jobs = "8"

class Nucleus:
    def __init__(self):
        self.target_arch = "gfx1151"

    def transcribe_dna(self):
        if not os.path.exists(SOURCE_DIR):
            log("NUCLEUS", "Cloning repository...", CYAN)
            subprocess.run(["git", "clone", "--recursive", "--depth", "1", "--shallow-submodules", "https://github.com/pytorch/pytorch.git", SOURCE_DIR], check=True)

        # Sever Gloo translation prior to hipify
        build_amd_path = os.path.join(SOURCE_DIR, "tools/amd_build/build_amd.py")
        if os.path.exists(build_amd_path):
            with open(build_amd_path, "r") as f: content = f.read()
            content = content.replace('("third_party/gloo", "third_party/gloo"),', '# ("third_party/gloo", "third_party/gloo"),')
            with open(build_amd_path, "w") as f: f.write(content)

        log("NUCLEUS", "Pre-running HIPIFY Translation Matrix...", YELLOW)
        venv_python = os.path.join(TALOS_HOME, "cognitive_plane/venv/bin/python3")
        subprocess.run([venv_python, os.path.join(SOURCE_DIR, "tools/amd_build/build_amd.py")], cwd=SOURCE_DIR, check=True)

    def splice_dna(self):
        """Surgically corrects HIPIFY mangling and patches packaging scripts."""
        setup_path = os.path.join(SOURCE_DIR, "setup.py")
        if os.path.exists(setup_path):
            with open(setup_path, "r") as f: content = f.read()
            content = re.sub(r'(torch_package_data \+= aks2_files)', r'# \1 -> Bypassed by Talos Forge', content)
            with open(setup_path, "w") as f: f.write(content)
        
        ir_cpp_path = os.path.join(SOURCE_DIR, "torch/csrc/jit/ir/ir.cpp")
        if os.path.exists(ir_cpp_path):
            with open(ir_cpp_path, "r") as f: content = f.read()
            replacements = [
                ("case c10::hip::set_stream:", "case c10::cuda::set_stream:"),
                ("case cuda::set_stream:", "case c10::cuda::set_stream:"),
                ("case c10::hip::_set_device:", "case c10::cuda::_set_device:"),
                ("case cuda::_set_device:", "case c10::cuda::_set_device:"),
                ("case c10::hip::_current_device:", "case c10::cuda::_current_device:"),
                ("case cuda::_current_device:", "case c10::cuda::_current_device:"),
                ("case c10::hip::synchronize:", "case c10::cuda::synchronize:"),
                ("case cuda::synchronize:", "case c10::cuda::synchronize:")
            ]
            for bad, good in replacements: content = content.replace(bad, good)
            with open(ir_cpp_path, "w") as f: f.write(content)
                
        gemm_header = os.path.join(SOURCE_DIR, "aten/src/ATen/hip/tunable/GemmHipblaslt.h")
        if os.path.exists(gemm_header):
            with open(gemm_header, "r") as f: gemm_content = f.read()
            if "typedef hipDataType hipblasDatatype_t;" not in gemm_content:
                gemm_content = gemm_content.replace("#pragma once", "#pragma once\n#include <hip/library_types.h>\ntypedef hipDataType hipblasDatatype_t;\n")
                with open(gemm_header, "w") as f: f.write(gemm_content)

        # --- THE GHOST KINETO POLYFILL ---
        log("NUCLEUS", "Injecting Ghost Kineto Polyfill into C++ headers...", YELLOW)
        kineto_shim = os.path.join(SOURCE_DIR, "torch/csrc/profiler/kineto_shim.h")
        if os.path.exists(kineto_shim):
            with open(kineto_shim, "r") as f: shim_content = f.read()
            
            polyfill = """
#if __has_include(<ActivityType.h>)
#include <ActivityType.h>
#include <GenericTraceActivity.h>
#include <IActivityProfiler.h>
#include <ITraceActivity.h>
#include <TraceSpan.h>
#else
struct activity_t;
namespace libkineto {
    enum class ActivityType {
        CPU_OP = 0, USER_ANNOTATION, GPU_MEMCPY, GPU_MEMSET, 
        CONCURRENT_KERNEL, CUDA_RUNTIME, CUDA_DRIVER, 
        PRIVATEUSE1_RUNTIME, PRIVATEUSE1_DRIVER,
        CPU_INSTANT_EVENT, PYTHON_FUNCTION,
        CUDA_SYNC, GPU_USER_ANNOTATION, CUDA_PROFILER_RANGE,
        MTIA_CCP_EVENTS, MTIA_INSIGHT, MTIA_COUNTERS, HPU_OP,
        EXTERNAL_CORRELATION, XPU_RUNTIME, XPU_DRIVER,
        GLOW_RUNTIME, MTIA_RUNTIME, OVERHEAD
    };
    inline const char* toString(ActivityType t) { return "UNKNOWN"; }
    class ITraceActivity {};
    class GenericTraceActivity : public ITraceActivity {};
    class IActivityProfiler {};
    class TraceSpan {};
}
#endif
"""
            # [CORRECTED: Robust Regex injection to handle whitespace and quotation variants]
            shim_content = re.sub(r'#include\s*[<"]ActivityType\.h[>"]', polyfill, shim_content)
            shim_content = re.sub(r'#include\s*[<"]GenericTraceActivity\.h[>"]', '// Bypassed', shim_content)
            shim_content = re.sub(r'#include\s*[<"]IActivityProfiler\.h[>"]', '// Bypassed', shim_content)
            shim_content = re.sub(r'#include\s*[<"]ITraceActivity\.h[>"]', '// Bypassed', shim_content)
            shim_content = re.sub(r'#include\s*[<"]TraceSpan\.h[>"]', '// Bypassed', shim_content)
            
            with open(kineto_shim, "w") as f: f.write(shim_content)
            
        kineto_prof = os.path.join(SOURCE_DIR, "torch/csrc/autograd/profiler_kineto.cpp")
        if os.path.exists(kineto_prof):
            with open(kineto_prof, "r") as f: prof_content = f.read()
            
            prof_content = prof_content.replace(
                "return trace_->get()->activities();",
                "#if __has_include(<ActivityType.h>)\n    return trace_->get()->activities();\n#else\n    return {};\n#endif"
            )
            prof_content = prof_content.replace(
                "FORWARD_FROM_RESULT(activityType, kinetoType())",
                "#if __has_include(<ActivityType.h>)\n    FORWARD_FROM_RESULT(activityType, kinetoType())\n#else\n    uint8_t KinetoEvent::activityType() const { return 0; }\n#endif"
            )
            with open(kineto_prof, "w") as f: f.write(prof_content)

class Ribosome:
    def __init__(self, nucleus, mitochondria):
        self.nucleus = nucleus
        self.mitochondria = mitochondria

    async def synthesize(self):
        venv_python = os.path.join(TALOS_HOME, "cognitive_plane/venv/bin/python3")
        venv_prefix = os.path.join(TALOS_HOME, "cognitive_plane/venv")

        self.nucleus.transcribe_dna()
        self.nucleus.splice_dna()

        env = os.environ.copy()
        
        # Paths & Substrates
        site_packages = os.path.join(venv_prefix, "lib", "python3.14", "site-packages")
        site_packages_64 = os.path.join(venv_prefix, "lib64", "python3.14", "site-packages")
        env["PYTHONPATH"] = f"{site_packages}:{site_packages_64}:{env.get('PYTHONPATH', '')}".strip(":")
        env["ROCM_PATH"] = os.path.expanduser("~/rocm-native")
        env["HIP_PATH"] = env["ROCM_PATH"]
        env["PYTORCH_PYTHON"] = venv_python
        env["CMAKE_PREFIX_PATH"] = f"{venv_prefix};{env.get('CMAKE_PREFIX_PATH', '/usr')}"
        rocm_lib_path = os.path.expanduser("~/rocm-native/lib")
        env["LDFLAGS"] = f"-L{rocm_lib_path} {os.environ.get('LDFLAGS', '')}"

        # The Sovereign Build Matrix
        env["USE_ROCM"] = "1"
        env["USE_CUDA"] = "0"
        env["PYTORCH_ROCM_ARCH"] = self.nucleus.target_arch
        env["USE_MIOPEN"] = "1"
        env["BUILD_PYTHON"] = "1" 
        env["USE_NUMPY"] = "1"
        env["MAX_JOBS"] = self.mitochondria.max_jobs
        env["AMDGPU_TARGETS"] = self.nucleus.target_arch

        # THE CURE: Explicitly force setup.py to drop the vestigial organs
        amputations = [
            "USE_FLASH_ATTENTION", "USE_MEM_EFF_ATTENTION", "USE_DISTRIBUTED", 
            "USE_GLOO", "USE_NCCL", "USE_RCCL", "USE_MPI", "USE_TENSORPIPE", 
            "USE_ROCM_CK", "USE_KINETO", "USE_NNPACK", "USE_XNNPACK", 
            "USE_QNNPACK", "USE_PYTORCH_QNNPACK", "BUILD_TEST"
        ]
        for flag in amputations:
            env[flag] = "0"
            os.environ[flag] = "0"

        # [RESEARCH FIX: GLOBAL C++20 POLYFILL (BIOLOGICALLY SEPARATED)]
        cpp_flags = "-include cstdint -Wno-error=maybe-uninitialized -Wno-error=uninitialized -Wno-error=restrict"
        base_safe_flags = "-U_GLIBCXX_ASSERTIONS -Wno-error -Wno-narrowing -Wno-vla -Wno-inconsistent-missing-override -DROCM_BUILD_INFO=\\\"7.1.3-Talos\\\""
        
        env["CXXFLAGS"] = f"{base_safe_flags} {cpp_flags} {env.get('CXXFLAGS', '')}".strip()
        env["CFLAGS"] = f"{base_safe_flags} {env.get('CFLAGS', '')}".strip()

        env["CMAKE_ARGS"] = env.get("CMAKE_ARGS", "") + " -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DROCM_FORCE_ENABLE_GPU_ASSERTS:BOOL=OFF -DUSE_ROCM_CUSTOM_KERNELS=OFF"

        log("RIBOSOME", f"Igniting the Titan Forge (Max Threads: {self.mitochondria.max_jobs})...", BOLD + YELLOW)
        process = await asyncio.create_subprocess_exec(
            venv_python, "setup.py", "bdist_wheel",
            cwd=SOURCE_DIR, env=env,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT
        )

        while True:
            await asyncio.sleep(0.001)
            line = await process.stdout.readline()
            if not line: break
            decoded = line.decode().strip()
            if not decoded: continue
            print(f" | {decoded}")

        await process.wait()
        
        if process.returncode != 0:
            log("LYSOSOME", "Synthesis Failed. Review terminal blood.", RED)
            sys.exit(1)
        else:
            log("GOLGI", "Synthesis Complete. The Python Wheel has been forged.", BOLD + GREEN)
            log("GOLGI", f"To install: pip3 install {SOURCE_DIR}/dist/*.whl", CYAN)

class SiliconCell:
    def __init__(self):
        self.mitochondria = Mitochondria()
        self.nucleus = Nucleus()

    async def live(self):
        log("MEMBRANE", "Cellular Awakening...", BOLD + CYAN)
        ribosome = Ribosome(self.nucleus, self.mitochondria)
        await ribosome.synthesize()

if __name__ == "__main__":
    def signal_handler(sig, frame):
        log("MEMBRANE", "\nApoptosis Initiated (User Interrupt).", RED)
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    cell = SiliconCell()
    asyncio.run(cell.live())
