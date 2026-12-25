import os
import sys
import shutil
import stat

# [FIX: THE SAFE OUROBOROS PATH CORRECTION]
CUSTOM_LIB_PATH = "/home/croudabush/rocm-native/lib:/home/croudabush/rocm-native/lib64"
current_ld_path = os.environ.get("LD_LIBRARY_PATH", "")
if "/home/croudabush/rocm-native/lib" not in current_ld_path:
    new_ld_path = f"{CUSTOM_LIB_PATH}:{current_ld_path}" if current_ld_path else CUSTOM_LIB_PATH
    os.environ["LD_LIBRARY_PATH"] = new_ld_path
    os.execve(sys.executable, [sys.executable] + sys.argv, os.environ)

rocm_lib = "/home/croudabush/rocm-native/lib"
rocm_include = f"{rocm_lib}/../include"

# [THE ULTIMATE POLYFILL GENERATOR]
# Must be generated BEFORE PyTorch imports.
polyfill_path = os.path.abspath("talos_polyfill.h")
with open(polyfill_path, "w") as f:
    f.write("""#ifndef TALOS_POLYFILL_H
#define TALOS_POLYFILL_H
#include <math.h>

/* [FIX: TOPOLOGICAL HARDWARE MAPPING] */
/* Explicitly mark functions for dual CPU/GPU compilation natively */
#define TALOS_HD __attribute__((host)) __attribute__((device))

typedef _Float16 __attribute__((ext_vector_type(2))) _talos_Float16_2;

TALOS_HD static inline float _talos_exp10(float x) { return exp10f(x); }
TALOS_HD static inline double _talos_exp10(double x) { return exp10(x); }
TALOS_HD static inline _Float16 _talos_exp10(_Float16 x) { return (_Float16)exp10f((float)x); }
TALOS_HD static inline _talos_Float16_2 _talos_exp10(_talos_Float16_2 x) { 
    return _talos_Float16_2{ (_Float16)exp10f((float)x[0]), (_Float16)exp10f((float)x[1]) }; 
}

#ifdef __builtin_elementwise_exp10
#undef __builtin_elementwise_exp10
#endif
#define __builtin_elementwise_exp10(x) _talos_exp10(x)

#endif
""")

# [FIX: EXPLICIT POLYFILL INJECTION]
# We reject black-box shell wrappers. PyTorch's Ninja build strips environment variable hijacks.
# We explicitly bind the polyfill to the compilation flags to enforce Substrate Reality.

# NOW we import PyTorch safely
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# [AXIOM 1: THE SUBSTRATE REALITY]
if os.path.exists('talos_core.cpp'):
    shutil.move('talos_core.cpp', 'talos_core.cu')

hipcc_flags = [
    '-O3', 
    '-D_GLIBCXX_USE_CXX11_ABI=1', 
    '-D__AMDGCN_WAVEFRONT_SIZE=32',
    f'-I{rocm_include}',
    '-include', polyfill_path  # Force inclusion at the compiler boundary
]

setup(
    name='talos_core',
    ext_modules=[
        CUDAExtension(
            name='talos_core',
            sources=['talos_core.cu'],
            extra_compile_args={
                'cxx': hipcc_flags,
                'nvcc': hipcc_flags
            }
        )
    ],
    cmdclass={'build_ext': BuildExtension}
)
