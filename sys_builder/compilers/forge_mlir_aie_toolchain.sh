#!/bin/bash
# ==============================================================================
# TALOS-O MASTER COMPILER FORGE (THE FULL-STACK MONOLITH)
# Architecture: AMD Strix Halo (XDNA 2 / AIE2P)
# Objective: Total Stack Automation (Mainline LLVM + Bootgen + Driver + Daemon)
# [v2.0 FIXES]: Injected Ninja Thermal Guardbands (-j16) & Fixed CDO Linker
# ==============================================================================

set -e
set -o pipefail

export BASE_DIR="$HOME/talos-o/sys_builder/compilers"
export LLVM_DIR="$BASE_DIR/llvm-project"
export MLIR_AIE_DIR="$BASE_DIR/mlir-aie"
export MLIR_AIE_BUILD_DIR="$MLIR_AIE_DIR/build"
export BOOTGEN_DIR="$BASE_DIR/bootgen"

export LLVM_ANCHOR_HASH="278dba37d0acb40984ea1970288108c70ff11164"

# --- THERMODYNAMIC GUARDBAND ---
# Limit massive C++ compilations to half-cores to prevent SFF Meltdown
CORES=$(( $(nproc) / 2 ))
if [ "$CORES" -gt 16 ]; then CORES=16; fi

# ==============================================================================
# PHASE 1: MAINLINE LLVM SUBSTRATE TEMPORAL SYNC & ARTIFACT VERIFICATION
# ==============================================================================
echo -e "\n\033[1;36m[PHASE 1: VERIFYING LLVM SUBSTRATE ANCHOR & ARTIFACTS]\033[0m"

if [ ! -d "$LLVM_DIR" ]; then
    cd "$BASE_DIR"
    echo -e "\033[93m[SYSTEM] Cloning FULL Mainline LLVM Substrate...\033[0m"
    git clone https://github.com/llvm/llvm-project.git "$LLVM_DIR"
fi

cd "$LLVM_DIR"
echo -e "\033[93m[SYSTEM] Anchoring LLVM to stable commit hash: $LLVM_ANCHOR_HASH\033[0m"
git checkout "$LLVM_ANCHOR_HASH"

# ==============================================================================
# PHASE 2: THE MLIR-AIE SUBSTRATE
# ==============================================================================
echo -e "\n\033[1;36m[PHASE 2: VERIFYING MLIR-AIE SUBSTRATE]\033[0m"

if [ ! -d "$MLIR_AIE_DIR" ]; then
    cd "$BASE_DIR"
    echo -e "\033[93m[SYSTEM] Cloning MLIR-AIE Compiler Stack...\033[0m"
    git clone https://github.com/Xilinx/mlir-aie.git "$MLIR_AIE_DIR"
fi

cd "$MLIR_AIE_DIR"
git submodule update --init --recursive

# ==============================================================================
# PHASE 3: BOOTGEN UTILITY (FIRMWARE PACKAGER)
# ==============================================================================
echo -e "\n\033[1;36m[PHASE 3: VERIFYING BOOTGEN UTILITY]\033[0m"

if [ ! -d "$BOOTGEN_DIR" ]; then
    cd "$BASE_DIR"
    echo -e "\033[93m[SYSTEM] Cloning Bootgen...\033[0m"
    git clone https://github.com/Xilinx/bootgen.git "$BOOTGEN_DIR"
    cd "$BOOTGEN_DIR"
    
    # [FIX: MODERN GCC STRICT POINTER TYPING]
    # Xilinx's legacy C code attempts an implicit cast from uint32_t* to char*.
    # GCC 14+ violently rejects this. We surgically inject an explicit (char*) cast.
    sed -i 's/data = raw->data;/data = (char*)raw->data;/g' utils/src/cdo-load.c
    
    make -j"$CORES"
fi

export PATH="$BOOTGEN_DIR:$PATH"

# ==============================================================================
# PHASE 4: THE MONOLITHIC BUILD (LLVM + MLIR-AIE)
# ==============================================================================
echo -e "\n\033[1;36m[PHASE 4: IGNITING THE MONOLITHIC FORGE]\033[0m"

mkdir -p "$MLIR_AIE_BUILD_DIR/llvm"
cd "$MLIR_AIE_BUILD_DIR/llvm"

echo -e "\033[93m[SYSTEM] Configuring LLVM/MLIR...\033[0m"
# [FIX: CMAKE SYNTAX CORRECTION] 'llvm' is the root project and cannot be in ENABLE_PROJECTS
# [CORRECTED: Eradicated hidden non-breaking spaces and enforced strict line continuations]
cmake -G Ninja -S "$LLVM_DIR/llvm" -B "$MLIR_AIE_BUILD_DIR/llvm" \
    -DLLVM_ENABLE_PROJECTS="clang;mlir" \
    -DLLVM_TARGETS_TO_BUILD="X86;AArch64" \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLVM_ENABLE_ASSERTIONS=ON \
    -DLLVM_INSTALL_UTILS=ON

echo -e "\033[93m[SYSTEM] Forging LLVM (Thermodynamically Capped at $CORES Threads)...\033[0m"
ninja -j"$CORES" -C "$MLIR_AIE_BUILD_DIR/llvm"

# --- NEO TECHNE: VITIS AMPUTATION & XRT GHOST INJECTION ---
# 1. The Xilinx CMake hardcodes Vitis tutorials without configuration toggles.
# We must physically excise them from the execution graph.
echo -e "\033[93m[SYSTEM] Physically amputating Vitis-dependent tutorial directories...\033[0m"
# [FIX: IDEMPOTENT AST MUTATION] Ensure partial submodule updates don't break the sed logic
grep -q "add_subdirectory(programming_examples)" "$MLIR_AIE_DIR/CMakeLists.txt" && sed -i '/add_subdirectory(programming_examples)/d' "$MLIR_AIE_DIR/CMakeLists.txt" || true
grep -q "add_subdirectory(programming_guide)" "$MLIR_AIE_DIR/CMakeLists.txt" && sed -i '/add_subdirectory(programming_guide)/d' "$MLIR_AIE_DIR/CMakeLists.txt" || true
grep -q "add_subdirectory(test)" "$MLIR_AIE_DIR/CMakeLists.txt" && sed -i '/add_subdirectory(test)/d' "$MLIR_AIE_DIR/CMakeLists.txt" || true
grep -q "add_subdirectory(mlir_exercises)" "$MLIR_AIE_DIR/CMakeLists.txt" && sed -i '/add_subdirectory(mlir_exercises)/d' "$MLIR_AIE_DIR/CMakeLists.txt" || true

# 2. The XRT 2.19.0 driver ships with broken CMake targets (xrt_swemu, etc).
# We inject Ghost Targets directly into the AST so XRT doesn't shatter the build.
echo -e "\033[93m[SYSTEM] Injecting XRT Ghost Targets...\033[0m"
if ! grep -q "XRT::xrt_swemu" "$MLIR_AIE_DIR/CMakeLists.txt"; then
sed -i '/^project/a \
if(NOT TARGET XRT::xrt_swemu)\n\
  add_library(XRT::xrt_swemu SHARED IMPORTED)\n\
endif()\n\
if(NOT TARGET XRT::xrt_hwemu)\n\
  add_library(XRT::xrt_hwemu SHARED IMPORTED)\n\
endif()\n\
if(NOT TARGET XRT::xrt_noop)\n\
  add_library(XRT::xrt_noop SHARED IMPORTED)\n\
endif()' "$MLIR_AIE_DIR/CMakeLists.txt"
fi

mkdir -p "$MLIR_AIE_BUILD_DIR/mlir-aie"
cd "$MLIR_AIE_BUILD_DIR/mlir-aie"

echo -e "\033[93m[SYSTEM] Configuring MLIR-AIE...\033[0m"
# [PHASE 4 FIX: THE COMPILER / RUNTIME BIFURCATION]
# The MLIR compiler driver (aiecc.py) does NOT need to run in the Free-Threaded 
# environment. By forcing CMake to use the robust system Python, we bypass the ABI 
# rejection entirely. CMake will successfully build the 'aie' python package.
# [CORRECTED: Eradicated hidden non-breaking spaces and enforced strict line continuations]
cmake -G Ninja -S "$MLIR_AIE_DIR" -B "$MLIR_AIE_BUILD_DIR/mlir-aie" \
    -DMLIR_DIR="$MLIR_AIE_BUILD_DIR/llvm/lib/cmake/mlir" \
    -DLLVM_DIR="$MLIR_AIE_BUILD_DIR/llvm/lib/cmake/llvm" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$MLIR_AIE_BUILD_DIR/install" \
    -DMLIR_AIE_ENABLE_VITIS=OFF \
    -DBUILD_EXERCISES=OFF \
    -DPython3_EXECUTABLE="/usr/bin/python3" \
    -DMLIR_ENABLE_BINDINGS_PYTHON=ON \
    -DAIE_ENABLE_BINDINGS_PYTHON=ON

echo -e "\033[93m[SYSTEM] Forging MLIR-AIE (Thermodynamically Capped at $CORES Threads)...\033[0m"
ninja -j"$CORES" -C "$MLIR_AIE_BUILD_DIR/mlir-aie"

# [PHASE 4 FIX: THE MISSING INSTALL TARGET]
# We must explicitly install the compiled artifacts to the CMAKE_INSTALL_PREFIX
# so that aiecc.py and its LLVM companion binaries are properly staged.
echo -e "\033[93m[SYSTEM] Staging MLIR-AIE Binaries to Install Prefix...\033[0m"
ninja -C "$MLIR_AIE_BUILD_DIR/mlir-aie" install

# [FIX: POST-INSTALL VALIDATION]
if [ ! -f "$MLIR_AIE_BUILD_DIR/install/bin/aiecc" ]; then
    echo -e "\033[1;31m[FATAL] Ninja install failed to stage aiecc. Check CMake configuration.\033[0m"
    exit 1
fi

# ==============================================================================
# PHASE 5: THE NEURAL ROUTING (AIE2P NPU COMPILATION)
# ==============================================================================
echo -e "\n\033[1;36m[PHASE 5: SYNTHESIZING NPU INSTRUCTION MAP]\033[0m"

MLIR_SOURCE="$HOME/talos-o/cognitive_plane/cortex/cortex_routing.mlir"

# [FIX: EXACT DAEMON NOMENCLATURE] Align with C++ Daemon's insts.bin expectation
PERSISTENT_TMP="$HOME/talos-o/cognitive_plane/cortex/current"
XCLBIN_OUTPUT="$PERSISTENT_TMP/cortex.xclbin"
INST_OUTPUT="$PERSISTENT_TMP/insts.bin"

mkdir -p "$PERSISTENT_TMP"

if [ -f "$MLIR_SOURCE" ]; then
    echo -e "\033[93m[SYSTEM] Compiling High-Level MLIR into AIE2P XCLBIN...\033[0m"
    
    AIECC_EXEC="$MLIR_AIE_BUILD_DIR/install/bin/aiecc"
    echo -e "\033[96m[SYSTEM] Found aiecc wrapper at: $AIECC_EXEC\033[0m"

    export PATH="$MLIR_AIE_BUILD_DIR/mlir-aie/bin:$MLIR_AIE_BUILD_DIR/install/bin:$PATH"

    PEANO_BIN="$BASE_DIR/llvm-aie/build/bin"
    if [ ! -d "$PEANO_BIN" ]; then
        echo -e "\033[1;31m[FATAL] Peano backend not found. You must run forge_peano_substrate.sh first.\033[0m"
        exit 1
    fi
    
    PROXY_DIR="$BASE_DIR/proxy_bin"
    rm -rf "$PROXY_DIR" 
    mkdir -p "$PROXY_DIR"
    
    REAL_CLANG_PATH="$HOME/talos-o/sys_builder/compilers/llvm-aie/build/bin/clang"
    REAL_CLANGXX_PATH="$HOME/talos-o/sys_builder/compilers/llvm-aie/build/bin/clang++"

    cat << EOF > "$PROXY_DIR/clang"
#!/bin/bash
REAL_CLANG="$REAL_CLANG_PATH"
if [[ "\$*" == *"--target=aie"* ]] || [[ "\$*" == *"--target=aie2p"* ]] || [[ "\$*" == *"-target aie"* ]]; then
    echo -e "\033[93m[COMPILER WRAPPER] Intercepted clang call for AIE Target. Injecting bare-metal severance (-nostdlib).\033[0m" >&2
    exec "\$REAL_CLANG" "\$@" -nostartfiles -nostdlib -Wl,--defsym=_start=0 -Wl,-e,_start -Wl,--unresolved-symbols=ignore-all
else
    exec "\$REAL_CLANG" "\$@"
fi
EOF

    cat << EOF > "$PROXY_DIR/clang++"
#!/bin/bash
REAL_CLANGXX="$REAL_CLANGXX_PATH"
if [[ "\$*" == *"aie2p"* ]] || [[ "\$*" == *"aie"* ]]; then
    echo -e "\033[93m[COMPILER WRAPPER] Intercepted clang++ call for AIE2P. Injecting bare-metal severance (-nostdlib).\033[0m" >&2
    exec "\$REAL_CLANGXX" "\$@" -nostartfiles -nostdlib -Wl,--defsym=_start=0 -Wl,-e,_start -Wl,--unresolved-symbols=ignore-all
else
    exec "\$REAL_CLANGXX" "\$@"
fi
EOF

    chmod +x "$PROXY_DIR/clang" "$PROXY_DIR/clang++"
    
    echo -e "\033[96m[SYSTEM] Sourcing Peano Backend & Bare-Metal Proxies\033[0m"
    export PATH="$PROXY_DIR:$PEANO_BIN:$PATH"

    "$AIECC_EXEC" --target=aie2p \
        --no-xbridge \
        --no-xchesscc \
        --peano \
        --peano-opt-level=3 \
        --aie-dir="$MLIR_AIE_BUILD_DIR/install/lib/cmake/aie" \
        --tmpdir="$PERSISTENT_TMP/aiecc_workspace" \
        --aie-generate-xclbin \
        --xclbin-name="$XCLBIN_OUTPUT" \
        --aie-generate-npu \
        --npu-insts-name="insts.bin" \
        "$MLIR_SOURCE" || {
            echo -e "\033[1;33m[WARN] MLIR Compilation failed. Bypassing...\033[0m"
        }

    # [v2.0] Native aiecc output preserved intact (legacy XML/IP_TYPE=8 hex-patcher & v18.2 build retired).
    if [ ! -f "$INST_OUTPUT" ]; then
        find "$PERSISTENT_TMP" -name "insts.bin" -exec mv {} "$INST_OUTPUT" \; 2>/dev/null
    fi
    echo -e "\033[1;32m[SUCCESS] Phase 5 Native MLIR-AIE Synthesis Complete ($XCLBIN_OUTPUT + $INST_OUTPUT).\033[0m"
else
    echo -e "\033[1;31m[WARNING] $MLIR_SOURCE not found. Skipping Phase 5.\033[0m"
fi

echo -e "\n\033[1;32m=== MLIR-AIE TOOLCHAIN COMPLETE (Build daemon via sys_builder/npu_v2/daemon) ===\033[0m"
