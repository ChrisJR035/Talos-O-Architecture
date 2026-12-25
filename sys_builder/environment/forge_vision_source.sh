#!/bin/bash
# =============================================================================
# TALOS-O: THE VISION FORGE v5.3 (Pure C++ / LibTorch Titan Alignment)
# ARCHITECTURE: AMD Strix Halo (gfx1151)
# FIXES: Injected FORCE_CUDA=1 and hwmon thermal targeting.
# =============================================================================
set -e
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
CYAN='\033[0;36m'
NC='\033[0m'

echo -e "${GREEN}=== FORGING VISUAL CORTEX (torchvision) v5.3: PURE C++ ===${NC}"

# 0. EPISTEMIC SOVEREIGNTY (Version Pinning)
# [FIX: ABSOLUTE PATHING] Prevent cloning to /root under sudo execution
SRC_DIR="/home/croudabush/talos-o/sys_builder/vision"
# [FIX: ABI COMPATIBILITY] Must track 'main' to link successfully against PyTorch nightly C++ ABI
VERSION_TAG="main"

if [ ! -d "$SRC_DIR" ]; then
    echo -e "${YELLOW}[0/3] Anchoring to Verified Release: $VERSION_TAG...${NC}"
    git clone --branch $VERSION_TAG https://github.com/pytorch/vision.git "$SRC_DIR" --depth 1
else
    echo -e "${YELLOW}[0/3] Sovereign Source detected. Cleaning...${NC}"
    cd "$SRC_DIR"
    rm -rf build/
    git clean -fdx
fi

# 1. ENVIRONMENT INHERITANCE
echo -e "${YELLOW}[1/3] Inheriting Neural Environment...${NC}"
# [FIX: ROCM SOVEREIGNTY] Point strictly to the custom native stack, not the host OS.
export ROCM_PATH="/home/croudabush/rocm-native"
export HIP_PATH="$ROCM_PATH"

if [ -d "$ROCM_PATH/lib/amdgcn/bitcode" ]; then
    export HIP_DEVICE_LIB_PATH="$ROCM_PATH/lib/amdgcn/bitcode"
else
    export HIP_DEVICE_LIB_PATH=$(find $ROCM_PATH -type d -name "bitcode" | grep "amdgcn" | head -n 1)
fi
echo -e "${GREEN}[DONE] Bitcode Targeted: $HIP_DEVICE_LIB_PATH${NC}"

# [FIX: BIOSPHERE PATHING] Explicitly define the No-GIL python and linker paths
VENV_PYTHON="/home/croudabush/talos-o/cognitive_plane/venv/bin/python3"
export LD_LIBRARY_PATH="$ROCM_PATH/lib:$ROCM_PATH/lib64:$LD_LIBRARY_PATH"

# 2. DYNAMIC THERMODYNAMIC THROTTLING
# [FIX: HW_MON TARGETING] Hunts for the actual APU die temperature (k10temp/zenpower)
T_MAX=75
N_THREADS=32
K_MULT=3
K_DIV=2

T_DIE_MILLI=$(grep -l "Tctl" /sys/class/hwmon/hwmon*/temp*_label 2>/dev/null | sed 's/_label/_input/' | xargs cat 2>/dev/null | head -n 1)

if [ -n "$T_DIE_MILLI" ]; then
    T_DIE=$((T_DIE_MILLI / 1000))
else
    # Fallback to standard thermal zone if hwmon Tctl is hidden
    if [ -f /sys/class/thermal/thermal_zone0/temp ]; then
        T_DIE_MILLI=$(cat /sys/class/thermal/thermal_zone0/temp)
        T_DIE=$((T_DIE_MILLI / 1000))
    else
        T_DIE=45
    fi
fi

T_DIFF=$((T_MAX - T_DIE))
J_CALC=$(( (T_DIFF * K_MULT) / K_DIV ))
if [ $J_CALC -lt 1 ]; then J_CALC=1; fi
if [ $J_CALC -gt $N_THREADS ]; then J_CALC=$N_THREADS; fi

export MAX_JOBS=$J_CALC
echo -e "${YELLOW}[THERMODYNAMICS] T_die: ${T_DIE}C | Allocated Threads: $MAX_JOBS${NC}"

# 3. CONFIGURE CMAKE ALIGNMENT
export CXXFLAGS="-I/usr/include -I/usr/include/rocm -fPIC -D__HIP_PLATFORM_AMD__=1"
export HIP_CLANG_FLAGS=$CXXFLAGS
export PYTORCH_ROCM_ARCH="gfx1151"

export CMAKE_PREFIX_PATH="$ROCM_PATH"
export CMAKE_MODULE_PATH="$ROCM_PATH/lib/cmake/hip"

# PyTorch TorchConfig Bridge
# [FIX: NO-GIL PYTHON INTERPRETER] Force the script to use the sovereign Python environment
TORCH_CMAKE=$($VENV_PYTHON -c "import torch, os; print(os.path.join(os.path.dirname(torch.__file__), 'share/cmake/Torch'))")
export Torch_DIR="$TORCH_CMAKE"

# [FIX: THE VISION LOBOTOMY CURE]
# Forces setup.py to bypass auto-detection and explicitly compile the HIP C++ extensions.
export FORCE_CUDA=1
export USE_ROCM=1

# 4. IGNITE THE FORGE
echo -e "${YELLOW}[3/3] Igniting the Vision Forge...${NC}"
cd "$SRC_DIR"
# [FIX: REMOVED MARKDOWN CORRUPTION]
$VENV_PYTHON setup.py bdist_wheel

WHEEL_FILE=$(ls dist/*.whl 2>/dev/null | head -n 1)

# [FIX: POST-BUILD VALIDATION]
if [ -z "$WHEEL_FILE" ]; then
    echo -e "${RED}[FATAL] No wheel produced. Build failed silently.${NC}"
    exit 1
fi

echo -e "${GREEN}=== VISUAL CORTEX SYNTHESIZED SUCCESSFULLY ===${NC}"
echo -e "Wheel Object: ${CYAN}$WHEEL_FILE${NC}"
echo -e "To implant into Talos-O, run: ${YELLOW}pip install $WHEEL_FILE${NC}"
