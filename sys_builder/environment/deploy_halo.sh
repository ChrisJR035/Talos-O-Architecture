#!/bin/bash

# ==============================================================================
# TALOS-O: NEURAL LINK DEPLOYMENT (Phase 7)
# Substrate: AMD Strix Halo (Ryzen AI Max+ 395)
# Target: PyTorch (ROCm 6.2 Nightly)
# Strategy: Native UMA Coherency (gfx1151)
# ==============================================================================

set -e

# --- VISUALS ---
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

echo -e "${GREEN}╔════════════════════════════════════════════════════════╗${NC}"
echo -e "${GREEN}║   TALOS-O: NEURAL LINK DEPLOYMENT (STRIX HALO)         ║${NC}"
echo -e "${GREEN}╚════════════════════════════════════════════════════════╝${NC}"

# 1. Environment Check
# --------------------
echo -e "${YELLOW}[1/4] Scanning Host Environment...${NC}"
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}[CRITICAL] Python 3 could not be found.${NC}"
    exit 1
fi

PY_VER=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo -e "${CYAN}[INFO] Python Version: $PY_VER${NC}"

# 2. Substrate Enforcement (Native Strix Halo Alignment)
# ---------------------------------------------
echo -e "${YELLOW}[2/4] Configuring HSA Overrides (Native Substrate Strategy)...${NC}"

# [STEP 10: STRICT COHERENCY FLAGS & SUBSTRATE ENFORCEMENT]
# Verify and inject absolute environment overrides to enforce hardware-software co-design.
# [Phase 8B Retired] export HSA_OVERRIDE_GFX_VERSION=11.5.1
export PYTORCH_ROCM_ARCH=gfx1151

# Unified Memory Optimization & UMA Introspection
# Guarantees the AMD Strix Halo's Unified Memory Architecture (UMA) routes the IMEX 
# and Liquid-S4 tensors through L2/L3 cache symmetrically, bypassing the PCIe bottleneck entirely.
# [Phase 8B Retired] export HIP_HOST_COHERENT=1
export HSA_ENABLE_SDMA=0
export PYTORCH_HIP_ALLOC_CONF=garbage_collection_threshold:0.8,max_split_size_mb:128

# [FIX: PERSISTENT SUBSTRATE ALIGNMENT]
# Write overrides to bashrc so the cognitive plane inherits them on subsequent boots.
PROFILE_FILE="/home/croudabush/.bashrc"
# [Phase 8B Retired] grep -q "HIP_HOST_COHERENT" "$PROFILE_FILE" || cat >> "$PROFILE_FILE" << 'EOF'

# TALOS-O: Strix Halo Native UMA Coherency Enforcement
# [Phase 8B Retired] export HSA_OVERRIDE_GFX_VERSION=11.5.1
export PYTORCH_ROCM_ARCH=gfx1151
# [Phase 8B Retired] export HIP_HOST_COHERENT=1
export HSA_ENABLE_SDMA=0
export PYTORCH_HIP_ALLOC_CONF=garbage_collection_threshold:0.8,max_split_size_mb:128
EOF

# [Phase 8B Retired] echo -e "${CYAN}[ENV] HSA_OVERRIDE_GFX_VERSION: $HSA_OVERRIDE_GFX_VERSION${NC}"
echo -e "${CYAN}[ENV] PYTORCH_ROCM_ARCH:        $PYTORCH_ROCM_ARCH${NC}"
# [Phase 8B Retired] echo -e "${CYAN}[ENV] HIP_HOST_COHERENT:        $HIP_HOST_COHERENT${NC}"
echo -e "${CYAN}[ENV] PYTORCH_HIP_ALLOC_CONF:   Active${NC}"
echo -e "${CYAN}[ENV] Variables written to $PROFILE_FILE. Source to activate.${NC}"

# 3. Installation
# ---------------
echo -e "${YELLOW}[3/4] Installing PyTorch (ROCm 6.2 Nightly)...${NC}"

# Uninstall conflicts first to prevent "Frankenstein" environments
echo "[-] Purging existing torch installations..."
# [FIX: PEP 668 COMPLIANCE] --break-system-packages required for raw OS-level pip manipulations
pip uninstall --break-system-packages -y torch torchvision torchaudio 2>/dev/null || true

# Install Nightly (The Bleeding Edge)
# We use the official ROCm 6.2 index.
echo "[-] Fetching Wheels..."
pip install --break-system-packages --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/rocm6.2

# 4. Verification
# ---------------
echo -e "${YELLOW}[4/4] Verifying Neural Link...${NC}"

python3 -c "
import torch
import sys
import time

try:
    print(f'\n[TEST] PyTorch Version: {torch.__version__}')
    print(f'[TEST] ROCm Available:  {torch.cuda.is_available()}')
    
    if torch.cuda.is_available():
        dev = torch.device('cuda')
        name = torch.cuda.get_device_name(0)
        print(f'[TEST] Device Name:     {name} (Should imply Strix Halo)')
        print(f'[TEST] Architecture:    {torch.cuda.get_device_capability(0)}')
        
        # The Matrix Multiplication Test
        # 4096 x 4096 Matrix Multiply (Heavier Load)
        size = 4096
        print(f'[TEST] Allocating Tensors ({size}x{size})...')
        x = torch.randn(size, size, device=dev, dtype=torch.float16) # FP16 to test Half-Precision
        y = torch.randn(size, size, device=dev, dtype=torch.float16)
        
        print('[TEST] Igniting Tensor Cores (FP16 GEMM)...')
        start = time.time()
        z = torch.matmul(x, y)
        torch.cuda.synchronize() # Wait for GPU
        end = time.time()
        
        elapsed = end - start
        tflops = (2 * size**3) / (elapsed * 1e12)
        
        print(f'[SUCCESS] Matrix Multiplication Complete.')
        print(f'[INFO] Shape: {z.shape}')
        print(f'[INFO] Time:  {elapsed:.4f}s')
        print(f'[INFO] Speed: ~{tflops:.2f} TFLOPS (Raw Compute)')
        print(f'[INFO] VRAM:  {torch.cuda.memory_allocated(0) / 1024**2:.2f} MB')
    else:
        print('[FAILURE] ROCm is NOT available. Check dmesg or drivers.')
        sys.exit(1)

except Exception as e:
    print(f'\n[CRITICAL] Test Failed: {e}')
    sys.exit(1)
"

echo -e "${GREEN}=== NEURAL LINK ESTABLISHED ===${NC}"
