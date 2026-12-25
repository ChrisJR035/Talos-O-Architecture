#!/bin/bash
set -e

CYAN='\033[0;36m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

echo -e "${CYAN}=== FORGING ROCFFT & HIPFFT (SOVEREIGN SOURCE) ===${NC}"

ROCM_VER="rocm-6.2.0" # Match your nightly build target
WORK_DIR="/home/croudabush/talos-o/sys_builder/drivers/fft_forge"
INSTALL_DIR="/home/croudabush/rocm-native"

mkdir -p "$WORK_DIR"
cd "$WORK_DIR"

export CXX="$INSTALL_DIR/llvm/bin/clang++"
export CC="$INSTALL_DIR/llvm/bin/clang"
export HIPCC="$INSTALL_DIR/bin/hipcc"
export CXXFLAGS="-fPIC"

# --- 1. FORGE ROCFFT (The Compute Backend) ---
echo -e "${YELLOW}[1/2] Cloning and Forging rocFFT...${NC}"
if [ ! -d "rocFFT" ]; then
    git clone -b "$ROCM_VER" https://github.com/ROCm/rocFFT.git
fi
cd rocFFT
mkdir -p build && cd build
cmake -DCMAKE_INSTALL_PREFIX="$INSTALL_DIR" \
      -DCMAKE_BUILD_TYPE=Release \
      -DAMDGPU_TARGETS="gfx1151" \
      -DBUILD_CLIENTS_TESTS=OFF \
      -DBUILD_CLIENTS_SAMPLES=OFF \
      ..
make -j$(nproc)
make install
cd "$WORK_DIR"

# --- 2. FORGE HIPFFT (The API Frontend) ---
echo -e "${YELLOW}[2/2] Cloning and Forging hipFFT...${NC}"
if [ ! -d "hipFFT" ]; then
    git clone -b "$ROCM_VER" https://github.com/ROCm/hipFFT.git
fi
cd hipFFT
mkdir -p build && cd build
cmake -DCMAKE_INSTALL_PREFIX="$INSTALL_DIR" \
      -DCMAKE_BUILD_TYPE=Release \
      -DAMDGPU_TARGETS="gfx1151" \
      -DBUILD_CLIENTS_TESTS=OFF \
      -DBUILD_CLIENTS_SAMPLES=OFF \
      ..
make -j$(nproc)
make install

echo -e "${GREEN}[+] Sovereign FFT Substrate Forged Successfully.${NC}"
