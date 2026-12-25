#!/usr/bin/env bash
# =============================================================================
# TALOS-O: SOVEREIGN PEANO SUBSTRATE FORGE (v3.1 — ZERO-PROXY AIE2P RUNTIME)
# Target: AMD Strix Halo (XDNA 2 / aie2p-none-unknown-elf) | Fedora 45
# Builds: Minimal 13-target AIE compiler + crt0/crt1 + libclang_rt.builtins.a +
#         libc.a with -fstack-size-section (llvm-aie#1374) under thermal control.
# =============================================================================
set -Eeuo pipefail
IFS=$'\n\t'

SCRIPT_DIR="$(cd -- "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TALOS_ROOT="${TALOS_ROOT:-$(realpath "$SCRIPT_DIR/../..")}"
BASE_DIR="$TALOS_ROOT/sys_builder/compilers"
PEANO_DIR="$BASE_DIR/llvm-aie"
MLIR_AIE_DIR="$BASE_DIR/mlir-aie"
MLIR_LOCAL="$BASE_DIR/mlir_aie_local"
STATE_DIR="${TALOS_STATE_DIR:-$TALOS_ROOT/state}"
NPU_CACHE_DIR="$STATE_DIR/npu_cache"
THERMAL_GOV="${THERMAL_GOVERNOR:-$TALOS_ROOT/sys_builder/kernel/forge_v80/lib/thermal_governor.py}"
LIVE_LINK="$BASE_DIR/peano_local"
PREV_LINK="$BASE_DIR/peano_local.previous"

PINNED_REF=""
USE_LOCAL=0
FORCE_SYNC=0

for arg in "$@"; do
    case "$arg" in
        --pinned-ref=*) PINNED_REF="${arg#*=}" ;;
        --use-local)    USE_LOCAL=1 ;;
        --force-sync)   FORCE_SYNC=1 ;;
        *) echo "[FATAL] Unknown argument: $arg" >&2; exit 2 ;;
    esac
done

mkdir -p "$STATE_DIR" "$BASE_DIR" "$NPU_CACHE_DIR/pch" "$NPU_CACHE_DIR/device_cache"
log() { printf '{"ts":"%s","component":"forge_peano","msg":"%s"}\n' "$(date -u +%FT%TZ)" "$1" >&2; }

# Chassis & Thermal Guardband Detection (Desktop 78C / Mobile 74C)
THERMAL_CEIL_C=78
PHYS_CORES="$(lscpu -p=CORE | grep -v '^#' | sort -u | wc -l)"
[[ -z "$PHYS_CORES" || "$PHYS_CORES" -lt 2 ]] && PHYS_CORES=$(( $(nproc) / 2 ))
MAX_JOBS="$PHYS_CORES"
PROD="$(tr -d '\0\n' < /sys/class/dmi/id/product_name 2>/dev/null || echo Unknown)"
if compgen -G "/sys/class/power_supply/BAT*" >/dev/null || [[ "$PROD" == *"ZBook Ultra"* ]]; then
    THERMAL_CEIL_C=74
    MAX_JOBS=$(( PHYS_CORES > 10 ? 10 : PHYS_CORES ))
fi
log "Chassis=$PROD -> thermal_ceil=${THERMAL_CEIL_C}C jobs=${MAX_JOBS}"

for cmd in git cmake ninja clang clang++ lld python3; do
    command -v "$cmd" >/dev/null 2>&1 || { echo "[FATAL] Missing tool: $cmd" >&2; exit 1; }
done

run_governed() {
    if [[ -r "$THERMAL_GOV" ]]; then
        TALOS_MAX_BUILD_JOBS="$MAX_JOBS" TALOS_BUILD_T_TARGET="72" \
        TALOS_BUILD_T_WARN="$THERMAL_CEIL_C" TALOS_BUILD_T_CRIT="86" \
        TALOS_BUILD_T_HALT="90" TALOS_BUILD_T_RESUME="75" \
        python3 "$THERMAL_GOV" "$@"
    else
        "$@"
    fi
}

# Lock-step Peano SHA from mlir-aie/utils/peano-requirements.txt
if [[ -z "$PINNED_REF" && -r "$MLIR_AIE_DIR/utils/peano-requirements.txt" ]]; then
    PINNED_REF="$(grep -oE '\+[0-9a-f]{7,40}' "$MLIR_AIE_DIR/utils/peano-requirements.txt" | head -n1 | tr -d '+' || true)"
    [[ -n "$PINNED_REF" ]] && log "Lock-stepped Peano SHA from peano-requirements.txt: $PINNED_REF"
fi

if [[ ! -d "$PEANO_DIR/.git" ]]; then
    log "Cloning Xilinx/llvm-aie..."
    git clone https://github.com/Xilinx/llvm-aie.git "$PEANO_DIR"
fi

pushd "$PEANO_DIR" >/dev/null
if [[ "$USE_LOCAL" -eq 0 ]]; then
    if [[ -n "$(git status --porcelain)" ]]; then
        if [[ "$FORCE_SYNC" -eq 1 ]]; then
            git reset --hard HEAD && git clean -fd
        else
            echo "[FATAL] Dirty llvm-aie tree; pass --use-local or --force-sync" >&2
            exit 1
        fi
    fi
    git fetch origin --tags
    git fetch origin
    if [[ -n "$PINNED_REF" ]]; then
        git checkout --detach "$PINNED_REF"
    else
        git checkout aie-public && git pull --ff-only origin aie-public
    fi
fi
PEANO_SHA="$(git rev-parse --short=10 HEAD)"
log "llvm-aie HEAD: $(git log -1 --format='%h (%ci) %s')"
export SOURCE_DATE_EPOCH="$(git log -1 --format=%ct)" LC_ALL=C TZ=UTC
popd >/dev/null

FINAL_PREFIX="$BASE_DIR/peano_local.${PEANO_SHA}"
STAGE_PREFIX="${FINAL_PREFIX}.staging.$$"
BUILD_WORK="$BASE_DIR/.peano_build_v3"
STAGE1_BUILD="$BUILD_WORK/compiler"
STAGE2_BUILD="$BUILD_WORK/runtimes"
mkdir -p "$STAGE_PREFIX" "$STAGE1_BUILD" "$STAGE2_BUILD"
trap 'rm -rf "$STAGE_PREFIX"' ERR

CCACHE_ARGS=()
if command -v ccache >/dev/null 2>&1; then
    export CCACHE_DIR="$STATE_DIR/ccache_peano" CCACHE_COMPILERCHECK=content
    mkdir -p "$CCACHE_DIR"
    CCACHE_ARGS=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache)
fi

unset XILINX_VITIS XILINX_VIVADO XILINX_XRT || true

# --- STAGE 1: Minimal 13-Target AIE Compiler Toolchain ---
log "Stage 1: Configuring minimal Peano compiler ($PEANO_SHA)..."
CACHE_ARGS=()
[[ -r "$PEANO_DIR/clang/cmake/caches/Peano-AIE.cmake" ]] && CACHE_ARGS=(-C "$PEANO_DIR/clang/cmake/caches/Peano-AIE.cmake")

cmake -G Ninja -S "$PEANO_DIR/llvm" -B "$STAGE1_BUILD" \
    "${CACHE_ARGS[@]}" \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$STAGE_PREFIX" \
    -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
    -DLLVM_USE_LINKER=lld \
    -DLLVM_PARALLEL_LINK_JOBS=2 \
    -DLLVM_TARGETS_TO_BUILD="AIE" \
    -DLLVM_ENABLE_PROJECTS="clang;lld" \
    -DLLVM_ENABLE_ASSERTIONS=ON \
    -DLLVM_INCLUDE_TESTS=OFF \
    -DLLVM_INCLUDE_BENCHMARKS=OFF \
    -DLLVM_INCLUDE_EXAMPLES=OFF \
    -DLLVM_INCLUDE_DOCS=OFF \
    "${CCACHE_ARGS[@]}"

MIN_TARGETS=(
    clang lld opt llc
    llvm-ar llvm-ranlib llvm-nm llvm-objdump llvm-objcopy
    llvm-readelf llvm-size llvm-strip clang-resource-headers
)
log "Stage 1: Building minimal targets (${MIN_TARGETS[*]})..."
run_governed ninja -C "$STAGE1_BUILD" -j "$MAX_JOBS" "${MIN_TARGETS[@]}"

AVAIL_TARGETS="$(ninja -C "$STAGE1_BUILD" -t targets all | awk -F: '{print $1}')"
INSTALL_TARGETS=()
for t in "${MIN_TARGETS[@]}"; do
    if printf '%s\n' "$AVAIL_TARGETS" | grep -qx "install-$t"; then
        INSTALL_TARGETS+=("install-$t")
    fi
done
cmake --install "$STAGE1_BUILD" --prefix "$STAGE_PREFIX"
[[ -x "$STAGE_PREFIX/bin/llvm-ranlib" ]] || ln -sfn llvm-ar "$STAGE_PREFIX/bin/llvm-ranlib"
[[ -x "$STAGE_PREFIX/bin/ld.lld" ]] || ln -sfn lld "$STAGE_PREFIX/bin/ld.lld"

# --- STAGE 2: Bare-Metal aie2p-none-unknown-elf Runtimes (+ -fstack-size-section) ---
log "Stage 2: Configuring aie2p-none-unknown-elf CRT + compiler-rt builtins + libc..."
RT_CACHE_ARGS=()
[[ -r "$PEANO_DIR/clang/cmake/caches/Peano-AIE-runtime-libraries.cmake" ]] && \
    RT_CACHE_ARGS=(-C "$PEANO_DIR/clang/cmake/caches/Peano-AIE-runtime-libraries.cmake")

rm -rf "$STAGE2_BUILD"
mkdir -p "$STAGE2_BUILD"
AIE2P_RT_FLAGS="-O2 -fstack-size-section"

cmake -G Ninja -S "$PEANO_DIR/runtimes" -B "$STAGE2_BUILD" \
    "${RT_CACHE_ARGS[@]}" \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$STAGE_PREFIX" \
    -DCMAKE_C_COMPILER="$STAGE_PREFIX/bin/clang" \
    -DCMAKE_CXX_COMPILER="$STAGE_PREFIX/bin/clang++" \
    -DCMAKE_ASM_COMPILER="$STAGE_PREFIX/bin/clang" \
    -DCMAKE_AR="$STAGE_PREFIX/bin/llvm-ar" \
    -DCMAKE_NM="$STAGE_PREFIX/bin/llvm-nm" \
    -DCMAKE_RANLIB="$STAGE_PREFIX/bin/llvm-ranlib" \
    -DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY \
    -DLLVM_ENABLE_RUNTIMES="compiler-rt;libc" \
    -DLLVM_BUILTIN_TARGETS="aie2p-none-unknown-elf" \
    -DLLVM_RUNTIME_TARGETS="aie2p-none-unknown-elf" \
    -DBUILTINS_aie2p-none-unknown-elf_CMAKE_C_FLAGS="$AIE2P_RT_FLAGS" \
    -DRUNTIMES_aie2p-none-unknown-elf_CMAKE_C_FLAGS="$AIE2P_RT_FLAGS" \
    -DRUNTIMES_aie2p-none-unknown-elf_CMAKE_CXX_FLAGS="$AIE2P_RT_FLAGS"

log "Stage 2: Building aie2p-none-unknown-elf builtins & runtimes..."
run_governed ninja -C "$STAGE2_BUILD" -j "$MAX_JOBS" builtins runtimes
ninja -C "$STAGE2_BUILD" install-builtins install-runtimes

# --- POST-BUILD ZERO-PROXY AUDIT GATE ---
log "Running Zero-Proxy AIE2P ABI & .stack_sizes verification gate..."
"$STAGE_PREFIX/bin/llc" --version 2>&1 | grep -qi "aie2p" || { echo "[FATAL] aie2p target missing in llc" >&2; exit 1; }

BUILTINS_A="$(find "$STAGE_PREFIX/lib" -path "*aie2p-none-unknown-elf*libclang_rt.builtins.a" | head -n1 || true)"
CRT1_O="$(find "$STAGE_PREFIX/lib" -path "*aie2p-none-unknown-elf*crt1.o" | head -n1 || true)"
LIBC_A="$(find "$STAGE_PREFIX/lib" -path "*aie2p-none-unknown-elf*libc.a" | head -n1 || true)"
if [[ -z "$BUILTINS_A" || -z "$CRT1_O" ]]; then
    echo "[FATAL] Missing aie2p builtins ($BUILTINS_A) or crt1.o ($CRT1_O)" >&2
    find "$STAGE_PREFIX/lib" -maxdepth 5 >&2
    exit 1
fi

STACK_ENTRIES="$("$STAGE_PREFIX/bin/llvm-readelf" --stack-sizes "$BUILTINS_A" 2>/dev/null | grep -cE '^\s+[0-9]+' || true)"
log "Verified builtins=$BUILTINS_A (.stack_sizes=$STACK_ENTRIES) crt1=$CRT1_O libc=${LIBC_A:-none}"

SMOKE_DIR="$(mktemp -d)"
cat > "$SMOKE_DIR/smoke.cc" <<'EOF'
extern "C" float smoke_div(float a, float b) { return a / b; }
int main() { volatile float r = smoke_div(10.0f, 3.0f); return (int)r; }
EOF
"$STAGE_PREFIX/bin/clang++" --target=aie2p-none-unknown-elf -O2 -fstack-size-section \
    -Wl,--no-undefined -Wl,--defsym=_sp_start_value_DM_stack=0x70000 "$SMOKE_DIR/smoke.cc" -o "$SMOKE_DIR/smoke.elf"
UNDEF="$("$STAGE_PREFIX/bin/llvm-nm" -u "$SMOKE_DIR/smoke.elf")"
if [[ -n "$UNDEF" ]]; then
    echo "[FATAL] Smoke ELF has unresolved symbols: $UNDEF" >&2
    rm -rf "$SMOKE_DIR"
    exit 1
fi
rm -rf "$SMOKE_DIR"
log "Zero-Proxy link smoke test PASSED (0 undefined symbols with __divsf3 + CRT)."

# --- ATOMIC PROMOTION & PROXY RETIREMENT ---
rm -rf "$FINAL_PREFIX"
mv "$STAGE_PREFIX" "$FINAL_PREFIX"
if [[ -L "$LIVE_LINK" ]]; then
    OLD="$(readlink -f "$LIVE_LINK")"
    if [[ "$OLD" != "$FINAL_PREFIX" && -d "$OLD" ]]; then
        ln -sfn "$OLD" "${PREV_LINK}.tmp"
        mv -Tf "${PREV_LINK}.tmp" "$PREV_LINK"
    fi
fi
ln -sfn "$FINAL_PREFIX" "${LIVE_LINK}.tmp"
mv -Tf "${LIVE_LINK}.tmp" "$LIVE_LINK"
rm -rf "$BASE_DIR/proxy_bin" "$BASE_DIR/peano_proxy"
log "PROMOTED: $LIVE_LINK -> $FINAL_PREFIX (peano_proxy & proxy_bin retired)."

# --- PRE-WARM AIE2P aie_api PRECOMPILED HEADER (STRICT ABSOLUTE -I PATHS) ---
if [[ -r "$MLIR_LOCAL/include/aie_api/aie.hpp" ]]; then
    MLIR_REAL="$(readlink -f "$MLIR_LOCAL")"
    PCH_OUT="$NPU_CACHE_DIR/pch/aie2p_aie_api.hpp.pch"
    log "Pre-warming AIE2P PCH ($PCH_OUT)..."
    "$LIVE_LINK/bin/clang++" --target=aie2p-none-unknown-elf -O2 -std=c++20 \
        -fstack-size-section -fno-exceptions -fno-rtti -D__AIE_API_AIE_ADF_HPP__ \
        -I"$MLIR_REAL/include" \
        -x c++-header "$MLIR_REAL/include/aie_api/aie.hpp" -o "$PCH_OUT"
    ls -lh "$PCH_OUT"
    log "PCH pre-warm PASSED."
else
    log "WARN: $MLIR_LOCAL/include/aie_api/aie.hpp not found; skipped PCH pre-warm."
fi
