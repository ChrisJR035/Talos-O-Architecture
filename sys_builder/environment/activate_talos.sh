#!/usr/bin/env bash
# ==============================================================================
# TALOS-O: NATIVE gfx1151 ENVIRONMENT ACTIVATOR (Phase 8B — Clean Sourcing)
# Prefer ~/talos-o/bin/talos-run <cmd> for scoped child execution.
# Never exports lib/llvm/lib into LD_LIBRARY_PATH, never spoofs gfx1100,
# never enables HIP_HOST_COHERENT=1, HSA_XNACK=1, or HSA_ENABLE_INTERRUPT=0.
# ==============================================================================
_TALOS_ENV_DIR="$(cd -- "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TALOS_ROOT="${TALOS_ROOT:-$(realpath "$_TALOS_ENV_DIR/../..")}"

if [[ -d "$TALOS_ROOT/sys_builder/therock_substrate/TheRock/build/dist/rocm" ]]; then
    export ROCM_PATH="$TALOS_ROOT/sys_builder/therock_substrate/TheRock/build/dist/rocm"
elif [[ -d "$HOME/rocm-native" ]]; then
    export ROCM_PATH="$HOME/rocm-native"
elif [[ -d "/opt/rocm" ]]; then
    export ROCM_PATH="/opt/rocm"
else
    echo "[FATAL] No sovereign ROCm environment found." >&2
    return 1 2>/dev/null || exit 1
fi

export HIP_PATH="$ROCM_PATH"
export CMAKE_PREFIX_PATH="$ROCM_PATH"
export PATH="$TALOS_ROOT/bin:$TALOS_ROOT/cognitive_plane/venv/bin:$ROCM_PATH/bin:$PATH"

unset HSA_OVERRIDE_GFX_VERSION HIP_HOST_COHERENT HIPBLASLT_DISABLE HSA_XNACK

export PYTORCH_ROCM_ARCH="gfx1151"
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"
export HSA_ENABLE_INTERRUPT="1"
export TALOS_HIP_BLOCKING_SYNC="${TALOS_HIP_BLOCKING_SYNC:-1}"  # Phase 8C Track 1: cures ROCR 1.21 idle spin
export HSA_ENABLE_SDMA="${HSA_ENABLE_SDMA:-0}"
export GPU_MAX_HW_QUEUES="4"
export GGML_HIP_NO_VMM="ON"
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL="1"
export MIOPEN_FIND_MODE="FAST"
export MIOPEN_USER_DB_PATH="$TALOS_ROOT/state/miopen_db"
export PYTORCH_HIP_ALLOC_CONF="garbage_collection_threshold:0.8,max_split_size_mb:512"
export PYTHON_GIL="0"
export OMP_NUM_THREADS="4"
export OMP_MAX_ACTIVE_LEVELS="1"
export OMP_WAIT_POLICY="PASSIVE"
export FLEXIBLAS_NUM_THREADS="4"
export OPENBLAS_NUM_THREADS="4"

echo "[TALOS] Native gfx1151 environment active (ROCM_PATH=$ROCM_PATH; zero LD_LIBRARY_PATH llvm pollution)."

# Phase 8C Track 3b (Axioms 2.7, 9.10, 11.8): Hardware-hashed read-only TunableOp CSV
# Strictly forces TUNING=0 whenever rocprofiler-sdk / rocprofv3 is attached.
export PYTORCH_TUNABLEOP_ENABLED="${PYTORCH_TUNABLEOP_ENABLED:-1}"
export PYTORCH_TUNABLEOP_FILENAME="${PYTORCH_TUNABLEOP_FILENAME:-${TALOS_ROOT:-$HOME/talos-o}/cache/tunableop/gfx1151_a308457f_pt213_k7.3_AXB35-02_3.07_2400MHz/tunableop_results.csv}"
if [[ -n "${ROCPROFILER_LIBRARY_CTOR:-}" || -n "${ROCPROF_COUNTER_COLLECTION:-}" ]]; then
    export PYTORCH_TUNABLEOP_TUNING=0
else
    export PYTORCH_TUNABLEOP_TUNING="${PYTORCH_TUNABLEOP_TUNING:-0}"
fi
