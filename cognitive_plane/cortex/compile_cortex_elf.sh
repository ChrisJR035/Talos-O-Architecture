#!/usr/bin/env bash
# =============================================================================
# TALOS-O PHASE 7: GUARDED FULL-ELF COMPILER & WHITE-BOX AUDIT WRAPPER
# Compiles 4 Peano C++ aie_api micro-kernels + cortex_brainstem_2col.mlir -> cortex.elf
# Enforces all 5 Axiom 8 compile-time gates before staging promotion.
# =============================================================================
set -Eeuo pipefail

TALOS_ROOT="${TALOS_ROOT:-$HOME/talos-o}"
PEANO_ROOT="$(readlink -f "$TALOS_ROOT/sys_builder/compilers/peano_local")"
MLIR_AIE_ROOT="$(readlink -f "$TALOS_ROOT/sys_builder/compilers/mlir_aie_local")"
CORTEX_DIR="$TALOS_ROOT/cognitive_plane/cortex"
KERNEL_DIR="$CORTEX_DIR/kernels"
OUT_DIR="${1:-$CORTEX_DIR/vault/v2_full_elf_2col}"
STAGE_DIR="$CORTEX_DIR/.build_stage.$$"
QUARANTINE="$TALOS_ROOT/state/rem_jit_quarantine"

export NPU_CACHE_HOME="$TALOS_ROOT/state/npu_cache"
export AIE_KERNEL_PCH=1
export PATH="$MLIR_AIE_ROOT/bin:$PEANO_ROOT/bin:$PATH"
unset XILINX_VITIS XILINX_VIVADO || true

mkdir -p "$STAGE_DIR" "$OUT_DIR" "$QUARANTINE" "$NPU_CACHE_HOME/device_cache"

on_fail() {
    local rc=$?
    local qdir="$QUARANTINE/fail_$(date -u +%Y%m%dT%H%M%SZ)"
    cp -a "$STAGE_DIR" "$qdir" 2>/dev/null || true
    rm -rf "$STAGE_DIR"
    echo "[FATAL] cortex.elf build rejected by guardrails (rc=$rc); quarantined in $qdir" >&2
    exit "$rc"
}
trap on_fail ERR

PCH_FILE="$NPU_CACHE_HOME/pch/aie2p_aie_api.hpp.pch"
PCH_ARGS=()
[[ -r "$PCH_FILE" ]] && PCH_ARGS=(-include-pch "$PCH_FILE")

declare -A KERNELS=(
    [mpc_core.o]="mpc_50step_aie2p.cc"
    [kuramoto_core.o]="kuramoto_aie2p.cc"
    [stdp_core.o]="stdp_i8_aie2p.cc"
    [audit_core.o]="epistemic_audit_aie2p.cc"
)

echo "=== Gate 1: Compiling 4 Vectorized Peano C++ aie_api Micro-Kernels ==="
for obj in mpc_core.o kuramoto_core.o stdp_core.o audit_core.o; do
    src="$KERNEL_DIR/${KERNELS[$obj]}"
    echo "[COMPILE] $(basename "$src") -> $obj"
    timeout 30s "$PEANO_ROOT/bin/clang++" \
        --target=aie2p-none-unknown-elf -O2 -std=c++20 \
        -fstack-size-section -fno-exceptions -fno-rtti \
        -D__AIE_API_AIE_ADF_HPP__ \
        -I"$MLIR_AIE_ROOT/include" -I"$KERNEL_DIR" \
        "${PCH_ARGS[@]}" \
        -c "$src" -o "$STAGE_DIR/$obj" 2>"$STAGE_DIR/${obj}.err" || {
            cat "$STAGE_DIR/${obj}.err" >&2
            exit 1
        }
    if grep -qE 'unable to legalize|UNREACHABLE|cannot select' "$STAGE_DIR/${obj}.err"; then
        cat "$STAGE_DIR/${obj}.err" >&2
        exit 1
    fi
    if "$PEANO_ROOT/bin/llvm-objdump" -r "$STAGE_DIR/$obj" | grep -qE 'R_AIE.*(memcpy|memset|memmove)'; then
        echo "[FATAL] Forbidden libc memcpy/memset relocation in $obj! Use __builtin_bit_cast." >&2
        exit 1
    fi
    echo "  [PASS] $obj compiled (0 forbidden libc relocs)"
done

echo -e "\n=== Gate 2: Linking & Assembling Full-ELF cortex.elf via aiecc + AIEBU ==="
cp "$CORTEX_DIR/cortex_brainstem_2col.mlir" "$STAGE_DIR/"
pushd "$STAGE_DIR" >/dev/null
timeout 90s "$MLIR_AIE_ROOT/bin/aiecc" \
    --peano="$PEANO_ROOT" \
    --xchesscc=false --xbridge=false \
    --verify-each \
    --device-cache="$NPU_CACHE_HOME/device_cache" \
    --tmpdir="$STAGE_DIR/wd" \
    --get-full-elf \
    --full-elf-name="$STAGE_DIR/cortex.elf" \
    cortex_brainstem_2col.mlir
popd >/dev/null

if [[ ! -s "$STAGE_DIR/cortex.elf" ]]; then
    echo "[FATAL] cortex.elf was not written!" >&2
    exit 1
fi

echo -e "\n=== Gate 3: Zero Undefined Symbols, Bank Sections & 16 KB PMEM Audit ==="
CORE_COUNT=0
while IFS= read -r core_elf; do
    [[ -f "$core_elf" ]] || continue
    CORE_COUNT=$((CORE_COUNT + 1))
    UNDEF="$("$PEANO_ROOT/bin/llvm-nm" -u "$core_elf")"
    if [[ -n "$UNDEF" ]]; then
        echo "[FATAL] Unresolved symbols in $core_elf: $UNDEF" >&2
        exit 1
    fi
    TEXT_SZ="$("$PEANO_ROOT/bin/llvm-size" "$core_elf" | awk 'NR==2 {print $1}')"
    if [[ "${TEXT_SZ:-0}" -gt 15872 ]]; then
        echo "[FATAL] PMEM ceiling breached in $core_elf: .text=${TEXT_SZ}B > 15872B" >&2
        exit 1
    fi
    BANKS="$("$PEANO_ROOT/bin/llvm-readelf" -S "$core_elf" | grep -oE '\.aie\.bank[0-3]' | sort -u | tr '\n' ' ')"
    echo "  [PASS] $(basename "$core_elf"): .text=${TEXT_SZ}B <= 15872B | undef=0 | banks=${BANKS:-default}"
done < <(find "$STAGE_DIR/wd" -type f -name "*.elf" | sort)
echo "  [INFO] Audited $CORE_COUNT linked core ELF(s)"

echo -e "\n=== Gate 4: #4189 Alignment Audit (64B on >=512-bit Vector Loads/Stores) ==="
BAD_ALIGN="$(find "$STAGE_DIR/wd" -type f -name "*.ll" -exec grep -HnE '(load|store) <(16 x (float|i32)|32 x (bfloat|i16)|64 x i8)>' {} + 2>/dev/null | grep -v 'align 64' || true)"
if [[ -n "$BAD_ALIGN" ]]; then
    echo "[FATAL] Unaligned 512-bit vector load/store detected (#4189):" >&2
    echo "$BAD_ALIGN" >&2
    exit 1
fi
echo "  [PASS] Zero unaligned 512-bit vector loads/stores"

echo -e "\n=== Gate 5: Strict 2-Column Containment & aie2p OS/ABI 0x45 ELF Audit ==="
if grep -E 'aie\.tile\(([2-9]|[1-9][0-9]+),' "$STAGE_DIR/cortex_brainstem_2col.mlir"; then
    echo "[FATAL] Column containment breach: tile coordinate >= Col 2!" >&2
    exit 1
fi
"$MLIR_AIE_ROOT/bin/aiebu-dump" -x "$STAGE_DIR/cortex.elf" > "$STAGE_DIR/aiebu_headers.txt" 2>&1 || true
"$PEANO_ROOT/bin/llvm-readelf" -h -S "$STAGE_DIR/cortex.elf" > "$STAGE_DIR/elf_headers.txt" 2>&1 || true
if ! grep -qiE 'aie2p|0x45|OS/ABI:[[:space:]]+45' "$STAGE_DIR/aiebu_headers.txt" "$STAGE_DIR/elf_headers.txt"; then
    echo "[FATAL] cortex.elf missing aie2p OS/ABI 0x45 header!" >&2
    cat "$STAGE_DIR/elf_headers.txt" >&2
    exit 1
fi
grep -E 'OS/ABI:|ABI Version:|Version:|Name|\.pdi|\.ctrltext' "$STAGE_DIR/elf_headers.txt" | head -n 15

install -m 0644 "$STAGE_DIR/cortex.elf" "$OUT_DIR/cortex.elf.new"
mv -f "$OUT_DIR/cortex.elf.new" "$OUT_DIR/cortex.elf"
sha256sum "$OUT_DIR/cortex.elf" > "$OUT_DIR/manifest.sha256"
rm -rf "$STAGE_DIR"
echo -e "\n[SUCCESS] Verified Phase 7 Full-ELF staged atomically: $OUT_DIR/cortex.elf"
ls -lh "$OUT_DIR/cortex.elf" "$OUT_DIR/manifest.sha256"
