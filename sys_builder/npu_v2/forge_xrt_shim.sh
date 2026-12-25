#!/usr/bin/env bash
# =============================================================================
# TALOS-O: SOVEREIGN XRT + AMDXDNA USERSPACE SHIM FORGE (v2.0)
# Target: AMD Strix Halo (1022:17f0, AIE2P/NPU5) | Linux 7.3.10 in-tree amdxdna
# =============================================================================
set -Eeuo pipefail
IFS=$'\n\t'

SCRIPT_DIR="$(cd -- "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TALOS_ROOT="${TALOS_ROOT:-$(realpath "$SCRIPT_DIR/../..")}"
STATE_DIR="${TALOS_STATE_DIR:-$TALOS_ROOT/state}"
SYS_BUILDER_DIR="$TALOS_ROOT/sys_builder"
REPO_DIR="${XDNA_REPO_DIR:-$SYS_BUILDER_DIR/drivers/xdna-driver}"
XRT_BASE_DIR="$SYS_BUILDER_DIR"
XRT_LIVE_LINK="$XRT_BASE_DIR/xrt_local"
XRT_PREV_LINK="$XRT_BASE_DIR/xrt_local.previous"
THERMAL_GOV="${THERMAL_GOVERNOR:-$SYS_BUILDER_DIR/kernel/forge_v80/lib/thermal_governor.py}"
TX_STATE_FILE="$STATE_DIR/xrt_tx_state.json"
LEDGER_FILE="$STATE_DIR/xrt_ledger.jsonl"

DRY_RUN=0; CHECK_UAPI_ONLY=0; VERIFY_ONLY=0; USE_LOCAL=0; FORCE_SYNC=0
WITH_XRT_SMI=1; EXPORT_BUNDLE=0; DO_ROLLBACK=0; ALLOW_OOT_KMOD=0; OOT_ACK=0
PINNED_REF="${XDNA_PINNED_REF:-main}"
KERNEL_VER="${KERNEL_VER:-$(uname -r)}"
THERMAL_CEIL_C=78; MAX_JOBS=0

usage() {
    cat <<'EOF'
Usage: forge_xrt_shim.sh [OPTIONS]
  --dry-run | --check-uapi | --verify-only | --pinned-ref=<ref>
  --use-local | --force-sync | --with-xrt-smi | --kernel-ver=<ver>
  --rollback | --export-npu-bundle | --npu-driver=oot --i-understand-oot-taint
EOF
}

for arg in "$@"; do
    case "$arg" in
        --dry-run)                DRY_RUN=1 ;;
        --check-uapi)             CHECK_UAPI_ONLY=1 ;;
        --verify-only)            VERIFY_ONLY=1 ;;
        --use-local)              USE_LOCAL=1 ;;
        --force-sync)             FORCE_SYNC=1 ;;
        --with-xrt-smi)           WITH_XRT_SMI=1 ;;
        --export-npu-bundle)      EXPORT_BUNDLE=1 ;;
        --rollback)               DO_ROLLBACK=1 ;;
        --npu-driver=oot)         ALLOW_OOT_KMOD=1 ;;
        --i-understand-oot-taint) OOT_ACK=1 ;;
        --pinned-ref=*)           PINNED_REF="${arg#*=}" ;;
        --kernel-ver=*)           KERNEL_VER="${arg#*=}" ;;
        -h|--help)                usage; exit 0 ;;
        *) echo "[FATAL] Unknown argument: $arg" >&2; usage; exit 2 ;;
    esac
done

if [[ $ALLOW_OOT_KMOD -eq 1 && $OOT_ACK -ne 1 ]]; then
    echo "[FATAL] --npu-driver=oot taints Linux 7.3.10; pass --i-understand-oot-taint to confirm." >&2
    exit 2
fi

mkdir -p "$STATE_DIR" "$SYS_BUILDER_DIR/drivers"
log_info() { printf '{"ts":"%s","level":"INFO","component":"forge_xrt_shim","msg":"%s"}\n' "$(date -u +%FT%TZ)" "$1" >&2; }
log_warn() { printf '{"ts":"%s","level":"WARN","component":"forge_xrt_shim","msg":"%s"}\n' "$(date -u +%FT%TZ)" "$1" >&2; }
log_err()  { printf '{"ts":"%s","level":"ERROR","component":"forge_xrt_shim","msg":"%s"}\n' "$(date -u +%FT%TZ)" "$1" >&2; }

CURRENT_STAGE="INIT"; STAGE_DIR=""

write_tx_state() {
    local stage="$1" status="$2" detail="${3:-}"
    CURRENT_STAGE="$stage"
    local tmp="${TX_STATE_FILE}.tmp.$$"
    jq -n --arg ts "$(date -u +%FT%TZ)" --arg stage "$stage" --arg status "$status" \
          --arg detail "$detail" --arg kver "$KERNEL_VER" --arg ref "$PINNED_REF" \
          '{ts:$ts, stage:$stage, status:$status, detail:$detail, kernel:$kver, ref:$ref}' > "$tmp"
    mv -f "$tmp" "$TX_STATE_FILE"
}

cleanup() {
    local rc=$?
    if [[ $rc -ne 0 ]]; then
        write_tx_state "$CURRENT_STAGE" "FAILED" "exit_code=$rc"
        [[ -n "$STAGE_DIR" && -d "$STAGE_DIR" ]] && rm -rf "$STAGE_DIR"
    fi
}
trap cleanup EXIT

detect_chassis() {
    local prod="Unknown"
    [[ -r /sys/class/dmi/id/product_name ]] && prod="$(tr -d '\0\n' < /sys/class/dmi/id/product_name)"
    local phys_cores
    phys_cores="$(lscpu -p=CORE | grep -v '^#' | sort -u | wc -l)"
    [[ -z "$phys_cores" || "$phys_cores" -lt 2 ]] && phys_cores=$(( $(nproc) / 2 ))
    if compgen -G "/sys/class/power_supply/BAT*" >/dev/null || [[ "$prod" == *"ZBook Ultra"* ]]; then
        THERMAL_CEIL_C=74; MAX_JOBS=$(( phys_cores > 10 ? 10 : phys_cores ))
        log_info "Chassis detected: Mobile Strix Halo ($prod) -> thermal_ceil=${THERMAL_CEIL_C}C jobs=${MAX_JOBS}"
    else
        THERMAL_CEIL_C=78; MAX_JOBS="$phys_cores"
        log_info "Chassis detected: Desktop Strix Halo ($prod) -> thermal_ceil=${THERMAL_CEIL_C}C jobs=${MAX_JOBS}"
    fi
}

do_rollback() {
    [[ -L "$XRT_PREV_LINK" ]] || { log_err "No xrt_local.previous symlink found."; exit 1; }
    local prev_target; prev_target="$(readlink -f "$XRT_PREV_LINK")"
    [[ -d "$prev_target" ]] || { log_err "Previous target missing: $prev_target"; exit 1; }
    ln -sfn "$prev_target" "${XRT_LIVE_LINK}.rb.tmp"
    mv -Tf "${XRT_LIVE_LINK}.rb.tmp" "$XRT_LIVE_LINK"
    write_tx_state "ROLLBACK" "SUCCESS" "$prev_target"
    log_info "Atomic rollback complete: xrt_local -> $prev_target"
    exit 0
}

find_kernel_uapi_header() {
    for p in \
        "/usr/src/kernels/${KERNEL_VER}/include/uapi/drm/amdxdna_accel.h" \
        "/lib/modules/${KERNEL_VER}/build/include/uapi/drm/amdxdna_accel.h" \
        "${TALOS_KERNEL_SRC:-$SYS_BUILDER_DIR/kernel/linux-chimera}/include/uapi/drm/amdxdna_accel.h" \
        "/usr/include/drm/amdxdna_accel.h"; do
        [[ -r "$p" ]] && { echo "$p"; return 0; }
    done
    return 1
}

run_uapi_diff_gate() {
    write_tx_state "UAPI_AUDIT" "RUNNING"
    local kern_hdr shim_hdr
    if ! kern_hdr="$(find_kernel_uapi_header)"; then
        log_warn "Kernel amdxdna_accel.h not found for $KERNEL_VER; skipping strict UAPI diff."
        echo "MISSING"; return 0
    fi
    shim_hdr="$(find "$REPO_DIR" -maxdepth 5 -name "amdxdna_accel.h" | head -n 1 || true)"
    if [[ -z "$shim_hdr" || ! -r "$shim_hdr" ]]; then
        sha256sum "$kern_hdr" | awk '{print $1}'; return 0
    fi
    python3 - "$kern_hdr" "$shim_hdr" >&2 <<'UAPI_PY'
import re, sys

def parse_ioctl_enum(path):
    src = open(path, encoding="utf-8").read()
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"//.*", "", src)
    m = re.search(r"enum\s+amdxdna_drm_ioctl_id\s*\{([^}]*)\}", src, flags=re.S)
    if not m:
        raise SystemExit(f"[UAPI] enum amdxdna_drm_ioctl_id not found in {path}")
    vals, cur = {}, 0
    for raw in m.group(1).split(","):
        item = raw.strip()
        if not item:
            continue
        if "=" in item:
            name, expr = [x.strip() for x in item.split("=", 1)]
            cur = vals[expr] if expr in vals else int(expr, 0)
        else:
            name = item
        vals[name] = cur
        cur += 1
    return vals

k_map = parse_ioctl_enum(sys.argv[1])
s_map = parse_ioctl_enum(sys.argv[2])
core = [
    "DRM_AMDXDNA_CREATE_HWCTX", "DRM_AMDXDNA_DESTROY_HWCTX",
    "DRM_AMDXDNA_CONFIG_HWCTX", "DRM_AMDXDNA_CREATE_BO",
    "DRM_AMDXDNA_GET_BO_INFO",  "DRM_AMDXDNA_SYNC_BO",
    "DRM_AMDXDNA_EXEC_CMD",     "DRM_AMDXDNA_GET_INFO",
    "DRM_AMDXDNA_SET_STATE",    "DRM_AMDXDNA_GET_ARRAY",
]
drift = []
for sym in core:
    kv, sv = k_map.get(sym), s_map.get(sym)
    print(f"[UAPI] {sym:<28s} kernel={kv} shim={sv}")
    if kv is None or sv is None or kv != sv:
        drift.append((sym, kv, sv))
if drift:
    print(f"[UAPI] FATAL numeric IOCTL mismatch: {drift}")
    sys.exit(1)
UAPI_PY
    log_info "UAPI gate PASSED against $kern_hdr"
    sha256sum "$kern_hdr" | awk '{print $1}'
}

audit_prefix() {
    local prefix="$1"
    write_tx_state "LDD_AUDIT" "RUNNING" "$prefix"
    for lib in "libxrt_coreutil.so.2" "libxrt_core.so.2" "libxrt_driver_xdna.so.2"; do
        [[ -e "$prefix/lib64/$lib" || -e "$prefix/lib/$lib" ]] || { log_err "Missing $lib in $prefix"; return 1; }
    done
    if [[ $WITH_XRT_SMI -eq 1 && ! -x "$prefix/bin/xrt-smi" && ! -x "$prefix/bin/unwrapped/xrt-smi" ]]; then
        log_err "Missing xrt-smi executable in $prefix/bin"; return 1
    fi
    local fail=0
    while IFS= read -r -d '' sofile; do
        local out
        out="$(LD_LIBRARY_PATH="$prefix/lib64:$prefix/lib" ldd -r "$sofile" 2>&1 || true)"
        if echo "$out" | grep -qE "undefined symbol:|not found"; then
            log_err "ABI linkage failure in $sofile:"
            echo "$out" | grep -E "undefined symbol:|not found" >&2
            fail=1
        fi
    done < <(find "$prefix/lib64" -maxdepth 3 -type f -name "*.so*" -print0)
    [[ $fail -eq 0 ]] || { log_err "ldd -r ABI symbol audit FAILED."; return 1; }
    log_info "ldd -r ABI symbol audit PASSED (0 undefined symbols)."
    if [[ -c /dev/accel/accel0 ]]; then
        local smi_bin="$prefix/bin/xrt-smi"
        [[ ! -x "$smi_bin" ]] && smi_bin="$prefix/bin/unwrapped/xrt-smi"
        if [[ -x "$smi_bin" ]]; then
            XILINX_XRT="$prefix" LD_LIBRARY_PATH="$prefix/lib64:$prefix/lib" \
                "$smi_bin" examine >/dev/null || { log_err "xrt-smi examine failed"; return 1; }
            log_info "xrt-smi examine PASSED against live /dev/accel/accel0."
        fi
    fi
    return 0
}

export_npu_bundle() {
    local out_tar="$STATE_DIR/talos_npu_bundle_$(date -u +%Y%m%dT%H%M%SZ).tar.zst"
    local tmpd; tmpd="$(mktemp -d)"
    {
        echo "kernel=$(uname -r)"
        echo "board=$(tr -d '\0\n' < /sys/class/dmi/id/board_name 2>/dev/null || echo unknown)"
        echo "bios=$(tr -d '\0\n' < /sys/class/dmi/id/bios_version 2>/dev/null || echo unknown)"
        echo "pmf_amdi0105=$( [[ -e /sys/bus/platform/drivers/amd-pmf/AMDI0105:00 ]] && echo bound || echo absent )"
        for d in /sys/class/accel/accel*/device; do
            [[ -d "$d" ]] || continue
            echo "fw_version=$(cat "$d/fw_version" 2>/dev/null || echo n/a)"
            echo "iommu_group_type=$(cat "$d/iommu_group/type" 2>/dev/null || echo n/a)"
            echo "power_state=$(cat "$d/power_state" 2>/dev/null || echo n/a)"
        done
    } > "$tmpd/substrate.txt"
    [[ -r "$XRT_LIVE_LINK/xrt_build_manifest.json" ]] && cp "$XRT_LIVE_LINK/xrt_build_manifest.json" "$tmpd/"
    if [[ -x "$XRT_LIVE_LINK/bin/xrt-smi" ]]; then
        XILINX_XRT="$XRT_LIVE_LINK" LD_LIBRARY_PATH="$XRT_LIVE_LINK/lib64:$XRT_LIVE_LINK/lib" \
            "$XRT_LIVE_LINK/bin/xrt-smi" examine -f JSON -o "$tmpd/xrt_examine.json" >/dev/null 2>&1 || true
        sed -i -E 's/"host"[[:space:]]*:[[:space:]]*"[^"]*"/"host": "REDACTED"/g' "$tmpd/xrt_examine.json" 2>/dev/null || true
    fi
    tar --zstd -cf "$out_tar" -C "$tmpd" .
    rm -rf "$tmpd"
    log_info "Exported sanitized NPU community bundle: $out_tar"
    exit 0
}

apply_fedora45_overlays() {
    for f in "$REPO_DIR/src/shim/umq/dbg_hwq.cpp" "$REPO_DIR/src/shim/umq/hwq.cpp"; do
        if [[ -f "$f" ]] && grep -q "std::memory_order::memory_order_seq_cst" "$f"; then
            log_info "Applying GCC 16 std::memory_order fix to $(basename "$f")"
            sed -i 's/std::memory_order::memory_order_seq_cst/std::memory_order_seq_cst/g' "$f"
        fi
    done
    local boost_ver; boost_ver="$(rpm -q --qf '%{VERSION}' boost-devel 2>/dev/null || echo 0)"
    if [[ "$(printf '%s\n1.89.0\n' "$boost_ver" | sort -V | head -n1)" == "1.89.0" ]]; then
        local butil="$REPO_DIR/xrt/src/CMake/boostUtil.cmake"
        if [[ -f "$butil" ]] && grep -qw "system" "$butil"; then
            log_info "Detected Boost $boost_ver >= 1.89; patching boost_system out of boostUtil.cmake"
            sed -i -E 's/\bsystem\b//g' "$butil"
        fi
    fi
}

run_governed_build() {
    if [[ -r "$THERMAL_GOV" ]]; then
        TALOS_MAX_BUILD_JOBS="$MAX_JOBS" TALOS_BUILD_T_TARGET="72" \
        TALOS_BUILD_T_WARN="$THERMAL_CEIL_C" TALOS_BUILD_T_CRIT="86" TALOS_BUILD_T_HALT="90" \
        python3 "$THERMAL_GOV" "$@"
    else
        "$@"
    fi
}

# --- Main Execution ---
detect_chassis
[[ $DO_ROLLBACK -eq 1 ]] && do_rollback
[[ $EXPORT_BUNDLE -eq 1 ]] && export_npu_bundle
if [[ $VERIFY_ONLY -eq 1 ]]; then
    [[ -d "$XRT_LIVE_LINK" ]] || { log_err "No xrt_local at $XRT_LIVE_LINK"; exit 1; }
    audit_prefix "$(readlink -f "$XRT_LIVE_LINK")"; exit 0
fi
if [[ $DRY_RUN -eq 1 ]]; then
    log_info "DRY-RUN: TALOS_ROOT=$TALOS_ROOT REPO_DIR=$REPO_DIR PINNED_REF=$PINNED_REF KERNEL=$KERNEL_VER JOBS=$MAX_JOBS CEIL=${THERMAL_CEIL_C}C SKIP_KMOD=$((1 - ALLOW_OOT_KMOD)) GOV=$THERMAL_GOV"
    exit 0
fi

unset XILINX_VITIS XILINX_VIVADO || true
write_tx_state "FETCH" "RUNNING"
if [[ ! -d "$REPO_DIR/.git" ]]; then
    log_info "Cloning upstream amd/xdna-driver into $REPO_DIR"
    git clone --recurse-submodules https://github.com/amd/xdna-driver.git "$REPO_DIR"
fi

pushd "$REPO_DIR" >/dev/null
DIRTY_FLAG="false"
if [[ -n "$(git status --porcelain)" ]]; then
    if [[ $FORCE_SYNC -eq 1 ]]; then
        git reset --hard HEAD; git clean -fdx -e build_xrt_v2 -e build_shim_v2
    elif [[ $USE_LOCAL -eq 1 ]]; then
        DIRTY_FLAG="true"
    else
        log_err "Working tree dirty in $REPO_DIR. Use --use-local or --force-sync."; exit 1
    fi
fi
if [[ $USE_LOCAL -eq 0 ]]; then
    git fetch --tags origin; git checkout "$PINNED_REF"
    git pull --ff-only origin "$PINNED_REF" 2>/dev/null || true
    git submodule update --init --recursive
fi

XDNA_SHA="$(git rev-parse HEAD)"; XDNA_SHORT="${XDNA_SHA:0:10}"
XRT_SHA="$(git -C xrt rev-parse HEAD)"
export SOURCE_DATE_EPOCH="$(git log -1 --format=%ct)" LC_ALL=C TZ=UTC

UAPI_HASH="$(run_uapi_diff_gate)"
if [[ $CHECK_UAPI_ONLY -eq 1 ]]; then
    write_tx_state "UAPI_AUDIT" "PASSED" "$UAPI_HASH"; popd >/dev/null; exit 0
fi

apply_fedora45_overlays
FINAL_DIR="$XRT_BASE_DIR/xrt_local.${XDNA_SHORT}"
STAGE_DIR="${FINAL_DIR}.staging.$$"
mkdir -p "$STAGE_DIR"

COMMON_CXX_FLAGS="-O3 -march=znver5 -D_FORTIFY_SOURCE=2 -fstack-protector-strong -ffile-prefix-map=$REPO_DIR=/src/xdna"
CCACHE_ARGS=()
if command -v ccache >/dev/null 2>&1; then
    export CCACHE_DIR="$STATE_DIR/ccache_xrt" CCACHE_COMPILERCHECK=content
    mkdir -p "$CCACHE_DIR"
    CCACHE_ARGS=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache)
fi

BUILD_WORK="$SYS_BUILDER_DIR/drivers/.xdna_build_v2"
mkdir -p "$BUILD_WORK"

install_into_stage() {
    local bdir="$1"
    local dest
    dest="$(mktemp -d)"
    DESTDIR="$dest" cmake --install "$bdir"
    if [[ -d "${dest}${STAGE_DIR}" ]]; then
        cp -a "${dest}${STAGE_DIR}/." "$STAGE_DIR/"
    fi
    if [[ -d "${dest}/opt/xilinx/xrt" ]]; then
        cp -a "${dest}/opt/xilinx/xrt/." "$STAGE_DIR/"
    fi
    if [[ -d "${dest}/etc" ]]; then
        mkdir -p "$STAGE_DIR/etc"
        cp -a "${dest}/etc/." "$STAGE_DIR/etc/"
    fi
    mkdir -p "$STAGE_DIR/lib64"
    if [[ -d "$STAGE_DIR/lib" && ! -L "$STAGE_DIR/lib" ]]; then
        cp -a "$STAGE_DIR/lib/." "$STAGE_DIR/lib64/"
        rm -rf "$STAGE_DIR/lib"
    fi
    ln -sfn lib64 "$STAGE_DIR/lib"
    rm -rf "$dest"
}

# Stage A: Lock-stepped XRT Core + xrt-smi + xclbinutil
write_tx_state "BUILD_XRT" "RUNNING" "$XRT_SHA"
log_info "Building lock-stepped XRT ($XRT_SHA) into $STAGE_DIR"
rm -rf "$BUILD_WORK/xrt"
cmake -S "$REPO_DIR/xrt/src" -B "$BUILD_WORK/xrt" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$STAGE_DIR" \
    -DCMAKE_CXX_FLAGS_RELEASE="$COMMON_CXX_FLAGS" \
    -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON -DCMAKE_INSTALL_RPATH='$ORIGIN/../lib64:$ORIGIN/../lib' \
    -DXRT_NPU=1 -DXRT_ENABLE_WERROR=0 -DXRT_ENABLE_DKMS=OFF \
    -DXRT_ENABLE_EMULATION=OFF -DXRT_INSTALL_STATIC_LIBRARY=OFF "${CCACHE_ARGS[@]}"
run_governed_build cmake --build "$BUILD_WORK/xrt" -- -j "$MAX_JOBS"
install_into_stage "$BUILD_WORK/xrt"

# Stage B: amd/xdna-driver userspace shim (-DSKIP_KMOD=1)
write_tx_state "BUILD_SHIM" "RUNNING" "$XDNA_SHA"
SKIP_KMOD_VAL=$(( ALLOW_OOT_KMOD == 1 ? 0 : 1 ))
log_info "Building amd/xdna-driver shim ($XDNA_SHA, SKIP_KMOD=$SKIP_KMOD_VAL)"
rm -rf "$BUILD_WORK/shim"
XILINX_XRT="$STAGE_DIR" cmake -S "$REPO_DIR" -B "$BUILD_WORK/shim" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$STAGE_DIR" \
    -DCMAKE_PREFIX_PATH="$STAGE_DIR" -DXRT_INSTALL_DIR="$STAGE_DIR" \
    -DCMAKE_CXX_FLAGS_RELEASE="$COMMON_CXX_FLAGS" \
    -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON -DCMAKE_INSTALL_RPATH='$ORIGIN:$ORIGIN/../lib64:$ORIGIN/../lib' \
    -DSKIP_KMOD="$SKIP_KMOD_VAL" -DBUILD_VXDNA=0 "${CCACHE_ARGS[@]}"
run_governed_build cmake --build "$BUILD_WORK/shim" -- -j "$MAX_JOBS"
install_into_stage "$BUILD_WORK/shim"
popd >/dev/null

# Stage C: Strict ABI Audit + Stage D: Manifest + Stage E: Atomic Promotion
audit_prefix "$STAGE_DIR"
write_tx_state "MANIFEST" "RUNNING"
ARTIFACTS_JSON="$(
    cd "$STAGE_DIR"
    find bin lib64 -maxdepth 3 \( -type f -o -type l \) \( -name "*.so*" -o -path "bin/*" \) | sort | while read -r rel; do
        [[ -f "$rel" ]] || continue
        printf '%s\t%s\n' "$rel" "$(sha256sum "$rel" | awk '{print $1}')"
    done | jq -Rn '[inputs | split("\t") | {(.[0]): .[1]}] | add // {}'
)"
jq -n --arg ts "$(date -u +%FT%TZ)" --arg epoch "$SOURCE_DATE_EPOCH" \
    --arg xdna_sha "$XDNA_SHA" --arg xrt_sha "$XRT_SHA" --argjson dirty "$DIRTY_FLAG" \
    --arg compiler "$(g++ --version | head -n1)" --arg kver "$KERNEL_VER" \
    --arg uapi_sha "$UAPI_HASH" --argjson skip_kmod "$SKIP_KMOD_VAL" \
    --argjson artifacts "$ARTIFACTS_JSON" \
    '{built_utc:$ts, source_date_epoch:($epoch|tonumber), xdna_driver_sha:$xdna_sha,
      xrt_submodule_sha:$xrt_sha, dirty_tree:$dirty, compiler:$compiler,
      kernel_version:$kver, uapi_header_sha256:$uapi_sha, skip_kmod:($skip_kmod==1),
      ldd_r_audit:"PASS", artifacts:$artifacts}' > "$STAGE_DIR/xrt_build_manifest.json"

write_tx_state "PROMOTE" "RUNNING" "$FINAL_DIR"
rm -rf "$FINAL_DIR"; mv "$STAGE_DIR" "$FINAL_DIR"; STAGE_DIR=""
if [[ -L "$XRT_LIVE_LINK" ]]; then
    OLD_TARGET="$(readlink -f "$XRT_LIVE_LINK")"
    if [[ "$OLD_TARGET" != "$FINAL_DIR" && -d "$OLD_TARGET" ]]; then
        ln -sfn "$OLD_TARGET" "${XRT_PREV_LINK}.tmp"; mv -Tf "${XRT_PREV_LINK}.tmp" "$XRT_PREV_LINK"
    fi
elif [[ -d "$XRT_LIVE_LINK" ]]; then
    mv "$XRT_LIVE_LINK" "${XRT_LIVE_LINK}.pre_v2_backup"
    ln -sfn "${XRT_LIVE_LINK}.pre_v2_backup" "$XRT_PREV_LINK"
fi
ln -sfn "$FINAL_DIR" "${XRT_LIVE_LINK}.tmp"
mv -Tf "${XRT_LIVE_LINK}.tmp" "$XRT_LIVE_LINK"

jq -nc --arg ts "$(date -u +%FT%TZ)" --arg xdna "$XDNA_SHA" --arg xrt "$XRT_SHA" \
       --arg kver "$KERNEL_VER" --arg target "$FINAL_DIR" \
       '{ts:$ts, event:"xrt_promoted", xdna_sha:$xdna, xrt_sha:$xrt, kernel:$kver, target:$target}' >> "$LEDGER_FILE"
write_tx_state "COMPLETE" "SUCCESS" "$FINAL_DIR"
log_info "Sovereign XRT+AMDXDNA v2.0 promoted atomically: $XRT_LIVE_LINK -> $FINAL_DIR"
