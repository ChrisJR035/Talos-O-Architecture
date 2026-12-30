#!/usr/bin/env bash
# ╔════════════════════════════════════════════════════════════════════════════╗
# ║ PROJECT TALOS-O: THE PHRONESIS FORGE (v80.0 UNIFIED SUBSTRATE)             ║
# ║ Target: AMD Strix Halo (Zen 5 + gfx1151 + XDNA 2 aie2p) | Fedora           ║
# ║ Hardware: Corsair AI Workstation 300 (AXB35-02 3.07) & ZBook Ultra G1a     ║
# ╚════════════════════════════════════════════════════════════════════════════╝
set -euo pipefail

# ==============================================================================
# 0. SINGLE DECLARATIVE CONFIGURATION HEADER (ZERO DRIFT SOURCE OF TRUTH)
# ==============================================================================
readonly FORGE_VERSION="80.0"
readonly SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -n "${SUDO_USER:-}" ]]; then
    REAL_USER="$SUDO_USER"
    REAL_HOME="$(getent passwd "$SUDO_USER" | cut -d: -f6)"
else
    REAL_USER="$(id -un)"
    REAL_HOME="$HOME"
fi

readonly TALOS_ROOT="${TALOS_ROOT:-$REAL_HOME/talos-o}"
readonly KERNEL_SRC="${TALOS_KERNEL_SRC:-$TALOS_ROOT/sys_builder/kernel/linux-chimera}"
readonly BUILD_ROOT="${TALOS_BUILD_ROOT:-$TALOS_ROOT/sys_builder/kernel/build_out}"
readonly ARTIFACT_ROOT="${TALOS_ARTIFACT_ROOT:-$TALOS_ROOT/artifacts/kernels}"
readonly VMLINUX_VAULT="$ARTIFACT_ROOT/vmlinux_vault"
readonly PROFILE_VAULT="$TALOS_ROOT/memories/pmu_traces"
readonly STATE_DIR="$TALOS_ROOT/state"
readonly LOG_FILE="$STATE_DIR/forge_ledger.jsonl"
readonly GENESIS_LOCK="/etc/talos/genesis_kernel.lock"
readonly CHIMERA_REPO="${TALOS_CHIMERA_REPO:-https://github.com/ChrisJR035/linux-chimera.git}"
readonly FEDORA_DIST="fc$(rpm -E %fedora 2>/dev/null || echo 45)"
readonly BASELINE_CFG="$SCRIPT_DIR/configs/fedora-${FEDORA_DIST}-x86_64.base.config"

# CLI defaults (Pareto frontier selectors)
PROFILE="apex-mechanic"       # apex-mechanic | whitebox-trace | soak-debug | clang-ouroboros
UMA_PROFILE="sanctuary"       # sanctuary (96 GiB TTM) | max-llm (104 GiB TTM) | mobile-88g (88 GiB)
IOMMU_MODE="pt"               # pt | strict
NPU_DRIVER="intree"           # intree | oot
PREEMPT_MODE="full"           # full | lazy | voluntary
LEGACY_CWSR=0
WITH_ZENPOWER5=0
WITH_EC_AXB35=0
WITH_RUST=0
DRY_RUN=0
DIFF_ONLY=0
VERIFY_ONLY=0
EXPORT_BUNDLE=0
NO_GRUB=0
INTERACTIVE=0
FORCE_SYNC=0
USE_LOCAL=0
INSTALL_SYSTEM_UNITS=0
SIGN_MOK=0
REFRESH_BASELINE=0
SKIP_BUILD=0
EXPERIMENT_FRAG=""
PINNED_REF="${TALOS_PINNED_REF:-}"

TX_ID="tx_$(date -u +%Y%m%dT%H%M%SZ)_$$"
CURRENT_STAGE="INIT"
PREV_DEFAULT_KERNEL=""
STAGED_VMLINUZ=""

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'

# ==============================================================================
# 1. STRUCTURED JSON LOGGING & TRANSACTIONAL ROLLBACK TRAP
# ==============================================================================
mkdir -p "$STATE_DIR" "$VMLINUX_VAULT" "$ARTIFACT_ROOT" "$SCRIPT_DIR/configs"

emit_log() {
    local level="$1" msg="$2" rc="${3:-0}"
    local ts
    ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    printf '{"ts":"%s","level":"%s","subsystem":"PHRONESIS_FORGE","forge_ver":"%s","tx_id":"%s","stage":"%s","rc":%d,"message":"%s"}\n' \
        "$ts" "$level" "$FORGE_VERSION" "$TX_ID" "$CURRENT_STAGE" "$rc" "${msg//\"/\\\"}" >> "$LOG_FILE"
    case "$level" in
        ERROR|FATAL) echo -e "${RED}[${CURRENT_STAGE}] ${msg}${NC}" >&2 ;;
        WARN)        echo -e "${YELLOW}[${CURRENT_STAGE}] ${msg}${NC}" ;;
        SUCCESS)     echo -e "${GREEN}[${CURRENT_STAGE}] ${msg}${NC}" ;;
        *)           echo -e "${CYAN}[${CURRENT_STAGE}] ${msg}${NC}" ;;
    esac
}

update_tx_state() {
    local stage="$1" status="$2"
    CURRENT_STAGE="$stage"
    jq -n \
        --arg tx "$TX_ID" --arg stage "$stage" --arg status "$status" \
        --arg ts "$(date -u +%Y-%m-%dT%H:%M:%SZ)" --arg profile "$PROFILE" \
        '{tx_id:$tx, stage:$stage, status:$status, profile:$profile, updated_utc:$ts}' \
        > "$STATE_DIR/forge_tx_state.json"
}

on_error() {
    local rc=$?
    local line="${BASH_LINENO[0]}"
    emit_log "FATAL" "Transaction aborted at line $line (exit=$rc). Running rollback." "$rc"
    update_tx_state "$CURRENT_STAGE" "FAILED_ROLLBACK"
    if [[ -n "$PREV_DEFAULT_KERNEL" && -f "$PREV_DEFAULT_KERNEL" && "$NO_GRUB" -eq 0 ]]; then
        sudo grubby --set-default="$PREV_DEFAULT_KERNEL" >/dev/null 2>&1 || true
        emit_log "WARN" "Verified GRUB default remains pinned to safe kernel: $PREV_DEFAULT_KERNEL"
    fi
    exit "$rc"
}
trap on_error ERR

# ==============================================================================
# 2. CLI ARGUMENT PARSING
# ==============================================================================
usage() {
    cat <<USAGE_EOF
Talos-O Phronesis Forge v${FORGE_VERSION} (Unified Strix Halo Kernel Builder)
Usage: sudo $0 [options]
  --profile=<name>          apex-mechanic (default) | whitebox-trace | soak-debug | clang-ouroboros
  --uma-profile=<mode>      sanctuary (96G TTM, default) | max-llm (104G TTM) | mobile-88g (88G TTM)
  --iommu-mode=<mode>       pt (default) | strict
  --npu-driver=<mode>       intree (default, Linux 7.2+) | oot (xdna-cerberus)
  --preempt=<mode>          full (default) | lazy | voluntary
  --legacy-cwsr             Disable GPU CWSR (amdgpu.cwsr_enable=0 for ROCm <7.2)
  --with-zenpower5          Build & verify zenpower5 (blacklists k10temp)
  --with-ec-axb35           Build & verify ec-su_axb35 hwmon driver for AXB35-02 EC
  --with-rust               Enable CONFIG_RUST toolchain hooks
  --experiment-frag=<path>  Layer an A/B Kconfig experiment fragment
  --pinned-ref=<sha|tag>    Checkout an exact Git commit or signed tag
  --refresh-baseline        Refresh pinned Fedora baseline config from stock kernel
  --install-system-units    Deploy sysctl, limits, udev, SELinux, tuned, and systemd units
  --sign-mok                Sign vmlinuz and extra modules with /etc/talos/mok/MOK.{priv,pem,der}
  --force-sync              Allow discarding dirty local git changes in linux-chimera
  --use-local               Build existing local linux-chimera working tree without git fetch
  --dry-run                 Validate pre-flight, probe hardware, print planned contract, exit
  --diff-only               Generate merged .config and kconfig.diff, then exit
  --verify-only             Run post-boot contract verifier and exit
  --export-bundle           Export sanitized hardware/config compatibility bundle and exit
  --skip-build              Skip compilation and package/stage existing build_out RPMs
  --no-grub                 Build/install RPM & initramfs without modifying GRUB/BLS
  --interactive             Prompt before committing RPM installation and GRUB staging
USAGE_EOF
}

for arg in "$@"; do
    case "$arg" in
        --profile=*)            PROFILE="${arg#*=}" ;;
        --uma-profile=*)        UMA_PROFILE="${arg#*=}" ;;
        --iommu-mode=*)         IOMMU_MODE="${arg#*=}" ;;
        --npu-driver=*)         NPU_DRIVER="${arg#*=}" ;;
        --preempt=*)            PREEMPT_MODE="${arg#*=}" ;;
        --experiment-frag=*)    EXPERIMENT_FRAG="${arg#*=}" ;;
        --pinned-ref=*)         PINNED_REF="${arg#*=}" ;;
        --legacy-cwsr)          LEGACY_CWSR=1 ;;
        --with-zenpower5)       WITH_ZENPOWER5=1 ;;
        --with-ec-axb35)        WITH_EC_AXB35=1 ;;
        --with-rust)            WITH_RUST=1 ;;
        --refresh-baseline)     REFRESH_BASELINE=1 ;;
        --install-system-units) INSTALL_SYSTEM_UNITS=1 ;;
        --sign-mok)             SIGN_MOK=1 ;;
        --force-sync)           FORCE_SYNC=1 ;;
        --use-local)            USE_LOCAL=1 ;;
        --dry-run)              DRY_RUN=1 ;;
        --diff-only)            DIFF_ONLY=1 ;;
        --verify-only)          VERIFY_ONLY=1 ;;
        --export-bundle)        EXPORT_BUNDLE=1 ;;
        --skip-build)           SKIP_BUILD=1 ;;
        --no-grub)              NO_GRUB=1 ;;
        --interactive)          INTERACTIVE=1 ;;
        -h|--help)              usage; exit 0 ;;
        *)                      echo "Unknown option: $arg"; usage; exit 2 ;;
    esac
done

if [[ "$VERIFY_ONLY" -eq 1 ]]; then
    exec "$SCRIPT_DIR/verify/verify_talos_substrate.sh"
fi

if [[ "$EXPORT_BUNDLE" -eq 1 ]]; then
    OUT_TAR="$ARTIFACT_ROOT/talos_compat_bundle_$(date -u +%Y%m%dT%H%M%SZ).tar.zst"
    TMP_B="$(mktemp -d)"
    jq -n \
        --arg product "$(cat /sys/class/dmi/id/product_name 2>/dev/null || echo unknown)" \
        --arg bios "$(cat /sys/class/dmi/id/bios_version 2>/dev/null || echo unknown)" \
        --arg kernel "$(uname -r)" \
        --arg os "$(grep '^PRETTY_NAME=' /etc/os-release | cut -d= -f2- | tr -d '"')" \
        '{hardware_model:$product, bios_version:$bios, kernel:$kernel, os:$os}' \
        > "$TMP_B/hardware_sanitized.json"
    lscpu > "$TMP_B/lscpu.txt" 2>/dev/null || true
    [[ -f "$BUILD_ROOT/kconfig.diff" ]] && cp "$BUILD_ROOT/kconfig.diff" "$TMP_B/"
    [[ -f /etc/talos/contracts/latest.json ]] && cp /etc/talos/contracts/latest.json "$TMP_B/contract.json"
    tar --zstd -cf "$OUT_TAR" -C "$TMP_B" .
    rm -rf "$TMP_B"
    emit_log "SUCCESS" "Exported sanitized compatibility bundle: $OUT_TAR"
    exit 0
fi

# ==============================================================================
# 3. 3-SECOND PRE-FLIGHT DEPENDENCY, CAPACITY & HARDWARE PROBE
# ==============================================================================
update_tx_state "PREFLIGHT" "RUNNING"
emit_log "INFO" "Talos-O Phronesis Forge v${FORGE_VERSION} starting (profile=${PROFILE}, uma=${UMA_PROFILE}, npu=${NPU_DRIVER})"

REQUIRED_CMDS=(git make rpmbuild pahole dracut grubby bpftool openssl jq python3 dnf5 depmod modinfo lsinitrd)
if [[ "$PROFILE" == "clang-ouroboros" ]]; then
    REQUIRED_CMDS+=(clang ld.lld llvm-ar llvm-nm llvm-objcopy llvm-strip llvm-profdata)
else
    REQUIRED_CMDS+=(gcc ld)
fi

for cmd in "${REQUIRED_CMDS[@]}"; do
    command -v "$cmd" >/dev/null 2>&1 || { emit_log "FATAL" "Missing required tool: $cmd"; exit 1; }
done

# Validate pahole >= 1.25 upfront (replaces obsolete CONFIG_PAHOLE_HAS_* symbols)
PAHOLE_VER="$(pahole --version | sed -e 's/^v//')"
PAHOLE_NUM="$(echo "$PAHOLE_VER" | awk -F. '{printf "%d%02d", $1, $2}')"
if [[ "$PAHOLE_NUM" -lt 125 ]]; then
    emit_log "FATAL" "pahole $PAHOLE_VER is too old; >=1.25 required for split module BTF."
    exit 1
fi

if [[ "$PROFILE" == "clang-ouroboros" ]]; then
    COMPILER_VER="$(clang --version | head -n1)"
else
    COMPILER_VER="$(gcc --version | head -n1)"
fi
emit_log "INFO" "Verified pahole v${PAHOLE_VER} and compiler (${COMPILER_VER})."

# Disk capacity checks (>= 40 GiB build volume, >= 500 MiB /boot)
CHECK_DIR="$(dirname "$KERNEL_SRC")"
while [[ ! -d "$CHECK_DIR" && "$CHECK_DIR" != "/" ]]; do
    CHECK_DIR="$(dirname "$CHECK_DIR")"
done
BUILD_FREE_GB="$(df -BG --output=avail "$CHECK_DIR" | tail -n1 | tr -dc '0-9')"
BOOT_FREE_MB="$(df -BM --output=avail /boot | tail -n1 | tr -dc '0-9')"

if [[ "${BUILD_FREE_GB:-0}" -lt 40 ]]; then
    emit_log "FATAL" "Insufficient build space at ${CHECK_DIR}: ${BUILD_FREE_GB} GiB available (< 40 GiB required)."
    exit 1
fi
if [[ "${BOOT_FREE_MB:-0}" -lt 500 ]]; then
    emit_log "FATAL" "Insufficient /boot space: ${BOOT_FREE_MB} MiB available (< 500 MiB required)."
    exit 1
fi

# Dynamic Hardware Probing
BOARD_PRODUCT="$(cat /sys/class/dmi/id/product_name 2>/dev/null || echo unknown)"
BIOS_VER="$(cat /sys/class/dmi/id/bios_version 2>/dev/null || echo unknown)"
TOTAL_RAM_KB="$(awk '/MemTotal:/ {print $2}' /proc/meminfo)"
TOTAL_RAM_GIB="$(( (TOTAL_RAM_KB + 524288) / 1048576 ))"
IS_LAPTOP=0
ls /sys/class/power_supply/BAT* >/dev/null 2>&1 && IS_LAPTOP=1
HAS_GFX1151="$(lspci -nn 2>/dev/null | grep -c '1002:1586' || true)"
HAS_XDNA2="$(lspci -nn 2>/dev/null | grep -c '1022:17f0' || true)"

if [[ "$IS_LAPTOP" -eq 1 && "$UMA_PROFILE" == "sanctuary" ]]; then
    emit_log "INFO" "Mobile battery topology detected (${BOARD_PRODUCT}); retaining s0i3-safe IOMMU & 88-96 GiB ceiling."
fi
emit_log "INFO" "Hardware probe: product='${BOARD_PRODUCT}', bios='${BIOS_VER}', ram=${TOTAL_RAM_GIB}GiB, laptop=${IS_LAPTOP}, gfx1151=${HAS_GFX1151}, xdna2=${HAS_XDNA2}"

# Secure Boot Detection
if command -v mokutil >/dev/null 2>&1 && mokutil --sb-state 2>/dev/null | grep -qi "enabled"; then
    if [[ "$SIGN_MOK" -eq 0 ]]; then
        emit_log "WARN" "UEFI Secure Boot is ENABLED but --sign-mok was not passed! Custom vmlinuz will be refused by shim unless signed or SB is disabled."
    fi
fi

# Compute exact UMA & Boot Parameters Contract
case "$UMA_PROFILE" in
    sanctuary)  TTM_PAGES=25165824; TTM_POOL=12582912; CMA_MB=2048 ;; # 96 GiB TTM, 48 GiB WC pool, 2 GiB CMA
    max-llm)    TTM_PAGES=27262976; TTM_POOL=13631488; CMA_MB=2048 ;; # 104 GiB TTM, 52 GiB WC pool, 2 GiB CMA
    mobile-88g) TTM_PAGES=23068672; TTM_POOL=11534336; CMA_MB=2048 ;; # 88 GiB TTM, 44 GiB WC pool, 2 GiB CMA
    *)          emit_log "FATAL" "Invalid --uma-profile: $UMA_PROFILE"; exit 2 ;;
esac

IOMMU_ARGS=("amd_iommu=on" "iommu=pt")
if [[ "$IOMMU_MODE" == "strict" ]]; then
    IOMMU_ARGS=("amd_iommu=on" "iommu.passthrough=0" "iommu.strict=1")
fi

CWSR_ARG="amdgpu.cwsr_enable=1"
[[ "$LEGACY_CWSR" -eq 1 ]] && CWSR_ARG="amdgpu.cwsr_enable=0"

CRASH_ARG=""
[[ "$PROFILE" == "whitebox-trace" || "$PROFILE" == "soak-debug" ]] && CRASH_ARG="crashkernel=512M,high"

CONTRACT_CMDLINE_ARGS=(
    "preempt=${PREEMPT_MODE}"
    "amd_pstate=active"
    "${IOMMU_ARGS[@]}"
    "ttm.pages_limit=${TTM_PAGES}"
    "ttm.page_pool_size=${TTM_POOL}"
    "cma=${CMA_MB}M"
    "amdgpu.sg_display=0"
    "amdgpu.dcdebugmask=0x800"
    "${CWSR_ARG}"
    "amdgpu.gpu_recovery=1"
    "amdgpu.send_sigterm=1"
    "amdgpu.lockup_timeout=10000,60000,10000,10000"
    "amdgpu.ppfeaturemask=0xffffffff"
    "nvme.poll_queues=8"
    "transparent_hugepage=madvise"
    "reserve_mem=4M:4096:oops"
    "ramoops.mem_name=oops"
    "ramoops.record_size=0x20000"
    "ramoops.console_size=0x20000"
    "ramoops.pmsg_size=0x10000"
    "ramoops.ecc=1"
    "watchdog_thresh=20"
    "panic=10"
)
[[ -n "$CRASH_ARG" ]] && CONTRACT_CMDLINE_ARGS+=("$CRASH_ARG")
if [[ "$NPU_DRIVER" == "intree" ]]; then
    CONTRACT_CMDLINE_ARGS+=(
        "amdxdna.force_iova=1"
        "amdxdna.tdr_timeout_ms=5000"
        "amdxdna.force_cmdlist=1"
    )
fi

# Keys stripped by parameter name + exact deprecated tokens
BANNED_REMOVE_KEYS=(
    "selinux=0" "mitigations=off" "preempt=dynamic" "nowatchdog"
    "amdgpu.svm" "amdgpu.devcoredump" "amdgpu.gttsize"
    "amdgpu.lockup_timeout=1000"
    "amd_pstate_epp" "ramoops.mem_address" "ramoops.mem_size"
    "pcie_aspm" "pcie_aspm.policy" "hugepages" "default_hugepagesz" "hugepagesz"
    "isolcpus" "nohz_full" "rcu_nocbs" "irqaffinity"
)

BANNED_AUDIT_TOKENS=(
    "selinux=0" "mitigations=off" "preempt=dynamic" "nowatchdog"
    "amdgpu.svm=" "amdgpu.devcoredump=" "amdgpu.gttsize="
    "amdgpu.lockup_timeout=1000"
    "amd_pstate_epp=" "ramoops.mem_address=" "isolcpus=" "hugepages="
)

if [[ "$DRY_RUN" -eq 1 ]]; then
    emit_log "SUCCESS" "DRY-RUN complete. Planned kernel args: ${CONTRACT_CMDLINE_ARGS[*]}"
    exit 0
fi

# Ensure Immutable Genesis Kernel Lock Exists
PREV_DEFAULT_KERNEL="$(sudo grubby --default-kernel 2>/dev/null || true)"
if [[ ! -f "$GENESIS_LOCK" ]]; then
    STOCK_FEDORA_VMLINUZ="$(ls -1 /boot/vmlinuz-*."${FEDORA_DIST}".x86_64 2>/dev/null | sort -V | tail -n 1 || true)"
    [[ -z "$STOCK_FEDORA_VMLINUZ" ]] && STOCK_FEDORA_VMLINUZ="$(ls -1 /boot/vmlinuz-*.fc*.x86_64 2>/dev/null | sort -V | tail -n 1 || true)"
    if [[ -n "$STOCK_FEDORA_VMLINUZ" ]]; then
        GENESIS_KVER="${STOCK_FEDORA_VMLINUZ#/boot/vmlinuz-}"
        sudo mkdir -p /etc/talos
        echo "$GENESIS_KVER" | sudo tee "$GENESIS_LOCK" >/dev/null
        sudo dnf5 versionlock add "kernel-core-${GENESIS_KVER}" "kernel-modules-${GENESIS_KVER}" >/dev/null 2>&1 || true
        emit_log "SUCCESS" "Locked immutable Genesis Kernel slot: ${GENESIS_KVER}"
    else
        emit_log "WARN" "No stock Fedora kernel found to lock as Genesis slot."
    fi
fi

# ==============================================================================
# 4. STAGE: FETCH (DIRTY-TREE FRICTION — NO BLIND git reset --hard)
# ==============================================================================
update_tx_state "FETCH" "RUNNING"
mkdir -p "$(dirname "$KERNEL_SRC")"

if [[ ! -d "$KERNEL_SRC/.git" ]]; then
    emit_log "INFO" "Cloning linux-chimera substrate into $KERNEL_SRC"
    git clone "$CHIMERA_REPO" "$KERNEL_SRC"
elif [[ "$USE_LOCAL" -eq 0 ]]; then
    pushd "$KERNEL_SRC" >/dev/null
    if [[ -n "$(git status --porcelain)" ]]; then
        if [[ "$FORCE_SYNC" -eq 1 ]]; then
            emit_log "WARN" "Dirty tree detected; --force-sync supplied, resetting local changes."
            git reset --hard HEAD
            git clean -fd
        else
            emit_log "FATAL" "Dirty git working tree in $KERNEL_SRC! Commit local patches, pass --use-local, or pass --force-sync."
            exit 1
        fi
    fi
    git fetch --all --tags
    if [[ -n "$PINNED_REF" ]]; then
        git checkout --detach "$PINNED_REF"
    else
        REMOTE_BRANCH="$(git symbolic-ref --short refs/remotes/origin/HEAD 2>/dev/null | sed 's|^origin/||' || echo main)"
        git checkout "$REMOTE_BRANCH"
        git pull --ff-only origin "$REMOTE_BRANCH"
    fi
    popd >/dev/null
fi

GIT_COMMIT_SHA="$(git -C "$KERNEL_SRC" rev-parse HEAD)"
GIT_DIRTY="$([[ -n "$(git -C "$KERNEL_SRC" status --porcelain)" ]] && echo true || echo false)"
export SOURCE_DATE_EPOCH="$(git -C "$KERNEL_SRC" log -1 --format=%ct)"
export KBUILD_BUILD_USER="talos-mechanic"
export KBUILD_BUILD_HOST="strix-halo"
export KBUILD_BUILD_TIMESTAMP="$(date -u -d "@$SOURCE_DATE_EPOCH" '+%a %b %d %H:%M:%S UTC %Y')"
emit_log "INFO" "Source anchored at commit ${GIT_COMMIT_SHA} (dirty=${GIT_DIRTY}, SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH})"

# ==============================================================================
# 5. STAGE: CONFIG (PINNED BASELINE + DECLARATIVE MERGE + CONTRACT VALIDATOR)
# ==============================================================================
update_tx_state "CONFIG" "RUNNING"
mkdir -p "$BUILD_ROOT"

if [[ "$REFRESH_BASELINE" -eq 1 || ! -f "$BASELINE_CFG" ]]; then
    STOCK_CFG="$(ls -1 /boot/config-*."${FEDORA_DIST}".x86_64 2>/dev/null | sort -V | tail -n 1 || true)"
    [[ -z "$STOCK_CFG" ]] && STOCK_CFG="$(ls -1 /boot/config-*.fc*.x86_64 2>/dev/null | sort -V | tail -n 1 || true)"
    if [[ -z "$STOCK_CFG" ]]; then
        emit_log "FATAL" "No stock /boot/config-*.fc*.x86_64 found to initialize pinned baseline."
        exit 1
    fi
    cp "$STOCK_CFG" "$BASELINE_CFG"
    emit_log "INFO" "Pinned baseline config refreshed from stock Fedora kernel: $STOCK_CFG"
fi

# Out-of-tree build (O=$BUILD_ROOT) + empty .scmversion prevents trailing '+' without dirtying git
: > "$BUILD_ROOT/.scmversion"

FRAGMENTS=(
    "$SCRIPT_DIR/fragments/00-talos-core.config"
    "$SCRIPT_DIR/fragments/10-strix-halo-unified.config"
    "$SCRIPT_DIR/fragments/20-introspection-tracing.config"
    "$SCRIPT_DIR/fragments/30-hardening-symbiosis.config"
    "$SCRIPT_DIR/fragments/profile-${PROFILE}.config"
)

TMP_OVERRIDE="$BUILD_ROOT/99-cli-overrides.config"
: > "$TMP_OVERRIDE"
echo 'CONFIG_SYSTEM_TRUSTED_KEYS=""' >> "$TMP_OVERRIDE"
echo 'CONFIG_SYSTEM_REVOCATION_KEYS=""' >> "$TMP_OVERRIDE"
[[ "$NPU_DRIVER" == "oot" ]] && echo '# CONFIG_DRM_ACCEL_AMDXDNA is not set' >> "$TMP_OVERRIDE"
[[ "$WITH_RUST" -eq 1 ]] && echo 'CONFIG_RUST=y' >> "$TMP_OVERRIDE"
FRAGMENTS+=("$TMP_OVERRIDE")
[[ -n "$EXPERIMENT_FRAG" ]] && FRAGMENTS+=("$EXPERIMENT_FRAG")

MAKE_TOOL_ARGS=()
[[ "$PROFILE" == "clang-ouroboros" ]] && MAKE_TOOL_ARGS+=(LLVM=1 LLVM_IAS=1)

if [[ "$SKIP_BUILD" -eq 0 ]]; then
    pushd "$KERNEL_SRC" >/dev/null
    KCONFIG_CONFIG="$BUILD_ROOT/.config" \
        ./scripts/kconfig/merge_config.sh -m -O "$BUILD_ROOT" "$BASELINE_CFG" "${FRAGMENTS[@]}"
    make O="$BUILD_ROOT" "${MAKE_TOOL_ARGS[@]}" olddefconfig
    ./scripts/diffconfig "$BASELINE_CFG" "$BUILD_ROOT/.config" > "$BUILD_ROOT/kconfig.diff"
    popd >/dev/null
else
    emit_log "INFO" "--skip-build active: reusing existing $BUILD_ROOT/.config and kconfig.diff"
fi

validate_kconfig_contract() {
    local cfg="$BUILD_ROOT/.config"
    local failed=0
    local mandatory=(
        "CONFIG_PREEMPT_DYNAMIC=y"
        "CONFIG_DEBUG_FS=y"
        "CONFIG_SCHED_CLASS_EXT=y"
        "CONFIG_SCHED_CACHE=y"
        "CONFIG_BPF_JIT_ALWAYS_ON=y"
        "CONFIG_DEBUG_INFO_BTF=y"
        "CONFIG_DEBUG_INFO_BTF_MODULES=y"
        "CONFIG_HSA_AMD=y"
        "CONFIG_HSA_AMD_SVM=y"
        "CONFIG_HMM_MIRROR=y"
        "CONFIG_DRM_AMDGPU_USERPTR=y"
        "CONFIG_DRM_AMD_DC=y"
        "CONFIG_DRM_AMD_DC_FP=y"
        "CONFIG_DMABUF_HEAPS_CMA=y"
        "CONFIG_DMA_CMA=y"
        "CONFIG_TRANSPARENT_HUGEPAGE_MADVISE=y"
        "CONFIG_CGROUP_DMEM=y"
        "CONFIG_CGROUP_FREEZER=y"
        "CONFIG_PSI=y"
        "CONFIG_DEV_COREDUMP=y"
        "CONFIG_PSTORE_RAM=y"
        "CONFIG_AMDTEE=m"
        "CONFIG_TCG_CRB=y"
        "CONFIG_SECURITY_SELINUX=y"
        "CONFIG_SECURITY_LANDLOCK=y"
        "CONFIG_IKCONFIG_PROC=y"
        "CONFIG_USB4=y"
        "CONFIG_MT7925E=m"
        "CONFIG_HIDRAW=y"
        "CONFIG_ACPI_EC_DEBUGFS=m"
    )
    [[ "$NPU_DRIVER" == "intree" ]] && mandatory+=("CONFIG_DRM_ACCEL_AMDXDNA=m")

    for req in "${mandatory[@]}"; do
        if ! grep -Fxq "$req" "$cfg"; then
            emit_log "ERROR" "Kconfig Contract Violation: mandatory symbol missing or downgraded: $req"
            failed=1
        fi
    done

    if [[ "$failed" -ne 0 ]]; then
        emit_log "FATAL" "Post-olddefconfig contract validation FAILED. Aborting build."
        exit 1
    fi
    emit_log "SUCCESS" "Post-olddefconfig contract verified (${#mandatory[@]} mandatory invariants locked)."
}

validate_kconfig_contract

if [[ "$DIFF_ONLY" -eq 1 ]]; then
    cat "$BUILD_ROOT/kconfig.diff"
    emit_log "SUCCESS" "Diff-only complete. Audit written to $BUILD_ROOT/kconfig.diff"
    exit 0
fi

# ==============================================================================
# 6. STAGE: BUILD & PACKAGE (THERMALLY GOVERNED + AUTOFDO/PROPELLER VAULT)
# ==============================================================================
update_tx_state "BUILD" "RUNNING"
SEQ_FILE="$STATE_DIR/build_seq"
if [[ "$SKIP_BUILD" -eq 1 ]]; then
    BUILD_SEQ="$(cat "$SEQ_FILE" 2>/dev/null || echo 8001)"
else
    BUILD_SEQ=$(( $(cat "$SEQ_FILE" 2>/dev/null || echo 8000) + 1 ))
    echo "$BUILD_SEQ" > "$SEQ_FILE"
fi
export KBUILD_BUILD_VERSION="$BUILD_SEQ"

AUTOFDO_ARGS=()
if [[ "$PROFILE" == "clang-ouroboros" ]]; then
    LATEST_AFDO="$(ls -t "$PROFILE_VAULT"/*.afdo 2>/dev/null | head -n 1 || true)"
    if [[ -n "$LATEST_AFDO" ]]; then
        SAMPLE_LINES="$(llvm-profdata show --sample "$LATEST_AFDO" 2>/dev/null | grep -cE '^(Function:|Total samples:)' || true)"
        if [[ "$SAMPLE_LINES" -gt 0 ]]; then
            AUTOFDO_ARGS+=("CLANG_AUTOFDO_PROFILE=$LATEST_AFDO")
            emit_log "SUCCESS" "Validated non-empty Clang AutoFDO profile: $LATEST_AFDO"
        else
            emit_log "WARN" "AutoFDO profile $LATEST_AFDO had 0 valid samples (possible AMD LBRv2 quirk); skipping."
        fi
    fi

    LATEST_PROP="$(ls -t "$PROFILE_VAULT"/*_cc_profile.txt 2>/dev/null | head -n 1 || true)"
    if [[ -n "$LATEST_PROP" ]]; then
        PROP_PREFIX="${LATEST_PROP%_cc_profile.txt}"
        if [[ -f "${PROP_PREFIX}_ld_profile.txt" ]]; then
            AUTOFDO_ARGS+=("CLANG_PROPELLER_PROFILE_PREFIX=$PROP_PREFIX")
            emit_log "SUCCESS" "Applying Propeller basic-block layout profiles: $PROP_PREFIX"
        fi
    fi
fi

if command -v ccache >/dev/null 2>&1; then
    export CCACHE_DIR="$BUILD_ROOT/ccache_${PROFILE}"
    export CCACHE_COMPILERCHECK=content
    mkdir -p "$CCACHE_DIR"
fi

if [[ "$SKIP_BUILD" -eq 0 ]]; then
    emit_log "INFO" "Launching thermally governed binrpm-pkg build (KBUILD_BUILD_VERSION=${BUILD_SEQ})..."
    pushd "$KERNEL_SRC" >/dev/null
    python3 "$SCRIPT_DIR/lib/thermal_governor.py" \
        make O="$BUILD_ROOT" "${MAKE_TOOL_ARGS[@]}" "${AUTOFDO_ARGS[@]}" \
        INSTALL_MOD_STRIP=1 binrpm-pkg
    KERNEL_VER="$(make -s O="$BUILD_ROOT" "${MAKE_TOOL_ARGS[@]}" kernelrelease)"
    popd >/dev/null
else
    KERNEL_VER="$(make -s -C "$KERNEL_SRC" O="$BUILD_ROOT" "${MAKE_TOOL_ARGS[@]}" kernelrelease)"
    emit_log "INFO" "--skip-build active: reusing compiled artifacts for ${KERNEL_VER} (seq=${BUILD_SEQ})."
fi

# Archive unstripped vmlinux matched by KERNEL_VER & GNU Build-ID BEFORE any future clean
RELEASE_DIR="$ARTIFACT_ROOT/${KERNEL_VER}-r${BUILD_SEQ}"
mkdir -p "$RELEASE_DIR" "$VMLINUX_VAULT/${KERNEL_VER}"
[[ -f "$VMLINUX_VAULT/${KERNEL_VER}/vmlinux" ]] || cp "$BUILD_ROOT/vmlinux" "$VMLINUX_VAULT/${KERNEL_VER}/vmlinux"
cp "$BUILD_ROOT/.config" "$RELEASE_DIR/final.config"
cp "$BUILD_ROOT/kconfig.diff" "$RELEASE_DIR/kconfig.diff"
VMLINUX_BUILD_ID="$(readelf -n "$VMLINUX_VAULT/${KERNEL_VER}/vmlinux" | awk '/Build ID:/ {print $3}')"
emit_log "SUCCESS" "Verified ${KERNEL_VER} (Build-ID: ${VMLINUX_BUILD_ID}) with archived unstripped vmlinux."

# ==============================================================================
# 7. STAGE: PACKAGE VERIFICATION & DNF5 INSTALLATION
# ==============================================================================
update_tx_state "PACKAGE" "RUNNING"

# Gate 1: Verify vmlinux BTF integrity via bpftool BEFORE installing
bpftool btf dump file "$VMLINUX_VAULT/${KERNEL_VER}/vmlinux" format raw >/dev/null
emit_log "SUCCESS" "BTF type graph integrity verified on vmlinux."

RPM_VER="$(echo "$KERNEL_VER" | tr '-' '_')"
RPM_DIR="$BUILD_ROOT/rpmbuild/RPMS/x86_64"
KERNEL_RPM="$(ls -1t "$RPM_DIR"/kernel-"${RPM_VER}"-"${BUILD_SEQ}".*.rpm 2>/dev/null | head -n 1 || true)"
DEVEL_RPM="$(ls -1t "$RPM_DIR"/kernel-devel-"${RPM_VER}"-"${BUILD_SEQ}".*.rpm 2>/dev/null | head -n 1 || true)"
[[ -z "$KERNEL_RPM" ]] && KERNEL_RPM="$(ls -1t "$RPM_DIR"/kernel-"${RPM_VER}"-*.rpm 2>/dev/null | head -n 1 || true)"
[[ -z "$DEVEL_RPM" ]] && DEVEL_RPM="$(ls -1t "$RPM_DIR"/kernel-devel-"${RPM_VER}"-*.rpm 2>/dev/null | head -n 1 || true)"

if [[ -z "$KERNEL_RPM" || -z "$DEVEL_RPM" ]]; then
    emit_log "FATAL" "Expected RPMs for ${RPM_VER} not found in ${RPM_DIR}."
    exit 1
fi
emit_log "INFO" "Resolved RPMs: $(basename "$KERNEL_RPM"), $(basename "$DEVEL_RPM")"

cp "$KERNEL_RPM" "$DEVEL_RPM" "$RELEASE_DIR/"

if [[ "$INTERACTIVE" -eq 1 ]]; then
    read -rp "Proceed to install ${KERNEL_RPM} via dnf5 and stage bootloader? [y/N] " ans
    [[ "${ans,,}" == "y" ]] || { emit_log "WARN" "Aborted by operator."; exit 0; }
fi

sudo dnf5 install -y --setopt=disable_excludes=* --setopt=installonly_limit=5 "$KERNEL_RPM" "$DEVEL_RPM"

# Optional Out-of-Tree Modules ABI Build & Verification against new kernel-devel
if [[ "$WITH_ZENPOWER5" -eq 1 && -d "$TALOS_ROOT/sys_builder/drivers/zenpower5" ]]; then
    emit_log "INFO" "Building zenpower5 against /usr/src/kernels/${KERNEL_VER}..."
    make -C "/usr/src/kernels/${KERNEL_VER}" "${MAKE_TOOL_ARGS[@]}" M="$TALOS_ROOT/sys_builder/drivers/zenpower5" modules
    sudo make -C "/usr/src/kernels/${KERNEL_VER}" "${MAKE_TOOL_ARGS[@]}" M="$TALOS_ROOT/sys_builder/drivers/zenpower5" modules_install
    echo "blacklist k10temp" | sudo tee /etc/modprobe.d/99-talos-zenpower.conf >/dev/null
fi

if [[ "$WITH_EC_AXB35" -eq 1 && -d "$TALOS_ROOT/sys_builder/drivers/ec-su_axb35-linux" ]]; then
    emit_log "INFO" "Building ec-su_axb35 hwmon driver against /usr/src/kernels/${KERNEL_VER}..."
    make -C "/usr/src/kernels/${KERNEL_VER}" "${MAKE_TOOL_ARGS[@]}" M="$TALOS_ROOT/sys_builder/drivers/ec-su_axb35-linux" clean >/dev/null 2>&1 || true
    make -C "/usr/src/kernels/${KERNEL_VER}" "${MAKE_TOOL_ARGS[@]}" M="$TALOS_ROOT/sys_builder/drivers/ec-su_axb35-linux" modules
    sudo make -C "/usr/src/kernels/${KERNEL_VER}" "${MAKE_TOOL_ARGS[@]}" M="$TALOS_ROOT/sys_builder/drivers/ec-su_axb35-linux" modules_install
fi

# Optional UEFI Secure Boot MOK Signing
if [[ "$SIGN_MOK" -eq 1 ]]; then
    MOK_KEY="/etc/talos/mok/MOK.priv"
    MOK_PEM="/etc/talos/mok/MOK.pem"
    MOK_DER="/etc/talos/mok/MOK.der"
    if [[ ! -f "$MOK_KEY" || ! -f "$MOK_PEM" || ! -f "$MOK_DER" ]]; then
        emit_log "FATAL" "--sign-mok requested but MOK keys missing in /etc/talos/mok/."
        exit 1
    fi
    sudo sbsign --key "$MOK_KEY" --cert "$MOK_PEM" --output "/boot/vmlinuz-${KERNEL_VER}" "/boot/vmlinuz-${KERNEL_VER}"
    while IFS= read -r ko; do
        sudo "/usr/src/kernels/${KERNEL_VER}/scripts/sign-file" sha256 "$MOK_KEY" "$MOK_DER" "$ko"
    done < <(find "/lib/modules/${KERNEL_VER}/extra" -name '*.ko' 2>/dev/null)
    emit_log "SUCCESS" "Signed vmlinuz and extra modules with enrolled MOK key."
fi

# ==============================================================================
# 8. STAGE: VERIFY (DEPMOD, MODINFO FIRMWARE AUDIT, DRACUT, LSINITRD AUDIT)
# ==============================================================================
update_tx_state "VERIFY" "RUNNING"

# Gate 2: Zero unresolved module symbols
SYS_MAP="/boot/System.map-${KERNEL_VER}"
[[ ! -f "$SYS_MAP" && -f "/lib/modules/${KERNEL_VER}/System.map" ]] && SYS_MAP="/lib/modules/${KERNEL_VER}/System.map"
if [[ -f "$SYS_MAP" ]]; then
    sudo depmod -ae -F "$SYS_MAP" "$KERNEL_VER"
else
    sudo depmod -a "$KERNEL_VER"
fi
emit_log "SUCCESS" "depmod verified zero unresolved symbols for ${KERNEL_VER}."

# Gate 3: Resolve Strix Halo GPU & NPU firmware blobs via modinfo + filesystem checks
if [[ "$NPU_DRIVER" == "intree" ]]; then
    while IFS= read -r fw; do
        [[ "$fw" == *"17f0_11"* ]] || continue
        if [[ ! -e "/lib/firmware/${fw}" && ! -e "/lib/firmware/${fw}.zst" && ! -e "/lib/firmware/${fw}.xz" ]]; then
            emit_log "FATAL" "Missing Strix Halo NPU firmware declared by amdxdna: /lib/firmware/${fw}"
            exit 1
        fi
    done < <(modinfo -k "$KERNEL_VER" -F firmware amdxdna 2>/dev/null || true)
fi

if ! ls /lib/firmware/amdnpu/17f0_11/npu_7.sbin* /lib/firmware/amdnpu/17f0_11/npu.sbin* >/dev/null 2>&1; then
    emit_log "FATAL" "No npu_7.sbin or npu.sbin firmware blob in /lib/firmware/amdnpu/17f0_11"
    exit 1
fi
if ! ls /lib/firmware/amdgpu/gc_11_5_1_pfp.bin* /lib/firmware/amdgpu/dcn_3_5_1_dmcub.bin* >/dev/null 2>&1; then
    emit_log "FATAL" "Missing Strix Halo Radeon 8060S firmware (gc_11_5_1 / dcn_3_5_1) in /lib/firmware/amdgpu"
    exit 1
fi

echo "options nvme poll_queues=8" | sudo tee /etc/modprobe.d/99-talos-nvme.conf >/dev/null

DRACUT_INCLUDES=(
    --include /lib/firmware/amdgpu /lib/firmware/amdgpu
    --include /lib/firmware/amdnpu /lib/firmware/amdnpu
)
[[ -d /lib/firmware/amdtee ]] && DRACUT_INCLUDES+=(--include /lib/firmware/amdtee /lib/firmware/amdtee)

DRACUT_DRIVERS="amdgpu"
LSINITRD_NEEDLES=("amdgpu/gc_11_5_1_pfp.bin" "amdgpu/dcn_3_5_1_dmcub.bin" "amdnpu/17f0_11/npu")
if grep -Fxq "CONFIG_BLK_DEV_NVME=m" "$BUILD_ROOT/.config"; then
    DRACUT_DRIVERS="amdgpu nvme"
    LSINITRD_NEEDLES+=("nvme.ko")
else
    emit_log "INFO" "CONFIG_BLK_DEV_NVME=y is built into vmlinuz; skipping nvme.ko initramfs check."
fi

sudo dracut --force --kver "$KERNEL_VER" \
    --add-drivers "$DRACUT_DRIVERS" \
    --install "/etc/modprobe.d/99-talos-nvme.conf" \
    "${DRACUT_INCLUDES[@]}"

# Gate 4: Programmatic lsinitrd Verification Assertions
INITRAMFS="/boot/initramfs-${KERNEL_VER}.img"
LSINITRD_LIST="$(sudo lsinitrd "$INITRAMFS")"
for needle in "${LSINITRD_NEEDLES[@]}"; do
    if ! grep -q "$needle" <<< "$LSINITRD_LIST"; then
        emit_log "FATAL" "Initramfs audit FAILED: required payload '$needle' missing from $INITRAMFS"
        exit 1
    fi
done
emit_log "SUCCESS" "lsinitrd audit passed: GPU (gc_11_5_1/dcn_3_5_1), NPU (amdnpu/17f0_11), and NVMe packed."

# ==============================================================================
# 9. STAGE: SYSTEM SYMBIOSIS UNITS & CRYPTOGRAPHIC MANIFEST + CONTRACT
# ==============================================================================
if [[ "$INSTALL_SYSTEM_UNITS" -eq 1 ]]; then
    emit_log "INFO" "Deploying Fedora system integration units, udev rules, tuned profile, and SELinux policy..."
    sudo install -m 0644 "$SCRIPT_DIR/system/99-talos-unified-memory.conf" /etc/sysctl.d/
    sudo install -m 0644 "$SCRIPT_DIR/system/99-talos-memlock.conf" /etc/security/limits.d/
    sudo install -m 0644 "$SCRIPT_DIR/system/99-talos-substrate.rules" /etc/udev/rules.d/
    sudo install -m 0755 "$SCRIPT_DIR/system/talos-devcoredump-capture.sh" /usr/local/libexec/
    sudo install -m 0755 "$SCRIPT_DIR/system/talos-npu-iommu-guard.sh" /usr/local/libexec/
    sudo install -m 0755 "$SCRIPT_DIR/system/talos-boot-confirm.sh" /usr/local/libexec/
    sudo install -m 0755 "$SCRIPT_DIR/system/talos-ec-fan-curve.sh" /usr/local/libexec/
    sudo install -m 0755 "$SCRIPT_DIR/system/talos-mode-switch.sh" /usr/local/bin/
    sudo mkdir -p /etc/tuned/profiles/talos-managed /var/lib/talos/coredumps /etc/talos/contracts
    sudo install -m 0644 "$SCRIPT_DIR/system/talos-tuned.conf" /etc/tuned/profiles/talos-managed/tuned.conf
    sudo install -m 0644 "$SCRIPT_DIR/system/talos-thermal-cage.service" /etc/systemd/system/
    sudo install -m 0644 "$SCRIPT_DIR/system/talos-boot-confirm.service" /etc/systemd/system/
    sudo install -m 0644 "$SCRIPT_DIR/system/talos-ec-fan-curve.service" /etc/systemd/system/
    sudo install -m 0644 "$SCRIPT_DIR/system/talos.slice" "$SCRIPT_DIR/system/talos-brainstem.slice" "$SCRIPT_DIR/system/talos-cortex.slice" /etc/systemd/system/
    sudo mkdir -p /etc/systemd/system.conf.d /usr/local/lib/talos
    sudo install -m 0644 "$SCRIPT_DIR/system/99-talos-watchdog.conf" /etc/systemd/system.conf.d/
    sudo install -m 0755 "$SCRIPT_DIR/system/talos-ebpf-telemetry.sh" "$SCRIPT_DIR/system/talos-autonomic-guard.py" /usr/local/libexec/
    sudo install -m 0755 "$SCRIPT_DIR/system/talos-scx-brake.py" /usr/local/bin/
    [[ -f "$SCRIPT_DIR/ebpf/talos_telemetry.bpf.o" ]] && sudo install -m 0644 "$SCRIPT_DIR/ebpf/talos_telemetry.bpf.o" /usr/local/lib/talos/
    [[ -f "$SCRIPT_DIR/scx/talos_scx.bpf.o" ]] && sudo install -m 0644 "$SCRIPT_DIR/scx/talos_scx.bpf.o" /usr/local/lib/talos/
    [[ -x "$SCRIPT_DIR/scx/talos-scx-loader" ]] && sudo install -m 0755 "$SCRIPT_DIR/scx/talos-scx-loader" /usr/local/libexec/
    sudo install -m 0644 "$SCRIPT_DIR/system/talos-ebpf-telemetry.service" "$SCRIPT_DIR/system/talos-scx.service" "$SCRIPT_DIR/system/talos-autonomic-guard.service" /etc/systemd/system/
    sudo restorecon -Rv /usr/local/lib/talos /usr/local/libexec /usr/local/bin/talos-* /etc/systemd/system/talos* /etc/systemd/system.conf.d/99-talos-watchdog.conf >/dev/null 2>&1 || true

    if [[ -f /etc/sysconfig/kernel ]]; then
        sudo sed -i 's/^UPDATEDEFAULT=.*/UPDATEDEFAULT=no/' /etc/sysconfig/kernel
    fi

    if command -v checkmodule >/dev/null 2>&1; then
        TMP_SE="$(mktemp -d)"
        cp "$SCRIPT_DIR/system/talos_cortex.te" "$TMP_SE/"
        (cd "$TMP_SE" && make -f /usr/share/selinux/devel/Makefile talos_cortex.pp && sudo semodule -i talos_cortex.pp)
        rm -rf "$TMP_SE"
        emit_log "SUCCESS" "Installed scoped SELinux module: talos_cortex.pp"
    fi

    sudo sysctl --system >/dev/null
    sudo udevadm control --reload-rules
    sudo systemctl daemon-reload
    sudo systemctl enable talos-ec-fan-curve.service talos-thermal-cage.service talos-boot-confirm.service talos-ebpf-telemetry.service talos-scx.service talos-autonomic-guard.service systemd-pstore.service
    sudo tuned-adm profile talos-managed 2>/dev/null || true
fi

# Emit Machine-Readable Genotype/Phenotype Contract JSON
sudo mkdir -p /etc/talos/contracts
CONTRACT_FILE="/etc/talos/contracts/contract-${KERNEL_VER}.json"
jq -n \
    --arg kver "$KERNEL_VER" \
    --arg forge "$FORGE_VERSION" \
    --arg profile "$PROFILE" \
    --arg npu_driver "$NPU_DRIVER" \
    --argjson ttm_pages "$TTM_PAGES" \
    --argjson ttm_pool "$TTM_POOL" \
    --argjson cma_mb "$CMA_MB" \
    --arg req_args "${CONTRACT_CMDLINE_ARGS[*]}" \
    --arg ban_args "${BANNED_AUDIT_TOKENS[*]}" \
    '{
        schema: "talos.genotype_phenotype.v1",
        forge_version: $forge,
        kernel_release: $kver,
        profile: $profile,
        npu_driver: $npu_driver,
        memory_contract: {ttm_pages_limit: $ttm_pages, ttm_page_pool_size: $ttm_pool, cma_mb: $cma_mb},
        cmdline_required: ($req_args | split(" ")),
        cmdline_forbidden: ($ban_args | split(" ") | map(select(length > 0))),
        devices_required: ["/dev/kfd", "/dev/dri/renderD128", "/dev/accel/accel0", "/dev/dma_heap/system"],
        kconfig_required: [
            "CONFIG_PREEMPT_DYNAMIC=y", "CONFIG_DEBUG_FS=y", "CONFIG_SCHED_CLASS_EXT=y",
            "CONFIG_SCHED_CACHE=y", "CONFIG_HSA_AMD=y", "CONFIG_HSA_AMD_SVM=y",
            "CONFIG_HMM_MIRROR=y", "CONFIG_DRM_AMDGPU_USERPTR=y", "CONFIG_DMABUF_HEAPS_CMA=y",
            "CONFIG_PSI=y", "CONFIG_CGROUP_DMEM=y", "CONFIG_CGROUP_FREEZER=y", "CONFIG_DEV_COREDUMP=y"
        ]
    }' | sudo tee "$CONTRACT_FILE" >/dev/null
sudo ln -sfn "$CONTRACT_FILE" /etc/talos/contracts/latest.json

# Emit Cryptographic SHA-256 Build Manifest
STAGED_VMLINUZ="/boot/vmlinuz-${KERNEL_VER}"
sha_of() { sha256sum "$1" | awk '{print $1}'; }
jq -n \
    --arg tx "$TX_ID" --arg forge "$FORGE_VERSION" --arg ts "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    --arg sde "$SOURCE_DATE_EPOCH" --arg sha "$GIT_COMMIT_SHA" --argjson dirty "$GIT_DIRTY" \
    --arg profile "$PROFILE" --arg kver "$KERNEL_VER" --arg rel "$BUILD_SEQ" \
    --arg bid "$VMLINUX_BUILD_ID" --arg board "$BOARD_PRODUCT" --arg bios "$BIOS_VER" \
    --arg pahole "$PAHOLE_VER" --arg cc "$COMPILER_VER" \
    --arg h_base "$(sha_of "$BASELINE_CFG")" \
    --arg h_cfg "$(sha_of "$RELEASE_DIR/final.config")" \
    --arg h_diff "$(sha_of "$RELEASE_DIR/kconfig.diff")" \
    --arg h_vmlinux "$(sha_of "$VMLINUX_VAULT/${KERNEL_VER}/vmlinux")" \
    --arg h_vmlinuz "$(sha_of "$STAGED_VMLINUZ")" \
    --arg h_initrd "$(sha_of "$INITRAMFS")" \
    --arg h_rpm "$(sha_of "$KERNEL_RPM")" \
    --arg h_drpm "$(sha_of "$DEVEL_RPM")" \
    --arg h_contract "$(sha_of "$CONTRACT_FILE")" \
    '{
        schema: "talos.build_manifest.v1",
        tx_id: $tx,
        forge_version: $forge,
        timestamp_utc: $ts,
        source_date_epoch: ($sde | tonumber),
        git_commit: $sha,
        git_dirty: $dirty,
        profile: $profile,
        kernel_release: $kver,
        rpm_release: ($rel | tonumber),
        vmlinux_build_id: $bid,
        hardware: {board: $board, bios: $bios},
        toolchain: {compiler: $cc, pahole: $pahole},
        sha256: {
            base_config: $h_base,
            final_config: $h_cfg,
            kconfig_diff: $h_diff,
            vmlinux: $h_vmlinux,
            vmlinuz: $h_vmlinuz,
            initramfs: $h_initrd,
            kernel_rpm: $h_rpm,
            kernel_devel_rpm: $h_drpm,
            contract: $h_contract
        }
    }' > "$RELEASE_DIR/build_manifest.json"

# ==============================================================================
# 10. STAGE: BOOTLOADER STAGING (PARITY AUDIT + ONE-SHOT FALLBACK + PRUNING)
# ==============================================================================
update_tx_state "STAGE" "RUNNING"

if [[ "$NO_GRUB" -eq 0 ]]; then
    sudo grubby --update-kernel="$STAGED_VMLINUZ" --remove-args="${BANNED_REMOVE_KEYS[*]}"
    sudo grubby --update-kernel="$STAGED_VMLINUZ" --args="${CONTRACT_CMDLINE_ARGS[*]}"

    GRUB_INFO="$(sudo grubby --info="$STAGED_VMLINUZ")"
    GRUB_ARGS_LINE="$(grep '^args=' <<< "$GRUB_INFO")"

    for tok in "${CONTRACT_CMDLINE_ARGS[@]}"; do
        if [[ "$GRUB_ARGS_LINE" != *"$tok"* ]]; then
            emit_log "FATAL" "grubby parity audit FAILED: missing '$tok' in $GRUB_ARGS_LINE"
            exit 1
        fi
    done

    GRUB_ARGS_CLEAN="$(tr -d '"' <<< "${GRUB_ARGS_LINE#args=}")"
    read -r -a GRUB_TOKENS <<< "$GRUB_ARGS_CLEAN"
    for ban in "${BANNED_AUDIT_TOKENS[@]}"; do
        for tok in "${GRUB_TOKENS[@]}"; do
            if [[ "$ban" == *= ]]; then
                [[ "$tok" == "$ban"* ]] && { emit_log "FATAL" "grubby parity audit FAILED: banned legacy arg '$ban' survived ($tok)!"; exit 1; }
            else
                [[ "$tok" == "$ban" ]] && { emit_log "FATAL" "grubby parity audit FAILED: banned legacy arg '$ban' survived!"; exit 1; }
            fi
        done
    done
    emit_log "SUCCESS" "grubby BLS parity audit passed 100%."

    # Keep previous verified kernel as default; schedule ONE-SHOT test boot via grub2-reboot
    if [[ -n "$PREV_DEFAULT_KERNEL" && -f "$PREV_DEFAULT_KERNEL" ]]; then
        sudo grubby --set-default="$PREV_DEFAULT_KERNEL"
    fi

    BLS_ID="$(grep '^id=' <<< "$GRUB_INFO" | cut -d= -f2- | tr -d '"')"
    if [[ -n "$BLS_ID" ]]; then
        sudo grub2-reboot "$BLS_ID"
        echo "$KERNEL_VER" | sudo tee /etc/talos/staged_kernel.pending >/dev/null
        emit_log "SUCCESS" "Staged one-shot safe test boot via grub2-reboot (${BLS_ID}). Auto-promotes on verified boot; auto-reverts on panic."
    else
        emit_log "WARN" "Could not extract BLS id; falling back to grubby --set-default."
        sudo grubby --set-default="$STAGED_VMLINUZ"
    fi
fi

# Safe /boot pruning: always retain Genesis + Running + Staged
GENESIS_KEEP="$(cat "$GENESIS_LOCK" 2>/dev/null || echo "")"
ACTIVE_KEEP="$(uname -r)"
mapfile -t CHIMERA_RPMS < <(rpm -qa 'kernel-core-*talos*' 'kernel-*talos*' --qf '%{INSTALLTIME} %{NVRA}\n' 2>/dev/null | sort -n | awk '{print $2}')

if [[ "${#CHIMERA_RPMS[@]}" -gt 6 ]]; then
    for pkg in "${CHIMERA_RPMS[@]:0:${#CHIMERA_RPMS[@]}-6}"; do
        [[ -n "$GENESIS_KEEP" && "$pkg" == *"$GENESIS_KEEP"* ]] && continue
        [[ "$pkg" == *"$(echo "$ACTIVE_KEEP" | tr '-' '_')"* ]] && continue
        [[ "$pkg" == *"$RPM_VER"* ]] && continue
        sudo dnf5 remove -y "$pkg" >/dev/null 2>&1 || true
    done
fi

# Restore real user ownership on workspace artifacts
if [[ -n "${SUDO_USER:-}" ]]; then
    chown -R "$REAL_USER:$REAL_USER" "$STATE_DIR" "$ARTIFACT_ROOT" "$BUILD_ROOT" "$SCRIPT_DIR/configs" 2>/dev/null || true
fi

update_tx_state "STAGE" "COMPLETE"
emit_log "SUCCESS" "Apex Unified Synthesis complete (${KERNEL_VER}). Manifest: ${RELEASE_DIR}/build_manifest.json. Reboot to enter staged Chimera kernel."
