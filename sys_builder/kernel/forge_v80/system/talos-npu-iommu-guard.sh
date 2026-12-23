#!/usr/bin/env bash
# /usr/local/libexec/talos-npu-iommu-guard.sh
# Experimental opt-in helper for Strix Halo (1022:17f0) OGC #39 identity-domain IO_PAGE_FAULTS:
# Switches ONLY the NPU's IOMMU group from 'identity' -> 'DMA-FQ' without disabling SoC IOMMU.
set -euo pipefail
NPU_PCI="$(lspci -D -d 1022:17f0 | awk '{print $1}' | head -n 1 || true)"
[[ -z "$NPU_PCI" ]] && exit 0
GRP_PATH="$(readlink -f "/sys/bus/pci/devices/${NPU_PCI}/iommu_group" 2>/dev/null || true)"
[[ -z "$GRP_PATH" || ! -w "${GRP_PATH}/type" ]] && exit 0

if [[ "$(cat "${GRP_PATH}/type")" == "identity" ]]; then
    echo "$NPU_PCI" > "/sys/bus/pci/devices/${NPU_PCI}/driver/unbind" 2>/dev/null || true
    echo "DMA-FQ" > "${GRP_PATH}/type" 2>/dev/null || true
    echo "$NPU_PCI" > /sys/bus/pci/drivers/amdxdna/bind 2>/dev/null || true
fi
