#!/usr/bin/env bash
# /usr/local/libexec/talos-ebpf-telemetry.sh
set -euo pipefail
PIN_DIR="/sys/fs/bpf/talos_telemetry"
BPF_OBJ="/usr/local/lib/talos/talos_telemetry.bpf.o"

rm -rf "$PIN_DIR"
mkdir -p "$PIN_DIR"
bpftool prog loadall "$BPF_OBJ" "$PIN_DIR" autoattach pinmaps "$PIN_DIR"

# Expose pinned mmapable map read-only to @render group (non-root HUD/monitor access)
chgrp render "$PIN_DIR" "$PIN_DIR/talos_telem_map" 2>/dev/null || true
chmod 0750 "$PIN_DIR" 2>/dev/null || true
chmod 0660 "$PIN_DIR/talos_telem_map" 2>/dev/null || true
