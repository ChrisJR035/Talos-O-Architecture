#!/usr/bin/env bash
# Talos-O Phase 8A: Portable Linux 7.3 dmem Cgroup Guard (Strix Halo gfx1151)
# Protects GNOME 51.2 Wayland scanout buffers (512 MiB VRAM floor) and caps talos.slice VRAM (512 MiB),
# dynamically discovering the active drm/<bdf>/vram region from /sys/fs/cgroup/dmem.capacity.
set -euo pipefail

CAP_FILE="/sys/fs/cgroup/dmem.capacity"
[[ -r "$CAP_FILE" ]] || { echo "[dmem-guard] dmem controller unavailable; skipping."; exit 0; }

VRAM_LINE="$(grep -E '^drm/[^[:space:]]+/vram[[:space:]]+[0-9]+' "$CAP_FILE" | head -n 1 || true)"
if [[ -z "$VRAM_LINE" ]]; then
    echo "[dmem-guard] No drm/*/vram region found in $CAP_FILE; skipping."
    exit 0
fi

REGION="$(awk '{print $1}' <<< "$VRAM_LINE")"
CAP_BYTES="$(awk '{print $2}' <<< "$VRAM_LINE")"
HALF_BYTES=$(( CAP_BYTES / 2 ))
TARGET_BYTES=$(( HALF_BYTES < 536870912 ? HALF_BYTES : 536870912 ))

echo "[dmem-guard] Region=$REGION capacity=${CAP_BYTES}B -> GNOME min=${TARGET_BYTES}B | talos.slice max=${TARGET_BYTES}B"

# Enable dmem delegation in root, user.slice, and talos.slice where present
for ctl in /sys/fs/cgroup/cgroup.subtree_control \
           /sys/fs/cgroup/user.slice/cgroup.subtree_control \
           /sys/fs/cgroup/talos.slice/cgroup.subtree_control; do
    if [[ -w "$ctl" ]] && ! grep -qw dmem "$ctl" 2>/dev/null; then
        echo "+dmem" > "$ctl" 2>/dev/null || true
    fi
done

# Hierarchical dmem.min protection for user.slice + active UID 1000 GNOME session
for udir in /sys/fs/cgroup/user.slice /sys/fs/cgroup/user.slice/user-1000.slice; do
    if [[ -w "$udir/dmem.min" ]]; then
        echo "$REGION $TARGET_BYTES" > "$udir/dmem.min"
        echo "[dmem-guard] Set $udir/dmem.min -> $(cat "$udir/dmem.min")"
    fi
done

# Cognitive VRAM cap on talos.slice (dynamic GTT still scales to 96 GiB via TTM)
if [[ -w /sys/fs/cgroup/talos.slice/dmem.max ]]; then
    echo "$REGION $TARGET_BYTES" > /sys/fs/cgroup/talos.slice/dmem.max
    echo "[dmem-guard] Set /sys/fs/cgroup/talos.slice/dmem.max -> $(cat /sys/fs/cgroup/talos.slice/dmem.max)"
fi
