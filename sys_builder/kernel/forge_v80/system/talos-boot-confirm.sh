#!/usr/bin/env bash
# /usr/local/libexec/talos-boot-confirm.sh
set -euo pipefail
[[ -f /etc/talos/staged_kernel.pending ]] || exit 0
PENDING="$(cat /etc/talos/staged_kernel.pending)"
ACTIVE="$(uname -r)"
[[ "$PENDING" == "$ACTIVE" ]] || exit 0
test -c /dev/kfd && test -c /dev/accel/accel0
TAINT="$(cat /proc/sys/kernel/tainted)"
(( (TAINT & (128 | 512 | 16384)) == 0 ))
grubby --set-default="/boot/vmlinuz-${ACTIVE}"
rm -f /etc/talos/staged_kernel.pending
logger -t talos-boot-confirm "PROMOTED verified Chimera kernel ${ACTIVE} to default."
