#!/usr/bin/env bash
# Inspect only blocked threads with Slate frames and open Slate device files.
# This remains usable after PCI unbind and never opens a device.
set -uo pipefail
module=slate_xtx_7900
if [[ ! -e /sys/module/$module/refcnt ]]; then echo "$module unloaded"; exit 0; fi
printf '%s references: ' "$module"
cat "/sys/module/$module/refcnt"
while read -r tid state; do
    [[ $state == D* ]] || continue
    stack=$(cat "/proc/$tid/stack" 2>/dev/null) || continue
    if [[ $stack == *slate_xtx* || $stack == *slate_kfd* ]]; then
        printf 'blocked thread %s\n%s\n' "$tid" "$stack"
    fi
done < <(ps -eLo tid=,stat=)
find /proc/[0-9]*/fd -maxdepth 1 -type l \( -lname '/dev/slate_kfd*' -o -lname '/dev/dri/* (deleted)' \) -printf '%p -> %l\n' 2>/dev/null || :
# The kernel retains a module reference while a device dump is available.
# Read only dumps from the test card, leaving the kernel's copy intact.
for dump in /sys/class/devcoredump/devcd*; do
    [[ -L "$dump/failing_device" && "$dump/failing_device" -ef /sys/bus/pci/devices/0000:03:00.0 ]] || continue
    echo "XTX device dump: $dump"
    if [[ -n ${SUDO_UID:-} && -n ${SUDO_GID:-} ]]; then
        target=$(mktemp /var/log/slate-xtx-tests/xtx-devcoredump-XXXXXXXX) || exit 1
        cat "$dump/data" > "$target" || exit 1
        chown "$SUDO_UID:$SUDO_GID" "$target"
        echo "Saved $target"
    fi
done
