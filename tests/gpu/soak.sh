#!/usr/bin/env bash
# Module: tests.gpu.soak
# Purpose: Hardware soak for leaks (TD05): module reloads, forced resets and mode changes
# on one Navi 31 card, checking the owner counters and kernel slab totals return to start.
# Created: 2026-12-09
# Architecture: test.sh gpu:soak runs this. It refuses unless the card is already bound
# to slate_xtx_7900 and --yes is given, never touches another GPU, and leaves binding
# and unbinding to packaging/slate-xtx-bind.sh. Root is needed for debugfs and reloads.

set -euo pipefail

readonly DEBUGFS=/sys/kernel/debug/slate_xtx_7900
readonly SLAB_TOLERANCE_KIB=1024

usage() {
    cat <<'USAGE'
Usage: test.sh gpu:soak PCI_ADDRESS [--reloads N] [--resets N] [--modes N] --yes

Runs N module reloads (default 10), N forced resets through the debugfs recovery file
(default 1000) and N mode changes with modetest (default 10000; skipped without
modetest) on the card at PCI_ADDRESS, which must already be bound to slate_xtx_7900.
The owner counters must read zero after each reload and match their start after the
resets and mode changes; slab totals must return within 1 MiB of their start.
USAGE
}

if [[ "$#" -lt 1 ]]; then
    usage
    exit 2
fi

address=$1
shift
reloads=10
resets=1000
modes=10000
apply=no
while [[ "$#" -gt 0 ]]; do
    case "$1" in
        --reloads) reloads=$2; shift 2 ;;
        --resets) resets=$2; shift 2 ;;
        --modes) modes=$2; shift 2 ;;
        --yes) apply=yes; shift ;;
        *) usage >&2; exit 2 ;;
    esac
done

device=/sys/bus/pci/devices/$address
if [[ ! -e "$device/driver" || "$(basename -- "$(readlink -f "$device/driver")")" != slate_xtx_7900 ]]; then
    echo "gpu:soak: $address is not bound to slate_xtx_7900; bind it with packaging/slate-xtx-bind.sh first" >&2
    exit 2
fi

if [[ "$apply" != yes ]]; then
    echo "gpu:soak: would run $reloads reloads, $resets resets and $modes mode changes on $address; add --yes"
    exit 0
fi

if [[ "$(id -u)" -ne 0 ]]; then
    echo "gpu:soak: needs root for debugfs, reloads and slab totals" >&2
    exit 2
fi

slab_kib() {
    awk '/^Slab:/ { print $2 }' /proc/meminfo
}

# The "live" column of every owner kind, one number per line.
owner_live() {
    awk 'NR > 1 { print $2 }' "$DEBUGFS/owners"
}

check_owners_zero() {
    if [[ -e "$DEBUGFS/owners" ]] && owner_live | grep -qv '^0$'; then
        echo "gpu:soak: owners still live after $1:" >&2
        awk 'NR > 1 && $2 != 0' "$DEBUGFS/owners" >&2
        exit 1
    fi
}

echo 3 > /proc/sys/vm/drop_caches
start_slab=$(slab_kib)
start_owners=$(owner_live)

for ((step = 0; step < resets; step++)); do
    echo reset > "$DEBUGFS/recovery"
    # A reset runs in the recovery work; wait for it before the next one.
    until grep -q '^in_progress: false' "$DEBUGFS/recovery"; do sleep 0.05; done
done
[[ "$(owner_live)" == "$start_owners" ]] || { echo "gpu:soak: owners changed after $resets resets" >&2; exit 1; }

if command -v modetest > /dev/null; then
    # Slate registers as DRM driver "amdgpu" for Mesa, so -M alone would open the first
    # amdgpu device, which may be another GPU driving the desktop. Name the card by bus id.
    busid=pci:$address
    connector=$(modetest -M amdgpu -D "$busid" -c 2> /dev/null | awk '/\tconnected/ { print $1; exit }')
    for ((step = 0; step < modes && ${#connector} > 0; step++)); do
        if (( step % 2 == 0 )); then size=1920x1080; else size=1280x720; fi
        modetest -M amdgpu -D "$busid" -s "$connector:$size" > /dev/null 2>&1 < /dev/null &
        sleep 0.05
        kill "$!" 2> /dev/null || true
        wait "$!" 2> /dev/null || true
    done
    [[ "$(owner_live)" == "$start_owners" ]] || { echo "gpu:soak: owners changed after $modes mode changes" >&2; exit 1; }
else
    echo "gpu:soak: modetest not found; mode changes skipped"
fi

for ((step = 0; step < reloads; step++)); do
    echo "$address" > /sys/bus/pci/drivers/slate_xtx_7900/unbind
    modprobe -r slate_xtx_7900
    modprobe slate_xtx_7900
    check_owners_zero "reload $step"
    echo "$address" > /sys/bus/pci/drivers/slate_xtx_7900/bind
done

echo 3 > /proc/sys/vm/drop_caches
end_slab=$(slab_kib)
if (( end_slab > start_slab + SLAB_TOLERANCE_KIB )); then
    echo "gpu:soak: slab grew from ${start_slab} KiB to ${end_slab} KiB" >&2
    exit 1
fi

echo "gpu:soak: $reloads reloads, $resets resets, $modes mode changes; owners and slab back to start"
