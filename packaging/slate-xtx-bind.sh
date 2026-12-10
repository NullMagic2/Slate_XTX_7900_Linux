#!/usr/bin/env bash
# Module: packaging.bind
# Purpose: Move one Navi 31 card from amdgpu to slate_xtx_7900, or hand it back.
# Created: 2026-12-09
# Architecture: Uses driver_override on the single PCI function named on the command
# line. It never unloads or blacklists amdgpu, which keeps driving every other GPU,
# and refuses the card that drives the current display unless --allow-display is given.

set -euo pipefail

readonly MODULE=slate_xtx_7900
readonly VENDOR_ATI=0x1002
readonly DEVICE_NAVI31=0x744c

usage() {
    cat <<'USAGE'
Usage: slate-xtx-bind.sh bind|restore PCI_ADDRESS [--allow-display] [--yes]

  bind     unbind the card from its current driver and bind it to slate_xtx_7900
  restore  clear driver_override and let amdgpu claim the card again

PCI_ADDRESS is the full address, for example 0000:03:00.0. Without --yes the
script only prints what it would do.
USAGE
}

if [[ "$#" -lt 2 ]]; then
    usage
    exit 2
fi

action=$1
address=$2
shift 2

allow_display=no
apply=no
for flag in "$@"; do
    case "$flag" in
        --allow-display) allow_display=yes ;;
        --yes) apply=yes ;;
        *) usage; exit 2 ;;
    esac
done

device_dir="/sys/bus/pci/devices/$address"
if [[ ! -d "$device_dir" ]]; then
    echo "error: no PCI device at $address" >&2
    exit 1
fi

# Only the Navi 31 function is ever touched; any other id is refused outright.
if [[ "$(cat "$device_dir/vendor")" != "$VENDOR_ATI" || "$(cat "$device_dir/device")" != "$DEVICE_NAVI31" ]]; then
    echo "error: $address is not a Radeon RX 7900 XT/XTX (1002:744c); refusing" >&2
    exit 1
fi

drives_display() {
    local card has_drm=no

    # A card with DRM connectors drives a display only if one of them is connected;
    # boot_vga stays 1 for the BIOS-initialised card even after the monitor moves.
    for card in /sys/class/drm/card*; do
        [[ "$card" == *-* ]] && continue
        [[ "$(readlink -f "$card/device" 2>/dev/null)" == "$(readlink -f "$device_dir")" ]] || continue
        has_drm=yes
        grep -qx connected "$card"-*/status 2>/dev/null && return 0
    done
    [[ "$has_drm" == yes ]] && return 1

    # No DRM device to ask (no driver bound): assume the boot GPU drives the console.
    [[ "$(cat "$device_dir/boot_vga" 2>/dev/null || echo 0)" == 1 ]]
}

run() {
    echo "+ $*"
    if [[ "$apply" == yes ]]; then
        sh -c "$*"
    fi
}

current_driver=none
[[ -e "$device_dir/driver" ]] && current_driver=$(basename "$(readlink -f "$device_dir/driver")")

case "$action" in
    bind)
        if [[ ! -d "/sys/module/$MODULE" ]]; then
            echo "error: load $MODULE first (modprobe $MODULE, or insmod kernel/slate_xtx_7900.ko from a build tree)" >&2
            exit 1
        fi
        if drives_display && [[ "$allow_display" != yes ]]; then
            echo "error: $address drives a connected display; pass --allow-display to take it anyway" >&2
            exit 1
        fi
        run "echo $MODULE > $device_dir/driver_override"
        if [[ "$current_driver" != none && "$current_driver" != "$MODULE" ]]; then
            run "echo $address > $device_dir/driver/unbind"
        fi
        run "echo $address > /sys/bus/pci/drivers_probe"
        ;;
    restore)
        if [[ "$current_driver" == "$MODULE" ]]; then
            run "echo $address > $device_dir/driver/unbind"
        fi
        run "echo > $device_dir/driver_override"
        run "echo $address > /sys/bus/pci/drivers_probe"
        ;;
    *)
        usage
        exit 2
        ;;
esac

[[ "$apply" == yes ]] || echo 'Dry run only; add --yes to apply (as root).'
