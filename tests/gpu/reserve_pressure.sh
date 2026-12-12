#!/usr/bin/env bash
# Module: tests.gpu.reserve_pressure
# Purpose: Judge the VRAM reserve on a live desktop: an ordinary app (vram_hog) takes more
# and more VRAM, past the card's size, while a full-screen window measures the frame rate
# the compositor sustains. Stops at the first stage where the window's 95th-percentile
# frame time passes MAX_P95_MS (two refreshes at 60 Hz by default), or any frame gap
# passes MAX_GAP_MS. A timeout bounds each load process.
# Created: 2026-12-11
# Architecture: run in the graphical session as the desktop user, no root:
# `reserve_pressure.sh [PCI_ADDRESS] [STAGES_MIB...]`. Writes build/reserve-pressure/.
set -uo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
address=${1:-0000:03:00.0}
if (( $# )); then shift; fi
device=/sys/bus/pci/devices/$address
node=/dev/dri/$(basename -- "$(readlink -f "/dev/dri/by-path/pci-$address-render")")
total=$(($(cat "$device/mem_info_vram_total") >> 20))
stages=("$@")
[[ ${#stages[@]} -gt 0 ]] || stages=(4096 12288 $((total - 4096)) $((total - 2048)) "$total" $((total + 2048)) $((total + 4096)))
max_p95=${MAX_P95_MS:-34}
max_gap=${MAX_GAP_MS:-100}
out=$here/build/reserve-pressure/$(basename -- "$(readlink -f "$device/driver")")-$(date +%Y%m%d-%H%M%S).txt
mkdir -p "$(dirname "$out")"
cc -O2 "$here/tests/gpu/probe/vram_hog.c" -o "$here/build/vram_hog" -lgbm -lEGL -lGLESv2 || exit 1

facts() {
    echo "vram_used_mb $(($(cat "$device/mem_info_vram_used") >> 20)) gtt_used_mb $(($(cat "$device/mem_info_gtt_used") >> 20))"
    [[ -r $device/reserve/vram_moves ]] && tr '\n' ' ' < "$device/reserve/vram_moves" && echo
    if [[ -r $device/reserve/reserve_pool ]]; then cat "$device/reserve/reserve_pool"; fi
    [[ -r $device/reserve/reserve_clients ]] && awk 'NR == 1 || $3 == 1 || $5 > 1024' "$device/reserve/reserve_clients"
}

{
    echo "card $address vram_total_mb $total max_p95_ms $max_p95 max_gap_ms $max_gap"
    echo "== idle"; facts
    echo "Keep the test window in focus until it closes."
    timeout 30 python3 -W ignore "$here/tests/gpu/probe/gtk_redraw.py" 4 || exit 1
    result=0
    for mib in "${stages[@]}"; do
        [[ $mib =~ ^[0-9]+$ && $mib -ge 256 ]] || exit 2
        actual=$((mib / 256 * 256))
        echo "== hog $actual MiB"
        timeout 90 "$here/build/vram_hog" "$node" "$actual" 14 > "$out.hog" 2>&1 &
        hog=$!
        ready=0
        for _ in $(seq 60); do
            kill -0 "$hog" 2>/dev/null || break
            if grep -qx "ready $actual MiB" "$out.hog"; then
                ready=1
                break
            fi
            sleep 0.5
        done
        facts
        line=
        if (( ready )); then
            line=$(timeout 30 python3 -W ignore "$here/tests/gpu/probe/gtk_redraw.py" 5) || result=1
            kill -0 "$hog" 2>/dev/null || result=1
        fi
        echo "${line:-shm_redraw no result}"
        wait "$hog"
        status=$?
        echo "hog exit $status"
        cat "$out.hog"
        rm -f "$out.hog"
        if (( status || result || !ready )) || ! awk -v limit="$max_p95" -v gap="$max_gap" '
            { for (i=1; i<NF; i++) if ($(i+1) ~ /^[0-9]+([.][0-9]+)?$/) {
                if ($i=="p95_ms") p95_ok=($(i+1) <= limit)
                if ($i=="max_ms") gap_ok=($(i+1) <= gap)
            } }
            END { exit !(p95_ok && gap_ok) }' <<< "$line"; then
            echo "STOP: invalid load, missing frame data, or frame time above limits at $actual MiB"
            result=1
            break
        fi
    done
    echo "== after"
    sleep 2
    facts
    exit "$result"
} 2>&1 | tee "$out"
