#!/usr/bin/env bash
# Compare the same split AQL dispatch and HIP benchmarks on the two drivers.
# Run directly under amdgpu or as the --hip program of gpu:bringup under Slate.
set -uo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../build" || exit 2
visible=$(rocminfo | awk '/^  Name:/ {name=$2} /Device Type:.*GPU/ {if (name=="gfx1100") print idx+0; idx++}') || exit 2
[[ "$visible" =~ ^[0-9]+$ ]] || { echo "expected one gfx1100"; exit 2; }
export HIP_VISIBLE_DEVICES=$visible
status=0
for us in 0 1000 2000 4000 8000 12000 20000; do
    echo "== requested sleep $us us"
    PROBE_SPLIT=1 PROBE_SLEEP_US=$us timeout -k 2 10 ./hsa_dispatch ./steps_kernel.hsaco 4096 hip _Z4fillPjji.kd vram vramout || status=1
done
for check in vector_add hip_perf; do
    echo "== $check"
    timeout -k 2 15 stdbuf -oL "./$check"
    rc=$?
    echo "$check exit $rc"
    if (( rc )); then status=1; fi
done
exit "$status"
