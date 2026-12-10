#!/usr/bin/env bash
# One binary and identical launch dimensions for amdgpu and Slate.
# Build with hipcc --offload-arch=gfx1100 -O2 -o build/hip_vram tests/gpu/hip/perf.hip
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../build"
visible=$(rocminfo | awk '/^  Name:/ {name=$2} /Device Type:.*GPU/ {if (name=="gfx1100") print idx+0; idx++}')
[[ "$visible" =~ ^[0-9]+$ ]] || { echo "expected one gfx1100"; exit 2; }
export HIP_VISIBLE_DEVICES=$visible
# Isolate the timed device copy from pageable registration, then check
# the pageable path separately. Any error fails the complete suite.
for mode in --fp32-only --copy-pinned --copy-only; do
    for run in 1 2 3; do
        echo "== $mode run $run"
        timeout -k 2 25 ./hip_vram "$mode"
    done
done
