#!/usr/bin/env bash
# Module: tests.gpu.perf
# Purpose: Run the compute checks and benchmarks on the 7900 XTX under whichever driver
# holds it (amdgpu or slate_xtx_7900), as the invoking user, and save the results so
# the two drivers can be compared line by line.
# Created: 2026-12-10
# Architecture: test.sh gpu:perf runs this through sudo. Under amdgpu the programs run
# directly with the user's groups (render); under Slate through slate-xtx-rocm, which
# points ROCm at Slate's KFD. Only gfx1100 agents are made visible to HIP.

set -uo pipefail

[[ "$(id -u)" -eq 0 && -n "${SUDO_UID:-}" ]] || { echo 'gpu:perf: run through sudo' >&2; exit 2; }
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
address=${1:-0000:03:00.0}
driver=$(basename -- "$(readlink -f "/sys/bus/pci/devices/$address/driver" 2>/dev/null || echo none)")
out=/var/log/slate-xtx-tests/perf-$driver-$(date +%Y%m%d-%H%M%S).txt
mkdir -p "$(dirname "$out")"

as_user() {
    if [[ "$driver" == slate_xtx_7900 ]]; then
        "$here/tools/slate-xtx-rocm/slate-xtx-rocm" -- "$@"
    else
        setpriv --reuid="$SUDO_UID" --regid="$SUDO_GID" --init-groups -- "$@"
    fi
}

# HIP numbers its GPU agents in rocminfo order; keep only the gfx1100 one(s).
agents=$(as_user rocminfo 2>/dev/null | awk '/^  Name:/ { name = $2 } /Device Type:.*GPU/ { print name }')
index=0
visible=
for agent in $agents; do
    [[ "$agent" == gfx1100 ]] && visible+="${visible:+,}$index"
    index=$((index + 1))
done
[[ -n "$visible" ]] || { echo "gpu:perf: no gfx1100 agent under $driver (agents: $agents)" | tee "$out"; exit 1; }
export HIP_VISIBLE_DEVICES=$visible

{
    echo "driver $driver kernel $(uname -r) agents $agents visible $visible"
    as_user "$here/build/vector_add" && echo 'vector_add PASS' || echo 'vector_add FAIL'
    as_user "$here/build/hip_perf"
} 2>&1 | tee "$out"
chown "$SUDO_UID:$SUDO_GID" "$out"
