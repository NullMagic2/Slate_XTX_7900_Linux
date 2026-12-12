#!/usr/bin/env bash
# Module: tests.gpu.desktop_bench
# Purpose: One desktop benchmark run under whichever driver holds the 7900 XTX, saved so
# an amdgpu boot and a Slate boot compare line by line.
# Created: 2026-12-11
# Architecture: run as the desktop user inside the graphical session (no root): off-screen
# driver paths (probe/gl_paths.c), unsynchronized and fullscreen glxgears, a full-screen
# shared-memory redraw and the WebKit scroll probe in both presentation modes. Results go
# to build/desktop-bench/<driver>-<time>.txt. Windows open for about a minute.

set -uo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
address=0000:03:00.0
driver=$(basename -- "$(readlink -f "/sys/bus/pci/devices/$address/driver")")
node=$(basename -- "$(readlink -f "/dev/dri/by-path/pci-$address-render")")
out=$here/build/desktop-bench/$driver-$(date +%Y%m%d-%H%M%S).txt
mkdir -p "$(dirname "$out")"
cc -O2 "$here/tests/gpu/probe/gl_paths.c" -o "$here/build/gl_paths" -lgbm -lEGL -lGLESv2 || exit 1
export DRI_PRIME=pci-${address//[:.]/_}

gears() {
    timeout "$2" env vblank_mode=0 stdbuf -oL glxgears $1 2> /dev/null |
        awk -v name="$3" '/FPS/ { sum += $(NF - 1); n++ } END { if (n) printf "%s %.0f fps\n", name, sum / n }'
}

webkit_scroll() {
    local label=$1 result
    shift
    if result=$(env "$@" timeout 40 python3 "$here/tests/gpu/probe/webkit_scroll.py" 8); then
        echo "$label $result"
    else
        echo "$label invalid sample"
    fi
}

{
    echo "driver $driver kernel $(uname -r) node $node mesa $(glxinfo -B 2> /dev/null | sed -n 's/.*Mesa //p' | head -1)"
    "$here/build/gl_paths" "/dev/dri/$node"
    gears '-geometry 300x300' 11 gears_300
    gears '-fullscreen' 11 gears_fullscreen
    timeout 30 python3 -W ignore "$here/tests/gpu/probe/gtk_redraw.py" 8 || echo "shm_redraw invalid sample"
    webkit_scroll webkit_scroll_shm WEBKIT_DISABLE_DMABUF_RENDERER=1
    webkit_scroll webkit_scroll_dmabuf -u WEBKIT_DISABLE_DMABUF_RENDERER
} 2>&1 | tee "$out"
echo "saved $out"
