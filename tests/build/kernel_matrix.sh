#!/usr/bin/env bash
# Module: tests.build.kernel_matrix
# Purpose: build slate_xtx_7900.ko against several kernel trees and keep each probe report.
# Created: 2026-12-09
# Architecture: calls build.sh once per KDIR given on the command line (or in
# SLATE_XTX_KDIRS, space separated); build.sh runs the symbol, relocation and stack
# checks and saves build/probes/RELEASE.h, then every compat.h wrapper is compiled
# for the same tree. Selected with test.sh build:kernels.

set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

trees=("$@")
if [[ "${#trees[@]}" -eq 0 && -n "${SLATE_XTX_KDIRS:-}" ]]; then
    read -r -a trees <<<"$SLATE_XTX_KDIRS"
fi

if [[ "${#trees[@]}" -eq 0 ]]; then
    echo 'usage: test.sh build:kernels KDIR [KDIR...]  (target: 5.15, 6.1, 6.6, 6.12, 7.0, mainline)' >&2
    exit 2
fi

failed=()
for tree in "${trees[@]}"; do
    echo "== $tree"
    if KDIR="$tree" ./build.sh && bash tests/bridge/run_compat.sh "$tree"; then
        echo "ok: $tree"
    else
        failed+=("$tree")
    fi
done

if [[ "${#failed[@]}" -ne 0 ]]; then
    printf 'build:kernels failed for: %s\n' "${failed[*]}"
    exit 1
fi

echo "build:kernels: ${#trees[@]} trees built; probe reports in build/probes/"
