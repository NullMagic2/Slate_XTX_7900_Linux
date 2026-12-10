#!/usr/bin/env bash
# Module: tests.bridge.run_compat
# Purpose: compile every compat.h wrapper against each kernel tree given.
# Created: 2026-12-09
# Architecture: stages kernel/compat.h, kernel/probe_api.sh and the check module in
# a space-free directory and runs Kbuild there; nothing is loaded. Selected with
# test.sh bridge:compat KDIR [KDIR...].

set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

if [[ "$#" -eq 0 ]]; then
    echo 'usage: test.sh bridge:compat KDIR [KDIR...]' >&2
    exit 2
fi

stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT

failed=()
for tree in "$@"; do
    rm -rf -- "${stage:?}"/*
    cp -p tests/bridge/compat/compat_check.c tests/bridge/compat/Makefile "$stage/"
    cp -p kernel/compat.h kernel/probe_api.sh "$stage/"

    make_options=()
    [[ -z "${KBUILD_CC:-}" ]] || make_options+=("CC=$KBUILD_CC")

    if make -s -C "$tree" M="$stage" "${make_options[@]}" modules >"$stage.log" 2>&1; then
        echo "ok: compat.h compiles against $tree"
        grep -i 'warning' "$stage.log" | grep -v 'compiler differs' | sed 's/^/    /' || true
    else
        echo "FAILED: compat.h against $tree"
        sed 's/^/    /' "$stage.log"
        failed+=("$tree")
    fi
    rm -f -- "$stage.log"
done

if [[ "${#failed[@]}" -ne 0 ]]; then
    exit 1
fi

echo "bridge:compat: $# trees passed"
