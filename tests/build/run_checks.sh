#!/usr/bin/env bash
# Module: tests.build.run_checks
# Purpose: prove the build checks reject bad objects and the API probes read old shapes.
# Created: 2026-12-09
# Architecture: compiles small fixture objects with rustc and runs kernel/check_symbols.sh
# and kernel/check_stack.py on them, and runs kernel/probe_api.sh on a fixture tree
# of pre-6.x prototypes. Selected with test.sh build:checks. Needs no kernel tree.

set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT

compile() {
    local source=$1
    local output=$2
    shift 2

    rustc --edition 2021 --crate-type lib --emit obj -O -C panic=abort "$@" -o "$output" "$source"
}

failures=0

expect() {
    local expectation=$1
    local label=$2
    local pattern=$3
    shift 3

    local status=0
    "$@" >"$work/out" 2>&1 || status=$?

    if [[ "$expectation" == fail && "$status" -ne 0 ]] && grep -q -- "$pattern" "$work/out"; then
        echo "ok: $label rejected (names $pattern)"
    elif [[ "$expectation" == pass && "$status" -eq 0 ]]; then
        echo "ok: $label accepted"
    else
        echo "FAILED: $label (expected $expectation, exit $status)"
        sed 's/^/    /' "$work/out"
        failures=$((failures + 1))
    fi
}

compile tests/build/fixtures/stray_extern.rs "$work/clean.o"
compile tests/build/fixtures/stray_extern.rs "$work/stray.o" --cfg stray
compile tests/build/fixtures/stack_hog.rs "$work/hog.o"
compile tests/build/fixtures/indirect_hog.rs "$work/indirect.o"
# Retpoline codegen, as on the reference kernel: indirect calls become thunk calls.
# The object is only inspected, never linked, so the core ABI mismatch is harmless.
RUSTC_BOOTSTRAP=1 compile tests/build/fixtures/indirect_hog.rs "$work/retpoline.o" \
    -Zretpoline-external-thunk=yes -C relocation-model=static \
    -Cunsafe-allow-abi-mismatch=retpoline,retpoline-external-thunk

expect pass 'clean object' '' bash kernel/check_symbols.sh "$work/clean.o" kernel/bridge.h
expect fail 'stray extern' printk bash kernel/check_symbols.sh "$work/stray.o" kernel/bridge.h
expect pass 'small frames' '' python3 kernel/check_stack.py "$work/clean.o" tests/build/fixtures/bridge.h
expect fail '12 KiB frame' fill_large_frame python3 kernel/check_stack.py "$work/hog.o" tests/build/fixtures/bridge.h
expect fail '12 KiB frame behind a function pointer' fill_through_pointer \
    python3 kernel/check_stack.py "$work/indirect.o" tests/build/fixtures/bridge.h
expect fail '12 KiB frame behind a retpoline thunk' fill_through_pointer \
    python3 kernel/check_stack.py "$work/retpoline.o" tests/build/fixtures/bridge.h

# The legacy fixture holds 5.15 to 6.14 prototypes; only the defines listed in
# legacy.expected may appear, so each old shape selects the old compat branch.
probe_defines() {
    sh kernel/probe_api.sh "$1" 2>/dev/null | awk '/^#define SLATE_XTX_HAVE_/ {print $2}' | sort
}

expect pass 'legacy probe defines' '' diff -u tests/build/probe_fixtures/legacy.expected \
    <(probe_defines tests/build/probe_fixtures/legacy)

cp -r tests/build/probe_fixtures/legacy "$work/missing"
grep -v drm_dev_enter tests/build/probe_fixtures/legacy/include/drm/drm_drv.h >"$work/missing/include/drm/drm_drv.h"
expect fail 'missing required API' drm_dev_enter sh kernel/probe_api.sh "$work/missing"

if find . -maxdepth 5 -iname '*hex*' -not -path './target/*' -not -path './tools/slate-display/target/*' | grep -q .; then
    echo "FAILED: vendored HexTk/libhex files found in project tree"
    failures=$((failures + 1))
else
    echo "ok: no bundled libhex/HexTk library source in project tree"
fi

if [[ "$failures" -ne 0 ]]; then
    echo "build:checks: $failures failed"
    exit 1
fi

echo 'build:checks: all passed'
