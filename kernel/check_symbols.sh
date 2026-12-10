#!/usr/bin/env bash
# Module: kernel.check_symbols
# Purpose: Fail when the Rust object needs any symbol other than the allowed ones.
# Created: 2026-12-09
# Architecture: build.sh runs this on kernel/rust_core.o after Kbuild links it;
# tests/build runs it on fixture objects. The allowlist is generated from the
# SLATE_BRIDGE_CALLBACK markers in bridge.h plus a fixed list of kernel exports.

set -euo pipefail

if [[ "$#" -ne 2 ]]; then
    echo 'usage: check_symbols.sh RUST_OBJECT BRIDGE_HEADER' >&2
    exit 2
fi

object=$1
header=$2

callbacks=$(sed -n 's/^SLATE_BRIDGE_CALLBACK .*\b\(slate_xtx_[a-z0-9_]*\)(.*/\1/p' "$header" | paste -sd '|')
if [[ -z "$callbacks" ]]; then
    echo "error: no SLATE_BRIDGE_CALLBACK declarations found in $header" >&2
    exit 1
fi

# Retpoline and return-thunk stubs come from the kernel's mitigation flags. Any
# other compiler intrinsic a new rustc emits (memcpy, bcmp) fails here and must be
# added deliberately, after checking every supported kernel exports it.
kernel_exports='__x86_return_thunk|__x86_indirect_thunk_[[:alnum:]_]+'
allowed="^($callbacks|$kernel_exports)$"

unexpected=$(nm -u "$object" | awk '{print $NF}' | grep -Ev "$allowed" || true)
if [[ -n "$unexpected" ]]; then
    echo "error: Rust object $object has unresolved symbols outside bridge.h:" >&2
    printf '  %s\n' $unexpected >&2
    exit 1
fi

echo "symbols: $object needs only bridge callbacks and allowed kernel exports"
