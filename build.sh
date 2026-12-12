#!/usr/bin/env bash
# Module: build
# Purpose: Compile the core crate and, with KDIR set, the slate-xtx-7900 kernel module.
# Created: 2026-12-09
# Architecture: Reuses the Slate NTFS flow: cargo builds the freestanding Rust
# archive with flags chosen from the kernel .config, Kbuild links it with the C
# bridge, then the symbol, relocation and stack checks run. test.sh owns tests.

set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

for tool in cargo rustc; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "error: $tool is required" >&2
        exit 1
    fi
done

# Compilation and artifact validation only; builds never run tests.
host_target_dir="${CARGO_TARGET_DIR:-$PWD/target}"
kernel_target_dir="${SLATE_XTX_KERNEL_TARGET_DIR:-$PWD/kernel/rust/target}"
CARGO_TARGET_DIR="$host_target_dir" cargo build --release --locked
echo 'Built the slate_xtx core crate (hosted).'

if [[ -z "${KDIR:-}" ]]; then
    echo 'Set KDIR to a kernel build tree to build slate_xtx_7900.ko.'
    exit 0
fi

if [[ ! -f "$KDIR/Makefile" || ! -f "$KDIR/.config" ]]; then
    echo "error: KDIR is not a configured kernel build tree: $KDIR" >&2
    exit 1
fi

if ! grep -q '^CONFIG_X86_64=y$' "$KDIR/.config"; then
    echo 'error: slate-xtx-7900 targets x86_64 kernels only' >&2
    exit 1
fi

for tool in nm readelf objdump python3; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "error: $tool is required for the kernel build checks" >&2
        exit 1
    fi
done

rust_source=$(rustc --print sysroot)/lib/rustlib/src/rust
if [[ ! -f "$rust_source/Cargo.lock" && ! -f "$rust_source/library/Cargo.lock" ]]; then
    echo 'error: Rust source with Cargo.lock is required (rust-src) for build-std' >&2
    exit 1
fi

# Kernel code model, no red zone and frame pointers match the kernel's own C flags.
rust_flags='-C panic=abort -C relocation-model=static -C force-frame-pointers=yes'
rust_flags+=' -C no-redzone=yes -C code-model=kernel'

# Mitigation flags must match the kernel or objtool and the loader reject the module.
if grep -q '^CONFIG_MITIGATION_RETHUNK=y$\|^CONFIG_RETHUNK=y$' "$KDIR/.config"; then
    rust_flags+=' -Zfunction-return=thunk-extern'
fi
if grep -q '^CONFIG_MITIGATION_RETPOLINE=y$\|^CONFIG_RETPOLINE=y$' "$KDIR/.config"; then
    rust_flags+=' -Zretpoline-external-thunk=yes -Zplt=yes'
fi
if grep -q '^CONFIG_X86_KERNEL_IBT=y$' "$KDIR/.config"; then
    rust_flags+=' -Zcf-protection=branch -Cjump-tables=n'
fi

RUSTC_BOOTSTRAP=1 RUSTFLAGS="$rust_flags" \
    CARGO_TARGET_DIR="$kernel_target_dir" cargo -Z build-std=core,compiler_builtins build \
    --manifest-path kernel/rust/Cargo.toml \
    --release --locked --target x86_64-unknown-none

# Kbuild cannot take M= paths with spaces (it resolves symlinks too), so a path
# with spaces is built from a staged copy of src and kernel and copied back.
kernel_dir="$PWD/kernel"
if [[ "$kernel_dir" == *" "* ]]; then
    stage="${XDG_RUNTIME_DIR:-/tmp}/slate-xtx-7900-stage-$(id -u)"
    mkdir -p "$stage/kernel"
    cp -p Cargo.toml "$stage/"
    rm -rf -- "$stage/src"
    cp -a src "$stage/src"
    find kernel -maxdepth 1 -type f -exec cp -p {} "$stage/kernel/" \;
    rm -rf -- "$stage/kernel/uapi"
    cp -a kernel/uapi "$stage/kernel/uapi"
    # The vendored display core and the display manager keep their objects between
    # builds; copying over them preserves source times, so make rebuilds only edits.
    mkdir -p "$stage/kernel/dc" "$stage/kernel/dm"
    cp -a kernel/dc/. "$stage/kernel/dc/"
    cp -a kernel/dm/. "$stage/kernel/dm/"
    ln -sfn "$kernel_target_dir" "$stage/rust-target"
    kernel_dir="$stage/kernel"
    kernel_target_dir="$stage/rust-target"
fi

make_options=("ARCH=x86" "SLATE_XTX_RUST_TARGET_DIR=$kernel_target_dir" "-j${SLATE_XTX_JOBS:-$(nproc)}")
[[ -z "${KBUILD_CC:-}" ]] || make_options+=("CC=$KBUILD_CC")
make -C "$KDIR" M="$kernel_dir" "${make_options[@]}" modules

if [[ "$kernel_dir" != "$PWD/kernel" ]]; then
    for artifact in slate_xtx_7900.ko rust_core.o kernel_api.h core_fingerprint.h; do
        cp -p -- "$kernel_dir/$artifact" "kernel/$artifact"
    done
fi

bash kernel/check_symbols.sh kernel/rust_core.o kernel/bridge.h

if readelf -rW kernel/slate_xtx_7900.ko | grep -Eq 'R_X86_64_(GOTPCREL|GOTPCRELX|REX_GOTPCRELX)'; then
    echo 'error: kernel module contains GOT relocations unsupported by the module loader' >&2
    exit 1
fi

python3 kernel/check_stack.py kernel/rust_core.o kernel/bridge.h

# Keep the probe results for this kernel next to the others (tracker KB03).
release=$(cat "$KDIR/include/config/kernel.release" 2>/dev/null || basename "$KDIR")
mkdir -p build/probes
cp -- kernel/kernel_api.h "build/probes/$release.h"

echo "Built kernel/slate_xtx_7900.ko for $release without CONFIG_RUST; probe report in build/probes/$release.h."
