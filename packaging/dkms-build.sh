#!/usr/bin/env bash
# Module: packaging.dkms_build
# Purpose: Build slate_xtx_7900.ko for one kernel from the packaged DKMS source tree.
# Created: 2026-12-10
# Architecture: DKMS runs this in its own copy of /usr/src/slate-xtx-7900-VERSION as
# root. It repeats the kernel half of build.sh (no hosted crate, no tests): cargo
# builds the freestanding Rust archive offline from the distribution's rust-src,
# Kbuild links it with the C bridge, then the symbol, GOT, stack and vermagic checks run.

set -euo pipefail

kernel_version=${1:?usage: dkms-build.sh KERNEL_VERSION}
kernel_dir=${SLATE_XTX_KDIR:-/lib/modules/$kernel_version/build}
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

fail() { echo "Slate XTX 7900: $*" >&2; exit 1; }

[[ -f "$kernel_dir/Makefile" && -f "$kernel_dir/.config" ]] ||
    fail "configured headers for $kernel_version are missing (install linux-headers-$kernel_version)"
grep -qx 'CONFIG_X86_64=y' "$kernel_dir/.config" || fail 'only x86_64 kernels are supported'
[[ "$PWD" != *" "* ]] || fail "Kbuild cannot build from a path with spaces: $PWD"

for tool in cargo rustc nm readelf objdump python3 make; do
    command -v "$tool" >/dev/null 2>&1 || fail "$tool is required"
done
rust_version=$(rustc --version | awk '{print $2}')
dpkg --compare-versions "${rust_version%%-*}" ge 1.93 || fail "rustc >= 1.93 is required (found $rust_version)"
rust_source=$(rustc --print sysroot)/lib/rustlib/src/rust
[[ -f "$rust_source/Cargo.lock" || -f "$rust_source/library/Cargo.lock" ]] ||
    fail 'Rust source with Cargo.lock is required for build-std (install rust-src)'

# Root's cargo home must not be touched, and the build never goes online.
export CARGO_HOME="$PWD/.cargo-home"
export CARGO_NET_OFFLINE=true
mkdir -p "$CARGO_HOME"
# build-std resolves the standard library's own crates (cfg-if, libc, ...). Ubuntu's
# rust-src ships them in vendor/, so point crates.io there; without it the build would
# need the network, which DKMS must not.
if [[ -d "$rust_source/vendor" ]]; then
    cat > "$CARGO_HOME/config.toml" <<CONFIG
[source.crates-io]
replace-with = "rust-src-vendor"

[source.rust-src-vendor]
directory = "$rust_source/vendor"
CONFIG
elif [[ ! -d "$HOME/.cargo/registry" ]]; then
    fail "$rust_source/vendor is missing and no cargo registry cache exists; build-std cannot run offline"
else
    export CARGO_HOME="$HOME/.cargo"
fi

rust_flags='-C panic=abort -C relocation-model=static -C force-frame-pointers=yes'
rust_flags+=' -C no-redzone=yes -C code-model=kernel'
config=$kernel_dir/.config
grep -q '^CONFIG_MITIGATION_RETHUNK=y$\|^CONFIG_RETHUNK=y$' "$config" && rust_flags+=' -Zfunction-return=thunk-extern'
if grep -q '^CONFIG_MITIGATION_RETPOLINE=y$\|^CONFIG_RETPOLINE=y$' "$config"; then
    rust_flags+=' -Zretpoline-external-thunk=yes -Zplt=yes'
fi
grep -q '^CONFIG_X86_KERNEL_IBT=y$' "$config" && rust_flags+=' -Zcf-protection=branch -Cjump-tables=n'

target_dir="$PWD/kernel/rust/target"
RUSTC_BOOTSTRAP=1 RUSTFLAGS="$rust_flags" CARGO_TARGET_DIR="$target_dir" \
    cargo -Z build-std=core,compiler_builtins build --offline \
    --manifest-path kernel/rust/Cargo.toml --release --locked --target x86_64-unknown-none

make_options=(ARCH=x86 "SLATE_XTX_RUST_TARGET_DIR=$target_dir" "-j${SLATE_XTX_JOBS:-$(nproc)}")
[[ -z "${KBUILD_CC:-}" ]] || make_options+=("CC=$KBUILD_CC")
make -C "$kernel_dir" M="$PWD/kernel" "${make_options[@]}" modules

export LC_ALL=C
bash kernel/check_symbols.sh kernel/rust_core.o kernel/bridge.h
if readelf -rW kernel/slate_xtx_7900.ko | grep -Eq 'R_X86_64_(GOTPCREL|GOTPCRELX|REX_GOTPCRELX)'; then
    fail 'the module contains GOT relocations the module loader cannot apply'
fi
python3 kernel/check_stack.py kernel/rust_core.o kernel/bridge.h
test -s kernel/slate_xtx_7900.ko
built_for=$(PATH="$PATH:/usr/sbin:/sbin" modinfo -F vermagic kernel/slate_xtx_7900.ko | cut -d' ' -f1)
[[ "$built_for" == "$kernel_version" ]] || fail "built for $built_for, expected $kernel_version"
echo "Slate XTX 7900: built slate_xtx_7900.ko for $kernel_version."
