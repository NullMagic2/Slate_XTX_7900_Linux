#!/usr/bin/env bash
# Module: tests.selector
# Purpose: Run one explicitly selected suite; with no selector, list the suites.
# Created: 2026-12-09
# Architecture: dispatches to the core crate's cargo test targets in tests/core and
# to the build-check scripts in tests/build. Hardware suites will refuse to run while
# another driver owns the card and never touch any other GPU.

set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

core_modules='bars device display discovery gmc firmware ip irq psp objects observe ras owners recovery regs soc21 uapi vbios bridge_abi memory submit reserve power video userq kfd'

usage() {
    cat <<USAGE
Usage: bash test.sh SELECTOR [arguments]
No selector (or --list) lists suites without running anything; there is no "all".

  core:unit MODULE [FILTER]   Core unit suite; MODULE is one of: $core_modules
  core:unit --list            List core modules
  build:checks                Symbol allowlist and stack guard reject bad fixture objects
  build:regs AMD_DIR          Generated src/regs, MQD, MES API, GFX data and CWSR tables match AMD_DIR
  build:lint                  Clippy with warnings as errors on the core crate and the kernel crate
  build:kernels KDIR...       Build the module against each kernel tree, keep probe reports
  bridge:compat KDIR...       Compile every kernel/compat.h wrapper against each tree (nothing loaded)
  gpu:ipmap                   Read-only: check each Navi 31 card's sysfs IP map (amdgpu stays bound)
  gpu:vbios FILE              Parse a dumped Navi 31 VBIOS and decode asic_init without hardware
  gpu:firmware                Read-only: parse /lib/firmware/amdgpu blobs, compare versions with amdgpu's sysfs
  core:soak [RELOADS RESETS MODES]  Leak soak on the models: reloads, resets and mode changes (TD05)
  gpu:soak PCI_ADDRESS ... --yes    Leak soak on a card already bound to slate_xtx_7900 (root; TD05)
  gpu:bringup PCI_ADDRESS STAGE... --yes  Staged first bind, checks, ROCm and restore with logs (root)
  gpu:perf [PCI_ADDRESS]      HIP checks and compute benchmarks under the current driver (root, via sudo)
  gpu:profile SECONDS [LABEL] Read-only CPU profile and DRM ioctl timing while a workload runs (root)
  gpu:blocked                 Read-only check for stalled Slate workers and device references (root)
  gpu:crashlog                Copy new kdump kernel logs into /var/log/slate-xtx-tests (root, via sudo)

Planned with later milestones: bridge:callbacks, vm:load, gpu:mesa,
gpu:recovery, gpu:pressure, gpu:power.
USAGE
}

if [[ "$#" -eq 0 || "$1" == --list || "$1" == -h || "$1" == --help ]]; then
    usage
    exit 0
fi

selector=$1
shift

case "$selector" in
    core:unit)
        if [[ "$#" -eq 0 || "$1" == --list ]]; then
            printf '%s\n' $core_modules
            exit 0
        fi
        module=$1
        shift
        if [[ " $core_modules " != *" $module "* ]]; then
            echo "error: unknown core module $module; choose from: $core_modules" >&2
            exit 2
        fi
        cargo test --release --locked --test "core_$module" -- "$@"
        ;;
    build:checks)
        bash tests/build/run_checks.sh
        ;;
    build:lint)
        # Both crates, each from its own manifest: run from kernel/, cargo would lint the
        # root crate again. Clippy needs the rustc of its own toolchain for the kernel crate.
        # The clippy toolchain (rustup's, under CARGO_HOME) goes on PATH for these two calls
        # only, so the module build keeps the system rustc that has rust-src.
        clippy_bin=${CARGO_HOME:-$HOME/.cargo}/bin
        if [[ ! -x "$clippy_bin/cargo-clippy" ]]; then
            clippy_bin=$(dirname -- "$(command -v cargo-clippy)")
        fi
        PATH="$clippy_bin:$PATH" cargo clippy --release --locked --all-targets -- -D warnings
        (cd kernel/rust && PATH="$clippy_bin:$PATH" RUSTC="$clippy_bin/rustc" cargo clippy --release --locked -- -D warnings)
        ;;
    build:regs)
        if [[ "$#" -ne 1 ]]; then
            echo 'usage: test.sh build:regs AMD_DIR (drivers/gpu/drm/amd of Linux 7.4-rc6)' >&2
            exit 2
        fi
        python3 tools/regs-gen/regs_gen.py --amd "$1" --check
        python3 tools/regs-gen/mqd_gen.py --amd "$1" --check
        python3 tools/regs-gen/mes_gen.py --amd "$1" --check
        python3 tools/regs-gen/gfx_data_gen.py --amd "$1" --check
        python3 tools/regs-gen/cwsr_gen.py --amd "$1" --check
        ;;
    build:kernels)
        bash tests/build/kernel_matrix.sh "$@"
        ;;
    gpu:ipmap)
        cargo test --release --locked --test gpu_ipmap -- --ignored --nocapture
        ;;
    gpu:vbios)
        if [[ "$#" -ne 1 ]]; then
            echo 'usage: test.sh gpu:vbios FILE  (dump: sudo cat /sys/kernel/debug/dri/1/amdgpu_vbios > FILE)' >&2
            exit 2
        fi
        SLATE_XTX_VBIOS="$1" cargo test --release --locked --test gpu_vbios -- --ignored --nocapture
        ;;
    gpu:firmware)
        firmware_dir=$(mktemp -d)
        trap 'rm -rf -- "$firmware_dir"' EXIT
        for blob in /lib/firmware/amdgpu/{psp_13_0_0,gc_11_0_0,sdma_6_0_0,smu_13_0_0,vcn_4_0_0,dcn_3_2_0}*.bin*; do
            name=$(basename -- "$blob")
            case "$name" in
                *.zst) zstd -q -d -f -o "$firmware_dir/${name%.zst}" -- "$blob" ;;
                *.xz) xz -d -c -- "$blob" > "$firmware_dir/${name%.xz}" ;;
                *) cp -- "$blob" "$firmware_dir/$name" ;;
            esac
        done
        SLATE_XTX_FIRMWARE_DIR="$firmware_dir" cargo test --release --locked --test core_firmware -- --ignored --nocapture
        SLATE_XTX_FIRMWARE_DIR="$firmware_dir" cargo test --release --locked --test gpu_firmware -- --ignored --nocapture
        ;;
    bridge:compat)
        bash tests/bridge/run_compat.sh "$@"
        ;;
    core:soak)
        # The contract's counts are 1,000 resets and 10,000 mode changes; reloads are slow
        # on the model, so 50 by default.
        SLATE_SOAK_RELOADS=${1:-50} SLATE_SOAK_RESETS=${2:-1000} SLATE_SOAK_MODE_CHANGES=${3:-10000} \
            cargo test --release --locked --test core_device --test core_display -- soak
        ;;
    gpu:soak)
        bash tests/gpu/soak.sh "$@"
        ;;
    gpu:bringup)
        bash tests/gpu/bringup.sh "$@"
        ;;
    gpu:perf)
        bash tests/gpu/perf.sh "$@"
        ;;
    gpu:blocked)
        bash tests/gpu/blocked.sh
        ;;
    gpu:profile)
        bash tests/gpu/profile.sh "$@"
        ;;
    gpu:crashlog)
        bash tests/gpu/crashlog.sh
        ;;
    *)
        echo "error: unknown selector $selector" >&2
        usage >&2
        exit 2
        ;;
esac
