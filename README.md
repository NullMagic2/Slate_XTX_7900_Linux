<!--
Module: slate_xtx.readme
Purpose: Introduce Slate and show how to build and test it offline.
Created: 2026-12-10
Architecture: Entry point to the core, kernel integration and test suites.
-->

# Slate XTX 7900

Slate is an experimental Linux graphics and compute driver for AMD Radeon
RX 7900 XT and XTX cards (Navi 31) on x86-64. Its goal is to match the
stability and performance of Linux’s `amdgpu` driver while keeping GPU memory
management, scheduling and recovery in Rust.

The project is designed so you can investigate a GPU failure without
repeatedly putting a machine at risk. The same Rust code that programs the
card in the kernel also runs against software models of its registers,
firmware and command queues. For example, a test can erase the GPU’s
completion counters during suspend and check that every queue works after
resume.

> [!WARNING]
> Slate is under development. Live driver switching can hang or reboot the
> machine and cause data loss. HIP transfers involving pageable host memory
> can fault or return incorrect data. Use a dedicated test system with a
> separate display GPU for hardware work. Keep `amdgpu` on your daily driver.

## Start with the software model

With Rust, Cargo and Bash installed, run these commands from the repository
root. They require neither root privileges nor a Radeon card.

```bash
bash build.sh
bash test.sh core:unit device
cargo test --release --locked
```

The device suite exercises probe, command submission, recovery and power
transitions. Run `bash test.sh --list` to explore the other suites. Tests
that require real hardware or firmware are marked as ignored in the Cargo
test run.

## Build the kernel module

Use a configured x86-64 Linux kernel build tree, a matching C toolchain,
GNU Make, binutils, Python 3 and the Rust sources for your compiler
(`rust-src`). With the running kernel’s headers installed, run

```bash
KDIR="/lib/modules/$(uname -r)/build" bash build.sh
```

The build produces `kernel/slate_xtx_7900.ko` and checks the Rust object’s
symbols and stack use. It does not install the module or switch drivers.
The Rust core builds as a freestanding static library, so the target
kernel can have `CONFIG_RUST` disabled.

## Explore the code

| Area | What you’ll find |
| --- | --- |
| [Rust core](src/) | GPU discovery, firmware loading, memory placement, command rings, power management and recovery |
| [Kernel integration](kernel/) | Rust kernel entry points, C bindings to Linux and the vendored AMD Display Core |
| [Model tests](tests/core/) | Simulated hardware, fault injection and regression tests |
| [Hardware tests](tests/gpu/) | Device checks and HIP probes for correctness, FP32 throughput and VRAM copy bandwidth |
| [Tools](tools/) | Register generators, driver inspection and a launcher for using ROCm with Slate |

See the [architecture guide](ARCHITECTURE.md) for the division of work
between Rust and C and the [style guide](STYLE_GUIDE.md) for contribution
conventions.

## Licensing

The Rust packages declare `MIT OR GPL-2.0-only`. Vendored files retain
their upstream notices. See the [packaging copyright information](packaging/debian/copyright)
and the [Display Core source manifest](kernel/dc/MANIFEST.json).
