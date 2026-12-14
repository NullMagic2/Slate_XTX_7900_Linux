<!--
Module: slate_xtx.readme
Purpose: Welcome users and contributors to Slate XTX 7900 and Slate Display.
Created: 2026-12-10
Architecture: Entry point to desktop packages, Slate Display, core model tests and kernel builds.
-->

# Welcome to Slate XTX 7900

**Slate** is an experimental, Rust-powered Linux graphics and compute driver for **AMD Radeon RX 7900 XT and XTX** cards (Navi 31, x86-64). It aims for smooth desktop responsiveness, graceful recovery when a GPU job or memory workload misbehaves, and clean everyday controls — all while keeping memory management, scheduling, and recovery written in Rust.

Whether you're here to test-drive Slate on your desktop or poke around a GPU driver you can actually test offline without crashing a machine, welcome!

![Slate Display control panel](docs/slate-panel.png)

## Meet Slate Display

Every driver package includes **Slate Display**, a lightweight GNOME control panel built with HexTk. Open **Slate Display** from your app menu (or run `slate-display`) to:

- **Tune your screen live** — adjust brightness, contrast, gamma, RGB balance, presets, and monitor ICC profiles with instant preview.
- **Switch layouts fast** — project, mirror, or extend displays with a Super+P picker and 30-second safety confirmation.
- **Coordinate VRAM & apps** — share desktop memory budget with an integrated GPU when available, protect local VRAM, and assign individual apps to your preferred GPU.

See the [Slate Display guide](tools/slate-display/README.md) for all panel features and shortcuts.

## Try the desktop packages (0.6 revision 11)

Packages build the kernel module locally with DKMS and add a **Linux — Slate XTX 7900** entry to GRUB while keeping your standard `amdgpu` boot entry intact as a safety net.

- [Ubuntu 26.04 LTS](https://github.com/NullMagic2/Slate_XTX_7900_Linux/releases/tag/v0.6-ubuntu26.04-11)
- [Linux Mint (Ubuntu 26.04 base)](https://github.com/NullMagic2/Slate_XTX_7900_Linux/releases/tag/v0.6-mint-11)
- [Debian 13 (trixie-backports)](https://github.com/NullMagic2/Slate_XTX_7900_Linux/releases/tag/v0.6-debian13-11)

> **Heads up:** Slate is still experimental — save your work before testing, and connect your monitor directly to the RX 7900 XTX before rebooting. You can switch back to `amdgpu` at any time from GRUB, or remove the package with `sudo apt remove slate-xtx-7900`. See the [package guide](packaging/debian/README.Debian) for setup and verification details.

## Build & test locally

You don't need root privileges or even a Radeon card to run the test suite — the same Rust core runs against software models of Navi 31's registers, firmware, and command rings:

```bash
bash build.sh
cargo test --release --locked
```

To build `kernel/slate_xtx_7900.ko` against your running x86-64 kernel (no `CONFIG_RUST` required — Rust compiles as a freestanding static library):

```bash
KDIR="/lib/modules/$(uname -r)/build" bash build.sh
```

Run `bash test.sh --list` to explore the hardware, rendering, and compatibility test suites.

## Explore the project

- [src/](src/) — Rust core: discovery, firmware, memory & VRAM pressure, scheduling, power, and recovery
- [kernel/](kernel/) — Freestanding Rust kernel layer, Linux C bridges, and vendored Display Core
- [tools/](tools/) — Slate Display panel, `slate-xtx-ctl` CLI, and register generators
- [tests/](tests/) — Offline software-model tests, bridge tests, and real-hardware probes
- [ARCHITECTURE.md](ARCHITECTURE.md) & [STYLE_GUIDE.md](STYLE_GUIDE.md) — Design overview and contributor conventions

## License

Rust crates are dual-licensed under `MIT OR GPL-2.0-only`. Vendored components retain their upstream notices — see [packaging/debian/copyright](packaging/debian/copyright) and [kernel/dc/MANIFEST.json](kernel/dc/MANIFEST.json).
