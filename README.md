<!--
Module: slate_xtx.readme
Purpose: Welcome users and contributors to Slate XTX 7900 and Slate Display.
Created: 2026-12-10
Architecture: Entry point to desktop packages, Slate Display, core model tests and kernel builds.
-->

# Welcome to Slate XTX 7900

**Slate** is an experimental, Rust-powered Linux graphics and compute driver for **AMD Radeon RX 7900 XT and XTX** cards (Navi 31, x86-64). It aims for smooth desktop responsiveness, graceful recovery when a GPU job or memory workload misbehaves, and clean everyday controls.

# Why this driver when an official one exists?

While it's impossible to fully prevent memory leaks (and especially so at a lower level), Rust discourages dynamic memory allocation without proper memory tracking. 
In theory, this makes Slate much more robust.

But that is not all: this driver has the main goal of handling memory pressure scenarios more gracefully. 

If a discrete GPU is detected and your system is tight on memory, as a first measure, the external GPU will use some of the reserved memory.
If this is not enough, the discrete GPU will come to help and ease some of the system burden.
Applications which attempt to use excessive memory allocation will, only then, be ejected from memory!

*If you prefer that a specific application runs with either the integrated or external GPU, this behavior can be changed in the settings.*


![Slate Display control panel](docs/slate-panel.png)

## Slate Display

Every driver package includes **Slate Display**, a lightweight GNOME control panel built with HexTk. Open **Slate Display** from your app menu (or run `slate-display`) to:

- **Tune your screen live** — adjust brightness, contrast, gamma, RGB balance, presets, and monitor ICC profiles with instant preview.
- **Switch layouts fast** — project, mirror, or extend displays with a Super+P picker and 30-second safety confirmation.
- **Integrated color profile support** – easily calibrate your monitor!

With shared memory enabled, Slate can route new Mesa OpenGL and Vulkan clients to
the integrated GPU under XTX memory pressure. See [routing and overrides](tools/slate-routing/README.md).
Use **Memory → Application GPU assignments** in Slate Display to pin an application
to a GPU and choose a power profile for the XTX. The launcher also supports VRAM estimates.
Use `slate-xtx-ctl run --game --min-free 6G -- /path/to/game` to request 6 GiB or omit
`--min-free` to use a previous measurement. Explicit GPU assignments take priority.

See the [Slate Display guide](tools/slate-display/README.md) for all panel features and shortcuts.

## Try the desktop packages (0.6 revision 31)

Packages build the kernel module locally with DKMS and add a **Linux — Slate XTX 7900** entry to GRUB while keeping your standard `amdgpu` boot entry intact as a safety net.

- [Ubuntu 26.04 LTS](https://github.com/NullMagic2/Slate_XTX_7900_Linux/releases/download/v0.6-31/slate-xtx-7900_0.6.ubuntu26.04-31_amd64.deb)
- [Linux Mint (Ubuntu 26.04 base)](https://github.com/NullMagic2/Slate_XTX_7900_Linux/releases/download/v0.6-31/slate-xtx-7900_0.6.mint-31_amd64.deb)
- [Debian 13 (trixie-backports)](https://github.com/NullMagic2/Slate_XTX_7900_Linux/releases/download/v0.6-31/slate-xtx-7900_0.6.debian13-31_amd64.deb)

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
