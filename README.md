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

## Experimental desktop packages for 0.4

Each package includes the Slate XTX 7900 driver and Slate Display for GNOME.
The driver tries to recover a stalled graphics queue while other applications
keep using their existing contexts. If the GPU needs a full reset, the desktop
session can still end. Save your work before testing and keep the standard
Linux boot entry available for recovery.

Choose a distribution for installation instructions and checksums.

- [Ubuntu 26.04](https://github.com/NullMagic2/Slate_XTX_7900_Linux/releases/tag/v0.4-ubuntu26.04-19)
- [Linux Mint (Ubuntu 26.04 base)](https://github.com/NullMagic2/Slate_XTX_7900_Linux/releases/tag/v0.4-mint-19)
- [Debian 13 (trixie-backports)](https://github.com/NullMagic2/Slate_XTX_7900_Linux/releases/tag/v0.4-debian13-19)

The packages use DKMS to build the module locally. Automatic boot setup
requires one detected 24 GB RX 7900 XTX, systemd, initramfs-tools and
standard GRUB settings with the first entry selected by default.

Save your work and connect your monitor directly to the XTX before restarting.
The installer puts the Slate desktop first in GRUB.

| GRUB entry | Use |
| --- | --- |
| **Linux — Slate XTX 7900** | Start the graphical desktop with GNOME configured to prefer Slate. |
| **Standard distribution entry** | Boot with amdgpu for recovery or comparison. |

The Slate entry uses automatic runtime power management (`runpm=-1`).
A connected display keeps the card awake. Other GPUs retain their usual
drivers. If the screen goes blank, restart and choose the standard
distribution entry. Avoid switching drivers on a live desktop.

To restore the original boot menu, run `sudo apt remove slate-xtx-7900`
and reboot. See the [package guide](packaging/debian/README.Debian) for
verification commands.

## Slate Display for GNOME

Starting with packaging revision 9, the driver package also installs
[Slate Display](tools/slate-display/) and replaces the earlier standalone
package. Open **Slate Display** from the GNOME app menu or run `slate-display`.
Use the panel to adjust brightness, contrast, gamma and RGB balance live,
save presets and choose monitor ICC profiles. Its Super+P picker can switch,
mirror or extend displays with a 30-second confirmation timer.

See the [panel guide](tools/slate-display/README.md) for build requirements
and keyboard shortcuts. The panel uses GNOME Mutter. A different desktop
can run the driver but may lack the display service needed by the panel.

## Desktop memory and application GPUs

In Slate Display open **Memory → Discrete GPU assignments** to select an installed
or running app. Choose a GPU and relaunch from the desktop menu. The list
starts empty. Under **Selected**, choose **Remove** or **System default** to undo an assignment.
See the [panel guide](tools/slate-display/README.md) for limitations.

Under **Video RAM Coordination**, Slate defaults to 4 GiB of shared graphics
memory when it detects a usable integrated GPU at startup. Otherwise it
protects 2 GiB of local VRAM. Saved choices take priority. The slider uses
512 MiB steps up to 8 GiB. Shared mode protects room in the system-memory
GPU mapping budget (GTT). Pages are allocated on demand. The XTX still
renders the desktop, keeps mandatory kernel and scanout space and can use
local VRAM for render targets. This does not guarantee physical RAM under
system-wide memory exhaustion.

Inspect with `slate-xtx-ctl gui-status`. Use `sudo slate-xtx-ctl set-gui shared 4096`
or `sudo slate-xtx-ctl set-gui vram 2048` to change the budget immediately.
The shared budget must fit within half the GTT limit.

### Adjust protected VRAM

With Slate bound, `sudo slate-xtx-ctl set-reserved 512` applies 512 MiB
immediately and remembers it for this PCI slot. The minimum includes the
kernel floor. Add `--temporary` for a single session or use
`sudo slate-xtx-ctl set-reserved default` to clear the saved choice.
Inspect the active value with `slate-xtx-ctl show`. Adjusting the reserve
requires no reboot or initramfs update.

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
| [Rendering tests](tests/gpu/rendering/) | Compare windowed OpenGL performance, frame pacing and offscreen latency on Slate and amdgpu |
| [Tools](tools/) | Register generators, driver inspection and a launcher for using ROCm with Slate |

See the [architecture guide](ARCHITECTURE.md) for the division of work
between Rust and C and the [style guide](STYLE_GUIDE.md) for contribution
conventions.

## Licensing

The Rust packages declare `MIT OR GPL-2.0-only`. Vendored files retain
their upstream notices. See the [packaging copyright information](packaging/debian/copyright)
and the [Display Core source manifest](kernel/dc/MANIFEST.json).
