<!--
Module: documentation.style_guide
Purpose: Define source readability, comments, safety and documentation rules.
Created: 2026-12-09
Architecture: Contributors apply these rules across the Rust core, the C bridge,
tests and packaging; ARCHITECTURE.md describes module boundaries and runtime
responsibilities. Adapted from the Slate NTFS style guide.
Editing: AI assistants must not add new sections to this file unless agreed
with the user. Only the ASCII directory tree may be changed freely, and
reference sections may be updated, as minimally as possible.
-->

# Slate XTX 7900 style guide

## Human-readable files and module headers

Handwritten source, scripts, configuration, tests and documentation must be easy
for a person to read. Use clear names, consistent indentation, spaces around
operators and after commas, and blank lines between functions and logical
steps. Split long statements and lists across lines. Avoid minified code,
one-line functions and methods, and multiple unrelated actions on one line.
Write function and method bodies across multiple lines, including short
accessors, so their behavior remains easy to read and extend. Use four spaces
per indentation level in Rust, Python and new C code. Keep required syntax such
as Makefile recipe tabs intact. Generated files and vendored code retain their
upstream format; identify them as generated rather than editing their
formatting by hand.

Every handwritten file must begin with a module-level comment that states its
module name, purpose, creation day and relationship to the rest of the code.
Keep a required shebang, encoding declaration or SPDX line first. Use the
language's normal comment syntax: Rust `//!` documentation, a Python module
docstring, a C block comment or shell/configuration `#` comments. For
documents, use a short introductory note or HTML comment as appropriate.

The creation day is the day the file was first created, written as
`YYYY-MM-DD`; it is not the last-edit date. Preserve it when editing the file.
If the creation day was not recorded, consult the filesystem creation (birth)
timestamp, for example `stat -c '%w' path`, and use that date. Modification
time (`mtime`) and metadata-change time (`ctime`) are not creation timestamps.
Code translated from upstream amdgpu is a new file on the day it is written;
record the upstream file and kernel version it was ported from in its header.
If no date is available, write `Created: unknown`.

Use a single module-name line at the opening of the header; do not repeat the
name in a closing comment. Add comments to important, non-obvious functions and
commands too. Explain the reason, invariant or consequence: register write
ordering, firmware handshakes, fence and lock ordering, timeouts, reset
escalation, memory budget decisions and anything that runs in interrupt
context. Avoid comments that merely restate the syntax. Indent standalone
comments with the code they describe. Leave one space between code and an
inline comment, and one space after a line-comment marker (`//`, `#`, or
`//!`). Preserve `/* ... */` block delimiters. Never run a comment into the
preceding statement. Keep comments next to the decisions they explain and
update them with the code.

Keep comments compact. Each ordinary comment block, including API
documentation and docstrings, must use no more than four lines. An opening
module comment may use up to ten lines. Count blank lines and block delimiters
within the comment. Do not split one explanation into adjacent blocks to bypass
these limits; shorten it and keep only the reason or invariant the reader needs.

For example, the recovery ladder module begins with:

```rust
//! Module: slate_xtx::recovery::ladder
//! Purpose: escalate a hung job from queue reset to full adapter reset.
//! Created: 2026-12-09
//! Ported from: amdgpu_job.c amdgpu_job_timedout, Linux 7.4-rc6.
//! Architecture: the scheduler calls this module when a job deadline passes;
//! it asks the MES client for a queue reset and the SMU client for Mode1.
//! The C bridge only delivers the timer callback and stops the DRM scheduler.
```

Keep one opening module header per source file. After merging source files,
remove their old embedded module headers instead of carrying separate file
provenance blocks into the merged file.

The architecture comment must explain the module's boundary, not just repeat
its filename. Name its important callers, the lower-level services or modules
it uses, and which decisions it owns. State where it passes responsibility to
another layer. Update this description and the directory map in
ARCHITECTURE.md when moving or splitting a module.

## Linux-only target

The project targets Linux only, on x86_64, for the Radeon RX 7900 XT and XTX
(Navi 31: GC 11.0.0, SDMA 6.0.0, PSP and SMU 13.0.0, DCN 3.2.0, VCN 4.0.0). Do
not add product builds, platform adapters, compatibility stubs or fallback
implementations for other operating systems or other GPUs. Express hardware
requirements once, at the IP discovery boundary, and refuse to bind to a device
whose discovered IP versions do not match.

The driver claims only the Navi 31 device. Other AMD GPUs in the same machine,
such as an integrated Phoenix GPU, stay on upstream amdgpu, so installers
unbind and override only the Navi 31 device and never blacklist amdgpu.
amdgpu module parameters are shared with those GPUs; Slate never depends on
them and has its own.

## Kernel range and the C bridge

The module must build and load on every kernel from 5.15 through the current
mainline release. Rust is built freestanding (`x86_64-unknown-none`, no_std,
panic=abort) and linked into the module by Kbuild, exactly as Slate NTFS does.
Never depend on `CONFIG_RUST` or on the in-kernel Rust bindings: they do not
exist on 5.x kernels.

The C bridge stays as small as possible. It may only do what Rust cannot do
from a freestanding object: call kernel functions and macros, register
callbacks, and translate kernel structures into plain values. It must not make
policy decisions. Every bridge function either forwards a kernel event into
Rust or performs one kernel call that Rust requested. The build checks that the
Rust object's unresolved symbols are exactly the bridge's exported callbacks.

Detect kernel API differences in the Kbuild file by probing headers, and pass
the result to C as a define. Prefer probes over `LINUX_VERSION_CODE`, because
distribution kernels backport API changes. Keep every compatibility branch in
the bridge; Rust never sees kernel version differences.

Do not use kernel subsystems that changed shape inside the supported range
when Rust can own the logic instead. TTM, the DRM GPU scheduler, drm_buddy,
drm_exec, drm_gpuvm and the dmem cgroup controller are all newer than 5.15 or
changed incompatibly since. Slate XTX 7900 owns its memory manager, scheduler
and VM in Rust and touches only the stable primitives listed in ARCHITECTURE.md.

## Userspace compatibility

Mesa (radeonsi, RADV) and ROCm talk to the GPU through the amdgpu UAPI. The
driver registers its DRM device under the name amdgpu and implements that UAPI
unchanged: ioctl numbers, structure layouts, flags, error codes and version
numbers. Treat include/uapi/drm/amdgpu_drm.h from the reference kernel as a
frozen contract. An ioctl that is not implemented yet returns the error code
upstream returns for an unsupported request, never a new one.

## Unsafe code and hardware access

Keep `unsafe` in three places only: the FFI boundary with the C bridge, the
MMIO and doorbell accessors, and DMA buffer views. Every other module is safe
Rust. Each `unsafe` block carries a short comment that states the invariant
that makes it sound, within the four-line limit.

Register offsets, field masks and shifts come from generated Rust files made
from AMD's published register headers. Never write a register offset or mask by
hand. Each register access goes through a typed accessor that names the IP
block and instance.

Every wait on hardware or firmware has a named timeout constant and a deadline.
Never spin or sleep without a bound. When a deadline passes, return a typed
error that the recovery ladder understands, rather than retrying silently.

## Memory, the reserve and leaks

Allocate in process context, before the operation that needs the memory. Code
on the recovery path, in interrupt context or under a fence-signalling section
must not allocate from the general kernel allocator; it takes memory from the
reserve pool and returns it afterwards. A failed reserve allocation is an
error the caller handles, never a panic.

Every object the C bridge creates on Rust's behalf (BOs, fences, IRQ handles,
work items, timers, firmware images, DMA mappings) has exactly one Rust owner
type whose drop releases it. Rust code must not keep raw handles outside these
owner types. Teardown is idempotent: running it twice, or after a partial init,
is safe.

Each owner type increments a per-type live counter when created and decrements
it when dropped. Module unload logs every non-zero counter, and the test suites
fail when any counter is non-zero after a suite finishes.

## Reusable modules and data types

Before writing or changing code, inspect the existing modules, data types and
call graph for an implementation that already owns the required behavior. Make
an explicit effort to reuse that implementation by calling it; copying its code
or introducing another equivalent helper does not count as reuse. Check that its
invariants, validation, error handling and ordering match the caller's needs.

Design code for reuse from the start. Give each module a clear responsibility
and each type a coherent meaning with explicit invariants. Each IP block is one
module implementing the shared IP block trait; shared sequences such as ring
setup, fence processing and firmware validation live once, in the core, and IP
modules call them. Keep interfaces small and explicit, and introduce
abstractions only when they support a concrete shared responsibility.

## Tests and selective execution

Production modules CANNOT contain embedded tests, test fixtures or test-only
helper implementations. All tests MUST stay in separate test folders, grouped
by the functionality they verify. Production modules may reference those
external test files without containing their implementations.

Provide explicit selectors or test-name filters so each module or suite can be
run independently. Document the command for each suite. Builds must not run
tests automatically, and the test entry point must list available suites when
no selector is given rather than implicitly running every test. Suites that
need a real GPU refuse to run while another driver is bound to it, and never
unbind the device that drives the user's display unless a flag says so. They never
touch any GPU other than the Navi 31 device under test.

## Named constants

Never use magic numbers. Give numeric values with domain meaning a descriptive
constant, including register offsets, firmware message identifiers, ring sizes,
timeouts, retry limits, memory budgets and firmware version gates. Use the
constant at each relevant call site.

Define each domain concept once in its owning module and import that constant
wherever the same concept is used. Reuse existing constants from the owning
module, the generated register files or the UAPI before adding another
definition. Derive related values from those constants rather than repeating
their numeric values. Do not reuse a constant for a different concept merely
because its value happens to match.

## Formatting and platform

Format Rust with the root rustfmt.toml (120 columns, maximal small heuristics).
Format the C bridge in kernel style except for indentation, which uses four
spaces as above. The project targets 64-bit Linux only. Do not add platform
guards, 32-bit overflow conversions or portable fallbacks; the core crate
asserts the 64-bit assumption once.

## Plain comment text

Do not use backticks in code comments or docstrings, including module headers.
Write identifiers, paths and commands as plain text. Markdown prose outside
code comments may use its normal formatting.

## Creating documentation files

Ask the user before creating any additional Markdown (.md) file. An explicit
request from the user to create a named Markdown file supplies that approval.
Prefer updating existing documentation when the user has not requested a new
file. Do not create extra Markdown reports or notes without asking first.

## Areas for Improvement

These are places where the upstream amdgpu driver is known to fall short on
Navi 31. Each one is a design target for Slate XTX 7900: the port must not
reproduce the weakness, and each target has a test suite that proves it.

### 1. Reset and ring-timeout recovery

What upstream does: a hung job gets no soft recovery on GFX 11. The driver
tries a per-queue reset through MES, which needs ME 2280 and MEC 2410 firmware
or newer, and otherwise goes straight to a Mode1 reset of the whole adapter.
When MES itself stops answering, every later step depends on the component
that has already failed.

Evidence:
- [drm/amd #2421](https://gitlab.freedesktop.org/drm/amd/-/issues/2421): RX
  7900 XTX, Firefox, "MES failed to response" and "failed to unmap legacy
  queue", soft reset fails and the driver falls back to Mode1 with VRAM lost.
- [CVE-2026-89812](https://bugzilla.redhat.com/show_bug.cgi?id=2535352): the
  MES ring's fences were not force-completed before a reset, so the first MES
  submission after a Mode1 reset waited forever (-110) and the GPU stayed
  wedged until a second reset. Fixed in Linux 7.4 by realigning MES and KIQ
  fences in amdgpu_device_pre_asic_reset.
- [drm/amd #2643](https://gitlab.freedesktop.org/drm/amd/-/issues/2643) and
  [#3056](https://gitlab.freedesktop.org/drm/amd/-/issues/3056): RX 7900
  crashes under compute load.

Targets:
- Model recovery as an explicit state machine with one owner. Every ring,
  including MES and KIQ rings without a scheduler, is listed in one table that
  the reset path walks, so no ring can be missed.
- Detect an unresponsive MES before using it for a queue reset, with its own
  short deadline, and skip straight to Mode1 when it fails.
- Keep the PSP Mode1 path available when SMU stops answering.
- Bound the whole recovery with a deadline. When it passes, mark the device
  lost, send the DRM wedged event and return -ENODEV, instead of leaving the
  desktop frozen.
- Recovery allocates only from the reserve.
- Test: a fault-injection suite that hangs each ring type, then makes MES and
  SMU unresponsive, and checks that the desktop's next frame arrives within
  the recovery deadline.

### 2. VRAM eviction thrash

What upstream does: when VRAM is full, TTM evicts buffers to GTT and new
allocations fall back to GTT. Upstream did not move buffers back to VRAM
aggressively, protected applications could end up in GTT, and freed system
pages stay in the TTM pool.

Evidence:
- [Phoronix, 7 August 2026](https://phoronix.com/news/More-Aggressive-TTM-Linux-7.3):
  until Linux 7.3, unprotected applications filled VRAM before protected ones
  and protected allocations were pushed to GTT. Natalie Vock's dmem eviction
  series fixed this for amdgpu in 7.3.
- [amd-gfx, May 2023: "No GTT->VRAM unswapping with amdgpu?"](https://lists.freedesktop.org/archives/amd-gfx/2023-May/093007.html).
- [Bugzilla 214425](https://bugzilla.kernel.org/show_bug.cgi?id=214425): TTM
  page pool memory never freed; about 70% of RAM held by idle pool pages after
  an overnight GPU build, leaving the compiler swapping.
- [dri-devel RFC, May 2024: eviction improvements](https://lists.freedesktop.org/archives/dri-devel/2024-May/453022.html).

Targets:
- The compositor's buffers sit in the protected desktop floor and are never
  evicted to make room for a background application.
- Eviction is rate-limited and hysteresis-based so the same buffer cannot move
  back and forth between VRAM and GTT every frame.
- Buffers evicted under pressure move back to VRAM when pressure ends.
- The system page pool is capped and shrinks under memory pressure through a
  registered shrinker, on every supported kernel.
- Suspend pre-evicts in prepare_suspend and refuses cleanly when system RAM is
  short, rather than pushing the machine into swap.
- Test: an oversubscription suite that fills VRAM from a background process
  and measures the compositor's frame times and the number of moves per
  second.

### 3. Memory leaks

What upstream does: ownership is manual. Leaks have been reported in display
code, in TTM and around resets, and some objects survive a failed reset.

Evidence:
- [drm/amd #3094](https://gitlab.freedesktop.org/drm/amd/-/issues/3094): RX
  7900 XT/XTX with two displays, kmemleak reports many 24 KB objects from
  dc_create_transfer_func in the DCN32 validation path; system memory grows
  over hours or days (kernels 6.5 to 6.7).
- [drm/amd #1942](https://gitlab.freedesktop.org/drm/amd/-/issues/1942):
  memory usage slowly increasing with amdgpu.
- [Bugzilla 214029](https://bugzilla.kernel.org/show_bug.cgi?id=214029):
  several bisected leaks in amdgpu and TTM.

Targets:
- One Rust owner per kernel object, with per-type live counters (see Memory,
  the reserve and leaks above).
- Display validation works on borrowed or arena-allocated state that is freed
  in one place at the end of each atomic check.
- A failed reset frees everything it allocated before it returns.
- Test: a soak suite of 10,000 mode changes, 1,000 forced resets and repeated
  module reloads; every live counter and the kernel's slab totals must return
  to their starting values.

### 4. Idle power with several monitors

What upstream does: the memory clock can only change during display blanking.
With several displays, or with refresh rates whose blanking periods do not
line up, the driver keeps the memory clock at its highest state, and some
kernel releases have regressed this.

Evidence:
- [drm/amd #2315](https://gitlab.freedesktop.org/drm/amd/-/issues/2315): RX
  7900 XTX at about 92 W idle with two DisplayPort monitors (165 Hz and
  144 Hz), about 20 W with one, kernel 6.1.
- [drm/amd #2758](https://gitlab.freedesktop.org/drm/amd/-/issues/2758):
  memory clock stuck at maximum.
- [drm/amd #2460](https://gitlab.freedesktop.org/drm/amd/-/issues/2460): the
  opposite, memory clock stuck at the lowest state on kernel 6.2.
- [CachyOS forum, October 2026](https://discuss.cachyos.org/t/linux-7-3-gpu-idle-increased-from-10-w-to-60-anyone-else/37837?page=2):
  RX 7900 XT and XTX idle power rising from about 10 W to about 60 W on Linux
  7.3, memory clock stuck at 1249 MHz, tracked as drm/amd #6019; downgrading to
  7.2 or turning adaptive sync off helps.

Targets:
- Make the memory-clock decision one documented policy in Rust, with its
  inputs (active displays, refresh rates, adaptive sync, blanking alignment)
  and its result visible in debugfs.
- Prefer aligning display timings so the memory clock can switch, and fall back
  to the highest state only when no switch window exists.
- Test: an idle-power suite that records SMU power and memory clock for one,
  two and three displays at mixed refresh rates, with and without adaptive
  sync, and fails on regression against the recorded baseline.
