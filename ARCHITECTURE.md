<!--
Module: slate_xtx::architecture
Purpose: Describe module boundaries, implementation status and kernel compatibility.
Created: 2026-12-09
Architecture: Guides changes across the freestanding Rust core, the C kernel
bridge, userspace tools and tests. Adapted from the Slate NTFS architecture.
Editing: AI assistants must not add new sections to this file unless agreed
with the user. Only the ASCII directory tree may be changed freely, and
reference sections may be updated, as minimally as possible.
-->

# slate-xtx-7900 architecture

## Goal

Build a Rust-first Linux kernel driver for the AMD Radeon RX 7900 XT and XTX
(Navi 31) that keeps the desktop responsive under memory pressure, recovers
from GPU hangs without losing the session, and does not leak. Linux on x86_64
is the only product target. Rust owns hardware programming, firmware
handshakes, memory placement, scheduling, recovery and every policy decision;
the C bridge supplies Linux callbacks and calls the kernel functions Rust asks
for.

The reference behavior is upstream amdgpu in Linux 7.4-rc6 (commit
b83b037f934e, 8 December 2026). The port tracker lists every behavior contract
taken from it, with priority, dependencies, acceptance scenario and
implementation percentage. Contracts marked Improvement go beyond upstream;
the reasons are in Areas for Improvement in STYLE_GUIDE.md.

Source formatting, module headers, comments and documentation creation follow
[STYLE_GUIDE.md](STYLE_GUIDE.md).

### What Rust owns and what the bridge owns

| Concern | Rust core | C bridge |
| --- | --- | --- |
| Device binding | IP discovery parsing, version match, refusal | PCI id table, probe and remove callbacks, BAR mapping and resize |
| Registers | Typed accessors from generated register tables, all sequences | Hands Rust the mapped BAR addresses |
| Firmware | Header parsing, validation, version gates, PSP loading | request_firmware and release_firmware |
| Interrupts | IH ring parsing, source routing, every handler | MSI setup and the top-half that calls Rust |
| Memory | VRAM buddy allocator, GTT manager, placement, eviction, page pool policy, VM page tables, the reserve | Page allocation, DMA mapping, the shrinker registration, mmap fault entry |
| Submission | Ring writes, fences, scheduler, CS parsing, contexts | DRM ioctl table forwarding to Rust, user copies, dma_fence and syncobj glue |
| Recovery | Watchdog, queue recovery and fault containment | Timers, unmap_mapping_range and the wedged uevent |
| Power | SMU mailbox, DPM, gfxoff, BACO, idle memory clock policy | PM callbacks, hwmon registration |
| Display | State ownership around DC, freeze and replay, validation arenas | DRM KMS object registration; DC itself is vendored C at first |
| Teardown | Owner types and live counters for every kernel object | drm_dev_enter and drm_dev_exit, final release callbacks |

The bridge makes no decisions. A bridge function either forwards a kernel event
into Rust or performs one kernel call Rust requested. The build checks that the
Rust object's unresolved symbols are exactly the bridge callbacks.

### Why Rust owns the memory manager and scheduler

Slate XTX 7900 must load on kernels from 5.15 to mainline. The upstream
driver leans on kernel subsystems that did not exist at 5.15 or have changed
shape since: TTM's resource and eviction API, the DRM GPU scheduler, drm_buddy
(now the gpu buddy allocator), drm_exec, drm_gpuvm and the dmem cgroup
controller (6.14, with eviction support for amdgpu added in 7.3). Wrapping each
of these across a dozen kernel versions would make the bridge large and full
of policy. Owning them in Rust keeps the bridge small, keeps behavior the same
on every kernel, and gives the reserve, recovery and leak goals one owner.

The dmem cgroup is used when the kernel has it (Ubuntu 26.04's 7.0 kernel does)
so desktop and application VRAM floors can be set through cgroups. On older
kernels the driver's own protected-client registry provides the same ledger.

### Userspace contract

Mesa (radeonsi and RADV), libdrm and ROCm talk to the GPU through the amdgpu
UAPI. The driver registers its DRM device under the name amdgpu and implements
include/uapi/drm/amdgpu_drm.h from the reference kernel unchanged. Mesa needs
no patches. ROCm talks to KFD (M15, which replaces UQ04's earlier decision): Slate serves
the KFD ioctls of include/uapi/linux/kfd_ioctl.h (1.23) and amdgpu's KFD topology layout
on /dev/kfd when nobody holds that name (the default `kfd_name=auto`), and on its own
device, /dev/slate_kfd, when amdgpu owns /dev/kfd because it drives other GPUs. Then
`tools/slate-xtx-rocm` runs a program with Slate's device and topology mounted over
amdgpu's in a private mount namespace. Mesa's OpenCL and Vulkan use the render node as before.

### Coexistence with amdgpu

amdgpu stays installed and loaded. It keeps driving every other AMD GPU in the
machine, such as an integrated Phoenix GPU. Slate claims only the Navi 31
device after amdgpu releases it, through driver_override; installers never
blacklist amdgpu. amdgpu module parameters affect those other GPUs, so Slate
has its own parameters and never depends on amdgpu's.

### The reserve

Slate protects desktop and recovery allocations separately under memory pressure.

- The reusable system page pool sets aside up to 32 MiB each of cached and
  write-combined pages for compositor allocations, including buffers held by
  desktop clients. Matching GTT budget stays available when other clients reach
  their limit. The kernel can reclaim surplus pages. Returned pages replenish
  each reserve, and device removal releases both. The desktop line in
  `reserve/reserve_pool` reports the total target, available pages by cache
  type and cumulative use in KiB. These pages come from the existing pool cap.
- A system RAM emergency pool, 96 MiB by default, allocated at probe and used
  only by recovery, eviction bounce pages, page-table updates, IB tests and
  coredumps. A grant covers the entire array. Consumed pages count
  against their quota until refill. No application reserves system RAM through
  the driver, so nothing double counts it. Job fences come from a mempool of
  4,096 reserved fence objects, so a fence never waits on reclaim.
- A VRAM eviction or fallback starts global pressure handling only when usable
  VRAM is at or below the low watermark (1/32 of VRAM on Navi 31). This excludes
  unused protected space. After one quiet second and a return to the high
  watermark (1/16), displaced buffers can move back on a low-priority SDMA
  scheduler entity. Buffers charged to a dmem cgroup return in their owner's
  ioctl context. Pressure never triggers inspection or rejection of graphics
  command contents.
- A kernel VRAM floor for rings, page tables, MQDs, MES, firmware and scanout
  re-pinning, reserved as fixed ranges before any user allocation.
- A protected VRAM ledger: the reserved VRAM minimum (reserved_vram_mb, 2 GiB
  by default and never below 512 MiB, changeable at runtime in the card's
  reserve/ sysfs directory), which includes the kernel floor and keeps the rest
  for the desktop whether or not a compositor is recognised, plus every
  application reservation, such as Polystrata-Gamma's, each counted once.
  Admission refuses settings whose total exceeds VRAM. An application that
  reserves by pre-allocating buffers instead of registering is simply using
  VRAM and is not counted twice. The DRM master and processes registered
  through the reserve ioctl are desktop clients; the dmem cgroup's min and low
  protect too when the kernel has the controller.

### Recovery

Slate tries queue recovery first. A timeout defaults to 2,000 ms
per ring class. The driver records a dump from the reserve and checks firmware
support before issuing a queue reset. A failed firmware health check leaves
the original fences active so a late completion can still retire normally.

The watchdog uses a one-shot timer for outstanding submissions. When an
old timer fires after the queue drained or the deadline moved, the worker
checks software deadlines and returns before inspecting buffers or reading
GPU state. It leaves the timer idle when no timed jobs remain. Retirement
renews the next job's deadline on that ring.

At expiry Slate polls fences before considering a reset. For an unfaulted
single-buffer graphics job, Slate checks whether the command processor
still points at that buffer. A matching sample gets a 100 ms confirmation
window. Other jobs use 20 ms. Forward movement within the job's ring
commands, a decrease in the same buffer's remaining count, or completion
of that job's VM flush fence earns another timeout interval. A mismatched
buffer, a rewind or an unreadable counter cannot establish progress.
Explicit command faults receive only a short completion check. Firmware
health checks and compute gang suspension can overlap a late completion,
so Slate checks the job fence again before resetting hardware.

For mapped DRM user queues, an expired deadline first polls for missed
interrupts. With no progress, Slate asks MES to suspend and resume that
gang once per pending head. Only the user's own fence proves completion.
The legacy GFX ring under MES lacks this form of per-job preemption.
During memory eviction a failed DRM unmap can recover locally. Memory
stays protected until firmware or a completed reset confirms release.

On a graphics queue timeout Slate identifies the oldest hardware fence when
two deadlines coincide. A command fault can expire that job early only if
its VMID matches. The failed job and its queued work get error fences.
The scheduler skips replay of work with a recorded memory fault and tracks
every remaining job through replay or teardown. For pooled command buffers,
the scheduler removes the old fence before replay and attaches the replacement
fence on success. A failed replay leaves the job holding its buffer.

When MES acknowledges a GFX reset but the scratch write times out, Slate
tries one queue rebuild. It waits for MES to unmap the queue
and checks that the hardware queue is inactive before clearing any pointers.
The rebuilt queue must write a different scratch value before the scheduler
can replay other clients' work. A missing firmware acknowledgement stops
recovery because the pending request might still execute.

If a directly reset queue remains active, MES confirms removal but hardware
remains active, or the remapped ring fails its scratch test, Slate can try
a GFX 11 command processor restart. This is the same hardware domain as
AMD's gfx_v11_0_soft_reset. It includes compute. Kernel compute fences must
have completed and MES must release the mapped user queues first. Slate
checks all affected hardware queues before pulsing only CP, GFX, CPF,
CPC and CPG. The restart leaves the display controller, memory hubs,
copy and video engines alone. It never rewrites their fence values.

Before replay, the driver reinitializes MES, tests the graphics and compute
rings, checks firmware health and restores the previously mapped user queues.
It invalidates cached page directory ownership and context preambles without
declaring VRAM lost. The recovery report counts CP attempts and successes.
If restart fails after dequeue starts, the affected queues stay offline
with their buffers pinned. A desktop that depends on them can still freeze
and require a reboot. No recovery path requests a whole-card reset.

A successful graphics queue reset admits fresh work even after consecutive
timeouts without an intervening frame. Hang counts and failed fences remain
visible. An explicit command or memory fault still blocks the offending
context. A fatal uncorrectable hardware error stops device access and leaves
the current scanout in place.

The kernel build excludes Mode1. Probe and resume check whether the VBIOS
requires POST. A previously running firmware instance no longer triggers a
whole-card reset on probe. If an interrupted S3 transition leaves the PSP
running, resume reports an error. Manual adapter reset requests return
EOPNOTSUPP. Historical mailbox tests run only in the hosted model.

### The checks belong to these boundaries

| Check | Responsibility |
| --- | --- |
| `build:kernels` | Build the module against 5.15, 6.1, 6.6, 6.12, 7.0 and mainline headers; symbol allowlist, relocation and stack-depth checks |
| `core:unit` | Pure Rust logic with no hardware: discovery parsing, firmware headers, allocator, ledger, eviction planner, scheduler, recovery state machine |
| `bridge:callbacks` | Real C bridge functions with kernel API test doubles: probe unwind, ioctl forwarding, fence glue, shrinker callbacks |
| `vm:load` | Private QEMU guest: module load and unload cycles with kmemleak, no GPU |
| `gpu:bringup` | Real Navi 31: discovery, firmware load, ring and IB tests, VRAM sizing |
| `gpu:mesa` | Real Navi 31: glxinfo, vulkaninfo, vkcube and glmark2 through unmodified Mesa |
| `gpu:recovery` | Real Navi 31: fault injection that hangs each ring type, then MES and SMU; checks the next desktop frame arrives within the recovery deadline |
| `gpu:pressure` | Real Navi 31: background VRAM hog; compositor frame times, moves per second, reserve ledger values |
| `gpu:power` | Real Navi 31: idle power and memory clock with one, two and three displays at mixed refresh rates |
| `gpu:soak` | Real Navi 31: mode changes, queue tests and reloads; live counters and slab totals return to their start |

Hardware suites refuse to run while another driver is bound to the card under
test, never touch any other GPU in the machine, and need an explicit flag to
unbind the GPU that drives the current display. Build checks and callback tests
do not replace hardware validation. Builds do not run tests.

## Human-readable files and module headers

[STYLE_GUIDE.md](STYLE_GUIDE.md) owns formatting, module headers,
creation-date provenance, reusable types, named constants, unsafe-code rules
and comment conventions. Module headers explain local responsibilities and
callers; this document records how modules work together and their directory
layout. Update both when merging or moving code.

## Current state

The current version is **0.6**. Milestones M01 to M15 are implemented; the port tracker holds the implementation percentage of
every contract.

- `build.sh` builds the freestanding Rust archive with flags taken from the
  kernel `.config`, links `slate_xtx_7900.ko` through Kbuild without
  CONFIG_RUST, then runs the symbol allowlist, GOT relocation and stack-depth
  checks and saves the API probe report under `build/probes/`.
- The C bridge registers a PCI driver for 1002:744C only, with no autoload
  alias, and maps BAR 5 on request. It registers a DRM device named amdgpu
  (KMS 3.65.0) with amdgpu's feature flags, including atomic modesetting over
  an empty mode config until display lands, whose 22 ioctls, from the vendored
  7.4-rc6 `amdgpu_drm.h`, are all forwarded to Rust inside `drm_dev_enter`.
  `kernel/mm_bridge.c` copies the VBIOS sources into Rust-owned buffers.
  `kernel/compat.h` wraps the kernel APIs that changed between 5.15 and
  mainline, chosen by the probes in `kernel/probe_api.sh`.
- The Rust core owns the probe state machine, the IP discovery parser, the
  Navi 31 ownership check, the owner type with per-kind live counters, and the
  ioctl dispatcher. CTX, CS, BO_LIST, WAIT_CS, WAIT_FENCES, FENCE_TO_HANDLE,
  INFO and the GEM ioctls have handlers; the others return EINVAL until theirs land. The
  reference card's real IP map (read from amdgpu sysfs by `test.sh gpu:ipmap`)
  passes the ownership check.
- Probe copies the discovery table from 64 KiB below the top of VRAM through
  the MM index window (or the location in the DRIVER_SCRATCH registers),
  parses it with every IP's register bases (or reads amdgpu/ip_discovery.bin
  when the `discovery_file=1` module parameter is set) and claims the card
  only when its IP map passes. The seven early register offsets are written by hand, as
  upstream does, and `test.sh core:unit regs` checks them against the tables
  `tools/regs-gen` generates from AMD's headers into `src/regs`.
- Every kernel object Rust creates (BARs, buffers, IRQ vectors and handlers,
  work items, timers, firmware, DMA memory, fences, GEM objects) has one typed
  owner with live and created counters, readable in
  `/sys/kernel/debug/slate_xtx_7900/owners`; unload closes admission and logs
  any leak (tracker TD01).
- After claiming, probe loads the VBIOS in upstream order (ATRM, ACPI VFCT,
  VRAM shadow, ROM BAR or platform copy, SMUIO SPI ROM),
  posts the card through the Rust ATOM interpreter when BIOS scratch 7 says
  asic_init has not run (after the PSP bootloader is ready), resizes the VRAM
  BAR when firmware left it small, and maps the doorbell and write-combined
  VRAM BARs. Nothing has run on hardware yet, so bind it only for bring-up
  work.
  `packaging/slate-xtx-bind.sh` moves the card with driver_override; it never
  blacklists amdgpu.
- IP blocks implement one trait with the 19 upstream hooks; the core runs them
  in the upstream order and phases with per-block status, unwinding only the
  blocks that came up, and gates clocks and power after late init (ungating
  before teardown and suspend). Probe brings up COMMON (ASPM when the kernel
  enabled it on the link, NBIO init, the HDP flush remap, the doorbell and
  self-ring apertures, HDP and LSDMA gating for GC 11.0.0) and GMC 11:
  VRAM and GART placement, the GART table pointed at a dummy page, the MMHUB
  apertures and a TLB flush. Remove unregisters DRM, takes the blocks down in
  reverse and frees the rest; it waits for a slot held by a reset.
- Probe then runs PSP 13 in the firmware-loading step: it loads every Navi 31
  firmware file (sizes, versions and section ranges checked), reads the PSP
  runtime database, runs two-stage DRAM training when the VBIOS asks for it,
  walks the bootloader chain unless the sOS is already alive, creates the KM
  ring, sizes and sets up the TMR from the TOC, loads PMFW and every engine
  ucode with RLC autoload, the register list and the ASD, HDCP and DTM TAs.
  Firmware versions, PSP state and the version gates are readable in
  `/sys/kernel/debug/slate_xtx_7900/firmware`.
- Probe then brings up IH 6.0, GFX 11 (RLC, CSB, MES-KIQ with legacy queue
  mapping through MES), SDMA 6 and MES 11, runs a ring and IB test on every
  ring, and starts the job scheduler with one kernel entity per ring. The
  graphics ring, writeback slots and IH rings use coherent system memory
  through the GART. Other command rings, MQDs and the IB pool stay in VRAM.
  The MSI handler queues work that drains IH, processes ring fences,
  retires jobs and starts ready ones under the device lock.
- Command submission: contexts per file with upstream priorities and reset
  queries, a fixed-table scheduler (priorities, round robin, 32 queued jobs per
  entity, 2 in hardware per ring, finished, scheduled and foreign dependencies,
  VMID flushes), the CS parser with gangs, implicit sync and syncobj waits and
  signals, and dma_fence export through syncobjs and sync_files. Every job fence
  signals with ENODEV at remove. Lock order is memory, then device; user copies
  happen before either lock.
  Desktop work goes first on the graphics ring. A program whose jobs keep it waiting
  then runs one job at a time, and a job that keeps it waiting a full second is cancelled.
- The memory manager (M05) is implementation-complete: buddy VRAM with
  cleared-page tracking; GTT with a NUMA-local page pool and shrinker; GEM
  ioctls including the doorbell domain and INFO memory queries; an O(1) LRU in
  TTM eviction order; 4-level VMs updated by SDMA with fragment bits and 2 MiB
  PDE-as-PTE; GPU page faults routed from IH, failing only the faulting VMID's
  jobs; dma-buf with peer-to-peer VRAM export; and suspend pre-eviction that
  refuses rather than swaps, plus a hibernation backup of pinned VRAM. Hardware
  resume (PM06) calls memory::resume_memory once the blocks are back. All memory
  state sits behind one lock per device.
- The reserve (M06) protects compositor pages and GTT budget separately
  from a 96 MiB RAM emergency pool. It also keeps the kernel floor with a
  scanout window, and the ledger with the reserved VRAM minimum
  (reserved_vram_mb) and app reservations, with anti-thrash limits and a
  restore mover; see the reserve section above.
- Interrupts (M08): IH routes fences, CP errors (queue-level recovery), VM
  faults (retry faults through a soft ring with the retry CAM acknowledged),
  fatal DF, MP0 and RLC errors (RAS recovery) and the THM and MP1 thermal and
  power-source alerts by their upstream SOC21 ids. The SW CTF limit comes from
  the PMFW powerplay table, and the alerts re-arm after reset and resume. A
  software over-temperature alert is re-checked after 50 ms and a confirmed
  one, or a hardware CTF, powers the system off in order.
- Recovery (M07) uses the per-ring watchdog, reserve-backed coredumps, queue
  reset, GFX 11 CP restart and replay described above. Debugfs reports queue failures.
- Power (M09) brings up the SMU 13.0.0 block after PSP at probe and resume
  following smu_smc_hw_setup (the
  PMFW powerplay table with the VBIOS BoardTable, allowed features, PCIe
  parameters, DPM tables). It serves the upstream power sysfs files (DPM levels,
  performance levels, profiles, OverDrive with gpu_od/fan_ctrl, pp_features),
  hwmon, the reference-counted GFXOFF with its 100 ms delay, GMC, ATHUB and the
  other gating flags with the cg_mask and pg_mask parameters, runtime PM through
  BACO or BAMACO, and S3 and S4 (repost when the card lost power, IB tests, then
  memory). The idle memory-clock policy (PM10) sets a UCLK floor and explains
  itself in `/sys/kernel/debug/slate_xtx_7900/power`. Tested on a PMFW model; not
  run on hardware.
- Teardown (M13): every owner also counts in its device's scope (the debugfs owners
  file has one column per device), so remove names what that device still holds; the
  remove of a card the PCI core can no longer reach marks it gone, and every MMIO and
  doorbell access checks that token and fails with ENODEV; DRM is unplugged first in
  remove, so new ioctls fail while open files stay valid until closed; a running reset
  is waited for before teardown; delayed work is owned (DelayedWork) or cancelled
  synchronously at detach. `test.sh core:soak` runs reloads, failed probes, full resets
  and 10,000 validation arenas in the hosted model.
- User queues (M12): the USERQ, USERQ_SIGNAL and USERQ_WAIT ioctls create GFX, compute
  and SDMA user queues through MES when the user_queue parameter and the firmware gates
  allow it (otherwise ENOTSUPP, as upstream). `src/userq` keeps the queues, their five
  upstream states with a state trace, user fences on a seq64 page mapped read-only into
  each VM, hang deadlines with MES queue reset and USERQ diagnostics, and per-process
  eviction fences: before the memory manager moves a buffer of such a process, its
  queues come off MES, and a resume work validates the VM and maps them again (or marks
  them INVALID_VA). MQDs, gang and process contexts are pinned VRAM pages charged to the
  process. User fences sit in buffers' fence sets beside job fences. Not run on hardware;
  the reference card's firmware is too old for GFX and compute user queues.
- Display (M10): the DCN 3.2 subset of DC and DMUB is vendored unchanged from
  7.4-rc6 in `kernel/dc` by `tools/dc-vendor` (212 files, register headers cut to
  the macros used). `kernel/dm` is Slate's display manager: DC services, DDC and
  AUX, DMUB windows in a 16 MiB kernel VRAM pool, connectors, planes with the GFX 11
  modifiers, overlay planes with zpos and alpha, DSC on DP SST and over MST, DP MST
  topology managers (`dm_mst.c`: one connector per display behind a hub, sideband
  messages, payloads through the four drm_dp_mst API shapes from 5.15 to 7.4 chosen
  by probes), colour management (degamma, CTM, gamma), FreeSync ranges as upstream
  (AMD vendor block, MSA rule) with video modes, HDMI VRR with VTEM, HDMI and DP CEC,
  the HDA audio component, atomic check and commit, hotplug, dumb buffers and the
  fbdev console (DRM's emulation; a dumb buffer's kernel map is its pin in the scanout
  window, read through the VRAM BAR, so it never conflicts with scanout). The display
  block runs last in the lifecycle; every step runs on the manager's own workqueue,
  so DC gets a fresh stack. Rust owns the S3 state, a validation arena per atomic check and the
  output timings it hands to power, parses the HDMI Forum VRR range, the AMD vendor
  block and FreeSync video rasters, and decides MST bandwidth (PBN, time slots and the
  DSC fairness between a link's streams, `src/display/mst.rs`); DRM's MST check stays
  the final judge. No HDCP or PSR/Replay (no contract asks; the desktop card has no
  eDP). Not run on hardware.
- Video (M11): VCN 4.0 (two unified rings) and JPEG 4.0 take user jobs through CS
  (AMDGPU_HW_IP_VCN_ENC and VCN_JPEG; a high-priority context gets no VCN ring, as
  upstream). A stream bound to VCN 1 whose IBs ask for AV1 or another codec beyond
  H.264, HEVC and VP9 moves to VCN 0 after its jobs finish; JPEG IBs are checked
  register by register and run from kernel copies; neither engine writes user fences.
  Secure IBs run only on rings that take them (gfx, and the VCN secure ring, which is
  chosen only with TMZ, off on GC 11.0.0 as upstream); gfx frames switch TMZ per IB.
  With vcnfw_log=1 the VCN firmware writes a log after fw_shared, read and consumed
  through debugfs amdgpu_vcn_N_fwlog.
  The ring and IB tests run in one ungated window at probe and resume. A job
  for a gated instance stays queued until begin_use ungates it (the DPG SRAM loads
  through PSP) and takes the video power profile; a delayed work gates an instance one
  second after its last fence and drops the profile with the last VCN instance. The
  INFO ioctl answers the device, IP, firmware, register, clock, sensor, VBIOS, video
  caps and IB-limit queries libdrm, radeonsi, RADV and VA-API make. Tested on the GPU
  model; not run on hardware.
- Observability (M14): the DRM minor's debugfs directory has upstream's
  `amdgpu_firmware_info` (from the INFO FW_VERSION snapshot), `amdgpu_fence_info`,
  `amdgpu_gpu_recover` (returns EOPNOTSUPP) and an
  `amdgpu_ring_NAME` dump for every ring in the ring table, MES and KIQ included, with
  `amdgpu_mqd_NAME` for the rings with an MQD and write-only `amdgpu_error_NAME`. A read
  during a reset waits for it on the device lock; a lost device or a gated video ring is
  reported from driver state. The PCI device has gfx, compute, sdma, vcn and jpeg
  `*_reset_mask` files computed from the firmware gate table. RAS is decided at probe from
  the VBIOS ECC bits as upstream does (off on the 7900 XTX, so no `ras/` directory); on ECC
  SKUs UMC 8.10 errors are counted, UE pages retired in VRAM against `bad_page_threshold`
  and `ras/features`, `umc_err_count` and `gpu_vram_bad_pages` appear. Those SKUs also load
  the PSP RAS TA (init flags, GECC boot setting), keep bad pages in the board's EEPROM
  table (v2.1, over the SMU I2C bus; reloaded and retired at probe, BADG and RMA past a
  user threshold) and get `dri/N/ras/` with `ras_ctrl` (enable, disable, UMC injection
  through the TA, retire_page) and `ras_eeprom_reset`. The UMC ECC interrupt (DF source 0)
  runs a RAS work that queries, retires and saves, and reports fatal errors for containment.
  Without UMC RAS it is dropped, as upstream. Error counts come from the PMFW
  ECC info table where PMFW exports one (MP1 13.0.10), else from the UMC MCA banks, which
  is Navi 31's case; poison mode needs a DF poison query, which Navi 31's DF 4.2 lacks, so
  it stays off, as upstream. The RAS decision is in
  `/sys/kernel/debug/slate_xtx_7900/ras`.

- KFD (M15, first round): /dev/slate_kfd (`kernel/kfd_bridge.c`) with the version 1.23
  ioctl table and the topology tree (CPU node, Navi 31 node, its memory bank, the 206
  caches amdgpu lists, IO links), whose sizes match amdgpu's on the reference card. A KFD
  process is the address space that opened the device; ACQUIRE_VM binds it to a render-node
  file, and everything else works through that file: VRAM and GTT allocations are its GEM
  buffers (VRAM never falls back to GTT, the reserve ledger applies, local memory and
  AVAILABLE_MEMORY leave the protected VRAM out), and AQL compute and SDMA queues are KFD
  entries in the user-queue table (`src/kfd/mqd.rs` MQDs, MES ADD_QUEUE as a KFD process
  with the GFX 11 CWSR trap handler, a two-page doorbell slice per process). So eviction,
  reset, suspend and teardown treat them like DRM user queues, and KFD needs no user-queue
  firmware. Events use the user-allocated event page; IH hands CP, SDMA and SQ signals,
  page faults and bad opcodes to a KFD worker. With MES scheduler 0x8c or
  later, the driver can reset individual hung KFD queues. Only the affected
  processes receive exception events. On older firmware Slate retains
  ownership of resources until the hardware confirms release. Round 2 added USERPTR (`kernel/kfd_userptr.rs`: as upstream, the pages are
  faulted in through HMM without pinning under an MMU interval notifier, an invalidation
  takes the process's queues off, and the resume work faults the buffer again and rewrites
  its mappings before they return), the MMIO remap page, dma-buf export, import and info,
  and the SMI event stream (process, VM fault, reset and queue eviction and restore lines);
  round 3 added secondary processes (CREATE_PROCESS) and the debugger for rocgdb (KF12,
  `kernel/kfd_debug.rs` and `src/kfd/debug.rs`): all fifteen dbg_trap operations, the
  runtime_enable handshake with the debugger, per-process SPI, flag and address watch
  state that MES loads through SET_SHADER_DEBUGGER, debugger suspend and resume of single
  queues (a suspended queue stays off MES through eviction and restore), the GC 11.0.0
  CWSR workaround, exception events on the debugger's fd and exceptions sent to the
  runtime through the queue's save area. SVM (KF11, `kernel/kfd_svm.rs`, `src/kfd/svm.rs`)
  keeps each process's ranges and attributes as upstream does; with XNACK off a range is
  mapped on the GPU at its CPU address when access is granted. As upstream, HMM faults the
  pages in without pinning them under an MMU interval notifier, and any invalidation takes
  the process's queues off before the pages change; the user-queue resume work maps the
  changed ranges again before the queues return (device-lock holders never enter direct
  reclaim, since a notifier may run from it). A prefetch location on the GPU migrates the
  range into a pinned VRAM buffer as device-private pages (`kernel/kfd_migrate.rs`, the
  pagemap registered on first use, copies on SDMA), and a CPU touch (its granularity
  window) or a prefetch to system memory brings it back. A range left partly in each is
  split by residency and each piece mapped on its own; a pagemap whose device goes while
  pages are out is unmapped with the last of them, or at unload. USERPTR and SVM faults
  run with no driver lock held, since mmap of /dev/slate_kfd takes the KFD lock under
  mmap_lock. CRIU (KF13,
  `kernel/kfd_criu.rs`, `src/kfd/criu.rs`) serves the five CRIU_OP operations for the
  amdgpu CRIU plugin, from the process itself or its ptracer with CAP_CHECKPOINT_RESTORE or
  CAP_SYS_ADMIN: a pause mark in the user-queue table keeps the process's queues off MES,
  buffers travel as dma-bufs whose fds are installed only when the operation succeeds, and
  queues are recorded with their MQD images. RESTORE binds the plugin's render node, keeps
  the GPU id the process had, and makes buffers and events; userptr buffers, queues and SVM
  ranges need the restored memory, so RESUME makes them on the target's address space before
  the queues run. Each process has upstream's proc/<pid> sysfs directory (pasid, VRAM in
  use, SDMA activity, time evicted, CU occupancy read from SPI under a GFXOFF hold,
  migrated pages, one directory per queue), kept from lock-free statistics
  (`kernel/kfd_proc.rs`, `src/kfd/procfs.rs`); the profiler ioctl takes the device's PMC
  lock and sets every KFD queue's perfcount bit (PTL control needs PSP support Navi 31
  lacks, as upstream); AQL queue buffers are mapped twice at half size; a process may have
  127 queues (the user-queue table holds 128). Not run on hardware.

`test.sh build:kernels` builds the module and compiles every `compat.h` wrapper
against 5.15, 6.1, 6.6, 6.12 and 7.4-rc6 (Ubuntu mainline header packages) and
against 7.0.0-43 and 7.0.0-44; all seven pass, with the probe reports in
`build/probes/`. The module has not been loaded on hardware or in a VM. On the reference system the 7900 XTX is the boot
GPU and drives the only connected monitor, so binding Slate to it blanks the
desktop until the display moves to the iGPU.

The kernel module is `slate_xtx_7900.ko`, loaded as `slate_xtx_7900`. The DRM
driver name is amdgpu, for userspace compatibility.

Reference system used so far: Ubuntu 26.04.1 with kernel 7.0.0-44-generic, a
Sapphire Pulse RX 7900 XTX at 03:00.0 (1002:744C) and a Phoenix integrated GPU
at 11:00.0, both bound to amdgpu. The kernel has CONFIG_RUST=y and
CONFIG_CGROUP_DMEM=y; Slate uses neither for building, but uses the dmem
cgroup when present. All Navi 31 firmware files are installed from
linux-firmware 20260319.

### Kernel compatibility of the reference source

The amdgpu source from Linux 7.4-rc6 is in-tree code. It does not build as an
out-of-tree module against the 7.0 kernel on the reference system, because it
calls DRM core and TTM interfaces added after 7.0, such as the dmem eviction
changes in 7.3. It cannot work on 5.x kernels at all: Navi 31 support first
appeared upstream in the 6.x series, and the infrastructure listed under "Why
Rust owns the memory manager and scheduler" is missing there. The 7.0 kernel's
own amdgpu already drives the card and remains the fallback.

### Planned phases

1. Build, bridge and bring-up: M01, M02, M03 and the COMMON, GMC, IH, PSP and
   SMU blocks, enough to post the card, load firmware and manage its power.
2. Submission and recovery: M04, M07 and M08 with GFX, SDMA and MES.
3. Memory and the reserve: M05 and M06.
4. Power: M09.
5. Display: M10, starting with vendored DC behind a narrow interface.
6. Video, user queues and observability: M11, M12 and M14.
7. Teardown and leak accounting (M13) is built alongside every phase.
8. KFD compute for ROCm: M15.

## Directory structure

The core is one no_std crate built two ways: freestanding for the kernel and
hosted for unit tests and tools. IP blocks implement one trait and share ring,
fence and firmware helpers from the core; no IP module copies another's
sequences. Register offsets and masks live in generated files made from AMD's
register headers and are never edited by hand.

`build.sh` builds the core, tools and test binaries, and the kernel module when
KDIR is set. `test.sh` lists suites when run without a selector; `test.sh
SUITE --list` lists the cases in one suite.

~~~text
Cargo.toml                  core crate manifest
rustfmt.toml                120 columns, maximal small heuristics
build.sh                    builds core, tools and, with KDIR, the module
test.sh                     selective test entry point
src/
  lib.rs                    core crate root, 64-bit assertion, module map
  error.rs                  shared error and result types used by every layer
  regs/                     generated register tables (do not edit) and the typed resolver in mod.rs
  device/                   probe state machine, discovery parser, ownership check, IP block trait and phase tables,
                            INFO facts (info.rs) and video power gating (video.rs)
  ip/
    soc21.rs                COMMON block, NBIO 4.3, HDP 6.0, gating flags
    gmc11.rs                GMC 11, MMHUB 3.0, GFXHUB, GART, VM hubs
    vmhub.rs                hub aperture, GART and TLB-flush sequences shared by MMHUB and GFXHUB
    ih6.rs                  IH 6.0 rings and source routing
    psp13.rs                PSP 13 bootloader chain, KM ring, TOC and TMR, engine ucode, RLC autoload, TAs
    psp_training.rs         PSP runtime database and two-stage DRAM training through the bootloader
    psp_report.rs           text of the debugfs firmware file: files, ucode table, PSP state, gates
    smu13.rs                SMU 13.0.0 message channel, message, table and feature ids, thermal IRQs
    thermal13.rs            THM and MP1 interrupt enable, ack, fan limits and the temperature read
    pptable13.rs            thermal-interrupt view of the PMFW combo table: SW CTF limit and fan-abnormal offset
    gfx11.rs                GFX 11, RLC, IMU, KIQ, CP error handlers
    gfx11_rings.rs          GFX, compute and KIQ ring functions and PM4 emitters
    pm4.rs                  PM4 packet opcodes and field encoders
    cp_firmware.rs          CP, MES and SDMA firmware facts the blocks share
    mqd_v11.rs, mes11_api.rs, gfx11_data.rs   generated MQD layouts, MES API and GFX tables (do not edit)
    mes11.rs                MES 11 client and health check
    sdma6.rs                SDMA 6 rings and packet emitters
    vcn4.rs, jpeg4.rs       VCN 4.0 and JPEG 4.0 blocks, rings, ring and IB tests, ring resets, the VCN
                            instance check and the JPEG CS parser
    umc810.rs               UMC 8.10 error counters, MCA status and error addresses to retired pages
  vbios/                    VBIOS checks, VFCT lookup, ATOM interpreter, posting
  firmware/                 checked blob headers, the Navi 31 file catalog, the ucode table, version gates
  submit/                   rings, fences, scheduler, CS parser, contexts
  memory/                   VRAM buddy allocator, GTT manager, page pool, eviction planner, VM
  reserve/                  RAM emergency pool, kernel floor and scanout window, protected-client ledger,
                            move throttle, restore mover, dmem charges, sysfs text
  recovery/                 queue recovery, timeouts, VRAM magic, reserve grants,
                            coredump writer, user queue hang checks, fault injection
  power/                    SMU block and power manager (mod.rs), driver-table layouts, DPM, GFXOFF, OverDrive,
                            profiles, sensors and fan, BACO runtime PM, suspend sequence, idle memory clock policy,
                            the SMU software I2C controller (smu_i2c.rs)
  display/                  display block (mod.rs), freeze and replay, validation arenas, GPU pool, DCE IRQ
                            routing, VRR rules and FreeSync video modes, HDMI VRR and AMD VSDB from EDID,
                            MST bandwidth and DSC fairness, output timings
  userq/                    user queues: manager, states and trace, user fences on seq64, eviction fences
  kfd/                      KFD: topology text, MQDs and CU masks, events, IH picks, process tables, the CWSR
                            trap handler (cwsr_gfx11.rs, generated), CRIU records (criu.rs), proc/<pid> files
                            (procfs.rs); memory/kfd.rs and
                            uapi/kfd.rs serve it
  observe/                  upstream debugfs text and ring dumps (firmware info, fence info), reset masks
  ras/                      RAS SKU check, UMC error counts, bad pages and threshold, ras/ sysfs text,
                            the EEPROM bad-page table (eeprom.rs) and ras_ctrl commands (ctrl.rs)
  owners/                   owner types for bridge objects, live and created counters, unload admission gate
  uapi/                     amdgpu UAPI structures and ioctl handlers, the INFO queries (info.rs)
kernel/
  freestanding.rs           no_std staticlib root, panic handler, Rust side of the C ABI
  objects.rs                kernel side of the typed owners: ObjectBridge, release, IRQ/work/timer callback table
  memory.rs, memory_pool.rs kernel side of the memory manager: storage, lock, page pool, GEM entry points
  submit.rs                 kernel side of submission: device lock users, CS and context ioctls, fence ops for memory
  reserve.rs                kernel side of the reserve: emergency pool and refill, dmem region, restore timer, ioctl, sysfs
  irq.rs                    kernel side of thermal interrupts: alert arming, SW CTF re-check, orderly power-off
  power.rs                  kernel side of power: sysfs and hwmon, GFXOFF work, dev_pm_ops, runtime PM, debugfs
  display.rs                kernel side of display: pool, ATOM access, arenas, timings and power updates for kernel/dm
  recovery.rs               kernel side of recovery: watchdog timer, recovery work, RecoveryOps, device-lost and
                            fault gates, coredump handoff, fault injection
  userq.rs                  kernel side of user queues: USERQ ioctls, hang and resume work, eviction hook, close
  info.rs                   kernel side of AMDGPU_INFO: snapshot under the locks, user copies after them
  video.rs                  kernel side of video power gating: begin_use after service and CS, the idle work
  observe.rs                kernel side of M14: debugfs and sysfs reads under the locks, RAS state and retirement
  kfd.rs                    kernel side of KFD: open, release, ioctls, mmap, topology files, the KFD work, reset events
  kfd_debug.rs              kernel side of the KFD debugger: dbg_trap, runtime_enable, debug events (child of kfd.rs)
  kfd_svm.rs                kernel side of KFD SVM: the SVM ioctl, HMM-faulted GPU mappings, revalidation, munmap
                            (child of kfd.rs)
  kfd_userptr.rs            KFD userptr buffers through HMM: notifiers, faults, restore after invalidation
                            (child of kfd.rs)
  kfd_migrate.rs            KFD SVM VRAM migration: device-private pagemap, VRAM buffers, CPU faults (child of kfd.rs)
  kfd_proc.rs               KFD per-process sysfs (proc/<pid>): files and lock-free statistics (child of kfd.rs)
  kfd_criu.rs               kernel side of KFD checkpoint and restore: the CRIU operations (child of kfd.rs)
  bridge.h                  the C ABI shared by both languages (callbacks Rust may call)
  pci_bridge.c              module entry, probe, remove, BARs, PM callbacks
  drm_bridge.c              DRM driver registration, ioctl forwarding, syncobj
  mm_bridge.c               Rust-owned kernel buffers, VBIOS copies from ACPI VFCT and the ROM BAR
  dma_bridge.c              coherent DMA buffers and DMA-mapped system pages
  gem_bridge.c              dma_fence and GEM buffer-object glue
  memory_bridge.c           user GEM objects, system page arrays, mmap faults, memory locks, dma-buf
  reserve_bridge.c          reserve module parameters, the reserve/ sysfs group, dmem cgroup calls
  irq_bridge.c              the SW CTF re-check delayed work and orderly_poweroff
  power_bridge.c            power parameters, power sysfs and gpu_od/fan_ctrl, hwmon, runtime PM, GFXOFF work
  recovery_bridge.c         lockup_timeout, PCI state, mapping revocation, wedged uevent, devcoredump, recovery work
  userq_bridge.c            fence identity and unwrapping for USERQ_WAIT
  kfd_bridge.c              /dev/slate_kfd and its topology sysfs tree, the KFD lock and waits, KFD works, lookups
  sync_bridge.c             device locks, syncobjs, fence waits and wakeup callbacks, sync_file export
  async_bridge.c            MSI vectors, IRQ handlers, work items, timers, module workqueue
  sys_bridge.c              firmware images, debugfs owners, firmware, recovery and power files, module services
  kms_bridge.c              display manager create, steps on its workqueue, IRQs, KMS attach before drm_dev_register
  video_bridge.c            the video idle delayed work and the CRTC lookup of INFO CRTC_FROM_ID
  observe_bridge.c          the DRM minor's amdgpu_* debugfs files, reset_mask and ras/ sysfs, RAS parameters
  dm/                       Slate's display manager over DC: services, helpers, DMUB, IRQ and hotplug,
                            connectors (DSC, CEC), MST, planes, colour, audio component, atomic check and
                            commit, states; include/ holds the shims
  probe_api.sh              kernel API probes, generates kernel_api.h (the per-kernel probe report)
  compat.h                  wrappers over kernel APIs that changed between 5.15 and mainline
  core_fingerprint.sh       Rust source hash folded into the module's srcversion
  check_symbols.sh          unresolved-symbol allowlist generated from bridge.h
  check_stack.py            stack-depth guard for every Rust entry point
  uapi/                     vendored amdgpu_drm.h from the reference kernel (7.4-rc6) and Slate's own
                            slate_xtx_drm.h (the reserve ioctl)
  dc/                       vendored DCN 3.2 display core and DMUB (upstream format, generated by tools/dc-vendor),
                            stubs for unreachable generations, Kbuild.inc and forwarding headers for 5.15
  Makefile                  Kbuild assembly and kernel API probes for 5.15 to mainline
  rust/                     freestanding crate manifest
  tests/                    bridge callback tests and VM scripts
tools/
  slate-xtx-ctl/            userspace control: reserve settings, ledger view, recovery history
  slate-xtx-rocm/           runs a ROCm program against /dev/slate_kfd in a private mount namespace
  regs-gen/                 generator for src/regs from AMD register headers
  dc-vendor/                vendors the DCN 3.2 subset of display/ into kernel/dc (function-level walk)
tests/
  core/                     unit suites for the core, grouped by module, with shared builders in support/
  gpu/                      hardware suites: ipmap and firmware (read-only), soak.sh (leak soak); later bringup, mesa, recovery, pressure, power
  build/                    build-check fixtures, probe fixtures and the kernel build matrix
  bridge/                   compat.h compile check, later the bridge callback tests
  fixtures/                 discovery maps, firmware headers, recorded baselines
packaging/                  DKMS configuration, bind script with driver_override, udev rules
~~~
