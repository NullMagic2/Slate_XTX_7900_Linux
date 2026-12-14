//! Module: slate_xtx_kernel::display
//! Purpose: kernel side of the display (M10): the per-device pool, ATOM access, arenas
//! and timing snapshot that kernel/dm reaches through the slate_xtx_rust_display_* and
//! slate_xtx_rust_atom_* exports, and the bridge calls the display block makes.
//! Created: 2026-12-09
//! Architecture: the display block lives in ProbedDevice and talks to C through
//! KernelProbe; C calls back here while a step runs, so these exports never take the
//! device lock. Each device keeps one DisplaySlot: the pool and ATOM state are only
//! touched under kernel/dm's dc_lock, the arenas are claimed one per atomic check.

use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, Ordering};

use slate_xtx::device::probe::{self, ProbedDevice};
use slate_xtx::display::arena::{ArenaStats, DcObjectKind, ValidationArena, ARENA_SLOTS};
use slate_xtx::display::irq::{DisplayIrq, DISPLAY_IRQ_QUEUE};
use slate_xtx::display::mst::{self, MstChoice, MstLink, MstStream, MST_MAX_STREAMS};
use slate_xtx::display::pool::GpuPool;
use slate_xtx::display::timing::{DisplaySnapshot, OutputTiming, MAX_OUTPUTS};
use slate_xtx::display::vrr::{self, VrrRequest};
use slate_xtx::display::DisplaySetup;
use slate_xtx::error::Error;
use slate_xtx::owners::{BridgeObject, OwnerKind};
use slate_xtx::power::idle_mclk::{DisplayConfig, DisplayTiming};
use slate_xtx::vbios::atom::{AtomBios, AtomExecutor, WS_POOL_DWORDS};

use crate::{
    buffer_slice, dword_slice, release, slate_xtx_bridge_alloc_buffer, slate_xtx_bridge_display_create,
    slate_xtx_bridge_display_irq, slate_xtx_bridge_display_release, KernelCard, MAX_DEVICES,
};

/// Bridge kinds of slate_xtx_bridge_display_release (bridge.h SLATE_XTX_DISPLAY_KIND_*).
const KIND_MANAGER: u32 = 1;
const KIND_STATE: u32 = 2;
const KIND_ATOMIC_STATE: u32 = 3;
const KIND_DC_OBJECT: u32 = 4;

/// Bytes of one ATOM workspace dword.
const DWORD_BYTES: usize = 4;

/// The pixel sizes a dumb buffer may use and the pitch alignment of
/// amdgpu_gem_align_pitch, in pixels, for 1, 2 and 3-or-4 bytes per pixel.
const DUMB_PITCH_MASKS: [u32; 4] = [255, 127, 63, 63];
const PAGE_BYTES: u64 = 4096;
const DUMB_MAX_DIMENSION: u32 = 16384;

/// What the ATOM exports need, copied from the setup so they never borrow the device.
#[derive(Clone, Copy)]
struct AtomAccess {
    registers: u64,
    vbios: u64,
    vbios_offset: usize,
    vbios_length: usize,
    scratch: u64,
}

struct DisplayData {
    /// Display vectors of the last IH drain and the manager they go to (M10 IRQs).
    pending_irqs: [Option<DisplayIrq>; DISPLAY_IRQ_QUEUE],
    irq_manager: u64,
    pool: GpuPool,
    atom: Option<AtomAccess>,
    workspace: Option<BridgeObject>,
    snapshot: DisplaySnapshot,
    /// Connectors with a sink at the last report, and whether power has seen it.
    connected: u32,
    power_pending: bool,
    arena_stats: ArenaStats,
}

struct ArenaSlot {
    claimed: AtomicBool,
    arena: UnsafeCell<ValidationArena>,
}

struct DisplaySlot {
    pool_lock: AtomicBool,
    atom_busy: AtomicBool,
    data: UnsafeCell<DisplayData>,
    arenas: [ArenaSlot; ARENA_SLOTS],
}

// SAFETY: data is only reached with pool_lock (pool, snapshot, stats) or atom_busy (atom)
// held, or by create and release, which run while kernel/dm has no step in flight; each
// arena is used only by the check that claimed it.
unsafe impl Sync for DisplaySlot {}

static SLOTS: [DisplaySlot; MAX_DEVICES] = [const {
    DisplaySlot {
        pool_lock: AtomicBool::new(false),
        atom_busy: AtomicBool::new(false),
        data: UnsafeCell::new(DisplayData {
            pending_irqs: [None; DISPLAY_IRQ_QUEUE],
            irq_manager: 0,
            pool: GpuPool::EMPTY,
            atom: None,
            workspace: None,
            snapshot: DisplaySnapshot::EMPTY,
            connected: 0,
            power_pending: false,
            arena_stats: ArenaStats { checks: 0, objects: 0, peak: 0, overflows: 0 },
        }),
        arenas: [const { ArenaSlot { claimed: AtomicBool::new(false), arena: UnsafeCell::new(ValidationArena::EMPTY) } };
            ARENA_SLOTS],
    }
}; MAX_DEVICES];

fn slot(cookie: u64) -> Option<&'static DisplaySlot> {
    SLOTS.get((cookie as usize).checked_sub(1)?)
}

/// Runs f on the slot's data with the short pool lock held (allocations, snapshots).
fn with_data<R>(slot: &DisplaySlot, f: impl FnOnce(&mut DisplayData) -> R) -> R {
    while slot.pool_lock.compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
        core::hint::spin_loop();
    }

    // SAFETY: pool_lock is held, so this is the only reference to the data.
    let result = f(unsafe { &mut *slot.data.get() });

    slot.pool_lock.store(false, Ordering::Release);
    result
}

/// KernelProbe::display_create: the slot's pool and ATOM access, then the manager.
pub(crate) fn create(setup: &DisplaySetup) -> Result<u64, Error> {
    let slot = slot(setup.cookie).ok_or(Error::InvalidArgument)?;
    let mut workspace = 0;

    // SAFETY: allocates a kernel buffer for the ATOM workspace; the owner frees it.
    let status = unsafe { slate_xtx_bridge_alloc_buffer((WS_POOL_DWORDS * DWORD_BYTES) as u64, &mut workspace) };
    if status < 0 {
        return Err(Error::from_errno(status as i64));
    }

    let workspace = BridgeObject::adopt(OwnerKind::KernelBuffer, workspace, release);

    with_data(slot, |data| {
        data.pool = GpuPool::new(setup.pool_bytes);
        data.workspace = Some(workspace);
        data.snapshot = DisplaySnapshot::EMPTY;
        data.atom = Some(AtomAccess {
            registers: setup.registers,
            vbios: setup.vbios,
            vbios_offset: setup.vbios_offset as usize,
            vbios_length: setup.vbios_length as usize,
            scratch: setup.atom_scratch,
        });
    });

    let mut handle = 0;
    // SAFETY: setup is a valid, initialised struct for the duration of the call.
    let status = unsafe { slate_xtx_bridge_display_create(setup, &mut handle) };

    if status < 0 {
        forget(setup.cookie);
        return Err(Error::from_errno(status as i64));
    }

    Ok(handle)
}

/// Clears the slot once the manager is gone.
fn forget(cookie: u64) {
    if let Some(slot) = slot(cookie) {
        let workspace = with_data(slot, |data| {
            data.pool.clear();
            data.atom = None;
            data.workspace.take()
        });

        drop(workspace);
    }
}

/// Release of the display owner kinds; the manager's cookie is read before it goes.
pub(crate) fn release_object(kind: OwnerKind, handle: u64) {
    let bridge_kind = match kind {
        OwnerKind::DisplayManager => KIND_MANAGER,
        OwnerKind::DisplayState => KIND_STATE,
        OwnerKind::DisplayAtomicState => KIND_ATOMIC_STATE,
        _ => KIND_DC_OBJECT,
    };

    // SAFETY: handle came from the matching display call and its owner releases it once.
    unsafe { slate_xtx_bridge_display_release(bridge_kind, handle) };
}

/// KernelProbe::display_teardown: the manager is gone, so is the slot's state.
pub(crate) fn teardown(cookie: u64) {
    forget(cookie);
}

/// Under the device lock: moves the drained display vectors into the device's slot,
/// in its own frame so the interrupt path's stack does not carry the queue.
#[inline(never)]
pub(crate) fn stash_irqs(index: usize, device: &mut ProbedDevice) {
    let irqs = device.irq_stats.take_display_irqs();
    let manager = device.display.manager().unwrap_or(0);

    if let Some(slot) = SLOTS.get(index) {
        with_data(slot, |data| {
            for irq in irqs.into_iter().flatten() {
                if let Some(free) = data.pending_irqs.iter_mut().find(|pending| pending.is_none()) {
                    *free = Some(irq);
                }
            }

            data.irq_manager = manager;
        });
    }
}

/// After the device lock is dropped: hands every stashed vector to kernel/dm.
#[inline(never)]
pub(crate) fn deliver_irqs(index: usize) {
    let (irqs, manager) = match SLOTS.get(index) {
        Some(slot) => with_data(slot, |data| {
            (core::mem::replace(&mut data.pending_irqs, [None; DISPLAY_IRQ_QUEUE]), data.irq_manager)
        }),
        None => return,
    };

    if manager == 0 {
        return;
    }

    for irq in irqs.iter().flatten() {
        // SAFETY: manager is the live display manager of the device being serviced;
        // remove cancels this work before the manager is released.
        unsafe { slate_xtx_bridge_display_irq(manager, irq.src_id, irq.context) };
    }
}

/// Display firmware calls and ASIC_INIT share the same ATOM scratch memory.
/// Never spin on a display callback while holding the recovery lock.
pub(crate) fn with_post_access<T>(index: usize, run: impl FnOnce() -> T) -> Result<T, Error> {
    let slot = SLOTS.get(index).ok_or(Error::NoDevice)?;
    if slot.atom_busy.swap(true, Ordering::Acquire) {
        return Err(Error::Busy);
    }
    let result = run();
    slot.atom_busy.store(false, Ordering::Release);
    Ok(result)
}

/// amdgpu_atom_execute_table for DC's BIOS parser, on Rust's interpreter.
pub(crate) fn atom_execute(cookie: u64, index: u32, params: *mut u32, bytes: u32) -> i32 {
    let slot = match slot(cookie) {
        Some(slot) => slot,
        None => return Error::NoDevice.to_errno(),
    };

    if index > u8::MAX as u32 || (params.is_null() && bytes != 0) {
        return Error::InvalidArgument.to_errno();
    }

    if slot.atom_busy.swap(true, Ordering::Acquire) {
        return Error::Busy.to_errno();
    }

    // SAFETY: atom_busy is held, so the ATOM state and workspace are this call's alone.
    let data = unsafe { &mut *slot.data.get() };
    let result = match (data.atom, data.workspace.as_ref()) {
        (Some(atom), Some(workspace)) => {
            let dwords = bytes as usize / DWORD_BYTES;
            let mut empty = [0u32; 0];
            // SAFETY: DC passes its parameter struct of bytes bytes, live for the call.
            let ps =
                if dwords == 0 { &mut empty[..] } else { unsafe { core::slice::from_raw_parts_mut(params, dwords) } };

            run_table(&atom, workspace.handle(), index as u8, ps)
        }
        _ => Error::NoDevice.to_errno(),
    };

    slot.atom_busy.store(false, Ordering::Release);
    result
}

fn run_table(atom: &AtomAccess, workspace: u64, index: u8, ps: &mut [u32]) -> i32 {
    let image = buffer_slice(atom.vbios);
    let end = atom.vbios_offset.saturating_add(atom.vbios_length);

    if end > image.len() {
        return Error::InvalidArgument.to_errno();
    }

    let bios = match AtomBios::parse(&image[atom.vbios_offset..end]) {
        Ok(bios) => bios,
        Err(_) => return Error::InvalidArgument.to_errno(),
    };
    let mut card = KernelCard { bar: atom.registers };
    let scratch = dword_slice(atom.scratch);
    let ws_pool = dword_slice(workspace);
    let mut executor = AtomExecutor::new(&bios, &mut card, scratch, ws_pool);

    match executor.execute_table(index, ps) {
        Ok(()) => 0,
        Err(_) => Error::InvalidArgument.to_errno(),
    }
}

/// amdgpu_atom_parse_cmd_header: a command table's format and content revision.
pub(crate) fn atom_cmd_header(cookie: u64, index: u32, frev: *mut u8, crev: *mut u8) -> i32 {
    let slot = match slot(cookie) {
        Some(slot) => slot,
        None => return Error::NoDevice.to_errno(),
    };

    if frev.is_null() || crev.is_null() {
        return Error::InvalidArgument.to_errno();
    }

    if slot.atom_busy.swap(true, Ordering::Acquire) {
        return Error::Busy.to_errno();
    }

    // SAFETY: atom_busy is held, so the ATOM state is this call's alone.
    let atom = unsafe { (*slot.data.get()).atom };
    let revision = atom.and_then(|atom| {
        let image = buffer_slice(atom.vbios);
        let bios = AtomBios::parse(image.get(atom.vbios_offset..atom.vbios_offset + atom.vbios_length)?).ok()?;

        bios.revision(bios.command_table(index as usize)?)
    });

    slot.atom_busy.store(false, Ordering::Release);

    match revision {
        Some((format, content)) => {
            // SAFETY: both pointers are DC's live u8 out-parameters.
            unsafe {
                *frev = format;
                *crev = content;
            }
            0
        }
        None => Error::NoEntry.to_errno(),
    }
}

/// dm_helpers_allocate_gpu_mem and the DMUB windows: an offset inside the pool.
pub(crate) fn display_gpu_alloc(cookie: u64, bytes: u64, align: u64, offset: *mut u64) -> i32 {
    let slot = match (slot(cookie), offset.is_null()) {
        (Some(slot), false) => slot,
        _ => return Error::InvalidArgument.to_errno(),
    };

    match with_data(slot, |data| data.pool.alloc(bytes, align)) {
        Ok(at) => {
            // SAFETY: offset is the caller's live out-parameter.
            unsafe { *offset = at };
            0
        }
        Err(error) => error.to_errno(),
    }
}

pub(crate) fn display_gpu_free(cookie: u64, offset: u64) {
    if let Some(slot) = slot(cookie) {
        let _ = with_data(slot, |data| data.pool.free(offset));
    }
}

/// Claims a free arena for one atomic check; returns its index.
pub(crate) fn display_arena_begin(cookie: u64) -> i32 {
    let slot = match slot(cookie) {
        Some(slot) => slot,
        None => return Error::NoDevice.to_errno(),
    };

    for (index, arena) in slot.arenas.iter().enumerate() {
        if arena.claimed.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).is_ok() {
            with_data(slot, |data| data.arena_stats.checks += 1);
            return index as i32;
        }
    }

    Error::Busy.to_errno()
}

/// Takes over one DC reference; on failure the reference is already released.
pub(crate) fn display_arena_hold(cookie: u64, arena: u32, kind: u32, object: u64) -> i32 {
    let (slot, kind) = match (slot(cookie), DcObjectKind::from_raw(kind)) {
        (Some(slot), Some(kind)) => (slot, kind),
        _ => return Error::InvalidArgument.to_errno(),
    };
    let arena_slot = match slot.arenas.get(arena as usize) {
        Some(arena_slot) if arena_slot.claimed.load(Ordering::Acquire) => arena_slot,
        _ => return Error::InvalidArgument.to_errno(),
    };
    let mut stats = with_data(slot, |data| data.arena_stats);

    // SAFETY: the check that claimed this arena is the only one using it.
    let result = unsafe { &mut *arena_slot.arena.get() }.hold(kind, object, release, &mut stats);

    with_data(slot, |data| data.arena_stats = merge_stats(data.arena_stats, stats));

    match result {
        Ok(()) => 0,
        Err(error) => error.to_errno(),
    }
}

fn merge_stats(current: ArenaStats, update: ArenaStats) -> ArenaStats {
    ArenaStats {
        checks: current.checks,
        objects: current.objects.max(update.objects),
        peak: current.peak.max(update.peak),
        overflows: current.overflows.max(update.overflows),
    }
}

/// Ends a check: every reference the arena holds is released and the arena is free.
pub(crate) fn display_arena_end(cookie: u64, arena: u32) {
    if let Some(arena_slot) = slot(cookie).and_then(|slot| slot.arenas.get(arena as usize)) {
        if arena_slot.claimed.load(Ordering::Acquire) {
            // SAFETY: the claiming check is ending; nothing else uses the arena.
            unsafe { &mut *arena_slot.arena.get() }.release_all();
            arena_slot.claimed.store(false, Ordering::Release);
        }
    }
}

/// C mirror of slate_display_vrr_config.
#[repr(C)]
pub struct VrrConfigC {
    supported: u32,
    state: u32,
    min_uhz: u64,
    max_uhz: u64,
    fixed_uhz: u64,
    btr: u32,
    vsif: u32,
}

/// DP07: the FreeSync configuration of one CRTC after its check.
pub(crate) fn display_vrr(
    min_hz: u32,
    max_hz: u32,
    mode_hz: u32,
    vrr_enabled: u32,
    fixed_uhz: u64,
    config: *mut VrrConfigC,
) {
    if config.is_null() {
        return;
    }

    let request = VrrRequest {
        min_hz,
        max_hz,
        capable: vrr::sink_capable(min_hz, max_hz),
        mode_hz,
        vrr_enabled: vrr_enabled != 0,
        fixed_uhz,
    };
    let decided = vrr::config_for_crtc(&request);

    // SAFETY: config is the caller's live out-parameter.
    unsafe {
        *config = VrrConfigC {
            supported: decided.supported as u32,
            state: decided.state as u32,
            min_uhz: decided.min_uhz,
            max_uhz: decided.max_uhz,
            fixed_uhz: decided.fixed_uhz,
            btr: decided.btr as u32,
            vsif: decided.vsif as u32,
        };
    }
}

pub(crate) fn display_vrr_capable(min_hz: u32, max_hz: u32) -> u32 {
    vrr::sink_capable(min_hz, max_hz) as u32
}

/// C mirror of slate_display_output_timing.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct OutputTimingC {
    active: u32,
    h_active: u32,
    v_active: u32,
    h_total: u32,
    v_total: u32,
    pixel_clock_khz: u32,
    bpc: u32,
    vrr_state: u32,
    vrr_min_hz: u32,
    vrr_max_hz: u32,
}

/// Every commit's enabled outputs, for PM10 and the debugfs report.
pub(crate) fn display_timings(cookie: u64, outputs: *const OutputTimingC, count: u32, connected: u32) {
    let slot = match slot(cookie) {
        Some(slot) => slot,
        None => return,
    };
    let count = (count as usize).min(MAX_OUTPUTS);
    let mut snapshot = [OutputTiming::INACTIVE; MAX_OUTPUTS];

    if !outputs.is_null() {
        // SAFETY: kernel/dm passes count initialised entries, live for the call.
        let entries = unsafe { core::slice::from_raw_parts(outputs, count) };

        for (target, entry) in snapshot.iter_mut().zip(entries) {
            *target = output_timing(entry);
        }
    }

    let active = with_data(slot, |data| {
        let changed = data.snapshot.update(snapshot);
        data.connected = connected;
        data.power_pending |= changed;
        data.snapshot.active_count() != 0
    });
    crate::power::report_display(cookie as usize - 1, connected != 0, active);
}

/// Hands the latest outputs to the power module (PM05 runtime facts, PM10 memory clock
/// floor). kernel/dm calls this from deferred work and retries on EBUSY, since the
/// thread holding the device lock may be waiting for a display step.
pub(crate) fn display_apply_power(cookie: u64) -> i32 {
    let (slot, index) = match (slot(cookie), (cookie as usize).checked_sub(1)) {
        (Some(slot), Some(index)) => (slot, index),
        _ => return Error::NoDevice.to_errno(),
    };
    let (snapshot, pending) = with_data(slot, |data| {
        let pending = core::mem::replace(&mut data.power_pending, false);
        (data.snapshot, pending)
    });

    if !pending {
        return 0;
    }

    let config = power_config(&snapshot);
    let applied = crate::try_with_device(index, |bridge, device| {
        probe::with_power(bridge, device, |hw, power, _| power.display_config_changed(hw, config))
    });

    match applied {
        Err(Error::Busy) => {
            with_data(slot, |data| data.power_pending = true);
            Error::Busy.to_errno()
        }
        _ => 0,
    }
}

/// The PM10 input: the snapshot's outputs as the idle memory clock policy reads them.
fn power_config(snapshot: &DisplaySnapshot) -> DisplayConfig {
    let mut config = DisplayConfig::HEADLESS;

    for (target, output) in config.displays.iter_mut().zip(snapshot.outputs.iter()) {
        *target = DisplayTiming {
            active: output.active,
            h_active: output.h_active,
            v_active: output.v_active,
            h_total: output.h_total,
            v_total: output.v_total,
            pixel_clock_khz: output.pixel_clock_khz,
            refresh_mhz: output.refresh_mhz,
            vblank_us: output.vblank_us,
            bpp: output.bpp,
            adaptive_sync_enabled: output.adaptive_sync_enabled,
            adaptive_sync_active: output.adaptive_sync_active,
            vrr_min_refresh_mhz: output.vrr_min_refresh_mhz,
            vrr_max_refresh_mhz: output.vrr_max_refresh_mhz,
        };
    }

    config
}

fn output_timing(entry: &OutputTimingC) -> OutputTiming {
    let variable = entry.vrr_state == vrr::VrrState::ActiveVariable as u32;
    let fixed = entry.vrr_state == vrr::VrrState::ActiveFixed as u32;

    OutputTiming {
        active: entry.active != 0,
        h_active: entry.h_active,
        v_active: entry.v_active,
        h_total: entry.h_total,
        v_total: entry.v_total,
        pixel_clock_khz: entry.pixel_clock_khz,
        refresh_mhz: OutputTiming::refresh_from_raster(entry.pixel_clock_khz, entry.h_total, entry.v_total),
        vblank_us: OutputTiming::vblank_from_raster(
            entry.pixel_clock_khz,
            entry.h_total,
            entry.v_total,
            entry.v_active,
        ),
        bpp: (entry.bpc * 3).min(u8::MAX as u32) as u8,
        adaptive_sync_enabled: variable || fixed || entry.vrr_state == vrr::VrrState::Inactive as u32,
        adaptive_sync_active: variable || fixed,
        vrr_min_refresh_mhz: entry.vrr_min_hz * 1000,
        vrr_max_refresh_mhz: entry.vrr_max_hz * 1000,
    }
}

/// The latest output snapshot of a device, for the power module (PM10).
pub fn snapshot(cookie: u64) -> Option<DisplaySnapshot> {
    slot(cookie).map(|slot| with_data(slot, |data| data.snapshot))
}

/// amdgpu_mode_dumb_create's layout: pitch aligned as amdgpu_gem_align_pitch, size
/// rounded up to whole pages.
pub(crate) fn dumb_layout(width: u32, height: u32, bpp: u32, pitch: *mut u32, size: *mut u64) -> i32 {
    let cpp = bpp.div_ceil(8);

    if pitch.is_null() || size.is_null() || width == 0 || height == 0 || cpp == 0 || cpp > 4 {
        return Error::InvalidArgument.to_errno();
    }

    if width > DUMB_MAX_DIMENSION || height > DUMB_MAX_DIMENSION {
        return Error::InvalidArgument.to_errno();
    }

    let mask = DUMB_PITCH_MASKS[cpp as usize - 1];
    let aligned = (width + mask) & !mask;
    let bytes_per_row = aligned * cpp;
    let total = (bytes_per_row as u64 * height as u64).next_multiple_of(PAGE_BYTES);

    // SAFETY: both are the caller's live out-parameters.
    unsafe {
        *pitch = bytes_per_row;
        *size = total;
    }

    0
}

/// Text of the debugfs display file: per bound display, its pool, arenas and outputs.
pub(crate) fn display_report(buffer: *mut u8, capacity: u64) -> i64 {
    if buffer.is_null() {
        return Error::InvalidArgument.to_errno() as i64;
    }

    // SAFETY: the debugfs show callback owns this buffer of capacity bytes for the call.
    let bytes = unsafe { core::slice::from_raw_parts_mut(buffer, capacity as usize) };

    crate::objects::format_report(bytes, |out| {
        for (index, slot) in SLOTS.iter().enumerate() {
            let (pool, stats, snapshot) = with_data(slot, |data| (data.pool, data.arena_stats, data.snapshot));

            if pool.size() == 0 {
                continue;
            }

            writeln!(out, "device {index}")?;
            writeln!(
                out,
                "pool {} used {} peak {} live {}",
                pool.size(),
                pool.used_bytes(),
                pool.peak_bytes(),
                pool.live()
            )?;
            writeln!(
                out,
                "arena checks {} objects {} peak {} overflows {}",
                stats.checks, stats.objects, stats.peak, stats.overflows
            )?;
            writeln!(out, "outputs {} generation {}", snapshot.active_count(), snapshot.generation)?;

            for output in snapshot.outputs.iter().filter(|output| output.active) {
                writeln!(
                    out,
                    "  {}x{} {} mHz {} kHz vrr {}",
                    output.h_active,
                    output.v_active,
                    output.refresh_mhz,
                    output.pixel_clock_khz,
                    output.adaptive_sync_active
                )?;
            }
        }

        Ok(())
    }) as i64
}

/// C mirror of slate_display_raster.
#[repr(C)]
pub struct RasterC {
    clock_khz: u32,
    htotal: u32,
    vdisplay: u32,
    vsync_start: u32,
    vsync_end: u32,
    vtotal: u32,
}

/// DP07: the stretched vertical totals of the FreeSync video modes; returns the count.
pub(crate) fn display_fs_modes(base: *const RasterC, min_hz: u32, max_hz: u32, vtotals: *mut u32) -> u32 {
    if base.is_null() || vtotals.is_null() {
        return 0;
    }

    // SAFETY: kernel/dm passes its raster and an array of VIDEO_RATES_MHZ.len() entries.
    let (base, out) = unsafe { (&*base, &mut *(vtotals as *mut [u32; vrr::VIDEO_RATES_MHZ.len()])) };
    let raster = vrr::BaseRaster {
        clock_khz: base.clock_khz,
        htotal: base.htotal,
        vdisplay: base.vdisplay,
        vsync_start: base.vsync_start,
        vsync_end: base.vsync_end,
        vtotal: base.vtotal,
    };

    vrr::video_mode_vtotals(&raster, min_hz, max_hz, out) as u32
}

pub(crate) fn display_fixed_uhz(clock_khz: u32, htotal: u32, vtotal: u32) -> u64 {
    vrr::fixed_refresh_uhz(clock_khz, htotal, vtotal)
}

/// DP07: the HDMI Forum VRR range of a sink's EDID, or ENOENT.
pub(crate) fn display_hdmi_vrr(edid: *const u8, bytes: u64, min_hz: *mut u32, max_hz: *mut u32) -> i32 {
    if edid.is_null() || min_hz.is_null() || max_hz.is_null() {
        return Error::InvalidArgument.to_errno();
    }

    // SAFETY: kernel/dm passes the sink's EDID of bytes bytes and two live out-parameters.
    let edid = unsafe { core::slice::from_raw_parts(edid, bytes as usize) };

    match slate_xtx::display::edid::hdmi_vrr(edid) {
        Some(range) => {
            // SAFETY: as above.
            unsafe {
                *min_hz = range.min_hz;
                *max_hz = range.max_hz;
            }
            0
        }
        None => Error::NoEntry.to_errno(),
    }
}

/// C mirror of slate_display_amd_vsdb.
#[repr(C)]
pub struct AmdVsdbC {
    version: u32,
    freesync: u32,
    min_hz: u32,
    max_hz: u32,
}

/// DP07: the AMD vendor block of a sink's EDID, or ENOENT.
pub(crate) fn display_amd_vsdb(edid: *const u8, bytes: u64, vsdb: *mut AmdVsdbC) -> i32 {
    if edid.is_null() || vsdb.is_null() {
        return Error::InvalidArgument.to_errno();
    }

    // SAFETY: kernel/dm passes the sink's EDID of bytes bytes and a live out-parameter.
    let edid = unsafe { core::slice::from_raw_parts(edid, bytes as usize) };

    match slate_xtx::display::edid::amd_vsdb(edid) {
        Some(found) => {
            // SAFETY: as above.
            unsafe {
                *vsdb = AmdVsdbC {
                    version: found.version as u32,
                    freesync: found.freesync as u32,
                    min_hz: found.min_hz,
                    max_hz: found.max_hz,
                };
            }
            0
        }
        None => Error::NoEntry.to_errno(),
    }
}

/// C mirror of slate_display_mst_link.
#[repr(C)]
pub struct MstLinkC {
    pbn_div: u32,
    slots: u32,
    fec_x1000: u32,
}

/// C mirror of slate_display_mst_stream.
#[repr(C)]
pub struct MstStreamC {
    stream_kbps: u32,
    min_kbps: u32,
    max_kbps: u32,
    min_bpp_x16: u32,
    max_bpp_x16: u32,
    compressible: u32,
    fixed_pbn: u32,
    port_full_pbn: u32,
}

/// C mirror of slate_display_mst_choice.
#[repr(C)]
pub struct MstChoiceC {
    pbn: u32,
    dsc: u32,
    bpp_x16: u32,
}

/// DP03: PBN per slot of an MST link, fixed 20.12.
pub(crate) fn display_mst_pbn_div(link_kbps: u32) -> u32 {
    mst::pbn_div_fixed(link_kbps)
}

/// DP03: PBN of a mode at bpp x16.
pub(crate) fn display_mst_mode_pbn(clock_khz: u32, bpp_x16: u32) -> u32 {
    mst::pbn_for_mode(clock_khz, bpp_x16)
}

/// DP02: peak PBN of a stream bandwidth with the FEC overhead.
pub(crate) fn display_mst_peak_pbn(kbps: u32, fec_x1000: u32) -> u32 {
    mst::peak_pbn(kbps, fec_x1000)
}

/// DP02: the bandwidth a PBN buys (the DSC target for a fair share).
pub(crate) fn display_mst_kbps_for_pbn(pbn: u32) -> u32 {
    mst::kbps_for_pbn(pbn)
}

/// DP02: the DSC fairness plan of one MST link, or its highest-compression fallback;
/// ENOSPC when even that does not fit.
#[inline(never)]
pub(crate) fn display_mst_plan(
    link: *const MstLinkC,
    streams: *const MstStreamC,
    count: u32,
    choices: *mut MstChoiceC,
    max_compression: u32,
) -> i32 {
    let count = count as usize;

    if link.is_null() || streams.is_null() || choices.is_null() || count == 0 || count > MST_MAX_STREAMS {
        return Error::InvalidArgument.to_errno();
    }

    // SAFETY: kernel/dm passes one link, count streams and count choices, all live for the call.
    let (link, streams_c, choices_c) = unsafe {
        (&*link, core::slice::from_raw_parts(streams, count), core::slice::from_raw_parts_mut(choices, count))
    };
    let link = MstLink { pbn_div: link.pbn_div, slots: link.slots, fec_x1000: link.fec_x1000 };
    let mut streams = [MstStream::default(); MST_MAX_STREAMS];
    let mut out = [MstChoice::default(); MST_MAX_STREAMS];

    for (stream, c) in streams.iter_mut().zip(streams_c) {
        *stream = MstStream {
            stream_kbps: c.stream_kbps,
            min_kbps: c.min_kbps,
            max_kbps: c.max_kbps,
            min_bpp_x16: c.min_bpp_x16,
            max_bpp_x16: c.max_bpp_x16,
            compressible: c.compressible != 0,
            fixed_pbn: c.fixed_pbn,
            port_full_pbn: c.port_full_pbn,
        };
    }

    let result = if max_compression != 0 {
        mst::max_compression(&link, &streams[..count], &mut out[..count])
    } else {
        mst::plan(&link, &streams[..count], &mut out[..count])
    };

    if result.is_err() {
        return Error::NoSpace.to_errno();
    }

    for (c, choice) in choices_c.iter_mut().zip(&out[..count]) {
        *c = MstChoiceC { pbn: choice.pbn, dsc: choice.dsc as u32, bpp_x16: choice.bpp_x16 };
    }

    0
}
