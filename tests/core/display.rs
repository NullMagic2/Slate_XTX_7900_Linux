//! Module: tests::core::display
//! Purpose: unit tests for the display block (M10): lifecycle, freeze and replay across
//! a reset (DP05), S3 save and restore (DP06), VRR rules (DP07), the validation arena
//! (DP08), the GPU pool, DCE interrupt routing, the timing snapshot and the MST
//! bandwidth model (DP03, DP02: PBN, slots and the DSC fairness on a modelled link).
//! Created: 2026-12-09
//! Architecture: drives slate_xtx::display against a fake DisplayContext that records
//! every display-manager step and every released object, so ownership and the order of
//! steps are checked without DC or hardware; selected with test.sh core:unit display.

#[path = "support/discovery_image.rs"]
mod discovery_image;
#[path = "support/firmware_files.rs"]
mod firmware_files;

use std::collections::HashMap;
use std::sync::Mutex;

use slate_xtx::device::discovery::{parse, IpMap};
use slate_xtx::device::ip::IpBlock;
use slate_xtx::display::arena::{
    tagged_handle, untag_handle, ArenaStats, DcObjectKind, ValidationArena, ARENA_CAPACITY,
};
use slate_xtx::display::edid::{amd_vsdb, hdmi_vrr, AmdVsdb, HdmiVrr};
use slate_xtx::display::irq::{classify, DisplayIrqClass, DisplayIrqQueue, DISPLAY_IRQ_QUEUE, IH_CLIENT_DCE};
use slate_xtx::display::mst::{
    fits, kbps_for_pbn, max_compression, pbn_div_fixed, pbn_for_mode, peak_pbn, plan, time_slots, MstChoice, MstLink,
    MstStream, FEC_X1000_8B_10B, SLOTS_8B_10B,
};
use slate_xtx::display::pool::{GpuPool, DISPLAY_POOL_BYTES, MAX_POOL_ALLOCATIONS, POOL_GRANULE};
use slate_xtx::display::timing::{DisplaySnapshot, OutputTiming, MAX_OUTPUTS};
use slate_xtx::display::vrr::{
    config_for_crtc, fixed_refresh_uhz, low_framerate_compensation, sink_capable, video_mode_vtotals, BaseRaster,
    VrrRequest, VrrState, VIDEO_RATES_MHZ,
};
use slate_xtx::display::{
    dcn_present, parse_dmcub_header, Display, DisplayContext, DisplayOp, DisplayPhase, DisplayPrepare, DisplaySetup,
    TilingFacts, DCN_MAJOR, DCN_MINOR,
};
use slate_xtx::error::{Error, Result};
use slate_xtx::ip::gmc11::McLayout;
use slate_xtx::ip::Hardware;
use slate_xtx::owners::{live_count, OwnerKind, ReleaseFn};
use slate_xtx::regs::gc_11_0_0 as gc;
use slate_xtx::regs::resolve;
use slate_xtx::submit::irq::{dispatch, IrqOutcome, IrqStats};
use slate_xtx::submit::state::SubmitState;
use slate_xtx::submit::GpuMemory;

use firmware_files::{dmcub, navi31_files, FakeFirmware};

const TABLE_VERSION: u16 = 3;
const VRAM_BASE: u64 = 0x80_0000_0000;
const COOKIE: u64 = 1;
const MANAGER: u64 = 0xffff_8880_0000_1000;
const FROZEN: u64 = 0xffff_8880_0000_2000;
const SAVED: u64 = 0xffff_8880_0000_3000;

/// Gfx11 GB_ADDR_CONFIG of the reference card: 2^5 pipes, 2^3 packers.
const GB_ADDR_CONFIG: u32 = 0x0004_0345;

/// Tests that compare global owner counters, or create owners others count, hold this,
/// so parallel tests do not change a counter under them.
static DC_COUNTER: Mutex<()> = Mutex::new(());

/// Objects the fake release function saw, shared by every test thread.
static RELEASED: Mutex<Vec<(OwnerKind, u64)>> = Mutex::new(Vec::new());

fn record_release(kind: OwnerKind, handle: u64) {
    RELEASED.lock().unwrap().push((kind, handle));
}

fn released(handle: u64) -> bool {
    RELEASED.lock().unwrap().iter().any(|(_, seen)| *seen == handle)
}

fn reference_map() -> IpMap {
    let image = discovery_image::build(&discovery_image::fixture("navi31_sapphire_pulse"), TABLE_VERSION, &[]);
    let mut map = IpMap::new();

    parse(&image, &mut map).unwrap();
    map
}

/// A display context that records each manager step and answers with fixed handles.
struct FakeDisplay {
    map: IpMap,
    regs: HashMap<u32, u32>,
    next_vram: u64,
    steps: Vec<(DisplayOp, u64)>,
    created: Option<DisplaySetup>,
    fail: Option<DisplayOp>,
    teardowns: u32,
    firmware: FakeFirmware,
}

impl FakeDisplay {
    fn new() -> FakeDisplay {
        let map = reference_map();
        let mut regs = HashMap::new();

        regs.insert(resolve(&map, gc::GB_ADDR_CONFIG, 0).unwrap(), GB_ADDR_CONFIG);

        FakeDisplay {
            map,
            regs,
            next_vram: 0x10_0000,
            steps: Vec::new(),
            created: None,
            fail: None,
            teardowns: 0,
            firmware: FakeFirmware::new(navi31_files()),
        }
    }

    fn ops(&self) -> Vec<DisplayOp> {
        self.steps.iter().map(|(op, _)| *op).collect()
    }
}

impl Hardware for FakeDisplay {
    fn ip_map(&self) -> &IpMap {
        &self.map
    }

    fn read_dword(&mut self, dword: u32) -> Result<u32> {
        Ok(*self.regs.get(&dword).unwrap_or(&0))
    }

    fn write_dword(&mut self, dword: u32, value: u32) -> Result<()> {
        self.regs.insert(dword, value);
        Ok(())
    }

    fn delay_us(&mut self, _microseconds: u32) {}

    fn vram_fill64(&mut self, _offset: u64, _value: u64, _count: u64) -> Result<()> {
        Ok(())
    }
}

impl GpuMemory for FakeDisplay {
    fn reserve_vram(&mut self, size: u64, align: u64) -> Result<u64> {
        let at = self.next_vram.next_multiple_of(align.max(1));

        self.next_vram = at + size;
        Ok(at)
    }

    fn write_vram(&mut self, _offset: u64, _bytes: &[u8]) -> Result<()> {
        Ok(())
    }

    fn read_vram(&mut self, _offset: u64, _bytes: &mut [u8]) -> Result<()> {
        Ok(())
    }

    fn fill_vram64(&mut self, _offset: u64, _value: u64, _count: u64) -> Result<()> {
        Ok(())
    }

    fn vram_gpu_address(&self, offset: u64) -> u64 {
        VRAM_BASE + offset
    }

    fn write_doorbell32(&mut self, _index: u32, _value: u32) -> Result<()> {
        Ok(())
    }

    fn write_doorbell64(&mut self, _index: u32, _value: u64) -> Result<()> {
        Ok(())
    }
}

impl DisplayContext for FakeDisplay {
    type Objects = FakeFirmware;

    fn display_objects(&mut self) -> FakeFirmware {
        self.firmware.clone()
    }

    fn display_supported(&self) -> bool {
        true
    }

    fn display_layout(&self) -> Option<McLayout> {
        Some(McLayout { fb_start: VRAM_BASE, vram_base_offset: 0x40_0000, ..McLayout::EMPTY })
    }

    fn display_external_rev(&mut self) -> Result<u32> {
        Ok(1)
    }

    fn display_create(&mut self, setup: &DisplaySetup) -> Result<u64> {
        self.created = Some(*setup);
        Ok(MANAGER)
    }

    fn display_op(&mut self, manager: u64, op: DisplayOp, argument: u64) -> Result<u64> {
        assert_eq!(manager, MANAGER, "every step names the manager create returned");
        self.steps.push((op, argument));

        if self.fail == Some(op) {
            return Err(Error::TimedOut);
        }

        Ok(match op {
            DisplayOp::Freeze => FROZEN,
            DisplayOp::Suspend => SAVED,
            _ => 0,
        })
    }

    fn display_release(&self) -> ReleaseFn {
        record_release
    }

    fn display_teardown(&mut self, cookie: u64) {
        assert_eq!(cookie, COOKIE);
        self.teardowns += 1;
    }
}

fn prepared() -> Display {
    let mut display = Display::new();

    display.prepare(DisplayPrepare {
        cookie: COOKIE,
        pdev: 1,
        registers: 2,
        vram_bar: 3,
        vbios: 4,
        vbios_offset: 0,
        vbios_length: 0x1_0000,
        atom_scratch: 5,
        chip_id: 0x744c,
        revision: 0xc8,
    });
    display
}

/// A display brought up the way probe does: early, software, then hardware init.
fn running(context: &mut FakeDisplay) -> Display {
    let mut display = prepared();

    display.early_init(context).unwrap();
    display.sw_init(context).unwrap();
    display.hw_init(context).unwrap();
    display
}

#[test]
fn dp01_reference_card_has_dcn_3_2_and_its_bases() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let map = reference_map();

    assert!(dcn_present(&map), "the Sapphire Pulse map carries DCN {DCN_MAJOR}.{DCN_MINOR}.0");
    assert_eq!(slate_xtx::display::ip_bases(&map, slate_xtx::device::discovery::DMU_HWID)[0], 0x12);
    assert!(!dcn_present(&IpMap::new()), "no DMU entry means a headless card");
}

#[test]
fn dp01_lifecycle_creates_dc_inside_a_reserved_pool() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut context = FakeDisplay::new();
    let display = running(&mut context);
    let setup = context.created.unwrap();

    assert_eq!(context.ops(), vec![DisplayOp::HwInit]);
    assert_eq!(display.phase(), DisplayPhase::Running);
    assert_eq!(display.manager(), Some(MANAGER));
    assert_eq!(setup.cookie, COOKIE);
    assert_eq!(setup.pool_bytes, DISPLAY_POOL_BYTES);
    assert_eq!(setup.pool_offset % (2 << 20), 0, "the pool is 2 MiB aligned");
    assert_eq!(setup.pool_gpu_address, VRAM_BASE + setup.pool_offset);
    assert_eq!(setup.fb_start, VRAM_BASE);
    assert_eq!(setup.dcn_bases[0], 0x12);
    assert_eq!(setup.chip_id, 0x744c);
    assert_eq!(setup.external_rev_id, 1);
    assert_eq!(setup.atom_scratch, 5);
    assert_eq!(setup.tiling.num_pipes, 32);
    assert_eq!(setup.tiling.num_pkrs, 8);
    assert_ne!(setup.dmcub_firmware, 0, "the DMCUB image is handed over by handle");
    assert_eq!(context.steps, vec![(DisplayOp::HwInit, GB_ADDR_CONFIG as u64)]);
}

#[test]
fn dp01_gb_addr_config_refreshes_on_hw_init_and_defaults_when_zero() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut context = FakeDisplay::new();
    let reg = resolve(&context.map, gc::GB_ADDR_CONFIG, 0).unwrap();

    // Zero during sw_init (before PSP/GFX RLC autoload) falls back to Navi 31 default.
    context.regs.insert(reg, 0);
    let mut display = prepared();
    display.early_init(&mut context).unwrap();
    display.sw_init(&mut context).unwrap();
    let setup = context.created.unwrap();
    assert_eq!(setup.tiling, TilingFacts::decode(gc::GB_ADDR_CONFIG_DEFAULT));
    assert_eq!(setup.tiling.num_pipes, 32);
    assert_eq!(setup.tiling.num_pkrs, 32);
    assert_eq!(setup.tiling.pipe_interleave, 256);

    // After GFX hw_init populates GB_ADDR_CONFIG, Display::hw_init forwards the live value to DM.
    context.regs.insert(reg, 0x0000_0545);
    display.hw_init(&mut context).unwrap();
    assert_eq!(context.steps, vec![(DisplayOp::HwInit, 0x0000_0545)]);
}

#[test]
fn dp04_dmcub_header_gives_psp_and_bss_ranges() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let file = dmcub();
    let layout = parse_dmcub_header(&file[..40], file.len() as u64).unwrap();

    assert_eq!(layout.version, 0x0700_2f00);
    assert_eq!(layout.inst_const_bytes, 200_000);
    assert_eq!(layout.bss_data_offset, layout.inst_const_offset + 200_000);
    assert_eq!(layout.bss_data_bytes, 84_176);
    assert_eq!(parse_dmcub_header(&file[..40], 1000), Err(Error::InvalidArgument), "ranges past the file are refused");
    assert_eq!(parse_dmcub_header(&file[..20], file.len() as u64), Err(Error::InvalidArgument));
}

#[test]
fn dp04_missing_dmcub_leaves_the_card_headless() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut context = FakeDisplay::new();
    let mut files = navi31_files();

    files.remove(slate_xtx::firmware::catalog::names::DMCUB);
    context.firmware = FakeFirmware::new(files);

    assert_eq!(prepared().early_init(&mut context), Err(Error::NoDevice));
}

#[test]
fn dp05_freeze_hands_the_copy_to_replay_and_frees_it() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut context = FakeDisplay::new();
    let mut display = running(&mut context);

    display.set_reset_mode(true);
    display.suspend(&mut context).unwrap();
    assert_eq!(display.phase(), DisplayPhase::Frozen);
    assert!(display.is_frozen());
    assert!(!released(FROZEN) || display.is_frozen());

    display.resume(&mut context).unwrap();
    display.set_reset_mode(false);

    assert_eq!(context.ops(), vec![DisplayOp::HwInit, DisplayOp::Freeze, DisplayOp::Replay]);
    assert_eq!(context.steps[2].1, FROZEN, "replay gets the frozen copy");
    assert!(released(FROZEN), "the copy is freed after a successful replay");
    assert!(!display.is_frozen());
    assert_eq!(display.phase(), DisplayPhase::Running);
    assert_eq!(display.stats.freezes, 1);
    assert_eq!(display.stats.replays, 1);
}

#[test]
fn dp05_failed_replay_still_frees_the_copy() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut context = FakeDisplay::new();
    let mut display = running(&mut context);
    let live = live_count(OwnerKind::DisplayState);

    display.set_reset_mode(true);
    display.suspend(&mut context).unwrap();
    assert_eq!(live_count(OwnerKind::DisplayState), live + 1);

    context.fail = Some(DisplayOp::Replay);
    assert_eq!(display.resume(&mut context), Err(Error::TimedOut));
    assert_eq!(live_count(OwnerKind::DisplayState), live, "no copy outlives a failed replay");
    assert_eq!(display.stats.replay_failures, 1);
}

#[test]
fn rc14_device_lost_frees_the_copy_and_holds_the_frame() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut context = FakeDisplay::new();
    let mut display = running(&mut context);
    let live = live_count(OwnerKind::DisplayState);

    display.set_reset_mode(true);
    display.suspend(&mut context).unwrap();
    display.hold_static_frame(&mut context);

    assert_eq!(live_count(OwnerKind::DisplayState), live);
    assert_eq!(display.phase(), DisplayPhase::Lost);
    assert_eq!(*context.ops().last().unwrap(), DisplayOp::HoldStatic);

    // Once lost, neither re-init nor teardown programs DCN again.
    display.resume(&mut context).unwrap();
    display.hw_fini(&mut context).unwrap();
    assert_eq!(*context.ops().last().unwrap(), DisplayOp::HoldStatic);
}

#[test]
fn dp06_s3_saves_and_restores_the_atomic_state() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut context = FakeDisplay::new();
    let mut display = running(&mut context);
    let live = live_count(OwnerKind::DisplayAtomicState);

    display.suspend(&mut context).unwrap();
    assert_eq!(display.phase(), DisplayPhase::Suspended);
    assert_eq!(live_count(OwnerKind::DisplayAtomicState), live + 1);

    display.resume(&mut context).unwrap();
    assert_eq!(context.ops(), vec![DisplayOp::HwInit, DisplayOp::Suspend, DisplayOp::Resume]);
    assert_eq!(context.steps[2].1, SAVED);
    assert_eq!(live_count(OwnerKind::DisplayAtomicState), live);
}

#[test]
fn dp08_teardown_releases_the_manager_once() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut context = FakeDisplay::new();
    let mut display = running(&mut context);
    let live = live_count(OwnerKind::DisplayManager);

    display.hw_fini(&mut context).unwrap();
    display.sw_fini(&mut context).unwrap();
    display.sw_fini(&mut context).unwrap();

    assert!(released(MANAGER));
    assert_eq!(live_count(OwnerKind::DisplayManager), live - 1);
    assert_eq!(context.teardowns, 1, "the kernel side is forgotten once");
    assert_eq!(display.phase(), DisplayPhase::Off);
}

#[test]
fn dp08_arena_releases_everything_a_check_created() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let live = live_count(OwnerKind::DcObject);
    let mut stats = ArenaStats::default();

    {
        let mut arena = ValidationArena::EMPTY;

        arena.hold(DcObjectKind::State, 0xffff_8880_1000_0000, record_release, &mut stats).unwrap();
        arena.hold(DcObjectKind::Stream, 0xffff_8880_1000_1000, record_release, &mut stats).unwrap();
        arena.hold(DcObjectKind::PlaneState, 0xffff_8880_1000_2000, record_release, &mut stats).unwrap();
        assert_eq!(live_count(OwnerKind::DcObject), live + 3);
    }

    assert_eq!(live_count(OwnerKind::DcObject), live, "a dropped arena leaves no reference behind");
    assert_eq!(stats.objects, 3);
    assert_eq!(stats.peak, 3);
}

#[test]
fn dp08_full_arena_releases_the_newcomer_and_fails() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut stats = ArenaStats::default();
    let mut arena = ValidationArena::EMPTY;
    let live = live_count(OwnerKind::DcObject);

    for index in 0..ARENA_CAPACITY as u64 {
        arena.hold(DcObjectKind::Stream, 0xffff_8880_2000_0000 + index * 64, record_release, &mut stats).unwrap();
    }

    let extra = 0xffff_8880_3000_0000;
    assert_eq!(arena.hold(DcObjectKind::Stream, extra, record_release, &mut stats), Err(Error::OutOfMemory));
    assert!(released(tagged_handle(DcObjectKind::Stream, extra).unwrap()), "the overflowing object is not leaked");
    assert_eq!(stats.overflows, 1);

    arena.release_all();
    assert!(arena.is_empty());
    assert_eq!(live_count(OwnerKind::DcObject), live);
}

#[test]
fn dp08_tagged_handles_round_trip_kernel_pointers() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let pointer = 0xffff_8881_2345_6780;
    let handle = tagged_handle(DcObjectKind::TransferFunc, pointer).unwrap();

    assert_eq!(untag_handle(handle), Some((DcObjectKind::TransferFunc, pointer)));
    assert_eq!(tagged_handle(DcObjectKind::State, 0x1000), Err(Error::InvalidArgument), "user addresses are refused");
}

#[test]
fn pool_first_fit_reuses_freed_ranges() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut pool = GpuPool::new(DISPLAY_POOL_BYTES);
    let first = pool.alloc(3 * POOL_GRANULE, 0).unwrap();
    let second = pool.alloc(1, POOL_GRANULE).unwrap();
    let aligned = pool.alloc(POOL_GRANULE, 1 << 20).unwrap();

    assert_eq!(first, 0);
    assert_eq!(second, 3 * POOL_GRANULE, "requests round up to whole pages");
    assert_eq!(aligned % (1 << 20), 0);

    pool.free(first).unwrap();
    assert_eq!(pool.alloc(2 * POOL_GRANULE, 0).unwrap(), 0, "the freed hole is reused");
    assert_eq!(pool.free(0x1234), Err(Error::NoEntry));
    assert!(pool.peak_bytes() >= 5 * POOL_GRANULE);
    assert_eq!(pool.alloc(DISPLAY_POOL_BYTES, 0), Err(Error::OutOfMemory));
    assert_eq!(pool.alloc(POOL_GRANULE, 3), Err(Error::InvalidArgument));
}

#[test]
fn pool_bounds_its_allocation_count() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut pool = GpuPool::new(DISPLAY_POOL_BYTES);

    for _ in 0..MAX_POOL_ALLOCATIONS {
        pool.alloc(POOL_GRANULE, 0).unwrap();
    }

    assert_eq!(pool.alloc(POOL_GRANULE, 0), Err(Error::OutOfMemory));
    pool.clear();
    assert_eq!(pool.live(), 0);
}

#[test]
fn dp03_dce_vectors_are_classified_as_dc_decodes_them() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    assert_eq!(classify(0x3c, 0), Some(DisplayIrqClass::Vblank(0)));
    assert_eq!(classify(0x41, 0), Some(DisplayIrqClass::Vblank(5)));
    assert_eq!(classify(0x4f, 0), Some(DisplayIrqClass::Flip(0)));
    assert_eq!(classify(0x57, 0), Some(DisplayIrqClass::Vupdate(0)));
    assert_eq!(classify(0x09, 2), Some(DisplayIrqClass::Hotplug(2)));
    assert_eq!(classify(0x09, 7), Some(DisplayIrqClass::HotplugRx(1)));
    assert_eq!(classify(0x09, 12), None);
    assert_eq!(classify(0x68, 0), Some(DisplayIrqClass::DmubOutbox));
    assert_eq!(classify(0x38, 6), Some(DisplayIrqClass::Vline0(5)));
    assert_eq!(classify(0x99, 0), None);
}

#[test]
fn dp03_vblank_storms_merge_and_never_crowd_out_hotplug() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut queue = DisplayIrqQueue::EMPTY;

    for _ in 0..100 {
        queue.push(0x3c, 0);
    }

    assert_eq!(queue.len(), 1, "repeats of a pending vblank merge");

    for source in 0x3c..=0x41 {
        for flip in 0x4f..=0x54 {
            queue.push(source, 0);
            queue.push(flip, 0);
        }
    }

    for vupdate in 0x57..=0x5c {
        queue.push(vupdate, 0);
    }

    for context in 0..DISPLAY_IRQ_QUEUE as u32 {
        queue.push(0x09, context % 6);
    }

    let pending = queue.take();
    let hotplugs = pending.iter().flatten().filter(|irq| irq.class.is_hotplug()).count();

    assert_eq!(hotplugs, DISPLAY_IRQ_QUEUE, "frame events gave way to hotplug");
    assert!(queue.stats.dropped > 0);
    assert!(queue.is_empty());
}

#[test]
fn dp03_ih_routes_client_dce_to_the_display_queue() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut stats = IrqStats::EMPTY;
    let entry = slate_xtx::ip::ih6::IvEntry {
        client_id: IH_CLIENT_DCE,
        src_id: 0x09,
        src_data: [1, 0, 0, 0],
        ..Default::default()
    };

    let mut context = FakeDisplay::new();
    let mut objects = context.firmware.clone();
    let mut submit = SubmitState::EMPTY;
    let outcome = dispatch(&mut context, &mut objects, &mut submit, &mut stats, &entry).unwrap();

    assert_eq!(outcome, IrqOutcome::Display);
    let taken = stats.take_display_irqs();
    assert_eq!(taken[0].unwrap().class, DisplayIrqClass::Hotplug(1));
}

#[test]
fn dp07_freesync_range_rule_and_states() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    assert!(sink_capable(48, 144));
    assert!(!sink_capable(50, 60), "a 10 Hz span is not enough");
    assert!(low_framerate_compensation(48, 144));
    assert!(!low_framerate_compensation(90, 144));

    let base = VrrRequest { min_hz: 48, max_hz: 144, capable: true, mode_hz: 144, vrr_enabled: false, fixed_uhz: 0 };
    let inactive = config_for_crtc(&base);
    assert_eq!(inactive.state, VrrState::Inactive);
    assert_eq!(inactive.min_uhz, 48_000_000);
    assert!(inactive.btr && inactive.vsif);

    let variable = config_for_crtc(&VrrRequest { vrr_enabled: true, ..base });
    assert_eq!(variable.state, VrrState::ActiveVariable);

    let fixed = config_for_crtc(&VrrRequest { fixed_uhz: 60_000_000, ..base });
    assert_eq!(fixed.state, VrrState::ActiveFixed);
    assert_eq!(fixed.fixed_uhz, 60_000_000);

    let outside = config_for_crtc(&VrrRequest { mode_hz: 165, vrr_enabled: true, ..base });
    assert_eq!(outside.state, VrrState::Unsupported, "a mode above the range runs fixed");
    assert!(!config_for_crtc(&VrrRequest { capable: false, ..base }).supported);
}

#[test]
fn pm10_snapshot_counts_changes_only() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut snapshot = DisplaySnapshot::EMPTY;
    let mut outputs = [OutputTiming::INACTIVE; MAX_OUTPUTS];

    outputs[0] = OutputTiming {
        active: true,
        h_active: 3840,
        v_active: 2160,
        h_total: 4000,
        v_total: 2222,
        pixel_clock_khz: 533_280,
        refresh_mhz: OutputTiming::refresh_from_raster(533_280, 4000, 2222),
        vblank_us: OutputTiming::vblank_from_raster(533_280, 4000, 2222, 2160),
        ..OutputTiming::INACTIVE
    };

    assert!(snapshot.update(outputs));
    assert!(!snapshot.update(outputs), "an identical commit is not a change");
    assert_eq!(snapshot.generation, 1);
    assert_eq!(snapshot.active_count(), 1);
    assert_eq!(outputs[0].refresh_mhz / 1000, 60);
    assert_eq!(outputs[0].vblank_us, 465);
}

#[test]
fn tiling_facts_decode_gb_addr_config() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let facts = TilingFacts::decode(GB_ADDR_CONFIG);

    assert_eq!(facts.num_pipes, 32);
    assert_eq!(facts.num_pkrs, 8);
    assert_eq!(facts.pipe_interleave, 256);
}

/// A base EDID block plus one CTA extension holding a single data block.
fn edid_with_block(tag: u8, payload: &[u8]) -> Vec<u8> {
    let mut edid = vec![0u8; 256];
    edid[126] = 1;
    edid[128] = 0x02;
    edid[129] = 0x03;
    edid[128 + 4] = (tag << 5) | payload.len() as u8;
    edid[128 + 5..128 + 5 + payload.len()].copy_from_slice(payload);
    edid[130] = (5 + payload.len()) as u8;
    edid
}

fn hf_vsdb(min_hz: u8, max_hz: u16) -> Vec<u8> {
    vec![0xd8, 0x5d, 0xc4, 1, 0, 0, 0, 0, min_hz | ((max_hz >> 8) as u8) << 6, max_hz as u8]
}

#[test]
fn dp07_hdmi_vrr_from_hf_vsdb_and_scdb() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    assert_eq!(hdmi_vrr(&edid_with_block(3, &hf_vsdb(48, 144))), Some(HdmiVrr { min_hz: 48, max_hz: 144 }));
    assert_eq!(hdmi_vrr(&edid_with_block(3, &hf_vsdb(40, 300))), Some(HdmiVrr { min_hz: 40, max_hz: 300 }));

    let mut scdb = hf_vsdb(24, 120);
    scdb[0] = 0x79;
    assert_eq!(hdmi_vrr(&edid_with_block(7, &scdb)), Some(HdmiVrr { min_hz: 24, max_hz: 120 }));
}

#[test]
fn dp07_hdmi_vrr_rejects_invalid_ranges() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    assert_eq!(hdmi_vrr(&edid_with_block(3, &hf_vsdb(0, 144))), None);
    assert_eq!(hdmi_vrr(&edid_with_block(3, &hf_vsdb(60, 144))), None);
    assert_eq!(hdmi_vrr(&edid_with_block(3, &hf_vsdb(48, 90))), None);

    let mut other_oui = hf_vsdb(48, 144);
    other_oui[0] = 0x03;
    assert_eq!(hdmi_vrr(&edid_with_block(3, &other_oui)), None);
    assert_eq!(hdmi_vrr(&[0u8; 128]), None);
    assert_eq!(hdmi_vrr(&[]), None);
}

#[test]
fn dp07_freesync_video_modes_stretch_the_front_porch() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    // CEA 1080p60: 148.5 MHz, 2200 x 1125.
    let base = BaseRaster {
        clock_khz: 148_500,
        htotal: 2200,
        vdisplay: 1080,
        vsync_start: 1084,
        vsync_end: 1089,
        vtotal: 1125,
    };
    let mut out = [0u32; VIDEO_RATES_MHZ.len()];

    assert_eq!(base.refresh_mhz(), 60_000);
    assert_eq!(video_mode_vtotals(&base, 48, 144, &mut out), 3);
    assert_eq!(out[..3], [1406, 1350, 1125]);

    // A range that starts at 30 Hz adds the film and NTSC rates.
    assert_eq!(video_mode_vtotals(&base, 23, 144, &mut out), 8);
    assert!(out[..8].iter().all(|&vtotal| vtotal >= base.vtotal));

    assert_eq!(video_mode_vtotals(&BaseRaster::default(), 48, 144, &mut out), 0);
}

#[test]
fn dp07_fixed_refresh_for_video_modes() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    assert_eq!(fixed_refresh_uhz(148_500, 2200, 1125), 60_000_000);
    assert_eq!(fixed_refresh_uhz(148_500, 2200, 1350), 50_000_000);
    assert_eq!(fixed_refresh_uhz(148_500, 0, 1125), 0);
}

/// HBR2 x4 (8b/10b): 17.28 Gb/s of payload, 40 PBN per slot.
const HBR2_X4_KBPS: u32 = 17_280_000;

fn hbr2_link(fec_x1000: u32) -> MstLink {
    MstLink { pbn_div: pbn_div_fixed(HBR2_X4_KBPS), slots: SLOTS_8B_10B, fec_x1000 }
}

/// A bandwidth whose peak PBN (no FEC) is at most pbn and within a unit of it.
fn kbps_for(pbn: u32) -> u32 {
    (pbn as u64 * 432_000 * 1000 / (64 * 1006)) as u32
}

fn slots_used(link: &MstLink, choices: &[MstChoice]) -> u32 {
    choices.iter().map(|choice| time_slots(choice.pbn, link.pbn_div)).sum()
}

#[test]
fn dp03_pbn_matches_drm_calc_pbn_mode() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    // drm_dp_mst_helper KUnit cases: (clock kHz, bpp) -> PBN.
    assert_eq!(pbn_for_mode(154_000, 30 * 16), 689);
    assert_eq!(pbn_for_mode(234_000, 30 * 16), 1047);
    assert_eq!(pbn_for_mode(297_000, 24 * 16), 1063);
    assert_eq!(pbn_for_mode(148_500, 24 * 16), 532);
}

#[test]
fn dp03_pbn_divider_and_time_slots() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    assert_eq!(pbn_div_fixed(HBR2_X4_KBPS), 40 << 12);
    assert_eq!(pbn_div_fixed(25_920_000), 60 << 12);
    // UHBR10 x4 (128b/132b) has a fractional divisor of about 89.78.
    assert_eq!(pbn_div_fixed(38_787_878) >> 12, 89);

    assert_eq!(time_slots(532, 40 << 12), 14);
    assert_eq!(time_slots(520, 40 << 12), 13);
    assert_eq!(time_slots(0, 40 << 12), 0);
    assert_eq!(time_slots(1, 0), u32::MAX);
}

#[test]
fn dp02_peak_pbn_and_dsc_target() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    // 1080p60 at 24 bpp with 8b/10b FEC overhead.
    assert_eq!(peak_pbn(3_564_000, FEC_X1000_8B_10B), 548);
    assert_eq!(peak_pbn(3_564_000, 1000), 532);
    assert!(peak_pbn(kbps_for(1319), 1000) <= 1319);
    assert!(peak_pbn(kbps_for(1319), 1000) >= 1318);
    assert_eq!(kbps_for_pbn(64), 994 * 8 * 54);
}

#[test]
fn dp03_streams_that_fit_stay_uncompressed() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let link = hbr2_link(FEC_X1000_8B_10B);
    let stream = MstStream { stream_kbps: 3_564_000, compressible: true, ..Default::default() };
    let mut out = [MstChoice::default(); 2];

    assert_eq!(plan(&link, &[stream, stream], &mut out), Ok(()));
    assert!(out.iter().all(|choice| !choice.dsc && choice.pbn == 548));
    assert_eq!(slots_used(&link, &out), 28);
}

#[test]
fn dp02_dsc_shares_the_spare_slots_fairly() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    // Three 4K60 streams at 30 bpp need 62 slots each on HBR2 x4; DSC 8..16 bpp.
    let link = hbr2_link(FEC_X1000_8B_10B);
    let stream = MstStream {
        stream_kbps: 533_250 * 30,
        min_kbps: 533_250 * 8,
        max_kbps: 533_250 * 16,
        min_bpp_x16: 8 * 16,
        max_bpp_x16: 16 * 16,
        compressible: true,
        ..Default::default()
    };
    let streams = [stream; 3];
    let mut out = [MstChoice::default(); 3];

    assert_eq!(plan(&link, &streams, &mut out), Ok(()));
    assert!(out.iter().all(|choice| choice.dsc));
    assert!(fits(&link, &streams, &out));

    // Each got the same fair share above its highest-compression PBN.
    let floor = peak_pbn(stream.min_kbps, FEC_X1000_8B_10B);
    assert!(out.iter().all(|choice| choice.pbn == out[0].pbn && choice.pbn > floor));
    assert!(slots_used(&link, &out) <= SLOTS_8B_10B);
}

#[test]
fn dp02_dsc_is_dropped_where_the_link_allows() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let link = hbr2_link(1000);
    // A: 33 slots raw, DSC from 10 to 30 slots. B: 33 slots raw, DSC from 10 to 12 slots.
    let a = MstStream {
        stream_kbps: kbps_for(1319),
        min_kbps: kbps_for(399),
        max_kbps: kbps_for(1199),
        min_bpp_x16: 128,
        max_bpp_x16: 240,
        compressible: true,
        ..Default::default()
    };
    let b = MstStream { max_kbps: kbps_for(479), max_bpp_x16: 144, ..a };
    let mut out = [MstChoice::default(); 2];

    assert_eq!(plan(&link, &[a, b], &mut out), Ok(()));
    // B had the most to gain, and 33 + 30 slots fit, so it runs uncompressed.
    assert!(out[0].dsc);
    assert_eq!(out[0].bpp_x16, 240);
    assert!(!out[1].dsc);
    assert_eq!(slots_used(&link, &out), SLOTS_8B_10B);
}

#[test]
fn dp03_untouched_streams_keep_their_payload() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let link = hbr2_link(1000);
    let fixed = MstStream { stream_kbps: kbps_for(1599), fixed_pbn: 1599, ..Default::default() };
    let moving = MstStream {
        stream_kbps: kbps_for(1599),
        min_kbps: kbps_for(399),
        max_kbps: kbps_for(799),
        min_bpp_x16: 128,
        max_bpp_x16: 192,
        compressible: true,
        ..Default::default()
    };
    let mut out = [MstChoice::default(); 2];

    assert_eq!(plan(&link, &[fixed, moving], &mut out), Ok(()));
    assert_eq!(out[0], MstChoice { pbn: 1599, dsc: false, bpp_x16: 0 });
    assert!(out[1].dsc);
}

#[test]
fn dp03_port_full_pbn_limits_a_stream() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let link = hbr2_link(1000);
    let stream = MstStream {
        stream_kbps: kbps_for(1000),
        min_kbps: kbps_for(300),
        max_kbps: kbps_for(600),
        min_bpp_x16: 128,
        max_bpp_x16: 192,
        compressible: true,
        port_full_pbn: 700,
        ..Default::default()
    };
    let mut out = [MstChoice::default(); 1];

    assert_eq!(plan(&link, &[stream], &mut out), Ok(()));
    assert!(out[0].dsc && out[0].pbn <= 700);
}

#[test]
fn dp03_no_space_when_even_dsc_does_not_fit() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let link = hbr2_link(1000);
    let stream = MstStream {
        stream_kbps: kbps_for(1999),
        min_kbps: kbps_for(999),
        max_kbps: kbps_for(1599),
        min_bpp_x16: 128,
        max_bpp_x16: 192,
        compressible: true,
        ..Default::default()
    };
    let raw = MstStream { compressible: false, ..stream };
    let mut out = [MstChoice::default(); 3];

    assert!(plan(&link, &[stream; 3], &mut out).is_err());
    assert!(max_compression(&link, &[raw, raw], &mut out).is_err());
    assert_eq!(max_compression(&link, &[stream, stream], &mut out), Ok(()));
}

fn amd_block(version: u8, features: u8, min_hz: u8, max_hz: u8, length: usize) -> Vec<u8> {
    let mut payload = vec![0u8; length];
    payload[..8].copy_from_slice(&[0x1a, 0x00, 0x00, version, features, min_hz, max_hz, 0x10]);
    payload
}

#[test]
fn dp07_amd_vsdb_gives_the_freesync_range() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let v1 = edid_with_block(3, &amd_block(1, 0x01, 48, 144, 8));
    assert_eq!(amd_vsdb(&v1), Some(AmdVsdb { version: 1, freesync: true, min_hz: 48, max_hz: 144, vcp_code: 0x10 }));

    let v2 = edid_with_block(3, &amd_block(2, 0x00, 40, 75, 13));
    assert_eq!(amd_vsdb(&v2).map(|vsdb| (vsdb.version, vsdb.freesync)), Some((2, false)));

    // Version 3 carries a ten-bit (or twelve-bit) maximum: 0x1f4 = 500 Hz.
    let mut v3 = amd_block(3, 0x01, 48, 0, 15);
    v3[13] = 0xf4;
    v3[14] = 0x01;
    assert_eq!(amd_vsdb(&edid_with_block(3, &v3)).map(|vsdb| vsdb.max_hz), Some(500));

    let mut v3_long = amd_block(3, 0x01, 48, 0, 21);
    v3_long[13] = 0xf4;
    v3_long[14] = 0x01;
    v3_long[20] = 0x01;
    assert_eq!(amd_vsdb(&edid_with_block(3, &v3_long)).map(|vsdb| vsdb.max_hz), Some(500 | 1 << 10));
}

#[test]
fn dp07_amd_vsdb_rejects_short_or_foreign_blocks() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    assert_eq!(amd_vsdb(&edid_with_block(3, &amd_block(0, 0x01, 48, 144, 8))), None);
    assert_eq!(amd_vsdb(&edid_with_block(3, &amd_block(2, 0x01, 48, 144, 8))), None);
    assert_eq!(amd_vsdb(&edid_with_block(3, &amd_block(3, 0x01, 48, 144, 13))), None);

    let mut other = amd_block(1, 0x01, 48, 144, 8);
    other[0] = 0x1b;
    assert_eq!(amd_vsdb(&edid_with_block(3, &other)), None);
    assert_eq!(amd_vsdb(&edid_with_block(2, &amd_block(1, 0x01, 48, 144, 8))), None);
    assert_eq!(amd_vsdb(&[0u8; 128]), None);
}

// ---- TD05 soak: mode changes. SLATE_SOAK_MODE_CHANGES sets the count (10,000 by default,
// the contract's number); each atomic check's arena holds a state, its streams and planes.

fn soak_count(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|value| value.parse().ok()).unwrap_or(default)
}

#[test]
fn soak_mode_changes_leave_no_dc_object_behind() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let changes = soak_count("SLATE_SOAK_MODE_CHANGES", 10_000);
    let live = live_count(OwnerKind::DcObject);
    let mut stats = ArenaStats::default();

    for change in 0..changes as u64 {
        let mut arena = ValidationArena::EMPTY;
        let base = 0xffff_8880_4000_0000 + (change % 1024) * 0x1000;
        let streams = 1 + change % 3;

        arena.hold(DcObjectKind::State, base, record_release, &mut stats).unwrap();
        for stream in 0..streams {
            arena.hold(DcObjectKind::Stream, base + 0x100 + stream * 0x40, record_release, &mut stats).unwrap();
            arena.hold(DcObjectKind::PlaneState, base + 0x800 + stream * 0x40, record_release, &mut stats).unwrap();
        }

        // A rejected check (odd changes) drops its arena early, as a failed DC validation does.
        if change % 2 == 1 {
            arena.release_all();
            assert!(arena.is_empty());
        }
    }

    assert_eq!(live_count(OwnerKind::DcObject), live, "{changes} mode changes left references behind");
}

#[test]
fn dp05_failed_freeze_still_thaws_on_reset_without_a_copy() {
    let _counter = DC_COUNTER.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut context = FakeDisplay::new();
    let mut display = running(&mut context);
    display.set_reset_mode(true);
    context.fail = Some(DisplayOp::Freeze);
    assert_eq!(display.suspend(&mut context), Err(Error::TimedOut));
    // ResetBlocks clears reset_mode between halt and hardware reinitialization.
    display.set_reset_mode(false);
    context.fail = None;
    display.resume(&mut context).unwrap();
    assert_eq!(context.steps[2], (DisplayOp::Replay, 0));
    assert_eq!(display.phase(), DisplayPhase::Running);
}

#[test]
fn replay_checks_all_clocks_before_restoring_timing_then_enabling_outputs() {
    use slate_xtx::display::timing::{restart_vblank, MAX_OUTPUTS};
    use std::cell::RefCell;

    let events = RefCell::new(Vec::new());
    let replay = |clocks: &[Option<i32>]| {
        restart_vblank(
            clocks.len() as u32,
            |i| clocks[i as usize],
            |i| events.borrow_mut().push(("timing", i)),
            |i| events.borrow_mut().push(("enable", i)),
        )
    };
    assert!(!replay(&[Some(594000), Some(0)]));
    assert!(!replay(&[Some(594000), Some(-5)]));
    assert!(!replay(&[None; MAX_OUTPUTS + 1]));
    assert!(events.borrow().is_empty());
    assert!(replay(&[Some(594000), None, Some(148500)]));
    assert_eq!(*events.borrow(), [("timing", 0), ("timing", 2), ("enable", 0), ("enable", 2)]);
}

#[test]
fn blank_start_wraps_the_counter_and_extended_blanking_stays_negative() {
    use slate_xtx::display::timing::{scanout_line, vblank_count};

    assert_eq!(vblank_count(12, 100, 0, 0xffffff), 12);
    assert_eq!(vblank_count(12, 2204, 2205, 0xffffff), 12);
    assert_eq!(vblank_count(0xffffff, 2205, 2205, 0xffffff), 0);
    assert_eq!(scanout_line(2205, 2205, 45, 2250), -90);
    assert_eq!(scanout_line(2267, 2205, 45, 2250), -45);
    assert_eq!(scanout_line(50, 2205, 45, 2250), 5);
}
