//! Module: tests::core::reserve
//! Purpose: unit suite for slate_xtx::reserve: the emergency pool, the kernel floor,
//! the protected-VRAM ledger, the move throttle, restore, telemetry and the ioctl.
//! Created: 2026-12-09
//! Architecture: pure types are tested directly; the manager rules run the real
//! MemoryManager over the model bridge of support/memory_model.rs, as the memory suite
//! does. Selected with test.sh core:unit reserve [FILTER]; tests take SERIAL because
//! owner counters are global.

#[path = "support/memory_model.rs"]
mod memory_model;

use std::sync::Mutex;

use memory_model::*;
use slate_xtx::error::Error;
use slate_xtx::memory::bo::{create, BoId, Domain, DOMAIN_GTT, DOMAIN_VRAM};
use slate_xtx::memory::fences::Usage;
use slate_xtx::memory::layout::KernelVram;
use slate_xtx::memory::manager::{MemoryConfig, MemoryManager, ReserveEntry};
use slate_xtx::memory::placement::CreateRequest;
use slate_xtx::memory::vm_update::{VaOperation, VaRequest};
use slate_xtx::memory::pte::{VM_PAGE_READABLE, VM_PAGE_WRITEABLE};
use slate_xtx::owners::{live_count, OwnerKind};
use slate_xtx::reserve::ledger::{
    Client, KernelFloor, Ledger, MIB, MIN_RESERVED_VRAM_MB, SCANOUT_SURFACE_BYTES, SCANOUT_WINDOW_BYTES,
};
use slate_xtx::reserve::pool::{reserve_pages, EmergencyPool, ReserveUse, DEFAULT_RESERVE_MB, PAGES_PER_MIB};
use slate_xtx::reserve::pressure::{
    Throttle, ACCUM_US_UPPER_BOUND, CALM_NS, LOG2_MAX_MBPS, MOVE_INTERVAL_NS, RESTORE_BATCH_BYTES,
};
use slate_xtx::reserve::telemetry::{write_attribute, write_clients, Attribute, Snapshot};
use slate_xtx::submit::fence::FenceRef;
use slate_xtx::uapi::file::FileId;
use slate_xtx::uapi::reserve::{handle, op, privilege, RESERVE_ARGS_BYTES};

static SERIAL: Mutex<()> = Mutex::new(());

const GIB: u64 = 1 << 30;
const SECOND: u64 = 1_000_000_000;
/// Model time starts here, so a move at "now" never reads as "never moved" (0).
const START_NS: u64 = 10 * SECOND;

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn request(size: u64, domains: u32) -> CreateRequest {
    CreateRequest { size, alignment: 0, domains, flags: create::VRAM_CLEARED }
}

/// A model manager with a reserved VRAM minimum and a kernel floor.
fn manager_with(reserved_vram: u64, floor: KernelFloor) -> (Manager, ModelBridge, ModelFences) {
    let config = MemoryConfig { reserved_vram, floor, ..config(&RESERVED) };
    let manager = MemoryManager::new(parts(256, 4096), &config).unwrap();
    let bridge = ModelBridge { now_ns: START_NS, ..ModelBridge::new() };

    (manager, bridge, ModelFences::default())
}

/// Opens a file for process key.
fn open(manager: &mut Manager, bridge: &mut ModelBridge, key: u64) -> FileId {
    let file = manager.file_open(bridge, 0xf000 + key).unwrap();
    manager.attach_client(file, key).unwrap();

    file
}

fn domain(manager: &Manager, id: BoId) -> Domain {
    manager.bo_ref(id).unwrap().placement().domain
}

fn ledger(vram: u64, kernel: u64, reserved: u64) -> Ledger<Vec<Client>> {
    Ledger::new(vec![Client::default(); 8], vram, kernel, reserved).unwrap()
}

fn validate(manager: &mut Manager, bridge: &mut ModelBridge, fences: &mut ModelFences, id: BoId) {
    let entries = [ReserveEntry { bo: manager.bo_ref(id).unwrap(), usage: Usage::Read }];
    let reservation = manager.reserve(&entries).unwrap();
    manager.validate(bridge, fences, &reservation, &entries).unwrap();
    manager.release(reservation);
}

// ---- emergency pool (RS01)

#[test]
fn pool_quotas_split_the_target_and_a_full_budget_takes_nothing() {
    let target = reserve_pages(DEFAULT_RESERVE_MB);
    let mut pool = EmergencyPool::new(vec![0u64; target as usize], target).unwrap();
    let fresh: Vec<u64> = (1..=target).collect();

    assert_eq!(pool.refill(&fresh), target as usize);
    let stats = pool.stats();
    assert_eq!(stats.budgets.iter().map(|budget| budget.quota).sum::<u64>(), target);
    assert_eq!(stats.budgets[ReserveUse::Recovery.index()].quota, 36 * PAGES_PER_MIB);
    assert_eq!(stats.budgets[ReserveUse::Bounce.index()].quota, 30 * PAGES_PER_MIB);

    // A coredump may hold its 15 MiB, not a page more; the refusal takes nothing.
    let quota = stats.budgets[ReserveUse::Coredump.index()].quota as usize;
    let mut pages = vec![0u64; quota];
    let grant = pool.take(ReserveUse::Coredump, &mut pages).unwrap();
    assert_eq!(pool.take(ReserveUse::Coredump, &mut [0u64; 1]), Err(Error::OutOfMemory));
    assert_eq!(pool.available(), target - quota as u64);
    assert_eq!(pool.stats().budgets[ReserveUse::Coredump.index()].failures, 1);

    // Recovery still has its own pages while coredumps are exhausted.
    let recovery = pool.take(ReserveUse::Recovery, &mut [0u64; 16]).unwrap();
    pool.consume(recovery);
    pool.give(grant, &pages).unwrap();
    assert_eq!(pool.held(), 0);
    assert_eq!(pool.deficit(), 16);
}

#[test]
fn pool_refill_replaces_only_consumed_pages_and_parameters_are_clamped() {
    let mut pool = EmergencyPool::new(vec![0u64; 64], 64).unwrap();
    pool.refill(&(100..164).collect::<Vec<u64>>());

    let mut pages = [0u64; 10];
    let grant = pool.take(ReserveUse::Recovery, &mut pages).unwrap();
    assert_eq!(pool.deficit(), 0, "lent pages are not missing");

    // Four come back, six stay with their user: the refill adds six and frees the rest.
    pool.give(grant, &pages[..4]).unwrap();
    assert_eq!(pool.deficit(), 6);
    assert_eq!(pool.refill(&[1, 2, 3, 4, 5, 6, 7, 8]), 6);
    assert_eq!(pool.available(), 64);
    assert_eq!(pool.stats().budgets[ReserveUse::Recovery.index()].consumed, 6);

    // A refill failure is counted; nothing panics.
    pool.note_refill_failure();
    assert_eq!(pool.stats().refill_failures, 1);

    assert_eq!(reserve_pages(1), 16 * PAGES_PER_MIB);
    assert_eq!(reserve_pages(1 << 20), 1024 * PAGES_PER_MIB);
    assert!(EmergencyPool::new(vec![0u64; 8], 16).is_err());
}

#[test]
fn an_eviction_the_allocator_cannot_serve_takes_bounce_pages() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences) = manager_with(0, KernelFloor::default());
    let file = open(&mut manager, &mut bridge, 1);
    let size = 24 * MIB;

    let (old, _) = manager.create(&mut bridge, &mut fences, file, &request(size, DOMAIN_VRAM | DOMAIN_GTT)).unwrap();
    let (_, _) = manager.create(&mut bridge, &mut fences, file, &request(size, DOMAIN_VRAM | DOMAIN_GTT)).unwrap();

    // System memory is exhausted; only the reserve's bounce budget can take the victim.
    bridge.fail_pages = true;
    bridge.reserve_pages = size / PAGE;
    let (new, _) = manager.create(&mut bridge, &mut fences, file, &request(size, DOMAIN_VRAM)).unwrap();

    assert_eq!(domain(&manager, new), Domain::Vram);
    assert_eq!(domain(&manager, old), Domain::Gtt);
    assert_eq!(bridge.reserve_taken, vec![(ReserveUse::Bounce, size / PAGE)]);

    // Outside an eviction the reserve is never used: a GTT buffer just fails.
    assert!(manager.create(&mut bridge, &mut fences, file, &request(PAGE, DOMAIN_GTT)).is_err());

    manager.file_close(&mut bridge, &mut fences, file);
}

const PAGE: u64 = 4096;

// ---- kernel floor (RS02)

#[test]
fn floor_has_a_window_for_every_pipe_and_shrinks_on_small_cards() {
    let mut layout = KernelVram::new(24 * GIB, 24 * GIB, None).unwrap();
    layout.reserve(64 * MIB, 1 << 20).unwrap();
    let floor = KernelFloor::plan(&layout, 24 * GIB).unwrap();

    assert_eq!(floor.window(), SCANOUT_WINDOW_BYTES);
    assert_eq!(floor.window_start % (2 * MIB), 0);
    assert!(floor.kernel_ranges >= 64 * MIB && floor.kernel_ranges < 66 * MIB, "ranges plus alignment");
    assert!(!floor.shrunk);
    assert_eq!(floor.total(), floor.firmware + floor.kernel_ranges + SCANOUT_WINDOW_BYTES + 8 * MIB);

    // A 1 GiB card keeps the floor under 1/16 of VRAM by shrinking the window.
    let small = KernelVram::new(GIB, 256 * MIB, None).unwrap();
    let floor = KernelFloor::plan(&small, GIB).unwrap();
    assert!(floor.shrunk);
    assert!(floor.window() >= SCANOUT_SURFACE_BYTES);
    assert!(floor.window() < SCANOUT_WINDOW_BYTES);
}

#[test]
fn ordinary_buffers_stay_out_of_the_scanout_window_and_pins_always_find_room() {
    let _guard = serial();
    let floor = KernelFloor { window_start: 2 * MIB, window_end: 10 * MIB, ..KernelFloor::default() };
    let (mut manager, mut bridge, mut fences) = manager_with(0, floor);
    let file = open(&mut manager, &mut bridge, 1);

    // Fill VRAM with ordinary buffers; none may touch [2 MiB, 10 MiB).
    let mut held = Vec::new();
    while manager.evictions() == 0 {
        let (id, _) = manager.create(&mut bridge, &mut fences, file, &request(2 * MIB, DOMAIN_VRAM)).unwrap();
        held.push(id);
    }
    for id in held.iter().filter(|id| domain(&manager, **id) == Domain::Vram) {
        let offset = manager.bo_ref(*id).unwrap().placement().offset;
        assert!(offset >= 10 * MIB || offset + 2 * MIB <= 2 * MIB, "buffer at {offset:#x} in the window");
    }

    // VRAM is full of user buffers, yet a scanout pin still finds its place.
    let created = manager.create(&mut bridge, &mut fences, file, &request(4 * MIB, DOMAIN_VRAM | DOMAIN_GTT));
    let (surface, _) = created.unwrap_or_else(|error| panic!("surface: {error:?}, {} held", held.len()));
    let offset = manager.pin_scanout(&mut bridge, &mut fences, surface).unwrap();
    assert_eq!(domain(&manager, surface), Domain::Vram);
    assert!(manager.bo_ref(surface).unwrap().placement().contiguous);
    // A buffer that is already one run of VRAM is pinned where it is (amdgpu_bo_pin).
    assert_eq!(manager.pin_scanout(&mut bridge, &mut fences, surface), Ok(offset));
    manager.unpin_scanout(surface).unwrap();

    // More framebuffers than the window holds (three of 4 MiB in 8 MiB) are all pinned.
    let mut pinned = vec![surface];
    for _ in 0..2 {
        let (extra, _) = manager.create(&mut bridge, &mut fences, file, &request(4 * MIB, DOMAIN_VRAM | DOMAIN_GTT)).unwrap();
        manager.pin_scanout(&mut bridge, &mut fences, extra).unwrap();
        assert!(manager.bo_ref(extra).unwrap().placement().contiguous);
        pinned.push(extra);
    }
    for id in pinned {
        manager.unpin_scanout(id).unwrap();
    }
    assert_eq!(manager.unpin_scanout(surface), Err(Error::InvalidArgument));
    manager.file_close(&mut bridge, &mut fences, file);
}

// ---- ledger and admission (RS03, RS04, RS05)

#[test]
fn an_app_reservation_is_counted_once() {
    let mut ledger = ledger(24 * GIB, 200 * MIB, 2 * GIB);
    let app = ledger.client_open(42).unwrap();

    ledger.reserve(app, 4 * GIB).unwrap();
    ledger.reserve(app, 4 * GIB).unwrap();
    let totals = ledger.totals();

    assert_eq!(totals.app_reserved, 4 * GIB, "asking twice does not double count");
    assert_eq!(totals.protected_total, 6 * GIB, "the reported floor rises by 4 GiB, not 8");
    assert_eq!(totals.desktop_floor, 2 * GIB - 200 * MIB);

    // A second file of the same process is the same client; closing both releases it.
    let again = ledger.client_open(42).unwrap();
    assert_eq!(again, app);
    ledger.client_close(app);
    assert_eq!(ledger.totals().app_reserved, 4 * GIB);
    ledger.client_close(app);
    assert_eq!(ledger.totals().app_reserved, 0);
}

#[test]
fn admission_refuses_what_does_not_fit_and_changes_nothing() {
    let mut ledger = ledger(24 * GIB, 200 * MIB, 2 * GIB);
    let app = ledger.client_open(7).unwrap();
    ledger.reserve(app, 20 * GIB).unwrap();
    let before = ledger.totals();

    assert_eq!(ledger.reserve(app, 23 * GIB), Err(Error::NoSpace));
    assert_eq!(ledger.set_reserved_vram(5 * GIB), Err(Error::NoSpace));
    assert_eq!(ledger.set_reserved_vram((MIN_RESERVED_VRAM_MB - 1) * MIB), Err(Error::InvalidArgument));
    assert_eq!(ledger.totals(), before);

    // Exactly full is allowed; the minimum itself is allowed.
    ledger.set_reserved_vram(4 * GIB).unwrap();
    ledger.set_reserved_vram(MIN_RESERVED_VRAM_MB * MIB).unwrap();
    assert_eq!(ledger.totals().reserved_vram, 512 * MIB);
    assert!(Ledger::new(vec![Client::default(); 4], GIB, 0, 2 * GIB).is_err());
}

#[test]
fn a_compositor_using_a_handed_over_display_file_is_a_desktop_client() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences) = manager_with(20 * MIB, KernelFloor::default());
    // The session manager (process 1) opens the display file and holds master on it;
    // the compositor (process 2) renders through a file of its own.
    let display = open(&mut manager, &mut bridge, 1);
    let render = open(&mut manager, &mut bridge, 2);
    manager.set_master(display, true).unwrap();
    let compositor = manager.client_of(render).unwrap();

    assert!(!manager.ledger().is_protected(Some(compositor)));
    assert!(manager.register_desktop_process(2));
    assert!(manager.ledger().is_protected(Some(compositor)));
    // A process with no file on the card has nothing to register.
    assert!(!manager.register_desktop_process(9));

    for file in [display, render] {
        manager.file_close(&mut bridge, &mut fences, file);
    }
}

#[test]
fn only_the_compositors_last_open_file_clears_display_ownership() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences) = manager_with(20 * MIB, KernelFloor::default());
    let render = open(&mut manager, &mut bridge, 2);
    let helper = open(&mut manager, &mut bridge, 2);
    let app = open(&mut manager, &mut bridge, 3);
    assert!(manager.register_desktop_process(2));
    assert!(!manager.closes_last_process_file(app, 2));
    assert!(!manager.closes_last_process_file(helper, 2));
    manager.file_close(&mut bridge, &mut fences, app);

    // A still-busy VM keeps a ledger reference after its file closes.
    let reservation = manager.reserve(&[]).unwrap();
    manager.attach_fence(&mut fences, &reservation, &[], helper, &FenceRef::new(2, 7)).unwrap();
    manager.release(reservation);
    fences.hung.push(2);
    manager.file_close(&mut bridge, &mut fences, helper);
    assert!(!manager.closes_last_process_file(helper, 2));
    assert!(manager.closes_last_process_file(render, 2));
    manager.file_close(&mut bridge, &mut fences, render);
    fences.completed.insert(2, 7);
    manager.reap(&mut bridge, &mut fences);
    assert!(manager.client_of_process(2).is_none());
}

#[test]
fn an_app_larger_than_vram_keeps_running_beside_the_desktop() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences) = manager_with(20 * MIB, KernelFloor::default());
    let desktop = open(&mut manager, &mut bridge, 1);
    let app = open(&mut manager, &mut bridge, 2);
    manager.set_master(desktop, true).unwrap();

    // The app takes 72 MiB of textures on a 64 MiB card and names all of them per job.
    let mut textures = Vec::new();
    for _ in 0..72 {
        let (id, _) =
            manager.create(&mut bridge, &mut fences, app, &request(MIB, DOMAIN_VRAM | DOMAIN_GTT)).unwrap();
        // Mapped like Mesa maps them, so every move rewrites page tables.
        let va = VaRequest {
            operation: VaOperation::Map,
            bo: Some(id),
            va: (16 + textures.len() as u64 * 4) * MIB,
            offset: 0,
            size: MIB,
            flags: VM_PAGE_READABLE | VM_PAGE_WRITEABLE,
        };
        manager.gem_va(&mut bridge, &mut fences, app, &va).unwrap();
        textures.push(id);
    }

    let mut frames = Vec::new();
    for round in 0..200 {
        bridge.now_ns += 16_000_000;
        // The desktop draws a frame into a new buffer now and then, dropping an old one.
        if round % 3 == 0 {
            let (frame, _) = manager.create(&mut bridge, &mut fences, desktop, &request(2 * MIB, DOMAIN_VRAM)).unwrap();
            assert_eq!(domain(&manager, frame), Domain::Vram);
            frames.push(frame);
            validate(&mut manager, &mut bridge, &mut fences, frame);
            if frames.len() > 3 {
                let old = frames.remove(0);
                manager.gem_closed(&mut bridge, &mut fences, desktop, old);
                manager.gem_released(&mut bridge, &mut fences, old);
            }
        }
        let entries: Vec<ReserveEntry> =
            textures.iter().map(|id| ReserveEntry { bo: manager.bo_ref(*id).unwrap(), usage: Usage::Read }).collect();
        let reservation = manager.reserve(&entries).unwrap();
        manager.validate(&mut bridge, &mut fences, &reservation, &entries).unwrap();
        manager.release(reservation);
    }

    for file in [desktop, app] {
        manager.file_close(&mut bridge, &mut fences, file);
    }
}

#[test]
fn desktop_buffers_are_never_evicted_for_a_background_app() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences) = manager_with(20 * MIB, KernelFloor::default());
    let desktop = open(&mut manager, &mut bridge, 1);
    let app = open(&mut manager, &mut bridge, 2);
    let other = open(&mut manager, &mut bridge, 3);
    manager.set_master(desktop, true).unwrap();

    let (frame, _) = manager.create(&mut bridge, &mut fences, desktop, &request(16 * MIB, DOMAIN_VRAM)).unwrap();
    let (big, _) = manager.create(&mut bridge, &mut fences, other, &request(30 * MIB, DOMAIN_VRAM)).unwrap();
    let pin = manager.pin_for_job(&manager.bo_ref(big).unwrap()).unwrap();

    // The only unpinned buffer in VRAM is the compositor's: the app falls back to GTT.
    let (hog, _) = manager.create(&mut bridge, &mut fences, app, &request(8 * MIB, DOMAIN_VRAM)).unwrap();
    assert_eq!(domain(&manager, hog), Domain::Gtt);
    assert_eq!(domain(&manager, frame), Domain::Vram);
    assert!(manager.throttle().stats.refused >= 1);

    // Without DRM master the same buffer is ordinary and goes first. The app still
    // lands in GTT: the reserved minimum stays held back with no compositor at all.
    manager.set_master(desktop, false).unwrap();
    let (next, _) = manager.create(&mut bridge, &mut fences, app, &request(8 * MIB, DOMAIN_VRAM)).unwrap();
    assert_eq!(domain(&manager, frame), Domain::Gtt);
    assert_eq!(domain(&manager, next), Domain::Gtt);
    assert!(manager.ordinary_free_pages() * PAGE >= 20 * MIB);

    manager.unpin_job(&mut bridge, &mut fences, pin);
    for file in [desktop, app, other] {
        manager.file_close(&mut bridge, &mut fences, file);
    }
}

#[test]
fn windows_the_display_server_holds_share_the_desktop_floor() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences) = manager_with(20 * MIB, KernelFloor::default());
    let desktop = open(&mut manager, &mut bridge, 1);
    let editor = open(&mut manager, &mut bridge, 2);
    let app = open(&mut manager, &mut bridge, 3);
    let other = open(&mut manager, &mut bridge, 4);

    // The editor draws its window and hands it to the display server, which is
    // recognised as the desktop only afterwards.
    let (window, _) = manager.create(&mut bridge, &mut fences, editor, &request(16 * MIB, DOMAIN_VRAM)).unwrap();
    manager.gem_opened(editor, window);
    manager.gem_opened(desktop, window);
    assert_eq!(manager.ledger().totals().desktop_used, 0);
    manager.set_master(desktop, true).unwrap();
    assert_eq!(manager.ledger().totals().desktop_used, 16 * MIB);

    let (big, _) = manager.create(&mut bridge, &mut fences, other, &request(30 * MIB, DOMAIN_VRAM)).unwrap();
    let pin = manager.pin_for_job(&manager.bo_ref(big).unwrap()).unwrap();

    // The only unpinned buffer in VRAM is the window: the app falls back to GTT.
    let (hog, _) = manager.create(&mut bridge, &mut fences, app, &request(8 * MIB, DOMAIN_VRAM)).unwrap();
    assert_eq!(domain(&manager, hog), Domain::Gtt);
    assert_eq!(domain(&manager, window), Domain::Vram);
    assert!(manager.throttle().stats.refused >= 1);

    // The display server's own frame comes first: with it the desktop is over its
    // floor, so the window is ordinary again while the frame stays protected.
    manager.unpin_job(&mut bridge, &mut fences, pin);
    let (frame, _) = manager.create(&mut bridge, &mut fences, desktop, &request(6 * MIB, DOMAIN_VRAM)).unwrap();
    assert_eq!(domain(&manager, frame), Domain::Vram);
    assert_eq!(manager.ledger().totals().desktop_used, 22 * MIB);
    assert!(!manager.ledger().shared_protected());
    manager.gem_closed(&mut bridge, &mut fences, desktop, frame);
    manager.gem_released(&mut bridge, &mut fences, frame);
    assert!(manager.ledger().shared_protected());

    // The display server drops the window: it is the editor's ordinary buffer again.
    manager.gem_closed(&mut bridge, &mut fences, desktop, window);
    assert_eq!(manager.ledger().totals().desktop_used, 0);

    for file in [desktop, editor, app, other] {
        manager.file_close(&mut bridge, &mut fences, file);
    }
    assert_eq!(manager.ledger().totals().desktop_used, 0);
}

#[test]
fn unused_reservations_are_kept_free_and_the_owner_gets_them() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences) = manager_with(0, KernelFloor::default());
    let reserving = open(&mut manager, &mut bridge, 1);
    let background = open(&mut manager, &mut bridge, 2);
    manager.reserve_vram(reserving, 24 * MIB).unwrap();

    let mut ids = Vec::new();
    for _ in 0..3 {
        let (id, _) = manager.create(&mut bridge, &mut fences, background, &request(16 * MIB, DOMAIN_VRAM)).unwrap();
        ids.push(id);
        bridge.now_ns += 2 * SECOND;
    }
    let background_vram = ids.iter().filter(|id| domain(&manager, **id) == Domain::Vram).count() as u64 * 16 * MIB;
    let free = manager.ordinary_free_pages() * PAGE;
    assert!(free >= 24 * MIB, "the reservation stays free ({free} bytes)");
    assert!(background_vram <= 32 * MIB);

    let (own, _) = manager.create(&mut bridge, &mut fences, reserving, &request(24 * MIB, DOMAIN_VRAM)).unwrap();
    assert_eq!(domain(&manager, own), Domain::Vram);
    let (totals, mine) = manager.reserve_totals(Some(reserving));
    assert_eq!(mine, 24 * MIB);
    assert_eq!(totals.protected_unused, 0);

    manager.file_close(&mut bridge, &mut fences, reserving);
    manager.file_close(&mut bridge, &mut fences, background);
}

#[test]
fn dmem_protection_spares_victims_and_a_dmem_limit_falls_back_to_gtt() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences) = manager_with(0, KernelFloor::default());
    bridge.dmem = true;
    let first = open(&mut manager, &mut bridge, 1);
    let second = open(&mut manager, &mut bridge, 2);

    let (kept, _) = manager.create(&mut bridge, &mut fences, first, &request(24 * MIB, DOMAIN_VRAM)).unwrap();
    let charge = *bridge.dmem_charges.keys().max().unwrap();
    bridge.dmem_protected.push(charge);
    let (_, _) = manager.create(&mut bridge, &mut fences, second, &request(24 * MIB, DOMAIN_VRAM)).unwrap();
    let (third, _) = manager.create(&mut bridge, &mut fences, second, &request(16 * MIB, DOMAIN_VRAM)).unwrap();

    assert_eq!(domain(&manager, kept), Domain::Vram, "a cgroup under dmem.min keeps its buffers");
    assert_eq!(domain(&manager, third), Domain::Vram);

    // At dmem.max new VRAM placements are refused, so the buffer lands in GTT.
    bridge.dmem_limit = Some(bridge.dmem_charges.values().sum());
    let (capped, _) = manager.create(&mut bridge, &mut fences, second, &request(PAGE, DOMAIN_VRAM)).unwrap();
    assert_eq!(domain(&manager, capped), Domain::Gtt);
    assert!(!manager.throttle().under_pressure());
    assert!(!manager.restore_wanted());

    // Freeing the buffer drops its charge with its VRAM.
    let live = live_count(OwnerKind::DmemCharge);
    manager.gem_released(&mut bridge, &mut fences, kept);
    manager.reap(&mut bridge, &mut fences);
    assert_eq!(live_count(OwnerKind::DmemCharge), live - 1, "the charge goes with the backing");

    manager.file_close(&mut bridge, &mut fences, first);
    manager.file_close(&mut bridge, &mut fences, second);
}

// ---- anti-thrash (RS07)

#[test]
fn move_threshold_follows_upstream_credit() {
    let mut throttle = Throttle::default();
    let bound = (ACCUM_US_UPPER_BOUND as u64) << LOG2_MAX_MBPS;

    // VRAM full: credit is time only, capped at 200 ms worth.
    assert_eq!(throttle.threshold(START_NS, 24 * GIB, 0), bound);
    throttle.report_moved(bound);
    assert_eq!(throttle.threshold(START_NS, 24 * GIB, 0), 0, "spent credit blocks optional moves");
    assert_eq!(throttle.threshold(START_NS + 100_000_000, 24 * GIB, 0), bound / 2);

    // A mostly free VRAM may fill a quarter of its free space at once.
    let mut fresh = Throttle::default();
    assert_eq!(fresh.threshold(START_NS, 24 * GIB, 8 * GIB), 2 * GIB);
}

#[test]
fn an_evicted_buffer_stays_in_gtt_for_the_hold_interval() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences) = manager_with(0, KernelFloor::default());
    let file = open(&mut manager, &mut bridge, 1);
    let size = 24 * MIB;

    let (victim, _) = manager.create(&mut bridge, &mut fences, file, &request(size, DOMAIN_VRAM)).unwrap();
    let (other, _) = manager.create(&mut bridge, &mut fences, file, &request(size, DOMAIN_VRAM)).unwrap();
    let (_, _) = manager.create(&mut bridge, &mut fences, file, &request(size, DOMAIN_VRAM)).unwrap();
    assert_eq!(domain(&manager, victim), Domain::Gtt);

    // A submission right after the eviction leaves it where it is (no ping-pong).
    validate(&mut manager, &mut bridge, &mut fences, victim);
    assert_eq!(domain(&manager, victim), Domain::Gtt);
    assert_eq!(manager.throttle().stats.throttled, 1);

    // The buffer it would have pushed out was not moved either.
    assert_eq!(domain(&manager, other), Domain::Vram);
    assert_eq!(manager.throttle().stats.evictions, 1);

    // After the interval, with room, the next submission brings it back.
    bridge.now_ns += MOVE_INTERVAL_NS;
    manager.set_placement(other, DOMAIN_GTT as u64).unwrap();
    validate(&mut manager, &mut bridge, &mut fences, other);
    validate(&mut manager, &mut bridge, &mut fences, victim);
    assert_eq!(domain(&manager, victim), Domain::Vram);

    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn a_buffer_moved_within_the_interval_is_not_a_victim() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences) = manager_with(0, KernelFloor::default());
    let file = open(&mut manager, &mut bridge, 1);
    let size = 24 * MIB;

    let (first, _) = manager.create(&mut bridge, &mut fences, file, &request(size, DOMAIN_VRAM)).unwrap();
    let (second, _) = manager.create(&mut bridge, &mut fences, file, &request(size, DOMAIN_VRAM)).unwrap();
    let (third, _) = manager.create(&mut bridge, &mut fences, file, &request(size, DOMAIN_VRAM)).unwrap();
    assert_eq!(domain(&manager, first), Domain::Gtt);

    // first comes back after its hold; at once the others may not push it out again.
    bridge.now_ns += MOVE_INTERVAL_NS;
    manager.set_placement(third, DOMAIN_GTT as u64).unwrap();
    validate(&mut manager, &mut bridge, &mut fences, third);
    validate(&mut manager, &mut bridge, &mut fences, first);
    assert_eq!(domain(&manager, first), Domain::Vram);

    manager.set_placement(third, DOMAIN_VRAM as u64).unwrap();
    bridge.now_ns += MOVE_INTERVAL_NS;
    validate(&mut manager, &mut bridge, &mut fences, third);
    assert_eq!(domain(&manager, first), Domain::Vram, "moved within the interval: spared");
    assert_eq!(domain(&manager, second), Domain::Gtt, "the other buffer went instead");

    manager.file_close(&mut bridge, &mut fences, file);
}

// ---- restore (RS08)

#[test]
fn gtt_only_eviction_does_not_start_vram_pressure() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences) = manager_with(0, KernelFloor::default());
    let app = open(&mut manager, &mut bridge, 1);
    let (old, _) = manager.create(&mut bridge, &mut fences, app, &request(32 * MIB, DOMAIN_GTT)).unwrap();
    let (new, _) = manager.create(&mut bridge, &mut fences, app, &request(32 * MIB, DOMAIN_GTT)).unwrap();
    assert_eq!(domain(&manager, old), Domain::Cpu);
    assert_eq!(domain(&manager, new), Domain::Gtt);
    assert_eq!(manager.throttle().stats.evictions, 1);
    assert_eq!(manager.throttle().stats.pressure_events, 0);
    assert!(!manager.throttle().under_pressure());
    assert!(!manager.restore_wanted());
    manager.file_close(&mut bridge, &mut fences, app);
}

#[test]
fn vram_fallback_only_starts_pressure_at_the_low_watermark() {
    let _guard = serial();
    // The 64 MiB model has 2 MiB fixed and 8 MiB for VM work. Pinning
    // 45 or 46 MiB leaves 9 or 8 MiB usable. Neither can fit 16 MiB.
    for (pinned, severe) in [(45, false), (46, true)] {
        let (mut manager, mut bridge, mut fences) = manager_with(0, KernelFloor::default());
        let app = open(&mut manager, &mut bridge, 1);
        let (fill, _) = manager.create(&mut bridge, &mut fences, app, &request(pinned * MIB, DOMAIN_VRAM)).unwrap();
        let pin = manager.pin_for_job(&manager.bo_ref(fill).unwrap()).unwrap();
        assert!(!manager.throttle().under_pressure());
        let texture = request(16 * MIB, DOMAIN_VRAM | DOMAIN_GTT);
        let (id, _) = manager.create(&mut bridge, &mut fences, app, &texture).unwrap();
        assert_eq!(domain(&manager, id), Domain::Gtt);
        assert_eq!(manager.throttle().under_pressure(), severe, "pinned {pinned} MiB");
        assert_eq!(manager.throttle().stats.pressure_events, u64::from(severe));
        assert_eq!(manager.restore_wanted(), severe);
        manager.unpin_job(&mut bridge, &mut fences, pin);
        manager.file_close(&mut bridge, &mut fences, app);
    }
}

#[test]
fn buffers_come_back_once_pressure_ends_protected_first() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences) = manager_with(0, KernelFloor::default());
    let app = open(&mut manager, &mut bridge, 1);
    let game = open(&mut manager, &mut bridge, 2);
    let hog = open(&mut manager, &mut bridge, 3);
    manager.reserve_vram(game, 8 * MIB).unwrap();

    let (texture, _) = manager.create(&mut bridge, &mut fences, app, &request(8 * MIB, DOMAIN_VRAM)).unwrap();
    let (level, _) = manager.create(&mut bridge, &mut fences, game, &request(8 * MIB, DOMAIN_VRAM)).unwrap();
    // The game is over its reservation while the hog fills VRAM, so both may go.
    manager.reserve_vram(game, 0).unwrap();
    let (fill, _) = manager.create(&mut bridge, &mut fences, hog, &request(48 * MIB, DOMAIN_VRAM)).unwrap();
    assert_eq!(domain(&manager, texture), Domain::Gtt);
    assert_eq!(domain(&manager, level), Domain::Gtt);
    assert!(manager.restore_wanted());

    assert!(manager.throttle().under_pressure());
    assert_eq!(manager.throttle().stats.pressure_events, 1);
    // Under pressure nothing moves.
    assert_eq!(manager.restore_tick(&mut bridge, &mut fences).moved_buffers, 0);

    // The hog exits; after the calm period the game (protected again) comes back first.
    manager.gem_released(&mut bridge, &mut fences, fill);
    manager.reap(&mut bridge, &mut fences);
    manager.reserve_vram(game, 8 * MIB).unwrap();
    bridge.now_ns += CALM_NS;

    let outcome = manager.restore_tick(&mut bridge, &mut fences);
    assert!(outcome.moved_bytes <= RESTORE_BATCH_BYTES);
    assert_eq!(domain(&manager, level), Domain::Vram);
    assert_eq!(manager.throttle().stats.restores, outcome.moved_buffers as u64);

    while manager.restore_wanted() {
        bridge.now_ns += SECOND;
        manager.restore_tick(&mut bridge, &mut fences);
    }
    assert_eq!(domain(&manager, texture), Domain::Vram);

    for file in [app, game, hog] {
        manager.file_close(&mut bridge, &mut fences, file);
    }
}

#[test]
fn a_reservation_keeps_its_minimum_when_the_hog_arrives() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences) = manager_with(0, KernelFloor::default());
    let app = open(&mut manager, &mut bridge, 1);
    let game = open(&mut manager, &mut bridge, 2);
    let hog = open(&mut manager, &mut bridge, 3);
    manager.reserve_vram(game, 8 * MIB).unwrap();

    let (texture, _) = manager.create(&mut bridge, &mut fences, app, &request(8 * MIB, DOMAIN_VRAM)).unwrap();
    // The game sits inside its reservation; the 40 MiB fill fits only after the
    // ordinary texture goes, never the reservation's minimum.
    let (level, _) = manager.create(&mut bridge, &mut fences, game, &request(8 * MIB, DOMAIN_VRAM)).unwrap();
    let (fill, _) = manager.create(&mut bridge, &mut fences, hog, &request(40 * MIB, DOMAIN_VRAM)).unwrap();

    assert_eq!(domain(&manager, texture), Domain::Gtt);
    assert_eq!(domain(&manager, level), Domain::Vram);
    assert_eq!(domain(&manager, fill), Domain::Vram);

    for file in [app, game, hog] {
        manager.file_close(&mut bridge, &mut fences, file);
    }
}

#[test]
fn a_client_over_its_reservation_is_a_victim_last() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences) = manager_with(0, KernelFloor::default());
    let app = open(&mut manager, &mut bridge, 1);
    let game = open(&mut manager, &mut bridge, 2);
    let hog = open(&mut manager, &mut bridge, 3);
    manager.reserve_vram(game, 8 * MIB).unwrap();

    let (texture, _) = manager.create(&mut bridge, &mut fences, app, &request(8 * MIB, DOMAIN_VRAM)).unwrap();
    // The game runs over its reservation; admission allows it, eviction will not spare
    // the excess while an ordinary buffer exists.
    let (level, _) = manager.create(&mut bridge, &mut fences, game, &request(16 * MIB, DOMAIN_VRAM)).unwrap();
    let (fill, _) = manager.create(&mut bridge, &mut fences, hog, &request(40 * MIB, DOMAIN_VRAM)).unwrap();

    // The texture goes first; only then, as a last resort, the over-reservation level.
    assert_eq!(domain(&manager, texture), Domain::Gtt);
    assert_eq!(domain(&manager, level), Domain::Gtt);
    assert_eq!(domain(&manager, fill), Domain::Vram);

    for file in [app, game, hog] {
        manager.file_close(&mut bridge, &mut fences, file);
    }
}

#[test]
fn a_buffer_created_under_pressure_moves_to_vram_once_there_is_room() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences) = manager_with(0, KernelFloor::default());
    let app = open(&mut manager, &mut bridge, 1);
    let hog = open(&mut manager, &mut bridge, 2);

    let (fill, _) = manager.create(&mut bridge, &mut fences, hog, &request(48 * MIB, DOMAIN_VRAM)).unwrap();
    let pin = manager.pin_for_job(&manager.bo_ref(fill).unwrap()).unwrap();
    // No room and nothing to evict: the app's texture starts in system memory.
    let (texture, _) = manager.create(&mut bridge, &mut fences, app, &request(16 * MIB, DOMAIN_VRAM)).unwrap();
    assert_eq!(domain(&manager, texture), Domain::Gtt);

    // The hog exits. An idle app's buffer comes back by the restore work...
    manager.unpin_job(&mut bridge, &mut fences, pin);
    manager.gem_released(&mut bridge, &mut fences, fill);
    manager.reap(&mut bridge, &mut fences);
    bridge.now_ns += CALM_NS - 1;
    assert!(manager.restore_tick(&mut bridge, &mut fences).pending);
    assert!(manager.throttle().under_pressure());
    // GTT churn must not restart the VRAM quiet period.
    manager.create(&mut bridge, &mut fences, app, &request(40 * MIB, DOMAIN_GTT)).unwrap();
    assert_eq!(domain(&manager, texture), Domain::Cpu);
    bridge.now_ns += 1;
    manager.restore_tick(&mut bridge, &mut fences);
    assert!(!manager.throttle().under_pressure());
    while manager.restore_wanted() {
        bridge.now_ns += SECOND;
        manager.restore_tick(&mut bridge, &mut fences);
    }
    assert_eq!(domain(&manager, texture), Domain::Vram);

    for file in [app, hog] {
        manager.file_close(&mut bridge, &mut fences, file);
    }
}

// ---- telemetry and the ioctl (RS06, RS04)

fn ioctl(
    manager: &mut Manager,
    file: FileId,
    privileges: u32,
    operation: u32,
    bytes: u64,
) -> (Result<(), Error>, [u64; 6]) {
    let mut args = [0u8; RESERVE_ARGS_BYTES];
    args[0..4].copy_from_slice(&operation.to_le_bytes());
    args[8..16].copy_from_slice(&bytes.to_le_bytes());

    let result = handle(manager, file, privileges, &mut args);
    let mut out = [0u64; 6];
    for (index, value) in out.iter_mut().enumerate() {
        *value = u64::from_le_bytes(args[16 + index * 8..24 + index * 8].try_into().unwrap());
    }

    (result, out)
}

fn text(attribute: Attribute, snapshot: &Snapshot) -> String {
    let mut out = String::new();
    write_attribute(&mut out, attribute, snapshot).unwrap();
    out
}

#[test]
fn ioctl_and_sysfs_report_the_ledger_after_each_step() {
    let _guard = serial();
    let floor = KernelFloor { firmware: 2 * MIB, ..KernelFloor::default() };
    let (mut manager, mut bridge, mut fences) = manager_with(16 * MIB, floor);
    let game = open(&mut manager, &mut bridge, 77);

    let (result, before) = ioctl(&mut manager, game, 0, op::QUERY, 0);
    result.unwrap();
    assert_eq!(before, [VRAM_BYTES, 2 * MIB, 16 * MIB, 0, 16 * MIB, 0]);

    let (result, after) = ioctl(&mut manager, game, 0, op::SET_APP, 4 * MIB);
    result.unwrap();
    assert_eq!(after[3], 4 * MIB);
    assert_eq!(after[4], 20 * MIB, "protected total rises by the reservation once");
    assert_eq!(after[5], 4 * MIB);

    // Refusals still report the figures; privileged operations check privileges.
    let (result, refused) = ioctl(&mut manager, game, 0, op::SET_APP, VRAM_BYTES);
    assert_eq!(result, Err(Error::NoSpace));
    assert_eq!(refused, after);
    assert_eq!(ioctl(&mut manager, game, 0, op::REGISTER_DESKTOP, 0).0, Err(Error::PermissionDenied));
    assert_eq!(ioctl(&mut manager, game, privilege::MASTER, op::SET_RESERVED_VRAM, GIB).0, Err(Error::NotPermitted));
    assert_eq!(
        ioctl(&mut manager, game, privilege::SYS_ADMIN, op::SET_RESERVED_VRAM, 256 * MIB).0,
        Err(Error::InvalidArgument)
    );
    ioctl(&mut manager, game, privilege::MASTER, op::REGISTER_DESKTOP, 0).0.unwrap();
    assert_eq!(ioctl(&mut manager, game, 0, 9, 0).0, Err(Error::InvalidArgument));

    let (totals, _) = manager.reserve_totals(None);
    let snapshot = Snapshot { totals, floor, ..Snapshot::default() };
    assert_eq!(text(Attribute::AppReservedMb, &snapshot), "4\n");
    assert_eq!(text(Attribute::ReservedVramMb, &snapshot), "16\n");
    assert_eq!(text(Attribute::ProtectedTotalMb, &snapshot), "20\n");
    assert_eq!(text(Attribute::KernelFloorMb, &snapshot), "2\n");

    // amdgpu's mem_info_* files report bytes.
    let memory = manager.memory_info();
    let snapshot = Snapshot { memory, ..Snapshot::default() };
    assert!(memory.vram_total > 0 && memory.vram_used > 0);
    assert_eq!(text(Attribute::MemInfoVramTotal, &snapshot), format!("{}\n", memory.vram_total));
    assert_eq!(text(Attribute::MemInfoVramUsed, &snapshot), format!("{}\n", memory.vram_used));
    assert_eq!(text(Attribute::MemInfoGttTotal, &snapshot), format!("{}\n", memory.gtt_total));

    let mut clients = String::new();
    write_clients(&mut clients, manager.ledger(), |client| manager.outside_vram_pages(client)).unwrap();
    assert_eq!(clients.lines().nth(1).unwrap(), "77 1 1 4 0 1 0 0");

    manager.file_close(&mut bridge, &mut fences, game);
    let (totals, _) = manager.reserve_totals(None);
    assert_eq!(totals.app_reserved, 0, "the reservation ends with the process's files");
}

#[test]
fn pool_telemetry_counts_kib_and_every_budget() {
    let mut pool = EmergencyPool::new(vec![0u64; 512], 512).unwrap();
    pool.refill(&(1..=512).collect::<Vec<u64>>());
    let grant = pool.take(ReserveUse::Bounce, &mut [0u64; 4]).unwrap();
    pool.consume(grant);

    let snapshot = Snapshot { pool: pool.stats(), ..Snapshot::default() };
    assert_eq!(text(Attribute::ReserveSysramMb, &snapshot), "2\n");
    assert_eq!(text(Attribute::ReservePoolUsedKb, &snapshot), "16\n");

    let table = text(Attribute::ReservePool, &snapshot);
    assert_eq!(table.lines().count(), 1 + ReserveUse::ALL.len() + 4);
    assert!(table.contains("desktop_gtt used_kb=0"));
    assert!(table.contains("fences reserved=0 available=0"));
    assert!(table.contains("bounce 640 0 16 0 16"));

    for (index, attribute) in Attribute::ALL.iter().enumerate() {
        assert_eq!(Attribute::from_index(index as u32), Some(*attribute));
    }
}

// ---- values mirrored in C

fn read(relative: &str) -> String {
    std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(relative)).unwrap()
}

#[test]
fn ioctl_layout_and_sysfs_names_match_the_bridge() {
    let header = read("kernel/uapi/drm/slate_xtx_drm.h");
    let bridge = read("kernel/reserve_bridge.c");

    assert!(header.contains(&format!("#define DRM_SLATE_XTX_RESERVE {:#x}", slate_xtx::uapi::reserve::RESERVE_IOCTL)));
    assert!(header.contains(&format!("#define SLATE_XTX_RESERVE_OP_SET_APP {}", op::SET_APP)));
    assert!(header.contains(&format!("#define SLATE_XTX_RESERVE_OP_REGISTER_DESKTOP {}", op::REGISTER_DESKTOP)));
    assert!(header.contains(&format!("#define SLATE_XTX_RESERVE_OP_SET_RESERVED_VRAM {}", op::SET_RESERVED_VRAM)));

    // Two 32-bit fields, then eight 64-bit ones.
    let fields = header.split("struct drm_slate_xtx_reserve {").nth(1).unwrap().split("};").next().unwrap();
    let bytes: usize = fields
        .lines()
        .map(|line| {
            if line.contains("__u64") {
                8
            } else if line.contains("__u32") {
                4
            } else {
                0
            }
        })
        .sum();
    assert_eq!(bytes, RESERVE_ARGS_BYTES);

    // The C attribute numbers follow telemetry::Attribute, and every file is declared
    // with its own number and listed in a group.
    let numbers = bridge.split("enum slate_xtx_reserve_attribute {").nth(1).unwrap();
    for (index, attribute) in Attribute::ALL.iter().enumerate() {
        let number = format!("SLATE_XTX_{}", attribute.name().to_uppercase());
        assert_eq!(numbers.lines().nth(index + 1).unwrap().trim(), format!("{number},"), "{number} out of order");
        assert!(bridge.contains(&format!("({}, {number});", attribute.name())));
        assert!(bridge.contains(&format!("    &slate_xtx_attr_{}.attr.attr,", attribute.name())));
    }

    assert!(bridge
        .contains(&format!("slate_xtx_reserved_vram_mb = {};", slate_xtx::reserve::ledger::DEFAULT_RESERVED_VRAM_MB)));
    assert!(bridge.contains(&format!("slate_xtx_reserve_sysram_mb = {};", DEFAULT_RESERVE_MB)));
    assert!(bridge.contains(&format!("SLATE_XTX_PRIVILEGE_MASTER (1u << {})", privilege::MASTER.trailing_zeros())));
    assert!(
        bridge.contains(&format!("SLATE_XTX_PRIVILEGE_SYS_ADMIN (1u << {})", privilege::SYS_ADMIN.trailing_zeros()))
    );
}

// ---- round two: loans in steps, owner-context restore, background copies

#[test]
fn a_grant_grows_in_steps_and_returns_pages_early() {
    let mut pool = EmergencyPool::new(vec![0u64; 256], 256).unwrap();
    pool.refill(&(1..=256).collect::<Vec<u64>>());

    let mut first = [0u64; 16];
    let mut grant = pool.take(ReserveUse::Coredump, &mut first).unwrap();
    pool.take_more(&mut grant, &mut [0u64; 16]).unwrap();
    assert_eq!(grant.count(), 32);
    assert_eq!(pool.held(), 32);

    // A step past the quota (40 pages of 256) fails and the grant stays as it was.
    assert_eq!(pool.take_more(&mut grant, &mut [0u64; 16]), Err(Error::OutOfMemory));
    assert_eq!(grant.count(), 32);

    pool.return_pages(&mut grant, &first).unwrap();
    assert_eq!(grant.count(), 16);
    assert_eq!(pool.held(), 16);
    assert_eq!(pool.return_pages(&mut grant, &[0u64; 17]), Err(Error::InvalidArgument));

    pool.consume(grant);
    assert_eq!(pool.deficit(), 16, "pages never returned are refilled");
}

#[test]
fn optional_vram_moves_skip_busy_mapped_vms_without_waiting() {
    let _guard = serial();
    for owner in [false, true] {
        let (mut manager, mut bridge, mut fences) = manager_with(0, KernelFloor::default());
        bridge.dmem = owner;
        let app = open(&mut manager, &mut bridge, 1);
        let peer = open(&mut manager, &mut bridge, 2);
        let (texture, _) = manager.create(&mut bridge, &mut fences, app, &request(2 * MIB, DOMAIN_VRAM)).unwrap();
        let (fill, _) = manager.create(&mut bridge, &mut fences, peer, &request(52 * MIB, DOMAIN_VRAM)).unwrap();
        assert_eq!(domain(&manager, texture), Domain::Gtt);
        manager.gem_released(&mut bridge, &mut fences, fill);
        for file in [peer, app] {
            let va = VaRequest {
                operation: VaOperation::Map, bo: Some(texture), va: 16 * MIB,
                offset: 0, size: 2 * MIB, flags: VM_PAGE_READABLE | VM_PAGE_WRITEABLE,
            };
            manager.gem_va(&mut bridge, &mut fences, file, &va).unwrap();
        }
        // A VM-only submission does not appear in the buffer's own fence set.
        let reservation = manager.reserve(&[]).unwrap();
        manager.attach_fence(&mut fences, &reservation, &[], peer, &FenceRef::new(19, 32098)).unwrap();
        manager.release(reservation);
        bridge.now_ns += CALM_NS + MOVE_INTERVAL_NS;
        let before = fences.waits;
        let client = manager.client_of(app).unwrap();
        manager.restore_tick(&mut bridge, &mut fences);
        if owner {
            manager.restore_for_client(&mut bridge, &mut fences, client);
        }
        assert_eq!(fences.waits, before, "optional restore slept while holding memory lock");
        assert!(manager.restore_wanted());
        validate(&mut manager, &mut bridge, &mut fences, texture);
        assert_eq!(fences.waits, before, "optional validation slept while holding memory lock");
        assert_eq!(domain(&manager, texture), Domain::Gtt);
        fences.completed.insert(19, 32098);
        if owner {
            manager.restore_for_client(&mut bridge, &mut fences, client);
        } else {
            manager.restore_tick(&mut bridge, &mut fences);
        }
        assert_eq!(domain(&manager, texture), Domain::Vram);
        assert_eq!(manager.throttle().stats.restores, 1);
        for file in [peer, app] {
            manager.file_close(&mut bridge, &mut fences, file);
        }
    }
}

#[test]
fn dmem_charged_buffers_come_back_only_in_their_owners_context() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences) = manager_with(0, KernelFloor::default());
    bridge.dmem = true;
    bridge.engine = true;
    let app = open(&mut manager, &mut bridge, 1);
    let hog = open(&mut manager, &mut bridge, 2);

    let (texture, _) = manager.create(&mut bridge, &mut fences, app, &request(2 * MIB, DOMAIN_VRAM)).unwrap();
    // The model GART is 4 MiB, so the engine moves a small buffer; 2 + 52 MiB overfills.
    let (fill, _) = manager.create(&mut bridge, &mut fences, hog, &request(52 * MIB, DOMAIN_VRAM)).unwrap();
    assert_eq!(domain(&manager, texture), Domain::Gtt);

    fences.completed.insert(ENGINE_RING, bridge.engine_jobs);
    manager.gem_released(&mut bridge, &mut fences, fill);
    manager.reap(&mut bridge, &mut fences);
    bridge.now_ns += CALM_NS;

    // The worker leaves it: its charge must land on the app's cgroup, not the worker's.
    let outcome = manager.restore_tick(&mut bridge, &mut fences);
    assert_eq!(outcome.moved_buffers, 0);
    assert!(manager.owner_restore_pending());
    assert_eq!(domain(&manager, texture), Domain::Gtt);

    // Another process's ioctl does not move it either; the app's own does.
    let other = manager.client_of(hog).unwrap();
    manager.restore_for_client(&mut bridge, &mut fences, other);
    assert_eq!(domain(&manager, texture), Domain::Gtt);

    let owner = manager.client_of_process(1).unwrap();
    assert_eq!(owner, manager.client_of(app).unwrap());
    let outcome = manager.restore_for_client(&mut bridge, &mut fences, owner);
    assert_eq!(outcome.moved_buffers, 1);
    assert_eq!(domain(&manager, texture), Domain::Vram);
    assert!(bridge.engine_background_jobs >= 1, "restore copies run on the background entity");

    manager.restore_tick(&mut bridge, &mut fences);
    assert!(!manager.owner_restore_pending());
    assert!(!manager.restore_wanted());

    manager.file_close(&mut bridge, &mut fences, app);
    manager.file_close(&mut bridge, &mut fences, hog);
}

#[test]
fn worker_restores_use_the_background_entity_and_evictions_do_not() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences) = manager_with(0, KernelFloor::default());
    bridge.engine = true;
    let app = open(&mut manager, &mut bridge, 1);
    let hog = open(&mut manager, &mut bridge, 2);

    let (texture, _) = manager.create(&mut bridge, &mut fences, app, &request(2 * MIB, DOMAIN_VRAM)).unwrap();
    // The model GART is 4 MiB, so the engine moves a small buffer; 2 + 52 MiB overfills.
    let (fill, _) = manager.create(&mut bridge, &mut fences, hog, &request(52 * MIB, DOMAIN_VRAM)).unwrap();
    assert_eq!(domain(&manager, texture), Domain::Gtt);
    assert_eq!(bridge.engine_background_jobs, 0, "evictions use the kernel entity");

    fences.completed.insert(ENGINE_RING, bridge.engine_jobs);
    manager.gem_released(&mut bridge, &mut fences, fill);
    manager.reap(&mut bridge, &mut fences);
    bridge.now_ns += CALM_NS;

    assert_eq!(manager.restore_tick(&mut bridge, &mut fences).moved_buffers, 1);
    assert_eq!(domain(&manager, texture), Domain::Vram);
    assert!(bridge.engine_background_jobs >= 1);

    manager.file_close(&mut bridge, &mut fences, app);
    manager.file_close(&mut bridge, &mut fences, hog);
}

#[test]
fn a_consumed_quota_stays_unavailable_until_refill() {
    let mut pool = EmergencyPool::new(vec![0; 256], 256).unwrap();
    pool.refill(&(1..=256).collect::<Vec<_>>());
    let grant = pool.take(ReserveUse::Bounce, &mut [0; 64]).unwrap();
    pool.consume(grant);
    assert_eq!(pool.check_request(ReserveUse::Bounce, 17), Err(Error::OutOfMemory));
    assert_eq!(pool.check_request(ReserveUse::Recovery, 96), Ok(()));
    pool.refill(&[300; 16]);
    assert_eq!(pool.check_request(ReserveUse::Bounce, 32), Ok(()));
    assert_eq!(pool.check_request(ReserveUse::Bounce, 33), Err(Error::OutOfMemory));
}

#[test]
fn desktop_pages_survive_reclaim_and_refill_with_the_same_cache_type() {
    use slate_xtx::memory::pool::{Caching::*, PagePool};
    let mut pool = PagePool::new(vec![0; 16], 8).unwrap();
    pool.set_desktop_floor(2);
    assert_eq!(pool.give(Cached, &[1, 2, 3, 4, 5, 6, 7]), 6);
    assert_eq!(pool.give(WriteCombined, &[8, 9]), 2);
    let mut pages = [0; 8];
    assert_eq!(pool.reclaimable(), 4);
    assert_eq!(pool.shrink(&mut pages), (4, Cached));
    assert_eq!(pool.shrink(&mut pages).0, 0);
    assert_eq!(pool.take(WriteCombined, &mut pages), 0);
    assert_eq!(pool.take_for(WriteCombined, &mut pages, true), 2);
    assert_eq!(&pages[..2], &[9, 8]);
    assert_eq!(pool.stats().desktop_hits, 2);
    assert_eq!(pool.give(WriteCombined, &[10, 11]), 2);
    assert_eq!(pool.reclaimable(), 0);
    pool.set_desktop_floor(0);
    assert_eq!(pool.reclaimable(), 4);
}

#[test]
fn desktop_can_get_cached_and_wc_pages_after_normal_gtt_and_ram_run_out() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences) = manager_with(0, KernelFloor::default());
    let desktop = open(&mut manager, &mut bridge, 1);
    let app = open(&mut manager, &mut bridge, 2);
    manager.set_master(desktop, true).unwrap();
    manager.set_desktop_gtt_reserve(2);
    let (bulk, _) = manager.create(&mut bridge, &mut fences, app, &request(GTT_LIMIT - 2 * PAGE, DOMAIN_GTT)).unwrap();
    bridge.fail_pages = true;
    bridge.desktop_pages = 2;
    for flags in [0, create::CPU_GTT_USWC] {
        let frame = CreateRequest { flags, ..request(PAGE, DOMAIN_GTT) };
        let (id, _) = manager.create(&mut bridge, &mut fences, desktop, &frame).unwrap();
        assert_eq!(domain(&manager, id), Domain::Gtt);
        assert_eq!(bridge.pages.iter().max_by_key(|(handle, _)| *handle).unwrap().1.cached, flags == 0);
    }
    assert_eq!(domain(&manager, bulk), Domain::Gtt);
    assert_eq!(bridge.desktop_pages, 0);
    assert_eq!(manager.gtt().used_pages(), GTT_LIMIT / PAGE);
    assert!(bridge.reserve_taken.is_empty());
    for file in [app, desktop] {
        manager.file_close(&mut bridge, &mut fences, file);
    }
}

#[test]
fn eviction_skips_a_running_queue_without_suspending_it_when_another_buffer_can_move() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences) = manager_with(0, KernelFloor::default());
    let active = open(&mut manager, &mut bridge, 1);
    let app = open(&mut manager, &mut bridge, 2);
    let queued = CreateRequest { flags: create::VM_ALWAYS_VALID, ..request(24 * MIB, DOMAIN_VRAM) };
    let (first, _) = manager.create(&mut bridge, &mut fences, active, &queued).unwrap();
    let req = request(24 * MIB, DOMAIN_VRAM);
    let (second, _) = manager.create(&mut bridge, &mut fences, app, &req).unwrap();
    bridge.running_queue = Some(active);
    let (new, _) = manager.create(&mut bridge, &mut fences, app, &req).unwrap();
    assert_eq!(domain(&manager, first), Domain::Vram);
    assert_eq!(domain(&manager, second), Domain::Gtt);
    assert_eq!(domain(&manager, new), Domain::Vram);
    assert_eq!(manager.evictions(), 1);
    assert_eq!(bridge.queue_suspensions, 0);
    for file in [active, app] {
        manager.file_close(&mut bridge, &mut fences, file);
    }
}

#[test]
fn eviction_waits_for_a_requesters_own_running_queue() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences) = manager_with(0, KernelFloor::default());
    let app = open(&mut manager, &mut bridge, 1);
    let pinned_by_queue = CreateRequest { flags: create::VM_ALWAYS_VALID, ..request(40 * MIB, DOMAIN_VRAM) };
    let (first, _) = manager.create(&mut bridge, &mut fences, app, &pinned_by_queue).unwrap();
    bridge.running_queue = Some(app);
    let (new, _) = manager.create(&mut bridge, &mut fences, app, &request(24 * MIB, DOMAIN_VRAM)).unwrap();
    assert_eq!(domain(&manager, first), Domain::Vram);
    assert_eq!(domain(&manager, new), Domain::Gtt);
    assert_eq!(manager.evictions(), 0);
    assert_eq!(bridge.queue_suspensions, 1);
    manager.file_close(&mut bridge, &mut fences, app);
}

#[test]
fn a_validation_blocked_by_running_queues_succeeds_once_they_are_suspended() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences) = manager_with(0, KernelFloor::default());
    let desktop = open(&mut manager, &mut bridge, 1);
    let compute = open(&mut manager, &mut bridge, 2);
    // A buffer with no fallback domain: VRAM or nothing.
    let vram_only = CreateRequest { flags: create::DISCARDABLE, ..request(16 * MIB, DOMAIN_VRAM) };
    let (surface, _) = manager.create(&mut bridge, &mut fences, desktop, &vram_only).unwrap();
    let model = CreateRequest { flags: create::VM_ALWAYS_VALID, ..request(24 * MIB, DOMAIN_VRAM) };
    let mut weights = Vec::new();
    while domain(&manager, surface) == Domain::Vram {
        weights.push(manager.create(&mut bridge, &mut fences, compute, &model).unwrap().0);
    }
    bridge.running_queue = Some(compute);
    bridge.now_ns += 10 * SECOND;

    let entries = [ReserveEntry { bo: manager.bo_ref(surface).unwrap(), usage: Usage::Read }];
    let reservation = manager.reserve(&entries).unwrap();
    assert!(!manager.take_suspension_requested());
    let refused = manager.validate(&mut bridge, &mut fences, &reservation, &entries);
    manager.release(reservation);
    // Nothing of the running process moved; its queues were asked to stop instead, and
    // the caller is told that waiting will help.
    assert_eq!(refused, Err(Error::OutOfMemory));
    assert!(bridge.queue_suspensions >= 1);
    assert!(manager.take_suspension_requested());
    assert!(!manager.take_suspension_requested());
    let buffer = manager.peek_last_refused().unwrap();
    assert_eq!((buffer.mib, buffer.allowed, buffer.error), (16, DOMAIN_VRAM, Error::OutOfMemory));

    bridge.running_queue = None;
    validate(&mut manager, &mut bridge, &mut fences, surface);
    assert_eq!(domain(&manager, surface), Domain::Vram);
    assert!(!manager.take_suspension_requested());
    assert!(weights.iter().any(|id| domain(&manager, *id) != Domain::Vram));
    for file in [desktop, compute] {
        manager.file_close(&mut bridge, &mut fences, file);
    }
}

#[test]
fn closing_an_exporter_does_not_transfer_old_charges_to_the_next_client() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences) = manager_with(20 * MIB, KernelFloor::default());
    let old = open(&mut manager, &mut bridge, 1);
    let (shared, _) = manager.create(&mut bridge, &mut fences, old, &request(8 * MIB, DOMAIN_VRAM)).unwrap();
    manager.file_close(&mut bridge, &mut fences, old);
    let desktop = open(&mut manager, &mut bridge, 2);
    manager.set_master(desktop, true).unwrap();
    manager.create(&mut bridge, &mut fences, desktop, &request(4 * MIB, DOMAIN_VRAM)).unwrap();
    manager.gem_released(&mut bridge, &mut fences, shared);
    manager.reap(&mut bridge, &mut fences);
    assert_eq!(manager.ledger().totals().desktop_used, 4 * MIB);
    manager.file_close(&mut bridge, &mut fences, desktop);
}

#[test]
fn validation_does_not_spend_desktop_headroom_on_optional_promotions() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences) = manager_with(20 * MIB, KernelFloor::default());
    let app = open(&mut manager, &mut bridge, 1);
    let (old, _) = manager.create(&mut bridge, &mut fences, app, &request(24 * MIB, DOMAIN_VRAM)).unwrap();
    let (new, _) = manager.create(&mut bridge, &mut fences, app, &request(24 * MIB, DOMAIN_VRAM)).unwrap();
    assert_eq!(domain(&manager, old), Domain::Gtt);
    // The desktop reservation limits placement even without a global shortage.
    assert!(!manager.throttle().under_pressure());
    assert!(!manager.restore_wanted());
    bridge.now_ns += 2 * SECOND;
    validate(&mut manager, &mut bridge, &mut fences, old);
    assert_eq!(domain(&manager, new), Domain::Vram);
    assert_eq!(manager.evictions(), 1);
    assert_eq!(manager.throttle().stats.validate_bytes, 0);
    manager.file_close(&mut bridge, &mut fences, app);
}

#[test]
fn impossible_gtt_request_leaves_other_clients_resident() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences) = manager_with(0, KernelFloor::default());
    let other = open(&mut manager, &mut bridge, 1);
    let app = open(&mut manager, &mut bridge, 2);
    manager.set_desktop_gtt_reserve(2);
    let (existing, _) = manager.create(&mut bridge, &mut fences, other, &request(PAGE, DOMAIN_GTT)).unwrap();
    let _ = manager.create(&mut bridge, &mut fences, app, &request(GTT_LIMIT - PAGE, DOMAIN_GTT));
    assert_eq!(domain(&manager, existing), Domain::Gtt);
    assert_eq!(manager.evictions(), 0);
    for file in [other, app] {
        manager.file_close(&mut bridge, &mut fences, file);
    }
}

#[test]
fn compute_budget_leaves_page_tables_and_desktop_space_untouched() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences) = manager_with(20 * MIB, KernelFloor::default());
    let app = open(&mut manager, &mut bridge, 42);
    let budget = manager.kfd_available_vram(app);
    let free = manager.ordinary_free_pages() * 4096;
    assert_eq!(budget, free - 20 * MIB - slate_xtx::memory::vram::VM_RESERVED_VRAM);
    let (bo, _) = manager.create(&mut bridge, &mut fences, app, &request(budget, DOMAIN_VRAM)).unwrap();
    assert_eq!(domain(&manager, bo), Domain::Vram);
    assert_eq!(manager.kfd_available_vram(app), 0);
    manager.file_close(&mut bridge, &mut fences, app);
}

#[test]
fn impossible_model_request_does_not_evict_every_other_buffer() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences) = manager_with(20 * MIB, KernelFloor::default());
    let desktop = open(&mut manager, &mut bridge, 1);
    let model = open(&mut manager, &mut bridge, 2);
    let other = open(&mut manager, &mut bridge, 3);
    manager.set_master(desktop, true).unwrap();
    let (texture, _) = manager.create(&mut bridge, &mut fences, other, &request(6 * MIB, DOMAIN_VRAM)).unwrap();
    let moves = manager.move_counters();
    for _ in 0..3 {
        assert!(matches!(manager.kfd_create(&mut bridge, &mut fences, model, 40 * MIB, DOMAIN_VRAM, 0),
                         Err(Error::OutOfMemory)));
        assert_eq!(manager.move_counters(), moves);
        assert_eq!(domain(&manager, texture), Domain::Vram);
    }
    let (frame, _) = manager.create(&mut bridge, &mut fences, desktop, &request(4 * MIB, DOMAIN_VRAM)).unwrap();
    manager.pin_scanout(&mut bridge, &mut fences, frame).unwrap();
    manager.unpin_scanout(frame).unwrap();
    for file in [model, desktop, other] {
        manager.file_close(&mut bridge, &mut fences, file);
    }
}

#[test]
fn large_gpu_kfd_budget_deducts_safety_and_never_cannibalises_own_weights() {
    let _guard = serial();
    let mut storage = parts(256, 4096);
    storage.vram_words = vec![0; slate_xtx::memory::buddy::Buddy::<Vec<u64>>::storage_words(8 * GIB / PAGE)];
    let config = MemoryConfig {
        vram_bytes: 8 * GIB,
        visible_bytes: 8 * GIB,
        reserved_vram: 512 * MIB,
        gtt_limit_bytes: 12 * GIB,
        floor: KernelFloor::default(),
        ..config(&RESERVED)
    };
    let mut manager = MemoryManager::new(storage, &config).unwrap();
    let mut bridge = ModelBridge { now_ns: START_NS, virtual_vram: true, ..ModelBridge::new() };
    let mut fences = ModelFences::default();
    let model = open(&mut manager, &mut bridge, 77);

    // On >=1 GiB GPUs, kfd_available_vram deducts 1/64 VRAM safety headroom (128 MiB on 8 GiB, capped at 256 MiB)
    // so the full reported budget actually passes admit_vram.
    let budget = manager.kfd_available_vram(model);
    assert_eq!(manager.launch_vram_bytes(), budget);
    let snapshot = Snapshot { launch_vram_bytes: budget, ..Snapshot::default() };
    assert!(text(Attribute::VramMoves, &snapshot).lines().any(|line| line == format!("launch_vram_bytes {budget}")));
    let free_bytes = manager.ordinary_free_pages() * PAGE;
    assert_eq!(budget, free_bytes - 512 * MIB - 128 * MIB - slate_xtx::memory::vram::VM_RESERVED_VRAM);

    let (weights, pending, _) = manager.kfd_create(&mut bridge, &mut fences, model, budget, DOMAIN_VRAM, 0).unwrap();
    pending.publish(&mut bridge).unwrap();
    assert_eq!(domain(&manager, weights), Domain::Vram);
    assert_eq!(manager.kfd_available_vram(model), 0);
    assert_eq!(manager.launch_vram_bytes(), 0);

    // Over-allocating beyond the budget returns OutOfMemory instead of spilling to GTT or evicting own weights.
    assert!(matches!(
        manager.kfd_create(&mut bridge, &mut fences, model, 64 * MIB, DOMAIN_VRAM, 0),
        Err(Error::OutOfMemory)
    ));
    assert_eq!(domain(&manager, weights), Domain::Vram);
    assert_eq!(manager.evictions(), 0);
    manager.file_close(&mut bridge, &mut fences, model);
}

#[test]
fn shared_gui_uses_one_budget_and_preserves_scanout_and_application_placement() {
    let _guard = serial();
    let mut storage = parts(256, 4096);
    storage.vram_words = vec![0; slate_xtx::memory::buddy::Buddy::<Vec<u64>>::storage_words(8 * GIB / PAGE)];
    let config = MemoryConfig {
        vram_bytes: 8 * GIB,
        visible_bytes: 8 * GIB,
        reserved_vram: 2 * GIB,
        gtt_limit_bytes: 12 * GIB,
        floor: KernelFloor { firmware: MIB, ..Default::default() },
        ..config(&RESERVED)
    };
    let mut manager = MemoryManager::new(storage, &config).unwrap();
    for bytes in [0, 511 * MIB, 512 * MIB + 1, 9 * GIB] {
        assert_eq!(manager.set_shared_gui(bytes), Err(Error::InvalidArgument));
    }
    assert_eq!(manager.set_shared_gui(8 * GIB), Err(Error::NoSpace));
    assert_eq!(manager.reserve_totals(None).0.reserved_vram, 2 * GIB);
    manager.set_shared_gui(512 * MIB).unwrap();
    manager.set_shared_gui(4 * GIB).unwrap();
    assert_eq!(manager.reserve_totals(None).0.reserved_vram, MIB);
    assert_eq!(manager.gtt().shared_gui_pages(), 4 * GIB / PAGE);
    assert_eq!(manager.gtt().used_pages(), 0);
    assert_eq!(manager.set_reserved_vram(0), Err(Error::InvalidArgument));
    assert_eq!(manager.set_reserved_vram(9 * GIB), Err(Error::NoSpace));
    assert_eq!(manager.gtt().shared_gui_pages(), 4 * GIB / PAGE);

    manager.set_reserved_vram(2 * GIB).unwrap();
    assert_eq!(manager.gtt().shared_gui_pages(), 0);
    assert_eq!(manager.reserve_totals(None).0.reserved_vram, 2 * GIB);

    // The model bridge has 64 MiB of physical VRAM.
    let cfg = MemoryConfig { gtt_limit_bytes: 12 * GIB, ..memory_model::config(&RESERVED) };
    let mut manager = MemoryManager::new(parts(32, 256), &cfg).unwrap();
    let mut bridge = ModelBridge { now_ns: START_NS, ..ModelBridge::new() };
    let mut fences = ModelFences::default();
    let desktop = open(&mut manager, &mut bridge, 1);
    let app = open(&mut manager, &mut bridge, 2);
    manager.set_master(desktop, true).unwrap();
    let upload = CreateRequest { flags: create::CPU_ACCESS_REQUIRED, ..request(PAGE, DOMAIN_VRAM) };
    let (local, _) = manager.create(&mut bridge, &mut fences, desktop, &upload).unwrap();
    assert_eq!(domain(&manager, local), Domain::Vram);
    manager.set_shared_gui(4 * GIB).unwrap();
    let (gui, _) = manager.create(&mut bridge, &mut fences, desktop, &upload).unwrap();
    let (other, _) = manager.create(&mut bridge, &mut fences, app, &upload).unwrap();
    validate(&mut manager, &mut bridge, &mut fences, gui);
    assert_eq!(domain(&manager, gui), Domain::Gtt);
    assert_eq!(domain(&manager, other), Domain::Vram);
    assert_eq!(manager.gtt().desktop_used_pages(), 1);
    assert!(!manager.restore_wanted());
    manager.pin_scanout(&mut bridge, &mut fences, gui).unwrap();
    assert_eq!(domain(&manager, gui), Domain::Vram);
    assert_eq!(manager.gtt().desktop_used_pages(), 0);
    manager.unpin_scanout(gui).unwrap();
    for file in [desktop, app] {
        manager.file_close(&mut bridge, &mut fences, file);
    }
}

#[test]
fn shared_gui_charges_once_and_rejects_oversubscription_without_displacing_live_buffers() {
    let _guard = serial();
    let cfg = MemoryConfig { gtt_limit_bytes: 8 * GIB, ..config(&RESERVED) };
    let mut manager = MemoryManager::new(parts(32, 256), &cfg).unwrap();
    let mut bridge = ModelBridge::new();
    let mut fences = ModelFences::default();
    let desktop = open(&mut manager, &mut bridge, 1);
    manager.set_master(desktop, true).unwrap();
    // Imported storage is owned by the exporter, no large allocation in this model.
    manager.import(&mut bridge, 101, 102, 4 * GIB).unwrap();
    manager.import(&mut bridge, 103, 104, PAGE).unwrap();
    assert_eq!(manager.set_shared_gui(4 * GIB), Err(Error::Busy));
    assert_eq!(manager.gtt().shared_gui_pages(), 0);
    manager.set_shared_gui(2 * GIB).unwrap();
    let (gui, _) = manager.create(&mut bridge, &mut fences, desktop, &request(PAGE, DOMAIN_GTT)).unwrap();
    manager.import(&mut bridge, 105, 106, 2 * GIB - PAGE).unwrap();
    assert_eq!(manager.import(&mut bridge, 107, 108, PAGE), Err(Error::OutOfMemory));
    assert_eq!(manager.gtt().used_pages(), 6 * GIB / PAGE + 1);
    manager.set_master(desktop, false).unwrap();
    manager.gem_released(&mut bridge, &mut fences, gui);
    assert_eq!(manager.gtt().desktop_used_pages(), 0);
}

#[test]
fn coordinated_mode_yields_vram_without_ping_pong_and_restores_when_calm() {
    let _guard = serial();
    let cfg = MemoryConfig { gtt_limit_bytes: 12 * GIB, ..memory_model::config(&RESERVED) };
    let mut manager = MemoryManager::new(parts(32, 256), &cfg).unwrap();
    let mut bridge = ModelBridge { now_ns: START_NS, ..ModelBridge::new() };
    let mut fences = ModelFences::default();
    let desktop = open(&mut manager, &mut bridge, 1);
    let app = open(&mut manager, &mut bridge, 2);
    manager.set_master(desktop, true).unwrap();

    // A pre-existing desktop render target created before coordinated mode starts in VRAM.
    let (rt, _) = manager.create(&mut bridge, &mut fences, desktop, &request(16 * MIB, DOMAIN_VRAM)).unwrap();
    assert_eq!(domain(&manager, rt), Domain::Vram);

    // Enabling coordinated mode keeps non-CPU-access desktop render targets in VRAM
    // when VRAM is free, while placing CPU-accessible desktop uploads in shared GTT.
    manager.set_shared_gui(4 * GIB).unwrap();
    let (rt2, _) = manager.create(&mut bridge, &mut fences, desktop, &request(8 * MIB, DOMAIN_VRAM)).unwrap();
    assert_eq!(domain(&manager, rt2), Domain::Vram);
    let upload_req = CreateRequest { flags: create::CPU_ACCESS_REQUIRED | create::VRAM_CLEARED, ..request(4 * MIB, DOMAIN_VRAM) };
    let (upload, _) = manager.create(&mut bridge, &mut fences, desktop, &upload_req).unwrap();
    assert_eq!(domain(&manager, upload), Domain::Gtt);

    // An application fills dedicated VRAM; desktop render targets yield cleanly to shared GTT.
    let (app_buf, _) = manager.create(&mut bridge, &mut fences, app, &request(48 * MIB, DOMAIN_VRAM)).unwrap();
    assert_eq!(domain(&manager, app_buf), Domain::Vram);
    assert_eq!(domain(&manager, rt), Domain::Gtt);
    assert_eq!(domain(&manager, rt2), Domain::Gtt);
    assert!(manager.throttle().under_pressure());

    // After the hold interval, desktop validation must not evict the application back out.
    bridge.now_ns += MOVE_INTERVAL_NS;
    let evictions_before = manager.evictions();
    validate(&mut manager, &mut bridge, &mut fences, rt);
    validate(&mut manager, &mut bridge, &mut fences, rt2);
    validate(&mut manager, &mut bridge, &mut fences, upload);
    assert_eq!(domain(&manager, rt), Domain::Gtt);
    assert_eq!(domain(&manager, rt2), Domain::Gtt);
    assert_eq!(domain(&manager, upload), Domain::Gtt);
    assert_eq!(domain(&manager, app_buf), Domain::Vram);
    assert_eq!(manager.evictions(), evictions_before);

    // Once the application exits and calm passes, render targets restore to VRAM while
    // CPU-accessible desktop uploads remain in shared GTT.
    manager.gem_released(&mut bridge, &mut fences, app_buf);
    manager.reap(&mut bridge, &mut fences);
    bridge.now_ns += CALM_NS;
    let outcome = manager.restore_tick(&mut bridge, &mut fences);
    assert_eq!(outcome.moved_buffers, 2);
    assert_eq!(domain(&manager, rt), Domain::Vram);
    assert_eq!(domain(&manager, rt2), Domain::Vram);
    assert_eq!(domain(&manager, upload), Domain::Gtt);

    for file in [desktop, app] {
        manager.file_close(&mut bridge, &mut fences, file);
    }
}

#[test]
fn vram_eviction_demotes_idle_gtt_to_cpu_when_gtt_is_full() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences) = manager_with(0, KernelFloor::default());
    let app = open(&mut manager, &mut bridge, 1);

    // Fill the entire 48 MiB GTT budget with idle GTT buffers.
    let (gtt1, _) = manager.create(&mut bridge, &mut fences, app, &request(24 * MIB, DOMAIN_GTT)).unwrap();
    let (gtt2, _) = manager.create(&mut bridge, &mut fences, app, &request(24 * MIB, DOMAIN_GTT)).unwrap();
    assert_eq!(domain(&manager, gtt1), Domain::Gtt);
    assert_eq!(domain(&manager, gtt2), Domain::Gtt);

    // Fill VRAM, then allocate another VRAM buffer whose eviction needs GTT space.
    let (vram1, _) = manager.create(&mut bridge, &mut fences, app, &request(24 * MIB, DOMAIN_VRAM)).unwrap();
    let (vram2, _) = manager.create(&mut bridge, &mut fences, app, &request(24 * MIB, DOMAIN_VRAM)).unwrap();
    let (vram3, _) = manager.create(&mut bridge, &mut fences, app, &request(24 * MIB, DOMAIN_VRAM)).unwrap();

    assert_eq!(domain(&manager, vram3), Domain::Vram);
    assert_eq!(domain(&manager, vram2), Domain::Vram);
    assert_eq!(domain(&manager, vram1), Domain::Gtt);
    assert_eq!(domain(&manager, gtt1), Domain::Cpu);

    manager.file_close(&mut bridge, &mut fences, app);
}

#[test]
fn required_placement_overrides_recently_moved_instead_of_failing_enomem() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences) = manager_with(0, KernelFloor::default());
    let app = open(&mut manager, &mut bridge, 1);

    // Fill VRAM, evict first, bring first back so VRAM buffers are recently moved.
    let (first, _) = manager.create(&mut bridge, &mut fences, app, &request(24 * MIB, DOMAIN_VRAM)).unwrap();
    let (second, _) = manager.create(&mut bridge, &mut fences, app, &request(24 * MIB, DOMAIN_VRAM)).unwrap();
    let (third, _) = manager.create(&mut bridge, &mut fences, app, &request(24 * MIB, DOMAIN_VRAM)).unwrap();
    assert_eq!(domain(&manager, first), Domain::Gtt);

    // Bring first back after hold, making it recently moved; also move third after hold.
    bridge.now_ns += MOVE_INTERVAL_NS;
    manager.set_placement(second, DOMAIN_GTT as u64).unwrap();
    validate(&mut manager, &mut bridge, &mut fences, second);
    validate(&mut manager, &mut bridge, &mut fences, first);
    assert_eq!(domain(&manager, first), Domain::Vram);

    // Move third out and back within the hold window so both VRAM buffers are recently moved.
    manager.set_placement(third, DOMAIN_GTT as u64).unwrap();
    validate(&mut manager, &mut bridge, &mut fences, third);
    manager.set_placement(third, DOMAIN_VRAM as u64).unwrap();
    bridge.now_ns += 1;
    let discardable = CreateRequest { flags: create::DISCARDABLE, ..request(24 * MIB, DOMAIN_VRAM) };
    let (req, _) = manager.create(&mut bridge, &mut fences, app, &discardable).unwrap();
    assert_eq!(domain(&manager, req), Domain::Vram);

    // Pinning a scanout buffer must also override recently moved rather than returning OOM.
    manager.set_placement(second, DOMAIN_VRAM as u64).unwrap();
    manager.pin_scanout(&mut bridge, &mut fences, second).unwrap();
    assert_eq!(domain(&manager, second), Domain::Vram);
    manager.unpin_scanout(second).unwrap();

    manager.file_close(&mut bridge, &mut fences, app);
}

#[test]
fn desktop_eviction_in_coordinated_mode_uses_bounce_pool_on_ram_oom() {
    let _guard = serial();
    let cfg = MemoryConfig { gtt_limit_bytes: 12 * GIB, ..memory_model::config(&RESERVED) };
    let mut manager = MemoryManager::new(parts(32, 256), &cfg).unwrap();
    let mut bridge = ModelBridge {
        now_ns: START_NS,
        reserve_pages: 16 * MIB / PAGE,
        ..ModelBridge::new()
    };
    let mut fences = ModelFences::default();
    let desktop = open(&mut manager, &mut bridge, 1);
    let app = open(&mut manager, &mut bridge, 2);
    manager.set_master(desktop, true).unwrap();

    // Pre-existing VRAM desktop buffer before enabling coordinated mode.
    let (rt, _) = manager.create(&mut bridge, &mut fences, desktop, &request(16 * MIB, DOMAIN_VRAM)).unwrap();
    assert_eq!(domain(&manager, rt), Domain::Vram);
    manager.set_shared_gui(4 * GIB).unwrap();

    // System RAM allocation fails during eviction; desktop must fall back to bounce pages.
    bridge.fail_pages = true;
    let (app_buf, _) = manager.create(&mut bridge, &mut fences, app, &request(48 * MIB, DOMAIN_VRAM)).unwrap();
    assert_eq!(domain(&manager, app_buf), Domain::Vram);
    assert_eq!(domain(&manager, rt), Domain::Gtt);
    assert!(bridge.reserve_taken.iter().any(|&(use_, pages)| use_ == ReserveUse::Bounce && pages == 16 * MIB / PAGE));

    for file in [desktop, app] {
        manager.file_close(&mut bridge, &mut fences, file);
    }
}

#[test]
fn page_tables_stay_outside_scanout_window_and_discarded_fault_recovers() {
    let _guard = serial();
    let floor = KernelFloor { window_start: 2 * MIB, window_end: 10 * MIB, ..KernelFloor::default() };
    let (mut manager, mut bridge, mut fences) = manager_with(0, floor);
    let app = open(&mut manager, &mut bridge, 1);

    // Map a buffer so page directories and a leaf table are allocated; none may enter the window.
    let discardable = CreateRequest { flags: create::DISCARDABLE, ..request(8 * MIB, DOMAIN_VRAM) };
    let (buf, _) = manager.create(&mut bridge, &mut fences, app, &discardable).unwrap();
    let va = VaRequest {
        operation: VaOperation::Map,
        bo: Some(buf),
        va: 0x2000_0000,
        offset: 0,
        size: 8 * MIB,
        flags: VM_PAGE_READABLE | VM_PAGE_WRITEABLE,
    };
    manager.gem_va(&mut bridge, &mut fences, app, &va).unwrap();
    let root_offset = manager.vm(app).unwrap().root_physical - memory_model::VRAM_BASE_OFFSET;
    assert!(root_offset >= floor.window_end, "page directory must stay above scanout window");

    // Evict the discardable buffer to Domain::None, then CPU-fault it: must recover, not EINVAL.
    let (_, _) = manager.create(&mut bridge, &mut fences, app, &request(40 * MIB, DOMAIN_VRAM)).unwrap();
    assert_eq!(domain(&manager, buf), Domain::None);
    let target = manager.fault(&mut bridge, &mut fences, buf, 0).unwrap();
    assert!(matches!(target, slate_xtx::memory::placement::FaultTarget::Vram { .. }));

    manager.file_close(&mut bridge, &mut fences, app);
}

#[test]
fn non_eviction_move_and_restore_respect_active_user_queues() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences) = manager_with(0, KernelFloor::default());
    let app = open(&mut manager, &mut bridge, 1);
    let hog = open(&mut manager, &mut bridge, 2);

    let (buf, _) = manager.create(&mut bridge, &mut fences, app, &request(16 * MIB, DOMAIN_VRAM)).unwrap();
    let va = VaRequest {
        operation: VaOperation::Map,
        bo: Some(buf),
        va: 0x2000_0000,
        offset: 0,
        size: 16 * MIB,
        flags: VM_PAGE_READABLE | VM_PAGE_WRITEABLE,
    };
    manager.gem_va(&mut bridge, &mut fences, app, &va).unwrap();
    let (fill, _) = manager.create(&mut bridge, &mut fences, hog, &request(48 * MIB, DOMAIN_VRAM)).unwrap();
    assert_eq!(domain(&manager, buf), Domain::Gtt);

    manager.gem_released(&mut bridge, &mut fences, fill);
    manager.reap(&mut bridge, &mut fences);
    bridge.now_ns += CALM_NS;

    // While the app's user queue is active, restore skips the buffer and move_to requests suspend.
    bridge.running_queue = Some(app);
    let outcome = manager.restore_tick(&mut bridge, &mut fences);
    assert_eq!(outcome.moved_buffers, 0);
    assert_eq!(domain(&manager, buf), Domain::Gtt);
    assert_eq!(manager.move_to(&mut bridge, &mut fences, buf, Domain::Vram), Err(Error::Busy));
    assert!(bridge.queue_suspensions >= 1);

    bridge.running_queue = None;
    let outcome = manager.restore_tick(&mut bridge, &mut fences);
    assert_eq!(outcome.moved_buffers, 1);
    assert_eq!(domain(&manager, buf), Domain::Vram);

    for file in [app, hog] {
        manager.file_close(&mut bridge, &mut fences, file);
    }
}

#[test]
fn radv_vulkan_ib_preserves_contents_and_tracks_kernel_fence_across_eviction() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences) = manager_with(0, KernelFloor::default());
    bridge.engine = true;
    // Poison VRAM with non-zero bytes resembling stale graphics data before allocation.
    bridge.vram.fill(0x5a);
    let nautilus = open(&mut manager, &mut bridge, 1);
    let hog = open(&mut manager, &mut bridge, 2);

    // Nautilus/RADV Vulkan command buffer flags: 0x8d.
    let radv_flags = create::CPU_ACCESS_REQUIRED | create::CPU_GTT_USWC | create::VRAM_CLEARED | create::EXPLICIT_SYNC;
    let ib_req = CreateRequest { flags: radv_flags, ..request(4 * MIB, DOMAIN_VRAM) };

    // A released GPU-only buffer with an unsignaled SDMA clear fence must not be reaped early,
    // whereas visible CPU-accessible command slabs <= 16 MiB clear synchronously through BAR 0.
    let async_clear_req = CreateRequest { flags: create::VRAM_CLEARED | create::EXPLICIT_SYNC, ..request(4 * MIB, DOMAIN_VRAM) };
    let (ephemeral, _) = manager.create(&mut bridge, &mut fences, nautilus, &async_clear_req).unwrap();
    let mut clear_fence = None;
    manager.for_each_fence(ephemeral, |fence, _| clear_fence = Some(*fence)).unwrap();
    let clear_fence = clear_fence.expect("SDMA clear fence");
    let (mut own_idle, _) = manager.idle_fences(ephemeral).unwrap();
    assert!(!own_idle.is_idle(&mut fences, slate_xtx::memory::fences::Usage::Read));
    manager.gem_released(&mut bridge, &mut fences, ephemeral);
    assert_eq!(manager.reap(&mut bridge, &mut fences), 0);
    fences.completed.insert(clear_fence.ring(), clear_fence.seqno());
    assert!(manager.reap(&mut bridge, &mut fences) >= 1);

    // Create a primary and nested RADV IB pair, fault, write valid PM4 headers, then evict & restore.
    let (ib, _) = manager.create(&mut bridge, &mut fences, nautilus, &ib_req).unwrap();
    let va = VaRequest {
        operation: VaOperation::Map,
        bo: Some(ib),
        va: 0x8001_0001_5000,
        offset: 0,
        size: 4 * MIB,
        flags: VM_PAGE_READABLE | VM_PAGE_WRITEABLE,
    };
    manager.gem_va(&mut bridge, &mut fences, nautilus, &va).unwrap();
    let target = manager.fault(&mut bridge, &mut fences, ib, 0).unwrap();
    let bar_offset = match target {
        slate_xtx::memory::placement::FaultTarget::Vram { bar_offset, .. } => bar_offset,
        other => panic!("expected VRAM fault target, got {other:?}"),
    };
    let mut header = [0u8; 4];
    manager.read_va(&mut bridge, nautilus, 0x8001_0001_5000, &mut header).unwrap();
    assert_eq!(u32::from_le_bytes(header), 0, "VRAM_CLEARED IB must be zeroed before CPU writes");

    // Simulate CPU WC write of a valid PACKET3_INDIRECT_BUFFER header (0xc0023f00).
    let pm4 = 0xc002_3f00u32.to_le_bytes();
    bridge.vram[bar_offset as usize..bar_offset as usize + 4].copy_from_slice(&pm4);

    // Evict under heavy VRAM pressure from another client, then verify contents stay intact.
    let (pressure, _) = manager.create(&mut bridge, &mut fences, hog, &request(52 * MIB, DOMAIN_VRAM)).unwrap();
    let (pressure2, _) = manager.create(&mut bridge, &mut fences, hog, &request(4 * MIB, DOMAIN_VRAM)).unwrap();
    assert_eq!(domain(&manager, ib), Domain::Gtt);
    manager.read_va(&mut bridge, nautilus, 0x8001_0001_5000, &mut header).unwrap();
    assert_eq!(u32::from_le_bytes(header), 0xc002_3f00, "PM4 header must survive VRAM->GTT eviction");

    // Release pressure, restore back to VRAM, and confirm PM4 header is still exact.
    manager.gem_released(&mut bridge, &mut fences, pressure);
    manager.gem_released(&mut bridge, &mut fences, pressure2);
    manager.reap(&mut bridge, &mut fences);
    bridge.now_ns += CALM_NS;
    let outcome = manager.restore_tick(&mut bridge, &mut fences);
    assert_eq!(outcome.moved_buffers, 1);
    assert_eq!(domain(&manager, ib), Domain::Vram);
    manager.read_va(&mut bridge, nautilus, 0x8001_0001_5000, &mut header).unwrap();
    assert_eq!(u32::from_le_bytes(header), 0xc002_3f00, "PM4 header must survive GTT->VRAM restore");

    for file in [nautilus, hog] {
        manager.file_close(&mut bridge, &mut fences, file);
    }
}

#[test]
fn real_gpu_pressure_activates_proactively_and_spills_before_exhaustion() {
    use slate_xtx::memory::buddy::Buddy;

    let _guard = serial();
    let vram_bytes = 2 * GIB;
    let vram_pages = vram_bytes >> 12;
    let mut cfg = config(&RESERVED);
    cfg.vram_bytes = vram_bytes;
    cfg.visible_bytes = vram_bytes;
    cfg.gtt_limit_bytes = 4 * GIB;
    cfg.reserved_vram = 0;

    let mut storage = parts(256, 4096);
    storage.vram_words = vec![0u64; Buddy::<Vec<u64>>::storage_words(vram_pages)];
    let mut manager = MemoryManager::new(storage, &cfg).unwrap();
    let mut bridge = ModelBridge { now_ns: START_NS, virtual_vram: true, ..ModelBridge::new() };
    let mut fences = ModelFences::default();
    let app = open(&mut manager, &mut bridge, 1);

    // 2 GiB VRAM: low_watermark = 128 MiB, safety headroom = 32 MiB (2 GiB / 64).
    // Filling 1920 MiB leaves < 128 MiB usable, triggering pressure proactively with 0 evictions.
    let (fill, _) = manager.create(&mut bridge, &mut fences, app, &request(1920 * MIB, DOMAIN_VRAM)).unwrap();
    assert_eq!(domain(&manager, fill), Domain::Vram);
    assert!(manager.throttle().under_pressure());
    assert_eq!(manager.throttle().stats.evictions, 0);

    // Subsequent ordinary allocations proactively spill to GTT instead of exhausting VRAM.
    let (spilled, _) = manager.create(&mut bridge, &mut fences, app, &request(4 * MIB, DOMAIN_VRAM)).unwrap();
    assert_eq!(domain(&manager, spilled), Domain::Gtt);
    assert_eq!(manager.throttle().stats.evictions, 0);
    manager.file_close(&mut bridge, &mut fences, app);
}

#[test]
fn coordinated_24g_enters_pressure_early_and_spills_to_gtt() {
    use slate_xtx::memory::buddy::Buddy;

    let _guard = serial();
    let vram_bytes = 24 * GIB;
    let vram_pages = vram_bytes >> 12;
    let mut cfg = config(&RESERVED);
    cfg.vram_bytes = vram_bytes;
    cfg.visible_bytes = vram_bytes;
    cfg.gtt_limit_bytes = 48 * GIB;
    cfg.reserved_vram = 0;

    let mut storage = parts(256, 4096);
    storage.vram_words = vec![0u64; Buddy::<Vec<u64>>::storage_words(vram_pages)];
    let mut manager = MemoryManager::new(storage, &cfg).unwrap();
    manager.set_shared_gui(4 * GIB).unwrap();
    let mut bridge = ModelBridge { now_ns: START_NS, virtual_vram: true, ..ModelBridge::new() };
    let mut fences = ModelFences::default();
    let compute = open(&mut manager, &mut bridge, 1);
    let vm_app = open(&mut manager, &mut bridge, 2);

    // Loading a 20.5 GiB model on a 24 GiB coordinated card drops free VRAM below
    // 1/6 (4 GiB), engaging pressure immediately with 0 evictions.
    let (model, _) = manager.create(&mut bridge, &mut fences, compute, &request(20 * GIB + 512 * MIB, DOMAIN_VRAM)).unwrap();
    assert_eq!(domain(&manager, model), Domain::Vram);
    assert!(manager.throttle().under_pressure());
    assert_eq!(manager.throttle().stats.evictions, 0);

    // New graphics app buffers proactively land in GTT instead of fragmenting the last 3.5 GiB,
    // while small DISCARDABLE hardware rings (like GFX11's BIG_PAGE attribute ring) stay in VRAM.
    let (spilled, _) = manager.create(&mut bridge, &mut fences, vm_app, &request(64 * MIB, DOMAIN_VRAM)).unwrap();
    assert_eq!(domain(&manager, spilled), Domain::Gtt);
    assert_eq!(manager.throttle().stats.evictions, 0);

    let mut ring_req = request(8 * MIB + 256 * 1024, DOMAIN_VRAM | DOMAIN_GTT);
    ring_req.alignment = 2 * MIB;
    ring_req.flags = create::NO_CPU_ACCESS | create::DISCARDABLE;
    let (attr_ring, _) = manager.create(&mut bridge, &mut fences, vm_app, &ring_req).unwrap();
    assert_eq!(domain(&manager, attr_ring), Domain::Vram, "discardable hardware ring must stay in VRAM while room exists");
    assert_eq!(manager.throttle().stats.evictions, 0);

    // Once the model unloads (>= 6 GiB free) and calm elapses, pressure clears and restores run.
    manager.gem_released(&mut bridge, &mut fences, model);
    manager.reap(&mut bridge, &mut fences);
    bridge.now_ns += CALM_NS;
    let outcome = manager.restore_tick(&mut bridge, &mut fences);
    assert!(!manager.throttle().under_pressure());
    assert_eq!(outcome.moved_buffers, 1);
    assert_eq!(domain(&manager, spilled), Domain::Vram);

    for file in [compute, vm_app] {
        manager.file_close(&mut bridge, &mut fences, file);
    }
}
