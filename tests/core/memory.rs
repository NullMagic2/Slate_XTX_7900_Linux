//! Module: tests::core::memory
//! Purpose: unit suite for slate_xtx::memory: buddy, VRAM and GTT managers, buffers,
//! VMs, page tables and the GEM ioctls.
//! Created: 2026-12-09
//! Architecture: runs the real MemoryManager over Vec storage and the model bridge in
//! support/memory_model.rs; page tables are checked by walking them in model VRAM the
//! way the GPU does. Selected with test.sh core:unit memory [FILTER]. Owner counters
//! are global, so tests take SERIAL and check that no owner stays live.

#[path = "support/memory_model.rs"]
mod memory_model;

use std::sync::Mutex;

use memory_model::*;
use slate_xtx::error::Error;
use slate_xtx::memory::bo::{create, BoId, Domain, DOMAIN_CPU, DOMAIN_GDS, DOMAIN_GTT, DOMAIN_VRAM};
use slate_xtx::memory::bridge::MemoryBridge;
use slate_xtx::memory::buddy::{Buddy, Direction};
use slate_xtx::memory::extents::{Chain, Extent, ExtentArena};
use slate_xtx::memory::fences::{FenceSet, Usage};
use slate_xtx::memory::gtt::{GartLayout, GttManager};
use slate_xtx::memory::manager::ReserveEntry;
use slate_xtx::memory::placement::{CreateRequest, FaultTarget, POISON};
use slate_xtx::memory::pte::*;
use slate_xtx::memory::vm::{check_va_range, sign_extend, VA_RESERVED_BOTTOM};
use slate_xtx::memory::vm_update::{VaOperation, VaRequest};
use slate_xtx::memory::vram::{VramManager, VramRequest, PAGES_PER_BLOCK};
use slate_xtx::owners::{live_count, OwnerKind};
use slate_xtx::submit::fence::FenceRef;
use slate_xtx::uapi::file::FileId;
use slate_xtx::uapi::gem;
use slate_xtx::uapi::AmdgpuIoctl;

static SERIAL: Mutex<()> = Mutex::new(());

const DRM_FILE: u64 = 0xf11e;
const MIB: u64 = 1 << 20;
const PAGE: u64 = 4096;

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn assert_no_live_owners() {
    assert_eq!(live_count(OwnerKind::GemObject), 0, "GEM objects left live");
    assert_eq!(live_count(OwnerKind::SystemPages), 0, "page arrays left live");
}

/// A deterministic generator for the random-size tests.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

fn request(size: u64, domains: u32, flags: u64) -> CreateRequest {
    CreateRequest { size, alignment: 0, domains, flags: flags | create::VRAM_CLEARED }
}

fn setup() -> (Manager, ModelBridge, ModelFences, FileId) {
    let mut manager = manager();
    let mut bridge = ModelBridge::new();
    let file = manager.file_open(&mut bridge, DRM_FILE).unwrap();

    (manager, bridge, ModelFences::default(), file)
}

fn map(
    manager: &mut Manager,
    bridge: &mut ModelBridge,
    fences: &mut ModelFences,
    file: FileId,
    bo: BoId,
    (va, offset, size): (u64, u64, u64),
) -> Result<(), Error> {
    let request = VaRequest {
        operation: VaOperation::Map,
        bo: Some(bo),
        va,
        offset,
        size,
        flags: VM_PAGE_READABLE | VM_PAGE_WRITEABLE,
    };

    manager.gem_va(bridge, fences, file, &request)
}

// ---- buddy (MM01)

#[test]
fn buddy_odd_size_is_all_free_and_merges_back() {
    let pages = 1000;
    let mut buddy = Buddy::new(vec![0u64; Buddy::<Vec<u64>>::storage_words(pages)], pages).unwrap();
    assert_eq!(buddy.free_pages(), pages);

    let block = buddy.alloc_block(3, 0, pages, Direction::BottomUp).unwrap();
    assert_eq!(block % 8, 0);
    assert_eq!(buddy.free_pages(), pages - 8);

    buddy.free_range(block, 8);
    assert_eq!(buddy.free_pages(), pages);
    // 1000 = 512 + 256 + 128 + 64 + 32 + 8, one block each after merging.
    assert_eq!(buddy.free_blocks(9) + buddy.free_blocks(8) + buddy.free_blocks(3), 3);
}

#[test]
fn buddy_random_fill_and_free_returns_to_start() {
    let pages = 1 << 14;
    let mut buddy = Buddy::new(vec![0u64; Buddy::<Vec<u64>>::storage_words(pages)], pages).unwrap();
    let mut random = Lcg(7);
    let mut held = Vec::new();

    for round in 0..20_000 {
        if !random.next().is_multiple_of(3) || held.is_empty() {
            let order = (random.next() % 6) as u32;
            let direction = if round % 2 == 0 { Direction::BottomUp } else { Direction::TopDown };

            if let Some(start) = buddy.alloc_block(order, 0, pages, direction) {
                held.push((start, 1u64 << order));
            }
        } else {
            let index = (random.next() as usize) % held.len();
            let (start, size) = held.swap_remove(index);
            buddy.free_range(start, size);
        }
    }

    for (start, size) in held.drain(..) {
        buddy.free_range(start, size);
    }

    assert_eq!(buddy.free_pages(), pages);
    assert_eq!(buddy.free_blocks(14), 1);
}

#[test]
fn buddy_range_and_direction_are_honoured() {
    let pages = 4096;
    let mut buddy = Buddy::new(vec![0u64; Buddy::<Vec<u64>>::storage_words(pages)], pages).unwrap();

    let low = buddy.alloc_block(2, 100, 200, Direction::BottomUp).unwrap();
    assert!(low >= 100 && low + 4 <= 200 && low % 4 == 0);

    let high = buddy.alloc_block(2, 100, 200, Direction::TopDown).unwrap();
    assert!(high + 4 <= 200 && high > low);

    assert!(buddy.alloc_block(8, 100, 200, Direction::BottomUp).is_none());
}

#[test]
fn buddy_contiguous_larger_than_any_free_block_tries_harder() {
    let pages = 64;
    let mut buddy = Buddy::new(vec![0u64; Buddy::<Vec<u64>>::storage_words(pages)], pages).unwrap();

    // Take pages 0..8 and 40..64, leaving a free run 8..40 that no aligned block covers.
    buddy.claim_range(0, 8).unwrap();
    buddy.claim_range(40, 24).unwrap();

    let start = buddy.alloc_contiguous(30, 0, 0, pages, Direction::BottomUp).unwrap();
    assert!(start >= 8 && start + 30 <= 40);
    assert!(buddy.alloc_contiguous(4, 0, 0, pages, Direction::BottomUp).is_none());
}

#[test]
fn buddy_claim_range_refuses_taken_pages() {
    let pages = 64;
    let mut buddy = Buddy::new(vec![0u64; Buddy::<Vec<u64>>::storage_words(pages)], pages).unwrap();

    buddy.claim_range(10, 5).unwrap();
    assert_eq!(buddy.claim_range(12, 8), Err(Error::Busy));
    assert_eq!(buddy.free_pages(), 59);
}

#[test]
fn buddy_double_free_does_not_create_overlapping_allocations() {
    let pages = 16;
    let mut buddy = Buddy::new(vec![0u64; Buddy::<Vec<u64>>::storage_words(pages)], pages).unwrap();

    let first = buddy.alloc_contiguous(1, 0, 0, pages, Direction::BottomUp).unwrap();
    let second = buddy.alloc_contiguous(1, 0, 0, pages, Direction::BottomUp).unwrap();
    assert_ne!(first, second);

    // Freeing the same page twice must be a no-op on the second call and never
    // corrupt the buddy tree into handing out `second` to a future allocation.
    buddy.free_range(first, 1);
    buddy.free_range(first, 1);
    assert_eq!(buddy.free_pages(), pages - 1);

    let mut seen = std::collections::BTreeSet::new();
    seen.insert(second);
    for _ in 0..(pages - 1) {
        let p = buddy.alloc_contiguous(1, 0, 0, pages, Direction::BottomUp).unwrap();
        assert!(seen.insert(p), "duplicate page {p} allocated after double-free");
    }
    assert!(buddy.alloc_contiguous(1, 0, 0, pages, Direction::BottomUp).is_none());
}

// ---- extents

#[test]
fn extents_merge_touching_runs_and_report_exhaustion() {
    let mut arena = ExtentArena::new(vec![Extent::default(); 3]).unwrap();
    let mut chain = Chain::EMPTY;

    arena.push(&mut chain, 10, 2).unwrap();
    arena.push(&mut chain, 12, 6).unwrap();
    assert_eq!(arena.used(), 1);
    assert_eq!(arena.page_at(&chain, 7), Some((17, 1)));

    arena.push(&mut chain, 40, 1).unwrap();
    assert_eq!(arena.push(&mut chain, 50, 1), Err(Error::OutOfMemory));

    arena.release(&mut chain);
    assert_eq!(arena.used(), 0);
    assert!(chain.is_empty());
}

// ---- VRAM manager (MM01)

fn vram() -> VramManager<Vec<u64>, Vec<Extent>> {
    VramManager::new(
        vec![0; VramManager::<Vec<u64>, Vec<Extent>>::storage_words(VRAM_BYTES)],
        vec![Extent::default(); 1024],
        VRAM_BYTES,
        32 * MIB,
        &RESERVED,
    )
    .unwrap()
}

#[test]
fn vram_reserved_ranges_are_never_handed_out() {
    let mut vram = vram();
    let mut chains = Vec::new();

    while let Ok(chain) = vram.alloc(&VramRequest::anywhere(64)) {
        chains.push(chain);
    }

    for chain in &chains {
        vram.for_each_run(chain, |first, pages| {
            assert!(first * PAGE >= RESERVED_LOW);
            assert!((first + pages) * PAGE <= VRAM_BYTES - RESERVED_HIGH);
            Ok(())
        })
        .unwrap();
    }

    for chain in chains.iter_mut() {
        vram.free(chain);
    }

    assert_eq!(vram.used_pages(), 0);
    assert_eq!(vram.free_pages() + vram.reserved_pages(), vram.total_pages());
}

#[test]
fn vram_uses_2mib_blocks_for_2mib_multiples_and_tracks_visible_use() {
    let mut vram = vram();
    let chain = vram.alloc(&VramRequest::anywhere(PAGES_PER_BLOCK * 3)).unwrap();

    vram.for_each_run(&chain, |first, pages| {
        assert_eq!(first % PAGES_PER_BLOCK, 0);
        assert_eq!(pages % PAGES_PER_BLOCK, 0);
        Ok(())
    })
    .unwrap();

    assert_eq!(vram.visible_used_pages(), vram.visible_pages_of(&chain));

    let mut chain = chain;
    vram.free(&mut chain);
    assert_eq!(vram.visible_used_pages(), 0);
}

#[test]
fn vram_contiguous_request_is_one_run_or_split_when_allowed() {
    let mut vram = vram();
    let mut request = VramRequest::anywhere(300);
    request.contiguous = true;

    let one = vram.alloc(&request).unwrap();
    assert!(vram.extents().is_contiguous(&one));

    // Fragment VRAM into 1 MiB holes, then ask for about 8 MiB in one run.
    let mut holes = Vec::new();
    let mut chunk = VramRequest::anywhere(256);
    chunk.kernel = true;
    while let Ok(chain) = vram.alloc(&chunk) {
        holes.push(chain);
    }
    for (index, chain) in holes.iter_mut().enumerate() {
        if index % 2 == 0 {
            vram.free(chain);
        }
    }

    let mut big = VramRequest::anywhere(2000);
    big.kernel = true;
    big.contiguous = true;
    big.contiguous_required = true;
    assert_eq!(vram.alloc(&big).err(), Some(Error::OutOfMemory));

    big.contiguous_required = false;
    let split = vram.alloc(&big).unwrap();
    assert!(!vram.extents().is_contiguous(&split));
}

#[test]
fn vram_user_requests_leave_the_kernel_headroom() {
    let mut vram = vram();
    // One page short of everything, so 4 KiB blocks may fill the unaligned edges.
    let all = vram.free_pages() - 1;
    let mut request = VramRequest::anywhere(all);

    assert_eq!(vram.alloc(&request).err(), Some(Error::OutOfMemory));

    request.kernel = true;
    assert!(vram.alloc(&request).is_ok());
}

// ---- GTT (MM02)

#[test]
fn gtt_budget_and_gart_binding_write_snooped_entries() {
    let _guard = serial();
    let mut bridge = ModelBridge::new();
    let layout = GartLayout {
        gart_start: 0xff_0000_0000,
        gart_pages: GART_PAGES,
        table_offset: GART_TABLE_OFFSET,
        dummy_page: DUMMY_PAGE,
    };
    let mut gtt =
        GttManager::new(vec![0; GttManager::<Vec<u64>>::storage_words(GART_PAGES)], layout, 16 * PAGE).unwrap();

    gtt.charge(10).unwrap();
    assert_eq!(gtt.charge(7), Err(Error::OutOfMemory));
    gtt.uncharge(10);

    let pages = slate_xtx::memory::bridge::SystemPages::alloc(&mut bridge, 3, true).unwrap();
    let mut range = gtt.bind(&mut bridge, &pages, true).unwrap();
    assert_eq!(gtt.gpu_address(&range), 0xff_0000_0000 + range.first * PAGE);

    for index in 0..3 {
        let entry = bridge.read64(GART_TABLE_OFFSET + (range.first + index) * 8);
        assert_eq!(entry & PTE_ADDR_MASK, bridge.bus_address(pages.handle(), index));
        assert_eq!(
            entry & (PTE_VALID | PTE_SYSTEM | PTE_SNOOPED | PTE_READABLE | PTE_WRITEABLE),
            PTE_VALID | PTE_SYSTEM | PTE_SNOOPED | PTE_READABLE | PTE_WRITEABLE
        );
    }

    assert!(bridge.hdp_flushes >= 1 && bridge.tlb_flushes >= 1);

    let first = range.first;
    gtt.unbind(&mut bridge, &mut range).unwrap();
    assert_eq!(bridge.read64(GART_TABLE_OFFSET + first * 8), DUMMY_PAGE);
    assert_eq!(gtt.gart_free_pages(), GART_PAGES - gtt.transfer_pages());

    drop(pages);
    assert_no_live_owners();
}

// ---- buffers (MM03)

#[test]
fn create_places_vram_cleared_and_lookup_resolves_handles() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();

    // Dirty the whole VRAM so the clear is visible.
    bridge.vram.iter_mut().for_each(|byte| *byte = 0xab);

    let (id, handle) = manager.create(&mut bridge, &mut fences, file, &request(3 * PAGE, DOMAIN_VRAM, 0)).unwrap();
    let bo = manager.lookup(&mut bridge, file, handle).unwrap();

    assert_eq!(bo.id, id);
    assert_eq!(bo.size(), 3 * PAGE);
    assert_eq!(bo.allowed_domains(), DOMAIN_VRAM | DOMAIN_GTT);
    assert_eq!(bo.placement().domain, Domain::Vram);

    let offset = bo.placement().offset as usize;
    assert!(bridge.vram[offset..offset + PAGE as usize].iter().all(|byte| *byte == 0));
    assert_eq!(manager.lookup(&mut bridge, file, handle + 99), Err(Error::NoEntry));

    manager.file_close(&mut bridge, &mut fences, file);
    let released = bridge.drop_handle(DRM_FILE, handle).unwrap();
    manager.gem_released(&mut bridge, &mut fences, BoId::from_raw(released).unwrap());

    assert_eq!(manager.stats().live_bos, 0);
    assert_eq!(manager.vram().used_pages(), 0);
    drop(manager);
    assert_no_live_owners();
}

#[test]
fn vram_or_gtt_create_takes_gtt_before_evicting() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let size = 40 * MIB;

    let (first, _) = manager.create(&mut bridge, &mut fences, file, &request(size, DOMAIN_VRAM, 0)).unwrap();
    // TTM tries every domain without eviction first, so a VRAM-or-GTT buffer lands in GTT.
    let (second, _) =
        manager.create(&mut bridge, &mut fences, file, &request(size / 2, DOMAIN_VRAM | DOMAIN_GTT, 0)).unwrap();

    assert_eq!(manager.bo_ref(first).unwrap().placement().domain, Domain::Vram);
    assert_eq!(manager.bo_ref(second).unwrap().placement().domain, Domain::Gtt);
    assert_eq!(manager.gtt().used_pages(), size / 2 / PAGE);

    // GTT only, larger than the GTT budget: ENOMEM like amdgpu_bo_validate_size.
    let too_big = manager.create(&mut bridge, &mut fences, file, &request(GTT_LIMIT, DOMAIN_GTT, 0));
    assert_eq!(too_big.err(), Some(Error::OutOfMemory));

    manager.file_close(&mut bridge, &mut fences, file);
    drop(manager);
    assert_no_live_owners();
}

#[test]
fn released_buffer_waits_for_job_pins_and_fences() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let (id, handle) = manager.create(&mut bridge, &mut fences, file, &request(PAGE, DOMAIN_GTT, 0)).unwrap();
    let bo = manager.bo_ref(id).unwrap();

    let entries = [ReserveEntry { bo, usage: Usage::Write }];
    let reservation = manager.reserve(&entries).unwrap();
    manager.validate(&mut bridge, &mut fences, &reservation, &entries).unwrap();
    manager.attach_fence(&mut fences, &reservation, &entries, file, &FenceRef::new(1, 5)).unwrap();
    manager.release(reservation);
    let pin = manager.pin_for_job(&bo).unwrap();

    let raw = bridge.drop_handle(DRM_FILE, handle).unwrap();
    manager.gem_released(&mut bridge, &mut fences, BoId::from_raw(raw).unwrap());
    assert_eq!(manager.stats().released_bos, 1);
    assert_eq!(manager.lookup(&mut bridge, file, handle), Err(Error::NoEntry));

    manager.unpin_job(&mut bridge, &mut fences, pin);
    assert_eq!(manager.stats().released_bos, 1, "fence still pending");

    assert_eq!(manager.reap(&mut bridge, &mut fences), 0, "a busy fence needs another sweep");
    fences.completed.insert(1, 5);
    assert_eq!(manager.reap(&mut bridge, &mut fences), 1);
    assert_eq!(manager.reap(&mut bridge, &mut fences), 0);
    assert_eq!(manager.stats().released_bos, 0);
    assert_eq!(manager.gtt().used_pages(), 0);

    manager.file_close(&mut bridge, &mut fences, file);
    drop(manager);
    assert_no_live_owners();
}

#[test]
fn closing_a_busy_graphics_file_defers_vm_cleanup_without_waiting() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let (id, handle) = manager.create(&mut bridge, &mut fences, file, &request(PAGE, DOMAIN_VRAM, 0)).unwrap();
    let va = 0x1000_0000;
    map(&mut manager, &mut bridge, &mut fences, file, id, (va, 0, PAGE)).unwrap();
    let bo = manager.bo_ref(id).unwrap();
    let entries = [ReserveEntry { bo, usage: Usage::Read }];
    let reservation = manager.reserve(&entries).unwrap();
    manager.attach_fence(&mut fences, &reservation, &entries, file, &FenceRef::new(1, 7)).unwrap();
    manager.release(reservation);

    let root = manager.vm(file).unwrap().root_physical;
    let waits = fences.waits;
    fences.hung.push(1);
    manager.file_close(&mut bridge, &mut fences, file);
    assert_eq!(fences.waits, waits, "file teardown must release the shared memory lock without waiting");
    assert_eq!(manager.drm_file(file), Err(Error::NoEntry));
    assert_eq!(bridge.walk(root, va / PAGE).unwrap() & PTE_VALID, PTE_VALID);
    assert_ne!(manager.file_open(&mut bridge, DRM_FILE + 1).unwrap(), file);

    let raw = bridge.drop_handle(DRM_FILE, handle).unwrap();
    manager.gem_released(&mut bridge, &mut fences, BoId::from_raw(raw).unwrap());
    assert_eq!(manager.reap(&mut bridge, &mut fences), 0, "pending GPU access still owns the mapping");
    assert_eq!(manager.stats().released_bos, 1);
    assert_eq!(bridge.walk(root, va / PAGE).unwrap() & PTE_VALID, PTE_VALID);

    fences.completed.insert(1, 7);
    assert_eq!(manager.reap(&mut bridge, &mut fences), 1);
    assert_eq!(manager.bo_ref(id), Err(Error::NoEntry));
    assert_eq!(manager.file_open(&mut bridge, DRM_FILE + 2).unwrap(), file);
}

#[test]
fn stale_ids_never_reach_a_reused_slot() {
    let _guard = serial();
    let mut manager = slate_xtx::memory::manager::MemoryManager::new(parts(1, 64), &config(&RESERVED)).unwrap();
    let mut bridge = ModelBridge::new();
    let mut fences = ModelFences::default();
    let file = manager.file_open(&mut bridge, DRM_FILE).unwrap();
    let (old, handle) = manager.create(&mut bridge, &mut fences, file, &request(PAGE, DOMAIN_VRAM, 0)).unwrap();

    let raw = bridge.drop_handle(DRM_FILE, handle).unwrap();
    manager.gem_released(&mut bridge, &mut fences, BoId::from_raw(raw).unwrap());

    let (new, _) = manager.create(&mut bridge, &mut fences, file, &request(PAGE, DOMAIN_VRAM, 0)).unwrap();
    assert_eq!(new.slot, old.slot);
    assert_ne!(new.generation, old.generation);
    assert_eq!(manager.bo_ref(old), Err(Error::NoEntry));

    manager.file_close(&mut bridge, &mut fences, file);
    drop(manager);
    assert_no_live_owners();
}

#[test]
fn wipe_on_release_poisons_vram() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let (id, handle) = manager
        .create(&mut bridge, &mut fences, file, &request(PAGE, DOMAIN_VRAM, create::VRAM_WIPE_ON_RELEASE))
        .unwrap();
    let offset = manager.bo_ref(id).unwrap().placement().offset;

    let raw = bridge.drop_handle(DRM_FILE, handle).unwrap();
    manager.gem_released(&mut bridge, &mut fences, BoId::from_raw(raw).unwrap());

    assert_eq!(bridge.read64(offset), POISON);
    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn cpu_prefault_stops_before_vram_alignment_padding() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let mut req = request(3 * PAGE, DOMAIN_VRAM, 0);
    req.alignment = 16 * PAGE;
    let (id, _) = manager.create(&mut bridge, &mut fences, file, &req).unwrap();
    let base = manager.bo_ref(id).unwrap().placement().offset;
    for index in 0..3 {
        assert_eq!(
            manager.fault(&mut bridge, &mut fences, id, index).unwrap(),
            FaultTarget::Vram { bar_offset: base + index * PAGE, run_pages: 3 - index }
        );
    }
    assert!(manager.fault(&mut bridge, &mut fences, id, 3).is_err());
    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn move_to_gtt_keeps_contents_and_fault_targets_follow() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let (id, _) =
        manager.create(&mut bridge, &mut fences, file, &request(2 * PAGE, DOMAIN_VRAM | DOMAIN_GTT, 0)).unwrap();
    let offset = manager.bo_ref(id).unwrap().placement().offset as usize;

    for (index, byte) in bridge.vram[offset..offset + 2 * PAGE as usize].iter_mut().enumerate() {
        *byte = (index % 251) as u8;
    }

    assert_eq!(
        manager.fault(&mut bridge, &mut fences, id, 1).unwrap(),
        FaultTarget::Vram { bar_offset: offset as u64 + PAGE, run_pages: 1 }
    );

    manager.move_to(&mut bridge, &mut fences, id, Domain::Gtt).unwrap();

    let target = manager.fault(&mut bridge, &mut fences, id, 1).unwrap();
    let pages = match target {
        FaultTarget::System { pages, index } => {
            assert_eq!(index, 1);
            pages
        }
        other => panic!("unexpected {other:?}"),
    };

    let copied = &bridge.pages[&pages].bytes;
    assert!(copied.iter().enumerate().all(|(index, byte)| *byte == (index % 251) as u8));
    assert_eq!(manager.vram().used_pages(), 1, "only the root directory stays in VRAM");

    manager.file_close(&mut bridge, &mut fences, file);
    drop(manager);
    assert_no_live_owners();
}

#[test]
fn validate_moves_cpu_buffers_into_gtt_and_back_to_preferred() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let (id, _) = manager.create(&mut bridge, &mut fences, file, &request(PAGE, DOMAIN_CPU, 0)).unwrap();
    assert_eq!(manager.bo_ref(id).unwrap().placement().domain, Domain::Cpu);

    manager.set_placement(id, DOMAIN_GTT as u64).unwrap();
    let entries = [ReserveEntry { bo: manager.bo_ref(id).unwrap(), usage: Usage::Read }];
    let reservation = manager.reserve(&entries).unwrap();
    manager.validate(&mut bridge, &mut fences, &reservation, &entries).unwrap();
    manager.release(reservation);

    assert_eq!(manager.bo_ref(id).unwrap().placement().domain, Domain::Gtt);
    assert_eq!(manager.gtt().used_pages(), 1);

    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn fence_sets_keep_one_fence_per_ring() {
    let mut fences = ModelFences::default();
    let mut set = FenceSet::EMPTY;

    set.add(&mut fences, &FenceRef::new(0, 1), Usage::Write).unwrap();
    set.add(&mut fences, &FenceRef::new(0, 2), Usage::Read).unwrap();
    set.add(&mut fences, &FenceRef::new(1, 9), Usage::Read).unwrap();

    let mut seen = Vec::new();
    set.for_each(|fence, write| seen.push((fence.ring(), fence.seqno(), write)));
    assert_eq!(seen, vec![(0, 2, true), (1, 9, false)]);

    fences.completed.insert(0, 2);
    assert!(set.is_idle(&mut fences, Usage::Write));
    assert!(!set.is_idle(&mut fences, Usage::Read));
}

// ---- VM (MM06)

#[test]
fn map_writes_ptes_the_gpu_walk_resolves() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let (vram_bo, _) = manager.create(&mut bridge, &mut fences, file, &request(4 * PAGE, DOMAIN_VRAM, 0)).unwrap();
    let (gtt_bo, _) =
        manager.create(&mut bridge, &mut fences, file, &request(2 * PAGE, DOMAIN_GTT, create::CPU_GTT_USWC)).unwrap();
    let va = 0x1_0000_0000;

    map(&mut manager, &mut bridge, &mut fences, file, vram_bo, (va, PAGE, 3 * PAGE)).unwrap();
    map(&mut manager, &mut bridge, &mut fences, file, gtt_bo, (va + 0x20_0000, 0, 2 * PAGE)).unwrap();

    let root = manager.vm(file).unwrap().root_physical;
    let base = manager.bo_ref(vram_bo).unwrap().placement().offset;

    for page in 0..3 {
        let pte = bridge.walk(root, (va >> 12) + page).unwrap();
        assert_eq!(pte & PTE_ADDR_MASK, VRAM_BASE_OFFSET + base + (page + 1) * PAGE);
        assert_eq!(
            pte & (PTE_VALID | PTE_SYSTEM | PTE_READABLE | PTE_WRITEABLE),
            PTE_VALID | PTE_READABLE | PTE_WRITEABLE
        );
    }

    let pages = bridge.pages.keys().copied().max().unwrap();
    let pte = bridge.walk(root, ((va + 0x20_0000) >> 12) + 1).unwrap();
    assert_eq!(pte & PTE_ADDR_MASK, bridge.bus_address(pages, 1));
    assert_eq!(pte & (PTE_SYSTEM | PTE_SNOOPED), PTE_SYSTEM, "USWC pages are not snooped");

    // An unmapped page next to the mapping stays invalid.
    assert_eq!(bridge.walk(root, (va >> 12) + 3).unwrap_or(0) & PTE_VALID, 0);

    assert_eq!(manager.check_vm_entries(&mut bridge, file, va + PAGE + 12), Ok(true));
    let root_entry = root - VRAM_BASE_OFFSET
        + slate_xtx::memory::vm::level_index(va >> 12, 0) as u64 * 8;
    let saved = bridge.read64(root_entry);
    bridge.vram_fill64(root_entry, 0, 1).unwrap();
    assert_eq!(manager.check_vm_entries(&mut bridge, file, va + PAGE + 12), Ok(false));
    bridge.vram_fill64(root_entry, saved, 1).unwrap();

    let found = manager.find_mapping(file, va + PAGE + 12).unwrap().unwrap();
    assert_eq!(found.0.unwrap().id, vram_bo);
    assert_eq!(found.1, 2 * PAGE + 12);

    manager.file_close(&mut bridge, &mut fences, file);
    assert_eq!(manager.stats().directories, 0);
}

#[test]
fn map_rejects_overlaps_misalignment_and_out_of_range() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let (bo, _) = manager.create(&mut bridge, &mut fences, file, &request(4 * PAGE, DOMAIN_VRAM, 0)).unwrap();
    let va = 0x40_0000;

    map(&mut manager, &mut bridge, &mut fences, file, bo, (va, 0, 2 * PAGE)).unwrap();
    assert_eq!(
        map(&mut manager, &mut bridge, &mut fences, file, bo, (va + PAGE, 0, PAGE)),
        Err(Error::InvalidArgument)
    );
    assert_eq!(
        map(&mut manager, &mut bridge, &mut fences, file, bo, (va + 0x10_0000 + 1, 0, PAGE)),
        Err(Error::InvalidArgument)
    );
    assert_eq!(
        map(&mut manager, &mut bridge, &mut fences, file, bo, (va + 0x10_0000, 2 * PAGE, 3 * PAGE)),
        Err(Error::InvalidArgument)
    );

    assert_eq!(check_va_range(VA_RESERVED_BOTTOM - PAGE, PAGE, MAX_PFN), Err(Error::InvalidArgument));
    assert_eq!(check_va_range(0x0000_8000_0000_0000, PAGE, MAX_PFN), Err(Error::InvalidArgument));
    assert_eq!(check_va_range(0xffff_8000_0000_0000, PAGE, MAX_PFN), Ok(0x8000_0000_0000));
    assert_eq!(sign_extend(0x8000_0000_0000), 0xffff_8000_0000_0000);

    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn unmap_needs_the_exact_start_and_waits_for_the_vm() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let (bo, _) = manager.create(&mut bridge, &mut fences, file, &request(2 * PAGE, DOMAIN_VRAM, 0)).unwrap();
    let va = 0x40_0000;
    map(&mut manager, &mut bridge, &mut fences, file, bo, (va, 0, 2 * PAGE)).unwrap();

    let entries = [ReserveEntry { bo: manager.bo_ref(bo).unwrap(), usage: Usage::Read }];
    let reservation = manager.reserve(&entries).unwrap();
    manager.attach_fence(&mut fences, &reservation, &entries, file, &FenceRef::new(2, 7)).unwrap();
    manager.release(reservation);

    let mut unmap =
        VaRequest { operation: VaOperation::Unmap, bo: Some(bo), va: va + PAGE, offset: 0, size: 0, flags: 0 };
    assert_eq!(manager.gem_va(&mut bridge, &mut fences, file, &unmap), Err(Error::NoEntry));

    let sequence = manager.vm(file).unwrap().tlb_sequence;
    unmap.va = va;
    let root = manager.vm(file).unwrap().root_physical;
    let pte = bridge.walk(root, va >> 12).unwrap();
    fences.hung.push(2);
    assert_eq!(manager.gem_va(&mut bridge, &mut fences, file, &unmap), Err(Error::TimedOut));
    assert_eq!(manager.vm(file).unwrap().tlb_sequence, sequence);
    assert_eq!(bridge.walk(root, va >> 12).unwrap(), pte);
    fences.hung.clear();
    manager.gem_va(&mut bridge, &mut fences, file, &unmap).unwrap();

    assert_eq!(fences.completed.get(&2), Some(&7), "the VM's job was waited for");
    assert_eq!(manager.vm(file).unwrap().tlb_sequence, sequence + 1);
    let root = manager.vm(file).unwrap().root_physical;
    assert_eq!(bridge.walk(root, va >> 12).unwrap(), 0);

    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn clear_splits_mappings_and_replace_remaps() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let (bo, _) = manager.create(&mut bridge, &mut fences, file, &request(8 * PAGE, DOMAIN_VRAM, 0)).unwrap();
    let (other, _) = manager.create(&mut bridge, &mut fences, file, &request(2 * PAGE, DOMAIN_VRAM, 0)).unwrap();
    let va = 0x80_0000;
    map(&mut manager, &mut bridge, &mut fences, file, bo, (va, 0, 8 * PAGE)).unwrap();

    let replace = VaRequest {
        operation: VaOperation::Replace,
        bo: Some(other),
        va: va + 3 * PAGE,
        offset: 0,
        size: 2 * PAGE,
        flags: VM_PAGE_READABLE,
    };
    manager.gem_va(&mut bridge, &mut fences, file, &replace).unwrap();

    let mut entries = Vec::new();
    manager.for_each_mapping(file, bo, |address, size, offset, _| entries.push((address, size, offset))).unwrap();
    entries.sort();
    assert_eq!(entries, vec![(va, 3 * PAGE, 0), (va + 5 * PAGE, 3 * PAGE, 5 * PAGE)]);

    let root = manager.vm(file).unwrap().root_physical;
    let other_base = manager.bo_ref(other).unwrap().placement().offset;
    let pte = bridge.walk(root, (va >> 12) + 4).unwrap();
    assert_eq!(pte & PTE_ADDR_MASK, VRAM_BASE_OFFSET + other_base + PAGE);
    assert_eq!(pte & PTE_WRITEABLE, 0, "replace used read-only flags");

    let base = manager.bo_ref(bo).unwrap().placement().offset;
    let pte = bridge.walk(root, (va >> 12) + 6).unwrap();
    assert_eq!(pte & PTE_ADDR_MASK, VRAM_BASE_OFFSET + base + 6 * PAGE, "the tail piece kept its offset");

    // The old fragment spanned all eight pages. Neither surviving piece
    // may advertise a contiguous translation across the replacement.
    for page in 0..8 {
        assert_eq!(manager.check_vm_entries(&mut bridge, file, va + page * PAGE), Ok(true), "page {page}");
    }

    let clear = VaRequest { operation: VaOperation::Clear, bo: None, va, offset: 0, size: 8 * PAGE, flags: 0 };
    manager.gem_va(&mut bridge, &mut fences, file, &clear).unwrap();
    assert_eq!(manager.stats().mappings, 0);

    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn moving_a_buffer_cannot_recycle_backing_while_a_vm_only_fence_is_stuck() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let (bo, _) = manager.create(&mut bridge, &mut fences, file, &request(PAGE, DOMAIN_VRAM | DOMAIN_GTT, 0)).unwrap();
    let va = 0x40_0000;
    map(&mut manager, &mut bridge, &mut fences, file, bo, (va, 0, PAGE)).unwrap();
    let root = manager.vm(file).unwrap().root_physical;
    let pte = bridge.walk(root, va >> 12).unwrap();
    let sequence = manager.vm(file).unwrap().tlb_sequence;

    // A VM fence can cover buffers absent from the explicit object list.
    let reservation = manager.reserve(&[]).unwrap();
    manager.attach_fence(&mut fences, &reservation, &[], file, &FenceRef::new(2, 7)).unwrap();
    manager.release(reservation);
    fences.hung.push(2);
    assert_eq!(manager.move_to(&mut bridge, &mut fences, bo, Domain::Gtt), Err(Error::TimedOut));
    assert_eq!(manager.bo_ref(bo).unwrap().placement().domain, Domain::Vram);
    assert_eq!(bridge.walk(root, va >> 12), Some(pte));
    assert_eq!(manager.vm(file).unwrap().tlb_sequence, sequence);
    fences.hung.clear();
    manager.move_to(&mut bridge, &mut fences, bo, Domain::Gtt).unwrap();
    assert_eq!(fences.completed.get(&2), Some(&7));
    assert_eq!(manager.check_vm_entries(&mut bridge, file, va), Ok(true));
    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn release_keeps_vm_only_backing_until_the_fence_completes() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let (id, handle) = manager.create(&mut bridge, &mut fences, file, &request(PAGE, DOMAIN_VRAM, 0)).unwrap();
    let va = 0x40_0000;
    map(&mut manager, &mut bridge, &mut fences, file, id, (va, 0, PAGE)).unwrap();
    let root = manager.vm(file).unwrap().root_physical;
    let pte = bridge.walk(root, va >> 12).unwrap();
    let used = manager.vram().used_pages();
    let reservation = manager.reserve(&[]).unwrap();
    manager.attach_fence(&mut fences, &reservation, &[], file, &FenceRef::new(2, 7)).unwrap();
    manager.release(reservation);
    fences.hung.push(2);
    manager.gem_closed(&mut bridge, &mut fences, file, id);
    bridge.drop_handle(DRM_FILE, handle).unwrap();
    manager.gem_released(&mut bridge, &mut fences, id);
    assert_eq!(manager.stats().released_bos, 1);
    assert_eq!(manager.reap(&mut bridge, &mut fences), 0);
    assert_eq!(manager.vram().used_pages(), used);
    assert_eq!(bridge.walk(root, va >> 12), Some(pte));
    fences.completed.insert(2, 7);
    assert_eq!(manager.reap(&mut bridge, &mut fences), 1);
    assert_eq!(manager.stats().mappings, 0);
    assert_eq!(manager.reap(&mut bridge, &mut fences), 0);
    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn close_keeps_a_busy_vm_until_retirement_and_defers_slot_reuse() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let (id, handle) = manager.create(&mut bridge, &mut fences, file, &request(PAGE, DOMAIN_VRAM, 0)).unwrap();
    map(&mut manager, &mut bridge, &mut fences, file, id, (0x40_0000, 0, PAGE)).unwrap();
    let used = manager.vram().used_pages();
    let reservation = manager.reserve(&[]).unwrap();
    manager.attach_fence(&mut fences, &reservation, &[], file, &FenceRef::new(2, 7)).unwrap();
    manager.release(reservation);
    fences.hung.push(2);
    manager.file_close(&mut bridge, &mut fences, file);
    assert_eq!(manager.drm_file(file), Err(Error::NoEntry));
    assert_eq!(manager.vram().used_pages(), used);
    let other = manager.file_open(&mut bridge, DRM_FILE + 1).unwrap();
    assert_ne!(file, other);
    bridge.drop_handle(DRM_FILE, handle).unwrap();
    manager.gem_released(&mut bridge, &mut fences, id);
    assert_eq!(manager.reap(&mut bridge, &mut fences), 0);
    assert_eq!(manager.stats().mappings, 1);
    fences.completed.insert(2, 7);
    assert_eq!(manager.reap(&mut bridge, &mut fences), 1);
    assert_eq!(manager.stats().mappings, 0);
    let next = manager.file_open(&mut bridge, DRM_FILE + 2).unwrap();
    assert_eq!(next, file);
    manager.file_close(&mut bridge, &mut fences, next);
    manager.file_close(&mut bridge, &mut fences, other);
    assert_eq!(manager.stats().directories, 0);
}

#[test]
fn failed_vulkan_mapping_commit_stops_submissions_through_that_vm() {
    use slate_xtx::submit::cs::{prepare_resolved_buffers, CsParsed, Prepared};
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let va = 0x8001_0001_5000;
    let (id, _) = manager.create(&mut bridge, &mut fences, file, &request(PAGE, DOMAIN_VRAM, 0)).unwrap();
    let request = VaRequest {
        operation: VaOperation::Map,
        bo: Some(id),
        va,
        offset: 0,
        size: PAGE,
        flags: slate_xtx::memory::pte::VM_MTYPE_UC | VM_PAGE_READABLE | VM_PAGE_EXECUTABLE,
    };

    bridge.fail_flush = true;
    assert_eq!(manager.gem_va(&mut bridge, &mut fences, file, &request), Err(Error::Io));

    bridge.fail_flush = false;
    let entries = [ReserveEntry { bo: manager.bo_ref(id).unwrap(), usage: Usage::Read }];
    let mut prepared = Prepared::default();
    assert!(matches!(
        prepare_resolved_buffers(
            &mut manager, &mut bridge, &mut fences, file, &CsParsed::default(), &entries, &mut prepared
        ),
        Err(Error::InvalidArgument)
    ), "the VM must not accept another job after a failed mapping commit");
    assert_eq!(manager.find_mapping(file, va).unwrap().unwrap().0.unwrap().id, id, "retain the backing link for teardown");

    let other = manager.file_open(&mut bridge, DRM_FILE + 1).unwrap();
    assert!(manager.vm(other).unwrap().valid);
    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn release_retries_a_failed_translation_flush_before_freeing_backing() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let (id, handle) = manager.create(&mut bridge, &mut fences, file, &request(PAGE, DOMAIN_VRAM, 0)).unwrap();
    map(&mut manager, &mut bridge, &mut fences, file, id, (0x40_0000, 0, PAGE)).unwrap();
    bridge.fail_flush = true;
    bridge.drop_handle(DRM_FILE, handle).unwrap();
    manager.gem_released(&mut bridge, &mut fences, id);
    assert_eq!(manager.stats().released_bos, 1);
    assert!(!manager.vm(file).unwrap().valid);
    assert_eq!(manager.stats().mappings, 1);
    bridge.fail_flush = false;
    assert_eq!(manager.reap(&mut bridge, &mut fences), 1);
    assert_eq!(manager.stats().mappings, 0);
    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn moving_a_mapped_buffer_rewrites_its_ptes() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let (bo, _) = manager.create(&mut bridge, &mut fences, file, &request(PAGE, DOMAIN_VRAM | DOMAIN_GTT, 0)).unwrap();
    let va = 0x40_0000;
    map(&mut manager, &mut bridge, &mut fences, file, bo, (va, 0, PAGE)).unwrap();

    manager.move_to(&mut bridge, &mut fences, bo, Domain::Gtt).unwrap();

    let root = manager.vm(file).unwrap().root_physical;
    let pages = bridge.pages.keys().copied().max().unwrap();
    let pte = bridge.walk(root, va >> 12).unwrap();
    assert_eq!(pte & PTE_ADDR_MASK, bridge.bus_address(pages, 0));
    assert_ne!(pte & PTE_SYSTEM, 0);

    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn closing_a_handle_drops_that_files_mappings() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let (bo, _) = manager.create(&mut bridge, &mut fences, file, &request(PAGE, DOMAIN_VRAM, 0)).unwrap();
    map(&mut manager, &mut bridge, &mut fences, file, bo, (0x40_0000, 0, PAGE)).unwrap();

    manager.gem_closed(&mut bridge, &mut fences, file, bo);
    assert_eq!(manager.stats().mappings, 0);

    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn many_map_unmap_cycles_return_every_counter() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let (bo, _) = manager.create(&mut bridge, &mut fences, file, &request(16 * PAGE, DOMAIN_VRAM, 0)).unwrap();
    let mut random = Lcg(11);
    let mut live = Vec::new();
    let start_vram = manager.vram().used_pages();

    for round in 0..100_000u64 {
        if live.len() < 512 && random.next().is_multiple_of(2) {
            let va = 0x10_0000 + (random.next() % 4096) * 0x10_0000;
            let pages = 1 + random.next() % 16;

            if map(&mut manager, &mut bridge, &mut fences, file, bo, (va, 0, pages * PAGE)).is_ok() {
                live.push(va);
            }
        } else if !live.is_empty() {
            let va = live.swap_remove((round as usize) % live.len());
            let unmap = VaRequest { operation: VaOperation::Unmap, bo: Some(bo), va, offset: 0, size: 0, flags: 0 };
            manager.gem_va(&mut bridge, &mut fences, file, &unmap).unwrap();

            let root = manager.vm(file).unwrap().root_physical;
            assert_eq!(bridge.walk(root, va >> 12).unwrap_or(0), 0);
        }
    }

    for va in live.drain(..) {
        let unmap = VaRequest { operation: VaOperation::Unmap, bo: Some(bo), va, offset: 0, size: 0, flags: 0 };
        manager.gem_va(&mut bridge, &mut fences, file, &unmap).unwrap();
    }

    assert_eq!(manager.stats().mappings, 0);
    manager.file_close(&mut bridge, &mut fences, file);
    assert!(manager.vram().used_pages() < start_vram, "tables freed with the VM");
}

// ---- PTE encoding

#[test]
fn mapping_flags_follow_gmc_v11_get_vm_pte() {
    let base = backing_flags(Backing::Vram, false);

    let flags = mapping_flags(base, VM_PAGE_READABLE | VM_PAGE_EXECUTABLE | VM_MTYPE_UC | VM_PAGE_NOALLOC);
    assert_eq!(flags & (PTE_READABLE | PTE_WRITEABLE | PTE_EXECUTABLE), PTE_READABLE | PTE_EXECUTABLE);
    assert_eq!((flags & PTE_MTYPE_MASK) >> PTE_MTYPE_SHIFT, 3);
    assert_ne!(flags & PTE_NOALLOC, 0);

    let read_only = mapping_flags(backing_flags(Backing::Vram, true), VM_PAGE_WRITEABLE);
    assert_eq!(read_only & PTE_WRITEABLE, 0, "a mapping cannot add write access");

    let prt = prt_entry(0);
    assert_eq!(prt & PTE_VALID, 0);
    assert_eq!(prt & (PTE_PRT | PTE_SYSTEM | PTE_LOG | PTE_SNOOPED), PTE_PRT | PTE_SYSTEM | PTE_LOG | PTE_SNOOPED);
}

// ---- GEM ioctls

/// Runs a GEM ioctl through its three steps, as kernel/memory.rs does.
fn gem_ioctl(
    manager: &mut Manager,
    bridge: &mut ModelBridge,
    fences: &mut ModelFences,
    file: FileId,
    ioctl: AmdgpuIoctl,
    argument: &mut [u8],
) -> Result<(), Error> {
    let mut staging = vec![0u8; gem::staging_bytes(ioctl, argument)?];
    gem::before_lock(bridge, DRM_FILE, ioctl, argument, MAX_PFN)?;
    let after = gem::handle(manager, bridge, fences, file, ioctl, argument, &mut staging).unwrap()?;

    gem::after_unlock(bridge, fences, DRM_FILE, after, argument, &staging)
}

#[test]
fn info_memory_queries_report_heaps_usage_and_the_last_fault() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let (id, _) = manager.create(&mut bridge, &mut fences, file, &request(4 * MIB, DOMAIN_VRAM, 0)).unwrap();
    let info = manager.memory_info();
    let user = 0x7000_0000u64;

    let query = |bridge: &mut ModelBridge, manager: &mut Manager, fences: &mut ModelFences, id: u32, size: u32| {
        let mut argument = [0u8; 32];
        argument[0..8].copy_from_slice(&user.to_le_bytes());
        argument[8..12].copy_from_slice(&size.to_le_bytes());
        argument[12..16].copy_from_slice(&id.to_le_bytes());
        assert!(gem::is_memory_info(AmdgpuIoctl::Info, &argument));
        bridge.user.clear();
        gem_ioctl(manager, bridge, fences, file, AmdgpuIoctl::Info, &mut argument).unwrap();
        let bytes: Vec<u8> = (0..size as u64).filter_map(|at| bridge.user.get(&(user + at)).copied()).collect();
        bytes
    };
    let u64_at = |bytes: &[u8], at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());

    let usage = query(&mut bridge, &mut manager, &mut fences, gem::INFO_VRAM_USAGE, 8);
    assert_eq!(u64_at(&usage, 0), info.vram_used);
    assert!(info.vram_used >= 4 * MIB);

    let memory = query(&mut bridge, &mut manager, &mut fences, gem::INFO_MEMORY, 96);
    assert_eq!((u64_at(&memory, 0), u64_at(&memory, 8)), (info.vram_total, info.vram_usable));
    assert_eq!(u64_at(&memory, 24), info.vram_usable * 3 / 4);
    assert_eq!(u64_at(&memory, 64), info.gtt_total);

    // Pinning takes the buffer out of the usable figure, as vram_pin_size does.
    let pin = manager.bo_ref(id).unwrap();
    manager.pin_for_peer_export(&mut bridge, &mut fences, pin.id).unwrap();
    assert_eq!(manager.memory_info().vram_usable, info.vram_usable - 4 * MIB);
    manager.unpin_export(pin.id);

    // return_size limits the copy, like snprintf.
    assert_eq!(query(&mut bridge, &mut manager, &mut fences, gem::INFO_VRAM_GTT, 8).len(), 8);

    manager.record_fault(file, 0x1234_5000, 0x20, 8, 1).unwrap();
    let fault = query(&mut bridge, &mut manager, &mut fences, gem::INFO_GPUVM_FAULT, 16);
    assert_eq!(u64_at(&fault, 0), 0x1234_5000);
    assert_eq!(u32::from_le_bytes(fault[12..16].try_into().unwrap()), 8);

    let mut other = [0u8; 32];
    other[12..16].copy_from_slice(&0x02u32.to_le_bytes());
    assert!(!gem::is_memory_info(AmdgpuIoctl::Info, &other), "other queries are left to their owners");

    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn gem_create_publishes_only_after_unlock_and_releases_on_error() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    for domain in [DOMAIN_GTT, DOMAIN_GDS, slate_xtx::memory::bo::DOMAIN_DOORBELL] {
        let mut argument = [0u8; gem::GEM_CREATE_BYTES];
        let size = if domain == DOMAIN_GDS { 4 } else { PAGE };
        argument[..8].copy_from_slice(&size.to_le_bytes());
        argument[16..24].copy_from_slice(&u64::from(domain).to_le_bytes());
        let after =
            gem::handle(&mut manager, &mut bridge, &mut fences, file, AmdgpuIoctl::GemCreate, &mut argument, &mut [])
                .unwrap()
                .unwrap();
        assert!(matches!(after, gem::After::Publish(_)));
        assert!(bridge.handles.is_empty());
        bridge.fail_publish = true;
        assert_eq!(
            gem::after_unlock(&mut bridge, &mut fences, DRM_FILE, after, &mut argument, &[]),
            Err(Error::OutOfMemory)
        );
        assert!(bridge.handles.is_empty());
        let gem = &bridge.gems[&bridge.next_handle];
        assert_eq!(gem.references, 0);
        let id = BoId::from_raw(gem.id).unwrap();
        manager.gem_released(&mut bridge, &mut fences, id);
        assert!(manager.bo_ref(id).is_err());
    }
    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn gem_create_ioctl_checks_flags_and_domains_like_upstream() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let mut argument = [0u8; gem::GEM_CREATE_BYTES];

    let set = |argument: &mut [u8; gem::GEM_CREATE_BYTES], size: u64, domains: u64, flags: u64| {
        argument[0..8].copy_from_slice(&size.to_le_bytes());
        argument[8..16].copy_from_slice(&0u64.to_le_bytes());
        argument[16..24].copy_from_slice(&domains.to_le_bytes());
        argument[24..32].copy_from_slice(&flags.to_le_bytes());
    };

    set(&mut argument, PAGE, DOMAIN_VRAM as u64, 1 << 20);
    assert_eq!(
        gem_ioctl(&mut manager, &mut bridge, &mut fences, file, AmdgpuIoctl::GemCreate, &mut argument),
        Err(Error::InvalidArgument)
    );

    set(&mut argument, PAGE, (DOMAIN_VRAM | DOMAIN_GDS) as u64, 0);
    assert_eq!(
        gem_ioctl(&mut manager, &mut bridge, &mut fences, file, AmdgpuIoctl::GemCreate, &mut argument),
        Err(Error::InvalidArgument)
    );

    set(&mut argument, PAGE, DOMAIN_VRAM as u64, create::ENCRYPTED);
    assert_eq!(
        gem_ioctl(&mut manager, &mut bridge, &mut fences, file, AmdgpuIoctl::GemCreate, &mut argument),
        Err(Error::InvalidArgument)
    );

    set(&mut argument, PAGE + 1, DOMAIN_VRAM as u64, create::NO_CPU_ACCESS);
    gem_ioctl(&mut manager, &mut bridge, &mut fences, file, AmdgpuIoctl::GemCreate, &mut argument).unwrap();
    let handle = u32::from_le_bytes(argument[0..4].try_into().unwrap());
    let bo = manager.lookup(&mut bridge, file, handle).unwrap();
    assert_eq!(bo.size(), 2 * PAGE);
    assert_ne!(bo.flags() & create::VRAM_CLEARED, 0, "VRAM is always cleared");

    let mut mmap = [0u8; gem::GEM_MMAP_BYTES];
    mmap[0..4].copy_from_slice(&handle.to_le_bytes());
    assert_eq!(
        gem_ioctl(&mut manager, &mut bridge, &mut fences, file, AmdgpuIoctl::GemMmap, &mut mmap),
        Err(Error::NotPermitted)
    );

    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn gem_metadata_and_op_round_trip() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let (id, handle) = manager.create(&mut bridge, &mut fences, file, &request(PAGE, DOMAIN_VRAM, 0)).unwrap();

    let mut metadata = [0u8; gem::GEM_METADATA_BYTES];
    metadata[0..4].copy_from_slice(&handle.to_le_bytes());
    metadata[4..8].copy_from_slice(&gem::METADATA_OP_SET.to_le_bytes());
    metadata[16..24].copy_from_slice(&0x1234u64.to_le_bytes());
    metadata[24..28].copy_from_slice(&8u32.to_le_bytes());
    metadata[28..32].copy_from_slice(&0xcafeu32.to_le_bytes());
    gem_ioctl(&mut manager, &mut bridge, &mut fences, file, AmdgpuIoctl::GemMetadata, &mut metadata).unwrap();

    let mut get = [0u8; gem::GEM_METADATA_BYTES];
    get[0..4].copy_from_slice(&handle.to_le_bytes());
    get[4..8].copy_from_slice(&gem::METADATA_OP_GET.to_le_bytes());
    gem_ioctl(&mut manager, &mut bridge, &mut fences, file, AmdgpuIoctl::GemMetadata, &mut get).unwrap();
    assert_eq!(u64::from_le_bytes(get[16..24].try_into().unwrap()), 0x1234);
    assert_eq!(u32::from_le_bytes(get[24..28].try_into().unwrap()), 8);
    assert_eq!(u32::from_le_bytes(get[28..32].try_into().unwrap()), 0xcafe);

    get[4..8].copy_from_slice(&7u32.to_le_bytes());
    assert_eq!(
        gem_ioctl(&mut manager, &mut bridge, &mut fences, file, AmdgpuIoctl::GemMetadata, &mut get),
        Err(Error::NotPermitted)
    );

    map(&mut manager, &mut bridge, &mut fences, file, id, (0x40_0000, 0, PAGE)).unwrap();
    let user: u64 = 0x7000_0000;
    let mut op = [0u8; gem::GEM_OP_BYTES];
    op[0..4].copy_from_slice(&handle.to_le_bytes());
    op[4..8].copy_from_slice(&gem::GEM_OP_GET_MAPPING_INFO.to_le_bytes());
    op[8..16].copy_from_slice(&user.to_le_bytes());

    // With room for zero entries the count comes back and nothing is written.
    gem_ioctl(&mut manager, &mut bridge, &mut fences, file, AmdgpuIoctl::GemOp, &mut op).unwrap();
    assert_eq!(u32::from_le_bytes(op[16..20].try_into().unwrap()), 1);
    assert!(bridge.user.is_empty());

    gem_ioctl(&mut manager, &mut bridge, &mut fences, file, AmdgpuIoctl::GemOp, &mut op).unwrap();
    let entry = bridge.user_bytes(user, gem::GEM_VM_ENTRY_BYTES);
    assert_eq!(u64::from_le_bytes(entry[0..8].try_into().unwrap()), 0x40_0000);
    assert_eq!(u64::from_le_bytes(entry[8..16].try_into().unwrap()), PAGE);

    op[20] = 1;
    assert_eq!(
        gem_ioctl(&mut manager, &mut bridge, &mut fences, file, AmdgpuIoctl::GemOp, &mut op),
        Err(Error::InvalidArgument)
    );

    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn gem_va_ioctl_checks_and_signals_the_timeline() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let (_, handle) = manager.create(&mut bridge, &mut fences, file, &request(PAGE, DOMAIN_VRAM, 0)).unwrap();
    bridge.syncobjs.insert(5, None);

    let mut va = [0u8; gem::GEM_VA_BYTES];
    va[0..4].copy_from_slice(&handle.to_le_bytes());
    va[8..12].copy_from_slice(&1u32.to_le_bytes());
    va[12..16].copy_from_slice(&(VM_PAGE_READABLE | (1 << 20)).to_le_bytes());
    va[16..24].copy_from_slice(&0x40_0000u64.to_le_bytes());
    va[32..40].copy_from_slice(&PAGE.to_le_bytes());
    assert_eq!(
        gem_ioctl(&mut manager, &mut bridge, &mut fences, file, AmdgpuIoctl::GemVa, &mut va),
        Err(Error::InvalidArgument)
    );

    va[12..16].copy_from_slice(&(VM_PAGE_READABLE | gem::VM_DELAY_UPDATE).to_le_bytes());
    va[48..52].copy_from_slice(&5u32.to_le_bytes());
    assert_eq!(
        gem_ioctl(&mut manager, &mut bridge, &mut fences, file, AmdgpuIoctl::GemVa, &mut va),
        Err(Error::InvalidArgument)
    );

    va[12..16].copy_from_slice(&VM_PAGE_READABLE.to_le_bytes());
    va[40..48].copy_from_slice(&3u64.to_le_bytes());
    gem_ioctl(&mut manager, &mut bridge, &mut fences, file, AmdgpuIoctl::GemVa, &mut va).unwrap();
    assert_eq!(bridge.syncobjs[&5], Some(3));
    assert_eq!(manager.stats().mappings, 1);

    manager.file_close(&mut bridge, &mut fences, file);
}

// ---- page pool (MM08)

#[test]
fn pool_keeps_pages_up_to_its_cap_per_caching() {
    use slate_xtx::memory::pool::{pool_cap_pages, Caching, PagePool, POOL_MAX_PAGES};

    let mut pool = PagePool::new(vec![0u64; PagePool::<Vec<u64>>::storage_entries(4)], 4).unwrap();

    assert_eq!(pool.give(Caching::WriteCombined, &[10, 11, 12]), 3);
    assert_eq!(pool.give(Caching::Cached, &[20, 21]), 1, "only one page of room is left");
    assert_eq!(pool.count(), 4);

    let mut out = [0u64; 8];
    assert_eq!(pool.take(Caching::Cached, &mut out), 1);
    assert_eq!(out[0], 20);
    assert_eq!(pool.take(Caching::Cached, &mut out), 0, "write-combined pages never serve cached requests");

    let (taken, caching) = pool.shrink(&mut out[..2]);
    assert_eq!((taken, caching), (2, Caching::WriteCombined));
    assert_eq!(pool.stats().given_back, 2);
    assert_eq!(pool.count(), 1);

    // 1/64 of RAM, never above 256 MiB.
    assert_eq!(pool_cap_pages(4 << 30), (4u64 << 30) / 4096 / 64);
    assert_eq!(pool_cap_pages(1 << 40), POOL_MAX_PAGES);
}

// ---- eviction (MM04)

#[test]
fn full_vram_evicts_the_least_recently_used_idle_buffer_to_gtt() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let size = 16 * MIB;

    let (old, _) = manager.create(&mut bridge, &mut fences, file, &request(size, DOMAIN_VRAM, 0)).unwrap();
    let (busy, _) = manager.create(&mut bridge, &mut fences, file, &request(size, DOMAIN_VRAM, 0)).unwrap();
    let (young, _) = manager.create(&mut bridge, &mut fences, file, &request(size, DOMAIN_VRAM, 0)).unwrap();

    // The oldest buffer is still in use by a job, so the next oldest idle one goes first.
    let entries = [ReserveEntry { bo: manager.bo_ref(old).unwrap(), usage: Usage::Write }];
    let reservation = manager.reserve(&entries).unwrap();
    manager.attach_fence(&mut fences, &reservation, &entries, file, &FenceRef::new(3, 1)).unwrap();
    manager.release(reservation);
    let _ = busy;

    let (new, _) = manager.create(&mut bridge, &mut fences, file, &request(size, DOMAIN_VRAM, 0)).unwrap();

    assert_eq!(manager.bo_ref(new).unwrap().placement().domain, Domain::Vram);
    assert_eq!(manager.bo_ref(old).unwrap().placement().domain, Domain::Vram, "busy buffers are spared");
    assert_eq!(manager.bo_ref(busy).unwrap().placement().domain, Domain::Gtt);
    assert_eq!(manager.bo_ref(young).unwrap().placement().domain, Domain::Vram);
    assert_eq!(manager.evictions(), 1);

    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn eviction_spares_reserved_and_pinned_buffers_and_bumps_vm_counters() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let size = 18 * MIB;

    let (first, _) =
        manager.create(&mut bridge, &mut fences, file, &request(size, DOMAIN_VRAM | DOMAIN_GTT, 0)).unwrap();
    let (second, _) =
        manager.create(&mut bridge, &mut fences, file, &request(size, DOMAIN_VRAM | DOMAIN_GTT, 0)).unwrap();
    let (third, _) = manager.create(&mut bridge, &mut fences, file, &request(size, DOMAIN_GTT, 0)).unwrap();
    map(&mut manager, &mut bridge, &mut fences, file, second, (0x100_0000, 0, PAGE)).unwrap();

    // The CS list holds the first buffer and the GTT one; the first is also job-pinned.
    manager.set_placement(third, DOMAIN_VRAM as u64).unwrap();
    let entries = [
        ReserveEntry { bo: manager.bo_ref(first).unwrap(), usage: Usage::Read },
        ReserveEntry { bo: manager.bo_ref(third).unwrap(), usage: Usage::Read },
    ];
    let pin = manager.pin_for_job(&entries[0].bo).unwrap();
    let reservation = manager.reserve(&entries).unwrap();
    manager.validate(&mut bridge, &mut fences, &reservation, &entries).unwrap();
    manager.release(reservation);

    assert_eq!(manager.bo_ref(third).unwrap().placement().domain, Domain::Vram);
    assert_eq!(manager.bo_ref(first).unwrap().placement().domain, Domain::Vram);
    assert_eq!(manager.bo_ref(second).unwrap().placement().domain, Domain::Gtt);
    assert_eq!(manager.vm(file).unwrap().evictions, 1);

    let root = manager.vm(file).unwrap().root_physical;
    assert_ne!(bridge.walk(root, 0x100_0000 >> 12).unwrap() & PTE_SYSTEM, 0, "the mapping follows the move");

    manager.unpin_job(&mut bridge, &mut fences, pin);
    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn discardable_buffers_are_dropped_and_come_back_zeroed() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let size = 28 * MIB;

    let (scratch, _) =
        manager.create(&mut bridge, &mut fences, file, &request(size, DOMAIN_VRAM, create::DISCARDABLE)).unwrap();
    let offset = manager.bo_ref(scratch).unwrap().placement().offset as usize;
    bridge.vram[offset] = 0x5a;

    let (_, _) = manager.create(&mut bridge, &mut fences, file, &request(size, DOMAIN_VRAM, 0)).unwrap();
    assert_eq!(manager.bo_ref(scratch).unwrap().placement().domain, Domain::None);
    assert_eq!(manager.bo_ref(scratch).unwrap().allowed_domains(), DOMAIN_VRAM, "discardable never falls back to GTT");

    assert!(slate_xtx::memory::evict::evict_target(Domain::Gtt, 0) == Some(Domain::Cpu));
    assert!(slate_xtx::memory::evict::evict_target(Domain::Cpu, 0).is_none());

    manager.file_close(&mut bridge, &mut fences, file);
}

// ---- suspend (MM10)

#[test]
fn suspend_is_sized_first_refused_when_ram_is_short_and_tables_rebuild() {
    use slate_xtx::memory::suspend::SUSPEND_RAM_MARGIN;

    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let (big, _) = manager.create(&mut bridge, &mut fences, file, &request(8 * MIB, DOMAIN_VRAM, 0)).unwrap();
    let (pinned, _) = manager.create(&mut bridge, &mut fences, file, &request(MIB, DOMAIN_VRAM, 0)).unwrap();
    let pin = manager.pin_for_job(&manager.bo_ref(pinned).unwrap()).unwrap();
    map(&mut manager, &mut bridge, &mut fences, file, big, (0x40_0000, 0, PAGE)).unwrap();

    let offset = manager.bo_ref(big).unwrap().placement().offset as usize;
    bridge.vram[offset] = 0x77;

    assert_eq!(manager.plan_suspend(8 * MIB + SUSPEND_RAM_MARGIN - 1), Err(Error::OutOfMemory));
    let plan = manager.plan_suspend(1 << 40).unwrap();
    assert_eq!((plan.buffers, plan.bytes, plan.pinned_bytes), (1, 8 * MIB, MIB));

    assert_eq!(manager.evict_for_suspend(&mut bridge, &mut fences).unwrap(), 1);
    assert_eq!(manager.bo_ref(big).unwrap().placement().domain, Domain::Cpu);
    assert_eq!(manager.gtt().used_pages(), 0, "suspend copies go to system RAM, outside the GTT budget");

    // S3 loses VRAM; the rebuild brings the tables back from the RAM mirror.
    let root = manager.vm(file).unwrap().root_physical;
    bridge.vram.iter_mut().for_each(|byte| *byte = 0);
    manager.rebuild_page_tables(&mut bridge).unwrap();
    assert_eq!(bridge.walk(root, 0x40_0000 >> 12), Some(0), "a CPU-domain buffer has an invalid PTE until validated");

    let entries = [ReserveEntry { bo: manager.bo_ref(big).unwrap(), usage: Usage::Read }];
    let reservation = manager.reserve(&entries).unwrap();
    manager.validate(&mut bridge, &mut fences, &reservation, &entries).unwrap();
    manager.release(reservation);
    let pte = bridge.walk(root, 0x40_0000 >> 12).unwrap();
    assert_ne!(pte & PTE_VALID, 0);

    manager.unpin_job(&mut bridge, &mut fences, pin);
    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn suspend_eviction_marks_vm_always_valid_buffers_so_post_resume_cs_restores_them() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let (shader, _) =
        manager.create(&mut bridge, &mut fences, file, &request(PAGE, DOMAIN_VRAM, create::VM_ALWAYS_VALID)).unwrap();
    let va = 0x80_0000;
    map(&mut manager, &mut bridge, &mut fences, file, shader, (va, 0, PAGE)).unwrap();

    let offset = manager.bo_ref(shader).unwrap().placement().offset as usize;
    bridge.vram[offset] = 0x5a;
    bridge.vram[offset + PAGE as usize - 1] = 0xa5;

    assert_eq!(manager.evict_for_suspend(&mut bridge, &mut fences).unwrap(), 1);
    assert_eq!(manager.bo_ref(shader).unwrap().placement().domain, Domain::Cpu);
    assert!(
        manager.vm(file).unwrap().always_valid_evicted > 0,
        "suspend eviction must mark always_valid_evicted so validate_vm promotes unlisted per-VM buffers after S3"
    );

    // Simulate S3 VRAM loss and page-table rebuild.
    let root = manager.vm(file).unwrap().root_physical;
    bridge.vram.iter_mut().for_each(|byte| *byte = 0);
    manager.rebuild_after_vram_loss(&mut bridge).unwrap();
    assert_eq!(bridge.walk(root, va >> 12), Some(0));

    // First post-resume CS validates unlisted VM_ALWAYS_VALID buffers via validate_vm().
    manager.validate_vm(&mut bridge, &mut fences, file).unwrap();
    assert_eq!(manager.bo_ref(shader).unwrap().placement().domain, Domain::Vram);
    assert_eq!(manager.vm(file).unwrap().always_valid_evicted, 0);
    let pte = bridge.walk(root, va >> 12).unwrap();
    assert_ne!(pte & PTE_VALID, 0);
    let restored = manager.bo_ref(shader).unwrap().placement().offset as usize;
    assert_eq!((bridge.vram[restored], bridge.vram[restored + PAGE as usize - 1]), (0x5a, 0xa5));

    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn aligned_buffer_copies_stop_at_the_end_of_the_system_backing() {
    let _guard = serial();
    for engine in [true, false] {
        let (mut manager, mut bridge, mut fences, file) = setup();
        let mut req = request(3 * PAGE, DOMAIN_VRAM | DOMAIN_GTT, 0);
        req.alignment = 16 * PAGE;
        let (id, _) = manager.create(&mut bridge, &mut fences, file, &req).unwrap();
        bridge.engine = engine;
        let last = (req.size - 1) as usize;
        let start = manager.bo_ref(id).unwrap().placement().offset as usize;
        bridge.vram[start + last] = 0xa5;
        manager.evict_for_suspend(&mut bridge, &mut fences).unwrap();
        manager.move_to(&mut bridge, &mut fences, id, Domain::Vram).unwrap();
        let start = manager.bo_ref(id).unwrap().placement().offset as usize;
        assert_eq!(bridge.vram[start + last], 0xa5);
        let pin = manager.pin_for_job(&manager.bo_ref(id).unwrap()).unwrap();
        assert_eq!(manager.backup_pinned(&mut bridge, &mut fences).unwrap(), 1);
        bridge.vram[start + last] = 0;
        assert_eq!(manager.restore_pinned(&mut bridge, &mut fences).unwrap(), 1);
        assert_eq!(bridge.vram[start + last], 0xa5);
        manager.unpin_job(&mut bridge, &mut fences, pin);
        manager.file_close(&mut bridge, &mut fences, file);
    }
}

#[test]
fn hibernation_saves_pinned_vram_and_writes_it_back() {
    use slate_xtx::memory::suspend::SUSPEND_RAM_MARGIN;

    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let (pinned, _) = manager.create(&mut bridge, &mut fences, file, &request(MIB, DOMAIN_VRAM, 0)).unwrap();
    let pin = manager.pin_for_job(&manager.bo_ref(pinned).unwrap()).unwrap();
    let offset = manager.bo_ref(pinned).unwrap().placement().offset as usize;
    bridge.vram[offset] = 0x3c;
    bridge.vram[offset + MIB as usize - 1] = 0xc3;

    assert_eq!(manager.plan_hibernate(MIB + SUSPEND_RAM_MARGIN - 1), Err(Error::OutOfMemory));
    assert_eq!(manager.plan_hibernate(1 << 40).unwrap().pinned_bytes, MIB);

    assert_eq!(manager.backup_pinned(&mut bridge, &mut fences).unwrap(), 1);
    assert_eq!(manager.backup_pinned(&mut bridge, &mut fences).unwrap(), 0, "already saved");

    // Restore from the image: VRAM came back empty, the copy refills the same place.
    bridge.vram.iter_mut().for_each(|byte| *byte = 0);
    assert_eq!(manager.restore_pinned(&mut bridge, &mut fences).unwrap(), 1);
    assert_eq!((bridge.vram[offset], bridge.vram[offset + MIB as usize - 1]), (0x3c, 0xc3));
    assert_eq!(manager.bo_ref(pinned).unwrap().placement().offset as usize, offset);

    // Thaw drops the copies without touching VRAM.
    manager.backup_pinned(&mut bridge, &mut fences).unwrap();
    assert_eq!(manager.drop_pinned_backups(), 1);
    assert_eq!(manager.restore_pinned(&mut bridge, &mut fences).unwrap(), 0);

    manager.unpin_job(&mut bridge, &mut fences, pin);
    manager.file_close(&mut bridge, &mut fences, file);
}

// ---- VM faults (MM07)

#[test]
fn fault_cache_resolves_the_vm_and_rate_limits_reports() {
    use slate_xtx::memory::vm_fault::{FAULT_REPORT_BURST, FAULT_REPORT_INTERVAL_MS};

    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let root = manager.vm(file).unwrap().root_physical;
    assert_eq!(manager.find_vm_by_root(root), Some(file));

    let mut reported = 0;
    for _ in 0..100 {
        reported += manager.record_fault(file, 0x1000, 0x3, 0, 50).unwrap() as u32;
    }
    assert_eq!(reported, FAULT_REPORT_BURST, "a fault storm is reported a bounded number of times");
    assert!(manager.record_fault(file, 0x2000, 0x5, 0, 50 + FAULT_REPORT_INTERVAL_MS).unwrap());

    let fault = manager.last_fault(file).unwrap();
    assert_eq!((fault.address, fault.status, fault.count), (0x2000, 0x5, 101));

    manager.file_close(&mut bridge, &mut fences, file);
    assert_eq!(manager.find_vm_by_root(root), None);
}

// ---- dma-buf (MM09)

#[test]
fn peer_export_pins_visible_vram_in_place_and_lists_bar_runs() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let (id, _) = manager.create(&mut bridge, &mut fences, file, &request(4 * PAGE, DOMAIN_VRAM, 0)).unwrap();
    let offset = manager.bo_ref(id).unwrap().placement().offset;

    assert_eq!(manager.export_vram_run(id, 0), Err(Error::InvalidArgument), "only pinned buffers export");
    manager.pin_for_peer_export(&mut bridge, &mut fences, id).unwrap();
    assert_eq!(manager.bo_ref(id).unwrap().placement().domain, Domain::Vram, "a peer reads it through the BAR");
    assert_eq!(manager.export_vram_run(id, 0), Ok(Some((offset, 4))));
    assert_eq!(manager.export_vram_run(id, 3), Ok(Some((offset + 3 * PAGE, 1))));
    assert_eq!(manager.move_to(&mut bridge, &mut fences, id, Domain::Gtt), Err(Error::Busy));
    manager.unpin_export(id);

    // An importer without P2P gets the GTT pages instead.
    manager.pin_for_export(&mut bridge, &mut fences, id).unwrap();
    assert_eq!(manager.export_vram_run(id, 0), Ok(None));
    manager.unpin_export(id);

    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn export_pins_in_gtt_and_import_adopts_a_fixed_gtt_buffer() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let (id, _) = manager.create(&mut bridge, &mut fences, file, &request(2 * PAGE, DOMAIN_VRAM, 0)).unwrap();

    assert_eq!(manager.export_pages(id), Err(Error::InvalidArgument), "only pinned GTT buffers have an sg table");
    manager.pin_for_export(&mut bridge, &mut fences, id).unwrap();
    assert_eq!(manager.bo_ref(id).unwrap().placement().domain, Domain::Gtt);
    let pages = manager.export_pages(id).unwrap();
    assert_eq!(bridge.pages[&pages].bytes.len() as u64, 2 * PAGE);

    // While exported it cannot move back to VRAM.
    assert_eq!(manager.move_to(&mut bridge, &mut fences, id, Domain::Vram), Err(Error::Busy));
    manager.unpin_export(id);
    manager.move_to(&mut bridge, &mut fences, id, Domain::Vram).unwrap();

    let gem = bridge.gem_create(4 * PAGE, 0).unwrap();
    let foreign = bridge.pages_alloc(4, true).unwrap();
    let imported = manager.import(&mut bridge, gem, foreign, 4 * PAGE).unwrap();
    let bo = manager.bo_ref(imported).unwrap();
    assert_eq!((bo.placement().domain, bo.allowed_domains()), (Domain::Gtt, DOMAIN_GTT));
    assert_eq!(manager.set_placement(imported, DOMAIN_VRAM as u64), Err(Error::InvalidArgument));
    assert!(manager.mmap_offset(&mut bridge, imported).is_ok(), "mmap of an import is forwarded to its exporter");
    assert_eq!(manager.export_pages(imported), Err(Error::InvalidArgument));
    assert_eq!(manager.gtt().used_pages(), 4);

    manager.gem_released(&mut bridge, &mut fences, imported);
    manager.reap(&mut bridge, &mut fences);
    assert_eq!(manager.gtt().used_pages(), 0);

    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn userptr_pages_are_replaced_and_every_mapping_rewritten() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let gem = bridge.gem_create(2 * PAGE, 0).unwrap();
    let first = bridge.pages_alloc(2, true).unwrap();
    let id = manager.import(&mut bridge, gem, first, 2 * PAGE).unwrap();
    let va = 0x1_0000_0000;
    manager.kfd_map(&mut bridge, &mut fences, file, id, va, VM_PAGE_READABLE | VM_PAGE_WRITEABLE).unwrap();
    let root = manager.vm(file).unwrap().root_physical;
    assert_eq!(bridge.walk(root, (va >> 12) + 1).unwrap() & PTE_ADDR_MASK, bridge.bus_address(first, 1));

    // HMM faulted the range again: the new pages take the PTEs, the old ones go back.
    let second = bridge.pages_alloc(2, true).unwrap();
    manager.kfd_replace_pages(&mut bridge, &mut fences, id, Some(second)).unwrap();
    assert_eq!(bridge.walk(root, (va >> 12) + 1).unwrap() & PTE_ADDR_MASK, bridge.bus_address(second, 1));
    assert!(RELEASED.lock().unwrap().contains(&(OwnerKind::SystemPages, first)));
    assert_eq!(manager.gtt().used_pages(), 2);

    // The range is gone: no pages, invalid PTEs, nothing charged; a later fault refills it.
    manager.kfd_replace_pages(&mut bridge, &mut fences, id, None).unwrap();
    assert_eq!(bridge.walk(root, va >> 12).unwrap_or(0) & PTE_VALID, 0);
    assert_eq!(manager.gtt().used_pages(), 0);
    let third = bridge.pages_alloc(2, true).unwrap();
    manager.kfd_replace_pages(&mut bridge, &mut fences, id, Some(third)).unwrap();
    assert_eq!(bridge.walk(root, va >> 12).unwrap() & PTE_ADDR_MASK, bridge.bus_address(third, 0));
    assert_eq!(manager.gtt().used_pages(), 2);

    // Only imports are replaced; the pages offered are given back.
    let (own, _) = manager.create(&mut bridge, &mut fences, file, &request(2 * PAGE, DOMAIN_GTT, 0)).unwrap();
    let offered = bridge.pages_alloc(2, true).unwrap();
    assert_eq!(manager.kfd_replace_pages(&mut bridge, &mut fences, own, Some(offered)).err(), Some(Error::InvalidArgument));
    assert!(RELEASED.lock().unwrap().contains(&(OwnerKind::SystemPages, offered)));

    manager.kfd_unmap(&mut bridge, &mut fences, file, id, va).unwrap();
    manager.gem_released(&mut bridge, &mut fences, id);
    manager.reap(&mut bridge, &mut fences);
    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn userptr_replace_defers_old_page_release_and_unbinds_gart() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let gem = bridge.gem_create(PAGE, 0).unwrap();
    let first = bridge.pages_alloc(1, true).unwrap();
    let id = manager.import(&mut bridge, gem, first, PAGE).unwrap();
    let va = 0x2_0000_0000;
    manager.kfd_map(&mut bridge, &mut fences, file, id, va, VM_PAGE_READABLE | VM_PAGE_WRITEABLE).unwrap();

    // Bind into GART like a KFD queue write-pointer buffer.
    let first_mc = manager.kfd_wptr_address(&mut bridge, &mut fences, id).unwrap();
    assert_ne!(first_mc, 0);

    // Replace pages: PTEs must already point to the new pages, GART must be unbound,
    // and old pages must stay live until the caller drops the returned guard (post-TLB flush).
    RELEASED.lock().unwrap().clear();
    let second = bridge.pages_alloc(1, true).unwrap();
    let old = manager.kfd_replace_pages(&mut bridge, &mut fences, id, Some(second)).unwrap();
    assert!(old.is_some());
    let root = manager.vm(file).unwrap().root_physical;
    assert_eq!(bridge.walk(root, va >> 12).unwrap() & PTE_ADDR_MASK, bridge.bus_address(second, 0));
    assert!(
        !RELEASED.lock().unwrap().contains(&(OwnerKind::SystemPages, first)),
        "old userptr pages must not be unmapped before the caller flushes GPU TLBs"
    );
    drop(old);
    assert!(RELEASED.lock().unwrap().contains(&(OwnerKind::SystemPages, first)));

    // Subsequent queue restore rebinds the fresh pages into GART cleanly.
    let second_mc = manager.kfd_wptr_address(&mut bridge, &mut fences, id).unwrap();
    assert_ne!(second_mc, 0);

    manager.kfd_unmap(&mut bridge, &mut fences, file, id, va).unwrap();
    manager.gem_released(&mut bridge, &mut fences, id);
    manager.reap(&mut bridge, &mut fences);
    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn preemptible_buffers_stay_out_of_the_gtt_budget() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let (id, _) =
        manager.create(&mut bridge, &mut fences, file, &request(4 * PAGE, DOMAIN_GTT, create::PREEMPTIBLE)).unwrap();

    assert_eq!(manager.bo_ref(id).unwrap().placement().domain, Domain::Gtt);
    assert_eq!(manager.gtt().used_pages(), 0);

    manager.move_to(&mut bridge, &mut fences, id, Domain::Vram).unwrap();
    manager.move_to(&mut bridge, &mut fences, id, Domain::Gtt).unwrap();
    assert_eq!(manager.gtt().used_pages(), 0);

    // Preemptible KFD USERPTR/SVM imports also stay out of the GTT budget across HMM replacements.
    let gem = bridge.gem_create(3 * PAGE, 0).unwrap();
    let first = bridge.pages_alloc(3, true).unwrap();
    let uptr = manager.import_with_flags(&mut bridge, gem, first, 3 * PAGE, create::PREEMPTIBLE).unwrap();
    assert_eq!(manager.gtt().used_pages(), 0);
    let second = bridge.pages_alloc(3, true).unwrap();
    manager.kfd_replace_pages(&mut bridge, &mut fences, uptr, Some(second)).unwrap();
    assert_eq!(manager.gtt().used_pages(), 0);
    manager.kfd_replace_pages(&mut bridge, &mut fences, uptr, None).unwrap();
    assert_eq!(manager.gtt().used_pages(), 0);
    let third = bridge.pages_alloc(3, true).unwrap();
    manager.kfd_replace_pages(&mut bridge, &mut fences, uptr, Some(third)).unwrap();
    assert_eq!(manager.gtt().used_pages(), 0);
    manager.gem_released(&mut bridge, &mut fences, uptr);
    manager.reap(&mut bridge, &mut fences);
    assert_eq!(manager.gtt().used_pages(), 0);

    manager.file_close(&mut bridge, &mut fences, file);
}

// ---- on-chip pools (MM03)

#[test]
fn gds_gws_and_oa_buffers_take_ranges_of_their_pools() {
    use slate_xtx::memory::bo::{DOMAIN_GWS, DOMAIN_OA};
    use slate_xtx::memory::onchip::{OnChip, GWS_UNITS};

    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();

    let mut argument = [0u8; gem::GEM_CREATE_BYTES];
    argument[0..8].copy_from_slice(&10u64.to_le_bytes());
    argument[16..24].copy_from_slice(&(DOMAIN_GDS as u64).to_le_bytes());
    gem_ioctl(&mut manager, &mut bridge, &mut fences, file, AmdgpuIoctl::GemCreate, &mut argument).unwrap();
    let handle = u32::from_le_bytes(argument[0..4].try_into().unwrap());
    let gds = manager.lookup(&mut bridge, file, handle).unwrap();

    // 10 bytes round up to 12; size and offset are units << PAGE_SHIFT, as amdgpu_bo_size.
    assert_eq!(gds.size(), 12 * PAGE);
    assert_eq!(gds.placement().domain, Domain::OnChip(OnChip::Gds));
    assert_eq!(gds.gpu_address(), Some(0));
    assert_ne!(gds.flags() & create::NO_CPU_ACCESS, 0);

    let (first, _) = manager.create_onchip(&mut bridge, file, OnChip::Gws, 40, 0, 0).unwrap();
    assert_eq!(
        manager.create_onchip(&mut bridge, file, OnChip::Gws, (GWS_UNITS - 39) as u64, 0, 0).err(),
        Some(Error::OutOfMemory)
    );
    let (oa, _) = manager.create_onchip(&mut bridge, file, OnChip::Oa, 4, 4, 0).unwrap();
    assert_eq!(manager.bo_ref(oa).unwrap().placement().domain.bit(), DOMAIN_OA);
    assert_eq!(manager.bo_ref(first).unwrap().allowed_domains(), DOMAIN_GWS);

    manager.gem_released(&mut bridge, &mut fences, first);
    assert!(manager.create_onchip(&mut bridge, file, OnChip::Gws, GWS_UNITS as u64, 0, 0).is_ok());

    manager.file_close(&mut bridge, &mut fences, file);
}

// ---- copy engine hook (CS08)

#[test]
fn with_a_copy_engine_clears_and_moves_run_on_it_and_vram_needs_no_visibility() {
    let _guard = serial();
    let mut manager = slate_xtx::memory::manager::MemoryManager::new(parts(64, 256), &{
        let mut config = config(&RESERVED);
        config.visible_bytes = 16 * MIB;
        config
    })
    .unwrap();
    let mut bridge = ModelBridge::new();
    bridge.engine = true;
    let mut fences = ModelFences::default();
    let file = manager.file_open(&mut bridge, DRM_FILE).unwrap();

    bridge.vram.iter_mut().for_each(|byte| *byte = 0xee);
    let (id, _) =
        manager.create(&mut bridge, &mut fences, file, &request(8 * PAGE, DOMAIN_VRAM | DOMAIN_GTT, 0)).unwrap();
    let offset = manager.bo_ref(id).unwrap().placement().offset;

    assert!(offset >= 16 * MIB, "top-down placement may use invisible VRAM now: {offset:#x}");
    assert!(bridge.vram[offset as usize..(offset + 8 * PAGE) as usize].iter().all(|byte| *byte == 0));
    let mut pending = Vec::new();
    manager.for_each_fence(id, |fence, write| pending.push((fence.ring(), write))).unwrap();
    assert_eq!(pending, vec![(ENGINE_RING, true)], "users of the buffer wait for the clear");

    bridge.vram[offset as usize + 5] = 0x42;
    manager.move_to(&mut bridge, &mut fences, id, Domain::Gtt).unwrap();
    let pages = bridge.pages.keys().copied().max().unwrap();
    assert_eq!(bridge.pages[&pages].bytes[5], 0x42);
    assert_eq!(manager.gtt().gart_free_pages(), GART_PAGES - manager.gtt().transfer_pages(), "the copy window closed");

    manager.move_to(&mut bridge, &mut fences, id, Domain::Vram).unwrap();
    let offset = manager.bo_ref(id).unwrap().placement().offset as usize;
    assert_eq!(bridge.vram[offset + 5], 0x42);

    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn promotion_after_eviction_copies_without_a_redundant_clear() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let size = 16 * MIB;
    for _ in 0..3 {
        manager.create(&mut bridge, &mut fences, file, &request(size, DOMAIN_VRAM, 0)).unwrap();
    }
    let (id, _) = manager.create(&mut bridge, &mut fences, file, &request(size, DOMAIN_GTT, 0)).unwrap();
    let pages = *bridge.pages.keys().max().unwrap();
    bridge.pages.get_mut(&pages).unwrap().bytes[9] = 0xa5;
    bridge.engine = true;
    manager.move_to(&mut bridge, &mut fences, id, Domain::Vram).unwrap();
    assert_eq!(manager.evictions(), 1);
    let offset = manager.bo_ref(id).unwrap().placement().offset as usize;
    assert_eq!(bridge.vram[offset + 9], 0xa5);
    assert_eq!(bridge.engine_fills, 0, "the incoming copy overwrites the whole destination");

    manager.create(&mut bridge, &mut fences, file, &request(size, DOMAIN_VRAM, 0)).unwrap();
    assert_eq!(bridge.engine_fills, 1, "a fresh allocation after eviction still needs its clear");
    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn engine_moves_a_buffer_larger_than_the_gart() {
    let _guard = serial();
    let mut manager = manager();
    let mut bridge = ModelBridge::new();
    bridge.engine = true;
    let mut fences = ModelFences::default();
    let file = manager.file_open(&mut bridge, DRM_FILE).unwrap();
    let gart_free = manager.gtt().gart_free_pages();
    let size = 3 * GART_PAGES * PAGE;

    // Three times the model GART: the copy goes through the transfer window in pieces.
    let (id, _) = manager.create(&mut bridge, &mut fences, file, &request(size, DOMAIN_VRAM | DOMAIN_GTT, 0)).unwrap();
    let marks = [5, size / 2 + 7, size - 3];
    let offset = manager.bo_ref(id).unwrap().placement().offset;
    for (index, mark) in marks.iter().enumerate() {
        bridge.vram[(offset + mark) as usize] = 0x40 + index as u8;
    }

    manager.move_to(&mut bridge, &mut fences, id, Domain::Gtt).unwrap();
    let pages = bridge.pages.keys().copied().max().unwrap();
    for (index, mark) in marks.iter().enumerate() {
        assert_eq!(bridge.pages[&pages].bytes[*mark as usize], 0x40 + index as u8);
    }
    assert_eq!(manager.gtt().gart_free_pages(), gart_free, "the move took no GART space");

    manager.move_to(&mut bridge, &mut fences, id, Domain::Vram).unwrap();
    let offset = manager.bo_ref(id).unwrap().placement().offset;
    for (index, mark) in marks.iter().enumerate() {
        assert_eq!(bridge.vram[(offset + mark) as usize], 0x40 + index as u8);
    }

    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn visible_pressure_moves_buffers_without_cpu_access_to_invisible_vram() {
    let _guard = serial();
    let mut manager = slate_xtx::memory::manager::MemoryManager::new(parts(64, 256), &{
        let mut config = config(&RESERVED);
        config.visible_bytes = 16 * MIB;
        config
    })
    .unwrap();
    let mut bridge = ModelBridge::new();
    let mut fences = ModelFences::default();
    let file = manager.file_open(&mut bridge, DRM_FILE).unwrap();

    // Without an engine everything lands in visible VRAM.
    let (victim, _) = manager.create(&mut bridge, &mut fences, file, &request(12 * MIB, DOMAIN_VRAM, 0)).unwrap();
    let old = manager.bo_ref(victim).unwrap().placement().offset as usize;
    bridge.vram[old + 3] = 0x99;

    bridge.engine = true;
    let (cpu, _) = manager
        .create(&mut bridge, &mut fences, file, &request(8 * MIB, DOMAIN_VRAM, create::CPU_ACCESS_REQUIRED))
        .unwrap();

    let moved = manager.bo_ref(victim).unwrap().placement();
    assert_eq!(moved.domain, Domain::Vram, "it stayed in VRAM");
    assert!(moved.offset >= 16 * MIB, "in the invisible part");
    assert_eq!(bridge.vram[moved.offset as usize + 3], 0x99);
    assert!(manager.bo_ref(cpu).unwrap().placement().offset < 16 * MIB);
    assert_eq!(manager.evictions(), 1);

    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn cpu_page_table_updates_keep_sdma_available_for_buffers() {
    let _guard = serial();
    let mut manager = manager();
    let mut bridge = ModelBridge::new();
    let mut fences = ModelFences::default();
    bridge.engine = true;
    let file = manager.file_open(&mut bridge, DRM_FILE).unwrap();
    assert_eq!(bridge.engine_jobs, 0, "the root uses CPU writes even with SDMA ready");

    let (ib, _) = manager.create(&mut bridge, &mut fences, file, &request(PAGE, DOMAIN_GTT, 0)).unwrap();
    let va = sign_extend(0x8001_0001_0000);
    let normalized_va = check_va_range(va, PAGE, MAX_PFN).unwrap();
    let mapping = VaRequest {
        operation: VaOperation::Map,
        bo: Some(ib),
        va: normalized_va,
        offset: 0,
        size: PAGE,
        flags: VM_PAGE_READABLE | VM_PAGE_WRITEABLE | VM_PAGE_EXECUTABLE | VM_MTYPE_UC,
    };
    let before_flushes = bridge.hdp_flushes;
    manager.gem_va(&mut bridge, &mut fences, file, &mapping).unwrap();
    assert!(bridge.hdp_flushes > before_flushes);
    assert_eq!(bridge.engine_jobs, 0, "the command buffer mapping also uses CPU writes");
    assert_eq!(manager.check_vm_entries(&mut bridge, file, va), Ok(true));
    let pte = bridge.walk(manager.vm(file).unwrap().root_physical, normalized_va >> 12).unwrap();
    let required = PTE_VALID | PTE_SYSTEM | PTE_EXECUTABLE;
    assert_eq!(pte & required, required);

    let _ = manager.create(&mut bridge, &mut fences, file, &request(PAGE, DOMAIN_VRAM, 0)).unwrap();
    assert_eq!(bridge.engine_jobs, 1, "ordinary VRAM clears still use SDMA");
    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn aligned_2mib_vram_runs_use_huge_directory_entries_and_split_on_partial_unmap() {
    use slate_xtx::memory::pte::PDE_PTE;

    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let (bo, _) = manager.create(&mut bridge, &mut fences, file, &request(4 * MIB, DOMAIN_VRAM, 0)).unwrap();
    let base = manager.bo_ref(bo).unwrap().placement().offset;
    assert_eq!(base % (2 * MIB), 0, "the buddy hands out 2 MiB blocks aligned");
    let tables = manager.vm(file).unwrap().page_tables;

    let va = 0x400_0000;
    map(&mut manager, &mut bridge, &mut fences, file, bo, (va, 0, 4 * MIB)).unwrap();
    assert_eq!(manager.vm(file).unwrap().page_tables, tables, "two PDB0 entries, no page table");

    let root = manager.vm(file).unwrap().root_physical;
    for page in [0u64, 1, 511, 512, 1023] {
        let pte = bridge.walk(root, (va >> 12) + page).unwrap();
        assert_eq!(pte & PTE_ADDR_MASK, VRAM_BASE_OFFSET + base + page * PAGE);
        assert_eq!(pte & PDE_PTE, PDE_PTE);
        assert_ne!(pte & PTE_VALID, 0);
    }

    // Unmapping one 4 KiB page splits that 2 MiB into a table with the rest intact.
    let unmap = VaRequest { operation: VaOperation::Clear, bo: None, va: va + PAGE, offset: 0, size: PAGE, flags: 0 };
    manager.gem_va(&mut bridge, &mut fences, file, &unmap).unwrap();
    assert_eq!(manager.vm(file).unwrap().page_tables, tables + 1);
    assert_eq!(bridge.walk(root, (va >> 12) + 1), Some(0));
    let kept = bridge.walk(root, va >> 12).unwrap();
    assert_eq!((kept & PTE_ADDR_MASK, kept & PDE_PTE), (VRAM_BASE_OFFSET + base, 0));
    let kept = bridge.walk(root, (va >> 12) + 511).unwrap();
    assert_eq!(kept & PTE_ADDR_MASK, VRAM_BASE_OFFSET + base + 511 * PAGE);
    assert_eq!(bridge.walk(root, (va >> 12) + 600).unwrap() & PDE_PTE, PDE_PTE, "the other 2 MiB stays huge");

    for page in [0, 2, 511, 512, 1023] {
        assert_eq!(manager.check_vm_entries(&mut bridge, file, va + page * PAGE), Ok(true), "page {page}");
    }

    // The rebuild after VRAM loss writes the huge entry again.
    bridge.vram.iter_mut().for_each(|byte| *byte = 0);
    manager.rebuild_page_tables(&mut bridge).unwrap();
    assert_eq!(bridge.walk(root, (va >> 12) + 600).unwrap() & PTE_ADDR_MASK, VRAM_BASE_OFFSET + base + 600 * PAGE);

    manager.file_close(&mut bridge, &mut fences, file);
}

// ---- VRAM allocation clears (MM01)

#[test]
fn vram_release_leaves_no_clear_in_flight_on_reused_pages() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    bridge.engine = true;

    let (first, handle) = manager.create(&mut bridge, &mut fences, file, &request(2 * MIB, DOMAIN_VRAM, 0)).unwrap();
    let offset = manager.bo_ref(first).unwrap().placement().offset;
    bridge.vram[offset as usize + 9] = 0x5a;

    // The create-time clear has finished; the buffer is idle when its handle goes.
    fences.completed.insert(ENGINE_RING, bridge.engine_jobs);
    let before_release = bridge.engine_jobs;
    let raw = bridge.drop_handle(DRM_FILE, handle).unwrap();
    manager.gem_released(&mut bridge, &mut fences, BoId::from_raw(raw).unwrap());
    assert_eq!(bridge.engine_jobs, before_release, "no late write to freed memory");

    let (second, _) = manager.create(&mut bridge, &mut fences, file, &request(2 * MIB, DOMAIN_VRAM, 0)).unwrap();
    assert_eq!(manager.bo_ref(second).unwrap().placement().offset, offset);
    assert_eq!(bridge.vram[offset as usize + 9], 0, "the new allocation is cleared");
    assert_eq!(bridge.engine_jobs, before_release + 1);

    let mut pending = Vec::new();
    manager.for_each_fence(second, |fence, write| pending.push((fence.ring(), fence.seqno(), write))).unwrap();
    assert_eq!(pending, vec![(ENGINE_RING, bridge.engine_jobs, true)]);

    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn failed_gem_creation_keeps_vram_until_the_clear_finishes() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let used = manager.vram().used_pages();
    bridge.engine = true;
    bridge.fail_gem = true;
    let create = request(PAGE, DOMAIN_VRAM | DOMAIN_GTT, 0);
    assert_eq!(manager.create(&mut bridge, &mut fences, file, &create), Err(Error::OutOfMemory));
    assert_eq!(bridge.engine_fills, 1);
    let clear = bridge.engine_jobs;
    assert_eq!(manager.vram().used_pages(), used + 1, "the GPU can still write this page");
    assert_eq!(manager.reap(&mut bridge, &mut fences), 0);

    bridge.fail_gem = false;
    let (id, _) = manager.create(&mut bridge, &mut fences, file, &create).unwrap();
    assert_eq!(manager.bo_ref(id).unwrap().placement().domain, Domain::Vram);
    assert_eq!(manager.vram().used_pages(), used + 2, "a new client needs a different page");
    fences.completed.insert(ENGINE_RING, clear);
    assert_eq!(manager.reap(&mut bridge, &mut fences), 1);
    assert_eq!(manager.vram().used_pages(), used + 1);
}

// ---- PTE fragments (MM06)

#[test]
fn contiguous_vram_mappings_carry_fragment_bits() {
    use slate_xtx::memory::vm_update::fragment_of;

    assert_eq!(fragment_of(0x200, 0x200, 0x400), 9, "a 2 MiB aligned run is one fragment");
    assert_eq!(fragment_of(0x201, 0x201, 0x400), 0, "an odd start begins with 4 KiB pieces");
    assert_eq!(fragment_of(0x202, 0x201, 0x400), 1);
    assert_eq!(fragment_of(0x3ff, 0x201, 0x400), 8, "growing pieces reach a 1 MiB one at 0x300");
    assert_eq!(fragment_of(0x3ff, 0x200, 0x3ff), 0, "a short end ends with 4 KiB pieces");

    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let (bo, _) = manager.create(&mut bridge, &mut fences, file, &request(2 * MIB, DOMAIN_VRAM, 0)).unwrap();
    assert!(manager.bo_ref(bo).unwrap().placement().contiguous);

    let va = 0x40_0000;
    map(&mut manager, &mut bridge, &mut fences, file, bo, (va, 0, 2 * MIB)).unwrap();
    let root = manager.vm(file).unwrap().root_physical;
    for page in [0u64, 100, 511] {
        let pte = bridge.walk(root, (va >> 12) + page).unwrap();
        assert_eq!((pte >> PTE_FRAG_SHIFT) & PTE_FRAG_MASK, 9);
    }

    // Physically contiguous aligned GTT pages carry big-page fragment bits; scattered
    // non-contiguous GTT pages keep fragment 0.
    let (gtt_contig, _) = manager.create(&mut bridge, &mut fences, file, &request(64 * PAGE, DOMAIN_GTT, 0)).unwrap();
    map(&mut manager, &mut bridge, &mut fences, file, gtt_contig, (0x100_0000, 0, 64 * PAGE)).unwrap();
    for page in [0u64, 31, 32, 63] {
        let pte = bridge.walk(root, (0x100_0000 >> 12) + page).unwrap();
        assert_eq!((pte >> PTE_FRAG_SHIFT) & PTE_FRAG_MASK, 6, "contiguous 256 KiB GTT page {page}");
    }

    bridge.scatter_pages = true;
    let (gtt_scat, _) = manager.create(&mut bridge, &mut fences, file, &request(64 * PAGE, DOMAIN_GTT, 0)).unwrap();
    bridge.scatter_pages = false;
    map(&mut manager, &mut bridge, &mut fences, file, gtt_scat, (0x120_0000, 0, 64 * PAGE)).unwrap();
    let pte = bridge.walk(root, 0x120_0000 >> 12).unwrap();
    assert_eq!((pte >> PTE_FRAG_SHIFT) & PTE_FRAG_MASK, 0, "scattered GTT pages stay 4 KiB");

    manager.file_close(&mut bridge, &mut fences, file);
}

// ---- creation flags (MM05)

#[test]
fn every_settable_flag_is_accepted_and_kept_and_others_rejected_as_upstream() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();

    for flag in [
        create::CPU_ACCESS_REQUIRED,
        create::NO_CPU_ACCESS,
        create::CPU_GTT_USWC,
        create::VRAM_CLEARED,
        create::VM_ALWAYS_VALID,
        create::EXPLICIT_SYNC,
        create::VRAM_WIPE_ON_RELEASE,
        create::GFX12_DCC,
        create::DISCARDABLE,
        create::COHERENT,
        create::UNCACHED,
        create::EXT_COHERENT,
    ] {
        let mut argument = [0u8; gem::GEM_CREATE_BYTES];
        argument[0..8].copy_from_slice(&PAGE.to_le_bytes());
        argument[16..24].copy_from_slice(&((DOMAIN_VRAM | DOMAIN_GTT) as u64).to_le_bytes());
        argument[24..32].copy_from_slice(&flag.to_le_bytes());
        gem_ioctl(&mut manager, &mut bridge, &mut fences, file, AmdgpuIoctl::GemCreate, &mut argument).unwrap();

        let handle = u32::from_le_bytes(argument[0..4].try_into().unwrap());
        let bo = manager.lookup(&mut bridge, file, handle).unwrap();
        assert_ne!(bo.flags() & flag, 0, "flag {flag:#x} is kept");
    }

    // Not settable from userspace: PREEMPTIBLE, VRAM_CONTIGUOUS (kernel-only upstream too) and unknown bits.
    for flag in [create::PREEMPTIBLE, create::VRAM_CONTIGUOUS, 1 << 30] {
        let mut argument = [0u8; gem::GEM_CREATE_BYTES];
        argument[0..8].copy_from_slice(&PAGE.to_le_bytes());
        argument[16..24].copy_from_slice(&(DOMAIN_VRAM as u64).to_le_bytes());
        argument[24..32].copy_from_slice(&flag.to_le_bytes());
        assert_eq!(
            gem_ioctl(&mut manager, &mut bridge, &mut fences, file, AmdgpuIoctl::GemCreate, &mut argument),
            Err(Error::InvalidArgument)
        );
    }

    // CONTIGUOUS (kernel path) is one run.
    let (run, _) = manager
        .create(&mut bridge, &mut fences, file, &request(3 * MIB, DOMAIN_VRAM, create::VRAM_CONTIGUOUS))
        .unwrap();
    assert!(manager.bo_ref(run).unwrap().placement().contiguous);

    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn cpu_access_required_keeps_buffers_in_visible_vram_when_the_rest_may_leave_it() {
    let _guard = serial();
    let mut manager = slate_xtx::memory::manager::MemoryManager::new(parts(64, 256), &{
        let mut config = config(&RESERVED);
        config.visible_bytes = 16 * MIB;
        config
    })
    .unwrap();
    let mut bridge = ModelBridge::new();
    bridge.engine = true;
    let mut fences = ModelFences::default();
    let file = manager.file_open(&mut bridge, DRM_FILE).unwrap();

    let (cpu, _) = manager
        .create(&mut bridge, &mut fences, file, &request(MIB, DOMAIN_VRAM, create::CPU_ACCESS_REQUIRED))
        .unwrap();
    let (other, _) = manager.create(&mut bridge, &mut fences, file, &request(MIB, DOMAIN_VRAM, 0)).unwrap();
    assert!(manager.bo_ref(cpu).unwrap().placement().offset + MIB <= 16 * MIB);
    assert!(manager.bo_ref(other).unwrap().placement().offset >= 16 * MIB);

    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn evicted_vm_always_valid_buffers_come_back_at_the_next_cs() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let size = 18 * MIB;

    let (per_vm, _) =
        manager.create(&mut bridge, &mut fences, file, &request(size, DOMAIN_VRAM, create::VM_ALWAYS_VALID)).unwrap();
    let (_, _) = manager.create(&mut bridge, &mut fences, file, &request(size, DOMAIN_VRAM, 0)).unwrap();
    let (_, _) = manager.create(&mut bridge, &mut fences, file, &request(size, DOMAIN_VRAM, 0)).unwrap();
    assert_eq!(manager.bo_ref(per_vm).unwrap().placement().domain, Domain::Gtt, "the oldest buffer was evicted");
    assert_eq!(manager.vm(file).unwrap().always_valid_evicted, 1);

    // Make room, then the CS-time validation moves it back to VRAM.
    let (last, last_handle) = manager.create(&mut bridge, &mut fences, file, &request(PAGE, DOMAIN_GTT, 0)).unwrap();
    let _ = (last, last_handle);
    let victims: Vec<BoId> = (0..64u32)
        .filter_map(|slot| manager.live_id(slot as usize))
        .filter(|id| *id != per_vm && manager.bo_ref(*id).unwrap().placement().domain == Domain::Vram)
        .collect();
    for id in victims {
        manager.move_to(&mut bridge, &mut fences, id, Domain::Gtt).unwrap();
    }

    manager.validate_vm(&mut bridge, &mut fences, file).unwrap();
    assert_eq!(manager.bo_ref(per_vm).unwrap().placement().domain, Domain::Vram);
    assert_eq!(manager.vm(file).unwrap().always_valid_evicted, 0);

    manager.file_close(&mut bridge, &mut fences, file);
}

// ---- doorbell buffers (MM03)

#[test]
fn doorbell_buffers_take_bar_pages_after_the_kernel_ones() {
    use slate_xtx::memory::bo::DOMAIN_DOORBELL;
    use slate_xtx::memory::doorbell::{DOORBELL_PAGE_BYTES, KERNEL_DOORBELL_PAGES};

    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();

    let mut argument = [0u8; gem::GEM_CREATE_BYTES];
    argument[0..8].copy_from_slice(&(2 * PAGE).to_le_bytes());
    argument[16..24].copy_from_slice(&(DOMAIN_DOORBELL as u64).to_le_bytes());
    gem_ioctl(&mut manager, &mut bridge, &mut fences, file, AmdgpuIoctl::GemCreate, &mut argument).unwrap();
    let handle = u32::from_le_bytes(argument[0..4].try_into().unwrap());
    let bo = manager.lookup(&mut bridge, file, handle).unwrap();

    assert_eq!(bo.placement().domain, Domain::Doorbell);
    assert_eq!(bo.placement().offset, 4 * PAGE, "exclude rings, paging, MES and KFD kernel pages");
    assert_eq!(bo.placement().offset, KERNEL_DOORBELL_PAGES * DOORBELL_PAGE_BYTES, "kernel doorbells stay first");
    assert!(manager.mmap_offset(&mut bridge, bo.id).is_ok(), "userspace maps its doorbells");
    assert_eq!(
        manager.fault(&mut bridge, &mut fences, bo.id, 1).unwrap(),
        FaultTarget::Doorbell { bar_offset: bo.placement().offset + PAGE }
    );

    map(&mut manager, &mut bridge, &mut fences, file, bo.id, (0x40_0000, 0, 2 * PAGE)).unwrap();
    let root = manager.vm(file).unwrap().root_physical;
    let pte = bridge.walk(root, (0x40_0000 >> 12) + 1).unwrap();
    assert_eq!(pte & PTE_ADDR_MASK, DOORBELL_BUS + bo.placement().offset + PAGE);
    assert_eq!(pte & (PTE_SYSTEM | PTE_SNOOPED | PTE_VALID), PTE_SYSTEM | PTE_VALID, "system, uncached");

    manager.file_close(&mut bridge, &mut fences, file);
}

// ---- KFD SVM migration (M15 KF11)

#[test]
fn svm_vram_clears_before_publishing_sparse_pages() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    bridge.engine = true;
    bridge.vram.fill(0x57);
    let waits = fences.waits;
    let bo = manager.kfd_create_svm_vram(&mut bridge, &mut fences, file, 3 * PAGE).unwrap();
    assert!(fences.waits > waits);
    let mut vram = [0; 3];
    manager.kfd_vram_pages(bo, 0, &mut vram).unwrap();
    for page in vram {
        let start = (page * PAGE) as usize;
        assert!(bridge.vram[start..start + PAGE as usize].iter().all(|byte| *byte == 0));
    }
    manager.free_kernel_page(&mut bridge, &mut fences, bo);
    fences.hung.push(ENGINE_RING);
    assert_eq!(manager.kfd_create_svm_vram(&mut bridge, &mut fences, file, PAGE), Err(Error::TimedOut));
}

#[test]
fn svm_vram_buffers_take_copies_and_map_in_parts() {
    use slate_xtx::memory::bridge::SystemPages;

    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    bridge.engine = true;
    let pages = 3;

    // A pinned VRAM buffer that never falls back to GTT.
    let bo = manager.kfd_create_svm_vram(&mut bridge, &mut fences, file, pages * PAGE - 100).unwrap();
    assert_eq!(manager.bo_ref(bo).unwrap().placement().domain, Domain::Vram);
    assert_eq!(manager.bo_ref(bo).unwrap().size(), pages * PAGE);
    let mut vram = [0u64; 3];
    manager.kfd_vram_pages(bo, 0, &mut vram).unwrap();
    let mut tail = [0u64; 1];
    manager.kfd_vram_pages(bo, 2, &mut tail).unwrap();
    assert_eq!(tail[0], vram[2]);
    assert!(manager.kfd_vram_pages(bo, 3, &mut tail).is_err());

    // System pages to VRAM and back, through the copy engine.
    let source = SystemPages::alloc(&mut bridge, pages, true).unwrap();
    for page in 0..pages {
        bridge.pages_write(source.handle(), page * PAGE, &[0x40 + page as u8; 16]).unwrap();
    }
    let jobs = bridge.engine_jobs;
    manager.kfd_copy_vram_pages(&mut bridge, &mut fences, &vram, &source, true).unwrap();
    assert!(bridge.engine_jobs > jobs);
    for (page, vram_page) in vram.iter().enumerate() {
        assert_eq!(bridge.vram[(*vram_page * PAGE) as usize], 0x40 + page as u8);
    }
    let target = SystemPages::alloc(&mut bridge, pages, true).unwrap();
    manager.kfd_copy_vram_pages(&mut bridge, &mut fences, &vram, &target, false).unwrap();
    let mut byte = [0u8; 1];
    bridge.pages_read(target.handle(), 2 * PAGE, &mut byte).unwrap();
    assert_eq!(byte[0], 0x42);
    assert_eq!(manager.kfd_copy_vram_pages(&mut bridge, &mut fences, &vram[..2], &target, false), Err(Error::NoDevice));

    // A range maps its own part of the buffer.
    let va = 0x40_0000;
    let flags = VM_PAGE_READABLE | VM_PAGE_WRITEABLE;
    manager.kfd_map_range(&mut bridge, &mut fences, file, bo, va, PAGE, 2 * PAGE, flags).unwrap();
    assert!(manager
        .kfd_map_range(&mut bridge, &mut fences, file, bo, va + 8 * PAGE, 2 * PAGE, 2 * PAGE, flags)
        .is_err());
    manager.kfd_unmap_range(&mut bridge, &mut fences, file, bo, va, PAGE, 2 * PAGE).unwrap();

    drop(source);
    drop(target);
    manager.free_kernel_page(&mut bridge, &mut fences, bo);
    assert!(manager.bo_ref(bo).is_err());
}

#[test]
fn cs_maps_the_user_fence_once_and_applies_the_byte_offset() {
    use slate_xtx::submit::cs::{prepare_buffers, BoSource, CsParsed, Prepared};

    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let (id, handle) = manager.create(&mut bridge, &mut fences, file, &request(PAGE, DOMAIN_GTT, 0)).unwrap();
    let bo = manager.bo_ref(id).unwrap();
    assert_eq!(bo.gpu_address(), None);
    let free = manager.gtt().gart_free_pages();
    let mut entries = [ReserveEntry { bo, usage: Usage::Write }];
    let mut prepared = Prepared::default();
    let mut first = None;
    for offset in [32, 4088] {
        let parsed = CsParsed { user_fence: Some((handle, offset)), ..CsParsed::default() };
        let reservation = prepare_buffers(
            &mut manager,
            &mut bridge,
            &mut fences,
            file,
            &parsed,
            BoSource::None,
            &mut entries,
            &mut prepared,
        )
        .unwrap();
        manager.release(reservation);
        // One GART page, wherever the GART placed it, plus the byte offset.
        let address = prepared.uf_address.unwrap();
        assert_eq!((address - GART_START) % PAGE, u64::from(offset));
        assert!(address < GART_START + GART_PAGES * PAGE);
        assert_eq!(*first.get_or_insert(address - u64::from(offset)), address - u64::from(offset), "mapped once");
        assert_eq!(manager.gtt().gart_free_pages(), free - 1);
    }
    // GMC clears all entries, but the GEM handle and its MC address survive.
    // A second alloc_gart would reuse the existing range without writing it.
    let base = first.unwrap();
    let table = GART_TABLE_OFFSET + (base - GART_START) / PAGE * 8;
    let entry = bridge.read64(table);
    assert_ne!(entry, DUMMY_PAGE);
    for _ in 0..2 {
        bridge.vram_fill64(table, DUMMY_PAGE, 1).unwrap();
        manager.rebuild_after_vram_loss(&mut bridge).unwrap();
        assert_eq!(bridge.read64(table), entry, "restore the user fence on wake");
        assert_eq!(manager.alloc_gart(&mut bridge, id).unwrap(), base);
        assert_eq!(manager.gtt().gart_free_pages(), free - 1);
    }
    manager.file_close(&mut bridge, &mut fences, file);
    let released = bridge.drop_handle(DRM_FILE, handle).unwrap();
    manager.gem_released(&mut bridge, &mut fences, BoId::from_raw(released).unwrap());
    assert_eq!(manager.gtt().gart_free_pages(), free);
    drop(manager);
    assert_no_live_owners();
}

#[test]
fn sleep_snapshot_waits_for_writers_and_abort_discards_old_pixels() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let (bo, _) = manager.create(&mut bridge, &mut fences, file, &request(PAGE, DOMAIN_VRAM, 0)).unwrap();
    let pin = manager.pin_for_job(&manager.bo_ref(bo).unwrap()).unwrap();
    let offset = manager.bo_ref(bo).unwrap().placement().offset as usize;
    let entries = [ReserveEntry { bo: manager.bo_ref(bo).unwrap(), usage: Usage::Write }];
    let reservation = manager.reserve(&entries).unwrap();
    manager.attach_fence(&mut fences, &reservation, &entries, file, &FenceRef::new(2, 7)).unwrap();
    manager.release(reservation);
    fences.hung.push(2);
    assert_eq!(manager.backup_pinned(&mut bridge, &mut fences), Err(Error::TimedOut));
    assert_eq!(manager.drop_pinned_backups(), 0);
    fences.hung.clear();
    for value in [11, 22, 33] {
        bridge.vram[offset] = value;
        assert_eq!(manager.backup_pinned(&mut bridge, &mut fences).unwrap(), 1);
        if value == 11 {
            assert_eq!(manager.drop_pinned_backups(), 1);
            continue;
        }
        bridge.vram[offset] = 0;
        manager.rebuild_after_vram_loss(&mut bridge).unwrap();
        assert_eq!(manager.restore_pinned(&mut bridge, &mut fences).unwrap(), 1);
        assert_eq!(bridge.vram[offset], value);
        assert_eq!(manager.drop_pinned_backups(), 0);
    }
    manager.unpin_job(&mut bridge, &mut fences, pin);
    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn explicit_sync_and_unlisted_vm_buffers_still_depend_on_kernel_initialization() {
    use slate_xtx::submit::cs::{prepare_resolved_buffers, CsParsed, Prepared};
    let _guard = serial();
    for flags in [create::EXPLICIT_SYNC, create::VM_ALWAYS_VALID, create::VM_ALWAYS_VALID | create::EXPLICIT_SYNC] {
        let (mut manager, mut bridge, mut fences, file) = setup();
        bridge.engine = true;
        let (id, _) = manager.create(&mut bridge, &mut fences, file, &request(PAGE, DOMAIN_VRAM, flags)).unwrap();
        let clear = FenceRef::new(ENGINE_RING, bridge.engine_jobs);
        map(&mut manager, &mut bridge, &mut fences, file, id, (0x40_0000, 0, PAGE)).unwrap();
        let list = [ReserveEntry { bo: manager.bo_ref(id).unwrap(), usage: Usage::Read }];
        let entries = if flags & create::VM_ALWAYS_VALID != 0 { &[][..] } else { &list[..] };
        let mut prepared = Prepared::default();
        let reservation = prepare_resolved_buffers(
            &mut manager, &mut bridge, &mut fences, file, &CsParsed::default(), entries, &mut prepared,
        ).unwrap();
        manager.release(reservation);
        assert!(prepared.implicit.contains(&Some(clear)), "missing kernel clear for flags {flags:#x}");
        assert_eq!(fences.waits, 0, "the scheduler can enforce this without blocking the caller");
        manager.file_close(&mut bridge, &mut fences, file);
    }
}

#[test]
fn unsuccessful_cpu_fault_must_retain_the_clear_fence() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    bridge.engine = true;
    let (id, _) = manager.create(&mut bridge, &mut fences, file, &request(PAGE, DOMAIN_VRAM, 0)).unwrap();
    fences.hung.push(ENGINE_RING);
    for _ in 0..2 {
        assert_eq!(manager.fault(&mut bridge, &mut fences, id, 0), Err(Error::TimedOut));
    }
    fences.hung.clear();
    assert!(manager.fault(&mut bridge, &mut fences, id, 0).is_ok());
    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn failing_vm_fence_wait_cannot_partially_publish_a_new_job() {
    let _guard = serial();
    let (mut mm, mut bridge, mut fences, file) = setup();
    let (id, _) = mm.create(&mut bridge, &mut fences, file, &request(PAGE, DOMAIN_GTT, 0)).unwrap();
    let empty = mm.reserve(&[]).unwrap();
    for timeline in 1..=4 {
        mm.attach_fence(&mut fences, &empty, &[], file, &FenceRef::new(timeline, 1)).unwrap();
        fences.hung.push(timeline);
    }
    mm.release(empty);
    let entries = [ReserveEntry { bo: mm.bo_ref(id).unwrap(), usage: Usage::Write }];
    let reservation = mm.reserve(&entries).unwrap();
    let new_job = FenceRef::new(5, 1);
    let result = mm.attach_fence(&mut fences, &reservation, &entries, file, &new_job);
    assert_eq!(result, Err(Error::TimedOut));
    let mut seen = Vec::new();
    mm.for_each_fence(id, |f, _| seen.push(*f)).unwrap();
    assert!(seen.is_empty(), "failed submission left a buffer fence {seen:?}");
    mm.release(reservation);
    fences.hung.clear();
    mm.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn gang_reserves_vm_and_buffer_slots_before_publication() {
    use slate_xtx::submit::cs;
    let _guard = serial();
    let (mut mm, mut bridge, mut fences, file) = setup();
    let (id, _) = mm.create(&mut bridge, &mut fences, file, &request(PAGE, DOMAIN_GTT, 0)).unwrap();
    let entries = [ReserveEntry { bo: mm.bo_ref(id).unwrap(), usage: Usage::Write }];
    let reservation = mm.reserve(&entries).unwrap();
    for timeline in 1..=4 {
        mm.attach_fence(&mut fences, &reservation, &entries, file, &FenceRef::new(timeline, 1)).unwrap();
    }
    let mut plan = Box::new(cs::Plan::default());
    plan.gang_size = 2;
    plan.gang[0] = Some((0, 0));
    plan.gang[1] = Some((4, 1));
    assert_eq!(
        cs::reserve_submit::<_, ModelFences>(&mut mm, None, &reservation, &entries, file, &plan),
        Err(Error::Again)
    );
    assert_eq!(fences.waits, 0);
    // Timeline 1 will be replaced in order. Only an unrelated timeline needs to retire.
    fences.hung.push(1);
    cs::reserve_submit(&mut mm, Some(&mut fences), &reservation, &entries, file, &plan).unwrap();
    assert_eq!(fences.waits, 1);
    let reader = FenceRef::new(1, 2);
    let writer = FenceRef::new(5, 1);
    cs::publish_fence(&mut mm, &entries, file, &reader, Usage::Read).unwrap();
    cs::publish_fence(&mut mm, &entries, file, &writer, Usage::Write).unwrap();
    let mut seen = Vec::new();
    mm.for_each_fence(id, |f, write| seen.push((*f, write))).unwrap();
    assert!(seen.contains(&(reader, true)), "must preserve earlier writes");
    assert!(seen.contains(&(writer, true)));
    let mut vm = Vec::new();
    mm.vm(file).unwrap().fences.for_each(|f, _| vm.push(*f));
    assert!(vm.contains(&reader) && vm.contains(&writer));
    mm.release(reservation);
    fences.hung.clear();
    mm.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn completed_buffer_fences_do_not_exhaust_submit_dependencies() {
    use slate_xtx::submit::cs::{prepare_resolved_buffers, CsParsed, Prepared, MAX_PLAN_DEPS};
    let _guard = serial();
    let (mut mm, mut bridge, mut fences, file) = setup();
    let mut entries = Vec::new();
    for timeline in 1..=MAX_PLAN_DEPS as u32 + 1 {
        let (id, _) = mm.create(&mut bridge, &mut fences, file, &request(PAGE, DOMAIN_GTT, 0)).unwrap();
        let one = [ReserveEntry { bo: mm.bo_ref(id).unwrap(), usage: Usage::Write }];
        let reservation = mm.reserve(&one).unwrap();
        mm.attach_fence(&mut fences, &reservation, &one, file, &FenceRef::new(timeline, 1)).unwrap();
        mm.release(reservation);
        if timeline <= MAX_PLAN_DEPS as u32 {
            fences.completed.insert(timeline, 1);
        }
        entries.extend(one);
    }
    let mut prepared = Prepared::default();
    let reservation = prepare_resolved_buffers(
        &mut mm,
        &mut bridge,
        &mut fences,
        file,
        &CsParsed::default(),
        &entries,
        &mut prepared,
    )
    .unwrap();
    assert!(prepared.implicit.contains(&Some(FenceRef::new(MAX_PLAN_DEPS as u32 + 1, 1))));
    mm.release(reservation);

    // Simulate a second set of counters with all timelines still live.
    fences.completed.clear();
    assert!(matches!(
        prepare_resolved_buffers(
            &mut mm,
            &mut bridge,
            &mut fences,
            file,
            &CsParsed::default(),
            &entries,
            &mut prepared,
        ),
        Err(Error::Busy)
    ));
    // If the incoming fence alone has finished, keep all 32 pending ones.
    fences.completed.insert(MAX_PLAN_DEPS as u32 + 1, 1);
    let reservation = prepare_resolved_buffers(
        &mut mm,
        &mut bridge,
        &mut fences,
        file,
        &CsParsed::default(),
        &entries,
        &mut prepared,
    )
    .unwrap();
    for timeline in 1..=MAX_PLAN_DEPS as u32 {
        assert!(prepared.implicit.contains(&Some(FenceRef::new(timeline, 1))));
    }
    mm.release(reservation);
    mm.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn va_map_bumps_tlb_sequence_and_small_cpu_access_vram_clears_synchronously() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    bridge.engine = true;
    bridge.vram.fill(0xa5);

    let req = CreateRequest {
        size: 16 * PAGE,
        alignment: 0,
        domains: DOMAIN_VRAM,
        flags: create::CPU_ACCESS_REQUIRED | create::CPU_GTT_USWC | create::VRAM_CLEARED | create::EXPLICIT_SYNC,
    };
    let (id, _) = manager.create(&mut bridge, &mut fences, file, &req).unwrap();
    assert_eq!(bridge.engine_fills, 0, "small visible CPU-access VRAM buffers clear synchronously");
    let offset = manager.bo_ref(id).unwrap().placement().offset as usize;
    assert_eq!(&bridge.vram[offset..offset + 16], &[0u8; 16]);

    let seq_before = manager.vm(file).unwrap().tlb_sequence;
    let va = VaRequest {
        operation: VaOperation::Map,
        bo: Some(id),
        va: 0x8001_0000_0000,
        offset: 0,
        size: 16 * PAGE,
        flags: VM_PAGE_READABLE | VM_PAGE_WRITEABLE,
    };
    manager.gem_va(&mut bridge, &mut fences, file, &va).unwrap();
    assert!(manager.vm(file).unwrap().tlb_sequence > seq_before, "va_map must bump vm.tlb_sequence");
    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn pte_fragments_respect_physical_alignment_and_cap_at_2mib() {
    use slate_xtx::ip::gmc11::VM_BLOCK_SIZE;
    use slate_xtx::memory::vm_update::fragment_of_aligned;

    // 4 MiB-aligned VA + 4 MiB-aligned physical is still capped at 2 MiB (fragment 9).
    assert_eq!(fragment_of_aligned(0x400, 0x400, 0x400, 0x800, VM_BLOCK_SIZE), 9);
    // 2 MiB-aligned VA with only 4 KiB-aligned physical (odd page) must get fragment 0.
    assert_eq!(fragment_of_aligned(0x200, 0x201, 0x200, 0x400, VM_BLOCK_SIZE), 0);
    // 2 MiB-aligned VA with 8 KiB-aligned physical (bit 1 set) must cap at fragment 1.
    assert_eq!(fragment_of_aligned(0x200, 0x202, 0x200, 0x400, VM_BLOCK_SIZE), 1);
    // 2 MiB-aligned VA with 64 KiB-aligned physical (bit 4 set) must cap at fragment 4.
    assert_eq!(fragment_of_aligned(0x200, 0x210, 0x200, 0x400, VM_BLOCK_SIZE), 4);
}

#[test]
fn multiple_always_valid_async_clears_preserve_all_timelines_and_16mib_cpu_slab_clears_sync() {
    use slate_xtx::submit::cs::{prepare_resolved_buffers, CsParsed, Prepared};

    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    bridge.engine = true;
    bridge.vram.fill(0xcc);

    // 1. A 16 MiB visible CPU-accessible command/descriptor slab clears synchronously via BAR 0.
    let slab_req = CreateRequest {
        size: 16 * MIB,
        alignment: 0,
        domains: DOMAIN_VRAM,
        flags: create::CPU_ACCESS_REQUIRED | create::CPU_GTT_USWC | create::VRAM_CLEARED | create::VM_ALWAYS_VALID,
    };
    let (slab, _) = manager.create(&mut bridge, &mut fences, file, &slab_req).unwrap();
    assert_eq!(bridge.engine_fills, 0, "16 MiB visible CPU_ACCESS_REQUIRED slab must clear synchronously");
    let slab_off = manager.bo_ref(slab).unwrap().placement().offset as usize;
    assert_eq!(&bridge.vram[slab_off..slab_off + 64], &[0u8; 64]);
    manager.gem_released(&mut bridge, &mut fences, slab);
    manager.reap(&mut bridge, &mut fences);

    // 2. Multiple unlisted VM_ALWAYS_VALID async clears across timelines must preserve all fences.
    let gpu_av = CreateRequest {
        size: PAGE,
        alignment: 0,
        domains: DOMAIN_VRAM,
        flags: create::VRAM_CLEARED | create::VM_ALWAYS_VALID | create::EXPLICIT_SYNC,
    };
    bridge.engine_ring_override = Some(ENGINE_RING);
    let (_av1, _) = manager.create(&mut bridge, &mut fences, file, &gpu_av).unwrap();
    let clear1 = FenceRef::new(ENGINE_RING, bridge.engine_jobs);

    bridge.engine_ring_override = Some(ENGINE_RING + 1);
    let (_av2, _) = manager.create(&mut bridge, &mut fences, file, &gpu_av).unwrap();
    let clear2 = FenceRef::new(ENGINE_RING + 1, bridge.engine_jobs);

    let mut prepared = Prepared::default();
    let reservation = prepare_resolved_buffers(
        &mut manager,
        &mut bridge,
        &mut fences,
        file,
        &CsParsed::default(),
        &[],
        &mut prepared,
    )
    .unwrap();
    manager.release(reservation);

    assert!(prepared.implicit.contains(&Some(clear1)), "first VM_ALWAYS_VALID clear fence must not be overwritten");
    assert!(prepared.implicit.contains(&Some(clear2)), "second VM_ALWAYS_VALID clear fence must be tracked");
    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn last_resort_oom_victim_spares_desktop_and_probes_but_selects_ram_hog() {
    let _guard = serial();
    let mut cfg = config(&RESERVED);
    cfg.gtt_limit_bytes = 512 * MIB;
    let mut manager = slate_xtx::memory::manager::MemoryManager::new(parts(64, 256), &cfg).unwrap();
    let mut bridge = ModelBridge::new();
    let mut fences = ModelFences::default();

    let desktop = manager.file_open(&mut bridge, DRM_FILE).unwrap();
    manager.attach_client(desktop, 1000).unwrap();
    manager.register_desktop(desktop).unwrap();

    let app = manager.file_open(&mut bridge, DRM_FILE + 1).unwrap();
    manager.attach_client(app, 4242).unwrap();

    // 1. Oversized single-buffer capability probe on idle GPU must NOT terminate the client.
    assert_eq!(manager.last_resort_oom_victim(app, 2048 * MIB, 8192 * MIB), None);
    // 2. Failure with plenty of RAM/GTT remaining and 0 resident bytes must NOT terminate.
    assert_eq!(manager.last_resort_oom_victim(app, 16 * MIB, 8192 * MIB), None);

    // 3. Once the non-desktop app holds >= 256 MiB and RAM/GTT cannot fit the next buffer, select it.
    let (_bo, _) = manager.create(&mut bridge, &mut fences, app, &request(300 * MIB, DOMAIN_GTT, 0)).unwrap();
    assert_eq!(manager.last_resort_oom_victim(app, 256 * MIB, 128 * MIB), Some(4242));

    // 4. Desktop client alone is NEVER selected even under critical RAM shortage.
    let (_dbo, _) = manager.create(&mut bridge, &mut fences, desktop, &request(16 * MIB, DOMAIN_VRAM, 0)).unwrap();
    manager.file_close(&mut bridge, &mut fences, app);
    manager.reap(&mut bridge, &mut fences);
    assert_eq!(manager.last_resort_oom_victim(desktop, 16 * MIB, 32 * MIB), None);

    manager.file_close(&mut bridge, &mut fences, desktop);
}

#[test]
fn wipe_on_release_uses_copy_engine_holds_vram_until_signaled_and_drains_before_evict() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    bridge.engine = true;

    let free_before = manager.vram().free_pages();
    let wipe_req = CreateRequest { size: 4 * MIB, alignment: 0, domains: DOMAIN_VRAM, flags: create::VRAM_WIPE_ON_RELEASE };
    let (id, handle) = manager.create(&mut bridge, &mut fences, file, &wipe_req).unwrap();
    let offset = manager.bo_ref(id).unwrap().placement().offset;
    let raw = bridge.drop_handle(DRM_FILE, handle).unwrap();
    let bo_id = BoId::from_raw(raw).unwrap();

    // Releasing must queue an async SDMA fill (not a CPU BAR 0 wipe) and keep the VRAM
    // owned until the wipe fence signals so no allocator reuses pages mid-wipe.
    let fills_before = bridge.engine_fills;
    manager.gem_released(&mut bridge, &mut fences, bo_id);
    assert!(bridge.engine_fills > fills_before, "VRAM_WIPE_ON_RELEASE must wipe via copy engine when ready");
    assert!(manager.has_reap_pending());
    assert_eq!(bridge.read64(offset), POISON);
    assert!(
        manager.vram().free_pages() < free_before,
        "VRAM must stay owned until the async wipe fence signals"
    );

    // Reap while the wipe fence is still unsignaled must keep the extents reserved.
    let wipe_fence = FenceRef::new(ENGINE_RING, bridge.engine_jobs);
    assert_eq!(manager.reap(&mut bridge, &mut fences), 0);
    assert!(manager.has_reap_pending());
    assert!(manager.vram().free_pages() < free_before);

    // Signaling the wipe fence allows reap to return all VRAM cleanly.
    fences.completed.insert(wipe_fence.ring(), wipe_fence.seqno());
    assert_eq!(manager.reap(&mut bridge, &mut fences), 1);
    assert!(!manager.has_reap_pending());
    assert_eq!(manager.vram().free_pages(), free_before);

    // When VRAM is full of pending wipes (including buffers still finishing their initial
    // VRAM_CLEARED fence), a new VRAM allocation drains and reaps them instead of failing
    // OutOfMemory or evicting live buffers.
    let mut big = Vec::new();
    for _ in 0..10 {
        if let Ok((b, h)) =
            manager.create(&mut bridge, &mut fences, file, &request(4 * MIB, DOMAIN_VRAM, create::VRAM_WIPE_ON_RELEASE))
        {
            big.push((b, h));
        }
    }
    assert!(!big.is_empty());
    let (keep_live, _) = big.remove(0);
    for (_, h) in big {
        let raw = bridge.drop_handle(DRM_FILE, h).unwrap();
        manager.gem_released(&mut bridge, &mut fences, BoId::from_raw(raw).unwrap());
    }
    assert!(manager.has_reap_pending());
    let (_fresh, _) = manager.create(&mut bridge, &mut fences, file, &request(8 * MIB, DOMAIN_VRAM, 0)).unwrap();
    assert_eq!(manager.bo_ref(keep_live).unwrap().placement().domain, Domain::Vram);

    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn split_huge_flushes_hdp_before_exposing_page_table_pde() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let (bo, _) = manager.create(&mut bridge, &mut fences, file, &request(4 * MIB, DOMAIN_VRAM, 0)).unwrap();
    map(&mut manager, &mut bridge, &mut fences, file, bo, (2 * MIB, 0, 4 * MIB)).unwrap();
    assert_eq!(manager.vm(file).unwrap().page_tables, 0, "4 MiB aligned VRAM map must use 2 MiB huge PDEs");

    // Clearing one 4 KiB page inside a 2 MiB huge entry splits it: the new page table
    // must be flushed out of HDP before the parent PDE is rewritten, and again at commit.
    let flushes_before = bridge.hdp_flushes;
    let clear = VaRequest {
        operation: VaOperation::Clear,
        bo: None,
        va: 2 * MIB,
        offset: 0,
        size: PAGE,
        flags: 0,
    };
    manager.gem_va(&mut bridge, &mut fences, file, &clear).unwrap();
    assert_eq!(manager.vm(file).unwrap().page_tables, 1, "partial clear must split the 2 MiB huge PDE");
    assert!(
        bridge.hdp_flushes >= flushes_before + 2,
        "split_huge must flush HDP before writing the parent PDE and at commit (got {} flushes)",
        bridge.hdp_flushes - flushes_before
    );

    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn contiguous_gtt_uses_2mib_huge_entries_256k_fragments_and_splits_cleanly() {
    use slate_xtx::memory::pte::{PDE_PTE, PTE_SYSTEM};

    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();

    // Match Navi 31's GFX11 attribute ring geometry: 2 MiB aligned, 2 MiB + 256 KiB.
    let size = 2 * MIB + 64 * PAGE;
    let mut req = request(size, DOMAIN_GTT, create::NO_CPU_ACCESS | create::DISCARDABLE);
    req.alignment = 2 * MIB;
    let (bo, _) = manager.create(&mut bridge, &mut fences, file, &req).unwrap();
    assert_eq!(bridge.contiguous_allocs, 1, "64 KiB+ aligned GTT allocation must request contiguous pages");

    let va = 0x400_0000;
    let tables = manager.vm(file).unwrap().page_tables;
    map(&mut manager, &mut bridge, &mut fences, file, bo, (va, 0, size)).unwrap();
    assert_eq!(manager.vm(file).unwrap().page_tables, tables + 1, "2 MiB PDE_PTE + one leaf table for 256 KiB tail");

    let root = manager.vm(file).unwrap().root_physical;
    for page in [0u64, 1, 511] {
        let pte = bridge.walk(root, (va >> 12) + page).unwrap();
        assert_eq!(pte & PDE_PTE, PDE_PTE, "first 2 MiB of contiguous GTT uses PDE_PTE");
        assert_ne!(pte & PTE_SYSTEM, 0);
        assert_eq!((pte >> PTE_FRAG_SHIFT) & PTE_FRAG_MASK, 9);
    }
    for page in [512u64, 543, 544, 575] {
        let pte = bridge.walk(root, (va >> 12) + page).unwrap();
        assert_eq!(pte & PDE_PTE, 0, "256 KiB tail uses leaf PTEs");
        assert_ne!(pte & PTE_SYSTEM, 0);
        assert_eq!((pte >> PTE_FRAG_SHIFT) & PTE_FRAG_MASK, 6, "256 KiB tail carries fragment=6 across batches");
    }
    for page in [0, 511, 512, 575] {
        assert_eq!(manager.check_vm_entries(&mut bridge, file, va + page * PAGE), Ok(true), "page {page}");
    }

    // Partial clear inside the 2 MiB huge GTT entry splits it and recomputes fragments.
    let clear = VaRequest { operation: VaOperation::Clear, bo: None, va: va + PAGE, offset: 0, size: PAGE, flags: 0 };
    manager.gem_va(&mut bridge, &mut fences, file, &clear).unwrap();
    assert_eq!(manager.vm(file).unwrap().page_tables, tables + 2);
    assert_eq!(bridge.walk(root, (va >> 12) + 1), Some(0));
    let kept0 = bridge.walk(root, va >> 12).unwrap();
    assert_eq!(kept0 & PDE_PTE, 0);
    assert_eq!((kept0 >> PTE_FRAG_SHIFT) & PTE_FRAG_MASK, 0, "single surviving page before cut has fragment 0");
    let kept256 = bridge.walk(root, (va >> 12) + 256).unwrap();
    assert_eq!((kept256 >> PTE_FRAG_SHIFT) & PTE_FRAG_MASK, 8, "upper 1 MiB surviving piece keeps fragment 8");

    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn o1_reserve_vm_protects_unlisted_always_valid_bos_during_validation_and_releases_after() {
    use slate_xtx::memory::manager::ReserveEntry;

    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file_a) = setup();
    let file_b = manager.file_open(&mut bridge, DRM_FILE + 1).unwrap();
    let size = 18 * MIB;

    // Place file_a's unlisted VM_ALWAYS_VALID buffer at the OLDEST (head) end of the LRU,
    // followed by file_b's younger buffer filling VRAM.
    let (av_bo, _) = manager
        .create(&mut bridge, &mut fences, file_a, &request(size, DOMAIN_VRAM | DOMAIN_GTT, create::VM_ALWAYS_VALID))
        .unwrap();
    assert_eq!(manager.bo_ref(av_bo).unwrap().placement().domain, Domain::Vram);

    let (other_bo, _) =
        manager.create(&mut bridge, &mut fences, file_b, &request(size, DOMAIN_VRAM | DOMAIN_GTT, 0)).unwrap();
    assert_eq!(manager.bo_ref(other_bo).unwrap().placement().domain, Domain::Vram);

    // Promote a GTT buffer for file_a during CS validation while av_bo is unlisted and
    // protected ONLY via O(1) reserve_vm(file_a): eviction MUST spare oldest av_bo and
    // evict younger other_bo instead.
    let (need_bo, _) = manager.create(&mut bridge, &mut fences, file_a, &request(size, DOMAIN_GTT, 0)).unwrap();
    manager.set_placement(need_bo, DOMAIN_VRAM as u64).unwrap();
    let entries = [ReserveEntry { bo: manager.bo_ref(need_bo).unwrap(), usage: Usage::Write }];
    let res = manager.reserve(&entries).unwrap();
    manager.reserve_vm(file_a);
    manager.validate(&mut bridge, &mut fences, &res, &entries).unwrap();
    manager.release(res);

    assert_eq!(manager.bo_ref(need_bo).unwrap().placement().domain, Domain::Vram);
    assert_eq!(
        manager.bo_ref(av_bo).unwrap().placement().domain,
        Domain::Vram,
        "O(1) reserve_vm must spare file_a's oldest VM_ALWAYS_VALID BO"
    );
    assert_eq!(
        manager.bo_ref(other_bo).unwrap().placement().domain,
        Domain::Gtt,
        "younger non-reserved file_b BO must be evicted instead"
    );

    // After release, av_bo is oldest in LRU and no longer reserved, so file_b validating
    // a new buffer into VRAM evicts av_bo cleanly.
    let (other2, _) = manager.create(&mut bridge, &mut fences, file_b, &request(size, DOMAIN_GTT, 0)).unwrap();
    manager.set_placement(other2, DOMAIN_VRAM as u64).unwrap();
    let entries_b = [ReserveEntry { bo: manager.bo_ref(other2).unwrap(), usage: Usage::Write }];
    let res_b = manager.reserve(&entries_b).unwrap();
    manager.reserve_vm(file_b);
    manager.validate(&mut bridge, &mut fences, &res_b, &entries_b).unwrap();
    manager.release(res_b);
    assert_eq!(manager.bo_ref(other2).unwrap().placement().domain, Domain::Vram);
    assert_eq!(
        manager.bo_ref(av_bo).unwrap().placement().domain,
        Domain::Gtt,
        "after release, oldest VM_ALWAYS_VALID BO is evictable again"
    );

    manager.file_close(&mut bridge, &mut fences, file_b);
    manager.file_close(&mut bridge, &mut fences, file_a);
}

#[test]
fn consume_kernel_fence_syncs_once_and_clears_completed_sdma_fence() {
    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    bridge.engine = true;
    let (id, _handle) = manager
        .create(
            &mut bridge,
            &mut fences,
            file,
            &request(PAGE, DOMAIN_VRAM, create::NO_CPU_ACCESS | create::VRAM_CLEARED | create::EXPLICIT_SYNC),
        )
        .unwrap();

    // While the SDMA clear is still in flight, consume_kernel_fence keeps returning it.
    let clear = manager.consume_kernel_fence(id, &mut fences).unwrap().expect("async SDMA clear fence");
    assert_eq!(manager.consume_kernel_fence(id, &mut fences).unwrap(), Some(clear));

    // Once the clear signals, consume_kernel_fence returns it one last time for the
    // consuming CS's cache invalidation, then clears both kernel_fence and record.fences.
    fences.completed.insert(clear.ring(), clear.seqno());
    assert_eq!(manager.consume_kernel_fence(id, &mut fences).unwrap(), Some(clear));
    assert_eq!(manager.consume_kernel_fence(id, &mut fences).unwrap(), None);
    let mut remaining = 0usize;
    manager.for_each_fence(id, |_, _| remaining += 1).unwrap();
    assert_eq!(remaining, 0);

    manager.file_close(&mut bridge, &mut fences, file);
}

#[test]
fn deferred_reap_list_reclaims_multiple_released_bos_and_gem_closed_step_yields_again() {
    use slate_xtx::memory::fences::FenceOps;
    use slate_xtx::memory::manager::ReserveEntry;

    struct AgainFences {
        inner: ModelFences,
    }
    impl FenceOps for AgainFences {
        fn is_signaled(&mut self, fence: &FenceRef) -> bool {
            self.inner.is_signaled(fence)
        }
        fn wait(&mut self, fence: &FenceRef, _timeout_ms: u64) -> Result<(), Error> {
            if self.inner.is_signaled(fence) {
                Ok(())
            } else {
                Err(Error::Again)
            }
        }
    }

    let _guard = serial();
    let (mut manager, mut bridge, mut fences, file) = setup();
    let (a, _) = manager.create(&mut bridge, &mut fences, file, &request(PAGE, DOMAIN_VRAM, 0)).unwrap();
    let (b, _) = manager.create(&mut bridge, &mut fences, file, &request(PAGE, DOMAIN_VRAM, 0)).unwrap();
    let (c, _) = manager.create(&mut bridge, &mut fences, file, &request(PAGE, DOMAIN_VRAM, 0)).unwrap();

    let fa = FenceRef::new(10, 1);
    let fb = FenceRef::new(11, 1);
    let ea = [ReserveEntry { bo: manager.bo_ref(a).unwrap(), usage: Usage::Write }];
    let ra = manager.reserve(&ea).unwrap();
    manager.attach_fence(&mut fences, &ra, &ea, file, &fa).unwrap();
    manager.release(ra);

    let eb = [ReserveEntry { bo: manager.bo_ref(b).unwrap(), usage: Usage::Write }];
    let rb = manager.reserve(&eb).unwrap();
    manager.attach_fence(&mut fences, &rb, &eb, file, &fb).unwrap();
    manager.release(rb);

    // Map c on the busy VM and verify gem_closed_step yields Err(Again) instead of blocking.
    map(&mut manager, &mut bridge, &mut fences, file, c, (0x80_0000, 0, PAGE)).unwrap();
    let mut again = AgainFences { inner: ModelFences::default() };
    assert_eq!(manager.gem_closed_step(&mut bridge, &mut again, file, c), Err(Error::Again));

    // Release a and b while busy: both enter the O(k) released list.
    manager.gem_released(&mut bridge, &mut fences, a);
    manager.gem_released(&mut bridge, &mut fences, b);
    assert!(manager.has_reap_pending());
    assert_eq!(manager.reap(&mut bridge, &mut fences), 0);

    // Signaling fa reaps only a; b stays deferred until fb signals.
    fences.completed.insert(fa.ring(), fa.seqno());
    assert_eq!(manager.reap(&mut bridge, &mut fences), 1);
    assert!(manager.has_reap_pending());
    fences.completed.insert(fb.ring(), fb.seqno());
    assert_eq!(manager.reap(&mut bridge, &mut fences), 1);
    assert!(!manager.has_reap_pending());

    // Now VM is idle so gem_closed_step succeeds without waiting.
    again.inner.completed.insert(fa.ring(), fa.seqno());
    again.inner.completed.insert(fb.ring(), fb.seqno());
    assert_eq!(manager.gem_closed_step(&mut bridge, &mut again, file, c), Ok(()));
    manager.file_close(&mut bridge, &mut fences, file);
}
