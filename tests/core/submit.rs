//! Module: tests::core::submit
//! Purpose: unit tests for submission without hardware: fence sequences, the scheduler's
//! tables, contexts and their ioctl, BO lists, CS chunk parsing and fence waits.
//! Created: 2026-12-09
//! Architecture: doubles for ObjectBridge, UserBridge and SyncBridge keep state in
//! thread-local maps; jobs that need rings run in tests/core/device.rs on the GPU model.

use std::cell::RefCell;
use std::collections::HashMap;

use slate_xtx::error::Error;
use slate_xtx::memory::bridge::UserBridge;
use slate_xtx::owners::objects::{CallbackFn, ObjectBridge};
use slate_xtx::owners::{BridgeObject, OwnerKind, ReleaseFn};
use slate_xtx::submit::bo_list::{self, BoListEntry, BoLists, ListHeader};
use slate_xtx::submit::cs::{self, CsBuffers, CsDep, CsIb, CsParsed, Prepared};
use slate_xtx::submit::ctx::{self, Caller, ContextManager, NoPstate};
use slate_xtx::submit::fence::{seq_passed, FenceRef};
use slate_xtx::submit::sched::{Dependency, Priority, Scheduler};
use slate_xtx::submit::sync::{FenceHold, PostDep, SyncBridge};

thread_local! {
    /// Fences by handle: None while pending, Some(error) once signalled.
    static FENCES: RefCell<HashMap<u64, Option<i32>>> = RefCell::new(HashMap::new());
    static RELEASED: RefCell<Vec<(OwnerKind, u64)>> = const { RefCell::new(Vec::new()) };
}

const FENCE_BASE: u64 = 0x1000;

fn release(kind: OwnerKind, handle: u64) {
    RELEASED.with(|released| released.borrow_mut().push((kind, handle)));
}

fn new_fence() -> u64 {
    FENCES.with(|fences| {
        let mut fences = fences.borrow_mut();
        let handle = FENCE_BASE + fences.len() as u64;
        fences.insert(handle, None);
        handle
    })
}

fn signal(handle: u64, error: i32) {
    FENCES.with(|fences| {
        if let Some(state) = fences.borrow_mut().get_mut(&handle) {
            state.get_or_insert(error);
        }
    });
}

fn state(handle: u64) -> Option<i32> {
    FENCES.with(|fences| fences.borrow().get(&handle).copied().flatten())
}

struct Objects {
    contexts: u64,
}

impl ObjectBridge for Objects {
    fn request_firmware(&mut self, _name: &[u8]) -> Result<(u64, u64), Error> {
        Err(Error::NoDevice)
    }
    fn copy_firmware(&mut self, _handle: u64, _offset: u64, _destination: &mut [u8]) -> Result<(), Error> {
        Err(Error::NoDevice)
    }
    fn alloc_dma_buffer(&mut self, _size: u64) -> Result<(u64, u64), Error> {
        Err(Error::NoDevice)
    }
    fn write_dma_buffer(&mut self, _handle: u64, _offset: u64, _source: &[u8]) -> Result<(), Error> {
        Err(Error::NoDevice)
    }
    fn read_dma_buffer(&mut self, _handle: u64, _offset: u64, _destination: &mut [u8]) -> Result<(), Error> {
        Err(Error::NoDevice)
    }
    fn alloc_dma_page(&mut self) -> Result<(u64, u64), Error> {
        Err(Error::NoDevice)
    }
    fn alloc_irq_vectors(&mut self, _minimum: u32, _maximum: u32) -> Result<(u64, u32), Error> {
        Err(Error::NoDevice)
    }
    fn request_irq(&mut self, _vectors: u64, _index: u32, _callback: CallbackFn, _context: u64) -> Result<u64, Error> {
        Err(Error::NoDevice)
    }
    fn create_work(&mut self, _callback: CallbackFn, _context: u64) -> Result<u64, Error> {
        Err(Error::NoDevice)
    }
    fn queue_work(&mut self, _handle: u64) -> bool {
        false
    }
    fn create_timer(&mut self, _callback: CallbackFn, _context: u64) -> Result<u64, Error> {
        Err(Error::NoDevice)
    }
    fn arm_timer(&mut self, _handle: u64, _delay_ns: u64) {}
    fn cancel_timer(&mut self, _handle: u64) -> bool {
        false
    }
    fn alloc_fence_context(&mut self) -> u64 {
        self.contexts += 1;
        self.contexts
    }
    fn create_fence(&mut self, _context: u64, _seqno: u64) -> Result<u64, Error> {
        Ok(new_fence())
    }
    fn signal_fence(&mut self, handle: u64, error: i32) {
        signal(handle, error);
    }
    fn fence_signaled(&mut self, handle: u64) -> bool {
        state(handle).is_some()
    }
    fn create_buffer_object(&mut self, _drm: u64, _size: u64) -> Result<u64, Error> {
        Err(Error::NoDevice)
    }
    fn release_fn(&self) -> ReleaseFn {
        release
    }
}

/// User memory as sparse byte pages keyed by address.
#[derive(Default)]
struct User {
    reads: usize,
    memory: HashMap<u64, u8>,
}

impl User {
    fn put(&mut self, address: u64, bytes: &[u8]) {
        for (offset, byte) in bytes.iter().enumerate() {
            self.memory.insert(address + offset as u64, *byte);
        }
    }

    fn put_words(&mut self, address: u64, words: &[u32]) {
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        self.put(address, &bytes);
    }
}

impl UserBridge for User {
    fn copy_to_user(&mut self, user: u64, source: &[u8]) -> Result<(), Error> {
        self.put(user, source);
        Ok(())
    }
    fn copy_from_user(&mut self, user: u64, destination: &mut [u8]) -> Result<(), Error> {
        self.reads += 1;
        for (offset, byte) in destination.iter_mut().enumerate() {
            *byte = *self.memory.get(&(user + offset as u64)).ok_or(Error::Fault)?;
        }
        Ok(())
    }
    fn monotonic_ns(&mut self) -> u64 {
        0
    }
    fn syncobj_check(&mut self, _drm_file: u64, _handle: u32) -> Result<(), Error> {
        Ok(())
    }
    fn syncobj_wait(&mut self, _drm_file: u64, _handle: u32) -> Result<(), Error> {
        Ok(())
    }
    fn syncobj_signal(&mut self, _drm_file: u64, _handle: u32, _point: u64) -> Result<(), Error> {
        Ok(())
    }
}

/// Syncobjs as handle to fence; waits advance a fake clock.
#[derive(Default)]
struct Sync {
    syncobjs: HashMap<u32, u64>,
    stubs: HashMap<u64, ()>,
    own: HashMap<u64, (u64, u64)>,
    watches: u64,
    now: u64,
    signal_on_wait: Option<u64>,
    fail_get: bool,
    replaced: Vec<(u32, u64, u64)>,
}

impl SyncBridge for Sync {
    fn syncobj_fence(&mut self, _drm_file: u64, handle: u32, _point: u64, _flags: u32) -> Result<u64, Error> {
        self.syncobjs.get(&handle).copied().ok_or(Error::InvalidArgument)
    }
    fn syncobj_exists(&mut self, _drm_file: u64, handle: u32) -> Result<(), Error> {
        self.syncobjs.get(&handle).map(|_| ()).ok_or(Error::NoEntry)
    }
    fn syncobj_replace(&mut self, _drm_file: u64, handle: u32, fence: u64) -> Result<(), Error> {
        self.replaced.push((handle, 0, fence));
        Ok(())
    }
    fn syncobj_add_point(&mut self, _drm_file: u64, handle: u32, point: u64, fence: u64) -> Result<(), Error> {
        self.replaced.push((handle, point, fence));
        Ok(())
    }
    fn fence_get(&mut self, fence: u64) -> u64 {
        if self.fail_get { 0 } else { fence }
    }
    fn fence_stub(&mut self) -> u64 {
        let fence = new_fence();
        signal(fence, 0);
        fence
    }
    fn fence_watch(&mut self, _fence: u64, _token: u64) -> Result<u64, Error> {
        self.watches += 1;
        Ok(0x9000 + self.watches)
    }
    fn fence_wait(&mut self, fence: u64, timeout_ns: u64) -> Result<bool, Error> {
        self.now = self.now.saturating_add(timeout_ns.min(cs::WAIT_SLICE_NS));
        if self.signal_on_wait == Some(fence) {
            signal(fence, 0);
        }
        Ok(state(fence).is_some())
    }
    fn fence_signaled(&mut self, fence: u64) -> bool {
        state(fence).is_some()
    }
    fn fence_is_stub(&mut self, fence: u64) -> bool {
        self.stubs.contains_key(&fence)
    }
    fn fence_own(&mut self, fence: u64) -> Option<(u64, u64)> {
        self.own.get(&fence).copied()
    }
    fn fence_error(&mut self, fence: u64) -> i32 {
        state(fence).unwrap_or(0)
    }
    fn now_ns(&mut self) -> u64 {
        self.now
    }
    fn syncobj_create(&mut self, _drm_file: u64, _fence: u64) -> Result<u32, Error> {
        Ok(7)
    }
    fn syncobj_create_fd(&mut self, _fence: u64) -> Result<u32, Error> {
        Ok(8)
    }
    fn sync_file_fd(&mut self, _fence: u64) -> Result<u32, Error> {
        Ok(9)
    }
    fn release_fn(&self) -> ReleaseFn {
        release
    }
}

fn caller(file: u32) -> Caller {
    Caller { file, may_raise_priority: false }
}

fn ctx_arg(op: u32, flags: u32, id: u32, priority: i32) -> [u8; ctx::CTX_ARG_BYTES] {
    let mut arg = [0u8; ctx::CTX_ARG_BYTES];
    arg[0..4].copy_from_slice(&op.to_le_bytes());
    arg[4..8].copy_from_slice(&flags.to_le_bytes());
    arg[8..12].copy_from_slice(&id.to_le_bytes());
    arg[12..16].copy_from_slice(&priority.to_le_bytes());
    arg
}

fn word(arg: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(arg[offset..offset + 4].try_into().unwrap())
}

#[test]
fn sequences_compare_across_wraparound() {
    assert!(seq_passed(5, 5));
    assert!(seq_passed(6, 5));
    assert!(!seq_passed(4, 5));
    assert!(seq_passed(2, u32::MAX - 1));
    assert!(!seq_passed(u32::MAX - 1, 2));
}

#[test]
fn failed_fence_reference_is_distinct_from_finished_job() {
    let mut sched = Box::new(Scheduler::EMPTY);
    let mut objects = Objects { contexts: 0 };
    sched.init(&mut objects);
    let entity = sched.create_entity(&mut objects, Priority::Normal, 1 << 1).unwrap();
    let desc = slate_xtx::submit::ib::JobDesc::default();
    let fence = sched.push(&mut objects, entity, &desc, None, &mut [], 0).unwrap();
    let mut sync = Sync { fail_get: true, ..Sync::default() };
    assert!(matches!(cs::hold_fence(&mut sync, &sched, Some(fence)), Err(Error::NoDevice)));
    assert!(!sched.is_signaled(&fence));
    sched.kill_entity(&mut objects, entity, &mut |_| {});
    assert!(cs::hold_fence(&mut sync, &sched, Some(fence)).unwrap().is_none());
}

#[test]
fn scheduler_queues_kills_and_reuses_entities_without_losing_fences() {
    let mut sched = Box::new(Scheduler::EMPTY);
    let mut objects = Objects { contexts: 0 };
    sched.init(&mut objects);

    let entity = sched.create_entity(&mut objects, Priority::Normal, 1 << 1).unwrap();
    let desc = slate_xtx::submit::ib::JobDesc::default();
    let mut none: [Option<Dependency>; 0] = [];

    let first = sched.push(&mut objects, entity, &desc, None, &mut none, 0).unwrap();
    let second = sched.push(&mut objects, entity, &desc, None, &mut none, 0).unwrap();
    assert_eq!(second.seqno(), first.seqno() + 1);
    assert!(!sched.is_signaled(&first) && !sched.is_scheduled(&first));
    assert!(sched.seq_issued(entity, second.seqno()) && !sched.seq_issued(entity, second.seqno() + 1));
    let handle = sched.dma_fence(&first).unwrap();

    // Killing fails the queued jobs with ECANCELED and closes the entity.
    let mut finished = Vec::new();
    sched.kill_entity(&mut objects, entity, &mut |done| finished.push(done));
    assert_eq!(finished.len(), 2);
    assert!(finished.iter().all(|done| done.error == Some(Error::Canceled)));
    assert_eq!(state(handle), Some(Error::Canceled.to_errno()));
    assert_eq!(sched.push(&mut objects, entity, &desc, None, &mut none, 0), Err(Error::Canceled));
    assert!(sched.destroy_entity(entity));

    // A reused slot continues the sequence, so old fences of the slot stay signalled.
    let reused = sched.create_entity(&mut objects, Priority::High, 1 << 1).unwrap();
    assert_eq!(reused, entity);
    assert!(sched.is_signaled(&first) && sched.is_signaled(&second));
    assert_eq!(sched.next_seq(reused), second.seqno() + 1);
    assert_eq!(sched.jobs_in_use(), 0);
}

#[test]
fn scheduler_refuses_more_than_an_entity_holds_and_shutdown_fails_everything() {
    let mut sched = Box::new(Scheduler::EMPTY);
    let mut objects = Objects { contexts: 0 };
    sched.init(&mut objects);
    let entity = sched.create_entity(&mut objects, Priority::Low, 1 << 2).unwrap();
    let desc = slate_xtx::submit::ib::JobDesc::default();

    for _ in 0..slate_xtx::submit::sched::ENTITY_JOBS {
        sched.push(&mut objects, entity, &desc, None, &mut [], 0).unwrap();
    }
    assert!(!sched.can_accept(entity, 1));
    assert_eq!(sched.push(&mut objects, entity, &desc, None, &mut [], 0), Err(Error::Busy));

    // A foreign dependency's owner is dropped when its job fails.
    let foreign = new_fence();
    let other = sched.create_entity(&mut objects, Priority::Normal, 1 << 2).unwrap();
    let mut deps = [Some(Dependency::Foreign {
        fence: BridgeObject::adopt(OwnerKind::FenceReference, foreign, release),
        watch: None,
    })];
    sched.push(&mut objects, other, &desc, None, &mut deps, 0).unwrap();
    assert!(deps[0].is_none(), "the job took the dependency");

    let mut failed = 0;
    sched.shutdown(&mut objects, Error::NoDevice, &mut |done| {
        assert_eq!(done.error, Some(Error::NoDevice));
        failed += 1;
    });
    assert_eq!(failed, slate_xtx::submit::sched::ENTITY_JOBS + 1);
    assert_eq!(sched.jobs_in_use(), 0);
    assert!(RELEASED.with(|released| released.borrow().contains(&(OwnerKind::FenceReference, foreign))));
}

#[test]
fn context_ioctl_allocates_per_file_ids_checks_priority_and_reports_resets() {
    let mut mgr = Box::new(ContextManager::EMPTY);
    let mut sched = Box::new(Scheduler::EMPTY);
    let mut objects = Objects { contexts: 0 };
    sched.init(&mut objects);
    let mut done = |_| {};

    let mut arg = ctx_arg(ctx::OP_ALLOC_CTX, 0, 0, ctx::PRIORITY_NORMAL);
    ctx::ioctl(&mut mgr, &mut sched, &mut objects, &caller(1), &mut arg, &mut NoPstate, &mut done).unwrap();
    assert_eq!(word(&arg, 0), 1);
    let mut arg = ctx_arg(ctx::OP_ALLOC_CTX, 0, 0, ctx::PRIORITY_NORMAL);
    ctx::ioctl(&mut mgr, &mut sched, &mut objects, &caller(2), &mut arg, &mut NoPstate, &mut done).unwrap();
    assert_eq!(word(&arg, 0), 1, "ids are per file");

    // HIGH needs CAP_SYS_NICE or DRM master; a garbage priority counts as NORMAL.
    let mut arg = ctx_arg(ctx::OP_ALLOC_CTX, 0, 0, ctx::PRIORITY_HIGH);
    let result = ctx::ioctl(&mut mgr, &mut sched, &mut objects, &caller(1), &mut arg, &mut NoPstate, &mut done);
    assert_eq!(result, Err(Error::PermissionDenied));
    let privileged = Caller { file: 1, may_raise_priority: true };
    let mut arg = ctx_arg(ctx::OP_ALLOC_CTX, 0, 0, ctx::PRIORITY_HIGH);
    ctx::ioctl(&mut mgr, &mut sched, &mut objects, &privileged, &mut arg, &mut NoPstate, &mut done).unwrap();
    let high = word(&arg, 0);
    let mut arg = ctx_arg(ctx::OP_ALLOC_CTX, 0, 0, 77);
    ctx::ioctl(&mut mgr, &mut sched, &mut objects, &caller(1), &mut arg, &mut NoPstate, &mut done).unwrap();

    // High-priority compute takes the first compute queue; normal compute never does.
    let high_entity = mgr.entity(&mut sched, &mut objects, 1, high, (ctx::HW_IP_COMPUTE, 0, 0)).unwrap();
    let normal_entity = mgr.entity(&mut sched, &mut objects, 1, 1, (ctx::HW_IP_COMPUTE, 0, 0)).unwrap();
    assert_eq!(ctx::entity_rings(ctx::HW_IP_COMPUTE, ctx::PRIORITY_HIGH).unwrap(), 1 << 1);
    assert_eq!(ctx::entity_rings(ctx::HW_IP_COMPUTE, ctx::PRIORITY_NORMAL).unwrap() & (1 << 1), 0);
    assert_ne!(high_entity, normal_entity);
    assert_eq!(mgr.entity(&mut sched, &mut objects, 1, 1, (ctx::HW_IP_COMPUTE, 0, 0)), Ok(normal_entity));
    assert_eq!(mgr.entity(&mut sched, &mut objects, 1, 1, (ctx::HW_IP_COMPUTE, 0, 4)), Err(Error::InvalidArgument));
    assert_eq!(mgr.entity(&mut sched, &mut objects, 1, 1, (ctx::HW_IP_DMA, 1, 0)), Err(Error::InvalidArgument));
    assert_eq!(mgr.entity_file(normal_entity), Some(1));

    // QUERY2 after a reset and VRAM loss; QUERY reports the reset once.
    mgr.counters.gpu_reset += 1;
    mgr.counters.vram_lost += 1;
    let mut arg = ctx_arg(ctx::OP_QUERY_STATE2, 0, 1, 0);
    ctx::ioctl(&mut mgr, &mut sched, &mut objects, &caller(1), &mut arg, &mut NoPstate, &mut done).unwrap();
    assert_eq!(word(&arg, 0) as u64, ctx::QUERY2_FLAGS_RESET | ctx::QUERY2_FLAGS_VRAMLOST);
    let mut arg = ctx_arg(ctx::OP_QUERY_STATE, 0, 1, 0);
    ctx::ioctl(&mut mgr, &mut sched, &mut objects, &caller(1), &mut arg, &mut NoPstate, &mut done).unwrap();
    assert_eq!(word(&arg, 12), ctx::UNKNOWN_RESET);
    let mut arg = ctx_arg(ctx::OP_QUERY_STATE, 0, 1, 0);
    ctx::ioctl(&mut mgr, &mut sched, &mut objects, &caller(1), &mut arg, &mut NoPstate, &mut done).unwrap();
    assert_eq!(word(&arg, 12), ctx::NO_RESET);
    assert_eq!(mgr.check_submit(1, 1), Err(Error::Canceled), "a context from before VRAM loss is dead");

    // Flags on ALLOC, unknown ops and pstate without power management are rejected.
    let mut arg = ctx_arg(ctx::OP_ALLOC_CTX, 1, 0, 0);
    assert_eq!(
        ctx::ioctl(&mut mgr, &mut sched, &mut objects, &caller(1), &mut arg, &mut NoPstate, &mut done),
        Err(Error::InvalidArgument)
    );
    let mut arg = ctx_arg(99, 0, 1, 0);
    assert_eq!(
        ctx::ioctl(&mut mgr, &mut sched, &mut objects, &caller(1), &mut arg, &mut NoPstate, &mut done),
        Err(Error::InvalidArgument)
    );
    let mut arg = ctx_arg(ctx::OP_SET_STABLE_PSTATE, ctx::STABLE_PSTATE_PEAK, 1, 0);
    assert_eq!(
        ctx::ioctl(&mut mgr, &mut sched, &mut objects, &caller(1), &mut arg, &mut NoPstate, &mut done),
        Err(Error::InvalidArgument)
    );

    // FREE and file close drop contexts and their entities.
    let mut arg = ctx_arg(ctx::OP_FREE_CTX, 0, 1, 0);
    ctx::ioctl(&mut mgr, &mut sched, &mut objects, &caller(1), &mut arg, &mut NoPstate, &mut done).unwrap();
    assert_eq!(
        ctx::ioctl(&mut mgr, &mut sched, &mut objects, &caller(1), &mut arg, &mut NoPstate, &mut done),
        Err(Error::InvalidArgument)
    );
    mgr.close_file(&mut sched, &mut objects, 1, &mut done);
    assert_eq!(mgr.contexts_in_use(), 1, "file 2 keeps its context");
    assert_eq!(sched.entities_in_use(), slate_xtx::submit::sched::FIRST_CONTEXT_ENTITY);
}

#[test]
fn bo_lists_create_update_and_destroy_per_file() {
    let mut lists = BoLists::new(vec![ListHeader::default(); 4], vec![BoListEntry::default(); 8]);
    let entry = |raw_id, priority| BoListEntry { raw_id, priority };

    let a = lists.create(1, &[entry(1, 0), entry(2, 99)]).unwrap();
    let b = lists.create(1, &[entry(3, 0)]).unwrap();
    assert_eq!((a, b), (1, 2));
    assert_eq!(lists.entries(1, a).unwrap()[1].priority, bo_list::MAX_PRIORITY, "priorities clamp");
    assert_eq!(lists.entries(2, a), Err(Error::NoEntry), "lists are per file");

    // An update may grow into free space; a failed update keeps the old list.
    lists.update(1, a, &[entry(4, 0), entry(5, 0), entry(6, 0), entry(7, 0)]).unwrap();
    assert_eq!(lists.entries(1, a).unwrap().len(), 4);
    assert_eq!(lists.update(1, b, &[entry(1, 0); 9]), Err(Error::OutOfMemory));
    assert_eq!(lists.entries(1, b).unwrap(), &[entry(3, 0)]);
    assert_eq!(lists.update(1, 42, &[]), Err(Error::NoEntry));

    lists.destroy(1, b);
    lists.destroy(1, 42);
    assert_eq!(lists.lists_in_use(), 1);
    lists.close_file(1);
    assert_eq!(lists.lists_in_use(), 0);

    assert_eq!(bo_list::check_user_array(1, 12), Err(Error::InvalidArgument));
    assert_eq!(bo_list::check_user_array(bo_list::MAX_LIST_ENTRIES + 1, 8), Err(Error::InvalidArgument));
}

/// Builds a CS argument whose chunks live in user memory.
fn cs_arg(user: &mut User, chunks: &[(u32, Vec<u32>)]) -> [u8; cs::CS_ARG_BYTES] {
    const ARRAY: u64 = 0x10_0000;
    const HEADERS: u64 = 0x20_0000;
    const DATA: u64 = 0x30_0000;

    for (index, (id, data)) in chunks.iter().enumerate() {
        let header = HEADERS + index as u64 * 16;
        let data_address = DATA + index as u64 * 0x1000;
        user.put(ARRAY + index as u64 * 8, &header.to_le_bytes());
        user.put_words(header, &[*id, data.len() as u32, data_address as u32, (data_address >> 32) as u32]);
        user.put_words(data_address, data);
    }

    let mut arg = [0u8; cs::CS_ARG_BYTES];
    arg[0..4].copy_from_slice(&3u32.to_le_bytes());
    arg[8..12].copy_from_slice(&(chunks.len() as u32).to_le_bytes());
    arg[16..24].copy_from_slice(&ARRAY.to_le_bytes());
    arg
}

struct Storage {
    ibs: Vec<CsIb>,
    deps: Vec<CsDep>,
    post: Vec<PostDep>,
    foreign: Vec<Option<Dependency>>,
}

impl Storage {
    fn new() -> Storage {
        Storage {
            ibs: vec![CsIb::default(); 8],
            deps: vec![CsDep::default(); 8],
            post: vec![PostDep::default(); 8],
            foreign: (0..cs::FOREIGN_KEEP).map(|_| None).collect(),
        }
    }

    fn bufs(&mut self) -> CsBuffers<'_> {
        CsBuffers {
            ibs: &mut self.ibs,
            deps: &mut self.deps,
            post: &mut self.post,
            foreign: &mut self.foreign,
            staged: &mut [],
        }
    }
}

fn ib_chunk(va: u64, bytes: u32, ip: u32, ring: u32) -> (u32, Vec<u32>) {
    (cs::CHUNK_ID_IB, vec![0, 0, va as u32, (va >> 32) as u32, bytes, ip, 0, ring])
}

#[test]
fn cs_parser_reads_every_chunk_kind_and_resolves_syncobjs() {
    let mut user = User::default();
    let mut sync = Sync::default();
    let pending = new_fence();
    let done = new_fence();
    signal(done, 0);
    sync.syncobjs.insert(10, pending);
    sync.syncobjs.insert(11, done);
    sync.syncobjs.insert(20, 0);

    let arg = cs_arg(
        &mut user,
        &[
            ib_chunk(0x40_0000, 64, ctx::HW_IP_GFX, 0),
            (cs::CHUNK_ID_FENCE, vec![5, 16]),
            (cs::CHUNK_ID_BO_HANDLES, vec![0, 0, 3, 8, 0x50_0000, 0]),
            (cs::CHUNK_ID_DEPENDENCIES, vec![ctx::HW_IP_GFX, 0, 0, 3, 7, 0]),
            (cs::CHUNK_ID_SYNCOBJ_IN, vec![10, 11]),
            (cs::CHUNK_ID_SYNCOBJ_TIMELINE_SIGNAL, vec![20, 0, 5, 0]),
            (cs::CHUNK_ID_CP_GFX_SHADOW, vec![0; 8]),
        ],
    );
    user.put_words(0x50_0000, &[1, 0, 2, 0, 3, 0]);

    let mut storage = Storage::new();
    let mut bufs = storage.bufs();
    let parsed = cs::parse(&mut user, &mut sync, 0, 1, &arg, &mut bufs).unwrap();

    assert_eq!(parsed.ctx_id, 3);
    assert_eq!((parsed.num_ibs, parsed.num_deps, parsed.num_post), (1, 1, 1));
    assert_eq!(bufs.ibs[0], CsIb { flags: 0, va: 0x40_0000, bytes: 64, engine: (ctx::HW_IP_GFX, 0, 0) });
    assert_eq!(bufs.deps[0], CsDep { ctx: 3, engine: (ctx::HW_IP_GFX, 0, 0), seq: 7, scheduled: false });
    assert_eq!(parsed.user_fence, Some((5, 16)));
    assert_eq!(parsed.bo_handles, Some((3, 0x50_0000)));
    assert_eq!(bufs.post[0], PostDep { handle: 20, point: 5 });
    assert_eq!(parsed.num_foreign, 1, "the signalled syncobj adds no dependency");
    assert!(matches!(bufs.foreign[0], Some(Dependency::Foreign { watch: Some(_), .. })));

    let mut entries = vec![BoListEntry::default(); 3];
    cs::read_bo_handles(&mut user, 3, 0x50_0000, &mut entries).unwrap();
    assert_eq!(entries.iter().map(|entry| entry.raw_id).collect::<Vec<_>>(), [1, 2, 3]);
}

#[test]
fn shared_buffers_with_one_producer_use_one_watch_and_no_cpu_wait() {
    let mut sync = Sync::default();
    let mut parsed = CsParsed::default();
    let mut foreign = [const { None }; cs::FOREIGN_KEEP];
    let mut bufs = CsBuffers { ibs: &mut [], deps: &mut [], post: &mut [], foreign: &mut foreign, staged: &mut [] };
    let shared = new_fence();
    for _ in 0..12 {
        let fence = FenceHold::get(&mut sync, shared).unwrap();
        cs::keep_reservation_fence(&mut sync, 1, &mut parsed, &mut bufs, fence).unwrap();
    }
    assert_eq!(parsed.num_foreign, 1);
    assert_eq!(sync.watches, 1);
    assert_eq!(sync.now, 0);

    // A fifth distinct, unfinished fence must still be satisfied before submission.
    for _ in 1..cs::FOREIGN_KEEP {
        let fence = FenceHold::get(&mut sync, new_fence()).unwrap();
        cs::keep_reservation_fence(&mut sync, 1, &mut parsed, &mut bufs, fence).unwrap();
    }
    let fence = FenceHold::get(&mut sync, new_fence()).unwrap();
    assert_eq!(cs::keep_reservation_fence(&mut sync, 1, &mut parsed, &mut bufs, fence), Err(Error::TimedOut));
}

#[test]
fn cs_array_copies_cover_partial_batches_and_report_missing_bytes() {
    let mut user = User::default();
    let mut sync = Sync::default();
    let mut storage = Storage::new();
    storage.ibs.resize(17, CsIb::default());
    let chunks: Vec<_> = (0..17).map(|i| ib_chunk(0x1000 + i * 64, 64, ctx::HW_IP_GFX, 0)).collect();
    let arg = cs_arg(&mut user, &chunks);
    let parsed = cs::parse(&mut user, &mut sync, 0, 1, &arg, &mut storage.bufs()).unwrap();
    assert_eq!(parsed.num_ibs, 17);
    assert_eq!(storage.ibs[16].va, 0x1400);
    assert_eq!(user.reads, 2 + 17 * 2, "two pointer copies plus headers and payloads");
    user.memory.remove(&(0x10_0000 + 17 * 8 - 1));
    assert_eq!(cs::parse(&mut user, &mut sync, 0, 1, &arg, &mut storage.bufs()), Err(Error::Fault));

    let words: Vec<_> = (0..66).collect();
    user.put_words(0x50_0000, &words);
    let mut entries = [BoListEntry::default(); 34];
    user.reads = 0;
    cs::read_bo_handles(&mut user, 33, 0x50_0000, &mut entries).unwrap();
    assert_eq!(user.reads, 3);
    for (i, item) in entries[..33].iter().enumerate() {
        assert_eq!((item.raw_id, item.priority), (2 * i as u64, 2 * i as u32 + 1));
    }
    assert_eq!(entries[33], BoListEntry::default());
    assert_eq!(cs::read_bo_handles(&mut user, 34, 0x50_0000, &mut entries), Err(Error::Fault));
    assert_eq!(cs::read_bo_handles(&mut user, 35, 0x50_0000, &mut entries), Err(Error::InvalidArgument));
}

#[test]
fn cs_parser_rejects_what_upstream_rejects() {
    let mut sync = Sync::default();
    let parse = |chunks: &[(u32, Vec<u32>)], sync: &mut Sync| {
        let mut user = User::default();
        let arg = cs_arg(&mut user, chunks);
        let mut storage = Storage::new();
        cs::parse(&mut user, sync, 0, 1, &arg, &mut storage.bufs()).map(|_| ())
    };
    let ib = ib_chunk(0x1000, 4, 0, 0);

    assert_eq!(parse(&[], &mut sync), Err(Error::InvalidArgument), "no chunks");
    assert_eq!(parse(&[(cs::CHUNK_ID_FENCE, vec![1, 0])], &mut sync), Err(Error::InvalidArgument), "no IB");
    assert_eq!(parse(&[(cs::CHUNK_ID_IB, vec![0; 4])], &mut sync), Err(Error::InvalidArgument), "short IB");
    assert_eq!(parse(&[ib.clone(), (0x77, vec![])], &mut sync), Err(Error::InvalidArgument), "unknown chunk");
    let fence = (cs::CHUNK_ID_FENCE, vec![1, 0]);
    assert_eq!(parse(&[ib.clone(), fence.clone(), fence], &mut sync), Err(Error::InvalidArgument), "two fences");
    let shadow = (cs::CHUNK_ID_CP_GFX_SHADOW, vec![0, 0, 0, 0, 0, 0, 2, 0]);
    assert_eq!(parse(&[ib.clone(), shadow], &mut sync), Err(Error::InvalidArgument), "shadow flags");
    let bad_list = (cs::CHUNK_ID_BO_HANDLES, vec![0, 0, 1, 12, 0, 0]);
    assert_eq!(parse(&[ib.clone(), bad_list], &mut sync), Err(Error::InvalidArgument), "entry size");
    assert_eq!(parse(&[ib.clone(), (cs::CHUNK_ID_SYNCOBJ_OUT, vec![99])], &mut sync), Err(Error::InvalidArgument));
    assert_eq!(parse(&[ib.clone(), (cs::CHUNK_ID_SYNCOBJ_IN, vec![99])], &mut sync), Err(Error::InvalidArgument));
    let out = (cs::CHUNK_ID_SYNCOBJ_OUT, vec![]);
    assert_eq!(parse(&[ib.clone(), out.clone(), out], &mut sync), Ok(()), "empty signal chunks are not counted");

    // A chunk pointer into unmapped memory is EFAULT, and flags must be zero.
    let mut user = User::default();
    let mut arg = cs_arg(&mut user, &[ib]);
    arg[16..24].copy_from_slice(&0xdead_0000u64.to_le_bytes());
    assert_eq!(cs::parse(&mut user, &mut sync, 0, 1, &arg, &mut Storage::new().bufs()).map(|_| ()), Err(Error::Fault));
    arg[12..16].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(
        cs::parse(&mut user, &mut sync, 0, 1, &arg, &mut Storage::new().bufs()).map(|_| ()),
        Err(Error::InvalidArgument)
    );
}

#[test]
fn cs_planning_limits_gangs_and_ib_counts() {
    let mut mgr = Box::new(ContextManager::EMPTY);
    let mut sched = Box::new(Scheduler::EMPTY);
    let mut objects = Objects { contexts: 0 };
    sched.init(&mut objects);
    let id = mgr.alloc(&caller(1), ctx::PRIORITY_NORMAL).unwrap();

    let plan = |ibs: &[CsIb], mgr: &mut ContextManager, sched: &mut Scheduler, objects: &mut Objects| {
        let mut storage = Storage::new();
        storage.ibs = ibs.to_vec();
        let parsed = CsParsed { ctx_id: id, num_ibs: ibs.len(), ..CsParsed::default() };
        let mut plan = Box::new(cs::Plan::default());
        cs::plan_submit(sched, mgr, objects, &caller(1), &parsed, &storage.bufs(), &Prepared::default(), &mut plan)
            .map(|()| (plan.gang_size, plan.leader, plan.ib_counts))
    };
    let ib = |ip, ring, flags| CsIb { flags, va: 0x1000, bytes: 16, engine: (ip, 0, ring) };

    let gang = [ib(ctx::HW_IP_GFX, 0, 0), ib(ctx::HW_IP_COMPUTE, 0, 0), ib(ctx::HW_IP_GFX, 0, 0)];
    assert_eq!(plan(&gang, &mut mgr, &mut sched, &mut objects), Ok((2, 0, [2, 1, 0, 0])), "the last IB's engine leads");
    let five = [0, 1, 2, 3].map(|ring| ib(ctx::HW_IP_COMPUTE, ring, 0));
    let mut five = five.to_vec();
    five.push(ib(ctx::HW_IP_DMA, 0, 0));
    assert_eq!(plan(&five, &mut mgr, &mut sched, &mut objects), Err(Error::InvalidArgument), "gang of five");
    assert_eq!(
        plan(&[ib(ctx::HW_IP_GFX, 0, 1)], &mut mgr, &mut sched, &mut objects),
        Err(Error::InvalidArgument),
        "CE"
    );
    let preempt = [ib(ctx::HW_IP_GFX, 0, 4), ib(ctx::HW_IP_GFX, 0, 4)];
    assert_eq!(plan(&preempt, &mut mgr, &mut sched, &mut objects), Err(Error::InvalidArgument), "two preemptible");
    let dma: Vec<CsIb> = (0..50).map(|_| ib(ctx::HW_IP_DMA, 0, 0)).collect();
    let mut storage = Storage::new();
    storage.ibs = dma;
    let parsed = CsParsed { ctx_id: id, num_ibs: 50, ..CsParsed::default() };
    let mut plan_box = Box::new(cs::Plan::default());
    let result = cs::plan_submit(
        &mut sched,
        &mut mgr,
        &mut objects,
        &caller(1),
        &parsed,
        &storage.bufs(),
        &Prepared::default(),
        &mut plan_box,
    );
    assert_eq!(result, Err(Error::InvalidArgument), "SDMA takes at most 49 IBs");
}

#[test]
fn waits_time_out_signal_and_report_errors() {
    let mut sync = Sync::default();
    let pending = new_fence();
    let hold = FenceHold::adopt(&sync, pending).unwrap();
    let mut polls = 0;

    // A deadline in the past returns at once; one in the future waits in slices.
    let holds = [Some(hold)];
    let outcome = cs::wait_holds(&mut sync, &holds, true, Some(0), &mut || polls += 1).unwrap();
    assert!(!outcome.signaled);
    let outcome = cs::wait_holds(&mut sync, &holds, true, Some(3 * cs::WAIT_SLICE_NS), &mut || polls += 1).unwrap();
    assert!(!outcome.signaled);
    assert_eq!(polls, 3);

    sync.signal_on_wait = Some(pending);
    let outcome = cs::wait_holds(&mut sync, &holds, true, None, &mut || {}).unwrap();
    assert!(outcome.signaled);
    assert_eq!(cs::fence_status(&mut sync, &holds[0]), Ok(()));

    // Any: the first signalled index; an error on it is returned by the ioctl.
    let failed = new_fence();
    signal(failed, Error::TimedOut.to_errno());
    let holds = [Some(FenceHold::adopt(&sync, new_fence()).unwrap()), Some(FenceHold::adopt(&sync, failed).unwrap())];
    let outcome = cs::wait_holds(&mut sync, &holds, false, Some(0), &mut || {}).unwrap();
    assert_eq!(outcome.first, Some(1));
    assert_eq!(cs::fence_status(&mut sync, &holds[1]), Err(Error::TimedOut));
    assert_eq!(cs::deadline(u64::MAX), None, "a negative timeout waits forever");

    let mut arg = [0xffu8; cs::WAIT_CS_ARG_BYTES];
    cs::write_wait_cs(&mut arg, false);
    assert_eq!(arg[..8], 1u64.to_le_bytes());
}

#[test]
fn fence_refs_name_an_entity_timeline() {
    let fence = Scheduler::fence_ref(20, 9);
    assert_eq!(fence, FenceRef::new(21, 9));
    assert_eq!(Scheduler::fence_entity(&fence), Some(20));
    assert_eq!(Scheduler::fence_entity(&FenceRef::new(0, 1)), None);
}

#[test]
fn graphics_context_recreation_waits_for_memory_restore() {
    let mut mgr = Box::new(ContextManager::EMPTY);
    let sched = Box::new(Scheduler::EMPTY);
    let old = mgr.alloc(&caller(1), ctx::PRIORITY_NORMAL).unwrap();
    mgr.counters.in_reset = true;
    mgr.record_reset(None, true, false);
    let lost = ctx::QUERY2_FLAGS_RESET | ctx::QUERY2_FLAGS_VRAMLOST;
    assert_eq!(mgr.query2(&sched, 1, old), Ok(lost | ctx::QUERY2_FLAGS_RESET_IN_PROGRESS));
    assert_eq!(mgr.alloc(&caller(1), ctx::PRIORITY_NORMAL), Err(Error::Again));
    mgr.counters.in_reset = false;
    assert_eq!(mgr.query2(&sched, 1, old), Ok(lost));
    assert_eq!(mgr.check_submit(1, old), Err(Error::Canceled));
    let new = mgr.alloc(&caller(1), ctx::PRIORITY_NORMAL).unwrap();
    assert_eq!(mgr.query2(&sched, 1, new), Ok(0));
    assert_eq!(mgr.check_submit(1, new), Ok(()));
}

#[test]
fn wrapped_full_pool_must_not_overwrite_a_live_ib() {
    use slate_xtx::submit::ib::{IbPool, IB_POOL_BYTES};
    let mut pool = IbPool::EMPTY;
    let half = (IB_POOL_BYTES / 8) as u32;
    let first = pool.alloc(half, |_| 0).unwrap();
    let second = pool.alloc(half, |_| 0).unwrap();
    pool.release(&first);
    let wrapped = pool.alloc(half, |_| 0).unwrap();
    assert_eq!(wrapped.gpu, first.gpu);
    assert_eq!(pool.alloc(1, |_| 0), Err(Error::Busy));
    pool.release(&second);
    assert_eq!(pool.alloc(half, |_| 0).unwrap().gpu, second.gpu);
}

#[test]
fn pool_reclaims_fence_zero_after_sequence_wrap() {
    use slate_xtx::submit::ib::{IbPool, IB_POOL_BYTES};
    let mut pool = IbPool::EMPTY;
    let full = (IB_POOL_BYTES / 4) as u32;
    let ib = pool.alloc(full, |_| u32::MAX).unwrap();
    pool.retire(&ib, 0, 0);
    assert_eq!(pool.alloc(1, |_| u32::MAX), Err(Error::Busy));
    assert!(pool.alloc(full, |_| 0).is_ok());
}

#[test]
fn gang_keeps_previous_gfx_dependency_for_its_compute_member() {
    let mut mgr = Box::new(ContextManager::EMPTY);
    let mut sched = Box::new(Scheduler::EMPTY);
    let mut objects = Objects { contexts: 0 };
    sched.init(&mut objects);
    let id = mgr.alloc(&caller(1), ctx::PRIORITY_NORMAL).unwrap();
    let gfx = (ctx::HW_IP_GFX, 0, 0);
    let entity = mgr.entity(&mut sched, &mut objects, 1, id, gfx).unwrap();
    let desc = slate_xtx::submit::ib::JobDesc::default();
    let producer = sched.push(&mut objects, entity, &desc, None, &mut [], 0).unwrap();
    let mut storage = Storage::new();
    storage.ibs =
        [gfx, (ctx::HW_IP_COMPUTE, 0, 0)].map(|engine| CsIb { engine, va: 0x1000, bytes: 16, flags: 0 }).to_vec();
    for (members, scheduled) in [(1, false), (2, false), (2, true)] {
        storage.deps = vec![CsDep { ctx: id, engine: gfx, seq: producer.seqno(), scheduled }];
        let parsed = CsParsed { ctx_id: id, num_ibs: members, num_deps: 1, ..CsParsed::default() };
        let mut plan = Box::new(cs::Plan::default());
        cs::plan_submit(
            &mut sched,
            &mut mgr,
            &mut objects,
            &caller(1),
            &parsed,
            &storage.bufs(),
            &Prepared::default(),
            &mut plan,
        )
        .unwrap();
        assert_eq!(plan.deps[0], (members == 2).then_some((producer, scheduled)));
    }
}

#[test]
fn stub_syncobj_and_own_reservation_fence_elide_external_sync() {
    let mut mgr = Box::new(ContextManager::EMPTY);
    let mut sched = Box::new(Scheduler::EMPTY);
    let mut objects = Objects { contexts: 0 };
    sched.init(&mut objects);

    let ctx_id = mgr.alloc(&caller(1), ctx::PRIORITY_NORMAL).unwrap();
    let gfx = (ctx::HW_IP_GFX, 0, 0);
    let entity = mgr.entity(&mut sched, &mut objects, 1, ctx_id, gfx).unwrap();
    let desc = slate_xtx::submit::ib::JobDesc::default();
    let first = sched.push(&mut objects, entity, &desc, None, &mut [], 0).unwrap();
    let own_ctx = objects.contexts; // newest allocated fence context belongs to `entity`

    let mut sync = Sync::default();
    let stub = sync.fence_stub();
    sync.stubs.insert(stub, ());
    sync.syncobjs.insert(10, stub);

    let mut user = User::default();
    let chunks = [ib_chunk(0x1000, 16, ctx::HW_IP_GFX, 0), (cs::CHUNK_ID_SYNCOBJ_IN, vec![10])];
    let mut arg = cs_arg(&mut user, &chunks);
    arg[0..4].copy_from_slice(&ctx_id.to_le_bytes());
    let mut storage = Storage::new();
    let mut parsed = cs::parse(&mut user, &mut sync, 0, 1, &arg, &mut storage.bufs()).unwrap();
    assert!(!parsed.has_sync_input, "pre-signaled stub syncobj must not force external_sync");

    // Own-queue reservation fence resolves to OwnSync and elides external_sync on the same entity.
    let own_resv = new_fence();
    sync.own.insert(own_resv, (own_ctx, first.seqno()));
    let hold = FenceHold::get(&mut sync, own_resv).unwrap();
    cs::keep_reservation_fence(&mut sync, 1, &mut parsed, &mut storage.bufs(), hold).unwrap();
    assert!(!parsed.has_sync_input);
    assert_eq!(sync.watches, 0);

    let mut plan = Box::new(cs::Plan::default());
    cs::plan_submit(
        &mut sched,
        &mut mgr,
        &mut objects,
        &caller(1),
        &parsed,
        &storage.bufs(),
        &Prepared::default(),
        &mut plan,
    )
    .unwrap();
    assert!(!plan.external_sync, "same-entity OwnSync + stub syncobj must not drain pipeline");

    // A genuine foreign fence still marks external_sync = true.
    let foreign = new_fence();
    signal(foreign, 0);
    let hold = FenceHold::get(&mut sync, foreign).unwrap();
    cs::keep_reservation_fence(&mut sync, 1, &mut parsed, &mut storage.bufs(), hold).unwrap();
    assert!(parsed.has_sync_input);
}
