//! Module: slate_xtx::submit::cs
//! Purpose: command submission: chunk parsing, buffer resolution and validation, entity
//! and dependency planning, job pushes, and the WAIT_CS, WAIT_FENCES and FENCE_TO_HANDLE
//! ioctls.
//! Created: 2026-12-09
//! Ported from: amdgpu_cs.c (pass1, pass2, parser_bos, sync_rings, submit, wait ioctls,
//! fence_to_handle), Linux 7.4-rc6.
//! Architecture: phases match the locks the kernel layer takes: parse without locks,
//! buffers under the memory lock, plan and push under the device lock nested in it.

use super::bo_list::{check_user_array, BoListEntry, USER_ENTRY_BYTES};
use super::ctx::{
    Caller, ContextManager, Engine, HW_IP_COMPUTE, HW_IP_DMA, HW_IP_GFX, HW_IP_VCN_ENC, HW_IP_VCN_JPEG, HW_IP_VPE,
};
use super::fence::FenceRef;
use super::ib::{write_ib_at, IbAlloc, JobDesc, IB_FLAG_SECURE, IB_POOL_BYTES, MAX_IBS};
use super::ring::IbRef;
use super::sched::{Dependency, Scheduler, VmBinding, MAX_DEPS};
use super::state::{SubmitState, RING_VCN0};
use super::sync::{FenceHold, PostDep, SyncBridge};
use super::GpuMemory;
use crate::error::{Error, Result};
use crate::ip::Hardware;
use crate::memory::bo::{create, BoId, BoRef};
use crate::memory::bridge::{MemoryBridge, UserBridge};
use crate::memory::fences::{FenceOps, Usage};
use crate::memory::manager::{MemoryManager, MemoryStorage, Reservation, ReserveEntry};
use crate::memory::pte::pde_entry;
use crate::owners::objects::ObjectBridge;
use crate::uapi::file::FileId;

/// union drm_amdgpu_cs: in is ctx_id, bo_list_handle, num_chunks, flags, chunks.
pub const CS_ARG_BYTES: usize = 24;
/// AMDGPU_CHUNK_ID_*.
pub const CHUNK_ID_IB: u32 = 0x01;
pub const CHUNK_ID_FENCE: u32 = 0x02;
pub const CHUNK_ID_DEPENDENCIES: u32 = 0x03;
pub const CHUNK_ID_SYNCOBJ_IN: u32 = 0x04;
pub const CHUNK_ID_SYNCOBJ_OUT: u32 = 0x05;
pub const CHUNK_ID_BO_HANDLES: u32 = 0x06;
pub const CHUNK_ID_SCHEDULED_DEPENDENCIES: u32 = 0x07;
pub const CHUNK_ID_SYNCOBJ_TIMELINE_WAIT: u32 = 0x08;
pub const CHUNK_ID_SYNCOBJ_TIMELINE_SIGNAL: u32 = 0x09;
pub const CHUNK_ID_CP_GFX_SHADOW: u32 = 0x0a;

/// UAPI structure sizes: chunk header, chunk_ib, chunk_fence, chunk_dep, chunk_sem,
/// chunk_syncobj, bo_list_in and chunk_cp_gfx_shadow.
const CHUNK_HEADER_BYTES: usize = 16;
const CHUNK_IB_BYTES: usize = 32;
const CHUNK_FENCE_BYTES: usize = 8;
const CHUNK_DEP_BYTES: usize = 24;
const CHUNK_SEM_BYTES: usize = 4;
const CHUNK_SYNCOBJ_BYTES: usize = 16;
const BO_LIST_IN_BYTES: usize = 24;
const CHUNK_SHADOW_BYTES: usize = 32;
/// INT_MAX / sizeof(u32): the largest chunk length upstream accepts.
const MAX_CHUNK_DWORDS: u32 = i32::MAX as u32 / 4;
/// Chunks one submit may carry; upstream only bounds them by memory.
pub const MAX_CS_CHUNKS: u32 = 65536;

/// AMDGPU_IB_FLAG_* that CS checks, and AMDGPU_PREAMBLE_IB_PRESENT*.
const IB_FLAG_CE: u32 = 1 << 0;
const IB_FLAG_PREAMBLE: u32 = 1 << 1;
const IB_FLAG_PREEMPT: u32 = 1 << 2;
const PREAMBLE_IB_PRESENT: u32 = 1 << 0;
const PREAMBLE_IB_PRESENT_FIRST: u32 = 1 << 1;
/// AMDGPU_GFX_SDMA_IB_PACKET_SIZE_MAX_DW and AMDGPU_MM_IB_PACKET_SIZE_MAX_DW (video).
const IB_PACKET_SIZE_MAX_DW: u32 = 0xFFFFF;
const MM_IB_PACKET_SIZE_MAX_DW: u32 = 0x7FFFF0;
/// amdgpu_ring_max_ibs for gfx, compute, JPEG and the others (SDMA, VCN).
const MAX_IBS_GFX: usize = 192;
const MAX_IBS_COMPUTE: usize = 125;
const MAX_IBS_JPEG: usize = 16;
const MAX_IBS_OTHER: usize = 49;
/// AMDGPU_CS_CHUNK_CP_GFX_SHADOW_FLAGS_INIT_SHADOW.
const SHADOW_FLAGS_INIT: u64 = 1;
/// The user fence buffer is one page and the GPU writes 8 bytes into it.
const USER_FENCE_BO_BYTES: u64 = 4096;
const USER_FENCE_BYTES: u64 = 8;

/// AMDGPU_CS_GANG_SIZE.
pub const GANG_SIZE: usize = 4;
/// IBs, dependency entries, syncobj waits and signals one submit may carry.
pub const MAX_CS_IBS: usize = GANG_SIZE * MAX_IBS_GFX;
pub const MAX_CS_DEPS: usize = 64;
pub const MAX_CS_POST_DEPS: usize = 64;
/// Foreign fences kept as job dependencies; more are waited for before the submit.
pub const FOREIGN_KEEP: usize = 6;
/// Fences of this device kept as dependencies of each job; the rest are waited for.
pub const JOB_DEPS_KEEP: usize = MAX_DEPS - FOREIGN_KEEP - (GANG_SIZE - 1);
/// Candidate fences collected before filtering (explicit and implicit).
pub const MAX_PLAN_DEPS: usize = 32;

/// union drm_amdgpu_wait_cs and drm_amdgpu_wait_fences, drm_amdgpu_fence and
/// drm_amdgpu_fence_to_handle.
pub const WAIT_CS_ARG_BYTES: usize = 32;
pub const WAIT_FENCES_ARG_BYTES: usize = 24;
pub const USER_FENCE_ENTRY_BYTES: usize = 24;
pub const FENCE_TO_HANDLE_ARG_BYTES: usize = 32;
/// How long one wait slice lasts before the device is polled again.
pub const WAIT_SLICE_NS: u64 = 10_000_000;

use crate::uapi::{get32, get64, put32, put64};

/// An IB chunk (struct drm_amdgpu_cs_chunk_ib).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CsIb {
    pub flags: u32,
    pub va: u64,
    pub bytes: u32,
    pub engine: (u32, u32, u32),
}

/// A dependency entry (struct drm_amdgpu_cs_chunk_dep).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CsDep {
    pub ctx: u32,
    pub engine: (u32, u32, u32),
    pub seq: u64,
    pub scheduled: bool,
}

/// Storage the caller supplies for one submit (kernel buffers, or vectors in tests).
pub struct CsBuffers<'a> {
    pub ibs: &'a mut [CsIb],
    pub deps: &'a mut [CsDep],
    pub post: &'a mut [PostDep],
    pub foreign: &'a mut [Option<Dependency>],
    /// The JPEG IBs prepare_video copied and checked, in IB order (jpeg_staged_dwords).
    pub staged: &'a mut [u32],
}

/// What pass 1 and 2 found in the chunks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CsParsed {
    pub ctx_id: u32,
    pub bo_list_handle: u32,
    pub num_ibs: usize,
    pub num_deps: usize,
    pub num_post: usize,
    pub num_foreign: usize,
    /// True when pass 1/2 saw an input syncobj or dma_resv fence, even if already signaled.
    pub has_sync_input: bool,
    /// The user fence buffer handle and the offset of the fence in it.
    pub user_fence: Option<(u32, u32)>,
    /// The BO_HANDLES chunk: entry count and the user array.
    pub bo_handles: Option<(u32, u64)>,
    /// The CP_GFX_SHADOW chunk: shadow, csa and gds addresses and flags.
    pub shadow: Option<[u64; 4]>,
}

fn read_user<U: UserBridge>(user: &mut U, address: u64, bytes: &mut [u8]) -> Result<()> {
    user.copy_from_user(address, bytes).map_err(|_| Error::Fault)
}

/// amdgpu_cs_pass1 and the syncobj parts of pass2, before any lock: copies every chunk,
/// checks its size, resolves syncobj waits to fences and checks the syncobjs to signal.
#[inline(never)]
pub fn parse<U: UserBridge, S: SyncBridge>(
    user: &mut U,
    sync: &mut S,
    drm_file: u64,
    token: u64,
    arg: &[u8],
    bufs: &mut CsBuffers<'_>,
) -> Result<CsParsed> {
    if arg.len() < CS_ARG_BYTES {
        return Err(Error::InvalidArgument);
    }

    let mut parsed = CsParsed { ctx_id: get32(arg, 0), bo_list_handle: get32(arg, 4), ..CsParsed::default() };
    let (num_chunks, flags, chunks) = (get32(arg, 8), get32(arg, 12), get64(arg, 16));

    if num_chunks == 0 || flags != 0 || num_chunks > MAX_CS_CHUNKS {
        return Err(Error::InvalidArgument);
    }

    // Like amdgpu_cs_pass1, copy the pointer array in bulk. Bound the
    // temporary storage independently of the user-supplied chunk count.
    let mut pointers = [0u8; 16 * 8];
    for start in (0..num_chunks as usize).step_by(16) {
        let bytes = (num_chunks as usize - start).min(16) * 8;
        let address = chunks.checked_add((start * 8) as u64).ok_or(Error::Fault)?;
        read_user(user, address, &mut pointers[..bytes])?;
        for pointer in pointers[..bytes].as_chunks::<8>().0 {
            let mut header = [0u8; CHUNK_HEADER_BYTES];
            read_user(user, u64::from_le_bytes(*pointer), &mut header)?;

            let (id, length_dw, data) = (get32(&header, 0), get32(&header, 4), get64(&header, 8));
            if length_dw > MAX_CHUNK_DWORDS {
                return Err(Error::InvalidArgument);
            }
            let size = length_dw as usize * 4;

            parse_chunk(user, sync, drm_file, token, id, size, data, &mut parsed, bufs)?;
        }
    }

    if parsed.num_ibs == 0 {
        return Err(Error::InvalidArgument);
    }
    Ok(parsed)
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn parse_chunk<U: UserBridge, S: SyncBridge>(
    user: &mut U,
    sync: &mut S,
    drm_file: u64,
    token: u64,
    id: u32,
    size: usize,
    data: u64,
    parsed: &mut CsParsed,
    bufs: &mut CsBuffers<'_>,
) -> Result<()> {
    match id {
        CHUNK_ID_IB => {
            let mut ib = [0u8; CHUNK_IB_BYTES];
            if size < CHUNK_IB_BYTES || parsed.num_ibs == bufs.ibs.len() {
                return Err(Error::InvalidArgument);
            }
            read_user(user, data, &mut ib)?;
            bufs.ibs[parsed.num_ibs] = CsIb {
                flags: get32(&ib, 4),
                va: get64(&ib, 8),
                bytes: get32(&ib, 16),
                engine: (get32(&ib, 20), get32(&ib, 24), get32(&ib, 28)),
            };
            parsed.num_ibs += 1;
        }
        CHUNK_ID_FENCE => {
            let mut fence = [0u8; CHUNK_FENCE_BYTES];
            // Only a single user fence is allowed.
            if size < CHUNK_FENCE_BYTES || parsed.user_fence.is_some() {
                return Err(Error::InvalidArgument);
            }
            read_user(user, data, &mut fence)?;
            parsed.user_fence = Some((get32(&fence, 0), get32(&fence, 4)));
        }
        CHUNK_ID_BO_HANDLES => {
            let mut list = [0u8; BO_LIST_IN_BYTES];
            if size < BO_LIST_IN_BYTES || parsed.bo_handles.is_some() {
                return Err(Error::InvalidArgument);
            }
            read_user(user, data, &mut list)?;
            check_user_array(get32(&list, 8), get32(&list, 12))?;
            parsed.bo_handles = Some((get32(&list, 8), get64(&list, 16)));
        }
        CHUNK_ID_CP_GFX_SHADOW => {
            let mut shadow = [0u8; CHUNK_SHADOW_BYTES];
            if size < CHUNK_SHADOW_BYTES {
                return Err(Error::InvalidArgument);
            }
            read_user(user, data, &mut shadow)?;
            let fields = [get64(&shadow, 0), get64(&shadow, 8), get64(&shadow, 16), get64(&shadow, 24)];
            if fields[3] & !SHADOW_FLAGS_INIT != 0 {
                return Err(Error::InvalidArgument);
            }
            parsed.shadow = Some(fields);
        }
        CHUNK_ID_DEPENDENCIES | CHUNK_ID_SCHEDULED_DEPENDENCIES => {
            for entry in 0..size / CHUNK_DEP_BYTES {
                let mut dep = [0u8; CHUNK_DEP_BYTES];
                if parsed.num_deps == bufs.deps.len() {
                    return Err(Error::InvalidArgument);
                }
                read_user(user, data + (entry * CHUNK_DEP_BYTES) as u64, &mut dep)?;
                bufs.deps[parsed.num_deps] = CsDep {
                    engine: (get32(&dep, 0), get32(&dep, 4), get32(&dep, 8)),
                    ctx: get32(&dep, 12),
                    seq: get64(&dep, 16),
                    scheduled: id == CHUNK_ID_SCHEDULED_DEPENDENCIES,
                };
                parsed.num_deps += 1;
            }
        }
        CHUNK_ID_SYNCOBJ_IN => {
            for entry in 0..size / CHUNK_SEM_BYTES {
                let mut sem = [0u8; CHUNK_SEM_BYTES];
                read_user(user, data + (entry * CHUNK_SEM_BYTES) as u64, &mut sem)?;
                keep_syncobj_input(sync, drm_file, get32(&sem, 0), 0, 0, token, parsed, bufs)?;
            }
        }
        CHUNK_ID_SYNCOBJ_TIMELINE_WAIT => {
            for entry in 0..size / CHUNK_SYNCOBJ_BYTES {
                let mut syncobj = [0u8; CHUNK_SYNCOBJ_BYTES];
                read_user(user, data + (entry * CHUNK_SYNCOBJ_BYTES) as u64, &mut syncobj)?;
                let (handle, flags, point) = (get32(&syncobj, 0), get32(&syncobj, 4), get64(&syncobj, 8));
                keep_syncobj_input(sync, drm_file, handle, point, flags, token, parsed, bufs)?;
            }
        }
        CHUNK_ID_SYNCOBJ_OUT | CHUNK_ID_SYNCOBJ_TIMELINE_SIGNAL => {
            let timeline = id == CHUNK_ID_SYNCOBJ_TIMELINE_SIGNAL;
            let entry_bytes = if timeline { CHUNK_SYNCOBJ_BYTES } else { CHUNK_SEM_BYTES };

            // One signal chunk per submit (p->post_deps).
            if parsed.num_post != 0 {
                return Err(Error::InvalidArgument);
            }
            for entry in 0..size / entry_bytes {
                let mut raw = [0u8; CHUNK_SYNCOBJ_BYTES];
                if parsed.num_post == bufs.post.len() {
                    return Err(Error::InvalidArgument);
                }
                read_user(user, data + (entry * entry_bytes) as u64, &mut raw[..entry_bytes])?;
                let post = PostDep { handle: get32(&raw, 0), point: if timeline { get64(&raw, 8) } else { 0 } };
                sync.syncobj_exists(drm_file, post.handle).map_err(|_| Error::InvalidArgument)?;
                bufs.post[parsed.num_post] = post;
                parsed.num_post += 1;
            }
        }
        _ => return Err(Error::InvalidArgument),
    }

    Ok(())
}

/// Coalesces an own-device `(fence_context, seqno)` into `bufs.foreign`, returning true
/// when stored (or merged) without needing a foreign wait/watch slot.
fn keep_own_sync(
    fence_context: u64,
    seqno: u64,
    parsed: &mut CsParsed,
    bufs: &mut CsBuffers<'_>,
) -> bool {
    for slot in &mut bufs.foreign[..parsed.num_foreign] {
        if let Some(Dependency::OwnSync { fence_context: ctx, seqno: seq }) = slot {
            if *ctx == fence_context {
                if seqno > *seq {
                    *seq = seqno;
                }
                return true;
            }
        }
    }
    if parsed.num_foreign < FOREIGN_KEEP.min(bufs.foreign.len()) {
        bufs.foreign[parsed.num_foreign] = Some(Dependency::OwnSync { fence_context, seqno });
        parsed.num_foreign += 1;
        return true;
    }
    false
}

/// Resolves a syncobj input: pre-signaled global stub fences are ignored (no GPU producer),
/// and single-context fences belonging to this device are recorded as `Dependency::OwnSync`
/// (coalesced per fence_context, zero watch allocation) so `plan_submit` can elide
/// redundant same-queue barriers and pipeline cross-entity work.
#[allow(clippy::too_many_arguments)]
fn keep_syncobj_input<S: SyncBridge>(
    sync: &mut S,
    drm_file: u64,
    handle: u32,
    point: u64,
    flags: u32,
    token: u64,
    parsed: &mut CsParsed,
    bufs: &mut CsBuffers<'_>,
) -> Result<()> {
    let raw = sync.syncobj_fence(drm_file, handle, point, flags)?;
    let fence = FenceHold::adopt(sync, raw)?;
    if sync.fence_is_stub(fence.handle()) {
        return Ok(());
    }
    if let Some((fence_context, seqno)) = sync.fence_own(fence.handle()) {
        if keep_own_sync(fence_context, seqno, parsed, bufs) {
            return Ok(());
        }
    }
    parsed.has_sync_input = true;
    let dep = super::sync::foreign_dependency(sync, fence, token)?;
    keep_foreign(sync, parsed, bufs, dep)
}

/// Keeps a foreign fence as a dependency, or waits for it now when the job's dependency
/// slots for foreign fences are taken.
pub fn keep_foreign<S: SyncBridge>(
    sync: &mut S,
    parsed: &mut CsParsed,
    bufs: &mut CsBuffers<'_>,
    dep: Option<Dependency>,
) -> Result<()> {
    let dep = match dep {
        Some(dep) => dep,
        None => return Ok(()),
    };

    if parsed.num_foreign < FOREIGN_KEEP.min(bufs.foreign.len()) {
        bufs.foreign[parsed.num_foreign] = Some(dep);
        parsed.num_foreign += 1;
        return Ok(());
    }

    if let Some(handle) = dep.dma_handle() {
        if !sync.fence_wait(handle, u64::MAX)? {
            return Err(Error::TimedOut);
        }
    }
    Ok(())
}

/// One producer often wrote several buffers used by the same submission. Keep
/// one reference and callback per distinct fence before considering a CPU wait.
pub fn keep_reservation_fence<S: SyncBridge>(
    sync: &mut S,
    token: u64,
    parsed: &mut CsParsed,
    bufs: &mut CsBuffers<'_>,
    fence: FenceHold,
) -> Result<()> {
    if sync.fence_is_stub(fence.handle()) {
        return Ok(());
    }
    if let Some((fence_context, seqno)) = sync.fence_own(fence.handle()) {
        if keep_own_sync(fence_context, seqno, parsed, bufs) {
            return Ok(());
        }
    }
    parsed.has_sync_input = true;
    if bufs.foreign[..parsed.num_foreign].iter().flatten().any(|dep| dep.dma_handle() == Some(fence.handle())) {
        return Ok(());
    }
    let dep = super::sync::foreign_dependency(sync, fence, token)?;
    let dep = match dep {
        Some(Dependency::Foreign { fence, watch }) => Some(Dependency::Reservation { fence, watch }),
        other => other,
    };
    keep_foreign(sync, parsed, bufs, dep)
}

/// Reads the BO_HANDLES array into entries; raw_id holds the GEM handle until resolved.
pub fn read_bo_handles<U: UserBridge>(
    user: &mut U,
    count: u32,
    pointer: u64,
    entries: &mut [BoListEntry],
) -> Result<()> {
    if entries.len() < count as usize {
        return Err(Error::InvalidArgument);
    }

    const STRIDE: usize = USER_ENTRY_BYTES as usize;
    let mut raw = [0u8; 16 * STRIDE];
    for (index, batch) in entries[..count as usize].chunks_mut(16).enumerate() {
        let address = pointer.checked_add((index * raw.len()) as u64).ok_or(Error::Fault)?;
        read_user(user, address, &mut raw[..batch.len() * STRIDE])?;
        for (entry, bytes) in batch.iter_mut().zip(raw.as_chunks::<STRIDE>().0) {
            *entry = BoListEntry { raw_id: get32(bytes, 0) as u64, priority: get32(bytes, 4) };
        }
    }
    Ok(())
}

/// Where the submit's buffers come from.
#[derive(Clone, Copy, Debug)]
pub enum BoSource<'a> {
    /// GEM handles from a BO_HANDLES chunk.
    Handles(&'a [BoListEntry]),
    /// Buffer ids from a BO_LIST list.
    Ids(&'a [BoListEntry]),
    None,
}

/// What the buffer phase hands to planning: the user fence address, the VM and the
/// fences already on the buffers (implicit synchronisation).
#[derive(Clone, Copy, Debug)]
pub struct Prepared {
    pub uf_address: Option<u64>,
    pub vm: VmBinding,
    pub entries: usize,
    pub implicit: [Option<FenceRef>; MAX_PLAN_DEPS],
    /// True when an unlisted VM_ALWAYS_VALID SDMA clear completed before this CS
    /// and still needs one cache invalidation on the target ring.
    pub clear_sync: bool,
    /// What vcn_v4_0_ring_patch_cs_in_place found in the VCN IBs.
    pub vcn: VcnCheck,
}

/// Resolve the exact set once, including the user fence, before taking Linux reservation locks.
pub fn resolve_buffers<S: MemoryStorage, B: MemoryBridge>(
    mm: &MemoryManager<S>,
    bridge: &mut B,
    file: FileId,
    parsed: &CsParsed,
    source: BoSource<'_>,
    entries: &mut [ReserveEntry],
) -> Result<usize> {
    resolve_with_lookup(parsed, source, entries, |handle| mm.lookup(bridge, file, handle), |id| mm.bo_ref(id))
}

/// The kernel lookup callbacks also retain each GEM reference in reservation order.
pub fn resolve_with_lookup(
    parsed: &CsParsed,
    source: BoSource<'_>,
    entries: &mut [ReserveEntry],
    mut lookup: impl FnMut(u32) -> Result<BoRef>,
    mut by_id: impl FnMut(BoId) -> Result<BoRef>,
) -> Result<usize> {
    let mut count = 0;

    let list = match source {
        BoSource::Handles(list) | BoSource::Ids(list) => list,
        BoSource::None => &[],
    };
    for item in list {
        let bo = match source {
            BoSource::Handles(_) => lookup(item.raw_id as u32)?,
            _ => by_id(item.id().ok_or(Error::NoEntry)?)?,
        };
        *entries.get_mut(count).ok_or(Error::InvalidArgument)? = ReserveEntry { bo, usage: Usage::Write };
        count += 1;
    }

    // amdgpu_cs_p1_user_fence: one GTT page, the fence inside it.
    if let Some((handle, offset)) = parsed.user_fence {
        let bo = lookup(handle).map_err(|_| Error::InvalidArgument)?;
        let gtt = crate::memory::bo::DOMAIN_GTT;
        if bo.size() != USER_FENCE_BO_BYTES || offset as u64 > USER_FENCE_BO_BYTES - USER_FENCE_BYTES {
            return Err(Error::InvalidArgument);
        }
        if bo.preferred_domains() != gtt && bo.allowed_domains() != gtt {
            return Err(Error::InvalidArgument);
        }
        *entries.get_mut(count).ok_or(Error::InvalidArgument)? = ReserveEntry { bo, usage: Usage::Write };
        count += 1;
    }

    Ok(count)
}

/// Resolve and validate under one memory lock for callers without an external reservation phase.
#[allow(clippy::too_many_arguments)]
pub fn prepare_buffers<S: MemoryStorage, B: MemoryBridge, F: FenceOps>(
    mm: &mut MemoryManager<S>,
    bridge: &mut B,
    fences: &mut F,
    file: FileId,
    parsed: &CsParsed,
    source: BoSource<'_>,
    entries: &mut [ReserveEntry],
    prepared: &mut Prepared,
) -> Result<Reservation> {
    let count = resolve_buffers(mm, bridge, file, parsed, source, entries)?;
    prepare_resolved_buffers(mm, bridge, fences, file, parsed, &entries[..count], prepared)
}

/// Validate the referenced buffers after acquiring their reservation locks. Only the IDs
/// and immutable creation flags from the earlier lookup are used across this boundary.
#[inline(never)]
pub fn prepare_resolved_buffers<S: MemoryStorage, B: MemoryBridge, F: FenceOps>(
    mm: &mut MemoryManager<S>,
    bridge: &mut B,
    fences: &mut F,
    file: FileId,
    parsed: &CsParsed,
    entries: &[ReserveEntry],
    prepared: &mut Prepared,
) -> Result<Reservation> {
    *prepared = Prepared::default();
    let user_fence = parsed.user_fence.map(|(_, offset)| {
        entries.last().map(|entry| (entry.bo.id, offset)).ok_or(Error::InvalidArgument)
    }).transpose()?;
    let reservation = mm.reserve(entries)?;
    mm.reserve_vm(file);
    if let Err(error) = mm.validate(bridge, fences, &reservation, entries) {
        mm.release(reservation);
        return Err(error);
    }

    // amdgpu_vm_validate: per-VM buffers evicted since the last CS come back first.
    if let Err(error) = mm.validate_vm(bridge, fences, file) {
        mm.release(reservation);
        return Err(error);
    }

    if let Some((id, offset)) = user_fence {
        // Validation establishes GTT residency. The command processor also needs
        // a GART address, which ordinary GEM buffers acquire only on demand.
        match mm.alloc_gart(bridge, id) {
            Ok(base) => prepared.uf_address = Some(base + u64::from(offset)),
            Err(error) => {
                mm.release(reservation);
                return Err(error);
            }
        }
    }

    let vm = match mm.vm(file) {
        Ok(vm) if vm.valid => vm,
        Ok(_) => {
            mm.release(reservation);
            return Err(Error::InvalidArgument);
        }
        Err(error) => {
            mm.release(reservation);
            return Err(error);
        }
    };
    prepared.vm = vm_binding(file, vm.root_physical, vm.tlb_sequence);

    // Explicit sync replaces client dependencies only. The driver still owns
    // the initial SDMA clear, including for unlisted VM_ALWAYS_VALID buffers.
    let mut implicit = 0;
    vm.pending_clears.for_each(|clear, _write| {
        let _ = add_fence(&mut prepared.implicit, &mut implicit, *clear, fences);
    });
    prepared.clear_sync = mm.take_clear_sync_pending(file).unwrap_or(false);
    for entry in entries {
        let mut overflow = false;
        let clear = mm.consume_kernel_fence(entry.bo.id, fences);
        let result = if entry.bo.flags() & create::EXPLICIT_SYNC != 0 {
            clear.map(|clear| {
                if let Some(clear) = clear {
                    overflow |= !add_fence(&mut prepared.implicit, &mut implicit, clear, fences);
                }
            })
        } else {
            let collected = mm.for_each_fence(entry.bo.id, |fence, _write| {
                overflow |= !add_fence(&mut prepared.implicit, &mut implicit, *fence, fences);
            });
            clear.and_then(|fence| {
                if let Some(clear) = fence {
                    overflow |= !add_fence(&mut prepared.implicit, &mut implicit, clear, fences);
                }
                collected
            })
        };
        if overflow || result.is_err() {
            mm.release(reservation);
            return Err(result.err().unwrap_or(Error::Busy));
        }
    }

    prepared.entries = entries.len();
    Ok(reservation)
}

/// What vcn_v4_0_ring_patch_cs_in_place found in a submit's VCN IBs: every instance
/// runs them, only instance 0 does (limit_sched), or they are malformed. The result
/// counts only when the entity sits on instance 1, as upstream skips instance 0.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VcnCheck {
    #[default]
    AnyInstance,
    FirstInstance,
    Invalid(Error),
}

/// The JPEG IB dwords prepare_video copies: the size of CsBuffers::staged.
pub fn jpeg_staged_dwords(parsed: &CsParsed, ibs: &[CsIb]) -> Result<usize> {
    let dwords: u64 =
        ibs[..parsed.num_ibs].iter().filter(|ib| ib.engine.0 == HW_IP_VCN_JPEG).map(|ib| (ib.bytes / 4) as u64).sum();

    // The copies live in the kernel IB pool (the DELAYED pool upstream): ENOMEM beyond it.
    if dwords * 4 > IB_POOL_BYTES {
        return Err(Error::OutOfMemory);
    }
    Ok(dwords as usize)
}

/// Dwords of a JPEG IB copied per read.
const STAGE_CHUNK_DWORDS: usize = 64;

/// One user IB read through its VM mapping, as amdgpu_cs_patch_ibs maps it.
struct IbReader<'a, S: MemoryStorage, B: MemoryBridge> {
    mm: &'a MemoryManager<S>,
    bridge: &'a mut B,
    file: FileId,
    ib: CsIb,
}

impl<S: MemoryStorage, B: MemoryBridge> crate::ip::vcn4::CsReader for IbReader<'_, S, B> {
    fn ib_value(&mut self, index: u32) -> Result<u32> {
        if index >= self.ib.bytes / 4 {
            return Ok(0);
        }
        self.read_u32(self.ib.va + index as u64 * 4)
    }

    fn mapped_bytes_from(&mut self, va: u64) -> Result<u64> {
        self.mm.mapped_bytes_from(self.file, va)
    }

    fn read_u32(&mut self, va: u64) -> Result<u32> {
        let mut bytes = [0u8; 4];
        self.mm.read_va(self.bridge, self.file, va, &mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    }
}

/// The parse_cs and patch_cs_in_place steps of amdgpu_cs_patch_ibs under the memory
/// lock: every VCN and JPEG IB must lie inside one mapping; JPEG IBs are copied into
/// bufs.staged and checked (amdgpu_jpeg_dec_parse_cs); VCN IBs decide prepared.vcn.
#[inline(never)]
pub fn prepare_video<S: MemoryStorage, B: MemoryBridge>(
    mm: &MemoryManager<S>,
    bridge: &mut B,
    file: FileId,
    parsed: &CsParsed,
    bufs: &mut CsBuffers<'_>,
    prepared: &mut Prepared,
) -> Result<()> {
    prepared.vcn = VcnCheck::AnyInstance;
    let mut cursor = 0;

    for ib in bufs.ibs[..parsed.num_ibs].iter().copied() {
        let ip = ib.engine.0;
        if ip != HW_IP_VCN_ENC && ip != HW_IP_VCN_JPEG {
            continue;
        }
        if mm.mapped_bytes_from(file, ib.va)? < ib.bytes as u64 {
            return Err(Error::InvalidArgument);
        }

        if ip == HW_IP_VCN_JPEG {
            let words = bufs.staged.get_mut(cursor..cursor + (ib.bytes / 4) as usize).ok_or(Error::InvalidArgument)?;
            let mut bytes = [0u8; STAGE_CHUNK_DWORDS * 4];
            let mut va = ib.va;
            for chunk in words.chunks_mut(STAGE_CHUNK_DWORDS) {
                let length = chunk.len() * 4;
                mm.read_va(bridge, file, va, &mut bytes[..length])?;
                for (index, word) in chunk.iter_mut().enumerate() {
                    let at = index * 4;
                    *word = u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
                }
                va += length as u64;
            }
            crate::ip::jpeg4::dec_parse_cs(words)?;
            cursor += words.len();
            continue;
        }

        // The first malformed IB decides, as upstream fails the submit there.
        if !matches!(prepared.vcn, VcnCheck::Invalid(_)) {
            let mut reader = IbReader { mm, bridge: &mut *bridge, file, ib };
            match crate::ip::vcn4::patch_cs_in_place(&mut reader) {
                Ok(true) => prepared.vcn = VcnCheck::FirstInstance,
                Ok(false) => {}
                Err(error) => prepared.vcn = VcnCheck::Invalid(error),
            }
        }
    }

    Ok(())
}

/// The VM a job runs in: the page directory entry of its root and its TLB sequence.
impl Default for Prepared {
    fn default() -> Prepared {
        Prepared {
            uf_address: None,
            vm: VmBinding::default(),
            entries: 0,
            implicit: [None; MAX_PLAN_DEPS],
            clear_sync: false,
            vcn: VcnCheck::AnyInstance,
        }
    }
}

fn vm_binding(file: FileId, root_physical: u64, tlb_sequence: u64) -> VmBinding {
    VmBinding { vm_id: file.0 as u64 + 1, pd_address: pde_entry(root_physical), generation: tlb_sequence }
}

/// Keep only the newest per timeline. Never discard a distinct dependency.
fn add_fence(
    list: &mut [Option<FenceRef>],
    count: &mut usize,
    fence: FenceRef,
    fences: &mut impl FenceOps,
) -> bool {
    for held in list.iter_mut().flatten() {
        if held.ring() == fence.ring() {
            if fence.seqno() > held.seqno() {
                *held = fence;
            }
            return true;
        }
    }
    if let Some(slot) = list.get_mut(*count) {
        *slot = Some(fence);
        *count += 1;
        return true;
    }

    // Only poll on overflow. A completed timeline must never crowd out a live one.
    if fences.is_signaled(&fence) {
        return true;
    }
    if let Some(done) = list.iter_mut().flatten().find(|held| fences.is_signaled(held)) {
        *done = fence;
        return true;
    }
    false
}

/// The engines and dependencies of a submit, decided under the device lock.
#[derive(Clone, Copy, Debug)]
pub struct Plan {
    context_generation: u64,
    /// A dependency wait may let recovery replace the context's backing memory.
    pub vram_lost: u32,
    pub gpu_reset: u32,
    /// Gang members: entity and IP type; the leader is the member of the last IB.
    pub gang: [Option<(usize, u32)>; GANG_SIZE],
    pub gang_size: usize,
    /// IB counts checked against the per-engine limits during planning.
    pub ib_counts: [usize; GANG_SIZE],
    pub leader: usize,
    /// Device fences every member's first job waits for (finished, or only scheduled).
    pub deps: [Option<(FenceRef, bool)>; JOB_DEPS_KEEP],
    /// Fences beyond the kept ones, waited for before the jobs are pushed.
    pub waits: [Option<FenceRef>; MAX_PLAN_DEPS],
    /// A VCN entity that must move to instance 0 before its jobs are pushed.
    pub vcn_limit: Option<usize>,
    /// True when an input syncobj, cross-entity chunk dep or cross-owner/kernel fence was
    /// consumed (even if already signaled), requiring cache/pipeline acquire on dispatch.
    pub external_sync: bool,
    /// Already-signaled cross-owner/kernel implicit fences consumed by this plan; pruned
    /// from the CS reservation's buffers once pushed so later submits skip redundant syncs.
    pub consumed_external: [Option<FenceRef>; 4],
}

impl Default for Plan {
    fn default() -> Plan {
        Plan {
            context_generation: 0,
            vram_lost: 0,
            gpu_reset: 0,
            gang: [None; GANG_SIZE],
            gang_size: 0,
            ib_counts: [0; GANG_SIZE],
            leader: 0,
            deps: [None; JOB_DEPS_KEEP],
            waits: [None; MAX_PLAN_DEPS],
            vcn_limit: None,
            external_sync: false,
            consumed_external: [None; 4],
        }
    }
}

/// amdgpu_ring_max_ibs; the ring types share the AMDGPU_HW_IP_* numbering.
pub const fn max_ibs(ip: u32) -> usize {
    match ip {
        HW_IP_GFX => MAX_IBS_GFX,
        HW_IP_COMPUTE => MAX_IBS_COMPUTE,
        HW_IP_VCN_JPEG => MAX_IBS_JPEG,
        _ => MAX_IBS_OTHER,
    }
}

/// secure_submission_supported of the rings an IP type runs on.
const fn secure_submission_supported(ip: u32) -> bool {
    match ip {
        HW_IP_GFX => true,
        HW_IP_VCN_ENC => crate::ip::gmc11::TMZ_ENABLED,
        _ => false,
    }
}

/// amdgpu_cs_ib_packet_size_max_dw: the CP and SDMA limit, or the larger video one.
const fn ib_packet_size_max_dw(ip: u32) -> u32 {
    match ip {
        HW_IP_GFX | HW_IP_COMPUTE | HW_IP_DMA | HW_IP_VPE => IB_PACKET_SIZE_MAX_DW,
        _ => MM_IB_PACKET_SIZE_MAX_DW,
    }
}

/// amdgpu_cs_job_idx, amdgpu_cs_p2_ib checks, amdgpu_cs_p2_dependencies and the owner
/// filter of amdgpu_sync_resv, under the device lock.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub fn plan_submit<B: ObjectBridge>(
    sched: &mut Scheduler,
    ctx: &mut ContextManager,
    bridge: &mut B,
    caller: &Caller,
    parsed: &CsParsed,
    bufs: &CsBuffers<'_>,
    prepared: &Prepared,
    plan: &mut Plan,
) -> Result<()> {
    let file = caller.file;
    ctx.check_submit(file, parsed.ctx_id)?;

    *plan = Plan {
        context_generation: ctx.generation(file, parsed.ctx_id).ok_or(Error::InvalidArgument)?,
        vram_lost: ctx.counters.vram_lost,
        gpu_reset: ctx.counters.gpu_reset,
        external_sync: parsed.has_sync_input || prepared.clear_sync,
        ..Plan::default()
    };
    let mut de_preempt = 0;

    for ib in &bufs.ibs[..parsed.num_ibs] {
        let ip = ib.engine.0;
        let entity = ctx.entity(sched, bridge, file, parsed.ctx_id, ib.engine)?;
        let member = match plan.gang[..plan.gang_size].iter().position(|m| m.map(|m| m.0) == Some(entity)) {
            Some(member) => member,
            None if plan.gang_size == GANG_SIZE => return Err(Error::InvalidArgument),
            None => {
                plan.gang[plan.gang_size] = Some((entity, ip));
                plan.gang_size += 1;
                plan.gang_size - 1
            }
        };

        plan.ib_counts[member] += 1;
        if plan.ib_counts[member] > max_ibs(ip)
            || ib.bytes < 4
            || ib.bytes & 3 != 0
            || ib.va & 3 != 0
            || ib.bytes / 4 > ib_packet_size_max_dw(ip)
        {
            return Err(Error::InvalidArgument);
        }
        // A secure IB needs a ring that runs them: gfx, and the VCN secure ring with TMZ.
        // Upstream fails the job's fence in amdgpu_ib_schedule; here the submit is refused.
        if ib.flags & IB_FLAG_SECURE != 0 && !secure_submission_supported(ip) {
            return Err(Error::InvalidArgument);
        }
        // The multimedia rings write no user fence (no_user_fence).
        if parsed.user_fence.is_some() && matches!(ip, HW_IP_VCN_ENC | HW_IP_VCN_JPEG) {
            return Err(Error::InvalidArgument);
        }
        // CE IBs are blocked unless debugging enables them (debug_enable_ce_cs).
        if ib.flags & IB_FLAG_CE != 0 {
            return Err(Error::InvalidArgument);
        }
        if ip == HW_IP_GFX && ib.flags & IB_FLAG_PREEMPT != 0 {
            de_preempt += 1;
            // Each GFX submit allows one preemptible IB.
            if de_preempt > 1 {
                return Err(Error::InvalidArgument);
            }
        }
        plan.leader = member;
    }

    let mut candidates = [None; MAX_PLAN_DEPS];
    let mut count = 0;
    for dep in &bufs.deps[..parsed.num_deps] {
        if let Some(fence) = ctx.fence(sched, bridge, file, dep.ctx, dep.engine, dep.seq)? {
            add_dep(&mut candidates, &mut count, fence, dep.scheduled)?;
        }
    }
    for dep in bufs.foreign[..parsed.num_foreign].iter().flatten() {
        if let Dependency::OwnSync { fence_context, seqno } = dep {
            if let Some(entity) = sched.entity_by_fence_context(*fence_context) {
                add_dep(&mut candidates, &mut count, Scheduler::fence_ref(entity, *seqno), false)?;
            } else {
                // Producing entity already closed (completed earlier on another context).
                plan.external_sync = true;
            }
        }
    }

    // Implicit sync skips fences of the same file (AMDGPU_SYNC_NE_OWNER), while still
    // noting cross-owner and kernel SDMA fences (even if already signaled) so the target
    // ring invalidates private L1/GLK/GLI caches before reading updated buffers.
    let mut consumed = 0usize;
    for fence in prepared.implicit.iter().flatten() {
        let owner = Scheduler::fence_entity(fence).and_then(|entity| ctx.entity_file(entity));
        if owner != Some(file) {
            plan.external_sync = true;
            if !sched.is_signaled(fence) {
                add_dep(&mut candidates, &mut count, *fence, false)?;
            } else if consumed < plan.consumed_external.len() {
                plan.consumed_external[consumed] = Some(*fence);
                consumed += 1;
            }
        }
    }

    let mut kept = 0;
    let mut waits = vcn_instance_limit(sched, prepared, plan)?;
    for (fence, scheduled) in candidates.iter().flatten() {
        // FIFO order protects only this entity. Another engine in a gang
        // still needs the dependency on the first engine's previous job.
        let own = plan.gang_size == 1 && Scheduler::fence_entity(fence) == plan.gang[0].map(|m| m.0);
        if !own {
            plan.external_sync = true;
        }
        if own || sched.is_signaled(fence) {
            continue;
        }
        if kept < JOB_DEPS_KEEP {
            plan.deps[kept] = Some((*fence, *scheduled));
            kept += 1;
        } else {
            plan.waits[waits] = Some(*fence);
            waits += 1;
        }
    }

    Ok(())
}

/// vcn_v4_0_ring_patch_cs_in_place and vcn_v4_0_limit_sched for the VCN member: the
/// entity takes its instance now; on instance 1 a stream only instance 0 runs (AV1 and
/// the codecs beyond H.264, HEVC and VP9) moves it there once its jobs are done, whose
/// last fence becomes a wait. Returns the waits planned.
fn vcn_instance_limit(sched: &mut Scheduler, prepared: &Prepared, plan: &mut Plan) -> Result<usize> {
    let Some((entity, _)) = plan.gang[..plan.gang_size].iter().flatten().find(|(_, ip)| *ip == HW_IP_VCN_ENC) else {
        return Ok(0);
    };
    let entity = *entity;

    // The first instance can decode anything.
    if sched.bind_entity(entity) == Some(RING_VCN0) {
        return Ok(0);
    }

    match prepared.vcn {
        VcnCheck::AnyInstance => Ok(0),
        VcnCheck::Invalid(error) => Err(error),
        VcnCheck::FirstInstance => {
            // If VCN0 is harvested, AV1 cannot be supported.
            if !sched.ring_ready(RING_VCN0) {
                return Err(Error::InvalidArgument);
            }
            plan.vcn_limit = Some(entity);
            match sched.last_fence(entity).filter(|fence| !sched.is_signaled(fence)) {
                Some(fence) => {
                    plan.waits[0] = Some(fence);
                    Ok(1)
                }
                None => Ok(0),
            }
        }
    }
}

fn add_dep(list: &mut [Option<(FenceRef, bool)>], count: &mut usize, fence: FenceRef, scheduled: bool) -> Result<()> {
    for (held, only_scheduled) in list.iter_mut().flatten() {
        if held.ring() == fence.ring() {
            // Scheduling a newer job does not complete its predecessor.
            *only_scheduled &= scheduled;
            if fence.seqno() > held.seqno() {
                *held = fence;
            }
            return Ok(());
        }
    }

    let slot = list.get_mut(*count).ok_or(Error::Busy)?;
    *slot = Some((fence, scheduled));
    *count += 1;
    Ok(())
}

/// The jobs of a submit once pushed: the leader's last fence (the user-visible handle),
/// every member's last fence and the leader's dma_fence handle (not referenced).
#[derive(Clone, Copy, Debug, Default)]
pub struct Submitted {
    pub leader: Option<FenceRef>,
    pub members: [Option<FenceRef>; GANG_SIZE],
    pub leader_dma: Option<u64>,
}

/// amdgpu_cs_submit under the device lock: each member's IBs become jobs of at most
/// MAX_IBS IBs on its entity, other members first and the leader last; the first job
/// pushed holds the foreign fences, the leader waits for the others to be scheduled.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub fn push_submit<B: ObjectBridge>(
    sched: &mut Scheduler,
    ctx: &mut ContextManager,
    s: &mut SubmitState,
    hw: &mut (impl Hardware + GpuMemory),
    bridge: &mut B,
    caller: &Caller,
    parsed: &CsParsed,
    bufs: &mut CsBuffers<'_>,
    prepared: &Prepared,
    plan: &Plan,
) -> Result<Submitted> {
    push_submit_with_fences(sched, ctx, s, hw, bridge, caller, parsed, bufs, prepared, plan, &mut |_, _, _| Ok(()))
}

/// Publish each accepted job while the scheduler owns its fence, before hardware
/// execution or any later job allocation can fail. Chunks on one timeline replace
/// older fences on that timeline in the reservation.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub fn push_submit_with_fences<B: ObjectBridge>(
    sched: &mut Scheduler,
    ctx: &mut ContextManager,
    s: &mut SubmitState,
    hw: &mut (impl Hardware + GpuMemory),
    bridge: &mut B,
    caller: &Caller,
    parsed: &CsParsed,
    bufs: &mut CsBuffers<'_>,
    prepared: &Prepared,
    plan: &Plan,
    publish: &mut impl FnMut(&FenceRef, u64, Usage) -> Result<()>,
) -> Result<Submitted> {
    // A plan can outlive the lock while waiting on a fence. Never submit an
    // IB from erased VRAM, even if the same context ID has since been reused.
    if plan.vram_lost != ctx.counters.vram_lost
        || ctx.generation(caller.file, parsed.ctx_id) != Some(plan.context_generation)
    {
        return Err(Error::Canceled);
    }
    if plan.gpu_reset != ctx.counters.gpu_reset {
        ctx.check_submit(caller.file, parsed.ctx_id)?;
    }
    if !s.accel_working {
        return Err(Error::Busy);
    }

    let ibs = &bufs.ibs[..parsed.num_ibs];
    let foreign = &mut bufs.foreign[..parsed.num_foreign];

    // Whole or nothing: every member's entity must take all of its jobs.
    for (index, member) in plan.gang[..plan.gang_size].iter().enumerate() {
        let (entity, _) = member.ok_or(Error::InvalidArgument)?;
        let jobs = plan.ib_counts[index].div_ceil(MAX_IBS);
        if !sched.can_accept(entity, jobs) {
            return Err(Error::Busy);
        }
        if caller.may_raise_priority {
            sched.mark_desktop(entity);
        }
    }

    if let Some(entity) = plan.vcn_limit {
        sched.restrict_entity(entity, 1 << RING_VCN0);
    }

    let order = (0..plan.gang_size).filter(|member| *member != plan.leader).chain(core::iter::once(plan.leader));
    let mut submitted = Submitted::default();
    let mut first_pushed: Option<FenceRef> = None;
    let mut firsts = [None; GANG_SIZE];

    for member in order {
        let (entity, ip) = plan.gang[member].ok_or(Error::InvalidArgument)?;
        let mut desc = JobDesc::default();
        let mut first_job = true;
        let mut pending = 0;
        let total = plan.ib_counts[member];
        let mut seen = 0;
        let mut staged_at = [0usize; MAX_IBS];
        let mut staged_cursor = 0;

        for ib in ibs {
            if ctx.entity(sched, bridge, caller.file, parsed.ctx_id, ib.engine)? != entity {
                continue;
            }
            desc.ibs[pending] = IbRef { gpu_address: ib.va, length_dw: ib.bytes / 4, flags: ib.flags };
            if ip == HW_IP_VCN_JPEG {
                staged_at[pending] = staged_cursor;
                staged_cursor += (ib.bytes / 4) as usize;
            }
            if ib.flags & IB_FLAG_PREAMBLE != 0 {
                desc.preamble_status |= PREAMBLE_IB_PRESENT;
            }
            pending += 1;
            seen += 1;

            if pending < MAX_IBS && seen < total {
                continue;
            }

            desc.num_ibs = pending;
            let last = seen == total;
            if member == plan.leader && last {
                if desc.preamble_status & PREAMBLE_IB_PRESENT != 0 && ctx.first_preamble(caller.file, parsed.ctx_id) {
                    desc.preamble_status |= PREAMBLE_IB_PRESENT_FIRST;
                }
                if let Some(address) = prepared.uf_address {
                    desc.user_fence = Some((address, sched.next_seq(entity)));
                }
            }

            // amdgpu_jpeg_dec_parse_cs ran on copies: the job runs the kernel's copies.
            let copies = if ip == HW_IP_VCN_JPEG {
                Some(stage_jpeg_ibs(hw, s, &mut desc, &staged_at, bufs.staged)?)
            } else {
                None
            };
            let pushed = push_job(
                sched,
                bridge,
                foreign,
                plan,
                entity,
                desc,
                prepared,
                first_job,
                member,
                &firsts,
                first_pushed,
            );
            if let Ok(fence) = &pushed {
                if let Some(dma) = sched.dma_fence(fence) {
                    publish(fence, dma, if member == plan.leader { Usage::Write } else { Usage::Read })?;
                }
            }
            let fence = match (pushed, copies) {
                (Ok(fence), Some(ib)) => {
                    sched.attach_pool_ib(&fence, ib)?;
                    fence
                }
                (Ok(fence), None) => fence,
                (Err(error), copies) => {
                    if let Some(ib) = copies {
                        s.ib_pool.release(&ib);
                    }
                    return Err(error);
                }
            };
            if first_job {
                firsts[member] = Some(fence);
                first_pushed.get_or_insert(fence);
            }
            submitted.members[member] = Some(fence);
            first_job = false;
            desc = JobDesc::default();
            pending = 0;
        }
    }

    sched.run(hw, s, bridge)?;

    submitted.leader = submitted.members[plan.leader];
    submitted.leader_dma = submitted.leader.and_then(|fence| sched.dma_fence(&fence));
    Ok(submitted)
}

/// IBs inside one pool piece start on the 256-byte boundary amdgpu_ib_get gives each IB.
const STAGED_IB_ALIGN_DW: u32 = 64;

/// Copies a JPEG job's checked IBs into one kernel pool piece and points the job at it
/// (the AMDGPU_IB_POOL_DELAYED copies of parse_cs rings).
fn stage_jpeg_ibs(
    hw: &mut (impl Hardware + GpuMemory),
    s: &mut SubmitState,
    desc: &mut JobDesc,
    staged_at: &[usize; MAX_IBS],
    staged: &[u32],
) -> Result<IbAlloc> {
    let total: u32 = desc.ibs[..desc.num_ibs].iter().map(|ib| ib.length_dw.next_multiple_of(STAGED_IB_ALIGN_DW)).sum();
    let alloc = s.alloc_ib(total)?;
    let mut offset = 0u32;

    for (index, ib) in desc.ibs[..desc.num_ibs].iter_mut().enumerate() {
        let start = staged_at[index];
        let words = staged.get(start..start + ib.length_dw as usize).ok_or(Error::InvalidArgument);
        if let Err(error) = words.and_then(|words| write_ib_at(hw, &alloc, offset, words)) {
            s.ib_pool.release(&alloc);
            return Err(error);
        }
        ib.gpu_address = alloc.gpu + offset as u64 * 4;
        offset += ib.length_dw.next_multiple_of(STAGED_IB_ALIGN_DW);
    }

    Ok(alloc)
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn push_job<B: ObjectBridge>(
    sched: &mut Scheduler,
    bridge: &mut B,
    foreign: &mut [Option<Dependency>],
    plan: &Plan,
    entity: usize,
    desc: JobDesc,
    prepared: &Prepared,
    first_job: bool,
    member: usize,
    firsts: &[Option<FenceRef>; GANG_SIZE],
    first_pushed: Option<FenceRef>,
) -> Result<FenceRef> {
    let mut desc = desc;
    if first_job && plan.external_sync {
        desc.explicit_sync = true;
    }
    let mut deps: [Option<Dependency>; MAX_DEPS] = [const { None }; MAX_DEPS];
    let mut count = 0;

    if first_job {
        for (fence, scheduled) in plan.deps.iter().flatten() {
            deps[count] = Some(if *scheduled { Dependency::Scheduled(*fence) } else { Dependency::Job(*fence) });
            count += 1;
        }
        match first_pushed {
            // The first job of the submit carries the foreign fences.
            None => {
                for foreign in foreign.iter_mut() {
                    if let Some(dep) = foreign.take() {
                        if matches!(dep, Dependency::OwnSync { .. }) {
                            continue;
                        }
                        // Other gang members depend on this first job being scheduled.
                        // Its external inputs must finish before those rings may start.
                        let dep = match dep {
                            Dependency::Reservation { fence, watch } if plan.gang_size > 1 => {
                                Dependency::Foreign { fence, watch }
                            }
                            dep => dep,
                        };
                        deps[count] = Some(dep);
                        count += 1;
                    }
                }
            }
            Some(first) => {
                deps[count] = Some(Dependency::Scheduled(first));
                count += 1;
            }
        }
        // The gang leader starts only once every other member was scheduled.
        if member == plan.leader {
            for (other, fence) in firsts.iter().enumerate() {
                if let (true, Some(fence)) = (other != member, fence) {
                    if Some(*fence) != first_pushed {
                        deps[count] = Some(Dependency::Scheduled(*fence));
                        count += 1;
                    }
                }
            }
        }
    }

    sched.push(bridge, entity, &desc, Some(prepared.vm), &mut deps, 0)
}

/// Reserve the exact timelines of this submission, including the VM even
/// for empty BO lists. The memory lock stays held until publication.
pub fn reserve_submit<S: MemoryStorage, F: FenceOps>(
    mm: &mut MemoryManager<S>,
    fences: Option<&mut F>,
    reservation: &Reservation,
    entries: &[ReserveEntry],
    file: FileId,
    plan: &Plan,
) -> Result<()> {
    let mut timelines = [0; GANG_SIZE];
    for (i, member) in plan.gang[..plan.gang_size].iter().enumerate() {
        let (entity, _) = member.ok_or(Error::InvalidArgument)?;
        timelines[i] = Scheduler::fence_ref(entity, 0).ring();
    }
    mm.reserve_fences(reservation, entries, file, &timelines[..plan.gang_size], fences)
}

/// Mirror the Linux reservation publication for every accepted job, even
/// when a later gang member or the initial ring dispatch fails.
pub fn publish_fence<S: MemoryStorage>(
    mm: &mut MemoryManager<S>,
    entries: &[ReserveEntry],
    file: FileId,
    fence: &FenceRef,
    usage: Usage,
) -> Result<()> {
    mm.file_mut(file)?.vm.fences.add_reserved(fence, Usage::Read)?;
    for entry in entries {
        mm.record_mut(entry.bo.id)?.fences.add_reserved(fence, usage)?;
    }
    Ok(())
}

/// Writes union drm_amdgpu_cs out.handle: the leader's sequence.
pub fn write_cs_out(arg: &mut [u8], submitted: &Submitted) {
    put64(arg, 0, submitted.leader.map(|fence| fence.seqno()).unwrap_or(0));
}

/// The absolute deadline of a UAPI timeout (amdgpu_gem_timeout): None waits forever.
pub fn deadline(timeout_ns: u64) -> Option<u64> {
    if (timeout_ns as i64) < 0 {
        None
    } else {
        Some(timeout_ns)
    }
}

/// What a wait ended with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WaitOutcome {
    /// Every fence (or, for any, one fence) signalled before the deadline.
    pub signaled: bool,
    pub first: Option<usize>,
}

/// Waits for held fences in slices, polling the device between slices so fences move
/// without interrupts. None entries count as already signalled.
#[inline(never)]
pub fn wait_holds<S: SyncBridge>(
    sync: &mut S,
    holds: &[Option<FenceHold>],
    all: bool,
    deadline: Option<u64>,
    poll: &mut dyn FnMut(),
) -> Result<WaitOutcome> {
    loop {
        let mut pending = None;
        for (index, hold) in holds.iter().enumerate() {
            let done = match hold {
                Some(hold) => sync.fence_signaled(hold.handle()),
                None => true,
            };
            match (done, all) {
                (true, false) => return Ok(WaitOutcome { signaled: true, first: Some(index) }),
                (false, _) if pending.is_none() => pending = Some(index),
                _ => {}
            }
        }

        let index = match pending {
            Some(index) => index,
            None => return Ok(WaitOutcome { signaled: all || holds.is_empty(), first: None }),
        };

        let now = sync.now_ns();
        let slice = match deadline {
            Some(end) if now >= end => return Ok(WaitOutcome { signaled: false, first: None }),
            Some(end) => (end - now).min(WAIT_SLICE_NS),
            None => WAIT_SLICE_NS,
        };

        if let Some(hold) = &holds[index] {
            sync.fence_wait(hold.handle(), slice)?;
        }
        poll();
    }
}

/// A fence's error after it signalled, as the wait ioctls return it.
pub fn fence_status<S: SyncBridge>(sync: &mut S, hold: &Option<FenceHold>) -> Result<()> {
    match hold {
        Some(hold) if sync.fence_error(hold.handle()) < 0 => {
            Err(Error::from_errno(sync.fence_error(hold.handle()) as i64))
        }
        _ => Ok(()),
    }
}

/// A drm_amdgpu_fence decoded: context id, engine and sequence.
pub type UserFence = (u32, Engine, u64);

/// struct drm_amdgpu_fence: ctx_id, ip_type, ip_instance, ring, seq_no.
pub fn decode_fence(bytes: &[u8]) -> UserFence {
    (get32(bytes, 0), (get32(bytes, 4), get32(bytes, 8), get32(bytes, 12)), get64(bytes, 16))
}

/// union drm_amdgpu_wait_cs in: handle, timeout, ip_type, ip_instance, ring, ctx_id.
pub fn decode_wait_cs(arg: &[u8]) -> Result<(u64, u64, Engine, u32)> {
    if arg.len() < WAIT_CS_ARG_BYTES {
        return Err(Error::InvalidArgument);
    }
    Ok((get64(arg, 0), get64(arg, 8), (get32(arg, 16), get32(arg, 20), get32(arg, 24)), get32(arg, 28)))
}

/// out.status of WAIT_CS: one while the submission is still busy.
pub fn write_wait_cs(arg: &mut [u8], signaled: bool) {
    arg[..WAIT_CS_ARG_BYTES].fill(0);
    put64(arg, 0, if signaled { 0 } else { 1 });
}

/// union drm_amdgpu_wait_fences in: fences, fence_count, wait_all, timeout_ns.
pub fn decode_wait_fences(arg: &[u8]) -> Result<(u64, u32, bool, u64)> {
    if arg.len() < WAIT_FENCES_ARG_BYTES {
        return Err(Error::InvalidArgument);
    }
    Ok((get64(arg, 0), get32(arg, 8), get32(arg, 12) != 0, get64(arg, 16)))
}

/// out of WAIT_FENCES: status one when signalled, and the first signalled index.
pub fn write_wait_fences(arg: &mut [u8], outcome: &WaitOutcome) {
    arg[..WAIT_FENCES_ARG_BYTES].fill(0);
    put32(arg, 0, outcome.signaled as u32);
    put32(arg, 4, outcome.first.map(|index| index as u32).unwrap_or(u32::MAX));
}

/// Reads one drm_amdgpu_fence of a WAIT_FENCES array.
pub fn read_user_fence<U: UserBridge>(user: &mut U, array: u64, index: u32) -> Result<UserFence> {
    let mut raw = [0u8; USER_FENCE_ENTRY_BYTES];
    read_user(user, array + index as u64 * USER_FENCE_ENTRY_BYTES as u64, &mut raw)?;
    Ok(decode_fence(&raw))
}

/// FENCE_TO_HANDLE in: the fence and what to make of it.
pub fn decode_fence_to_handle(arg: &[u8]) -> Result<(UserFence, u32)> {
    if arg.len() < FENCE_TO_HANDLE_ARG_BYTES {
        return Err(Error::InvalidArgument);
    }
    Ok((decode_fence(&arg[..USER_FENCE_ENTRY_BYTES]), get32(arg, USER_FENCE_ENTRY_BYTES)))
}

pub fn write_fence_to_handle(arg: &mut [u8], handle: u32) {
    put32(arg, 0, handle);
}

/// A held reference to a device fence for waiting, or None when it already signalled.
pub fn hold_fence<S: SyncBridge>(
    sync: &mut S,
    sched: &Scheduler,
    fence: Option<FenceRef>,
) -> Result<Option<FenceHold>> {
    match fence.and_then(|fence| sched.dma_fence(&fence)) {
        Some(handle) => FenceHold::get(sync, handle).map(Some),
        None => Ok(None),
    }
}
