//! Module: slate_xtx::submit::ctx
//! Purpose: GPU contexts: the per-file handle table, priorities and their permission,
//! lazily created scheduler entities per engine and ring, and the reset queries.
//! Created: 2026-12-09
//! Ported from: amdgpu_ctx.c (ctx_ioctl, alloc, free, query, query2, get_entity,
//! priority mapping, stable pstate) and the drm_amdgpu_ctx UAPI, Linux 7.4-rc6.
//! Architecture: one table per device keyed by (file, handle); entities belong to the
//! scheduler and are killed with the context, so queued jobs fail with ECANCELED.

use super::fence::FenceRef;
use super::sched::{Finished, Priority, Scheduler};
use super::state::{NUM_COMPUTE_RINGS, NUM_VCN_RINGS, RING_COMPUTE0, RING_GFX0, RING_JPEG, RING_SDMA0, RING_VCN0};
use crate::error::{Error, Result};
use crate::owners::objects::ObjectBridge;

/// Contexts per device across every file.
pub const MAX_CONTEXTS: usize = 128;

/// AMDGPU_HW_IP_* engines and their entity counts (amdgpu_ctx_num_entities): one gfx,
/// four compute, two DMA and one of every other type. Navi 31 has rings for gfx,
/// compute, DMA, the VCN unified queue (VCN_ENC) and JPEG; the others have none.
pub const HW_IP_GFX: u32 = 0;
pub const HW_IP_COMPUTE: u32 = 1;
pub const HW_IP_DMA: u32 = 2;
pub const HW_IP_UVD: u32 = 3;
pub const HW_IP_VCE: u32 = 4;
pub const HW_IP_UVD_ENC: u32 = 5;
pub const HW_IP_VCN_DEC: u32 = 6;
pub const HW_IP_VCN_ENC: u32 = 7;
pub const HW_IP_VCN_JPEG: u32 = 8;
pub const HW_IP_VPE: u32 = 9;
pub const HW_IP_NUM: u32 = 10;
pub const NUM_ENTITIES: [usize; HW_IP_NUM as usize] = [1, 4, 2, 1, 1, 1, 1, 1, 1, 1];
const MAX_ENTITY_NUM: usize = 4;

/// AMDGPU_CTX_OP_*.
pub const OP_ALLOC_CTX: u32 = 1;
pub const OP_FREE_CTX: u32 = 2;
pub const OP_QUERY_STATE: u32 = 3;
pub const OP_QUERY_STATE2: u32 = 4;
pub const OP_GET_STABLE_PSTATE: u32 = 5;
pub const OP_SET_STABLE_PSTATE: u32 = 6;

/// AMDGPU_CTX_*_RESET and QUERY2 flags.
pub const NO_RESET: u32 = 0;
pub const GUILTY_RESET: u32 = 1;
pub const INNOCENT_RESET: u32 = 2;
pub const UNKNOWN_RESET: u32 = 3;
pub const QUERY2_FLAGS_RESET: u64 = 1 << 0;
pub const QUERY2_FLAGS_VRAMLOST: u64 = 1 << 1;
pub const QUERY2_FLAGS_GUILTY: u64 = 1 << 2;
pub const QUERY2_FLAGS_RAS_CE: u64 = 1 << 3;
pub const QUERY2_FLAGS_RAS_UE: u64 = 1 << 4;
pub const QUERY2_FLAGS_RESET_IN_PROGRESS: u64 = 1 << 5;

/// AMDGPU_CTX_PRIORITY_*.
pub const PRIORITY_UNSET: i32 = -2048;
pub const PRIORITY_VERY_LOW: i32 = -1023;
pub const PRIORITY_LOW: i32 = -512;
pub const PRIORITY_NORMAL: i32 = 0;
pub const PRIORITY_HIGH: i32 = 512;
pub const PRIORITY_VERY_HIGH: i32 = 1023;

/// AMDGPU_CTX_STABLE_PSTATE_*.
pub const STABLE_PSTATE_FLAGS_MASK: u32 = 0xf;
pub const STABLE_PSTATE_NONE: u32 = 0;
pub const STABLE_PSTATE_PEAK: u32 = 4;

/// union drm_amdgpu_ctx: in is op, flags, ctx_id, priority; out overlays it.
pub const CTX_ARG_BYTES: usize = 16;

/// An engine as UAPI names it: AMDGPU_HW_IP_* type, instance and ring.
pub type Engine = (u32, u32, u32);

/// The file a context belongs to (the DRM file's id).
pub type FileId = u32;

/// amdgpu_ctx_priority_is_valid.
pub fn priority_is_valid(priority: i32) -> bool {
    matches!(
        priority,
        PRIORITY_UNSET | PRIORITY_VERY_LOW | PRIORITY_LOW | PRIORITY_NORMAL | PRIORITY_HIGH | PRIORITY_VERY_HIGH
    )
}

/// amdgpu_ctx_to_drm_sched_prio.
pub fn sched_priority(priority: i32) -> Priority {
    match priority {
        PRIORITY_VERY_LOW | PRIORITY_LOW => Priority::Low,
        PRIORITY_HIGH | PRIORITY_VERY_HIGH => Priority::High,
        _ => Priority::Normal,
    }
}

/// The rings an entity of (hw_ip, priority) may run on: high-priority compute gets the
/// first compute queue, which is the high-priority pipe queue (amdgpu_ctx_get_hw_prio).
/// The VCN unified rings are all AMDGPU_RING_PRIO_0, so a high or very high context
/// finds no scheduler for VCN_ENC and fails as drm_sched_entity_init does; the entity
/// binds to one instance at its first job (drm_sched_pick_best, no load balancing).
pub fn entity_rings(hw_ip: u32, priority: i32) -> Result<u32> {
    let high = matches!(priority, PRIORITY_HIGH | PRIORITY_VERY_HIGH);

    match hw_ip {
        HW_IP_GFX => Ok(1 << RING_GFX0),
        HW_IP_COMPUTE if high => Ok(1 << RING_COMPUTE0),
        HW_IP_COMPUTE => Ok((((1u32 << NUM_COMPUTE_RINGS) - 1) << RING_COMPUTE0) & !(1 << RING_COMPUTE0)),
        HW_IP_DMA => Ok(0b11 << RING_SDMA0),
        HW_IP_VCN_ENC if high => Err(Error::InvalidArgument),
        HW_IP_VCN_ENC => Ok(((1u32 << NUM_VCN_RINGS) - 1) << RING_VCN0),
        HW_IP_VCN_JPEG => Ok(1 << RING_JPEG),
        _ => Err(Error::InvalidArgument),
    }
}

/// Counters a reset or VRAM loss moves; contexts compare against them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceCounters {
    pub gpu_reset: u32,
    pub vram_lost: u32,
    pub in_reset: bool,
    /// RAS correctable and uncorrectable error counts (stay zero until OB03).
    pub ras_ce: u64,
    pub ras_ue: u64,
}

/// What the caller is allowed to ask for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Caller {
    pub file: FileId,
    /// capable(CAP_SYS_NICE) or drm_is_current_master.
    pub may_raise_priority: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Context {
    in_use: bool,
    generation: u64,
    file: FileId,
    id: u32,
    init_priority: i32,
    override_priority: i32,
    entities: [[Option<u16>; MAX_ENTITY_NUM]; HW_IP_NUM as usize],
    reset_counter: u32,
    reset_counter_query: u32,
    /// The VRAM-lost counter at creation; a context from before VRAM loss is dead.
    vram_lost: u32,
    ras_ce: u64,
    ras_ue: u64,
    stable_pstate: u32,
    /// A preamble IB was seen in an earlier submit (ctx->preamble_presented).
    preamble_presented: bool,
    /// Whether to reject new work. Hang history survives a successful GFX recovery.
    blocked: bool,
    /// One extra recovery is possible after proven progress within the cooldown.
    gfx_retry_spent: bool,
    /// Earliest time a new GFX recovery window may start.
    gfx_retry_after_ms: u64,
    /// Number of hangs attributed to this context, reported by QUERY_STATE.
    hangs: u32,
    /// Most recent reset classification for this context (GUILTY/INNOCENT/UNKNOWN).
    last_reset_status: u32,
    /// Process tgid that created this context, reported in wedged uevents (RC13).
    owner_pid: u64,
}

const EMPTY_CONTEXT: Context = Context {
    in_use: false,
    generation: 0,
    file: 0,
    id: 0,
    init_priority: 0,
    override_priority: PRIORITY_UNSET,
    entities: [[None; MAX_ENTITY_NUM]; HW_IP_NUM as usize],
    reset_counter: 0,
    reset_counter_query: 0,
    vram_lost: 0,
    ras_ce: 0,
    ras_ue: 0,
    stable_pstate: 0,
    preamble_presented: false,
    blocked: false,
    gfx_retry_spent: false,
    gfx_retry_after_ms: 0,
    hangs: 0,
    last_reset_status: NO_RESET,
    owner_pid: 0,
};

/// Power management hook for stable performance states; the SMU arrives with M09.
pub trait StablePstate {
    fn set(&mut self, _level: u32) -> Result<()> {
        Err(Error::InvalidArgument)
    }
}

/// No power management yet.
pub struct NoPstate;
impl StablePstate for NoPstate {}

/// Every context of a device.
#[derive(Debug)]
pub struct ContextManager {
    generation: u64,
    contexts: [Context; MAX_CONTEXTS],
    pub counters: DeviceCounters,
}

impl ContextManager {
    pub const EMPTY: ContextManager = ContextManager {
        generation: 0,
        contexts: [EMPTY_CONTEXT; MAX_CONTEXTS],
        counters: DeviceCounters { gpu_reset: 0, vram_lost: 0, in_reset: false, ras_ce: 0, ras_ue: 0 },
    };

    /// Empties the table in place.
    pub fn clear(&mut self) {
        for ctx in self.contexts.iter_mut() {
            *ctx = EMPTY_CONTEXT;
        }
        self.counters = DeviceCounters::default();
    }

    fn find(&self, file: FileId, id: u32) -> Option<usize> {
        self.contexts.iter().position(|ctx| ctx.in_use && ctx.file == file && ctx.id == id)
    }

    /// amdgpu_ctx_alloc: ids per file start at 1 (XA_FLAGS_ALLOC1).
    pub fn alloc(&mut self, caller: &Caller, priority: i32) -> Result<u32> {
        // The reset can start after the ioctl entry check. Do not hand out
        // a post-reset context before its mappings are ready.
        if self.counters.in_reset {
            return Err(Error::Again);
        }
        if priority > PRIORITY_NORMAL && !caller.may_raise_priority {
            return Err(Error::PermissionDenied);
        }

        let slot = self.contexts.iter().position(|ctx| !ctx.in_use).ok_or(Error::OutOfMemory)?;
        let id = (1..=u32::MAX).find(|id| self.find(caller.file, *id).is_none()).ok_or(Error::OutOfMemory)?;

        self.generation = self.generation.wrapping_add(1);
        self.contexts[slot] = Context {
            generation: self.generation,
            in_use: true,
            file: caller.file,
            id,
            init_priority: priority,
            override_priority: PRIORITY_UNSET,
            reset_counter: self.counters.gpu_reset,
            reset_counter_query: self.counters.gpu_reset,
            vram_lost: self.counters.vram_lost,
            ras_ce: self.counters.ras_ce,
            ras_ue: self.counters.ras_ue,
            stable_pstate: STABLE_PSTATE_NONE,
            ..EMPTY_CONTEXT
        };
        Ok(id)
    }

    /// amdgpu_ctx_free: kills the context's entities so queued jobs fail.
    pub fn free<B: ObjectBridge>(
        &mut self,
        sched: &mut Scheduler,
        bridge: &mut B,
        file: FileId,
        id: u32,
        done: &mut dyn FnMut(Finished),
    ) -> Result<()> {
        let slot = self.find(file, id).ok_or(Error::InvalidArgument)?;
        let entities = self.contexts[slot].entities;

        for entity in entities.iter().flatten().flatten() {
            sched.kill_entity(bridge, *entity as usize, done);
            let _ = sched.destroy_entity(*entity as usize);
        }

        self.contexts[slot] = EMPTY_CONTEXT;
        Ok(())
    }

    /// amdgpu_ctx_mgr_fini when a file closes: every context of it goes.
    pub fn close_file<B: ObjectBridge>(
        &mut self,
        sched: &mut Scheduler,
        bridge: &mut B,
        file: FileId,
        done: &mut dyn FnMut(Finished),
    ) {
        while let Some(slot) = self.contexts.iter().position(|ctx| ctx.in_use && ctx.file == file) {
            let id = self.contexts[slot].id;
            let _ = self.free(sched, bridge, file, id, done);
        }
        sched.forget_vm(u64::from(file) + 1);
    }

    /// amdgpu_ctx_get_entity: creates the entity of (hw_ip, ring) at first use.
    pub fn entity<B: ObjectBridge>(
        &mut self,
        sched: &mut Scheduler,
        bridge: &mut B,
        file: FileId,
        id: u32,
        engine: Engine,
    ) -> Result<usize> {
        let (hw_ip, instance, ring) = engine;
        let slot = self.find(file, id).ok_or(Error::InvalidArgument)?;

        if hw_ip >= HW_IP_NUM || instance != 0 {
            return Err(Error::InvalidArgument);
        }

        let count = NUM_ENTITIES[hw_ip as usize];
        if ring as usize >= count {
            return Err(Error::InvalidArgument);
        }

        if let Some(entity) = self.contexts[slot].entities[hw_ip as usize][ring as usize] {
            let entity = entity as usize;
            if let Some(error) = sched.entity_error(entity) {
                return Err(error);
            }
            return Ok(entity);
        }

        let ctx = self.contexts[slot];
        let priority = if ctx.override_priority == PRIORITY_UNSET { ctx.init_priority } else { ctx.override_priority };
        let rings = entity_rings(hw_ip, priority)?;
        let entity = sched.create_entity(bridge, sched_priority(priority), rings)?;
        self.contexts[slot].entities[hw_ip as usize][ring as usize] = Some(entity as u16);
        Ok(entity)
    }

    /// amdgpu_ctx_query: reports NO_RESET, GUILTY_RESET, INNOCENT_RESET or UNKNOWN_RESET.
    pub fn query(&mut self, file: FileId, id: u32) -> Result<(u64, u32, u32)> {
        let slot = self.find(file, id).ok_or(Error::InvalidArgument)?;
        let reset = self.counters.gpu_reset;
        let ctx = &mut self.contexts[slot];
        let status = if ctx.reset_counter_query == reset {
            NO_RESET
        } else if ctx.last_reset_status != NO_RESET {
            ctx.last_reset_status
        } else {
            UNKNOWN_RESET
        };
        ctx.reset_counter_query = reset;
        Ok((0, ctx.hangs, status))
    }

    /// amdgpu_ctx_query2: reset, VRAM loss, guilt, RAS errors and an ongoing reset.
    pub fn query2(&mut self, sched: &Scheduler, file: FileId, id: u32) -> Result<u64> {
        let slot = self.find(file, id).ok_or(Error::InvalidArgument)?;
        let counters = self.counters;
        let ctx = &mut self.contexts[slot];
        let mut flags = 0;

        if ctx.reset_counter != counters.gpu_reset {
            flags |= QUERY2_FLAGS_RESET;
        }
        if ctx.vram_lost != counters.vram_lost {
            flags |= QUERY2_FLAGS_VRAMLOST;
        }
        // RAS counts are reported once per change, as upstream updates them on query.
        if ctx.ras_ce != counters.ras_ce {
            flags |= QUERY2_FLAGS_RAS_CE;
            ctx.ras_ce = counters.ras_ce;
        }
        if ctx.ras_ue != counters.ras_ue {
            flags |= QUERY2_FLAGS_RAS_UE;
            ctx.ras_ue = counters.ras_ue;
        }
        let ctx = &self.contexts[slot];
        let guilty = ctx.hangs != 0
            || ctx
                .entities
                .iter()
                .flatten()
                .flatten()
                .any(|entity| sched.entity_error(*entity as usize) == Some(Error::TimedOut));
        if guilty {
            flags |= QUERY2_FLAGS_GUILTY;
        }
        if counters.in_reset {
            flags |= QUERY2_FLAGS_RESET_IN_PROGRESS;
        }

        Ok(flags)
    }

    /// amdgpu_sched_ioctl's context override (AMDGPU_SCHED_OP_CONTEXT_PRIORITY_OVERRIDE).
    pub fn override_priority(&mut self, sched: &mut Scheduler, file: FileId, id: u32, priority: i32) -> Result<()> {
        let slot = self.find(file, id).ok_or(Error::InvalidArgument)?;
        self.contexts[slot].override_priority = priority;

        let effective = if priority == PRIORITY_UNSET { self.contexts[slot].init_priority } else { priority };
        for entity in self.contexts[slot].entities.iter().flatten().flatten() {
            sched.set_priority(*entity as usize, sched_priority(effective));
        }
        Ok(())
    }

    fn stable_pstate(&mut self, file: FileId, id: u32, set: Option<u32>, power: &mut dyn StablePstate) -> Result<u32> {
        let slot = self.find(file, id).ok_or(Error::InvalidArgument)?;

        match set {
            None => Ok(self.contexts[slot].stable_pstate),
            Some(level) => {
                power.set(level)?;
                self.contexts[slot].stable_pstate = level;
                Ok(level)
            }
        }
    }

    /// Numeric context IDs and scheduler slots can both be recycled during a CPU wait.
    pub(super) fn generation(&self, file: FileId, id: u32) -> Option<u64> {
        self.find(file, id).map(|slot| self.contexts[slot].generation)
    }

    /// Reject blocked contexts and contexts from before a VRAM loss.
    pub fn check_submit(&self, file: FileId, id: u32) -> Result<()> {
        let slot = self.find(file, id).ok_or(Error::InvalidArgument)?;

        if self.contexts[slot].blocked || self.contexts[slot].vram_lost != self.counters.vram_lost {
            return Err(Error::Canceled);
        }
        Ok(())
    }

    /// Associates a process tgid with a freshly allocated context (RC13 wedged uevent).
    pub fn set_owner_pid(&mut self, file: FileId, id: u32, pid: u64) {
        if let Some(slot) = self.find(file, id) {
            self.contexts[slot].owner_pid = pid;
        }
    }

    /// Process tgid of the context owning entity, or 0 for kernel entities.
    pub fn entity_pid(&self, entity: usize) -> u64 {
        self.contexts
            .iter()
            .find(|ctx| ctx.in_use && ctx.entities.iter().flatten().flatten().any(|owned| *owned as usize == entity))
            .map(|ctx| ctx.owner_pid)
            .unwrap_or(0)
    }

    fn gfx_owner(&self, entity: usize) -> Option<usize> {
        self.contexts.iter().position(|ctx| {
            ctx.in_use && ctx.entities[HW_IP_GFX as usize].iter().flatten().any(|&id| id as usize == entity)
        })
    }

    /// Check before record_reset blocks the owner. A previous fatal reset must
    /// stay fatal, even if a different engine on that context was at fault.
    pub(crate) fn can_resume_gfx(&self, entity: usize, now_ms: u64, jobs: u8, desktop: bool) -> bool {
        self.gfx_owner(entity).is_some_and(|index| {
            let ctx = &self.contexts[index];
            // A compositor may be idle between frames. Allow the same single
            // extra retry as for a shared stall after proven local progress.
            let progress_retry = jobs != 0 && !ctx.gfx_retry_spent && (desktop || ctx.last_reset_status == INNOCENT_RESET);
            !ctx.blocked
                && ctx.vram_lost == self.counters.vram_lost
                && (now_ms >= ctx.gfx_retry_after_ms
                    || progress_retry
                    || (desktop && jobs >= super::sched::GFX_RECOVERY_WINDOW))
        })
    }

    /// Permit fresh work after the reset and ring test. Keep failed fences and
    /// reset reports intact. Bound retries without a lifetime ban for rare stalls.
    pub(crate) fn resume_gfx_context(&mut self, sched: &mut Scheduler, entity: usize, now_ms: u64) {
        const RETRY_INTERVAL_MS: u64 = 60_000;
        let Some(index) = self.gfx_owner(entity) else { return };
        if sched.reopen_gfx_entity(entity) {
            let ctx = &mut self.contexts[index];
            ctx.blocked = false;
            ctx.preamble_presented = false;
            ctx.gfx_retry_spent = now_ms < ctx.gfx_retry_after_ms;
            ctx.gfx_retry_after_ms = now_ms.saturating_add(RETRY_INTERVAL_MS);
        }
    }

    /// Records a completed reset: bumps counters and marks the guilty context vs
    /// innocent contexts, or UNKNOWN_RESET when guilt is unknown (RC11, RC12).
    pub fn record_reset(&mut self, guilty_entity: Option<usize>, vram_lost: bool, ras_ue: bool) {
        self.counters.gpu_reset = self.counters.gpu_reset.wrapping_add(1);
        if vram_lost {
            self.counters.vram_lost = self.counters.vram_lost.wrapping_add(1);
        }
        if ras_ue {
            self.counters.ras_ue = self.counters.ras_ue.wrapping_add(1);
        }

        for ctx in self.contexts.iter_mut() {
            if !ctx.in_use {
                continue;
            }
            let owns_guilty = guilty_entity.is_some_and(|entity| {
                ctx.entities.iter().flatten().flatten().any(|owned| *owned as usize == entity)
            });

            if owns_guilty {
                ctx.blocked = true;
                ctx.hangs = ctx.hangs.saturating_add(1);
                ctx.last_reset_status = GUILTY_RESET;
            } else if guilty_entity.is_some() {
                ctx.last_reset_status = INNOCENT_RESET;
            } else {
                ctx.last_reset_status = UNKNOWN_RESET;
            }
        }
    }

    /// amdgpu_ctx_get_fence: the fence of seq on the context's entity; None when it has
    /// signalled; ~0 names the newest; EINVAL for a sequence not handed out yet.
    pub fn fence<B: ObjectBridge>(
        &mut self,
        sched: &mut Scheduler,
        bridge: &mut B,
        file: FileId,
        id: u32,
        engine: Engine,
        seq: u64,
    ) -> Result<Option<FenceRef>> {
        let entity = self.entity(sched, bridge, file, id, engine)?;
        let seq = if seq == u64::MAX { sched.next_seq(entity).saturating_sub(1) } else { seq };

        if !sched.seq_issued(entity, seq) {
            return Err(Error::InvalidArgument);
        }

        let fence = Scheduler::fence_ref(entity, seq);
        Ok(if sched.is_signaled(&fence) { None } else { Some(fence) })
    }

    /// The file whose context owns an entity; None for kernel entities.
    pub fn entity_file(&self, entity: usize) -> Option<FileId> {
        self.contexts
            .iter()
            .find(|ctx| ctx.in_use && ctx.entities.iter().flatten().flatten().any(|owned| *owned as usize == entity))
            .map(|ctx| ctx.file)
    }

    /// True the first time a context submits a preamble IB.
    pub fn first_preamble(&mut self, file: FileId, id: u32) -> bool {
        match self.find(file, id) {
            Some(slot) if !self.contexts[slot].preamble_presented => {
                self.contexts[slot].preamble_presented = true;
                true
            }
            _ => false,
        }
    }

    pub fn contexts_in_use(&self) -> usize {
        self.contexts.iter().filter(|ctx| ctx.in_use).count()
    }
}

fn get32(arg: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([arg[offset], arg[offset + 1], arg[offset + 2], arg[offset + 3]])
}

fn put32(arg: &mut [u8], offset: usize, value: u32) {
    arg[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

/// amdgpu_ctx_ioctl on the copied-in union drm_amdgpu_ctx.
pub fn ioctl<B: ObjectBridge>(
    mgr: &mut ContextManager,
    sched: &mut Scheduler,
    bridge: &mut B,
    caller: &Caller,
    arg: &mut [u8],
    power: &mut dyn StablePstate,
    done: &mut dyn FnMut(Finished),
) -> Result<()> {
    if arg.len() < CTX_ARG_BYTES {
        return Err(Error::InvalidArgument);
    }

    let (op, flags, id) = (get32(arg, 0), get32(arg, 4), get32(arg, 8));
    let mut priority = get32(arg, 12) as i32;
    // Garbage priorities are accepted as NORMAL for backwards compatibility.
    if !priority_is_valid(priority) {
        priority = PRIORITY_NORMAL;
    }

    match op {
        OP_ALLOC_CTX | OP_FREE_CTX | OP_QUERY_STATE | OP_QUERY_STATE2 | OP_GET_STABLE_PSTATE if flags != 0 => {
            Err(Error::InvalidArgument)
        }
        OP_ALLOC_CTX => {
            let id = mgr.alloc(caller, priority)?;
            arg[..CTX_ARG_BYTES].fill(0);
            put32(arg, 0, id);
            Ok(())
        }
        OP_FREE_CTX => mgr.free(sched, bridge, caller.file, id, done),
        OP_QUERY_STATE => {
            let (state_flags, hangs, status) = mgr.query(caller.file, id)?;
            arg[..CTX_ARG_BYTES].fill(0);
            arg[..8].copy_from_slice(&state_flags.to_le_bytes());
            put32(arg, 8, hangs);
            put32(arg, 12, status);
            Ok(())
        }
        OP_QUERY_STATE2 => {
            let state_flags = mgr.query2(sched, caller.file, id)?;
            arg[..CTX_ARG_BYTES].fill(0);
            arg[..8].copy_from_slice(&state_flags.to_le_bytes());
            Ok(())
        }
        OP_GET_STABLE_PSTATE => {
            let level = mgr.stable_pstate(caller.file, id, None, power)?;
            arg[..CTX_ARG_BYTES].fill(0);
            put32(arg, 0, level);
            Ok(())
        }
        OP_SET_STABLE_PSTATE => {
            if flags & !STABLE_PSTATE_FLAGS_MASK != 0 || flags > STABLE_PSTATE_PEAK {
                return Err(Error::InvalidArgument);
            }
            mgr.stable_pstate(caller.file, id, Some(flags), power).map(|_| ())
        }
        _ => Err(Error::InvalidArgument),
    }
}
