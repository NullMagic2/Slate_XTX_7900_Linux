//! Module: slate_xtx::memory::bo
//! Purpose: buffer-object records, ids, domains and the creation flags they carry.
//! Created: 2026-12-09
//! Ported from: amdgpu_object.h struct amdgpu_bo, amdgpu_gem.h SETTABLE_MASK and the
//! amdgpu_drm.h domain and GEM_CREATE flags, Linux 7.4-rc6.
//! Architecture: manager.rs keeps one BoRecord per buffer in a fixed table and hands
//! callers BoId and BoRef values; the C GEM object carries the id, so a userspace
//! handle resolves to a record. Ids carry a generation, so a stale id never reaches
//! a reused record.

use crate::error::{Error, Result};
use crate::memory::bridge::{GemObject, SystemPages};
use crate::memory::extents::Chain;
use crate::memory::fences::FenceSet;
use crate::memory::gtt::GartRange;
use crate::uapi::file::FileId;

/// amdgpu_drm.h AMDGPU_GEM_DOMAIN_*.
pub const DOMAIN_CPU: u32 = 0x1;
pub const DOMAIN_GTT: u32 = 0x2;
pub const DOMAIN_VRAM: u32 = 0x4;
pub const DOMAIN_GDS: u32 = 0x8;
pub const DOMAIN_GWS: u32 = 0x10;
pub const DOMAIN_OA: u32 = 0x20;
pub const DOMAIN_DOORBELL: u32 = 0x40;
pub const DOMAIN_MASK: u32 =
    DOMAIN_CPU | DOMAIN_GTT | DOMAIN_VRAM | DOMAIN_GDS | DOMAIN_GWS | DOMAIN_OA | DOMAIN_DOORBELL;

/// The domains that hold ordinary memory; the others are special resources.
pub const DOMAIN_NORMAL: u32 = DOMAIN_CPU | DOMAIN_GTT | DOMAIN_VRAM;

/// amdgpu_drm.h AMDGPU_GEM_CREATE_*.
pub mod create {
    pub const CPU_ACCESS_REQUIRED: u64 = 1 << 0;
    pub const NO_CPU_ACCESS: u64 = 1 << 1;
    pub const CPU_GTT_USWC: u64 = 1 << 2;
    pub const VRAM_CLEARED: u64 = 1 << 3;
    pub const VRAM_CONTIGUOUS: u64 = 1 << 5;
    pub const VM_ALWAYS_VALID: u64 = 1 << 6;
    pub const EXPLICIT_SYNC: u64 = 1 << 7;
    pub const VRAM_WIPE_ON_RELEASE: u64 = 1 << 9;
    pub const ENCRYPTED: u64 = 1 << 10;
    pub const PREEMPTIBLE: u64 = 1 << 11;
    pub const DISCARDABLE: u64 = 1 << 12;
    pub const COHERENT: u64 = 1 << 13;
    pub const UNCACHED: u64 = 1 << 14;
    pub const EXT_COHERENT: u64 = 1 << 15;
    pub const GFX12_DCC: u64 = 1 << 16;

    /// Flags userspace may pass to GEM_CREATE (AMDGPU_GEM_CREATE_SETTABLE_MASK).
    pub const SETTABLE_MASK: u64 = CPU_ACCESS_REQUIRED
        | NO_CPU_ACCESS
        | CPU_GTT_USWC
        | VRAM_CLEARED
        | VM_ALWAYS_VALID
        | EXPLICIT_SYNC
        | VRAM_WIPE_ON_RELEASE
        | ENCRYPTED
        | GFX12_DCC
        | DISCARDABLE
        | COHERENT
        | UNCACHED
        | EXT_COHERENT;
}

/// Bytes of opaque metadata a buffer carries (drm_amdgpu_gem_metadata data[64]).
pub const METADATA_MAX_BYTES: usize = 256;
const METADATA_DWORDS: usize = METADATA_MAX_BYTES / 4;

/// Bits of the C-side id: generation above, slot + 1 below; zero names no buffer.
const ID_SLOT_BITS: u32 = 32;

/// A buffer id: table slot and the generation the slot had when it was created.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct BoId {
    pub slot: u32,
    pub generation: u32,
}

impl BoId {
    /// The value the C GEM object stores.
    pub const fn to_raw(self) -> u64 {
        ((self.generation as u64) << ID_SLOT_BITS) | (self.slot as u64 + 1)
    }

    pub const fn from_raw(raw: u64) -> Option<BoId> {
        let low = raw as u32;

        if low == 0 {
            return None;
        }

        Some(BoId { slot: low - 1, generation: (raw >> ID_SLOT_BITS) as u32 })
    }
}

/// Where a buffer currently lives.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Domain {
    /// No backing yet, or released.
    #[default]
    None,
    /// System pages the GPU does not reach (TTM_PL_SYSTEM).
    Cpu,
    /// System pages mapped for the GPU.
    Gtt,
    Vram,
    /// A range of an on-chip pool (GDS, GWS or OA); never moves, no memory behind it.
    OnChip(crate::memory::onchip::OnChip),
    /// Pages of the doorbell BAR (AMDGPU_PL_DOORBELL); never moves.
    Doorbell,
}

impl Domain {
    /// The AMDGPU_GEM_DOMAIN_* bit of the placement (0 when none).
    pub const fn bit(self) -> u32 {
        match self {
            Domain::None => 0,
            Domain::Cpu => DOMAIN_CPU,
            Domain::Gtt => DOMAIN_GTT,
            Domain::Vram => DOMAIN_VRAM,
            Domain::OnChip(crate::memory::onchip::OnChip::Gds) => DOMAIN_GDS,
            Domain::OnChip(crate::memory::onchip::OnChip::Gws) => DOMAIN_GWS,
            Domain::OnChip(crate::memory::onchip::OnChip::Oa) => DOMAIN_OA,
            Domain::Doorbell => DOMAIN_DOORBELL,
        }
    }
}

/// Life of a record: free, live (a GEM object exists), or released (the GEM object is
/// gone but jobs still hold or use the memory).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BoState {
    #[default]
    Free,
    Live,
    Released,
}

/// The current placement as callers see it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Placement {
    pub domain: Domain,
    /// VRAM byte offset of the first page, or 0 outside VRAM.
    pub offset: u64,
    /// True when VRAM pages form one run.
    pub contiguous: bool,
}

/// A copy of what CS and the ioctls need about a buffer, valid while the memory lock
/// is held; it holds no reference.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BoRef {
    pub id: BoId,
    size: u64,
    preferred: u32,
    allowed: u32,
    flags: u64,
    placement: Placement,
    gpu_address: Option<u64>,
}

impl BoRef {
    pub(crate) const fn from_parts(
        id: BoId,
        size: u64,
        preferred: u32,
        allowed: u32,
        flags: u64,
        placement: Placement,
        gpu_address: Option<u64>,
    ) -> BoRef {
        BoRef { id, size, preferred, allowed, flags, placement, gpu_address }
    }

    pub fn size(&self) -> u64 {
        self.size
    }

    pub fn preferred_domains(&self) -> u32 {
        self.preferred
    }

    pub fn allowed_domains(&self) -> u32 {
        self.allowed
    }

    pub fn flags(&self) -> u64 {
        self.flags
    }

    pub fn placement(&self) -> Placement {
        self.placement
    }

    /// MC address for kernel users: the VRAM address of a contiguous placement or the
    /// GART address of a bound one (amdgpu_bo_gpu_offset).
    pub fn gpu_address(&self) -> Option<u64> {
        self.gpu_address
    }
}

/// Opaque metadata set through GEM_METADATA (amdgpu_bo_set_metadata). Few buffers
/// carry it (shared and scanout ones), so it lives in its own small pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Metadata {
    pub in_use: bool,
    pub flags: u64,
    pub size_bytes: u32,
    pub data: [u32; METADATA_DWORDS],
}

impl Default for Metadata {
    fn default() -> Metadata {
        Metadata { in_use: false, flags: 0, size_bytes: 0, data: [0; METADATA_DWORDS] }
    }
}

/// One buffer.
#[derive(Debug, Default)]
pub struct BoRecord {
    pub generation: u32,
    pub state: BoState,
    pub gem: Option<GemObject>,
    pub pages: Option<SystemPages>,
    pub domain: Domain,
    pub vram: Chain,
    pub gart: GartRange,
    pub size: u64,
    pub alignment: u64,
    pub preferred: u32,
    pub allowed: u32,
    pub flags: u64,
    /// Tiling flags (amdgpu_bo_set_tiling_flags) and the metadata pool slot, 0 for none.
    pub tiling: u64,
    pub metadata: u32,
    /// Jobs that hold the buffer (pin_for_job) and kernel pins such as scanout.
    pub job_pins: u32,
    pub pins: u32,
    pub fences: FenceSet,
    /// Head of this buffer's mapping list in the VM mapping arena (0 when none).
    pub mappings: u32,
    /// The file whose VM a VM_ALWAYS_VALID buffer belongs to.
    pub vm_owner: Option<FileId>,
    /// Bumped each time the backing moves, so cached translations can be checked.
    pub moves: u64,
    /// Use clock of the last creation, validation or CPU fault; eviction takes the
    /// oldest first (TTM's LRU).
    pub last_use: u64,
    /// The reservation this buffer is part of, which eviction leaves alone.
    pub reserved_epoch: u64,
    /// Links of the use-ordered LRU list (slot + 1, 0 for none) and membership.
    /// When `in_released` is true, `lru_next` links the deferred-reap list instead.
    pub lru_prev: u32,
    pub lru_next: u32,
    pub in_lru: bool,
    pub in_released: bool,
    /// Backed by another device's dma-buf: never moved, never CPU-mapped by us.
    pub imported: bool,
    /// The newest clear or copy that wrote the backing; CPU faults wait for it as
    /// TTM's fault handler waits for the move fence.
    pub kernel_fence: Option<crate::submit::fence::FenceRef>,
    /// First unit of an on-chip pool range.
    pub onchip_start: u32,
    /// A pinned VRAM buffer's contents saved in system RAM for hibernation; written back
    /// to the same VRAM after resume (it cannot move, so it is never evicted).
    pub backup: Option<SystemPages>,
    /// The ledger client (index plus one) whose file created the buffer; 0 for none.
    pub client: u16,
    /// A ledger client (index plus one) other than the creator that holds a handle,
    /// a desktop client when one does; 0 for none. A window the display server shows
    /// is such a buffer.
    pub holder: u16,
    /// Its VRAM pages are counted in the ledger's shared desktop pages.
    pub shared_charged: bool,
    /// Remember the charge through DRM master changes, rollback and close.
    pub desktop_gtt: bool,
    /// Monotonic time of the last eviction or move back, 0 for never (RS07 hold time).
    pub moved_ns: u64,
    /// Prefers VRAM but sits in system memory after pressure; restore brings it back.
    pub evicted: bool,
    /// Its VRAM was charged to a dmem cgroup, so only its owner's own context may move
    /// it back (a worker would charge the worker's cgroup).
    pub restore_in_owner: bool,
    /// Kept in the scanout window of the kernel floor while it is pinned for display.
    pub scanout: bool,
    /// KFD exact-domain buffer: never silently spills to GTT on allocation or cannibalises same-client KFD VRAM.
    pub kfd_exact: bool,
    /// The dmem cgroup charge of the VRAM backing; it travels with the VRAM chain.
    pub dmem: Option<crate::reserve::ledger::DmemCharge>,
}

impl BoRecord {
    /// True for system pages that are snooped (no USWC request).
    pub fn cached(&self) -> bool {
        self.flags & create::CPU_GTT_USWC == 0
    }

    pub fn pages_count(&self) -> u64 {
        self.size >> crate::memory::vram::VRAM_PAGE_SHIFT
    }

    /// True when a job or kernel pin forbids moving the buffer.
    pub fn is_pinned(&self) -> bool {
        self.job_pins > 0 || self.pins > 0
    }
}

/// amdgpu_gem_are_domains_valid: ordinary domains may combine; a special domain must
/// be alone.
pub fn domains_are_valid(domains: u32) -> bool {
    let special = domains & DOMAIN_MASK & !DOMAIN_NORMAL;

    if special == 0 {
        return true;
    }

    domains & DOMAIN_NORMAL == 0 && special.is_power_of_two()
}

/// The allowed domains of a new buffer (amdgpu_bo_create): VRAM-only user buffers may
/// fall back to GTT unless they are discardable.
pub fn allowed_domains(preferred: u32, flags: u64) -> u32 {
    if preferred == DOMAIN_VRAM && flags & create::DISCARDABLE == 0 {
        preferred | DOMAIN_GTT
    } else {
        preferred
    }
}

/// Checks a GEM_METADATA payload size before it is stored.
pub fn check_metadata_size(size_bytes: u32) -> Result<()> {
    if size_bytes as usize > METADATA_MAX_BYTES {
        return Err(Error::InvalidArgument);
    }

    Ok(())
}
