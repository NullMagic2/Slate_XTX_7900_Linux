//! Module: slate_xtx::memory::bridge
//! Purpose: the kernel services the memory manager uses and the owners it keeps.
//! Created: 2026-12-09
//! Architecture: kernel/memory.rs implements MemoryBridge with one bridge call per
//! method (BAR 0 copies, HDP and TLB flushes, system page arrays, GEM objects); the
//! test doubles in tests/core/support implement it in memory. GemObject and SystemPages
//! are the typed owners of the C objects, counted like every other owner kind.

use crate::error::{Error, Result};
use crate::owners::{require_admission, BridgeObject, OwnerKind, ReleaseFn};
use crate::submit::fence::FenceRef;

/// Bytes packed per BAR copy when writing 64-bit entries, so the stack stays small.
const PACK_BYTES: usize = 512;
const ENTRY_BYTES: usize = 8;

/// Kernel services behind the memory manager. Every method is one bridge call.
pub trait MemoryBridge {
    /// Copies bytes into VRAM at a byte offset through BAR 0 (visible VRAM only).
    fn vram_write(&mut self, offset: u64, source: &[u8]) -> Result<()>;
    fn vram_read(&mut self, offset: u64, destination: &mut [u8]) -> Result<()>;
    /// Writes count copies of a 64-bit value, as page-table clears and VRAM clears need.
    fn vram_fill64(&mut self, offset: u64, value: u64, count: u64) -> Result<()>;
    /// Flushes HDP so CPU writes through BAR 0 reach VRAM before the GPU reads them.
    fn flush_hdp(&mut self) -> Result<()>;
    /// Invalidates the GART (VMID 0) translations on both hubs.
    fn flush_gart_tlb(&mut self) -> Result<()>;

    /// Allocates count zeroed system pages mapped for the device; cached selects
    /// write-back (snooped) instead of write-combined pages.
    fn pages_alloc(&mut self, count: u64, cached: bool) -> Result<u64>;

    /// Only the compositor may draw below the reusable page pool's normal low watermark.
    fn desktop_pages_alloc(&mut self, count: u64, cached: bool) -> Result<u64> {
        self.pages_alloc(count, cached)
    }

    /// Allocates system pages preferring physically contiguous high-order blocks
    /// (bypassing the scattered 4 KiB pool for aligned multi-page prefixes) so big-page
    /// GPU PTEs (64 KiB / 256 KiB / 2 MiB) stay aligned.
    fn pages_alloc_contiguous(&mut self, count: u64, cached: bool, desktop: bool) -> Result<u64> {
        if desktop {
            self.desktop_pages_alloc(count, cached)
        } else {
            self.pages_alloc(count, cached)
        }
    }
    /// Copies the bus addresses of pages [first, first + out.len()) into out.
    fn pages_bus_addresses(&mut self, handle: u64, first: u64, out: &mut [u64]) -> Result<()>;
    fn pages_write(&mut self, handle: u64, offset: u64, source: &[u8]) -> Result<()>;
    fn pages_read(&mut self, handle: u64, offset: u64, destination: &mut [u8]) -> Result<()>;

    /// Creates a GEM object of size bytes that carries id and has an mmap offset.
    /// The returned handle holds one reference for the caller.
    fn gem_create(&mut self, size: u64, id: u64) -> Result<u64>;
    /// Transfer the creation reference from the manager to a pending file handle.
    fn gem_take_creation(&mut self, gem: u64);
    /// Drops the reference gem_create returned.
    fn gem_put(&mut self, gem: u64);
    /// Returns the id of the object a userspace handle names; NoEntry when none.
    fn gem_lookup(&mut self, drm_file: u64, handle: u32) -> Result<u64>;
    /// The fake offset userspace passes to mmap for this object.
    fn gem_mmap_offset(&mut self, gem: u64) -> Result<u64>;
    /// Zaps every CPU mapping of the object, so the next access faults again.
    fn gem_unmap_cpu(&mut self, gem: u64);

    fn release_fn(&self) -> ReleaseFn;

    /// CLOCK_MONOTONIC in nanoseconds, for move hold times and the pressure state.
    fn now_ns(&mut self) -> u64;

    /// Charges VRAM to the calling task's dmem cgroup; None when the kernel has no
    /// dmem controller. NoSpace when the cgroup is at its dmem.max.
    fn dmem_charge(&mut self, bytes: u64) -> Result<Option<u64>> {
        let _ = bytes;
        Ok(None)
    }

    /// True when a charge's cgroup is under its effective dmem.min or dmem.low.
    fn dmem_protected(&mut self, charge: u64) -> bool {
        let _ = charge;
        false
    }

    /// Builds a cached page array from the emergency pool's budget, for an eviction
    /// the general allocator could not serve.
    fn pages_alloc_reserve(&mut self, count: u64, use_: crate::reserve::pool::ReserveUse) -> Result<u64> {
        let _ = (count, use_);
        Err(Error::OutOfMemory)
    }

    /// Running queues prevent a move. Scans only probe. Request suspension for
    /// a selected buffer only when no immediate alternative exists (UQ03).
    fn user_queues_active(&mut self, _file: crate::uapi::file::FileId, _suspend: bool) -> bool {
        false
    }

    /// The device slot this memory manager serves, so its objects count in its scope (TD01).
    fn scope(&self) -> Option<usize> {
        None
    }

    /// True once a copy engine (SDMA, from submit) takes clears and moves; until then
    /// they are CPU copies through BAR 0 and VRAM placements stay CPU visible.
    fn copy_engine_ready(&self) -> bool {
        false
    }

    /// Copies bytes between two MC addresses on the copy engine; returns its fence.
    fn engine_copy(&mut self, source: u64, destination: u64, bytes: u64) -> Result<FenceRef> {
        let _ = (source, destination, bytes);
        Err(Error::NoDevice)
    }

    /// engine_copy on the low-priority background entity, for the restore work (RS08).
    fn engine_copy_background(&mut self, source: u64, destination: u64, bytes: u64) -> Result<FenceRef> {
        self.engine_copy(source, destination, bytes)
    }

    /// Fills bytes at an MC address with a repeated 32-bit value; returns its fence.
    fn engine_fill(&mut self, destination: u64, value: u32, bytes: u64) -> Result<FenceRef> {
        let _ = (destination, value, bytes);
        Err(Error::NoDevice)
    }
}

/// A creation reference transferred under the memory lock. Publishing consumes it on
/// both success and failure. DRM PRIME import takes the DRM name mutex before calling
/// into the memory manager, so the handle must be installed after the manager unlocks.
#[must_use]
#[derive(Debug, PartialEq, Eq)]
pub struct PendingGem {
    drm_file: u64,
    gem: u64,
}

impl PendingGem {
    pub(crate) fn new<B: MemoryBridge>(bridge: &mut B, drm_file: u64, gem: u64) -> Self {
        bridge.gem_take_creation(gem);
        Self { drm_file, gem }
    }

    pub fn publish(self, publisher: &mut impl GemPublisher) -> Result<u32> {
        publisher.publish_gem(self.drm_file, self.gem)
    }

    pub(crate) fn discard(self, bridge: &mut impl MemoryBridge) {
        bridge.gem_put(self.gem);
    }
}

/// Only implemented by the unlocked kernel bridge and the test model.
pub trait GemPublisher {
    fn publish_gem(&mut self, drm_file: u64, gem: u64) -> Result<u32>;
}

/// Services the GEM ioctls use outside the memory lock: user copies may fault on a
/// mapping of one of the driver's own buffers, whose fault handler takes that lock.
pub trait UserBridge {
    /// Copies bytes to or from a userspace address of the calling process.
    fn copy_to_user(&mut self, user: u64, source: &[u8]) -> Result<()>;
    fn copy_from_user(&mut self, user: u64, destination: &mut [u8]) -> Result<()>;
    /// CLOCK_MONOTONIC in nanoseconds, the clock ioctl timeouts are absolute in.
    fn monotonic_ns(&mut self) -> u64;
    /// NoEntry unless the file has a sync object with this handle.
    fn syncobj_check(&mut self, drm_file: u64, handle: u32) -> Result<()>;
    /// Waits for the fence a sync object holds (drm_syncobj_find_fence, dma_fence_wait).
    fn syncobj_wait(&mut self, drm_file: u64, handle: u32) -> Result<()>;
    /// Installs a signalled fence in a sync object, at point when non-zero.
    fn syncobj_signal(&mut self, drm_file: u64, handle: u32, point: u64) -> Result<()>;
}

/// Writes 64-bit entries to VRAM in little-endian order, in stack-sized pieces.
pub fn write_entries<B: MemoryBridge>(bridge: &mut B, offset: u64, entries: &[u64]) -> Result<()> {
    let mut packed = [0u8; PACK_BYTES];
    let per_piece = PACK_BYTES / ENTRY_BYTES;
    let mut written = 0;

    for piece in entries.chunks(per_piece) {
        for (index, entry) in piece.iter().enumerate() {
            packed[index * ENTRY_BYTES..(index + 1) * ENTRY_BYTES].copy_from_slice(&entry.to_le_bytes());
        }

        let length = piece.len() * ENTRY_BYTES;
        bridge.vram_write(offset + written, &packed[..length])?;
        written += length as u64;
    }

    Ok(())
}

/// Reads one 64-bit entry from VRAM.
pub fn read_entry<B: MemoryBridge>(bridge: &mut B, offset: u64) -> Result<u64> {
    let mut bytes = [0u8; ENTRY_BYTES];
    bridge.vram_read(offset, &mut bytes)?;

    Ok(u64::from_le_bytes(bytes))
}

/// The C object behind a GEM buffer. The GEM core frees the GEM part when the last
/// reference goes; dropping this owner then frees the rest, or tells the bridge to
/// free it at that point when the buffer outlives the device.
#[derive(Debug)]
pub struct GemObject {
    object: BridgeObject,
}

impl GemObject {
    /// Creates the GEM object; the caller must hand the returned reference to a
    /// userspace handle or drop it with put_creation_reference.
    pub fn create<B: MemoryBridge>(bridge: &mut B, size: u64, id: u64) -> Result<GemObject> {
        require_admission()?;

        let handle = bridge.gem_create(size, id)?;
        let release = bridge.release_fn();
        let object = BridgeObject::adopt(OwnerKind::GemObject, handle, release).in_scope(bridge.scope());

        Ok(GemObject { object })
    }

    /// Takes ownership of a GEM object the bridge created on its own, as for an import.
    pub fn adopt<B: MemoryBridge>(bridge: &mut B, handle: u64) -> GemObject {
        let release = bridge.release_fn();

        GemObject { object: BridgeObject::adopt(OwnerKind::GemObject, handle, release).in_scope(bridge.scope()) }
    }

    pub fn handle(&self) -> u64 {
        self.object.handle()
    }

    /// Drops the reference gem_create returned; after this userspace handles keep
    /// the object alive.
    pub fn put_creation_reference<B: MemoryBridge>(&self, bridge: &mut B) {
        bridge.gem_put(self.object.handle());
    }
}

/// An array of DMA-mapped system pages backing a GTT buffer.
#[derive(Debug)]
pub struct SystemPages {
    object: BridgeObject,
    count: u64,
}

impl SystemPages {
    pub fn alloc<B: MemoryBridge>(bridge: &mut B, count: u64, cached: bool) -> Result<SystemPages> {
        if count == 0 {
            return Err(Error::InvalidArgument);
        }

        require_admission()?;

        let handle = bridge.pages_alloc(count, cached)?;
        Ok(Self::adopt(bridge, handle, count))
    }

    /// Cached pages from the emergency pool's use budget, for an eviction under memory
    /// pressure (RS01); the pool's refill replaces them later.
    pub fn alloc_reserve<B: MemoryBridge>(
        bridge: &mut B,
        count: u64,
        use_: crate::reserve::pool::ReserveUse,
    ) -> Result<SystemPages> {
        if count == 0 {
            return Err(Error::InvalidArgument);
        }

        require_admission()?;

        let handle = bridge.pages_alloc_reserve(count, use_)?;
        let release = bridge.release_fn();
        let object = BridgeObject::adopt(OwnerKind::SystemPages, handle, release).in_scope(bridge.scope());

        Ok(SystemPages { object, count })
    }

    /// Takes ownership of a page array the bridge built from an imported sg table.
    pub fn adopt<B: MemoryBridge>(bridge: &mut B, handle: u64, count: u64) -> SystemPages {
        let release = bridge.release_fn();

        let object = BridgeObject::adopt(OwnerKind::SystemPages, handle, release).in_scope(bridge.scope());

        SystemPages { object, count }
    }

    pub fn count(&self) -> u64 {
        self.count
    }

    pub fn handle(&self) -> u64 {
        self.object.handle()
    }

    /// Bus addresses of pages [first, first + out.len()).
    pub fn bus_addresses<B: MemoryBridge>(&self, bridge: &mut B, first: u64, out: &mut [u64]) -> Result<()> {
        let end = first.checked_add(out.len() as u64).ok_or(Error::InvalidArgument)?;

        if end > self.count {
            return Err(Error::InvalidArgument);
        }

        bridge.pages_bus_addresses(self.object.handle(), first, out)
    }
}
