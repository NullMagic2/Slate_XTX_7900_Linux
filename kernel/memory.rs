//! Module: slate_xtx_kernel::memory
//! Purpose: kernel side of the memory manager: storage, bridge calls, the per-device
//! memory lock and the entry points for files, GEM callbacks, faults and GEM ioctls.
//! Created: 2026-12-09
//! Architecture: a submodule of kernel/freestanding.rs, which declares the bridge
//! callbacks and exports thin entry points that land here. Each bound device gets one
//! MemoryManager in a slot behind a kernel mutex; tables live in kernel buffers. GEM
//! frees arrive without the lock and are queued in an atomic bitmap that the next
//! locked call, or the slot's work item, processes.

use core::cell::UnsafeCell;
use core::mem::{align_of, size_of};
use core::ops::{Deref, DerefMut};
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};

use slate_xtx::device::discovery::IpMap;
use slate_xtx::device::probe::{ProbeStage, ProbedDevice};
use slate_xtx::error::{Error, Result};
use slate_xtx::ip::gmc11::FLUSH_TYPE_LEGACY;
use slate_xtx::ip::soc21::flush_hdp;
use slate_xtx::ip::vmhub::{flush_tlb, GFXHUB_REGS, MMHUB_REGS};
use slate_xtx::ip::Hardware;
use slate_xtx::memory::bo::{BoId, BoRecord, Metadata};
use slate_xtx::memory::bridge::{GemPublisher, MemoryBridge, UserBridge};
use slate_xtx::memory::buddy::Buddy;
use slate_xtx::memory::extents::Extent;
use slate_xtx::memory::fences::FenceOps;
use slate_xtx::memory::gtt::{GartLayout, GTT_DEFAULT_RAM_DIVISOR};
use slate_xtx::memory::manager::{
    FileRecord, MemoryConfig, MemoryManager, MemoryParts, MemoryStorage, BO_CAPACITY, DIRECTORY_CAPACITY,
    EXTENT_CAPACITY, FILE_CAPACITY, MAPPING_CAPACITY, METADATA_CAPACITY,
};
use slate_xtx::memory::mappings::Mapping;
use slate_xtx::memory::placement::FaultTarget;
use slate_xtx::memory::vm::Directory;
use slate_xtx::memory::vram::VRAM_PAGE_SHIFT;
use slate_xtx::owners::{BridgeObject, OwnerKind, ReleaseFn};
use slate_xtx::reserve::ledger::{Client, KernelFloor, CLIENT_CAPACITY};
use slate_xtx::reserve::pool::ReserveUse;
use slate_xtx::uapi::file::FileId;
use slate_xtx::uapi::{gem, AmdgpuIoctl};

use crate::submit::JobFences;
use crate::{
    slate_xtx_bridge_alloc_buffer, slate_xtx_bridge_available_ram_bytes, slate_xtx_bridge_buffer_view,
    slate_xtx_bridge_copy_from_user, slate_xtx_bridge_copy_to_user, slate_xtx_bridge_delay_us,
    slate_xtx_bridge_doorbell_facts, slate_xtx_bridge_fault_insert_doorbell, slate_xtx_bridge_fault_insert_page,
    slate_xtx_bridge_fault_insert_vram, slate_xtx_bridge_memory_lock, slate_xtx_bridge_memory_unlock,
    slate_xtx_bridge_memory_work_cancel, slate_xtx_bridge_memory_work_queue, slate_xtx_bridge_mmio_copy_from,
    slate_xtx_bridge_mmio_copy_to, slate_xtx_bridge_mmio_fill64, slate_xtx_bridge_mmio_read32,
    slate_xtx_bridge_mmio_write32, slate_xtx_bridge_monotonic_ns, slate_xtx_bridge_pages_bus,
    slate_xtx_bridge_pages_copy_from, slate_xtx_bridge_pages_copy_to, slate_xtx_bridge_param_gtt_size_mb,
    slate_xtx_bridge_sleep_ms, slate_xtx_bridge_syncobj_check, slate_xtx_bridge_syncobj_signal,
    slate_xtx_bridge_syncobj_wait, slate_xtx_bridge_total_ram_bytes, slate_xtx_bridge_ugem_create,
    slate_xtx_bridge_ugem_detach, slate_xtx_bridge_ugem_handle_create, slate_xtx_bridge_ugem_lookup,
    slate_xtx_bridge_ugem_mmap_offset, slate_xtx_bridge_ugem_put, slate_xtx_bridge_ugem_take_creation,
    slate_xtx_bridge_ugem_unmap_cpu, MAX_DEVICES,
};
use slate_xtx::submit::copy::EngineOp;
use slate_xtx::submit::fence::FenceRef;

/// Bytes per MiB, for the gtt_size_mb parameter.
const MIB_SHIFT: u32 = 20;

/// Kernel buffers are kvzalloc'd with 8-byte-aligned data; records must not need more.
const KERNEL_BUFFER_ALIGN: usize = 8;

/// Largest kernel buffer the bridge hands out (SLATE_XTX_MAX_BUFFER_BYTES).
const KERNEL_BUFFER_MAX_BYTES: usize = 16 << 20;

/// GEM_OP copy-outs up to this size use the stack instead of a kernel buffer.
const STACK_STAGING_BYTES: usize = 64;

/// How long detach sleeps while a GEM free notification is still queueing work.
const DETACH_WAIT_MS: u32 = 1;

const PENDING_WORDS: usize = BO_CAPACITY / 64;

const SLOT_EMPTY: u8 = 0;
const SLOT_ATTACHED: u8 = 1;
const SLOT_DETACHING: u8 = 2;

use crate::status;

/// A typed array in one kernel buffer; every element is initialised on creation and
/// dropped before the buffer is freed.
pub struct KernelSlice<T> {
    object: BridgeObject,
    pointer: *mut T,
    length: usize,
}

impl<T: Default> KernelSlice<T> {
    pub fn new(length: usize) -> Result<KernelSlice<T>> {
        let bytes = length.checked_mul(size_of::<T>()).ok_or(Error::InvalidArgument)?;

        if length == 0 || bytes > KERNEL_BUFFER_MAX_BYTES || align_of::<T>() > KERNEL_BUFFER_ALIGN {
            return Err(Error::InvalidArgument);
        }

        // RC17 tracing: recovery must never get here; the count shows it if it does.
        crate::recovery::note_general_allocation();

        let mut handle = 0;
        // SAFETY: allocates a zeroed kernel buffer this slice will own.
        status(unsafe { slate_xtx_bridge_alloc_buffer(bytes as u64, &mut handle) })?;
        let object = BridgeObject::adopt_checked(OwnerKind::KernelBuffer, handle, release)?;

        let (mut address, mut size) = (0u64, 0u64);
        // SAFETY: handle is the live buffer just allocated; the bridge reports its data.
        unsafe { slate_xtx_bridge_buffer_view(handle, &mut address, &mut size) };
        let pointer = address as *mut T;

        for index in 0..length {
            // SAFETY: the buffer holds bytes >= length * size_of::<T>() bytes at an
            // 8-byte-aligned address (checked above), so each element slot is valid.
            unsafe { pointer.add(index).write(T::default()) };
        }

        Ok(KernelSlice { object, pointer, length })
    }
}

impl<T> Deref for KernelSlice<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        // SAFETY: pointer and length describe initialised elements this slice owns.
        unsafe { core::slice::from_raw_parts(self.pointer, self.length) }
    }
}

impl<T> DerefMut for KernelSlice<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as above, and &mut self gives exclusive access.
        unsafe { core::slice::from_raw_parts_mut(self.pointer, self.length) }
    }
}

impl<T> Drop for KernelSlice<T> {
    fn drop(&mut self) {
        // SAFETY: the elements are initialised and dropped once, before the owner frees
        // the buffer when self.object drops after this body.
        unsafe { core::ptr::drop_in_place(core::ptr::slice_from_raw_parts_mut(self.pointer, self.length)) };
        let _ = &self.object;
    }
}

/// Storage of a bound device: every table is a kernel buffer.
pub struct KernelStorage;

impl MemoryStorage for KernelStorage {
    type Words = KernelSlice<u64>;
    type Extents = KernelSlice<Extent>;
    type Bos = KernelSlice<BoRecord>;
    type Metadata = KernelSlice<Metadata>;
    type Mappings = KernelSlice<Mapping>;
    type Directories = KernelSlice<Directory>;
    type Files = KernelSlice<FileRecord>;
    type Clients = KernelSlice<Client>;
}

/// Frees memory owner kinds; everything else goes to the crate's release function.
fn release(kind: OwnerKind, handle: u64) {
    // SAFETY: handle came from the matching create call and its owner releases it once.
    unsafe {
        match kind {
            OwnerKind::GemObject => slate_xtx_bridge_ugem_detach(handle),
            OwnerKind::SystemPages => crate::memory_pool::release_pages(handle),
            OwnerKind::DmemCharge => crate::reserve::release_charge(handle),
            _ => crate::release(kind, handle),
        }
    }
}

/// Register access for HDP and TLB flushes.
struct KernelRegisters {
    bar: u64,
    vram: u64,
    map: *const IpMap,
}

impl Hardware for KernelRegisters {
    fn ip_map(&self) -> &IpMap {
        // SAFETY: map points at the IP map of the bound ProbedDevice in the device slot
        // table; detach runs before remove resets that device, so it outlives the slot.
        unsafe { &*self.map }
    }

    fn read_dword(&mut self, dword: u32) -> Result<u32> {
        crate::require_present(self.bar)?;
        let mut value = 0;
        // SAFETY: bar is the device's register mapping; the bridge bounds-checks dword.
        status(unsafe { slate_xtx_bridge_mmio_read32(self.bar, dword, &mut value) })?;
        Ok(value)
    }

    fn write_dword(&mut self, dword: u32, value: u32) -> Result<()> {
        crate::require_present(self.bar)?;
        // SAFETY: as above.
        status(unsafe { slate_xtx_bridge_mmio_write32(self.bar, dword, value) })
    }

    fn delay_us(&mut self, microseconds: u32) {
        // SAFETY: a plain kernel delay.
        unsafe { slate_xtx_bridge_delay_us(microseconds) }
    }

    fn vram_fill64(&mut self, offset: u64, value: u64, count: u64) -> Result<()> {
        crate::require_present(self.vram)?;
        // SAFETY: vram is the device's VRAM mapping; the bridge bounds-checks the range.
        status(unsafe { slate_xtx_bridge_mmio_fill64(self.vram, offset, value, count) })
    }
}

/// MemoryBridge of one bound device.
pub struct KernelMemory {
    pdev: u64,
    drm: u64,
    cookie: u64,
    registers: u64,
    vram: u64,
    /// The bound device's IP map; see KernelRegisters::ip_map.
    map: *const IpMap,
}

impl KernelMemory {
    fn registers(&self) -> KernelRegisters {
        KernelRegisters { bar: self.registers, vram: self.vram, map: self.map }
    }
}

impl MemoryBridge for KernelMemory {
    fn user_queues_active(&mut self, file: FileId, suspend: bool) -> bool {
        match crate::device_index(self.cookie) {
            Some(index) => crate::userq::queues_active(index, file, suspend),
            None => false,
        }
    }

    fn copy_engine_ready(&self) -> bool {
        crate::submit::engine_ready(self.cookie)
    }

    fn engine_copy(&mut self, source: u64, destination: u64, bytes: u64) -> Result<FenceRef> {
        crate::submit::engine_submit(self.cookie, EngineOp::Copy { source, destination }, bytes)
    }

    fn engine_copy_background(&mut self, source: u64, destination: u64, bytes: u64) -> Result<FenceRef> {
        crate::submit::engine_submit_background(self.cookie, EngineOp::Copy { source, destination }, bytes)
    }

    fn engine_fill(&mut self, destination: u64, value: u32, bytes: u64) -> Result<FenceRef> {
        crate::submit::engine_submit(self.cookie, EngineOp::Fill { destination, value }, bytes)
    }

    fn vram_write(&mut self, offset: u64, source: &[u8]) -> Result<()> {
        crate::require_present(self.vram)?;
        // SAFETY: the VRAM mapping outlives the slot; source is a live slice.
        status(unsafe { slate_xtx_bridge_mmio_copy_to(self.vram, offset, source.as_ptr(), source.len() as u64) })
    }

    fn vram_read(&mut self, offset: u64, destination: &mut [u8]) -> Result<()> {
        crate::require_present(self.vram)?;
        // SAFETY: as above; the bridge writes at most destination.len() bytes.
        let length = destination.len() as u64;
        status(unsafe { slate_xtx_bridge_mmio_copy_from(self.vram, offset, destination.as_mut_ptr(), length) })
    }

    fn vram_fill64(&mut self, offset: u64, value: u64, count: u64) -> Result<()> {
        self.registers().vram_fill64(offset, value, count)
    }

    fn flush_hdp(&mut self) -> Result<()> {
        // SAFETY: mb() has no arguments and only orders this CPU's accesses.
        unsafe { crate::slate_xtx_bridge_memory_barrier() };
        flush_hdp(&mut self.registers())
    }

    fn flush_gart_tlb(&mut self) -> Result<()> {
        // The GART write was already flushed through HDP. Serialize MES
        // submissions under the device lock, nested inside the memory lock.
        let index = crate::device_index(self.cookie).ok_or(Error::NoDevice)?;
        if !crate::recovery::mes_backoff_active(index) {
            if let Some(result) = crate::with_device(index, |bridge, device| {
                if !device.submit.mes.sched_ready {
                    return None;
                }
                Some(slate_xtx::device::probe::with_submission(bridge, device, |hw, s, _, _, _| {
                    slate_xtx::ip::mes11::flush_tlb(hw, s, 0, FLUSH_TYPE_LEGACY)
                }).flatten())
            }).flatten() {
                if result != Err(Error::TimedOut) {
                    return result;
                }
                crate::recovery::note_mes_timeout(index);
            }
        }
        if let Ok(Some(result)) = crate::try_with_device(index, |bridge, device| {
            let _ = slate_xtx::device::probe::gfxoff_control(bridge, device, false);
            let direct = slate_xtx::device::probe::with_submission(bridge, device, |hw, _, _, _, _| {
                flush_tlb(hw, &MMHUB_REGS, 0, FLUSH_TYPE_LEGACY)?;
                flush_tlb(hw, &GFXHUB_REGS, 0, FLUSH_TYPE_LEGACY)
            })
            .flatten();
            let _ = slate_xtx::device::probe::gfxoff_control(bridge, device, true);
            crate::power::poll(index, device);
            direct
        }) {
            return result;
        }
        let mut registers = self.registers();
        flush_tlb(&mut registers, &MMHUB_REGS, 0, FLUSH_TYPE_LEGACY)?;
        flush_tlb(&mut registers, &GFXHUB_REGS, 0, FLUSH_TYPE_LEGACY)
    }

    fn pages_alloc(&mut self, count: u64, cached: bool) -> Result<u64> {
        let index = self.cookie as usize - 1;

        crate::memory_pool::alloc_pages(index, self.pdev, self.cookie, count, cached, false, false)
    }

    fn desktop_pages_alloc(&mut self, count: u64, cached: bool) -> Result<u64> {
        crate::memory_pool::alloc_pages(self.cookie as usize - 1, self.pdev, self.cookie, count, cached, true, false)
    }

    fn pages_alloc_contiguous(&mut self, count: u64, cached: bool, desktop: bool) -> Result<u64> {
        crate::memory_pool::alloc_pages(self.cookie as usize - 1, self.pdev, self.cookie, count, cached, desktop, true)
    }

    fn now_ns(&mut self) -> u64 {
        // SAFETY: reads the monotonic clock.
        unsafe { slate_xtx_bridge_monotonic_ns() }
    }

    fn dmem_charge(&mut self, bytes: u64) -> Result<Option<u64>> {
        crate::reserve::dmem_charge(self.cookie, bytes)
    }

    fn dmem_protected(&mut self, charge: u64) -> bool {
        crate::reserve::dmem_protected(charge)
    }

    fn pages_alloc_reserve(&mut self, count: u64, use_: ReserveUse) -> Result<u64> {
        let index = self.cookie as usize - 1;

        crate::reserve::alloc_pages(index, count, use_)
    }

    fn pages_bus_addresses(&mut self, handle: u64, first: u64, out: &mut [u64]) -> Result<()> {
        // SAFETY: handle is a live SystemPages owner; the bridge bounds-checks the range.
        status(unsafe { slate_xtx_bridge_pages_bus(handle, first, out.as_mut_ptr(), out.len() as u64) })
    }

    fn pages_write(&mut self, handle: u64, offset: u64, source: &[u8]) -> Result<()> {
        // SAFETY: as above.
        status(unsafe { slate_xtx_bridge_pages_copy_to(handle, offset, source.as_ptr(), source.len() as u64) })
    }

    fn pages_read(&mut self, handle: u64, offset: u64, destination: &mut [u8]) -> Result<()> {
        let length = destination.len() as u64;
        // SAFETY: as above.
        status(unsafe { slate_xtx_bridge_pages_copy_from(handle, offset, destination.as_mut_ptr(), length) })
    }

    fn gem_create(&mut self, size: u64, id: u64) -> Result<u64> {
        let mut handle = 0;
        // SAFETY: drm is the registered device of this slot.
        status(unsafe { slate_xtx_bridge_ugem_create(self.drm, self.cookie, size, id, &mut handle) })?;
        Ok(handle)
    }

    fn gem_take_creation(&mut self, gem: u64) {
        // SAFETY: the manager holds the creation reference and its memory lock.
        unsafe { slate_xtx_bridge_ugem_take_creation(gem) }
    }

    fn gem_put(&mut self, gem: u64) {
        // SAFETY: drops the creation reference gem_create returned, once.
        unsafe { slate_xtx_bridge_ugem_put(gem) }
    }

    fn gem_lookup(&mut self, drm_file: u64, handle: u32) -> Result<u64> {
        let mut id = 0;
        // SAFETY: drm_file is an open file of this device.
        status(unsafe { slate_xtx_bridge_ugem_lookup(drm_file, handle, &mut id) })?;
        Ok(id)
    }

    fn gem_mmap_offset(&mut self, gem: u64) -> Result<u64> {
        let mut offset = 0;
        // SAFETY: gem is held by a live GemObject owner.
        status(unsafe { slate_xtx_bridge_ugem_mmap_offset(gem, &mut offset) })?;
        Ok(offset)
    }

    fn gem_unmap_cpu(&mut self, gem: u64) {
        // SAFETY: as above.
        unsafe { slate_xtx_bridge_ugem_unmap_cpu(gem) }
    }

    fn release_fn(&self) -> ReleaseFn {
        release
    }

    fn scope(&self) -> Option<usize> {
        crate::device_index(self.cookie)
    }
}

/// User copies and sync objects; used only outside the memory lock.
pub(crate) struct KernelUser;

impl GemPublisher for KernelUser {
    fn publish_gem(&mut self, drm_file: u64, gem: u64) -> Result<u32> {
        let mut handle = 0;
        // SAFETY: the ioctl holds the DRM file and PendingGem owns the creation reference.
        let result = unsafe { slate_xtx_bridge_ugem_handle_create(drm_file, gem, &mut handle) };
        unsafe { slate_xtx_bridge_ugem_put(gem) };
        status(result)?;
        Ok(handle)
    }
}

impl UserBridge for KernelUser {
    fn copy_to_user(&mut self, user: u64, source: &[u8]) -> Result<()> {
        // SAFETY: copy_to_user checks the user range; source is a live slice.
        status(unsafe { slate_xtx_bridge_copy_to_user(user, source.as_ptr(), source.len() as u64) })
    }

    fn copy_from_user(&mut self, user: u64, destination: &mut [u8]) -> Result<()> {
        let length = destination.len() as u64;
        // SAFETY: copy_from_user checks the user range and writes at most length bytes.
        status(unsafe { slate_xtx_bridge_copy_from_user(user, destination.as_mut_ptr(), length) })
    }

    fn monotonic_ns(&mut self) -> u64 {
        // SAFETY: reads the monotonic clock.
        unsafe { slate_xtx_bridge_monotonic_ns() }
    }

    fn syncobj_check(&mut self, drm_file: u64, handle: u32) -> Result<()> {
        // SAFETY: drm_file is the calling ioctl's open file.
        status(unsafe { slate_xtx_bridge_syncobj_check(drm_file, handle) })
    }

    fn syncobj_wait(&mut self, drm_file: u64, handle: u32) -> Result<()> {
        // SAFETY: as above; process context may sleep.
        status(unsafe { slate_xtx_bridge_syncobj_wait(drm_file, handle) })
    }

    fn syncobj_signal(&mut self, drm_file: u64, handle: u32, point: u64) -> Result<()> {
        // SAFETY: as above.
        status(unsafe { slate_xtx_bridge_syncobj_signal(drm_file, handle, point) })
    }
}

/// Everything the lock guards for one device.
pub struct MemoryState {
    pub manager: MemoryManager<KernelStorage>,
    pub bridge: KernelMemory,
    pub fences: JobFences,
}

/// One device's memory. The state word and the C mutex of the same index guard the cell.
struct MemorySlot {
    state: AtomicU8,
    /// GEM free notifications in flight; detach waits for them to finish.
    notifying: AtomicU32,
    max_pfn: AtomicU64,
    pending: [AtomicU64; PENDING_WORDS],
    any_pending: AtomicBool,
    any_faults: AtomicBool,
    /// GPU page faults from the interrupt work, recorded on the next memory-lock pass.
    faults: [FaultCell; FAULT_CELLS],
    inner: UnsafeCell<Option<MemoryState>>,
}

/// GPU page faults queued between two memory passes; a storm drops the excess (the jobs
/// still fail, only the record and log line are lost, and those are rate-limited anyway).
const FAULT_CELLS: usize = 8;
const FAULT_FREE: u8 = 0;
const FAULT_WRITING: u8 = 1;
const FAULT_READY: u8 = 2;

/// One queued fault; written lock-free by the interrupt work, which may not take the
/// memory lock (the memory lock is taken before the device lock).
struct FaultCell {
    state: AtomicU8,
    vm_id: AtomicU64,
    address: AtomicU64,
    /// status in the high half, vmhub in the low half.
    status_hub: AtomicU64,
    time_ms: AtomicU64,
}

impl FaultCell {
    /// A free cell; a function rather than a const, since a const with atomics would
    /// be copied fresh at every use.
    const fn empty() -> FaultCell {
        FaultCell {
            state: AtomicU8::new(FAULT_FREE),
            vm_id: AtomicU64::new(0),
            address: AtomicU64::new(0),
            status_hub: AtomicU64::new(0),
            time_ms: AtomicU64::new(0),
        }
    }
}

// SAFETY: inner is touched only while the C memory lock of the slot's index is held;
// work only by attach and detach, which probe and remove serialise per device.
unsafe impl Sync for MemorySlot {}

static SLOTS: [MemorySlot; MAX_DEVICES] = [const {
    MemorySlot {
        state: AtomicU8::new(SLOT_EMPTY),
        notifying: AtomicU32::new(0),
        max_pfn: AtomicU64::new(0),
        pending: [const { AtomicU64::new(0) }; PENDING_WORDS],
        any_pending: AtomicBool::new(false),
        any_faults: AtomicBool::new(false),
        faults: [const { FaultCell::empty() }; FAULT_CELLS],
        inner: UnsafeCell::new(None),
    }
}; MAX_DEVICES];

fn slot_of(cookie: u64) -> Option<(usize, &'static MemorySlot)> {
    let index = (cookie as usize).checked_sub(1)?;
    SLOTS.get(index).map(|slot| (index, slot))
}

/// Applies queued GEM frees and frees buffers whose jobs finished.
fn process_pending(slot: &MemorySlot, state: &mut MemoryState) {
    if slot.any_pending.swap(false, Ordering::AcqRel) {
        for (word_index, word) in slot.pending.iter().enumerate() {
            let mut bits = word.swap(0, Ordering::AcqRel);

            while bits != 0 {
                let bit = bits.trailing_zeros();
                bits &= bits - 1;

                let index = word_index * 64 + bit as usize;
                if let Some(id) = state.manager.live_id(index) {
                    state.manager.gem_released(&mut state.bridge, &mut state.fences, id);
                }
            }
        }
    }

    state.manager.reap(&mut state.bridge, &mut state.fences);
    if slot.any_faults.swap(false, Ordering::AcqRel) {
        record_faults(slot, state);
    }
}

/// Records queued GPU page faults in their VMs and logs them under the per-VM rate limit.
#[inline(never)]
fn record_faults(slot: &MemorySlot, state: &mut MemoryState) {
    for cell in slot.faults.iter() {
        if cell.state.load(Ordering::Acquire) != FAULT_READY {
            continue;
        }

        let vm_id = cell.vm_id.load(Ordering::Relaxed);
        let address = cell.address.load(Ordering::Relaxed);
        let status_hub = cell.status_hub.load(Ordering::Relaxed);
        let time_ms = cell.time_ms.load(Ordering::Relaxed);
        cell.state.store(FAULT_FREE, Ordering::Release);

        let (status, vmhub) = ((status_hub >> 32) as u32, status_hub as u32);
        let file = vm_id.checked_sub(1).map(|file| FileId(file as u32));
        // A file closed since the job ran records nothing and is reported unthrottled.
        let recorded = file.map(|file| state.manager.record_fault(file, address, status, vmhub, time_ms));
        if matches!(recorded, Some(Ok(false))) {
            continue;
        }

        crate::log(
            crate::LOG_WARNING,
            format_args!(
                "GPU page fault at {:#x} (status {:#x}, hub {}) in {}",
                address,
                status,
                vmhub,
                if matches!(recorded, Some(Ok(_))) { "a client VM" } else { "no known VM" }
            ),
        );
    }
}

/// Fault diagnostics must not wait for a client blocked on GPU completion.
/// No processing of pending frees, fence waits or reserve work here.
pub fn try_snapshot(index: usize, f: impl FnOnce(&mut MemoryState)) -> bool {
    let Some(slot) = SLOTS.get(index) else { return false };
    // SAFETY: index is valid. The caller has not yet acquired the device lock.
    if unsafe { crate::slate_xtx_bridge_memory_trylock(index as u32) } < 0 {
        return false;
    }
    // SAFETY: the memory mutex exclusively protects the attached state.
    let state = unsafe { &mut *slot.inner.get() };
    let result = state.as_mut().filter(|_| slot.state.load(Ordering::Acquire) == SLOT_ATTACHED).map(f);
    // SAFETY: paired with successful trylock above.
    unsafe { slate_xtx_bridge_memory_unlock(index as u32) };
    result.is_some()
}

/// Runs f with the device's memory state under its lock without pending/kick work;
/// used for short read-only lookups followed immediately by a full with_memory call.
pub fn with_memory_lookup<R>(index: usize, f: impl FnOnce(&mut MemoryState) -> R) -> Option<R> {
    let slot = SLOTS.get(index)?;

    if slot.state.load(Ordering::Acquire) != SLOT_ATTACHED {
        return None;
    }

    // SAFETY: index is a valid lock index; process context may sleep.
    if unsafe { slate_xtx_bridge_memory_lock(index as u32) } < 0 {
        return None;
    }

    // SAFETY: the memory lock of this index is held, so this thread alone uses the cell.
    let inner = unsafe { &mut *slot.inner.get() };
    let result = inner.as_mut().map(f);

    // SAFETY: releases the lock taken above.
    unsafe { slate_xtx_bridge_memory_unlock(index as u32) };

    result
}

/// Runs f with the device's memory state under its lock; None when not attached.
/// How long a placement waits for user queues to leave the hardware so their buffers
/// can make room: the suspend work's own bound on the queues' last fences, and a margin.
const QUEUES_LEAVING_MS: u64 = 12_000;
const QUEUES_LEAVING_STEP_MS: u32 = 4;

/// True while a placement may keep waiting for suspended queues; the first call starts
/// the clock.
pub fn queues_wait(deadline: &mut u64) -> bool {
    // SAFETY: a plain clock read.
    let now = unsafe { crate::slate_xtx_bridge_monotonic_ms() };

    if *deadline == 0 {
        *deadline = now.saturating_add(QUEUES_LEAVING_MS);
    }

    now < *deadline
}

/// One step of that wait, in process context without the memory lock.
pub fn queues_sleep() {
    // SAFETY: a plain sleep in process context.
    unsafe { slate_xtx_bridge_sleep_ms(QUEUES_LEAVING_STEP_MS) };
}

/// with_memory for a placement that must not fail while waiting can help. An eviction
/// that finds only buffers of a process with running user queues asks for their
/// suspension and fails; TTM waits on the eviction fence at that point. Here the lock is
/// dropped so the suspend work can run, and the placement is tried again.
pub fn with_memory_placing<R>(index: usize, mut f: impl FnMut(&mut MemoryState) -> Result<R>) -> Option<Result<R>> {
    let mut deadline = 0;

    loop {
        let (result, leaving) = with_memory(index, |state| {
            state.manager.take_suspension_requested();
            let result = f(state);
            let leaving = matches!(result, Err(Error::OutOfMemory)) && state.manager.take_suspension_requested();

            (result, leaving)
        })?;

        if !leaving || !queues_wait(&mut deadline) {
            return Some(result);
        }

        queues_sleep();
    }
}

pub fn with_memory<R>(index: usize, f: impl FnOnce(&mut MemoryState) -> R) -> Option<R> {
    let slot = SLOTS.get(index)?;

    if slot.state.load(Ordering::Acquire) != SLOT_ATTACHED {
        return None;
    }

    // SAFETY: index is a valid lock index; process context may sleep.
    if unsafe { slate_xtx_bridge_memory_lock(index as u32) } < 0 {
        return None;
    }

    // SAFETY: the memory lock of this index is held, so this thread alone uses the cell.
    let inner = unsafe { &mut *slot.inner.get() };
    let result = inner.as_mut().map(|state| {
        process_pending(slot, state);
        let result = f(state);

        // Buffers waiting to go back to VRAM keep the restore timer running.
        crate::reserve::kick(index, state);

        result
    });

    // SAFETY: releases the lock taken above.
    unsafe { slate_xtx_bridge_memory_unlock(index as u32) };

    result
}

/// The memory work (a C work item calling slate_xtx_rust_memory_work): processes GEM
/// frees no ioctl picked up. It is an entry point, not a callback by pointer, so the
/// stack check does not charge its depth to every indirect call.
pub fn memory_work(cookie: u64) {
    if let Some((index, _)) = slot_of(cookie) {
        if !crate::recovery::is_cpu_revoked(index) {
            let _ = with_memory(index, crate::reserve::restore);
        }

        // Outside the memory lock: replace emergency pages a buffer kept.
        crate::reserve::refill(index);
    }
}

/// Builds the manager for a probed device; called once probe has claimed it. Out of
/// line, so probe's frame does not grow by the manager's.
#[inline(never)]
pub fn attach(index: usize, cookie: u64, pdev: u64, device: &ProbedDevice) -> Result<()> {
    let slot = SLOTS.get(index).ok_or(Error::InvalidArgument)?;
    let layout = device.mc_layout.ok_or(Error::NoDevice)?;
    let kernel_vram = device.kernel_vram.ok_or(Error::NoDevice)?;
    let handle = |stage| device.objects.handle(stage).ok_or(Error::NoDevice);

    let bridge = KernelMemory {
        pdev,
        drm: handle(ProbeStage::DrmRegistered)?,
        cookie,
        registers: handle(ProbeStage::RegistersMapped)?,
        vram: handle(ProbeStage::VramMapped)?,
        map: &device.ip_map,
    };

    let vram_pages = layout.real_vram_size >> 12;
    let (mut doorbell_bus, mut doorbell_bytes) = (0, 0);
    // SAFETY: pdev is the bound device; the outputs are locals.
    unsafe { slate_xtx_bridge_doorbell_facts(pdev, &mut doorbell_bus, &mut doorbell_bytes) };
    let parts = MemoryParts::<KernelStorage> {
        vram_words: KernelSlice::new(Buddy::<KernelSlice<u64>>::storage_words(vram_pages))?,
        gtt_words: KernelSlice::new(Buddy::<KernelSlice<u64>>::storage_words(layout.user_gart_pages()))?,
        onchip_words: KernelSlice::new(slate_xtx::memory::onchip::ONCHIP_WORDS)?,
        doorbell_words: KernelSlice::new(
            slate_xtx::memory::doorbell::DoorbellPool::<KernelSlice<u64>>::storage_words(doorbell_bytes),
        )?,
        extents: KernelSlice::new(EXTENT_CAPACITY)?,
        bos: KernelSlice::new(BO_CAPACITY)?,
        metadata: KernelSlice::new(METADATA_CAPACITY)?,
        mappings: KernelSlice::new(MAPPING_CAPACITY)?,
        directories: KernelSlice::new(DIRECTORY_CAPACITY)?,
        files: KernelSlice::new(FILE_CAPACITY)?,
        clients: KernelSlice::new(CLIENT_CAPACITY)?,
    };

    // SAFETY: a plain read of the system RAM size.
    let ram = unsafe { slate_xtx_bridge_total_ram_bytes() };
    // gtt_size_mb overrides the default of half of RAM (amdgpu_ttm_init with amdgpu_gtt_size).
    // SAFETY: reads a module parameter.
    let gtt_limit = match unsafe { slate_xtx_bridge_param_gtt_size_mb() } {
        size if size >= 0 => (size as u64) << MIB_SHIFT,
        _ => ram / GTT_DEFAULT_RAM_DIVISOR,
    };
    let reserved = kernel_vram.taken_ranges();

    // The kernel floor with its scanout window (RS02); without room for the window the
    // manager starts without one rather than not at all.
    let floor = KernelFloor::plan(&kernel_vram, layout.real_vram_size).unwrap_or_else(|error| {
        crate::log(crate::LOG_WARNING, format_args!("no scanout window in the kernel floor: {:?}", error));
        KernelFloor::default()
    });
    let reserved_vram = crate::reserve::reserved_vram_param();
    let config = MemoryConfig {
        vram_bytes: layout.real_vram_size,
        visible_bytes: layout.visible_vram_size,
        reserved: &reserved,
        vram_start: layout.vram_start,
        vram_base_offset: layout.vram_base_offset,
        max_pfn: layout.max_pfn,
        gart: GartLayout {
            gart_start: layout.gart_start,
            gart_pages: layout.user_gart_pages(),
            table_offset: device.gmc.gart_table,
            dummy_page: device.gmc.dummy_page,
        },
        gtt_limit_bytes: gtt_limit,
        doorbell_bus,
        doorbell_bytes,
        floor,
        reserved_vram,
    };

    // One 4K RGBA frame per caching mode, bounded on small hosts and small GTTs.
    let per_type = (32 * slate_xtx::reserve::pool::PAGES_PER_MIB)
        .min(slate_xtx::memory::pool::pool_cap_pages(ram) / 4)
        .min(gtt_limit / 4096 / 16);
    let mut manager = MemoryManager::new(parts, &config)?;
    manager.set_desktop_gtt_reserve(per_type * 2);
    if let Err(error) = crate::memory_pool::attach(index, cookie, pdev, per_type) {
        crate::memory_pool::detach(index);
        return Err(error);
    }

    for word in slot.pending.iter() {
        word.store(0, Ordering::Relaxed);
    }

    // SAFETY: the slot is EMPTY, so no other thread reads these cells; the lock is
    // still taken so a racing fault on a stale object waits for a consistent slot.
    unsafe {
        slate_xtx_bridge_memory_lock(index as u32);
        *slot.inner.get() = Some(MemoryState { manager, bridge, fences: JobFences::locked(index) });
        slate_xtx_bridge_memory_unlock(index as u32);
    }

    slot.max_pfn.store(layout.max_pfn, Ordering::Relaxed);
    slot.state.store(SLOT_ATTACHED, Ordering::Release);

    Ok(())
}

/// Tears the manager down before remove: zaps CPU mappings, orphans GEM objects that
/// files still hold and frees every table. Safe to call when never attached.
pub fn detach(index: usize) {
    let slot = match SLOTS.get(index) {
        Some(slot) => slot,
        None => return,
    };

    if slot.state.compare_exchange(SLOT_ATTACHED, SLOT_DETACHING, Ordering::AcqRel, Ordering::Acquire).is_err() {
        return;
    }

    // A free notification may be about to queue the work item; let it finish first.
    while slot.notifying.load(Ordering::Acquire) != 0 {
        // SAFETY: process context may sleep.
        unsafe { slate_xtx_bridge_sleep_ms(DETACH_WAIT_MS) };
    }

    // SAFETY: no notification queues the work any more (DETACHING), and the work takes
    // the memory lock, so it is cancelled before that lock is taken.
    unsafe { slate_xtx_bridge_memory_work_cancel(index as u32) };

    // SAFETY: index is valid; the lock serialises against faults and file closes.
    unsafe { slate_xtx_bridge_memory_lock(index as u32) };

    // SAFETY: the memory lock is held.
    let inner = unsafe { &mut *slot.inner.get() };
    if let Some(state) = inner.as_mut() {
        state.manager.shutdown(&mut state.bridge);
    }
    *inner = None;
    for cell in slot.faults.iter() {
        cell.state.store(FAULT_FREE, Ordering::Release);
    }

    // SAFETY: releases the lock taken above.
    unsafe { slate_xtx_bridge_memory_unlock(index as u32) };

    // Every buffer is gone, so the pool's pages can go back to the kernel now.
    crate::memory_pool::detach(index);

    slot.state.store(SLOT_EMPTY, Ordering::Release);
}

/// GEM free notification from any context: queue the id for the next locked call.
pub fn gem_free(cookie: u64, raw: u64) {
    let (index, slot) = match slot_of(cookie) {
        Some(found) => found,
        None => return,
    };
    let id = match BoId::from_raw(raw) {
        Some(id) if (id.slot as usize) < BO_CAPACITY => id,
        _ => return,
    };

    slot.notifying.fetch_add(1, Ordering::AcqRel);

    if slot.state.load(Ordering::Acquire) == SLOT_ATTACHED {
        slot.pending[id.slot as usize / 64].fetch_or(1 << (id.slot % 64), Ordering::AcqRel);
        slot.any_pending.store(true, Ordering::Release);

        // SAFETY: detach waits for notifying to reach zero before it cancels the work,
        // and the state was ATTACHED after this thread raised notifying.
        unsafe { slate_xtx_bridge_memory_work_queue(index as u32) };
    }

    slot.notifying.fetch_sub(1, Ordering::AcqRel);
}

pub fn file_open(cookie: u64, drm_file: u64) -> Result<FileId> {
    let (index, _) = slot_of(cookie).ok_or(Error::NoDevice)?;

    with_memory(index, |state| {
        let file = state.manager.file_open(&mut state.bridge, drm_file).inspect_err(|error| {
            crate::log(crate::LOG_WARNING, format_args!("file open: VM root not created: {:?}", error));
        })?;

        if let Err(error) = crate::reserve::open_client(state, file) {
            crate::log(crate::LOG_WARNING, format_args!("file open: reserve client refused: {:?}", error));
            state.manager.file_close(&mut state.bridge, &mut state.fences, file);
            return Err(error);
        }

        Ok(file)
    })
    .unwrap_or(Err(Error::NoDevice))
}

pub fn file_close(cookie: u64, file: u32) {
    if let Some((index, _)) = slot_of(cookie) {
        let _ = with_memory(index, |state| {
            let file = FileId(file);
            if crate::reserve::display_owner(index).is_some_and(|pid| state.manager.closes_last_process_file(file, pid)) {
                crate::reserve::forget_display_user(index);
            }
            state.manager.file_close(&mut state.bridge, &mut state.fences, file);
        });
    }
}

pub fn gem_open(cookie: u64, file: u32, raw: u64) {
    if let (Some((index, _)), Some(id)) = (slot_of(cookie), BoId::from_raw(raw)) {
        let _ = with_memory(index, |state| state.manager.gem_opened(FileId(file), id));
    }
}

pub fn gem_close(cookie: u64, file: u32, raw: u64) {
    let (index, id) = match (slot_of(cookie), BoId::from_raw(raw)) {
        (Some((index, _)), Some(id)) => (index, id),
        _ => return,
    };

    let mut fences = UnmapFences { jobs: JobFences::unlocked(index), pending: None };
    let mut deadline = None;
    loop {
        let Some(result) = with_memory(index, |state| {
            state.manager.gem_closed_step(&mut state.bridge, &mut fences, FileId(file), id)
        }) else {
            return;
        };
        let (Err(Error::Again), Some((fence, timeout_ms))) = (result, fences.pending.take()) else {
            return;
        };

        // Drop the global memory mutex while waiting for this file's VM to drain.
        const NS_PER_MS: u64 = 1_000_000;
        // SAFETY: reads the kernel's monotonic clock.
        let now = unsafe { slate_xtx_bridge_monotonic_ns() };
        let end = *deadline.get_or_insert_with(|| now.saturating_add(timeout_ms.saturating_mul(NS_PER_MS)));
        if now >= end || fences.jobs.wait(&fence, (end - now).div_ceil(NS_PER_MS)).is_err() {
            return;
        }
    }
}

/// Serves a CPU fault and inserts the page under the lock; returns the vm_fault_t of
/// the insert or a negative errno the bridge turns into a signal.
pub fn gem_fault(cookie: u64, raw: u64, page: u64, vmf: u64) -> i32 {
    let (index, id) = match (slot_of(cookie), BoId::from_raw(raw)) {
        (Some((index, _)), Some(id)) => (index, id),
        _ => return Error::NoDevice.to_errno(),
    };

    // RC15: a fault during a full reset waits for it to finish; a lost device faults.
    if let Err(error) = crate::recovery::wait_cpu_access(index) {
        return error.to_errno();
    }

    let result = with_memory(index, |state| {
        let target = state.manager.fault(&mut state.bridge, &mut state.fences, id, page)?;

        // SAFETY: vmf is the fault being handled; the backing stays in place while the
        // memory lock is held, and a later move zaps the mapping before freeing it.
        let inserted = unsafe {
            match target {
                FaultTarget::Vram { bar_offset, run_pages } => {
                    slate_xtx_bridge_fault_insert_vram(vmf, state.bridge.pdev, bar_offset, run_pages)
                }
                FaultTarget::System { pages, index } => slate_xtx_bridge_fault_insert_page(vmf, pages, index),
                FaultTarget::Doorbell { bar_offset } => {
                    slate_xtx_bridge_fault_insert_doorbell(vmf, state.bridge.pdev, bar_offset)
                }
            }
        };

        Ok::<i32, Error>(inserted)
    });

    match result {
        Some(Ok(code)) => code,
        Some(Err(error)) => error.to_errno(),
        None => Error::NoDevice.to_errno(),
    }
}

/// Runs a GEM ioctl; None when number belongs to another subsystem.
pub fn ioctl(cookie: u64, file: u32, drm_file: u64, number: u32, argument: &mut [u8]) -> Option<i32> {
    let ioctl = AmdgpuIoctl::from_number(number)?;

    if !gem::is_gem_ioctl(ioctl) && !gem::is_memory_info(ioctl, argument) {
        return None;
    }

    let result = match slot_of(cookie) {
        Some((index, slot)) => run_gem(index, slot, FileId(file), drm_file, ioctl, argument),
        None => Err(Error::NoDevice),
    };

    Some(match result {
        Ok(()) => 0,
        Err(error) => error.to_errno(),
    })
}

// Keep GEM staging and the reply off the shared ioctl frame. Command submission
// can enter eviction and nested engine submission before returning to it.
#[inline(never)]
fn run_gem(
    index: usize,
    slot: &MemorySlot,
    file: FileId,
    drm_file: u64,
    ioctl: AmdgpuIoctl,
    argument: &mut [u8],
) -> Result<()> {
    let mut user = KernelUser;
    let bytes = gem::staging_bytes(ioctl, argument)?;
    let mut small = [0u8; STACK_STAGING_BYTES];
    let mut large = None;

    let staging: &mut [u8] =
        if bytes <= STACK_STAGING_BYTES { &mut small[..bytes] } else { large.insert(KernelSlice::<u8>::new(bytes)?) };

    gem::before_lock(&mut user, drm_file, ioctl, argument, slot.max_pfn.load(Ordering::Relaxed))?;

    let after = if let Some(range) = gem::va_unmap_range(ioctl, argument) {
        gem_va_remove(index, file, range, argument)?
    } else {
        let mut oom_victim = None;
        let outcome = with_memory(index, |state| {
            let res = gem::handle(&mut state.manager, &mut state.bridge, &mut state.fences, file, ioctl, argument, staging)
                .unwrap_or(Err(Error::InvalidArgument));
            if ioctl == AmdgpuIoctl::GemCreate && res == Err(Error::OutOfMemory) && argument.len() >= 24 {
                let req_size = u64::from_le_bytes([
                    argument[0], argument[1], argument[2], argument[3],
                    argument[4], argument[5], argument[6], argument[7],
                ]);
                let req_domains = u64::from_le_bytes([
                    argument[16], argument[17], argument[18], argument[19],
                    argument[20], argument[21], argument[22], argument[23],
                ]) as u32;
                let mem_domains = slate_xtx::memory::bo::DOMAIN_VRAM
                    | slate_xtx::memory::bo::DOMAIN_GTT
                    | slate_xtx::memory::bo::DOMAIN_CPU;
                if req_domains & mem_domains != 0 {
                    // SAFETY: reads the kernel's estimate of available system RAM.
                    let avail_ram = unsafe { slate_xtx_bridge_available_ram_bytes() };
                    oom_victim = state.manager.last_resort_oom_victim(file, req_size, avail_ram);
                }
            }
            res
        })
        .ok_or(Error::NoDevice)?;
        if let Some(pid) = oom_victim {
            crate::log(
                crate::LOG_WARNING,
                format_args!("last resort: terminating process pid {} after VRAM and system RAM exhaustion", pid),
            );
            // SAFETY: validates pid, kthread/exiting flags, and protected desktop compositors.
            unsafe {
                let _ = crate::slate_xtx_bridge_kill_process(pid);
            }
        }
        outcome?
    };

    let mut fences = JobFences::unlocked(index);
    gem::after_unlock(&mut user, &mut fences, drm_file, after, argument, staging)
}

struct UnmapFences {
    jobs: JobFences,
    pending: Option<(FenceRef, u64)>,
}

impl FenceOps for UnmapFences {
    fn is_signaled(&mut self, fence: &FenceRef) -> bool {
        self.jobs.is_signaled(fence)
    }

    fn wait(&mut self, fence: &FenceRef, timeout_ms: u64) -> Result<()> {
        if self.is_signaled(fence) {
            return Ok(());
        }
        self.pending = Some((*fence, timeout_ms));
        Err(Error::Again)
    }
}

#[inline(never)]
fn gem_va_remove(index: usize, file: FileId, (va, size): (u64, u64), argument: &mut [u8]) -> Result<gem::After> {
    let mut fences = UnmapFences { jobs: JobFences::unlocked(index), pending: None };
    let mut deadline = None;
    loop {
        let result = with_memory(index, |state| {
            crate::userq::before_va_unmap(index, file, va, size)?;
            gem::handle(
                &mut state.manager,
                &mut state.bridge,
                &mut fences,
                file,
                AmdgpuIoctl::GemVa,
                argument,
                &mut [],
            )
            .unwrap_or(Err(Error::InvalidArgument))
        })
        .ok_or(Error::NoDevice)?;
        let (Err(Error::Again), Some((fence, timeout_ms))) = (&result, fences.pending.take()) else {
            return result;
        };

        // No PTE changed. Sleep without blocking other clients, then validate
        // the mapping and its current fences again under the memory mutex.
        const NS_PER_MS: u64 = 1_000_000;
        // SAFETY: reads the kernel's monotonic clock.
        let now = unsafe { slate_xtx_bridge_monotonic_ns() };
        let end = *deadline.get_or_insert_with(|| now.saturating_add(timeout_ms.saturating_mul(NS_PER_MS)));
        if now >= end {
            return Err(Error::TimedOut);
        }
        fences.jobs.wait(&fence, (end - now).div_ceil(NS_PER_MS))?;
    }
}

/// prepare_suspend for the power code (PM06): sizes the move of VRAM to system RAM,
/// refuses with ENOMEM when RAM is short instead of swapping, synchronously evicts
/// running user/KFD queues so they cannot reject VRAM moves with EBUSY, then evicts VRAM.
pub fn prepare_suspend(index: usize) -> Result<()> {
    // SAFETY: a plain read of the kernel's estimate of available memory.
    let available = unsafe { slate_xtx_bridge_available_ram_bytes() };

    with_memory(index, |state| {
        state.manager.reap(&mut state.bridge, &mut state.fences);
        state.manager.plan_suspend(available).map(|_| ())
    })
    .unwrap_or(Ok(()))?;
    crate::userq::prepare_suspend(index)?;

    let evicted = with_memory(index, |state| {
        state.manager.evict_for_suspend(&mut state.bridge, &mut state.fences).map(|_| ())
    })
    .unwrap_or(Ok(()));
    if evicted.is_err() {
        crate::userq::complete_suspend(index);
    }
    evicted
}

/// Rebuild GART bindings and VM page tables after GMC reinitialization.
pub fn restore_page_tables(index: usize) -> Result<()> {
    with_memory(index, |state| state.manager.rebuild_after_vram_loss(&mut state.bridge)).unwrap_or(Ok(()))
}

/// System sleep: after userspace is frozen, re-evicts any unpinned VRAM allocated or
/// promoted back between pm_prepare and freeze_processes() (as amdgpu_device_suspend
/// does), then saves pinned VRAM (scanout, SVM buffers) to RAM.
pub fn freeze_pinned(index: usize) -> Result<()> {
    // SAFETY: as in prepare_suspend.
    let available = unsafe { slate_xtx_bridge_available_ram_bytes() };

    // Evict any user/KFD queues created between pm_prepare and freeze_processes()
    // without blocking on frozen-process fences, queueing resets, or clearing SUSPENDING.
    crate::userq::prepare_suspend_frozen(index)?;

    with_memory(index, |state| {
        state.manager.reap(&mut state.bridge, &mut state.fences);
        state.manager.plan_hibernate(available)?;
        state.manager.evict_for_suspend(&mut state.bridge, &mut state.fences)?;
        state.manager.backup_pinned(&mut state.bridge, &mut state.fences).map(|_| ())
    })
    .unwrap_or(Ok(()))
}

/// For the power code (PM06) once the hardware is back after S3, S4 restore or a reset
/// that lost VRAM: GART and VM tables first, then the saved pinned buffers.
pub fn resume_memory(index: usize) -> Result<()> {
    with_memory(index, |state| {
        state.manager.rebuild_after_vram_loss(&mut state.bridge)?;
        state.manager.restore_pinned(&mut state.bridge, &mut state.fences).map(|_| ())
    })
    .unwrap_or(Ok(()))
}

/// dev_pm_ops prepare (S3 and S4): evicts unpinned VRAM to RAM, or refuses the suspend
/// with ENOMEM before anything moves when RAM is short.
pub fn pm_prepare(cookie: u64) -> i32 {
    let index = match slot_of(cookie) {
        Some((index, _)) => index,
        None => return 0,
    };

    match prepare_suspend(index) {
        Ok(()) => 0,
        Err(Error::OutOfMemory) => {
            crate::log(crate::LOG_WARNING, format_args!("suspend refused: OutOfMemory (VRAM must fit in free RAM)"));
            Error::OutOfMemory.to_errno()
        }
        Err(error) => {
            crate::log(crate::LOG_WARNING, format_args!("suspend refused: {:?}", error));
            error.to_errno()
        }
    }
}

/// dev_pm_ops complete: restores any user/KFD queues evicted during pm_prepare
/// (both after normal resume and if another device aborted system sleep).
pub fn pm_complete(cookie: u64) {
    if let Some((index, _)) = slot_of(cookie) {
        crate::userq::complete_suspend(index);
    }
}

/// System suspend and hibernation: preserve pinned scanout across VRAM loss.
pub fn pm_freeze(cookie: u64) -> i32 {
    match slot_of(cookie) {
        Some((index, _)) => freeze_pinned(index).map_or_else(|error| error.to_errno(), |()| 0),
        None => 0,
    }
}

/// dev_pm_ops thaw: the image is written and VRAM was never powered down, so the
/// saved copies are dropped (the image keeps them for a restore).
pub fn pm_thaw(cookie: u64) {
    if let Some((index, _)) = slot_of(cookie) {
        let _ = with_memory(index, |state| state.manager.drop_pinned_backups());
    }
}

fn errno_of(result: Option<Result<()>>) -> i32 {
    match result {
        Some(Ok(())) => 0,
        Some(Err(error)) => error.to_errno(),
        None => Error::NoDevice.to_errno(),
    }
}

/// dma-buf attach: pins the buffer in GTT (GEM object pin callback).
pub fn gem_pin(cookie: u64, raw: u64) -> i32 {
    let (index, id) = match (slot_of(cookie), BoId::from_raw(raw)) {
        (Some((index, _)), Some(id)) => (index, id),
        _ => return Error::NoDevice.to_errno(),
    };

    errno_of(with_memory(index, |state| state.manager.pin_for_export(&mut state.bridge, &mut state.fences, id)))
}

/// dma-buf attach by a peer that reaches our BAR: pins in VRAM when visible, else GTT.
pub fn gem_pin_peer(cookie: u64, raw: u64) -> i32 {
    let (index, id) = match (slot_of(cookie), BoId::from_raw(raw)) {
        (Some((index, _)), Some(id)) => (index, id),
        _ => return Error::NoDevice.to_errno(),
    };

    errno_of(with_memory(index, |state| state.manager.pin_for_peer_export(&mut state.bridge, &mut state.fences, id)))
}

/// One VRAM run of an exported buffer for a peer's sg table: 1 with the run's BAR offset
/// and length in bytes, 0 when the buffer is in GTT (its pages are mapped instead).
pub fn gem_export_run(cookie: u64, raw: u64, offset: u64, bar_offset: &mut u64, bytes: &mut u64) -> i32 {
    let (index, id) = match (slot_of(cookie), BoId::from_raw(raw)) {
        (Some((index, _)), Some(id)) => (index, id),
        _ => return Error::NoDevice.to_errno(),
    };

    let result = with_memory(index, |state| state.manager.export_vram_run(id, offset >> VRAM_PAGE_SHIFT));
    match result {
        Some(Ok(Some((bar, pages)))) => {
            *bar_offset = bar;
            *bytes = pages << VRAM_PAGE_SHIFT;
            1
        }
        Some(Ok(None)) => 0,
        Some(Err(error)) => error.to_errno(),
        None => Error::NoDevice.to_errno(),
    }
}

pub fn gem_unpin(cookie: u64, raw: u64) {
    if let (Some((index, _)), Some(id)) = (slot_of(cookie), BoId::from_raw(raw)) {
        let _ = with_memory(index, |state| state.manager.unpin_export(id));
    }
}

/// Waits for any private Rust-tracked fences on a BO transitioning to shared
/// (PRIME export or KMS scanout) so external `dma_resv` readers stay coherent.
pub fn gem_sync_export(cookie: u64, raw: u64) {
    let (index, id) = match (slot_of(cookie), BoId::from_raw(raw)) {
        (Some((index, _)), Some(id)) => (index, id),
        _ => return,
    };
    let mut pending = [None; 8];
    let mut count = 0usize;
    let _ = with_memory(index, |state| {
        let _ = state.manager.for_each_fence(id, |fence, _| {
            if count < pending.len() {
                pending[count] = Some(*fence);
                count += 1;
            }
        });
    });
    if count == 0 {
        return;
    }
    let mut fences = JobFences::unlocked(index);
    for fence in pending[..count].iter().flatten() {
        let _ = fences.wait(fence, slate_xtx::memory::manager::MOVE_IDLE_WAIT_MS);
    }
}

/// The page array of a pinned buffer for the exporter's sg table.
pub fn gem_export_pages(cookie: u64, raw: u64, pages: &mut u64) -> i32 {
    let (index, id) = match (slot_of(cookie), BoId::from_raw(raw)) {
        (Some((index, _)), Some(id)) => (index, id),
        _ => return Error::NoDevice.to_errno(),
    };

    errno_of(with_memory(index, |state| state.manager.export_pages(id).map(|handle| *pages = handle)))
}

/// Adopts an imported dma-buf's GEM object and page array; writes the new id.
pub fn gem_import(cookie: u64, gem: u64, pages: u64, size: u64, id: &mut u64) -> i32 {
    let (index, _) = match slot_of(cookie) {
        Some(found) => found,
        None => return Error::NoDevice.to_errno(),
    };

    errno_of(with_memory(index, |state| {
        state.manager.import(&mut state.bridge, gem, pages, size).map(|imported| *id = imported.to_raw())
    }))
}

/// A GPU page fault from the IH handler (IQ04): vm_id is the scheduler's owner of the
/// faulting VMID (file index + 1, 0 when none). Queued without the memory lock, since
/// the interrupt work holds or just held the device lock, and recorded by the memory
/// work for INFO GPUVM_FAULT. The device is never reset for it; the scheduler fails
/// the jobs that ran on the VMID.
pub fn queue_vm_fault(index: usize, vm_id: u64, address: u64, status: u32, vmhub: u32, time_ms: u64) {
    let slot = match SLOTS.get(index) {
        Some(slot) => slot,
        None => return,
    };

    slot.notifying.fetch_add(1, Ordering::AcqRel);

    if slot.state.load(Ordering::Acquire) == SLOT_ATTACHED {
        let free = slot.faults.iter().find(|cell| {
            cell.state.compare_exchange(FAULT_FREE, FAULT_WRITING, Ordering::Acquire, Ordering::Relaxed).is_ok()
        });

        if let Some(cell) = free {
            cell.vm_id.store(vm_id, Ordering::Relaxed);
            cell.address.store(address, Ordering::Relaxed);
            cell.status_hub.store(((status as u64) << 32) | vmhub as u64, Ordering::Relaxed);
            cell.time_ms.store(time_ms, Ordering::Relaxed);
            cell.state.store(FAULT_READY, Ordering::Release);
            slot.any_faults.store(true, Ordering::Release);

            // SAFETY: as in gem_free: detach waits for notifying to reach zero
            // before it cancels the work.
            unsafe { slate_xtx_bridge_memory_work_queue(index as u32) };
        }
    }

    slot.notifying.fetch_sub(1, Ordering::AcqRel);
}
