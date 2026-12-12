//! Module: slate_xtx::owners::objects
//! Purpose: typed owners for run-time kernel objects: IRQs, work, timers, firmware,
//! DMA memory, fences and buffer objects.
//! Created: 2026-12-09
//! Architecture: IP blocks, the memory manager, the scheduler and recovery create
//! objects through these types, never through raw handles. Each wraps one
//! BridgeObject, checks arguments before the bridge sees them and refuses new
//! objects once unload began. kernel/objects.rs implements ObjectBridge with one
//! bridge call per method and routes IRQ, work and timer callbacks back by token.

use crate::error::{Error, Result, ECANCELED};
use crate::owners::{require_admission, BridgeObject, OwnerKind, ReleaseFn};

/// Bytes in one system page and the DMA allocation granule.
pub const DMA_PAGE_BYTES: u64 = 4096;

/// Longest firmware file name, such as amdgpu/gc_11_0_0_mes_2.bin, including the
/// directory; the bridge copies it into a NUL-terminated kernel string.
pub const FIRMWARE_NAME_MAX_BYTES: usize = 64;

/// Largest single coherent DMA buffer; bigger memory goes through the page pool.
pub const DMA_BUFFER_MAX_BYTES: u64 = 64 << 20;

/// Error a fence carries when its owner drops it unsignalled, so waiters wake
/// with a failure instead of blocking forever.
pub const FENCE_DROP_ERROR: i32 = -ECANCELED;

/// A callback the bridge runs by token from an IRQ, work item or timer. The
/// return value is the IRQ handled flag and is ignored for work and timers.
pub type CallbackFn = fn(context: u64) -> bool;

/// Kernel calls behind the typed owners. Each method is one bridge call; create
/// methods return a non-zero handle that the matching owner adopts.
pub trait ObjectBridge {
    /// Requests a firmware file; returns its handle and size in bytes.
    fn request_firmware(&mut self, name: &[u8]) -> Result<(u64, u64)>;
    fn copy_firmware(&mut self, handle: u64, offset: u64, destination: &mut [u8]) -> Result<()>;
    /// Allocates a zeroed coherent DMA buffer; returns its handle and bus address.
    fn alloc_dma_buffer(&mut self, size: u64) -> Result<(u64, u64)>;
    fn write_dma_buffer(&mut self, handle: u64, offset: u64, source: &[u8]) -> Result<()>;
    fn read_dma_buffer(&mut self, handle: u64, offset: u64, destination: &mut [u8]) -> Result<()>;
    /// Allocates and maps one zeroed system page; returns its handle and bus address.
    fn alloc_dma_page(&mut self) -> Result<(u64, u64)>;
    /// Allocates between minimum and maximum MSI or MSI-X vectors; returns the count.
    fn alloc_irq_vectors(&mut self, minimum: u32, maximum: u32) -> Result<(u64, u32)>;
    fn request_irq(&mut self, vectors: u64, index: u32, callback: CallbackFn, context: u64) -> Result<u64>;
    fn create_work(&mut self, callback: CallbackFn, context: u64) -> Result<u64>;
    /// Queues the work item; false when it was already pending.
    fn queue_work(&mut self, handle: u64) -> bool;
    fn create_timer(&mut self, callback: CallbackFn, context: u64) -> Result<u64>;
    fn arm_timer(&mut self, handle: u64, delay_ns: u64);
    /// Cancels the timer and waits for a running callback; true when it was armed.
    fn cancel_timer(&mut self, handle: u64) -> bool;
    /// Allocates a new fence timeline context; contexts are never freed.
    fn alloc_fence_context(&mut self) -> u64;
    fn create_fence(&mut self, context: u64, seqno: u64) -> Result<u64>;
    /// Signals the fence once, with error 0 for success or a negative errno.
    fn signal_fence(&mut self, handle: u64, error: i32);
    fn fence_signaled(&mut self, handle: u64) -> bool;
    /// dma_fence_set_error on a fence not yet signalled (debugfs amdgpu_error_*); doubles
    /// without fences ignore it.
    fn set_fence_error(&mut self, _handle: u64, _error: i32) {}
    /// Creates a GEM object of size bytes on the DRM device whose handle is drm.
    fn create_buffer_object(&mut self, drm: u64, size: u64) -> Result<u64>;
    fn release_fn(&self) -> ReleaseFn;
    /// The device slot this bridge creates objects for, so they count in its scope (TD01).
    fn scope(&self) -> Option<usize> {
        None
    }
    /// A delayed work item (TD04); bridges without one refuse it.
    fn create_delayed_work(&mut self, _callback: CallbackFn, _context: u64) -> Result<u64> {
        Err(Error::NotSupported)
    }
    /// Queues the delayed work, or moves a pending one, to run after delay_ms.
    fn arm_delayed_work(&mut self, _handle: u64, _delay_ms: u64) {}
    /// Cancels a pending run without waiting for a running one; true when one was pending.
    fn cancel_delayed_work(&mut self, _handle: u64) -> bool {
        false
    }
    /// Monotonic milliseconds, so jobs started outside interrupt service (a CS ioctl)
    /// get real deadlines; test doubles without a clock keep the default.
    fn monotonic_ms(&mut self) -> u64 {
        0
    }
}

/// Checks that offset and length lie inside an object of size bytes.
fn check_range(size: u64, offset: u64, length: usize) -> Result<()> {
    let end = offset.checked_add(length as u64).ok_or(Error::InvalidArgument)?;

    if end > size {
        return Err(Error::InvalidArgument);
    }

    Ok(())
}

/// Runs one create call after the admission check and adopts its handle.
fn create<B: ObjectBridge>(bridge: &mut B, kind: OwnerKind, handle: Result<u64>) -> Result<BridgeObject> {
    let release = bridge.release_fn();

    Ok(BridgeObject::adopt_checked(kind, handle?, release)?.in_scope(bridge.scope()))
}

/// A firmware image held in kernel memory until dropped.
#[derive(Debug)]
pub struct FirmwareImage {
    object: BridgeObject,
    size: u64,
}

impl FirmwareImage {
    /// Requests a firmware file by its path below /lib/firmware, in printable ASCII.
    pub fn request<B: ObjectBridge>(bridge: &mut B, name: &str) -> Result<FirmwareImage> {
        let printable = name.bytes().all(|byte| byte.is_ascii_graphic());

        if name.is_empty() || name.len() >= FIRMWARE_NAME_MAX_BYTES || !printable {
            return Err(Error::InvalidArgument);
        }

        require_admission()?;

        let (handle, size) = bridge.request_firmware(name.as_bytes())?;
        let object = create(bridge, OwnerKind::Firmware, Ok(handle))?;

        Ok(FirmwareImage { object, size })
    }

    /// Size of the image in bytes.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// The bridge handle, for kernel/dm, which reads the DMCUB image in place.
    pub fn handle(&self) -> u64 {
        self.object.handle()
    }

    /// Copies bytes starting at offset into destination.
    pub fn copy<B: ObjectBridge>(&self, bridge: &mut B, offset: u64, destination: &mut [u8]) -> Result<()> {
        check_range(self.size, offset, destination.len())?;

        bridge.copy_firmware(self.object.handle(), offset, destination)
    }
}

/// A zeroed coherent DMA buffer the device reaches at bus_address.
#[derive(Debug)]
pub struct DmaBuffer {
    object: BridgeObject,
    bus_address: u64,
    size: u64,
}

impl DmaBuffer {
    /// Allocates size bytes, a non-zero multiple of the page size.
    pub fn alloc<B: ObjectBridge>(bridge: &mut B, size: u64) -> Result<DmaBuffer> {
        if size == 0 || !size.is_multiple_of(DMA_PAGE_BYTES) || size > DMA_BUFFER_MAX_BYTES {
            return Err(Error::InvalidArgument);
        }

        require_admission()?;

        let (handle, bus_address) = bridge.alloc_dma_buffer(size)?;
        let object = create(bridge, OwnerKind::DmaBuffer, Ok(handle))?;

        Ok(DmaBuffer { object, bus_address, size })
    }

    /// Device-visible address of the first byte.
    pub fn bus_address(&self) -> u64 {
        self.bus_address
    }

    /// Size in bytes.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// The bridge handle, for views that read and write without borrowing the owner.
    pub fn handle(&self) -> u64 {
        self.object.handle()
    }

    /// Copies source into the buffer at offset.
    pub fn write<B: ObjectBridge>(&self, bridge: &mut B, offset: u64, source: &[u8]) -> Result<()> {
        check_range(self.size, offset, source.len())?;

        bridge.write_dma_buffer(self.object.handle(), offset, source)
    }

    /// Copies bytes at offset out of the buffer into destination.
    pub fn read<B: ObjectBridge>(&self, bridge: &mut B, offset: u64, destination: &mut [u8]) -> Result<()> {
        check_range(self.size, offset, destination.len())?;

        bridge.read_dma_buffer(self.object.handle(), offset, destination)
    }
}

/// One zeroed system page mapped for the device, for GART and the RAM reserve.
#[derive(Debug)]
pub struct DmaPage {
    object: BridgeObject,
    bus_address: u64,
}

impl DmaPage {
    /// Allocates and maps one page in process context.
    pub fn alloc<B: ObjectBridge>(bridge: &mut B) -> Result<DmaPage> {
        require_admission()?;

        let (handle, bus_address) = bridge.alloc_dma_page()?;
        let object = create(bridge, OwnerKind::DmaPage, Ok(handle))?;

        Ok(DmaPage { object, bus_address })
    }

    /// Device-visible address of the page.
    pub fn bus_address(&self) -> u64 {
        self.bus_address
    }

    /// The bridge handle, for page-table and reserve bookkeeping.
    pub fn handle(&self) -> u64 {
        self.object.handle()
    }
}

/// The device's MSI or MSI-X vectors. Every IrqHandler on them must drop first,
/// because the kernel refuses to free vectors that still have handlers.
#[derive(Debug)]
pub struct IrqVectors {
    object: BridgeObject,
    count: u32,
}

impl IrqVectors {
    /// Allocates at least minimum and at most maximum vectors.
    pub fn alloc<B: ObjectBridge>(bridge: &mut B, minimum: u32, maximum: u32) -> Result<IrqVectors> {
        if minimum == 0 || minimum > maximum {
            return Err(Error::InvalidArgument);
        }

        require_admission()?;

        let (handle, count) = bridge.alloc_irq_vectors(minimum, maximum)?;
        let object = create(bridge, OwnerKind::IrqVectors, Ok(handle))?;

        if count < minimum || count > maximum {
            return Err(Error::NoDevice);
        }

        Ok(IrqVectors { object, count })
    }

    /// Number of vectors the kernel granted.
    pub fn count(&self) -> u32 {
        self.count
    }
}

/// A handler on one vector. Dropping it frees the IRQ, which waits for a running
/// handler, so callback never runs after the drop returns.
#[derive(Debug)]
pub struct IrqHandler {
    // Held only so that dropping the handler frees the IRQ.
    #[allow(dead_code)]
    object: BridgeObject,
    index: u32,
}

impl IrqHandler {
    /// Installs callback on vector index; it runs on the interrupt thread with context.
    pub fn request<B: ObjectBridge>(
        bridge: &mut B,
        vectors: &IrqVectors,
        index: u32,
        callback: CallbackFn,
        context: u64,
    ) -> Result<IrqHandler> {
        if index >= vectors.count {
            return Err(Error::InvalidArgument);
        }

        require_admission()?;

        let handle = bridge.request_irq(vectors.object.handle(), index, callback, context);
        let object = create(bridge, OwnerKind::IrqHandler, handle)?;

        Ok(IrqHandler { object, index })
    }

    /// The vector index this handler serves.
    pub fn index(&self) -> u32 {
        self.index
    }
}

/// A work item on the module workqueue. Dropping it disables and cancels the
/// work synchronously, so callback never runs after the drop returns.
#[derive(Debug)]
pub struct WorkItem {
    object: BridgeObject,
}

impl WorkItem {
    /// Creates an idle work item; callback runs in process context with context.
    pub fn create<B: ObjectBridge>(bridge: &mut B, callback: CallbackFn, context: u64) -> Result<WorkItem> {
        require_admission()?;

        let handle = bridge.create_work(callback, context);
        let object = create(bridge, OwnerKind::WorkItem, handle)?;

        Ok(WorkItem { object })
    }

    /// Queues the work; false when it was already pending.
    pub fn queue<B: ObjectBridge>(&self, bridge: &mut B) -> bool {
        bridge.queue_work(self.object.handle())
    }

    /// The bridge handle, so the work can be queued without the owner.
    pub fn handle(&self) -> u64 {
        self.object.handle()
    }
}

/// A delayed work item on the module workqueue (TD04). Re-arming moves it; dropping
/// it disables and cancels it synchronously, timer included, so callback never runs
/// after the drop returns, even when it re-arms itself.
#[derive(Debug)]
pub struct DelayedWork {
    object: BridgeObject,
}

impl DelayedWork {
    /// Creates an idle delayed work item; callback runs in process context with context.
    pub fn create<B: ObjectBridge>(bridge: &mut B, callback: CallbackFn, context: u64) -> Result<DelayedWork> {
        require_admission()?;

        let handle = bridge.create_delayed_work(callback, context);
        let object = create(bridge, OwnerKind::DelayedWork, handle)?;

        Ok(DelayedWork { object })
    }

    /// Runs the work once delay_ms passed, moving an earlier pending run.
    pub fn arm<B: ObjectBridge>(&self, bridge: &mut B, delay_ms: u64) {
        bridge.arm_delayed_work(self.object.handle(), delay_ms);
    }

    /// Cancels a pending run without waiting; safe under locks the callback takes.
    pub fn cancel<B: ObjectBridge>(&self, bridge: &mut B) -> bool {
        bridge.cancel_delayed_work(self.object.handle())
    }

    pub fn handle(&self) -> u64 {
        self.object.handle()
    }
}

/// A one-shot high-resolution timer. Dropping it cancels the timer and waits for
/// a running callback.
#[derive(Debug)]
pub struct Timer {
    object: BridgeObject,
}

impl Timer {
    /// Creates a disarmed timer; callback runs in softirq context with context.
    pub fn create<B: ObjectBridge>(bridge: &mut B, callback: CallbackFn, context: u64) -> Result<Timer> {
        require_admission()?;

        let handle = bridge.create_timer(callback, context);
        let object = create(bridge, OwnerKind::Timer, handle)?;

        Ok(Timer { object })
    }

    /// Arms or re-arms the timer to fire once after delay_ns.
    pub fn arm<B: ObjectBridge>(&self, bridge: &mut B, delay_ns: u64) {
        bridge.arm_timer(self.object.handle(), delay_ns);
    }

    /// Disarms the timer; true when it was armed.
    pub fn cancel<B: ObjectBridge>(&self, bridge: &mut B) -> bool {
        bridge.cancel_timer(self.object.handle())
    }
}

/// One reference to a dma_fence on a timeline. Dropping an unsignalled fence
/// signals it with FENCE_DROP_ERROR before the reference is put.
#[derive(Debug)]
pub struct Fence {
    object: BridgeObject,
    context: u64,
    seqno: u64,
}

impl Fence {
    /// Creates an unsignalled fence for seqno on a context from alloc_fence_context.
    pub fn create<B: ObjectBridge>(bridge: &mut B, context: u64, seqno: u64) -> Result<Fence> {
        require_admission()?;

        let handle = bridge.create_fence(context, seqno);
        let object = create(bridge, OwnerKind::Fence, handle)?;

        Ok(Fence { object, context, seqno })
    }

    /// The timeline context.
    pub fn context(&self) -> u64 {
        self.context
    }

    /// The sequence number on the timeline.
    pub fn seqno(&self) -> u64 {
        self.seqno
    }

    /// The bridge handle, for handing the fence to a syncobj or reservation.
    pub fn handle(&self) -> u64 {
        self.object.handle()
    }

    /// Signals success; a second signal is ignored.
    pub fn signal<B: ObjectBridge>(&self, bridge: &mut B) {
        bridge.signal_fence(self.object.handle(), 0);
    }

    /// Signals failure with a negative errno, such as ETIMEDOUT after a hang.
    pub fn fail<B: ObjectBridge>(&self, bridge: &mut B, error: Error) {
        bridge.signal_fence(self.object.handle(), error.to_errno());
    }

    /// Marks the fence with an error it will signal with, if it has not signalled yet.
    pub fn set_error<B: ObjectBridge>(&self, bridge: &mut B, error: i32) {
        bridge.set_fence_error(self.object.handle(), error);
    }

    /// True once the fence has signalled.
    pub fn is_signaled<B: ObjectBridge>(&self, bridge: &mut B) -> bool {
        bridge.fence_signaled(self.object.handle())
    }
}

/// One reference to a GEM buffer object. Userspace handles hold their own
/// references, so the object can outlive this owner but never this module.
#[derive(Debug)]
pub struct BufferObject {
    object: BridgeObject,
    size: u64,
}

impl BufferObject {
    /// Creates a GEM object of size bytes, a non-zero multiple of the page size.
    pub fn create<B: ObjectBridge>(bridge: &mut B, drm: u64, size: u64) -> Result<BufferObject> {
        if size == 0 || !size.is_multiple_of(DMA_PAGE_BYTES) {
            return Err(Error::InvalidArgument);
        }

        require_admission()?;

        let handle = bridge.create_buffer_object(drm, size);
        let object = create(bridge, OwnerKind::BufferObject, handle)?;

        Ok(BufferObject { object, size })
    }

    /// Size in bytes.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// The bridge handle, for GEM handle creation and mmap offsets.
    pub fn handle(&self) -> u64 {
        self.object.handle()
    }
}
