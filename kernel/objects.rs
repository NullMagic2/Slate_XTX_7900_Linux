//! Module: slate_xtx_kernel::objects
//! Purpose: kernel side of the typed owners: ObjectBridge, release and the callback table.
//! Created: 2026-12-09
//! Architecture: a submodule of kernel/freestanding.rs, which declares the bridge
//! callbacks and exports the IRQ, work, timer and owner-report entry points that
//! land here. KernelObjects makes one bridge call per ObjectBridge method; release
//! frees the object kinds of slate_xtx::owners::objects. The callback table maps the
//! tokens C stores to Rust callbacks without allocating.

use core::cell::UnsafeCell;
use core::fmt::{self, Write};
use core::sync::atomic::{AtomicU8, Ordering};

use slate_xtx::error::{Error, Result};
use slate_xtx::owners::objects::{CallbackFn, ObjectBridge, FENCE_DROP_ERROR};
use slate_xtx::owners::{write_report, OwnerKind, ReleaseFn};

use crate::{
    slate_xtx_bridge_bo_create, slate_xtx_bridge_bo_put, slate_xtx_bridge_delayed_work_arm,
    slate_xtx_bridge_delayed_work_cancel, slate_xtx_bridge_delayed_work_create, slate_xtx_bridge_delayed_work_destroy,
    slate_xtx_bridge_dma_alloc, slate_xtx_bridge_dma_copy_from, slate_xtx_bridge_dma_copy_to,
    slate_xtx_bridge_dma_free, slate_xtx_bridge_dma_page_alloc, slate_xtx_bridge_dma_page_free,
    slate_xtx_bridge_fence_context_alloc, slate_xtx_bridge_fence_create, slate_xtx_bridge_fence_put,
    slate_xtx_bridge_fence_signal, slate_xtx_bridge_fence_signaled, slate_xtx_bridge_firmware_copy,
    slate_xtx_bridge_firmware_release, slate_xtx_bridge_firmware_request, slate_xtx_bridge_irq_free,
    slate_xtx_bridge_irq_request, slate_xtx_bridge_irq_vectors_alloc, slate_xtx_bridge_irq_vectors_free,
    slate_xtx_bridge_timer_arm, slate_xtx_bridge_timer_cancel, slate_xtx_bridge_timer_create,
    slate_xtx_bridge_timer_destroy, slate_xtx_bridge_work_create, slate_xtx_bridge_work_destroy,
    slate_xtx_bridge_work_queue,
};

/// IRQ handlers, work items and timers that can be live at once, across devices.
const CALLBACK_SLOTS: usize = 256;

const CALLBACK_FREE: u8 = 0;
const CALLBACK_BUSY: u8 = 1;
const CALLBACK_READY: u8 = 2;

/// One registered callback. The state word guards the cell: only the thread that
/// moved it to BUSY writes it, and readers read it only while it is READY.
struct CallbackSlot {
    state: AtomicU8,
    target: UnsafeCell<Option<(CallbackFn, u64)>>,
}

// SAFETY: writes happen only under CALLBACK_BUSY, which one thread holds through a
// compare-exchange; reads happen only after an Acquire load observes READY.
unsafe impl Sync for CallbackSlot {}

static CALLBACKS: [CallbackSlot; CALLBACK_SLOTS] =
    [const { CallbackSlot { state: AtomicU8::new(CALLBACK_FREE), target: UnsafeCell::new(None) } }; CALLBACK_SLOTS];

/// Registers a callback and returns its token, slot index plus one, so zero is never valid.
fn register(callback: CallbackFn, context: u64) -> Result<u64> {
    let index = CALLBACKS
        .iter()
        .position(|slot| {
            slot.state.compare_exchange(CALLBACK_FREE, CALLBACK_BUSY, Ordering::Acquire, Ordering::Relaxed).is_ok()
        })
        .ok_or(Error::OutOfMemory)?;

    // SAFETY: the compare-exchange above made this thread the only writer.
    unsafe { *CALLBACKS[index].target.get() = Some((callback, context)) };
    CALLBACKS[index].state.store(CALLBACK_READY, Ordering::Release);

    Ok(index as u64 + 1)
}

/// Frees a token. Callers first make the bridge stop and wait for the callback.
fn unregister(token: u64) {
    let index = match (token as usize).checked_sub(1) {
        Some(index) if index < CALLBACK_SLOTS => index,
        _ => return,
    };
    let slot = &CALLBACKS[index];

    if slot.state.compare_exchange(CALLBACK_READY, CALLBACK_BUSY, Ordering::Acquire, Ordering::Relaxed).is_err() {
        return;
    }

    // SAFETY: the compare-exchange above made this thread the only writer, and
    // the bridge already waited for any running invocation.
    unsafe { *slot.target.get() = None };
    slot.state.store(CALLBACK_FREE, Ordering::Release);
}

/// Runs the callback behind a token from IRQ, softirq or work context. A stale
/// or unknown token does nothing and reports the IRQ as not handled.
pub fn run_callback(token: u64) -> bool {
    let index = match (token as usize).checked_sub(1) {
        Some(index) if index < CALLBACK_SLOTS => index,
        _ => return false,
    };
    let slot = &CALLBACKS[index];

    if slot.state.load(Ordering::Acquire) != CALLBACK_READY {
        return false;
    }

    // SAFETY: READY was observed with Acquire, and the slot leaves READY only after
    // the bridge stopped this callback source, so the cell is stable here.
    match unsafe { *slot.target.get() } {
        Some((callback, context)) => callback(context),
        None => false,
    }
}

/// Converts a bridge status into the core's result type.
fn status(code: i32) -> Result<()> {
    if code < 0 {
        Err(Error::from_errno(code as i64))
    } else {
        Ok(())
    }
}

/// Frees one object of a kind owned by slate_xtx::owners::objects.
pub fn release(kind: OwnerKind, handle: u64) {
    // SAFETY: handle came from the matching create call and the owner type
    // releases it exactly once; destroy calls wait for running callbacks.
    unsafe {
        match kind {
            OwnerKind::IrqVectors => slate_xtx_bridge_irq_vectors_free(handle),
            OwnerKind::IrqHandler => unregister(slate_xtx_bridge_irq_free(handle)),
            OwnerKind::WorkItem => unregister(slate_xtx_bridge_work_destroy(handle)),
            OwnerKind::Timer => unregister(slate_xtx_bridge_timer_destroy(handle)),
            OwnerKind::DelayedWork => unregister(slate_xtx_bridge_delayed_work_destroy(handle)),
            OwnerKind::Firmware => slate_xtx_bridge_firmware_release(handle),
            OwnerKind::DmaBuffer => slate_xtx_bridge_dma_free(handle),
            OwnerKind::DmaPage => slate_xtx_bridge_dma_page_free(handle),
            OwnerKind::Fence => {
                // A no-op when already signalled; otherwise waiters wake with an error.
                slate_xtx_bridge_fence_signal(handle, FENCE_DROP_ERROR);
                slate_xtx_bridge_fence_put(handle);
            }
            OwnerKind::BufferObject => slate_xtx_bridge_bo_put(handle),
            _ => {}
        }
    }
}

/// ObjectBridge for one bound device; release is the kernel layer's release function.
pub struct KernelObjects {
    pub pdev: u64,
    pub release: ReleaseFn,
}

impl ObjectBridge for KernelObjects {
    fn request_firmware(&mut self, name: &[u8]) -> Result<(u64, u64)> {
        let (mut handle, mut size) = (0, 0);
        // SAFETY: pdev is a bound device; name is a live slice the bridge copies.
        let code = unsafe {
            slate_xtx_bridge_firmware_request(self.pdev, name.as_ptr(), name.len() as u64, &mut handle, &mut size)
        };

        status(code).map(|_| (handle, size))
    }

    fn copy_firmware(&mut self, handle: u64, offset: u64, destination: &mut [u8]) -> Result<()> {
        // SAFETY: handle is a live firmware owner; the bridge bounds-checks the range
        // and writes at most destination.len() bytes into it.
        let code = unsafe {
            slate_xtx_bridge_firmware_copy(handle, offset, destination.as_mut_ptr(), destination.len() as u64)
        };

        status(code)
    }

    fn alloc_dma_buffer(&mut self, size: u64) -> Result<(u64, u64)> {
        let (mut handle, mut bus_address) = (0, 0);
        // SAFETY: pdev is a bound device; the outputs are local variables.
        let code = unsafe { slate_xtx_bridge_dma_alloc(self.pdev, size, &mut handle, &mut bus_address) };

        status(code).map(|_| (handle, bus_address))
    }

    fn write_dma_buffer(&mut self, handle: u64, offset: u64, source: &[u8]) -> Result<()> {
        // SAFETY: handle is a live DMA buffer owner; the bridge bounds-checks the range.
        let code = unsafe { slate_xtx_bridge_dma_copy_to(handle, offset, source.as_ptr(), source.len() as u64) };

        status(code)
    }

    fn read_dma_buffer(&mut self, handle: u64, offset: u64, destination: &mut [u8]) -> Result<()> {
        // SAFETY: as above; at most destination.len() bytes are written.
        let code = unsafe {
            slate_xtx_bridge_dma_copy_from(handle, offset, destination.as_mut_ptr(), destination.len() as u64)
        };

        status(code)
    }

    fn alloc_dma_page(&mut self) -> Result<(u64, u64)> {
        let (mut handle, mut bus_address) = (0, 0);
        // SAFETY: pdev is a bound device; the outputs are local variables.
        let code = unsafe { slate_xtx_bridge_dma_page_alloc(self.pdev, &mut handle, &mut bus_address) };

        status(code).map(|_| (handle, bus_address))
    }

    fn alloc_irq_vectors(&mut self, minimum: u32, maximum: u32) -> Result<(u64, u32)> {
        let (mut handle, mut count) = (0, 0);
        // SAFETY: pdev is a bound device; the outputs are local variables.
        let code = unsafe { slate_xtx_bridge_irq_vectors_alloc(self.pdev, minimum, maximum, &mut handle, &mut count) };

        status(code).map(|_| (handle, count))
    }

    fn request_irq(&mut self, vectors: u64, index: u32, callback: CallbackFn, context: u64) -> Result<u64> {
        // Registered first: the IRQ can fire before request_irq returns.
        let token = register(callback, context)?;
        let mut handle = 0;
        // SAFETY: vectors is a live vector owner; the token stays valid until free.
        let code = unsafe { slate_xtx_bridge_irq_request(vectors, index, token, &mut handle) };

        if code < 0 {
            unregister(token);
        }

        status(code).map(|_| handle)
    }

    fn create_work(&mut self, callback: CallbackFn, context: u64) -> Result<u64> {
        let token = register(callback, context)?;
        let mut handle = 0;
        // SAFETY: the output is a local variable; the token stays valid until destroy.
        let code = unsafe { slate_xtx_bridge_work_create(token, &mut handle) };

        if code < 0 {
            unregister(token);
        }

        status(code).map(|_| handle)
    }

    fn queue_work(&mut self, handle: u64) -> bool {
        // SAFETY: handle is a live work owner.
        unsafe { slate_xtx_bridge_work_queue(handle) != 0 }
    }

    fn create_timer(&mut self, callback: CallbackFn, context: u64) -> Result<u64> {
        let token = register(callback, context)?;
        let mut handle = 0;
        // SAFETY: the output is a local variable; the token stays valid until destroy.
        let code = unsafe { slate_xtx_bridge_timer_create(token, &mut handle) };

        if code < 0 {
            unregister(token);
        }

        status(code).map(|_| handle)
    }

    fn arm_timer(&mut self, handle: u64, delay_ns: u64) {
        // SAFETY: handle is a live timer owner.
        unsafe { slate_xtx_bridge_timer_arm(handle, delay_ns) }
    }

    fn cancel_timer(&mut self, handle: u64) -> bool {
        // SAFETY: handle is a live timer owner; never called from its own callback.
        unsafe { slate_xtx_bridge_timer_cancel(handle) != 0 }
    }

    fn create_delayed_work(&mut self, callback: CallbackFn, context: u64) -> Result<u64> {
        let token = register(callback, context)?;
        let mut handle = 0;
        // SAFETY: the output is a local variable; the token stays valid until destroy.
        let code = unsafe { slate_xtx_bridge_delayed_work_create(token, &mut handle) };

        if code < 0 {
            unregister(token);
        }

        status(code).map(|_| handle)
    }

    fn arm_delayed_work(&mut self, handle: u64, delay_ms: u64) {
        // SAFETY: handle is a live delayed work owner.
        unsafe { slate_xtx_bridge_delayed_work_arm(handle, delay_ms) }
    }

    fn cancel_delayed_work(&mut self, handle: u64) -> bool {
        // SAFETY: handle is a live delayed work owner; the cancel does not wait.
        unsafe { slate_xtx_bridge_delayed_work_cancel(handle) != 0 }
    }

    fn alloc_fence_context(&mut self) -> u64 {
        // SAFETY: allocates a counter value; no object is created.
        unsafe { slate_xtx_bridge_fence_context_alloc() }
    }

    fn create_fence(&mut self, context: u64, seqno: u64) -> Result<u64> {
        let mut handle = 0;
        // SAFETY: the output is a local variable.
        let code = unsafe { slate_xtx_bridge_fence_create(context, seqno, &mut handle) };

        status(code).map(|_| handle)
    }

    fn signal_fence(&mut self, handle: u64, error: i32) {
        // SAFETY: handle is a live fence owner; the bridge signals at most once.
        unsafe { slate_xtx_bridge_fence_signal(handle, error) }
    }

    fn fence_signaled(&mut self, handle: u64) -> bool {
        // SAFETY: handle is a live fence owner.
        unsafe { slate_xtx_bridge_fence_signaled(handle) != 0 }
    }

    fn set_fence_error(&mut self, handle: u64, error: i32) {
        // SAFETY: handle is a live fence owner; the bridge skips a signalled fence.
        unsafe { crate::slate_xtx_bridge_fence_set_error(handle, error) }
    }

    fn create_buffer_object(&mut self, drm: u64, size: u64) -> Result<u64> {
        let mut handle = 0;
        // SAFETY: drm is the handle of a live DrmDevice owner of this device.
        let code = unsafe { slate_xtx_bridge_bo_create(drm, size, &mut handle) };

        status(code).map(|_| handle)
    }

    fn scope(&self) -> Option<usize> {
        crate::scope_of_pdev(self.pdev)
    }

    fn release_fn(&self) -> ReleaseFn {
        self.release
    }

    fn monotonic_ms(&mut self) -> u64 {
        // SAFETY: a plain monotonic clock read.
        unsafe { crate::slate_xtx_bridge_monotonic_ms() }
    }
}

/// Writer over a caller buffer; output past the end is dropped.
struct ReportBuffer<'a> {
    bytes: &'a mut [u8],
    length: usize,
}

impl Write for ReportBuffer<'_> {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        let room = self.bytes.len() - self.length;
        let taken = text.len().min(room);

        self.bytes[self.length..self.length + taken].copy_from_slice(&text.as_bytes()[..taken]);
        self.length += taken;

        Ok(())
    }
}

/// Formats any report into a debugfs buffer, truncating at its end; returns the length.
pub fn format_report(bytes: &mut [u8], write: impl FnOnce(&mut dyn Write) -> fmt::Result) -> usize {
    let mut buffer = ReportBuffer { bytes, length: 0 };
    let _ = write(&mut buffer);

    buffer.length
}

/// Formats the owner counters for the debugfs owners file; returns the length.
pub fn owner_report(bytes: &mut [u8]) -> usize {
    let mut buffer = ReportBuffer { bytes, length: 0 };
    let _ = write_report(&mut buffer);

    buffer.length
}
