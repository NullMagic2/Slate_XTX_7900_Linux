//! Module: tests::core::objects
//! Purpose: unit suite for the typed owners in slate_xtx::owners::objects.
//! Created: 2026-12-09
//! Architecture: drives every typed owner through a recording ObjectBridge double and
//! checks counters, argument checks, the unload admission gate and the owner report.
//! Selected with test.sh core:unit objects. Tests share global counters, so each
//! takes the SERIAL lock and ends by checking that no owner is left live.

use std::sync::Mutex;

use slate_xtx::error::{Error, Result};
use slate_xtx::owners::objects::{
    BufferObject, CallbackFn, DmaBuffer, DmaPage, Fence, FirmwareImage, IrqHandler, IrqVectors, ObjectBridge, Timer,
    WorkItem, DMA_PAGE_BYTES, FIRMWARE_NAME_MAX_BYTES,
};
use slate_xtx::owners::{
    close_admission, created_count, live_count, next_leak, reopen_admission, write_report, BridgeObject, OwnerKind,
    ReleaseFn, OWNER_KINDS,
};

static SERIAL: Mutex<()> = Mutex::new(());

/// Objects released through the double's release function, in order.
static RELEASED: Mutex<Vec<(OwnerKind, u64)>> = Mutex::new(Vec::new());

/// Size the double reports for every firmware file.
const FAKE_FIRMWARE_BYTES: u64 = 256;

/// Vectors the double grants, whatever is asked.
const FAKE_VECTOR_COUNT: u32 = 2;

fn record_release(kind: OwnerKind, handle: u64) {
    RELEASED.lock().unwrap().push((kind, handle));
}

fn released() -> Vec<(OwnerKind, u64)> {
    RELEASED.lock().unwrap().clone()
}

/// Records create calls; handles count up from 1 so every object is distinct.
#[derive(Default)]
struct FakeBridge {
    next_handle: u64,
    creates: usize,
    fail_creates: bool,
    close_during_create: bool,
    signalled: Vec<(u64, i32)>,
    callbacks: Vec<(CallbackFn, u64)>,
}

impl FakeBridge {
    fn handle(&mut self) -> Result<u64> {
        self.creates += 1;

        if self.fail_creates {
            return Err(Error::OutOfMemory);
        }

        if self.close_during_create {
            close_admission();
        }

        self.next_handle += 1;
        Ok(self.next_handle)
    }
}

impl ObjectBridge for FakeBridge {
    fn request_firmware(&mut self, _name: &[u8]) -> Result<(u64, u64)> {
        self.handle().map(|handle| (handle, FAKE_FIRMWARE_BYTES))
    }

    fn copy_firmware(&mut self, _handle: u64, _offset: u64, destination: &mut [u8]) -> Result<()> {
        destination.fill(0xA5);
        Ok(())
    }

    fn alloc_dma_buffer(&mut self, _size: u64) -> Result<(u64, u64)> {
        self.handle().map(|handle| (handle, handle * DMA_PAGE_BYTES))
    }

    fn write_dma_buffer(&mut self, _handle: u64, _offset: u64, _source: &[u8]) -> Result<()> {
        Ok(())
    }

    fn read_dma_buffer(&mut self, _handle: u64, _offset: u64, _destination: &mut [u8]) -> Result<()> {
        Ok(())
    }

    fn alloc_dma_page(&mut self) -> Result<(u64, u64)> {
        self.handle().map(|handle| (handle, handle * DMA_PAGE_BYTES))
    }

    fn alloc_irq_vectors(&mut self, _minimum: u32, _maximum: u32) -> Result<(u64, u32)> {
        self.handle().map(|handle| (handle, FAKE_VECTOR_COUNT))
    }

    fn request_irq(&mut self, _vectors: u64, _index: u32, callback: CallbackFn, context: u64) -> Result<u64> {
        self.callbacks.push((callback, context));
        self.handle()
    }

    fn create_work(&mut self, callback: CallbackFn, context: u64) -> Result<u64> {
        self.callbacks.push((callback, context));
        self.handle()
    }

    fn queue_work(&mut self, _handle: u64) -> bool {
        true
    }

    fn create_timer(&mut self, callback: CallbackFn, context: u64) -> Result<u64> {
        self.callbacks.push((callback, context));
        self.handle()
    }

    fn arm_timer(&mut self, _handle: u64, _delay_ns: u64) {}

    fn cancel_timer(&mut self, _handle: u64) -> bool {
        false
    }

    fn alloc_fence_context(&mut self) -> u64 {
        1
    }

    fn create_fence(&mut self, _context: u64, _seqno: u64) -> Result<u64> {
        self.handle()
    }

    fn signal_fence(&mut self, handle: u64, error: i32) {
        self.signalled.push((handle, error));
    }

    fn fence_signaled(&mut self, handle: u64) -> bool {
        self.signalled.iter().any(|(signalled, _)| *signalled == handle)
    }

    fn create_buffer_object(&mut self, _drm: u64, _size: u64) -> Result<u64> {
        self.handle()
    }

    fn release_fn(&self) -> ReleaseFn {
        record_release
    }
}

fn handled(context: u64) -> bool {
    context != 0
}

/// Serialises a test, resets the gate and the release log, and checks for leaks at the end.
struct Case {
    _serial: std::sync::MutexGuard<'static, ()>,
}

impl Case {
    fn start() -> Case {
        let serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());

        reopen_admission();
        RELEASED.lock().unwrap().clear();

        Case { _serial: serial }
    }
}

impl Drop for Case {
    fn drop(&mut self) {
        reopen_admission();

        if !std::thread::panicking() {
            assert_eq!(next_leak(0), None, "an owner is still live after the test");
        }
    }
}

#[test]
fn every_typed_owner_counts_and_releases_once() {
    let _case = Case::start();
    let mut bridge = FakeBridge::default();
    let before: Vec<u64> = OWNER_KINDS.iter().map(|kind| created_count(*kind)).collect();

    let vectors = IrqVectors::alloc(&mut bridge, 1, FAKE_VECTOR_COUNT).unwrap();
    let irq = IrqHandler::request(&mut bridge, &vectors, 0, handled, 1).unwrap();
    let work = WorkItem::create(&mut bridge, handled, 2).unwrap();
    let timer = Timer::create(&mut bridge, handled, 3).unwrap();
    let firmware = FirmwareImage::request(&mut bridge, "amdgpu/psp_13_0_0_sos.bin").unwrap();
    let buffer = DmaBuffer::alloc(&mut bridge, DMA_PAGE_BYTES).unwrap();
    let page = DmaPage::alloc(&mut bridge).unwrap();
    let context = bridge.alloc_fence_context();
    let fence = Fence::create(&mut bridge, context, 7).unwrap();
    let bo = BufferObject::create(&mut bridge, 1, DMA_PAGE_BYTES).unwrap();

    for kind in [
        OwnerKind::IrqVectors,
        OwnerKind::IrqHandler,
        OwnerKind::WorkItem,
        OwnerKind::Timer,
        OwnerKind::Firmware,
        OwnerKind::DmaBuffer,
        OwnerKind::DmaPage,
        OwnerKind::Fence,
        OwnerKind::BufferObject,
    ] {
        assert_eq!(live_count(kind), 1, "{} not live", kind.name());
        assert_eq!(created_count(kind), before[kind as usize] + 1, "{} not counted", kind.name());
    }

    assert_eq!(firmware.size(), FAKE_FIRMWARE_BYTES);
    assert_eq!(buffer.bus_address() % DMA_PAGE_BYTES, 0);
    assert_ne!(page.bus_address(), 0);
    assert_eq!((fence.context(), fence.seqno()), (context, 7));

    // Handlers drop before their vectors, as the kernel requires.
    drop(irq);
    drop(vectors);
    drop((work, timer, firmware, buffer, page, fence, bo));

    let kinds: Vec<OwnerKind> = released().iter().map(|(kind, _)| *kind).collect();
    assert_eq!(kinds.len(), 9);
    assert_eq!(&kinds[..2], &[OwnerKind::IrqHandler, OwnerKind::IrqVectors]);
}

#[test]
fn callbacks_reach_the_bridge_with_their_context() {
    let _case = Case::start();
    let mut bridge = FakeBridge::default();

    let work = WorkItem::create(&mut bridge, handled, 0).unwrap();
    let timer = Timer::create(&mut bridge, handled, 9).unwrap();

    let results: Vec<bool> = bridge.callbacks.iter().map(|(callback, context)| callback(*context)).collect();
    assert_eq!(results, vec![false, true]);
    assert!(work.queue(&mut bridge));
    timer.arm(&mut bridge, 1_000_000);
    assert!(!timer.cancel(&mut bridge));
}

#[test]
fn closed_admission_refuses_before_any_bridge_call() {
    let _case = Case::start();
    let mut bridge = FakeBridge::default();

    close_admission();

    assert_eq!(WorkItem::create(&mut bridge, handled, 1).unwrap_err(), Error::NoDevice);
    assert_eq!(DmaPage::alloc(&mut bridge).unwrap_err(), Error::NoDevice);
    assert_eq!(FirmwareImage::request(&mut bridge, "amdgpu/x.bin").unwrap_err(), Error::NoDevice);
    assert_eq!(bridge.creates, 0);
}

#[test]
fn object_created_while_unload_begins_is_released_at_once() {
    let _case = Case::start();
    let mut bridge = FakeBridge { close_during_create: true, ..FakeBridge::default() };

    assert_eq!(Timer::create(&mut bridge, handled, 1).unwrap_err(), Error::NoDevice);
    assert_eq!(bridge.creates, 1);
    assert_eq!(released(), vec![(OwnerKind::Timer, 1)]);
    assert_eq!(live_count(OwnerKind::Timer), 0);
}

#[test]
fn checked_adoption_refuses_a_zero_handle_without_releasing() {
    let _case = Case::start();

    assert_eq!(BridgeObject::adopt_checked(OwnerKind::Fence, 0, record_release).unwrap_err(), Error::NoDevice);
    assert!(released().is_empty());
}

#[test]
fn failed_create_leaves_nothing_live() {
    let _case = Case::start();
    let mut bridge = FakeBridge { fail_creates: true, ..FakeBridge::default() };

    assert_eq!(DmaBuffer::alloc(&mut bridge, DMA_PAGE_BYTES).unwrap_err(), Error::OutOfMemory);
    assert_eq!(Fence::create(&mut bridge, 1, 1).unwrap_err(), Error::OutOfMemory);
    assert!(released().is_empty());
}

#[test]
fn arguments_are_checked_before_the_bridge() {
    let _case = Case::start();
    let mut bridge = FakeBridge::default();
    let too_long = format!("amdgpu/{}", "x".repeat(FIRMWARE_NAME_MAX_BYTES));

    assert_eq!(FirmwareImage::request(&mut bridge, "").unwrap_err(), Error::InvalidArgument);
    assert_eq!(FirmwareImage::request(&mut bridge, "amdgpu/a b.bin").unwrap_err(), Error::InvalidArgument);
    assert_eq!(FirmwareImage::request(&mut bridge, &too_long).unwrap_err(), Error::InvalidArgument);
    assert_eq!(DmaBuffer::alloc(&mut bridge, 0).unwrap_err(), Error::InvalidArgument);
    assert_eq!(DmaBuffer::alloc(&mut bridge, DMA_PAGE_BYTES + 1).unwrap_err(), Error::InvalidArgument);
    assert_eq!(BufferObject::create(&mut bridge, 1, 100).unwrap_err(), Error::InvalidArgument);
    assert_eq!(IrqVectors::alloc(&mut bridge, 0, 1).unwrap_err(), Error::InvalidArgument);
    assert_eq!(IrqVectors::alloc(&mut bridge, 2, 1).unwrap_err(), Error::InvalidArgument);
    assert_eq!(bridge.creates, 0);

    // A grant above the maximum is refused and the vectors are released again.
    assert_eq!(IrqVectors::alloc(&mut bridge, 1, 1).unwrap_err(), Error::NoDevice);
    assert_eq!(released().last().map(|(kind, _)| *kind), Some(OwnerKind::IrqVectors));

    let vectors = IrqVectors::alloc(&mut bridge, 1, FAKE_VECTOR_COUNT).unwrap();
    let past_end = IrqHandler::request(&mut bridge, &vectors, FAKE_VECTOR_COUNT, handled, 1);
    assert_eq!(past_end.unwrap_err(), Error::InvalidArgument);
}

#[test]
fn copies_stay_inside_the_object() {
    let _case = Case::start();
    let mut bridge = FakeBridge::default();
    let firmware = FirmwareImage::request(&mut bridge, "amdgpu/smu_13_0_0.bin").unwrap();
    let buffer = DmaBuffer::alloc(&mut bridge, DMA_PAGE_BYTES).unwrap();
    let mut bytes = [0u8; 16];

    firmware.copy(&mut bridge, FAKE_FIRMWARE_BYTES - 16, &mut bytes).unwrap();
    assert_eq!(bytes, [0xA5; 16]);
    assert_eq!(firmware.copy(&mut bridge, FAKE_FIRMWARE_BYTES - 15, &mut bytes).unwrap_err(), Error::InvalidArgument);
    assert_eq!(firmware.copy(&mut bridge, u64::MAX, &mut bytes).unwrap_err(), Error::InvalidArgument);
    assert_eq!(buffer.write(&mut bridge, DMA_PAGE_BYTES, &[1]).unwrap_err(), Error::InvalidArgument);
    assert_eq!(buffer.read(&mut bridge, DMA_PAGE_BYTES - 16, &mut bytes), Ok(()));
}

#[test]
fn fence_signals_and_fails_through_the_bridge() {
    let _case = Case::start();
    let mut bridge = FakeBridge::default();
    let done = Fence::create(&mut bridge, 1, 1).unwrap();
    let hung = Fence::create(&mut bridge, 1, 2).unwrap();

    assert!(!done.is_signaled(&mut bridge));
    done.signal(&mut bridge);
    hung.fail(&mut bridge, Error::TimedOut);

    assert!(done.is_signaled(&mut bridge));
    assert_eq!(bridge.signalled, vec![(done.handle(), 0), (hung.handle(), Error::TimedOut.to_errno())]);
}

#[test]
fn report_lists_every_kind_with_live_and_created_counts() {
    let _case = Case::start();
    let mut bridge = FakeBridge::default();
    let page = DmaPage::alloc(&mut bridge).unwrap();
    let mut report = String::new();

    write_report(&mut report).unwrap();
    drop(page);

    let lines: Vec<&str> = report.lines().collect();
    assert_eq!(lines[0], "kind live created dev0 dev1 dev2 dev3");
    assert_eq!(lines.len(), OWNER_KINDS.len() + 1);

    let page_line = lines.iter().find(|line| line.starts_with("dma_page ")).unwrap();
    let fields: Vec<&str> = page_line.split(' ').collect();
    assert_eq!(fields[1], "1");
    assert!(fields[2].parse::<u64>().unwrap() >= 1);
}
