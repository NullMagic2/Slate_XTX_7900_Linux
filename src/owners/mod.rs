//! Module: slate_xtx::owners
//! Purpose: one owner type for kernel objects the C bridge creates, with live counters.
//! Created: 2026-12-09
//! Architecture: device::probe and the typed owners in owners::objects hold these values;
//! dropping one calls the release function the kernel layer supplied, which performs
//! the bridge calls that free the object. kernel/freestanding.rs closes admission and
//! reports non-zero counters at module unload and serves the debugfs owner report; the
//! test suites fail when a counter is non-zero after a suite finishes.

pub mod objects;

use core::fmt::{self, Write};
use core::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};

use crate::error::{Error, Result};

/// Every kind of kernel object Rust owns. Add new kinds before the last one and
/// extend OWNER_KINDS and name together.
/// One byte, so an owner's kind and device scope share the word beside its handle and
/// release function: owners sit in many stack frames, which must not grow (TD01).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum OwnerKind {
    /// pci_enable_device and bus mastering state.
    PciEnable,
    /// A requested and ioremapped PCI BAR.
    BarMapping,
    /// An allocated and registered drm_device.
    DrmDevice,
    /// MSI or MSI-X vectors from pci_alloc_irq_vectors.
    IrqVectors,
    /// One handler installed on a vector with request_irq.
    IrqHandler,
    /// A work item on the module workqueue; cancelled before it is freed.
    WorkItem,
    /// A high-resolution timer; cancelled before it is freed.
    Timer,
    /// A firmware image from request_firmware.
    Firmware,
    /// A coherent DMA buffer from dma_alloc_coherent.
    DmaBuffer,
    /// One system page mapped for device access with dma_map_page.
    DmaPage,
    /// A kvzalloc'd kernel buffer, such as the VBIOS image or the ATOM workspace.
    KernelBuffer,
    /// One reference to a dma_fence the driver created.
    Fence,
    /// One reference to a GEM buffer object.
    BufferObject,
    /// The C object of a user GEM buffer, freed after its GEM part is released.
    GemObject,
    /// An array of DMA-mapped system pages backing a GTT buffer.
    SystemPages,
    /// A registered shrinker, unregistered (waiting for its callbacks) when dropped.
    Shrinker,
    /// A callback on a foreign dma_fence that wakes the scheduler when it signals.
    FenceWatch,
    /// One reference to any dma_fence (a syncobj's, or a job's taken for a wait);
    /// dropping it only puts the reference and never signals.
    FenceReference,
    /// A dmem cgroup region for the device's VRAM, unregistered when dropped.
    DmemRegion,
    /// VRAM bytes charged to a dmem cgroup pool, uncharged when dropped.
    DmemCharge,
    /// A registered hwmon device, unregistered when dropped (M09).
    HwmonDevice,
    /// The display manager with its DC instance and DMUB service (kernel/dm).
    DisplayManager,
    /// A copy of DC's state frozen before a full reset, replayed after it (DP05).
    DisplayState,
    /// The DRM atomic state saved for system suspend (DP06).
    DisplayAtomicState,
    /// One reference to a DC object held by a validation arena (DP08).
    DcObject,
    /// A delayed work item on the module workqueue; disabled and cancelled, its timer
    /// included, before it is freed (TD04).
    DelayedWork,
}

/// Number of owner kinds; sizes the counter tables.
pub const OWNER_KIND_COUNT: usize = OwnerKind::DelayedWork as usize + 1;

/// All kinds in declaration order, for reports.
pub const OWNER_KINDS: [OwnerKind; OWNER_KIND_COUNT] = [
    OwnerKind::PciEnable,
    OwnerKind::BarMapping,
    OwnerKind::DrmDevice,
    OwnerKind::IrqVectors,
    OwnerKind::IrqHandler,
    OwnerKind::WorkItem,
    OwnerKind::Timer,
    OwnerKind::Firmware,
    OwnerKind::DmaBuffer,
    OwnerKind::DmaPage,
    OwnerKind::KernelBuffer,
    OwnerKind::Fence,
    OwnerKind::BufferObject,
    OwnerKind::GemObject,
    OwnerKind::SystemPages,
    OwnerKind::Shrinker,
    OwnerKind::FenceWatch,
    OwnerKind::FenceReference,
    OwnerKind::DmemRegion,
    OwnerKind::DmemCharge,
    OwnerKind::HwmonDevice,
    OwnerKind::DisplayManager,
    OwnerKind::DisplayState,
    OwnerKind::DisplayAtomicState,
    OwnerKind::DcObject,
    OwnerKind::DelayedWork,
];

static LIVE: [AtomicI64; OWNER_KIND_COUNT] = [const { AtomicI64::new(0) }; OWNER_KIND_COUNT];

/// Device scopes (one per device slot, as MAX_DEVICES in kernel/freestanding.rs): live
/// owners of each kind that belong to one device, so remove can tell its own leaks from
/// another card's live objects (TD01).
pub const MAX_SCOPES: usize = 4;
/// An owner that belongs to no device (module-wide objects, or a bridge without scope).
const NO_SCOPE: u8 = u8::MAX;
static LIVE_SCOPED: [[AtomicI64; OWNER_KIND_COUNT]; MAX_SCOPES] =
    [const { [const { AtomicI64::new(0) }; OWNER_KIND_COUNT] }; MAX_SCOPES];
static CREATED: [AtomicU64; OWNER_KIND_COUNT] = [const { AtomicU64::new(0) }; OWNER_KIND_COUNT];

/// False once module unload has begun; checked owners refuse new objects then.
static ADMISSION_OPEN: AtomicBool = AtomicBool::new(true);

impl OwnerKind {
    /// Short name used in leak reports and the debugfs owner file.
    pub const fn name(self) -> &'static str {
        match self {
            OwnerKind::PciEnable => "pci_enable",
            OwnerKind::BarMapping => "bar_mapping",
            OwnerKind::DrmDevice => "drm_device",
            OwnerKind::IrqVectors => "irq_vectors",
            OwnerKind::IrqHandler => "irq_handler",
            OwnerKind::WorkItem => "work_item",
            OwnerKind::Timer => "timer",
            OwnerKind::Firmware => "firmware",
            OwnerKind::DmaBuffer => "dma_buffer",
            OwnerKind::DmaPage => "dma_page",
            OwnerKind::KernelBuffer => "kernel_buffer",
            OwnerKind::Fence => "fence",
            OwnerKind::BufferObject => "buffer_object",
            OwnerKind::GemObject => "gem_object",
            OwnerKind::SystemPages => "system_pages",
            OwnerKind::Shrinker => "shrinker",
            OwnerKind::FenceWatch => "fence_watch",
            OwnerKind::FenceReference => "fence_reference",
            OwnerKind::DmemRegion => "dmem_region",
            OwnerKind::DmemCharge => "dmem_charge",
            OwnerKind::HwmonDevice => "hwmon_device",
            OwnerKind::DisplayManager => "display_manager",
            OwnerKind::DisplayState => "display_state",
            OwnerKind::DisplayAtomicState => "display_atomic_state",
            OwnerKind::DcObject => "dc_object",
            OwnerKind::DelayedWork => "delayed_work",
        }
    }
}

/// Returns the number of live owners of one kind.
pub fn live_count(kind: OwnerKind) -> i64 {
    LIVE[kind as usize].load(Ordering::Relaxed)
}

/// Returns how many owners of one kind were ever adopted since module load.
pub fn created_count(kind: OwnerKind) -> u64 {
    CREATED[kind as usize].load(Ordering::Relaxed)
}

/// Live owners of one kind that belong to a device scope.
pub fn scoped_count(scope: usize, kind: OwnerKind) -> i64 {
    LIVE_SCOPED.get(scope).map(|counters| counters[kind as usize].load(Ordering::Relaxed)).unwrap_or(0)
}

/// The first kind still live in a device scope, starting at index from; remove calls it
/// after the device's teardown to name what that device leaked.
pub fn next_scoped_leak(scope: usize, from: usize) -> Option<(usize, OwnerKind, i64)> {
    (from..OWNER_KIND_COUNT)
        .map(|index| (index, OWNER_KINDS[index], scoped_count(scope, OWNER_KINDS[index])))
        .find(|(_, _, count)| *count != 0)
}

/// Returns the first kind with a non-zero counter, starting the scan at index from.
pub fn next_leak(from: usize) -> Option<(usize, OwnerKind, i64)> {
    let mut index = from;

    while index < OWNER_KIND_COUNT {
        let kind = OWNER_KINDS[index];
        let count = live_count(kind);

        if count != 0 {
            return Some((index, kind, count));
        }

        index += 1;
    }

    None
}

/// Stops admitting new checked owners. Module exit calls this before the leak
/// report, so an object created by late deferred work is freed at once.
pub fn close_admission() {
    ADMISSION_OPEN.store(false, Ordering::SeqCst);
}

/// Admits checked owners again; module init state, also used between test cases.
pub fn reopen_admission() {
    ADMISSION_OPEN.store(true, Ordering::SeqCst);
}

/// True while new checked owners are admitted.
pub fn admission_open() -> bool {
    ADMISSION_OPEN.load(Ordering::SeqCst)
}

/// Fails with NoDevice once unload has begun, before any bridge object is created.
pub fn require_admission() -> Result<()> {
    if admission_open() {
        Ok(())
    } else {
        Err(Error::NoDevice)
    }
}

/// Writes one line per kind, "name live created dev0 dev1 dev2 dev3", after a header
/// line; the device columns are the per-device scopes (TD01).
pub fn write_report<W: Write>(out: &mut W) -> fmt::Result {
    writeln!(out, "kind live created dev0 dev1 dev2 dev3")?;

    for kind in OWNER_KINDS {
        write!(out, "{} {} {}", kind.name(), live_count(kind), created_count(kind))?;
        for scope in 0..MAX_SCOPES {
            write!(out, " {}", scoped_count(scope, kind))?;
        }
        writeln!(out)?;
    }

    Ok(())
}

/// Releases one bridge object; supplied by the kernel layer or a test double.
pub type ReleaseFn = fn(OwnerKind, u64);

/// The single Rust owner of one bridge object. Dropping it releases the object once.
#[derive(Debug)]
pub struct BridgeObject {
    kind: OwnerKind,
    handle: u64,
    release: ReleaseFn,
    scope: u8,
}

impl BridgeObject {
    /// Takes ownership of a handle the bridge just returned and counts it live.
    /// Probe uses this directly: the PCI core never runs probe during module exit.
    pub fn adopt(kind: OwnerKind, handle: u64, release: ReleaseFn) -> BridgeObject {
        LIVE[kind as usize].fetch_add(1, Ordering::Relaxed);
        CREATED[kind as usize].fetch_add(1, Ordering::Relaxed);

        BridgeObject { kind, handle, release, scope: NO_SCOPE }
    }

    /// Counts the owner in a device's scope as well (TD01); out-of-range scopes and None
    /// leave it module-wide. Out of line: it sits on every creation path.
    #[inline(never)]
    pub fn in_scope(mut self, scope: Option<usize>) -> BridgeObject {
        if let Some(scope) = scope.filter(|scope| *scope < MAX_SCOPES) {
            if self.scope == NO_SCOPE {
                LIVE_SCOPED[scope][self.kind as usize].fetch_add(1, Ordering::Relaxed);
                self.scope = scope as u8;
            }
        }

        self
    }

    /// The device scope, if any.
    pub fn scope(&self) -> Option<usize> {
        (self.scope != NO_SCOPE).then_some(self.scope as usize)
    }

    /// Like adopt, for objects created at run time. A zero handle is refused; when
    /// unload began while the bridge call ran, the object is released at once.
    pub fn adopt_checked(kind: OwnerKind, handle: u64, release: ReleaseFn) -> Result<BridgeObject> {
        if handle == 0 {
            return Err(Error::NoDevice);
        }

        let object = BridgeObject::adopt(kind, handle, release);

        if !admission_open() {
            drop(object);

            return Err(Error::NoDevice);
        }

        Ok(object)
    }

    /// The kind of object this owner holds.
    pub fn kind(&self) -> OwnerKind {
        self.kind
    }

    /// The opaque bridge handle, for bridge calls that use the object.
    pub fn handle(&self) -> u64 {
        self.handle
    }
}

/// The scoped half of a drop, out of line so the drops inlined everywhere stay as
/// small as before scopes existed (the ioctl paths have no stack to spare).
#[cold]
#[inline(never)]
fn leave_scope(scope: u8, kind: OwnerKind) {
    if let Some(counters) = LIVE_SCOPED.get(scope as usize) {
        counters[kind as usize].fetch_sub(1, Ordering::Relaxed);
    }
}

impl Drop for BridgeObject {
    fn drop(&mut self) {
        (self.release)(self.kind, self.handle);

        LIVE[self.kind as usize].fetch_sub(1, Ordering::Relaxed);
        if self.scope != NO_SCOPE {
            leave_scope(self.scope, self.kind);
        }
    }
}
