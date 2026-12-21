//! Module: slate_xtx::device::probe
//! Purpose: probe and remove as one state machine that undoes completed steps in reverse.
//! Created: 2026-12-09
//! Ported from: amdgpu_drv.c amdgpu_pci_probe and amdgpu_pci_remove, Linux 7.4-rc6.
//! Architecture: kernel/freestanding.rs implements ProbeBridge with one bridge call per
//! method and keeps the returned ProbedDevice until remove. This module owns the step
//! order and the claim decision; owners releases each object exactly once.

use crate::device::bars::{self, VramBarFacts, DOORBELL_BAR_INDEX, REGISTER_BAR_INDEX, VRAM_BAR_INDEX};
use crate::device::discovery::GcInfo;
use crate::device::discovery::{self, IpMap};
use crate::device::discovery::{GC_HWID, NBIF_HWID};
use crate::device::discovery_read::{self, ReadError, Registers};
use crate::device::identity::PciIdentity;
use crate::device::ip::{BlockFailure, BlockStatus, BlockType, IpBlock, IpLifecycle, LifecycleHooks, MAX_IP_BLOCKS};
use crate::device::ownership::{decide_claim, Claim, Refusal};
use crate::display::{Display, DisplayContext, DisplayOp, DisplayPrepare, DisplaySetup};
use crate::error::Error;
use crate::firmware::ucode::UcodeId;
use crate::ip::cp_firmware::{self, EngineFirmware};
use crate::ip::gfx11::{CpFirmware, Gfx11, GfxContext};
use crate::ip::gmc11::{Gmc11, GmcContext, McLayout};
use crate::ip::ih6::{Ih6, IhContext};
use crate::ip::jpeg4::{Jpeg4, JpegContext};
use crate::ip::mes11::{Mes11, MesContext, MesFirmware};
use crate::ip::psp13::{Psp13, PspContext, PspFailure};
use crate::ip::psp_training::TrainingRegion;
use crate::ip::sdma6::{Sdma6, SdmaContext};
use crate::ip::soc21::{AspmFacts, CommonContext, Soc21Common, GC_11_0_0_CG_FLAGS, GC_11_0_0_PG_FLAGS};
use crate::ip::vcn4::{PspAccess, Vcn4, VcnContext, VcnPolicy};
use crate::ip::Hardware;
use crate::memory::layout::KernelVram;
use crate::owners::objects::{CallbackFn, DmaPage, IrqHandler, IrqVectors, WorkItem};
use crate::submit::host::{host_offset, HostPool, HostView};
use crate::owners::objects::{FirmwareImage, ObjectBridge};
use crate::owners::{BridgeObject, OwnerKind, ReleaseFn};
use crate::power::gfxoff::GfxoffAction;
use crate::power::gfxoff::GfxoffControl;
use crate::power::{gfx_off_ctrl, PowerContext, PowerManager, PowerParams, Smu13Block};
use crate::recovery::ladder::RecoveryState;
use crate::recovery::ladder::VideoRingKind;
use crate::recovery::vram_magic::VramResetMagic;
use crate::regs::gc_11_0_0::GRBM_STATUS;
use crate::regs::nbio_4_3_0::{BIF_BX_PF0_RSMU_DATA, BIF_BX_PF0_RSMU_INDEX};
use crate::regs::resolve;
use crate::submit::ctx::ContextManager;
use crate::submit::ib::IbPool;
use crate::submit::irq::IrqStats;
use crate::submit::sched::{Finished, Scheduler, TimeoutConfig};
use crate::submit::state::{SubmitState, NUM_RINGS};
use crate::submit::wb::Writeback;
use crate::submit::GpuMemory;
use crate::userq::manager::UserQueues;
use crate::vbios::atom::{AtomBios, AtomCard, WS_POOL_DWORDS};
use crate::vbios::post::{self as vbios_post, PostError};
use crate::vbios::sources::{self, VbiosSource, ATRM_MAX_BYTES, ATRM_PAGE_BYTES, DGPU_SOURCE_ORDER, VRAM_SHADOW_BYTES};
use crate::vbios::{self, find_vfct_image, PciLocation, VbiosError, ATOM_FIRMWARE_CAP_ENABLE_2STAGE_BIST_TRAINING};

/// Firmware file that replaces the VRAM copy of the discovery table on request.
pub const DISCOVERY_FIRMWARE: &str = "amdgpu/ip_discovery.bin";

/// The file must hold at least the binary header through binary_size.
const DISCOVERY_FIRMWARE_MIN_BYTES: usize = 12;

/// Loads amdgpu/ip_discovery.bin into the discovery buffer, as
/// amdgpu_discovery_read_binary_from_file does; the image is released right after.
fn read_discovery_file<B: ProbeBridge>(bridge: &mut B, output: &mut [u8]) -> Result<(), ReadError> {
    let mut objects = bridge.objects();
    let image = FirmwareImage::request(&mut objects, DISCOVERY_FIRMWARE).map_err(ReadError::FirmwareMissing)?;
    let size = image.size() as usize;

    if size > output.len() {
        return Err(ReadError::FirmwareTooLarge);
    }

    if size < DISCOVERY_FIRMWARE_MIN_BYTES {
        return Err(ReadError::FirmwareTooSmall);
    }

    output.fill(0);
    image.copy(&mut objects, 0, &mut output[..size]).map_err(ReadError::FirmwareMissing)
}

/// Facts the bridge reports for choosing VBIOS sources.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VbiosFacts {
    /// Removable (Thunderbolt or similar) devices never use ATRM.
    pub removable: bool,
    /// A shadowed ROM or the default VGA device prefers the ROM BAR to a platform copy.
    pub prefer_rom: bool,
}

/// Probe steps that leave a kernel object behind, in the order they run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(usize)]
pub enum ProbeStage {
    PciEnabled,
    RegistersMapped,
    VbiosLoaded,
    AtomScratch,
    AtomWorkspace,
    DoorbellsMapped,
    VramMapped,
    DrmRegistered,
}

/// Number of probe stages; sizes the owner table.
pub const PROBE_STAGE_COUNT: usize = ProbeStage::DrmRegistered as usize + 1;

impl ProbeStage {
    /// The owner kind that this stage's object is counted under.
    pub const fn owner_kind(self) -> OwnerKind {
        match self {
            ProbeStage::PciEnabled => OwnerKind::PciEnable,
            ProbeStage::RegistersMapped => OwnerKind::BarMapping,
            ProbeStage::VbiosLoaded => OwnerKind::KernelBuffer,
            ProbeStage::AtomScratch | ProbeStage::AtomWorkspace => OwnerKind::KernelBuffer,
            ProbeStage::DoorbellsMapped => OwnerKind::BarMapping,
            ProbeStage::VramMapped => OwnerKind::BarMapping,
            ProbeStage::DrmRegistered => OwnerKind::DrmDevice,
        }
    }
}

/// Kernel calls the probe sequence needs. Each method is one bridge call that
/// returns an opaque non-zero handle for the object it created.
pub trait ProbeBridge {
    fn enable_device(&mut self) -> Result<u64, Error>;
    /// Requests and maps a BAR; write_combined suits the VRAM aperture.
    fn map_bar(&mut self, bar: u32, write_combined: bool) -> Result<u64, Error>;
    fn vram_bar_facts(&mut self) -> Result<VramBarFacts, Error>;
    /// Resizes BAR 0 to a ReBAR size index; called only before BARs 0 and 2 are mapped.
    fn resize_vram_bar(&mut self, size_index: u32) -> Result<(), Error>;
    /// Bus position of the device, for matching a VFCT image.
    fn pci_location(&mut self) -> Result<PciLocation, Error>;
    /// Copies of the ACPI VFCT table, the PCI option ROM, the platform ROM copy and the
    /// ACPI ATRM image, as zeroed kernel buffers.
    fn fetch_vfct(&mut self) -> Result<u64, Error>;
    fn fetch_rom(&mut self) -> Result<u64, Error>;
    fn fetch_platform_rom(&mut self) -> Result<u64, Error>;
    fn fetch_atrm(&mut self, bytes: u64, page: u32) -> Result<u64, Error>;
    fn vbios_facts(&mut self) -> Result<VbiosFacts, Error>;
    /// True when the discovery_file module parameter asks for amdgpu/ip_discovery.bin.
    fn discovery_file_requested(&self) -> bool;
    /// Typed-owner access (firmware requests) for this device.
    type Objects: ObjectBridge;
    fn objects(&self) -> Self::Objects;
    fn alloc_buffer(&mut self, bytes: usize) -> Result<u64, Error>;
    /// The bytes of a kernel buffer this probe owns.
    fn buffer(&self, handle: u64) -> &[u8];
    fn buffer_mut(&mut self, handle: u64) -> &mut [u8];
    /// Serialize POST against display firmware commands sharing the ATOM scratch area.
    fn with_atom_access<T>(&mut self, run: impl FnOnce(&mut Self) -> T) -> Result<T, Error> {
        Ok(run(self))
    }
    /// The VBIOS bytes with the ATOM scratch and workspace buffers as dwords; the three
    /// handles name distinct buffers, so the views never alias.
    fn post_buffers(&mut self, vbios: u64, scratch: u64, workspace: u64) -> (&[u8], &mut [u32], &mut [u32]);
    /// Register, delay and clock access for the ATOM interpreter on one register BAR.
    type Card: AtomCard;
    fn atom_card(&self, bar: u64) -> Self::Card;
    /// Writes a 32 or 64-bit doorbell at a dword index of the doorbell BAR, after a
    /// write barrier.
    fn doorbell_write(&mut self, bar: u64, index: u32, value: u64, wide: bool) -> Result<(), Error>;
    /// pci_set_master.
    fn set_bus_master(&mut self) -> Result<(), Error>;
    /// Bus address where a BAR starts (pci_resource_start).
    fn bar_start(&mut self, bar: u32) -> Result<u64, Error>;
    /// The link and CPU facts the ASPM decision uses.
    fn aspm_facts(&mut self) -> Result<AspmFacts, Error>;
    /// Writes count copies of a 64-bit value at a byte offset of a BAR mapping.
    fn mmio_fill64(&mut self, bar: u64, offset: u64, value: u64, count: u64) -> Result<(), Error>;
    /// Reads or writes one dword register of a BAR mapping made by map_bar.
    fn mmio_read32(&mut self, bar: u64, dword: u32) -> Result<u32, Error>;
    fn mmio_write32(&mut self, bar: u64, dword: u32, value: u32) -> Result<(), Error>;
    /// Sends dwords past the end of the register BAR through the RSMU index/data pair,
    /// as amdgpu_device_rreg/wreg fall back to amdgpu_device_indirect_rreg/wreg.
    fn mmio_set_indirect(&mut self, _bar: u64, _index_dword: u32, _data_dword: u32) -> Result<(), Error> {
        Ok(())
    }
    /// A KERN_INFO line for bring-up diagnostics; the models drop it.
    fn log_info(&mut self, _message: core::fmt::Arguments<'_>) {}
    /// Optional power transition checkpoints. These require no register reads.
    fn trace_pm(&mut self, _stage: &str) {}
    /// Copies bytes to or from a BAR mapping at a byte offset (memcpy_toio, memcpy_fromio).
    fn mmio_write_bytes(&mut self, bar: u64, offset: u64, source: &[u8]) -> Result<(), Error>;
    fn mmio_read_bytes(&mut self, bar: u64, offset: u64, destination: &mut [u8]) -> Result<(), Error>;
    fn register_drm(&mut self, cookie: u64) -> Result<u64, Error>;
    fn release_fn(&self) -> ReleaseFn;
    /// The power module parameters (runpm, ppfeaturemask, cg_mask, pg_mask).
    fn power_params(&self) -> PowerParams {
        PowerParams::DEFAULT
    }
    /// The device slot the probe runs for, so its objects count in its scope (TD01).
    fn scope(&self) -> Option<usize> {
        None
    }
    /// Monotonic milliseconds.
    fn monotonic_ms(&mut self) -> u64 {
        0
    }
    /// The PCIe generation index and width code both the card and the platform allow.
    fn pcie_link_caps(&mut self) -> (u8, u8) {
        (PCIE_GEN4_INDEX, PCIE_WIDTH_X16_CODE)
    }
    /// power_supply_is_system_supplied.
    fn ac_power(&mut self) -> bool {
        true
    }
    /// True while the device resumes from S3 (adev->in_s3).
    fn resuming_from_s3(&self) -> bool {
        false
    }
    /// Saves PCI config space before an ASIC Mode1 reset on resume.
    fn pci_save_state(&mut self) -> Result<(), Error> {
        Ok(())
    }
    /// Restores PCI config space and bus mastering after an ASIC Mode1 reset on resume.
    fn pci_restore_state(&mut self) {}
    /// The vcnfw_log parameter (amdgpu_vcnfw_log): VCN firmware logging, off by default.
    fn vcnfw_log(&self) -> bool {
        false
    }

    /// Display (M10): whether this bridge drives display; without it the card stays
    /// headless (test doubles and builds without kernel/dm).
    fn display_supported(&self) -> bool {
        false
    }

    /// Display (M10): creates the display manager.
    fn display_create(&mut self, _setup: &DisplaySetup) -> Result<u64, Error> {
        Err(Error::NoDevice)
    }

    /// Runs one display-manager step and returns its result handle.
    fn display_op(&mut self, _manager: u64, _op: DisplayOp, _argument: u64) -> Result<u64, Error> {
        Err(Error::NoDevice)
    }

    /// Forgets the kernel-side display state of a device whose manager is gone.
    fn display_teardown(&mut self, _cookie: u64) {}
}

/// The default link caps: PCIe 4.0 (index 3) at x16 (width code 6).
const PCIE_GEN4_INDEX: u8 = 3;
const PCIE_WIDTH_X16_CODE: u8 = 6;

/// The bridge objects of one device, in probe order. Teardown is idempotent.
#[derive(Debug)]
pub struct DeviceObjects {
    slots: [Option<BridgeObject>; PROBE_STAGE_COUNT],
}

impl DeviceObjects {
    /// An empty table, as at the start of probe.
    pub const fn new() -> DeviceObjects {
        DeviceObjects { slots: [const { None }; PROBE_STAGE_COUNT] }
    }

    /// True when no stage has an object.
    pub fn is_empty(&self) -> bool {
        self.slots.iter().all(|slot| slot.is_none())
    }

    /// True when the stage completed and its object is still held.
    pub fn has(&self, stage: ProbeStage) -> bool {
        self.slots[stage as usize].is_some()
    }

    /// The bridge handle of a completed stage, for calls that use the object.
    pub fn handle(&self, stage: ProbeStage) -> Option<u64> {
        self.slots[stage as usize].as_ref().map(|object| object.handle())
    }

    /// Records a completed stage. Stages must arrive strictly in order, so the
    /// reverse walk in teardown always undoes the newest step first.
    pub fn record(&mut self, stage: ProbeStage, object: BridgeObject) -> Result<(), Error> {
        let later_done = self.slots[stage as usize..].iter().any(|slot| slot.is_some());

        if later_done || object.kind() != stage.owner_kind() {
            return Err(Error::Busy);
        }

        self.slots[stage as usize] = Some(object);

        Ok(())
    }

    /// Releases the objects of this stage and every later one, newest first.
    pub fn release_from(&mut self, stage: ProbeStage) {
        for slot in self.slots[stage as usize..].iter_mut().rev() {
            drop(slot.take());
        }
    }

    /// Releases every held object, newest first. Safe to call more than once.
    pub fn teardown(&mut self) {
        for slot in self.slots.iter_mut().rev() {
            drop(slot.take());
        }
    }
}

impl Default for DeviceObjects {
    fn default() -> DeviceObjects {
        DeviceObjects::new()
    }
}

impl Drop for DeviceObjects {
    fn drop(&mut self) {
        self.teardown();
    }
}

/// Why probe did not bind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProbeFailure {
    /// The ownership check refused the device.
    Refused(Refusal),
    /// A bridge call failed.
    Bridge(ProbeStage, Error),
    /// No usable ATOM BIOS was found.
    Vbios(VbiosError),
    /// The card needed posting and asic_init failed.
    Post(PostError),
    /// An IP block failed to come up; every block that did was taken down again.
    Block(BlockFailure),
    /// PSP failed; the PSP detail names the firmware file or the step that failed.
    Psp(BlockFailure, PspFailure),
}

impl ProbeFailure {
    /// The errno the PCI core receives; refusals are ENODEV so the device stays free.
    pub fn to_errno(self) -> i32 {
        match self {
            ProbeFailure::Refused(_) => Error::NoDevice.to_errno(),
            ProbeFailure::Bridge(_, error) => error.to_errno(),
            ProbeFailure::Post(PostError::PspBootloaderTimeout) => Error::TimedOut.to_errno(),
            ProbeFailure::Vbios(_) | ProbeFailure::Post(_) => Error::NoDevice.to_errno(),
            ProbeFailure::Block(failure) | ProbeFailure::Psp(failure, _) => failure.error.to_errno(),
        }
    }
}

/// One device slot. Dropping or resetting it runs remove.
#[derive(Debug)]
pub struct ProbedDevice {
    pub identity: PciIdentity,
    pub ip_map: IpMap,
    /// VRAM size from RCC_CONFIG_MEMSIZE, in bytes.
    pub vram_size: u64,
    /// CPU-visible VRAM through BAR 0, in bytes.
    pub visible_vram_size: u64,
    /// GRBM_STATUS read through the generated GC table at the end of probe.
    pub grbm_status: u32,
    /// IP blocks brought up at probe, and their saved lifecycle status.
    pub common: Soc21Common,
    pub gmc: Gmc11,
    pub ih: Ih6,
    pub psp: Psp13,
    /// The SMU block with the device's power state, and the GFXOFF control (M09).
    pub smu: Smu13Block,
    pub gfxoff: GfxoffControl,
    /// True while mapped user/KFD queues hold a GFXOFF disallow reference.
    pub userq_gfxoff_held: bool,
    /// True while active 3D game boost holds a GFXOFF disallow reference.
    pub gfx_boost_gfxoff_held: bool,
    pub gfx: Gfx11,
    pub sdma: Sdma6,
    pub vcn: Vcn4,
    pub jpeg: Jpeg4,
    pub mes: Mes11,
    /// Rings, writeback slots and MES state shared by GFX, SDMA and MES.
    pub submit: SubmitState,
    /// The job scheduler and the GPU contexts of every open file (CS02, CS04).
    pub sched: Scheduler,
    pub contexts: ContextManager,
    /// The GC info table of the discovery binary, and the engine firmware facts.
    pub gc_info: Option<GcInfo>,
    pub engine_firmware: Option<EngineFirmware>,
    pub irq_stats: IrqStats,
    /// GPU recovery state machine, reset magic and coredump (M07).
    pub recovery: RecoveryState,
    /// User-mode queues, their fences and their processes' eviction fences (M12).
    pub userq: UserQueues,
    /// The MSI vector, its handler and the work item that drains IH; dropped first.
    pub interrupts: Option<DeviceInterrupts>,
    /// The GMC layout and the kernel VRAM left after GMC, for blocks that follow it.
    pub mc_layout: Option<McLayout>,
    pub kernel_vram: Option<KernelVram>,
    /// Bytes the VBIOS keeps at the top of VRAM, and the DRAM training region when the
    /// VBIOS supports two-stage training (amdgpu_ttm_init_fw/mem_train_resv_region).
    pub fw_reserved_bytes: u64,
    pub training_region: Option<TrainingRegion>,
    pub ip_status: [BlockStatus; MAX_IP_BLOCKS],
    /// The system page faulting GPU accesses go to (adev->dummy_page_addr).
    pub dummy_page: Option<DmaPage>,
    /// System memory for writeback slots and the IH rings, mapped by the GART.
    pub host_pool: Option<HostPool>,
    /// The VRAM BAR resize that probe attempted, if any, and its result.
    pub vram_bar_resize: Option<(u32, Result<(), Error>)>,
    /// Where the VBIOS came from and its byte range in the VbiosLoaded buffer.
    pub vbios: Option<VbiosImage>,
    /// Whether probe had to post the card.
    pub posted: bool,
    /// The display block (M10): DC's manager, its pool and reset state.
    pub display: Display,
    /// The INFO facts read once at probe (M11).
    pub info: crate::device::info::StaticFacts,
    pub objects: DeviceObjects,
}

/// PCI identity of an empty slot.
const NO_DEVICE: PciIdentity = PciIdentity { vendor: 0, device: 0, revision: 0 };

impl ProbedDevice {
    /// An empty slot, usable in a static.
    pub const fn empty() -> ProbedDevice {
        ProbedDevice {
            identity: NO_DEVICE,
            ip_map: IpMap::new(),
            vram_size: 0,
            visible_vram_size: 0,
            grbm_status: 0,
            common: Soc21Common::EMPTY,
            gmc: Gmc11 { layout: McLayout::EMPTY, gart_table: 0, mem_scratch: 0, dummy_page: 0, host_pool: 0 },
            ih: Ih6::EMPTY,
            psp: Psp13::new(),
            smu: Smu13Block::INITIAL,
            gfxoff: GfxoffControl::INITIAL,
            userq_gfxoff_held: false,
            gfx_boost_gfxoff_held: false,
            gfx: Gfx11::EMPTY,
            sdma: Sdma6 { burst_nop: false },
            vcn: Vcn4::EMPTY,
            jpeg: Jpeg4 { present: false, ungated: false, dpm_enabled: false, gb_addr_config: 0 },
            mes: Mes11 { resuming: false },
            submit: SubmitState::EMPTY,
            sched: Scheduler::EMPTY,
            contexts: ContextManager::EMPTY,
            gc_info: None,
            engine_firmware: None,
            irq_stats: IrqStats::EMPTY,
            recovery: RecoveryState::EMPTY,
            userq: UserQueues::EMPTY,
            interrupts: None,
            mc_layout: None,
            kernel_vram: None,
            fw_reserved_bytes: 0,
            training_region: None,
            ip_status: [BlockStatus::EMPTY; MAX_IP_BLOCKS],
            dummy_page: None,
            host_pool: None,
            vram_bar_resize: None,
            vbios: None,
            posted: false,
            display: Display::new(),
            info: crate::device::info::StaticFacts::EMPTY,
            objects: DeviceObjects::new(),
        }
    }

    /// Releases every bridge object newest first and clears the slot in place.
    pub fn reset(&mut self) {
        // Interrupts stop before anything they could touch goes away.
        self.interrupts = None;
        // The dummy page is DMA-mapped for the device, so it goes while PCI is still enabled.
        self.dummy_page = None;
        self.host_pool = None;
        self.psp.reset();
        self.smu.manager.reset();
        self.gfxoff = GfxoffControl::INITIAL;
        self.userq_gfxoff_held = false;
        self.gfx_boost_gfxoff_held = false;
        self.objects.teardown();
        self.ih = Ih6::EMPTY;
        self.gfx = Gfx11::EMPTY;
        self.sdma = Sdma6 { burst_nop: false };
        self.vcn = Vcn4::EMPTY;
        self.jpeg = Jpeg4::default();
        self.mes = Mes11 { resuming: false };
        self.submit = SubmitState::EMPTY;
        self.sched.clear();
        self.contexts.clear();
        self.gc_info = None;
        self.engine_firmware = None;
        self.irq_stats = IrqStats::EMPTY;
        self.recovery.reset();
        self.userq.clear();
        self.mc_layout = None;
        self.kernel_vram = None;
        self.fw_reserved_bytes = 0;
        self.training_region = None;
        self.ip_map.clear();
        self.identity = NO_DEVICE;
        self.vram_size = 0;
        self.visible_vram_size = 0;
        self.grbm_status = 0;
        self.ip_status = [BlockStatus::EMPTY; MAX_IP_BLOCKS];
        self.vram_bar_resize = None;
        self.vbios = None;
        self.posted = false;
        self.display.reset();
        self.info = crate::device::info::StaticFacts::EMPTY;
    }

    /// True when probe completed on this slot and remove has not run.
    pub fn is_bound(&self) -> bool {
        self.objects.has(ProbeStage::DrmRegistered)
    }
}

fn adopt(stage: ProbeStage, result: Result<u64, Error>, release: ReleaseFn) -> Result<BridgeObject, ProbeFailure> {
    match result {
        Ok(handle) if handle != 0 => Ok(BridgeObject::adopt(stage.owner_kind(), handle, release)),
        Ok(_) => Err(ProbeFailure::Bridge(stage, Error::NoDevice)),
        Err(error) => Err(ProbeFailure::Bridge(stage, error)),
    }
}

fn run_stage<B: ProbeBridge>(
    objects: &mut DeviceObjects,
    stage: ProbeStage,
    result: Result<u64, Error>,
    bridge: &B,
) -> Result<(), ProbeFailure> {
    let object = adopt(stage, result, bridge.release_fn())?.in_scope(bridge.scope());

    objects.record(stage, object).map_err(|error| ProbeFailure::Bridge(stage, error))
}

/// Register access through the mapped register BAR, for discovery_read.
struct BarRegisters<'a, B: ProbeBridge> {
    bridge: &'a mut B,
    bar: u64,
}

impl<B: ProbeBridge> Registers for BarRegisters<'_, B> {
    fn read(&mut self, dword: u32) -> Result<u32, Error> {
        self.bridge.mmio_read32(self.bar, dword)
    }

    fn write(&mut self, dword: u32, value: u32) -> Result<(), Error> {
        self.bridge.mmio_write32(self.bar, dword, value)
    }
}

/// Runs probe into device, a slot the caller keeps for the device's lifetime, so the
/// state is built in place rather than copied through the kernel stack. On failure
/// every completed stage is undone in reverse and the slot is left empty.
pub fn probe<B: ProbeBridge>(
    bridge: &mut B,
    identity: PciIdentity,
    cookie: u64,
    discovery_buffer: &mut [u8],
    device: &mut ProbedDevice,
) -> Result<(), ProbeFailure> {
    if !identity.is_navi31() {
        return Err(ProbeFailure::Refused(Refusal::ForeignPciId));
    }

    device.reset();
    device.identity = identity;

    let result = run_probe(bridge, device, cookie, discovery_buffer);

    if result.is_err() {
        remove(bridge, device);
    }

    result
}

fn run_probe<B: ProbeBridge>(
    bridge: &mut B,
    device: &mut ProbedDevice,
    cookie: u64,
    discovery_buffer: &mut [u8],
) -> Result<(), ProbeFailure> {
    let enabled = bridge.enable_device();
    run_stage(&mut device.objects, ProbeStage::PciEnabled, enabled, bridge)?;

    let mapped = bridge.map_bar(REGISTER_BAR_INDEX, false);
    run_stage(&mut device.objects, ProbeStage::RegistersMapped, mapped, bridge)?;

    let bar = device
        .objects
        .handle(ProbeStage::RegistersMapped)
        .ok_or(ProbeFailure::Bridge(ProbeStage::RegistersMapped, Error::NoDevice))?;

    // An unreadable or invalid table refuses the card instead of guessing its IP set.
    let read = if bridge.discovery_file_requested() {
        read_discovery_file(bridge, discovery_buffer)
    } else {
        discovery_read::read_binary(&mut BarRegisters { bridge: &mut *bridge, bar }, discovery_buffer)
    };
    read.map_err(|error| ProbeFailure::Refused(Refusal::DiscoveryUnreadable(error)))?;

    discovery::parse(discovery_buffer, &mut device.ip_map)
        .map_err(|error| ProbeFailure::Refused(Refusal::InvalidDiscovery(error)))?;
    device.gc_info = discovery::parse_gc_info(discovery_buffer).ok();
    crate::device::info::load_discovery_facts(device, discovery_buffer);

    if let Claim::Refuse(refusal) = decide_claim(&device.identity, Some(&device.ip_map)) {
        return Err(ProbeFailure::Refused(refusal));
    }

    // NBIO registers past the register BAR (PCIE_LC_*, straps, MP1) use the RSMU pair,
    // as amdgpu_device_rreg falls back to amdgpu_device_indirect_rreg.
    let rsmu = resolve(&device.ip_map, BIF_BX_PF0_RSMU_INDEX, 0)
        .and_then(|index| resolve(&device.ip_map, BIF_BX_PF0_RSMU_DATA, 0).map(|data| (index, data)));
    let (rsmu_index, rsmu_data) = rsmu.map_err(|_| ProbeFailure::Refused(Refusal::MissingIp(NBIF_HWID)))?;
    bridge
        .mmio_set_indirect(bar, rsmu_index, rsmu_data)
        .map_err(|error| ProbeFailure::Bridge(ProbeStage::RegistersMapped, error))?;

    let mut registers = BarRegisters { bridge: &mut *bridge, bar };
    let memsize = discovery_read::vram_size_mib(&mut registers)
        .map_err(|error| ProbeFailure::Refused(Refusal::DiscoveryUnreadable(error)))?;
    device.vram_size = bars::vram_bytes(memsize);

    load_vbios(bridge, device, bar)?;
    // Leave a running adapter intact. Only POST when the VBIOS requires it.
    post_if_needed(bridge, device, bar)?;
    load_power_vbios_facts(bridge, device);
    crate::device::info::load_vbios_facts(bridge, device, bar);

    // A failed resize keeps the old BAR, as upstream does; the result is kept for the log.
    let facts = bridge.vram_bar_facts().map_err(|error| ProbeFailure::Bridge(ProbeStage::VramMapped, error))?;
    if let Some(size_index) = bars::plan_vram_bar_resize(device.vram_size, &facts) {
        device.vram_bar_resize = Some((size_index, bridge.resize_vram_bar(size_index)));
    }

    let doorbells = bridge.map_bar(DOORBELL_BAR_INDEX, false);
    run_stage(&mut device.objects, ProbeStage::DoorbellsMapped, doorbells, bridge)?;

    let vram = bridge.map_bar(VRAM_BAR_INDEX, true);
    run_stage(&mut device.objects, ProbeStage::VramMapped, vram, bridge)?;

    // CPU-visible VRAM is BAR 0 as it ended up after any resize, capped at real VRAM.
    let mapped_facts = bridge.vram_bar_facts().map_err(|error| ProbeFailure::Bridge(ProbeStage::VramMapped, error))?;
    device.visible_vram_size = mapped_facts.length.min(device.vram_size);

    // A first typed GC register read confirms the register path before IP init.
    let grbm_status =
        resolve(&device.ip_map, GRBM_STATUS, 0).map_err(|_| ProbeFailure::Refused(Refusal::MissingIp(GC_HWID)))?;
    device.grbm_status =
        bridge.mmio_read32(bar, grbm_status).map_err(|error| ProbeFailure::Bridge(ProbeStage::VramMapped, error))?;

    prepare_display(device, cookie);
    if let Err(failure) = bring_up_blocks(bridge, device, bar) {
        // The SMU's last message names a rejected or timed-out request (bring-up aid).
        let mailbox = &device.smu.manager.mailbox;
        bridge.log_info(format_args!(
            "probe failed: last SMU msg {:#x} param {:#x} previous response {:#x}, sent {} errors {} (pmfw {:#x} if {:#x})",
            mailbox.last_msg,
            mailbox.last_param,
            mailbox.last_response,
            mailbox.messages_sent,
            mailbox.errors,
            mailbox.smu_version,
            mailbox.driver_if_version
        ));
        let gfx_step = crate::ip::gfx11::HW_INIT_STEP.load(core::sync::atomic::Ordering::Relaxed) as usize;
        bridge.log_info(format_args!(
            "probe failed: gfx hw_init step {}",
            crate::ip::gfx11::HW_INIT_STEPS.get(gfx_step).copied().unwrap_or("?")
        ));
        let mes_step = crate::ip::mes11::BRINGUP_STEP.load(core::sync::atomic::Ordering::Relaxed) as usize;
        let versions = crate::ip::mes11::BRINGUP_VERSIONS.load(core::sync::atomic::Ordering::Relaxed);
        bridge.log_info(format_args!(
            "probe failed: mes step {} (sched fw {:#x}, kiq fw {:#x})",
            crate::ip::mes11::BRINGUP_STEPS.get(mes_step).copied().unwrap_or("?"),
            versions >> 32,
            versions as u32
        ));
        let timeout: [u64; 16] =
            core::array::from_fn(|i| crate::ip::mes11::BRINGUP_TIMEOUT[i].load(core::sync::atomic::Ordering::Relaxed));
        bridge.log_info(format_args!(
            "mes timeout: wait {} fence {:#x} rptr {:#x} wptr {:#x} mes_cntl {:#x} hqd active {:#x} rptr {:#x}",
            timeout[0], timeout[1], timeout[2], timeout[3], timeout[4], timeout[5], timeout[6]
        ));
        bridge.log_info(format_args!(
            "mes timeout: db {:#x} index {:#x} vm_fault {:#x} cp_stat {:#x} grbm {:#x}",
            timeout[7], timeout[8], timeout[9], timeout[10], timeout[11]
        ));
        let pc: [u64; 8] =
            core::array::from_fn(|i| crate::ip::mes11::BRINGUP_MES_PC[i].load(core::sync::atomic::Ordering::Relaxed));
        bridge.log_info(format_args!(
            "mes pc sched {:#x} {:#x} {:#x} kiq {:#x} sch_ctx {:#x} {:#x} query fence {:#x}",
            pc[0], pc[1], pc[2], pc[3], pc[4], pc[5], pc[6]
        ));
        bridge.log_info(format_args!(
            "mes timeout: kiq rptr wb {:#x} hqd {:#x} fence gpu {:#x} ring gpu {:#x}",
            timeout[12], timeout[13], timeout[14], timeout[15]
        ));
        let table = device.smu.manager.driver_table;
        let vram_start = device.mc_layout.map(|layout| layout.vram_start);
        let mut header = [0u8; 8];
        let read = match (table, device.objects.handle(ProbeStage::VramMapped)) {
            (Some(offset), Some(vram)) => bridge.mmio_read_bytes(vram, offset, &mut header),
            _ => Err(Error::NoDevice),
        };
        bridge.log_info(format_args!(
            "probe failed: driver table {:?} vram_start {:?} header {:02x?} ({:?})",
            table, vram_start, header, read
        ));
        return Err(failure);
    }

    let registered = bridge.register_drm(cookie);
    run_stage(&mut device.objects, ProbeStage::DrmRegistered, registered, bridge)
}

/// The VBIOS image inside the VbiosLoaded buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VbiosImage {
    pub source: VbiosSource,
    pub offset: usize,
    pub length: usize,
}

const DWORD_BYTES: usize = 4;

/// Register access for discovery_read through an ATOM card, so a buffer can be
/// borrowed from the bridge while the card performs the reads.
struct CardRegisters<'c, C: AtomCard>(&'c mut C);

impl<C: AtomCard> Registers for CardRegisters<'_, C> {
    fn read(&mut self, dword: u32) -> Result<u32, Error> {
        self.0.reg_read(dword)
    }

    fn write(&mut self, dword: u32, value: u32) -> Result<(), Error> {
        self.0.reg_write(dword, value)
    }
}

/// Gets one candidate image from a source: the buffer handle and the image range in it.
fn try_source<B: ProbeBridge>(
    bridge: &mut B,
    device: &ProbedDevice,
    source: VbiosSource,
    facts: &VbiosFacts,
    location: &PciLocation,
    bar: u64,
) -> Option<(u64, usize, usize)> {
    let mut card = bridge.atom_card(bar);

    let handle = match source {
        VbiosSource::Atrm if !facts.removable => bridge.fetch_atrm(ATRM_MAX_BYTES, ATRM_PAGE_BYTES).ok()?,
        VbiosSource::AcpiVfct => bridge.fetch_vfct().ok()?,
        // Firmware only leaves a VRAM copy on a posted card; a valid memsize shows that.
        VbiosSource::VramShadow if device.vram_size != 0 => {
            let handle = bridge.alloc_buffer(VRAM_SHADOW_BYTES).ok()?;
            if discovery_read::copy_vram(&mut CardRegisters(&mut card), 0, bridge.buffer_mut(handle)).is_err() {
                return free_buffer(bridge, handle);
            }

            handle
        }
        VbiosSource::RomBar => bridge.fetch_rom().ok()?,
        VbiosSource::Platform => bridge.fetch_platform_rom().ok()?,
        VbiosSource::SmuioRom => {
            let length = sources::smuio_rom_length(&mut card, &device.ip_map).ok()?;
            let handle = bridge.alloc_buffer(length).ok()?;
            if sources::read_smuio_rom(&mut card, &device.ip_map, bridge.buffer_mut(handle)).is_err() {
                return free_buffer(bridge, handle);
            }

            handle
        }
        _ => return None,
    };

    let range = if source == VbiosSource::AcpiVfct {
        find_vfct_image(bridge.buffer(handle), location).ok()
    } else {
        vbios::check_atom_bios(bridge.buffer(handle)).ok().map(|()| (0, bridge.buffer(handle).len()))
    };

    match range {
        Some((offset, length)) => Some((handle, offset, length)),
        None => free_buffer(bridge, handle),
    }
}

/// Releases a candidate buffer that held no usable image.
fn free_buffer<B: ProbeBridge, T>(bridge: &mut B, handle: u64) -> Option<T> {
    drop(BridgeObject::adopt(OwnerKind::KernelBuffer, handle, bridge.release_fn()));
    None
}

/// Finds the VBIOS in amdgpu_get_bios_dgpu order and keeps the first valid image.
fn load_vbios<B: ProbeBridge>(bridge: &mut B, device: &mut ProbedDevice, bar: u64) -> Result<(), ProbeFailure> {
    let mut location = bridge.pci_location().map_err(|error| ProbeFailure::Bridge(ProbeStage::VbiosLoaded, error))?;
    location.vendor = device.identity.vendor;
    location.device = device.identity.device;
    let facts = bridge.vbios_facts().map_err(|error| ProbeFailure::Bridge(ProbeStage::VbiosLoaded, error))?;

    let mut order = DGPU_SOURCE_ORDER;
    if !facts.prefer_rom {
        let rom = order.iter().position(|source| *source == VbiosSource::RomBar).unwrap_or(0);
        order.swap(rom, rom + 1);
    }

    for source in order {
        if let Some((handle, offset, length)) = try_source(bridge, device, source, &facts, &location, bar) {
            run_stage(&mut device.objects, ProbeStage::VbiosLoaded, Ok(handle), bridge)?;
            device.vbios = Some(VbiosImage { source, offset, length });
            return Ok(());
        }
    }

    Err(ProbeFailure::Vbios(VbiosError::NotFound))
}

/// Allocates the ATOM fb scratch area and posts the card when BIOS scratch 7 says asic_init
/// has not run, as amdgpu_device_init does. The workspace pool is freed afterwards.
fn post_if_needed<B: ProbeBridge>(bridge: &mut B, device: &mut ProbedDevice, bar: u64) -> Result<(), ProbeFailure> {
    let image = device.vbios.ok_or(ProbeFailure::Vbios(VbiosError::NotFound))?;
    let vbios_handle =
        device.objects.handle(ProbeStage::VbiosLoaded).ok_or(ProbeFailure::Vbios(VbiosError::NotFound))?;

    let (info, scratch_bytes) = {
        let bytes = &bridge.buffer(vbios_handle)[image.offset..image.offset + image.length];
        let bios = AtomBios::parse(bytes).map_err(|_| ProbeFailure::Vbios(VbiosError::NotAtom))?;

        (vbios::firmware_info(&bios).map_err(ProbeFailure::Vbios)?, vbios::fb_scratch_bytes(&bios))
    };

    // amdgpu_ttm_init_fw_resv_region and init_mem_train_resv_region: the firmware region
    // at the top of VRAM (the discovery TMR when the VBIOS names none) and, with two-stage
    // BIST training, the training data region 1 MiB below it.
    device.fw_reserved_bytes = info.fw_reserved_bytes;
    let reserved =
        if info.fw_reserved_bytes != 0 { info.fw_reserved_bytes } else { discovery_read::DISCOVERY_TMR_OFFSET };
    if info.firmware_capability & ATOM_FIRMWARE_CAP_ENABLE_2STAGE_BIST_TRAINING != 0 {
        device.training_region = TrainingRegion::new(device.vram_size, reserved);
    }

    let scratch = bridge.alloc_buffer(scratch_bytes);
    run_stage(&mut device.objects, ProbeStage::AtomScratch, scratch, bridge)?;

    // Keep a workspace available for resume even on an already posted card.
    let workspace = bridge.alloc_buffer(WS_POOL_DWORDS * DWORD_BYTES);
    run_stage(&mut device.objects, ProbeStage::AtomWorkspace, workspace, bridge)?;

    if vbios_post::need_post(&mut bridge.atom_card(bar), &info).map_err(ProbeFailure::Post)? {
        post_card(bridge, &device.objects, image, &device.ip_map, bar)?;
        device.posted = true;
    }
    Ok(())
}

/// The same firmware sequence for probe, power loss and a full GPU reset.
#[inline(never)]
fn post_card<B: ProbeBridge>(
    bridge: &mut B,
    objects: &DeviceObjects,
    image: VbiosImage,
    map: &IpMap,
    bar: u64,
) -> Result<(), ProbeFailure> {
    let handle = |stage| objects.handle(stage).ok_or(ProbeFailure::Bridge(stage, Error::NoDevice));
    let vbios = handle(ProbeStage::VbiosLoaded)?;
    let scratch = handle(ProbeStage::AtomScratch)?;
    let workspace = handle(ProbeStage::AtomWorkspace)?;
    bridge
        .with_atom_access(|bridge| {
            let mut card = bridge.atom_card(bar);
            let (bytes, scratch, ws_pool) = bridge.post_buffers(vbios, scratch, workspace);
            let bytes = &bytes[image.offset..image.offset + image.length];
            let bios = AtomBios::parse(bytes).map_err(|_| ProbeFailure::Vbios(VbiosError::NotAtom))?;
            ws_pool.fill(0);
            vbios_post::post(&bios, map, &mut card, scratch, ws_pool).map_err(ProbeFailure::Post)
        })
        .map_err(|error| ProbeFailure::Bridge(ProbeStage::AtomScratch, error))?
}

/// The SMU's VBIOS inputs: boot clocks, the smc_dpm_info BoardTable and the scratch
/// register base (smu_get_vbios_bootup_values, append_powerplay_table).
fn load_power_vbios_facts<B: ProbeBridge>(bridge: &mut B, device: &mut ProbedDevice) {
    let (Some(image), Some(handle)) = (device.vbios, device.objects.handle(ProbeStage::VbiosLoaded)) else {
        return;
    };
    let bytes = &bridge.buffer(handle)[image.offset..image.offset + image.length];
    let Ok(bios) = AtomBios::parse(bytes) else {
        return;
    };
    let scratch = vbios::firmware_info(&bios).map(|info| info.scratch_register_start).unwrap_or(0);
    device.smu.manager.load_vbios_facts(&bios, scratch);
}

/// Hardware access for IP blocks during probe and remove: registers through BAR 5,
/// VRAM fills through BAR 0, and the dummy page through the typed owners.
/// The hardware view of a bound device that IP blocks and submission run against.
pub struct DeviceHardware<'a, B: ProbeBridge> {
    bridge: &'a mut B,
    map: &'a crate::device::discovery::IpMap,
    registers: u64,
    vram: u64,
    aperture: u64,
    dummy_page: &'a mut Option<DmaPage>,
    host_pool: &'a mut Option<HostPool>,
    identity: PciIdentity,
    mc_layout: &'a mut Option<McLayout>,
    kernel_vram: &'a mut Option<KernelVram>,
    vram_size: u64,
    fw_reserved_bytes: u64,
    training_region: Option<TrainingRegion>,
    /// The doorbell BAR mapping, the submission state (taken while with_submit runs),
    /// the GC shape and the engine firmware facts, read once.
    doorbells: u64,
    submit: Option<&'a mut SubmitState>,
    gc_info: Option<GcInfo>,
    engine_firmware: &'a mut Option<EngineFirmware>,
    vram_magic: Option<&'a mut VramResetMagic>,
    /// Set while blocks come back after a reset, so queues restart (GfxContext).
    restarting: bool,
}

impl<B: ProbeBridge> Hardware for DeviceHardware<'_, B> {
    fn ip_map(&self) -> &crate::device::discovery::IpMap {
        self.map
    }

    fn read_dword(&mut self, dword: u32) -> Result<u32, Error> {
        self.bridge.mmio_read32(self.registers, dword)
    }

    fn write_dword(&mut self, dword: u32, value: u32) -> Result<(), Error> {
        self.bridge.mmio_write32(self.registers, dword, value)
    }

    fn delay_us(&mut self, microseconds: u32) {
        self.bridge.atom_card(self.registers).delay_us(microseconds);
    }

    fn vram_fill64(&mut self, offset: u64, value: u64, count: u64) -> Result<(), Error> {
        self.bridge.mmio_fill64(self.vram, offset, value, count)
    }
}

impl<B: ProbeBridge> LifecycleHooks for DeviceHardware<'_, B> {
    /// amdgpu_device_ip_init after GMC hw_init: writeback slots and the IB pool, which
    /// IH, GFX, SDMA and MES take from during their sw_init.
    fn after_gmc_hw_init(&mut self) -> Result<(), Error> {
        let state = self.submit.take().ok_or(Error::Busy)?;
        let mut magic = self.vram_magic.take();
        let result = (|| {
            if state.wb == Writeback::EMPTY {
                state.wb = Writeback::init(self)?;
            }
            if !state.ib_pool.is_initialized() {
                state.ib_pool = IbPool::init(self)?;
            }
            if let Some(magic) = magic.as_deref_mut() {
                magic.init(self)?;
            }
            Ok(())
        })();
        self.vram_magic = magic;
        self.submit = Some(state);
        result
    }
}

impl<B: ProbeBridge> CommonContext for DeviceHardware<'_, B> {
    fn doorbell_base(&mut self) -> Result<u64, Error> {
        self.bridge.bar_start(DOORBELL_BAR_INDEX)
    }

    fn aspm_facts(&mut self) -> Result<AspmFacts, Error> {
        self.bridge.aspm_facts()
    }

    /// adev->in_s3, which the kernel layer sets around system resume.
    fn resuming_from_s3(&self) -> bool {
        self.bridge.resuming_from_s3()
    }

    fn gating_masks(&self) -> (u64, u32) {
        let params = self.bridge.power_params();
        (params.cg_mask, params.pg_mask)
    }

    fn sleep_ms(&mut self, milliseconds: u32) {
        self.bridge.atom_card(self.registers).sleep_ms(milliseconds);
    }

}

impl<B: ProbeBridge> GmcContext for DeviceHardware<'_, B> {
    fn aperture_size(&self) -> u64 {
        self.aperture
    }

    /// Bare metal reserves nothing from the VBIOS usage table: upstream only honours it
    /// for SR-IOV functions. The firmware region at the top (fw_reserved_size_in_kb) and
    /// the DRAM training data below it stay protected (AMDGPU_RESV_FW and MEM_TRAIN).
    fn firmware_top(&self) -> Option<u64> {
        let firmware = self.vram_size.checked_sub(self.fw_reserved_bytes).filter(|_| self.fw_reserved_bytes != 0);
        let training = self.training_region.map(|region| region.c2p_offset);

        match (firmware, training) {
            (Some(firmware), Some(training)) => Some(firmware.min(training)),
            (firmware, training) => firmware.or(training),
        }
    }

    fn keep_vram_layout(&mut self, layout: McLayout, vram: KernelVram) {
        *self.mc_layout = Some(layout);
        *self.kernel_vram = Some(vram);
    }

    fn keep_hub_config(&mut self, config: crate::ip::vmhub::HubConfig) {
        self.submit_state().hub_config = Some(config);
    }

    fn gating_flags(&self) -> (u64, u32) {
        masked_gating_flags(self.bridge.power_params())
    }

    fn dummy_page(&mut self) -> Result<u64, Error> {
        if self.dummy_page.is_none() {
            let mut objects = self.bridge.objects();
            *self.dummy_page = Some(DmaPage::alloc(&mut objects)?);
        }

        Ok(self.dummy_page.as_ref().map(|page| page.bus_address()).unwrap_or(0))
    }

    fn host_pool(&mut self) -> Result<u64, Error> {
        if self.host_pool.is_none() {
            let mut objects = self.bridge.objects();
            *self.host_pool = Some(HostPool::alloc(&mut objects)?);
        }

        Ok(self.host_pool.as_ref().map(|pool| pool.bus_address()).unwrap_or(0))
    }
}

impl<B: ProbeBridge> PspContext for DeviceHardware<'_, B> {
    type Objects = B::Objects;

    fn vram_contents_matter(&self) -> bool {
        !self.restarting
    }

    fn objects(&mut self) -> B::Objects {
        self.bridge.objects()
    }

    fn identity(&self) -> PciIdentity {
        self.identity
    }

    fn mc_layout(&self) -> Option<McLayout> {
        *self.mc_layout
    }

    fn reserve_vram(&mut self, size: u64, align: u64) -> Result<u64, Error> {
        self.kernel_vram.as_mut().ok_or(Error::Busy)?.reserve(size, align)
    }

    fn write_vram(&mut self, offset: u64, bytes: &[u8]) -> Result<(), Error> {
        self.bridge.mmio_write_bytes(self.vram, offset, bytes)
    }

    fn read_vram(&mut self, offset: u64, bytes: &mut [u8]) -> Result<(), Error> {
        self.bridge.mmio_read_bytes(self.vram, offset, bytes)
    }

    fn training_region(&self) -> Option<TrainingRegion> {
        self.training_region
    }

    /// Saves VRAM into a kernel buffer, staged through the stack because buffer_mut
    /// borrows the bridge that also reads the BAR.
    fn backup_vram(&mut self, offset: u64, size: u64) -> Result<BridgeObject, Error> {
        let bytes = usize::try_from(size).map_err(|_| Error::InvalidArgument)?;
        let handle = self.bridge.alloc_buffer(bytes)?;
        let backup = BridgeObject::adopt(OwnerKind::KernelBuffer, handle, self.bridge.release_fn());
        let mut staged = [0u8; VRAM_BACKUP_CHUNK];
        let mut done = 0;

        while done < bytes {
            let length = (bytes - done).min(VRAM_BACKUP_CHUNK);
            self.bridge.mmio_read_bytes(self.vram, offset + done as u64, &mut staged[..length])?;
            self.bridge.buffer_mut(handle)[done..done + length].copy_from_slice(&staged[..length]);
            done += length;
        }

        Ok(backup)
    }

    fn restore_vram(&mut self, backup: &BridgeObject, offset: u64) -> Result<(), Error> {
        let handle = backup.handle();
        let bytes = self.bridge.buffer(handle).len();
        let mut staged = [0u8; VRAM_BACKUP_CHUNK];
        let mut done = 0;

        while done < bytes {
            let length = (bytes - done).min(VRAM_BACKUP_CHUNK);
            staged[..length].copy_from_slice(&self.bridge.buffer(handle)[done..done + length]);
            self.bridge.mmio_write_bytes(self.vram, offset + done as u64, &staged[..length])?;
            done += length;
        }

        Ok(())
    }

    fn sleep_ms(&mut self, milliseconds: u32) {
        self.bridge.atom_card(self.registers).sleep_ms(milliseconds);
    }
}

impl<B: ProbeBridge> DeviceHardware<'_, B> {
    /// The submission state; present except while with_submit lends it out.
    fn submit_state(&mut self) -> &mut SubmitState {
        match self.submit.as_deref_mut() {
            Some(state) => state,
            None => panic!("submission state is lent out"),
        }
    }

    /// Reads the engine firmware facts once; GFX, MES and SDMA share them.
    fn engine_firmware(&mut self) -> Result<EngineFirmware, Error> {
        if let Some(firmware) = *self.engine_firmware {
            return Ok(firmware);
        }

        let mut objects = self.bridge.objects();
        let firmware = cp_firmware::read(&mut objects)?;
        *self.engine_firmware = Some(firmware);
        Ok(firmware)
    }

    fn lend_submit<R>(&mut self, f: impl FnOnce(&mut Self, &mut SubmitState) -> R) -> R {
        let state = match self.submit.take() {
            Some(state) => state,
            None => panic!("submission state is lent out"),
        };
        let result = f(self, state);
        self.submit = Some(state);
        result
    }
}

impl<B: ProbeBridge> DeviceHardware<'_, B> {
    /// The host pool, when offset is one of its tagged offsets.
    fn host(&self, offset: u64) -> Option<(HostView, u64)> {
        let offset = host_offset(offset)?;
        let base = self.mc_layout.map(|layout| layout.host_pool_start()).unwrap_or(0);

        self.host_pool.as_ref().map(|pool| (pool.view(base), offset))
    }
}

impl<B: ProbeBridge> GpuMemory for DeviceHardware<'_, B> {
    fn reserve_vram(&mut self, size: u64, align: u64) -> Result<u64, Error> {
        self.kernel_vram.as_mut().ok_or(Error::Busy)?.reserve(size, align)
    }

    fn reserve_host(&mut self, size: u64, align: u64) -> Result<u64, Error> {
        match self.host_pool.as_mut() {
            Some(pool) => pool.reserve(size, align),
            None => GpuMemory::reserve_vram(self, size, align),
        }
    }

    fn write_vram(&mut self, offset: u64, bytes: &[u8]) -> Result<(), Error> {
        match self.host(offset) {
            Some((host, offset)) => host.write(&mut self.bridge.objects(), offset, bytes),
            None => self.bridge.mmio_write_bytes(self.vram, offset, bytes),
        }
    }

    fn read_vram(&mut self, offset: u64, bytes: &mut [u8]) -> Result<(), Error> {
        match self.host(offset) {
            Some((host, offset)) => host.read(&mut self.bridge.objects(), offset, bytes),
            None => self.bridge.mmio_read_bytes(self.vram, offset, bytes),
        }
    }

    fn fill_vram64(&mut self, offset: u64, value: u64, count: u64) -> Result<(), Error> {
        match self.host(offset) {
            Some((host, offset)) => host.fill64(&mut self.bridge.objects(), offset, value, count),
            None => self.bridge.mmio_fill64(self.vram, offset, value, count),
        }
    }

    /// Kernel VRAM is reached through the framebuffer aperture GMC placed, the host
    /// pool through the GART.
    fn vram_gpu_address(&self, offset: u64) -> u64 {
        match self.host(offset) {
            Some((host, offset)) => host.gpu_address(offset),
            None => self.mc_layout.map(|layout| layout.vram_start).unwrap_or(0) + offset,
        }
    }

    fn write_doorbell32(&mut self, index: u32, value: u32) -> Result<(), Error> {
        self.bridge.doorbell_write(self.doorbells, index, value as u64, false)
    }

    fn write_doorbell64(&mut self, index: u32, value: u64) -> Result<(), Error> {
        self.bridge.doorbell_write(self.doorbells, index, value, true)
    }
}

impl<B: ProbeBridge> IhContext for DeviceHardware<'_, B> {
    fn writeback(&mut self) -> &mut Writeback {
        &mut self.submit_state().wb
    }

    fn dummy_page_bus(&self) -> u64 {
        self.dummy_page.as_ref().map(|page| page.bus_address()).unwrap_or(0)
    }

    fn set_bus_master(&mut self) -> Result<(), Error> {
        self.bridge.set_bus_master()
    }

    /// The kernel layer asks for MSI or MSI-X vectors before probe binds.
    fn msi_enabled(&self) -> bool {
        true
    }

    fn gating_flags(&self) -> (u64, u32) {
        masked_gating_flags(self.bridge.power_params())
    }
}

impl<B: ProbeBridge> GfxContext for DeviceHardware<'_, B> {
    fn with_submit<R>(&mut self, f: impl FnOnce(&mut Self, &mut SubmitState) -> R) -> R {
        self.lend_submit(f)
    }

    fn gc_info(&self) -> Option<GcInfo> {
        self.gc_info
    }

    fn cp_firmware(&mut self) -> Result<CpFirmware, Error> {
        Ok(self.engine_firmware()?.cp)
    }

    fn gating_flags(&self) -> (u64, u32) {
        masked_gating_flags(self.bridge.power_params())
    }

    fn restarting(&self) -> bool {
        self.restarting
    }
}

impl<B: ProbeBridge> MesContext for DeviceHardware<'_, B> {
    fn with_submit<R>(&mut self, f: impl FnOnce(&mut Self, &mut SubmitState) -> R) -> R {
        self.lend_submit(f)
    }

    fn mes_firmware(&mut self) -> Result<MesFirmware, Error> {
        Ok(self.engine_firmware()?.mes)
    }
}

impl<B: ProbeBridge> SdmaContext for DeviceHardware<'_, B> {
    fn with_submit<R>(&mut self, f: impl FnOnce(&mut Self, &mut SubmitState) -> R) -> R {
        self.lend_submit(f)
    }

    fn sdma_feature_version(&mut self) -> Result<u32, Error> {
        Ok(self.engine_firmware()?.sdma_feature)
    }
}

/// VCN and JPEG power go through the SMU (smu_v13_0_set_vcn_enable and _jpeg_enable),
/// which the lifecycle brought up before them, so DPM runs (adev->pm.dpm_enabled). VCN
/// RAS is off on consumer parts (OB03).
impl<B: ProbeBridge> VcnContext for DeviceHardware<'_, B> {
    fn with_submit<R>(&mut self, f: impl FnOnce(&mut Self, &mut SubmitState) -> R) -> R {
        self.lend_submit(f)
    }

    fn vcn_policy(&self) -> VcnPolicy {
        VcnPolicy { dpm_enabled: true, ras_supported: false, fw_log: self.bridge.vcnfw_log() }
    }

    fn set_vcn_power(&mut self, instance: u32, on: bool) -> Result<(), Error> {
        let msg = crate::ip::smu13::vcn_power_msg(on);
        crate::ip::smu13::send_message(self, msg, instance << 16, crate::ip::smu13::SMU_MAILBOX_TIMEOUT_US)?;
        Ok(())
    }
}

impl<B: ProbeBridge> JpegContext for DeviceHardware<'_, B> {
    fn with_submit<R>(&mut self, f: impl FnOnce(&mut Self, &mut SubmitState) -> R) -> R {
        self.lend_submit(f)
    }

    fn jpeg_dpm_enabled(&self) -> bool {
        true
    }

    fn set_jpeg_power(&mut self, on: bool) -> Result<(), Error> {
        let msg = crate::ip::smu13::jpeg_power_msg(on);
        crate::ip::smu13::send_message(self, msg, 0, crate::ip::smu13::SMU_MAILBOX_TIMEOUT_US)?;
        Ok(())
    }
}

/// What the SMU block asks of the device: the bridge's parameters, clock and link caps,
/// SCPM from the PSP runtime database, and whether blocks are coming back.
impl<B: ProbeBridge> PowerContext for DeviceHardware<'_, B> {
    fn power_params(&self) -> PowerParams {
        self.bridge.power_params()
    }

    fn power_now_ms(&mut self) -> u64 {
        self.bridge.monotonic_ms()
    }

    fn power_sleep_ms(&mut self, milliseconds: u32) {
        self.bridge.atom_card(self.registers).sleep_ms(milliseconds);
    }

    fn pcie_link_caps(&mut self) -> (u8, u8) {
        self.bridge.pcie_link_caps()
    }

    fn scpm_enabled(&mut self) -> bool {
        let Some(layout) = *self.mc_layout else {
            return false;
        };
        crate::ip::psp_training::read_runtime_db(self, layout.mc_vram_size, layout.visible_vram_size)
            .map(|db| db.scpm_enabled())
            .unwrap_or(false)
    }

    fn ac_power(&mut self) -> bool {
        self.bridge.ac_power()
    }

    fn power_restarting(&self) -> bool {
        self.restarting
    }
}

/// The cg_mask and pg_mask parameters applied to the GC 11.0.0 gating flags, as
/// amdgpu_device_ip_early_init does with amdgpu_cg_mask and amdgpu_pg_mask.
fn masked_gating_flags(params: PowerParams) -> (u64, u32) {
    (GC_11_0_0_CG_FLAGS & params.cg_mask, GC_11_0_0_PG_FLAGS & params.pg_mask)
}

impl<B: ProbeBridge> DisplayContext for DeviceHardware<'_, B> {
    type Objects = B::Objects;

    fn display_objects(&mut self) -> B::Objects {
        self.bridge.objects()
    }

    fn display_supported(&self) -> bool {
        self.bridge.display_supported()
    }

    fn display_layout(&self) -> Option<McLayout> {
        *self.mc_layout
    }

    fn display_external_rev(&mut self) -> Result<u32, Error> {
        crate::ip::soc21::read_revision(self).map(|(_, external)| external)
    }

    fn display_create(&mut self, setup: &DisplaySetup) -> Result<u64, Error> {
        self.bridge.display_create(setup)
    }

    fn display_op(&mut self, manager: u64, op: DisplayOp, argument: u64) -> Result<u64, Error> {
        self.bridge.display_op(manager, op, argument)
    }

    fn display_release(&self) -> ReleaseFn {
        self.bridge.release_fn()
    }

    fn display_teardown(&mut self, cookie: u64) {
        self.bridge.display_teardown(cookie);
    }
}

/// Hands the display block the handles it passes to kernel/dm: the cookie, the
/// register and VRAM BARs, the VBIOS image and the ATOM scratch area.
fn prepare_display(device: &mut ProbedDevice, cookie: u64) {
    let (vbios_offset, vbios_length) = device.vbios.map(|image| (image.offset, image.length)).unwrap_or((0, 0));

    device.display.prepare(DisplayPrepare {
        cookie,
        pdev: device.objects.handle(ProbeStage::PciEnabled).unwrap_or(0),
        registers: device.objects.handle(ProbeStage::RegistersMapped).unwrap_or(0),
        vram_bar: device.objects.handle(ProbeStage::VramMapped).unwrap_or(0),
        vbios: device.objects.handle(ProbeStage::VbiosLoaded).unwrap_or(0),
        vbios_offset: vbios_offset as u64,
        vbios_length: vbios_length as u64,
        atom_scratch: device.objects.handle(ProbeStage::AtomScratch).unwrap_or(0),
        chip_id: device.identity.device,
        revision: device.identity.revision,
    });
}

/// Bytes moved per step when saving VRAM around DRAM training.
const VRAM_BACKUP_CHUNK: usize = 1024;

/// Brings up the IP blocks ported so far (COMMON, GMC, IH, PSP, GFX, SDMA, MES) through the lifecycle, in
/// the upstream order; later milestones register the remaining blocks here.
fn bring_up_blocks<B: ProbeBridge>(bridge: &mut B, device: &mut ProbedDevice, bar: u64) -> Result<(), ProbeFailure> {
    let vram = device
        .objects
        .handle(ProbeStage::VramMapped)
        .ok_or(ProbeFailure::Bridge(ProbeStage::VramMapped, Error::NoDevice))?;
    let aperture = bridge.vram_bar_facts().map(|facts| facts.length).unwrap_or(device.visible_vram_size);
    let mut hw = DeviceHardware {
        bridge,
        map: &device.ip_map,
        registers: bar,
        vram,
        aperture,
        dummy_page: &mut device.dummy_page,
        host_pool: &mut device.host_pool,
        identity: device.identity,
        mc_layout: &mut device.mc_layout,
        kernel_vram: &mut device.kernel_vram,
        vram_size: device.vram_size,
        fw_reserved_bytes: device.fw_reserved_bytes,
        training_region: device.training_region,
        doorbells: device.objects.handle(ProbeStage::DoorbellsMapped).unwrap_or(0),
        submit: Some(&mut device.submit),
        gc_info: device.gc_info,
        engine_firmware: &mut device.engine_firmware,
        vram_magic: Some(&mut device.recovery.vram_magic),
        restarting: false,
    };
    let mut lifecycle = IpLifecycle::with_status(device.ip_status);
    let add_error = |error| ProbeFailure::Bridge(ProbeStage::VramMapped, error);

    // amdgpu_discovery_set_ip_blocks order for Navi 31, as far as Slate has ported.
    lifecycle.add(&mut device.common).map_err(add_error)?;
    lifecycle.add(&mut device.gmc).map_err(add_error)?;
    lifecycle.add(&mut device.ih).map_err(add_error)?;
    lifecycle.add(&mut device.psp).map_err(add_error)?;
    lifecycle.add(&mut device.smu).map_err(add_error)?;
    lifecycle.add(&mut device.gfx).map_err(add_error)?;
    lifecycle.add(&mut device.sdma).map_err(add_error)?;
    lifecycle.add(&mut device.vcn).map_err(add_error)?;
    lifecycle.add(&mut device.jpeg).map_err(add_error)?;
    lifecycle.add(&mut device.mes).map_err(add_error)?;
    lifecycle.add(&mut device.display).map_err(add_error)?;

    let result = lifecycle
        .early_init(&mut hw)
        .and_then(|()| lifecycle.init(&mut hw))
        .and_then(|()| lifecycle.late_init(&mut hw));

    if result.is_err() {
        lifecycle.fini(&mut hw);
    }

    // amdgpu_device_init runs the IB tests once the blocks are up; a failed gfx test
    // leaves the device bound without acceleration, as upstream does.
    if result.is_ok() {
        let tested = hw.lend_submit(crate::submit::ib::ring_tests);
        hw.submit_state().accel_working = tested.is_ok();
    }

    device.ip_status = lifecycle.statuses();

    // GFX gating at late_init lets GFXOFF go (amdgpu_gfx_off_ctrl from GFX's
    // set_powergating_state); the kernel layer arms the 100 ms delayed enable.
    if result.is_ok() {
        device.gfxoff.supported = device.smu.manager.supported & crate::ip::smu13::features::GFXOFF != 0;
        let _ = gfx_off_ctrl(&mut hw, &mut device.gfxoff, true);
    }

    // VCN and JPEG ring tests (hw_init's, through begin_use and the idle work). A video
    // failure leaves those rings unready but keeps display and graphics running.
    if result.is_ok() {
        if let Err(error) = video_first_use(&mut hw, &mut device.psp, &mut device.vcn, &mut device.jpeg) {
            // amdgpu_ib_ring_tests: "IB test failed on <ring>"; the rings stay unready.
            hw.bridge.log_info(format_args!("video ring or IB test failed: {:?}; VCN/JPEG disabled", error));
        }
    }

    // drm_sched_init for every ring: one kernel entity each (moves, clears, page tables).
    if result.is_ok() {
        let mut objects = bridge.objects();
        device.sched.init(&mut objects);
    }

    // Keep the PSP detail before remove resets the block, so the log names the file.
    result.map_err(|failure| match (failure.block, device.psp.failure) {
        (BlockType::Psp, Some(detail)) => ProbeFailure::Psp(failure, detail),
        _ => ProbeFailure::Block(failure),
    })
}

/// Remove, as amdgpu_device_fini_hw then fini_sw: unregisters DRM so no new work
/// arrives, takes the IP blocks down while BARs are mapped, then frees the rest.
pub fn remove<B: ProbeBridge>(bridge: &mut B, device: &mut ProbedDevice) {
    device.objects.release_from(ProbeStage::DrmRegistered);
    // Every job fails with ENODEV before the rings stop, so no fence waits forever and
    // no wakeup callback outlives the work item it queues.
    let mut objects = bridge.objects();
    device.sched.shutdown(&mut objects, Error::NoDevice, &mut |_| {});
    // amdgpu_irq_fini_hw: the handler is freed before any block stops.
    device.interrupts = None;

    let handles = (device.objects.handle(ProbeStage::RegistersMapped), device.objects.handle(ProbeStage::VramMapped));

    if let (Some(registers), Some(vram)) = handles {
        let mut hw = DeviceHardware {
            bridge,
            map: &device.ip_map,
            registers,
            vram,
            aperture: device.visible_vram_size,
            dummy_page: &mut device.dummy_page,
            host_pool: &mut device.host_pool,
            identity: device.identity,
            mc_layout: &mut device.mc_layout,
            kernel_vram: &mut device.kernel_vram,
            vram_size: device.vram_size,
            fw_reserved_bytes: device.fw_reserved_bytes,
            training_region: device.training_region,
            doorbells: device.objects.handle(ProbeStage::DoorbellsMapped).unwrap_or(0),
            submit: Some(&mut device.submit),
            gc_info: device.gc_info,
            engine_firmware: &mut device.engine_firmware,
            vram_magic: None,
            restarting: false,
        };
        let mut lifecycle = IpLifecycle::with_status(device.ip_status);
        let added = lifecycle.add(&mut device.common).is_ok()
            && lifecycle.add(&mut device.gmc).is_ok()
            && lifecycle.add(&mut device.ih).is_ok()
            && lifecycle.add(&mut device.psp).is_ok()
            && lifecycle.add(&mut device.smu).is_ok()
            && lifecycle.add(&mut device.gfx).is_ok()
            && lifecycle.add(&mut device.sdma).is_ok()
            && lifecycle.add(&mut device.vcn).is_ok()
            && lifecycle.add(&mut device.jpeg).is_ok()
            && lifecycle.add(&mut device.mes).is_ok()
            && lifecycle.add(&mut device.display).is_ok();

        if added {
            // Ungating before fini takes GFXOFF back first, as set_pg_state(UNGATE) does.
            let _ = gfx_off_ctrl(&mut hw, &mut device.gfxoff, false);
            lifecycle.fini(&mut hw);
        }

        device.ip_status = lifecycle.statuses();
    }

    device.reset();
}

/// Drains the IH rings (primary, ring 1 when a self-interrupt fires, and the 16 KiB
/// soft ring for delegated retry faults) and routes every vector (IQ01-IQ06).
/// Returns the number of vectors handled; the caller holds the device exclusively.
#[inline(never)]
pub fn service_interrupts<B: ProbeBridge>(bridge: &mut B, device: &mut ProbedDevice) -> Result<u32, Error> {
    if device.ih.in_reset || device.recovery.device_lost {
        return Ok(0);
    }

    let serviced = drain_ih_rings(bridge, device);

    // Faults fail the jobs that ran on the VMID; the kernel layer hands the queued
    // faults to the memory manager after the device lock is dropped.
    for fault in device.irq_stats.pending_vm_faults.iter_mut().flatten() {
        if fault.vm_id == 0 {
            fault.vm_id = device.sched.mark_vm_fault(fault.vmid).unwrap_or(0);
        }
    }

    // Associate each kernel queue fault with the work present when IH was drained,
    // before polling fences and dispatching new jobs on the same hardware slot.
    for fault in device.irq_stats.pending_cp_faults.iter().flatten() {
        if let Some(ring) = fault.ring {
            device.sched.fault_ring(&device.submit, ring, fault.vmid);
        }
    }

    service_jobs(bridge, device, &mut |_| {})?;
    serviced
}

/// Drains IH primary, ring 1 and soft rings in an isolated stack frame so its ring
/// scratch does not overlap with service_jobs on the interrupt bottom-half stack.
#[inline(never)]
fn drain_ih_rings<B: ProbeBridge>(bridge: &mut B, device: &mut ProbedDevice) -> Result<u32, Error> {
    use crate::ip::ih6::{IhRingId, IvEntry};
    use crate::submit::irq::{dispatch_from_ring, IrqOutcome};

    let registers = device.objects.handle(ProbeStage::RegistersMapped).ok_or(Error::NoDevice)?;
    let vram = device.objects.handle(ProbeStage::VramMapped).ok_or(Error::NoDevice)?;
    let mut objects = bridge.objects();
    let mut hw = DeviceHardware {
        bridge,
        map: &device.ip_map,
        registers,
        vram,
        aperture: device.visible_vram_size,
        dummy_page: &mut device.dummy_page,
        host_pool: &mut device.host_pool,
        identity: device.identity,
        mc_layout: &mut device.mc_layout,
        kernel_vram: &mut device.kernel_vram,
        vram_size: device.vram_size,
        fw_reserved_bytes: device.fw_reserved_bytes,
        training_region: device.training_region,
        doorbells: device.objects.handle(ProbeStage::DoorbellsMapped).unwrap_or(0),
        submit: None,
        gc_info: device.gc_info,
        engine_firmware: &mut device.engine_firmware,
        vram_magic: None,
        restarting: false,
    };
    let state = &mut device.submit;
    let stats = &mut device.irq_stats;
    let drain_ring1 = core::cell::Cell::new(false);
    let failure = core::cell::Cell::new(None);
    // Bounded staging for retry VM faults delegated to the 16 KiB soft ring (IQ01, IQ04).
    const DELEGATE_BATCH: usize = 8;
    let mut delegated = [IvEntry::default(); DELEGATE_BATCH];
    let mut delegated_len = 0usize;
    // User-queue fence doorbells seen in this pass (M12); a full batch processes all queues.
    const USER_FENCE_BATCH: usize = 16;
    let mut user_fences = [0u32; USER_FENCE_BATCH];
    let mut user_fences_len = 0usize;
    let mut user_fences_overflow = false;

    let mut handled = {
        let mut route = |hw: &mut DeviceHardware<'_, B>, ring: IhRingId, entry: &IvEntry| match dispatch_from_ring(
            hw,
            &mut objects,
            state,
            stats,
            ring,
            entry,
        ) {
            Ok(IrqOutcome::DrainRing1(_)) => drain_ring1.set(true),
            Ok(IrqOutcome::RetryFaultDelegate(iv)) => {
                if delegated_len < DELEGATE_BATCH {
                    delegated[delegated_len] = iv;
                    delegated_len += 1;
                }
            }
            Ok(IrqOutcome::UserQueueFence(doorbell)) => {
                if user_fences_len < USER_FENCE_BATCH {
                    user_fences[user_fences_len] = doorbell;
                    user_fences_len += 1;
                } else {
                    user_fences_overflow = true;
                }
            }
            Ok(_) => {}
            Err(error) => failure.set(Some(error)),
        };

        let mut count = device.ih.process(&mut hw, IhRingId::Primary, &mut route)?;
        if drain_ring1.get() {
            count += device.ih.process(&mut hw, IhRingId::Ring1, &mut route)?;
        }
        count
    };

    for entry in delegated[..delegated_len].iter() {
        let _ = device.ih.write_soft(&mut hw, entry);
    }

    // amdgpu_userq_process_fence_irq: each queue signals what its seq64 slot reached and
    // moves its hang deadline on while fences remain.
    if user_fences_len > 0 || user_fences_overflow {
        let now_ms = hw.bridge.monotonic_ms();
        let timeouts = device.sched.timeouts;

        if user_fences_overflow {
            device.userq.process_all(&mut hw, &mut objects, now_ms, &timeouts);
        } else {
            for doorbell in user_fences[..user_fences_len].iter() {
                device.userq.process_doorbell(&mut hw, &mut objects, *doorbell, now_ms, &timeouts);
            }
        }
    }

    if delegated_len > 0 || device.ih.has_soft_pending(&mut hw)? {
        let mut soft_route = |hw: &mut DeviceHardware<'_, B>, ring: IhRingId, entry: &IvEntry| {
            if let Err(error) = dispatch_from_ring(hw, &mut objects, state, stats, ring, entry) {
                failure.set(Some(error));
            }
        };
        handled += device.ih.process(&mut hw, IhRingId::Soft, &mut soft_route)?;
    }

    match failure.get() {
        Some(error) => Err(error),
        None => Ok(handled),
    }
}

/// The scheduler's half of interrupt service, also used to poll: reads every ring's
/// fence, retires finished jobs and starts ready ones. Returns jobs retired.
#[inline(never)]
pub fn service_jobs<B: ProbeBridge>(
    bridge: &mut B,
    device: &mut ProbedDevice,
    done: &mut dyn FnMut(Finished),
) -> Result<u32, Error> {
    let registers = device.objects.handle(ProbeStage::RegistersMapped).ok_or(Error::NoDevice)?;
    let now_ms = bridge.atom_card(registers).now_ms();
    service_jobs_at(bridge, device, now_ms, done)
}

/// Same as service_jobs with an explicit monotonic timestamp in milliseconds (RC01).
#[inline(never)]
pub fn service_jobs_at<B: ProbeBridge>(
    bridge: &mut B,
    device: &mut ProbedDevice,
    now_ms: u64,
    done: &mut dyn FnMut(Finished),
) -> Result<u32, Error> {
    let retired = with_submission(bridge, device, |hw, s, sched, _contexts, objects| {
        for ring in 0..NUM_RINGS {
            if sched.quarantined(ring) {
                continue;
            }
            if let Some(ring) = s.ring_mut(ring).filter(|ring| ring.fence.is_initialized()) {
                let seq = ring.fence.sync_seq();
                ring.fence.signaled(hw, seq)?;
            }
        }

        let retired = sched.retire_at(s, objects, now_ms, done);
        sched.run_at(hw, s, objects, now_ms)?;
        Ok::<u32, Error>(retired)
    })??;

    // Jobs left waiting on a gated video instance are the caller's next step:
    // device::video::begin_use ungates it and runs them (VD03), beside this call.
    Ok(retired)
}

/// The IP blocks of a bound device and the hardware facts their lifecycle needs, borrowed
/// apart from the submission state, scheduler and recovery state, so the recovery
/// queue recovery can call the video hooks under the device lock.
pub struct ResetBlocks<'a> {
    #[cfg(not(target_os = "none"))]
    objects: &'a DeviceObjects,
    #[cfg(not(target_os = "none"))]
    vbios: Option<VbiosImage>,
    pub common: &'a mut Soc21Common,
    pub gmc: &'a mut Gmc11,
    pub ih: &'a mut Ih6,
    pub psp: &'a mut Psp13,
    pub smu: &'a mut Smu13Block,
    pub gfxoff: &'a mut GfxoffControl,
    pub gfx: &'a mut Gfx11,
    pub sdma: &'a mut Sdma6,
    pub vcn: &'a mut Vcn4,
    pub jpeg: &'a mut Jpeg4,
    pub mes: &'a mut Mes11,
    pub ip_status: &'a mut [BlockStatus; MAX_IP_BLOCKS],
    pub map: &'a crate::device::discovery::IpMap,
    pub dummy_page: &'a mut Option<DmaPage>,
    pub host_pool: &'a mut Option<HostPool>,
    pub mc_layout: &'a mut Option<McLayout>,
    pub kernel_vram: &'a mut Option<KernelVram>,
    pub engine_firmware: &'a mut Option<EngineFirmware>,
    pub identity: PciIdentity,
    pub visible_vram_size: u64,
    pub vram_size: u64,
    pub fw_reserved_bytes: u64,
    pub training_region: Option<TrainingRegion>,
    pub gc_info: Option<GcInfo>,
    pub registers: u64,
    pub vram: u64,
    pub doorbells: u64,
    pub display: &'a mut Display,
}

/// What a full reset, or a system or runtime suspend, asks of the IP blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BlockStep {
    SuspendForReset,
    Resume,
    /// amdgpu_device_ip_suspend_phase1 and _phase2.
    SystemSuspend,
}

impl ResetBlocks<'_> {
    fn run<B: ProbeBridge>(&mut self, bridge: &mut B, s: &mut SubmitState, step: BlockStep) -> Result<(), Error> {
        let mut hw = DeviceHardware {
            bridge,
            map: self.map,
            registers: self.registers,
            vram: self.vram,
            aperture: self.visible_vram_size,
            dummy_page: &mut *self.dummy_page,
            host_pool: &mut *self.host_pool,
            identity: self.identity,
            mc_layout: &mut *self.mc_layout,
            kernel_vram: &mut *self.kernel_vram,
            vram_size: self.vram_size,
            fw_reserved_bytes: self.fw_reserved_bytes,
            training_region: self.training_region,
            doorbells: self.doorbells,
            submit: Some(s),
            gc_info: self.gc_info,
            engine_firmware: &mut *self.engine_firmware,
            vram_magic: None,
            restarting: step == BlockStep::Resume,
        };
        // Before a reset the display freezes (DP05) instead of saving an S3 state.
        self.display.set_reset_mode(step == BlockStep::SuspendForReset);
        let mut lifecycle = IpLifecycle::with_status(*self.ip_status);

        // Ungating (set_pg_state) takes GFXOFF back before anything stops.
        if step != BlockStep::Resume {
            let _ = gfx_off_ctrl(&mut hw, &mut *self.gfxoff, false);
        }
        lifecycle.add(&mut *self.common)?;
        lifecycle.add(&mut *self.gmc)?;
        lifecycle.add(&mut *self.ih)?;
        lifecycle.add(&mut *self.psp)?;
        lifecycle.add(&mut *self.smu)?;
        lifecycle.add(&mut *self.gfx)?;
        lifecycle.add(&mut *self.sdma)?;
        lifecycle.add(&mut *self.vcn)?;
        lifecycle.add(&mut *self.jpeg)?;
        lifecycle.add(&mut *self.mes)?;
        lifecycle.add(&mut *self.display)?;

        let result = match step {
            BlockStep::SuspendForReset => {
                lifecycle.suspend_for_reset(&mut hw).map_or(Ok(()), |failure| Err(failure.error))
            }
            // amdgpu_device_reinit_after_reset and amdgpu_device_resume both end with
            // amdgpu_device_ip_late_init, which gates clocks and power again.
            BlockStep::Resume => {
                let resumed = lifecycle.resume(&mut hw).and_then(|()| {
                    hw.bridge.trace_pm("resume late init");
                    lifecycle.late_init(&mut hw)
                });
                resumed.map_err(|failure| {
                    hw.bridge.log_info(format_args!("resume block failure: {:?}", failure));
                    if failure.block == BlockType::Gfx {
                        use crate::ip::{gfx11, mes11};
                        use core::sync::atomic::Ordering::Relaxed;
                        let gfx = gfx11::HW_INIT_STEP.load(Relaxed) as usize;
                        let mes = mes11::BRINGUP_STEP.load(Relaxed) as usize;
                        hw.bridge.log_info(format_args!(
                            "graphics resume: GFX {}, MES {}, wait {}",
                            gfx11::HW_INIT_STEPS.get(gfx).unwrap_or(&"?"),
                            mes11::BRINGUP_STEPS.get(mes).unwrap_or(&"?"),
                            mes11::BRINGUP_TIMEOUT[0].load(Relaxed)
                        ));
                    }
                    failure.error
                })
            }
            BlockStep::SystemSuspend => lifecycle
                .suspend_phase1(&mut hw)
                .and_then(|()| lifecycle.suspend_phase2(&mut hw))
                .map_err(|failure| failure.error),
        };
        *self.ip_status = lifecycle.statuses();
        self.display.set_reset_mode(false);

        // smu_cmn_send_smc_msg_with_param names the message it failed on.
        let mailbox = &self.smu.manager.mailbox;
        if result.is_err() && mailbox.errors != 0 {
            hw.bridge.log_info(format_args!(
                "SMU: last message {:#x} param {:#x} response {:#x}; {} failed, {} timed out",
                mailbox.last_msg, mailbox.last_param, mailbox.last_response, mailbox.errors, mailbox.timeouts
            ));
        }

        if step == BlockStep::Resume && result.is_ok() {
            self.gfxoff.firmware_restarted();
            self.gfxoff.supported = self.smu.manager.supported & crate::ip::smu13::features::GFXOFF != 0;
            let _ = gfx_off_ctrl(&mut hw, &mut *self.gfxoff, true);
        }

        // The video rings come back gated; their ring tests run as at probe.
        if step == BlockStep::Resume && result.is_ok() {
            hw.bridge.trace_pm("resume video tests");
            let _ = video_first_use(&mut hw, &mut *self.psp, &mut *self.vcn, &mut *self.jpeg);
        }
        result
    }

    /// Runs f on the video blocks with hardware access and PSP for the SRAM loads.
    pub fn with_video<B: ProbeBridge, R>(
        &mut self,
        bridge: &mut B,
        s: &mut SubmitState,
        f: impl FnOnce(&mut DeviceHardware<'_, B>, &mut Psp13, &mut Vcn4, &mut Jpeg4) -> R,
    ) -> R {
        let mut hw = DeviceHardware {
            bridge,
            map: self.map,
            registers: self.registers,
            vram: self.vram,
            aperture: self.visible_vram_size,
            dummy_page: &mut *self.dummy_page,
            host_pool: &mut *self.host_pool,
            identity: self.identity,
            mc_layout: &mut *self.mc_layout,
            kernel_vram: &mut *self.kernel_vram,
            vram_size: self.vram_size,
            fw_reserved_bytes: self.fw_reserved_bytes,
            training_region: self.training_region,
            doorbells: self.doorbells,
            submit: Some(s),
            gc_info: self.gc_info,
            engine_firmware: &mut *self.engine_firmware,
            vram_magic: None,
            restarting: false,
        };
        f(&mut hw, &mut *self.psp, &mut *self.vcn, &mut *self.jpeg)
    }

    /// Whether a video instance is power gated (RC06).
    pub fn video_is_gated(&self, kind: VideoRingKind, instance: u32) -> bool {
        match kind {
            VideoRingKind::Vcn => self.vcn.is_gated(instance),
            VideoRingKind::Jpeg => self.jpeg.is_gated(),
        }
    }

    /// vcn_v4_0_set_pg_state or jpeg_v4_0_set_powergating_state.
    pub fn video_set_gating<B: ProbeBridge>(
        &mut self,
        bridge: &mut B,
        s: &mut SubmitState,
        kind: VideoRingKind,
        instance: u32,
        gate: bool,
    ) -> Result<(), Error> {
        self.with_video(bridge, s, |hw, psp, vcn, jpeg| {
            hw.lend_submit(|hw, s| match kind {
                VideoRingKind::Vcn => with_psp_access(psp, |access| {
                    vcn.set_pg_state(hw, s, instance, gate, access, &mut |hw: &mut _, i, on| {
                        VcnContext::set_vcn_power(hw, i, on)
                    })
                }),
                VideoRingKind::Jpeg => {
                    jpeg.set_pg_state(hw, s, gate, &mut |hw: &mut _, on| JpegContext::set_jpeg_power(hw, on))
                }
            })
        })
    }

    /// vcn_v4_0_ring_reset or jpeg_v4_0_ring_reset (RC06).
    pub fn video_ring_reset<B: ProbeBridge>(
        &mut self,
        bridge: &mut B,
        s: &mut SubmitState,
        kind: VideoRingKind,
        instance: u32,
    ) -> Result<(), Error> {
        self.with_video(bridge, s, |hw, psp, vcn, jpeg| {
            hw.lend_submit(|hw, s| match kind {
                VideoRingKind::Vcn => with_psp_access(psp, |access| {
                    vcn.ring_reset(hw, s, instance, access, &mut |hw: &mut _, i, on| {
                        VcnContext::set_vcn_power(hw, i, on)
                    })
                }),
                VideoRingKind::Jpeg => {
                    jpeg.ring_reset(hw, s, &mut |hw: &mut _, on| JpegContext::set_jpeg_power(hw, on))
                }
            })
        })
    }

    #[cfg(not(target_os = "none"))]
    /// The Halt state (amdgpu_device_ip_suspend before an ASIC reset): every running block
    /// is suspended in reverse and marked down even when its suspend fails, since the
    /// hardware is hung; nothing resumes on failure. Returns the first failure.
    pub fn halt<B: ProbeBridge>(&mut self, bridge: &mut B, s: &mut SubmitState) -> Result<(), Error> {
        self.run(bridge, s, BlockStep::SuspendForReset)
    }

    #[cfg(not(target_os = "none"))]
    /// The ReInit state (amdgpu_device_reinit_after_reset): MES and the rings forget their
    /// running state, then the blocks resume in the upstream phases with queues restarting.
    pub fn reinit<B: ProbeBridge>(&mut self, bridge: &mut B, s: &mut SubmitState) -> Result<(), Error> {
        s.mes.sched_ready = false;
        s.ready = 0;
        // amdgpu_device_gpu_recover posts unconditionally after Mode1, before
        // phase 1. BIOS scratch 7 can still claim the previous boot completed.
        let image = self.vbios.ok_or(Error::NoDevice)?;
        post_card(bridge, self.objects, image, self.map, self.registers).map_err(|failure| {
            bridge.log_info(format_args!("Mode1 ASIC_INIT failed: {:?}", failure));
            Error::from_errno(failure.to_errno() as i64)
        })?;
        bridge.log_info(format_args!("Mode1 ASIC_INIT complete, resuming IP blocks"));
        self.run(bridge, s, BlockStep::Resume)
    }

    /// System suspend or the device half of runtime suspend: phase 1, then phase 2; on
    /// failure the lifecycle resumed what it had stopped.
    pub fn system_suspend<B: ProbeBridge>(&mut self, bridge: &mut B, s: &mut SubmitState) -> Result<(), Error> {
        self.run(bridge, s, BlockStep::SystemSuspend)
    }

    /// Normal resume already checked scratch 7. Do not reset a retained framebuffer.
    pub fn system_resume<B: ProbeBridge>(&mut self, bridge: &mut B, s: &mut SubmitState) -> Result<(), Error> {
        s.mes.sched_ready = false;
        s.ready = 0;
        self.run(bridge, s, BlockStep::Resume)
    }

    /// RC14: the device is lost; the display keeps its last frame and stops touching DCN.
    pub fn hold_display_static<B: ProbeBridge>(&mut self, bridge: &mut B) {
        let mut hw = DeviceHardware {
            bridge,
            map: self.map,
            registers: self.registers,
            vram: self.vram,
            aperture: self.visible_vram_size,
            dummy_page: &mut *self.dummy_page,
            host_pool: &mut *self.host_pool,
            identity: self.identity,
            mc_layout: &mut *self.mc_layout,
            kernel_vram: &mut *self.kernel_vram,
            vram_size: self.vram_size,
            fw_reserved_bytes: self.fw_reserved_bytes,
            training_region: self.training_region,
            doorbells: self.doorbells,
            submit: None,
            gc_info: self.gc_info,
            engine_firmware: &mut *self.engine_firmware,
            vram_magic: None,
            restarting: false,
        };

        self.display.hold_static_frame(&mut hw);
    }

    /// Stops or restarts IH processing around a full reset (ih.in_reset).
    pub fn set_irq_in_reset(&mut self, in_reset: bool) {
        self.ih.in_reset = in_reset;
    }
}

/// PSP as VCN needs it: the DPG SRAM loader and the TMR copies of the VCN firmware.
fn with_psp_access<H: PspContext, R>(psp: &mut Psp13, f: impl FnOnce(&mut PspAccess<'_, H>) -> R) -> R {
    let tmr_address = [psp.tmr_address(UcodeId::Vcn).unwrap_or(0), psp.tmr_address(UcodeId::Vcn1).unwrap_or(0)];
    let mut load = |hw: &mut H, id: UcodeId, mc: u64, size: u32| psp.load_ip_fw(hw, id, mc, size);
    let mut access = PspAccess { load: &mut load, tmr_address, fw_size: 0 };
    f(&mut access)
}

/// Upstream's VCN and JPEG ring tests in hw_init: each instance is ungated, tested and
/// gated again, as begin_use and the idle work do around the test.
fn video_first_use<B: ProbeBridge>(
    hw: &mut DeviceHardware<'_, B>,
    psp: &mut Psp13,
    vcn: &mut Vcn4,
    jpeg: &mut Jpeg4,
) -> Result<(), Error> {
    hw.lend_submit(|hw, s| {
        let tested = with_psp_access(psp, |access| {
            vcn.first_use_test(hw, s, access, &mut |hw: &mut _, i, on| VcnContext::set_vcn_power(hw, i, on))
        });
        let jpeg_test = jpeg.first_use_test(hw, s, &mut |hw: &mut _, on| JpegContext::set_jpeg_power(hw, on));
        if tested.is_err() || jpeg_test.is_err() {
            hw.bridge.log_info(format_args!("video self-tests: VCN {:?}, JPEG {:?}", tested, jpeg_test));
        }
        tested.and(jpeg_test)
    })
}

/// The parts of a bound device the recovery ladder drives, borrowed apart from its
/// IP blocks (ResetBlocks).
pub struct RecoveryParts<'a> {
    pub recovery: &'a mut RecoveryState,
    pub userq: &'a mut UserQueues,
    pub submit: &'a mut SubmitState,
    pub sched: &'a mut Scheduler,
    pub contexts: &'a mut ContextManager,
    pub blocks: ResetBlocks<'a>,
}

/// Splits a bound device for recovery; None when its BARs are not mapped.
pub fn recovery_parts(device: &mut ProbedDevice) -> Option<RecoveryParts<'_>> {
    let registers = device.objects.handle(ProbeStage::RegistersMapped)?;
    let vram = device.objects.handle(ProbeStage::VramMapped)?;
    let doorbells = device.objects.handle(ProbeStage::DoorbellsMapped).unwrap_or(0);

    Some(RecoveryParts {
        recovery: &mut device.recovery,
        userq: &mut device.userq,
        submit: &mut device.submit,
        sched: &mut device.sched,
        contexts: &mut device.contexts,
        blocks: ResetBlocks {
            #[cfg(not(target_os = "none"))]
            objects: &device.objects,
            #[cfg(not(target_os = "none"))]
            vbios: device.vbios,
            common: &mut device.common,
            gmc: &mut device.gmc,
            ih: &mut device.ih,
            psp: &mut device.psp,
            smu: &mut device.smu,
            gfxoff: &mut device.gfxoff,
            gfx: &mut device.gfx,
            sdma: &mut device.sdma,
            vcn: &mut device.vcn,
            jpeg: &mut device.jpeg,
            mes: &mut device.mes,
            ip_status: &mut device.ip_status,
            map: &device.ip_map,
            dummy_page: &mut device.dummy_page,
            host_pool: &mut device.host_pool,
            mc_layout: &mut device.mc_layout,
            kernel_vram: &mut device.kernel_vram,
            engine_firmware: &mut device.engine_firmware,
            identity: device.identity,
            visible_vram_size: device.visible_vram_size,
            vram_size: device.vram_size,
            fw_reserved_bytes: device.fw_reserved_bytes,
            training_region: device.training_region,
            gc_info: device.gc_info,
            registers,
            vram,
            doorbells,
            display: &mut device.display,
        },
    })
}

/// Lends a bound device's hardware view, ring state, scheduler, contexts and object
/// bridge to f, for submission and waits; the caller holds the device exclusively.
pub fn with_submission<B: ProbeBridge, R>(
    bridge: &mut B,
    device: &mut ProbedDevice,
    f: impl FnOnce(&mut DeviceHardware<'_, B>, &mut SubmitState, &mut Scheduler, &mut ContextManager, &mut B::Objects) -> R,
) -> Result<R, Error> {
    let registers = device.objects.handle(ProbeStage::RegistersMapped).ok_or(Error::NoDevice)?;
    let vram = device.objects.handle(ProbeStage::VramMapped).ok_or(Error::NoDevice)?;
    let mut objects = bridge.objects();
    let mut hw = DeviceHardware {
        bridge,
        map: &device.ip_map,
        registers,
        vram,
        aperture: device.visible_vram_size,
        dummy_page: &mut device.dummy_page,
        host_pool: &mut device.host_pool,
        identity: device.identity,
        mc_layout: &mut device.mc_layout,
        kernel_vram: &mut device.kernel_vram,
        vram_size: device.vram_size,
        fw_reserved_bytes: device.fw_reserved_bytes,
        training_region: device.training_region,
        doorbells: device.objects.handle(ProbeStage::DoorbellsMapped).unwrap_or(0),
        submit: None,
        gc_info: device.gc_info,
        engine_firmware: &mut device.engine_firmware,
        vram_magic: None,
        restarting: false,
    };

    Ok(f(&mut hw, &mut device.submit, &mut device.sched, &mut device.contexts, &mut objects))
}

/// Lends a bound device's hardware view, ring state, user queues, job timeouts and object
/// bridge to f, for the user-queue manager (M12); the caller holds the device exclusively.
pub fn with_user_queues<B: ProbeBridge, R>(
    bridge: &mut B,
    device: &mut ProbedDevice,
    f: impl FnOnce(&mut DeviceHardware<'_, B>, &mut SubmitState, &mut UserQueues, &TimeoutConfig, &mut B::Objects) -> R,
) -> Result<R, Error> {
    let registers = device.objects.handle(ProbeStage::RegistersMapped).ok_or(Error::NoDevice)?;
    let vram = device.objects.handle(ProbeStage::VramMapped).ok_or(Error::NoDevice)?;
    let mut objects = bridge.objects();
    let mut hw = DeviceHardware {
        bridge,
        map: &device.ip_map,
        registers,
        vram,
        aperture: device.visible_vram_size,
        dummy_page: &mut device.dummy_page,
        host_pool: &mut device.host_pool,
        identity: device.identity,
        mc_layout: &mut device.mc_layout,
        kernel_vram: &mut device.kernel_vram,
        vram_size: device.vram_size,
        fw_reserved_bytes: device.fw_reserved_bytes,
        training_region: device.training_region,
        doorbells: device.objects.handle(ProbeStage::DoorbellsMapped).unwrap_or(0),
        submit: None,
        gc_info: device.gc_info,
        engine_firmware: &mut device.engine_firmware,
        vram_magic: None,
        restarting: false,
    };
    let timeouts = device.sched.timeouts;

    Ok(f(&mut hw, &mut device.submit, &mut device.userq, &timeouts, &mut objects))
}

/// Enables or disables the thermal and SMU interrupts (smu_v13_0_enable_thermal_alert
/// and disable_thermal_alert, IQ05). The kernel layer enables them once interrupts run
/// and disables them before remove; the caller holds the device exclusively.
pub fn set_thermal_alert<B: ProbeBridge>(bridge: &mut B, device: &mut ProbedDevice, enable: bool) -> Result<(), Error> {
    let mut smu = device.irq_stats.smu;
    let result =
        with_submission(bridge, device, |hw, _, _, _, _| crate::ip::smu13::set_thermal_alert(hw, &mut smu, enable))?;

    device.irq_stats.smu = smu;
    result
}

/// Reads the SW CTF limit and fan offset from the PMFW powerplay table through the SMU
/// driver table and makes them the thermal range (smu_v13_0_0_setup_pptable and
/// get_thermal_temperature_range, IQ05). On failure the range stays as it was; the
/// caller logs it. Device held exclusively.
pub fn load_thermal_range<B: ProbeBridge>(
    bridge: &mut B,
    device: &mut ProbedDevice,
) -> Result<crate::ip::thermal13::ThermalRange, Error> {
    // smu_v13_0_0_get_thermal_temperature_range reads the powerplay table setup stored;
    // the driver table itself is reused by later transfers (metrics, overdrive).
    let manager = &device.smu.manager;
    let range = if manager.pptable_loaded {
        crate::ip::pptable13::range_from(manager.info.software_shutdown_temp, manager.info.fan_abnormal_offset)?
    } else {
        let table = device.ih.smu_table.ok_or(Error::NoDevice)?;
        let fields =
            with_submission(bridge, device, |hw, _, _, _, _| crate::ip::pptable13::read_thermal_fields(hw, table))??;
        crate::ip::pptable13::thermal_range(&fields)?
    };

    device.irq_stats.smu.range = range;
    Ok(range)
}

/// Sends ReenableAcDcInterrupt when an AC/DC switch asked for it (smu_v13_0_interrupt_work).
/// Device held exclusively.
pub fn reenable_acdc_interrupt<B: ProbeBridge>(bridge: &mut B, device: &mut ProbedDevice) -> Result<(), Error> {
    if !device.irq_stats.smu.acdc_reenable_pending {
        return Ok(());
    }

    device.irq_stats.smu.acdc_reenable_pending = false;
    with_submission(bridge, device, |hw, _, _, _, _| crate::ip::pptable13::reenable_acdc_interrupt(hw))?
}

/// The THM temperature in degrees, for the SW CTF re-check; device held exclusively.
pub fn read_temperature<B: ProbeBridge>(bridge: &mut B, device: &mut ProbedDevice) -> Result<i32, Error> {
    with_submission(bridge, device, |hw, _, _, _, _| crate::ip::thermal13::read_temperature(hw))?
}

/// One device's interrupt owners, in drop order: handler (free_irq), work (cancelled
/// and waited for), then the vectors (amdgpu_irq_init and amdgpu_irq_fini_hw).
#[derive(Debug)]
pub struct DeviceInterrupts {
    pub handler: IrqHandler,
    pub work: WorkItem,
    pub vectors: IrqVectors,
}

/// Allocates one MSI or MSI-X vector, the interrupt thread that drains IH, and a work
/// item for wake-ups that are not interrupts. The kernel layer passes both callbacks
/// with the device's cookie.
pub fn install_interrupts<B: ProbeBridge>(
    bridge: &mut B,
    device: &mut ProbedDevice,
    irq_thread: CallbackFn,
    work: CallbackFn,
    cookie: u64,
) -> Result<u64, Error> {
    let mut objects = bridge.objects();
    let vectors = IrqVectors::alloc(&mut objects, 1, 1)?;
    let work_item = WorkItem::create(&mut objects, work, cookie)?;
    let work_handle = work_item.handle();
    let handler = IrqHandler::request(&mut objects, &vectors, 0, irq_thread, cookie)?;

    device.interrupts = Some(DeviceInterrupts { handler, work: work_item, vectors });
    Ok(work_handle)
}

/// Lends a bound device's hardware view and its power manager to f (the power sysfs,
/// hwmon and debugfs files, M09); the caller holds the device exclusively.
pub fn with_power<B: ProbeBridge, R>(
    bridge: &mut B,
    device: &mut ProbedDevice,
    f: impl FnOnce(&mut DeviceHardware<'_, B>, &mut PowerManager, &mut GfxoffControl) -> R,
) -> Result<R, Error> {
    let registers = device.objects.handle(ProbeStage::RegistersMapped).ok_or(Error::NoDevice)?;
    let vram = device.objects.handle(ProbeStage::VramMapped).ok_or(Error::NoDevice)?;
    if device.recovery.device_lost {
        return Err(Error::NoDevice);
    }
    let mut hw = DeviceHardware {
        bridge,
        map: &device.ip_map,
        registers,
        vram,
        aperture: device.visible_vram_size,
        dummy_page: &mut device.dummy_page,
        host_pool: &mut device.host_pool,
        identity: device.identity,
        mc_layout: &mut device.mc_layout,
        kernel_vram: &mut device.kernel_vram,
        vram_size: device.vram_size,
        fw_reserved_bytes: device.fw_reserved_bytes,
        training_region: device.training_region,
        doorbells: device.objects.handle(ProbeStage::DoorbellsMapped).unwrap_or(0),
        submit: Some(&mut device.submit),
        gc_info: device.gc_info,
        engine_firmware: &mut device.engine_firmware,
        vram_magic: None,
        restarting: false,
    };

    Ok(f(&mut hw, &mut device.smu.manager, &mut device.gfxoff))
}

/// Lends a bound device's hardware view and its PSP to f (the RAS TA, OB03); the caller
/// holds the device exclusively. A lost device answers ENODEV.
pub fn with_psp<B: ProbeBridge, R>(
    bridge: &mut B,
    device: &mut ProbedDevice,
    f: impl FnOnce(&mut DeviceHardware<'_, B>, &mut Psp13) -> R,
) -> Result<R, Error> {
    let registers = device.objects.handle(ProbeStage::RegistersMapped).ok_or(Error::NoDevice)?;
    let vram = device.objects.handle(ProbeStage::VramMapped).ok_or(Error::NoDevice)?;
    if device.recovery.device_lost {
        return Err(Error::NoDevice);
    }
    let mut hw = DeviceHardware {
        bridge,
        map: &device.ip_map,
        registers,
        vram,
        aperture: device.visible_vram_size,
        dummy_page: &mut device.dummy_page,
        host_pool: &mut device.host_pool,
        identity: device.identity,
        mc_layout: &mut device.mc_layout,
        kernel_vram: &mut device.kernel_vram,
        vram_size: device.vram_size,
        fw_reserved_bytes: device.fw_reserved_bytes,
        training_region: device.training_region,
        doorbells: device.objects.handle(ProbeStage::DoorbellsMapped).unwrap_or(0),
        submit: Some(&mut device.submit),
        gc_info: device.gc_info,
        engine_firmware: &mut device.engine_firmware,
        vram_magic: None,
        restarting: false,
    };

    Ok(f(&mut hw, &mut device.psp))
}

/// The GFXOFF delayed enable (amdgpu_device_delay_enable_gfx_off), from the kernel's
/// delayed work under the device lock. Returns whether AllowGfxOff went out.
pub fn gfxoff_delay_expired<B: ProbeBridge>(bridge: &mut B, device: &mut ProbedDevice) -> Result<bool, Error> {
    with_power(bridge, device, |hw, power, gfxoff| power.gfxoff_delay_expired(hw, gfxoff))?
}

fn sync_gfx_boost_gfxoff<H: Hardware + ?Sized>(
    hw: &mut H,
    power: &mut crate::power::PowerManager,
    gfxoff: &mut GfxoffControl,
    held: &mut bool,
) {
    gfxoff.supported = power.supported & crate::ip::smu13::features::GFXOFF != 0;
    if power.gfx_boost_active() && !*held {
        if gfxoff.request(hw, &mut power.mailbox).is_ok() {
            *held = true;
        }
    } else if !power.gfx_boost_active() && *held {
        let _ = gfxoff.release();
        *held = false;
    }
}

/// Services both the GFXOFF delayed enable and dynamic 3D game boost on
/// `power_work` under the device lock; returns any follow-up delay in ms.
pub fn service_power_work<B: ProbeBridge>(
    bridge: &mut B,
    device: &mut ProbedDevice,
    now_ms: u64,
) -> (Result<bool, Error>, Option<u64>) {
    let mut gfxoff_res = Ok(false);
    let mut next_boost = None;
    let mut boost_held = device.gfx_boost_gfxoff_held;
    let gfx_busy = device.sched.has_inflight_gfx(&device.submit) || device.userq.any_mapped();
    let res = with_power(bridge, device, |hw, power, gfxoff| {
        // First inspect SMU hardware metrics (read-only DMA, no GFXOFF wake) to
        // separate simple desktop UI redraws from genuine heavy 3D/compute demand.
        power.evaluate_gfx_boost(hw, now_ms);
        if power.gfx_boost_transition_due(now_ms) {
            // Keep GFX awake across SMU workload-mask transitions so PMFW/RLC never
            // enters GFXOFF concurrently with a live DPM activity-monitor switch.
            gfxoff.supported = power.supported & crate::ip::smu13::features::GFXOFF != 0;
            if gfxoff.request(hw, &mut power.mailbox).is_ok() {
                next_boost = power.service_gfx_boost(hw, now_ms);
                sync_gfx_boost_gfxoff(hw, power, gfxoff, &mut boost_held);
                let _ = gfxoff.release();
            } else {
                next_boost = power.gfx_boost_pending_delay_ms(now_ms);
            }
        } else {
            next_boost = power.gfx_boost_pending_delay_ms(now_ms);
            sync_gfx_boost_gfxoff(hw, power, gfxoff, &mut boost_held);
            // Respect GFXOFF's full 100 ms idle deadline and never allow GFXOFF
            // while a GFX or compute ring still has in-flight work.
            if gfxoff.remaining_delay_ms(now_ms) == Some(0) {
                if gfx_busy {
                    gfxoff.delay_deadline_ms = Some(now_ms.saturating_add(crate::power::gfxoff::GFXOFF_DELAY_MS));
                } else {
                    gfxoff_res = power.gfxoff_delay_expired(hw, gfxoff);
                }
            }
        }
    });
    device.gfx_boost_gfxoff_held = boost_held;
    if let Err(err) = res {
        return (Err(err), None);
    }
    let next = match (device.gfxoff.remaining_delay_ms(now_ms), next_boost) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, other) => other,
    };
    (gfxoff_res, next)
}

/// Synchronises GFXOFF and the SMU KFD compute workload profile with live mapped
/// user/KFD queues. Disallows GFXOFF for as long as any user/KFD queue is mapped so
/// PMFW/RLC never power-gates GC/MES under running compute queues or during a
/// `SetWorkloadMask` transition, and releases GFXOFF once all user queues unmap.
pub fn sync_userq_power<B: ProbeBridge>(bridge: &mut B, device: &mut ProbedDevice) -> Result<(), Error> {
    let mapped = device.userq.any_mapped();
    let kfd_active = device.userq.has_kfd_queues();
    let mut held = device.userq_gfxoff_held;
    let res = with_power(bridge, device, |hw, power, gfxoff| -> Result<(), Error> {
        gfxoff.supported = power.supported & crate::ip::smu13::features::GFXOFF != 0;
        if mapped && !held {
            gfxoff.request(hw, &mut power.mailbox)?;
            held = true;
        }
        let profile_res = if held {
            power.set_kfd_compute_active(hw, kfd_active)
        } else if power.kfd_compute_active() != kfd_active {
            gfxoff.request(hw, &mut power.mailbox)?;
            let res = power.set_kfd_compute_active(hw, kfd_active);
            let _ = gfxoff.release();
            res
        } else {
            Ok(())
        };
        if !mapped && held {
            let _ = gfxoff.release();
            held = false;
        }
        profile_res
    });
    device.userq_gfxoff_held = held;
    res?
}

/// Sets or clears (`plan == 0`) a per-application power plan while holding GFX awake
/// across any SMU workload-mask change.
pub fn set_app_power_plan<B: ProbeBridge>(
    bridge: &mut B,
    device: &mut ProbedDevice,
    file: u32,
    plan: u8,
) -> Result<(), Error> {
    if !device.smu.manager.update_app_power_vote(file, plan)? {
        return Ok(());
    }
    let mut boost_held = device.gfx_boost_gfxoff_held;
    let res = with_power(bridge, device, |hw, power, gfxoff| {
        gfxoff.supported = power.supported & crate::ip::smu13::features::GFXOFF != 0;
        gfxoff.request(hw, &mut power.mailbox)?;
        let res = power.sync_app_power(hw);
        sync_gfx_boost_gfxoff(hw, power, gfxoff, &mut boost_held);
        let _ = gfxoff.release();
        res
    });
    device.gfx_boost_gfxoff_held = boost_held;
    res?
}

/// Handles a power sysfs write while keeping GFXOFF and game-boost holds coherent.
pub fn store_power_sysfs<B: ProbeBridge>(
    bridge: &mut B,
    device: &mut ProbedDevice,
    attr: crate::power::PowerSysfsAttr,
    input: &str,
) -> Result<(), Error> {
    let mut boost_held = device.gfx_boost_gfxoff_held;
    let res = with_power(bridge, device, |hw, power, gfxoff| {
        let res = power.store(hw, attr, input);
        sync_gfx_boost_gfxoff(hw, power, gfxoff, &mut boost_held);
        res
    });
    device.gfx_boost_gfxoff_held = boost_held;
    res?
}

/// Earliest pending `power_work` delay across GFXOFF's 100 ms idle window and
/// Balanced dynamic 3D game boost, stamping a fresh GFXOFF deadline if unarmed.
pub fn next_power_work_delay_ms(device: &mut ProbedDevice, now_ms: u64) -> Option<u64> {
    let next_gfxoff = device.gfxoff.remaining_delay_ms(now_ms);
    let next_boost = device.smu.manager.gfx_boost_pending_delay_ms(now_ms);
    match (next_gfxoff, next_boost) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, other) => other,
    }
}

/// True when a GFXOFF release left the delayed enable to be armed.
pub fn gfxoff_delay_pending(device: &ProbedDevice) -> bool {
    device.gfxoff.delay_pending && device.gfxoff.req_count == 0 && !device.gfxoff.state
}

/// True when a GFXOFF release has not yet been stamped with a deadline and armed on `power_work`.
pub fn gfxoff_delay_unarmed(device: &ProbedDevice) -> bool {
    gfxoff_delay_pending(device) && device.gfxoff.delay_deadline_ms.is_none()
}

/// One GFXOFF request or release made outside the lifecycle (a register debugfs read,
/// a runtime PM step); returns what the kernel must do with the delayed work.
pub fn gfxoff_control<B: ProbeBridge>(
    bridge: &mut B,
    device: &mut ProbedDevice,
    allow: bool,
) -> Result<GfxoffAction, Error> {
    with_power(bridge, device, |hw, _, gfxoff| gfx_off_ctrl(hw, gfxoff, allow))
}

/// amdgpu_device_suspend's hardware half for S3, S4 and runtime PM: the blocks stop in
/// the two phases (display first), after the jobs drained; the memory phases are the
/// kernel layer's (MM10). Device held exclusively.
pub fn suspend_blocks<B: ProbeBridge>(bridge: &mut B, device: &mut ProbedDevice) -> Result<(), Error> {
    if device.smu.manager.gfx_boost_active() || device.gfx_boost_gfxoff_held {
        let mut boost_held = device.gfx_boost_gfxoff_held;
        let _ = with_power(bridge, device, |hw, power, gfxoff| {
            let _ = power.drop_gfx_boost(hw);
            sync_gfx_boost_gfxoff(hw, power, gfxoff, &mut boost_held);
        });
        device.gfx_boost_gfxoff_held = boost_held;
    }
    let mut parts = recovery_parts(device).ok_or(Error::NoDevice)?;
    parts.blocks.system_suspend(bridge, parts.submit)
}

/// The shutdown handoff on a native host asks MP1 to unload at its normal place
/// in the suspend sequence. A passthrough guest only quiesces the blocks.
pub fn shutdown_blocks<B: ProbeBridge>(bridge: &mut B, device: &mut ProbedDevice, native: bool) -> Result<(), Error> {
    device.smu.unload_on_suspend = native;
    let result = suspend_blocks(bridge, device);
    device.smu.unload_on_suspend = false;
    result
}

/// amdgpu_device_resume's hardware half: post the card when firmware left it unposted
/// (amdgpu_device_need_post), resume the blocks in the upstream phases with late_init,
/// then the IB tests. Memory comes back after this (memory::resume_memory).
pub fn resume_blocks<B: ProbeBridge>(bridge: &mut B, device: &mut ProbedDevice) -> Result<(), Error> {
    let registers = device.objects.handle(ProbeStage::RegistersMapped).ok_or(Error::NoDevice)?;
    let posted_via_reset = if bridge.resuming_from_s3() {
        reset_if_psp_active_on_resume(bridge, device, registers)?
    } else {
        false
    };
    if !posted_via_reset {
        bridge.trace_pm("resume POST check");
        repost_if_needed(bridge, device, registers)
            .inspect_err(|e| bridge.log_info(format_args!("resume POST: {:?}", e)))?;
    }

    let mut parts = recovery_parts(device).ok_or(Error::NoDevice)?;
    bridge.trace_pm("resume IP blocks");
    parts.blocks.system_resume(bridge, parts.submit)?;
    parts.sched.invalidate_vmids();
    bridge.trace_pm("resume ring tests");
    with_submission(bridge, device, |hw, s, _, _, _| {
        let ready = s.ready;
        let tested = crate::submit::ib::ring_tests(hw, s);
        if let Err(e) = tested {
            // ring_tests clears each failed ring's ready bit. Read only
            // writebacks here, without touching a stalled engine's registers.
            let mut failed = ready & !s.ready;
            while failed != 0 {
                let id = failed.trailing_zeros();
                failed &= failed - 1;
                if let Some(ring) = s.ring(id) {
                    let fence = ring.fence.read_seq(hw);
                    let rptr = crate::submit::read_vram64(hw, ring.rptr_vram);
                    let wptr = crate::submit::read_vram64(hw, ring.wptr_vram);
                    hw.bridge.log_info(format_args!(
                        "resume IB ring {} ({}): fence {:?} expected {}, rptr {:?} wptr {:?}",
                        id,
                        ring.name,
                        fence,
                        ring.fence.sync_seq(),
                        rptr,
                        wptr
                    ));
                }
            }
            hw.bridge.log_info(format_args!("resume IB test: {:?}", e));
        }
        s.accel_working = tested.is_ok();
        tested
    })?
}

/// soc21_need_reset_on_resume + Mode1 ASIC reset: when waking from s2idle or an aborted
/// S3 where PCIe never lost power, PSP is still running over half-suspended IP blocks.
/// Reset the ASIC via SMU Mode1 (with PCI state save/restore) and run VBIOS ASIC_INIT
/// unconditionally so IP block resume starts from a clean hardware state instead of
/// failing with ENODEV.
#[inline(never)]
fn reset_if_psp_active_on_resume<B: ProbeBridge>(
    bridge: &mut B,
    device: &mut ProbedDevice,
    bar: u64,
) -> Result<bool, Error> {
    const PSP_MODE1_CMD_ID: u32 = 0x0007_0000;

    let needs_reset = with_power(bridge, device, |hw, _, _| Soc21Common::need_reset_on_resume(hw))??;
    if !needs_reset {
        device.common.reset_done_for_resume = true;
        return Ok(false);
    }

    bridge.log_info(format_args!(
        "system wake: PSP still active (s2idle or aborted S3), performing Mode1 reset"
    ));
    bridge.pci_save_state()?;

    let reset_res = with_power(bridge, device, |hw, _, _| -> Result<(), Error> {
        if crate::ip::smu13::check_fw_status(hw).is_ok() {
            crate::ip::smu13::send_debug_message(hw, crate::ip::smu13::DEBUGSMC_MSG_MODE1_RESET, 0)?;
        } else {
            hw.write(crate::regs::mp0_13_0_0::MP0_SMN_C2PMSG_64, PSP_MODE1_CMD_ID)?;
        }
        CommonContext::sleep_ms(hw, crate::ip::smu13::MODE1_RESET_WAIT_MS);
        Ok(())
    });
    bridge.pci_restore_state();
    reset_res??;

    device.smu.manager.mailbox.restart();
    device.submit.mes.sched_ready = false;
    device.submit.ready = 0;

    let image = device.vbios.ok_or(Error::NoDevice)?;
    bridge.trace_pm("resume POST after Mode1");
    post_card(bridge, &device.objects, image, &device.ip_map, bar).map_err(|failure| {
        bridge.log_info(format_args!("resume Mode1 ASIC_INIT failed: {:?}", failure));
        Error::from_errno(failure.to_errno() as i64)
    })?;
    device.common.reset_done_for_resume = true;
    Ok(true)
}

/// amdgpu_device_need_post on resume: BIOS scratch 7 says asic_init has not run (the
/// card lost power in S3 or S4), so the VBIOS posts it again with the scratch area
/// probe kept.
fn repost_if_needed<B: ProbeBridge>(bridge: &mut B, device: &mut ProbedDevice, bar: u64) -> Result<(), Error> {
    let image = device.vbios.ok_or(Error::NoDevice)?;
    let vbios_handle = device.objects.handle(ProbeStage::VbiosLoaded).ok_or(Error::NoDevice)?;
    let info = {
        let bytes = &bridge.buffer(vbios_handle)[image.offset..image.offset + image.length];
        let bios = AtomBios::parse(bytes).map_err(|_| Error::NoDevice)?;
        vbios::firmware_info(&bios).map_err(|_| Error::NoDevice)?
    };

    let mut card = bridge.atom_card(bar);
    if !vbios_post::need_post(&mut card, &info).map_err(|_| Error::NoDevice)? {
        return Ok(());
    }

    post_card(bridge, &device.objects, image, &device.ip_map, bar)
        .map_err(|failure| Error::from_errno(failure.to_errno() as i64))
}

/// Runtime PM's BACO entry (amdgpu_device_baco_enter) after the device suspended.
pub fn baco_enter<B: ProbeBridge>(
    bridge: &mut B,
    device: &mut ProbedDevice,
    audio_function: bool,
) -> Result<(), Error> {
    with_power(bridge, device, |hw, power, _| power.baco_enter(hw, audio_function))?
}

/// Runtime PM's BACO exit (amdgpu_device_baco_exit) before the device resumes.
pub fn baco_exit<B: ProbeBridge>(bridge: &mut B, device: &mut ProbedDevice, audio_function: bool) -> Result<(), Error> {
    with_power(bridge, device, |hw, power, _| power.baco_exit(hw, audio_function))?
}

/// amdgpu_device_ip_get_clockgating_state: the live gating bits of every block that
/// reports them (COMMON, GMC, IH, GFX), for the power debugfs file (PM04).
pub fn clockgating_flags<B: ProbeBridge>(bridge: &mut B, device: &mut ProbedDevice) -> Result<u64, Error> {
    let registers = device.objects.handle(ProbeStage::RegistersMapped).ok_or(Error::NoDevice)?;
    let vram = device.objects.handle(ProbeStage::VramMapped).ok_or(Error::NoDevice)?;
    let mut hw = DeviceHardware {
        bridge,
        map: &device.ip_map,
        registers,
        vram,
        aperture: device.visible_vram_size,
        dummy_page: &mut device.dummy_page,
        host_pool: &mut device.host_pool,
        identity: device.identity,
        mc_layout: &mut device.mc_layout,
        kernel_vram: &mut device.kernel_vram,
        vram_size: device.vram_size,
        fw_reserved_bytes: device.fw_reserved_bytes,
        training_region: device.training_region,
        doorbells: device.objects.handle(ProbeStage::DoorbellsMapped).unwrap_or(0),
        submit: Some(&mut device.submit),
        gc_info: device.gc_info,
        engine_firmware: &mut device.engine_firmware,
        vram_magic: None,
        restarting: false,
    };

    let mut flags = IpBlock::get_clockgating_state(&mut device.common, &mut hw);
    flags |= IpBlock::get_clockgating_state(&mut device.gmc, &mut hw);
    flags |= IpBlock::get_clockgating_state(&mut device.ih, &mut hw);
    flags |= IpBlock::get_clockgating_state(&mut device.gfx, &mut hw);
    Ok(flags)
}
