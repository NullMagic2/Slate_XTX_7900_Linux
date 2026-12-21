//! Module: tests::core::device
//! Purpose: unit suite for device identity and the probe state machine.
//! Created: 2026-12-09
//! Architecture: links the hosted slate_xtx crate and drives device::probe through a
//! recording ProbeBridge double; selected with test.sh core:unit device.

#[path = "support/discovery_image.rs"]
mod discovery_image;

#[path = "support/vram.rs"]
mod vram;

#[path = "support/atom_image.rs"]
mod atom_image;

#[path = "support/firmware_files.rs"]
mod firmware_files;

#[path = "support/psp_model.rs"]
mod psp_model;

#[path = "support/gpu_model.rs"]
mod gpu_model;

#[path = "support/smu_model.rs"]
mod smu_model;

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Mutex;

use atom_image::{HELPER_VALUE, REG_HELPER, SCRATCH_REGISTER_START};
use firmware_files::FakeFirmware;
use psp_model::PspModel;
use slate_xtx::device::bars::{rebar_index_bytes, VramBarFacts, DOORBELL_BAR_INDEX, REGISTER_BAR_INDEX};
use slate_xtx::device::discovery::{parse, DiscoveryError, IpMap, GC_HWID};
use slate_xtx::device::discovery_read::ReadError as DiscoveryReadError;
use slate_xtx::device::discovery_read::{ReadError, Registers, DISCOVERY_TMR_SIZE};
use slate_xtx::device::identity::{PciIdentity, PCI_DEVICE_ID_NAVI31, PCI_VENDOR_ID_ATI};
use slate_xtx::device::ownership::{decide_claim, Claim, Refusal};
use slate_xtx::device::probe::VbiosFacts;
use slate_xtx::device::probe::DISCOVERY_FIRMWARE;
use slate_xtx::device::probe::{
    probe, remove, service_interrupts, DeviceObjects, ProbeBridge, ProbeFailure, ProbeStage, ProbedDevice,
};
use slate_xtx::error::Error;
use slate_xtx::ip::soc21::AspmFacts;
use slate_xtx::ip::vmhub::{GART_INVALIDATION_ENGINE, MMHUB_REGS};
use slate_xtx::owners::objects::{CallbackFn, ObjectBridge};
use slate_xtx::owners::{live_count, BridgeObject, OwnerKind, ReleaseFn, OWNER_KINDS};
use slate_xtx::regs::mmhub_3_0_0 as mm;
use slate_xtx::regs::mp0_13_0_0::MP0_SMN_C2PMSG_35;
use slate_xtx::regs::resolve;
use slate_xtx::vbios::atom::AtomCard;
use slate_xtx::vbios::post::{PostError, PSP_BOOTLOADER_READY};
use slate_xtx::vbios::sources::{VbiosSource, VRAM_SHADOW_BYTES};
use slate_xtx::vbios::{PciLocation, VbiosError, ATOM_S7_ASIC_INIT_COMPLETE_MASK};
use vram::Vram;

/// Handles the double returns for each bridge object.
const BAR_HANDLE: u64 = 2;
const DOORBELL_HANDLE: u64 = 3;
const VRAM_HANDLE: u64 = 4;
const DRM_HANDLE: u64 = 5;
const VBIOS_HANDLE: u64 = 6;
const PLATFORM_HANDLE: u64 = 7;
const ATRM_HANDLE: u64 = 8;
const FIRMWARE_HANDLE: u64 = 9;
const DMA_PAGE_HANDLE: u64 = 10;
const HOST_POOL_HANDLE: u64 = 11;
const HOST_POOL_BUS: u64 = 0x2_0000_0000;
const HOST_POOL_BYTES: u64 = slate_xtx::submit::host::HOST_POOL_BYTES;

/// The PSP model's memory with the host pool where the GART maps it. The model's VRAM
/// starts at MC address 0 and the GART sits at the top of the MC space, whatever the
/// aperture is.
fn model_with_host_pool() -> PspModel {
    let layout = slate_xtx::ip::gmc11::McLayout::new(vram::REFERENCE_MEMSIZE_MIB, 0, 0, 0);
    let mut model = PspModel::new(&reference_map(), 0);
    model.host = Some((layout.host_pool_start(), Default::default()));
    model.host.as_ref().unwrap().1.borrow_mut().resize(HOST_POOL_BYTES as usize, 0);
    model
}

/// Bus address the double gives the doorbell BAR.
const DOORBELL_BUS: u64 = 0xfc00_0000;

/// Bus address the double gives the GMC dummy page.
const DUMMY_PAGE_BUS: u64 = 0x1_0000_0000;

/// alloc_buffer hands out handles from here: the ATOM scratch area comes first.
const FIRST_BUFFER_HANDLE: u64 = 100;

/// ReBAR sizes 1 MiB to 32 GiB, as Navi 31 advertises.
const NAVI31_SIZES: u64 = 0xFFFF;

/// The reference card: a 32 GiB BAR 0 already covers its 24 GiB of VRAM.
const LARGE_BAR: VramBarFacts =
    VramBarFacts { length: 32 << 30, possible_sizes: NAVI31_SIZES, root_window_above_4g: true };

/// The same card with ReBAR off in firmware: only 256 MiB visible.
const SMALL_BAR: VramBarFacts =
    VramBarFacts { length: 256 << 20, possible_sizes: NAVI31_SIZES, root_window_above_4g: true };

/// Firmware handles for the PSP's files start here, apart from the discovery file's.
const PSP_FIRMWARE_HANDLE_BASE: u64 = 1000;

/// What a dead device returns for every register read.
const DEAD_REGISTER: u32 = u32::MAX;

/// Live counters are global, so tests that create owners run one at a time.
static SERIAL: Mutex<()> = Mutex::new(());

/// Phoenix iGPU id from the reference machine; must always be refused.
const PHOENIX_DEVICE_ID: u16 = 0x15BF;

/// IP table version the reference card's image is built with.
const TABLE_VERSION: u16 = 3;

thread_local! {
    static EVENTS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    /// Job fences the scheduler created: handle to its signal error, None while pending.
    static FENCES: RefCell<HashMap<u64, Option<i32>>> = RefCell::new(HashMap::new());
}

/// First handle of the fences FakeObjects hands out.
const FENCE_HANDLE_BASE: u64 = 0x7000_0000;

fn fence_state(handle: u64) -> Option<Option<i32>> {
    FENCES.with(|fences| fences.borrow().get(&handle).copied())
}

fn record(event: String) {
    EVENTS.with(|events| events.borrow_mut().push(event));
}

fn take_events() -> Vec<String> {
    EVENTS.with(|events| events.borrow_mut().drain(..).collect())
}

fn release(kind: OwnerKind, handle: u64) {
    record(format!("release {} {}", kind.name(), handle));
}

/// PSP firmware images come and go with the PSP block; their releases are not events.
fn release_objects(kind: OwnerKind, handle: u64) {
    if kind == OwnerKind::Firmware && handle >= PSP_FIRMWARE_HANDLE_BASE {
        return;
    }

    release(kind, handle);
}

fn navi31() -> PciIdentity {
    PciIdentity { vendor: PCI_VENDOR_ID_ATI, device: PCI_DEVICE_ID_NAVI31, revision: 0xC8 }
}

fn phoenix() -> PciIdentity {
    PciIdentity { vendor: PCI_VENDOR_ID_ATI, device: PHOENIX_DEVICE_ID, revision: 0 }
}

fn reference_image() -> Vec<u8> {
    discovery_image::build(&discovery_image::fixture("navi31_sapphire_pulse"), TABLE_VERSION, &[])
}

fn reference_map() -> IpMap {
    let mut map = IpMap::new();
    parse(&reference_image(), &mut map).unwrap();
    map
}

/// Runs probe with a fresh discovery buffer and slot, as the kernel layer does.
fn run(bridge: &mut FakeBridge, identity: PciIdentity, cookie: u64) -> Result<ProbedDevice, ProbeFailure> {
    let mut buffer = vec![0u8; DISCOVERY_TMR_SIZE];
    let mut slot = Box::new(ProbedDevice::empty());

    probe(bridge, identity, cookie, &mut buffer, &mut slot)?;
    assert!(slot.is_bound());
    Ok(*slot)
}

fn assert_no_live_owners() {
    for kind in OWNER_KINDS {
        assert_eq!(live_count(kind), 0, "{} still live", kind.name());
    }
}

/// Bridge double: each step succeeds unless named in fail_at; registers come from vram.
struct FakeBridge {
    fail_at: Option<ProbeStage>,
    vram: Option<Vram>,
    facts_bar: VramBarFacts,
    /// Makes resize_vram_bar fail, so BAR 0 keeps its size.
    resize_fails: bool,
    /// VBIOS copies each bridge source can return; probe keeps the first valid one.
    sources: HashMap<VbiosSource, Vec<u8>>,
    facts: VbiosFacts,
    /// Byte copies the bridge handed out, by handle.
    copies: HashMap<u64, Vec<u8>>,
    buffers: HashMap<u64, Vec<u32>>,
    /// amdgpu/ip_discovery.bin when the discovery_file parameter is set.
    discovery_file: Option<Vec<u8>>,
    next_buffer: u64,
    card: Rc<RefCell<HashMap<u32, u32>>>,
    /// Registers written outside the discovery window, and the TLB engine 17 semaphore
    /// and ack the GMC flush polls, which the double reports ready.
    registers: HashMap<u32, u32>,
    hdp_posts: usize,
    tlb_ready: Vec<u32>,
    /// Fills through the VRAM BAR: byte offset and 64-bit word count.
    fills: Vec<(u64, u64)>,
    /// The PSP behind the MP0 mailbox registers and VRAM byte copies, and its files.
    psp: PspModel,
    firmware: FakeFirmware,
    /// The command processors, SDMA and IH behind GC registers and doorbells.
    gpu: gpu_model::GpuModel,
    /// PMFW behind the MP1 mailbox, the RSMU pair and the fan registers.
    smu: smu_model::SmuModel,
    /// The vcnfw_log parameter this bridge reports.
    vcnfw_log: bool,
    /// True while testing S3/s2idle resume checks.
    in_s3: bool,
    /// Optional sequence of MP0_SMN_C2PMSG_81 (PSP SOL) samples to return.
    sol_ticks: Vec<u32>,
    pci_saved: u32,
    pci_restored: u32,
}

/// The SMU model keeps its tables in the PSP model's sparse VRAM.
impl smu_model::ModelVram for PspModel {
    fn vram_start(&self) -> u64 {
        self.vram_start
    }

    fn load(&self, offset: u64, length: usize) -> Vec<u8> {
        self.bytes(offset, length)
    }

    fn store(&mut self, offset: u64, bytes: &[u8]) {
        self.set(offset, bytes);
    }
}

/// Engine 17 semaphore and ack dwords on the reference card's MMHUB.
fn tlb_ready_dwords() -> Vec<u32> {
    let mut map = IpMap::new();
    parse(&reference_image(), &mut map).unwrap();
    let engine = |reg| resolve(&map, reg, 0).unwrap() + GART_INVALIDATION_ENGINE * MMHUB_REGS.eng_distance();

    vec![engine(mm::MMVM_INVALIDATE_ENG0_SEM), engine(mm::MMVM_INVALIDATE_ENG0_ACK)]
}

/// Registers the ATOM card double sees: BIOS scratch 7 says asic_init already ran.
fn posted_card() -> Rc<RefCell<HashMap<u32, u32>>> {
    let registers = HashMap::from([(SCRATCH_REGISTER_START + 7, ATOM_S7_ASIC_INIT_COMPLETE_MASK)]);
    Rc::new(RefCell::new(registers))
}

/// ObjectBridge double that only serves one firmware file.
struct FakeObjects {
    firmware: Vec<u8>,
    psp_files: FakeFirmware,
    /// The host pool's bytes, which the model GPU reaches through the GART.
    host: std::rc::Rc<RefCell<Vec<u8>>>,
}

impl ObjectBridge for FakeObjects {
    fn request_firmware(&mut self, name: &[u8]) -> Result<(u64, u64), Error> {
        if name != DISCOVERY_FIRMWARE.as_bytes() {
            let (handle, size) = self.psp_files.request_firmware(name)?;
            return Ok((handle + PSP_FIRMWARE_HANDLE_BASE, size));
        }

        if self.firmware.is_empty() {
            return Err(Error::NoDevice);
        }

        record("request firmware".to_string());
        Ok((FIRMWARE_HANDLE, self.firmware.len() as u64))
    }

    fn copy_firmware(&mut self, handle: u64, offset: u64, destination: &mut [u8]) -> Result<(), Error> {
        if handle >= PSP_FIRMWARE_HANDLE_BASE {
            return self.psp_files.copy_firmware(handle - PSP_FIRMWARE_HANDLE_BASE, offset, destination);
        }

        let start = offset as usize;
        destination.copy_from_slice(&self.firmware[start..start + destination.len()]);
        Ok(())
    }

    /// The one coherent buffer a bound device takes is its host pool.
    fn alloc_dma_buffer(&mut self, size: u64) -> Result<(u64, u64), Error> {
        assert_eq!(size, HOST_POOL_BYTES);
        Ok((HOST_POOL_HANDLE, HOST_POOL_BUS))
    }

    fn write_dma_buffer(&mut self, handle: u64, offset: u64, source: &[u8]) -> Result<(), Error> {
        assert_eq!(handle, HOST_POOL_HANDLE);
        let start = offset as usize;
        self.host.borrow_mut()[start..start + source.len()].copy_from_slice(source);
        Ok(())
    }

    fn read_dma_buffer(&mut self, handle: u64, offset: u64, destination: &mut [u8]) -> Result<(), Error> {
        assert_eq!(handle, HOST_POOL_HANDLE);
        let start = offset as usize;
        destination.copy_from_slice(&self.host.borrow()[start..start + destination.len()]);
        Ok(())
    }

    fn alloc_dma_page(&mut self) -> Result<(u64, u64), Error> {
        record("dma page".to_string());
        Ok((DMA_PAGE_HANDLE, DUMMY_PAGE_BUS))
    }

    fn alloc_irq_vectors(&mut self, _minimum: u32, _maximum: u32) -> Result<(u64, u32), Error> {
        Err(Error::NoDevice)
    }

    fn request_irq(&mut self, _vectors: u64, _index: u32, _callback: CallbackFn, _context: u64) -> Result<u64, Error> {
        Err(Error::NoDevice)
    }

    fn create_work(&mut self, _callback: CallbackFn, _context: u64) -> Result<u64, Error> {
        Err(Error::NoDevice)
    }

    fn queue_work(&mut self, _handle: u64) -> bool {
        false
    }

    fn create_timer(&mut self, _callback: CallbackFn, _context: u64) -> Result<u64, Error> {
        Err(Error::NoDevice)
    }

    fn arm_timer(&mut self, _handle: u64, _delay_ns: u64) {}

    fn cancel_timer(&mut self, _handle: u64) -> bool {
        false
    }

    fn alloc_fence_context(&mut self) -> u64 {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    }

    fn create_fence(&mut self, _context: u64, _seqno: u64) -> Result<u64, Error> {
        FENCES.with(|fences| {
            let mut fences = fences.borrow_mut();
            let handle = FENCE_HANDLE_BASE + fences.len() as u64;
            fences.insert(handle, None);
            Ok(handle)
        })
    }

    fn signal_fence(&mut self, handle: u64, error: i32) {
        FENCES.with(|fences| {
            if let Some(state) = fences.borrow_mut().get_mut(&handle) {
                state.get_or_insert(error);
            }
        });
    }

    fn fence_signaled(&mut self, handle: u64) -> bool {
        matches!(fence_state(handle), Some(Some(_)))
    }

    fn create_buffer_object(&mut self, _drm: u64, _size: u64) -> Result<u64, Error> {
        Err(Error::NoDevice)
    }

    fn release_fn(&self) -> ReleaseFn {
        release_objects
    }
}

/// AtomCard double sharing its registers with the FakeBridge that made it.
struct SharedCard(Rc<RefCell<HashMap<u32, u32>>>);

impl AtomCard for SharedCard {
    fn reg_read(&mut self, dword: u32) -> Result<u32, Error> {
        Ok(*self.0.borrow().get(&dword).unwrap_or(&0))
    }

    fn reg_write(&mut self, dword: u32, value: u32) -> Result<(), Error> {
        self.0.borrow_mut().insert(dword, value);
        Ok(())
    }

    fn delay_us(&mut self, _microseconds: u32) {}

    fn sleep_ms(&mut self, _milliseconds: u32) {}

    fn now_ms(&mut self) -> u64 {
        0
    }
}

impl FakeBridge {
    fn with_image(fail_at: Option<ProbeStage>) -> FakeBridge {
        FakeBridge {
            fail_at,
            vram: Some(Vram::with_discovery(&reference_image())),
            facts_bar: LARGE_BAR,
            resize_fails: false,
            sources: HashMap::from([(VbiosSource::RomBar, atom_image::program().bytes)]),
            facts: VbiosFacts { removable: false, prefer_rom: true },
            copies: HashMap::new(),
            buffers: HashMap::new(),
            discovery_file: None,
            next_buffer: FIRST_BUFFER_HANDLE,
            card: posted_card(),
            registers: HashMap::new(),
            vcnfw_log: false,
            in_s3: false,
            sol_ticks: Vec::new(),
            pci_saved: 0,
            pci_restored: 0,
            hdp_posts: 0,
            tlb_ready: tlb_ready_dwords(),
            fills: Vec::new(),
            psp: model_with_host_pool(),
            gpu: gpu_model::GpuModel::new(&reference_map(), 0),
            smu: smu_model::SmuModel::new(&reference_map()),
            firmware: FakeFirmware::new(firmware_files::navi31_files()),
        }
    }

    /// Hands out a copy of one source's image under a fixed handle.
    fn fetch(&mut self, source: VbiosSource, handle: u64) -> Result<u64, Error> {
        let image = self.sources.get(&source).cloned().ok_or(Error::NoDevice)?;

        self.step(ProbeStage::VbiosLoaded, handle, format!("fetch {source:?}"))?;
        self.copies.insert(handle, image);

        Ok(handle)
    }

    fn without_vram() -> FakeBridge {
        FakeBridge { vram: None, ..FakeBridge::with_image(None) }
    }

    fn step(&self, stage: ProbeStage, handle: u64, label: String) -> Result<u64, Error> {
        if self.fail_at == Some(stage) {
            record(format!("fail {label}"));
            return Err(Error::OutOfMemory);
        }

        record(label);
        Ok(handle)
    }
}

impl ProbeBridge for FakeBridge {
    fn vcnfw_log(&self) -> bool {
        self.vcnfw_log
    }

    fn resuming_from_s3(&self) -> bool {
        self.in_s3
    }

    fn pci_save_state(&mut self) -> Result<(), Error> {
        self.pci_saved += 1;
        Ok(())
    }

    fn pci_restore_state(&mut self) {
        self.pci_restored += 1;
    }

    fn enable_device(&mut self) -> Result<u64, Error> {
        self.step(ProbeStage::PciEnabled, 1, "enable".to_string())
    }

    fn map_bar(&mut self, bar: u32, write_combined: bool) -> Result<u64, Error> {
        let (stage, handle) = match bar {
            REGISTER_BAR_INDEX => (ProbeStage::RegistersMapped, BAR_HANDLE),
            DOORBELL_BAR_INDEX => (ProbeStage::DoorbellsMapped, DOORBELL_HANDLE),
            _ => (ProbeStage::VramMapped, VRAM_HANDLE),
        };

        self.step(stage, handle, format!("map bar {bar}{}", if write_combined { " wc" } else { "" }))
    }

    fn vram_bar_facts(&mut self) -> Result<VramBarFacts, Error> {
        Ok(self.facts_bar)
    }

    fn resize_vram_bar(&mut self, size_index: u32) -> Result<(), Error> {
        record(format!("resize vram bar {size_index}"));

        if self.resize_fails {
            return Err(Error::NoDevice);
        }

        self.facts_bar.length = rebar_index_bytes(size_index);
        Ok(())
    }

    fn mmio_read32(&mut self, bar: u64, dword: u32) -> Result<u32, Error> {
        assert_eq!(bar, BAR_HANDLE);

        if !self.sol_ticks.is_empty() {
            let mut map = IpMap::new();
            parse(&reference_image(), &mut map).unwrap();
            if resolve(&map, slate_xtx::regs::mp0_13_0_0::MP0_SMN_C2PMSG_81, 0) == Ok(dword) {
                return Ok(self.sol_ticks.remove(0));
            }
        }

        if self.vram.is_some() {
            if let Some(value) = self.psp.read(dword) {
                return Ok(value);
            }
            if let Some(value) = self.smu.read(dword) {
                return Ok(value);
            }
        }

        // The MMHUB flush semaphore and ack always read ready, even after the driver
        // released them (a second flush, as a reset's re-init runs).
        if self.vram.is_some() && self.tlb_ready.contains(&dword) {
            return Ok(1);
        }

        if self.vram.is_some() {
            if let Some(value) = self.gpu.read(dword) {
                return Ok(value);
            }
        }

        match self.vram.as_mut() {
            Some(_) if self.tlb_ready.contains(&dword) => Ok(1),
            Some(_) if self.registers.contains_key(&dword) => Ok(self.registers[&dword]),
            Some(vram) => vram.read(dword),
            None => Ok(DEAD_REGISTER),
        }
    }

    fn doorbell_write(&mut self, bar: u64, index: u32, value: u64, _wide: bool) -> Result<(), Error> {
        assert_eq!(bar, DOORBELL_HANDLE);
        self.gpu.doorbell(&mut self.psp, index, value);
        Ok(())
    }

    fn set_bus_master(&mut self) -> Result<(), Error> {
        Ok(())
    }

    fn bar_start(&mut self, bar: u32) -> Result<u64, Error> {
        assert_eq!(bar, DOORBELL_BAR_INDEX);
        Ok(DOORBELL_BUS)
    }

    fn aspm_facts(&mut self) -> Result<AspmFacts, Error> {
        Ok(AspmFacts { link_enabled: true, ltr_path: true, cpu_intel: false, cpu_model: 0 })
    }

    fn mmio_fill64(&mut self, bar: u64, offset: u64, value: u64, count: u64) -> Result<(), Error> {
        assert_eq!(bar, VRAM_HANDLE);
        self.fills.push((offset, count));
        self.psp.fill64(offset, value, count);
        Ok(())
    }

    fn mmio_write_bytes(&mut self, bar: u64, offset: u64, source: &[u8]) -> Result<(), Error> {
        assert_eq!(bar, VRAM_HANDLE);
        self.psp.set(offset, source);
        Ok(())
    }

    fn mmio_read_bytes(&mut self, bar: u64, offset: u64, destination: &mut [u8]) -> Result<(), Error> {
        assert_eq!(bar, VRAM_HANDLE);
        destination.copy_from_slice(&self.psp.bytes(offset, destination.len()));
        Ok(())
    }

    fn mmio_write32(&mut self, bar: u64, dword: u32, value: u32) -> Result<(), Error> {
        assert_eq!(bar, BAR_HANDLE);

        use slate_xtx::ip::soc21::{KFD_MMIO_REMAP_HDP_MEM_FLUSH_CNTL, MMIO_REG_HOLE_OFFSET};
        if dword == (MMIO_REG_HOLE_OFFSET + KFD_MMIO_REMAP_HDP_MEM_FLUSH_CNTL) / 4 {
            self.hdp_posts += 1;
        }

        if self.vram.is_some() && self.psp.write(dword, value) {
            return Ok(());
        }

        if self.vram.is_some() && self.smu.write(dword, value, &mut self.psp) {
            return Ok(());
        }

        if self.vram.is_some() {
            self.gpu.write(dword, value);
        }

        match self.vram.as_mut() {
            Some(vram) => vram.write(dword, value).or_else(|_| {
                self.registers.insert(dword, value);
                Ok(())
            }),
            None => Ok(()),
        }
    }

    fn register_drm(&mut self, cookie: u64) -> Result<u64, Error> {
        self.step(ProbeStage::DrmRegistered, DRM_HANDLE, format!("drm {cookie}"))
    }

    fn pci_location(&mut self) -> Result<PciLocation, Error> {
        Ok(PciLocation { firmware_bus: 3, slot: 0, function: 0, vendor: 0, device: 0 })
    }

    fn fetch_vfct(&mut self) -> Result<u64, Error> {
        Err(Error::NoDevice)
    }

    fn fetch_rom(&mut self) -> Result<u64, Error> {
        self.fetch(VbiosSource::RomBar, VBIOS_HANDLE)
    }

    fn fetch_platform_rom(&mut self) -> Result<u64, Error> {
        self.fetch(VbiosSource::Platform, PLATFORM_HANDLE)
    }

    fn fetch_atrm(&mut self, _bytes: u64, _page: u32) -> Result<u64, Error> {
        self.fetch(VbiosSource::Atrm, ATRM_HANDLE)
    }

    fn vbios_facts(&mut self) -> Result<VbiosFacts, Error> {
        Ok(self.facts)
    }

    fn discovery_file_requested(&self) -> bool {
        self.discovery_file.is_some()
    }

    type Objects = FakeObjects;

    fn objects(&self) -> FakeObjects {
        FakeObjects {
            firmware: self.discovery_file.clone().unwrap_or_default(),
            psp_files: self.firmware.clone(),
            host: self.psp.host.as_ref().map(|(_, bytes)| bytes.clone()).unwrap_or_default(),
        }
    }

    fn buffer_mut(&mut self, handle: u64) -> &mut [u8] {
        self.copies.get_mut(&handle).unwrap()
    }

    fn alloc_buffer(&mut self, bytes: usize) -> Result<u64, Error> {
        // The VRAM shadow copy needs MM-window emulation this double lacks: decline it.
        if bytes == VRAM_SHADOW_BYTES {
            return Err(Error::OutOfMemory);
        }

        let stage = if self.buffers.is_empty() { ProbeStage::AtomScratch } else { ProbeStage::AtomWorkspace };
        if self.fail_at == Some(stage) {
            record("fail alloc".to_string());
            return Err(Error::OutOfMemory);
        }

        let handle = self.next_buffer;
        self.next_buffer += 1;
        self.buffers.insert(handle, vec![0; bytes / 4]);
        record(format!("alloc {handle}"));

        Ok(handle)
    }

    fn buffer(&self, handle: u64) -> &[u8] {
        &self.copies[&handle]
    }

    fn post_buffers(&mut self, vbios: u64, scratch: u64, workspace: u64) -> (&[u8], &mut [u32], &mut [u32]) {
        let [scratch, workspace] = self.buffers.get_disjoint_mut([&scratch, &workspace]);

        (&self.copies[&vbios], scratch.unwrap(), workspace.unwrap())
    }

    type Card = SharedCard;

    fn atom_card(&self, bar: u64) -> SharedCard {
        assert_eq!(bar, BAR_HANDLE);
        SharedCard(Rc::clone(&self.card))
    }

    fn release_fn(&self) -> ReleaseFn {
        release
    }
}

#[test]
fn identity_matches_only_navi31() {
    assert!(navi31().is_navi31());
    assert!(!phoenix().is_navi31());
}

#[test]
fn absent_map_is_refused() {
    assert_eq!(decide_claim(&navi31(), None), Claim::Refuse(Refusal::DiscoveryUnavailable));
}

#[test]
fn probe_with_dead_registers_unwinds_in_reverse() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();

    let result = run(&mut FakeBridge::without_vram(), navi31(), 7);

    assert_eq!(result.unwrap_err(), ProbeFailure::Refused(Refusal::DiscoveryUnreadable(ReadError::NoVramSize)));
    assert_eq!(
        take_events(),
        vec![
            "enable".to_string(),
            format!("map bar {REGISTER_BAR_INDEX}"),
            format!("release bar_mapping {BAR_HANDLE}"),
            "release pci_enable 1".to_string(),
        ]
    );
    assert_no_live_owners();
}

#[test]
fn probe_with_corrupt_discovery_refuses_and_unwinds() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut image = reference_image();
    let last = image.len() - 1;
    image[last] ^= 0xFF;

    let result =
        run(&mut FakeBridge { vram: Some(Vram::with_discovery(&image)), ..FakeBridge::with_image(None) }, navi31(), 1);

    assert_eq!(
        result.unwrap_err(),
        ProbeFailure::Refused(Refusal::InvalidDiscovery(DiscoveryError::BadBinaryChecksum))
    );
    assert_no_live_owners();
}

#[test]
fn probe_refuses_foreign_device_before_touching_it() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();

    let result = run(&mut FakeBridge::with_image(None), phoenix(), 1);

    assert_eq!(result.unwrap_err(), ProbeFailure::Refused(Refusal::ForeignPciId));
    assert!(take_events().is_empty());
}

#[test]
fn failure_at_each_stage_undoes_only_earlier_stages() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let stages = [
        ProbeStage::PciEnabled,
        ProbeStage::RegistersMapped,
        ProbeStage::VbiosLoaded,
        ProbeStage::AtomScratch,
        ProbeStage::AtomWorkspace,
        ProbeStage::DoorbellsMapped,
        ProbeStage::VramMapped,
        ProbeStage::DrmRegistered,
    ];

    for (position, failing) in stages.iter().enumerate() {
        take_events();

        let result = run(&mut FakeBridge::with_image(Some(*failing)), navi31(), 1);

        // A ROM BAR that cannot be read means no VBIOS at all, which refuses the card.
        let expected = match failing {
            ProbeStage::VbiosLoaded => ProbeFailure::Vbios(VbiosError::NotFound),
            stage => ProbeFailure::Bridge(*stage, Error::OutOfMemory),
        };
        assert_eq!(result.unwrap_err(), expected);
        // Once VRAM is mapped the GMC block has taken its dummy page and the host pool,
        // which go too.
        let gmc_memory = 2 * usize::from(*failing == ProbeStage::DrmRegistered);
        let releases = take_events().into_iter().filter(|event| event.starts_with("release")).count();
        assert_eq!(releases, position + gmc_memory, "failure at {failing:?}");
        assert_no_live_owners();
    }
}

#[test]
fn bound_device_keeps_its_ip_map_and_releases_in_reverse_once() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();

    let mut bound = run(&mut FakeBridge::with_image(None), navi31(), 3).unwrap();
    assert_eq!(live_count(OwnerKind::DrmDevice), 1);
    assert!(bound.ip_map.find(GC_HWID, 0).is_some());
    take_events();

    let mut bridge = FakeBridge::with_image(None);
    remove(&mut bridge, &mut bound);
    remove(&mut bridge, &mut bound);
    drop(bound);

    assert_eq!(
        take_events().into_iter().filter(|event| event.starts_with("release")).collect::<Vec<_>>(),
        vec![
            format!("release drm_device {DRM_HANDLE}"),
            format!("release dma_page {DMA_PAGE_HANDLE}"),
            format!("release dma_buffer {HOST_POOL_HANDLE}"),
            format!("release bar_mapping {VRAM_HANDLE}"),
            format!("release bar_mapping {DOORBELL_HANDLE}"),
            format!("release kernel_buffer {}", FIRST_BUFFER_HANDLE + 1),
            format!("release kernel_buffer {FIRST_BUFFER_HANDLE}"),
            format!("release kernel_buffer {VBIOS_HANDLE}"),
            format!("release bar_mapping {BAR_HANDLE}"),
            "release pci_enable 1".to_string(),
        ]
    );
    assert_no_live_owners();
}

#[test]
fn stages_out_of_order_are_rejected() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut objects = DeviceObjects::new();

    let drm = BridgeObject::adopt(OwnerKind::DrmDevice, 3, release);
    objects.record(ProbeStage::DrmRegistered, drm).unwrap();

    let pci = BridgeObject::adopt(OwnerKind::PciEnable, 1, release);
    assert_eq!(objects.record(ProbeStage::PciEnabled, pci), Err(Error::Busy));

    drop(objects);
    assert_no_live_owners();
}

#[test]
fn bound_device_maps_doorbells_and_write_combined_vram_without_resizing_a_large_bar() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();

    let bound = run(&mut FakeBridge::with_image(None), navi31(), 1).unwrap();
    let events = take_events();

    assert_eq!(bound.vram_size, (vram::REFERENCE_MEMSIZE_MIB as u64) << 20);
    assert_eq!(bound.vram_bar_resize, None);
    assert!(events.contains(&format!("map bar {DOORBELL_BAR_INDEX}")));
    assert!(events.contains(&"map bar 0 wc".to_string()));
    assert!(!events.iter().any(|event| event.starts_with("resize")));
}

#[test]
fn small_vram_bar_is_resized_before_it_is_mapped() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut bridge = FakeBridge::with_image(None);
    bridge.facts_bar = SMALL_BAR;

    let bound = run(&mut bridge, navi31(), 1).unwrap();
    let events = take_events();
    let resize = events.iter().position(|event| event.starts_with("resize")).unwrap();
    let map_vram = events.iter().position(|event| event == "map bar 0 wc").unwrap();

    // 24 GiB rounds up to 32 GiB, ReBAR size index 15.
    assert_eq!(bound.vram_bar_resize, Some((15, Ok(()))));
    assert!(resize < map_vram);
}

#[test]
fn unposted_card_runs_asic_init_and_keeps_workspace_until_remove() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut bridge = FakeBridge::with_image(None);
    bridge.card = Rc::new(RefCell::new(HashMap::new()));
    let map = {
        let mut buffer = vec![0u8; DISCOVERY_TMR_SIZE];
        let mut slot = Box::new(ProbedDevice::empty());
        let mut probe_bridge = FakeBridge::with_image(None);
        probe(&mut probe_bridge, navi31(), 1, &mut buffer, &mut slot).unwrap();
        slot.ip_map.clone()
    };
    let psp = slate_xtx::regs::resolve(&map, MP0_SMN_C2PMSG_35, 0).unwrap();
    bridge.card.borrow_mut().insert(psp, PSP_BOOTLOADER_READY);
    take_events();

    let bound = run(&mut bridge, navi31(), 1).unwrap();
    let events = take_events();

    assert!(bound.posted);
    assert_eq!(bridge.card.borrow()[&(REG_HELPER as u32)], HELPER_VALUE);
    let workspace = FIRST_BUFFER_HANDLE + 1;
    assert!(!events.contains(&format!("release kernel_buffer {workspace}")));
    assert_no_live_owners_except_bound(&bound);
    drop(bound);
    assert!(take_events().contains(&format!("release kernel_buffer {workspace}")));
    assert_no_live_owners();
}

#[test]
fn unposted_card_with_silent_psp_is_refused_and_unwound() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut bridge = FakeBridge::with_image(None);
    bridge.card = Rc::new(RefCell::new(HashMap::new()));

    let result = run(&mut bridge, navi31(), 1);

    assert_eq!(result.unwrap_err(), ProbeFailure::Post(PostError::PspBootloaderTimeout));
    assert_no_live_owners();
}

/// A bound device holds its firmware buffers until remove.
fn assert_no_live_owners_except_bound(bound: &ProbedDevice) {
    assert!(bound.is_bound());
    assert_eq!(live_count(OwnerKind::KernelBuffer), 3, "VBIOS copy, ATOM scratch and workspace");
}

fn bound_source(bridge: &mut FakeBridge) -> VbiosSource {
    run(bridge, navi31(), 1).unwrap().vbios.unwrap().source
}

#[test]
fn vbios_sources_follow_the_upstream_dgpu_order() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let image = atom_image::program().bytes;

    let mut atrm_first = FakeBridge::with_image(None);
    atrm_first.sources.insert(VbiosSource::Atrm, image.clone());
    assert_eq!(bound_source(&mut atrm_first), VbiosSource::Atrm);

    let mut removable = FakeBridge::with_image(None);
    removable.sources.insert(VbiosSource::Atrm, image.clone());
    removable.facts.removable = true;
    assert_eq!(bound_source(&mut removable), VbiosSource::RomBar, "ATRM is for on-board devices only");

    let mut platform_first = FakeBridge::with_image(None);
    platform_first.sources.insert(VbiosSource::Platform, image.clone());
    platform_first.facts.prefer_rom = false;
    assert_eq!(bound_source(&mut platform_first), VbiosSource::Platform);

    let mut rom_first = FakeBridge::with_image(None);
    rom_first.sources.insert(VbiosSource::Platform, image);
    assert_eq!(bound_source(&mut rom_first), VbiosSource::RomBar);
    assert_no_live_owners();
}

#[test]
fn invalid_copies_are_freed_and_the_next_source_is_tried() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut bridge = FakeBridge::with_image(None);
    bridge.sources.insert(VbiosSource::Atrm, vec![0u8; 4096]);

    assert_eq!(bound_source(&mut bridge), VbiosSource::RomBar);
    assert!(take_events().contains(&format!("release kernel_buffer {ATRM_HANDLE}")));
    assert_no_live_owners();
}

#[test]
fn no_vbios_anywhere_refuses_the_card() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut bridge = FakeBridge::with_image(None);
    bridge.sources.clear();

    assert_eq!(run(&mut bridge, navi31(), 1).unwrap_err(), ProbeFailure::Vbios(VbiosError::NotFound));
    assert_no_live_owners();
}

#[test]
fn discovery_file_parameter_replaces_the_vram_table() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut bridge = FakeBridge::with_image(None);
    bridge.vram = Some(Vram::with_discovery(&[]));
    bridge.discovery_file = Some(reference_image());

    let bound = run(&mut bridge, navi31(), 1).unwrap();

    assert!(bound.ip_map.find(GC_HWID, 0).is_some());
    let events = take_events();
    assert!(events.contains(&"request firmware".to_string()));
    assert!(events.contains(&format!("release firmware {FIRMWARE_HANDLE}")), "the image is released after copying");
}

#[test]
fn missing_discovery_file_refuses_the_card() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut bridge = FakeBridge::with_image(None);
    bridge.discovery_file = Some(Vec::new());

    let failure = run(&mut bridge, navi31(), 1).unwrap_err();

    assert_eq!(
        failure,
        ProbeFailure::Refused(Refusal::DiscoveryUnreadable(DiscoveryReadError::FirmwareMissing(Error::NoDevice)))
    );
    assert_no_live_owners();
}

#[test]
fn bound_device_reports_visible_vram_and_gc_status() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut bridge = FakeBridge::with_image(None);
    bridge.facts_bar = SMALL_BAR;
    bridge.resize_fails = true;

    let bound = run(&mut bridge, navi31(), 1).unwrap();

    assert_eq!(bound.visible_vram_size, SMALL_BAR.length, "with ReBAR off, visible VRAM equals the BAR");
    assert_eq!(bound.grbm_status, 0);
}

#[test]
fn probe_brings_up_common_gmc_and_psp_and_remove_takes_them_down() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();

    let mut bridge = FakeBridge::with_image(None);
    let mut buffer = vec![0u8; DISCOVERY_TMR_SIZE];
    let mut bound = Box::new(ProbedDevice::empty());
    probe(&mut bridge, navi31(), 1, &mut buffer, &mut bound).unwrap();

    // All three blocks finished every init step, and the GART was pointed at the dummy page.
    assert!(bound.ip_status[..3]
        .iter()
        .all(|status| status.valid && status.sw && status.hw && status.late_initialized));
    assert_eq!(bound.gmc.dummy_page, DUMMY_PAGE_BUS);
    assert!(bridge.fills.contains(&(bound.gmc.gart_table, bound.gmc.layout.gart_pages())));
    assert_eq!(live_count(OwnerKind::DmaPage), 1);

    // PSP took its ranges below GMC's, loaded every engine ucode and set up the TMR.
    let psp = bound.psp.buffers.unwrap();
    assert!(psp.fw_pri < bound.gmc.mem_scratch);
    assert!(bound.psp.loaded.iter().flatten().count() >= 29);
    assert!(bound.psp.tmr.is_some());
    assert_eq!(live_count(OwnerKind::Firmware), 13);

    remove(&mut bridge, &mut bound);

    assert!(bound.ip_status.iter().all(|status| !status.hw && !status.sw));
    assert_no_live_owners();
}

#[test]
fn probe_brings_up_ih_gfx_sdma_and_mes_and_every_ring_passes_its_tests() {
    use slate_xtx::submit::state::{NUM_RINGS, RING_COMPUTE0, RING_GFX0, RING_KIQ, RING_MES, RING_SDMA0};

    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();

    let mut bridge = FakeBridge::with_image(None);
    let mut buffer = vec![0u8; DISCOVERY_TMR_SIZE];
    let mut bound = Box::new(ProbedDevice::empty());
    probe(&mut bridge, navi31(), 1, &mut buffer, &mut bound).unwrap();

    // COMMON, GMC, IH, PSP, GFX, SDMA and MES all finished every step.
    assert!(bound.ip_status[..7]
        .iter()
        .all(|status| status.valid && status.sw && status.hw && status.late_initialized));

    // Every ring but the KIQ (MES owns it) passed its ring and IB tests.
    let s = &bound.submit;
    for id in 0..NUM_RINGS {
        assert_eq!(s.is_ready(id), id != RING_KIQ, "ring {id}");
    }
    assert!(s.accel_working);
    assert!(s.mes.sched_ready && s.mes.enable_legacy_queue_map);
    assert_eq!(s.mes.sched_version, gpu_model::MES_SCHED_VERSION);

    // Every API frame is followed by the status query that fences it. MES got its
    // resources, then mapped the eight compute queues and the gfx queue.
    let frames: Vec<u32> = bridge.gpu.mes_frames.iter().step_by(2).copied().collect();
    assert!(bridge.gpu.mes_frames.iter().skip(1).step_by(2).all(|opcode| *opcode == 11));
    assert_eq!(&frames[..3], &[0, 19, 11]);
    assert_eq!(frames.iter().filter(|opcode| **opcode == 2).count(), 9);

    // Each IB test fenced with an interrupt that reached the IH ring.
    let ib_fences = [RING_GFX0, RING_COMPUTE0, RING_SDMA0, RING_SDMA0 + 1];
    for id in ib_fences {
        assert!(bound.submit.ring(id).unwrap().fence.sync_seq() >= 1, "ring {id}");
    }
    assert!(bridge.gpu.interrupts >= 11);
    assert_ne!(bound.submit.ring(RING_MES).unwrap().fence.sync_seq(), 0);
    assert!(bound.gfx.config.active_cu_number > 0);

    // Servicing the IH ring routes every EOP and trap to its ring's fence driver.
    let handled = service_interrupts(&mut bridge, &mut bound).unwrap();
    assert_eq!(handled, bridge.gpu.interrupts);
    assert!(bound.irq_stats.fences >= 4);
    assert_eq!(bound.irq_stats.unhandled, 0);
    for id in ib_fences {
        let fence = &bound.submit.ring(id).unwrap().fence;
        assert_eq!(fence.last_seq(), fence.sync_seq(), "ring {id}");
    }
    assert_eq!(service_interrupts(&mut bridge, &mut bound).unwrap(), 0);

    remove(&mut bridge, &mut bound);
    assert!(bound.ip_status.iter().all(|status| !status.hw && !status.sw));
    assert_no_live_owners();
}

#[allow(clippy::too_many_arguments)]
/// One submit through plan_submit and push_submit, as the kernel's CS ioctl runs them
/// under the device lock. ibs and deps are the parsed chunks; foreign holds syncobj fences.
fn submit_cs(
    bridge: &mut FakeBridge,
    bound: &mut ProbedDevice,
    caller: &slate_xtx::submit::ctx::Caller,
    ctx_id: u32,
    ibs: &[slate_xtx::submit::cs::CsIb],
    deps: &[slate_xtx::submit::cs::CsDep],
    foreign: Vec<Option<slate_xtx::submit::sched::Dependency>>,
    prepared: &slate_xtx::submit::cs::Prepared,
) -> Result<slate_xtx::submit::cs::Submitted, Error> {
    use slate_xtx::device::probe::with_submission;
    use slate_xtx::submit::cs::{self, CsBuffers, CsParsed, Plan};

    let mut ib_buf = ibs.to_vec();
    let mut dep_buf = deps.to_vec();
    let mut post = vec![slate_xtx::submit::sync::PostDep::default(); 4];
    let num_foreign = foreign.len();
    let mut foreign = foreign;
    let parsed = CsParsed { ctx_id, num_ibs: ibs.len(), num_deps: deps.len(), num_foreign, ..CsParsed::default() };
    let mut bufs =
        CsBuffers { ibs: &mut ib_buf, deps: &mut dep_buf, post: &mut post, foreign: &mut foreign, staged: &mut [] };
    let mut plan = Box::new(Plan::default());

    with_submission(bridge, bound, |hw, s, sched, contexts, objects| {
        cs::plan_submit(sched, contexts, objects, caller, &parsed, &bufs, prepared, &mut plan)?;
        let mut published = Vec::new();
        let submitted = cs::push_submit_with_fences(
            sched, contexts, s, hw, objects, caller, &parsed, &mut bufs, prepared, &plan,
            &mut |_, fence, usage| {
                published.push((fence, usage));
                Ok(())
            },
        )?;
        use slate_xtx::memory::fences::Usage;
        for (member, last) in submitted.members.iter().enumerate() {
            if let Some(fence) = last.as_ref().and_then(|f| sched.dma_fence(f)) {
                let usage = if member == plan.leader { Usage::Write } else { Usage::Read };
                assert!(published.contains(&(fence, usage)));
            }
        }
        assert_eq!(published.last().map(|(_, usage)| *usage), Some(Usage::Write));
        Ok(submitted)
    })?
}

#[test]
fn shared_buffer_wait_pipelines_behind_a_producer_on_the_same_hardware_ring() {
    use slate_xtx::device::probe::{service_jobs, with_submission};
    use slate_xtx::ip::pm4::{packet3, WAIT_REG_MEM};
    use slate_xtx::owners::BridgeObject;
    use slate_xtx::submit::cs::{CsIb, Prepared};
    use slate_xtx::submit::ctx::{Caller, HW_IP_COMPUTE, HW_IP_GFX, PRIORITY_NORMAL};
    use slate_xtx::submit::sched::{Dependency, VmBinding};
    use slate_xtx::submit::state::RING_GFX0;

    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut bridge = FakeBridge::with_image(None);
    let (mut bound, ib) = recovery_device(&mut bridge);
    let caller = Caller { file: 1, may_raise_priority: false };
    let ctx = bound.contexts.alloc(&caller, PRIORITY_NORMAL).unwrap();
    let other_ctx = bound.contexts.alloc(&caller, PRIORITY_NORMAL).unwrap();
    let gfx = CsIb { flags: 0, va: ib, bytes: 20, engine: (HW_IP_GFX, 0, 0) };
    let compute = CsIb { engine: (HW_IP_COMPUTE, 0, 0), ..gfx };
    let prepared = Prepared { vm: VmBinding { vm_id: 2, pd_address: 0x1000, generation: 1 }, ..Prepared::default() };

    for (target, inputs, explicit, pipeline) in [
        (ctx, &[gfx][..], false, true),
        (ctx, &[gfx][..], true, false),
        (other_ctx, &[gfx][..], false, true),
        (ctx, &[compute][..], false, false),
        (ctx, &[gfx, compute][..], false, false),
    ] {
        let first = submit_cs(&mut bridge, &mut bound, &caller, ctx, &[gfx], &[], vec![], &prepared).unwrap();
        let fence = BridgeObject::adopt(OwnerKind::FenceReference, first.leader_dma.unwrap(), release_objects);
        let dep = if explicit {
            Dependency::Foreign { fence, watch: None }
        } else {
            Dependency::Reservation { fence, watch: None }
        };
        let ring = bound.submit.ring(RING_GFX0).unwrap();
        let (start, prior_seq) = (ring.wptr, ring.fence.sync_seq());
        let next = submit_cs(&mut bridge, &mut bound, &caller, target, inputs, &[], vec![Some(dep)], &prepared).unwrap();
        assert!(!bound.sched.is_signaled(&first.leader.unwrap()));
        for member in next.members.iter().flatten() {
            assert_eq!(bound.sched.is_scheduled(member), pipeline);
        }
        if pipeline {
            with_submission(&mut bridge, &mut bound, |hw, s, _, _, _| {
                let ring = s.ring(RING_GFX0).unwrap();
                let word = |hw: &mut _, i: u64| {
                    let at = ring.vram_offset + ((start + i) & u64::from(ring.buf_mask)) * 4;
                    slate_xtx::submit::read_vram32(hw, at).unwrap()
                };
                assert_eq!(word(hw, 0), packet3(WAIT_REG_MEM, 5));
                assert_eq!(word(hw, 2), ring.fence.gpu_address() as u32);
                assert_eq!(word(hw, 4), prior_seq);
            }).unwrap();
        }
        for _ in 0..4 {
            service_jobs(&mut bridge, &mut bound, &mut |_| {}).unwrap();
        }
        assert!(next.members.iter().flatten().all(|f| bound.sched.is_signaled(f)));
    }
    remove(&mut bridge, &mut bound);
}

#[test]
fn cs_jobs_run_on_the_model_in_dependency_order_and_signal_their_fences() {
    use slate_xtx::device::probe::{service_jobs, with_submission};
    use slate_xtx::ip::pm4::{packet3, write_data_dst_sel, WRITE_DATA};
    use slate_xtx::owners::BridgeObject;
    use slate_xtx::submit::cs::{CsDep, CsIb, Prepared};
    use slate_xtx::submit::ctx::{Caller, HW_IP_COMPUTE, HW_IP_GFX, PRIORITY_NORMAL};
    use slate_xtx::submit::ib::write_ib;
    use slate_xtx::submit::sched::{Dependency, VmBinding};
    use slate_xtx::submit::{read_vram32, write_vram32};

    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();

    let mut bridge = FakeBridge::with_image(None);
    let mut buffer = vec![0u8; DISCOVERY_TMR_SIZE];
    let mut bound = Box::new(ProbedDevice::empty());
    probe(&mut bridge, navi31(), 1, &mut buffer, &mut bound).unwrap();
    assert!(bound.submit.accel_working);

    // An IB that stores a marker in one writeback slot, and a slot for the user fence.
    const MARKER: u32 = 0x5EED_F00D;
    let (ib, marker_vram, fence_vram, fence_gpu) = with_submission(&mut bridge, &mut bound, |hw, s, _, _, _| {
        let (marker, fence) = (s.wb.get().unwrap(), s.wb.get().unwrap());
        let target = s.wb.gpu_address(marker);
        let words = [packet3(WRITE_DATA, 3), write_data_dst_sel(5), target as u32, (target >> 32) as u32, MARKER];
        let ib = s.alloc_ib(words.len() as u32).unwrap();
        write_ib(hw, &ib, &words).unwrap();
        write_vram32(hw, s.wb.vram_offset(marker), 0).unwrap();
        (ib.gpu, s.wb.vram_offset(marker), s.wb.vram_offset(fence), s.wb.gpu_address(fence))
    })
    .unwrap();

    let caller = Caller { file: 1, may_raise_priority: false };
    let ctx = bound.contexts.alloc(&caller, PRIORITY_NORMAL).unwrap();
    let gfx_ib = CsIb { flags: 0, va: ib, bytes: 20, engine: (HW_IP_GFX, 0, 0) };
    let compute_ib = CsIb { engine: (HW_IP_COMPUTE, 0, 1), ..gfx_ib };
    let vm = VmBinding { vm_id: 2, pd_address: 0x1000, generation: 1 };
    let prepared = Prepared { uf_address: Some(fence_gpu), vm, ..Prepared::default() };

    // A gfx job, then a compute job that depends on it, pushed before any service.
    let first = submit_cs(&mut bridge, &mut bound, &caller, ctx, &[gfx_ib], &[], vec![], &prepared).unwrap();
    let first_fence = first.leader.unwrap();
    let dep = CsDep { ctx, engine: (HW_IP_GFX, 0, 0), seq: first_fence.seqno(), scheduled: false };
    let second = submit_cs(&mut bridge, &mut bound, &caller, ctx, &[compute_ib], &[dep], vec![], &prepared).unwrap();
    let second_fence = second.leader.unwrap();
    assert!(!bound.sched.is_signaled(&first_fence) && !bound.sched.is_signaled(&second_fence));
    assert_eq!(bound.sched.queued(slate_xtx::submit::sched::Scheduler::fence_entity(&second_fence).unwrap()), 1);

    // The model ran the gfx job at once; service retires it and starts the compute job.
    assert_eq!(service_jobs(&mut bridge, &mut bound, &mut |_| {}).unwrap(), 1);
    assert!(bound.sched.is_signaled(&first_fence) && !bound.sched.is_signaled(&second_fence));
    assert_eq!(fence_state(first.leader_dma.unwrap()), Some(Some(0)));
    assert_eq!(service_jobs(&mut bridge, &mut bound, &mut |_| {}).unwrap(), 1);
    assert!(bound.sched.is_signaled(&second_fence));

    let (marker, user_fence) = with_submission(&mut bridge, &mut bound, |hw, _, _, _, _| {
        (read_vram32(hw, marker_vram).unwrap(), read_vram32(hw, fence_vram).unwrap())
    })
    .unwrap();
    assert_eq!(marker, MARKER);
    assert_eq!(user_fence as u64, second_fence.seqno(), "user fence holds the last submit's sequence");

    // A gang of gfx and compute: compute (the last IB) leads and runs after gfx started.
    let gang = submit_cs(&mut bridge, &mut bound, &caller, ctx, &[gfx_ib, compute_ib], &[], vec![], &prepared).unwrap();
    assert!(gang.members.iter().flatten().count() == 2);
    // A different ring can fetch its IB before the first ring performs its VM flush.
    let active: Vec<_> = (0..slate_xtx::submit::state::NUM_RINGS)
        .filter_map(|ring| bound.sched.oldest_inflight(&bound.submit, ring))
        .map(|job| bound.sched.job_vmid(job.slot))
        .collect();
    assert_eq!(active.len(), 2);
    assert_ne!(active[0], active[1], "independent rings must not race an unfinished VM flush");
    for _ in 0..3 {
        service_jobs(&mut bridge, &mut bound, &mut |_| {}).unwrap();
    }
    assert!(gang.members.iter().flatten().all(|fence| bound.sched.is_signaled(fence)));

    // A paused graphics ring must not stall compute or lose its queued work.
    let gfx = slate_xtx::submit::state::RING_GFX0;
    bound.sched.pause_ring(gfx);
    let paused = submit_cs(&mut bridge, &mut bound, &caller, ctx, &[gfx_ib], &[], vec![], &prepared).unwrap();
    let other = submit_cs(&mut bridge, &mut bound, &caller, ctx, &[compute_ib], &[], vec![], &prepared).unwrap();
    service_jobs(&mut bridge, &mut bound, &mut |_| {}).unwrap();
    assert!(bound.sched.is_signaled(&other.leader.unwrap()));
    assert!(!bound.sched.is_scheduled(&paused.leader.unwrap()));
    bound.sched.resume_ring(gfx);
    service_jobs(&mut bridge, &mut bound, &mut |_| {}).unwrap();
    service_jobs(&mut bridge, &mut bound, &mut |_| {}).unwrap();
    assert!(bound.sched.is_signaled(&paused.leader.unwrap()));

    // A job waiting on a foreign fence stays queued; freeing its context cancels it.
    let mut objects = bridge.objects();
    let foreign_handle = objects.create_fence(0, 1).unwrap();
    let foreign = Dependency::Foreign {
        fence: BridgeObject::adopt(OwnerKind::Fence, foreign_handle, release_objects),
        watch: None,
    };
    let blocked =
        submit_cs(&mut bridge, &mut bound, &caller, ctx, &[gfx_ib], &[], vec![Some(foreign)], &prepared).unwrap();
    service_jobs(&mut bridge, &mut bound, &mut |_| {}).unwrap();
    assert!(!bound.sched.is_signaled(&blocked.leader.unwrap()));

    let mut finished = Vec::new();
    let device = &mut *bound;
    device.contexts.free(&mut device.sched, &mut objects, 1, ctx, &mut |done| finished.push(done)).unwrap();
    assert_eq!(finished.len(), 1);
    assert_eq!(finished[0].error, Some(Error::Canceled));
    assert_eq!(fence_state(blocked.leader_dma.unwrap()), Some(Some(Error::Canceled.to_errno())));
    assert_eq!(bound.contexts.contexts_in_use(), 0);

    // Reopening the same file slot can recycle the root and update sequence.
    // The first job then needs both a VM flush fence and the normal job fence.
    bound.contexts.close_file(&mut bound.sched, &mut objects, caller.file, &mut |_| {});
    let ctx = bound.contexts.alloc(&caller, PRIORITY_NORMAL).unwrap();
    let before = bound.submit.ring(gfx).unwrap().fence.sync_seq();
    submit_cs(&mut bridge, &mut bound, &caller, ctx, &[gfx_ib], &[], vec![], &prepared).unwrap();
    assert_eq!(bound.submit.ring(gfx).unwrap().fence.sync_seq(), before + 2);
    service_jobs(&mut bridge, &mut bound, &mut |_| {}).unwrap();
    submit_cs(&mut bridge, &mut bound, &caller, ctx, &[gfx_ib], &[], vec![], &prepared).unwrap();
    assert_eq!(bound.submit.ring(gfx).unwrap().fence.sync_seq(), before + 3);
    service_jobs(&mut bridge, &mut bound, &mut |_| {}).unwrap();
    bound.contexts.close_file(&mut bound.sched, &mut objects, caller.file, &mut |_| {});

    // Remove fails whatever is still queued with ENODEV and leaves no owner behind.
    let ctx = bound.contexts.alloc(&caller, PRIORITY_NORMAL).unwrap();
    let foreign_handle = objects.create_fence(0, 2).unwrap();
    let foreign = Dependency::Foreign {
        fence: BridgeObject::adopt(OwnerKind::Fence, foreign_handle, release_objects),
        watch: None,
    };
    let pending =
        submit_cs(&mut bridge, &mut bound, &caller, ctx, &[gfx_ib], &[], vec![Some(foreign)], &prepared).unwrap();
    remove(&mut bridge, &mut bound);
    assert_eq!(fence_state(pending.leader_dma.unwrap()), Some(Some(Error::NoDevice.to_errno())));
    assert_no_live_owners();
}

#[test]
fn sixty_four_clients_share_the_rings_round_robin_without_lost_fences() {
    use slate_xtx::device::probe::{service_jobs, with_submission};
    use slate_xtx::ip::pm4::{packet3, write_data_dst_sel, WRITE_DATA};
    use slate_xtx::ip::sdma6;
    use slate_xtx::submit::cs::{CsIb, Prepared};
    use slate_xtx::submit::ctx::{Caller, HW_IP_COMPUTE, HW_IP_DMA, HW_IP_GFX, PRIORITY_NORMAL};
    use slate_xtx::submit::ib::write_ib;
    use slate_xtx::submit::sched::Scheduler;

    const CLIENTS: u32 = 64;
    const JOBS: usize = 3;

    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut bridge = FakeBridge::with_image(None);
    let mut buffer = vec![0u8; DISCOVERY_TMR_SIZE];
    let mut bound = Box::new(ProbedDevice::empty());
    probe(&mut bridge, navi31(), 1, &mut buffer, &mut bound).unwrap();

    // One PM4 IB and one SDMA IB, each writing a scratch writeback slot.
    let (pm4_ib, sdma_ib) = with_submission(&mut bridge, &mut bound, |hw, s, _, _, _| {
        let slot = s.wb.get().unwrap();
        let target = s.wb.gpu_address(slot);
        let words = [packet3(WRITE_DATA, 3), write_data_dst_sel(5), target as u32, (target >> 32) as u32, 1];
        let pm4 = s.alloc_ib(words.len() as u32).unwrap();
        write_ib(hw, &pm4, &words).unwrap();
        let mut sdma_words = [0u32; 8];
        let length = sdma6::write_linear(&mut sdma_words, target, 2);
        let length = sdma6::pad_ib(&mut sdma_words, length);
        let sdma = s.alloc_ib(length as u32).unwrap();
        write_ib(hw, &sdma, &sdma_words[..length]).unwrap();
        ((pm4.gpu, 20), (sdma.gpu, length as u32 * 4))
    })
    .unwrap();

    let prepared = Prepared::default();
    let mut fences = Vec::new();
    let mut owner = HashMap::new();
    for client in 0..CLIENTS {
        let caller = Caller { file: client + 1, may_raise_priority: false };
        let ctx = bound.contexts.alloc(&caller, PRIORITY_NORMAL).unwrap();
        let ib = match client % 3 {
            0 => CsIb { flags: 0, va: pm4_ib.0, bytes: pm4_ib.1, engine: (HW_IP_GFX, 0, 0) },
            1 => CsIb { flags: 0, va: pm4_ib.0, bytes: pm4_ib.1, engine: (HW_IP_COMPUTE, 0, client % 4) },
            _ => CsIb { flags: 0, va: sdma_ib.0, bytes: sdma_ib.1, engine: (HW_IP_DMA, 0, client % 2) },
        };
        for _ in 0..JOBS {
            let submitted = submit_cs(&mut bridge, &mut bound, &caller, ctx, &[ib], &[], vec![], &prepared).unwrap();
            let fence = submitted.leader.unwrap();
            owner.insert(Scheduler::fence_entity(&fence).unwrap(), client);
            fences.push(fence);
        }
    }

    // Jobs that started while later clients were still submitting are not scheduling
    // decisions among queued work; count them per entity and leave them out.
    let started: HashMap<usize, usize> =
        owner.keys().map(|entity| (*entity, JOBS - bound.sched.queued(*entity))).collect();
    let mut retired_per_entity: HashMap<usize, usize> = HashMap::new();

    // Service until every job retired, recording which client finished on each ring.
    let mut order: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut total = 0;
    for _ in 0..(CLIENTS as usize * JOBS) {
        let mut retired = Vec::new();
        service_jobs(&mut bridge, &mut bound, &mut |done| retired.push(done)).unwrap();
        for done in retired {
            assert_eq!(done.error, None);
            let entity = Scheduler::fence_entity(&done.fence).unwrap();
            let ring = bound.sched.entity_ring(entity).unwrap();
            let count = retired_per_entity.entry(entity).or_default();
            *count += 1;
            total += 1;
            if *count > started[&entity] {
                order.entry(ring).or_default().push(owner[&entity]);
            }
        }
        if fences.iter().all(|fence| bound.sched.is_signaled(fence)) {
            break;
        }
    }

    assert!(fences.iter().all(|fence| bound.sched.is_signaled(fence)), "every fence signalled");
    assert_eq!(total, CLIENTS as usize * JOBS);
    assert_eq!(bound.sched.jobs_in_use(), 0);

    // Round robin over queued work: on every ring, each waiting client gets a job done
    // before any client gets a second, so no client starves behind another's queue.
    for (ring, clients) in &order {
        let distinct: std::collections::HashSet<u32> = clients.iter().copied().collect();
        let firsts: std::collections::HashSet<u32> = clients[..distinct.len()].iter().copied().collect();
        assert_eq!(firsts.len(), distinct.len(), "ring {ring} served a client twice before serving all");
    }

    remove(&mut bridge, &mut bound);
    assert_no_live_owners();
}

#[test]
fn copy_engine_copies_and_fills_through_sdma_kernel_jobs() {
    use slate_xtx::device::probe::{service_jobs, with_submission};
    use slate_xtx::submit::copy::{engine_ready, submit_engine, EngineOp};
    use slate_xtx::submit::{read_vram32, write_vram32};

    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut bridge = FakeBridge::with_image(None);
    let mut buffer = vec![0u8; DISCOVERY_TMR_SIZE];
    let mut bound = Box::new(ProbedDevice::empty());
    probe(&mut bridge, navi31(), 1, &mut buffer, &mut bound).unwrap();
    assert!(engine_ready(&bound.submit));

    // Two writeback slots: fill the first, then copy it to the second.
    const PATTERN: u32 = 0xA5A5_5A5A;
    let (fill, copy) = with_submission(&mut bridge, &mut bound, |hw, s, sched, _, objects| {
        let (a, b) = (s.wb.get().unwrap(), s.wb.get().unwrap());
        let (a_vram, b_vram, a_gpu, b_gpu) =
            (s.wb.vram_offset(a), s.wb.vram_offset(b), s.wb.gpu_address(a), s.wb.gpu_address(b));
        write_vram32(hw, a_vram, 0).unwrap();
        write_vram32(hw, b_vram, 0).unwrap();
        let fill =
            submit_engine(sched, s, hw, objects, EngineOp::Fill { destination: a_gpu, value: PATTERN }, 8).unwrap();
        let copy =
            submit_engine(sched, s, hw, objects, EngineOp::Copy { source: a_gpu, destination: b_gpu }, 8).unwrap();
        assert_eq!(
            submit_engine(sched, s, hw, objects, EngineOp::Fill { destination: a_gpu, value: 0 }, 0),
            Err(Error::InvalidArgument)
        );
        ((fill, a_vram), (copy, b_vram))
    })
    .unwrap();

    for _ in 0..4 {
        service_jobs(&mut bridge, &mut bound, &mut |_| {}).unwrap();
    }
    assert!(bound.sched.is_signaled(&fill.0) && bound.sched.is_signaled(&copy.0));
    assert_eq!(copy.0.seqno(), fill.0.seqno() + 1, "kernel jobs on SDMA0 keep their order");

    let (filled, copied) = with_submission(&mut bridge, &mut bound, |hw, s, _, _, _| {
        let _probe = s.alloc_ib(8).unwrap();
        assert_eq!(s.ib_pool.in_use(), 1, "the pool reclaimed both IBs after their fences");
        (read_vram32(hw, fill.1).unwrap(), read_vram32(hw, copy.1).unwrap())
    })
    .unwrap();
    assert_eq!((filled, copied), (PATTERN, PATTERN));

    remove(&mut bridge, &mut bound);
    assert_no_live_owners();
}

/// A bound device on the model with an IB that stores a marker, for the recovery cases.
fn recovery_device(bridge: &mut FakeBridge) -> (Box<ProbedDevice>, u64) {
    use slate_xtx::device::probe::with_submission;
    use slate_xtx::ip::pm4::{packet3, write_data_dst_sel, WRITE_DATA};
    use slate_xtx::submit::ib::write_ib;

    let mut buffer = vec![0u8; DISCOVERY_TMR_SIZE];
    let mut bound = Box::new(ProbedDevice::empty());
    probe(bridge, navi31(), 1, &mut buffer, &mut bound).unwrap();
    assert!(bound.submit.accel_working);

    let ib = with_submission(bridge, &mut bound, |hw, s, _, _, _| {
        let marker = s.wb.get().unwrap();
        let target = s.wb.gpu_address(marker);
        let words = [packet3(WRITE_DATA, 3), write_data_dst_sel(5), target as u32, (target >> 32) as u32, 1];
        let ib = s.alloc_ib(words.len() as u32).unwrap();
        write_ib(hw, &ib, &words).unwrap();
        ib.gpu
    })
    .unwrap();
    (bound, ib)
}

#[test]
fn full_reset_halt_realign_and_reinit_bring_every_ring_back_on_the_model() {
    use slate_xtx::device::probe::{recovery_parts, service_jobs, with_submission};
    use slate_xtx::ip::mes11;
    use slate_xtx::submit::cs::{CsIb, Prepared};
    use slate_xtx::submit::ctx::{Caller, HW_IP_GFX, PRIORITY_NORMAL};
    use slate_xtx::submit::state::{NUM_RINGS, RING_KIQ, RING_MES};

    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut bridge = FakeBridge::with_image(None);
    let (mut bound, ib) = recovery_device(&mut bridge);

    // A stuck gfx job, and an MES frame whose fence never comes back (CVE-2026-89812).
    bridge.gpu.hung.insert(bound.submit.gfx[0].place.doorbell_index.unwrap());
    let client = Caller { file: 1, may_raise_priority: false };
    let ctx = bound.contexts.alloc(&client, PRIORITY_NORMAL).unwrap();
    let gfx_ib = CsIb { flags: 0, va: ib, bytes: 20, engine: (HW_IP_GFX, 0, 0) };
    let stuck = submit_cs(&mut bridge, &mut bound, &client, ctx, &[gfx_ib], &[], vec![], &Prepared::default()).unwrap();
    service_jobs(&mut bridge, &mut bound, &mut |_| {}).unwrap();
    bridge.gpu.mes_frozen = true;
    let _ = with_submission(&mut bridge, &mut bound, |hw, s, _, _, _| mes11::query_sched_status(hw, s));
    let mes = &bound.submit.mes_ring.fence;
    assert_ne!(mes.last_seq(), mes.sync_seq(), "the MES fence is behind");

    // Halt (blocks suspended, failures tolerated on hung hardware), then the pre-reset
    // realignment of every ring in RING_TABLE, MES and KIQ included.
    let mut objects = bridge.objects();
    {
        let mut parts = recovery_parts(&mut bound).unwrap();
        let _ = parts.blocks.halt(&mut bridge, parts.submit);
        parts.sched.pause_all();
        parts.submit.force_complete_all_rings(
            &mut DeviceVram { bridge: &mut bridge },
            &mut objects,
            Some(Error::Canceled),
        );
    }
    assert!(bound.ip_status[..7].iter().all(|status| !status.hw), "every block halted");
    for id in [RING_MES, RING_KIQ] {
        let fence = &bound.submit.ring(id).unwrap().fence;
        assert_eq!(fence.last_seq(), fence.sync_seq(), "ring {id} realigned");
        assert_eq!(fence.pending(), 0);
    }

    // The model's Mode1: queues forget their hang and MES answers again. Re-init brings
    // every block back with queues restarting; every ring passes its tests.
    bridge.gpu.mes_frozen = false;
    bridge.gpu.hung.clear();
    // The scratch bit can survive Mode1. Only a new ASIC_INIT writes REG_HELPER.
    let psp = resolve(&bound.ip_map, MP0_SMN_C2PMSG_35, 0).unwrap();
    bridge.card.borrow_mut().insert(psp, PSP_BOOTLOADER_READY);
    let next = bridge.next_buffer;
    {
        let mut parts = recovery_parts(&mut bound).unwrap();
        parts.blocks.reinit(&mut bridge, parts.submit).unwrap();
    }
    assert_eq!(bridge.card.borrow().get(&(REG_HELPER as u32)), Some(&HELPER_VALUE), "Mode1 requires ASIC_INIT");
    assert_eq!(bridge.next_buffer, next, "no allocation during recovery");
    assert!(bound.ip_status[..7].iter().all(|status| status.hw), "every block back up");
    for id in 0..NUM_RINGS {
        assert_eq!(bound.submit.is_ready(id), id != RING_KIQ, "ring {id} ready after re-init");
    }

    // The first MES submission after the reset succeeds (CVE-2026-89812), and the IB tests pass.
    let first = with_submission(&mut bridge, &mut bound, |hw, s, _, _, _| mes11::query_sched_status(hw, s)).unwrap();
    assert_eq!(first, Ok(()));
    let tested = with_submission(&mut bridge, &mut bound, |hw, s, _, _, _| slate_xtx::submit::ib::ring_tests(hw, s));
    assert_eq!(tested.unwrap(), Ok(()));

    // The stuck job's scheduler fence is still pending until the scheduler aborts it;
    // the full-reset ladder does that (abort_inflight_for_full_reset) before resuming.
    bound.sched.abort_inflight_for_full_reset(&mut objects, None, true, &mut |_| {});
    assert!(fence_state(stuck.leader_dma.unwrap()).flatten().is_some());
    bound.sched.resume_all();

    remove(&mut bridge, &mut bound);
    assert_no_live_owners();
}

#[test]
fn retained_card_skips_asic_init_on_normal_resume() {
    use slate_xtx::device::probe::{resume_blocks, suspend_blocks};

    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut bridge = FakeBridge::with_image(None);
    let (mut bound, _) = recovery_device(&mut bridge);
    let next = bridge.next_buffer;
    suspend_blocks(&mut bridge, &mut bound).unwrap();
    // The model retained scratch 7, and no new PSP bootloader handshake is available.
    resume_blocks(&mut bridge, &mut bound).unwrap();
    assert!(!bridge.card.borrow().contains_key(&(REG_HELPER as u32)));
    assert_eq!(bridge.next_buffer, next);
    assert!(bound.submit.accel_working);
    remove(&mut bridge, &mut bound);
    assert_no_live_owners();
}

#[test]
fn failed_reset_post_stops_before_block_resume() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut bridge = FakeBridge::with_image(None);
    let (mut bound, _) = recovery_device(&mut bridge);
    let mut parts = slate_xtx::device::probe::recovery_parts(&mut bound).unwrap();
    parts.blocks.halt(&mut bridge, parts.submit).unwrap();
    // Scratch still claims POST completed, but PSP is silent.
    assert_eq!(parts.blocks.reinit(&mut bridge, parts.submit), Err(Error::TimedOut));
    assert_eq!(parts.submit.ready, 0);
    assert!(bound.ip_status.iter().all(|status| !status.hw));
    remove(&mut bridge, &mut bound);
    assert_no_live_owners();
}

/// Register-free VRAM access over the fake bridge, for fence realignment in tests.
struct DeviceVram<'a> {
    bridge: &'a mut FakeBridge,
}

impl slate_xtx::submit::GpuMemory for DeviceVram<'_> {
    fn reserve_vram(&mut self, _size: u64, _align: u64) -> Result<u64, Error> {
        Err(Error::Busy)
    }
    fn write_vram(&mut self, offset: u64, bytes: &[u8]) -> Result<(), Error> {
        self.bridge.mmio_write_bytes(VRAM_HANDLE, offset, bytes)
    }
    fn read_vram(&mut self, offset: u64, bytes: &mut [u8]) -> Result<(), Error> {
        self.bridge.mmio_read_bytes(VRAM_HANDLE, offset, bytes)
    }
    fn fill_vram64(&mut self, offset: u64, value: u64, count: u64) -> Result<(), Error> {
        self.bridge.mmio_fill64(VRAM_HANDLE, offset, value, count)
    }
    fn vram_gpu_address(&self, offset: u64) -> u64 {
        offset
    }
    fn write_doorbell32(&mut self, _index: u32, _value: u32) -> Result<(), Error> {
        Ok(())
    }
    fn write_doorbell64(&mut self, _index: u32, _value: u64) -> Result<(), Error> {
        Ok(())
    }
}

/// Registers and VRAM of the bound model device, as the kernel's recovery view.
struct ModelHw<'a> {
    bridge: &'a mut FakeBridge,
    map: &'a IpMap,
}

impl slate_xtx::ip::Hardware for ModelHw<'_> {
    fn ip_map(&self) -> &IpMap {
        self.map
    }
    fn read_dword(&mut self, dword: u32) -> Result<u32, Error> {
        self.bridge.mmio_read32(BAR_HANDLE, dword)
    }
    fn write_dword(&mut self, dword: u32, value: u32) -> Result<(), Error> {
        self.bridge.mmio_write32(BAR_HANDLE, dword, value)
    }
    fn delay_us(&mut self, _microseconds: u32) {}
    fn vram_fill64(&mut self, offset: u64, value: u64, count: u64) -> Result<(), Error> {
        self.bridge.mmio_fill64(VRAM_HANDLE, offset, value, count)
    }
}

impl slate_xtx::submit::GpuMemory for ModelHw<'_> {
    fn reserve_vram(&mut self, _size: u64, _align: u64) -> Result<u64, Error> {
        Err(Error::Busy)
    }
    fn write_vram(&mut self, offset: u64, bytes: &[u8]) -> Result<(), Error> {
        self.bridge.mmio_write_bytes(VRAM_HANDLE, offset, bytes)
    }
    fn read_vram(&mut self, offset: u64, bytes: &mut [u8]) -> Result<(), Error> {
        self.bridge.mmio_read_bytes(VRAM_HANDLE, offset, bytes)
    }
    fn fill_vram64(&mut self, offset: u64, value: u64, count: u64) -> Result<(), Error> {
        self.bridge.mmio_fill64(VRAM_HANDLE, offset, value, count)
    }
    fn vram_gpu_address(&self, offset: u64) -> u64 {
        offset
    }
    fn write_doorbell32(&mut self, index: u32, value: u32) -> Result<(), Error> {
        self.bridge.doorbell_write(DOORBELL_HANDLE, index, value as u64, false)
    }
    fn write_doorbell64(&mut self, index: u32, value: u64) -> Result<(), Error> {
        self.bridge.doorbell_write(DOORBELL_HANDLE, index, value, true)
    }
}

/// RecoveryOps for the model: grants from a real emergency pool, a fixed clock, and no
/// full reset (these cases stay on the queue-reset rung).
struct ModelOps<'a> {
    gfx: Option<(&'a slate_xtx::ip::gfx11::Gfx11, &'a mut slate_xtx::userq::manager::UserQueues)>,
    pool: slate_xtx::reserve::pool::EmergencyPool<Vec<u64>>,
    gates: slate_xtx::firmware::gates::GateInputs,
    wedged: Vec<(bool, u64)>,
}

impl slate_xtx::recovery::ladder::RecoveryOps for ModelOps<'_> {
    fn gfx_resources(&mut self) -> Option<(&slate_xtx::ip::gfx11::Gfx11, &mut slate_xtx::userq::manager::UserQueues)> {
        self.gfx.as_mut().map(|(gfx, queues)| (*gfx, &mut **queues))
    }
    fn trace(&mut self, msg: core::fmt::Arguments<'_>) {
        eprintln!("{msg}");
    }
    fn now_ms(&mut self) -> u64 {
        1_000
    }
    fn gate_inputs(&self) -> slate_xtx::firmware::gates::GateInputs {
        self.gates
    }
    fn set_irq_in_reset(&mut self, _in_reset: bool) {}
    fn acquire_recovery_grant(&mut self) -> Result<slate_xtx::recovery::budget::RecoveryGrant, Error> {
        slate_xtx::recovery::budget::RecoveryGrant::take(&mut self.pool, 1)
    }
    fn release_recovery_grant(&mut self, grant: slate_xtx::recovery::budget::RecoveryGrant) {
        let _ = grant.release(&mut self.pool);
    }
    fn acquire_coredump_grant(&mut self) -> Result<slate_xtx::recovery::budget::CoredumpGrant, Error> {
        slate_xtx::recovery::budget::CoredumpGrant::take(&mut self.pool, 1)
    }
    fn release_coredump_grant(&mut self, grant: slate_xtx::recovery::budget::CoredumpGrant) {
        let _ = grant.release(&mut self.pool);
    }
    fn consume_coredump_grant(&mut self, grant: slate_xtx::recovery::budget::CoredumpGrant, used: usize) {
        grant.consume(&mut self.pool, used);
    }
    fn submit_coredump(
        &mut self,
        _hw: &mut (impl slate_xtx::ip::Hardware + slate_xtx::submit::GpuMemory),
        _s: &slate_xtx::submit::state::SubmitState,
        _state: &mut slate_xtx::recovery::coredump::CoredumpState,
        _header: &slate_xtx::recovery::coredump::CoredumpHeader<'_>,
        _grant: &slate_xtx::recovery::budget::CoredumpGrant,
    ) -> bool {
        false
    }
    fn revoke_cpu_mappings(&mut self) {}
    fn send_wedged(&mut self, needs_rebind: bool, guilty_pid: u64) {
        self.wedged.push((needs_rebind, guilty_pid));
    }
}

#[test]
fn a_hung_gfx_job_on_the_model_is_reset_through_mes_and_the_innocent_job_runs_again() {
    exercise_gfx_recovery(GfxCase::Queue);
}

#[derive(PartialEq)]
enum GfxCase {
    Queue,
    Restart,
    DirectFault,
    WedgedPrimaryHqd,
    BusyCompute,
    StuckHqd,
    MissingAck,
    FailedTest,
}

#[test]
fn gfx_cp_restart_recovers_direct_fault_when_single_queue_dequeue_sticks() {
    exercise_gfx_recovery(GfxCase::DirectFault);
}

#[test]
fn gfx_cp_restart_pulses_soft_reset_when_only_primary_hqd_0_0_0_is_wedged() {
    exercise_gfx_recovery(GfxCase::WedgedPrimaryHqd);
}

#[test]
fn gfx_cp_restart_never_follows_an_unacknowledged_mes_request() {
    exercise_gfx_recovery(GfxCase::MissingAck);
}

#[test]
fn gfx_cp_restart_does_not_replay_on_failed_scratch_test() {
    exercise_gfx_recovery(GfxCase::FailedTest);
}

#[test]
fn gfx_cp_restart_preserves_other_clients_and_copy_fences() {
    exercise_gfx_recovery(GfxCase::Restart);
}

#[test]
fn gfx_cp_restart_refuses_to_discard_compute_work() {
    exercise_gfx_recovery(GfxCase::BusyCompute);
}

#[test]
fn gfx_cp_restart_never_pulses_reset_with_active_hardware() {
    exercise_gfx_recovery(GfxCase::StuckHqd);
}

fn exercise_gfx_recovery(case: GfxCase) {
    use slate_xtx::device::probe::{recovery_parts, service_jobs};
    use slate_xtx::firmware::gates::GateInputs;
    use slate_xtx::recovery::ladder::{recover, ResetOutcome, ResetSource};
    use slate_xtx::reserve::pool::{reserve_pages, EmergencyPool, DEFAULT_RESERVE_MB};
    use slate_xtx::submit::cs::{CsIb, Prepared};
    use slate_xtx::submit::ctx::{Caller, HW_IP_GFX, PRIORITY_NORMAL, QUERY2_FLAGS_GUILTY};
    use slate_xtx::submit::state::RING_GFX0;

    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut bridge = FakeBridge::with_image(None);
    let (mut bound, ib) = recovery_device(&mut bridge);

    let guilty = Caller { file: 1, may_raise_priority: false };
    let innocent = Caller { file: 2, may_raise_priority: false };
    let guilty_ctx = bound.contexts.alloc(&guilty, PRIORITY_NORMAL).unwrap();
    let innocent_ctx = bound.contexts.alloc(&innocent, PRIORITY_NORMAL).unwrap();
    let gfx_ib = CsIb { flags: 0, va: ib, bytes: 20, engine: (HW_IP_GFX, 0, 0) };

    // The gfx queue stops executing; both clients' jobs sit on the ring.
    bridge.gpu.hung.insert(bound.submit.gfx[0].place.doorbell_index.unwrap());
    let mut prepared = Prepared::default();
    if case == GfxCase::DirectFault {
        prepared.vm = slate_xtx::submit::sched::VmBinding { vm_id: 2, pd_address: 0x1000, generation: 1 };
    }
    let hung = submit_cs(&mut bridge, &mut bound, &guilty, guilty_ctx, &[gfx_ib], &[], vec![], &prepared).unwrap();
    let other =
        submit_cs(&mut bridge, &mut bound, &innocent, innocent_ctx, &[gfx_ib], &[], vec![], &Prepared::default())
            .unwrap();
    service_jobs(&mut bridge, &mut bound, &mut |_| {}).unwrap();
    let job = bound.sched.oldest_inflight(&bound.submit, RING_GFX0).unwrap();

    // Occupy the remaining hardware slots so the next guilty frame stays queued in software
    // and is canceled (never replayed) when the guilty entity fails.
    for _ in 2..slate_xtx::submit::sched::HW_SUBMISSION {
        submit_cs(&mut bridge, &mut bound, &guilty, guilty_ctx, &[gfx_ib], &[], vec![], &Prepared::default()).unwrap();
    }
    let queued =
        submit_cs(&mut bridge, &mut bound, &guilty, guilty_ctx, &[gfx_ib], &[], vec![], &Prepared::default()).unwrap();

    let target = reserve_pages(DEFAULT_RESERVE_MB);
    let mut pool = EmergencyPool::new(vec![0u64; target as usize], target).unwrap();
    pool.refill(&(1..=target).collect::<Vec<u64>>());
    let gates =
        GateInputs { files: bound.psp.firmware.versions, mes_sched_version: Some(bound.submit.mes.sched_version) };
    let mut ops = ModelOps { gfx: None, pool, gates, wedged: Vec::new() };
    let frames_before = bridge.gpu.mes_frames.len();
    let mut objects = bridge.objects();

    bridge.gpu.stall_gfx_until_reset = case != GfxCase::Queue;
    bridge.gpu.stuck_hqd = case == GfxCase::StuckHqd;
    bridge.gpu.stuck_primary_hqd = case == GfxCase::WedgedPrimaryHqd;
    bridge.gpu.drop_reset_ack = case == GfxCase::MissingAck;
    bridge.gpu.fail_cp_test = case == GfxCase::FailedTest;
    let previous_loss = bound.contexts.counters.vram_lost;
    assert!(bound.contexts.first_preamble(2, innocent_ctx));
    bridge.gpu.cp_reset_writes.clear();
    if case == GfxCase::BusyCompute {
        bound.submit.compute[0].fence.next_seq();
    }
    let direct = matches!(case, GfxCase::DirectFault | GfxCase::WedgedPrimaryHqd);
    if direct {
        let device = &mut *bound;
        let vmid = device.sched.job_vmid(job.slot);
        assert_ne!(vmid, 0);
        device.sched.fault_ring(&device.submit, RING_GFX0, vmid);
        bridge.gpu.stuck_direct = case == GfxCase::DirectFault;
    }
    let copy_seq = bound.submit.sdma[0].fence.next_seq();
    let rs64_before = bridge.gpu.rs64_reloads;
    let vmid_writes_before = bridge.gpu.vmid_reset_writes.len();
    let outcome = {
        let parts = recovery_parts(&mut bound).unwrap();
        ops.gfx = Some((parts.blocks.gfx, parts.userq));
        let mut hw = ModelHw { bridge: &mut bridge, map: parts.blocks.map };
        let result = recover(
            parts.recovery,
            &mut hw,
            parts.submit,
            parts.sched,
            parts.contexts,
            &mut objects,
            &mut ops,
            ResetSource::JobTimeout {
                ring: RING_GFX0,
                slot: job.slot,
                hw_seq: job.hw_seq,
                entity: job.entity,
                is_kernel: false,
            },
            &mut |_| {},
        );
        assert!(!parts.submit.sdma[0].fence.signaled(&mut hw, copy_seq).unwrap());
        result
    };
    use slate_xtx::regs::gc_11_0_0::grbm_soft_reset as sr;
    let mask = sr::SOFT_RESET_CP.mask
        | sr::SOFT_RESET_GFX.mask
        | sr::SOFT_RESET_CPF.mask
        | sr::SOFT_RESET_CPC.mask
        | sr::SOFT_RESET_CPG.mask;
    if matches!(case, GfxCase::Restart | GfxCase::DirectFault | GfxCase::WedgedPrimaryHqd | GfxCase::FailedTest) {
        assert_eq!(bridge.gpu.cp_reset_writes, vec![mask, 0]);
        assert!(
            bridge.gpu.vmid_reset_writes[vmid_writes_before..].contains(&0xffff_fffe),
            "CP soft reset must write 0xffff_fffe (bit 0 clear), got {:x?}",
            &bridge.gpu.vmid_reset_writes[vmid_writes_before..]
        );
        assert!(
            !bridge.gpu.vmid_reset_writes[vmid_writes_before..].contains(&0xffff_ffff),
            "CP soft reset must not set bit 0 (VMID 0) in CP_VMID_RESET"
        );
        assert!(
            bridge.gpu.rs64_reloads > rs64_before,
            "CP soft reset must reload RS64 program counters after GRBM_SOFT_RESET"
        );
    } else {
        assert!(bridge.gpu.cp_reset_writes.is_empty());
    }
    if !matches!(case, GfxCase::Restart | GfxCase::DirectFault | GfxCase::WedgedPrimaryHqd | GfxCase::Queue) {
        assert!(outcome.is_err());
        assert!(bound.sched.quarantined(RING_GFX0));
        assert_eq!(
            bound.sched.quarantined(slate_xtx::submit::state::RING_COMPUTE0),
            matches!(case, GfxCase::StuckHqd | GfxCase::FailedTest)
        );
        assert_eq!(fence_state(other.leader_dma.unwrap()), Some(None));
        remove(&mut bridge, &mut bound);
        assert_no_live_owners();
        return;
    }

    assert_eq!(outcome, Ok(ResetOutcome::QueueReset { ring: Some(RING_GFX0), reemitted: 1 }));
    assert_eq!(bridge.gpu.mes_frames[frames_before..].contains(&8), !direct);
    assert_eq!(fence_state(hung.leader_dma.unwrap()), Some(Some(Error::TimedOut.to_errno())));
    assert_eq!(fence_state(queued.leader_dma.unwrap()), Some(Some(Error::Canceled.to_errno())));
    assert_eq!(ops.wedged.len(), 1);
    assert!(!ops.wedged[0].0, "a queue reset sends the wedged event with recovery NONE");
    assert_eq!(bound.contexts.counters.vram_lost, previous_loss);
    assert_eq!(bound.recovery.cp_restarts, u64::from(case == GfxCase::Restart || direct));
    if case == GfxCase::Restart || direct {
        assert!(bound.contexts.first_preamble(2, innocent_ctx));
    }
    assert!(bound.submit.mes.sched_ready);

    for _ in 0..3 {
        service_jobs(&mut bridge, &mut bound, &mut |_| {}).unwrap();
    }
    assert_eq!(fence_state(other.leader_dma.unwrap()), Some(Some(0)), "the other client keeps rendering");
    let device = &mut *bound;
    assert_ne!(device.contexts.query2(&device.sched, 1, guilty_ctx).unwrap() & QUERY2_FLAGS_GUILTY, 0);
    assert_eq!(device.contexts.query2(&device.sched, 2, innocent_ctx).unwrap() & QUERY2_FLAGS_GUILTY, 0);

    if direct {
        remove(&mut bridge, &mut bound);
        assert_no_live_owners();
        return;
    }

    // The client that owned the failed frame can submit fresh work on the same context.
    let fresh =
        submit_cs(&mut bridge, &mut bound, &guilty, guilty_ctx, &[gfx_ib], &[], vec![], &Prepared::default())
            .expect("first recovered GFX timeout should leave the client able to render");
    for _ in 0..3 {
        service_jobs(&mut bridge, &mut bound, &mut |_| {}).unwrap();
    }
    assert_eq!(fence_state(fresh.leader_dma.unwrap()), Some(Some(0)));
    assert_eq!(fence_state(hung.leader_dma.unwrap()), Some(Some(Error::TimedOut.to_errno())));

    remove(&mut bridge, &mut bound);
    assert_no_live_owners();
}

#[test]
fn a_hung_compute_job_suspends_mes_gangs_and_resets_every_hung_compute_queue() {
    use slate_xtx::device::probe::{recovery_parts, service_jobs};
    use slate_xtx::firmware::gates::GateInputs;
    use slate_xtx::recovery::ladder::{recover, ResetOutcome, ResetSource};
    use slate_xtx::reserve::pool::{reserve_pages, EmergencyPool, DEFAULT_RESERVE_MB};
    use slate_xtx::submit::cs::{CsIb, Prepared};
    use slate_xtx::submit::ctx::{Caller, HW_IP_COMPUTE, PRIORITY_NORMAL};
    use slate_xtx::submit::state::RING_COMPUTE0;

    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut bridge = FakeBridge::with_image(None);
    let (mut bound, ib) = recovery_device(&mut bridge);
    let (first, second) = (RING_COMPUTE0 + 1, RING_COMPUTE0 + 2);
    for ring in [first, second] {
        bridge.gpu.hung.insert(bound.submit.ring(ring).unwrap().place.doorbell_index.unwrap());
    }

    // Two clients' compute jobs land on two different compute queues, both stuck.
    let (a, b) = (Caller { file: 1, may_raise_priority: false }, Caller { file: 2, may_raise_priority: false });
    let (ctx_a, ctx_b) =
        (bound.contexts.alloc(&a, PRIORITY_NORMAL).unwrap(), bound.contexts.alloc(&b, PRIORITY_NORMAL).unwrap());
    let compute_ib = CsIb { flags: 0, va: ib, bytes: 20, engine: (HW_IP_COMPUTE, 0, 0) };
    let job_a =
        submit_cs(&mut bridge, &mut bound, &a, ctx_a, &[compute_ib], &[], vec![], &Prepared::default()).unwrap();
    let job_b =
        submit_cs(&mut bridge, &mut bound, &b, ctx_b, &[compute_ib], &[], vec![], &Prepared::default()).unwrap();
    service_jobs(&mut bridge, &mut bound, &mut |_| {}).unwrap();
    let hung = bound.sched.oldest_inflight(&bound.submit, first).expect("a job on the first compute queue");
    assert!(bound.sched.oldest_inflight(&bound.submit, second).is_some(), "the second queue is busy too");

    let target = reserve_pages(DEFAULT_RESERVE_MB);
    let mut pool = EmergencyPool::new(vec![0u64; target as usize], target).unwrap();
    pool.refill(&(1..=target).collect::<Vec<u64>>());
    let gates =
        GateInputs { files: bound.psp.firmware.versions, mes_sched_version: Some(bound.submit.mes.sched_version) };
    let mut ops = ModelOps { gfx: None, pool, gates, wedged: Vec::new() };
    let frames_before = bridge.gpu.mes_frames.len();
    let mut objects = bridge.objects();

    let outcome = {
        let parts = recovery_parts(&mut bound).unwrap();
        let mut hw = ModelHw { bridge: &mut bridge, map: parts.blocks.map };
        recover(
            parts.recovery,
            &mut hw,
            parts.submit,
            parts.sched,
            parts.contexts,
            &mut objects,
            &mut ops,
            ResetSource::JobTimeout {
                ring: first,
                slot: hung.slot,
                hw_seq: hung.hw_seq,
                entity: hung.entity,
                is_kernel: false,
            },
            &mut |_| {},
        )
    };

    assert!(matches!(outcome, Ok(ResetOutcome::QueueReset { ring: Some(ring), .. }) if ring == first));
    // MES was asked to suspend every gang (refused: queues were hung), to name the hung
    // compute queues, and to resume the rest; both named queues were unmapped and mapped.
    let frames: Vec<u32> = bridge.gpu.mes_frames[frames_before..].iter().copied().filter(|op| *op != 11).collect();
    assert_eq!(frames.first(), Some(&6), "suspend all gangs");
    assert!(frames.contains(&8), "hang detection");
    assert_eq!(frames.iter().filter(|op| **op == 3).count(), 2, "both hung queues unmapped");
    assert_eq!(frames.iter().filter(|op| **op == 2).count(), 2, "both hung queues mapped again");
    assert_eq!(frames.last(), Some(&7), "resume all gangs");
    assert!(bridge.gpu.hung.is_empty());
    for fence in [job_a.leader_dma.unwrap(), job_b.leader_dma.unwrap()] {
        assert_eq!(fence_state(fence), Some(Some(Error::TimedOut.to_errno())));
    }
    assert!(bound.submit.is_ready(first) && bound.submit.is_ready(second));

    remove(&mut bridge, &mut bound);
    assert_no_live_owners();
}

#[test]
fn a_hung_video_job_on_the_model_is_cleared_by_a_vcn_or_jpeg_ring_reset() {
    use slate_xtx::device::probe::{recovery_parts, service_jobs, with_submission};
    use slate_xtx::firmware::ucode::UcodeId;
    use slate_xtx::ip::vcn4;
    use slate_xtx::recovery::ladder::VideoRingKind;
    use slate_xtx::submit::ib::JobDesc;
    use slate_xtx::submit::ring::IbRef;
    use slate_xtx::submit::state::{RING_JPEG, RING_VCN0};

    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut bridge = FakeBridge::with_image(None);
    let (mut bound, _) = recovery_device(&mut bridge);

    // Probe ran each ring test with the instance ungated, then gated it again; every
    // start loaded its DPG SRAM table through PSP.
    for ring in [RING_VCN0, RING_VCN0 + 1, RING_JPEG] {
        assert!(bound.submit.is_ready(ring), "video ring {ring} passed its test");
    }
    assert!(bound.vcn.is_gated(0) && bound.vcn.is_gated(1) && bound.jpeg.is_gated());
    let loaded = bridge.psp.loaded_types();
    for id in [UcodeId::Vcn0Ram, UcodeId::Vcn1Ram] {
        assert!(loaded.contains(&id.psp_fw_type().unwrap()), "{id:?} SRAM table loaded");
    }

    for (kind, ring) in [(VideoRingKind::Vcn, RING_VCN0), (VideoRingKind::Jpeg, RING_JPEG)] {
        // A decode in flight: the instance is ungated (begin_use) and its ring stops.
        {
            let parts = recovery_parts(&mut bound).unwrap();
            let mut blocks = parts.blocks;
            blocks.video_set_gating(&mut bridge, parts.submit, kind, 0, false).unwrap();
        }
        let doorbell = bound.submit.ring(ring).unwrap().place.doorbell_index.unwrap();
        bridge.gpu.hung.insert(doorbell);

        let push = |bridge: &mut FakeBridge, bound: &mut ProbedDevice| {
            with_submission(bridge, bound, |hw, s, sched, _, objects| {
                let ib = s.alloc_ib(8).unwrap();
                let words = [vcn4::ENC_CMD_NO_OP; 8];
                slate_xtx::submit::ib::write_ib(hw, &ib, if ring == RING_JPEG { &words[..0] } else { &words }).unwrap();
                let desc = JobDesc::direct(IbRef { gpu_address: ib.gpu, length_dw: 8, flags: 0 });
                sched.push_kernel(objects, ring, &desc, ib).unwrap()
            })
            .unwrap()
        };
        let stuck = push(&mut bridge, &mut bound);
        service_jobs(&mut bridge, &mut bound, &mut |_| {}).unwrap();
        let hung = bound.sched.oldest_inflight(&bound.submit, ring).expect("the decode is on the ring");
        assert!(!bound.sched.is_signaled(&stuck));

        // vcn_v4_0_ring_reset / jpeg_v4_0_ring_reset, then the scheduler half of
        // amdgpu_ring_reset_helper_end: the guilty job fails, the ring takes jobs again.
        let mut failed = Vec::new();
        {
            let parts = recovery_parts(&mut bound).unwrap();
            let mut blocks = parts.blocks;
            blocks.video_ring_reset(&mut bridge, parts.submit, kind, 0).unwrap();
            let mut objects = bridge.objects();
            let mut hw = ModelHw { bridge: &mut bridge, map: blocks.map };
            let reemitted = parts
                .sched
                .recover_ring_after_queue_reset(
                    &mut hw,
                    parts.submit,
                    &mut objects,
                    ring,
                    Some(hung.slot),
                    0,
                    &mut |f| failed.push(f.error),
                )
                .unwrap();
            assert_eq!(reemitted, 0);
        }
        assert_eq!(failed, vec![Some(Error::TimedOut)], "the hung decode failed");
        assert!(bridge.gpu.hung.is_empty(), "the reset restarted the ring");
        assert!(bound.submit.is_ready(ring));

        // Playback goes on: the next decode job runs and signals.
        let next = push(&mut bridge, &mut bound);
        for _ in 0..3 {
            service_jobs(&mut bridge, &mut bound, &mut |_| {}).unwrap();
        }
        assert!(bound.sched.is_signaled(&next), "a job after the reset completes on {kind:?}");
    }

    remove(&mut bridge, &mut bound);
    assert_no_live_owners();
}

#[test]
fn probe_brings_the_smu_up_and_powers_video_through_it() {
    use slate_xtx::device::probe::gfxoff_delay_pending;
    use slate_xtx::ip::smu13::{features, PPSMC_MSG_ENABLE_ALL_SMU_FEATURES, PPSMC_MSG_POWER_UP_VCN};

    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut bridge = FakeBridge::with_image(None);
    let (bound, _) = recovery_device(&mut bridge);

    assert!(bound.smu.manager.dpm_enabled);
    assert_eq!(bridge.smu.sent(PPSMC_MSG_ENABLE_ALL_SMU_FEATURES).len(), 1);
    assert_eq!(bridge.smu.running, smu_model::MODEL_FEATURES);
    // VCN's first use powers each instance up through PMFW, instance in the high half.
    let ups = bridge.smu.sent(PPSMC_MSG_POWER_UP_VCN);
    assert!(ups.contains(&0) && ups.contains(&(1 << 16)), "{ups:x?}");
    // GFX gating at late_init released GFXOFF; the kernel arms the 100 ms delay.
    assert!(bound.gfxoff.supported && bound.smu.manager.supported & features::GFXOFF != 0);
    assert!(gfxoff_delay_pending(&bound));
}

#[test]
fn shutdown_quiesces_both_paths_and_requests_mp1_unload_only_on_the_host() {
    use slate_xtx::device::probe::shutdown_blocks;
    use slate_xtx::ip::smu13::PPSMC_MSG_PREPARE_MP1_FOR_UNLOAD;

    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    for native in [false, true] {
        let mut bridge = FakeBridge::with_image(None);
        let (mut bound, _) = recovery_device(&mut bridge);
        shutdown_blocks(&mut bridge, &mut bound, native).unwrap();
        assert!(bound.ip_status.iter().all(|status| !status.hw));
        assert_eq!(bridge.smu.sent(PPSMC_MSG_PREPARE_MP1_FOR_UNLOAD).len(), usize::from(native));
        remove(&mut bridge, &mut bound);
    }
}

#[test]
fn system_suspend_and_resume_repost_the_card_and_bring_every_ring_back() {
    use slate_xtx::device::probe::{gfxoff_delay_pending, resume_blocks, suspend_blocks};
    use slate_xtx::ip::smu13::PPSMC_MSG_ENABLE_ALL_SMU_FEATURES;
    use slate_xtx::submit::state::{NUM_RINGS, RING_KIQ};

    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut bridge = FakeBridge::with_image(None);
    let (mut bound, _) = recovery_device(&mut bridge);
    let blocks = bound.ip_status.iter().filter(|status| status.hw).count();
    assert_eq!(blocks, 10, "COMMON, GMC, IH, PSP, SMU, GFX, SDMA, VCN, JPEG and MES");

    // GMC gating (PM04): MC MGCG and LS on MM_ATC_L2_MISC_CG, ATHUB MGCG and LS.
    let mc_cg = resolve(&bound.ip_map, slate_xtx::regs::mmhub_3_0_0::MM_ATC_L2_MISC_CG, 0).unwrap();
    let athub = resolve(&bound.ip_map, slate_xtx::regs::athub_3_0_0::ATHUB_MISC_CNTL, 0).unwrap();
    let gated = |bridge: &mut FakeBridge| {
        let mc = bridge.mmio_read32(BAR_HANDLE, mc_cg).unwrap();
        let hub = bridge.mmio_read32(BAR_HANDLE, athub).unwrap();
        (mc >> 18 & 3, hub >> 6 & 3)
    };
    assert_eq!(gated(&mut bridge), (3, 3), "late_init gated MC and ATHUB");
    let live = slate_xtx::device::probe::clockgating_flags(&mut bridge, &mut bound).unwrap();
    use slate_xtx::ip::soc21::cg;
    let expected = cg::MC_MGCG | cg::MC_LS | cg::ATHUB_MGCG | cg::ATHUB_LS;
    assert_eq!(live & expected, expected, "debugfs reads the live GMC and ATHUB gating");

    suspend_blocks(&mut bridge, &mut bound).unwrap();
    assert!(bound.ip_status.iter().all(|status| !status.hw), "every block suspended");
    assert_eq!(gated(&mut bridge), (0, 0), "suspend ungated first");
    assert!(!bound.smu.manager.dpm_enabled);
    assert!(!gfxoff_delay_pending(&bound), "suspend took GFXOFF back");

    // S3 cut power: the VBIOS must post the card again and PMFW starts from scratch.
    let psp = resolve(&bound.ip_map, MP0_SMN_C2PMSG_35, 0).unwrap();
    bridge.card = Rc::new(RefCell::new(HashMap::new()));
    bridge.card.borrow_mut().insert(psp, PSP_BOOTLOADER_READY);
    bridge.smu.running = 0;
    bridge.smu.response = 0;

    // Lose all writebacks, including the scheduler fence and the previous
    // graphics job's fence. A context switch waits on that fence in memory.
    assert!(bound.submit.mes_ring.fence.sync_seq() >= 2 * slate_xtx::submit::ring::MES_HW_SUBMISSION);
    assert_ne!(bound.submit.gfx[0].fence.sync_seq(), 0);
    bound.submit.gfx[0].current_ctx = 1;
    bridge.psp.fill64(bound.submit.wb.vram_offset(0), 0, slate_xtx::submit::wb::WB_BYTES / 8);
    // Some pages can survive. Seed stale pointers and commands on both DMA rings.
    for ring in &bound.submit.sdma {
        bridge.psp.fill64(ring.wptr_vram, 512, 1);
        bridge.psp.fill64(ring.rptr_vram, 512, 1);
        bridge.psp.fill64(ring.vram_offset + ring.ring_size as u64 - 8, u64::MAX, 1);
    }

    resume_blocks(&mut bridge, &mut bound).unwrap();
    assert_eq!(bridge.card.borrow()[&(REG_HELPER as u32)], HELPER_VALUE, "asic_init ran on resume");
    assert_eq!(bound.ip_status.iter().filter(|status| status.hw).count(), blocks);
    assert!(bound.smu.manager.dpm_enabled);
    assert_eq!(bridge.smu.sent(PPSMC_MSG_ENABLE_ALL_SMU_FEATURES).len(), 2);
    assert_eq!(bridge.smu.running, smu_model::MODEL_FEATURES);
    for id in 0..NUM_RINGS {
        assert_eq!(bound.submit.is_ready(id), id != RING_KIQ, "ring {id} ready after resume");
        let ring = bound.submit.ring(id).unwrap();
        let cond = bound.submit.wb.vram_offset(ring.slots.cond_exe);
        assert_eq!(bridge.psp.u32_at(cond), 1, "ring {id} conditional execution restored");
    }
    for ring in &bound.submit.sdma {
        let tail = ring.vram_offset + ring.ring_size as u64 - 8;
        assert_eq!(bridge.psp.u32_at(tail), ring.funcs.nop, "no stale SDMA packets after wake");
        assert_eq!(bridge.psp.u32_at(ring.wptr_vram) as u64, ring.wptr * 4);
        assert_eq!(bridge.psp.u32_at(ring.rptr_vram) as u64, ring.wptr * 4);
    }
    assert!(bound.submit.accel_working);
    assert!(gfxoff_delay_pending(&bound), "late_init gated GFX again");
    assert_eq!(gated(&mut bridge), (3, 3));
}

#[test]
fn s2idle_or_aborted_s3_resume_resets_active_psp_via_mode1_and_restores_all_rings() {
    use slate_xtx::device::probe::{resume_blocks, suspend_blocks};
    use slate_xtx::ip::smu13::DEBUGSMC_MSG_MODE1_RESET;
    use slate_xtx::submit::state::{NUM_RINGS, RING_KIQ};

    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut bridge = FakeBridge::with_image(None);
    let (mut bound, _) = recovery_device(&mut bridge);
    let blocks = bound.ip_status.iter().filter(|status| status.hw).count();

    suspend_blocks(&mut bridge, &mut bound).unwrap();
    assert!(bound.ip_status.iter().all(|status| !status.hw));

    // Simulate s2idle / aborted S3: PCIe power was never cut, BIOS scratch 7 still claims
    // posted, and PSP sign-of-life (MP0_SMN_C2PMSG_81) is still ticking between samples.
    let psp = resolve(&bound.ip_map, MP0_SMN_C2PMSG_35, 0).unwrap();
    bridge.card.borrow_mut().insert(psp, PSP_BOOTLOADER_READY);
    bridge.card.borrow_mut().remove(&(REG_HELPER as u32));
    bridge.in_s3 = true;
    bridge.sol_ticks = vec![100, 101];
    bridge.smu.debug_messages.clear();

    resume_blocks(&mut bridge, &mut bound).unwrap();

    assert_eq!(bridge.pci_saved, 1, "PCI config space saved before Mode1 reset");
    assert_eq!(bridge.pci_restored, 1, "PCI config space restored after Mode1 reset");
    assert_eq!(
        bridge.smu.debug_messages,
        vec![(DEBUGSMC_MSG_MODE1_RESET, 0)],
        "SMU debug mailbox received Mode1 reset"
    );
    assert_eq!(bridge.card.borrow()[&(REG_HELPER as u32)], HELPER_VALUE, "VBIOS asic_init ran unconditionally after Mode1");
    assert_eq!(bound.ip_status.iter().filter(|status| status.hw).count(), blocks);
    assert!(bound.smu.manager.dpm_enabled);
    assert!(bound.submit.accel_working);
    for id in 0..NUM_RINGS {
        assert_eq!(bound.submit.is_ready(id), id != RING_KIQ, "ring {id} ready after Mode1 resume");
    }

    remove(&mut bridge, &mut bound);
    assert_no_live_owners();
}

#[test]
fn probe_runs_the_vcn_and_jpeg_ib_tests_and_leaves_every_video_instance_gated() {
    use slate_xtx::submit::state::VIDEO_RINGS;

    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut bridge = FakeBridge::with_image(None);
    let (bound, _) = recovery_device(&mut bridge);

    // amdgpu_vcn_unified_ring_test_ib per instance: encode open and close, then decode
    // create and destroy messages, each behind the unified checksum and engine info.
    for instance in 0..2u32 {
        let ibs: Vec<&Vec<u32>> =
            bridge.gpu.video_ibs.iter().filter(|(ring, _, _)| *ring == instance).map(|(_, _, ib)| ib).collect();
        assert_eq!(ibs.len(), 4, "instance {instance}");
        let engines: Vec<u32> = ibs.iter().map(|ib| ib[6]).collect();
        assert_eq!(engines, vec![2, 2, 3, 3]);
        for ib in &ibs {
            assert_eq!((ib[1], ib[5]), (0x3000_0002, 0x3000_0001));
            let packed = ib[3] as usize;
            assert_eq!(ib.len(), 4 + packed, "firmware must not parse allocation padding");
            let sum = ib[4..4 + packed].iter().fold(0u32, |sum, word| sum.wrapping_add(*word));
            assert_eq!(ib[2], sum, "checksum of the packed dwords");
        }
        assert_eq!((ibs[0][20], ibs[1][20]), (0x0800_0001, 0x0800_0002), "initialize, then close");
        assert_eq!(ibs[2][10], 1, "decode buffer with a message");
    }
    let jpeg: Vec<&Vec<u32>> =
        bridge.gpu.video_ibs.iter().filter(|(ring, _, _)| *ring == 2).map(|(_, _, ib)| ib).collect();
    assert_eq!(jpeg.len(), 1);
    assert_eq!(jpeg[0][1], 0xDEAD_BEEF, "the pitch write amdgpu_jpeg_dec_ring_test_ib checks");
    assert_eq!(bound.submit.power_gated, VIDEO_RINGS, "the idle work's state after the tests");
}

#[test]
fn a_video_job_waits_for_begin_use_and_the_idle_work_gates_the_instance_again() {
    use slate_xtx::device::probe::{service_jobs, with_submission};
    use slate_xtx::device::video::{self, VIDEO_IDLE_TIMEOUT_MS};
    use slate_xtx::ip::smu13::{PPSMC_MSG_POWER_DOWN_VCN, PPSMC_MSG_POWER_UP_VCN, PPSMC_MSG_SET_WORKLOAD_MASK};
    use slate_xtx::submit::ib::{write_ib, JobDesc};
    use slate_xtx::submit::ring::IbRef;
    use slate_xtx::submit::state::RING_VCN0;

    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut bridge = FakeBridge::with_image(None);
    let (mut bound, _) = recovery_device(&mut bridge);
    let ups = bridge.smu.sent(PPSMC_MSG_POWER_UP_VCN).len();
    const VIDEO_WORKLOAD: u32 = 1 << 3;

    let fence = with_submission(&mut bridge, &mut bound, |hw, s, sched, _, objects| {
        let ib = s.alloc_ib(8).unwrap();
        write_ib(hw, &ib, &[slate_xtx::ip::vcn4::ENC_CMD_NO_OP; 8]).unwrap();
        let desc = JobDesc::direct(IbRef { gpu_address: ib.gpu, length_dw: 8, flags: 0 });
        sched.push_kernel(objects, RING_VCN0, &desc, ib).unwrap()
    })
    .unwrap();

    // The instance is gated: the scheduler keeps the job and asks for begin_use.
    service_jobs(&mut bridge, &mut bound, &mut |_| {}).unwrap();
    assert!(bound.sched.oldest_inflight(&bound.submit, RING_VCN0).is_none());
    assert_eq!(bound.submit.wants_ungate, 1 << RING_VCN0);
    assert_eq!(video::begin_use(&mut bridge, &mut bound, 0).unwrap(), 1 << RING_VCN0);
    assert!(!bound.vcn.is_gated(0) && bound.vcn.is_gated(1));
    assert_eq!(bridge.smu.sent(PPSMC_MSG_POWER_UP_VCN).len(), ups + 1);
    assert!(bound.vcn.workload_profile_active);
    assert!(bridge.smu.sent(PPSMC_MSG_SET_WORKLOAD_MASK).last().unwrap() & VIDEO_WORKLOAD != 0);

    // end_use stamps the ring; the job finishes on the model.
    assert!(video::mark_used(&mut bound, 10_000));
    service_jobs(&mut bridge, &mut bound, &mut |_| {}).unwrap();
    assert!(bound.sched.is_signaled(&fence));

    // Within the timeout the work comes back for the rest; after it the instance gates
    // and the video workload goes once no VCN instance is ungated.
    assert_eq!(video::idle(&mut bridge, &mut bound, 10_400), Some(VIDEO_IDLE_TIMEOUT_MS - 400));
    assert!(!bound.vcn.is_gated(0));
    assert_eq!(video::idle(&mut bridge, &mut bound, 11_000), None);
    assert!(bound.vcn.is_gated(0) && bound.submit.is_power_gated(RING_VCN0));
    assert_eq!(bridge.smu.sent(PPSMC_MSG_POWER_DOWN_VCN).last(), Some(&0));
    assert!(!bound.vcn.workload_profile_active);
    assert_eq!(bridge.smu.sent(PPSMC_MSG_SET_WORKLOAD_MASK).last().unwrap() & VIDEO_WORKLOAD, 0);

    // A reset in progress leaves the blocks alone and asks to look again later.
    bound.recovery.in_progress = true;
    assert_eq!(video::idle(&mut bridge, &mut bound, 20_000), Some(VIDEO_IDLE_TIMEOUT_MS));
    bound.submit.wants_ungate = 1 << RING_VCN0;
    assert_eq!(video::begin_use(&mut bridge, &mut bound, 20_000), Ok(0));
    assert!(bound.vcn.is_gated(0));
    bound.recovery.in_progress = false;
}

#[test]
fn user_jpeg_jobs_run_checked_copies_and_vcn_streams_beyond_hevc_move_to_instance_zero() {
    use slate_xtx::device::probe::{service_jobs, with_submission};
    use slate_xtx::device::video;
    use slate_xtx::ip::jpeg4::{packetj, PACKETJ_TYPE0};
    use slate_xtx::submit::cs::{self, CsBuffers, CsIb, CsParsed, Plan, Prepared, VcnCheck};
    use slate_xtx::submit::ctx::{Caller, HW_IP_VCN_ENC, HW_IP_VCN_JPEG, PRIORITY_NORMAL};
    use slate_xtx::submit::sched::VmBinding;
    use slate_xtx::submit::state::{RING_JPEG, RING_VCN0};

    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut bridge = FakeBridge::with_image(None);
    let (mut bound, _) = recovery_device(&mut bridge);
    let caller = Caller { file: 1, may_raise_priority: false };
    let ctx = bound.contexts.alloc(&caller, PRIORITY_NORMAL).unwrap();
    let vm = VmBinding { vm_id: 2, pd_address: 0x1000, generation: 1 };

    // One JPEG IB whose copy writes the pitch register: the job runs the kernel's copy.
    let words = [packetj(0x401f, 0, 0, PACKETJ_TYPE0), 0x1234_5678, 0x6000_0000, 0];
    let mut staged = words.to_vec();
    let mut ibs = vec![CsIb { flags: 0, va: 0x40_0000, bytes: 16, engine: (HW_IP_VCN_JPEG, 0, 0) }];
    let mut post = vec![slate_xtx::submit::sync::PostDep::default(); 1];
    let parsed = CsParsed { ctx_id: ctx, num_ibs: 1, ..CsParsed::default() };
    let prepared = Prepared { vm, ..Prepared::default() };
    let mut plan = Box::new(Plan::default());
    let mut bufs = CsBuffers { ibs: &mut ibs, deps: &mut [], post: &mut post, foreign: &mut [], staged: &mut staged };

    let jpeg = with_submission(&mut bridge, &mut bound, |hw, s, sched, contexts, objects| {
        cs::plan_submit(sched, contexts, objects, &caller, &parsed, &bufs, &prepared, &mut plan)?;
        cs::push_submit(sched, contexts, s, hw, objects, &caller, &parsed, &mut bufs, &prepared, &plan)
    })
    .unwrap()
    .unwrap();
    assert_eq!(bound.submit.wants_ungate, 1 << RING_JPEG, "JPEG is gated until begin_use");
    let before = bridge.gpu.video_ibs.len();
    video::begin_use(&mut bridge, &mut bound, 0).unwrap();
    let (ring, vmid, ran) = bridge.gpu.video_ibs[before].clone();
    assert_eq!(ring, 2);
    assert_eq!(ran, words.to_vec());
    assert!(vmid & 0xF != 0, "the copy runs in the submitter's VMID");
    service_jobs(&mut bridge, &mut bound, &mut |_| {}).unwrap();
    assert!(bound.sched.is_signaled(&jpeg.leader.unwrap()));

    // JPEG and VCN write no user fence.
    let with_fence = CsParsed { user_fence: Some((1, 0)), ..parsed };
    let refused = with_submission(&mut bridge, &mut bound, |_, _, sched, contexts, objects| {
        cs::plan_submit(sched, contexts, objects, &caller, &with_fence, &bufs, &prepared, &mut plan)
    })
    .unwrap();
    assert_eq!(refused, Err(Error::InvalidArgument));

    // A VCN entity on instance 1 with an AV1 stream moves to instance 0; on instance 0
    // nothing is checked, as upstream lets instance 0 decode anything.
    let busy = bound.contexts.alloc(&caller, PRIORITY_NORMAL).unwrap();
    let av1 = bound.contexts.alloc(&caller, PRIORITY_NORMAL).unwrap();
    let vcn_ib = |ctx: u32| (CsIb { flags: 0, va: 0x40_0000, bytes: 64, engine: (HW_IP_VCN_ENC, 0, 0) }, ctx);
    let plan_for = |bridge: &mut FakeBridge, bound: &mut ProbedDevice, ctx: u32, check: VcnCheck| {
        let (ib, ctx) = vcn_ib(ctx);
        let mut ibs = vec![ib];
        let parsed = CsParsed { ctx_id: ctx, num_ibs: 1, ..CsParsed::default() };
        let prepared = Prepared { vm, vcn: check, ..Prepared::default() };
        let bufs = CsBuffers { ibs: &mut ibs, deps: &mut [], post: &mut [], foreign: &mut [], staged: &mut [] };
        let mut plan = Box::new(Plan::default());
        let planned = with_submission(bridge, bound, |_, _, sched, contexts, objects| {
            cs::plan_submit(sched, contexts, objects, &caller, &parsed, &bufs, &prepared, &mut plan)
        })
        .unwrap();
        (planned, plan)
    };

    // The first VCN entity takes instance 0 (least loaded), the next instance 1.
    let (planned, plan) = plan_for(&mut bridge, &mut bound, busy, VcnCheck::Invalid(Error::InvalidArgument));
    assert_eq!(planned, Ok(()), "instance 0 skips the check");
    let busy_entity = plan.gang[0].unwrap().0;
    assert_eq!(bound.sched.entity_ring(busy_entity), Some(RING_VCN0));
    bound.sched.restrict_entity(busy_entity, 1 << RING_VCN0);
    let queue_on_busy = |bridge: &mut FakeBridge, bound: &mut ProbedDevice| {
        with_submission(bridge, bound, |hw, s, sched, _, objects| {
            let ib = s.alloc_ib(8).unwrap();
            slate_xtx::submit::ib::write_ib(hw, &ib, &[0; 8]).unwrap();
            let desc = slate_xtx::submit::ib::JobDesc::direct(slate_xtx::submit::ring::IbRef {
                gpu_address: ib.gpu,
                length_dw: 8,
                flags: 0,
            });
            sched.push_kernel(objects, RING_VCN0, &desc, ib).unwrap()
        })
        .unwrap()
    };
    let _ = queue_on_busy(&mut bridge, &mut bound);

    let (planned, plan) = plan_for(&mut bridge, &mut bound, av1, VcnCheck::FirstInstance);
    assert_eq!(planned, Ok(()));
    let av1_entity = plan.gang[0].unwrap().0;
    assert_eq!(plan.vcn_limit, Some(av1_entity), "bound to instance 1, so it must move");
    assert_eq!(bound.sched.entity_ring(av1_entity), Some(RING_VCN0 + 1));
    let (planned, _) = plan_for(&mut bridge, &mut bound, av1, VcnCheck::Invalid(Error::InvalidArgument));
    assert_eq!(planned, Err(Error::InvalidArgument), "malformed messages fail on instance 1");

    // push_submit applies the move: the entity's next job binds to instance 0.
    bound.sched.restrict_entity(av1_entity, 1 << RING_VCN0);
    assert_eq!(bound.sched.entity_ring(av1_entity), None);
    assert_eq!(bound.sched.bind_entity(av1_entity), Some(RING_VCN0));
}

#[test]
fn info_queries_answer_from_the_bound_device() {
    use slate_xtx::device::info;
    use slate_xtx::regs::smuio_13_0_6 as smuio;
    use slate_xtx::uapi::info::{self as uapi, DeviceFacts, InfoRequest, Reply, MAX_REPLY_BYTES};

    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut bridge = FakeBridge::with_image(None);
    let (mut bound, _) = recovery_device(&mut bridge);
    let mut facts = Box::new(DeviceFacts::default());
    info::snapshot(&mut bridge, &bound, &mut facts);

    assert!(facts.accel_working && facts.dpm_enabled);
    assert_eq!((facts.device_id, facts.vcn_instances, facts.vcn_harvest_mask), (PCI_DEVICE_ID_NAVI31 as u32, 2, 0));
    assert_eq!(facts.rings.vcn_enc, 2);
    assert_eq!(facts.rings.jpeg, 1);
    assert_eq!(facts.uvd_version, uapi::ip_version(4, 0, 0));
    assert_eq!(facts.gc_version, uapi::ip_version(11, 0, 0));
    assert_eq!(facts.firmware.sdma_instances, 2);
    assert!(facts.allowed_registers.iter().all(|dword| *dword != 0), "every soc21 register resolves");

    let mut out = vec![0u8; MAX_REPLY_BYTES];
    let ask = |bridge: &mut FakeBridge, bound: &mut ProbedDevice, facts: &DeviceFacts, out: &mut [u8], query, words| {
        let request = InfoRequest { return_pointer: 0x1000, return_size: 512, query, words };
        info::answer(bridge, bound, &request, facts, out, &mut |_| Err(Error::InvalidArgument))
    };

    let reply = ask(&mut bridge, &mut bound, &facts, &mut out, uapi::INFO_HW_IP_INFO, [7, 0, 0, 0]).unwrap();
    assert_eq!(reply, Reply::Bytes(40));
    assert_eq!(u32::from_le_bytes(out[24..28].try_into().unwrap()), 1);

    // TIMESTAMP reads the SMUIO golden TSC, upper half first.
    let upper = resolve(&bound.ip_map, smuio::GOLDEN_TSC_COUNT_UPPER, 0).unwrap();
    let lower = resolve(&bound.ip_map, smuio::GOLDEN_TSC_COUNT_LOWER, 0).unwrap();
    bridge.registers.insert(upper, 0x12);
    bridge.registers.insert(lower, 0x3456_789A);
    ask(&mut bridge, &mut bound, &facts, &mut out, uapi::INFO_TIMESTAMP, [0; 4]).unwrap();
    assert_eq!(u64::from_le_bytes(out[..8].try_into().unwrap()), 0x12_3456_789A);

    // READ_MMR_REG reads GRBM_STATUS2 with GFX held out of GFXOFF; a reset makes it wait.
    let grbm = resolve(&bound.ip_map, slate_xtx::regs::gc_11_0_0::GRBM_STATUS2, 0).unwrap();
    bridge.registers.insert(grbm, 0x0000_3028);
    ask(&mut bridge, &mut bound, &facts, &mut out, uapi::INFO_READ_MMR_REG, [grbm, 1, 0xFFFF_FFFF, 0]).unwrap();
    assert_eq!(u32::from_le_bytes(out[..4].try_into().unwrap()), 0x0000_3028);
    bound.recovery.in_progress = true;
    let waiting = ask(&mut bridge, &mut bound, &facts, &mut out, uapi::INFO_READ_MMR_REG, [grbm, 1, 0xFFFF_FFFF, 0]);
    assert_eq!(waiting, Err(Error::Again));
    bound.recovery.in_progress = false;

    // The VBIOS image the device kept is what VBIOS_IMAGE copies.
    assert_eq!(facts.vbios_size as usize, bound.vbios.unwrap().length);
    let mut image = vec![0u8; 16];
    assert_eq!(info::read_vbios(&mut bridge, &bound, 0, &mut image), Ok(16));
    assert_eq!(&image[..2], &[0x55, 0xAA]);
}

#[test]
fn alternating_graphics_clients_reuse_bindings_and_flush_on_changes() {
    use slate_xtx::device::probe::service_jobs;
    use slate_xtx::submit::cs::{CsIb, Prepared};
    use slate_xtx::submit::ctx::{Caller, HW_IP_GFX, PRIORITY_NORMAL};
    use slate_xtx::submit::sched::VmBinding;
    use slate_xtx::submit::state::RING_GFX0;

    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut bridge = FakeBridge::with_image(None);
    let (mut bound, ib) = recovery_device(&mut bridge);
    let clients: Vec<_> = (1..=8)
        .map(|file| {
            let caller = Caller { file, may_raise_priority: false };
            let ctx = bound.contexts.alloc(&caller, PRIORITY_NORMAL).unwrap();
            (caller, ctx)
        })
        .collect();
    let gfx = CsIb { flags: 0, va: ib, bytes: 20, engine: (HW_IP_GFX, 0, 0) };
    let mut dispatch = |index: usize, generation: u64, root: u64| {
        let (caller, ctx) = &clients[index];
        let vm = VmBinding { vm_id: u64::from(caller.file) + 1, pd_address: root, generation };
        let prepared = Prepared { vm, ..Prepared::default() };
        let before = bound.submit.ring(RING_GFX0).unwrap().fence.sync_seq();
        let job = submit_cs(&mut bridge, &mut bound, caller, *ctx, &[gfx], &[], vec![], &prepared).unwrap();
        service_jobs(&mut bridge, &mut bound, &mut |_| {}).unwrap();
        assert!(bound.sched.is_signaled(&job.leader.unwrap()));
        // Each submission emits one completion fence and each VM flush one extra fence.
        bound.submit.ring(RING_GFX0).unwrap().fence.sync_seq() - before - 1
    };

    let flushes: u32 = (0..120).map(|i| dispatch(i % 2, 1, 0x1000 << (i % 2))).sum();
    assert_eq!(flushes, 2);
    for index in 2..7 {
        assert_eq!(dispatch(index, 1, 0x1000 << index), 1);
    }
    // Refresh the first client. The eighth should displace the second.
    assert_eq!(dispatch(0, 1, 0x1000), 0);
    assert_eq!(dispatch(7, 1, 0x80000), 1);
    assert_eq!(dispatch(0, 1, 0x1000), 0);
    assert_eq!(dispatch(1, 1, 0x2000), 1);
    assert_eq!(dispatch(0, 2, 0x1000), 1);
    assert_eq!(dispatch(0, 2, 0x1000), 0);
    assert_eq!(dispatch(0, 2, 0x90000), 1);

    // A reset may discard the packets that established the cached binding.
    slate_xtx::device::probe::with_submission(&mut bridge, &mut bound, |hw, s, sched, _, objects| {
        sched.recover_ring_after_queue_reset(hw, s, objects, RING_GFX0, None, 0, &mut |_| {}).unwrap();
    })
    .unwrap();
    let (caller, ctx) = &clients[0];
    let vm = VmBinding { vm_id: 2, pd_address: 0x90000, generation: 2 };
    let prepared = Prepared { vm, ..Prepared::default() };
    let before = bound.submit.ring(RING_GFX0).unwrap().fence.sync_seq();
    submit_cs(&mut bridge, &mut bound, caller, *ctx, &[gfx], &[], vec![], &prepared).unwrap();
    assert_eq!(bound.submit.ring(RING_GFX0).unwrap().fence.sync_seq(), before + 2);
    service_jobs(&mut bridge, &mut bound, &mut |_| {}).unwrap();
    remove(&mut bridge, &mut bound);
}

#[test]
fn coherent_graphics_queue_wraps_and_completes_without_cpu_hdp_posts() {
    use slate_xtx::device::probe::with_submission;
    use slate_xtx::submit::host::host_offset;
    use slate_xtx::submit::ib::{schedule, JobDesc};
    use slate_xtx::submit::read_vram64;
    use slate_xtx::submit::ring::IbRef;
    use slate_xtx::submit::state::RING_GFX0;

    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut bridge = FakeBridge::with_image(None);
    let (mut bound, ib) = recovery_device(&mut bridge);
    let base = bridge.psp.host.as_ref().unwrap().0;
    bridge.hdp_posts = 0;
    with_submission(&mut bridge, &mut bound, |hw, submit, _, _, _| {
        let ring = submit.ring_mut(RING_GFX0).unwrap();
        assert_eq!(ring.gpu_addr, base + host_offset(ring.vram_offset).unwrap());
        assert_eq!(host_offset(ring.wptr_vram).unwrap() % 8, 0);
        let start = ring.wptr;
        let job = JobDesc::direct(IbRef { gpu_address: ib, length_dw: 5, flags: 0 });
        for _ in 0..160 {
            let seq = schedule(hw, ring, &job).unwrap();
            assert_eq!(ring.fence.read_seq(hw).unwrap(), seq);
            assert_eq!(read_vram64(hw, ring.wptr_vram).unwrap(), ring.wptr);
        }
        assert!(ring.wptr - start >= 2 * (u64::from(ring.buf_mask) + 1));
    })
    .unwrap();
    assert_eq!(bridge.hdp_posts, 0);
    remove(&mut bridge, &mut bound);
}

#[test]
fn vram_graphics_queue_posts_commands_and_pointer_before_returning() {
    use slate_xtx::ip::gfx11_rings::GFX_FUNCS;
    use slate_xtx::submit::ring::Ring;

    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut bridge = FakeBridge::with_image(None);
    let map = reference_map();
    let mut hw = ModelHw { bridge: &mut bridge, map: &map };
    let mut ring = Ring::empty(&GFX_FUNCS);
    ring.vram_offset = 0x1000;
    ring.wptr_vram = 0x4000;
    ring.max_dw = 1024;
    ring.buf_mask = 2047;
    ring.ptr_mask = u64::MAX;
    ring.alloc(64).unwrap();
    ring.write(GFX_FUNCS.nop);
    ring.commit(&mut hw).unwrap();
    assert_eq!(bridge.hdp_posts, 2);
}

#[test]
fn requested_cache_sync_precedes_the_vm_switch_on_gfx_and_compute() {
    use slate_xtx::device::probe::with_submission;
    use slate_xtx::ip::pm4::{packet3, ACQUIRE_MEM, PFP_SYNC_ME, WAIT_REG_MEM};
    use slate_xtx::submit::ib::{schedule, JobDesc, IB_FLAG_EMIT_MEM_SYNC};
    use slate_xtx::submit::ring::IbRef;
    use slate_xtx::submit::state::{RING_COMPUTE0, RING_GFX0};

    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut bridge = FakeBridge::with_image(None);
    let (mut bound, ib) = recovery_device(&mut bridge);
    with_submission(&mut bridge, &mut bound, |hw, submit, _, _, _| {
        for id in [RING_GFX0, RING_COMPUTE0] {
            let ring = submit.ring_mut(id).unwrap();
            for flags in [0, IB_FLAG_EMIT_MEM_SYNC] {
                let mut job = JobDesc::direct(IbRef { gpu_address: ib, length_dw: 5, flags });
                job.vmid = 1;
                job.vm_flush = Some(0x1001);
                let start = ring.wptr;
                schedule(hw, ring, &job).unwrap();
                let word = |hw: &mut _, offset: u64| {
                    let at = ring.vram_offset + ((start + offset) & u64::from(ring.buf_mask)) * 4;
                    slate_xtx::submit::read_vram32(hw, at).unwrap()
                };
                let wait = if flags == 0 {
                    0
                } else {
                    assert_eq!(word(hw, 0), packet3(ACQUIRE_MEM, 6));
                    if id == RING_GFX0 {
                        assert_eq!(word(hw, 8), packet3(PFP_SYNC_ME, 0));
                        10
                    } else {
                        8
                    }
                };
                assert_eq!(word(hw, wait), packet3(WAIT_REG_MEM, 5));
            }
        }
    })
    .unwrap();
}

#[test]
fn sdma_jobs_emit_mem_sync_around_ib_and_vm_flush_emits_cache_sync() {
    use slate_xtx::device::probe::with_submission;
    use slate_xtx::ip::pm4::{packet3, ACQUIRE_MEM, RELEASE_MEM, RELEASE_MEM_GCR_GL2_INV};
    use slate_xtx::ip::sdma6::{OP_FENCE, OP_GCR_REQ, OP_INDIRECT};
    use slate_xtx::submit::copy::{submit_engine, EngineOp};
    use slate_xtx::submit::ib::{schedule, JobDesc, IB_FLAG_EMIT_MEM_SYNC};
    use slate_xtx::submit::ring::IbRef;
    use slate_xtx::submit::state::{RING_GFX0, RING_SDMA0};

    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut bridge = FakeBridge::with_image(None);
    let (mut bound, ib) = recovery_device(&mut bridge);
    with_submission(&mut bridge, &mut bound, |hw, submit, sched, _, objects| {
        // 1. Copy-engine SDMA job must emit OP_GCR_REQ before IB and after IB before OP_FENCE.
        let sdma_start = submit.ring_mut(RING_SDMA0).unwrap().wptr;
        submit_engine(sched, submit, hw, objects, EngineOp::Fill { destination: ib, value: 0 }, 256).unwrap();
        let ring = submit.ring_mut(RING_SDMA0).unwrap();
        let sdma_end = ring.wptr;
        let mut words = Vec::new();
        for at in sdma_start..sdma_end {
            let offset = ring.vram_offset + (at & u64::from(ring.buf_mask)) * 4;
            words.push(slate_xtx::submit::read_vram32(hw, offset).unwrap());
        }
        let fence_hdr = OP_FENCE | (3 << 16);
        let pre_sync = words.iter().position(|&w| w == OP_GCR_REQ).expect("pre-IB SDMA GCR");
        let ib_pos = words[pre_sync + 5..]
            .iter()
            .position(|&w| w == OP_INDIRECT)
            .map(|p| pre_sync + 5 + p)
            .expect("SDMA IB");
        let post_sync = words[ib_pos + 6..]
            .iter()
            .position(|&w| w == OP_GCR_REQ)
            .map(|p| ib_pos + 6 + p)
            .expect("post-IB GCR");
        let fence_pos = words[ib_pos + 6..]
            .iter()
            .position(|&w| w == fence_hdr)
            .map(|p| ib_pos + 6 + p)
            .expect("SDMA fence");
        assert!(pre_sync < ib_pos);
        assert!(ib_pos < post_sync && post_sync < fence_pos);

        // 2. GFX job with vm_flush must always emit ACQUIRE_MEM after the VM flush
        // (even when IB_FLAG_EMIT_MEM_SYNC is set, as RADV Vulkan does) and invalidate GL2 on fence.
        let gfx = submit.ring_mut(RING_GFX0).unwrap();
        let gfx_start = gfx.wptr;
        let mut job = JobDesc::direct(IbRef { gpu_address: ib, length_dw: 5, flags: IB_FLAG_EMIT_MEM_SYNC });
        job.vmid = 2;
        job.vm_flush = Some(0x2001);
        schedule(hw, gfx, &job).unwrap();
        let gfx_end = gfx.wptr;
        let mut gfx_words = Vec::new();
        for at in gfx_start..gfx_end {
            let offset = gfx.vram_offset + (at & u64::from(gfx.buf_mask)) * 4;
            gfx_words.push(slate_xtx::submit::read_vram32(hw, offset).unwrap());
        }
        let syncs = gfx_words.iter().filter(|&&w| w == packet3(ACQUIRE_MEM, 6)).count();
        assert_eq!(syncs, 2, "VM flush must emit post-flush ACQUIRE_MEM even when IB0 synced pre-switch");
        let release = gfx_words.iter().rposition(|&w| w == packet3(RELEASE_MEM, 6)).expect("GFX fence");
        assert_ne!(gfx_words[release + 1] & RELEASE_MEM_GCR_GL2_INV, 0, "GFX fence must invalidate GL2");
    })
    .unwrap();
}

#[test]
fn secure_ibs_run_only_on_rings_that_take_them_and_switch_the_tmz_frame() {
    use slate_xtx::device::probe::with_submission;
    use slate_xtx::ip::pm4::{packet3, FRAME_CONTROL, FRAME_TMZ};
    use slate_xtx::submit::cs::{self, CsBuffers, CsIb, CsParsed, Plan, Prepared};
    use slate_xtx::submit::ctx::{Caller, HW_IP_DMA, HW_IP_GFX, HW_IP_VCN_ENC, HW_IP_VCN_JPEG, PRIORITY_NORMAL};
    use slate_xtx::submit::ib::{schedule, JobDesc, IB_FLAG_SECURE};
    use slate_xtx::submit::ring::IbRef;
    use slate_xtx::submit::sched::VmBinding;
    use slate_xtx::submit::state::{RING_GFX0, RING_SDMA0};

    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut bridge = FakeBridge::with_image(None);
    let (mut bound, ib) = recovery_device(&mut bridge);
    assert!(bound.submit.gfx[0].funcs.secure_submission_supported);
    assert!(!bound.submit.vcn[0].funcs.secure_submission_supported, "TMZ is off on GC 11.0.0");
    const { assert!(!slate_xtx::ip::gmc11::TMZ_ENABLED) };

    let caller = Caller { file: 1, may_raise_priority: false };
    let ctx = bound.contexts.alloc(&caller, PRIORITY_NORMAL).unwrap();
    let vm = VmBinding { vm_id: 2, pd_address: 0x1000, generation: 1 };
    let prepared = Prepared { vm, ..Prepared::default() };
    let plan = |bridge: &mut FakeBridge, bound: &mut ProbedDevice, ip: u32| {
        let mut ibs = vec![CsIb { flags: IB_FLAG_SECURE, va: ib, bytes: 20, engine: (ip, 0, 0) }];
        let parsed = CsParsed { ctx_id: ctx, num_ibs: 1, ..CsParsed::default() };
        let bufs = CsBuffers { ibs: &mut ibs, deps: &mut [], post: &mut [], foreign: &mut [], staged: &mut [] };
        let mut plan = Box::new(Plan::default());
        with_submission(bridge, bound, |_, _, sched, contexts, objects| {
            cs::plan_submit(sched, contexts, objects, &caller, &parsed, &bufs, &prepared, &mut plan)
        })
        .unwrap()
    };
    assert_eq!(plan(&mut bridge, &mut bound, HW_IP_GFX), Ok(()));
    for ip in [HW_IP_DMA, HW_IP_VCN_ENC, HW_IP_VCN_JPEG] {
        assert_eq!(plan(&mut bridge, &mut bound, ip), Err(Error::InvalidArgument), "ip {ip}");
    }

    // amdgpu_ib_schedule: the frame starts in the first IB's TMZ state and switches where
    // the next IB differs; a ring without secure support refuses the job.
    let (words, refused) = with_submission(&mut bridge, &mut bound, |hw, s, _, _, _| {
        let ring = s.ring_mut(RING_GFX0).unwrap();
        let start = ring.wptr;
        let mut job = JobDesc::direct(IbRef { gpu_address: ib, length_dw: 5, flags: 0 });
        job.ibs[1] = IbRef { gpu_address: ib, length_dw: 5, flags: IB_FLAG_SECURE };
        job.num_ibs = 2;
        schedule(hw, ring, &job).unwrap();
        let mut words = Vec::new();
        for index in start..ring.wptr {
            let at = ring.vram_offset + (index & ring.buf_mask as u64) * 4;
            words.push(slate_xtx::submit::read_vram32(hw, at).unwrap());
        }
        let sdma = s.ring_mut(RING_SDMA0).unwrap();
        (words, schedule(hw, sdma, &JobDesc::direct(IbRef { gpu_address: ib, length_dw: 5, flags: IB_FLAG_SECURE })))
    })
    .unwrap();
    let frames: Vec<u32> =
        words.windows(2).filter(|pair| pair[0] == packet3(FRAME_CONTROL, 0)).map(|pair| pair[1]).collect();
    let tmz: Vec<bool> = frames.iter().map(|frame| frame & FRAME_TMZ != 0).collect();
    assert_eq!(tmz, vec![false, false, true, true], "start, end, then a secure start and end: {frames:x?}");
    assert_eq!(refused, Err(Error::InvalidArgument));
}

#[test]
fn vcnfw_log_puts_a_firmware_log_after_fw_shared_and_debugfs_reads_it_once() {
    use slate_xtx::device::video::read_fw_log;
    use slate_xtx::ip::vcn4::FW_LOG_SIZE;
    use slate_xtx::submit::GpuMemory;

    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut bridge = FakeBridge { vcnfw_log: true, ..FakeBridge::with_image(None) };
    let (mut bound, _) = recovery_device(&mut bridge);
    assert!(bound.vcn.policy.fw_log);
    let buffers = bound.vcn.instances[1].buffers.unwrap();
    assert_eq!(buffers.log_bytes, FW_LOG_SIZE);
    assert_eq!(buffers.log_vram(), buffers.vcpu_vram + buffers.vcpu_bytes() - FW_LOG_SIZE as u64);

    // vcn_v4_0_fw_shared_init with amdgpu_vcn_fwlog_init: the logging flag, the log's
    // address and size in fw_shared, and an empty log behind its 20-byte header.
    let read = |bridge: &mut FakeBridge, bound: &mut ProbedDevice, at: u64| {
        slate_xtx::device::probe::with_submission(bridge, bound, |hw, _, _, _, _| {
            slate_xtx::submit::read_vram32(hw, at).unwrap()
        })
        .unwrap()
    };
    let shared = buffers.fw_shared_vram;
    assert_ne!(read(&mut bridge, &mut bound, shared) & 1 << 10, 0);
    assert_eq!(read(&mut bridge, &mut bound, shared + 32) & 0xFF, 1);
    let address =
        read(&mut bridge, &mut bound, shared + 36) as u64 | (read(&mut bridge, &mut bound, shared + 40) as u64) << 32;
    assert_eq!(address, buffers.log_gpu());
    assert_eq!(read(&mut bridge, &mut bound, shared + 44), FW_LOG_SIZE);
    let log = buffers.log_vram();
    assert_eq!((read(&mut bridge, &mut bound, log), read(&mut bridge, &mut bound, log + 4)), (20, 20));

    // The firmware appends a line; one read takes it and moves the read pointer.
    slate_xtx::device::probe::with_submission(&mut bridge, &mut bound, |hw, _, _, _, _| {
        hw.write_vram(log + 20, b"vcn up\n").unwrap();
        slate_xtx::submit::write_vram32(hw, log + 4, 27).unwrap();
    })
    .unwrap();
    let mut out = [0u8; 64];
    assert_eq!(read_fw_log(&mut bridge, &mut bound, 1, &mut out), Ok(7));
    assert_eq!(&out[..7], b"vcn up\n");
    assert_eq!(read_fw_log(&mut bridge, &mut bound, 1, &mut out), Ok(0));
    assert_eq!(read(&mut bridge, &mut bound, log), 27);
}

// ---- TD05 soak: reloads and resets on the GPU model. SLATE_SOAK_RELOADS and
// SLATE_SOAK_RESETS set the counts (small by default so the suite stays quick; the soak
// selector raises them). Every cycle must leave each owner counter where it started.

fn soak_count(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|value| value.parse().ok()).unwrap_or(default)
}

fn live_owners() -> Vec<i64> {
    OWNER_KINDS.iter().map(|kind| live_count(*kind)).collect()
}

#[test]
fn soak_reloads_and_failed_probes_leave_no_owner_behind() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let reloads = soak_count("SLATE_SOAK_RELOADS", 3);
    let start = live_owners();

    for cycle in 0..reloads {
        // A full bring-up, a job on every engine class's first ring, then remove.
        let mut bridge = FakeBridge::with_image(None);
        let mut bound = run(&mut bridge, navi31(), 1).unwrap();
        slate_xtx::device::probe::service_jobs(&mut bridge, &mut bound, &mut |_| {}).unwrap();
        remove(&mut bridge, &mut bound);
        remove(&mut bridge, &mut bound);
        drop(bound);
        assert_eq!(live_owners(), start, "reload {cycle} left owners behind");

        // A probe that fails part-way (TD02's fault injection, one stage per cycle).
        let stages =
            [ProbeStage::RegistersMapped, ProbeStage::AtomScratch, ProbeStage::VramMapped, ProbeStage::DrmRegistered];
        let failing = stages[cycle % stages.len()];
        assert!(run(&mut FakeBridge::with_image(Some(failing)), navi31(), 1).is_err());
        assert_eq!(live_owners(), start, "failed probe at {failing:?} left owners behind");
    }
}

#[test]
fn soak_resets_leave_no_owner_behind() {
    use slate_xtx::device::probe::recovery_parts;

    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let resets = soak_count("SLATE_SOAK_RESETS", 5);
    let start = live_owners();
    let mut bridge = FakeBridge::with_image(None);
    let (mut bound, _) = recovery_device(&mut bridge);
    let bound_live = live_owners();

    let psp = resolve(&bound.ip_map, MP0_SMN_C2PMSG_35, 0).unwrap();
    bridge.card.borrow_mut().insert(psp, PSP_BOOTLOADER_READY);
    let next = bridge.next_buffer;
    for reset in 0..resets {
        bridge.card.borrow_mut().remove(&(REG_HELPER as u32));
        // Halt, realign every ring, re-init: the full reset's block cycle (RC08).
        let mut objects = bridge.objects();
        {
            let mut parts = recovery_parts(&mut bound).unwrap();
            let _ = parts.blocks.halt(&mut bridge, parts.submit);
            parts.sched.pause_all();
            parts.submit.force_complete_all_rings(
                &mut DeviceVram { bridge: &mut bridge },
                &mut objects,
                Some(Error::Canceled),
            );
        }
        {
            let mut parts = recovery_parts(&mut bound).unwrap();
            parts.blocks.reinit(&mut bridge, parts.submit).unwrap();
            parts.sched.resume_all();
        }
        drop(objects);
        assert_eq!(bridge.card.borrow().get(&(REG_HELPER as u32)), Some(&HELPER_VALUE));
        assert_eq!(bridge.next_buffer, next);
        assert_eq!(live_owners(), bound_live, "reset {reset} changed the live owners");
    }

    remove(&mut bridge, &mut bound);
    drop(bound);
    assert_eq!(live_owners(), start, "remove after {resets} resets left owners behind");
}

#[test]
fn delayed_graphics_submission_cannot_cross_vram_loss() {
    use slate_xtx::device::probe::with_submission;
    use slate_xtx::submit::cs::{self, CsBuffers, CsIb, CsParsed, Plan, Prepared};
    use slate_xtx::submit::ctx::{Caller, HW_IP_GFX, PRIORITY_NORMAL};

    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut bridge = FakeBridge::with_image(None);
    let (mut bound, _) = recovery_device(&mut bridge);
    let caller = Caller { file: 1, may_raise_priority: false };
    let id = bound.contexts.alloc(&caller, PRIORITY_NORMAL).unwrap();
    let mut ibs = [CsIb { flags: 0, va: 0x40_0000, bytes: 16, engine: (HW_IP_GFX, 0, 0) }];
    let mut bufs = CsBuffers { ibs: &mut ibs, deps: &mut [], post: &mut [], foreign: &mut [], staged: &mut [] };
    let parsed = CsParsed { ctx_id: id, num_ibs: 1, ..CsParsed::default() };
    let prepared = Prepared::default();
    let mut plan = Box::new(Plan::default());

    with_submission(&mut bridge, &mut bound, |hw, s, sched, contexts, objects| {
        cs::plan_submit(sched, contexts, objects, &caller, &parsed, &bufs, &prepared, &mut plan).unwrap();
        let before = sched.jobs_in_use();
        // A dependency wait releases the device lock between planning and fence publication.
        contexts.record_reset(None, true, false);
        let result = cs::push_submit(sched, contexts, s, hw, objects, &caller, &parsed, &mut bufs, &prepared, &plan);
        assert_eq!(result.err(), Some(Error::Canceled));
        assert_eq!(sched.jobs_in_use(), before);
    })
    .unwrap();
}

#[test]
fn delayed_graphics_submission_cannot_enter_recycled_context() {
    use slate_xtx::device::probe::with_submission;
    use slate_xtx::submit::cs::{self, CsBuffers, CsIb, CsParsed, Plan, Prepared};
    use slate_xtx::submit::ctx::{Caller, HW_IP_GFX, PRIORITY_NORMAL};

    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut bridge = FakeBridge::with_image(None);
    let (mut bound, _) = recovery_device(&mut bridge);
    let caller = Caller { file: 1, may_raise_priority: false };
    let id = bound.contexts.alloc(&caller, PRIORITY_NORMAL).unwrap();
    let mut ibs = [CsIb { flags: 0, va: 0x40_0000, bytes: 16, engine: (HW_IP_GFX, 0, 0) }];
    let mut bufs = CsBuffers { ibs: &mut ibs, deps: &mut [], post: &mut [], foreign: &mut [], staged: &mut [] };
    let parsed = CsParsed { ctx_id: id, num_ibs: 1, ..CsParsed::default() };
    let prepared = Prepared::default();
    let mut plan = Box::new(Plan::default());

    with_submission(&mut bridge, &mut bound, |hw, s, sched, contexts, objects| {
        cs::plan_submit(sched, contexts, objects, &caller, &parsed, &bufs, &prepared, &mut plan).unwrap();
        let before = sched.jobs_in_use();
        // A dependency wait releases the device lock between planning and fence publication.
        contexts.free(sched, objects, caller.file, id, &mut |_| {}).unwrap();
        assert_eq!(contexts.alloc(&caller, PRIORITY_NORMAL).unwrap(), id);
        contexts.entity(sched, objects, caller.file, id, (HW_IP_GFX, 0, 0)).unwrap();
        let result = cs::push_submit(sched, contexts, s, hw, objects, &caller, &parsed, &mut bufs, &prepared, &plan);
        assert_eq!(result.err(), Some(Error::Canceled));
        assert_eq!(sched.jobs_in_use(), before);
    })
    .unwrap();
}

#[test]
fn closing_context_keeps_newest_fence_pending_until_hardware_is_done() {
    use slate_xtx::device::probe::{service_jobs, with_submission};
    use slate_xtx::submit::cs::{CsIb, Prepared};
    use slate_xtx::submit::ctx::{Caller, HW_IP_GFX, PRIORITY_NORMAL};
    use slate_xtx::submit::state::RING_GFX0;
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut bridge = FakeBridge::with_image(None);
    let (mut bound, va) = recovery_device(&mut bridge);
    let caller = Caller { file: 1, may_raise_priority: false };
    let id = bound.contexts.alloc(&caller, PRIORITY_NORMAL).unwrap();
    let ib = CsIb { flags: 0, va, bytes: 20, engine: (HW_IP_GFX, 0, 0) };
    let mut push = |device: &mut ProbedDevice| {
        submit_cs(&mut bridge, device, &caller, id, &[ib], &[], vec![], &Prepared::default()).unwrap()
    };
    let running = push(&mut bound);
    bound.sched.pause_ring(RING_GFX0);
    let queued = push(&mut bound);
    with_submission(&mut bridge, &mut bound, |_, _, sched, contexts, objects| {
        contexts.free(sched, objects, caller.file, id, &mut |_| {}).unwrap();
        assert!(!sched.is_signaled(&running.leader.unwrap()));
        assert!(!sched.is_signaled(&queued.leader.unwrap()), "the newest fence protects the older job too");
    }).unwrap();
    bound.sched.resume_ring(RING_GFX0);
    service_jobs(&mut bridge, &mut bound, &mut |_| {}).unwrap();
    assert!(bound.sched.is_signaled(&running.leader.unwrap()));
    assert!(bound.sched.is_signaled(&queued.leader.unwrap()));
    assert_eq!(fence_state(queued.leader_dma.unwrap()), Some(Some(Error::Canceled.to_errno())));
    assert_eq!(bound.sched.jobs_in_use(), 0);
}

#[test]
fn dispatch_error_leaves_job_cancellable() {
    use slate_xtx::device::probe::with_submission;
    use slate_xtx::submit::{ib::JobDesc, sched::Priority, state::RING_GFX0};
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut bridge = FakeBridge::with_image(None);
    let (mut bound, _) = recovery_device(&mut bridge);
    with_submission(&mut bridge, &mut bound, |hw, s, sched, _, objects| {
        let entity = sched.create_entity(objects, Priority::Normal, 1 << RING_GFX0).unwrap();
        let bad = JobDesc::default();
        let fence = sched.push(objects, entity, &bad, None, &mut [], 0).unwrap();
        assert_eq!(sched.run(hw, s, objects), Err(Error::InvalidArgument));
        sched.kill_entity(objects, entity, &mut |_| {});
        assert!(sched.is_signaled(&fence));
        assert!(sched.destroy_entity(entity));
        assert_eq!(sched.jobs_in_use(), 0);
    }).unwrap();
}

#[test]
fn failed_gfx_staging_preserves_context_and_fence_for_retry() {
    use slate_xtx::device::probe::with_submission;
    use slate_xtx::submit::ib::{schedule, JobDesc};
    use slate_xtx::submit::ring::IbRef;
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut bridge = FakeBridge::with_image(None);
    let (mut bound, ib) = recovery_device(&mut bridge);
    with_submission(&mut bridge, &mut bound, |hw, s, _, _, _| {
        let ring = &mut s.gfx[0];
        let mut job = JobDesc::direct(IbRef { gpu_address: ib, length_dw: 5, flags: 0 });
        job.fence_context = 45;
        job.vmid = 1;
        job.vm_flush = Some(0x1001);
        let before = (ring.wptr, ring.current_ctx, ring.fence.sync_seq());
        let offset = ring.vram_offset;
        ring.vram_offset = u64::MAX - 0x10000;
        assert!(schedule(hw, ring, &job).is_err());
        ring.vram_offset = offset;
        assert_eq!((ring.wptr, ring.current_ctx, ring.fence.sync_seq()), before);
        assert_eq!(schedule(hw, ring, &job), Ok(before.2 + 2));
        assert_eq!(ring.current_ctx, 45);
    })
    .unwrap();
}

#[test]
fn resume_rebinds_the_same_vm_before_reusing_its_graphics_context() {
    use slate_xtx::device::probe::{resume_blocks, service_jobs, suspend_blocks};
    use slate_xtx::submit::cs::{CsIb, Prepared};
    use slate_xtx::submit::ctx::{Caller, HW_IP_GFX, PRIORITY_NORMAL};
    use slate_xtx::submit::sched::VmBinding;

    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut bridge = FakeBridge::with_image(None);
    let (mut bound, ib) = recovery_device(&mut bridge);
    let caller = Caller { file: 1, may_raise_priority: false };
    let ctx = bound.contexts.alloc(&caller, PRIORITY_NORMAL).unwrap();
    let gfx = CsIb { flags: 8, va: ib, bytes: 20, engine: (HW_IP_GFX, 0, 0) };
    let vm = VmBinding { vm_id: 2, pd_address: 0x1001, generation: 2 };
    let prepared = Prepared { vm, ..Prepared::default() };
    for pass in 0..4 {
        if pass == 2 {
            suspend_blocks(&mut bridge, &mut bound).unwrap();
            resume_blocks(&mut bridge, &mut bound).unwrap();
        }
        let job = submit_cs(&mut bridge, &mut bound, &caller, ctx, &[gfx], &[], vec![], &prepared).unwrap();
        let trace = bound.sched.dispatch_trace(&job.leader.unwrap()).unwrap();
        assert_eq!(trace.flush_fence.is_some(), pass % 2 == 0, "page directory on pass {pass}");
        assert_eq!(trace.context_switch, pass % 2 == 0, "context on pass {pass}");
        service_jobs(&mut bridge, &mut bound, &mut |_| {}).unwrap();
    }
    remove(&mut bridge, &mut bound);
}

#[test]
fn mes_nacked_gfx_reset_escalates_to_cp_restart_and_recovers_desktop() {
    use slate_xtx::device::probe::{recovery_parts, service_jobs};
    use slate_xtx::firmware::gates::GateInputs;
    use slate_xtx::recovery::ladder::{recover, ResetOutcome, ResetSource};
    use slate_xtx::reserve::pool::{reserve_pages, EmergencyPool, DEFAULT_RESERVE_MB};
    use slate_xtx::submit::cs::{CsIb, Prepared};
    use slate_xtx::submit::ctx::{Caller, HW_IP_GFX, PRIORITY_NORMAL};
    use slate_xtx::submit::state::RING_GFX0;

    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut bridge = FakeBridge::with_image(None);
    let (mut bound, ib) = recovery_device(&mut bridge);

    let guilty = Caller { file: 1, may_raise_priority: false };
    let desktop = Caller { file: 2, may_raise_priority: false };
    let guilty_ctx = bound.contexts.alloc(&guilty, PRIORITY_NORMAL).unwrap();
    let desktop_ctx = bound.contexts.alloc(&desktop, PRIORITY_NORMAL).unwrap();
    let gfx_ib = CsIb { flags: 0, va: ib, bytes: 20, engine: (HW_IP_GFX, 0, 0) };

    bridge.gpu.hung.insert(bound.submit.gfx[0].place.doorbell_index.unwrap());
    let hung = submit_cs(&mut bridge, &mut bound, &guilty, guilty_ctx, &[gfx_ib], &[], vec![], &Prepared::default()).unwrap();
    let shell = submit_cs(&mut bridge, &mut bound, &desktop, desktop_ctx, &[gfx_ib], &[], vec![], &Prepared::default()).unwrap();
    service_jobs(&mut bridge, &mut bound, &mut |_| {}).unwrap();
    let job = bound.sched.oldest_inflight(&bound.submit, RING_GFX0).unwrap();

    // MES processes OP_RESET and answers OP_QUERY_SCHEDULER_STATUS, but NACKs OP_RESET (status == 0).
    bridge.gpu.stall_gfx_until_reset = true;
    bridge.gpu.nack_gfx_reset = true;

    let target = reserve_pages(DEFAULT_RESERVE_MB);
    let mut pool = EmergencyPool::new(vec![0u64; target as usize], target).unwrap();
    pool.refill(&(1..=target).collect::<Vec<u64>>());
    let gates = GateInputs { files: bound.psp.firmware.versions, mes_sched_version: Some(bound.submit.mes.sched_version) };
    let mut ops = ModelOps { gfx: None, pool, gates, wedged: Vec::new() };
    let mut objects = bridge.objects();

    let outcome = {
        let parts = recovery_parts(&mut bound).unwrap();
        ops.gfx = Some((parts.blocks.gfx, parts.userq));
        let mut hw = ModelHw { bridge: &mut bridge, map: parts.blocks.map };
        recover(
            parts.recovery,
            &mut hw,
            parts.submit,
            parts.sched,
            parts.contexts,
            &mut objects,
            &mut ops,
            ResetSource::JobTimeout {
                ring: RING_GFX0,
                slot: job.slot,
                hw_seq: job.hw_seq,
                entity: job.entity,
                is_kernel: false,
            },
            &mut |_| {},
        )
    };

    assert_eq!(outcome, Ok(ResetOutcome::QueueReset { ring: Some(RING_GFX0), reemitted: 1 }));
    assert_eq!(bound.recovery.cp_restarts, 1);
    assert!(!bound.sched.quarantined(RING_GFX0));
    assert!(bound.submit.mes.sched_ready);
    assert_eq!(fence_state(hung.leader_dma.unwrap()), Some(Some(Error::TimedOut.to_errno())));
    for _ in 0..3 {
        service_jobs(&mut bridge, &mut bound, &mut |_| {}).unwrap();
    }
    assert_eq!(fence_state(shell.leader_dma.unwrap()), Some(Some(0)));
    remove(&mut bridge, &mut bound);
    assert_no_live_owners();
}

#[test]
fn context_switch_and_cross_ring_dependency_emit_pipeline_and_cache_sync_on_gfx() {
    use slate_xtx::device::probe::{service_jobs, with_submission};
    use slate_xtx::ip::pm4::{packet3, ACQUIRE_MEM, WAIT_REG_MEM};
    use slate_xtx::submit::copy::{submit_engine, EngineOp};
    use slate_xtx::submit::cs::{CsIb, Prepared};
    use slate_xtx::submit::ctx::{Caller, HW_IP_GFX, PRIORITY_NORMAL};
    use slate_xtx::submit::sched::VmBinding;
    use slate_xtx::submit::state::RING_GFX0;

    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut bridge = FakeBridge::with_image(None);
    let (mut bound, ib) = recovery_device(&mut bridge);

    let client_a = Caller { file: 1, may_raise_priority: false };
    let client_b = Caller { file: 2, may_raise_priority: false };
    let ctx_a = bound.contexts.alloc(&client_a, PRIORITY_NORMAL).unwrap();
    let ctx_b = bound.contexts.alloc(&client_b, PRIORITY_NORMAL).unwrap();
    let gfx_ib = CsIb { flags: 0, va: ib, bytes: 20, engine: (HW_IP_GFX, 0, 0) };
    let prep_a = Prepared { vm: VmBinding { vm_id: 1, pd_address: 0x1001, generation: 1 }, ..Prepared::default() };
    let prep_b = Prepared { vm: VmBinding { vm_id: 2, pd_address: 0x2001, generation: 1 }, ..Prepared::default() };

    // Bind both VMIDs first so subsequent submissions have vm_flush == None.
    submit_cs(&mut bridge, &mut bound, &client_a, ctx_a, &[gfx_ib], &[], vec![], &prep_a).unwrap();
    service_jobs(&mut bridge, &mut bound, &mut |_| {}).unwrap();
    submit_cs(&mut bridge, &mut bound, &client_b, ctx_b, &[gfx_ib], &[], vec![], &prep_b).unwrap();
    service_jobs(&mut bridge, &mut bound, &mut |_| {}).unwrap();

    // 1. Context switch B -> A with already-bound VMID must emit WAIT_REG_MEM and ACQUIRE_MEM.
    let switched = submit_cs(&mut bridge, &mut bound, &client_a, ctx_a, &[gfx_ib], &[], vec![], &prep_a).unwrap();
    let sw_trace = bound.sched.dispatch_trace(&switched.leader.unwrap()).unwrap();
    assert!(sw_trace.context_switch && sw_trace.pipeline_wait.is_some());
    let has_acquire = |bridge: &mut FakeBridge, bound: &mut _, start_dw: u32, end_dw: u32| {
        with_submission(bridge, bound, |hw, submit, _, _, _| {
            let ring = submit.ring(RING_GFX0).unwrap();
            let mut count = 0;
            let mut cur = start_dw;
            while cur != end_dw {
                let w = slate_xtx::submit::read_vram32(hw, ring.vram_offset + u64::from(cur) * 4).unwrap();
                if w == packet3(ACQUIRE_MEM, 6) {
                    count += 1;
                }
                cur = (cur + 1) & ring.buf_mask;
            }
            count
        })
        .unwrap()
    };
    assert!(has_acquire(&mut bridge, &mut bound, sw_trace.start_dw, sw_trace.end_dw) >= 1);
    service_jobs(&mut bridge, &mut bound, &mut |_| {}).unwrap();

    // 2. Back-to-back same-context frame A -> A without dependency omits both pipeline wait and ACQUIRE_MEM.
    let same = submit_cs(&mut bridge, &mut bound, &client_a, ctx_a, &[gfx_ib], &[], vec![], &prep_a).unwrap();
    let same_trace = bound.sched.dispatch_trace(&same.leader.unwrap()).unwrap();
    assert!(!same_trace.context_switch && !same_trace.dependency && same_trace.pipeline_wait.is_none());
    assert_eq!(has_acquire(&mut bridge, &mut bound, same_trace.start_dw, same_trace.end_dw), 0);
    service_jobs(&mut bridge, &mut bound, &mut |_| {}).unwrap();

    // 3. Cross-ring SDMA0 -> GFX0 implicit dependency on same context A must emit WAIT_REG_MEM and ACQUIRE_MEM.
    let sdma_fence = with_submission(&mut bridge, &mut bound, |hw, submit, sched, _, objects| {
        submit_engine(sched, submit, hw, objects, EngineOp::Fill { destination: ib, value: 0 }, 256).unwrap()
    })
    .unwrap();
    service_jobs(&mut bridge, &mut bound, &mut |_| {}).unwrap();
    let mut prep_dep = prep_a;
    prep_dep.implicit[0] = Some(sdma_fence);
    let after_sdma = submit_cs(&mut bridge, &mut bound, &client_a, ctx_a, &[gfx_ib], &[], vec![], &prep_dep).unwrap();
    let dep_trace = bound.sched.dispatch_trace(&after_sdma.leader.unwrap()).unwrap();
    assert!(!dep_trace.context_switch && dep_trace.dependency);
    assert!(dep_trace.pipeline_wait.is_some());
    assert!(has_acquire(&mut bridge, &mut bound, dep_trace.start_dw, dep_trace.end_dw) >= 1);
    with_submission(&mut bridge, &mut bound, |hw, submit, _, _, _| {
        let ring = submit.ring(RING_GFX0).unwrap();
        let first = slate_xtx::submit::read_vram32(hw, ring.vram_offset + u64::from(dep_trace.start_dw) * 4).unwrap();
        assert_eq!(first, packet3(WAIT_REG_MEM, 5));
    })
    .unwrap();
    service_jobs(&mut bridge, &mut bound, &mut |_| {}).unwrap();

    remove(&mut bridge, &mut bound);
    assert_no_live_owners();
}

#[test]
fn service_power_work_holds_gfxoff_across_game_boost_and_respects_100ms_delay() {
    use slate_xtx::device::probe::{next_power_work_delay_ms, service_jobs, service_power_work};
    use slate_xtx::power::gfxoff::GFXOFF_DELAY_MS;
    use slate_xtx::power::PowerManager;
    use slate_xtx::submit::cs::{CsIb, Prepared};
    use slate_xtx::submit::ctx::{Caller, HW_IP_GFX};
    use slate_xtx::submit::sched::VmBinding;

    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut bridge = FakeBridge::with_image(None);
    let (mut bound, _) = recovery_device(&mut bridge);

    // Stamp the initial 100 ms GFXOFF idle deadline at t = 1000.
    assert_eq!(next_power_work_delay_ms(&mut bound, 1_000), Some(GFXOFF_DELAY_MS));
    assert!(!bound.gfxoff.state);

    // A 60 Hz simple desktop app burst with low GPU load (8% @ 800 MHz) must NOT trigger
    // game boost, must NOT disallow GFXOFF, and must allow GFXOFF to engage at t = 1100.
    bridge.smu.set_metrics_load(8, 800, 4);
    for i in 0..PowerManager::GFX_BOOST_PROBE_SUBMITS as u64 {
        let _ = bound.smu.manager.note_gfx_activity(1_005 + i * 16);
    }
    let disallows_before_desktop = bound.gfxoff.disallow_count;
    let (gfxoff_res, next) = service_power_work(&mut bridge, &mut bound, 1_090);
    assert_eq!(gfxoff_res, Ok(false));
    assert_eq!(next, Some(10));
    assert!(!bound.smu.manager.gfx_boost_active());
    assert!(!bound.gfx_boost_gfxoff_held);
    assert_eq!(bound.gfxoff.disallow_count, disallows_before_desktop);
    let (gfxoff_res, _) = service_power_work(&mut bridge, &mut bound, 1_100);
    assert_eq!(gfxoff_res, Ok(true));
    assert!(bound.gfxoff.state, "simple desktop burst must not prevent GFXOFF entry");

    // Sustained heavy 3D game burst (80% @ 1400 MHz) at t = 1600+ triggers power_work:
    // GFXOFF must be disallowed and held throughout active 3D gaming (no inter-frame
    // GFXOFF power-gating stalls!) and tuned CUSTOM boost (bit 6) engages.
    bridge.smu.set_metrics_load(80, 1_400, 50);
    let game_start = 1_600u64;
    for i in 0..PowerManager::GFX_BOOST_PROBE_SUBMITS as u64 {
        let _ = bound.smu.manager.note_gfx_activity(game_start + i * 16);
    }
    let game_t = game_start + PowerManager::GFX_BOOST_PROBE_SUBMITS as u64 * 16;
    assert_eq!(next_power_work_delay_ms(&mut bound, game_t), Some(0));
    let allows_before_game = bound.gfxoff.allow_count;
    let (gfxoff_res, next) = service_power_work(&mut bridge, &mut bound, game_t);
    assert_eq!(gfxoff_res, Ok(false));
    assert_eq!(next, Some(PowerManager::GFX_BOOST_IDLE_MS));
    assert!(!bound.gfxoff.state);
    assert!(bound.gfx_boost_gfxoff_held);
    assert_eq!(bound.gfxoff.allow_count, allows_before_game);
    assert_eq!(bound.smu.manager.profiles.workload_mask, (1 << 0) | (1 << 6));

    // Even well past 100 ms, GFXOFF must remain disallowed while active 3D boost is held.
    let (gfxoff_res, _) = service_power_work(&mut bridge, &mut bound, game_t + 200);
    assert_eq!(gfxoff_res, Ok(false));
    assert!(!bound.gfxoff.state);
    assert_eq!(bound.gfxoff.allow_count, allows_before_game);

    // When the 5 s idle cooldown expires, boost drops back to BOOTUP_DEFAULT, releases
    // gfx_boost_gfxoff_held, and arms a fresh 100 ms GFXOFF settle window.
    let idle_ms = game_t + PowerManager::GFX_BOOST_IDLE_MS;
    let (gfxoff_res, next) = service_power_work(&mut bridge, &mut bound, idle_ms);
    assert_eq!(gfxoff_res, Ok(false));
    assert_eq!(next, Some(GFXOFF_DELAY_MS));
    assert!(!bound.gfxoff.state);
    assert!(!bound.gfx_boost_gfxoff_held);
    assert_eq!(bound.smu.manager.profiles.workload_mask, 1 << 0);

    // A wakeup 1 ms before the fresh 100 ms deadline still keeps GFXOFF disallowed.
    let (gfxoff_res, next) = service_power_work(&mut bridge, &mut bound, idle_ms + GFXOFF_DELAY_MS - 1);
    assert_eq!(gfxoff_res, Ok(false));
    assert_eq!(next, Some(1));
    assert!(!bound.gfxoff.state);

    // While a GFX job is actively in flight on RING_GFX0, GFXOFF must stay deferred
    // even once the 100 ms timer expires, and engage only after the job retires.
    let gfx_db = bound.submit.gfx[0].place.doorbell_index.unwrap();
    bridge.gpu.hung.insert(gfx_db);
    let client = Caller { file: 9, may_raise_priority: false };
    let ctx = bound.contexts.alloc(&client, 0).unwrap();
    let prep = Prepared { vm: VmBinding { vm_id: 9, pd_address: 0x9001, generation: 1 }, ..Prepared::default() };
    let gfx_ib = CsIb { va: 0x1000, bytes: 16, engine: (HW_IP_GFX, 0, 0), flags: 0 };
    submit_cs(&mut bridge, &mut bound, &client, ctx, &[gfx_ib], &[], vec![], &prep).unwrap();
    assert!(bound.sched.has_inflight_gfx(&bound.submit));
    let (gfxoff_res, next) = service_power_work(&mut bridge, &mut bound, idle_ms + GFXOFF_DELAY_MS);
    assert_eq!(gfxoff_res, Ok(false));
    assert_eq!(next, Some(GFXOFF_DELAY_MS));
    assert!(!bound.gfxoff.state);
    bridge.gpu.hung.remove(&gfx_db);
    let wptr = bound.submit.gfx[0].wptr;
    bridge.gpu.doorbell(&mut bridge.psp, gfx_db, wptr);
    service_jobs(&mut bridge, &mut bound, &mut |_| {}).unwrap();
    assert!(!bound.sched.has_inflight_gfx(&bound.submit));
    let (gfxoff_res, _) = service_power_work(&mut bridge, &mut bound, idle_ms + GFXOFF_DELAY_MS * 2);
    assert_eq!(gfxoff_res, Ok(true));
    assert!(bound.gfxoff.state);

    remove(&mut bridge, &mut bound);
    assert_no_live_owners();
}

#[test]
fn sync_userq_power_holds_gfxoff_while_user_queues_mapped_and_guards_kfd_profile() {
    use slate_xtx::device::probe::{service_power_work, sync_userq_power, with_user_queues};
    use slate_xtx::power::gfxoff::GFXOFF_DELAY_MS;
    use slate_xtx::submit::ctx::HW_IP_COMPUTE;
    use slate_xtx::userq::manager::{KernelPage, KfdQueueDesc, QueueDesc, QueueVas};

    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut bridge = FakeBridge::with_image(None);
    let (mut bound, _) = recovery_device(&mut bridge);

    // Allow GFXOFF first so we prove sync_userq_power wakes GFX before touching SMU.
    let _ = slate_xtx::device::probe::next_power_work_delay_ms(&mut bound, 1_000);
    let (gfxoff_res, _) = service_power_work(&mut bridge, &mut bound, 1_000 + GFXOFF_DELAY_MS);
    assert_eq!(gfxoff_res, Ok(true));
    assert!(bound.gfxoff.state);

    // Map a KFD compute user queue.
    let vram_base = bound.mc_layout.unwrap().vram_start;
    let page = |slot: u32, offset: u64| KernelPage {
        bo: slate_xtx::memory::bo::BoId { slot, generation: 1 },
        vram_offset: offset,
        gpu_addr: vram_base + offset,
    };
    with_user_queues(&mut bridge, &mut bound, |hw, s, userq, _, objects| {
        let proc = userq.open_process(10).unwrap();
        proc.proc_ctx = Some(page(1, 0x10_0000));
        proc.pd_addr = 0x7_0000_0001;
        let desc = QueueDesc {
            file: 10,
            hw_ip: HW_IP_COMPUTE,
            priority: 0,
            secure: false,
            queue_va: 0x1_0000_0000,
            queue_size: 4096,
            rptr_va: 0x1_0001_0000,
            wptr_va: 0x1_0002_0000,
            doorbell_index: 0x400,
            doorbell_offset: 0,
            doorbell_bo: slate_xtx::memory::bo::BoId { slot: 2, generation: 1 },
            mqd: page(3, 0x11_0000),
            gang_ctx: page(4, 0x12_0000),
            wptr_bo: slate_xtx::memory::bo::BoId { slot: 5, generation: 1 },
            wptr_mc_addr: vram_base + 0x13_0000,
            vas: QueueVas::default(),
            eop_va: 0x1_0003_0000,
            shadow_va: 0,
            csa_va: 0,
            owner_pid: 4242,
            kfd: Some(KfdQueueDesc::default()),
        };
        let _ = userq.insert(hw, s, objects, desc).unwrap();
    })
    .unwrap();
    assert!(bound.userq.any_mapped());
    assert!(bound.userq.has_kfd_queues());

    // sync_userq_power must disallow GFXOFF, keep userq_gfxoff_held, and enable COMPUTE profile.
    sync_userq_power(&mut bridge, &mut bound).unwrap();
    assert!(bound.userq_gfxoff_held);
    assert!(!bound.gfxoff.state);
    assert!(bound.smu.manager.kfd_compute_active());

    // Even well past 100 ms idle, service_power_work must NOT allow GFXOFF while mapped.
    let (gfxoff_res, _) = service_power_work(&mut bridge, &mut bound, 10_000);
    assert_eq!(gfxoff_res, Ok(false));
    assert!(!bound.gfxoff.state);

    // Destroying the KFD queue drops the COMPUTE profile while GFX is still awake and
    // releases userq_gfxoff_held so GFXOFF can re-engage after the 100 ms idle window.
    with_user_queues(&mut bridge, &mut bound, |hw, s, userq, _, objects| {
        let slots: Vec<_> = userq.slots_of(10).collect();
        for slot in slots {
            let _ = userq.destroy(hw, s, objects, slot);
        }
    })
    .unwrap();
    assert!(!bound.userq.any_mapped());
    sync_userq_power(&mut bridge, &mut bound).unwrap();
    assert!(!bound.userq_gfxoff_held);
    assert!(!bound.smu.manager.kfd_compute_active());
    assert!(bound.gfxoff.delay_pending);

    let _ = slate_xtx::device::probe::next_power_work_delay_ms(&mut bound, 10_100);
    let (gfxoff_res, _) = service_power_work(&mut bridge, &mut bound, 10_100 + GFXOFF_DELAY_MS);
    assert_eq!(gfxoff_res, Ok(true));
    assert!(bound.gfxoff.state);

    remove(&mut bridge, &mut bound);
    assert_no_live_owners();
}

#[test]
fn own_syncobj_same_queue_elides_cache_wipe_and_cross_entity_pipelines_on_same_ring() {
    use slate_xtx::device::probe::service_jobs;
    use slate_xtx::submit::cs::{CsIb, Prepared};
    use slate_xtx::submit::ctx::{Caller, HW_IP_GFX};
    use slate_xtx::submit::sched::{Dependency, VmBinding};

    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut bridge = FakeBridge::with_image(None);
    let (mut bound, _) = recovery_device(&mut bridge);

    let gfx_db = bound.submit.gfx[0].place.doorbell_index.unwrap();
    bridge.gpu.hung.insert(gfx_db);

    let game = Caller { file: 11, may_raise_priority: false };
    let game_ctx = bound.contexts.alloc(&game, 0).unwrap();
    let game_prep = Prepared { vm: VmBinding { vm_id: 11, pd_address: 0xb001, generation: 1 }, ..Prepared::default() };

    let comp = Caller { file: 12, may_raise_priority: false };
    let comp_ctx = bound.contexts.alloc(&comp, 0).unwrap();
    let comp_prep = Prepared { vm: VmBinding { vm_id: 12, pd_address: 0xc001, generation: 1 }, ..Prepared::default() };

    let ib = CsIb { va: 0x1000, bytes: 16, engine: (HW_IP_GFX, 0, 0), flags: 0 };

    // 1. Submit first GFX job from game; keep it in-flight on RING_GFX0.
    let sub1 = submit_cs(&mut bridge, &mut bound, &game, game_ctx, &[ib], &[], vec![], &game_prep).unwrap();
    let f1 = sub1.leader.unwrap();
    let t1 = bound.sched.dispatch_trace(&f1).unwrap();
    assert!(t1.context_switch, "first job switches onto game context");

    let game_ctx_id = bound.submit.gfx[0].current_ctx;
    assert_ne!(game_ctx_id, 0);

    // 2. Second GFX job on the SAME game queue waiting on its own timeline syncobj (`OwnSync`):
    //    must pipeline immediately onto RING_GFX0 with NO pipeline wait and NO L2 cache wipe!
    let own_dep = Dependency::OwnSync { fence_context: game_ctx_id, seqno: f1.seqno() };
    let sub2 = submit_cs(&mut bridge, &mut bound, &game, game_ctx, &[ib], &[], vec![Some(own_dep)], &game_prep).unwrap();
    let f2 = sub2.leader.unwrap();
    let t2 = bound.sched.dispatch_trace(&f2).expect("same-queue OwnSync must dispatch immediately while f1 is in flight");
    assert!(!t2.dependency, "same-queue OwnSync must not force explicit_sync L2 cache wipe");
    assert!(!t2.context_switch, "same-queue OwnSync stays on the same context");
    assert_eq!(t2.pipeline_wait, None, "same-queue OwnSync must not emit kernel WAIT_REG_MEM");

    // Drain f1 and f2, then keep a new game job f3 in flight to test cross-entity OwnSync.
    bridge.gpu.hung.remove(&gfx_db);
    let wptr = bound.submit.gfx[0].wptr;
    bridge.gpu.doorbell(&mut bridge.psp, gfx_db, wptr);
    service_jobs(&mut bridge, &mut bound, &mut |_| {}).unwrap();
    assert!(bound.sched.is_signaled(&f2));

    bridge.gpu.hung.insert(gfx_db);
    let sub3 = submit_cs(&mut bridge, &mut bound, &game, game_ctx, &[ib], &[], vec![], &game_prep).unwrap();
    let f3 = sub3.leader.unwrap();
    assert!(bound.sched.dispatch_trace(&f3).is_some());

    // 3. Compositor waiting on game's OwnSync on RING_GFX0: must pipeline onto RING_GFX0
    //    immediately while f3 is still in flight, WITH hardware pipeline wait & cache sync!
    let cross_dep = Dependency::OwnSync { fence_context: game_ctx_id, seqno: f3.seqno() };
    let sub4 = submit_cs(&mut bridge, &mut bound, &comp, comp_ctx, &[ib], &[], vec![Some(cross_dep)], &comp_prep).unwrap();
    let f4 = sub4.leader.unwrap();
    let t4 = bound.sched.dispatch_trace(&f4).expect("cross-entity OwnSync on same ring must pipeline in hardware");
    assert!(t4.dependency, "cross-entity OwnSync must emit explicit_sync cache acquire");
    assert!(t4.context_switch, "cross-entity OwnSync switches context");
    assert!(t4.pipeline_wait.is_some(), "cross-entity OwnSync must emit hardware WAIT_REG_MEM");

    bridge.gpu.hung.remove(&gfx_db);
    let wptr = bound.submit.gfx[0].wptr;
    bridge.gpu.doorbell(&mut bridge.psp, gfx_db, wptr);
    service_jobs(&mut bridge, &mut bound, &mut |_| {}).unwrap();
    assert!(bound.sched.is_signaled(&f4));

    remove(&mut bridge, &mut bound);
    assert_no_live_owners();
}

#[test]
fn idle_gfxoff_survives_noop_app_power_clear_and_unarmed_poll_check() {
    use slate_xtx::device::probe::{
        gfxoff_delay_pending, gfxoff_delay_unarmed, next_power_work_delay_ms, service_power_work,
        set_app_power_plan,
    };
    use slate_xtx::power::gfxoff::GFXOFF_DELAY_MS;

    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    take_events();
    let mut bridge = FakeBridge::with_image(None);
    let (mut bound, _) = recovery_device(&mut bridge);

    // Initially a GFXOFF release is pending with no deadline stamped yet.
    assert!(gfxoff_delay_pending(&bound));
    assert!(gfxoff_delay_unarmed(&bound));

    // Stamping the deadline marks it armed so 60 Hz vblank poll() won't keep pushing it back.
    assert_eq!(next_power_work_delay_ms(&mut bound, 1_000), Some(GFXOFF_DELAY_MS));
    assert!(gfxoff_delay_pending(&bound));
    assert!(!gfxoff_delay_unarmed(&bound));

    // After the 100 ms window expires, GFXOFF engages.
    let (gfxoff_res, _) = service_power_work(&mut bridge, &mut bound, 1_000 + GFXOFF_DELAY_MS);
    assert_eq!(gfxoff_res, Ok(true));
    assert!(bound.gfxoff.state);

    // Closing an unrelated DRM client (plan == 0 with no prior vote) must NOT wake GFXOFF.
    let disallows_before = bound.gfxoff.disallow_count;
    assert!(!bound.smu.manager.has_app_power_vote(99));
    set_app_power_plan(&mut bridge, &mut bound, 99, 0).unwrap();
    assert!(bound.gfxoff.state, "no-op app power clear must leave GFXOFF enabled");
    assert_eq!(bound.gfxoff.disallow_count, disallows_before);

    // Setting a real per-app override (Performance = 3) wakes GFXOFF and applies it;
    // adding/removing a lower-priority vote (Power Saving = 1) that does not change the
    // winning override must NOT wake GFXOFF once GFXOFF has re-entered.
    set_app_power_plan(&mut bridge, &mut bound, 99, 3).unwrap();
    assert!(bound.smu.manager.has_app_power_vote(99));
    assert_eq!(bound.gfxoff.disallow_count, disallows_before + 1);
    assert!(gfxoff_delay_unarmed(&bound));
    assert_eq!(next_power_work_delay_ms(&mut bound, 2_000), Some(GFXOFF_DELAY_MS));
    assert!(!gfxoff_delay_unarmed(&bound));
    assert_eq!(service_power_work(&mut bridge, &mut bound, 2_000 + GFXOFF_DELAY_MS).0, Ok(true));
    assert!(bound.gfxoff.state);

    let disallows_mid = bound.gfxoff.disallow_count;
    set_app_power_plan(&mut bridge, &mut bound, 100, 1).unwrap();
    assert!(bound.gfxoff.state, "non-winning app power vote must not wake GFXOFF");
    assert_eq!(bound.gfxoff.disallow_count, disallows_mid);
    set_app_power_plan(&mut bridge, &mut bound, 100, 0).unwrap();
    assert!(bound.gfxoff.state, "clearing non-winning app power vote must not wake GFXOFF");
    assert_eq!(bound.gfxoff.disallow_count, disallows_mid);

    remove(&mut bridge, &mut bound);
    assert_no_live_owners();
}
