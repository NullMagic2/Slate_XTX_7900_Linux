//! Module: slate_xtx::device::info
//! Purpose: the device side of AMDGPU_INFO: facts read once at probe (GC caches, MALL,
//! VRAM type, reference clock, VBIOS strings), the per-query snapshot of a bound device,
//! and the hardware reads the queries make.
//! Created: 2026-12-09
//! Ported from: amdgpu_discovery.c (get_gfx_info, get_mall_info), amdgpu_atomfirmware.c
//! (get_vram_info, get_clock_info), gfx_v11_0.c get_gpu_clock_counter and soc21.c
//! read_register, Linux 7.4-rc6.
//! Architecture: probe calls load_discovery_facts and load_vbios_facts; kernel/info.rs
//! calls snapshot and answer under the device lock and copies replies out after it.

use crate::device::discovery::{self, GcCaches, VCN_HWID};
use crate::device::probe::{with_power, ProbeBridge, ProbeStage, ProbedDevice};
use crate::error::{Error, Result};
use crate::ip::Hardware;
use crate::power::dpm::ClockDomain;
use crate::power::gfx_off_ctrl;
use crate::power::sensors::Metrics;
use crate::regs::gc_11_0_0 as gc;
use crate::regs::smuio_13_0_6 as smuio;
use crate::regs::{resolve, Reg};
use crate::submit::state::{
    SubmitState, NUM_COMPUTE_RINGS, NUM_GFX_RINGS, NUM_SDMA_RINGS, NUM_VCN_RINGS, RING_COMPUTE0, RING_GFX0, RING_JPEG,
    RING_SDMA0, RING_VCN0,
};
use crate::uapi::info::{self, DeviceFacts, InfoHardware, InfoRequest, Reply, ALLOWED_REGISTERS};
use crate::vbios::atom::{AtomBios, AtomCard};
use crate::vbios::{self, VbiosStrings};

/// The INFO facts that never change after probe.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StaticFacts {
    pub caches: GcCaches,
    pub mall_size: u64,
    pub vram_type: u32,
    pub vram_width: u32,
    pub xclk_10khz: u32,
    pub vbios: VbiosStrings,
    /// ECC capability from the VBIOS, which RAS (OB03) reads to decide the SKU.
    pub ecc: vbios::EccCaps,
    /// The RAS EEPROM wire address and the PSP boot-config capability (OB03).
    pub ras_rom_i2c: Option<u8>,
    pub dynamic_boot_config: bool,
}

impl StaticFacts {
    pub const EMPTY: StaticFacts = StaticFacts {
        caches: GcCaches {
            max_gs_threads: 0,
            gs_vgt_table_depth: 0,
            gs_prim_buffer_depth: 0,
            double_offchip_lds_buf: 0,
            tcp_l1_size: 0,
            num_sqc_per_wgp: 0,
            l1_instruction_cache_size_per_sqc: 0,
            l1_data_cache_size_per_sqc: 0,
            gl1c_per_sa: 0,
            gl1c_size_per_instance: 0,
            gl2c_per_gpu: 0,
        },
        mall_size: 0,
        vram_type: 0,
        vram_width: 0,
        xclk_10khz: 0,
        vbios: VbiosStrings {
            name: [0; vbios::VBIOS_NAME_BYTES],
            part_number: [0; vbios::VBIOS_NAME_BYTES],
            version: 0,
            version_string: [0; vbios::VBIOS_SHORT_BYTES],
            date: [0; vbios::VBIOS_SHORT_BYTES],
        },
        ecc: vbios::EccCaps::NONE,
        ras_rom_i2c: None,
        dynamic_boot_config: false,
    };
}

/// After discovery parsed: the GC cache fields and the MALL size (zero when absent).
pub fn load_discovery_facts(device: &mut ProbedDevice, binary: &[u8]) {
    device.info.caches = discovery::parse_gc_caches(binary).unwrap_or_default();
    device.info.mall_size = discovery::parse_mall_size(binary, &device.ip_map).unwrap_or(0);
}

/// BIOS scratch register 4 carries the VRAM module id in bits 23:16 (v2 vram_info).
const BIOS_SCRATCH_MODULE_REGISTER: u32 = 4;
const MODULE_ID_SHIFT: u32 = 16;

/// After the VBIOS loaded: VRAM type and width, the reference clock and the strings.
pub fn load_vbios_facts<B: ProbeBridge>(bridge: &mut B, device: &mut ProbedDevice, bar: u64) {
    let (Some(image), Some(handle)) = (device.vbios, device.objects.handle(ProbeStage::VbiosLoaded)) else {
        return;
    };

    let module_id = {
        let bytes = &bridge.buffer(handle)[image.offset..image.offset + image.length];
        AtomBios::parse(bytes)
            .ok()
            .and_then(|bios| vbios::firmware_info(&bios).ok())
            .map(|info| info.scratch_register_start)
    }
    .and_then(|scratch| bridge.atom_card(bar).reg_read(scratch + BIOS_SCRATCH_MODULE_REGISTER).ok())
    .map_or(0, |value| (value >> MODULE_ID_SHIFT) as u8);

    let bytes = &bridge.buffer(handle)[image.offset..image.offset + image.length];
    let Ok(bios) = AtomBios::parse(bytes) else {
        return;
    };
    let (vram_type, vram_width) = vbios::vram_info(&bios, module_id).unwrap_or((0, 0));
    device.info.vram_type = vram_type;
    device.info.vram_width = vram_width;
    device.info.xclk_10khz = vbios::core_refclk_10khz(&bios);
    device.info.vbios = vbios::vbios_strings(&bios);
    device.info.ecc = vbios::ecc_caps(&bios);
    device.info.ras_rom_i2c = vbios::ras_rom_i2c_address(&bios);
    device.info.dynamic_boot_config = vbios::dynamic_boot_config(&bios);
}

/// IP_VERSION_MAJ_MIN_REV of the first instance of a hardware id, zero when absent.
fn discovery_version(device: &ProbedDevice, hw_id: u16) -> u32 {
    device
        .ip_map
        .find(hw_id, 0)
        .map_or(0, |entry| info::ip_version(entry.version.major, entry.version.minor, entry.version.revision))
}

fn ready_count(s: &SubmitState, first: u32, count: usize) -> u32 {
    (first..first + count as u32).filter(|ring| s.is_ready(*ring)).count() as u32
}

/// soc21_allowed_read_registers, all on GC (SDMA0 and SDMA1 share the GC base on Navi 31).
const ALLOWED: [Reg; ALLOWED_REGISTERS] = [
    gc::GRBM_STATUS,
    gc::GRBM_STATUS2,
    gc::GRBM_STATUS_SE0,
    gc::GRBM_STATUS_SE1,
    gc::GRBM_STATUS_SE2,
    gc::GRBM_STATUS_SE3,
    gc::SDMA0_STATUS_REG,
    gc::SDMA1_STATUS_REG,
    gc::CP_STAT,
    gc::CP_STALLED_STAT1,
    gc::CP_STALLED_STAT2,
    gc::CP_STALLED_STAT3,
    gc::CP_CPF_BUSY_STAT,
    gc::CP_CPF_STALLED_STAT1,
    gc::CP_CPF_STATUS,
    gc::CP_CPC_BUSY_STAT,
    gc::CP_CPC_STALLED_STAT1,
    gc::CP_CPC_STATUS,
    gc::GB_ADDR_CONFIG,
];

/// The snapshot of a bound device the queries answer from (the memory counters are the
/// caller's, under the memory lock). pcie comes from the bridge's link capabilities.
pub fn snapshot<B: ProbeBridge>(bridge: &mut B, device: &ProbedDevice, facts: &mut DeviceFacts) {
    let s = &device.submit;
    let power = &device.smu.manager;
    let gfx = &device.gfx.config;
    let psp = &device.psp.firmware;
    let (gen_index, width_code) = bridge.pcie_link_caps();

    facts.accel_working = s.accel_working;
    facts.device_id = device.identity.device as u32;
    facts.chip_rev = device.common.rev_id;
    facts.external_rev = device.common.external_rev_id;
    facts.pci_rev = device.identity.revision as u32;
    facts.gc = device.gc_info.unwrap_or_default();
    facts.caches = device.info.caches;
    facts.backend_enable_mask = gfx.backend_enable_mask;
    facts.cu_active_number = gfx.active_cu_number;
    facts.cu_bitmap = gfx.cu_bitmap;
    facts.tcc_disabled_mask = gfx.tcc_disabled_mask;
    facts.ta_cntl2_truncate_coord_mode = gfx.ta_cntl2_truncate_coord_mode != 0;
    facts.gb_addr_config = gfx.gb_addr_config;
    facts.xclk_10khz = device.info.xclk_10khz;

    facts.dpm_enabled = power.dpm_enabled;
    let range = |domain: ClockDomain| (power.dpm.table(domain).min(), power.dpm.table(domain).max());
    facts.sclk_mhz = range(ClockDomain::Gfx);
    facts.mclk_mhz = range(ClockDomain::Uclk);
    facts.boot_clocks_10khz = (power.boot.gfxclk, power.boot.uclk);
    let pstate = |domain: ClockDomain| {
        let pstate = &power.dpm.pstates[domain as usize];
        (pstate.standard, pstate.peak)
    };
    facts.pstate_sclk_mhz = pstate(ClockDomain::Gfx);
    facts.pstate_mclk_mhz = pstate(ClockDomain::Uclk);

    facts.vram_type = device.info.vram_type;
    facts.vram_width = device.info.vram_width;
    facts.pcie_gen = gen_index as u32 + 1;
    facts.pcie_lanes = pcie_lanes(width_code);
    facts.max_pfn = device.gmc.layout.max_pfn;
    facts.va_reserved_bottom = crate::memory::vm::VA_RESERVED_BOTTOM;
    facts.va_reserved_top = crate::memory::vm::VA_RESERVED_TOP;
    facts.va_hole_start = crate::memory::vm::VA_HOLE_START;
    facts.va_hole_end = crate::memory::vm::VA_HOLE_END;
    facts.mall_size = device.info.mall_size;

    facts.rings.gfx = ready_count(s, RING_GFX0, NUM_GFX_RINGS);
    facts.rings.compute = ready_count(s, RING_COMPUTE0, NUM_COMPUTE_RINGS);
    facts.rings.dma = ready_count(s, RING_SDMA0, NUM_SDMA_RINGS);
    facts.rings.vcn_enc = (0..NUM_VCN_RINGS as u32)
        .filter(|instance| device.vcn.instances[*instance as usize].present && s.is_ready(RING_VCN0 + instance))
        .count() as u32;
    facts.rings.jpeg = (device.jpeg.present && s.is_ready(RING_JPEG)) as u32;

    let vcn = device.ip_map.entries().iter().filter(|entry| entry.hw_id == VCN_HWID);
    facts.vcn_instances = vcn.clone().count() as u32;
    facts.vcn_harvest_mask = vcn.filter(|entry| entry.harvested).fold(0, |mask, entry| mask | 1 << entry.instance);
    facts.jpeg_present = device.jpeg.present;

    // amdgpu_hw_ip_info's userq_num_slots: the HQDs MES keeps for user queues, unless
    // the user_queue parameter turned them off (disable_uq), and the mask (M12).
    facts.userq_ip_mask = device.userq.supported_ip_mask();
    if !device.recovery.user_queues.param.disables_user_queues() {
        let ones = |masks: &[u32]| masks.iter().map(|mask| mask.count_ones()).sum::<u32>();
        facts.userq_slots = [ones(&s.mes.gfx_hqd_mask), ones(&s.mes.compute_hqd_mask), ones(&s.mes.sdma_hqd_mask)];
    }
    facts.gc_version = discovery_version(device, discovery::GC_HWID);
    facts.sdma_version = discovery_version(device, discovery::SDMA0_HWID);
    facts.uvd_version = discovery_version(device, VCN_HWID);

    let fw = &mut facts.firmware;
    fw.files = psp.versions;
    fw.sos = psp.sos.sos;
    fw.toc = psp.sos.toc;
    fw.asd = psp.ta.asd;
    let ta = &psp.ta;
    // In TA_ORDER: XGMI, RAS, HDCP, DTM, RAP, secure display.
    fw.ta = [ta.xgmi, ta.ras, ta.hdcp, ta.dtm, ta.rap, ta.securedisplay];
    fw.smu_version = power.mailbox.smu_version;
    fw.mes_sched_version = s.mes.sched_version;
    fw.mes_kiq_version = s.mes.kiq_version;
    fw.sdma_instances = NUM_SDMA_RINGS as u32;
    facts.dmcub_version = psp.versions.dmcub;

    facts.vbios_size = device.vbios.map_or(0, |image| image.length as u32);
    facts.vbios = device.info.vbios;
    for (slot, register) in facts.allowed_registers.iter_mut().zip(ALLOWED) {
        *slot = resolve(&device.ip_map, register, 0).unwrap_or(0);
    }
    facts.gb_addr_config_dword = resolve(&device.ip_map, gc::GB_ADDR_CONFIG, 0).unwrap_or(0);
}

/// gfx_v11_0_get_gpu_clock_counter: the SMUIO golden TSC, upper half read twice (INFO
/// and KFD's GET_CLOCK_COUNTERS).
pub fn golden_tsc<H: Hardware + ?Sized>(hw: &mut H) -> Result<u64> {
    let upper_before = hw.read(smuio::GOLDEN_TSC_COUNT_UPPER)? as u64;
    let mut lower = hw.read(smuio::GOLDEN_TSC_COUNT_LOWER)? as u64;
    let upper_after = hw.read(smuio::GOLDEN_TSC_COUNT_UPPER)? as u64;
    if upper_before != upper_after {
        lower = hw.read(smuio::GOLDEN_TSC_COUNT_LOWER)? as u64;
    }
    Ok(lower | upper_after << 32)
}

/// CAIL width codes 1..7 are x1, x2, x4, x8, x12, x16 and x32.
fn pcie_lanes(width_code: u8) -> u32 {
    match width_code {
        7 => 32,
        6 => 16,
        5 => 12,
        4 => 8,
        3 => 4,
        2 => 2,
        _ => 1,
    }
}

/// The hardware reads of one query, on the device's registers and SMU.
struct DeviceInfoHardware<'a, H: Hardware + crate::submit::GpuMemory + ?Sized> {
    hw: &'a mut H,
    power: &'a mut crate::power::PowerManager,
    now_ms: u64,
    crtc: &'a mut dyn FnMut(u32) -> Result<u32>,
}

impl<H: Hardware + crate::submit::GpuMemory + ?Sized> InfoHardware for DeviceInfoHardware<'_, H> {
    fn read_register(&mut self, dword: u32) -> Result<u32> {
        self.hw.read_dword(dword)
    }

    fn gpu_clock_counter(&mut self) -> Result<u64> {
        golden_tsc(self.hw)
    }

    fn metrics(&mut self) -> Result<Metrics> {
        self.power.metrics(self.hw, self.now_ms)
    }

    fn crtc_index(&mut self, object_id: u32) -> Result<u32> {
        (self.crtc)(object_id)
    }
}

/// Answers one query on a bound device. Hardware queries wait out a reset as upstream's
/// reset-domain read lock does (EAGAIN here), and READ_MMR_REG holds GFX out of GFXOFF.
pub fn answer<B: ProbeBridge>(
    bridge: &mut B,
    device: &mut ProbedDevice,
    request: &InfoRequest,
    facts: &DeviceFacts,
    out: &mut [u8],
    crtc: &mut dyn FnMut(u32) -> Result<u32>,
) -> Result<Reply> {
    let touches_hardware = matches!(request.query, info::INFO_READ_MMR_REG | info::INFO_TIMESTAMP | info::INFO_SENSOR);
    if touches_hardware && device.recovery.in_progress {
        return Err(Error::Again);
    }

    let now_ms = bridge.monotonic_ms();
    with_power(bridge, device, |hw, power, gfxoff| {
        let hold_gfx = request.query == info::INFO_READ_MMR_REG;
        if hold_gfx {
            gfx_off_ctrl(hw, gfxoff, false);
        }
        let mut access = DeviceInfoHardware { hw, power, now_ms, crtc };
        let result = info::answer(request, facts, &mut access, out);
        if hold_gfx {
            gfx_off_ctrl(access.hw, gfxoff, true);
        }
        result
    })?
}

/// Copies part of the VBIOS image (INFO VBIOS_IMAGE) into out; returns the bytes copied.
pub fn read_vbios<B: ProbeBridge>(bridge: &mut B, device: &ProbedDevice, offset: u32, out: &mut [u8]) -> Result<usize> {
    let image = device.vbios.ok_or(Error::InvalidArgument)?;
    let handle = device.objects.handle(ProbeStage::VbiosLoaded).ok_or(Error::InvalidArgument)?;
    let bytes = &bridge.buffer(handle)[image.offset..image.offset + image.length];
    let source = bytes.get(offset as usize..).ok_or(Error::InvalidArgument)?;
    let length = source.len().min(out.len());

    out[..length].copy_from_slice(&source[..length]);
    Ok(length)
}
