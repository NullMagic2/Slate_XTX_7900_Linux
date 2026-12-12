//! Module: slate_xtx::ip::ih6
//! Purpose: the IH 6.0 interrupt handler block: ring 0, ring 1 and the soft ring,
//! wptr writeback, overflow recovery, IV decoding and clock and power gating.
//! Created: 2026-12-09
//! Ported from: ih_v6_0.c and amdgpu_ih.c (ring_init, process, decode_iv_helper), 7.4-rc6.
//! Architecture: registered third, after COMMON and GMC. Rings are host-pool ranges
//! behind the GART (MC_SPACE 4, as upstream under PSP loading); process hands each decoded IV to a
//! caller-supplied dispatcher, which submit::irq routes to fence and fault handlers.

use super::pptable13;
use super::soc21::{cg, ih_control, ih_doorbell_range};
use super::Hardware;
use crate::device::ip::{BlockType, GatingState, IpBlock, LifecycleHooks};
use crate::error::Result;
use crate::regs::osssys_6_0_0 as oss;
use crate::regs::Reg;
use crate::submit::wb::Writeback;
use crate::submit::{read_vram32, write_vram32, GpuMemory};

/// IH_RING_SIZE and IH_SW_RING_SIZE (enough for 512 retry CAM entries).
pub const IH_RING_SIZE: u32 = 256 * 1024;
pub const IH_SW_RING_SIZE: u32 = 16 * 1024;

/// One IV is eight dwords; process stops after AMDGPU_IH_MAX_NUM_IVS per pass.
pub const IV_BYTES: u32 = 32;
const IV_DWORDS: usize = 8;
pub const MAX_NUM_IVS: u32 = 32;

/// AMDGPU_NAVI10_DOORBELL_IH; doorbells are 64-bit, so dword indices are doubled.
pub const DOORBELL_IH: u32 = 0x178;
const DOORBELL64_TO_DWORD_SHIFT: u32 = 1;
/// adev->irq.retry_cam_doorbell_index: writing a CAM index here acknowledges that
/// retry fault so the hardware may raise it again (amdgpu_gmc_handle_retry_fault).
pub const RETRY_CAM_DOORBELL: u32 = (DOORBELL_IH + RETRY_CAM_DOORBELL_STEP) << DOORBELL64_TO_DWORD_SHIFT;

/// IH_RB_CNTL MC_SPACE: 4 is a GPU (MC) address.
const MC_SPACE_GPU_ADDRESS: u32 = 4;
/// IH client 0x0a (UTCL2 retry faults) goes to ring 1 on discrete parts.
const RING1_CLIENT_UTCL2: u32 = 0xa;
/// Interrupt storm controls: client 18 is a storm client, MSI storms delay by 3.
const MSI_STORM_DELAY: u32 = 3;
/// Retry CAM: enabled, size 0xF; its doorbell follows the two IH ring doorbells.
const RETRY_CAM_SIZE: u32 = 0xF;
const RETRY_CAM_DOORBELL_STEP: u32 = 2;
/// Self interrupts force a wptr update after timeout 8 with threshold 0.
const SELF_IV_TIMEOUT: u32 = 8;
/// IH_RB_BASE holds bits 39:8 of the ring address and IH_RB_BASE_HI bits 47:40.
const RB_BASE_SHIFT: u32 = 8;
const RB_BASE_HI_SHIFT: u32 = 40;
const RB_BASE_HI_MASK: u64 = 0xff;
const WPTR_ADDR_HI_MASK: u64 = 0xffff;
const MAX_REARM_RETRY: u32 = 10;
/// Disabling waits 1 ms for in-flight interrupts (mdelay(1)).
const DISABLE_WAIT_US: u32 = 1000;
const DWORD_BYTES: u64 = 4;
const RING_ALIGN: u64 = 4096;

/// A decoded interrupt vector (struct amdgpu_iv_entry).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IvEntry {
    pub client_id: u32,
    pub src_id: u32,
    pub ring_id: u32,
    pub vmid: u32,
    pub vmid_src: u32,
    pub timestamp: u64,
    pub timestamp_src: u32,
    pub pasid: u32,
    pub node_id: u32,
    pub src_data: [u32; 4],
}

/// amdgpu_ih_decode_iv_helper.
pub fn decode_iv(dw: &[u32; IV_DWORDS]) -> IvEntry {
    IvEntry {
        client_id: dw[0] & 0xff,
        src_id: (dw[0] >> 8) & 0xff,
        ring_id: (dw[0] >> 16) & 0xff,
        vmid: (dw[0] >> 24) & 0xf,
        vmid_src: (dw[0] >> 31) & 0x1,
        timestamp: dw[1] as u64 | (((dw[2] & 0xffff) as u64) << 32),
        timestamp_src: dw[2] >> 31,
        pasid: dw[3] & 0xffff,
        node_id: (dw[3] >> 16) & 0xff,
        src_data: [dw[4], dw[5], dw[6], dw[7]],
    }
}

/// Encodes an IvEntry back into its 8-dword hardware layout for the soft ring.
pub fn encode_iv(entry: &IvEntry) -> [u32; IV_DWORDS] {
    [
        (entry.client_id & 0xff)
            | ((entry.src_id & 0xff) << 8)
            | ((entry.ring_id & 0xff) << 16)
            | ((entry.vmid & 0xf) << 24)
            | ((entry.vmid_src & 0x1) << 31),
        entry.timestamp as u32,
        (((entry.timestamp >> 32) as u32) & 0xffff) | ((entry.timestamp_src & 0x1) << 31),
        (entry.pasid & 0xffff) | ((entry.node_id & 0xff) << 16),
        entry.src_data[0],
        entry.src_data[1],
        entry.src_data[2],
        entry.src_data[3],
    ]
}

/// Register set of one hardware ring.
#[derive(Clone, Copy, Debug)]
struct IhRegs {
    base: Reg,
    base_hi: Reg,
    cntl: Reg,
    wptr: Reg,
    rptr: Reg,
    doorbell_rptr: Reg,
}

const RING0_REGS: IhRegs = IhRegs {
    base: oss::IH_RB_BASE,
    base_hi: oss::IH_RB_BASE_HI,
    cntl: oss::IH_RB_CNTL,
    wptr: oss::IH_RB_WPTR,
    rptr: oss::IH_RB_RPTR,
    doorbell_rptr: oss::IH_DOORBELL_RPTR,
};

const RING1_REGS: IhRegs = IhRegs {
    base: oss::IH_RB_BASE_RING1,
    base_hi: oss::IH_RB_BASE_HI_RING1,
    cntl: oss::IH_RB_CNTL_RING1,
    wptr: oss::IH_RB_WPTR_RING1,
    rptr: oss::IH_RB_RPTR_RING1,
    doorbell_rptr: oss::IH_DOORBELL_RPTR_RING1,
};

/// Which IH ring (adev->irq.ih, ih1, ih_soft).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IhRingId {
    Primary,
    Ring1,
    Soft,
}

/// struct amdgpu_ih_ring for a ring in kernel VRAM.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IhRing {
    pub vram_offset: u64,
    pub gpu_addr: u64,
    pub ring_size: u32,
    pub ptr_mask: u32,
    pub rptr: u32,
    pub wptr_slot: u32,
    pub rptr_slot: u32,
    pub wptr_addr: u64,
    pub wptr_vram: u64,
    pub rptr_vram: u64,
    pub doorbell_index: Option<u32>,
    pub enabled: bool,
    pub overflow: bool,
    /// Overflows recovered since init, for the IQ01 report.
    pub overflows: u32,
}

impl IhRing {
    pub const EMPTY: IhRing = IhRing {
        vram_offset: 0,
        gpu_addr: 0,
        ring_size: 0,
        ptr_mask: 0,
        rptr: 0,
        wptr_slot: 0,
        rptr_slot: 0,
        wptr_addr: 0,
        wptr_vram: 0,
        rptr_vram: 0,
        doorbell_index: None,
        enabled: false,
        overflow: false,
        overflows: 0,
    };

    /// Reads the IV at rptr through BAR 0 and advances rptr.
    fn read_iv<M: GpuMemory + ?Sized>(&mut self, mem: &mut M) -> Result<IvEntry> {
        let mut bytes = [0u8; IV_BYTES as usize];
        mem.read_vram(self.vram_offset + self.rptr as u64, &mut bytes)?;

        let mut dw = [0u32; IV_DWORDS];
        for (index, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
            dw[index] = u32::from_le_bytes(*chunk);
        }

        self.rptr = (self.rptr + IV_BYTES) & self.ptr_mask;
        Ok(decode_iv(&dw))
    }
}

/// What IH needs from the device beyond registers and kernel VRAM.
pub trait IhContext: Hardware + GpuMemory + LifecycleHooks {
    fn writeback(&mut self) -> &mut Writeback;
    /// Bus address of the dummy page (adev->dummy_page_addr), for NBIO.
    fn dummy_page_bus(&self) -> u64;
    /// Enables PCI bus mastering (pci_set_master), which upstream does here.
    fn set_bus_master(&mut self) -> Result<()>;
    /// True when the device runs with MSI or MSI-X (adev->irq.msi_enabled).
    fn msi_enabled(&self) -> bool;
    /// adev->cg_flags and pg_flags from the COMMON block.
    fn gating_flags(&self) -> (u64, u32);
}

/// AMD_PG_SUPPORT_IH_SRAM_PG.
const PG_IH_SRAM: u32 = 1 << 18;

/// The IH 6.0 block: the primary ring, ring 1 (retry faults) and the soft ring.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ih6 {
    pub ih: IhRing,
    pub ih1: IhRing,
    pub soft: IhRing,
    pub retry_cam_enabled: bool,
    /// True while a full ASIC reset is in progress; interrupts are ignored then.
    pub in_reset: bool,
    /// The SMU driver table (VRAM offset) the thermal interrupts read the powerplay
    /// table through (IQ05); reserved here because no SMU block runs yet.
    pub smu_table: Option<u64>,
    /// Set by every IH hardware init (probe, resume, post-reset re-init): the THM and
    /// MP1 alerts lost their programming, so the kernel layer arms them again.
    pub thermal_rearm: bool,
}

impl Ih6 {
    pub const EMPTY: Ih6 = Ih6 {
        ih: IhRing::EMPTY,
        ih1: IhRing::EMPTY,
        soft: IhRing::EMPTY,
        retry_cam_enabled: false,
        in_reset: false,
        smu_table: None,
        thermal_rearm: false,
    };

    fn regs(id: IhRingId) -> Option<IhRegs> {
        match id {
            IhRingId::Primary => Some(RING0_REGS),
            IhRingId::Ring1 => Some(RING1_REGS),
            IhRingId::Soft => None,
        }
    }

    fn ring_mut(&mut self, id: IhRingId) -> &mut IhRing {
        match id {
            IhRingId::Primary => &mut self.ih,
            IhRingId::Ring1 => &mut self.ih1,
            IhRingId::Soft => &mut self.soft,
        }
    }

    /// ih_v6_0_toggle_ring_interrupts.
    fn toggle_ring<C: IhContext>(&mut self, hw: &mut C, id: IhRingId, enable: bool) -> Result<()> {
        use oss::ih_rb_cntl as cntl;
        let regs = match Self::regs(id) {
            Some(regs) => regs,
            None => return Ok(()),
        };

        if self.ring_mut(id).ring_size == 0 {
            return Ok(());
        }

        let mut value = cntl::RB_ENABLE.set(hw.read(regs.cntl)?, enable as u32);

        if enable {
            // Pulse the overflow clear bit 0, 1, 0 so the edge is seen.
            value = cntl::WPTR_OVERFLOW_CLEAR.set(value, 0);
            hw.write(regs.cntl, value)?;
            value = cntl::WPTR_OVERFLOW_CLEAR.set(value, 1);
            hw.write(regs.cntl, value)?;
            value = cntl::WPTR_OVERFLOW_CLEAR.set(value, 0);
        }

        if id == IhRingId::Primary {
            value = cntl::ENABLE_INTR.set(value, enable as u32);
        }

        hw.write(regs.cntl, value)?;
        let ring = self.ring_mut(id);
        ring.enabled = enable;

        if !enable {
            hw.write(regs.rptr, 0)?;
            hw.write(regs.wptr, 0)?;
            self.ring_mut(id).rptr = 0;
        }

        Ok(())
    }

    fn toggle_interrupts<C: IhContext>(&mut self, hw: &mut C, enable: bool) -> Result<()> {
        self.toggle_ring(hw, IhRingId::Primary, enable)?;
        self.toggle_ring(hw, IhRingId::Ring1, enable)
    }

    /// ih_v6_0_rb_cntl.
    fn rb_cntl(ring: &IhRing, value: u32) -> u32 {
        use oss::ih_rb_cntl as cntl;
        let rb_bufsz = (ring.ring_size / DWORD_BYTES as u32).trailing_zeros();
        let mut value = cntl::MC_SPACE.set(value, MC_SPACE_GPU_ADDRESS);
        value = cntl::WPTR_OVERFLOW_CLEAR.set(value, 1);
        value = cntl::WPTR_OVERFLOW_ENABLE.set(value, 1);
        value = cntl::RB_SIZE.set(value, rb_bufsz);
        value = cntl::WPTR_WRITEBACK_ENABLE.set(value, 1);
        value = cntl::MC_SNOOP.set(value, 1);
        value = cntl::MC_RO.set(value, 0);
        cntl::MC_VMID.set(value, 0)
    }

    fn doorbell_rptr(ring: &IhRing) -> u32 {
        use oss::ih_doorbell_rptr as doorbell;

        match ring.doorbell_index {
            Some(index) => doorbell::ENABLE.set(doorbell::OFFSET.set(0, index), 1),
            None => doorbell::ENABLE.set(0, 0),
        }
    }

    /// ih_v6_0_enable_ring.
    fn enable_ring<C: IhContext>(&mut self, hw: &mut C, id: IhRingId) -> Result<()> {
        use oss::ih_rb_cntl as cntl;
        let regs = match Self::regs(id) {
            Some(regs) => regs,
            None => return Ok(()),
        };
        let ring = *self.ring_mut(id);

        hw.write(regs.base, (ring.gpu_addr >> RB_BASE_SHIFT) as u32)?;
        hw.write(regs.base_hi, ((ring.gpu_addr >> RB_BASE_HI_SHIFT) & RB_BASE_HI_MASK) as u32)?;

        let mut value = Self::rb_cntl(&ring, hw.read(regs.cntl)?);
        match id {
            IhRingId::Primary => value = cntl::RPTR_REARM.set(value, hw.msi_enabled() as u32),
            _ => {
                value = cntl::WPTR_OVERFLOW_ENABLE.set(value, 0);
                value = cntl::RB_FULL_DRAIN_ENABLE.set(value, 1);
            }
        }
        hw.write(regs.cntl, value)?;

        if id == IhRingId::Primary {
            hw.write(oss::IH_RB_WPTR_ADDR_LO, ring.wptr_addr as u32)?;
            hw.write(oss::IH_RB_WPTR_ADDR_HI, ((ring.wptr_addr >> 32) & WPTR_ADDR_HI_MASK) as u32)?;
        }

        hw.write(regs.wptr, 0)?;
        hw.write(regs.rptr, 0)?;
        hw.write(regs.doorbell_rptr, Self::doorbell_rptr(&ring))
    }

    /// force_update_wptr_for_self_int.
    fn force_update_wptr_for_self_int<H: Hardware>(
        hw: &mut H,
        threshold: u32,
        timeout: u32,
        enabled: bool,
    ) -> Result<()> {
        let mut ih_cntl = hw.read(oss::IH_CNTL2)?;
        let mut rb_cntl = hw.read(oss::IH_RB_CNTL_RING1)?;
        ih_cntl = oss::ih_cntl2::SELF_IV_FORCE_WPTR_UPDATE_TIMEOUT.set(ih_cntl, timeout);
        ih_cntl = oss::ih_cntl2::SELF_IV_FORCE_WPTR_UPDATE_ENABLE.set(ih_cntl, enabled as u32);
        rb_cntl = oss::ih_rb_cntl_ring1::RB_USED_INT_THRESHOLD.set(rb_cntl, threshold);
        hw.write(oss::IH_RB_CNTL_RING1, rb_cntl)?;
        hw.write(oss::IH_CNTL2, ih_cntl)
    }

    /// ih_v6_0_irq_init.
    fn irq_init<C: IhContext>(&mut self, hw: &mut C) -> Result<()> {
        self.toggle_interrupts(hw, false)?;
        let dummy = hw.dummy_page_bus();
        ih_control(hw, dummy)?;

        for id in [IhRingId::Primary, IhRingId::Ring1] {
            if self.ring_mut(id).ring_size != 0 {
                self.enable_ring(hw, id)?;
            }
            self.ring_mut(id).overflow = false;
        }

        ih_doorbell_range(hw, self.ih.doorbell_index)?;

        let storm = hw.read(oss::IH_STORM_CLIENT_LIST_CNTL)?;
        hw.write(
            oss::IH_STORM_CLIENT_LIST_CNTL,
            oss::ih_storm_client_list_cntl::CLIENT18_IS_STORM_CLIENT.set(storm, 1),
        )?;
        let flood = hw.read(oss::IH_INT_FLOOD_CNTL)?;
        hw.write(oss::IH_INT_FLOOD_CNTL, oss::ih_int_flood_cntl::FLOOD_CNTL_ENABLE.set(flood, 1))?;
        let msi = hw.read(oss::IH_MSI_STORM_CTRL)?;
        hw.write(oss::IH_MSI_STORM_CTRL, oss::ih_msi_storm_ctrl::DELAY.set(msi, MSI_STORM_DELAY))?;

        if self.ih1.ring_size != 0 {
            let index = hw.read(oss::IH_RING1_CLIENT_CFG_INDEX)?;
            hw.write(oss::IH_RING1_CLIENT_CFG_INDEX, oss::ih_ring1_client_cfg_index::INDEX.set(index, 0))?;
            use oss::ih_ring1_client_cfg_data as data;
            let mut value = hw.read(oss::IH_RING1_CLIENT_CFG_DATA)?;
            value = data::CLIENT_ID.set(value, RING1_CLIENT_UTCL2);
            value = data::SOURCE_ID.set(value, 0);
            value = data::SOURCE_ID_MATCH_ENABLE.set(value, 1);
            hw.write(oss::IH_RING1_CLIENT_CFG_DATA, value)?;
        }

        hw.set_bus_master()?;

        // The retry CAM doorbell sits two past the IH doorbell.
        let doorbell = oss::ih_doorbell_rptr::ENABLE.set(oss::ih_doorbell_rptr::OFFSET.set(0, RETRY_CAM_DOORBELL), 1);
        hw.write(oss::IH_DOORBELL_RETRY_CAM, doorbell)?;
        use oss::ih_retry_int_cam_cntl as cam;
        let value = hw.read(oss::IH_RETRY_INT_CAM_CNTL)?;
        hw.write(oss::IH_RETRY_INT_CAM_CNTL, cam::CAM_SIZE.set(cam::ENABLE.set(value, 1), RETRY_CAM_SIZE))?;
        self.retry_cam_enabled = true;
        self.thermal_rearm = true;

        self.toggle_interrupts(hw, true)?;
        Self::force_update_wptr_for_self_int(hw, 0, SELF_IV_TIMEOUT, true)?;

        if self.soft.ring_size != 0 {
            self.soft.rptr = 0;
            self.soft.overflow = false;
            write_vram32(hw, self.soft.wptr_vram, 0)?;
            self.soft.enabled = true;
        }

        self.in_reset = false;
        Ok(())
    }

    /// ih_v6_0_irq_disable.
    fn irq_disable<C: IhContext>(&mut self, hw: &mut C) -> Result<()> {
        Self::force_update_wptr_for_self_int(hw, 0, SELF_IV_TIMEOUT, false)?;
        self.toggle_interrupts(hw, false)?;
        if self.soft.ring_size != 0 {
            self.soft.enabled = false;
            self.soft.rptr = 0;
            let _ = write_vram32(hw, self.soft.wptr_vram, 0);
        }
        hw.delay_us(DISABLE_WAIT_US);
        Ok(())
    }

    /// amdgpu_ih_ring_write for the 16 KiB soft ring (IQ01, IQ04): appends one IV
    /// without overwriting unread entries. Returns false when the soft ring is full.
    pub fn write_soft<H: GpuMemory + ?Sized>(&mut self, hw: &mut H, entry: &IvEntry) -> Result<bool> {
        if !self.soft.enabled || self.soft.ring_size == 0 || self.in_reset {
            return Ok(false);
        }

        let wptr = read_vram32(hw, self.soft.wptr_vram)? & self.soft.ptr_mask;
        let next = (wptr + IV_BYTES) & self.soft.ptr_mask;

        if next == self.soft.rptr {
            self.soft.overflows += 1;
            return Ok(false);
        }

        let dw = encode_iv(entry);
        let mut bytes = [0u8; IV_BYTES as usize];
        for (index, word) in dw.iter().enumerate() {
            bytes[index * 4..index * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }

        hw.write_vram(self.soft.vram_offset + wptr as u64, &bytes)?;
        write_vram32(hw, self.soft.wptr_vram, next)?;
        Ok(true)
    }

    /// True when the soft ring holds unread delegated vectors.
    pub fn has_soft_pending<H: GpuMemory + ?Sized>(&self, hw: &mut H) -> Result<bool> {
        if !self.soft.enabled || self.soft.ring_size == 0 || self.in_reset {
            return Ok(false);
        }

        let wptr = read_vram32(hw, self.soft.wptr_vram)? & self.soft.ptr_mask;
        Ok(wptr != self.soft.rptr)
    }

    /// ih_v6_0_get_wptr: the writeback value, or after an overflow the register,
    /// skipping to the oldest vector not overwritten and pulsing the clear bit.
    pub fn get_wptr<H: Hardware + GpuMemory>(&mut self, hw: &mut H, id: IhRingId) -> Result<u32> {
        use oss::ih_rb_cntl as cntl;
        let overflow = oss::ih_rb_wptr::RB_OVERFLOW;
        let ring = *self.ring_mut(id);
        let mut wptr = read_vram32(hw, ring.wptr_vram)?;

        let regs = match Self::regs(id) {
            Some(regs) if overflow.get(wptr) != 0 => regs,
            _ => return Ok(wptr & ring.ptr_mask),
        };

        wptr = hw.read(regs.wptr)?;
        if overflow.get(wptr) == 0 {
            return Ok(wptr & ring.ptr_mask);
        }

        wptr = overflow.set(wptr, 0);
        let ring = self.ring_mut(id);
        ring.rptr = (wptr + IV_BYTES) & ring.ptr_mask;
        ring.overflows += 1;

        let value = cntl::WPTR_OVERFLOW_CLEAR.set(hw.read(regs.cntl)?, 1);
        hw.write(regs.cntl, value)?;
        hw.write(regs.cntl, cntl::WPTR_OVERFLOW_CLEAR.set(value, 0))?;

        Ok(wptr & self.ring_mut(id).ptr_mask)
    }

    /// ih_v6_0_set_rptr: through the doorbell, with the rptr shadow updated.
    fn set_rptr<H: Hardware + GpuMemory>(&mut self, hw: &mut H, id: IhRingId) -> Result<()> {
        let ring = *self.ring_mut(id);

        match (id, ring.doorbell_index, Self::regs(id)) {
            (IhRingId::Soft, _, _) => Ok(()),
            (_, Some(index), _) => {
                write_vram32(hw, ring.rptr_vram, ring.rptr)?;
                hw.write_doorbell32(index, ring.rptr)
            }
            (_, None, Some(regs)) => hw.write(regs.rptr, ring.rptr),
            (_, None, None) => Ok(()),
        }
    }

    /// ih_v6_0_irq_rearm: rewrites the doorbell if the hardware missed it.
    pub fn rearm<H: Hardware + GpuMemory>(&mut self, hw: &mut H, id: IhRingId) -> Result<()> {
        let (ring, regs) = match Self::regs(id) {
            Some(regs) => (*self.ring_mut(id), regs),
            None => return Ok(()),
        };

        for _ in 0..MAX_REARM_RETRY {
            let value = hw.read(regs.rptr)?;

            match ring.doorbell_index {
                Some(index) if value < ring.ring_size && value != ring.rptr => hw.write_doorbell32(index, ring.rptr)?,
                _ => break,
            }
        }

        Ok(())
    }

    /// amdgpu_ih_process: drains the ring in passes of at most 32 IVs, handing each to
    /// dispatch, updates rptr, and repeats while the hardware wrote more. Returns the
    /// number of vectors handled.
    pub fn process<H: Hardware + GpuMemory>(
        &mut self,
        hw: &mut H,
        id: IhRingId,
        dispatch: &mut dyn FnMut(&mut H, IhRingId, &IvEntry),
    ) -> Result<u32> {
        if self.in_reset || !self.ring_mut(id).enabled {
            return Ok(0);
        }

        let mut handled = 0;
        let mut wptr = self.get_wptr(hw, id)?;

        loop {
            let mut count = MAX_NUM_IVS;

            while self.ring_mut(id).rptr != wptr && count > 1 {
                count -= 1;
                let entry = self.ring_mut(id).read_iv(hw)?;
                dispatch(hw, id, &entry);
                handled += 1;
            }

            if !self.ring_mut(id).overflow {
                self.set_rptr(hw, id)?;
            }

            wptr = self.get_wptr(hw, id)?;
            if wptr == self.ring_mut(id).rptr || self.ring_mut(id).overflow {
                return Ok(handled);
            }
        }
    }

    /// ih_v6_0_update_clockgating_state.
    fn update_clockgating<H: Hardware>(hw: &mut H, cg_flags: u64, enable: bool) -> Result<()> {
        use oss::ih_clk_ctrl as clk;

        if cg_flags & cg::IH_CG == 0 {
            return Ok(());
        }

        let field_value = (!enable) as u32;
        let old = hw.read(oss::IH_CLK_CTRL)?;
        let mut value = old;
        for field in [
            clk::DBUS_MUX_CLK_SOFT_OVERRIDE,
            clk::OSSSYS_SHARE_CLK_SOFT_OVERRIDE,
            clk::LIMIT_SMN_CLK_SOFT_OVERRIDE,
            clk::DYN_CLK_SOFT_OVERRIDE,
            clk::REG_CLK_SOFT_OVERRIDE,
        ] {
            value = field.set(value, field_value);
        }

        if value != old {
            hw.write(oss::IH_CLK_CTRL, value)?;
        }

        Ok(())
    }

    /// ih_v6_0_update_ih_mem_power_gating: DS mode for the buffer and retry CAM.
    fn update_mem_power_gating<H: Hardware>(hw: &mut H, enable: bool) -> Result<()> {
        use oss::ih_mem_power_ctrl as power;
        let mut value = power::IH_BUFFER_MEM_POWER_CTRL_EN.set(hw.read(oss::IH_MEM_POWER_CTRL)?, 0);
        hw.write(oss::IH_MEM_POWER_CTRL, value)?;

        let ds = enable as u32;
        value = power::IH_BUFFER_MEM_POWER_LS_EN.set(value, 0);
        value = power::IH_BUFFER_MEM_POWER_DS_EN.set(value, ds);
        value = power::IH_BUFFER_MEM_POWER_SD_EN.set(value, 0);
        value = power::IH_RETRY_INT_CAM_MEM_POWER_LS_EN.set(value, 0);
        value = power::IH_RETRY_INT_CAM_MEM_POWER_DS_EN.set(value, ds);
        value = power::IH_RETRY_INT_CAM_MEM_POWER_SD_EN.set(value, 0);
        value = power::IH_BUFFER_MEM_POWER_CTRL_EN.set(value, 1);
        hw.write(oss::IH_MEM_POWER_CTRL, value)
    }
}

impl<C: IhContext> IpBlock<C> for Ih6 {
    fn block_type(&self) -> BlockType {
        BlockType::Ih
    }

    fn name(&self) -> &'static str {
        "ih_v6_0"
    }

    /// The primary ring and ring 1 take 256 KiB each and doorbells IH and IH+1; the
    /// soft ring takes 16 KiB.
    fn sw_init(&mut self, hw: &mut C) -> Result<()> {
        let mut ih = IhRing::init_with(hw, IH_RING_SIZE)?;
        ih.doorbell_index = Some(DOORBELL_IH << DOORBELL64_TO_DWORD_SHIFT);
        let mut ih1 = IhRing::init_with(hw, IH_RING_SIZE)?;
        ih1.doorbell_index = Some((DOORBELL_IH + 1) << DOORBELL64_TO_DWORD_SHIFT);
        let soft = IhRing::init_with(hw, IH_SW_RING_SIZE)?;

        // Kernel VRAM can only be taken during probe; without it the thermal alerts
        // keep the fallback range.
        let smu_table = hw.reserve_vram(pptable13::DRIVER_TABLE_BYTES, pptable13::DRIVER_TABLE_ALIGN).ok();

        *self = Ih6 { ih, ih1, soft, retry_cam_enabled: false, in_reset: false, smu_table, thermal_rearm: false };
        Ok(())
    }

    fn sw_fini(&mut self, hw: &mut C) -> Result<()> {
        let wb = hw.writeback();

        for ring in [self.ih, self.ih1, self.soft] {
            if ring.ring_size != 0 {
                wb.free(ring.wptr_slot);
                wb.free(ring.rptr_slot);
            }
        }

        *self = Ih6::EMPTY;
        Ok(())
    }

    fn hw_init(&mut self, hw: &mut C) -> Result<()> {
        self.irq_init(hw)
    }

    fn hw_fini(&mut self, hw: &mut C) -> Result<()> {
        self.irq_disable(hw)
    }

    fn suspend(&mut self, hw: &mut C) -> Result<()> {
        self.irq_disable(hw)
    }

    fn resume(&mut self, hw: &mut C) -> Result<()> {
        self.irq_init(hw)
    }

    fn set_clockgating_state(&mut self, hw: &mut C, state: GatingState) -> Result<()> {
        let (cg_flags, _) = hw.gating_flags();
        Self::update_clockgating(hw, cg_flags, state == GatingState::Gate)
    }

    fn set_powergating_state(&mut self, hw: &mut C, state: GatingState) -> Result<()> {
        let (_, pg_flags) = hw.gating_flags();

        if pg_flags & PG_IH_SRAM == 0 {
            return Ok(());
        }

        Self::update_mem_power_gating(hw, state == GatingState::Gate)
    }

    fn get_clockgating_state(&mut self, hw: &mut C) -> u64 {
        match hw.read(oss::IH_CLK_CTRL) {
            Ok(0) => cg::IH_CG,
            _ => 0,
        }
    }
}

impl IhRing {
    /// amdgpu_ih_ring_init without bus addresses: the size is rounded to a power of
    /// two and the wptr and rptr shadows are writeback slots. Init through a context that owns the writeback table.
    fn init_with<C: IhContext>(hw: &mut C, ring_size: u32) -> Result<IhRing> {
        let ring_size = ring_size.next_power_of_two();
        let wptr_slot = hw.writeback().get()?;
        let rptr_slot = hw.writeback().get()?;
        let vram_offset = hw.reserve_host(ring_size as u64, RING_ALIGN)?;
        hw.fill_vram64(vram_offset, 0, ring_size as u64 / 8)?;
        let gpu_addr = hw.vram_gpu_address(vram_offset);
        let wb = hw.writeback();

        Ok(IhRing {
            vram_offset,
            gpu_addr,
            ring_size,
            ptr_mask: ring_size - 1,
            wptr_slot,
            rptr_slot,
            wptr_addr: wb.gpu_address(wptr_slot),
            wptr_vram: wb.vram_offset(wptr_slot),
            rptr_vram: wb.vram_offset(rptr_slot),
            ..IhRing::EMPTY
        })
    }
}
