//! Module: slate_xtx::ip::psp13
//! Purpose: the PSP 13.0.0 block: bootloader chain, KM ring, TMR, engine ucode and TAs.
//! Created: 2026-12-09
//! Ported from: amdgpu_psp.c (early_init, sw_init, hw_start, ring and command submit, TOC,
//! TMR, load_non_psp_fw, ASD, RL, HDCP, DTM, RAP, secure display, suspend, resume) and
//! psp_v13_0.c (bootloader loads, sOS checks, ring create and stop), Linux 7.4-rc6.
//! Architecture: the IP lifecycle runs this block in the firmware-loading step between
//! hardware phases 1 and 2. firmware::catalog supplies the files; psp_training runs the
//! runtime database and DRAM training; the context supplies VRAM ranges and copies.
//! Every PSP wait has a named bound and returns TimedOut for the recovery ladder.

use super::psp_training::{self, RuntimeDb, TrainingOps, TrainingRegion, TrainingState};
use super::soc21::flush_hdp;
use super::Hardware;
use crate::device::discovery::{DMU_HWID, MP0_HWID};
use crate::device::identity::PciIdentity;
use crate::device::ip::{BlockType, IpBlock, LifecycleHooks};
use crate::error::{Error, Result};
use crate::firmware::catalog::{self, CatalogInput, Firmware, FirmwareFailure, PspBin};
use crate::firmware::ucode::{fw_type, BlobId, UcodeId, UCODE_ID_COUNT};
use crate::ip::gmc11::McLayout;
use crate::owners::objects::{FirmwareImage, ObjectBridge};
use crate::owners::BridgeObject;
use crate::regs::mp0_13_0_0::{
    MP0_SMN_C2PMSG_35, MP0_SMN_C2PMSG_36, MP0_SMN_C2PMSG_58, MP0_SMN_C2PMSG_64, MP0_SMN_C2PMSG_67,
    MP0_SMN_C2PMSG_69, MP0_SMN_C2PMSG_70, MP0_SMN_C2PMSG_71, MP0_SMN_C2PMSG_81,
};

/// MP0 version this block drives.
pub const MP0_VERSION: (u8, u8, u8) = (13, 0, 0);

/// What the PSP block needs from the device beyond register access.
pub trait PspContext: Hardware + LifecycleHooks {
    type Objects: ObjectBridge;
    /// Typed-owner access for firmware requests.
    fn objects(&mut self) -> Self::Objects;
    fn identity(&self) -> PciIdentity;
    /// The memory controller layout GMC computed in sw_init.
    fn mc_layout(&self) -> Option<McLayout>;
    /// Reserves a fixed kernel range of CPU-visible VRAM; returns its VRAM offset.
    fn reserve_vram(&mut self, size: u64, align: u64) -> Result<u64>;
    /// Copies bytes to or from CPU-visible VRAM at a byte offset, through BAR 0.
    fn write_vram(&mut self, offset: u64, bytes: &[u8]) -> Result<()>;
    fn read_vram(&mut self, offset: u64, bytes: &mut [u8]) -> Result<()>;
    /// The DRAM training data region the VBIOS asks for, when it supports 2-stage training.
    fn training_region(&self) -> Option<TrainingRegion>;
    /// Saves size bytes of VRAM at offset into a kernel buffer, and puts them back.
    fn backup_vram(&mut self, offset: u64, size: u64) -> Result<BridgeObject>;
    fn restore_vram(&mut self, backup: &BridgeObject, offset: u64) -> Result<()>;

    /// False while blocks come back after an ASIC reset that lost VRAM: nothing in VRAM is
    /// worth saving, so long DRAM training skips its backup (and its allocation, RC17).
    fn vram_contents_matter(&self) -> bool {
        true
    }

    /// Sleeps in process context; the default spins, which a kernel context replaces.
    fn sleep_ms(&mut self, milliseconds: u32) {
        self.delay_us(milliseconds * MICROSECONDS_PER_MILLISECOND);
    }
}

const MICROSECONDS_PER_MILLISECOND: u32 = 1000;

/// adev->usec_timeout: psp_wait_for polls a register this many times, 1 us apart.
pub const PSP_WAIT_US: u32 = 100_000;
/// psp_v13_0_wait_for_bootloader tries ten full waits on discrete 13.0.0 parts.
pub const BOOTLOADER_RETRIES: u32 = 10;
/// adev->psp_timeout: command fence polls, each after a 150 us sleep (usleep_range 150-300).
pub const PSP_CMD_POLLS: u32 = 20_000;
pub const PSP_CMD_POLL_US: u32 = 150;
/// "There might be handshake issue with hardware which needs delay" after sOS and ring
/// commands (mdelay(20) upstream).
pub const PSP_HANDSHAKE_DELAY_MS: u32 = 20;

/// PSP buffer sizes (amdgpu_psp.h).
pub const PSP_1_MEG: u64 = 0x10_0000;
pub const PSP_FENCE_BUFFER_SIZE: u64 = 0x1000;
pub const PSP_CMD_BUFFER_SIZE: u64 = 0x1000;
pub const PSP_RING_SIZE: u32 = 0x1000;
/// PSP_TMR_SIZE for every part but Aldebaran, used when there is no TOC.
pub const PSP_TMR_SIZE: u64 = 0x40_0000;
pub const PSP_TMR_ALIGNMENT: u64 = 0x10_0000;
/// TA shared memory: 16 KiB for HDCP, DTM, RAP and secure display; ASD has none.
pub const PSP_TA_SHARED_MEM_SIZE: u32 = 0x4000;
const PAGE_BYTES: u64 = 4096;

/// The bootloader takes the firmware buffer address in MiB (fw_pri_mc_addr >> 20).
const FW_PRI_ADDRESS_SHIFT: u32 = 20;

/// C2PMSG_35 bootloader handshake: bit 31 set and every other bit clear means ready.
const BOOTLOADER_READY: u32 = 0x8000_0000;
const BOOTLOADER_READY_MASK: u32 = 0xFFFF_FFFF;

/// enum psp_bootloader_cmd.
pub mod bootloader_cmd {
    pub const LOAD_SYSDRV: u32 = 0x10000;
    pub const LOAD_SOSDRV: u32 = 0x20000;
    pub const LOAD_KEY_DATABASE: u32 = 0x80000;
    pub const LOAD_SOCDRV: u32 = 0xB0000;
    pub const LOAD_DBGDRV: u32 = 0xC0000;
    pub const LOAD_INTFDRV: u32 = 0xD0000;
    pub const LOAD_RASDRV: u32 = 0xE0000;
    pub const LOAD_IPKEYMGRDRV: u32 = 0xF0000;
    pub const DRAM_LONG_TRAIN: u32 = 0x100000;
    pub const DRAM_SHORT_TRAIN: u32 = 0x200000;
    pub const LOAD_TOS_SPL_TABLE: u32 = 0x1000_0000;
    pub const LOAD_SPDMDRV: u32 = 0x2000_0000;
}

/// C2PMSG_64 mailbox: response flag (GFX_FLAG_RESPONSE) under the response and status
/// masks; the ring commands of enum psp_gfx_crtl_cmd_id.
const GFX_FLAG_RESPONSE: u32 = 0x8000_0000;
const GFX_CMD_RESPONSE_MASK: u32 = 0x8000_0000;
const GFX_CMD_STATUS_MASK: u32 = 0x0000_FFFF;
const MBOX_TOS_FLAG_MASK: u32 = GFX_CMD_RESPONSE_MASK | GFX_CMD_STATUS_MASK;
const GFX_CTRL_CMD_ID_DESTROY_RINGS: u32 = 0x0003_0000;
#[cfg(not(target_os = "none"))]
const GFX_CTRL_CMD_ID_MODE1_RST: u32 = 0x0007_0000;
/// PSP_RING_TYPE__KM, shifted into the command field of C2PMSG_64.
const PSP_RING_TYPE_KM: u32 = 2;
const RING_TYPE_SHIFT: u32 = 16;

/// enum psp_gfx_cmd_id values this block sends.
pub mod gfx_cmd {
    pub const LOAD_TA: u32 = 0x01;
    pub const UNLOAD_TA: u32 = 0x02;
    pub const INVOKE_CMD: u32 = 0x03;
    pub const LOAD_ASD: u32 = 0x04;
    pub const SETUP_TMR: u32 = 0x05;
    pub const LOAD_IP_FW: u32 = 0x06;
    pub const DESTROY_TMR: u32 = 0x07;
    pub const LOAD_TOC: u32 = 0x20;
    pub const AUTOLOAD_RLC: u32 = 0x21;
    pub const BOOT_CFG: u32 = 0x22;
}

/// struct psp_gfx_cmd_resp layout: cmd_id at 8, the command union at 28, the response at
/// 864; inside the response, status, session id, ucode address in the TMR and TMR size.
mod cmd_layout {
    pub const CMD_ID: u64 = 8;
    pub const COMMAND: u64 = 28;
    pub const RESPONSE: u64 = 864;
    pub const RESP_STATUS: u64 = RESPONSE;
    pub const RESP_SESSION_ID: u64 = RESPONSE + 4;
    pub const RESP_FW_ADDR_LO: u64 = RESPONSE + 8;
    pub const RESP_FW_ADDR_HI: u64 = RESPONSE + 12;
    pub const RESP_TMR_SIZE: u64 = RESPONSE + 16;
    /// The command-specific response union (psp_gfx_uresp), such as the boot config.
    pub const RESP_URESP: u64 = RESPONSE + 64;
}

/// psp_gfx_cmd_setup_tmr flag: the driver passes both the GPU and the physical address.
const TMR_FLAG_VIRT_PHY_ADDR: u32 = 1 << 1;

/// struct psp_gfx_rb_frame: 64 bytes, fields at these byte offsets.
mod frame_layout {
    pub const CMD_BUF_ADDR_LO: u64 = 0;
    pub const CMD_BUF_ADDR_HI: u64 = 4;
    pub const FENCE_ADDR_LO: u64 = 12;
    pub const FENCE_ADDR_HI: u64 = 16;
    pub const FENCE_VALUE: u64 = 20;
    pub const BYTES: u32 = 64;
}

const DWORD_BYTES: u32 = 4;
const QWORD_BYTES: u64 = 8;

/// TA commands and status words (ta_rap_if.h, ta_secureDisplay_if.h).
const TA_CMD_RAP_INITIALIZE: u32 = 1;
const RAP_VALIDATION_METHOD_A: u32 = 1;
const TA_RAP_STATUS_SUCCESS: u32 = 1;
const RAP_STATUS_OFFSET: u64 = 12;
const TA_SECUREDISPLAY_COMMAND_QUERY_TA: u32 = 1;
const TA_SECUREDISPLAY_STATUS_SUCCESS: u32 = 0;
const TA_SECUREDISPLAY_STATUS_GENERIC_FAILURE: u32 = 1;
const SECUREDISPLAY_STATUS_OFFSET: u64 = 4;
/// sizeof(struct ta_rap_shared_memory) and sizeof(struct ta_securedisplay_cmd).
const TA_RAP_SHARED_MEMORY_BYTES: u64 = 104;
const TA_SECUREDISPLAY_CMD_BYTES: u64 = 48;

/// Bytes copied per step when staging firmware; kept small for the kernel stack.
const STAGE_CHUNK_BYTES: usize = 1024;

/// Bootloader steps of psp_hw_start, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Stage {
    Kdb = 0,
    Spl,
    SysDrv,
    SocDrv,
    IntfDrv,
    DbgDrv,
    RasDrv,
    IpkeymgrDrv,
    SpdmDrv,
    Sos,
}

/// Number of bootloader stages.
pub const STAGE_COUNT: usize = Stage::Sos as usize + 1;

/// What happened to a stage in the last hardware start.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StageResult {
    /// The firmware file carries no such component.
    #[default]
    Absent,
    /// psp_v13_0 has no loader for it (IPKEYMGR on 13.0.0).
    NoLoader,
    /// The sOS was already alive, so the bootloader was not asked (warm reset, rebind).
    Skipped,
    Loaded,
}

/// The trusted applications this block manages (ta_context per app).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TaKind {
    Asd = 0,
    Hdcp,
    Dtm,
    Rap,
    SecureDisplay,
    /// The RAS TA, loaded only on ECC SKUs with RAS on (OB03).
    Ras,
}

/// Number of managed TAs.
pub const TA_COUNT: usize = TaKind::Ras as usize + 1;

/// struct ta_context: the session PSP returned and the last response status.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TaSession {
    pub initialized: bool,
    pub session_id: u32,
    pub resp_status: u32,
    /// VRAM offset of the shared buffer, reserved once on first load.
    pub shared: Option<u64>,
    /// Cleared after a failure upstream marks as "don't try again".
    pub disabled: bool,
}

/// The fixed VRAM ranges sw_init reserves, as VRAM offsets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PspBuffers {
    pub fw_pri: u64,
    pub fence: u64,
    pub cmd: u64,
    pub ring: u64,
    pub fw_buf: u64,
    pub fw_buf_size: u64,
}

/// Where PSP put one ucode in the TMR (amdgpu_firmware_info tmr_mc_addr).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoadedUcode {
    pub tmr_address: u64,
    pub status: u32,
}

/// Why the block failed, kept for the probe log.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PspFailure {
    /// The MP0 block is not version 13.0.0.
    WrongVersion,
    Firmware(FirmwareFailure),
    /// A bootloader stage did not complete.
    Bootloader(Stage, Error),
    RingCreate(Error),
    Toc(Error),
    Tmr(Error),
    /// A ucode load command timed out.
    Ucode(UcodeId, Error),
    RlcAutoload(Error),
    Asd(Error),
    RegisterList(Error),
    Training(Error),
    Buffers(Error),
}

/// The PSP 13 block and every piece of state upstream keeps in struct psp_context.
pub struct Psp13 {
    pub firmware: Firmware,
    pub failure: Option<PspFailure>,
    pub buffers: Option<PspBuffers>,
    /// VRAM offset and size of the trusted memory region, once reserved.
    pub tmr: Option<(u64, u64)>,
    pub stages: [StageResult; STAGE_COUNT],
    /// sOS version read from C2PMSG_58 after the bootloader chain.
    pub sos_version: u32,
    pub ta: [TaSession; TA_COUNT],
    pub loaded: [Option<LoadedUcode>; UCODE_ID_COUNT],
    pub runtime_db: RuntimeDb,
    pub training: TrainingState,
    /// The RAS TA's init flags once RAS decided to load it; resume and reset reload it.
    pub ras: Option<RasTaInit>,
    fence_value: u32,
}

/// psp_check_pmfw_centralized_cstate_management: true for 13.0.0, so PMFW loads before
/// the TMR is set up; autoload_supported is true and boot_time_tmr false for 13.0.0.
const PMFW_CENTRALIZED_CSTATE_MANAGEMENT: bool = true;
const AUTOLOAD_SUPPORTED: bool = true;

impl Default for Psp13 {
    fn default() -> Psp13 {
        Psp13::new()
    }
}

impl core::fmt::Debug for Psp13 {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("Psp13")
            .field("failure", &self.failure)
            .field("buffers", &self.buffers)
            .field("tmr", &self.tmr)
            .field("stages", &self.stages)
            .field("sos_version", &self.sos_version)
            .finish()
    }
}

impl Psp13 {
    /// A block with no firmware, usable in a static.
    pub const fn new() -> Psp13 {
        Psp13 {
            firmware: Firmware::empty(),
            failure: None,
            buffers: None,
            tmr: None,
            stages: [StageResult::Absent; STAGE_COUNT],
            sos_version: 0,
            ta: [TaSession { initialized: false, session_id: 0, resp_status: 0, shared: None, disabled: false };
                TA_COUNT],
            loaded: [None; UCODE_ID_COUNT],
            runtime_db: RuntimeDb::EMPTY,
            training: TrainingState::new(),
            ras: None,
            fence_value: 0,
        }
    }

    /// Releases the firmware and forgets every range; the slot is reused on the next probe.
    /// Cleared in place: a fresh Psp13 is several KiB, too large for a kernel stack copy.
    pub fn reset(&mut self) {
        self.firmware.release();
        self.failure = None;
        self.buffers = None;
        self.tmr = None;
        self.stages = [StageResult::Absent; STAGE_COUNT];
        self.sos_version = 0;
        self.ta = [TaSession::default(); TA_COUNT];
        self.loaded.fill(None);
        self.runtime_db = RuntimeDb::EMPTY;
        self.training.clear();
        self.ras = None;
        self.fence_value = 0;
    }

    fn fail<T>(&mut self, failure: PspFailure, error: Error) -> Result<T> {
        self.failure = Some(failure);
        Err(error)
    }

    fn buffers(&self) -> Result<PspBuffers> {
        self.buffers.ok_or(Error::Busy)
    }
}

/// Polls a register until (value & mask) == expected, as psp_wait_for does.
pub fn wait_for<C: Hardware + ?Sized>(hw: &mut C, reg: crate::regs::Reg, expected: u32, mask: u32) -> Result<()> {
    for _ in 0..PSP_WAIT_US {
        if hw.read(reg)? & mask == expected {
            return Ok(());
        }

        hw.delay_us(1);
    }

    Err(Error::TimedOut)
}

/// Polls a register until it differs from previous (PSP_WAITREG_CHANGED).
fn wait_for_change<C: Hardware>(hw: &mut C, reg: crate::regs::Reg, previous: u32) -> Result<()> {
    for _ in 0..PSP_WAIT_US {
        if hw.read(reg)? != previous {
            return Ok(());
        }

        hw.delay_us(1);
    }

    Err(Error::TimedOut)
}

/// psp_v13_0_is_sos_alive: C2PMSG_81 is the sOS sign of life.
pub fn is_sos_alive<C: Hardware>(hw: &mut C) -> Result<bool> {
    Ok(hw.read(MP0_SMN_C2PMSG_81)? != 0)
}

/// psp_v13_0_wait_for_bootloader on 13.0.0: ten waits for C2PMSG_35 to read ready.
pub fn wait_for_bootloader<C: Hardware + ?Sized>(hw: &mut C) -> Result<()> {
    for _ in 0..BOOTLOADER_RETRIES {
        match wait_for(hw, MP0_SMN_C2PMSG_35, BOOTLOADER_READY, BOOTLOADER_READY_MASK) {
            Err(Error::TimedOut) => continue,
            other => return other,
        }
    }

    Err(Error::TimedOut)
}

/// psp_v13_0_mode1_reset: fallback Mode1 trigger through C2PMSG_64 when SMU does not
/// answer (RC09). Writes GFX_CTRL_CMD_ID_MODE1_RST and waits for the response flag.
#[cfg(not(target_os = "none"))]
pub fn mode1_reset<C: Hardware + ?Sized>(hw: &mut C) -> Result<()> {
    // The sOS takes the command only when its mailbox is idle: response flag set and
    // status bits clear (psp_v11_0_mode1_reset; psp_v13_0 leaves the hook empty).
    wait_for(hw, MP0_SMN_C2PMSG_64, GFX_FLAG_RESPONSE, MBOX_TOS_FLAG_MASK)?;
    let offset = hw.reg_offset(MP0_SMN_C2PMSG_64, 0)?;
    hw.write_dword(offset, GFX_CTRL_CMD_ID_MODE1_RST)
}

/// C2PMSG_33 bit 31: the bootloader is back after a PSP Mode1 reset.
#[cfg(not(target_os = "none"))]
const MODE1_DONE: u32 = 0x8000_0000;
/// The sOS needs this long to start the reset before its status can be read.
#[cfg(not(target_os = "none"))]
pub const PSP_MODE1_WAIT_MS: u32 = 500;

/// The second half of the PSP Mode1 reset, after PSP_MODE1_WAIT_MS: C2PMSG_33 reports
/// that the reset finished.
#[cfg(not(target_os = "none"))]
pub fn wait_mode1_done<C: Hardware + ?Sized>(hw: &mut C) -> Result<()> {
    wait_for(hw, crate::regs::mp0_13_0_0::MP0_SMN_C2PMSG_33, MODE1_DONE, MODE1_DONE)
}

fn mc_address<C: PspContext>(ctx: &C, offset: u64) -> Result<u64> {
    let layout = ctx.mc_layout().ok_or(Error::Busy)?;

    Ok(layout.vram_start + offset)
}

fn write_u32<C: PspContext>(ctx: &mut C, offset: u64, value: u32) -> Result<()> {
    ctx.write_vram(offset, &value.to_le_bytes())
}

fn read_u32<C: PspContext>(ctx: &mut C, offset: u64) -> Result<u32> {
    let mut bytes = [0; DWORD_BYTES as usize];
    ctx.read_vram(offset, &mut bytes)?;

    Ok(u32::from_le_bytes(bytes))
}

/// Copies a section of a firmware image into VRAM in small chunks.
fn stage_bytes<C: PspContext>(ctx: &mut C, image: &FirmwareImage, from: u64, size: u64, to: u64) -> Result<()> {
    let mut objects = ctx.objects();
    let mut chunk = [0u8; STAGE_CHUNK_BYTES];
    let mut done = 0;

    while done < size {
        let length = (size - done).min(STAGE_CHUNK_BYTES as u64) as usize;
        image.copy(&mut objects, from + done, &mut chunk[..length])?;
        ctx.write_vram(to + done, &chunk[..length])?;
        done += length as u64;
    }

    Ok(())
}

impl Psp13 {
    /// psp_copy_fw: clears the 1 MiB firmware buffer and copies one component into it.
    fn copy_fw<C: PspContext>(&self, ctx: &mut C, blob: BlobId, bin: &PspBin) -> Result<()> {
        let buffers = self.buffers()?;
        let size = bin.section.size as u64;

        if size == 0 || size > PSP_1_MEG {
            return Err(Error::InvalidArgument);
        }

        let image = self.firmware.image(blob).ok_or(Error::NoDevice)?;
        ctx.vram_fill64(buffers.fw_pri, 0, PSP_1_MEG / QWORD_BYTES)?;
        stage_bytes(ctx, image, bin.section.offset, size, buffers.fw_pri)
    }

    /// psp_v13_0_bootloader_load_component: skipped when the sOS is already alive.
    fn load_component<C: PspContext>(&mut self, ctx: &mut C, bin: PspBin, command: u32) -> Result<StageResult> {
        if is_sos_alive(ctx)? {
            return Ok(StageResult::Skipped);
        }

        wait_for_bootloader(ctx)?;
        self.copy_fw(ctx, BlobId::PspSos, &bin)?;

        let fw_pri = mc_address(ctx, self.buffers()?.fw_pri)?;
        ctx.write(MP0_SMN_C2PMSG_36, (fw_pri >> FW_PRI_ADDRESS_SHIFT) as u32)?;
        ctx.write(MP0_SMN_C2PMSG_35, command)?;
        wait_for_bootloader(ctx)?;

        Ok(StageResult::Loaded)
    }

    /// psp_v13_0_bootloader_load_sos: sends the sOS and waits for its sign of life to move.
    fn load_sos<C: PspContext>(&mut self, ctx: &mut C) -> Result<StageResult> {
        if is_sos_alive(ctx)? {
            self.sos_version = ctx.read(MP0_SMN_C2PMSG_58)?;
            return Ok(StageResult::Skipped);
        }

        wait_for_bootloader(ctx)?;
        let sos = self.firmware.sos.sos;
        self.copy_fw(ctx, BlobId::PspSos, &sos)?;

        let fw_pri = mc_address(ctx, self.buffers()?.fw_pri)?;
        ctx.write(MP0_SMN_C2PMSG_36, (fw_pri >> FW_PRI_ADDRESS_SHIFT) as u32)?;
        ctx.write(MP0_SMN_C2PMSG_35, bootloader_cmd::LOAD_SOSDRV)?;
        ctx.sleep_ms(PSP_HANDSHAKE_DELAY_MS);

        // Upstream samples C2PMSG_81 after the delay and waits for it to change again.
        let previous = ctx.read(MP0_SMN_C2PMSG_81)?;
        wait_for_change(ctx, MP0_SMN_C2PMSG_81, previous)?;
        self.sos_version = ctx.read(MP0_SMN_C2PMSG_58)?;

        Ok(StageResult::Loaded)
    }

    /// The bootloader chain of psp_hw_start. Each present component is loaded in order
    /// unless the sOS is alive; 13.0.0 has no IPKEYMGR loader. Like upstream psp_v13_0,
    /// the SPL step hands the bootloader the KDB bytes with the SPL-table command.
    fn bootloader_chain<C: PspContext>(&mut self, ctx: &mut C) -> Result<()> {
        let sos = self.firmware.sos;
        let chain = [
            (Stage::Kdb, sos.kdb, Some(bootloader_cmd::LOAD_KEY_DATABASE)),
            (Stage::Spl, if sos.spl.is_valid() { sos.kdb } else { sos.spl }, Some(bootloader_cmd::LOAD_TOS_SPL_TABLE)),
            (Stage::SysDrv, sos.sys, Some(bootloader_cmd::LOAD_SYSDRV)),
            (Stage::SocDrv, sos.soc_drv, Some(bootloader_cmd::LOAD_SOCDRV)),
            (Stage::IntfDrv, sos.intf_drv, Some(bootloader_cmd::LOAD_INTFDRV)),
            (Stage::DbgDrv, sos.dbg_drv, Some(bootloader_cmd::LOAD_DBGDRV)),
            (Stage::RasDrv, sos.ras_drv, Some(bootloader_cmd::LOAD_RASDRV)),
            (Stage::IpkeymgrDrv, sos.ipkeymgr_drv, None),
            (Stage::SpdmDrv, sos.spdm_drv, Some(bootloader_cmd::LOAD_SPDMDRV)),
        ];

        self.stages = [StageResult::Absent; STAGE_COUNT];

        for (stage, bin, command) in chain {
            let present = if stage == Stage::Spl { sos.spl.is_valid() } else { bin.is_valid() };

            if !present {
                continue;
            }

            let result = match command {
                Some(command) => self.load_component(ctx, bin, command),
                None => Ok(StageResult::NoLoader),
            };

            match result {
                Ok(outcome) => self.stages[stage as usize] = outcome,
                Err(error) => return self.fail(PspFailure::Bootloader(stage, error), error),
            }
        }

        if sos.sos.is_valid() {
            match self.load_sos(ctx) {
                Ok(outcome) => self.stages[Stage::Sos as usize] = outcome,
                Err(error) => return self.fail(PspFailure::Bootloader(Stage::Sos, error), error),
            }
        }

        Ok(())
    }

    /// psp_v13_0_ring_create (bare metal): wait for the sOS mailbox, then hand it the ring.
    fn ring_create<C: PspContext>(&mut self, ctx: &mut C) -> Result<()> {
        let ring = mc_address(ctx, self.buffers()?.ring)?;

        wait_for(ctx, MP0_SMN_C2PMSG_64, GFX_FLAG_RESPONSE, MBOX_TOS_FLAG_MASK)?;
        ctx.write(MP0_SMN_C2PMSG_69, ring as u32)?;
        ctx.write(MP0_SMN_C2PMSG_70, (ring >> u32::BITS) as u32)?;
        ctx.write(MP0_SMN_C2PMSG_71, PSP_RING_SIZE)?;
        ctx.write(MP0_SMN_C2PMSG_64, PSP_RING_TYPE_KM << RING_TYPE_SHIFT)?;
        ctx.sleep_ms(PSP_HANDSHAKE_DELAY_MS);

        wait_for(ctx, MP0_SMN_C2PMSG_64, GFX_FLAG_RESPONSE, MBOX_TOS_FLAG_MASK)
    }

    /// psp_v13_0_ring_stop (bare metal): ask the sOS to destroy the rings.
    fn ring_stop<C: PspContext>(&mut self, ctx: &mut C) -> Result<()> {
        ctx.write(MP0_SMN_C2PMSG_64, GFX_CTRL_CMD_ID_DESTROY_RINGS)?;
        ctx.sleep_ms(PSP_HANDSHAKE_DELAY_MS);

        wait_for(ctx, MP0_SMN_C2PMSG_64, GFX_FLAG_RESPONSE, MBOX_TOS_FLAG_MASK)
    }

    /// psp_ring_cmd_submit: writes one 64-byte frame at the PSP write pointer.
    fn ring_submit<C: PspContext>(&mut self, ctx: &mut C, cmd_mc: u64, fence_mc: u64, index: u32) -> Result<()> {
        let ring = self.buffers()?.ring;
        let ring_size_dw = PSP_RING_SIZE / DWORD_BYTES;
        let frame_dw = frame_layout::BYTES / DWORD_BYTES;
        let wptr = ctx.read(MP0_SMN_C2PMSG_67)?;

        let frame_index = if wptr % ring_size_dw == 0 { 0 } else { wptr / frame_dw };
        let frame_count = PSP_RING_SIZE / frame_layout::BYTES;

        if frame_index >= frame_count {
            return Err(Error::InvalidArgument);
        }

        let frame = ring + (frame_index * frame_layout::BYTES) as u64;
        ctx.vram_fill64(frame, 0, frame_layout::BYTES as u64 / QWORD_BYTES)?;
        write_u32(ctx, frame + frame_layout::CMD_BUF_ADDR_HI, (cmd_mc >> u32::BITS) as u32)?;
        write_u32(ctx, frame + frame_layout::CMD_BUF_ADDR_LO, cmd_mc as u32)?;
        write_u32(ctx, frame + frame_layout::FENCE_ADDR_HI, (fence_mc >> u32::BITS) as u32)?;
        write_u32(ctx, frame + frame_layout::FENCE_ADDR_LO, fence_mc as u32)?;
        write_u32(ctx, frame + frame_layout::FENCE_VALUE, index)?;
        flush_hdp(ctx)?;

        ctx.write(MP0_SMN_C2PMSG_67, (wptr + frame_dw) % ring_size_dw)
    }

    /// psp_cmd_submit_buf: writes the command (cmd_id plus command dwords) into the zeroed
    /// command buffer, submits it and polls the fence. A non-zero response status is only
    /// reported, as upstream does for PSP firmware that leaves it set; a timeout fails.
    fn submit<C: PspContext>(&mut self, ctx: &mut C, cmd_id: u32, command: &[u32]) -> Result<CommandResponse> {
        let buffers = self.buffers()?;

        if cmd_layout::COMMAND + (command.len() as u64) * DWORD_BYTES as u64 > cmd_layout::RESPONSE {
            return Err(Error::InvalidArgument);
        }

        ctx.vram_fill64(buffers.cmd, 0, PSP_CMD_BUFFER_SIZE / QWORD_BYTES)?;
        write_u32(ctx, buffers.cmd + cmd_layout::CMD_ID, cmd_id)?;

        for (index, value) in command.iter().enumerate() {
            write_u32(ctx, buffers.cmd + cmd_layout::COMMAND + (index as u64) * DWORD_BYTES as u64, *value)?;
        }

        self.fence_value = self.fence_value.wrapping_add(1);
        let index = self.fence_value;
        let cmd_mc = mc_address(ctx, buffers.cmd)?;
        let fence_mc = mc_address(ctx, buffers.fence)?;

        if let Err(error) = self.ring_submit(ctx, cmd_mc, fence_mc, index) {
            self.fence_value = self.fence_value.wrapping_sub(1);
            return Err(error);
        }

        // HDP 6.0 has no read-cache invalidate, so the fence is read directly.
        let mut signalled = false;

        for _ in 0..PSP_CMD_POLLS {
            if read_u32(ctx, buffers.fence)? == index {
                signalled = true;
                break;
            }

            ctx.delay_us(PSP_CMD_POLL_US);
        }

        let response = CommandResponse {
            status: read_u32(ctx, buffers.cmd + cmd_layout::RESP_STATUS)?,
            session_id: read_u32(ctx, buffers.cmd + cmd_layout::RESP_SESSION_ID)?,
            fw_address: (read_u32(ctx, buffers.cmd + cmd_layout::RESP_FW_ADDR_HI)? as u64) << u32::BITS
                | read_u32(ctx, buffers.cmd + cmd_layout::RESP_FW_ADDR_LO)? as u64,
            tmr_size: read_u32(ctx, buffers.cmd + cmd_layout::RESP_TMR_SIZE)?,
            uresp: read_u32(ctx, buffers.cmd + cmd_layout::RESP_URESP)?,
        };

        if !signalled {
            return Err(Error::TimedOut);
        }

        Ok(response)
    }
}

/// The parts of struct psp_gfx_resp the driver reads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CommandResponse {
    pub status: u32,
    pub session_id: u32,
    pub fw_address: u64,
    pub tmr_size: u32,
    /// The first word of the command-specific response.
    pub uresp: u32,
}

const fn low(value: u64) -> u32 {
    value as u32
}

const fn high(value: u64) -> u32 {
    (value >> u32::BITS) as u32
}

impl Psp13 {
    /// psp_load_toc: PSP parses the TOC and answers with the TMR size it needs.
    fn load_toc<C: PspContext>(&mut self, ctx: &mut C) -> Result<u32> {
        let toc = self.firmware.sos.toc;
        self.copy_fw(ctx, BlobId::PspSos, &toc)?;

        let fw_pri = mc_address(ctx, self.buffers()?.fw_pri)?;
        let response = self.submit(ctx, gfx_cmd::LOAD_TOC, &[low(fw_pri), high(fw_pri), toc.section.size])?;

        Ok(response.tmr_size)
    }

    /// psp_tmr_init: sizes the TMR from the TOC (or PSP_TMR_SIZE) and reserves it once,
    /// 1 MiB aligned, in VRAM.
    fn tmr_init<C: PspContext>(&mut self, ctx: &mut C) -> Result<()> {
        let mut size = PSP_TMR_SIZE;

        if self.firmware.sos.toc.is_valid() {
            size = match self.load_toc(ctx) {
                Ok(tmr_size) => tmr_size as u64,
                Err(error) => return self.fail(PspFailure::Toc(error), error),
            };
        }

        // The TMR is a whole number of pages, as amdgpu_bo_size reports the buffer upstream.
        let size = size.next_multiple_of(PAGE_BYTES);

        if self.tmr.is_none() {
            let reserved = ctx.reserve_vram(size, PSP_TMR_ALIGNMENT);
            match reserved {
                Ok(offset) => self.tmr = Some((offset, size)),
                Err(error) => return self.fail(PspFailure::Tmr(error), error),
            }
        }

        Ok(())
    }

    /// psp_tmr_load: SETUP_TMR with the TMR's GPU address and its physical address.
    fn tmr_load<C: PspContext>(&mut self, ctx: &mut C) -> Result<()> {
        let (offset, size) = self.tmr.ok_or(Error::Busy)?;
        let layout = ctx.mc_layout().ok_or(Error::Busy)?;
        let mc = layout.vram_start + offset;
        let pa = layout.mc_to_pa(mc);
        let command = [low(mc), high(mc), size as u32, TMR_FLAG_VIRT_PHY_ADDR, low(pa), high(pa)];

        self.submit(ctx, gfx_cmd::SETUP_TMR, &command).map(|_| ())
    }

    /// psp_tmr_unload: DESTROY_TMR.
    fn tmr_unload<C: PspContext>(&mut self, ctx: &mut C) -> Result<()> {
        self.submit(ctx, gfx_cmd::DESTROY_TMR, &[]).map(|_| ())
    }

    /// psp_execute_ip_fw_load for one ucode staged in the firmware buffer.
    fn load_ucode<C: PspContext>(&mut self, ctx: &mut C, id: UcodeId) -> Result<()> {
        let buffers = self.buffers()?;
        let (entry, offset) = self
            .firmware
            .ucode
            .layout()
            .find(|(candidate, _, _)| *candidate == id)
            .map(|(_, entry, offset)| (entry, offset))
            .ok_or(Error::InvalidArgument)?;
        let fw_type = id.psp_fw_type().ok_or(Error::InvalidArgument)?;
        let mc = mc_address(ctx, buffers.fw_buf + offset)?;

        let response = self.submit(ctx, gfx_cmd::LOAD_IP_FW, &[low(mc), high(mc), entry.section.size, fw_type])?;
        self.loaded[id as usize] = Some(LoadedUcode { tmr_address: response.fw_address, status: response.status });

        Ok(())
    }

    /// psp_execute_ip_fw_load for a buffer the caller built, such as the VCN DPG SRAM
    /// table (amdgpu_vcn_psp_update_sram): LOAD_IP_FW with its GPU address and size.
    pub fn load_ip_fw<C: PspContext>(&mut self, ctx: &mut C, id: UcodeId, mc: u64, size: u32) -> Result<()> {
        let fw_type = id.psp_fw_type().ok_or(Error::InvalidArgument)?;
        let response = self.submit(ctx, gfx_cmd::LOAD_IP_FW, &[low(mc), high(mc), size, fw_type])?;
        self.loaded[id as usize] = Some(LoadedUcode { tmr_address: response.fw_address, status: response.status });
        Ok(())
    }

    /// Where PSP put a ucode in the TMR (tmr_mc_addr), once loaded.
    pub fn tmr_address(&self, id: UcodeId) -> Option<u64> {
        self.loaded.get(id as usize).copied().flatten().map(|loaded| loaded.tmr_address)
    }

    /// amdgpu_ucode_init_bo: copies every registered ucode into its page of the firmware
    /// buffer. The buffer is VRAM here (upstream's VRAM option), which a reset or suspend
    /// clears, so it is refilled on every start rather than only the first.
    fn stage_ucode<C: PspContext>(&self, ctx: &mut C) -> Result<()> {
        let buffers = self.buffers()?;

        for (_, entry, offset) in self.firmware.ucode.layout() {
            let image = self.firmware.image(entry.blob).ok_or(Error::NoDevice)?;
            stage_bytes(ctx, image, entry.section.offset, entry.section.size as u64, buffers.fw_buf + offset)?;
        }

        Ok(())
    }

    /// fw_load_skip_check for 13.0.0 with autoload: SMC goes before the TMR instead, the
    /// MEC jump tables are part of autoload, and P2S tables are loaded separately.
    fn skip_in_main_pass(id: UcodeId) -> bool {
        match id {
            UcodeId::Smc => AUTOLOAD_SUPPORTED || PMFW_CENTRALIZED_CSTATE_MANAGEMENT,
            UcodeId::CpMec1Jt | UcodeId::CpMec2Jt => AUTOLOAD_SUPPORTED,
            UcodeId::P2sTable => true,
            _ => false,
        }
    }

    /// psp_load_non_psp_fw: every registered ucode in identifier order, then the RLC
    /// autoload command right after RLC_G, when PSP has all the graphics firmware.
    fn load_non_psp_fw<C: PspContext>(&mut self, ctx: &mut C) -> Result<()> {
        let mut ids = [None; UCODE_ID_COUNT];

        for (slot, (id, _, _)) in ids.iter_mut().zip(self.firmware.ucode.layout()) {
            *slot = Some(id);
        }

        for id in ids.iter().flatten().copied() {
            if Psp13::skip_in_main_pass(id) {
                continue;
            }

            if let Err(error) = self.load_ucode(ctx, id) {
                return self.fail(PspFailure::Ucode(id, error), error);
            }

            if AUTOLOAD_SUPPORTED && id == UcodeId::RlcG {
                if let Err(error) = self.submit(ctx, gfx_cmd::AUTOLOAD_RLC, &[]) {
                    return self.fail(PspFailure::RlcAutoload(error), error);
                }
            }
        }

        Ok(())
    }

    /// psp_load_smu_fw: SMC firmware through PSP, before the TMR on 13.0.0.
    fn load_smu_fw<C: PspContext>(&mut self, ctx: &mut C) -> Result<()> {
        if self.firmware.ucode.get(UcodeId::Smc).is_none() {
            return Ok(());
        }

        self.load_ucode(ctx, UcodeId::Smc).or_else(|error| self.fail(PspFailure::Ucode(UcodeId::Smc, error), error))
    }

    /// psp_hw_start for bare metal 13.0.0.
    fn hw_start<C: PspContext>(&mut self, ctx: &mut C) -> Result<()> {
        self.bootloader_chain(ctx)?;

        if let Err(error) = self.ring_create(ctx) {
            return self.fail(PspFailure::RingCreate(error), error);
        }

        self.tmr_init(ctx)?;

        if PMFW_CENTRALIZED_CSTATE_MANAGEMENT {
            self.load_smu_fw(ctx)?;
        }

        self.tmr_load(ctx).or_else(|error| self.fail(PspFailure::Tmr(error), error))
    }

    /// psp_rl_load: the register list from the SOS file, through the firmware buffer.
    fn rl_load<C: PspContext>(&mut self, ctx: &mut C) -> Result<()> {
        let rl = self.firmware.sos.rl;

        if !rl.is_valid() {
            return Ok(());
        }

        self.copy_fw(ctx, BlobId::PspSos, &rl)?;
        let fw_pri = mc_address(ctx, self.buffers()?.fw_pri)?;
        let command = [low(fw_pri), high(fw_pri), rl.section.size, fw_type::REG_LIST];

        self.submit(ctx, gfx_cmd::LOAD_IP_FW, &command).map(|_| ())
    }

    /// The load sequence shared by hw_init and resume after the TMR: engine ucode, ASD,
    /// the register list, then the optional TAs whose failures are only recorded.
    fn load_after_start<C: PspContext>(&mut self, ctx: &mut C) -> Result<()> {
        self.load_non_psp_fw(ctx)?;

        if let Err(error) = self.ta_load(ctx, TaKind::Asd) {
            return self.fail(PspFailure::Asd(error), error);
        }

        if let Err(error) = self.rl_load(ctx) {
            return self.fail(PspFailure::RegisterList(error), error);
        }

        if self.firmware.blobs[BlobId::PspTa as usize].is_some() {
            // psp_load_fw's order: RAS first (ECC SKUs with RAS on only), then display TAs.
            let _ = self.ras_initialize(ctx);
            let _ = self.ta_load(ctx, TaKind::Hdcp);
            let _ = self.ta_load(ctx, TaKind::Dtm);
            let _ = self.rap_initialize(ctx);
            let _ = self.securedisplay_initialize(ctx);
        }

        Ok(())
    }

    /// psp_load_fw: ring, bootloader, TMR, ucode and TAs. On failure the ring is stopped;
    /// everything else is torn down by hw_fini, as upstream leaves it.
    fn load_fw<C: PspContext>(&mut self, ctx: &mut C) -> Result<()> {
        let buffers = self.buffers()?;
        ctx.vram_fill64(buffers.fence, 0, PSP_FENCE_BUFFER_SIZE / QWORD_BYTES)?;

        let result = self.stage_ucode(ctx).and_then(|()| self.hw_start(ctx)).and_then(|()| self.load_after_start(ctx));

        if result.is_err() {
            let _ = self.ring_stop(ctx);
        }

        result
    }
}

/// psp_ta_load and friends: which bytes and shared size each TA uses.
impl Psp13 {
    fn ta_binary(&self, kind: TaKind) -> PspBin {
        let ta = &self.firmware.ta;

        match kind {
            TaKind::Asd => ta.asd,
            TaKind::Hdcp => ta.hdcp,
            TaKind::Dtm => ta.dtm,
            TaKind::Rap => ta.rap,
            TaKind::SecureDisplay => ta.securedisplay,
            TaKind::Ras => ta.ras,
        }
    }

    /// psp_ta_load: copy the TA to the firmware buffer and LOAD_TA (LOAD_ASD for ASD).
    /// HDCP, DTM and secure display are skipped when the display block is harvested.
    fn ta_load<C: PspContext>(&mut self, ctx: &mut C, kind: TaKind) -> Result<()> {
        let bin = self.ta_binary(kind);
        let session = self.ta[kind as usize];

        if !bin.is_valid() || session.disabled {
            return Ok(());
        }

        let display = matches!(kind, TaKind::Hdcp | TaKind::Dtm | TaKind::SecureDisplay);
        if display && !has_display_hardware(ctx) {
            return Ok(());
        }

        let (load_type, shared_size) = match kind {
            TaKind::Asd => (gfx_cmd::LOAD_ASD, 0),
            _ => (gfx_cmd::LOAD_TA, PSP_TA_SHARED_MEM_SIZE),
        };

        let shared = if shared_size == 0 { None } else { Some(self.ta_shared_reserve(ctx, kind)?) };

        let blob = BlobId::PspTa;
        self.copy_fw(ctx, blob, &bin)?;

        let fw_pri = mc_address(ctx, self.buffers()?.fw_pri)?;
        let shared_mc = match shared {
            Some(offset) => mc_address(ctx, offset)?,
            None => 0,
        };
        let command = [low(fw_pri), high(fw_pri), bin.section.size, low(shared_mc), high(shared_mc), shared_size];
        let response = self.submit(ctx, load_type, &command)?;

        let session = &mut self.ta[kind as usize];
        session.resp_status = response.status;
        session.session_id = response.session_id;
        session.initialized = true;

        Ok(())
    }

    /// psp_ta_init_shared_buf: the TA's shared buffer, reserved once and kept.
    fn ta_shared_reserve<C: PspContext>(&mut self, ctx: &mut C, kind: TaKind) -> Result<u64> {
        if let Some(offset) = self.ta[kind as usize].shared {
            return Ok(offset);
        }
        let offset = ctx.reserve_vram(PSP_TA_SHARED_MEM_SIZE as u64, PAGE_BYTES)?;
        self.ta[kind as usize].shared = Some(offset);
        Ok(offset)
    }

    /// psp_ta_unload for an initialized TA.
    fn ta_unload<C: PspContext>(&mut self, ctx: &mut C, kind: TaKind) -> Result<()> {
        let session = self.ta[kind as usize];

        if !session.initialized {
            return Ok(());
        }

        let response = self.submit(ctx, gfx_cmd::UNLOAD_TA, &[session.session_id]);
        let session = &mut self.ta[kind as usize];
        session.initialized = false;

        if let Ok(response) = response {
            session.resp_status = response.status;
        }

        response.map(|_| ())
    }

    /// psp_ta_invoke: INVOKE_CMD with the session and TA command.
    fn ta_invoke<C: PspContext>(&mut self, ctx: &mut C, kind: TaKind, ta_cmd_id: u32) -> Result<()> {
        let session = self.ta[kind as usize].session_id;
        let response = self.submit(ctx, gfx_cmd::INVOKE_CMD, &[session, ta_cmd_id])?;
        self.ta[kind as usize].resp_status = response.status;

        Ok(())
    }

    /// psp_hdcp_invoke and psp_dtm_invoke for the display code: a TA that is not loaded
    /// answers nothing and succeeds, as upstream; returns the TA's response status.
    pub fn invoke<C: PspContext>(&mut self, ctx: &mut C, kind: TaKind, ta_cmd_id: u32) -> Result<u32> {
        if !self.ta[kind as usize].initialized {
            return Ok(0);
        }

        self.ta_invoke(ctx, kind, ta_cmd_id)?;

        Ok(self.ta[kind as usize].resp_status)
    }

    /// The VRAM offset of a loaded TA's shared buffer, where its command structure goes.
    pub fn ta_shared_buffer(&self, kind: TaKind) -> Option<u64> {
        let session = self.ta[kind as usize];

        if session.initialized {
            session.shared
        } else {
            None
        }
    }

    /// psp_rap_initialize: load the RAP TA and ask it to initialize; on any failure it is
    /// unloaded again. Navi 31 TA files carry no RAP TA, so this normally does nothing.
    fn rap_initialize<C: PspContext>(&mut self, ctx: &mut C) -> Result<()> {
        if !self.ta_binary(TaKind::Rap).is_valid() {
            return Ok(());
        }

        self.ta_load(ctx, TaKind::Rap)?;
        let shared = self.ta[TaKind::Rap as usize].shared.ok_or(Error::Busy)?;

        ctx.vram_fill64(shared, 0, TA_RAP_SHARED_MEMORY_BYTES / QWORD_BYTES)?;
        write_u32(ctx, shared, TA_CMD_RAP_INITIALIZE)?;
        write_u32(ctx, shared + DWORD_BYTES as u64, RAP_VALIDATION_METHOD_A)?;

        let invoked = self.ta_invoke(ctx, TaKind::Rap, TA_CMD_RAP_INITIALIZE);
        let status = read_u32(ctx, shared + RAP_STATUS_OFFSET)?;

        if invoked.is_err() || status != TA_RAP_STATUS_SUCCESS {
            let _ = self.ta_unload(ctx, TaKind::Rap);
            return invoked;
        }

        Ok(())
    }

    /// psp_securedisplay_initialize: load, then QUERY_TA. A load failure or a non-zero
    /// load status disables further attempts; a failed query unloads the TA.
    fn securedisplay_initialize<C: PspContext>(&mut self, ctx: &mut C) -> Result<()> {
        let kind = TaKind::SecureDisplay;

        if !self.ta_binary(kind).is_valid() || self.ta[kind as usize].disabled || !has_display_hardware(ctx) {
            return Ok(());
        }

        let loaded = self.ta_load(ctx, kind);

        if loaded.is_err() || self.ta[kind as usize].resp_status != 0 {
            self.ta[kind as usize].disabled = true;
            self.ta[kind as usize].initialized = false;
            return loaded;
        }

        let shared = self.ta[kind as usize].shared.ok_or(Error::Busy)?;
        ctx.vram_fill64(shared, 0, TA_SECUREDISPLAY_CMD_BYTES / QWORD_BYTES)?;
        write_u32(ctx, shared, TA_SECUREDISPLAY_COMMAND_QUERY_TA)?;
        write_u32(ctx, shared + SECUREDISPLAY_STATUS_OFFSET, TA_SECUREDISPLAY_STATUS_GENERIC_FAILURE)?;

        if let Err(error) = self.ta_invoke(ctx, kind, TA_SECUREDISPLAY_COMMAND_QUERY_TA) {
            let _ = self.ta_unload(ctx, kind);
            return Err(error);
        }

        if read_u32(ctx, shared + SECUREDISPLAY_STATUS_OFFSET)? != TA_SECUREDISPLAY_STATUS_SUCCESS {
            self.ta[kind as usize].disabled = true;
        }

        Ok(())
    }

    /// psp_suspend: RAS, HDCP, DTM, RAP, secure display, ASD, then the TMR; the first
    /// failure stops the suspend.
    fn terminate_for_suspend<C: PspContext>(&mut self, ctx: &mut C) -> Result<()> {
        for kind in [TaKind::Ras, TaKind::Hdcp, TaKind::Dtm, TaKind::Rap, TaKind::SecureDisplay, TaKind::Asd] {
            self.ta_unload(ctx, kind)?;
        }

        self.tmr_unload(ctx)
    }

    /// psp_hw_fini: secure display, RAP, DTM, HDCP, ASD and the TMR, each attempted even
    /// when an earlier one failed.
    fn terminate_for_fini<C: PspContext>(&mut self, ctx: &mut C) {
        for kind in [TaKind::Ras, TaKind::SecureDisplay, TaKind::Rap, TaKind::Dtm, TaKind::Hdcp, TaKind::Asd] {
            let _ = self.ta_unload(ctx, kind);
        }

        let _ = self.tmr_unload(ctx);
    }
}

/// amdgpu_device_has_display_hardware: the DCN block is present and not harvested.
fn has_display_hardware<C: Hardware>(ctx: &C) -> bool {
    ctx.ip_map().find(DMU_HWID, 0).is_some_and(|entry| !entry.harvested)
}

impl Psp13 {
    /// psp_sw_init: the runtime database, cold-boot DRAM training, then the fixed VRAM
    /// buffers: 1 MiB firmware buffer, fence, command and ring pages, firmware buffer.
    fn sw_init_steps<C: PspContext>(&mut self, ctx: &mut C) -> Result<()> {
        let layout = ctx.mc_layout().ok_or(Error::Busy)?;
        self.runtime_db = psp_training::read_runtime_db(ctx, layout.mc_vram_size, layout.visible_vram_size)?;

        let region = ctx.training_region();
        self.training.clear();

        if psp_training::training_enabled(&self.runtime_db) {
            if let Some(region) = region {
                self.training.init(region);
                if let Err(error) = psp_training::run(&mut self.training, ctx, TrainingOps::COLD_BOOT) {
                    return self.fail(PspFailure::Training(error), error);
                }
            }
        }

        let reserve = |ctx: &mut C, size: u64, align: u64| ctx.reserve_vram(size, align);
        let reserved = (|| {
            let fw_pri = reserve(ctx, PSP_1_MEG, PSP_1_MEG)?;
            let fence = reserve(ctx, PSP_FENCE_BUFFER_SIZE, PAGE_BYTES)?;
            let cmd = reserve(ctx, PSP_CMD_BUFFER_SIZE, PAGE_BYTES)?;
            let ring = reserve(ctx, PSP_RING_SIZE as u64, PAGE_BYTES)?;
            let fw_buf_size = self.firmware.ucode.buffer_size().max(PAGE_BYTES);
            let fw_buf = reserve(ctx, fw_buf_size, PAGE_BYTES)?;

            Ok(PspBuffers { fw_pri, fence, cmd, ring, fw_buf, fw_buf_size })
        })();

        match reserved {
            Ok(buffers) => {
                self.buffers = Some(buffers);
                Ok(())
            }
            Err(error) => self.fail(PspFailure::Buffers(error), error),
        }
    }

    /// Bootloader stages the last start recorded, for the log.
    pub fn stage_results(&self) -> impl Iterator<Item = (Stage, StageResult)> + '_ {
        const ORDER: [Stage; STAGE_COUNT] = [
            Stage::Kdb,
            Stage::Spl,
            Stage::SysDrv,
            Stage::SocDrv,
            Stage::IntfDrv,
            Stage::DbgDrv,
            Stage::RasDrv,
            Stage::IpkeymgrDrv,
            Stage::SpdmDrv,
            Stage::Sos,
        ];

        ORDER.iter().map(move |stage| (*stage, self.stages[*stage as usize]))
    }
}

impl<C: PspContext> IpBlock<C> for Psp13 {
    fn block_type(&self) -> BlockType {
        BlockType::Psp
    }

    fn name(&self) -> &'static str {
        "psp"
    }

    /// psp_early_init: only MP0 13.0.0, then every firmware file the device needs.
    fn early_init(&mut self, ctx: &mut C) -> Result<()> {
        self.reset();

        let (major, minor, revision) = MP0_VERSION;
        let matches = ctx.ip_map().find(MP0_HWID, 0).is_some_and(|entry| {
            entry.version.major == major && entry.version.minor == minor && entry.version.revision == revision
        });

        if !matches {
            return self.fail(PspFailure::WrongVersion, Error::NoDevice);
        }

        let identity = ctx.identity();
        let mut objects = ctx.objects();
        let input = CatalogInput { identity, ip_map: ctx.ip_map() };

        match catalog::load(&mut objects, &input, &mut self.firmware) {
            Ok(()) => Ok(()),
            Err(failure) => {
                self.firmware.release();
                self.fail(PspFailure::Firmware(failure), failure.to_error())
            }
        }
    }

    fn sw_init(&mut self, ctx: &mut C) -> Result<()> {
        self.sw_init_steps(ctx)
    }

    /// psp_sw_fini: releases every firmware image; the VRAM ranges are fixed kernel ranges
    /// that live as long as the device.
    fn sw_fini(&mut self, _ctx: &mut C) -> Result<()> {
        self.firmware.release();
        self.buffers = None;
        self.tmr = None;
        self.ta = [TaSession::default(); TA_COUNT];

        Ok(())
    }

    /// psp_hw_init. Like upstream, any failure is reported as EINVAL unless a deadline
    /// passed, which stays TimedOut for the recovery ladder.
    fn hw_init(&mut self, ctx: &mut C) -> Result<()> {
        self.load_fw(ctx).map_err(|error| if error == Error::TimedOut { error } else { Error::InvalidArgument })
    }

    /// psp_hw_fini: TAs, ASD and TMR down, then the ring; errors are not fatal.
    fn hw_fini(&mut self, ctx: &mut C) -> Result<()> {
        self.terminate_for_fini(ctx);
        let _ = self.ring_stop(ctx);

        Ok(())
    }

    /// psp_suspend: as hw_fini but a failed step stops the suspend.
    fn suspend(&mut self, ctx: &mut C) -> Result<()> {
        self.terminate_for_suspend(ctx)?;
        let _ = self.ring_stop(ctx);

        Ok(())
    }

    /// psp_resume: short DRAM training, then the full load again (VRAM was lost).
    fn resume(&mut self, ctx: &mut C) -> Result<()> {
        if self.training.enabled() {
            if let Err(error) = psp_training::run(&mut self.training, ctx, TrainingOps::RESUME) {
                return self.fail(PspFailure::Training(error), error);
            }
        }

        let buffers = self.buffers()?;
        ctx.vram_fill64(buffers.fence, 0, PSP_FENCE_BUFFER_SIZE / QWORD_BYTES)?;

        self.stage_ucode(ctx).and_then(|()| self.hw_start(ctx)).and_then(|()| self.load_after_start(ctx))
    }
}

/// struct ta_ras_shared_memory: cmd_id, resp_id, ras_status and if_version, then the
/// 1 KiB input union and the 1 KiB output union (ta_ras_if.h).
mod ras_layout {
    pub const CMD_ID: u64 = 0;
    pub const STATUS: u64 = 8;
    pub const IF_VERSION: u64 = 12;
    pub const INPUT: u64 = 16;
    pub const OUTPUT: u64 = INPUT + 1024;
    pub const BYTES: u64 = OUTPUT + 1024;
    /// ta_ras_output_flags err_inject_switch_disable_flag.
    pub const OUT_INJECT_SWITCH_DISABLED: u64 = OUTPUT + 1;
}

/// RAS_TA_HOST_IF_VER: the interface this driver speaks.
const RAS_TA_HOST_IF_VER: u32 = 0;
/// enum ras_command values the driver sends.
pub const TA_RAS_COMMAND_ENABLE_FEATURES: u32 = 0;
pub const TA_RAS_COMMAND_DISABLE_FEATURES: u32 = 1;
pub const TA_RAS_COMMAND_TRIGGER_ERROR: u32 = 2;
/// enum ta_ras_status values the driver acts on.
pub const TA_RAS_STATUS_SUCCESS: u32 = 0x0000;
pub const TA_RAS_STATUS_ERROR_RAS_NOT_AVAILABLE: u32 = 0xA003;
pub const TA_RAS_STATUS_TEE_ERROR_ACCESS_DENIED: u32 = 0xA01A;
/// psp_gfx_boot_config_cmd and BOOT_CONFIG_GECC.
const BOOTCFG_CMD_SET: u32 = 1;
const BOOTCFG_CMD_GET: u32 = 2;
pub const BOOT_CONFIG_GECC: u32 = 0x1;

/// struct ta_ras_init_flags, written into the shared buffer before LOAD_TA, plus what
/// psp_ras_initialize needs to decide the GECC boot setting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RasTaInit {
    pub poison_mode: bool,
    pub dgpu_mode: bool,
    pub xcc_mask: u16,
    pub channel_dis_num: u8,
    pub nps_mode: u8,
    pub active_umc_mask: u64,
    pub vram_type: u8,
    /// amdgpu_atomfirmware_dynamic_boot_config_supported, ras_default_ecc_enabled, the
    /// ras_enable parameter and whether UMC RAS is supported.
    pub dynamic_boot_config: bool,
    pub default_ecc_enabled: bool,
    pub ras_enable_param: i32,
    pub umc_supported: bool,
}

impl RasTaInit {
    /// The init_flags bytes at their C offsets (u8, u8, u16, u8, u8, pad, u32, u8, pad, u32).
    pub fn encode(&self) -> [u8; 20] {
        let mut bytes = [0u8; 20];
        bytes[0] = self.poison_mode as u8;
        bytes[1] = self.dgpu_mode as u8;
        bytes[2..4].copy_from_slice(&self.xcc_mask.to_le_bytes());
        bytes[4] = self.channel_dis_num;
        bytes[5] = self.nps_mode;
        bytes[8..12].copy_from_slice(&(self.active_umc_mask as u32).to_le_bytes());
        bytes[12] = self.vram_type;
        bytes[16..20].copy_from_slice(&((self.active_umc_mask >> u32::BITS) as u32).to_le_bytes());
        bytes
    }
}

/// struct ta_ras_trigger_error_input (u32, u32, u32, pad, u64, u64).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RasTriggerError {
    pub block_id: u32,
    pub error_type: u32,
    pub sub_block_index: u32,
    pub address: u64,
    pub value: u64,
}

impl RasTriggerError {
    pub fn encode(&self) -> [u8; 32] {
        let mut bytes = [0u8; 32];
        bytes[0..4].copy_from_slice(&self.block_id.to_le_bytes());
        bytes[4..8].copy_from_slice(&self.error_type.to_le_bytes());
        bytes[8..12].copy_from_slice(&self.sub_block_index.to_le_bytes());
        bytes[16..24].copy_from_slice(&self.address.to_le_bytes());
        bytes[24..32].copy_from_slice(&self.value.to_le_bytes());
        bytes
    }
}

/// What psp_ras_initialize decided about GECC for the next boot, for the log.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeccDecision {
    Unchanged,
    EnabledNow,
    WillEnableNextBoot,
    WillDisableNextBoot,
    /// GECC is on although RAS would not turn it on (a performance warning upstream).
    OnWithoutRequest,
    BootConfigFailed,
}

/// The RAS TA (psp_ras_*): GECC boot config, load with init flags, commands.
impl Psp13 {
    fn boot_config_get<C: PspContext>(&mut self, ctx: &mut C) -> Result<u32> {
        let response = self.submit(ctx, gfx_cmd::BOOT_CFG, &[0, BOOTCFG_CMD_GET, 0, 0])?;
        Ok((response.uresp & BOOT_CONFIG_GECC != 0) as u32)
    }

    fn boot_config_set<C: PspContext>(&mut self, ctx: &mut C, config: u32) -> Result<()> {
        self.submit(ctx, gfx_cmd::BOOT_CFG, &[0, BOOTCFG_CMD_SET, config, config]).map(|_| ())
    }

    /// psp_ras_initialize's GECC handling: keep it, or flip it for the next boot to match
    /// the default ECC setting and the ras_enable parameter.
    fn ras_boot_config<C: PspContext>(&mut self, ctx: &mut C, init: &RasTaInit) -> GeccDecision {
        // 0xFF stands for "unknown" when the get fails, as upstream initialises boot_cfg.
        const BOOT_CONFIG_UNKNOWN: u32 = 0xFF;
        let config = self.boot_config_get(ctx).unwrap_or(BOOT_CONFIG_UNKNOWN);
        let wanted = (init.default_ecc_enabled || init.ras_enable_param == 1) && init.umc_supported;

        if config == 1 && !init.default_ecc_enabled && init.umc_supported {
            return GeccDecision::OnWithoutRequest;
        }
        if wanted {
            if config == 1 {
                return GeccDecision::EnabledNow;
            }
            return match self.boot_config_set(ctx, BOOT_CONFIG_GECC) {
                Ok(()) => GeccDecision::WillEnableNextBoot,
                Err(_) => GeccDecision::BootConfigFailed,
            };
        }
        if config == 0 {
            return GeccDecision::Unchanged;
        }
        match self.boot_config_set(ctx, 0) {
            Ok(()) => GeccDecision::WillDisableNextBoot,
            Err(_) => GeccDecision::BootConfigFailed,
        }
    }

    /// psp_ras_initialize: nothing without a RAS TA or before RAS asked for one; the init
    /// flags go into the shared buffer, then LOAD_TA; a non-zero RAS status leaves the TA
    /// uninitialized. Returns the GECC decision when the VBIOS has a boot config.
    pub fn ras_initialize<C: PspContext>(&mut self, ctx: &mut C) -> Result<Option<GeccDecision>> {
        let Some(init) = self.ras else {
            return Ok(None);
        };
        if !self.ta_binary(TaKind::Ras).is_valid() {
            return Ok(None);
        }
        let gecc = if init.dynamic_boot_config { Some(self.ras_boot_config(ctx, &init)) } else { None };

        let shared = self.ta_shared_reserve(ctx, TaKind::Ras)?;
        ctx.vram_fill64(shared, 0, ras_layout::BYTES / QWORD_BYTES)?;
        ctx.write_vram(shared + ras_layout::INPUT, &init.encode())?;

        let loaded = self.ta_load(ctx, TaKind::Ras);
        let status = read_u32(ctx, shared + ras_layout::STATUS)?;
        if loaded.is_err() || status != TA_RAS_STATUS_SUCCESS {
            self.ta[TaKind::Ras as usize].initialized = false;
            self.ta[TaKind::Ras as usize].resp_status = status;
            loaded?;
            return Err(Error::Io);
        }
        Ok(gecc)
    }

    /// True once the RAS TA loaded and accepted its init flags.
    pub fn ras_ready(&self) -> bool {
        self.ta[TaKind::Ras as usize].initialized
    }

    /// psp_ras_send_cmd and psp_ras_invoke: the input goes into the zeroed shared buffer,
    /// the command is invoked and the RAS status returned; an injection switch turned off
    /// in the TA reads as RAS not available.
    fn ras_command<C: PspContext>(&mut self, ctx: &mut C, cmd_id: u32, input: &[u8]) -> Result<u32> {
        if !self.ras_ready() {
            return Err(Error::InvalidArgument);
        }
        let shared = self.ta[TaKind::Ras as usize].shared.ok_or(Error::InvalidArgument)?;
        ctx.vram_fill64(shared, 0, ras_layout::BYTES / QWORD_BYTES)?;
        ctx.write_vram(shared + ras_layout::INPUT, input)?;
        write_u32(ctx, shared + ras_layout::CMD_ID, cmd_id)?;

        self.ta_invoke(ctx, TaKind::Ras, cmd_id)?;
        if read_u32(ctx, shared + ras_layout::IF_VERSION)? > RAS_TA_HOST_IF_VER {
            return Err(Error::InvalidArgument);
        }
        // A blocked register access is only logged upstream; the status still stands.
        let mut switch_disabled = [0u8; 1];
        ctx.read_vram(shared + ras_layout::OUT_INJECT_SWITCH_DISABLED, &mut switch_disabled)?;
        if switch_disabled[0] != 0 {
            return Ok(TA_RAS_STATUS_ERROR_RAS_NOT_AVAILABLE);
        }
        read_u32(ctx, shared + ras_layout::STATUS)
    }

    /// psp_ras_enable_features: ENABLE or DISABLE_FEATURES for one block and error type.
    pub fn ras_enable_features<C: PspContext>(
        &mut self,
        ctx: &mut C,
        block: u32,
        error_type: u32,
        enable: bool,
    ) -> Result<()> {
        let command = if enable { TA_RAS_COMMAND_ENABLE_FEATURES } else { TA_RAS_COMMAND_DISABLE_FEATURES };
        let mut input = [0u8; 8];
        input[..4].copy_from_slice(&block.to_le_bytes());
        input[4..].copy_from_slice(&error_type.to_le_bytes());
        self.ras_command(ctx, command, &input).map(|_| ()).map_err(|_| Error::InvalidArgument)
    }

    /// psp_ras_trigger_error: EACCES for a protected region, EINVAL for any other refusal.
    pub fn ras_trigger_error<C: PspContext>(&mut self, ctx: &mut C, input: &RasTriggerError) -> Result<()> {
        let status =
            self.ras_command(ctx, TA_RAS_COMMAND_TRIGGER_ERROR, &input.encode()).map_err(|_| Error::InvalidArgument)?;
        match status {
            TA_RAS_STATUS_SUCCESS => Ok(()),
            TA_RAS_STATUS_TEE_ERROR_ACCESS_DENIED => Err(Error::PermissionDenied),
            _ => Err(Error::InvalidArgument),
        }
    }
}
