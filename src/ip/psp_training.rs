//! Module: slate_xtx::ip::psp_training
//! Purpose: the PSP runtime database and two-stage DRAM training through the bootloader.
//! Created: 2026-12-09
//! Ported from: amdgpu_psp.c psp_get_runtime_db_entry and psp_memory_training_init,
//! psp_v13_0.c psp_v13_0_memory_training and memory_training_send_msg, and
//! amdgpu_ttm.c amdgpu_ttm_training_data_block_init, Linux 7.4-rc6.
//! Architecture: ip::psp13 calls read_runtime_db and run from sw_init (cold boot) and
//! resume. Both read the top of VRAM, which may lie past the CPU-visible window, so
//! VRAM is reached through BAR 0 when visible and the MM index window otherwise.

use super::psp13::{is_sos_alive, wait_for, PspContext, PSP_WAIT_US};
use super::soc21::flush_hdp;
use super::Hardware;
use crate::device::discovery_read::MM_INDEX_VRAM_APERTURE;
use crate::device::discovery_read::{self, Registers, MM_DATA, MM_INDEX, MM_INDEX_HI, MM_INDEX_HI_SHIFT};
use crate::error::{Error, Result};
use crate::regs::mp0_13_0_0::{MP0_SMN_C2PMSG_35, MP0_SMN_C2PMSG_36};

/// The runtime database sits 1 MiB below the top of VRAM on 13.0.0.
pub const PSP_RUNTIME_DB_OFFSET: u64 = 0x10_0000;
pub const PSP_RUNTIME_DB_COOKIE_ID: u16 = 0x0ed5;
pub const PSP_RUNTIME_DB_DIAG_ENTRY_MAX_COUNT: u16 = 0x40;
/// Header (cookie, version), then the directory: a u16 count padded to 4, 8-byte entries.
const RUNTIME_DB_HEADER_BYTES: u64 = 4;
const RUNTIME_DB_ENTRIES_OFFSET: u64 = 4;
const RUNTIME_DB_ENTRY_BYTES: u64 = 8;
/// enum psp_runtime_entry_type and the entry sizes upstream requires.
const ENTRY_TYPE_BOOT_CONFIG: u32 = 0x5;
const ENTRY_TYPE_PPTABLE_ERR_STATUS: u32 = 0x6;
const BOOT_CFG_ENTRY_BYTES: u16 = 8;
const SCPM_ENTRY_BYTES: u16 = 4;
/// BOOT_CFG_FEATURE_TWO_STAGE_DRAM_TRAINING.
pub const BOOT_CFG_FEATURE_TWO_STAGE_DRAM_TRAINING: u32 = 0x2;

/// GDDR6 training data: 4 KiB, with the PSP-to-driver copy 32 KiB below the top of VRAM.
pub const GDDR6_MEM_TRAINING_DATA_SIZE_IN_BYTES: u64 = 0x1000;
pub const GDDR6_MEM_TRAINING_OFFSET: u64 = 0x8000;
/// MEM_TRAIN_SYSTEM_SIGNATURE, "BIST" in the first dword of valid training data.
pub const MEM_TRAIN_SYSTEM_SIGNATURE: u32 = 0x5453_4942;
/// Long training overwrites the bottom 32 MiB of VRAM, which is saved and restored.
pub const BIST_MEM_TRAINING_ENCROACHED_SIZE: u64 = 0x200_0000;
/// MEM_TRAIN_SEND_MSG_TIMEOUT_US: total wait for a training command.
pub const MEM_TRAIN_SEND_MSG_TIMEOUT_US: u32 = 3_000_000;
/// The training buffer address goes to the bootloader in MiB.
const TRAINING_ADDRESS_SHIFT: u32 = 20;
/// Bit 31 of C2PMSG_35 reports a finished training command.
const TRAINING_DONE: u32 = 0x8000_0000;
/// Header dwords compared between the saved and the PSP copies.
const TRAINING_HEADER_DWORDS: usize = 4;
const TRAINING_HEADER_SIGNATURE: usize = 0;
const TRAINING_HEADER_SERIAL: usize = 3;

const DWORD_BYTES: usize = 4;

/// The training data region (amdgpu_ttm_init_mem_train_resv_region): the driver-to-PSP
/// copy is reserved 1 MiB below the firmware region; the PSP-to-driver copy is fixed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrainingRegion {
    pub c2p_offset: u64,
    pub p2c_offset: u64,
    pub size: u64,
}

impl TrainingRegion {
    /// The region for VRAM of mc_vram_size bytes with fw_reserved bytes at the top.
    pub fn new(mc_vram_size: u64, fw_reserved: u64) -> Option<TrainingRegion> {
        let below = mc_vram_size.checked_sub(fw_reserved)?.checked_sub(MIB)?;

        Some(TrainingRegion {
            c2p_offset: below.next_multiple_of(MIB),
            p2c_offset: mc_vram_size.checked_sub(GDDR6_MEM_TRAINING_OFFSET)?,
            size: GDDR6_MEM_TRAINING_DATA_SIZE_IN_BYTES,
        })
    }
}

const MIB: u64 = 1 << 20;

/// What the runtime database said.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RuntimeDb {
    pub present: bool,
    pub boot_cfg_bitmask: Option<u32>,
    pub scpm_status: Option<u32>,
}

impl RuntimeDb {
    /// No database read yet.
    pub const EMPTY: RuntimeDb = RuntimeDb { present: false, boot_cfg_bitmask: None, scpm_status: None };

    /// adev->scpm_enabled: a PPTABLE_ERR_STATUS entry that is not SCPM_DISABLE.
    pub fn scpm_enabled(&self) -> bool {
        self.scpm_status.is_some_and(|status| status != 0)
    }
}

/// psp_memory_training_ops.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrainingOps(pub u32);

impl TrainingOps {
    pub const SEND_LONG_MSG: u32 = 0x1;
    pub const SAVE: u32 = 0x2;
    pub const RESTORE: u32 = 0x4;
    pub const SEND_SHORT_MSG: u32 = 0x8;
    pub const COLD_BOOT: TrainingOps = TrainingOps(TrainingOps::SEND_LONG_MSG);
    pub const RESUME: TrainingOps = TrainingOps(TrainingOps::SEND_SHORT_MSG);

    fn has(self, flag: u32) -> bool {
        self.0 & flag != 0
    }
}

/// struct psp_memory_training_context; sys_cache lives inline so training never allocates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrainingState {
    region: Option<TrainingRegion>,
    cache: [u8; GDDR6_MEM_TRAINING_DATA_SIZE_IN_BYTES as usize],
    pub count: u32,
}

impl Default for TrainingState {
    fn default() -> TrainingState {
        TrainingState::new()
    }
}

impl TrainingState {
    /// Training not set up.
    pub const fn new() -> TrainingState {
        TrainingState { region: None, cache: [0; GDDR6_MEM_TRAINING_DATA_SIZE_IN_BYTES as usize], count: 0 }
    }

    /// psp_memory_training_init with a reserved region.
    pub fn init(&mut self, region: TrainingRegion) {
        self.region = Some(region);
        self.cache.fill(0);
    }

    /// psp_memory_training_fini, in place so the cache is never copied on the stack.
    pub fn clear(&mut self) {
        self.region = None;
        self.cache.fill(0);
        self.count = 0;
    }

    /// mem_train_ctx.enable_mem_training after init succeeded.
    pub fn enabled(&self) -> bool {
        self.region.is_some()
    }

    fn cache_dword(&self, index: usize) -> u32 {
        let at = index * DWORD_BYTES;
        u32::from_le_bytes([self.cache[at], self.cache[at + 1], self.cache[at + 2], self.cache[at + 3]])
    }
}

/// Register access over the device's Hardware, for the MM index window.
struct HardwareRegisters<'a, C: Hardware>(&'a mut C);

impl<C: Hardware> Registers for HardwareRegisters<'_, C> {
    fn read(&mut self, dword: u32) -> Result<u32> {
        self.0.read_dword(dword)
    }

    fn write(&mut self, dword: u32, value: u32) -> Result<()> {
        self.0.write_dword(dword, value)
    }
}

/// amdgpu_device_vram_access, read side: BAR 0 for visible VRAM, else the MM window.
pub fn vram_read<C: PspContext>(ctx: &mut C, visible: u64, offset: u64, output: &mut [u8]) -> Result<()> {
    if offset + output.len() as u64 <= visible {
        return ctx.read_vram(offset, output);
    }

    discovery_read::copy_vram(&mut HardwareRegisters(ctx), offset, output).map_err(|_| Error::NoDevice)
}

/// amdgpu_device_vram_access, write side, one dword per MM index write past the window.
pub fn vram_write<C: PspContext>(ctx: &mut C, visible: u64, offset: u64, input: &[u8]) -> Result<()> {
    if offset + input.len() as u64 <= visible {
        return ctx.write_vram(offset, input);
    }

    let mut high = None;

    for (index, chunk) in input.as_chunks::<DWORD_BYTES>().0.iter().enumerate() {
        let address = offset + (index * DWORD_BYTES) as u64;
        let address_high = (address >> MM_INDEX_HI_SHIFT) as u32;

        ctx.write_dword(MM_INDEX, (address as u32) | MM_INDEX_VRAM_APERTURE)?;

        if high != Some(address_high) {
            ctx.write_dword(MM_INDEX_HI, address_high)?;
            high = Some(address_high);
        }

        ctx.write_dword(MM_DATA, u32::from_le_bytes(*chunk))?;
    }

    Ok(())
}

fn read_u16_at<C: PspContext>(ctx: &mut C, visible: u64, offset: u64) -> Result<u16> {
    let mut bytes = [0; 4];
    vram_read(ctx, visible, offset, &mut bytes)?;

    Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
}

fn read_u32_at<C: PspContext>(ctx: &mut C, visible: u64, offset: u64) -> Result<u32> {
    let mut bytes = [0; DWORD_BYTES];
    vram_read(ctx, visible, offset, &mut bytes)?;

    Ok(u32::from_le_bytes(bytes))
}

/// psp_get_runtime_db_entry for the boot config and SCPM entries. A missing or invalid
/// database is not an error; upstream then forces two-stage training on.
pub fn read_runtime_db<C: PspContext>(ctx: &mut C, mc_vram_size: u64, visible: u64) -> Result<RuntimeDb> {
    let header = mc_vram_size.checked_sub(PSP_RUNTIME_DB_OFFSET).ok_or(Error::InvalidArgument)?;

    if read_u16_at(ctx, visible, header)? != PSP_RUNTIME_DB_COOKIE_ID {
        return Ok(RuntimeDb::EMPTY);
    }

    let directory = header + RUNTIME_DB_HEADER_BYTES;
    let count = read_u16_at(ctx, visible, directory)?;

    if count >= PSP_RUNTIME_DB_DIAG_ENTRY_MAX_COUNT {
        return Ok(RuntimeDb::EMPTY);
    }

    let mut db = RuntimeDb { present: true, boot_cfg_bitmask: None, scpm_status: None };

    for index in 0..count as u64 {
        let entry = directory + RUNTIME_DB_ENTRIES_OFFSET + index * RUNTIME_DB_ENTRY_BYTES;
        let entry_type = read_u32_at(ctx, visible, entry)?;
        let location = read_u32_at(ctx, visible, entry + DWORD_BYTES as u64)?;
        let (offset, size) = (location as u16 as u64, (location >> u16::BITS) as u16);

        match entry_type {
            ENTRY_TYPE_BOOT_CONFIG if db.boot_cfg_bitmask.is_none() => {
                if size < BOOT_CFG_ENTRY_BYTES {
                    return Ok(RuntimeDb::EMPTY);
                }
                db.boot_cfg_bitmask = Some(read_u32_at(ctx, visible, header + offset)?);
            }
            ENTRY_TYPE_PPTABLE_ERR_STATUS if db.scpm_status.is_none() => {
                if size < SCPM_ENTRY_BYTES {
                    return Ok(RuntimeDb::EMPTY);
                }
                db.scpm_status = Some(read_u32_at(ctx, visible, header + offset)?);
            }
            _ => {}
        }
    }

    Ok(db)
}

/// psp_sw_init: two-stage training is on when the boot config asks for it, or when there
/// is no runtime database (or no boot config entry) to ask.
pub fn training_enabled(db: &RuntimeDb) -> bool {
    match db.boot_cfg_bitmask {
        Some(bitmask) => bitmask & BOOT_CFG_FEATURE_TWO_STAGE_DRAM_TRAINING != 0,
        None => true,
    }
}

/// psp_v13_0_memory_training_send_msg: hand the bootloader the driver copy and a command,
/// then wait up to MEM_TRAIN_SEND_MSG_TIMEOUT_US for it to finish.
fn send_training_msg<C: PspContext>(ctx: &mut C, region: &TrainingRegion, message: u32) -> Result<()> {
    ctx.write(MP0_SMN_C2PMSG_36, (region.c2p_offset >> TRAINING_ADDRESS_SHIFT) as u32)?;
    ctx.write(MP0_SMN_C2PMSG_35, message)?;

    for _ in 0..MEM_TRAIN_SEND_MSG_TIMEOUT_US / PSP_WAIT_US {
        match wait_for(ctx, MP0_SMN_C2PMSG_35, TRAINING_DONE, TRAINING_DONE) {
            Err(Error::TimedOut) => continue,
            other => return other,
        }
    }

    Err(Error::TimedOut)
}

/// psp_v13_0_memory_training: works out which of long training, save, restore and short
/// training the cached and PSP copies need, then runs them in that order. Skipped when
/// the sOS is alive, since the bootloader no longer listens then.
pub fn run<C: PspContext>(state: &mut TrainingState, ctx: &mut C, requested: TrainingOps) -> Result<()> {
    use super::psp13::bootloader_cmd::{DRAM_LONG_TRAIN, DRAM_SHORT_TRAIN};

    let region = match state.region {
        Some(region) => region,
        None => return Ok(()),
    };

    if is_sos_alive(ctx)? {
        return Ok(());
    }

    let visible = ctx.mc_layout().ok_or(Error::Busy)?.visible_vram_size;
    let mut p2c = [0u8; TRAINING_HEADER_DWORDS * DWORD_BYTES];
    vram_read(ctx, visible, region.p2c_offset, &mut p2c)?;
    let p2c_dword = |index: usize| {
        let at = index * DWORD_BYTES;
        u32::from_le_bytes([p2c[at], p2c[at + 1], p2c[at + 2], p2c[at + 3]])
    };

    let mut ops = requested.0;

    if ops & TrainingOps::SEND_SHORT_MSG != 0 {
        ops |= TrainingOps::RESTORE;
    }

    if ops & TrainingOps::RESTORE != 0 && state.cache_dword(TRAINING_HEADER_SIGNATURE) != MEM_TRAIN_SYSTEM_SIGNATURE {
        ops |= TrainingOps::SAVE;
    }

    let cache_current = state.cache_dword(TRAINING_HEADER_SIGNATURE) == MEM_TRAIN_SYSTEM_SIGNATURE
        && state.cache_dword(TRAINING_HEADER_SERIAL) == p2c_dword(TRAINING_HEADER_SERIAL);
    if p2c_dword(TRAINING_HEADER_SIGNATURE) == MEM_TRAIN_SYSTEM_SIGNATURE && !cache_current {
        ops |= TrainingOps::SAVE;
    }

    if ops & TrainingOps::SAVE != 0 && p2c_dword(TRAINING_HEADER_SIGNATURE) != MEM_TRAIN_SYSTEM_SIGNATURE {
        ops |= TrainingOps::SEND_LONG_MSG;
    }

    if ops & TrainingOps::SEND_LONG_MSG != 0 {
        ops &= !TrainingOps::SEND_SHORT_MSG;
        ops |= TrainingOps::SAVE;
    }

    let ops = TrainingOps(ops);

    if ops.has(TrainingOps::SEND_LONG_MSG) {
        if visible < BIST_MEM_TRAINING_ENCROACHED_SIZE {
            return Err(Error::InvalidArgument);
        }

        // Long training overwrites the bottom of VRAM (the pre-OS framebuffer among it).
        // After a Mode1 reset VRAM is already lost, so there is nothing to keep and the
        // recovery path allocates nothing for it (RC17).
        if ctx.vram_contents_matter() {
            let backup = ctx.backup_vram(0, BIST_MEM_TRAINING_ENCROACHED_SIZE)?;
            send_training_msg(ctx, &region, DRAM_LONG_TRAIN)?;
            ctx.restore_vram(&backup, 0)?;
        } else {
            send_training_msg(ctx, &region, DRAM_LONG_TRAIN)?;
        }
        flush_hdp(ctx)?;
    }

    let size = region.size as usize;

    if ops.has(TrainingOps::SAVE) {
        vram_read(ctx, visible, region.p2c_offset, &mut state.cache[..size])?;
    }

    if ops.has(TrainingOps::RESTORE) {
        vram_write(ctx, visible, region.c2p_offset, &state.cache[..size])?;
    }

    if ops.has(TrainingOps::SEND_SHORT_MSG) {
        send_training_msg(ctx, &region, DRAM_SHORT_TRAIN)?;
    }

    state.count += 1;

    Ok(())
}
