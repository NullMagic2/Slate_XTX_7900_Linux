//! Module: slate_xtx::ip::umc810
//! Purpose: UMC 8.10 memory-controller error counting, error addresses and their
//! translation to retired VRAM pages, for RAS on ECC SKUs.
//! Created: 2026-12-09
//! Ported from: umc_v8_10.c and umc_v8_10.h, amdgpu_umc.c amdgpu_umc_loop_channels and
//! gmc_v11_0.c gmc_v11_0_set_umc_funcs, Linux 7.4-rc6.
//! Architecture: the RAS module (crate::ras) calls query when a report is read or a fatal
//! ECC interrupt arrives, and err_cnt_init once RAS is enabled. Registers are reached
//! through the NBIO RSMU pair (ip::smu13 read_smn64); this module makes no RAS policy.

use super::smu13::{read_smn, read_smn64, write_smn, write_smn64};
use super::Hardware;
use crate::device::discovery::{IpMap, UMC_HWID};
use crate::error::{Error, Result};
use crate::regs::umc_8_10_0::{
    mca_umc_umc0_mcumc_addrt0 as addrt0, mca_umc_umc0_mcumc_statust0 as status, umcch0_0_geccerrcntsel as cnt_sel,
    UMCCH0_0_GeccErrCnt, UMCCH0_0_GeccErrCntSel, MCA_UMC_UMC0_MCUMC_ADDRT0, MCA_UMC_UMC0_MCUMC_STATUST0,
};
use crate::regs::{resolve, Reg};

/// UMC_V8_10_CHANNEL_INSTANCE_NUM and UMC_V8_10_UMC_INSTANCE_NUM.
pub const CHANNEL_INSTANCE_NUM: u32 = 2;
pub const UMC_INSTANCE_NUM: u32 = 2;
/// Dword distances between channels, UMC instances and nodes (UMC_V8_10_PER_CHANNEL_OFFSET,
/// UMC_8_INST_DIST and UMC_8_NODE_DIST).
const PER_CHANNEL_OFFSET: u32 = 0x400;
const INST_DIST: u32 = 0x4000;
const NODE_DIST: u32 = 0x80_0000;
/// SMN addresses are byte addresses of the dword offsets.
const DWORD_BYTES: u32 = 4;

/// UMC_V8_10_CE_CNT_MAX and the CE interrupt threshold, so the counter starts at zero.
const CE_CNT_MAX: u32 = 0xffff;
const CE_INT_THRESHOLD: u32 = 0xffff;
const CE_CNT_INIT: u32 = CE_CNT_MAX - CE_INT_THRESHOLD;
/// GeccErrInt 1: CE interrupts are APIC based.
const GECC_ERR_INT_APIC: u32 = 1;

/// UMC_V8_10_NA_COL_2BITS_POWER_OF_2_NUM (adev->umc.retire_unit) and the C5 bit.
pub const RETIRE_UNIT: u32 = 4;
const NA_C5_BIT: u32 = 14;
const NA_COL_BITS_MASK: u64 = 0x3;
/// The SWIZZLE_MODE_* macros: the 1 KiB interleave, the two column bits at NA bit 8, the
/// two bits above the column bit and the low byte kept as is.
const SWIZZLE_INTERLEAVE_SHIFT: u32 = 10;
const SWIZZLE_COLUMN_SHIFT: u32 = 8;
const SWIZZLE_HIGH_GAP: u32 = 2;
const SWIZZLE_LSB_MASK: u64 = 0xff;
/// Channels a half-used node gives up (hweight32(m_half_use) * 2).
const HALF_USE_CHANNELS: u32 = 2;

/// Nodes with the ext0 channel table (gmc_v11_0_set_umc_funcs: node_inst_num == 4).
const EXT0_NODES: u32 = 4;
const MAX_NODES: usize = 6;
const CHANNELS_PER_NODE: usize = (UMC_INSTANCE_NUM * CHANNEL_INSTANCE_NUM) as usize;

/// umc_v8_10_channel_idx_tbl: the physical channel of each node, UMC and channel.
const CHANNEL_IDX_TBL: [[[u32; 2]; 2]; MAX_NODES] = [
    [[16, 18], [17, 19]],
    [[15, 11], [3, 7]],
    [[1, 5], [13, 9]],
    [[23, 21], [22, 20]],
    [[0, 4], [12, 8]],
    [[14, 10], [2, 6]],
];

/// umc_v8_10_channel_idx_tbl_ext0, for parts with four UMC nodes.
const CHANNEL_IDX_TBL_EXT0: [[[u32; 2]; 2]; EXT0_NODES as usize] =
    [[[1, 5], [7, 3]], [[14, 15], [13, 12]], [[10, 11], [9, 8]], [[6, 2], [0, 4]]];

/// umc_v8_10_channelnum_map_colbit_table: total channels to the column bit.
const CHANNEL_COLBIT: [(u32, u32); 7] = [(24, 13), (20, 13), (16, 12), (14, 12), (12, 12), (10, 12), (6, 11)];

/// The UMC layout discovery reports (adev->umc.node_inst_num, active_mask, m_half_use).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UmcConfig {
    pub node_inst_num: u32,
    pub active_mask: u32,
    /// Nodes running half their channels (adev->gmc.m_half_use); none on Navi 31 boards seen.
    pub m_half_use: u32,
}

impl UmcConfig {
    /// One node per discovered UMC instance; harvested instances leave the active mask.
    pub fn from_map(map: &IpMap) -> Option<UmcConfig> {
        let mut config = UmcConfig::default();

        for entry in map.entries().iter().filter(|entry| entry.hw_id == UMC_HWID) {
            config.node_inst_num += 1;
            if !entry.harvested && (entry.instance as u32) < u32::BITS {
                config.active_mask |= 1 << entry.instance;
            }
        }

        (config.node_inst_num != 0 && config.node_inst_num as usize <= MAX_NODES).then_some(config)
    }

    /// UMC_V8_10_TOTAL_CHANNEL_NUM.
    pub fn total_channels(&self) -> u32 {
        CHANNEL_INSTANCE_NUM * UMC_INSTANCE_NUM * self.node_inst_num - self.m_half_use.count_ones() * HALF_USE_CHANNELS
    }

    /// adev->umc.channel_idx_tbl entry of one node, UMC and channel.
    pub fn channel_index(&self, node: u32, umc: u32, channel: u32) -> u32 {
        let (node, umc, channel) = (node as usize, umc as usize, channel as usize);
        if self.node_inst_num == EXT0_NODES {
            CHANNEL_IDX_TBL_EXT0[node][umc][channel]
        } else {
            CHANNEL_IDX_TBL[node][umc][channel]
        }
    }

    /// Every active (node, UMC, channel), in amdgpu_umc_loop_channels order.
    fn channels(&self) -> impl Iterator<Item = (u32, u32, u32)> + '_ {
        (0..self.node_inst_num).filter(|node| self.active_mask & (1 << node) != 0).flat_map(|node| {
            (0..CHANNELS_PER_NODE as u32)
                .map(move |index| (node, index / CHANNEL_INSTANCE_NUM, index % CHANNEL_INSTANCE_NUM))
        })
    }
}

/// Correctable and uncorrectable errors seen since the counters were last read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ErrorCounts {
    pub ce: u64,
    pub ue: u64,
}

/// One UE address after translation (amdgpu_umc_fill_error_record).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ErrorRecord {
    /// The normal address and the SoC physical address of the page to retire.
    pub normal_address: u64,
    pub physical_address: u64,
    pub channel: u32,
    pub umc: u32,
}

/// get_umc_v8_10_reg_offset, in dwords.
fn reg_offset(node: u32, umc: u32, channel: u32) -> u32 {
    PER_CHANNEL_OFFSET * channel + INST_DIST * umc + NODE_DIST * node
}

/// The SMN byte address of reg on one channel (SOC15_REG_OFFSET of instance 0 plus it).
fn smn_address<H: Hardware + ?Sized>(hw: &H, reg: Reg, node: u32, umc: u32, channel: u32) -> Result<u32> {
    let base = resolve(hw.ip_map(), reg, 0).map_err(|_| Error::NoDevice)?;
    Ok((base + reg_offset(node, umc, channel)) * DWORD_BYTES)
}

fn bit(value: u64, field: crate::regs::Field64) -> bool {
    field.get(value) == 1
}

/// umc_v8_10_query_correctable_error_count's test on MCUMC_STATUS.
pub fn is_correctable(value: u64) -> bool {
    bit(value, status::Val) && bit(value, status::CECC)
}

/// umc_v8_10_query_uncorrectable_error_count's test: deferred, UECC, PCC, UC or TCC.
pub fn is_uncorrectable(value: u64) -> bool {
    bit(value, status::Val)
        && (bit(value, status::Deferred)
            || bit(value, status::UECC)
            || bit(value, status::PCC)
            || bit(value, status::UC)
            || bit(value, status::TCC))
}

/// umc_v8_10_err_cnt_init: APIC CE interrupts and a zeroed counter on every channel.
pub fn err_cnt_init<H: Hardware + ?Sized>(hw: &mut H, config: &UmcConfig) -> Result<()> {
    for (node, umc, channel) in config.channels() {
        let select = smn_address(hw, UMCCH0_0_GeccErrCntSel, node, umc, channel)?;
        let count = smn_address(hw, UMCCH0_0_GeccErrCnt, node, umc, channel)?;
        let value = cnt_sel::GeccErrInt.set(read_smn(hw, select)?, GECC_ERR_INT_APIC);

        write_smn(hw, select, value)?;
        write_smn(hw, count, CE_CNT_INIT)?;
    }
    Ok(())
}

/// umc_v8_10_get_col_bit.
fn column_bit(total_channels: u32) -> Option<u32> {
    CHANNEL_COLBIT.iter().find(|(channels, _)| *channels == total_channels).map(|(_, bit)| *bit)
}

/// umc_v8_10_swizzle_mode_na_to_pa: a normal address to the SoC physical address.
pub fn swizzle_na_to_pa(total_channels: u32, channel_index: u32, na: u64) -> Option<u64> {
    let col = column_bit(total_channels)?;
    let tmp =
        (((na >> SWIZZLE_INTERLEAVE_SHIFT) * total_channels as u64) + channel_index as u64) << SWIZZLE_INTERLEAVE_SHIFT;
    let high = (tmp >> (col + SWIZZLE_HIGH_GAP)) << (col + SWIZZLE_HIGH_GAP);
    let middle = ((na >> SWIZZLE_COLUMN_SHIFT) & NA_COL_BITS_MASK) << col;
    let low_mask = (1u64 << (col - SWIZZLE_COLUMN_SHIFT)) - 1;
    let low = ((tmp >> SWIZZLE_INTERLEAVE_SHIFT) & low_mask) << SWIZZLE_COLUMN_SHIFT;
    let lsb = na & SWIZZLE_LSB_MASK;

    Some(high | middle | low | lsb)
}

/// umc_v8_10_convert_error_address: the four [C6 C5] variants of one UE address.
pub fn convert_error_address(
    config: &UmcConfig,
    error_address: u64,
    status_value: u64,
    (node, umc, channel): (u32, u32, u32),
    record: &mut impl FnMut(ErrorRecord),
) -> Result<()> {
    let channel_index = config.channel_index(node, umc, channel);
    let lsb = status::AddrLsb.get(status_value) as u32;
    let address = error_address & !((1u64 << lsb.min(u64::BITS - 1)) - 1);
    let base = address & !(NA_COL_BITS_MASK << NA_C5_BIT);

    for column in 0..RETIRE_UNIT as u64 {
        let na = base | (column << NA_C5_BIT);
        let pa = swizzle_na_to_pa(config.total_channels(), channel_index, na).ok_or(Error::InvalidArgument)?;
        record(ErrorRecord { normal_address: na, physical_address: pa, channel: channel_index, umc });
    }
    Ok(())
}

/// umc_v8_10_query_ras_error_count, then query_ras_error_address: counts CE and UE on every
/// channel, zeroes the CE counters, translates each UE address and clears the MCA status.
pub fn query<H: Hardware + ?Sized>(
    hw: &mut H,
    config: &UmcConfig,
    counts: &mut ErrorCounts,
    mut record: impl FnMut(ErrorRecord),
) -> Result<()> {
    for (node, umc, channel) in config.channels() {
        let value = read_smn64(hw, smn_address(hw, MCA_UMC_UMC0_MCUMC_STATUST0, node, umc, channel)?)?;
        counts.ce += is_correctable(value) as u64;
        counts.ue += is_uncorrectable(value) as u64;
    }

    for (node, umc, channel) in config.channels() {
        write_smn(hw, smn_address(hw, UMCCH0_0_GeccErrCnt, node, umc, channel)?, CE_CNT_INIT)?;
    }

    for (node, umc, channel) in config.channels() {
        let status_address = smn_address(hw, MCA_UMC_UMC0_MCUMC_STATUST0, node, umc, channel)?;
        let value = read_smn64(hw, status_address)?;
        if value == 0 {
            continue;
        }

        if bit(value, status::Val) && bit(value, status::AddrV) && bit(value, status::UECC) {
            let raw = read_smn64(hw, smn_address(hw, MCA_UMC_UMC0_MCUMC_ADDRT0, node, umc, channel)?)?;
            convert_error_address(config, addrt0::ErrorAddr.get(raw), value, (node, umc, channel), &mut record)?;
        }

        write_smn64(hw, status_address, 0)?;
    }

    Ok(())
}

/// EccInfoTable_t (smu13_driver_if_v13_0_0.h): per channel mca_umc_status, mca_umc_addr,
/// ce_count_lo_chip, ce_count_hi_chip and padding, 24 channels.
pub const ECC_INFO_CHANNELS: usize = 24;
pub const ECC_INFO_ENTRY_BYTES: usize = 24;
pub const ECC_INFO_TABLE_BYTES: usize = ECC_INFO_CHANNELS * ECC_INFO_ENTRY_BYTES;
const ECC_INFO_STATUS: usize = 0;
const ECC_INFO_ADDRESS: usize = 8;
const ECC_INFO_CE_LO: usize = 16;

fn table_u64(table: &[u8], at: usize) -> u64 {
    let mut bytes = [0u8; 8];
    if let Some(source) = table.get(at..at + 8) {
        bytes.copy_from_slice(source);
    }
    u64::from_le_bytes(bytes)
}

/// umc_v8_10_ecc_info_query_ras_error_count and _error_address: counts and UE addresses
/// from the PMFW ECC info table, indexed node, UMC, channel; nothing is cleared, as the
/// firmware owns the banks on this path.
pub fn ecc_info_query(
    config: &UmcConfig,
    table: &[u8],
    counts: &mut ErrorCounts,
    mut record: impl FnMut(ErrorRecord),
) -> Result<()> {
    for (node, umc, channel) in config.channels() {
        let index = (node * UMC_INSTANCE_NUM * CHANNEL_INSTANCE_NUM + umc * CHANNEL_INSTANCE_NUM + channel) as usize;
        if index >= ECC_INFO_CHANNELS {
            continue;
        }
        let entry = index * ECC_INFO_ENTRY_BYTES;
        let status = table_u64(table, entry + ECC_INFO_STATUS);
        let ce = table
            .get(entry + ECC_INFO_CE_LO..entry + ECC_INFO_CE_LO + 2)
            .map_or(0, |bytes| u16::from_le_bytes([bytes[0], bytes[1]]));
        counts.ce += ce as u64;
        counts.ue += is_uncorrectable(status) as u64;

        if status != 0 && bit(status, status::Val) && bit(status, status::AddrV) && bit(status, status::UECC) {
            let address = addrt0::ErrorAddr.get(table_u64(table, entry + ECC_INFO_ADDRESS));
            convert_error_address(config, address, status, (node, umc, channel), &mut record)?;
        }
    }
    Ok(())
}
