//! Module: slate_xtx::ip::pptable13
//! Purpose: the parts of SMU 13.0.0 power management the thermal interrupts need (IQ05):
//! reading the combo powerplay table from PMFW into the SMU driver table for the
//! software CTF limit and the fan-abnormal offset, and re-enabling the AC/DC interrupt.
//! Created: 2026-12-09
//! Ported from: smu_v13_0_0_ppt.c get_pptable_from_pmfw and
//! get_thermal_temperature_range, smu_cmn.c smu_cmn_update_table, smu_v13_0.c
//! set_driver_table_location and interrupt_work, smu_v13_0_0_ppsmc.h,
//! smu_v13_0_0_pptable.h and smu13_driver_if_v13_0_0.h, Linux master.
//! Architecture: the SMU driver table is a 16 KiB kernel VRAM range IH reserves at
//! sw_init (no SMU block runs yet; PM01/PM02 will own it). Messages go through
//! smu13::send_message with the device held. Only the fields IQ05 uses are read, by
//! offset, so nothing large lands on the kernel stack. Offsets were taken with
//! offsetof() over the upstream headers (packed structs).

use super::smu13::{send_message, SMU_MAILBOX_TIMEOUT_US};
use super::thermal13::ThermalRange;
use super::Hardware;
use crate::error::{Error, Result};
use crate::submit::GpuMemory;

/// PPSMC_MSG_* of smu_v13_0_0_ppsmc.h used here.
pub const MSG_SET_DRIVER_DRAM_ADDR_HIGH: u32 = 0x0e;
pub const MSG_SET_DRIVER_DRAM_ADDR_LOW: u32 = 0x0f;
pub const MSG_TRANSFER_TABLE_SMU2DRAM: u32 = 0x12;
pub const MSG_REENABLE_AC_DC_INTERRUPT: u32 = 0x34;

/// TABLE_COMBO_PPTABLE, and the driver table size (MP0_MP1_DATA_REGION_SIZE_COMBOPPTABLE,
/// the largest table smu_v13_0_0 transfers).
pub const TABLE_COMBO_PPTABLE: u32 = 1;
pub const DRIVER_TABLE_BYTES: u64 = 0x4000;
pub const DRIVER_TABLE_ALIGN: u64 = 4096;

/// struct smu_13_0_0_powerplay_table (packed): its size, the header's format revision
/// (15 for SMU 13), software_shutdown_temp, and SkuTable.FanAbnormalTempLimitOffset at
/// smc_pptable (832) + 1412.
pub const POWERPLAY_TABLE_BYTES: usize = 4804;
pub const POWERPLAY_FORMAT_REVISION: u8 = 15;
const HEADER_BYTES: usize = 32;
const SOFTWARE_SHUTDOWN_TEMP_OFFSET: usize = 29;
const FAN_ABNORMAL_OFFSET_OFFSET: usize = 832 + 1412;

/// The powerplay table fields IQ05 reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThermalFields {
    pub header: [u8; HEADER_BYTES],
    pub fan_abnormal_offset: i16,
}

/// smu_v13_0_0_get_thermal_temperature_range for the fields the alerts use: the
/// smu13_thermal_policy defaults plus the table's software CTF limit and fan offset.
pub fn thermal_range(fields: &ThermalFields) -> Result<ThermalRange> {
    let header = &fields.header;
    let size = u16::from_le_bytes([header[0], header[1]]) as usize;

    // Upstream checks no revision (real PMFW 78.131 tables report 20, not 15); only a
    // table too short for the fields read here is refused.
    if size < POWERPLAY_TABLE_BYTES {
        return Err(Error::InvalidArgument);
    }

    let shutdown =
        u16::from_le_bytes([header[SOFTWARE_SHUTDOWN_TEMP_OFFSET], header[SOFTWARE_SHUTDOWN_TEMP_OFFSET + 1]]);
    range_from(shutdown, fields.fan_abnormal_offset)
}

/// The thermal range from the two powerplay fields the alerts use.
pub fn range_from(software_shutdown_temp: u16, fan_abnormal_offset: i16) -> Result<ThermalRange> {
    if software_shutdown_temp == 0 {
        return Err(Error::InvalidArgument);
    }

    Ok(ThermalRange {
        software_shutdown_temp: software_shutdown_temp as u32,
        software_shutdown_temp_offset: fan_abnormal_offset as i32,
        ..ThermalRange::FALLBACK
    })
}

/// smu_v13_0_set_driver_table_location: points PMFW at the driver table.
pub fn set_driver_table_location<H: Hardware + ?Sized>(hw: &mut H, gpu_address: u64) -> Result<()> {
    send_message(hw, MSG_SET_DRIVER_DRAM_ADDR_HIGH, (gpu_address >> 32) as u32, SMU_MAILBOX_TIMEOUT_US)?;
    send_message(hw, MSG_SET_DRIVER_DRAM_ADDR_LOW, gpu_address as u32, SMU_MAILBOX_TIMEOUT_US)?;
    Ok(())
}

/// smu_cmn_get_combo_pptable into the driver table at table_offset (a VRAM offset), then
/// the fields IQ05 needs. HDP 6.0 has no read cache to invalidate, as upstream.
pub fn read_thermal_fields<H: Hardware + GpuMemory + ?Sized>(hw: &mut H, table_offset: u64) -> Result<ThermalFields> {
    let address = hw.vram_gpu_address(table_offset);
    set_driver_table_location(hw, address)?;
    send_message(hw, MSG_TRANSFER_TABLE_SMU2DRAM, TABLE_COMBO_PPTABLE, SMU_MAILBOX_TIMEOUT_US)?;

    let mut header = [0u8; HEADER_BYTES];
    hw.read_vram(table_offset, &mut header)?;
    let mut offset = [0u8; 2];
    hw.read_vram(table_offset + FAN_ABNORMAL_OFFSET_OFFSET as u64, &mut offset)?;

    Ok(ThermalFields { header, fan_abnormal_offset: i16::from_le_bytes(offset) })
}

/// smu_v13_0_interrupt_work: after an AC/DC switch PMFW waits for this before it raises
/// the next one.
pub fn reenable_acdc_interrupt<H: Hardware + ?Sized>(hw: &mut H) -> Result<()> {
    send_message(hw, MSG_REENABLE_AC_DC_INTERRUPT, 0, SMU_MAILBOX_TIMEOUT_US)?;
    Ok(())
}
