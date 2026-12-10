//! Module: slate_xtx::power::smu_i2c
//! Purpose: the SMU 13.0.0 software I2C controller: board EEPROM transfers sent to PMFW
//! as a SwI2cRequest_t through the driver table (TABLE_I2C_COMMANDS).
//! Created: 2026-12-09
//! Ported from: smu_v13_0_0_ppt.c smu_v13_0_0_i2c_xfer, its adapter quirks and
//! i2c_control_init, smu13_driver_if_v13_0_0.h SwI2cRequest_t, Linux 7.4-rc6.
//! Architecture: the RAS EEPROM table (crate::ras::eeprom) drives the bus through
//! kernel/observe.rs, which lends the power manager's mailbox and driver table under the
//! device lock; this module only encodes, transfers and decodes one transaction.

use super::tables;
use crate::error::{Error, Result};
use crate::ip::smu13::{SmuMailbox, TABLE_I2C_COMMANDS};
use crate::ip::Hardware;
use crate::submit::GpuMemory;

/// MAX_SW_I2C_COMMANDS: data bytes one request carries, which the adapter quirks cap.
pub const MAX_SW_I2C_COMMANDS: usize = 24;
/// adev->pm.smu_i2c ports: FRU EEPROM on port 0, the RAS EEPROM on port 1.
pub const FRU_EEPROM_PORT: u8 = 0;
pub const RAS_EEPROM_PORT: u8 = 1;
/// I2C_SPEED_FAST_400K.
const I2C_SPEED_FAST_400K: u8 = 2;
/// CMDCONFIG_STOP_MASK, CMDCONFIG_RESTART_MASK and CMDCONFIG_READWRITE_MASK (1 = write).
const CMDCONFIG_STOP: u8 = 1 << 0;
const CMDCONFIG_RESTART: u8 = 1 << 1;
const CMDCONFIG_WRITE: u8 = 1 << 2;
/// SwI2cRequest_t: port, speed, 8-bit slave address and command count, then two bytes
/// (data, config) per command.
const REQUEST_HEADER_BYTES: usize = 4;
const COMMAND_BYTES: usize = 2;
pub const REQUEST_BYTES: usize = REQUEST_HEADER_BYTES + MAX_SW_I2C_COMMANDS * COMMAND_BYTES;
const PORT_OFFSET: usize = 0;
const SPEED_OFFSET: usize = 1;
const ADDRESS_OFFSET: usize = 2;
const COUNT_OFFSET: usize = 3;

/// One I2C message (struct i2c_msg): a 7-bit address, a direction and its bytes; stop
/// asks for a STOP after its last byte (I2C_M_STOP).
#[derive(Debug)]
pub struct I2cMessage<'a> {
    pub address: u8,
    pub read: bool,
    pub stop: bool,
    pub data: &'a mut [u8],
}

/// smu_v13_0_0_i2c_xfer's request: one command per byte, a RESTART where the direction
/// changes and a STOP after the last byte of the last (or a STOP-flagged) message.
pub fn encode(port: u8, messages: &[I2cMessage<'_>]) -> Result<[u8; REQUEST_BYTES]> {
    let total: usize = messages.iter().map(|message| message.data.len()).sum();
    let first = messages.first().ok_or(Error::InvalidArgument)?;
    if total == 0 || total > MAX_SW_I2C_COMMANDS {
        return Err(Error::InvalidArgument);
    }

    let mut request = [0u8; REQUEST_BYTES];
    request[PORT_OFFSET] = port;
    request[SPEED_OFFSET] = I2C_SPEED_FAST_400K;
    // PMFW wants the 8-bit (wire) address.
    request[ADDRESS_OFFSET] = first.address << 1;

    let mut read = first.read;
    let mut command = 0usize;
    for (index, message) in messages.iter().enumerate() {
        for (byte, value) in message.data.iter().enumerate() {
            let at = REQUEST_HEADER_BYTES + command * COMMAND_BYTES;
            let mut config = 0u8;
            if !message.read {
                config |= CMDCONFIG_WRITE;
                request[at] = *value;
            }
            if read != message.read {
                read = message.read;
                config |= CMDCONFIG_RESTART;
            }
            let last_byte = byte + 1 == message.data.len();
            if last_byte && (index + 1 == messages.len() || message.stop) {
                config = (config & !CMDCONFIG_RESTART) | CMDCONFIG_STOP;
            }
            request[at + 1] = config;
            command += 1;
        }
    }
    request[COUNT_OFFSET] = command as u8;
    Ok(request)
}

/// Copies the bytes PMFW read back into the read messages.
pub fn decode(response: &[u8; REQUEST_BYTES], messages: &mut [I2cMessage<'_>]) {
    let mut command = 0usize;
    for message in messages.iter_mut() {
        if !message.read {
            command += message.data.len();
            continue;
        }
        for value in message.data.iter_mut() {
            *value = response[REQUEST_HEADER_BYTES + command * COMMAND_BYTES];
            command += 1;
        }
    }
}

/// One transaction: the request goes to PMFW through the driver table and its answer is
/// read back from the same table. EBUSY while DPM is off, as upstream.
pub fn transfer<H: Hardware + GpuMemory + ?Sized>(
    hw: &mut H,
    mailbox: &mut SmuMailbox,
    table_offset: u64,
    dpm_enabled: bool,
    port: u8,
    messages: &mut [I2cMessage<'_>],
) -> Result<()> {
    if !dpm_enabled {
        return Err(Error::Busy);
    }
    let request = encode(port, messages)?;
    tables::write_table(hw, mailbox, table_offset, TABLE_I2C_COMMANDS, 0, &request)?;

    let mut response = [0u8; REQUEST_BYTES];
    hw.read_vram(table_offset, &mut response)?;
    decode(&response, messages);
    Ok(())
}
