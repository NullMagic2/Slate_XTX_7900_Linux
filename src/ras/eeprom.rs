//! Module: slate_xtx::ras::eeprom
//! Purpose: the RAS bad-page table in the board's I2C EEPROM, so retired pages survive a
//! reboot: header, v2.1 RAS info, the 24-byte records as a ring, checksum and RMA tag.
//! Created: 2026-12-09
//! Ported from: amdgpu_eeprom.c (paged transfers) and amdgpu_ras_eeprom.c (table v1 and
//! v2.1, init, check, reset, append, read), amdgpu_ras_eeprom.h, Linux 7.4-rc6.
//! Architecture: crate::ras owns a table per device and calls it from kernel/observe.rs,
//! which supplies an I2cBus over the SMU I2C controller (power::smu_i2c). The bus does
//! transfers; this module owns the layout and the ring arithmetic. No allocation: records
//! stream through small stack buffers.

use crate::error::{Error, Result};
use crate::power::smu_i2c::{I2cMessage, MAX_SW_I2C_COMMANDS};

/// An I2C adapter as amdgpu_eeprom_xfer sees it: transfers, its length quirks, a sleep.
pub trait I2cBus {
    fn transfer(&mut self, messages: &mut [I2cMessage<'_>]) -> Result<()>;
    fn sleep_ms(&mut self, milliseconds: u32);

    /// i2c_adapter_quirks max_read_len and max_write_len (smu_v13_0_0_i2c_control_quirks).
    fn max_transfer_len(&self) -> usize {
        MAX_SW_I2C_COMMANDS
    }
}

/// EEPROM_PAGE_SIZE, EEPROM_OFFSET_SIZE and the write cycle time upstream waits out.
const EEPROM_PAGE_BYTES: u32 = 256;
const EEPROM_OFFSET_BYTES: usize = 2;
const EEPROM_WRITE_CYCLE_MS: u32 = 10;
/// MAKE_I2C_ADDR: device type 1010b, then bits 18:16 of the 19-bit memory address.
const EEPROM_DEVICE_TYPE: u8 = 0xA << 3;
const EEPROM_HIGH_ADDRESS_SHIFT: u32 = 16;
const EEPROM_HIGH_ADDRESS_MASK: u32 = 0xF;
const BYTE_BITS: u32 = 8;
const BYTE_MASK: u32 = 0xff;

/// The two places a RAS table lives (EEPROM_I2C_MADDR_0 and _4).
pub const EEPROM_I2C_MADDR_0: u32 = 0x0;
pub const EEPROM_I2C_MADDR_4: u32 = 0x40000;
/// MP1 13.0.0 boards whose part number names D707 keep the table at address 0.
const MADDR_0_PART: &[u8] = b"D707";
/// ras_rom_i2c_slave_addr is a wire address: drop the device type and the R/W bit.
const VBIOS_ADDRESS_MASK: u8 = 0x0F;

/// 'AMDR' and the bad-GPU tag 'BADG', the table versions and their geometry.
pub const RAS_TABLE_HDR_VAL: u32 = 0x414d_4452;
pub const RAS_TABLE_HDR_BAD: u32 = 0x4241_4447;
pub const RAS_TABLE_VER_V1: u32 = 0x0001_0000;
pub const RAS_TABLE_VER_V2_1: u32 = 0x0002_1000;
pub const RAS_TABLE_HEADER_SIZE: u32 = 20;
pub const RAS_TABLE_RECORD_SIZE: u32 = 24;
pub const RAS_TABLE_V2_1_INFO_SIZE: u32 = 256;
const RAS_TBL_SIZE_BYTES: u32 = 256 * 1024;
const RAS_HDR_START: u32 = 0;
const RAS_RECORD_START: u32 = RAS_HDR_START + RAS_TABLE_HEADER_SIZE;
const RAS_TABLE_V2_1_INFO_START: u32 = RAS_TABLE_HEADER_SIZE;
const RAS_RECORD_START_V2_1: u32 = RAS_HDR_START + RAS_TABLE_HEADER_SIZE + RAS_TABLE_V2_1_INFO_SIZE;
pub const RAS_MAX_RECORD_COUNT: u32 = (RAS_TBL_SIZE_BYTES - RAS_TABLE_HEADER_SIZE) / RAS_TABLE_RECORD_SIZE;
pub const RAS_MAX_RECORD_COUNT_V2_1: u32 =
    (RAS_TBL_SIZE_BYTES - RAS_TABLE_HEADER_SIZE - RAS_TABLE_V2_1_INFO_SIZE) / RAS_TABLE_RECORD_SIZE;
/// GPU_HEALTH_USABLE, GPU_RETIRED__ECC_REACH_THRESHOLD and a fully healthy part.
const GPU_HEALTH_USABLE: u8 = 0;
const GPU_RETIRED_ECC_REACH_THRESHOLD: u8 = 2;
const HEALTH_FULL_PERCENT: u32 = 100;
/// The bytes of the header the checksum covers (all fields but the checksum itself).
const HEADER_SUMMED_BYTES: usize = 16;
/// Records summed or moved per I2C batch, to keep stack buffers small.
const RECORD_BATCH: usize = 8;
const BATCH_BYTES: usize = RECORD_BATCH * RAS_TABLE_RECORD_SIZE as usize;

/// AMDGPU_RAS_EEPROM_ERR_NON_RECOVERABLE, the type every UMC record carries.
pub const ERR_NON_RECOVERABLE: u8 = 2;
/// UMC_NPS_SHIFT and AMDGPU_NPS1_PARTITION_MODE: GMC 11 has no partition query, so
/// every saved page carries NPS1 above bit 40 (amdgpu_ras_eeprom_append).
pub const UMC_NPS_SHIFT: u32 = 40;
pub const NPS1_PARTITION_MODE: u64 = 1;
const RECORD_FIELD_48_MASK: u64 = (1 << 48) - 1;

fn i2c_device(address: u32) -> u8 {
    EEPROM_DEVICE_TYPE | ((address >> EEPROM_HIGH_ADDRESS_SHIFT) & EEPROM_HIGH_ADDRESS_MASK) as u8
}

/// __amdgpu_eeprom_xfer for one chunk: a two-byte offset write, then the data.
fn transfer_chunk<B: I2cBus + ?Sized>(bus: &mut B, address: u32, data: &mut [u8], read: bool) -> Result<()> {
    let mut offset = [((address >> BYTE_BITS) & BYTE_MASK) as u8, (address & BYTE_MASK) as u8];
    let device = i2c_device(address);
    let mut messages = [
        I2cMessage { address: device, read: false, stop: false, data: &mut offset },
        I2cMessage { address: device, read, stop: false, data },
    ];
    bus.transfer(&mut messages)?;
    if !read {
        bus.sleep_ms(EEPROM_WRITE_CYCLE_MS);
    }
    Ok(())
}

/// amdgpu_eeprom_xfer: chunks no longer than the adapter allows minus the offset bytes,
/// writes also split at 256-byte EEPROM pages.
fn transfer<B: I2cBus + ?Sized>(bus: &mut B, mut address: u32, data: &mut [u8], read: bool) -> Result<()> {
    let limit = bus.max_transfer_len();
    if limit <= EEPROM_OFFSET_BYTES {
        return Err(Error::InvalidArgument);
    }
    let limit = limit - EEPROM_OFFSET_BYTES;
    let mut done = 0usize;

    while done < data.len() {
        let mut length = (data.len() - done).min(limit);
        if !read {
            length = length.min((EEPROM_PAGE_BYTES - address % EEPROM_PAGE_BYTES) as usize);
        }
        transfer_chunk(bus, address, &mut data[done..done + length], read)?;
        done += length;
        address += length as u32;
    }
    Ok(())
}

/// amdgpu_eeprom_read.
pub fn eeprom_read<B: I2cBus + ?Sized>(bus: &mut B, address: u32, data: &mut [u8]) -> Result<()> {
    transfer(bus, address, data, true)
}

/// amdgpu_eeprom_write.
pub fn eeprom_write<B: I2cBus + ?Sized>(bus: &mut B, address: u32, data: &[u8]) -> Result<()> {
    let mut chunk = [0u8; MAX_SW_I2C_COMMANDS];
    let mut done = 0usize;
    // Copied through a small buffer, since the transfer takes mutable data.
    while done < data.len() {
        let length = (data.len() - done).min(chunk.len());
        chunk[..length].copy_from_slice(&data[done..done + length]);
        transfer(bus, address + done as u32, &mut chunk[..length], false)?;
        done += length;
    }
    Ok(())
}

/// __get_eeprom_i2c_addr for MP1 13.0.0: the VBIOS address when firmware info has one,
/// else address 0 on D707 boards and 0x40000 on the others.
pub fn table_address(vbios_ras_rom: Option<u8>, part_number: &[u8]) -> u32 {
    if let Some(wire) = vbios_ras_rom {
        return (((wire & VBIOS_ADDRESS_MASK) >> 1) as u32) << EEPROM_HIGH_ADDRESS_SHIFT;
    }
    if part_number.windows(MADDR_0_PART.len()).any(|window| window == MADDR_0_PART) {
        EEPROM_I2C_MADDR_0
    } else {
        EEPROM_I2C_MADDR_4
    }
}

/// struct eeprom_table_record as the EEPROM stores it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Record {
    pub err_type: u8,
    pub bank: u8,
    pub ts: u64,
    /// The normal (UMC) address of the error.
    pub offset: u64,
    pub mem_channel: u8,
    pub mcumc_id: u8,
    /// Page frame number, with the NPS mode above UMC_NPS_SHIFT once saved.
    pub retired_page: u64,
}

impl Record {
    /// __encode_table_record_to_buf.
    pub fn encode(&self) -> [u8; RAS_TABLE_RECORD_SIZE as usize] {
        let mut bytes = [0u8; RAS_TABLE_RECORD_SIZE as usize];
        bytes[0] = self.err_type;
        bytes[1] = self.bank;
        bytes[2..10].copy_from_slice(&self.ts.to_le_bytes());
        bytes[10..16].copy_from_slice(&(self.offset & RECORD_FIELD_48_MASK).to_le_bytes()[..6]);
        bytes[16] = self.mem_channel;
        bytes[17] = self.mcumc_id;
        bytes[18..24].copy_from_slice(&(self.retired_page & RECORD_FIELD_48_MASK).to_le_bytes()[..6]);
        bytes
    }

    /// __decode_table_record_from_buf.
    pub fn decode(bytes: &[u8]) -> Record {
        let field48 = |at: usize| {
            let mut wide = [0u8; 8];
            wide[..6].copy_from_slice(&bytes[at..at + 6]);
            u64::from_le_bytes(wide)
        };
        let mut ts = [0u8; 8];
        ts.copy_from_slice(&bytes[2..10]);
        Record {
            err_type: bytes[0],
            bank: bytes[1],
            ts: u64::from_le_bytes(ts),
            offset: field48(10),
            mem_channel: bytes[16],
            mcumc_id: bytes[17],
            retired_page: field48(18),
        }
    }

    /// The page frame number without the NPS flag.
    pub fn page(&self) -> u64 {
        self.retired_page & ((1 << UMC_NPS_SHIFT) - 1)
    }
}

/// The table header (struct amdgpu_ras_eeprom_table_header).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Header {
    pub header: u32,
    pub version: u32,
    pub first_rec_offset: u32,
    pub tbl_size: u32,
    pub checksum: u32,
}

impl Header {
    fn encode(&self) -> [u8; RAS_TABLE_HEADER_SIZE as usize] {
        let mut bytes = [0u8; RAS_TABLE_HEADER_SIZE as usize];
        let fields = [self.header, self.version, self.first_rec_offset, self.tbl_size, self.checksum];
        for (index, value) in fields.iter().enumerate() {
            bytes[index * 4..index * 4 + 4].copy_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    fn decode(bytes: &[u8; RAS_TABLE_HEADER_SIZE as usize]) -> Header {
        let field = |index: usize| u32::from_le_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap_or([0; 4]));
        Header {
            header: field(0),
            version: field(1),
            first_rec_offset: field(2),
            tbl_size: field(3),
            checksum: field(4),
        }
    }

    /// __calc_hdr_byte_sum: every byte but the checksum's.
    fn byte_sum(&self) -> u8 {
        self.encode()[..HEADER_SUMMED_BYTES].iter().fold(0u8, |sum, byte| sum.wrapping_add(*byte))
    }
}

/// The v2.1 RAS info word (struct amdgpu_ras_eeprom_table_ras_info, padding zero).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RasInfo {
    pub rma_status: u8,
    pub health_percent: u8,
    pub ecc_page_threshold: u16,
}

impl RasInfo {
    fn encode(&self) -> [u8; 4] {
        let threshold = self.ecc_page_threshold.to_le_bytes();
        [self.rma_status, self.health_percent, threshold[0], threshold[1]]
    }

    fn byte_sum(&self) -> u8 {
        self.encode().iter().fold(0u8, |sum, byte| sum.wrapping_add(*byte))
    }
}

/// What the threshold policy says about the bad pages (crate::ras ThresholdMode).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Threshold {
    pub count: u32,
    /// amdgpu_bad_page_threshold is a user value: passing it means RMA.
    pub halts: bool,
    /// amdgpu_bad_page_threshold is 0: nothing is saved.
    pub disabled: bool,
}

/// The table of one device (struct amdgpu_ras_eeprom_control).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EepromTable {
    pub i2c_address: u32,
    pub header: Header,
    pub info: RasInfo,
    pub record_offset: u32,
    pub max_records: u32,
    pub num_recs: u32,
    pub fri: u32,
    /// ras_num_bad_pages: one page per record on UMC 8.10.
    pub num_bad_pages: u32,
    /// Set when init and check passed (control->is_eeprom_valid).
    pub valid: bool,
}

/// What check found (amdgpu_ras_eeprom_check).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CheckOutcome {
    /// At 90 % of the threshold or above.
    pub near_threshold: bool,
    /// A BADG table whose pages still exceed a user threshold: con->is_rma.
    pub rma: bool,
    /// The header said BADG but the threshold was raised; it is VAL again.
    pub retagged: bool,
}

impl EepromTable {
    fn index_offset(&self, index: u32) -> u32 {
        self.i2c_address + self.record_offset + index * RAS_TABLE_RECORD_SIZE
    }

    /// amdgpu_ras_eeprom_reset_table with the v2.1 layout UMC 8.10 uses.
    pub fn reset<B: I2cBus + ?Sized>(&mut self, bus: &mut B, threshold: &Threshold) -> Result<()> {
        self.header = Header {
            header: RAS_TABLE_HDR_VAL,
            version: RAS_TABLE_VER_V2_1,
            first_rec_offset: RAS_RECORD_START_V2_1,
            tbl_size: RAS_TABLE_HEADER_SIZE + RAS_TABLE_V2_1_INFO_SIZE,
            checksum: 0,
        };
        self.info = RasInfo {
            rma_status: GPU_HEALTH_USABLE,
            health_percent: HEALTH_FULL_PERCENT as u8,
            ecc_page_threshold: threshold.count as u16,
        };
        self.record_offset = RAS_RECORD_START_V2_1;
        self.max_records = RAS_MAX_RECORD_COUNT_V2_1;
        self.header.checksum = self.header.byte_sum().wrapping_add(self.info.byte_sum()).wrapping_neg() as u32;
        self.num_recs = 0;
        self.num_bad_pages = 0;
        self.fri = 0;

        self.write_header(bus)?;
        self.write_info(bus)
    }

    fn write_header<B: I2cBus + ?Sized>(&self, bus: &mut B) -> Result<()> {
        eeprom_write(bus, self.i2c_address + RAS_HDR_START, &self.header.encode())
    }

    /// __write_table_ras_info: the info word, then zero padding to 256 bytes.
    fn write_info<B: I2cBus + ?Sized>(&self, bus: &mut B) -> Result<()> {
        let mut bytes = [0u8; RAS_TABLE_V2_1_INFO_SIZE as usize];
        bytes[..4].copy_from_slice(&self.info.encode());
        eeprom_write(bus, self.i2c_address + RAS_TABLE_V2_1_INFO_START, &bytes)
    }

    /// amdgpu_ras_eeprom_init: reads the header at the table address; anything but a VAL
    /// or BADG table is replaced by an empty one. Returns true when a table was created.
    pub fn init<B: I2cBus + ?Sized>(&mut self, bus: &mut B, i2c_address: u32, threshold: &Threshold) -> Result<bool> {
        *self = EepromTable { i2c_address, ..EepromTable::default() };
        let mut bytes = [0u8; RAS_TABLE_HEADER_SIZE as usize];
        eeprom_read(bus, i2c_address + RAS_HDR_START, &mut bytes)?;
        self.header = Header::decode(&bytes);

        if self.header.header != RAS_TABLE_HDR_VAL && self.header.header != RAS_TABLE_HDR_BAD {
            self.reset(bus, threshold)?;
            return Ok(true);
        }

        let (minimum, record_offset, max_records) = match self.header.version {
            RAS_TABLE_VER_V2_1 => {
                (RAS_TABLE_HEADER_SIZE + RAS_TABLE_V2_1_INFO_SIZE, RAS_RECORD_START_V2_1, RAS_MAX_RECORD_COUNT_V2_1)
            }
            RAS_TABLE_VER_V1 => (RAS_TABLE_HEADER_SIZE, RAS_RECORD_START, RAS_MAX_RECORD_COUNT),
            _ => return Err(Error::InvalidArgument),
        };
        if self.header.tbl_size < minimum {
            self.reset(bus, threshold)?;
            return Ok(true);
        }

        self.record_offset = record_offset;
        self.max_records = max_records;
        self.num_recs = (self.header.tbl_size - minimum) / RAS_TABLE_RECORD_SIZE;
        if self.num_recs > self.max_records || self.header.first_rec_offset < record_offset {
            return Err(Error::InvalidArgument);
        }
        self.fri = (self.header.first_rec_offset - record_offset) / RAS_TABLE_RECORD_SIZE;
        if self.fri >= self.max_records {
            return Err(Error::InvalidArgument);
        }
        self.num_bad_pages = self.num_recs;
        Ok(false)
    }

    /// __verify_ras_table_checksum: header, info and the first num_recs records sum to 0.
    pub fn verify_checksum<B: I2cBus + ?Sized>(&self, bus: &mut B) -> Result<()> {
        let prefix = if self.header.version >= RAS_TABLE_VER_V2_1 { self.record_offset } else { RAS_TABLE_HEADER_SIZE };
        let total = prefix + self.num_recs * RAS_TABLE_RECORD_SIZE;
        let sum = self.sum_bytes(bus, self.i2c_address + RAS_HDR_START, total)?;
        if sum == 0 {
            Ok(())
        } else {
            Err(Error::InvalidArgument)
        }
    }

    fn sum_bytes<B: I2cBus + ?Sized>(&self, bus: &mut B, start: u32, length: u32) -> Result<u8> {
        let mut buffer = [0u8; BATCH_BYTES];
        let mut sum = 0u8;
        let mut done = 0u32;
        while done < length {
            let chunk = (length - done).min(BATCH_BYTES as u32) as usize;
            eeprom_read(bus, start + done, &mut buffer[..chunk])?;
            sum = buffer[..chunk].iter().fold(sum, |sum, byte| sum.wrapping_add(*byte));
            done += chunk as u32;
        }
        Ok(sum)
    }

    fn read_info<B: I2cBus + ?Sized>(&mut self, bus: &mut B) -> Result<()> {
        let mut bytes = [0u8; 4];
        eeprom_read(bus, self.i2c_address + RAS_TABLE_V2_1_INFO_START, &mut bytes)?;
        self.info = RasInfo {
            rma_status: bytes[0],
            health_percent: bytes[1],
            ecc_page_threshold: u16::from_le_bytes([bytes[2], bytes[3]]),
        };
        Ok(())
    }

    /// amdgpu_ras_eeprom_check: verifies a VAL or BADG table; a BADG table under a raised
    /// threshold is tagged VAL again, otherwise a user threshold means RMA.
    pub fn check<B: I2cBus + ?Sized>(&mut self, bus: &mut B, threshold: &Threshold) -> Result<CheckOutcome> {
        let mut outcome = CheckOutcome::default();
        let bad = self.header.header == RAS_TABLE_HDR_BAD;
        if self.header.header != RAS_TABLE_HDR_VAL && !(bad && !threshold.disabled) {
            return Ok(outcome);
        }
        if self.header.version >= RAS_TABLE_VER_V2_1 {
            self.read_info(bus)?;
        }
        self.verify_checksum(bus)?;

        if !bad {
            outcome.near_threshold = 10 * self.num_bad_pages as u64 >= 9 * threshold.count as u64;
        } else if threshold.count >= self.num_bad_pages {
            self.retag(bus, RAS_TABLE_HDR_VAL)?;
            outcome.retagged = true;
        } else {
            outcome.rma = threshold.halts;
        }
        self.valid = true;
        Ok(outcome)
    }

    /// amdgpu_ras_eeprom_correct_header_tag: swaps the tag and fixes the checksum by the
    /// difference of the two tags' bytes.
    fn retag<B: I2cBus + ?Sized>(&mut self, bus: &mut B, tag: u32) -> Result<()> {
        let bytes_sum = |value: u32| value.to_le_bytes().iter().fold(0u8, |sum, byte| sum.wrapping_add(*byte));
        let checksum = (self.header.checksum as u8)
            .wrapping_neg()
            .wrapping_sub(bytes_sum(self.header.header))
            .wrapping_add(bytes_sum(tag))
            .wrapping_neg();
        self.header.header = tag;
        self.header.checksum = checksum as u32;
        self.write_header(bus)
    }

    /// One record by its position from fri (amdgpu_ras_eeprom_read, a record at a time).
    pub fn read_record<B: I2cBus + ?Sized>(&self, bus: &mut B, position: u32) -> Result<Record> {
        if position >= self.num_recs {
            return Err(Error::InvalidArgument);
        }
        let index = (self.fri + position) % self.max_records;
        let mut bytes = [0u8; RAS_TABLE_RECORD_SIZE as usize];
        eeprom_read(bus, self.index_offset(index), &mut bytes)?;
        Ok(Record::decode(&bytes))
    }

    fn write_records<B: I2cBus + ?Sized>(&self, bus: &mut B, index: u32, records: &[Record]) -> Result<()> {
        for (step, record) in records.iter().enumerate() {
            eeprom_write(bus, self.index_offset(index + step as u32), &record.encode())?;
        }
        Ok(())
    }

    /// amdgpu_ras_eeprom_append_table: the records go after the newest one, wrapping
    /// around the ring and moving fri past anything they overwrote.
    fn append_table<B: I2cBus + ?Sized>(&mut self, bus: &mut B, records: &[Record]) -> Result<()> {
        let max = self.max_records;
        let num = records.len() as u32;
        let a = self.fri + self.num_recs;
        let b = a + num - 1;

        if b < max {
            self.write_records(bus, a, records)?;
        } else if a < max {
            let first = (max - a) as usize;
            let second = b % max + 1;
            self.write_records(bus, a, &records[..first])?;
            self.write_records(bus, 0, &records[first..])?;
            if second > self.fri {
                self.fri = second % max;
            }
        } else {
            let (a, b) = (a % max, b % max);
            if a <= b {
                self.write_records(bus, a, records)?;
                if b >= self.fri {
                    self.fri = (b + 1) % max;
                }
            } else {
                let first = (max - a) as usize;
                self.write_records(bus, a, &records[..first])?;
                self.write_records(bus, 0, &records[first..])?;
                self.fri = (b + 1) % max;
            }
        }
        self.num_recs = 1 + (max + b - self.fri) % max;
        Ok(())
    }

    /// amdgpu_ras_eeprom_update_header: BADG and RMA past a user threshold, the size, the
    /// health percentage, and a checksum over the stored records.
    fn update_header<B: I2cBus + ?Sized>(&mut self, bus: &mut B, threshold: &Threshold) -> Result<bool> {
        let mut rma = false;
        if !threshold.disabled && self.num_bad_pages > threshold.count && threshold.halts {
            self.header.header = RAS_TABLE_HDR_BAD;
            self.info.rma_status = GPU_RETIRED_ECC_REACH_THRESHOLD;
            self.info.health_percent = 0;
            rma = true;
        }
        self.header.tbl_size = RAS_TABLE_HEADER_SIZE + RAS_TABLE_V2_1_INFO_SIZE + self.num_recs * RAS_TABLE_RECORD_SIZE;
        self.header.checksum = 0;

        let records =
            self.sum_bytes(bus, self.i2c_address + self.record_offset, self.num_recs * RAS_TABLE_RECORD_SIZE)?;
        if !threshold.disabled && threshold.count != 0 && self.num_bad_pages <= threshold.count {
            let left = (threshold.count - self.num_bad_pages) * HEALTH_FULL_PERCENT / threshold.count;
            self.info.health_percent = left as u8;
        }
        let sum = records.wrapping_add(self.header.byte_sum()).wrapping_add(self.info.byte_sum());
        self.header.checksum = sum.wrapping_neg() as u32;
        self.write_header(bus)?;
        self.write_info(bus)?;
        Ok(rma)
    }

    /// amdgpu_ras_eeprom_append: saves records (NPS1-flagged), then rewrites the header;
    /// returns true when a user threshold was passed (RMA).
    pub fn append<B: I2cBus + ?Sized>(
        &mut self,
        bus: &mut B,
        records: &[Record],
        threshold: &Threshold,
    ) -> Result<bool> {
        if records.is_empty() || records.len() as u32 > self.max_records || !self.valid {
            return Err(Error::InvalidArgument);
        }
        let mut batch = [Record::default(); RECORD_BATCH];
        for chunk in records.chunks(RECORD_BATCH) {
            for (slot, record) in batch.iter_mut().zip(chunk) {
                *slot = Record { retired_page: record.retired_page | NPS1_PARTITION_MODE << UMC_NPS_SHIFT, ..*record };
            }
            self.append_table(bus, &batch[..chunk.len()])?;
        }
        self.num_bad_pages = self.num_recs;
        self.update_header(bus, threshold)
    }
}
