//! Module: slate_xtx::device::discovery
//! Purpose: parse and validate the IP discovery binary into a fixed-size IP map.
//! Created: 2026-12-09
//! Ported from: amdgpu_discovery.c (init, table_check, reg_base_init, harvest) and
//! include/discovery.h, Linux 7.4-rc6.
//! Architecture: device::probe hands this module the bytes the kernel layer read from
//! the top of VRAM; ownership checks the resulting map. Every read is bounds-checked
//! and both checksums are verified, so a corrupt table refuses the device.

/// Hardware ids from soc15_hw_ip.h, checked against the reference card's sysfs map.
pub const MP1_HWID: u16 = 1;
pub const CLKA_HWID: u16 = 6;
pub const THM_HWID: u16 = 3;
pub const GC_HWID: u16 = 11;
pub const VCN_HWID: u16 = 12;
pub const SDMA0_HWID: u16 = 42;
pub const SDMA1_HWID: u16 = 43;
pub const MP0_HWID: u16 = 255;
pub const DMU_HWID: u16 = 271;
pub const NBIF_HWID: u16 = 108;
pub const SMUIO_HWID: u16 = 4;
pub const MMHUB_HWID: u16 = 34;
pub const ATHUB_HWID: u16 = 35;
pub const OSSSYS_HWID: u16 = 40;
pub const HDP_HWID: u16 = 41;
pub const PCIE_HWID: u16 = 70;
pub const LSDMA_HWID: u16 = 91;
pub const UMC_HWID: u16 = 150;
pub const DF_HWID: u16 = 46;

/// Signatures from discovery.h.
pub const BINARY_SIGNATURE: u32 = 0x2821_1407;
pub const DISCOVERY_TABLE_SIGNATURE: u32 = 0x5344_5049;
pub const HARVEST_TABLE_SIGNATURE: u32 = 0x5652_4148;

/// Table ids in binary_header.table_list (enum table in discovery.h).
const TABLE_IP_DISCOVERY: usize = 0;
const TABLE_HARVEST_INFO: usize = 2;
const TOTAL_TABLES_V1: usize = 7;

/// binary_header layout. The binary checksum covers everything after its own field.
const BINARY_HEADER_VERSION_MAJOR: usize = 4;
const BINARY_HEADER_CHECKSUM: usize = 8;
const BINARY_HEADER_SIZE: usize = 10;
const BINARY_HEADER_V1_TABLES: usize = 12;
const BINARY_HEADER_V2_NUM_TABLES: usize = 12;
const BINARY_HEADER_V2_TABLES: usize = 16;
const BINARY_HEADER_V2_MAJOR: u16 = 2;
const TABLE_INFO_BYTES: usize = 8;

/// ip_discovery_header layout: up to 16 dies, then the 64-bit base address flag.
const IHDR_VERSION: usize = 4;
const IHDR_SIZE: usize = 6;
const IHDR_NUM_DIES: usize = 12;
const IHDR_DIE_INFO: usize = 14;
const IHDR_MAX_DIES: usize = 16;
const DIE_INFO_BYTES: usize = 4;
const IHDR_FLAGS: usize = IHDR_DIE_INFO + IHDR_MAX_DIES * DIE_INFO_BYTES;
const IHDR_BASE_ADDR_64_BIT: u8 = 0x1;
const IHDR_VERSION_WITH_FLAGS: u16 = 4;

/// Table versions up to 2 carry a per-IP harvest nibble; 3 and later carry sub-revision.
const IHDR_LAST_HARVEST_NIBBLE_VERSION: u16 = 2;

/// die_header and ip entry layout.
const DIE_HEADER_BYTES: usize = 4;
const IP_HEADER_BYTES: usize = 8;
const IP_INSTANCE: usize = 2;
const IP_NUM_BASE_ADDRESS: usize = 3;
const IP_MAJOR: usize = 4;
const IP_MINOR: usize = 5;
const IP_REVISION: usize = 6;
const IP_FLAGS: usize = 7;
const IP_HARVEST_MASK: u8 = 0x0F;
const BASE_ADDRESS_32_BYTES: usize = 4;
const BASE_ADDRESS_64_BYTES: usize = 8;

/// harvest_table: an 8-byte header and up to 32 (hw_id, instance) pairs.
const HARVEST_HEADER_BYTES: usize = 8;
const HARVEST_ENTRY_BYTES: usize = 4;
const HARVEST_MAX_ENTRIES: usize = 32;

/// IP entries one map can hold; Navi 31 reports 61 on one die.
pub const MAX_IP_ENTRIES: usize = 96;

/// Register base addresses kept per IP instance; the reference card's NBIF has 6.
pub const MAX_BASE_ADDRESSES: usize = 8;

/// 64-bit base addresses keep their low 30 bits, as amdgpu_discovery_reg_base_init does:
/// they count dwords, and the upper bits follow an ASIC-specific format.
const BASE_ADDRESS_64_KEPT_MASK: u64 = 0x3FFF_FFFF;

/// Why a discovery binary was rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiscoveryError {
    Truncated,
    BadBinarySignature,
    BadBinaryChecksum,
    MissingIpTable,
    BadTableSignature,
    BadTableChecksum,
    TooManyDies,
    BadDieId,
    TooManyEntries,
    TooManyBaseAddresses,
    /// The GC info table is absent, fails its checksum, or has an unknown version.
    MissingGcTable,
    BadGcChecksum,
    UnsupportedGcVersion,
    /// The MALL info table has a version amdgpu_discovery_get_mall_info does not know.
    UnsupportedMallVersion,
}

/// A hardware block version.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IpVersion {
    pub major: u8,
    pub minor: u8,
    pub revision: u8,
}

/// One discovered IP instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IpEntry {
    pub hw_id: u16,
    pub instance: u8,
    pub version: IpVersion,
    pub harvested: bool,
    /// Register base addresses in dwords; the first base_count are valid.
    pub bases: [u32; MAX_BASE_ADDRESSES],
    pub base_count: u8,
}

impl IpEntry {
    /// The register base with this index, if the IP reported one.
    pub fn base(&self, index: usize) -> Option<u32> {
        if index < self.base_count as usize {
            Some(self.bases[index])
        } else {
            None
        }
    }
}

const EMPTY_ENTRY: IpEntry = IpEntry {
    hw_id: 0,
    instance: 0,
    version: IpVersion { major: 0, minor: 0, revision: 0 },
    harvested: false,
    bases: [0; MAX_BASE_ADDRESSES],
    base_count: 0,
};

/// Every IP instance of die 0 onwards, in table order.
#[derive(Clone, Debug)]
pub struct IpMap {
    entries: [IpEntry; MAX_IP_ENTRIES],
    count: usize,
}

impl IpMap {
    /// An empty map.
    pub const fn new() -> IpMap {
        IpMap { entries: [EMPTY_ENTRY; MAX_IP_ENTRIES], count: 0 }
    }

    /// Empties the map in place.
    pub fn clear(&mut self) {
        self.count = 0;
    }

    /// Appends one entry; fails when the map is full.
    pub fn push(&mut self, entry: IpEntry) -> Result<(), DiscoveryError> {
        if self.count == MAX_IP_ENTRIES {
            return Err(DiscoveryError::TooManyEntries);
        }

        self.entries[self.count] = entry;
        self.count += 1;

        Ok(())
    }

    /// The discovered entries.
    pub fn entries(&self) -> &[IpEntry] {
        &self.entries[..self.count]
    }

    /// The entry for one hardware id and instance, if present.
    pub fn find(&self, hw_id: u16, instance: u8) -> Option<&IpEntry> {
        self.entries().iter().find(|entry| entry.hw_id == hw_id && entry.instance == instance)
    }

    fn mark_harvested(&mut self, hw_id: u16, instance: u8) {
        for entry in self.entries[..self.count].iter_mut() {
            if entry.hw_id == hw_id && entry.instance == instance {
                entry.harvested = true;
            }
        }
    }
}

impl Default for IpMap {
    fn default() -> IpMap {
        IpMap::new()
    }
}

fn read_u8(bytes: &[u8], offset: usize) -> Result<u8, DiscoveryError> {
    bytes.get(offset).copied().ok_or(DiscoveryError::Truncated)
}

fn read_u16(bytes: &[u8], offset: usize) -> Result<u16, DiscoveryError> {
    let end = offset.checked_add(2).ok_or(DiscoveryError::Truncated)?;
    let field = bytes.get(offset..end).ok_or(DiscoveryError::Truncated)?;

    Ok(u16::from_le_bytes([field[0], field[1]]))
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, DiscoveryError> {
    let end = offset.checked_add(4).ok_or(DiscoveryError::Truncated)?;
    let field = bytes.get(offset..end).ok_or(DiscoveryError::Truncated)?;

    Ok(u32::from_le_bytes([field[0], field[1], field[2], field[3]]))
}

/// The 16-bit byte sum amdgpu_discovery_calculate_checksum computes.
pub fn checksum(bytes: &[u8]) -> u16 {
    bytes.iter().fold(0u16, |sum, byte| sum.wrapping_add(*byte as u16))
}

fn checked_range(bytes: &[u8], offset: usize, length: usize) -> Result<&[u8], DiscoveryError> {
    let end = offset.checked_add(length).ok_or(DiscoveryError::Truncated)?;

    bytes.get(offset..end).ok_or(DiscoveryError::Truncated)
}

/// Offset and checksum of one entry in the binary header's table list.
struct TableInfo {
    offset: usize,
    checksum: u16,
}

fn table_info(binary: &[u8], table: usize) -> Result<Option<TableInfo>, DiscoveryError> {
    let (first, count) = if read_u16(binary, BINARY_HEADER_VERSION_MAJOR)? >= BINARY_HEADER_V2_MAJOR {
        (BINARY_HEADER_V2_TABLES, read_u16(binary, BINARY_HEADER_V2_NUM_TABLES)? as usize)
    } else {
        (BINARY_HEADER_V1_TABLES, TOTAL_TABLES_V1)
    };

    if table >= count {
        return Ok(None);
    }

    let entry = first + table * TABLE_INFO_BYTES;
    let offset = read_u16(binary, entry)? as usize;

    if offset == 0 {
        return Ok(None);
    }

    Ok(Some(TableInfo { offset, checksum: read_u16(binary, entry + 2)? }))
}

fn verify_binary(binary: &[u8]) -> Result<(), DiscoveryError> {
    if read_u32(binary, 0)? != BINARY_SIGNATURE {
        return Err(DiscoveryError::BadBinarySignature);
    }

    let size = read_u16(binary, BINARY_HEADER_SIZE)? as usize;
    let covered = size.checked_sub(BINARY_HEADER_SIZE).ok_or(DiscoveryError::Truncated)?;

    if checksum(checked_range(binary, BINARY_HEADER_SIZE, covered)?) != read_u16(binary, BINARY_HEADER_CHECKSUM)? {
        return Err(DiscoveryError::BadBinaryChecksum);
    }

    Ok(())
}

fn parse_dies(binary: &[u8], table: usize, map: &mut IpMap) -> Result<u16, DiscoveryError> {
    let version = read_u16(binary, table + IHDR_VERSION)?;
    let num_dies = read_u16(binary, table + IHDR_NUM_DIES)? as usize;
    let wide_bases =
        version >= IHDR_VERSION_WITH_FLAGS && read_u8(binary, table + IHDR_FLAGS)? & IHDR_BASE_ADDR_64_BIT != 0;
    let base_bytes = if wide_bases { BASE_ADDRESS_64_BYTES } else { BASE_ADDRESS_32_BYTES };

    if num_dies > IHDR_MAX_DIES {
        return Err(DiscoveryError::TooManyDies);
    }

    for die in 0..num_dies {
        let die_offset = read_u16(binary, table + IHDR_DIE_INFO + die * DIE_INFO_BYTES + 2)? as usize;

        if read_u16(binary, die_offset)? as usize != die {
            return Err(DiscoveryError::BadDieId);
        }

        let num_ips = read_u16(binary, die_offset + 2)? as usize;
        let mut ip = die_offset + DIE_HEADER_BYTES;

        for _ in 0..num_ips {
            checked_range(binary, ip, IP_HEADER_BYTES)?;
            let flags = read_u8(binary, ip + IP_FLAGS)?;
            let harvest_nibble = version <= IHDR_LAST_HARVEST_NIBBLE_VERSION && flags & IP_HARVEST_MASK != 0;
            let base_count = read_u8(binary, ip + IP_NUM_BASE_ADDRESS)? as usize;

            if base_count > MAX_BASE_ADDRESSES {
                return Err(DiscoveryError::TooManyBaseAddresses);
            }

            let mut bases = [0u32; MAX_BASE_ADDRESSES];

            for (index, base) in bases.iter_mut().take(base_count).enumerate() {
                let at = ip + IP_HEADER_BYTES + index * base_bytes;

                *base = if wide_bases {
                    let low = read_u32(binary, at)? as u64;
                    let high = read_u32(binary, at + BASE_ADDRESS_32_BYTES)? as u64;

                    ((high << u32::BITS | low) & BASE_ADDRESS_64_KEPT_MASK) as u32
                } else {
                    read_u32(binary, at)?
                };
            }

            map.push(IpEntry {
                hw_id: read_u16(binary, ip)?,
                instance: read_u8(binary, ip + IP_INSTANCE)?,
                version: IpVersion {
                    major: read_u8(binary, ip + IP_MAJOR)?,
                    minor: read_u8(binary, ip + IP_MINOR)?,
                    revision: read_u8(binary, ip + IP_REVISION)?,
                },
                harvested: harvest_nibble,
                bases,
                base_count: base_count as u8,
            })?;

            ip += IP_HEADER_BYTES + base_count * base_bytes;
        }
    }

    Ok(version)
}

fn apply_harvest_table(binary: &[u8], map: &mut IpMap) -> Result<(), DiscoveryError> {
    // Signature only: upstream does not checksum this table for GC 11 parts.
    let table = match table_info(binary, TABLE_HARVEST_INFO)? {
        Some(table) if read_u32(binary, table.offset)? == HARVEST_TABLE_SIGNATURE => table,
        _ => return Ok(()),
    };

    for index in 0..HARVEST_MAX_ENTRIES {
        let entry = table.offset + HARVEST_HEADER_BYTES + index * HARVEST_ENTRY_BYTES;
        let hw_id = read_u16(binary, entry)?;

        if hw_id == 0 {
            break;
        }

        map.mark_harvested(hw_id, read_u8(binary, entry + 2)?);
    }

    Ok(())
}

/// Parses a discovery binary. Both checksums and the table signature must match.
pub fn parse(binary: &[u8], map: &mut IpMap) -> Result<(), DiscoveryError> {
    verify_binary(binary)?;

    let table = table_info(binary, TABLE_IP_DISCOVERY)?.ok_or(DiscoveryError::MissingIpTable)?;

    if read_u32(binary, table.offset)? != DISCOVERY_TABLE_SIGNATURE {
        return Err(DiscoveryError::BadTableSignature);
    }

    let table_size = read_u16(binary, table.offset + IHDR_SIZE)? as usize;

    if checksum(checked_range(binary, table.offset, table_size)?) != table.checksum {
        return Err(DiscoveryError::BadTableChecksum);
    }

    parse_dies(binary, table.offset, map)?;
    apply_harvest_table(binary, map)
}

/// table_list index of the GC info table.
const TABLE_GC: usize = 1;
/// gpu_info_header: table id, major and minor version, size; then the gc_info fields.
const GC_HEADER_VERSION_MAJOR: usize = 4;
const GC_HEADER_SIZE: usize = 8;
const GC_FIELDS: usize = 12;
/// gc_info_v1 field indices (dwords after the 12-byte header).
const GC_NUM_SE: usize = 0;
const GC_NUM_WGP0_PER_SA: usize = 1;
const GC_NUM_WGP1_PER_SA: usize = 2;
const GC_NUM_RB_PER_SE: usize = 3;
const GC_NUM_GL2C: usize = 4;
const GC_NUM_GPRS: usize = 5;
const GC_WAVE_SIZE: usize = 11;
const GC_MAX_WAVES_PER_SIMD: usize = 12;
const GC_MAX_SCRATCH_SLOTS_PER_CU: usize = 13;
const GC_LDS_SIZE: usize = 14;
const GC_NUM_SC_PER_SE: usize = 15;
const GC_NUM_SA_PER_SE: usize = 16;
const GC_NUM_PACKER_PER_SC: usize = 17;
const GC_INFO_V1_MAJOR: u16 = 1;
const CUS_PER_WGP: u32 = 2;

/// The shader array shape from the GC info table (amdgpu_discovery_get_gfx_info, v1).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GcInfo {
    pub max_shader_engines: u32,
    pub max_cu_per_sh: u32,
    pub max_sh_per_se: u32,
    pub max_backends_per_se: u32,
    pub max_texture_channel_caches: u32,
    pub max_gprs: u32,
    pub wave_front_size: u32,
    pub max_waves_per_simd: u32,
    pub max_scratch_slots_per_cu: u32,
    pub lds_size: u32,
    pub num_sc_per_sh: u32,
    pub num_packer_per_sc: u32,
}

/// Reads the GC info table of a binary parse already accepted; its checksum covers
/// the size the table header gives.
pub fn parse_gc_info(binary: &[u8]) -> Result<GcInfo, DiscoveryError> {
    let table = table_info(binary, TABLE_GC)?.ok_or(DiscoveryError::MissingGcTable)?;
    let size = read_u32(binary, table.offset + GC_HEADER_SIZE)? as usize;

    if checksum(checked_range(binary, table.offset, size)?) != table.checksum {
        return Err(DiscoveryError::BadGcChecksum);
    }

    if read_u16(binary, table.offset + GC_HEADER_VERSION_MAJOR)? != GC_INFO_V1_MAJOR {
        return Err(DiscoveryError::UnsupportedGcVersion);
    }

    let field = |index: usize| read_u32(binary, table.offset + GC_FIELDS + index * 4);
    let sa_per_se = field(GC_NUM_SA_PER_SE)?;

    Ok(GcInfo {
        max_shader_engines: field(GC_NUM_SE)?,
        max_cu_per_sh: CUS_PER_WGP * (field(GC_NUM_WGP0_PER_SA)? + field(GC_NUM_WGP1_PER_SA)?),
        max_sh_per_se: sa_per_se,
        max_backends_per_se: field(GC_NUM_RB_PER_SE)?,
        max_texture_channel_caches: field(GC_NUM_GL2C)?,
        max_gprs: field(GC_NUM_GPRS)?,
        wave_front_size: field(GC_WAVE_SIZE)?,
        max_waves_per_simd: field(GC_MAX_WAVES_PER_SIMD)?,
        max_scratch_slots_per_cu: field(GC_MAX_SCRATCH_SLOTS_PER_CU)?,
        lds_size: field(GC_LDS_SIZE)?,
        num_sc_per_sh: field(GC_NUM_SC_PER_SE)?.checked_div(sa_per_se).unwrap_or(0),
        num_packer_per_sc: field(GC_NUM_PACKER_PER_SC)?,
    })
}

/// gpu_info_header minor version and the gc_info fields DEV_INFO reports beyond GcInfo.
const GC_HEADER_VERSION_MINOR: usize = 6;
const GC_NUM_MAX_GS_THDS: usize = 6;
const GC_GS_TABLE_DEPTH: usize = 7;
const GC_GSPRIM_BUFF_DEPTH: usize = 8;
const GC_DOUBLE_OFFCHIP_LDS_BUFFER: usize = 10;
/// gc_info_v1_2 cache fields.
const GC_INFO_CACHES_MINOR: u16 = 2;
const GC_TCP_L1_SIZE: usize = 23;
const GC_NUM_SQC_PER_WGP: usize = 24;
const GC_L1_INSTRUCTION_CACHE_SIZE_PER_SQC: usize = 25;
const GC_L1_DATA_CACHE_SIZE_PER_SQC: usize = 26;
const GC_GL1C_PER_SA: usize = 27;
const GC_GL1C_SIZE_PER_INSTANCE: usize = 28;
const GC_GL2C_PER_GPU: usize = 29;

/// The adev->gfx.config fields amdgpu_discovery_get_gfx_info reads besides GcInfo:
/// geometry limits from v1.0 and the cache sizes from v1.2 (zero before it).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GcCaches {
    pub max_gs_threads: u32,
    pub gs_vgt_table_depth: u32,
    pub gs_prim_buffer_depth: u32,
    pub double_offchip_lds_buf: u32,
    pub tcp_l1_size: u32,
    pub num_sqc_per_wgp: u32,
    pub l1_instruction_cache_size_per_sqc: u32,
    pub l1_data_cache_size_per_sqc: u32,
    pub gl1c_per_sa: u32,
    pub gl1c_size_per_instance: u32,
    pub gl2c_per_gpu: u32,
}

/// Reads the GcCaches fields of a GC info table parse_gc_info already accepted.
pub fn parse_gc_caches(binary: &[u8]) -> Result<GcCaches, DiscoveryError> {
    let table = table_info(binary, TABLE_GC)?.ok_or(DiscoveryError::MissingGcTable)?;
    let field = |index: usize| read_u32(binary, table.offset + GC_FIELDS + index * 4);
    let mut caches = GcCaches {
        max_gs_threads: field(GC_NUM_MAX_GS_THDS)?,
        gs_vgt_table_depth: field(GC_GS_TABLE_DEPTH)?,
        gs_prim_buffer_depth: field(GC_GSPRIM_BUFF_DEPTH)?,
        double_offchip_lds_buf: field(GC_DOUBLE_OFFCHIP_LDS_BUFFER)?,
        ..GcCaches::default()
    };

    if read_u16(binary, table.offset + GC_HEADER_VERSION_MINOR)? >= GC_INFO_CACHES_MINOR {
        caches.tcp_l1_size = field(GC_TCP_L1_SIZE)?;
        caches.num_sqc_per_wgp = field(GC_NUM_SQC_PER_WGP)?;
        caches.l1_instruction_cache_size_per_sqc = field(GC_L1_INSTRUCTION_CACHE_SIZE_PER_SQC)?;
        caches.l1_data_cache_size_per_sqc = field(GC_L1_DATA_CACHE_SIZE_PER_SQC)?;
        caches.gl1c_per_sa = field(GC_GL1C_PER_SA)?;
        caches.gl1c_size_per_instance = field(GC_GL1C_SIZE_PER_INSTANCE)?;
        caches.gl2c_per_gpu = field(GC_GL2C_PER_GPU)?;
    }

    Ok(caches)
}

/// table_list index of the MALL info table and the mall_info v1 and v2 fields.
const TABLE_MALL_INFO: usize = 4;
const MALL_HEADER_VERSION_MAJOR: usize = 4;
const MALL_FIELDS: usize = 12;
const MALL_V1_SIZE_PER_M: usize = 0;
const MALL_V1_M_S_PRESENT: usize = 1;
const MALL_V1_M_HALF_USE: usize = 2;
const MALL_V2_SIZE_PER_UMC: usize = 0;

/// amdgpu_discovery_get_mall_info: the infinity cache size in bytes (adev->gmc.mall_size),
/// zero without a table; num_umc counts the discovered UMC instances.
pub fn parse_mall_size(binary: &[u8], map: &IpMap) -> Result<u64, DiscoveryError> {
    let table = match table_info(binary, TABLE_MALL_INFO)? {
        Some(table) => table,
        None => return Ok(0),
    };
    let field = |index: usize| read_u32(binary, table.offset + MALL_FIELDS + index * 4);
    let num_umc = map.entries().iter().filter(|entry| entry.hw_id == UMC_HWID).count() as u32;

    match read_u16(binary, table.offset + MALL_HEADER_VERSION_MAJOR)? {
        1 => {
            let per_umc = field(MALL_V1_SIZE_PER_M)? as u64;
            let (present, half) = (field(MALL_V1_M_S_PRESENT)?, field(MALL_V1_M_HALF_USE)?);
            Ok((0..num_umc.min(u32::BITS))
                .map(|umc| {
                    if present & (1 << umc) != 0 {
                        per_umc * 2
                    } else if half & (1 << umc) != 0 {
                        per_umc / 2
                    } else {
                        per_umc
                    }
                })
                .sum())
        }
        2 => Ok(field(MALL_V2_SIZE_PER_UMC)? as u64 * num_umc as u64),
        _ => Err(DiscoveryError::UnsupportedMallVersion),
    }
}
