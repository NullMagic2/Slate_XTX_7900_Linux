//! Module: slate_xtx::ras
//! Purpose: optional RAS for ECC SKUs: which blocks the SKU supports, UMC error counts,
//! bad VRAM pages and their retirement threshold, and the text of the ras/ sysfs files.
//! Created: 2026-12-09
//! Ported from: amdgpu_ras.c (check_supported, query_ras_capablity_from_vbios, the ras/
//! sysfs files, validate_threshold) and amdgpu_umc.c page retirement, Linux 7.4-rc6.
//! Architecture: kernel/observe.rs builds the state at attach from the VBIOS ECC bits and
//! the IP map, queries UMC (ip::umc810) under the device lock, saves pages to the EEPROM
//! table (eeprom) and retires them through the memory manager under the memory lock.
//! ctrl parses ras_ctrl. Consumer SKUs end with RAS off and no files.

pub mod ctrl;
pub mod eeprom;

use core::fmt::{self, Write};

use eeprom::{EepromTable, Record, Threshold, ERR_NON_RECOVERABLE, RAS_MAX_RECORD_COUNT_V2_1};

use crate::device::discovery::IpVersion;
use crate::error::Result;
use crate::ip::umc810::{self, ErrorCounts, ErrorRecord, UmcConfig};
use crate::ip::Hardware;
use crate::vbios::EccCaps;

/// AMDGPU_RAS_BLOCK__* bit numbers the policy names, and AMDGPU_RAS_BLOCK_MASK.
pub const BLOCK_UMC: u32 = 0;
pub const BLOCK_GFX: u32 = 2;
pub const BLOCK_DF: u32 = 8;
pub const BLOCK_XGMI_WAFL: u32 = 7;
pub const BLOCK_VCN: u32 = 15;
pub const BLOCK_JPEG: u32 = 16;
pub const BLOCK_COUNT: u32 = 20;
pub const BLOCK_MASK: u32 = (1 << BLOCK_COUNT) - 1;

/// The MP0 versions amdgpu_ras_asic_supported accepts on bare metal, and the VCN versions
/// whose RAS is kept when SRAM ECC is present.
const RAS_MP0_VERSIONS: [(u8, u8, u8); 8] =
    [(13, 0, 0), (13, 0, 6), (13, 0, 10), (13, 0, 12), (13, 0, 14), (13, 0, 15), (14, 0, 3), (15, 0, 8)];
const RAS_VCN_VERSIONS: [(u8, u8, u8); 4] = [(2, 6, 0), (4, 0, 0), (4, 0, 3), (5, 0, 1)];

/// RAS_BAD_PAGE_COVER for threshold -2, the record capacity of the v2.1 EEPROM table UMC
/// 8.10 uses, and reserved_pages_in_bytes, which upstream leaves at zero for MP0 13.0.0.
const BAD_PAGE_COVER_BYTES: u64 = 100 * 1024 * 1024;
const MAX_RECORD_COUNT: u32 = RAS_MAX_RECORD_COUNT_V2_1;
const RESERVED_PAGES_BYTES: u64 = 0;
const THRESHOLD_RESERVED_SHIFT: u32 = 21;
const THRESHOLD_RESERVED_SCALE: u32 = 4;

/// The amdgpu_bad_page_threshold values with a meaning of their own.
pub const THRESHOLD_DEFAULT: i32 = -1;
pub const THRESHOLD_BY_VRAM: i32 = -2;
pub const THRESHOLD_NO_RETIREMENT: i32 = 0;

/// Bad pages the driver keeps and retires; the sysfs text shows as many as fit a page.
pub const MAX_BAD_PAGES: usize = 512;
/// AMDGPU_GPU_PAGE_SHIFT and AMDGPU_GPU_PAGE_SIZE, as gpu_vram_bad_pages reports them.
pub const GPU_PAGE_SHIFT: u32 = 12;
pub const GPU_PAGE_BYTES: u32 = 1 << GPU_PAGE_SHIFT;

/// The amdgpu ras_enable, ras_mask and bad_page_threshold module parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RasParams {
    pub enable: i32,
    pub mask: u32,
    pub bad_page_threshold: i32,
}

impl RasParams {
    pub const DEFAULT: RasParams = RasParams { enable: -1, mask: u32::MAX, bad_page_threshold: THRESHOLD_DEFAULT };
}

/// What the SKU check reads: discovered versions and the VBIOS ECC bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RasInputs {
    pub mp0: Option<IpVersion>,
    pub vcn: Option<IpVersion>,
    pub ecc: EccCaps,
    pub vram_bytes: u64,
    pub umc: Option<UmcConfig>,
    /// MP1 and its PMFW version decide the ECC info table; DF decides poison mode.
    pub mp1: Option<IpVersion>,
    pub pmfw_version: u32,
    pub df: Option<IpVersion>,
    /// The DF's own poison answer, None where the DF has no query (Navi 31).
    pub df_poison_mode: Option<bool>,
}

/// AMDGPU_RAS_RETIRE_PAGE_RESERVED, _PENDING and _FAULT.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageStatus {
    Reserved,
    Pending,
    Fault,
}

impl PageStatus {
    /// amdgpu_ras_badpage_flags_str.
    pub fn flag(self) -> &'static str {
        match self {
            PageStatus::Reserved => "R",
            PageStatus::Pending => "P",
            PageStatus::Fault => "F",
        }
    }
}

/// One retired page (struct eeprom_table_record); saved once it is in the EEPROM table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadPage {
    pub page: u64,
    /// The normal (UMC) address the record keeps as its offset.
    pub normal_address: u64,
    pub channel: u32,
    pub umc: u32,
    pub status: PageStatus,
    pub saved: bool,
}

const NO_PAGE: BadPage =
    BadPage { page: 0, normal_address: 0, channel: 0, umc: 0, status: PageStatus::Pending, saved: false };

/// How the bad-page threshold acts once exceeded (amdgpu_ras_validate_threshold).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThresholdMode {
    /// Threshold 0: pages are not retired.
    NoRetirement,
    /// The default or the VRAM formula: warn and keep running.
    Warn,
    /// A user value: halt runtime services (the RMA state).
    Halt,
}

/// What a query found that the caller must act on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QueryOutcome {
    pub new_pages: u32,
    /// Uncorrectable errors this query found; upstream resets the GPU for them.
    pub uncorrectable: u64,
    /// Set once, the first time the bad pages pass the threshold.
    pub threshold_exceeded: bool,
}

/// RAS state of one device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RasState {
    /// adev->ras_hw_enabled and adev->ras_enabled.
    pub hw_enabled: u32,
    pub enabled: u32,
    /// con->features: the enabled blocks Slate serves (UMC only).
    pub features: u64,
    pub umc: Option<UmcConfig>,
    /// Errors counted since load; de stays zero (no deferred-error path on UMC 8.10).
    pub ce: u64,
    pub ue: u64,
    pub de: u64,
    pages: [BadPage; MAX_BAD_PAGES],
    page_count: usize,
    /// Pages past MAX_BAD_PAGES, counted but not kept.
    pub dropped_pages: u64,
    pub threshold: u32,
    pub mode: ThresholdMode,
    pub threshold_reported: bool,
    /// Set when a Halt threshold was passed (con->is_rma).
    pub rma: bool,
    pub queries: u64,
    /// The EEPROM bad-page table, once init and check passed.
    pub eeprom: Option<EepromTable>,
    /// Whether the RAS TA loaded (injection and GFX feature commands need it).
    pub ta_ready: bool,
    /// UMC errors come from the PMFW ECC info table (else the MCA banks), and poison mode.
    pub ecc_table: bool,
    pub poison: bool,
}

impl RasState {
    pub const OFF: RasState = RasState {
        hw_enabled: 0,
        enabled: 0,
        features: 0,
        umc: None,
        ce: 0,
        ue: 0,
        de: 0,
        pages: [NO_PAGE; MAX_BAD_PAGES],
        page_count: 0,
        dropped_pages: 0,
        threshold: 0,
        mode: ThresholdMode::Warn,
        threshold_reported: false,
        rma: false,
        queries: 0,
        eeprom: None,
        ta_ready: false,
        ecc_table: false,
        poison: false,
    };

    /// amdgpu_ras_check_supported and the threshold, for bare metal without XGMI. Works in
    /// place: the page table is 3 KiB, too large to build on a kernel stack and copy in.
    pub fn configure(&mut self, params: &RasParams, inputs: &RasInputs) {
        let hw_enabled = supported_blocks(inputs);
        let enabled = if params.enable == 0 { 0 } else { hw_enabled & params.mask };
        let (threshold, mode) = threshold(params.bad_page_threshold, inputs.vram_bytes);
        let serves_umc = enabled & (1 << BLOCK_UMC) != 0 && inputs.umc.is_some();

        self.hw_enabled = hw_enabled;
        self.enabled = enabled;
        self.features = if serves_umc { 1 << BLOCK_UMC } else { 0 };
        self.umc = if serves_umc { inputs.umc } else { None };
        self.ce = 0;
        self.ue = 0;
        self.de = 0;
        self.page_count = 0;
        self.dropped_pages = 0;
        self.threshold = threshold;
        self.mode = mode;
        self.threshold_reported = false;
        self.rma = false;
        self.queries = 0;
        self.eeprom = None;
        self.ta_ready = false;
        self.ecc_table = serves_umc && smu_ecc_table_supported(inputs.mp1, inputs.pmfw_version);
        self.poison = serves_umc && poison_supported(inputs.df, inputs.df_poison_mode);
    }

    /// True when the SKU has RAS and the parameters leave it on; only then do the files exist.
    pub fn is_enabled(&self) -> bool {
        self.enabled != 0
    }

    /// AMDGPU_INFO_RAS_ENABLED_FEATURES: ras_enabled in the high half and the features in
    /// the low; None (EINVAL) when the RAS context does not exist.
    pub fn info_features(&self) -> Option<u64> {
        self.is_enabled().then_some((self.enabled as u64) << u32::BITS | self.features)
    }

    pub fn bad_pages(&self) -> &[BadPage] {
        &self.pages[..self.page_count]
    }

    /// umc_v8_10_err_cnt_init when UMC RAS is served.
    pub fn init_hardware<H: Hardware + ?Sized>(&self, hw: &mut H) -> Result<()> {
        match &self.umc {
            Some(config) => umc810::err_cnt_init(hw, config),
            None => Ok(()),
        }
    }

    /// Reads and clears the UMC counters and addresses; new UE pages wait for retirement.
    pub fn query<H: Hardware + ?Sized>(&mut self, hw: &mut H) -> Result<QueryOutcome> {
        let Some(config) = self.umc else {
            return Ok(QueryOutcome::default());
        };
        let mut counts = ErrorCounts::default();
        let mut outcome = QueryOutcome::default();

        umc810::query(hw, &config, &mut counts, |record| {
            if self.add_page(&record) {
                outcome.new_pages += 1;
            }
        })?;

        self.ce += counts.ce;
        self.ue += counts.ue;
        outcome.uncorrectable = counts.ue;
        self.queries += 1;
        outcome.threshold_exceeded = self.check_threshold();
        Ok(outcome)
    }

    /// amdgpu_umc_handle_bad_pages on the firmware path: counts and pages from the PMFW
    /// ECC info table the caller fetched (ECC_INFO_TABLE_BYTES).
    pub fn query_ecc_info(&mut self, table: &[u8]) -> Result<QueryOutcome> {
        let Some(config) = self.umc else {
            return Ok(QueryOutcome::default());
        };
        let mut counts = ErrorCounts::default();
        let mut outcome = QueryOutcome::default();

        umc810::ecc_info_query(&config, table, &mut counts, |record| {
            if self.add_page(&record) {
                outcome.new_pages += 1;
            }
        })?;

        self.ce += counts.ce;
        self.ue += counts.ue;
        outcome.uncorrectable = counts.ue;
        self.queries += 1;
        outcome.threshold_exceeded = self.check_threshold();
        Ok(outcome)
    }

    /// amdgpu_ras_add_bad_pages for one record: a page already listed is skipped.
    pub fn add_page(&mut self, record: &ErrorRecord) -> bool {
        if self.mode == ThresholdMode::NoRetirement {
            return false;
        }
        let page = record.physical_address >> GPU_PAGE_SHIFT;
        if self.bad_pages().iter().any(|known| known.page == page) {
            return false;
        }
        if self.page_count == MAX_BAD_PAGES {
            self.dropped_pages += 1;
            return true;
        }

        self.pages[self.page_count] = BadPage {
            page,
            normal_address: record.normal_address,
            channel: record.channel,
            umc: record.umc,
            status: PageStatus::Pending,
            saved: false,
        };
        self.page_count += 1;
        true
    }

    /// amdgpu_ras_load_bad_pages for one EEPROM record: already saved, to be retired.
    pub fn add_saved(&mut self, record: &Record) -> bool {
        let error = umc810::ErrorRecord {
            normal_address: record.offset,
            physical_address: record.page() << GPU_PAGE_SHIFT,
            channel: record.mem_channel as u32,
            umc: record.mcumc_id as u32,
        };
        let added = self.add_page(&error);
        if added && self.page_count > 0 && self.pages[self.page_count - 1].page == record.page() {
            self.pages[self.page_count - 1].saved = true;
        }
        added
    }

    /// amdgpu_reserve_page_direct (ras_ctrl retire_page): the address must lie in VRAM.
    pub fn add_direct(&mut self, address: u64, vram_bytes: u64) -> Result<bool> {
        if address >= vram_bytes {
            return Err(crate::error::Error::InvalidArgument);
        }
        let record = umc810::ErrorRecord { normal_address: address, physical_address: address, channel: 0, umc: 0 };
        Ok(self.add_page(&record))
    }

    /// amdgpu_ras_check_bad_page: EINVAL outside VRAM, true when the page is already bad.
    pub fn is_bad_address(&self, address: u64, vram_bytes: u64) -> Result<bool> {
        if address >= vram_bytes {
            return Err(crate::error::Error::InvalidArgument);
        }
        Ok(self.bad_pages().iter().any(|page| page.page == address >> GPU_PAGE_SHIFT))
    }

    /// amdgpu_ras_is_supported for a block.
    pub fn block_supported(&self, block: u32) -> bool {
        block < BLOCK_COUNT && self.enabled & (1 << block) != 0
    }

    /// __amdgpu_ras_feature_enable: the obj's feature bit.
    pub fn set_feature(&mut self, block: u32, enable: bool) {
        if block >= BLOCK_COUNT {
            return;
        }
        if enable {
            self.features |= 1 << block;
        } else {
            self.features &= !(1 << block);
        }
    }

    /// The threshold as the EEPROM table applies it.
    pub fn eeprom_threshold(&self) -> Threshold {
        Threshold {
            count: self.threshold,
            halts: self.mode == ThresholdMode::Halt,
            disabled: self.mode == ThresholdMode::NoRetirement,
        }
    }

    /// Records for pages not yet in the EEPROM table, stamped now (amdgpu_umc_fill_error_record);
    /// returns how many were written to out. mark_saved confirms them after the append.
    pub fn unsaved_records(&self, out: &mut [Record], now_seconds: u64) -> usize {
        let mut count = 0;
        for (slot, page) in out.iter_mut().zip(self.bad_pages().iter().filter(|page| !page.saved)) {
            *slot = Record {
                err_type: ERR_NON_RECOVERABLE,
                bank: 0,
                ts: now_seconds,
                offset: page.normal_address,
                mem_channel: page.channel as u8,
                mcumc_id: page.umc as u8,
                retired_page: page.page,
            };
            count += 1;
        }
        count
    }

    /// Marks the first count unsaved pages as saved.
    pub fn mark_saved(&mut self, count: usize) {
        for page in self.pages[..self.page_count].iter_mut().filter(|page| !page.saved).take(count) {
            page.saved = true;
        }
    }

    /// After the EEPROM table was reset: every page is saved again with the next error.
    pub fn forget_saved(&mut self) {
        for page in self.pages[..self.page_count].iter_mut() {
            page.saved = false;
        }
    }

    /// True when some page is not in the EEPROM table yet.
    pub fn has_unsaved(&self) -> bool {
        self.bad_pages().iter().any(|page| !page.saved)
    }

    /// Total bad pages, kept or dropped.
    pub fn bad_page_total(&self) -> u64 {
        self.page_count as u64 + self.dropped_pages
    }

    /// True the first time the pages pass the threshold; a Halt threshold sets rma.
    fn check_threshold(&mut self) -> bool {
        if self.threshold_reported || self.mode == ThresholdMode::NoRetirement {
            return false;
        }
        if self.bad_page_total() <= self.threshold as u64 {
            return false;
        }

        self.threshold_reported = true;
        self.rma = self.mode == ThresholdMode::Halt;
        true
    }

    /// Reserves pending pages in VRAM (amdgpu_vram_mgr_reserve_range); retire answers for
    /// one GPU page and is called under the memory lock.
    pub fn retire_pending(&mut self, mut retire: impl FnMut(u64) -> PageStatus) -> u32 {
        let mut reserved = 0;
        for page in self.pages[..self.page_count].iter_mut().filter(|page| page.status == PageStatus::Pending) {
            page.status = retire(page.page);
            reserved += (page.status == PageStatus::Reserved) as u32;
        }
        reserved
    }

    /// True when some page still waits for its buffer to go.
    pub fn has_pending(&self) -> bool {
        self.bad_pages().iter().any(|page| page.status == PageStatus::Pending)
    }
}

/// SUPPORT_ECCTABLE_SMU_13_0_10_VERSION: PMFW that exports TABLE_ECCINFO.
const ECC_TABLE_MP1: (u8, u8, u8) = (13, 0, 10);
const ECC_TABLE_MIN_PMFW: u32 = 0x0050_2200;

/// smu_v13_0_0_check_ecc_table_support: only MP1 13.0.10 with new enough PMFW exports
/// the ECC info table. Navi 31 (MP1 13.0.0) answers EOPNOTSUPP, so upstream, like Slate,
/// reads the UMC MCA banks directly (amdgpu_umc_handle_bad_pages).
pub fn smu_ecc_table_supported(mp1: Option<IpVersion>, pmfw_version: u32) -> bool {
    version_in(mp1, &[ECC_TABLE_MP1]) && pmfw_version >= ECC_TABLE_MIN_PMFW
}

/// The DF versions whose upstream funcs have query_ras_poison_mode (df_v3_6, df_v4_3 and
/// df_v4_6_2, chosen in amdgpu_discovery_set_df_funcs).
const DF_POISON_QUERY_VERSIONS: [(u8, u8, u8); 5] = [(3, 6, 0), (3, 6, 1), (3, 6, 2), (4, 3, 0), (4, 6, 2)];

/// umc_v8_10_query_ras_poison_mode: forced on, as GeccCtrl is not readable from the host.
const UMC_V8_10_POISON_MODE: bool = true;

/// amdgpu_ras_query_poison_mode for a dGPU: poison needs the DF's query and the UMC's to
/// agree. Navi 31's DF 4.2.0 has no DF funcs upstream, so there is no query and poison is
/// off; df_poison_mode is the answer of such a query where one exists.
pub fn poison_supported(df: Option<IpVersion>, df_poison_mode: Option<bool>) -> bool {
    version_in(df, &DF_POISON_QUERY_VERSIONS) && df_poison_mode == Some(true) && UMC_V8_10_POISON_MODE
}

fn version_in(version: Option<IpVersion>, list: &[(u8, u8, u8)]) -> bool {
    version.is_some_and(|version| list.contains(&(version.major, version.minor, version.revision)))
}

/// amdgpu_ras_asic_supported, then amdgpu_ras_query_ras_capablity_from_vbios: memory ECC
/// enables UMC and DF; SRAM ECC the rest, VCN and JPEG only on listed versions, no XGMI.
pub fn supported_blocks(inputs: &RasInputs) -> u32 {
    if !version_in(inputs.mp0, &RAS_MP0_VERSIONS) {
        return 0;
    }

    let mut mask = 0u32;
    let memory = 1 << BLOCK_UMC | 1 << BLOCK_DF;
    let video = 1 << BLOCK_VCN | 1 << BLOCK_JPEG;
    if inputs.ecc.mem_ecc {
        mask |= memory;
    }
    if inputs.ecc.sram_ecc {
        mask |= !memory;
        if version_in(inputs.vcn, &RAS_VCN_VERSIONS) {
            mask |= video;
        } else {
            mask &= !video;
        }
        mask &= !(1 << BLOCK_XGMI_WAFL);
    }

    mask & BLOCK_MASK
}

/// amdgpu_ras_validate_threshold with the in-memory record limit of the EEPROM table.
pub fn threshold(parameter: i32, vram_bytes: u64) -> (u32, ThresholdMode) {
    match parameter {
        THRESHOLD_NO_RETIREMENT => (0, ThresholdMode::NoRetirement),
        THRESHOLD_BY_VRAM => {
            ((vram_bytes / BAD_PAGE_COVER_BYTES).min(MAX_RECORD_COUNT as u64) as u32, ThresholdMode::Warn)
        }
        value if value > 0 => ((value as u32).min(MAX_RECORD_COUNT), ThresholdMode::Halt),
        _ => (
            ((RESERVED_PAGES_BYTES >> THRESHOLD_RESERVED_SHIFT) as u32) << THRESHOLD_RESERVED_SCALE,
            ThresholdMode::Warn,
        ),
    }
}

/// ras/features (amdgpu_ras_sysfs_features_read).
pub fn write_features<W: Write + ?Sized>(out: &mut W, state: &RasState) -> fmt::Result {
    writeln!(out, "feature mask: {:#x}", state.features)
}

/// ras/umc_err_count (amdgpu_ras_sysfs_read for UMC): cumulative ue, ce and de.
pub fn write_umc_err_count<W: Write + ?Sized>(out: &mut W, state: &RasState) -> fmt::Result {
    writeln!(out, "ue: {}", state.ue)?;
    writeln!(out, "ce: {}", state.ce)?;
    writeln!(out, "de: {}", state.de)
}

/// ras/gpu_vram_bad_pages (amdgpu_ras_sysfs_badpages_read): page, size and R, P or F.
pub fn write_bad_pages<W: Write + ?Sized>(out: &mut W, state: &RasState) -> fmt::Result {
    for page in state.bad_pages() {
        writeln!(out, "0x{:08x} : 0x{:08x} : {}", page.page as u32, GPU_PAGE_BYTES, page.status.flag())?;
    }
    Ok(())
}

/// Lines for the debugfs ras report: the SKU decision, counters and threshold.
pub fn write_report<W: Write + ?Sized>(out: &mut W, state: &RasState) -> fmt::Result {
    writeln!(out, "ras_hw_enabled: {:#x}", state.hw_enabled)?;
    writeln!(out, "ras_enabled: {:#x}", state.enabled)?;
    writeln!(out, "features: {:#x}", state.features)?;
    writeln!(out, "umc_errors: ue {} ce {} de {}", state.ue, state.ce, state.de)?;
    writeln!(out, "bad_pages: {} (dropped {})", state.page_count, state.dropped_pages)?;
    writeln!(out, "bad_page_threshold: {} ({:?})", state.threshold, state.mode)?;
    writeln!(out, "ras_ta: {}", if state.ta_ready { "loaded" } else { "not loaded" })?;
    // MP1 13.0.0 exports no ECC info table, so counts and addresses come from the banks.
    writeln!(
        out,
        "umc_error_source: {}, poison mode {}",
        if state.ecc_table { "PMFW ECC info table" } else { "MCA banks (no ECC info table on this PMFW)" },
        if state.poison { "on" } else { "off" }
    )?;
    match &state.eeprom {
        Some(table) => writeln!(
            out,
            "eeprom: {:#x}, {} records, fri {}, header {:#010x}, health {}%",
            table.i2c_address, table.num_recs, table.fri, table.header.header, table.info.health_percent
        )?,
        None => writeln!(out, "eeprom: none")?,
    }
    writeln!(out, "rma: {}", state.rma)
}
