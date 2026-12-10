//! Module: slate_xtx::firmware::ucode
//! Purpose: the ucode identifiers, their PSP firmware types and the one ucode table.
//! Created: 2026-12-09
//! Ported from: amdgpu_ucode.h enum AMDGPU_UCODE_ID, amdgpu_ucode.c amdgpu_ucode_name,
//! amdgpu_ucode_init_bo and amdgpu_ucode_init_single_fw (PSP load type), amdgpu_psp.c
//! amdgpu_psp_get_fw_type and psp_gfx_if.h enum psp_gfx_fw_type, Linux 7.4-rc6.
//! Architecture: firmware::catalog fills the table from the blobs it validated; ip::psp13
//! walks it in identifier order to stage each ucode in the firmware buffer and load it.
//! The identifier order is the PSP load order, exactly as upstream iterates it.

use super::header::Section;

/// AMDGPU_UCODE_ID in upstream order; the discriminant is the upstream value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum UcodeId {
    Cap = 0,
    Mp5,
    Sdma0,
    Sdma1,
    Sdma2,
    Sdma3,
    Sdma4,
    Sdma5,
    Sdma6,
    Sdma7,
    SdmaUcodeTh0,
    SdmaUcodeTh1,
    SdmaRs64,
    CpCe,
    CpPfp,
    CpMe,
    CpRs64Pfp,
    CpRs64Me,
    CpRs64Mec,
    CpRs64PfpP0Stack,
    CpRs64PfpP1Stack,
    CpRs64MeP0Stack,
    CpRs64MeP1Stack,
    CpRs64MecP0Stack,
    CpRs64MecP1Stack,
    CpRs64MecP2Stack,
    CpRs64MecP3Stack,
    CpRs64MecP4Stack,
    CpRs64MecP5Stack,
    CpRs64MecP6Stack,
    CpRs64MecP7Stack,
    CpMec1,
    CpMec1Jt,
    CpMec2,
    CpMec2Jt,
    CpMes,
    CpMesData,
    CpMes1,
    CpMes1Data,
    ImuI,
    ImuD,
    GlobalTapDelays,
    Se0TapDelays,
    Se1TapDelays,
    Se2TapDelays,
    Se3TapDelays,
    RlcRestoreListCntl,
    RlcRestoreListGpmMem,
    RlcRestoreListSrmMem,
    RlcIram,
    RlcDram,
    RlcIram1,
    RlcDram1,
    RlcP,
    RlcV,
    RlcG,
    Storage,
    Smc,
    Pptable,
    Uvd,
    Uvd1,
    Vce,
    Vcn,
    Vcn1,
    DmcuEram,
    DmcuIntv,
    Vcn0Ram,
    Vcn1Ram,
    Dmcub,
    VpeCtx,
    VpeCtl,
    Vpe,
    UmschMmUcode,
    UmschMmData,
    UmschMmCmdBuffer,
    P2sTable,
    JpegRam,
    Isp,
}

/// AMDGPU_UCODE_ID_MAXIMUM: the number of identifiers.
pub const UCODE_ID_COUNT: usize = UcodeId::Isp as usize + 1;

/// Every identifier in upstream order, which is also the PSP load order.
pub const UCODE_IDS: [UcodeId; UCODE_ID_COUNT] = {
    use UcodeId::*;

    [
        Cap,
        Mp5,
        Sdma0,
        Sdma1,
        Sdma2,
        Sdma3,
        Sdma4,
        Sdma5,
        Sdma6,
        Sdma7,
        SdmaUcodeTh0,
        SdmaUcodeTh1,
        SdmaRs64,
        CpCe,
        CpPfp,
        CpMe,
        CpRs64Pfp,
        CpRs64Me,
        CpRs64Mec,
        CpRs64PfpP0Stack,
        CpRs64PfpP1Stack,
        CpRs64MeP0Stack,
        CpRs64MeP1Stack,
        CpRs64MecP0Stack,
        CpRs64MecP1Stack,
        CpRs64MecP2Stack,
        CpRs64MecP3Stack,
        CpRs64MecP4Stack,
        CpRs64MecP5Stack,
        CpRs64MecP6Stack,
        CpRs64MecP7Stack,
        CpMec1,
        CpMec1Jt,
        CpMec2,
        CpMec2Jt,
        CpMes,
        CpMesData,
        CpMes1,
        CpMes1Data,
        ImuI,
        ImuD,
        GlobalTapDelays,
        Se0TapDelays,
        Se1TapDelays,
        Se2TapDelays,
        Se3TapDelays,
        RlcRestoreListCntl,
        RlcRestoreListGpmMem,
        RlcRestoreListSrmMem,
        RlcIram,
        RlcDram,
        RlcIram1,
        RlcDram1,
        RlcP,
        RlcV,
        RlcG,
        Storage,
        Smc,
        Pptable,
        Uvd,
        Uvd1,
        Vce,
        Vcn,
        Vcn1,
        DmcuEram,
        DmcuIntv,
        Vcn0Ram,
        Vcn1Ram,
        Dmcub,
        VpeCtx,
        VpeCtl,
        Vpe,
        UmschMmUcode,
        UmschMmData,
        UmschMmCmdBuffer,
        P2sTable,
        JpegRam,
        Isp,
    ]
};

/// enum psp_gfx_fw_type values used by Navi 31 and the ids upstream maps.
pub mod fw_type {
    pub const CP_ME: u32 = 1;
    pub const CP_PFP: u32 = 2;
    pub const CP_CE: u32 = 3;
    pub const CP_MEC: u32 = 4;
    pub const CP_MEC_ME1: u32 = 5;
    pub const CP_MEC_ME2: u32 = 6;
    pub const RLC_V: u32 = 7;
    pub const RLC_G: u32 = 8;
    pub const SDMA0: u32 = 9;
    pub const SDMA1: u32 = 10;
    pub const DMCU_ERAM: u32 = 11;
    pub const DMCU_ISR: u32 = 12;
    pub const VCN: u32 = 13;
    pub const UVD: u32 = 14;
    pub const VCE: u32 = 15;
    pub const ISP: u32 = 16;
    pub const SMU: u32 = 18;
    pub const RLC_RESTORE_LIST_GPM_MEM: u32 = 20;
    pub const RLC_RESTORE_LIST_SRM_MEM: u32 = 21;
    pub const RLC_RESTORE_LIST_SRM_CNTL: u32 = 22;
    pub const UVD1: u32 = 23;
    pub const RLC_P: u32 = 25;
    pub const RLC_IRAM: u32 = 26;
    pub const GLOBAL_TAP_DELAYS: u32 = 27;
    pub const SE0_TAP_DELAYS: u32 = 28;
    pub const SE1_TAP_DELAYS: u32 = 29;
    pub const CP_MES: u32 = 33;
    pub const MES_STACK: u32 = 34;
    pub const RLC_DRAM_BOOT: u32 = 48;
    pub const VCN0_RAM: u32 = 49;
    pub const VCN1_RAM: u32 = 50;
    pub const DMUB: u32 = 51;
    pub const SDMA2: u32 = 52;
    pub const SDMA3: u32 = 53;
    pub const SDMA4: u32 = 54;
    pub const SDMA5: u32 = 55;
    pub const SDMA6: u32 = 56;
    pub const SDMA7: u32 = 57;
    pub const VCN1: u32 = 58;
    pub const CAP: u32 = 62;
    pub const SE2_TAP_DELAYS: u32 = 65;
    pub const SE3_TAP_DELAYS: u32 = 66;
    pub const REG_LIST: u32 = 67;
    pub const IMU_I: u32 = 68;
    pub const IMU_D: u32 = 69;
    pub const SDMA_UCODE_TH0: u32 = 71;
    pub const SDMA_UCODE_TH1: u32 = 72;
    pub const PPTABLE: u32 = 73;
    pub const CP_MES_KIQ: u32 = 81;
    pub const MES_KIQ_STACK: u32 = 82;
    pub const UMSCH_DATA: u32 = 83;
    pub const UMSCH_UCODE: u32 = 84;
    pub const UMSCH_CMD_BUFFER: u32 = 85;
    pub const RS64_PFP: u32 = 87;
    pub const RS64_ME: u32 = 88;
    pub const RS64_MEC: u32 = 89;
    pub const RS64_PFP_P0_STACK: u32 = 90;
    pub const RS64_PFP_P1_STACK: u32 = 91;
    pub const RS64_ME_P0_STACK: u32 = 92;
    pub const RS64_ME_P1_STACK: u32 = 93;
    pub const RS64_MEC_P0_STACK: u32 = 94;
    pub const RS64_MEC_P1_STACK: u32 = 95;
    pub const RS64_MEC_P2_STACK: u32 = 96;
    pub const RS64_MEC_P3_STACK: u32 = 97;
    pub const RLX6_UCODE_CORE1: u32 = 98;
    pub const RLX6_DRAM_BOOT_CORE1: u32 = 99;
    pub const VPEC_FW1: u32 = 100;
    pub const VPEC_FW2: u32 = 101;
    pub const VPE: u32 = 102;
    pub const JPEG_RAM: u32 = 128;
    pub const P2S_TABLE: u32 = 129;
    pub const RS64_MEC_P4_STACK: u32 = 133;
    pub const RS64_MEC_P5_STACK: u32 = 134;
    pub const RS64_MEC_P6_STACK: u32 = 135;
    pub const RS64_MEC_P7_STACK: u32 = 136;
    pub const MP5: u32 = 158;
}

impl UcodeId {
    /// The name amdgpu_ucode_name prints for this identifier.
    pub const fn name(self) -> &'static str {
        use UcodeId::*;

        match self {
            Cap => "CAP",
            Mp5 => "MP5",
            Sdma0 => "SDMA0",
            Sdma1 => "SDMA1",
            Sdma2 => "SDMA2",
            Sdma3 => "SDMA3",
            Sdma4 => "SDMA4",
            Sdma5 => "SDMA5",
            Sdma6 => "SDMA6",
            Sdma7 => "SDMA7",
            SdmaUcodeTh0 => "SDMA_CTX",
            SdmaUcodeTh1 => "SDMA_CTL",
            SdmaRs64 => "RS64_SDMA",
            CpCe => "CP_CE",
            CpPfp => "CP_PFP",
            CpMe => "CP_ME",
            CpRs64Pfp => "RS64_PFP",
            CpRs64Me => "RS64_ME",
            CpRs64Mec => "RS64_MEC",
            CpRs64PfpP0Stack => "RS64_PFP_P0_STACK",
            CpRs64PfpP1Stack => "RS64_PFP_P1_STACK",
            CpRs64MeP0Stack => "RS64_ME_P0_STACK",
            CpRs64MeP1Stack => "RS64_ME_P1_STACK",
            CpRs64MecP0Stack => "RS64_MEC_P0_STACK",
            CpRs64MecP1Stack => "RS64_MEC_P1_STACK",
            CpRs64MecP2Stack => "RS64_MEC_P2_STACK",
            CpRs64MecP3Stack => "RS64_MEC_P3_STACK",
            CpRs64MecP4Stack => "RS64_MEC_P4_STACK",
            CpRs64MecP5Stack => "RS64_MEC_P5_STACK",
            CpRs64MecP6Stack => "RS64_MEC_P6_STACK",
            CpRs64MecP7Stack => "RS64_MEC_P7_STACK",
            CpMec1 => "CP_MEC1",
            CpMec1Jt => "CP_MEC1_JT",
            CpMec2 => "CP_MEC2",
            CpMec2Jt => "CP_MEC2_JT",
            CpMes => "CP_MES",
            CpMesData => "CP_MES_DATA",
            CpMes1 => "CP_MES_KIQ",
            CpMes1Data => "CP_MES_KIQ_DATA",
            ImuI => "IMU_I",
            ImuD => "IMU_D",
            GlobalTapDelays => "GLOBAL_TAP_DELAYS",
            Se0TapDelays => "SE0_TAP_DELAYS",
            Se1TapDelays => "SE1_TAP_DELAYS",
            Se2TapDelays => "SE2_TAP_DELAYS",
            Se3TapDelays => "SE3_TAP_DELAYS",
            RlcRestoreListCntl => "RLC_RESTORE_LIST_CNTL",
            RlcRestoreListGpmMem => "RLC_RESTORE_LIST_GPM_MEM",
            RlcRestoreListSrmMem => "RLC_RESTORE_LIST_SRM_MEM",
            RlcIram => "RLC_IRAM",
            RlcDram => "RLC_DRAM",
            RlcIram1 => "RLC_IRAM_1",
            RlcDram1 => "RLC_DRAM_1",
            RlcP => "RLC_P",
            RlcV => "RLC_V",
            RlcG => "RLC_G",
            Storage => "STORAGE",
            Smc => "SMC",
            Pptable => "PPTABLE",
            Uvd => "UVD",
            Uvd1 => "UVD1",
            Vce => "VCE",
            Vcn => "VCN",
            Vcn1 => "VCN1",
            DmcuEram => "DMCU_ERAM",
            DmcuIntv => "DMCU_INTV",
            Vcn0Ram => "VCN0_RAM",
            Vcn1Ram => "VCN1_RAM",
            Dmcub => "DMCUB",
            VpeCtx => "VPE_CTX",
            VpeCtl => "VPE_CTL",
            Vpe => "VPE",
            UmschMmUcode => "UMSCH_MM_UCODE",
            UmschMmData => "UMSCH_MM_DATA",
            UmschMmCmdBuffer => "UMSCH_MM_CMD_BUFFER",
            P2sTable => "P2STABLE",
            JpegRam => "JPEG",
            Isp => "ISP",
        }
    }

    /// The PSP firmware type (amdgpu_psp_get_fw_type); None where upstream returns EINVAL.
    pub const fn psp_fw_type(self) -> Option<u32> {
        use fw_type as t;
        use UcodeId::*;

        let value = match self {
            Cap => t::CAP,
            Sdma0 => t::SDMA0,
            Sdma1 => t::SDMA1,
            Sdma2 => t::SDMA2,
            Sdma3 => t::SDMA3,
            Sdma4 => t::SDMA4,
            Sdma5 => t::SDMA5,
            Sdma6 => t::SDMA6,
            Sdma7 => t::SDMA7,
            CpMes => t::CP_MES,
            CpMesData => t::MES_STACK,
            CpMes1 => t::CP_MES_KIQ,
            CpMes1Data => t::MES_KIQ_STACK,
            CpCe => t::CP_CE,
            CpPfp => t::CP_PFP,
            CpMe => t::CP_ME,
            CpMec1 | CpMec2 => t::CP_MEC,
            CpMec1Jt => t::CP_MEC_ME1,
            CpMec2Jt => t::CP_MEC_ME2,
            RlcP => t::RLC_P,
            RlcV => t::RLC_V,
            RlcG => t::RLC_G,
            RlcRestoreListCntl => t::RLC_RESTORE_LIST_SRM_CNTL,
            RlcRestoreListGpmMem => t::RLC_RESTORE_LIST_GPM_MEM,
            RlcRestoreListSrmMem => t::RLC_RESTORE_LIST_SRM_MEM,
            RlcIram => t::RLC_IRAM,
            RlcDram => t::RLC_DRAM_BOOT,
            RlcIram1 => t::RLX6_UCODE_CORE1,
            RlcDram1 => t::RLX6_DRAM_BOOT_CORE1,
            GlobalTapDelays => t::GLOBAL_TAP_DELAYS,
            Se0TapDelays => t::SE0_TAP_DELAYS,
            Se1TapDelays => t::SE1_TAP_DELAYS,
            Se2TapDelays => t::SE2_TAP_DELAYS,
            Se3TapDelays => t::SE3_TAP_DELAYS,
            Smc => t::SMU,
            Pptable => t::PPTABLE,
            Uvd => t::UVD,
            Uvd1 => t::UVD1,
            Vce => t::VCE,
            Vcn => t::VCN,
            Vcn1 => t::VCN1,
            DmcuEram => t::DMCU_ERAM,
            DmcuIntv => t::DMCU_ISR,
            Vcn0Ram => t::VCN0_RAM,
            Vcn1Ram => t::VCN1_RAM,
            Dmcub => t::DMUB,
            SdmaUcodeTh0 | SdmaRs64 => t::SDMA_UCODE_TH0,
            SdmaUcodeTh1 => t::SDMA_UCODE_TH1,
            ImuI => t::IMU_I,
            ImuD => t::IMU_D,
            CpRs64Pfp => t::RS64_PFP,
            CpRs64Me => t::RS64_ME,
            CpRs64Mec => t::RS64_MEC,
            CpRs64PfpP0Stack => t::RS64_PFP_P0_STACK,
            CpRs64PfpP1Stack => t::RS64_PFP_P1_STACK,
            CpRs64MeP0Stack => t::RS64_ME_P0_STACK,
            CpRs64MeP1Stack => t::RS64_ME_P1_STACK,
            CpRs64MecP0Stack => t::RS64_MEC_P0_STACK,
            CpRs64MecP1Stack => t::RS64_MEC_P1_STACK,
            CpRs64MecP2Stack => t::RS64_MEC_P2_STACK,
            CpRs64MecP3Stack => t::RS64_MEC_P3_STACK,
            CpRs64MecP4Stack => t::RS64_MEC_P4_STACK,
            CpRs64MecP5Stack => t::RS64_MEC_P5_STACK,
            CpRs64MecP6Stack => t::RS64_MEC_P6_STACK,
            CpRs64MecP7Stack => t::RS64_MEC_P7_STACK,
            VpeCtx => t::VPEC_FW1,
            VpeCtl => t::VPEC_FW2,
            Vpe => t::VPE,
            UmschMmUcode => t::UMSCH_UCODE,
            UmschMmData => t::UMSCH_DATA,
            UmschMmCmdBuffer => t::UMSCH_CMD_BUFFER,
            P2sTable => t::P2S_TABLE,
            JpegRam => t::JPEG_RAM,
            Isp => t::ISP,
            Mp5 => t::MP5,
            Storage => return None,
        };

        Some(value)
    }
}

/// The firmware files Navi 31 uses; a ucode names the blob its bytes come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum BlobId {
    PspSos = 0,
    PspTa,
    Pfp,
    Me,
    Mec,
    Rlc,
    Imu,
    MesSched,
    MesKiq,
    Sdma,
    Smc,
    Vcn,
    Dmcub,
}

/// Number of blobs; sizes the per-device image table.
pub const BLOB_COUNT: usize = BlobId::Dmcub as usize + 1;

/// Every blob in request order.
pub const BLOB_IDS: [BlobId; BLOB_COUNT] = [
    BlobId::PspSos,
    BlobId::PspTa,
    BlobId::Pfp,
    BlobId::Me,
    BlobId::Mec,
    BlobId::Rlc,
    BlobId::Imu,
    BlobId::MesSched,
    BlobId::MesKiq,
    BlobId::Sdma,
    BlobId::Smc,
    BlobId::Vcn,
    BlobId::Dmcub,
];

/// One ucode: which blob holds it and where (amdgpu_ucode_init_single_fw's source).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UcodeEntry {
    pub blob: BlobId,
    pub section: Section,
}

/// GPU page size; each ucode starts on its own page of the firmware buffer.
pub const UCODE_ALIGN: u64 = 4096;

/// adev->firmware.ucode: one optional entry per identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UcodeTable {
    entries: [Option<UcodeEntry>; UCODE_ID_COUNT],
}

impl UcodeTable {
    /// An empty table, usable in a static.
    pub const EMPTY: UcodeTable = UcodeTable { entries: [None; UCODE_ID_COUNT] };

    /// Registers a ucode; zero-sized sections are skipped, as fw_load_skip_check does.
    pub fn set(&mut self, id: UcodeId, blob: BlobId, section: Section) {
        self.entries[id as usize] = if section.is_present() { Some(UcodeEntry { blob, section }) } else { None };
    }

    /// The entry for an identifier, if registered.
    pub fn get(&self, id: UcodeId) -> Option<UcodeEntry> {
        self.entries[id as usize]
    }

    /// Forgets every entry, in place.
    pub fn clear(&mut self) {
        self.entries.fill(None);
    }

    /// Registered entries in identifier order with their offset in the firmware buffer,
    /// as amdgpu_ucode_init_bo lays them out.
    pub fn layout(&self) -> impl Iterator<Item = (UcodeId, UcodeEntry, u64)> + '_ {
        let mut offset = 0;

        UCODE_IDS.iter().filter_map(move |id| {
            let entry = self.entries[*id as usize]?;
            let at = offset;
            offset += (entry.section.size as u64).next_multiple_of(UCODE_ALIGN);

            Some((*id, entry, at))
        })
    }

    /// adev->firmware.fw_size: every ucode rounded up to a page.
    pub fn buffer_size(&self) -> u64 {
        self.entries.iter().flatten().map(|entry| (entry.section.size as u64).next_multiple_of(UCODE_ALIGN)).sum()
    }
}
