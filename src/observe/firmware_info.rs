//! Module: slate_xtx::observe::firmware_info
//! Purpose: the text of debugfs amdgpu_firmware_info, line for line as upstream prints it.
//! Created: 2026-12-09
//! Ported from: amdgpu_kms.c amdgpu_debugfs_firmware_info_show, Linux 7.4-rc6.
//! Architecture: reads the same DeviceFacts snapshot the INFO ioctl answers FW_VERSION
//! from (uapi::info::firmware_info), so the file and the ioctl never disagree.

use core::fmt::{self, Write};

use crate::uapi::info::{
    firmware_info, DeviceFacts, FW_ASD, FW_DMCU, FW_DMCUB, FW_GFX_CE, FW_GFX_ME, FW_GFX_MEC, FW_GFX_PFP, FW_GFX_RLC,
    FW_GFX_RLCP, FW_GFX_RLCV, FW_GFX_RLC_RESTORE_LIST_CNTL, FW_GFX_RLC_RESTORE_LIST_GPM_MEM,
    FW_GFX_RLC_RESTORE_LIST_SRM_MEM, FW_GMC, FW_IMU, FW_MES, FW_MES_KIQ, FW_MP5, FW_SDMA, FW_SMC, FW_SOS, FW_TA,
    FW_TOC, FW_UVD, FW_VCE, FW_VCN, FW_VPE, TA_ORDER,
};

/// The blocks printed before the TAs, in upstream order (MEC2 and CAP are skipped:
/// GC 11 has no MEC2 firmware and Navi 31 no CAP firmware).
const LEADING: [(&str, u32); 13] = [
    ("VCE", FW_VCE),
    ("UVD", FW_UVD),
    ("MC", FW_GMC),
    ("ME", FW_GFX_ME),
    ("PFP", FW_GFX_PFP),
    ("CE", FW_GFX_CE),
    ("RLC", FW_GFX_RLC),
    ("RLC SRLC", FW_GFX_RLC_RESTORE_LIST_CNTL),
    ("RLC SRLG", FW_GFX_RLC_RESTORE_LIST_GPM_MEM),
    ("RLC SRLS", FW_GFX_RLC_RESTORE_LIST_SRM_MEM),
    ("RLCP", FW_GFX_RLCP),
    ("RLCV", FW_GFX_RLCV),
    ("MEC", FW_GFX_MEC),
];

/// The blocks between IMU and the TAs.
const PSP: [(&str, u32); 3] = [("IMU", FW_IMU), ("SOS", FW_SOS), ("ASD", FW_ASD)];

/// ta_fw_name in TA_ORDER.
const TA_NAMES: [&str; 6] = ["XGMI", "RAS", "HDCP", "DTM", "RAP", "SECUREDISPLAY"];

/// The blocks after SDMA, in upstream order.
const TRAILING: [(&str, u32); 6] = [
    ("VCN", FW_VCN),
    ("DMCU", FW_DMCU),
    ("DMCUB", FW_DMCUB),
    ("TOC", FW_TOC),
    ("MES_KIQ", FW_MES_KIQ),
    ("MES", FW_MES),
];

/// SMC versions are program, major, minor and debug bytes from high to low.
const BYTE_BITS: u32 = 8;
const BYTE_MASK: u32 = 0xff;
const SMC_PROGRAM: u32 = 3;
const SMC_MAJOR: u32 = 2;
const SMC_MINOR: u32 = 1;
const SMC_DEBUG: u32 = 0;

fn line<W: Write + ?Sized>(out: &mut W, facts: &DeviceFacts, name: &str, fw_type: u32, index: u32) -> fmt::Result {
    let (version, feature) = firmware_info(facts, fw_type, index).unwrap_or((0, 0));
    writeln!(out, "{} feature version: {}, firmware version: 0x{:08x}", name, feature, version)
}

fn byte(version: u32, index: u32) -> u32 {
    (version >> (index * BYTE_BITS)) & BYTE_MASK
}

/// The whole file. The VBIOS line carries the part number, as ctx->vbios_pn does.
pub fn write<W: Write + ?Sized>(out: &mut W, facts: &DeviceFacts) -> fmt::Result {
    for (name, fw_type) in LEADING {
        line(out, facts, name, fw_type, 0)?;
    }
    for (name, fw_type) in PSP {
        line(out, facts, name, fw_type, 0)?;
    }

    for (name, index) in TA_NAMES.iter().zip(TA_ORDER) {
        if let Ok((version, feature)) = firmware_info(facts, FW_TA, index) {
            writeln!(out, "TA {} feature version: 0x{:08x}, firmware version: 0x{:08x}", name, feature, version)?;
        }
    }

    let (smc, smc_feature) = firmware_info(facts, FW_SMC, 0).unwrap_or((0, 0));
    writeln!(
        out,
        "SMC feature version: {}, program: {}, firmware version: 0x{:08x} ({}.{}.{})",
        smc_feature,
        byte(smc, SMC_PROGRAM),
        smc,
        byte(smc, SMC_MAJOR),
        byte(smc, SMC_MINOR),
        byte(smc, SMC_DEBUG)
    )?;
    line(out, facts, "MP5", FW_MP5, 0)?;

    for instance in 0..facts.firmware.sdma_instances {
        let (version, feature) = firmware_info(facts, FW_SDMA, instance).unwrap_or((0, 0));
        writeln!(out, "SDMA{} feature version: {}, firmware version: 0x{:08x}", instance, feature, version)?;
    }

    for (name, fw_type) in TRAILING {
        line(out, facts, name, fw_type, 0)?;
    }
    line(out, facts, "VPE", FW_VPE, 0)?;

    let part = &facts.vbios.part_number;
    let length = part.iter().position(|byte| *byte == 0).unwrap_or(part.len());
    let text = core::str::from_utf8(&part[..length]).unwrap_or("");
    writeln!(out, "VBIOS version: {}", text)
}
