//! Module: slate_xtx::ip::psp_report
//! Purpose: the text of the debugfs firmware file: files, ucode table, PSP state, gates.
//! Created: 2026-12-09
//! Ported from: the information upstream spreads over amdgpu_firmware_info (debugfs),
//! amdgpu_ucode_print_*_hdr and the PSP dev_info lines, Linux 7.4-rc6.
//! Architecture: kernel/freestanding.rs formats this into the buffer the bridge's
//! firmware show callback passes; the C side only copies the bytes to the seq_file.
//! Reads only state ip::psp13 already holds; never touches hardware.

use core::fmt::{self, Write};

use super::psp13::{Psp13, StageResult, TaKind, TA_COUNT};
use crate::firmware::catalog::loaded_blobs;
use crate::firmware::gates::{self, GateInputs};

const TA_NAMES: [(TaKind, &str); TA_COUNT] = [
    (TaKind::Asd, "asd"),
    (TaKind::Hdcp, "hdcp"),
    (TaKind::Dtm, "dtm"),
    (TaKind::Rap, "rap"),
    (TaKind::SecureDisplay, "securedisplay"),
    (TaKind::Ras, "ras"),
];

fn stage_text(result: StageResult) -> &'static str {
    match result {
        StageResult::Absent => "absent",
        StageResult::NoLoader => "no loader",
        StageResult::Skipped => "skipped (sOS alive)",
        StageResult::Loaded => "loaded",
    }
}

/// Writes the whole report; mes_sched_version is what MES reported, once it runs.
pub fn write_report<W: Write + ?Sized>(out: &mut W, psp: &Psp13, mes_sched_version: Option<u32>) -> fmt::Result {
    let firmware = &psp.firmware;
    let versions = &firmware.versions;

    for (_, blob) in loaded_blobs(firmware) {
        writeln!(
            out,
            "file {} {} bytes crc32 field {}",
            blob.name,
            blob.image.size(),
            if blob.crc_matches { "matches" } else { "not a payload crc" }
        )?;
    }

    writeln!(
        out,
        "versions sos {:#x} pfp {} me {} mec {} rlc {} imu {:#x} mes {} mes_kiq {} sdma {} smc {:#x} vcn {:#x} \
         dmcub {:#x} rs64 {}",
        versions.sos,
        versions.pfp,
        versions.me,
        versions.mec,
        versions.rlc,
        versions.imu,
        versions.mes,
        versions.mes_kiq,
        versions.sdma,
        versions.smc,
        versions.vcn,
        versions.dmcub,
        versions.rs64
    )?;

    for (id, entry, offset) in firmware.ucode.layout() {
        let loaded = psp.loaded[id as usize];

        write!(out, "ucode {} {} bytes at {:#x} of the firmware buffer", id.name(), entry.section.size, offset)?;

        match loaded {
            Some(loaded) => writeln!(out, ", loaded at TMR {:#x} status {:#x}", loaded.tmr_address, loaded.status)?,
            None => writeln!(out, ", not loaded")?,
        }
    }

    for (stage, result) in psp.stage_results() {
        writeln!(out, "bootloader {:?}: {}", stage, stage_text(result))?;
    }

    writeln!(out, "sos version {:#x}", psp.sos_version)?;

    match psp.tmr {
        Some((offset, size)) => writeln!(out, "tmr {:#x} bytes at VRAM {:#x}", size, offset)?,
        None => writeln!(out, "tmr not reserved")?,
    }

    for (kind, name) in TA_NAMES {
        let session = psp.ta[kind as usize];
        writeln!(
            out,
            "ta {} initialized {} session {:#x} status {:#x}{}",
            name,
            session.initialized,
            session.session_id,
            session.resp_status,
            if session.disabled { " (disabled after failure)" } else { "" }
        )?;
    }

    writeln!(
        out,
        "runtime db present {} boot_cfg {:?} scpm {:?}; dram training runs {}",
        psp.runtime_db.present, psp.runtime_db.boot_cfg_bitmask, psp.runtime_db.scpm_status, psp.training.count
    )?;

    if let Some(failure) = psp.failure {
        writeln!(out, "last failure {:?}", failure)?;
    }

    gates::report(out, &GateInputs { files: *versions, mes_sched_version })
}
