//! Module: slate_xtx::device::ownership
//! Purpose: decide whether to claim a device from its PCI id and discovered IP map.
//! Created: 2026-12-09
//! Ported from: amdgpu_discovery.c amdgpu_discovery_set_ip_blocks (Navi 31 cases), Linux 7.4-rc6.
//! Architecture: device::probe asks for a decision after discovery::parse has built
//! an IpMap. This is the single place the Navi 31 hardware requirement is written;
//! a missing map, a corrupt table or any other IP set refuses the device.

use super::discovery::{
    DiscoveryError, IpMap, IpVersion, DMU_HWID, GC_HWID, MP0_HWID, MP1_HWID, SDMA0_HWID, SDMA1_HWID, VCN_HWID,
};
use super::discovery_read::ReadError;
use super::identity::PciIdentity;

/// Instance 0 of a block must report exactly this version. Further instances must
/// share major and minor: the reference card reports VCN 4.0.0 and 4.0.1.
#[derive(Clone, Copy, Debug)]
pub struct IpRequirement {
    pub hw_id: u16,
    pub version: IpVersion,
}

const fn requirement(hw_id: u16, major: u8, minor: u8) -> IpRequirement {
    IpRequirement { hw_id, version: IpVersion { major, minor, revision: 0 } }
}

/// GC 11.0.0, both SDMA 6.0.0 engines, PSP and SMU 13.0.0, DCN 3.2.0, VCN 4.0.0.
pub const NAVI31_IP_SET: [IpRequirement; 7] = [
    requirement(GC_HWID, 11, 0),
    requirement(SDMA0_HWID, 6, 0),
    requirement(SDMA1_HWID, 6, 0),
    requirement(MP0_HWID, 13, 0),
    requirement(MP1_HWID, 13, 0),
    requirement(DMU_HWID, 3, 2),
    requirement(VCN_HWID, 4, 0),
];

/// Instance number every required block must report unharvested.
pub const PRIMARY_INSTANCE: u8 = 0;

/// Why a device was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// The PCI id is not the Navi 31 device.
    ForeignPciId,
    /// No discovery table was supplied.
    DiscoveryUnavailable,
    /// The discovery table could not be copied from VRAM.
    DiscoveryUnreadable(ReadError),
    /// The discovery table was read but failed validation.
    InvalidDiscovery(DiscoveryError),
    /// A required block, or its instance 0, is missing or harvested.
    MissingIp(u16),
    /// A block instance reports a version other than the Navi 31 one.
    WrongVersion(u16, u8, IpVersion),
}

/// The ownership decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Claim {
    Accept,
    Refuse(Refusal),
}

fn check_requirement(map: &IpMap, required: &IpRequirement) -> Result<(), Refusal> {
    let primary = match map.find(required.hw_id, PRIMARY_INSTANCE) {
        Some(entry) if !entry.harvested => entry,
        _ => return Err(Refusal::MissingIp(required.hw_id)),
    };

    if primary.version != required.version {
        return Err(Refusal::WrongVersion(required.hw_id, PRIMARY_INSTANCE, primary.version));
    }

    let others = map.entries().iter().filter(|entry| entry.hw_id == required.hw_id && !entry.harvested);

    for entry in others {
        if entry.version.major != required.version.major || entry.version.minor != required.version.minor {
            return Err(Refusal::WrongVersion(required.hw_id, entry.instance, entry.version));
        }
    }

    Ok(())
}

/// Checks a discovered map against NAVI31_IP_SET; blocks outside the set are ignored.
pub fn check_ip_map(map: &IpMap) -> Claim {
    for required in NAVI31_IP_SET.iter() {
        if let Err(refusal) = check_requirement(map, required) {
            return Claim::Refuse(refusal);
        }
    }

    Claim::Accept
}

/// Decides whether to claim the device; an absent map always refuses.
pub fn decide_claim(identity: &PciIdentity, map: Option<&IpMap>) -> Claim {
    if !identity.is_navi31() {
        return Claim::Refuse(Refusal::ForeignPciId);
    }

    match map {
        Some(map) => check_ip_map(map),
        None => Claim::Refuse(Refusal::DiscoveryUnavailable),
    }
}
