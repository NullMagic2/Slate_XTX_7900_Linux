//! Module: slate_xtx::display::edid
//! Purpose: the EDID facts the display decides with that DRM did not parse on every
//! supported kernel: the HDMI Forum gaming VRR range (HF-VSDB or HF-SCDB) and the AMD
//! vendor block with the FreeSync range (FreeSync over HDMI).
//! Created: 2026-12-09
//! Ported from: drm_edid.c drm_parse_hdmi_gaming_info, drm_parse_amd_vsdb and the CTA
//! data block walk, Linux 7.4-rc6 (older kernels parse neither vrr_cap nor amd_vsdb).
//! Architecture: kernel/dm hands the sink's raw EDID through kernel/display.rs after
//! detection; the range feeds the VRR rule (vrr.rs) and the VTEM packet choice.

/// EDID block size and the CTA-861 extension tag.
const BLOCK: usize = 128;
const CTA_EXTENSION: u8 = 0x02;

/// CTA data block tags and the HDMI Forum identifiers.
const TAG_VENDOR: u8 = 3;
const TAG_EXTENDED: u8 = 7;
const EXT_TAG_HF_SCDB: u8 = 0x79;
const HDMI_FORUM_OUI: [u8; 3] = [0xd8, 0x5d, 0xc4];

/// HF-VSDB byte 9 holds VRRmin (6 bits) and VRRmax's top 2 bits; byte 10 the rest.
const VRR_BYTE: usize = 9;
const VRR_MIN_MASK: u8 = 0x3f;
const VRR_MAX_UPPER_MASK: u8 = 0xc0;

/// drm_parse_hdmi_gaming_info's validity rules, in Hz.
const VRR_MIN_LIMIT_HZ: u32 = 48;
const VRR_MAX_FLOOR_HZ: u32 = 100;

/// The HDMI gaming VRR range a sink declares; max_hz is 0 when it gives none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HdmiVrr {
    pub min_hz: u32,
    pub max_hz: u32,
}

/// Calls found with each CTA data block (tag, then the block with its header byte) of
/// every CTA extension until it answers.
fn find_cta_block<T>(edid: &[u8], mut found: impl FnMut(u8, &[u8]) -> Option<T>) -> Option<T> {
    let extensions = *edid.get(126)? as usize;

    for index in 1..=extensions {
        let Some(block) = edid.get(index * BLOCK..(index + 1) * BLOCK) else {
            break;
        };

        if block[0] != CTA_EXTENSION {
            continue;
        }

        let end = (block[2] as usize).min(BLOCK);
        let mut offset = 4;

        while offset < end {
            let header = block[offset];
            let length = (header & 0x1f) as usize;
            let Some(data) = block.get(offset..offset + 1 + length) else {
                break;
            };

            if let Some(value) = found(header >> 5, data) {
                return Some(value);
            }

            offset += 1 + length;
        }
    }

    None
}

/// The HDMI Forum VRR range of an EDID, or None when the sink has none or it is invalid.
/// The first HDMI Forum block long enough to carry the range decides, as in DRM.
pub fn hdmi_vrr(edid: &[u8]) -> Option<HdmiVrr> {
    find_cta_block(edid, |tag, data| {
        let length = data.len() - 1;
        let forum = match tag {
            TAG_VENDOR => data.get(1..4) == Some(&HDMI_FORUM_OUI[..]),
            TAG_EXTENDED => data.get(1) == Some(&EXT_TAG_HF_SCDB),
            _ => false,
        };

        (forum && length >= VRR_BYTE).then(|| gaming_range(data, length))
    })
    .flatten()
}

/// The AMD vendor block's IEEE OUI (0x00001A, little endian) and its payload bounds.
const AMD_OUI: [u8; 3] = [0x1a, 0x00, 0x00];
const AMD_VSDB_MIN_PAYLOAD: usize = 8;
const AMD_VSDB_MAX_PAYLOAD: usize = 21;
/// Shortest payload of versions 1, 2 and 3 (and later, parsed as 3).
const AMD_VSDB_VERSION_PAYLOAD: [usize; 4] = [0, 8, 13, 15];
/// Payload offsets: version, feature bits (bit 0: FreeSync), range, MCCS VCP code, and
/// version 3's wider maximum (bytes 13 and 14, with two more bits in byte 20).
const AMD_VERSION: usize = 3;
const AMD_FEATURES: usize = 4;
const AMD_MIN_HZ: usize = 5;
const AMD_MAX_HZ: usize = 6;
const AMD_VCP_CODE: usize = 7;
const AMD_MAX_EXT_LOW: usize = 13;
const AMD_MAX_EXT_HIGH: usize = 14;
const AMD_MAX_EXT2: usize = 20;

/// What the AMD vendor block declares (drm_display_info.amd_vsdb).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AmdVsdb {
    pub version: u8,
    pub freesync: bool,
    pub min_hz: u32,
    pub max_hz: u32,
    pub vcp_code: u8,
}

/// drm_parse_amd_vsdb: the AMD vendor block of an EDID, or None when there is none or
/// it is too short for its version.
pub fn amd_vsdb(edid: &[u8]) -> Option<AmdVsdb> {
    find_cta_block(edid, |tag, data| {
        let payload = &data[1..];

        (tag == TAG_VENDOR
            && payload.get(..3) == Some(&AMD_OUI[..])
            && (AMD_VSDB_MIN_PAYLOAD..=AMD_VSDB_MAX_PAYLOAD).contains(&payload.len()))
        .then(|| amd_payload(payload))
    })
    .flatten()
}

fn amd_payload(payload: &[u8]) -> Option<AmdVsdb> {
    let version = payload[AMD_VERSION];
    let needed = AMD_VSDB_VERSION_PAYLOAD[(version as usize).min(3)];

    if version == 0 || payload.len() < needed {
        return None;
    }

    let mut max_hz = payload[AMD_MAX_HZ] as u32;

    if version >= 3 {
        max_hz = payload[AMD_MAX_EXT_LOW] as u32 | ((payload[AMD_MAX_EXT_HIGH] & 0x3) as u32) << 8;

        if payload.len() > AMD_MAX_EXT2 {
            max_hz |= ((payload[AMD_MAX_EXT2] & 0x3) as u32) << 10;
        }
    }

    Some(AmdVsdb {
        version,
        freesync: payload[AMD_FEATURES] & 0x1 != 0,
        min_hz: payload[AMD_MIN_HZ] as u32,
        max_hz,
        vcp_code: payload[AMD_VCP_CODE],
    })
}

fn gaming_range(data: &[u8], length: usize) -> Option<HdmiVrr> {
    let min_hz = (data[VRR_BYTE] & VRR_MIN_MASK) as u32;
    let max_hz = if length > VRR_BYTE {
        ((data[VRR_BYTE] & VRR_MAX_UPPER_MASK) as u32) << 2 | data[VRR_BYTE + 1] as u32
    } else {
        0
    };
    let supported = min_hz > 0 && min_hz <= VRR_MIN_LIMIT_HZ && (max_hz == 0 || max_hz >= VRR_MAX_FLOOR_HZ);

    supported.then_some(HdmiVrr { min_hz, max_hz })
}
