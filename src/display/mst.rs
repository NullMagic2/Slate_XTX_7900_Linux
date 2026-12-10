//! Module: slate_xtx::display::mst
//! Purpose: the DisplayPort MST bandwidth rules (DP03, DP02): PBN for a mode, the PBN
//! divisor of a link, time slots, and the DSC fairness that shares one MST link's
//! slots between its streams.
//! Created: 2026-12-09
//! Ported from: amdgpu_dm_mst_types.c (dm_mst_get_pbn_divider, kbps_to_peak_pbn,
//! compute_mst_dsc_configs_for_link, increase_dsc_bpp, try_disable_dsc, kbps_from_pbn)
//! and drm_dp_mst_topology.c (drm_dp_calc_pbn_mode, the time-slot rule of
//! drm_dp_atomic_find_time_slots and drm_dp_mst_atomic_check), Linux 7.4-rc6.
//! Architecture: kernel/dm/dm_mst.c gathers each MST link's streams during atomic check
//! and asks for a plan; it then writes the plan into DRM's MST state, where
//! drm_dp_mst_atomic_check stays the final judge. Upstream interleaves the search with
//! DRM state updates; here the search runs on this model of the link (slots and each
//! port's full PBN), so it can be tested without a hub.

/// Streams on one MST link: one per pipe (DCN 3.2 has four; upstream's MAX_PIPES is six).
pub const MST_MAX_STREAMS: usize = 6;

/// Time slots for payloads: 63 on 8b/10b links (slot 0 is the MTP header), 64 on 128b/132b.
pub const SLOTS_8B_10B: u32 = 63;
pub const SLOTS_128B_132B: u32 = 64;

/// FEC overhead in thousandths (PBN_FEC_OVERHEAD_MULTIPLIER_*).
pub const FEC_X1000_8B_10B: u32 = 1031;
pub const FEC_X1000_128B_132B: u32 = 1000;

/// PBN units: 54/64 MBps, with the 0.6% margin DP allows for spread spectrum.
const PBN_MARGIN_X1000: u64 = 1006;
const PBN_DOWNSPREAD_KBPS_X1000: u64 = 994;
const KBPS_PER_PBN_DIVISOR: u64 = 54 * 8 * 1000;

/// Fixed 20.12, as DRM's fixed20_12 pbn_div.
const FIXED_SHIFT: u32 = 12;

/// drm_dp_calc_pbn_mode: PBN of a mode at a pixel clock (kHz) and bits per pixel (x16).
pub fn pbn_for_mode(clock_khz: u32, bpp_x16: u32) -> u32 {
    let numerator = clock_khz as u64 * bpp_x16 as u64 * ((64 * PBN_MARGIN_X1000) >> 4);

    numerator.div_ceil(1000 * 8 * 54 * 1000) as u32
}

/// kbps_to_peak_pbn: PBN of a stream's bandwidth, with the margin and FEC overhead.
pub fn peak_pbn(kbps: u32, fec_x1000: u32) -> u32 {
    let peak_kbps = kbps as u64 * PBN_MARGIN_X1000 * fec_x1000 as u64 / (1000 * 1000);

    (peak_kbps * 64).div_ceil(KBPS_PER_PBN_DIVISOR) as u32
}

/// kbps_from_pbn and bpp_x16_from_pbn's target: the bandwidth a PBN buys a stream.
pub fn kbps_for_pbn(pbn: u32) -> u32 {
    (pbn as u64 * PBN_DOWNSPREAD_KBPS_X1000 * 8 * 54 / 64) as u32
}

/// dm_mst_get_pbn_divider: PBN per time slot of a link, fixed 20.12.
pub fn pbn_div_fixed(link_kbps: u32) -> u32 {
    let per_slot_x100 = link_kbps as u64 * 100 / KBPS_PER_PBN_DIVISOR;

    ((per_slot_x100 << FIXED_SHIFT) / 100) as u32
}

/// drm_dp_atomic_find_time_slots: slots a payload of pbn takes on a link.
pub fn time_slots(pbn: u32, pbn_div_fixed: u32) -> u32 {
    if pbn_div_fixed == 0 {
        return u32::MAX;
    }

    ((pbn as u64) << FIXED_SHIFT).div_ceil(pbn_div_fixed as u64) as u32
}

/// One MST link as the fairness sees it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MstLink {
    /// PBN per slot, fixed 20.12 (pbn_div_fixed).
    pub pbn_div: u32,
    /// Slots payloads may use (SLOTS_8B_10B or SLOTS_128B_132B).
    pub slots: u32,
    /// FEC overhead in thousandths (FEC_X1000_*).
    pub fec_x1000: u32,
}

/// One stream on the link: its bandwidth with and without DSC (dc_dsc_bw_range).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MstStream {
    /// Uncompressed bandwidth.
    pub stream_kbps: u32,
    /// DSC at the lowest and highest target bpp the policy allows.
    pub min_kbps: u32,
    pub max_kbps: u32,
    pub min_bpp_x16: u32,
    pub max_bpp_x16: u32,
    /// The sink and the path can decode DSC.
    pub compressible: bool,
    /// A stream this commit does not touch keeps this PBN (0: the plan decides).
    pub fixed_pbn: u32,
    /// The full PBN of the stream's port (0: unknown, only the link limits it).
    pub port_full_pbn: u32,
}

/// What the plan gives one stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MstChoice {
    pub pbn: u32,
    pub dsc: bool,
    /// Target bpp x16 with DSC; 0 means "what kbps_for_pbn(pbn) buys" (DC computes it).
    pub bpp_x16: u32,
}

/// The link cannot carry its streams even at the highest compression.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NoSpace;

/// drm_dp_mst_atomic_check on the model: the slots fit the link and no stream exceeds
/// its port's full PBN.
pub fn fits(link: &MstLink, streams: &[MstStream], choices: &[MstChoice]) -> bool {
    let mut used = 0u64;

    for (stream, choice) in streams.iter().zip(choices) {
        if stream.port_full_pbn != 0 && choice.pbn > stream.port_full_pbn {
            return false;
        }

        used += time_slots(choice.pbn, link.pbn_div) as u64;
    }

    used <= link.slots as u64
}

fn uncompressed(link: &MstLink, stream: &MstStream) -> MstChoice {
    if stream.fixed_pbn != 0 {
        return MstChoice { pbn: stream.fixed_pbn, dsc: false, bpp_x16: 0 };
    }

    MstChoice { pbn: peak_pbn(stream.stream_kbps, link.fec_x1000), dsc: false, bpp_x16: 0 }
}

/// The lowest-bandwidth choice for each stream: highest compression where possible.
pub fn max_compression(link: &MstLink, streams: &[MstStream], out: &mut [MstChoice]) -> Result<(), NoSpace> {
    for (stream, choice) in streams.iter().zip(out.iter_mut()) {
        *choice = if stream.fixed_pbn == 0 && stream.compressible {
            MstChoice { pbn: peak_pbn(stream.min_kbps, link.fec_x1000), dsc: true, bpp_x16: stream.min_bpp_x16 }
        } else {
            uncompressed(link, stream)
        };
    }

    if fits(link, streams, &out[..streams.len()]) {
        Ok(())
    } else {
        Err(NoSpace)
    }
}

/// compute_mst_dsc_configs_for_link: no compression when everything fits; otherwise
/// every compressible stream at its highest compression, then the spare slots shared
/// out fairly (increase_dsc_bpp), then DSC dropped where the link allows it
/// (try_disable_dsc). Fails only when the highest compression does not fit.
pub fn plan(link: &MstLink, streams: &[MstStream], out: &mut [MstChoice]) -> Result<(), NoSpace> {
    let count = streams.len().min(MST_MAX_STREAMS).min(out.len());
    let (streams, out) = (&streams[..count], &mut out[..count]);

    for (stream, choice) in streams.iter().zip(out.iter_mut()) {
        *choice = uncompressed(link, stream);
    }

    if fits(link, streams, out) {
        return Ok(());
    }

    max_compression(link, streams, out)?;
    increase_bpp(link, streams, out);
    disable_dsc(link, streams, out);
    Ok(())
}

/// increase_dsc_bpp: streams with the least room to grow go first; each gets its fair
/// share of the free slots, or all of its room when that is smaller.
fn increase_bpp(link: &MstLink, streams: &[MstStream], out: &mut [MstChoice]) {
    let pbn_per_slot = link.pbn_div >> FIXED_SHIFT;
    let mut slack = [0u32; MST_MAX_STREAMS];
    let mut done = [true; MST_MAX_STREAMS];
    let mut remaining = 0u32;

    for (index, (stream, choice)) in streams.iter().zip(out.iter()).enumerate() {
        if choice.dsc {
            slack[index] = peak_pbn(stream.max_kbps, link.fec_x1000).saturating_sub(choice.pbn);
            done[index] = false;
            remaining += 1;
        }
    }

    while remaining > 0 {
        let Some(next) = (0..streams.len()).filter(|&index| !done[index]).min_by_key(|&index| slack[index]) else {
            break;
        };

        let used: u32 = out.iter().map(|choice| time_slots(choice.pbn, link.pbn_div)).sum();
        let fair = link.slots.saturating_sub(used) / remaining * pbn_per_slot;
        let (grow, bpp_x16) = if slack[next] > fair { (fair, 0) } else { (slack[next], streams[next].max_bpp_x16) };

        out[next].pbn += grow;

        if fits(link, streams, out) {
            out[next].bpp_x16 = bpp_x16;
        } else {
            out[next].pbn -= grow;
        }

        done[next] = true;
        remaining -= 1;
    }
}

/// try_disable_dsc: streams already at their highest DSC bpp try running uncompressed,
/// the ones that gain the most bandwidth first; each keeps it only if the link fits.
fn disable_dsc(link: &MstLink, streams: &[MstStream], out: &mut [MstChoice]) {
    let mut gain = [0u32; MST_MAX_STREAMS];
    let mut tried = [true; MST_MAX_STREAMS];

    for (index, (stream, choice)) in streams.iter().zip(out.iter()).enumerate() {
        if choice.dsc && choice.bpp_x16 == stream.max_bpp_x16 {
            gain[index] = stream.stream_kbps.saturating_sub(stream.max_kbps);
            tried[index] = false;
        }
    }

    while let Some(next) =
        (0..streams.len()).filter(|&index| !tried[index]).max_by_key(|&index| (gain[index], usize::MAX - index))
    {
        let kept = out[next];

        out[next] = MstChoice { pbn: peak_pbn(streams[next].stream_kbps, link.fec_x1000), dsc: false, bpp_x16: 0 };

        if !fits(link, streams, out) {
            out[next] = kept;
        }

        tried[next] = true;
    }
}
