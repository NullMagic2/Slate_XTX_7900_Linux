//! Module: slate_xtx::reserve::telemetry
//! Purpose: the text of the reserve's sysfs attributes (RS06).
//! Created: 2026-12-09
//! Architecture: kernel/reserve.rs takes a Snapshot under the memory lock and the pool
//! lock, so one read sees one consistent ledger even while a reset changes it, and
//! formats it here. Attribute numbers are mirrored in kernel/reserve_bridge.c. The
//! mem_info_* files are amdgpu's (amdgpu_ttm.c amdgpu_mem_info_*_show): totals and usage
//! in bytes, which tools read to size a card's VRAM.

use core::fmt::{self, Write};
use core::ops::DerefMut;

use crate::memory::vm_fault::MemoryInfo;
use crate::reserve::ledger::{Client, ClientId, KernelFloor, Ledger, LedgerTotals, MIB};
use crate::reserve::pool::{ReserveStats, ReserveUse, PAGES_PER_MIB};
use crate::reserve::pressure::MoveStats;

/// sysfs attributes of the reserve group, in the order of the C attribute table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Attribute {
    ReserveSysramMb,
    ReservePoolUsedKb,
    ReservePool,
    KernelFloorMb,
    KernelFloor,
    ReservedVramMb,
    DesktopFloorMb,
    AppReservedMb,
    ProtectedTotalMb,
    ReserveClients,
    VramMoves,
    MemInfoVramTotal,
    MemInfoVramUsed,
    MemInfoVisVramTotal,
    MemInfoVisVramUsed,
    MemInfoGttTotal,
    MemInfoGttUsed,
    SharedGuiMb,
}

/// Number of attributes.
pub const ATTRIBUTE_COUNT: usize = 18;

impl Attribute {
    pub const ALL: [Attribute; ATTRIBUTE_COUNT] = [
        Attribute::ReserveSysramMb,
        Attribute::ReservePoolUsedKb,
        Attribute::ReservePool,
        Attribute::KernelFloorMb,
        Attribute::KernelFloor,
        Attribute::ReservedVramMb,
        Attribute::DesktopFloorMb,
        Attribute::AppReservedMb,
        Attribute::ProtectedTotalMb,
        Attribute::ReserveClients,
        Attribute::VramMoves,
        Attribute::MemInfoVramTotal,
        Attribute::MemInfoVramUsed,
        Attribute::MemInfoVisVramTotal,
        Attribute::MemInfoVisVramUsed,
        Attribute::MemInfoGttTotal,
        Attribute::MemInfoGttUsed,
        Attribute::SharedGuiMb,
    ];

    pub fn from_index(index: u32) -> Option<Attribute> {
        Attribute::ALL.get(index as usize).copied()
    }

    /// The sysfs file name, as the C table spells it.
    pub const fn name(self) -> &'static str {
        match self {
            Attribute::ReserveSysramMb => "reserve_sysram_mb",
            Attribute::ReservePoolUsedKb => "reserve_pool_used_kb",
            Attribute::ReservePool => "reserve_pool",
            Attribute::KernelFloorMb => "kernel_floor_mb",
            Attribute::KernelFloor => "kernel_floor",
            Attribute::ReservedVramMb => "reserved_vram_mb",
            Attribute::DesktopFloorMb => "desktop_floor_mb",
            Attribute::AppReservedMb => "app_reserved_mb",
            Attribute::ProtectedTotalMb => "protected_total_mb",
            Attribute::ReserveClients => "reserve_clients",
            Attribute::VramMoves => "vram_moves",
            Attribute::MemInfoVramTotal => "mem_info_vram_total",
            Attribute::MemInfoVramUsed => "mem_info_vram_used",
            Attribute::MemInfoVisVramTotal => "mem_info_vis_vram_total",
            Attribute::MemInfoVisVramUsed => "mem_info_vis_vram_used",
            Attribute::MemInfoGttTotal => "mem_info_gtt_total",
            Attribute::MemInfoGttUsed => "mem_info_gtt_used",
            Attribute::SharedGuiMb => "shared_gui_mb",
        }
    }
}

/// Everything the attributes show except the client list.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Snapshot {
    pub pool: ReserveStats,
    pub desktop: crate::memory::pool::PoolStats,
    pub totals: LedgerTotals,
    pub shared_gui_pages: u64,
    pub desktop_gtt_pages: u64,
    pub floor: KernelFloor,
    pub moves: MoveStats,
    /// amdgpu's memory figures, in bytes.
    pub memory: MemoryInfo,
    pub under_pressure: bool,
    pub launch_vram_bytes: u64,
    /// Reserved fence objects and how many of them are free now.
    pub fences_reserved: u64,
    pub fences_available: u64,
}

const KIB_PER_PAGE: u64 = 4;

fn mib(bytes: u64) -> u64 {
    bytes / MIB
}

/// Writes one attribute (all but the client list, which write_clients writes).
pub fn write_attribute<W: Write + ?Sized>(out: &mut W, attribute: Attribute, snapshot: &Snapshot) -> fmt::Result {
    let pool = &snapshot.pool;
    let totals = &snapshot.totals;

    match attribute {
        Attribute::ReserveSysramMb => writeln!(out, "{}", pool.target / PAGES_PER_MIB),
        Attribute::ReservePoolUsedKb => writeln!(out, "{}", (pool.held + pool.missing) * KIB_PER_PAGE),
        Attribute::SharedGuiMb => writeln!(out, "{}", snapshot.shared_gui_pages / PAGES_PER_MIB),
        Attribute::ReservePool => {
            writeln!(out, "use quota_kb held_kb peak_kb failures consumed_kb")?;

            for use_ in ReserveUse::ALL {
                let budget = &pool.budgets[use_.index()];
                writeln!(
                    out,
                    "{} {} {} {} {} {}",
                    use_.name(),
                    budget.quota * KIB_PER_PAGE,
                    budget.held * KIB_PER_PAGE,
                    budget.peak * KIB_PER_PAGE,
                    budget.failures,
                    budget.consumed * KIB_PER_PAGE
                )?;
            }

            writeln!(out, "desktop_gtt used_kb={}", snapshot.desktop_gtt_pages * KIB_PER_PAGE)?;
            let desktop = snapshot.desktop;
            writeln!(
                out, "desktop target_kb={} cached_kb={} wc_kb={} served_kb={}",
                desktop.desktop_target * KIB_PER_PAGE, desktop.desktop_cached * KIB_PER_PAGE,
                desktop.desktop_wc * KIB_PER_PAGE, desktop.desktop_hits * KIB_PER_PAGE
            )?;
            writeln!(out, "fences reserved={} available={}", snapshot.fences_reserved, snapshot.fences_available)?;
            writeln!(
                out,
                "pool available_kb={} missing_kb={} refilled_kb={} refill_failures={}",
                pool.available * KIB_PER_PAGE,
                pool.missing * KIB_PER_PAGE,
                pool.refilled * KIB_PER_PAGE,
                pool.refill_failures
            )
        }
        Attribute::KernelFloorMb => writeln!(out, "{}", mib(totals.kernel_floor)),
        Attribute::KernelFloor => {
            let floor = &snapshot.floor;
            writeln!(out, "firmware_kb {}", floor.firmware >> 10)?;
            writeln!(out, "kernel_ranges_kb {}", floor.kernel_ranges >> 10)?;
            writeln!(out, "scanout_window_kb {}", floor.window() >> 10)?;
            writeln!(out, "page_table_headroom_kb {}", floor.headroom >> 10)?;
            writeln!(out, "window_shrunk {}", floor.shrunk as u32)
        }
        Attribute::ReservedVramMb => writeln!(out, "{}", mib(totals.reserved_vram)),
        Attribute::DesktopFloorMb => writeln!(out, "{}", mib(totals.desktop_floor)),
        Attribute::AppReservedMb => writeln!(out, "{}", mib(totals.app_reserved)),
        Attribute::ProtectedTotalMb => writeln!(out, "{}", mib(totals.protected_total)),
        Attribute::ReserveClients => Ok(()),
        Attribute::VramMoves => {
            let moves = &snapshot.moves;
            writeln!(out, "evictions {}", moves.evictions)?;
            writeln!(out, "restores {}", moves.restores)?;
            writeln!(out, "validate_moved_kb {}", moves.validate_bytes >> 10)?;
            writeln!(out, "throttled {}", moves.throttled)?;
            writeln!(out, "refused {}", moves.refused)?;
            writeln!(out, "pressure_events {}", moves.pressure_events)?;
            writeln!(out, "launch_vram_bytes {}", snapshot.launch_vram_bytes)?;
            writeln!(out, "under_pressure {}", snapshot.under_pressure as u32)
        }
        Attribute::MemInfoVramTotal => writeln!(out, "{}", snapshot.memory.vram_total),
        Attribute::MemInfoVramUsed => writeln!(out, "{}", snapshot.memory.vram_used),
        Attribute::MemInfoVisVramTotal => writeln!(out, "{}", snapshot.memory.visible_total),
        Attribute::MemInfoVisVramUsed => writeln!(out, "{}", snapshot.memory.visible_used),
        Attribute::MemInfoGttTotal => writeln!(out, "{}", snapshot.memory.gtt_total),
        Attribute::MemInfoGttUsed => writeln!(out, "{}", snapshot.memory.gtt_used),
    }
}

/// Writes the client list: process, roles, reservation, VRAM use, protection, and what
/// outside(client) reports: pages of its buffers that prefer VRAM but sit in system
/// memory, and the part of those waiting for the restore work.
pub fn write_clients<W: Write + ?Sized, C: DerefMut<Target = [Client]>>(
    out: &mut W,
    ledger: &Ledger<C>,
    outside: impl Fn(ClientId) -> (u64, u64),
) -> fmt::Result {
    let protected = ledger.protected_set();

    writeln!(out, "tgid files desktop reserved_mb vram_mb protected outside_mb waiting_mb")?;

    for (id, client) in ledger.clients() {
        writeln!(
            out,
            "{} {} {} {} {} {} {} {}",
            client.key,
            client.files,
            client.is_desktop() as u32,
            client.reserved_pages / PAGES_PER_MIB,
            client.vram_pages / PAGES_PER_MIB,
            protected.contains(Some(id)) as u32,
            outside(id).0 / PAGES_PER_MIB,
            outside(id).1 / PAGES_PER_MIB
        )?;
    }

    Ok(())
}
