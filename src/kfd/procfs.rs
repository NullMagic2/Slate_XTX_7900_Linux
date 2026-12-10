//! Module: slate_xtx::kfd::procfs
//! Purpose: the per-process KFD sysfs files (proc/<pid>): their kinds, the SDMA activity
//! scale and the CU occupancy read from the shader engines.
//! Created: 2026-12-10
//! Ported from: kfd_process.c (kfd_procfs_show, kfd_procfs_stats_show,
//! kfd_sysfs_counters_show, kfd_procfs_queue_show, kfd_get_cu_occupancy) and
//! amdgpu_amdkfd_gfx_v11.c (kgd_gfx_v11_get_cu_occupancy, get_wave_count), Linux 7.4-rc6.
//! Architecture: kernel/kfd_bridge.c makes the files and kernel/kfd.rs answers them from
//! lock-free statistics; the occupancy read runs under the device lock with GFXOFF held.

use crate::error::Result;
use crate::ip::gfx11::{compute_queue, Gfx11, NUM_PIPE_PER_MEC};
use crate::ip::soc21::grbm_select;
use crate::ip::Hardware;
use crate::regs::gc_11_0_0 as gc;
use crate::submit::state::NUM_COMPUTE_RINGS;

/// The files of proc/<pid>; mirrored in kernel/kfd_bridge.c.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ProcFile {
    Pasid = 0,
    Vram = 1,
    Sdma = 2,
    EvictedMs = 3,
    CuOccupancy = 4,
    Faults = 5,
    PageIn = 6,
    PageOut = 7,
    QueueSize = 8,
    QueueType = 9,
    QueueGpuId = 10,
}

impl ProcFile {
    pub fn from_raw(kind: u32) -> Option<ProcFile> {
        Some(match kind {
            0 => ProcFile::Pasid,
            1 => ProcFile::Vram,
            2 => ProcFile::Sdma,
            3 => ProcFile::EvictedMs,
            4 => ProcFile::CuOccupancy,
            5 => ProcFile::Faults,
            6 => ProcFile::PageIn,
            7 => ProcFile::PageOut,
            8 => ProcFile::QueueSize,
            9 => ProcFile::QueueType,
            10 => ProcFile::QueueGpuId,
            _ => return None,
        })
    }

    /// The queue files print no newline (kfd_procfs_queue_show's "%llu").
    pub fn newline(self) -> bool {
        !matches!(self, ProcFile::QueueSize | ProcFile::QueueType | ProcFile::QueueGpuId)
    }
}

/// SDMA_ACTIVITY_DIVISOR: sdma_<gpu> reports the activity counters over this.
pub const SDMA_ACTIVITY_DIVISOR: u64 = 100;
/// The SDMA activity counter sits one u64 past a queue's read pointer.
pub const SDMA_COUNTER_OFFSET: u64 = 8;

/// The HQDs of each MEC pipe on GC 11 (gfx_v11_0_sw_init's num_queue_per_pipe), the
/// width of a pipe in SPI_CSQ_WF_ACTIVE_STATUS.
pub const HQD_PER_PIPE: u32 = 8;

/// The HQD slots (pipe * HQD_PER_PIPE + queue) of MEC 1 the kernel's own compute rings
/// hold (adev->gfx.mec_bitmap[0].queue_bitmap); KFD queues are on the others.
pub fn kernel_queue_mask() -> u32 {
    (0..NUM_COMPUTE_RINGS as u32).fold(0, |mask, index| {
        let (pipe, queue) = compute_queue(index);
        mask | 1 << (pipe * HQD_PER_PIPE + queue)
    })
}

/// kfd_get_cu_occupancy with kgd_gfx_v11_get_cu_occupancy: the waves in flight on the
/// MEC queues whose doorbell is one of the process's, over every shader engine, as the
/// CUs they fill (rounded up). The caller holds GFXOFF off and the device lock.
pub fn cu_occupancy<H: Hardware + ?Sized>(
    hw: &mut H,
    shader_engines: u32,
    doorbells: &[u32],
    max_waves_per_cu: u32,
) -> Result<u32> {
    let kernel = kernel_queue_mask();
    let queues = NUM_PIPE_PER_MEC * HQD_PER_PIPE;
    let mut waves = 0u32;

    grbm_select(hw, 1, 0, 0, 0)?;
    let mut result = Ok(());
    for se in 0..shader_engines {
        if let Err(error) = Gfx11::select_se_sh(hw, se, 0, u32::MAX) {
            result = Err(error);
            break;
        }
        let active = hw.read(gc::SPI_CSQ_WF_ACTIVE_STATUS)?;
        for index in (0..queues).filter(|index| kernel & (1 << index) == 0 && active & (1 << index) != 0) {
            let (pipe, slot) = (index / HQD_PER_PIPE, index % HQD_PER_PIPE);
            grbm_select(hw, 1, pipe, slot, 0)?;
            let count_reg = hw.reg_offset(gc::SPI_CSQ_WF_ACTIVE_COUNT_0, slot)?;
            let count = gc::spi_csq_wf_active_count_0::COUNT.get(hw.read_dword(count_reg)?);
            if count == 0 {
                continue;
            }
            let doorbell =
                gc::cp_hqd_pq_doorbell_control::DOORBELL_OFFSET.get(hw.read(gc::CP_HQD_PQ_DOORBELL_CONTROL)?);
            if doorbells.contains(&doorbell) {
                waves += count;
            }
        }
    }
    Gfx11::select_se_sh(hw, u32::MAX, u32::MAX, u32::MAX)?;
    grbm_select(hw, 0, 0, 0, 0)?;
    result?;

    Ok(waves.div_ceil(max_waves_per_cu.max(1)))
}
