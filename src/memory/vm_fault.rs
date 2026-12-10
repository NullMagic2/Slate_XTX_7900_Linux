//! Module: slate_xtx::memory::vm_fault
//! Purpose: per-VM GPU page-fault cache and a rate limit for fault reports.
//! Created: 2026-12-09
//! Ported from: amdgpu_vm.c amdgpu_vm_update_fault_cache and gmc_v11_0.c
//! gmc_v11_0_process_interrupt (printing under a rate limit, noretry), Linux 7.4-rc6.
//! Architecture: the IH fault handler (IQ04, with submit's VMID table) resolves the
//! faulting VMID to a file through find_vm_by_root and calls record_fault; INFO's
//! GPUVM_FAULT query reads last_fault. A fault never resets the device: the job's
//! fence carries the error, which is the scheduler's part.

use crate::error::Result;
use crate::memory::bo::{BoState, Domain};
use crate::memory::manager::{MemoryManager, MemoryStorage};
use crate::memory::vram::VRAM_PAGE_SHIFT;
use crate::uapi::file::FileId;

/// At most FAULT_REPORT_BURST reports per FAULT_REPORT_INTERVAL_MS per VM, so a fault
/// storm cannot flood the log (printk_ratelimit uses 10 per 5 s).
pub const FAULT_REPORT_INTERVAL_MS: u64 = 5_000;
pub const FAULT_REPORT_BURST: u32 = 10;

/// The last fault of a VM (struct amdgpu_vm_fault_info).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VmFault {
    pub address: u64,
    pub status: u32,
    pub vmhub: u32,
    pub count: u64,
    window_start_ms: u64,
    reported_in_window: u32,
}

impl<S: MemoryStorage> MemoryManager<S> {
    /// The open file whose VM has this root directory physical address.
    pub fn find_vm_by_root(&self, root_physical: u64) -> Option<FileId> {
        self.files
            .iter()
            .position(|file| file.open && file.vm.root_physical == root_physical)
            .map(|index| FileId(index as u32))
    }

    /// Records a fault in the VM's cache; true when it should be reported now.
    pub fn record_fault(&mut self, file: FileId, address: u64, status: u32, vmhub: u32, now_ms: u64) -> Result<bool> {
        let fault = &mut self.file_mut(file)?.vm.fault;

        fault.address = address;
        fault.status = status;
        fault.vmhub = vmhub;
        fault.count += 1;

        if now_ms.saturating_sub(fault.window_start_ms) >= FAULT_REPORT_INTERVAL_MS || fault.count == 1 {
            fault.window_start_ms = now_ms;
            fault.reported_in_window = 0;
        }

        if fault.reported_in_window >= FAULT_REPORT_BURST {
            return Ok(false);
        }

        fault.reported_in_window += 1;

        Ok(true)
    }

    /// The last fault of a file's VM (AMDGPU_INFO_GPUVM_FAULT).
    pub fn last_fault(&self, file: FileId) -> Result<VmFault> {
        Ok(self.file(file)?.vm.fault)
    }

    /// The figures INFO VRAM_GTT, MEMORY and the usage queries report (amdgpu_info_ioctl):
    /// pinned buffers and kernel ranges are not usable by clients.
    pub fn memory_info(&self) -> MemoryInfo {
        let mut vram_pinned = 0;
        let mut visible_pinned = 0;
        let mut gtt_pinned = 0;

        for record in self.bos.iter() {
            if record.state == BoState::Free || record.pins == 0 {
                continue;
            }

            match record.domain {
                Domain::Vram => {
                    vram_pinned += record.size;
                    visible_pinned += self.vram.visible_pages_of(&record.vram) << VRAM_PAGE_SHIFT;
                }
                Domain::Gtt => gtt_pinned += record.size,
                _ => {}
            }
        }

        let vram_total = self.vram.total_pages() << VRAM_PAGE_SHIFT;
        let kernel = self.vram.reserved_pages() << VRAM_PAGE_SHIFT;
        let vram_usable = vram_total.saturating_sub(vram_pinned + kernel + VM_RESERVED_VRAM);
        let visible_total = self.vram.visible_pages() << VRAM_PAGE_SHIFT;
        let gtt_total = self.gtt.limit_pages() << VRAM_PAGE_SHIFT;

        MemoryInfo {
            vram_total,
            vram_usable,
            vram_used: self.vram.used_pages() << VRAM_PAGE_SHIFT,
            visible_total,
            visible_usable: visible_total.saturating_sub(visible_pinned).min(vram_usable),
            visible_used: self.vram.visible_used_pages() << VRAM_PAGE_SHIFT,
            gtt_total,
            gtt_usable: gtt_total.saturating_sub(gtt_pinned),
            gtt_used: self.gtt.used_pages() << VRAM_PAGE_SHIFT,
        }
    }
}

/// VRAM upstream keeps out of the client figures (AMDGPU_VM_RESERVED_VRAM).
pub const VM_RESERVED_VRAM: u64 = 8 << 20;

/// Heap sizes in bytes, as amdgpu_info_ioctl computes them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryInfo {
    pub vram_total: u64,
    pub vram_usable: u64,
    pub vram_used: u64,
    pub visible_total: u64,
    pub visible_usable: u64,
    pub visible_used: u64,
    pub gtt_total: u64,
    pub gtt_usable: u64,
    pub gtt_used: u64,
}
