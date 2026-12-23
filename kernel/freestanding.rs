//! Module: slate_xtx_kernel::freestanding
//! Purpose: no_std staticlib root: panic handler and the Rust side of the C ABI.
//! Created: 2026-12-09
//! Architecture: the only file that declares the bridge callbacks in kernel/bridge.h.
//! It turns C calls into calls on the slate_xtx core crate, implements the core's
//! ProbeBridge with one bridge call per method, and holds bound devices in a fixed
//! slot table so module code never allocates to track them.

// SPDX-License-Identifier: MIT OR GPL-2.0-only
#![no_std]

use core::cell::UnsafeCell;
use core::fmt::{self, Write};
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};

use slate_xtx::device::bars::VramBarFacts;
use slate_xtx::device::discovery_read::DISCOVERY_TMR_SIZE;
use slate_xtx::device::identity::PciIdentity;
use slate_xtx::device::ownership::NAVI31_IP_SET;
use slate_xtx::device::probe::VbiosFacts;
use slate_xtx::device::probe::{
    install_interrupts, probe, remove, shutdown_blocks, suspend_blocks, service_interrupts, ProbeBridge, ProbeStage, ProbedDevice,
};
use slate_xtx::display::{DisplayOp, DisplaySetup};
use slate_xtx::error::Error;
use slate_xtx::ip::psp_report;
use slate_xtx::ip::soc21::AspmFacts;
use slate_xtx::owners::objects::ObjectBridge;
use slate_xtx::owners::{next_leak, OwnerKind, ReleaseFn};
use slate_xtx::submit::irq::{VmFault, CP_FAULT_QUEUE, SMU_EVENT_QUEUE, VM_FAULT_QUEUE};
use slate_xtx::uapi;

// Public so the staticlib keeps KernelObjects for the subsystems that create objects.
pub mod display;
pub mod info;
pub mod irq;
pub mod kfd;
pub mod memory;
pub mod memory_pool;
pub mod objects;
pub mod observe;
pub mod power;
pub mod recovery;
pub mod reserve;
pub mod submit;
pub mod userq;
pub mod video;
use slate_xtx::vbios::atom::AtomCard;
use slate_xtx::vbios::PciLocation;

// Power management bridge calls (M09), kept apart from the main block below.
extern "C" {
    fn slate_xtx_bridge_param_runpm() -> i32;
    fn slate_xtx_bridge_trace_runpm() -> u32;
    fn slate_xtx_bridge_param_ppfeaturemask() -> u32;
    fn slate_xtx_bridge_param_cg_mask() -> u64;
    fn slate_xtx_bridge_param_pg_mask() -> u32;
    fn slate_xtx_bridge_pcie_link_caps(pdev: u64, gen: *mut u32, width: *mut u32);
    fn slate_xtx_bridge_ac_power() -> u32;
    fn slate_xtx_bridge_power_sysfs_add(pdev: u64, cookie: u64) -> i32;
    fn slate_xtx_bridge_power_sysfs_remove(pdev: u64);
    fn slate_xtx_bridge_hwmon_register(pdev: u64, cookie: u64, handle: *mut u64) -> i32;
    fn slate_xtx_bridge_hwmon_unregister(handle: u64);
    fn slate_xtx_bridge_audio_enabled(pdev: u64) -> u32;
    fn slate_xtx_bridge_runpm_init(pdev: u64, autosuspend_ms: u32);
    fn slate_xtx_bridge_runpm_fini(pdev: u64);
    fn slate_xtx_bridge_runpm_get(pdev: u64) -> i32;
    fn slate_xtx_bridge_runpm_get_if_active(pdev: u64) -> i32;
    fn slate_xtx_bridge_runpm_put(pdev: u64);
    fn slate_xtx_bridge_power_work_schedule(index: u32, delay_ms: u64);
    fn slate_xtx_bridge_power_work_cancel(index: u32);
}

// Video power gating and INFO bridge calls (M11).
extern "C" {
    fn slate_xtx_bridge_video_work_schedule(index: u32, delay_ms: u64);
    fn slate_xtx_bridge_video_work_cancel(index: u32);
    fn slate_xtx_bridge_crtc_index(drm_file: u64, object_id: u32, index: *mut u32) -> i32;
    fn slate_xtx_bridge_param_vcnfw_log() -> u32;
    fn slate_xtx_bridge_vcn_fwlog_create(index: u32, instance: u32) -> i32;
    fn slate_xtx_bridge_vcn_fwlog_remove(index: u32);
}

/// Log levels shared with kernel/bridge.h (SLATE_XTX_LOG_*).
const LOG_ERROR: u32 = 0;
const LOG_WARNING: u32 = 1;
const LOG_INFO: u32 = 2;

/// Longest log line Rust formats; longer messages are truncated, never allocated.
const LOG_BUFFER_BYTES: usize = 192;

/// Bytes per KiB, for log lines.
const KIB_SHIFT: u32 = 10;

/// Bytes per MiB, for log lines.
const MIB_SHIFT: u32 = 20;

/// Navi 31 cards one machine can bind; each needs one slot.
const MAX_DEVICES: usize = 4;

extern "C" {
    fn slate_xtx_bridge_panic() -> !;
    fn slate_xtx_bridge_log(level: u32, message: *const u8, length: u64);
    fn slate_xtx_bridge_pci_set_cookie(pdev: u64, cookie: u64);
    fn slate_xtx_bridge_pci_enable(pdev: u64, handle: *mut u64) -> i32;
    fn slate_xtx_bridge_pci_disable(handle: u64);
    fn slate_xtx_bridge_pci_save_state(pdev: u64) -> i32;
    fn slate_xtx_bridge_pci_restore_state(pdev: u64);
    fn slate_xtx_bridge_map_bar(pdev: u64, bar: u32, write_combined: u32, handle: *mut u64) -> i32;
    fn slate_xtx_bridge_vram_bar_facts(
        pdev: u64,
        length: *mut u64,
        possible_sizes: *mut u64,
        root_window_above_4g: *mut u32,
    ) -> i32;
    fn slate_xtx_bridge_resize_vram_bar(pdev: u64, size_index: u32) -> i32;
    fn slate_xtx_bridge_unmap_bar(handle: u64);
    fn slate_xtx_bridge_pci_location(pdev: u64, firmware_bus: *mut u32, slot: *mut u32, function: *mut u32) -> i32;
    pub(crate) fn slate_xtx_bridge_alloc_buffer(bytes: u64, handle: *mut u64) -> i32;
    pub(crate) fn slate_xtx_bridge_display_create(setup: *const DisplaySetup, handle: *mut u64) -> i32;
    fn slate_xtx_bridge_replay_clock(handle: u64, index: u32) -> i32;
    fn slate_xtx_bridge_replay_timing(handle: u64, index: u32);
    fn slate_xtx_bridge_replay_enable(handle: u64, index: u32);
    fn slate_xtx_bridge_display_op(handle: u64, op: u32, argument: u64, result: *mut u64) -> i32;
    pub(crate) fn slate_xtx_bridge_display_release(kind: u32, handle: u64);
    pub(crate) fn slate_xtx_bridge_display_irq(handle: u64, src_id: u32, context: u32);
    fn slate_xtx_bridge_free_buffer(handle: u64);
    fn slate_xtx_bridge_buffer_view(handle: u64, address: *mut u64, bytes: *mut u64) -> i32;
    fn slate_xtx_bridge_fetch_vfct(handle: *mut u64) -> i32;
    fn slate_xtx_bridge_fetch_rom(pdev: u64, handle: *mut u64) -> i32;
    fn slate_xtx_bridge_fetch_platform_rom(pdev: u64, handle: *mut u64) -> i32;
    fn slate_xtx_bridge_fetch_atrm(bytes: u64, page: u32, handle: *mut u64) -> i32;
    fn slate_xtx_bridge_vbios_facts(pdev: u64, removable: *mut u32, prefer_rom: *mut u32) -> i32;
    fn slate_xtx_bridge_param_discovery_file() -> u32;
    fn slate_xtx_bridge_delay_us(microseconds: u32);
    fn slate_xtx_bridge_sleep_ms(milliseconds: u32);
    fn slate_xtx_bridge_monotonic_ms() -> u64;
    fn slate_xtx_bridge_mmio_read32(handle: u64, dword: u32, value: *mut u32) -> i32;
    fn slate_xtx_bridge_mmio_write32(handle: u64, dword: u32, value: u32) -> i32;
    fn slate_xtx_bridge_mmio_set_indirect(handle: u64, index_dword: u32, data_dword: u32) -> i32;
    fn slate_xtx_bridge_memory_barrier();
    fn slate_xtx_bridge_mmio_fill64(handle: u64, offset: u64, value: u64, count: u64) -> i32;
    fn slate_xtx_bridge_doorbell_write(handle: u64, index: u32, value: u64, wide: u32) -> i32;
    fn slate_xtx_bridge_pci_set_master(pdev: u64) -> i32;
    fn slate_xtx_bridge_mmio_copy_to(handle: u64, offset: u64, source: *const u8, length: u64) -> i32;
    fn slate_xtx_bridge_mmio_copy_from(handle: u64, offset: u64, destination: *mut u8, length: u64) -> i32;
    fn slate_xtx_bridge_bar_start(pdev: u64, bar: u32, start: *mut u64) -> i32;
    fn slate_xtx_bridge_aspm_facts(
        pdev: u64,
        link_enabled: *mut u32,
        ltr_path: *mut u32,
        cpu_intel: *mut u32,
        cpu_model: *mut u32,
    ) -> i32;
    fn slate_xtx_bridge_drm_register(pdev: u64, cookie: u64, handle: *mut u64) -> i32;
    fn slate_xtx_bridge_drm_publish(handle: u64, cookie: u64) -> i32;
    fn slate_xtx_bridge_drm_unregister(handle: u64);
    fn slate_xtx_bridge_firmware_request(
        pdev: u64,
        name: *const u8,
        length: u64,
        handle: *mut u64,
        size: *mut u64,
    ) -> i32;
    fn slate_xtx_bridge_firmware_copy(handle: u64, offset: u64, destination: *mut u8, length: u64) -> i32;
    fn slate_xtx_bridge_firmware_release(handle: u64);
    fn slate_xtx_bridge_dma_alloc(pdev: u64, size: u64, handle: *mut u64, bus_address: *mut u64) -> i32;
    fn slate_xtx_bridge_dma_copy_to(handle: u64, offset: u64, source: *const u8, length: u64) -> i32;
    fn slate_xtx_bridge_dma_copy_from(handle: u64, offset: u64, destination: *mut u8, length: u64) -> i32;
    fn slate_xtx_bridge_dma_free(handle: u64);
    fn slate_xtx_bridge_dma_page_alloc(pdev: u64, handle: *mut u64, bus_address: *mut u64) -> i32;
    fn slate_xtx_bridge_dma_page_free(handle: u64);
    fn slate_xtx_bridge_irq_vectors_alloc(
        pdev: u64,
        minimum: u32,
        maximum: u32,
        handle: *mut u64,
        count: *mut u32,
    ) -> i32;
    fn slate_xtx_bridge_irq_vectors_free(handle: u64);
    fn slate_xtx_bridge_irq_request(vectors: u64, index: u32, token: u64, handle: *mut u64) -> i32;
    fn slate_xtx_bridge_irq_free(handle: u64) -> u64;
    fn slate_xtx_bridge_work_create(token: u64, handle: *mut u64) -> i32;
    fn slate_xtx_bridge_work_queue(handle: u64) -> u32;
    fn slate_xtx_bridge_work_destroy(handle: u64) -> u64;
    fn slate_xtx_bridge_pci_present(pdev: u64) -> u32;
    fn slate_xtx_bridge_drm_unplug(handle: u64);
    fn slate_xtx_bridge_delayed_work_create(token: u64, handle: *mut u64) -> i32;
    fn slate_xtx_bridge_delayed_work_arm(handle: u64, delay_ms: u64);
    fn slate_xtx_bridge_delayed_work_cancel(handle: u64) -> u32;
    fn slate_xtx_bridge_delayed_work_destroy(handle: u64) -> u64;
    fn slate_xtx_bridge_timer_create(token: u64, handle: *mut u64) -> i32;
    fn slate_xtx_bridge_timer_arm(handle: u64, delay_ns: u64);
    fn slate_xtx_bridge_timer_cancel(handle: u64) -> u32;
    fn slate_xtx_bridge_timer_destroy(handle: u64) -> u64;
    fn slate_xtx_bridge_fence_context_alloc() -> u64;
    fn slate_xtx_bridge_fence_create(owner: u64, context: u64, seqno: u64, handle: *mut u64) -> i32;
    fn slate_xtx_bridge_fence_is_stub(handle: u64) -> u32;
    fn slate_xtx_bridge_fence_own(handle: u64, owner: u64, context: *mut u64, seqno: *mut u64) -> u32;
    fn slate_xtx_bridge_fence_signal(handle: u64, error: i32);
    fn slate_xtx_bridge_fence_set_error(handle: u64, error: i32);
    fn slate_xtx_bridge_fence_signaled(handle: u64) -> u32;
    fn slate_xtx_bridge_fence_put(handle: u64);
    fn slate_xtx_bridge_bo_create(drm: u64, size: u64, handle: *mut u64) -> i32;
    fn slate_xtx_bridge_bo_put(handle: u64);
    fn slate_xtx_bridge_memory_lock(index: u32) -> i32;
    fn slate_xtx_bridge_memory_unlock(index: u32);
    fn slate_xtx_bridge_memory_work_queue(index: u32);
    fn slate_xtx_bridge_memory_work_cancel(index: u32);
    fn slate_xtx_bridge_total_ram_bytes() -> u64;
    fn slate_xtx_bridge_param_gtt_size_mb() -> i64;
    fn slate_xtx_bridge_available_ram_bytes() -> u64;
    fn slate_xtx_bridge_monotonic_ns() -> u64;
    fn slate_xtx_bridge_pages_create(pdev: u64, cookie: u64, count: u64, cached: u32, handle: *mut u64) -> i32;
    fn slate_xtx_bridge_pages_fill(handle: u64, reuse: *const u64, count: u64) -> i32;
    fn slate_xtx_bridge_pages_drain(handle: u64, out: *mut u64, capacity: u64) -> u64;
    fn slate_xtx_bridge_pages_facts(handle: u64, cookie: *mut u64, cached: *mut u32);
    fn slate_xtx_bridge_pages_free(handle: u64);
    fn slate_xtx_bridge_pages_release_raw(pages: *const u64, count: u64, cached: u32);
    fn slate_xtx_bridge_pool_lock(index: u32) -> i32;
    fn slate_xtx_bridge_pool_unlock(index: u32);
    fn slate_xtx_bridge_pool_shrinker_register(cookie: u64, handle: *mut u64) -> i32;
    fn slate_xtx_bridge_pool_shrinker_unregister(handle: u64);
    fn slate_xtx_bridge_pages_bus(handle: u64, first: u64, out: *mut u64, count: u64) -> i32;
    fn slate_xtx_bridge_pages_copy_to(handle: u64, offset: u64, source: *const u8, length: u64) -> i32;
    fn slate_xtx_bridge_pages_copy_from(handle: u64, offset: u64, destination: *mut u8, length: u64) -> i32;
    fn slate_xtx_bridge_ugem_create(drm: u64, cookie: u64, size: u64, id: u64, handle: *mut u64) -> i32;
    fn slate_xtx_bridge_ugem_handle_create(drm_file: u64, gem: u64, handle: *mut u32) -> i32;
    fn slate_xtx_bridge_ugem_take_creation(gem: u64);
    fn slate_xtx_bridge_cs_batch_create(capacity: u32) -> u64;
    fn slate_xtx_bridge_cs_batch_lookup(batch: u64, drm_file: u64, name: u32, id: *mut u64) -> i32;
    fn slate_xtx_bridge_cs_batch_hold(batch: u64, gem: u64) -> i32;
    fn slate_xtx_bridge_cs_batch_lock(batch: u64, slots: u32) -> i32;
    fn slate_xtx_bridge_cs_batch_needs_relock(batch: u64) -> u32;
    fn slate_xtx_bridge_cs_batch_unlock(batch: u64);
    fn slate_xtx_bridge_cs_batch_input(batch: u64, index: u32, explicit_sync: u32, fence: *mut u64) -> i32;
    fn slate_xtx_bridge_cs_batch_publish(batch: u64, fence: u64, write: u32);
    fn slate_xtx_bridge_cs_batch_free(batch: u64);
    fn slate_xtx_bridge_ugem_put(gem: u64);
    fn slate_xtx_bridge_ugem_lookup(drm_file: u64, handle: u32, id: *mut u64) -> i32;
    fn slate_xtx_bridge_ugem_mmap_offset(gem: u64, offset: *mut u64) -> i32;
    fn slate_xtx_bridge_ugem_unmap_cpu(gem: u64);
    fn slate_xtx_bridge_ugem_detach(gem: u64);
    fn slate_xtx_bridge_fault_insert_vram(vmf: u64, pdev: u64, bar_offset: u64, run_pages: u64) -> i32;
    fn slate_xtx_bridge_doorbell_facts(pdev: u64, start: *mut u64, length: *mut u64);
    fn slate_xtx_bridge_fault_insert_doorbell(vmf: u64, pdev: u64, bar_offset: u64) -> i32;
    fn slate_xtx_bridge_fault_insert_page(vmf: u64, pages: u64, index: u64) -> i32;
    fn slate_xtx_bridge_copy_to_user(user: u64, source: *const u8, length: u64) -> i32;
    fn slate_xtx_bridge_copy_from_user(user: u64, destination: *mut u8, length: u64) -> i32;
    fn slate_xtx_bridge_syncobj_check(drm_file: u64, handle: u32) -> i32;
    fn slate_xtx_bridge_syncobj_wait(drm_file: u64, handle: u32) -> i32;
    fn slate_xtx_bridge_syncobj_signal(drm_file: u64, handle: u32, point: u64) -> i32;
    fn slate_xtx_bridge_device_lock(index: u32) -> i32;
    fn slate_xtx_bridge_device_trylock(index: u32) -> i32;
    fn slate_xtx_bridge_device_unlock(index: u32);
    fn slate_xtx_bridge_syncobj_fence(drm_file: u64, handle: u32, point: u64, flags: u32, fence: *mut u64) -> i32;
    fn slate_xtx_bridge_syncobj_replace(drm_file: u64, handle: u32, fence: u64) -> i32;
    fn slate_xtx_bridge_syncobj_add_point(drm_file: u64, handle: u32, point: u64, fence: u64) -> i32;
    fn slate_xtx_bridge_thermal_check_schedule(index: u32, delay_ms: u64);
    fn slate_xtx_bridge_thermal_check_cancel(index: u32);
    fn slate_xtx_bridge_orderly_poweroff();
    fn slate_xtx_bridge_fence_get(fence: u64) -> u64;
    fn slate_xtx_bridge_fence_stub() -> u64;
    fn slate_xtx_bridge_fence_ref_put(fence: u64);
    fn slate_xtx_bridge_fence_is_signaled(fence: u64) -> u32;
    fn slate_xtx_bridge_fence_error(fence: u64) -> i32;
    fn slate_xtx_bridge_fence_wait(fence: u64, timeout_ns: u64, interruptible: u32) -> i32;
    fn slate_xtx_bridge_fence_info(fence: u64, context: *mut u64, seqno: *mut u64);
    fn slate_xtx_bridge_fence_unwrap(fence: u64, out: *mut u64, capacity: u32) -> u32;
    fn slate_xtx_bridge_userq_hang_arm(index: u32, delay_ms: u64);
    fn slate_xtx_bridge_userq_resume_arm(index: u32, delay_ms: u64);
    fn slate_xtx_bridge_userq_resume_flush(index: u32);
    fn slate_xtx_bridge_userq_works_cancel(index: u32);
    // KFD (M15), kernel/kfd_bridge.c.
    fn slate_xtx_bridge_kfd_register(nodes: u32, kfd_name: u32) -> i32;
    fn slate_xtx_bridge_kfd_name_auto() -> u32;
    fn slate_xtx_bridge_kfd_unregister();
    fn slate_xtx_bridge_kfd_lock();
    fn slate_xtx_bridge_kfd_unlock();
    fn slate_xtx_bridge_kfd_generation() -> u64;
    fn slate_xtx_bridge_kfd_wake();
    fn slate_xtx_bridge_kfd_wait(seen: u64, timeout_ms: u64, left_ms: *mut u64) -> i32;
    fn slate_xtx_bridge_kfd_irq_queue(index: u32);
    fn slate_xtx_bridge_kfd_irq_cancel(index: u32);
    fn slate_xtx_bridge_kfd_attach_queue(index: u32);
    fn slate_xtx_bridge_kfd_attach_cancel(index: u32);
    fn slate_xtx_bridge_kfd_drm_file_get(
        fd: u32,
        drm: *mut u64,
        drm_file: *mut u64,
        file_id: *mut u32,
        filp: *mut u64,
    ) -> i32;
    fn slate_xtx_bridge_kfd_file_put(filp: u64);
    fn slate_xtx_bridge_kfd_handle_delete(drm_file: u64, handle: u32) -> i32;
    fn slate_xtx_bridge_kfd_render_minor(drm: u64) -> u32;
    fn slate_xtx_bridge_kfd_pci_facts(pdev: u64, out: *mut kfd::KfdPci);
    fn slate_xtx_bridge_kfd_cpu_facts(out: *mut kfd::KfdCpu);
    fn slate_xtx_bridge_kfd_userptr_get(
        drm: u64,
        tgid: u64,
        notifier: u64,
        user: u64,
        size: u64,
        with_gem: u32,
        out: *mut kfd::KfdHmm,
    ) -> i32;
    fn slate_xtx_bridge_kfd_mmio_pin(
        drm: u64,
        pdev: u64,
        bar: u32,
        offset: u64,
        gem: *mut u64,
        handle: *mut u64,
    ) -> i32;
    fn slate_xtx_bridge_kfd_userptr_abort(gem: u64, handle: u64);
    fn slate_xtx_bridge_kfd_userptr_publish(gem: u64, id: u64, drm_file: u64, handle: *mut u32) -> i32;
    fn slate_xtx_bridge_kfd_dmabuf_export(drm_file: u64, handle: u32, flags: u32) -> i32;
    fn slate_xtx_bridge_kfd_dmabuf_import(drm: u64, drm_file: u64, fd: u32, handle: *mut u32) -> i32;
    fn slate_xtx_bridge_kfd_dmabuf_info(drm: u64, fd: u32, id: *mut u64, size: *mut u64) -> i32;
    fn slate_xtx_bridge_kfd_smi_open() -> i32;
    fn slate_xtx_bridge_kfd_smi_emit(event: u32, tgid: u32, line: *const u8, length: u32);
    fn slate_xtx_bridge_kfd_current_comm(out: *mut u8);
    fn slate_xtx_bridge_kfd_pid_lookup(pid: u32, tgid: *mut u64, mm: *mut u64, traced: *mut u32, comm: *mut u8) -> i32;
    fn slate_xtx_bridge_kfd_event_file_get(fd: u32, filp: *mut u64) -> i32;
    fn slate_xtx_bridge_kfd_event_file_hold(filp: u64);
    fn slate_xtx_bridge_kfd_event_file_write(filp: u64);
    fn slate_xtx_bridge_kfd_svm_notifier_insert(
        owner: u64,
        tgid: u64,
        device: u32,
        file: u32,
        start: u64,
        last: u64,
        out: *mut u64,
    ) -> i32;
    fn slate_xtx_bridge_kfd_svm_stale(notifier: u64, seq: u64) -> u32;
    fn slate_xtx_bridge_kfd_hmm_read_lock(index: u32);
    fn slate_xtx_bridge_kfd_hmm_read_unlock(index: u32);
    fn slate_xtx_bridge_kfd_hmm_get(
        drm: u64,
        tgid: u64,
        device: u32,
        notifier: u64,
        user: u64,
        size: u64,
        out: *mut kfd::KfdHmm,
    ) -> i32;
    fn slate_xtx_bridge_kfd_pgmap_register(index: u32, drm: u64, bytes: u64, base_pfn: *mut u64) -> i32;
    fn slate_xtx_bridge_kfd_pgmap_unregister(index: u32);
    fn slate_xtx_bridge_kfd_svm_gc_queue(index: u32);
    fn slate_xtx_bridge_kfd_svm_gc_cancel(index: u32);
    fn slate_xtx_bridge_kfd_migrate(
        index: u32,
        tgid: u64,
        fault: u64,
        start: u64,
        count: u64,
        vram: *mut u64,
        slot: u32,
        first: u64,
        to_vram: u32,
    ) -> i64;
    fn slate_xtx_bridge_kfd_svm_notifier_remove(handle: u64);
    fn slate_xtx_bridge_kfd_svm_notifier_retire(handle: u64);
    fn slate_xtx_bridge_kfd_remote_access(tgid: u64, address: u64, buffer: *mut u8, length: u32, write: u32) -> i32;
    fn slate_xtx_bridge_kfd_traced_by_current(tgid: u64) -> u32;
    fn slate_xtx_bridge_kfd_checkpoint_capable() -> u32;
    fn slate_xtx_bridge_kfd_perfmon_capable() -> u32;
    fn slate_xtx_bridge_kfd_proc_add(owner: u64, parent: u64, pid: u32, context: u32, gpu_id: u32) -> u64;
    fn slate_xtx_bridge_kfd_proc_remove(handle: u64);
    fn slate_xtx_bridge_kfd_proc_queue_add(handle: u64, owner: u64, queue_id: u32) -> u64;
    fn slate_xtx_bridge_kfd_proc_queue_remove(handle: u64);
    fn slate_xtx_bridge_kfd_task_pid(tgid: u64) -> u32;
    fn slate_xtx_bridge_kfd_criu_dmabuf(drm_file: u64, handle: u32, flags: u32, file: *mut u64) -> i32;
    fn slate_xtx_bridge_kfd_fd_commit(fd: u32, file: u64, install: u32);
    fn slate_xtx_bridge_fence_watch(fence: u64, token: u64, watch: *mut u64) -> i32;
    fn slate_xtx_bridge_fence_unwatch(watch: u64);
    fn slate_xtx_bridge_syncobj_create_handle(drm_file: u64, fence: u64, handle: *mut u32) -> i32;
    fn slate_xtx_bridge_syncobj_create_fd(fence: u64, fd: *mut u32) -> i32;
    fn slate_xtx_bridge_sync_file_fd(fence: u64, fd: *mut u32) -> i32;
    fn slate_xtx_bridge_may_raise_priority(drm_file: u64) -> u32;
    fn slate_xtx_bridge_param_reserved_vram_mb() -> u32;
    fn slate_xtx_bridge_param_reserve_sysram_mb() -> u32;
    fn slate_xtx_bridge_current_tgid() -> u64;
    fn slate_xtx_bridge_reserve_privileges(drm_file: u64) -> u32;
    fn slate_xtx_bridge_dmem_register(pdev: u64, bytes: u64, handle: *mut u64) -> i32;
    fn slate_xtx_bridge_dmem_unregister(handle: u64);
    fn slate_xtx_bridge_dmem_charge(region: u64, bytes: u64, handle: *mut u64) -> i32;
    fn slate_xtx_bridge_dmem_uncharge(handle: u64);
    fn slate_xtx_bridge_dmem_protected(handle: u64) -> u32;
    fn slate_xtx_bridge_fence_reserve_create(count: u64) -> i32;
    fn slate_xtx_bridge_fence_reserve_destroy();
    fn slate_xtx_bridge_fence_reserve_available() -> u64;
    fn slate_xtx_bridge_drm_unmap_cpu(drm: u64);
    fn slate_xtx_bridge_log_timeout_owner(pid: u64);
    fn slate_xtx_bridge_drm_wedged(drm: u64, needs_rebind: u32, pid: u64) -> i32;
    fn slate_xtx_bridge_kill_process(pid: u64) -> i32;
    fn slate_xtx_bridge_coredump_write_page(page: u64, offset: u64, source: *const u8, length: u64) -> i32;
    fn slate_xtx_bridge_coredump_submit(pdev: u64, cookie: u64, pages: *const u64, page_count: u64, bytes: u64) -> i32;
    fn slate_xtx_bridge_pending_lock() -> u64;
    fn slate_xtx_bridge_pending_unlock(flags: u64);
    fn slate_xtx_bridge_memory_trylock(index: u32) -> i32;
    fn slate_xtx_bridge_param_lockup_timeout(buffer: *mut u8, capacity: u64) -> u64;
    fn slate_xtx_bridge_param_user_queue() -> i32;
    fn slate_xtx_bridge_recovery_work_queue(index: u32);
    fn slate_xtx_bridge_recovery_work_cancel(index: u32);
    fn slate_xtx_bridge_observe_attach(index: u32, drm: u64, cookie: u64, engines: u32, ras: u32) -> i32;
    fn slate_xtx_bridge_observe_ring_file(
        index: u32,
        key: u64,
        kind: u32,
        name: *const u8,
        length: u64,
        size: u64,
    ) -> i32;
    fn slate_xtx_bridge_real_seconds() -> u64;
    fn slate_xtx_bridge_observe_work_queue(index: u32);
    fn slate_xtx_bridge_observe_work_cancel(index: u32);
    fn slate_xtx_bridge_observe_detach(index: u32);
    fn slate_xtx_bridge_param_ras_enable() -> i32;
    fn slate_xtx_bridge_param_ras_mask() -> u32;
    fn slate_xtx_bridge_param_bad_page_threshold() -> i32;
}

#[panic_handler]
fn panic(_info: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: the bridge defines this non-returning kernel BUG handler.
    unsafe { slate_xtx_bridge_panic() }
}

/// Fixed-size line buffer; writes past the end are dropped.
struct LogLine {
    bytes: [u8; LOG_BUFFER_BYTES],
    length: usize,
}

impl Write for LogLine {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        let room = LOG_BUFFER_BYTES - self.length;
        let taken = text.len().min(room);

        self.bytes[self.length..self.length + taken].copy_from_slice(&text.as_bytes()[..taken]);
        self.length += taken;

        Ok(())
    }
}

#[inline(never)]
fn log(level: u32, arguments: fmt::Arguments<'_>) {
    let mut line = LogLine { bytes: [0; LOG_BUFFER_BYTES], length: 0 };
    let _ = line.write_fmt(arguments);

    // SAFETY: the pointer and length describe initialised bytes of line, which
    // outlives the call; the bridge copies them into the kernel log.
    unsafe { slate_xtx_bridge_log(level, line.bytes.as_ptr(), line.length as u64) }
}

/// Converts a bridge errno status into the core's result type.
pub(crate) fn status(code: i32) -> Result<(), Error> {
    if code < 0 {
        Err(Error::from_errno(code as i64))
    } else {
        Ok(())
    }
}

/// Converts a bridge status and out-handle into the core's result type.
fn handle_result(status_code: i32, handle: u64) -> Result<u64, Error> {
    status(status_code).map(|()| handle)
}

pub(crate) fn release(kind: OwnerKind, handle: u64) {
    // SAFETY: handle came from the matching create call and the owner type
    // releases it exactly once.
    unsafe {
        match kind {
            OwnerKind::PciEnable => slate_xtx_bridge_pci_disable(handle),
            OwnerKind::BarMapping => slate_xtx_bridge_unmap_bar(handle),
            OwnerKind::DrmDevice => slate_xtx_bridge_drm_unregister(handle),
            OwnerKind::KernelBuffer => slate_xtx_bridge_free_buffer(handle),
            OwnerKind::DisplayManager
            | OwnerKind::DisplayState
            | OwnerKind::DisplayAtomicState
            | OwnerKind::DcObject => display::release_object(kind, handle),
            // Run-time object kinds (tracker TD01) are freed by kernel/objects.rs.
            _ => objects::release(kind, handle),
        }
    }
}

/// The bytes of a kernel buffer handle.
pub(crate) fn buffer_slice<'a>(handle: u64) -> &'a mut [u8] {
    let (mut address, mut bytes) = (0u64, 0u64);

    // SAFETY: handle came from alloc_buffer, fetch_vfct or fetch_rom and is owned by a
    // live KernelBuffer owner; the bridge reports its data pointer and exact size.
    unsafe {
        slate_xtx_bridge_buffer_view(handle, &mut address, &mut bytes);
        core::slice::from_raw_parts_mut(address as *mut u8, bytes as usize)
    }
}

/// Reinterprets a kernel buffer as dwords; kvzalloc data after the 8-byte size is 8-aligned.
pub(crate) fn dword_slice<'a>(handle: u64) -> &'a mut [u32] {
    let bytes = buffer_slice(handle);

    // SAFETY: the data is 8-byte aligned (see above) and the length is rounded down to
    // whole dwords, so every u32 lies inside the allocation.
    unsafe { core::slice::from_raw_parts_mut(bytes.as_mut_ptr() as *mut u32, bytes.len() / 4) }
}

/// AtomCard for one mapped register BAR; every access is one bridge call.
pub(crate) struct KernelCard {
    pub(crate) bar: u64,
}

impl AtomCard for KernelCard {
    fn reg_read(&mut self, dword: u32) -> Result<u32, Error> {
        require_present(self.bar)?;
        let mut value = 0;
        // SAFETY: bar is the register mapping owned by the probing device; the bridge
        // bounds-checks dword against the BAR.
        let status = unsafe { slate_xtx_bridge_mmio_read32(self.bar, dword, &mut value) };

        handle_result(status, value as u64).map(|value| value as u32)
    }

    fn reg_write(&mut self, dword: u32, value: u32) -> Result<(), Error> {
        require_present(self.bar)?;
        // SAFETY: as above.
        let status = unsafe { slate_xtx_bridge_mmio_write32(self.bar, dword, value) };

        handle_result(status, 0).map(|_| ())
    }

    fn delay_us(&mut self, microseconds: u32) {
        // SAFETY: a plain kernel delay; probe runs in process context.
        unsafe { slate_xtx_bridge_delay_us(microseconds) }
    }

    fn sleep_ms(&mut self, milliseconds: u32) {
        // SAFETY: as above.
        unsafe { slate_xtx_bridge_sleep_ms(milliseconds) }
    }

    fn now_ms(&mut self) -> u64 {
        // SAFETY: reads the monotonic clock.
        unsafe { slate_xtx_bridge_monotonic_ms() }
    }
}

/// ProbeBridge for one pci_dev, valid only for the duration of the probe call.
pub(crate) struct KernelProbe {
    pub(crate) pdev: u64,
}

impl ProbeBridge for KernelProbe {
    fn enable_device(&mut self) -> Result<u64, Error> {
        let mut handle = 0;
        // SAFETY: pdev is the live pci_dev the bridge passed to this probe call.
        let status = unsafe { slate_xtx_bridge_pci_enable(self.pdev, &mut handle) };

        handle_result(status, handle)
    }

    fn map_bar(&mut self, bar: u32, write_combined: bool) -> Result<u64, Error> {
        let mut handle = 0;
        // SAFETY: as above; the bridge validates the BAR index against the device.
        let status = unsafe { slate_xtx_bridge_map_bar(self.pdev, bar, write_combined as u32, &mut handle) };

        handle_result(status, handle)
    }

    fn vram_bar_facts(&mut self) -> Result<VramBarFacts, Error> {
        let (mut length, mut possible_sizes, mut root_window) = (0, 0, 0);
        // SAFETY: pdev is the live pci_dev of this probe; the outputs are local variables.
        let status =
            unsafe { slate_xtx_bridge_vram_bar_facts(self.pdev, &mut length, &mut possible_sizes, &mut root_window) };

        handle_result(status, 0)?;
        Ok(VramBarFacts { length, possible_sizes, root_window_above_4g: root_window != 0 })
    }

    fn resize_vram_bar(&mut self, size_index: u32) -> Result<(), Error> {
        // SAFETY: pdev is live and probe calls this before BARs 0 and 2 are mapped.
        let status = unsafe { slate_xtx_bridge_resize_vram_bar(self.pdev, size_index) };

        handle_result(status, 0).map(|_| ())
    }

    fn mmio_read32(&mut self, bar: u64, dword: u32) -> Result<u32, Error> {
        require_present(bar)?;
        let mut value = 0;
        // SAFETY: bar is a live mapping owned by this probe; the bridge bounds-checks dword.
        let status = unsafe { slate_xtx_bridge_mmio_read32(bar, dword, &mut value) };

        handle_result(status, value as u64).map(|value| value as u32)
    }

    fn mmio_write32(&mut self, bar: u64, dword: u32, value: u32) -> Result<(), Error> {
        require_present(bar)?;
        // SAFETY: as above.
        let status = unsafe { slate_xtx_bridge_mmio_write32(bar, dword, value) };

        handle_result(status, 0).map(|_| ())
    }

    fn log_info(&mut self, message: fmt::Arguments<'_>) {
        log(LOG_INFO, message);
    }

    fn trace_pm(&mut self, stage: &str) {
        power::trace_pm(format_args!("{}", stage));
    }

    fn mmio_set_indirect(&mut self, bar: u64, index_dword: u32, data_dword: u32) -> Result<(), Error> {
        require_present(bar)?;
        // SAFETY: bar is a live mapping owned by this probe; the bridge checks both dwords.
        let status = unsafe { slate_xtx_bridge_mmio_set_indirect(bar, index_dword, data_dword) };

        handle_result(status, 0).map(|_| ())
    }

    fn mmio_fill64(&mut self, bar: u64, offset: u64, value: u64, count: u64) -> Result<(), Error> {
        require_present(bar)?;
        // SAFETY: bar is a live mapping owned by this probe; the bridge bounds-checks the range.
        let status = unsafe { slate_xtx_bridge_mmio_fill64(bar, offset, value, count) };

        handle_result(status, 0).map(|_| ())
    }

    fn mmio_write_bytes(&mut self, bar: u64, offset: u64, source: &[u8]) -> Result<(), Error> {
        require_present(bar)?;
        // SAFETY: bar is a live mapping owned by this probe; source is valid for its length
        // and the bridge bounds-checks the range.
        let status = unsafe { slate_xtx_bridge_mmio_copy_to(bar, offset, source.as_ptr(), source.len() as u64) };

        handle_result(status, 0).map(|_| ())
    }

    fn mmio_read_bytes(&mut self, bar: u64, offset: u64, destination: &mut [u8]) -> Result<(), Error> {
        require_present(bar)?;
        // SAFETY: as above; destination is writable for its length and not aliased.
        let length = destination.len() as u64;
        let status = unsafe { slate_xtx_bridge_mmio_copy_from(bar, offset, destination.as_mut_ptr(), length) };

        handle_result(status, 0).map(|_| ())
    }

    fn doorbell_write(&mut self, bar: u64, index: u32, value: u64, wide: bool) -> Result<(), Error> {
        require_present(bar)?;
        // SAFETY: bar is the live doorbell mapping of this device; the bridge bounds-checks index.
        let status = unsafe { slate_xtx_bridge_doorbell_write(bar, index, value, wide as u32) };

        handle_result(status, 0).map(|_| ())
    }

    fn set_bus_master(&mut self) -> Result<(), Error> {
        // SAFETY: pdev is the live, enabled pci_dev of this device.
        let status = unsafe { slate_xtx_bridge_pci_set_master(self.pdev) };

        handle_result(status, 0).map(|_| ())
    }

    fn bar_start(&mut self, bar: u32) -> Result<u64, Error> {
        let mut start = 0;
        // SAFETY: pdev is the live pci_dev of this device; the output is a local.
        let status = unsafe { slate_xtx_bridge_bar_start(self.pdev, bar, &mut start) };

        handle_result(status, start)
    }

    fn aspm_facts(&mut self) -> Result<AspmFacts, Error> {
        let (mut link, mut ltr, mut intel, mut model) = (0, 0, 0, 0);
        // SAFETY: as above; the outputs are locals.
        let status = unsafe { slate_xtx_bridge_aspm_facts(self.pdev, &mut link, &mut ltr, &mut intel, &mut model) };

        handle_result(status, 0)?;
        Ok(AspmFacts { link_enabled: link != 0, ltr_path: ltr != 0, cpu_intel: intel != 0, cpu_model: model })
    }

    fn register_drm(&mut self, cookie: u64) -> Result<u64, Error> {
        let mut handle = 0;
        // SAFETY: as above; cookie is a plain slot number the bridge stores.
        let status = unsafe { slate_xtx_bridge_drm_register(self.pdev, cookie, &mut handle) };

        handle_result(status, handle)
    }

    fn display_supported(&self) -> bool {
        true
    }

    fn display_create(&mut self, setup: &DisplaySetup) -> Result<u64, Error> {
        display::create(setup)
    }

    fn display_op(&mut self, manager: u64, op: DisplayOp, argument: u64) -> Result<u64, Error> {
        let mut result = 0;
        // SAFETY: manager is the live display manager the display block owns.
        let status = unsafe { slate_xtx_bridge_display_op(manager, op as u32, argument, &mut result) };

        handle_result(status, result)
    }

    fn display_teardown(&mut self, cookie: u64) {
        display::teardown(cookie);
    }

    fn pci_location(&mut self) -> Result<PciLocation, Error> {
        let (mut bus, mut slot, mut function) = (0, 0, 0);
        // SAFETY: pdev is the live pci_dev of this probe; the outputs are locals.
        let status = unsafe { slate_xtx_bridge_pci_location(self.pdev, &mut bus, &mut slot, &mut function) };

        handle_result(status, 0)?;
        Ok(PciLocation { firmware_bus: bus as u8, slot: slot as u8, function: function as u8, vendor: 0, device: 0 })
    }

    fn fetch_vfct(&mut self) -> Result<u64, Error> {
        let mut handle = 0;
        // SAFETY: the bridge copies the ACPI table into a new buffer this probe will own.
        let status = unsafe { slate_xtx_bridge_fetch_vfct(&mut handle) };

        handle_result(status, handle)
    }

    fn fetch_rom(&mut self) -> Result<u64, Error> {
        let mut handle = 0;
        // SAFETY: pdev is live; the bridge copies the ROM into a new buffer.
        let status = unsafe { slate_xtx_bridge_fetch_rom(self.pdev, &mut handle) };

        handle_result(status, handle)
    }

    fn fetch_platform_rom(&mut self) -> Result<u64, Error> {
        let mut handle = 0;
        // SAFETY: pdev is live; the bridge copies the platform ROM into a new buffer.
        let status = unsafe { slate_xtx_bridge_fetch_platform_rom(self.pdev, &mut handle) };

        handle_result(status, handle)
    }

    fn fetch_atrm(&mut self, bytes: u64, page: u32) -> Result<u64, Error> {
        let mut handle = 0;
        // SAFETY: the bridge evaluates ACPI ATRM into a new buffer of bytes.
        let status = unsafe { slate_xtx_bridge_fetch_atrm(bytes, page, &mut handle) };

        handle_result(status, handle)
    }

    fn vbios_facts(&mut self) -> Result<VbiosFacts, Error> {
        let (mut removable, mut prefer_rom) = (0, 0);
        // SAFETY: pdev is live; the outputs are locals.
        let status = unsafe { slate_xtx_bridge_vbios_facts(self.pdev, &mut removable, &mut prefer_rom) };

        handle_result(status, 0)?;
        Ok(VbiosFacts { removable: removable != 0, prefer_rom: prefer_rom != 0 })
    }

    fn discovery_file_requested(&self) -> bool {
        // SAFETY: reads a module parameter.
        unsafe { slate_xtx_bridge_param_discovery_file() != 0 }
    }

    type Objects = objects::KernelObjects;

    fn objects(&self) -> objects::KernelObjects {
        objects::KernelObjects { pdev: self.pdev, release }
    }

    fn buffer_mut(&mut self, handle: u64) -> &mut [u8] {
        buffer_slice(handle)
    }

    fn alloc_buffer(&mut self, bytes: usize) -> Result<u64, Error> {
        recovery::note_general_allocation();
        let mut handle = 0;
        // SAFETY: allocates a new zeroed buffer this probe will own.
        let status = unsafe { slate_xtx_bridge_alloc_buffer(bytes as u64, &mut handle) };

        handle_result(status, handle)
    }

    fn buffer(&self, handle: u64) -> &[u8] {
        buffer_slice(handle)
    }

    fn with_atom_access<T>(&mut self, run: impl FnOnce(&mut Self) -> T) -> Result<T, Error> {
        let index = scope_of_pdev(self.pdev).ok_or(Error::NoDevice)?;
        display::with_post_access(index, || run(self))
    }

    fn post_buffers(&mut self, vbios: u64, scratch: u64, workspace: u64) -> (&[u8], &mut [u32], &mut [u32]) {
        (buffer_slice(vbios), dword_slice(scratch), dword_slice(workspace))
    }

    type Card = KernelCard;

    fn atom_card(&self, bar: u64) -> KernelCard {
        KernelCard { bar }
    }

    fn release_fn(&self) -> ReleaseFn {
        release
    }

    fn scope(&self) -> Option<usize> {
        scope_of_pdev(self.pdev)
    }

    fn power_params(&self) -> slate_xtx::power::PowerParams {
        // SAFETY: read-only module parameter getters.
        unsafe {
            slate_xtx::power::PowerParams {
                runpm: slate_xtx_bridge_param_runpm(),
                pp_feature_mask: slate_xtx_bridge_param_ppfeaturemask(),
                cg_mask: slate_xtx_bridge_param_cg_mask(),
                pg_mask: slate_xtx_bridge_param_pg_mask(),
            }
        }
    }

    fn monotonic_ms(&mut self) -> u64 {
        // SAFETY: a plain clock read.
        unsafe { slate_xtx_bridge_monotonic_ms() }
    }

    fn pcie_link_caps(&mut self) -> (u8, u8) {
        let (mut gen, mut width) = (0, 0);
        // SAFETY: pdev is live; the outputs are locals.
        unsafe { slate_xtx_bridge_pcie_link_caps(self.pdev, &mut gen, &mut width) };
        (gen as u8, width as u8)
    }

    fn ac_power(&mut self) -> bool {
        // SAFETY: power_supply_is_system_supplied takes no device state.
        unsafe { slate_xtx_bridge_ac_power() != 0 }
    }

    fn resuming_from_s3(&self) -> bool {
        power::resuming_from_s3(self.pdev)
    }

    fn pci_save_state(&mut self) -> Result<(), Error> {
        // SAFETY: pdev is the live bound pci_dev during resume.
        let status = unsafe { slate_xtx_bridge_pci_save_state(self.pdev) };
        if status < 0 { Err(Error::from_errno(status as i64)) } else { Ok(()) }
    }

    fn pci_restore_state(&mut self) {
        // SAFETY: pdev is the live bound pci_dev during resume.
        unsafe { slate_xtx_bridge_pci_restore_state(self.pdev) };
    }

    fn vcnfw_log(&self) -> bool {
        // SAFETY: reads a module parameter.
        unsafe { slate_xtx_bridge_param_vcnfw_log() != 0 }
    }
}

const SLOT_FREE: u8 = 0;
const SLOT_BUSY: u8 = 1;
const SLOT_BOUND: u8 = 2;

/// One bound device. The state word gives exclusive access to both cells; the
/// discovery buffer is static so probe never allocates or puts 10 KiB on the stack.
struct Slot {
    state: AtomicU8,
    device: UnsafeCell<ProbedDevice>,
    discovery: UnsafeCell<[u8; DISCOVERY_TMR_SIZE]>,
}

// SAFETY: the cells are touched only by the thread that moved a free slot to
// SLOT_BUSY (probe), or by the holder of the slot's device lock while it is bound.
unsafe impl Sync for Slot {}

impl Slot {
    const fn new() -> Slot {
        Slot {
            state: AtomicU8::new(SLOT_FREE),
            device: UnsafeCell::new(ProbedDevice::empty()),
            discovery: UnsafeCell::new([0; DISCOVERY_TMR_SIZE]),
        }
    }
}

static SLOTS: [Slot; MAX_DEVICES] = [const { Slot::new() }; MAX_DEVICES];

/// Each bound slot's IH work item handle; zero when none.
static IRQ_WORK: [AtomicU64; MAX_DEVICES] = [const { AtomicU64::new(0) }; MAX_DEVICES];

fn queue_irq_work(index: usize) {
    let work = IRQ_WORK[index].load(Ordering::Acquire);

    if work != 0 {
        let mut objects = objects::KernelObjects { pdev: 0, release };
        objects.queue_work(work);
    }
}

/// The interrupt thread (process context): serve the device, as amdgpu_irq_handler does.
fn irq_thread(cookie: u64) -> bool {
    match slot_index(cookie) {
        Some(index) if IRQ_WORK[index].load(Ordering::Acquire) != 0 => irq_bottom_half(cookie),
        _ => false,
    }
}

/// Drains IH and runs the scheduler under the device lock. Runs on the interrupt thread
/// and, for wake-ups that are not interrupts (a dependency signalled, a timer), on the
/// work item. Remove frees both with the lock released, so waiting for it here is safe.
fn irq_bottom_half(cookie: u64) -> bool {
    let index = match slot_index(cookie) {
        Some(index) => index,
        None => return false,
    };
    // SAFETY: index is below MAX_DEVICES; both callers run in process context.
    if unsafe { slate_xtx_bridge_device_lock(index as u32) } < 0 {
        return false;
    }

    let slot = &SLOTS[index];
    let mut faults = [None; VM_FAULT_QUEUE];
    let mut cp_faults = [None; CP_FAULT_QUEUE];
    let mut smu_events = [None; SMU_EVENT_QUEUE];
    let mut ras_fault = None;
    let mut kfd_pending = false;

    if slot.state.load(Ordering::Acquire) == SLOT_BOUND {
        // SAFETY: the device lock is held and the slot is bound.
        let device = unsafe { &mut *slot.device.get() };
        let mut bridge = KernelProbe { pdev: device.objects.handle(ProbeStage::PciEnabled).unwrap_or(0) };
        if let Err(error) = service_interrupts(&mut bridge, device) {
            log(LOG_WARNING, format_args!("interrupt service failed: {:?}", error));
        }
        video::begin_use(&mut bridge, device);
        faults = device.irq_stats.take_vm_faults();
        cp_faults = device.irq_stats.take_cp_faults();
        if cp_faults.iter().flatten().any(|fault| fault.ring == Some(slate_xtx::submit::state::RING_GFX0)) {
            if let Some(job) = device
                .sched
                .oldest_inflight(&device.submit, slate_xtx::submit::state::RING_GFX0)
                .filter(|job| device.sched.gfx_cp_fault(&device.submit, job.slot))
            {
                let already = device.recovery.coredump.gfx_headers_attempted
                    && device.recovery.coredump.gfx_headers_seq == Some(job.hw_seq);
                if !already {
                    recovery::capture_gfx_headers(index, &mut bridge, device, Some(job.hw_seq));
                }
            }
        }
        smu_events = device.irq_stats.take_smu_events();
        ras_fault = device.irq_stats.take_ras_fault();
        kfd_pending = !device.irq_stats.kfd.is_empty();
        display::stash_irqs(index, device);
        recovery::refresh_watchdog_locked(index, device);
        irq::arm(index, device);
        power::poll(index, device);
        video::poll(index, device);
    }

    // SAFETY: releases the lock taken above.
    unsafe { slate_xtx_bridge_device_unlock(index as u32) };

    // The memory lock is taken before the device lock elsewhere, so faults are only
    // queued here, after the device lock is dropped, for the memory work to record.
    report_vm_faults(index, &faults);
    // KFD signals and faults go to the KFD work, which takes its own lock first (M15).
    kfd::irq_pending(index, kfd_pending);
    irq::report_smu_events(index, &smu_events);
    report_recovery_irqs(index, ras_fault, &cp_faults);

    // Display vectors go to kernel/dm without the device lock: DC acknowledges them and
    // DRM sends the vblank and flip events (M10).
    display::deliver_irqs(index);

    true
}

static CP_FAULT_LOG_COUNT: [core::sync::atomic::AtomicU32; MAX_DEVICES] =
    [const { core::sync::atomic::AtomicU32::new(0) }; MAX_DEVICES];

#[inline(never)]
fn report_recovery_irqs(
    index: usize,
    ras_fault: Option<slate_xtx::submit::irq::RasFault>,
    cp_faults: &[Option<slate_xtx::submit::irq::Fault>; CP_FAULT_QUEUE],
) {
    if let Some(ras) = ras_fault.filter(|ras| ras.source == slate_xtx::submit::irq::RasSource::DfEcc) {
        // The UMC ECC interrupt resets only for uncorrectable errors (amdgpu_umc).
        observe::ecc_interrupt(index, ras);
        return;
    }
    if let Some(ras) = ras_fault {
        log(
            LOG_ERROR,
            format_args!(
                "fatal RAS interrupt {:?} (client {:#x} src {}); scheduling reset",
                ras.source, ras.client_id, ras.src_id
            ),
        );
        recovery::schedule_ras_reset(index, ras);
        return;
    }

    for fault in cp_faults.iter().flatten() {
        let count = CP_FAULT_LOG_COUNT[index].fetch_add(1, Ordering::Relaxed) + 1;
        if count <= 8 || count.is_multiple_of(64) {
            log(
                LOG_WARNING,
                format_args!(
                    "CP fault {:?} (#{}) me={} pipe={} queue={} ring={:?} vmid={} pasid={} iv={:x?}",
                    fault.kind, count, fault.me, fault.pipe, fault.queue, fault.ring, fault.vmid, fault.pasid,
                    fault.src_data
                ),
            );
        }
    }
}

#[inline(never)]
fn report_vm_faults(index: usize, faults: &[Option<VmFault>; VM_FAULT_QUEUE]) {
    // SAFETY: reads the monotonic clock.
    let now_ms = unsafe { slate_xtx_bridge_monotonic_ms() };

    for fault in faults.iter().flatten() {
        let hub = if fault.mmhub { VMHUB_MM } else { VMHUB_GFX };
        crate::memory::queue_vm_fault(index, fault.vm_id, fault.address, fault.status, hub, now_ms);
    }
}

/// The vmhub numbers INFO GPUVM_FAULT reports (AMDGPU_GFXHUB(0), AMDGPU_MMHUB0(0)).
const VMHUB_GFX: u32 = 0;
const VMHUB_MM: u32 = 8;

/// Runs f on a bound device under its device lock; None when the slot is not bound.
/// Process context only; never called with the device lock already held.
pub(crate) fn with_device<R>(index: usize, f: impl FnOnce(&mut KernelProbe, &mut ProbedDevice) -> R) -> Option<R> {
    let slot = SLOTS.get(index)?;

    // SAFETY: index is below MAX_DEVICES; process context may sleep.
    if unsafe { slate_xtx_bridge_device_lock(index as u32) } < 0 {
        return None;
    }

    let result = if slot.state.load(Ordering::Acquire) == SLOT_BOUND {
        // SAFETY: the device lock is held and the slot is bound, so this thread alone
        // uses the device until the lock is released.
        let device = unsafe { &mut *slot.device.get() };
        let mut bridge = KernelProbe { pdev: device.objects.handle(ProbeStage::PciEnabled).unwrap_or(0) };
        Some(f(&mut bridge, device))
    } else {
        None
    };

    // SAFETY: releases the lock taken above.
    unsafe { slate_xtx_bridge_device_unlock(index as u32) };
    result
}

/// Like with_device, but fails with Busy at once when the device lock is held, for
/// deferred work that must not wait on a thread that may be waiting on it.
pub(crate) fn try_with_device<R>(
    index: usize,
    f: impl FnOnce(&mut KernelProbe, &mut ProbedDevice) -> R,
) -> Result<Option<R>, Error> {
    let slot = SLOTS.get(index).ok_or(Error::NoDevice)?;

    // SAFETY: index is below MAX_DEVICES.
    if unsafe { slate_xtx_bridge_device_trylock(index as u32) } < 0 {
        return Err(Error::Busy);
    }

    let result = if slot.state.load(Ordering::Acquire) == SLOT_BOUND {
        // SAFETY: the device lock is held and the slot is bound.
        let device = unsafe { &mut *slot.device.get() };
        let mut bridge = KernelProbe { pdev: device.objects.handle(ProbeStage::PciEnabled).unwrap_or(0) };
        Some(f(&mut bridge, device))
    } else {
        None
    };

    // SAFETY: releases the lock taken above.
    unsafe { slate_xtx_bridge_device_unlock(index as u32) };
    Ok(result)
}

/// TD03: the BAR mappings of each bound slot, and whether its device is gone (surprise
/// removal). Every MMIO and doorbell access checks this token first; a gone device's
/// accesses fail with ENODEV instead of reading all-ones or writing into nothing.
static SLOT_BARS: [[AtomicU64; 3]; MAX_DEVICES] = [const { [const { AtomicU64::new(0) }; 3] }; MAX_DEVICES];
static SLOT_GONE: [AtomicBool; MAX_DEVICES] = [const { AtomicBool::new(false) }; MAX_DEVICES];

/// NoDevice when bar belongs to a device that has gone away. Out of line: every MMIO
/// access calls it, and its loop would otherwise widen each caller's frame.
#[inline(never)]
pub(crate) fn require_present(bar: u64) -> Result<(), Error> {
    let gone = SLOT_BARS.iter().zip(SLOT_GONE.iter()).any(|(bars, gone)| {
        gone.load(Ordering::Acquire) && bars.iter().any(|mapped| bar != 0 && mapped.load(Ordering::Acquire) == bar)
    });

    if gone {
        Err(Error::NoDevice)
    } else {
        Ok(())
    }
}

/// The pci_dev of each bound slot, so objects a bridge creates count in its scope (TD01).
static SLOT_PDEVS: [AtomicU64; MAX_DEVICES] = [const { AtomicU64::new(0) }; MAX_DEVICES];

/// The device slot whose pci_dev this is, for owner scopes.
#[inline(never)]
pub(crate) fn scope_of_pdev(pdev: u64) -> Option<usize> {
    if pdev == 0 {
        return None;
    }

    SLOT_PDEVS.iter().position(|slot| slot.load(Ordering::Acquire) == pdev)
}

/// The device slot of a cookie, for the submodules.
pub(crate) fn device_index(cookie: u64) -> Option<usize> {
    slot_index(cookie)
}

/// Queues the device's interrupt work, which also runs the scheduler (fence wakeups).
pub(crate) fn wake_device(index: usize) {
    if index < MAX_DEVICES {
        queue_irq_work(index);
    }
}

fn claim_free_slot() -> Option<usize> {
    SLOTS.iter().position(|slot| {
        slot.state.compare_exchange(SLOT_FREE, SLOT_BUSY, Ordering::Acquire, Ordering::Relaxed).is_ok()
    })
}

pub(crate) fn slot_index(cookie: u64) -> Option<usize> {
    (cookie as usize).checked_sub(1).filter(|index| *index < MAX_DEVICES)
}

/// Logs the claimed card's IP count and the version of each block Slate requires.
fn report_ip_map(bound: &ProbedDevice) {
    log(
        LOG_INFO,
        format_args!(
            "claimed Navi 31: {} MiB VRAM ({} MiB visible), {} IP instances, GRBM_STATUS {:#010x}",
            bound.vram_size >> MIB_SHIFT,
            bound.visible_vram_size >> MIB_SHIFT,
            bound.ip_map.entries().len(),
            bound.grbm_status
        ),
    );

    if let Some(image) = bound.vbios {
        log(
            LOG_INFO,
            format_args!("VBIOS from {:?}, {} bytes; posted by driver: {}", image.source, image.length, bound.posted),
        );
    }

    if let Some((size_index, result)) = bound.vram_bar_resize {
        log(LOG_INFO, format_args!("VRAM BAR resize to index {}: {:?}", size_index, result));
    }

    // FW02 and FW04 acceptance read these: each bootloader stage, the sOS, the TMR and
    // how many ucode images PSP accepted; the debugfs firmware file has the details.
    let psp = &bound.psp;
    for (stage, result) in psp.stage_results() {
        log(LOG_INFO, format_args!("PSP bootloader {:?}: {:?}", stage, result));
    }

    let loaded = psp.loaded.iter().flatten().count();
    let (tmr_offset, tmr_size) = psp.tmr.unwrap_or((0, 0));
    log(
        LOG_INFO,
        format_args!(
            "PSP sOS {:#x}, TMR {} KiB at VRAM {:#x}, {} ucode images loaded",
            psp.sos_version,
            tmr_size >> KIB_SHIFT,
            tmr_offset,
            loaded
        ),
    );

    for required in NAVI31_IP_SET.iter() {
        let instances = bound.ip_map.entries().iter().filter(|entry| entry.hw_id == required.hw_id);

        for entry in instances {
            let version = entry.version;
            log(
                LOG_INFO,
                format_args!(
                    "  hw_id {} instance {}: {}.{}.{}{}",
                    entry.hw_id,
                    entry.instance,
                    version.major,
                    version.minor,
                    version.revision,
                    if entry.harvested { " (harvested)" } else { "" }
                ),
            );
        }
    }
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_init() -> i32 {
    log(LOG_INFO, format_args!("core loaded; binds only 1002:744C through driver_override"));

    // Reserved job fences (M06 RS01); without them fences still come from the slab.
    reserve::module_init();

    0
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_exit() {
    // Late deferred work can no longer create owners once the report runs.
    slate_xtx::owners::close_admission();
    reserve::module_exit();

    let mut from = 0;

    while let Some((index, kind, count)) = next_leak(from) {
        log(LOG_ERROR, format_args!("leak at unload: {} live {}", count, kind.name()));
        from = index + 1;
    }
}

/// The first step of remove (TD03): marks a device the PCI core can no longer reach as
/// gone, then unplugs DRM outside the device lock, as drm_dev_unplug waits for ioctls.
fn unplug(index: usize) {
    let (pdev, drm) =
        with_device(index, |bridge, device| (bridge.pdev, device.objects.handle(ProbeStage::DrmRegistered)))
            .unwrap_or((0, None));

    // SAFETY: pdev is the bound pci_dev, still referenced by the PCI core during remove.
    if pdev != 0 && unsafe { slate_xtx_bridge_pci_present(pdev) } == 0 {
        log(LOG_WARNING, format_args!("device {} is gone; remove skips the hardware", index));
        SLOT_GONE[index].store(true, Ordering::Release);
    }

    if let Some(drm) = drm {
        // SAFETY: drm is the registered drm_device; the later unregister skips the unplug.
        unsafe { slate_xtx_bridge_drm_unplug(drm) };
    }
}

/// Names the objects a device still holds after its teardown (TD01). After remove,
/// files left open may still hold GEM objects and fences until they close; anything
/// else is that device's leak, and module unload reports what is left in the end.
fn report_scope(index: usize, when: &str) {
    let mut from = 0;

    while let Some((kind_index, kind, count)) = slate_xtx::owners::next_scoped_leak(index, from) {
        log(LOG_WARNING, format_args!("device {} after {}: {} live {}", index, when, count, kind.name()));
        from = kind_index + 1;
    }
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_probe(pdev: u64, vendor: u16, device_id: u16, revision: u8) -> i64 {
    let identity = PciIdentity { vendor, device: device_id, revision };

    let index = match claim_free_slot() {
        Some(index) => index,
        None => return Error::Busy.to_errno() as i64,
    };

    let cookie = index as u64 + 1;
    // SAFETY: the PCI probe owns pdev and clears its drvdata on any error.
    unsafe { slate_xtx_bridge_pci_set_cookie(pdev, cookie) };
    let mut bridge = KernelProbe { pdev };
    SLOT_PDEVS[index].store(pdev, Ordering::Release);

    // SAFETY: this thread owns the slot (SLOT_BUSY), so nothing else uses its cells.
    let (discovery, device) = unsafe { (&mut *SLOTS[index].discovery.get(), &mut *SLOTS[index].device.get()) };

    match probe(&mut bridge, identity, cookie, discovery, device) {
        Ok(()) => {
            report_ip_map(device);
            let stages = [ProbeStage::RegistersMapped, ProbeStage::VramMapped, ProbeStage::DoorbellsMapped];
            for (cell, stage) in SLOT_BARS[index].iter().zip(stages) {
                cell.store(device.objects.handle(stage).unwrap_or(0), Ordering::Release);
            }
            SLOT_GONE[index].store(false, Ordering::Release);

            // The reserve comes first: the emergency pool and the dmem region the memory
            // manager charges against (M06).
            let vram_bytes = device.mc_layout.map(|layout| layout.real_vram_size).unwrap_or(0);
            if let Err(failure) = reserve::attach(index, cookie, pdev, vram_bytes) {
                log(LOG_WARNING, format_args!("reserve not complete: {:?}", failure));
            }

            let memory = memory::attach(index, cookie, pdev, device);
            if let Err(failure) = memory {
                log(LOG_WARNING, format_args!("memory manager not started: {:?}", failure));
            }

            // Interrupts are optional: without them fences are polled.
            match install_interrupts(&mut bridge, device, irq_thread, irq_bottom_half, cookie) {
                Ok(work) => IRQ_WORK[index].store(work, Ordering::Release),
                Err(error) => log(LOG_WARNING, format_args!("no interrupts ({:?}); fences will be polled", error)),
            }
            irq::attach(index);

            if let Err(error) = recovery::attach(index, cookie, pdev, device) {
                log(LOG_WARNING, format_args!("recovery watchdog not started: {:?}", error));
            }

            // User queues follow the user_queue policy recovery resolved (M12).
            if let Err(error) = userq::attach(index, device) {
                log(LOG_WARNING, format_args!("user queues not started: {:?}", error));
            }

            // Power files, hwmon, runtime PM and the first GFXOFF delay (M09).
            let runpm = power::attach(index, cookie, pdev, device);
            // The video idle work and the VCN firmware log files (M11).
            video::attach(index, device);
            // The upstream debugfs files, reset masks and RAS (M14).
            observe::attach(index, cookie, &mut bridge, device);

            let drm = device.objects.handle(ProbeStage::DrmRegistered);
            SLOTS[index].state.store(SLOT_BOUND, Ordering::Release);

            // A desktop DRM node needs working GEM. Report registration failures
            // to PCI so the boot service cannot mistake a failed probe for success.
            let published = memory.and_then(|()| {
                let drm = drm.ok_or(Error::NoDevice)?;
                // SAFETY: drm is the live device this probe owns.
                let rc = unsafe { slate_xtx_bridge_drm_publish(drm, cookie) };
                if rc < 0 { Err(Error::from_errno(rc as i64)) } else { Ok(()) }
            });
            power::finish_probe(index, pdev, runpm, published.is_ok());
            if let Err(error) = published {
                log(LOG_WARNING, format_args!("DRM startup failed: {:?}", error));
                slate_xtx_rust_remove(cookie);
                return error.to_errno() as i64;
            }

            // KFD builds its view of the bound device on its own work (M15).
            kfd::attach(index);

            // Vectors written before the handler existed are drained once now.
            queue_irq_work(index);

            cookie as i64
        }
        Err(failure) => {
            log(LOG_WARNING, format_args!("{:04x}:{:04x} not claimed: {:?}", vendor, device_id, failure));
            report_scope(index, "failed probe");
            SLOT_PDEVS[index].store(0, Ordering::Release);
            SLOTS[index].state.store(SLOT_FREE, Ordering::Release);

            failure.to_errno() as i64
        }
    }
}

/// Each teardown step is logged before it runs, so a remove that hangs names its step
/// (amdgpu prints "finishing device" and "ttm finalized" the same way).
fn remove_step(step: &str) {
    log(LOG_INFO, format_args!("remove: {}", step));
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_remove(cookie: u64) {
    let index = match slot_index(cookie) {
        Some(index) => index,
        None => return,
    };

    let slot = &SLOTS[index];

    // TD03, amdgpu_pci_remove: a device that vanished (eGPU or surprise removal) is
    // never touched again; then DRM is unplugged first, so new ioctls get ENODEV and
    // the remove waits for running ones. Open files stay valid until closed.
    remove_step("unplug");
    unplug(index);

    // The observability files go first: their reads take the device lock and reset it.
    remove_step("observe");
    observe::detach(index);
    // Recovery timer and work stop first so no reset races with remove; a running
    // reset is waited for (cancel_work_sync), so remove never tears down under it.
    remove_step("recovery");
    recovery::detach(index);
    // The device is held awake and the power files go before anything they read.
    remove_step("power");
    power::detach(index);
    remove_step("video");
    video::detach(index);

    // KFD processes let the device go first; their queues and buffers follow below (M15).
    remove_step("kfd");
    kfd::detach(index);
    // User queues give their kernel pages back while memory is still there (M12).
    remove_step("userq");
    userq::detach(index);
    // Buffers go first, before the device lock (memory before device is the lock
    // order); files still open see ENODEV from then on.
    remove_step("memory");
    memory::detach(index);
    remove_step("reserve");
    reserve::detach(index);
    remove_step("submit");
    submit::detach(index);
    remove_step("irq");
    irq::detach(index);

    // A reset or an ioctl holding the device is waited for by the lock, so remove never
    // skips a bound device. A second remove, or one for a slot never bound, returns.
    // SAFETY: index is below MAX_DEVICES; remove runs in process context.
    unsafe { slate_xtx_bridge_device_lock(index as u32) };
    if slot.state.compare_exchange(SLOT_BOUND, SLOT_BUSY, Ordering::Acquire, Ordering::Relaxed).is_err() {
        // SAFETY: releases the lock taken above.
        unsafe { slate_xtx_bridge_device_unlock(index as u32) };
        return;
    }
    // SLOT_BUSY now keeps every other path out (they check SLOT_BOUND under the lock),
    // so the teardown runs unlocked, as amdgpu_pci_remove does: the lock's no-reclaim
    // scope (dqm_lock's rule) must not cover drm_dev_put flushing DRM's work items.
    // SAFETY: releases the lock taken above.
    unsafe { slate_xtx_bridge_device_unlock(index as u32) };

    // Remove takes the IP blocks down, then releases the objects newest first (DRM,
    // VRAM BAR, doorbell BAR, register BAR, PCI) in place, never copying the device.
    // No new bottom halves get queued once the handler is gone.
    IRQ_WORK[index].store(0, Ordering::Release);

    // The PCI-enable object's handle is the pci_dev itself.
    // SAFETY: the compare-exchange above gave this thread exclusive access.
    let device = unsafe { &mut *slot.device.get() };
    let mut bridge = KernelProbe { pdev: device.objects.handle(ProbeStage::PciEnabled).unwrap_or(0) };

    remove_step("hardware blocks and objects");
    remove(&mut bridge, device);
    remove_step("done");
    for cell in SLOT_BARS[index].iter() {
        cell.store(0, Ordering::Release);
    }
    SLOT_GONE[index].store(false, Ordering::Release);
    report_scope(index, "remove");
    SLOT_PDEVS[index].store(0, Ordering::Release);
    slot.state.store(SLOT_FREE, Ordering::Release);
}

/// amdgpu_drm_ioctl: the device is resumed for the call and may autosuspend after
/// (M09). The call itself runs in its own frame, so the guard adds only this one.
#[no_mangle]
pub extern "C" fn slate_xtx_rust_ioctl(
    cookie: u64,
    file: u32,
    drm_file: u64,
    number: u32,
    argument: *mut u8,
    size: u32,
) -> i32 {
    let Some(index) = slot_index(cookie) else {
        return Error::NoDevice.to_errno();
    };
    let awake = match power::AwakeGuard::take(index) {
        Ok(guard) => guard,
        Err(error) => return error.to_errno(),
    };
    let result = ioctl_awake(cookie, file, drm_file, number, argument, size);
    drop(awake);
    result
}

#[inline(never)]
fn ioctl_awake(cookie: u64, file: u32, drm_file: u64, number: u32, argument: *mut u8, size: u32) -> i32 {
    let index = match slot_index(cookie) {
        Some(index) => index,
        None => return Error::NoDevice.to_errno(),
    };

    // Wait before taking any driver locks. Mode1 has to restore the GART
    // and page tables before clients can create contexts and submit again.
    if let Err(error) = recovery::wait_cpu_access(index) {
        return error.to_errno();
    }

    let buffer: &mut [u8] = if argument.is_null() || size == 0 {
        &mut []
    } else {
        // SAFETY: the DRM core passes a kernel buffer of exactly size bytes that
        // stays valid and unaliased for the duration of this ioctl call.
        unsafe { core::slice::from_raw_parts_mut(argument, size as usize) }
    };

    if let Some(result) = memory::ioctl(cookie, file, drm_file, number, buffer) {
        return result;
    }

    if let Some(result) = reserve::ioctl(cookie, file, drm_file, number, buffer) {
        return result;
    }

    if let Some(result) = userq::ioctl(cookie, file, drm_file, number, buffer) {
        return result;
    }

    if let Some(result) = submit::ioctl(cookie, file, drm_file, number, buffer) {
        // The caller's own dmem-charged buffers go back to VRAM in its context (M06 RS03).
        reserve::restore_for_caller(cookie);
        return result;
    }

    // The device INFO queries (M11); memory and submission answered theirs above.
    if let Some(result) = info::ioctl(cookie, drm_file, number, buffer) {
        return result;
    }

    match uapi::dispatch(number, buffer) {
        Ok(()) => 0,
        Err(error) => error.to_errno(),
    }
}

/// The user-queue hang work of a device (kernel/userq_bridge.c calls it directly).
#[no_mangle]
pub extern "C" fn slate_xtx_rust_userq_hang_work(cookie: u64) {
    userq::hang_work(cookie);
}

/// The user-queue resume work of a device (kernel/userq_bridge.c calls it directly).
#[no_mangle]
pub extern "C" fn slate_xtx_rust_userq_resume_work(cookie: u64) {
    userq::resume_work(cookie);
}

// ---- KFD (M15): /dev/slate_kfd, kernel/kfd_bridge.c calls these.

#[no_mangle]
pub extern "C" fn slate_xtx_rust_kfd_open(mm: u64, tgid: u64) -> i64 {
    kfd::open(mm, tgid)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_kfd_release(handle: u64) {
    kfd::release(handle);
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_kfd_ioctl_shape(number: u32) -> u32 {
    kfd::ioctl_shape(number)
}

/// # Safety
/// Called only by the C bridge, with pointers valid and unaliased for the call.
#[no_mangle]
pub unsafe extern "C" fn slate_xtx_rust_kfd_ioctl(
    handle: u64,
    mm: u64,
    number: u32,
    argument: *mut u8,
    size: u32,
) -> i32 {
    let buffer: &mut [u8] = if argument.is_null() || size == 0 {
        &mut []
    } else {
        // SAFETY: the bridge passes a zeroed kernel buffer of exactly size bytes that
        // stays valid and unaliased for this call.
        unsafe { core::slice::from_raw_parts_mut(argument, size as usize) }
    };

    kfd::ioctl(handle, mm, number, buffer)
}

/// # Safety
/// Called only by the C bridge, with pointers valid and unaliased for the call.
#[no_mangle]
pub unsafe extern "C" fn slate_xtx_rust_kfd_mmap(
    handle: u64,
    mm: u64,
    offset: u64,
    size: u64,
    map: *mut kfd::KfdMapping,
) -> i32 {
    if map.is_null() {
        return Error::InvalidArgument.to_errno();
    }
    // SAFETY: the bridge passes its local mapping structure for this call.
    kfd::mmap(handle, mm, offset, size, unsafe { &mut *map })
}

/// # Safety
/// Called only by the C bridge, with pointers valid and unaliased for the call.
#[no_mangle]
pub unsafe extern "C" fn slate_xtx_rust_kfd_topology_show(
    kind: u32,
    node: u32,
    index: u32,
    buffer: *mut u8,
    capacity: u64,
) -> i64 {
    if buffer.is_null() || capacity == 0 {
        return Error::InvalidArgument.to_errno() as i64;
    }
    // SAFETY: sysfs hands its PAGE_SIZE buffer, capacity bytes long, for this call.
    kfd::topology_show(kind, node, index, unsafe { core::slice::from_raw_parts_mut(buffer, capacity as usize) })
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_kfd_topology_count(kind: u32, node: u32) -> u32 {
    kfd::topology_count(kind, node)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_kfd_irq_work(index: u32) {
    kfd::irq_work(index as usize);
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_kfd_attach_work(index: u32) {
    kfd::attach_work(index as usize);
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_kfd_create_process(handle: u64, mm: u64) -> i64 {
    kfd::create_process(handle, mm)
}

/// An SVM range's pages start..=last were unmapped from the CPU (kfd_bridge.c's work).
#[no_mangle]
pub extern "C" fn slate_xtx_rust_kfd_svm_unmapped(owner: u64, notifier: u64, start: u64, last: u64) {
    kfd::svm_unmapped(owner, notifier, start, last);
}

/// An SVM range's notifier (kernel/kfd_bridge.c): the file's queues come off now.
#[no_mangle]
pub extern "C" fn slate_xtx_rust_kfd_svm_invalidate(device: u32, file: u32, userptr: u32, release: u32) {
    kfd::svm_invalidate(device as usize, slate_xtx::uapi::file::FileId(file), userptr != 0, release != 0);
}

/// SVM VRAM page and buffer events (kernel/kfd_bridge.c, M15 KF11).
#[no_mangle]
pub extern "C" fn slate_xtx_rust_kfd_svm_page_get(device: u32, slot: u32) {
    kfd::svm_page_get(device as usize, slot);
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_kfd_svm_page_free(device: u32, slot: u32) {
    kfd::svm_page_free(device as usize, slot);
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_kfd_svm_cpu_fault(
    device: u32,
    fault: u64,
    address: u64,
    vma_start: u64,
    vma_end: u64,
    mm: u64,
) -> i32 {
    kfd::svm_cpu_fault(device as usize, fault, address, (vma_start, vma_end), mm)
}

/// # Safety
/// vram points to count VRAM page numbers the bridge owns for the call.
#[no_mangle]
pub unsafe extern "C" fn slate_xtx_rust_kfd_svm_copy(
    device: u32,
    vram: *const u64,
    count: u64,
    pages: u64,
    to_vram: u32,
) -> i32 {
    if vram.is_null() {
        return slate_xtx::error::Error::InvalidArgument.to_errno();
    }
    // SAFETY: the bridge passes its migration's VRAM page list of count entries.
    let list = unsafe { core::slice::from_raw_parts(vram, count as usize) };
    kfd::svm_copy(device as usize, list, pages, to_vram != 0)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_kfd_svm_gc_work(device: u32) {
    kfd::svm_gc_work(device as usize);
}

/// One per-process sysfs file (kernel/kfd_bridge.c proc/<pid>).
///
/// # Safety
/// buffer points to capacity writable bytes (the sysfs page) for the call.
#[no_mangle]
pub unsafe extern "C" fn slate_xtx_rust_kfd_proc_show(
    owner: u64,
    kind: u32,
    queue_id: u32,
    buffer: *mut u8,
    capacity: u64,
) -> i64 {
    if buffer.is_null() {
        return slate_xtx::error::Error::InvalidArgument.to_errno() as i64;
    }
    // SAFETY: the bridge passes the sysfs page of capacity bytes.
    let page = unsafe { core::slice::from_raw_parts_mut(buffer, capacity as usize) };
    kfd::proc_show(owner, kind, queue_id, page)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_file_open(cookie: u64, drm_file: u64) -> i64 {
    match memory::file_open(cookie, drm_file) {
        Ok(file) => file.0 as i64,
        Err(error) => error.to_errno() as i64,
    }
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_file_close(cookie: u64, file: u32) {
    // User queues first (their buffers are mapped in the VM), then contexts: their
    // queued jobs fail, so the VM's fences can be waited for.
    userq::file_close(cookie, file);
    submit::file_close(cookie, file);
    memory::file_close(cookie, file);
    power::file_close(cookie, file);
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_fence_wakeup(token: u64) {
    if let Some(index) = slot_index(token) {
        wake_device(index);
    }
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_gem_free(cookie: u64, id: u64) {
    memory::gem_free(cookie, id);
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_gem_open(cookie: u64, file: u32, id: u64) {
    memory::gem_open(cookie, file, id);
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_gem_close(cookie: u64, file: u32, id: u64) {
    memory::gem_close(cookie, file, id);
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_pool_count(cookie: u64) -> u64 {
    memory_pool::count(cookie)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_pool_scan(cookie: u64, wanted: u64) -> u64 {
    memory_pool::scan_cookie(cookie, wanted)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_gem_pin(cookie: u64, id: u64) -> i32 {
    memory::gem_pin(cookie, id)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_gem_unpin(cookie: u64, id: u64) {
    memory::gem_unpin(cookie, id);
}

/// # Safety
/// Called only by the C bridge, with pointers valid and unaliased for the call.
#[no_mangle]
pub unsafe extern "C" fn slate_xtx_rust_gem_export_pages(cookie: u64, id: u64, pages: *mut u64) -> i32 {
    if pages.is_null() {
        return Error::InvalidArgument.to_errno();
    }

    // SAFETY: the bridge passes a pointer to a local u64 it reads after the call.
    memory::gem_export_pages(cookie, id, unsafe { &mut *pages })
}

/// # Safety
/// Called only by the C bridge, with pointers valid and unaliased for the call.
#[no_mangle]
pub unsafe extern "C" fn slate_xtx_rust_gem_import(cookie: u64, gem: u64, pages: u64, size: u64, id: *mut u64) -> i32 {
    if id.is_null() {
        return Error::InvalidArgument.to_errno();
    }

    // SAFETY: as above.
    memory::gem_import(cookie, gem, pages, size, unsafe { &mut *id })
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_memory_work(cookie: u64) {
    memory::memory_work(cookie);
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_gem_pin_peer(cookie: u64, id: u64) -> i32 {
    memory::gem_pin_peer(cookie, id)
}

/// # Safety
/// Called only by the C bridge, with pointers valid and unaliased for the call.
#[no_mangle]
pub unsafe extern "C" fn slate_xtx_rust_gem_export_run(
    cookie: u64,
    id: u64,
    offset: u64,
    bar_offset: *mut u64,
    bytes: *mut u64,
) -> i32 {
    if bar_offset.is_null() || bytes.is_null() {
        return Error::InvalidArgument.to_errno();
    }

    // SAFETY: the bridge passes pointers to two local u64s it reads after the call.
    memory::gem_export_run(cookie, id, offset, unsafe { &mut *bar_offset }, unsafe { &mut *bytes })
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_pm_prepare(cookie: u64) -> i32 {
    memory::pm_prepare(cookie)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_pm_complete(cookie: u64) {
    memory::pm_complete(cookie);
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_pm_freeze(cookie: u64) -> i32 {
    memory::pm_freeze(cookie)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_pm_thaw(cookie: u64) {
    memory::pm_thaw(cookie);
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_gem_fault(cookie: u64, id: u64, page: u64, vmf: u64) -> i32 {
    memory::gem_fault(cookie, id, page, vmf)
}

/// The SW CTF re-check delayed work of irq_bridge.c (IQ05).
#[no_mangle]
pub extern "C" fn slate_xtx_rust_thermal_check(index: u32) {
    irq::thermal_check(index as usize);
}

/// The power sysfs files, hwmon, dev_pm_ops and the GFXOFF work of power_bridge.c and
/// pci_bridge.c (M09).
/// # Safety
/// Called only by the C bridge, with pointers valid and unaliased for the call.
#[no_mangle]
pub unsafe extern "C" fn slate_xtx_rust_power_show(cookie: u64, attribute: u32, buffer: *mut u8, capacity: u64) -> i64 {
    if buffer.is_null() {
        return Error::InvalidArgument.to_errno() as i64;
    }
    // SAFETY: the sysfs show callback passes its PAGE_SIZE buffer for this call only.
    let bytes = unsafe { core::slice::from_raw_parts_mut(buffer, capacity as usize) };
    power::show(cookie, attribute, bytes)
}

/// # Safety
/// Called only by the C bridge, with pointers valid and unaliased for the call.
#[no_mangle]
pub unsafe extern "C" fn slate_xtx_rust_power_store(cookie: u64, attribute: u32, text: *const u8, length: u64) -> i32 {
    if text.is_null() {
        return Error::InvalidArgument.to_errno();
    }
    // SAFETY: the sysfs store callback passes the written bytes for this call only.
    let bytes = unsafe { core::slice::from_raw_parts(text, length as usize) };
    power::store(cookie, attribute, bytes)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_power_visible(cookie: u64, attribute: u32) -> u32 {
    power::sysfs_visible(cookie, attribute) as u32
}

/// # Safety
/// Called only by the C bridge, with pointers valid and unaliased for the call.
#[no_mangle]
pub unsafe extern "C" fn slate_xtx_rust_hwmon_read(cookie: u64, attribute: u32, value: *mut i64) -> i32 {
    if value.is_null() {
        return Error::InvalidArgument.to_errno();
    }
    // SAFETY: the hwmon read callback passes a local it reads after the call.
    power::hwmon_read(cookie, attribute, unsafe { &mut *value })
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_hwmon_write(cookie: u64, attribute: u32, value: i64) -> i32 {
    power::hwmon_write(cookie, attribute, value)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_hwmon_visible(cookie: u64, attribute: u32) -> u32 {
    power::hwmon_visible(cookie, attribute) as u32
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_power_work(index: u32) {
    power::work_run(index as usize);
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_video_work(index: u32) {
    video::work_run(index as usize);
}

/// A debugfs read of a VCN firmware log into the bridge's buffer.
///
/// # Safety
/// buffer holds capacity writable bytes for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn slate_xtx_rust_vcn_fwlog_read(
    index: u32,
    instance: u32,
    buffer: *mut u8,
    capacity: u64,
) -> i64 {
    if buffer.is_null() || capacity == 0 {
        return 0;
    }
    // SAFETY: the bridge passes a kernel buffer of capacity bytes for this call alone.
    let out = unsafe { core::slice::from_raw_parts_mut(buffer, capacity as usize) };
    video::fwlog_read(index as usize, instance, out)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_pm_suspend(cookie: u64) -> i32 {
    power::pm_suspend(cookie, suspend_blocks)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_shutdown(cookie: u64, native: u32) -> i32 {
    power::pm_suspend(cookie, |bridge, device| shutdown_blocks(bridge, device, native != 0))
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_pm_resume(cookie: u64, from_s3: u32) -> i32 {
    power::pm_resume(cookie, from_s3 != 0)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_runtime_idle(cookie: u64) -> i32 {
    power::runtime_idle(cookie)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_runtime_suspend(cookie: u64) -> i32 {
    power::runtime_suspend(cookie)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_runtime_resume(cookie: u64) -> i32 {
    power::runtime_resume(cookie)
}

/// # Safety
/// Called only by the C bridge, with pointers valid and unaliased for the call.
#[no_mangle]
pub unsafe extern "C" fn slate_xtx_rust_power_report(buffer: *mut u8, capacity: u64) -> i64 {
    if buffer.is_null() {
        return Error::InvalidArgument.to_errno() as i64;
    }
    // SAFETY: the debugfs show callback passes a kmalloc buffer owned for this call.
    let bytes = unsafe { core::slice::from_raw_parts_mut(buffer, capacity as usize) };
    power::report(bytes) as i64
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_irq(token: u64) -> u32 {
    objects::run_callback(token) as u32
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_deferred(token: u64) {
    objects::run_callback(token);
}

/// Formats the debugfs firmware file for the first bound device. The slot is held busy
/// while it is read, so remove or a reset cannot change it mid-report.
/// # Safety
/// Called only by the C bridge, with pointers valid and unaliased for the call.
#[no_mangle]
pub unsafe extern "C" fn slate_xtx_rust_firmware_report(buffer: *mut u8, capacity: u64) -> i64 {
    if buffer.is_null() {
        return Error::InvalidArgument.to_errno() as i64;
    }

    // SAFETY: the debugfs show callback passes a kmalloc buffer of capacity bytes
    // that it owns exclusively for the duration of this call.
    let bytes = unsafe { core::slice::from_raw_parts_mut(buffer, capacity as usize) };

    for index in 0..MAX_DEVICES {
        let report = with_device(index, |_, device| {
            objects::format_report(bytes, |out| psp_report::write_report(out, &device.psp, None))
        });
        if let Some(length) = report {
            return length as i64;
        }
    }

    objects::format_report(bytes, |out| writeln!(out, "no bound device")) as i64
}

/// Text of one sysfs file of the device's reserve directory (reserve_bridge.c).
/// # Safety
/// Called only by the C bridge, with pointers valid and unaliased for the call.
#[no_mangle]
pub unsafe extern "C" fn slate_xtx_rust_reserve_show(
    cookie: u64,
    attribute: u32,
    buffer: *mut u8,
    capacity: u64,
) -> i64 {
    if buffer.is_null() {
        return Error::InvalidArgument.to_errno() as i64;
    }

    // SAFETY: the sysfs show callback passes its page buffer of capacity bytes, owned
    // exclusively for the duration of this call.
    let bytes = unsafe { core::slice::from_raw_parts_mut(buffer, capacity as usize) };

    reserve::show(cookie, attribute, bytes)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_reserve_store(cookie: u64, attribute: u32, value: u64) -> i32 {
    reserve::store(cookie, attribute, value)
}

/// Snapshot the layout while the framebuffer creator holds the GEM reference.
/// # Safety
/// The bridge supplies two writable u64 outputs for this call.
#[no_mangle]
pub unsafe extern "C" fn slate_xtx_rust_gem_tiling(
    cookie: u64,
    id: u64,
    tiling: *mut u64,
    secondary_dcc_offset: *mut u64,
) -> i32 {
    // SAFETY: the bridge supplies exclusive output slots.
    let (Some(tiling), Some(secondary_dcc_offset)) =
        (unsafe { tiling.as_mut() }, unsafe { secondary_dcc_offset.as_mut() })
    else {
        return Error::InvalidArgument.to_errno();
    };
    reserve::scanout_tiling(cookie, id, tiling, secondary_dcc_offset)
}

/// Pins a GEM buffer for scanout in the kernel floor's window (memory_bridge.c, display).
/// # Safety
/// Called only by the C bridge, with pointers valid and unaliased for the call.
#[no_mangle]
pub unsafe extern "C" fn slate_xtx_rust_gem_pin_scanout(cookie: u64, id: u64, vram_offset: *mut u64) -> i32 {
    if vram_offset.is_null() {
        return Error::InvalidArgument.to_errno();
    }

    // SAFETY: the bridge passes a valid, exclusive u64 for the duration of the call.
    reserve::pin_scanout(cookie, id, unsafe { &mut *vram_offset })
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_gem_unpin_scanout(cookie: u64, id: u64) {
    reserve::unpin_scanout(cookie, id);
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_gem_sync_export(cookie: u64, id: u64) {
    memory::gem_sync_export(cookie, id);
}

/// A file of the device took (master 1) or dropped DRM master.
#[no_mangle]
pub extern "C" fn slate_xtx_rust_master_changed(cookie: u64, file: u32, master: u32) {
    reserve::master_changed(cookie, file, master != 0);
}

/// The calling process committed display state on the device.
#[no_mangle]
pub extern "C" fn slate_xtx_rust_display_user(cookie: u64) {
    reserve::display_user(cookie);
}

/// # Safety
/// Called only by the C bridge, with pointers valid and unaliased for the call.
#[no_mangle]
pub unsafe extern "C" fn slate_xtx_rust_owner_report(buffer: *mut u8, capacity: u64) -> i64 {
    if buffer.is_null() {
        return Error::InvalidArgument.to_errno() as i64;
    }

    // SAFETY: the debugfs show callback passes a kmalloc buffer of capacity bytes
    // that it owns exclusively for the duration of this call.
    let bytes = unsafe { core::slice::from_raw_parts_mut(buffer, capacity as usize) };

    objects::owner_report(bytes) as i64
}

/// # Safety
/// Called only by the C bridge, with pointers valid and unaliased for the call.
#[no_mangle]
pub unsafe extern "C" fn slate_xtx_rust_recovery_report(buffer: *mut u8, capacity: u64) -> i64 {
    if buffer.is_null() {
        return Error::InvalidArgument.to_errno() as i64;
    }

    // SAFETY: the debugfs show callback passes a kmalloc buffer of capacity bytes
    // owned exclusively for the duration of this call.
    let bytes = unsafe { core::slice::from_raw_parts_mut(buffer, capacity as usize) };

    recovery::report(bytes) as i64
}

/// A kernel buffer from the bridge as a slice; a null buffer is an empty one. Exports use
/// it so their only call is an unconditional tail call, which the stack guard follows.
/// # Safety
/// buffer is null or valid and unaliased for capacity bytes during the call.
unsafe fn bridge_buffer<'a>(buffer: *mut u8, capacity: u64) -> &'a mut [u8] {
    if buffer.is_null() {
        &mut []
    } else {
        // SAFETY: the caller's contract above.
        unsafe { core::slice::from_raw_parts_mut(buffer, capacity as usize) }
    }
}

/// A debugfs text file of the DRM minor or the RAS report (kernel/observe.rs TEXT_*).
/// # Safety
/// Called only by the C bridge, with pointers valid and unaliased for the call.
#[no_mangle]
pub unsafe extern "C" fn slate_xtx_rust_observe_text(cookie: u64, file: u32, buffer: *mut u8, capacity: u64) -> i64 {
    // SAFETY: the debugfs show callback passes a kmalloc buffer it owns for this call.
    observe::text(cookie, file, unsafe { bridge_buffer(buffer, capacity) })
}

/// One chunk of an amdgpu_ring_NAME debugfs file.
/// # Safety
/// Called only by the C bridge, with pointers valid and unaliased for the call.
#[no_mangle]
pub unsafe extern "C" fn slate_xtx_rust_observe_ring_read(
    key: u64,
    position: u64,
    buffer: *mut u8,
    length: u64,
) -> i64 {
    // SAFETY: the debugfs read handler passes a kmalloc buffer of length bytes.
    observe::ring_read(key, position, unsafe { bridge_buffer(buffer, length) })
}

/// debugfs amdgpu_gpu_recover: runs a full reset and stores its result in value.
/// # Safety
/// Called only by the C bridge, with value valid for the call.
#[no_mangle]
pub unsafe extern "C" fn slate_xtx_rust_observe_gpu_recover(cookie: u64, value: *mut i64) -> i32 {
    // SAFETY: value is null or the bridge's local for this call.
    observe::gpu_recover(cookie, unsafe { value.as_mut() })
}

/// A write to ras/ras_ctrl or ras/ras_eeprom_reset (kernel/observe.rs WRITE_*).
/// # Safety
/// Called only by the C bridge, with text valid for length bytes.
#[no_mangle]
pub unsafe extern "C" fn slate_xtx_rust_observe_write(cookie: u64, file: u32, text: *const u8, length: u64) -> i64 {
    // SAFETY: the debugfs write handler passes a kernel copy of length bytes, or null.
    let text = if text.is_null() { &[][..] } else { unsafe { core::slice::from_raw_parts(text, length as usize) } };
    observe::write(cookie, file, text)
}

/// The RAS work item (observe_bridge.c): ECC interrupt handling for one device slot.
#[no_mangle]
pub extern "C" fn slate_xtx_rust_observe_work(index: u32) {
    observe::work(index as usize);
}

/// A write to an amdgpu_error_NAME file: the ring key and the signed value.
#[no_mangle]
pub extern "C" fn slate_xtx_rust_observe_ring_error(key: u64, value: i64) -> i32 {
    observe::ring_error(key, value)
}

/// One reset_mask or ras/ sysfs file (kernel/observe.rs show).
/// # Safety
/// Called only by the C bridge, with pointers valid and unaliased for the call.
#[no_mangle]
pub unsafe extern "C" fn slate_xtx_rust_observe_show(
    cookie: u64,
    attribute: u32,
    buffer: *mut u8,
    capacity: u64,
) -> i64 {
    // SAFETY: the sysfs show callback passes its page buffer of capacity bytes.
    observe::show(cookie, attribute, unsafe { bridge_buffer(buffer, capacity) })
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_coredump_freed(cookie: u64) {
    recovery::coredump_freed(cookie);
}

/// A write to the debugfs recovery file: a fault-injection command for the first bound
/// device (reset, reset-psp, halt-mes, hang-gfx, hang-compute, hang-sdma).
/// # Safety
/// Called only by the C bridge, with pointers valid and unaliased for the call.
#[no_mangle]
pub unsafe extern "C" fn slate_xtx_rust_recovery_inject(text: *const u8, length: u64) -> i32 {
    if text.is_null() {
        return Error::InvalidArgument.to_errno();
    }

    // SAFETY: the debugfs write handler passes a kernel copy of length bytes.
    let text = unsafe { core::slice::from_raw_parts(text, length as usize) };
    for (index, slot) in SLOTS.iter().enumerate() {
        if slot.state.load(Ordering::Acquire) == SLOT_BOUND {
            return match recovery::inject(index, text) {
                Ok(()) => 0,
                Err(error) => error.to_errno(),
            };
        }
    }

    Error::NoDevice.to_errno()
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_recovery_work(cookie: u64) {
    recovery::work_run(cookie);
}

// Display (M10): the exports kernel/dm calls; kernel/display.rs implements them.
#[no_mangle]
pub extern "C" fn slate_xtx_rust_atom_execute(cookie: u64, index: u32, params: *mut u32, bytes: u32) -> i32 {
    display::atom_execute(cookie, index, params, bytes)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_atom_cmd_header(cookie: u64, index: u32, frev: *mut u8, crev: *mut u8) -> i32 {
    display::atom_cmd_header(cookie, index, frev, crev)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_display_gpu_alloc(cookie: u64, bytes: u64, align: u64, offset: *mut u64) -> i32 {
    display::display_gpu_alloc(cookie, bytes, align, offset)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_display_gpu_free(cookie: u64, offset: u64) {
    display::display_gpu_free(cookie, offset)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_display_arena_begin(cookie: u64) -> i32 {
    display::display_arena_begin(cookie)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_display_arena_hold(cookie: u64, arena: u32, kind: u32, object: u64) -> i32 {
    display::display_arena_hold(cookie, arena, kind, object)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_display_arena_end(cookie: u64, arena: u32) {
    display::display_arena_end(cookie, arena)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_vblank_count(count: u32, line: u32, start: u32, mask: u32) -> u32 {
    slate_xtx::display::timing::vblank_count(count, line, start, mask)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_scanout_line(line: u32, start: u32, end: u32, total: u32) -> i32 {
    slate_xtx::display::timing::scanout_line(line, start, end, total)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_restart_vblank(handle: u64, count: u32) -> i32 {
    // SAFETY: the replay worker holds dc_lock and supplies its live display
    // manager and CRTC count. Only bound outputs reach the last two calls.
    let ready = unsafe {
        slate_xtx::display::timing::restart_vblank(
            count,
            |index| match slate_xtx_bridge_replay_clock(handle, index) {
                -1 => None,
                clock => Some(clock),
            },
            |index| slate_xtx_bridge_replay_timing(handle, index),
            |index| slate_xtx_bridge_replay_enable(handle, index),
        )
    };
    if ready { 0 } else { Error::Io.to_errno() }
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_display_vrr(
    min_hz: u32,
    max_hz: u32,
    mode_hz: u32,
    vrr_enabled: u32,
    fixed_uhz: u64,
    config: *mut display::VrrConfigC,
) {
    display::display_vrr(min_hz, max_hz, mode_hz, vrr_enabled, fixed_uhz, config)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_display_vrr_capable(min_hz: u32, max_hz: u32) -> u32 {
    display::display_vrr_capable(min_hz, max_hz)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_display_timings(
    cookie: u64,
    outputs: *const display::OutputTimingC,
    count: u32,
    connected: u32,
) {
    display::display_timings(cookie, outputs, count, connected)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_display_apply_power(cookie: u64) -> i32 {
    display::display_apply_power(cookie)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_dumb_layout(
    width: u32,
    height: u32,
    bpp: u32,
    pitch: *mut u32,
    size: *mut u64,
) -> i32 {
    display::dumb_layout(width, height, bpp, pitch, size)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_display_report(buffer: *mut u8, capacity: u64) -> i64 {
    display::display_report(buffer, capacity)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_display_fs_modes(
    base: *const display::RasterC,
    min_hz: u32,
    max_hz: u32,
    vtotals: *mut u32,
) -> u32 {
    display::display_fs_modes(base, min_hz, max_hz, vtotals)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_display_fixed_uhz(clock_khz: u32, htotal: u32, vtotal: u32) -> u64 {
    display::display_fixed_uhz(clock_khz, htotal, vtotal)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_display_hdmi_vrr(
    edid: *const u8,
    bytes: u64,
    min_hz: *mut u32,
    max_hz: *mut u32,
) -> i32 {
    display::display_hdmi_vrr(edid, bytes, min_hz, max_hz)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_display_amd_vsdb(edid: *const u8, bytes: u64, vsdb: *mut display::AmdVsdbC) -> i32 {
    display::display_amd_vsdb(edid, bytes, vsdb)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_display_mst_pbn_div(link_kbps: u32) -> u32 {
    display::display_mst_pbn_div(link_kbps)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_display_mst_mode_pbn(clock_khz: u32, bpp_x16: u32) -> u32 {
    display::display_mst_mode_pbn(clock_khz, bpp_x16)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_display_mst_peak_pbn(kbps: u32, fec_x1000: u32) -> u32 {
    display::display_mst_peak_pbn(kbps, fec_x1000)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_display_mst_kbps_for_pbn(pbn: u32) -> u32 {
    display::display_mst_kbps_for_pbn(pbn)
}

#[no_mangle]
pub extern "C" fn slate_xtx_rust_display_mst_plan(
    link: *const display::MstLinkC,
    streams: *const display::MstStreamC,
    count: u32,
    choices: *mut display::MstChoiceC,
    max_compression: u32,
) -> i32 {
    display::display_mst_plan(link, streams, count, choices, max_compression)
}
