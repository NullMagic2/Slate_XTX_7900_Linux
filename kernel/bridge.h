/* SPDX-License-Identifier: MIT OR GPL-2.0-only */
/*
 * Module: kernel.bridge_abi
 * Purpose: the C ABI shared by the freestanding Rust object and the C bridge.
 * Created: 2026-12-09
 * Architecture: pci_bridge.c and drm_bridge.c call the SLATE_RUST_EXPORT entry
 * points; freestanding.rs calls the SLATE_BRIDGE_CALLBACK functions. build.sh
 * derives the unresolved-symbol allowlist and the stack-check entry points
 * from these markers, so every declaration stays on one line.
 */

#ifndef SLATE_XTX_BRIDGE_H
#define SLATE_XTX_BRIDGE_H

#include <linux/types.h>
#include <linux/compiler.h>

/* Markers parsed by build.sh, kernel/Makefile and the core_bridge_abi suite. */
#define SLATE_RUST_EXPORT
#define SLATE_BRIDGE_CALLBACK

/* Kernel module name, used for the PCI driver, regions and log prefixes. */
#define SLATE_XTX_MODULE_NAME "slate_xtx_7900"

/* DRM identity of the reference kernel; mirrored in src/uapi/mod.rs. */
#define SLATE_XTX_DRM_NAME "amdgpu"
#define SLATE_XTX_DRM_DESC "AMD GPU"
#define SLATE_XTX_KMS_MAJOR 3
#define SLATE_XTX_KMS_MINOR 65
#define SLATE_XTX_KMS_PATCHLEVEL 0

/* The only device the PCI table matches; mirrored in src/device/identity.rs. */
#define SLATE_XTX_PCI_VENDOR_ATI 0x1002
#define SLATE_XTX_PCI_DEVICE_NAVI31 0x744C

/* BAR indices the bridge needs for the resize sequence; mirrored in src/device/bars.rs. */
#define SLATE_XTX_VRAM_BAR 0
#define SLATE_XTX_DOORBELL_BAR 2
#define SLATE_XTX_REGISTER_BAR 5

/* Largest buffer Rust may ask for: a VBIOS ROM or ACPI VFCT table, or ATOM scratch. */
#define SLATE_XTX_MAX_BUFFER_BYTES (16 << 20)

/* Log levels Rust passes to slate_xtx_bridge_log; mirrored in freestanding.rs. */
#define SLATE_XTX_LOG_ERROR 0
#define SLATE_XTX_LOG_WARNING 1
#define SLATE_XTX_LOG_INFO 2

/* Implemented by Rust, called by the C bridge. */
SLATE_RUST_EXPORT int slate_xtx_rust_init(void);
SLATE_RUST_EXPORT void slate_xtx_rust_exit(void);
SLATE_RUST_EXPORT void slate_xtx_rust_userq_hang_work(u64 cookie);
SLATE_RUST_EXPORT void slate_xtx_rust_userq_resume_work(u64 cookie);
SLATE_RUST_EXPORT s64 slate_xtx_rust_probe(u64 pdev, u16 vendor, u16 device, u8 revision);
SLATE_RUST_EXPORT void slate_xtx_rust_remove(u64 cookie);
SLATE_RUST_EXPORT int slate_xtx_rust_ioctl(u64 cookie, u32 file, u64 drm_file, u32 number, void *argument, u32 size);
SLATE_RUST_EXPORT s64 slate_xtx_rust_file_open(u64 cookie, u64 drm_file);
SLATE_RUST_EXPORT void slate_xtx_rust_file_close(u64 cookie, u32 file);
SLATE_RUST_EXPORT void slate_xtx_rust_gem_free(u64 cookie, u64 id);
SLATE_RUST_EXPORT void slate_xtx_rust_gem_open(u64 cookie, u32 file, u64 id);
SLATE_RUST_EXPORT void slate_xtx_rust_gem_close(u64 cookie, u32 file, u64 id);
SLATE_RUST_EXPORT u64 slate_xtx_rust_pool_count(u64 cookie);
SLATE_RUST_EXPORT u64 slate_xtx_rust_pool_scan(u64 cookie, u64 wanted);
SLATE_RUST_EXPORT int slate_xtx_rust_gem_pin(u64 cookie, u64 id);
SLATE_RUST_EXPORT void slate_xtx_rust_gem_unpin(u64 cookie, u64 id);
SLATE_RUST_EXPORT int slate_xtx_rust_gem_export_pages(u64 cookie, u64 id, u64 *pages);
SLATE_RUST_EXPORT int slate_xtx_rust_gem_import(u64 cookie, u64 gem, u64 pages, u64 size, u64 *id);
SLATE_RUST_EXPORT void slate_xtx_rust_memory_work(u64 cookie);
SLATE_RUST_EXPORT int slate_xtx_rust_gem_pin_peer(u64 cookie, u64 id);
SLATE_RUST_EXPORT int slate_xtx_rust_gem_export_run(u64 cookie, u64 id, u64 offset, u64 *bar_offset, u64 *bytes);
SLATE_RUST_EXPORT int slate_xtx_rust_pm_prepare(u64 cookie);
SLATE_RUST_EXPORT void slate_xtx_rust_pm_complete(u64 cookie);
SLATE_RUST_EXPORT int slate_xtx_rust_pm_freeze(u64 cookie);
SLATE_RUST_EXPORT void slate_xtx_rust_pm_thaw(u64 cookie);
SLATE_RUST_EXPORT int slate_xtx_rust_gem_fault(u64 cookie, u64 id, u64 page, u64 vmf);
SLATE_RUST_EXPORT void slate_xtx_rust_fence_wakeup(u64 token);
SLATE_RUST_EXPORT u32 slate_xtx_rust_irq(u64 token);
SLATE_RUST_EXPORT void slate_xtx_rust_deferred(u64 token);
SLATE_RUST_EXPORT s64 slate_xtx_rust_owner_report(u8 *buffer, u64 capacity);
SLATE_RUST_EXPORT s64 slate_xtx_rust_firmware_report(u8 *buffer, u64 capacity);
SLATE_RUST_EXPORT void slate_xtx_rust_thermal_check(u32 index);
SLATE_RUST_EXPORT s64 slate_xtx_rust_reserve_show(u64 cookie, u32 attribute, u8 *buffer, u64 capacity);
SLATE_RUST_EXPORT int slate_xtx_rust_reserve_store(u64 cookie, u32 attribute, u64 value);
SLATE_RUST_EXPORT void slate_xtx_rust_master_changed(u64 cookie, u32 file, u32 master);
SLATE_RUST_EXPORT void slate_xtx_rust_display_user(u64 cookie);
SLATE_RUST_EXPORT s64 slate_xtx_rust_power_show(u64 cookie, u32 attribute, u8 *buffer, u64 capacity);
SLATE_RUST_EXPORT int slate_xtx_rust_power_store(u64 cookie, u32 attribute, const u8 *text, u64 length);
SLATE_RUST_EXPORT u32 slate_xtx_rust_power_visible(u64 cookie, u32 attribute);
SLATE_RUST_EXPORT int slate_xtx_rust_hwmon_read(u64 cookie, u32 attribute, s64 *value);
SLATE_RUST_EXPORT int slate_xtx_rust_hwmon_write(u64 cookie, u32 attribute, s64 value);
SLATE_RUST_EXPORT u32 slate_xtx_rust_hwmon_visible(u64 cookie, u32 attribute);
SLATE_RUST_EXPORT void slate_xtx_rust_power_work(u32 index);
SLATE_RUST_EXPORT void slate_xtx_rust_video_work(u32 index);
SLATE_RUST_EXPORT s64 slate_xtx_rust_vcn_fwlog_read(u32 index, u32 instance, u8 *buffer, u64 capacity);
SLATE_RUST_EXPORT int slate_xtx_rust_pm_suspend(u64 cookie);
SLATE_RUST_EXPORT int slate_xtx_rust_shutdown(u64 cookie, u32 native);
SLATE_RUST_EXPORT int slate_xtx_rust_pm_resume(u64 cookie, u32 from_s3);
SLATE_RUST_EXPORT int slate_xtx_rust_runtime_idle(u64 cookie);
SLATE_RUST_EXPORT int slate_xtx_rust_runtime_suspend(u64 cookie);
SLATE_RUST_EXPORT int slate_xtx_rust_runtime_resume(u64 cookie);
SLATE_RUST_EXPORT s64 slate_xtx_rust_power_report(u8 *buffer, u64 capacity);
SLATE_RUST_EXPORT int slate_xtx_rust_gem_tiling(u64 cookie, u64 id, u64 *tiling, u64 *secondary_dcc_offset);
SLATE_RUST_EXPORT int slate_xtx_rust_gem_pin_scanout(u64 cookie, u64 id, u64 *vram_offset);
SLATE_RUST_EXPORT void slate_xtx_rust_gem_unpin_scanout(u64 cookie, u64 id);
SLATE_RUST_EXPORT void slate_xtx_rust_gem_sync_export(u64 cookie, u64 id);
SLATE_RUST_EXPORT s64 slate_xtx_rust_recovery_report(u8 *buffer, u64 capacity);
SLATE_RUST_EXPORT void slate_xtx_rust_coredump_freed(u64 cookie);
SLATE_RUST_EXPORT void slate_xtx_rust_recovery_work(u64 cookie);
SLATE_RUST_EXPORT int slate_xtx_rust_recovery_inject(const u8 *text, u64 length);
SLATE_RUST_EXPORT s64 slate_xtx_rust_observe_text(u64 cookie, u32 file, u8 *buffer, u64 capacity);
SLATE_RUST_EXPORT s64 slate_xtx_rust_observe_ring_read(u64 key, u64 position, u8 *buffer, u64 length);
SLATE_RUST_EXPORT int slate_xtx_rust_observe_gpu_recover(u64 cookie, s64 *value);
SLATE_RUST_EXPORT s64 slate_xtx_rust_observe_show(u64 cookie, u32 attribute, u8 *buffer, u64 capacity);
SLATE_RUST_EXPORT s64 slate_xtx_rust_observe_write(u64 cookie, u32 file, const u8 *text, u64 length);
SLATE_RUST_EXPORT int slate_xtx_rust_observe_ring_error(u64 key, s64 value);
SLATE_RUST_EXPORT void slate_xtx_rust_observe_work(u32 index);

/* Implemented by the C bridge, called by Rust. Each performs one kernel action. */
SLATE_BRIDGE_CALLBACK void __noreturn slate_xtx_bridge_panic(void);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_log(u32 level, const u8 *message, u64 length);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_pci_set_cookie(u64 pdev, u64 cookie);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_pci_enable(u64 pdev, u64 *handle);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_pci_disable(u64 handle);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_pci_save_state(u64 pdev);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_pci_restore_state(u64 pdev);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_map_bar(u64 pdev, u32 bar, u32 write_combined, u64 *handle);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_unmap_bar(u64 handle);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_vram_bar_facts(u64 pdev, u64 *length, u64 *possible_sizes, u32 *root_window_above_4g);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_resize_vram_bar(u64 pdev, u32 size_index);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_pci_location(u64 pdev, u32 *firmware_bus, u32 *slot, u32 *function);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_alloc_buffer(u64 bytes, u64 *handle);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_free_buffer(u64 handle);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_buffer_view(u64 handle, u64 *address, u64 *bytes);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_fetch_vfct(u64 *handle);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_fetch_rom(u64 pdev, u64 *handle);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_fetch_platform_rom(u64 pdev, u64 *handle);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_fetch_atrm(u64 bytes, u32 page, u64 *handle);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_vbios_facts(u64 pdev, u32 *removable, u32 *prefer_rom);
SLATE_BRIDGE_CALLBACK u32 slate_xtx_bridge_param_discovery_file(void);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_delay_us(u32 microseconds);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_sleep_ms(u32 milliseconds);
SLATE_BRIDGE_CALLBACK u64 slate_xtx_bridge_monotonic_ms(void);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_mmio_read32(u64 handle, u32 dword, u32 *value);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_mmio_write32(u64 handle, u32 dword, u32 value);
/* Registers past the register BAR go through this index/data dword pair (RSMU). */
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_mmio_set_indirect(u64 handle, u32 index_dword, u32 data_dword);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_memory_barrier(void);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_mmio_fill64(u64 handle, u64 offset, u64 value, u64 count);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_doorbell_write(u64 handle, u32 index, u64 value, u32 wide);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_pci_set_master(u64 pdev);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_mmio_copy_to(u64 handle, u64 offset, const u8 *source, u64 length);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_mmio_copy_from(u64 handle, u64 offset, u8 *destination, u64 length);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_bar_start(u64 pdev, u32 bar, u64 *start);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_aspm_facts(u64 pdev, u32 *link_enabled, u32 *ltr_path, u32 *cpu_intel,
                                                      u32 *cpu_model);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_drm_register(u64 pdev, u64 cookie, u64 *handle);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_drm_publish(u64 handle, u64 cookie);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_drm_unregister(u64 handle);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_drm_unplug(u64 handle);
SLATE_BRIDGE_CALLBACK u32 slate_xtx_bridge_pci_present(u64 pdev);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_firmware_request(u64 pdev, const u8 *name, u64 length, u64 *handle, u64 *size);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_firmware_copy(u64 handle, u64 offset, u8 *destination, u64 length);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_firmware_release(u64 handle);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_dma_alloc(u64 pdev, u64 size, u64 *handle, u64 *bus_address);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_dma_copy_to(u64 handle, u64 offset, const u8 *source, u64 length);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_dma_copy_from(u64 handle, u64 offset, u8 *destination, u64 length);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_dma_free(u64 handle);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_dma_page_alloc(u64 pdev, u64 *handle, u64 *bus_address);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_dma_page_free(u64 handle);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_irq_vectors_alloc(u64 pdev, u32 minimum, u32 maximum, u64 *handle, u32 *count);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_irq_vectors_free(u64 handle);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_irq_request(u64 vectors, u32 index, u64 token, u64 *handle);
SLATE_BRIDGE_CALLBACK u64 slate_xtx_bridge_irq_free(u64 handle);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_work_create(u64 token, u64 *handle);
SLATE_BRIDGE_CALLBACK u32 slate_xtx_bridge_work_queue(u64 handle);
SLATE_BRIDGE_CALLBACK u64 slate_xtx_bridge_work_destroy(u64 handle);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_delayed_work_create(u64 token, u64 *handle);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_delayed_work_arm(u64 handle, u64 delay_ms);
SLATE_BRIDGE_CALLBACK u32 slate_xtx_bridge_delayed_work_cancel(u64 handle);
SLATE_BRIDGE_CALLBACK u64 slate_xtx_bridge_delayed_work_destroy(u64 handle);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_timer_create(u64 token, u64 *handle);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_timer_arm(u64 handle, u64 delay_ns);
SLATE_BRIDGE_CALLBACK u32 slate_xtx_bridge_timer_cancel(u64 handle);
SLATE_BRIDGE_CALLBACK u64 slate_xtx_bridge_timer_destroy(u64 handle);
SLATE_BRIDGE_CALLBACK u64 slate_xtx_bridge_fence_context_alloc(void);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_fence_create(u64 owner, u64 context, u64 seqno, u64 *handle);
SLATE_BRIDGE_CALLBACK u32 slate_xtx_bridge_fence_is_stub(u64 handle);
SLATE_BRIDGE_CALLBACK u32 slate_xtx_bridge_fence_own(u64 handle, u64 owner, u64 *context, u64 *seqno);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_fence_signal(u64 handle, s32 error);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_fence_set_error(u64 handle, s32 error);
SLATE_BRIDGE_CALLBACK u32 slate_xtx_bridge_fence_signaled(u64 handle);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_fence_put(u64 handle);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_bo_create(u64 drm, u64 size, u64 *handle);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_bo_put(u64 handle);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_memory_lock(u32 index);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_memory_unlock(u32 index);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_memory_work_queue(u32 index);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_memory_work_cancel(u32 index);
SLATE_BRIDGE_CALLBACK u64 slate_xtx_bridge_total_ram_bytes(void);
SLATE_BRIDGE_CALLBACK s64 slate_xtx_bridge_param_gtt_size_mb(void);
SLATE_BRIDGE_CALLBACK u64 slate_xtx_bridge_available_ram_bytes(void);
SLATE_BRIDGE_CALLBACK u64 slate_xtx_bridge_monotonic_ns(void);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_pages_create(u64 pdev, u64 cookie, u64 count, u32 cached, u64 *handle);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_pages_fill(u64 handle, const u64 *reuse, u64 count);
SLATE_BRIDGE_CALLBACK u64 slate_xtx_bridge_pages_drain(u64 handle, u64 *out, u64 capacity);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_pages_facts(u64 handle, u64 *cookie, u32 *cached);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_pages_free(u64 handle);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_pages_release_raw(const u64 *pages, u64 count, u32 cached);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_pool_lock(u32 index);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_pool_unlock(u32 index);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_pool_shrinker_register(u64 cookie, u64 *handle);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_pool_shrinker_unregister(u64 handle);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_pages_bus(u64 handle, u64 first, u64 *out, u64 count);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_pages_copy_to(u64 handle, u64 offset, const u8 *source, u64 length);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_pages_copy_from(u64 handle, u64 offset, u8 *destination, u64 length);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_ugem_create(u64 drm, u64 cookie, u64 size, u64 id, u64 *handle);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_ugem_handle_create(u64 drm_file, u64 gem, u32 *handle);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_ugem_take_creation(u64 gem);
struct dma_fence;
void slate_xtx_hold_fence_module(struct dma_fence *fence);
SLATE_BRIDGE_CALLBACK u64 slate_xtx_bridge_cs_batch_create(u32 capacity);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_cs_batch_lookup(u64 batch, u64 drm_file, u32 name, u64 *id);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_cs_batch_hold(u64 batch, u64 gem);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_cs_batch_lock(u64 batch, u32 slots);
SLATE_BRIDGE_CALLBACK u32 slate_xtx_bridge_cs_batch_needs_relock(u64 batch);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_cs_batch_unlock(u64 batch);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_cs_batch_input(u64 batch, u32 index, u32 explicit_sync, u64 *fence);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_cs_batch_publish(u64 batch, u64 fence, u32 write);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_cs_batch_free(u64 batch);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_ugem_put(u64 gem);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_ugem_lookup(u64 drm_file, u32 handle, u64 *id);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_ugem_mmap_offset(u64 gem, u64 *offset);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_ugem_unmap_cpu(u64 gem);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_ugem_detach(u64 gem);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_fault_insert_vram(u64 vmf, u64 pdev, u64 bar_offset, u64 run_pages);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_doorbell_facts(u64 pdev, u64 *start, u64 *length);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_fault_insert_doorbell(u64 vmf, u64 pdev, u64 bar_offset);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_fault_insert_page(u64 vmf, u64 pages, u64 index);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_copy_to_user(u64 user, const u8 *source, u64 length);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_copy_from_user(u64 user, u8 *destination, u64 length);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_syncobj_check(u64 drm_file, u32 handle);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_syncobj_wait(u64 drm_file, u32 handle);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_syncobj_signal(u64 drm_file, u32 handle, u64 point);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_device_lock(u32 index);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_device_trylock(u32 index);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_device_unlock(u32 index);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_syncobj_fence(u64 drm_file, u32 handle, u64 point, u32 flags, u64 *fence);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_syncobj_replace(u64 drm_file, u32 handle, u64 fence);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_syncobj_add_point(u64 drm_file, u32 handle, u64 point, u64 fence);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_thermal_check_schedule(u32 index, u64 delay_ms);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_thermal_check_cancel(u32 index);
SLATE_BRIDGE_CALLBACK s32 slate_xtx_bridge_param_runpm(void);
SLATE_BRIDGE_CALLBACK u32 slate_xtx_bridge_trace_runpm(void);
SLATE_BRIDGE_CALLBACK u32 slate_xtx_bridge_param_ppfeaturemask(void);
SLATE_BRIDGE_CALLBACK u64 slate_xtx_bridge_param_cg_mask(void);
SLATE_BRIDGE_CALLBACK u32 slate_xtx_bridge_param_pg_mask(void);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_pcie_link_caps(u64 pdev, u32 *gen, u32 *width);
SLATE_BRIDGE_CALLBACK u32 slate_xtx_bridge_ac_power(void);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_power_sysfs_add(u64 pdev, u64 cookie);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_power_sysfs_remove(u64 pdev);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_hwmon_register(u64 pdev, u64 cookie, u64 *handle);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_hwmon_unregister(u64 handle);
SLATE_BRIDGE_CALLBACK u32 slate_xtx_bridge_audio_enabled(u64 pdev);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_runpm_init(u64 pdev, u32 autosuspend_ms);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_runpm_fini(u64 pdev);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_runpm_get(u64 pdev);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_runpm_get_if_active(u64 pdev);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_runpm_put(u64 pdev);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_power_work_schedule(u32 index, u64 delay_ms);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_power_work_cancel(u32 index);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_video_work_schedule(u32 index, u64 delay_ms);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_video_work_cancel(u32 index);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_crtc_index(u64 drm_file, u32 object_id, u32 *index);
SLATE_BRIDGE_CALLBACK u32 slate_xtx_bridge_param_vcnfw_log(void);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_vcn_fwlog_create(u32 index, u32 instance);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_vcn_fwlog_remove(u32 index);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_orderly_poweroff(void);
SLATE_BRIDGE_CALLBACK u64 slate_xtx_bridge_fence_get(u64 fence);
SLATE_BRIDGE_CALLBACK u64 slate_xtx_bridge_fence_stub(void);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_fence_ref_put(u64 fence);
SLATE_BRIDGE_CALLBACK u32 slate_xtx_bridge_fence_is_signaled(u64 fence);
SLATE_BRIDGE_CALLBACK s32 slate_xtx_bridge_fence_error(u64 fence);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_fence_wait(u64 fence, u64 timeout_ns, u32 interruptible);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_fence_info(u64 fence, u64 *context, u64 *seqno);
SLATE_BRIDGE_CALLBACK u32 slate_xtx_bridge_fence_unwrap(u64 fence, u64 *out, u32 capacity);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_userq_hang_arm(u32 index, u64 delay_ms);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_userq_resume_arm(u32 index, u64 delay_ms);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_userq_resume_flush(u32 index);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_userq_works_cancel(u32 index);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_fence_watch(u64 fence, u64 token, u64 *watch);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_fence_unwatch(u64 watch);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_syncobj_create_handle(u64 drm_file, u64 fence, u32 *handle);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_syncobj_create_fd(u64 fence, u32 *fd);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_sync_file_fd(u64 fence, u32 *fd);
SLATE_BRIDGE_CALLBACK u32 slate_xtx_bridge_may_raise_priority(u64 drm_file);
SLATE_BRIDGE_CALLBACK u32 slate_xtx_bridge_param_reserved_vram_mb(void);
SLATE_BRIDGE_CALLBACK u32 slate_xtx_bridge_param_reserve_sysram_mb(void);
SLATE_BRIDGE_CALLBACK u64 slate_xtx_bridge_current_tgid(void);
SLATE_BRIDGE_CALLBACK u32 slate_xtx_bridge_reserve_privileges(u64 drm_file);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_dmem_register(u64 pdev, u64 bytes, u64 *handle);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_dmem_unregister(u64 handle);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_dmem_charge(u64 region, u64 bytes, u64 *handle);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_dmem_uncharge(u64 handle);
SLATE_BRIDGE_CALLBACK u32 slate_xtx_bridge_dmem_protected(u64 handle);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_fence_reserve_create(u64 count);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_fence_reserve_destroy(void);
SLATE_BRIDGE_CALLBACK u64 slate_xtx_bridge_fence_reserve_available(void);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_drm_unmap_cpu(u64 drm);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_log_timeout_owner(u64 pid);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_drm_wedged(u64 drm, u32 needs_rebind, u64 pid);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_kill_process(u64 pid);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_coredump_write_page(u64 page, u64 offset, const u8 *source, u64 length);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_coredump_submit(u64 pdev, u64 cookie, const u64 *pages, u64 page_count, u64 bytes);
SLATE_BRIDGE_CALLBACK u64 slate_xtx_bridge_pending_lock(void);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_pending_unlock(u64 flags);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_memory_trylock(u32 index);
SLATE_BRIDGE_CALLBACK u64 slate_xtx_bridge_param_lockup_timeout(u8 *buffer, u64 capacity);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_param_user_queue(void);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_recovery_work_queue(u32 index);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_recovery_work_cancel(u32 index);

/* Observability (M14): the upstream debugfs files of the DRM minor, the reset_mask and
 * ras/ sysfs files, and the amdgpu RAS parameters (observe_bridge.c). */
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_observe_attach(u32 index, u64 drm, u64 cookie, u32 engines, u32 ras);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_observe_ring_file(u32 index, u64 key, u32 kind, const u8 *name,
                                                             u64 length, u64 size);
SLATE_BRIDGE_CALLBACK u64 slate_xtx_bridge_real_seconds(void);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_observe_work_queue(u32 index);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_observe_work_cancel(u32 index);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_observe_detach(u32 index);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_param_ras_enable(void);
SLATE_BRIDGE_CALLBACK u32 slate_xtx_bridge_param_ras_mask(void);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_param_bad_page_threshold(void);

/* The drm_driver PRIME import hook in memory_bridge.c; not part of the Rust ABI. */
struct drm_device;
extern const struct drm_driver slate_xtx_drm_driver;
struct dma_buf;
struct dma_buf_attachment;
struct sg_table;
struct drm_gem_object;
struct drm_gem_object *slate_xtx_gem_prime_import(struct drm_device *drm, struct dma_buf *dmabuf);
struct drm_gem_object *slate_xtx_gem_import_sg_table(struct drm_device *drm, struct dma_buf_attachment *attach, struct sg_table *sgt);

/* Scanout pinning for the display bridge (M10), in memory_bridge.c; not part of the Rust ABI. */
int slate_xtx_scanout_tiling(struct drm_gem_object *object, u64 *tiling, u64 *secondary_dcc_offset);
int slate_xtx_scanout_pin(struct drm_gem_object *object, u64 *vram_offset);
void slate_xtx_scanout_unpin(struct drm_gem_object *object);
/* A dumb buffer maps through the VRAM BAR for the fbdev console (memory_bridge.c, M10). */
void slate_xtx_ugem_set_dumb(struct drm_gem_object *object);

/*
 * Display (M10). Rust's display block creates the display manager and runs its
 * steps through these calls; kernel/dm calls back into Rust for ATOM tables, GPU
 * memory, validation arenas, VRR decisions and timing reports. Layouts mirror
 * src/display/mod.rs and kernel/display.rs.
 */
#define SLATE_XTX_DISPLAY_BASES 8
#define SLATE_XTX_DISPLAY_OP_HW_INIT 1
#define SLATE_XTX_DISPLAY_OP_HW_FINI 2
#define SLATE_XTX_DISPLAY_OP_SUSPEND 3
#define SLATE_XTX_DISPLAY_OP_RESUME 4
#define SLATE_XTX_DISPLAY_OP_FREEZE 5
#define SLATE_XTX_DISPLAY_OP_REPLAY 6
#define SLATE_XTX_DISPLAY_OP_HOLD_STATIC 7
#define SLATE_XTX_DISPLAY_KIND_MANAGER 1
#define SLATE_XTX_DISPLAY_KIND_STATE 2
#define SLATE_XTX_DISPLAY_KIND_ATOMIC_STATE 3
#define SLATE_XTX_DISPLAY_KIND_DC_OBJECT 4
#define SLATE_XTX_DISPLAY_MAX_OUTPUTS 4

struct slate_xtx_display_tiling {
    u32 num_pipes;
    u32 num_pkrs;
    u32 num_se;
    u32 num_rb_per_se;
    u32 max_compress_frags;
    u32 pipe_interleave;
};

struct slate_xtx_display_setup {
    u64 cookie;
    u64 pdev;
    u64 registers;
    u64 vram_bar;
    u64 vbios;
    u64 vbios_offset;
    u64 vbios_length;
    u64 dmcub_firmware;
    u64 fb_start;
    u64 fb_offset;
    u64 pool_offset;
    u64 pool_bytes;
    u64 pool_gpu_address;
    u32 dcn_bases[SLATE_XTX_DISPLAY_BASES];
    u32 nbio_bases[SLATE_XTX_DISPLAY_BASES];
    u32 clk_bases[SLATE_XTX_DISPLAY_BASES];
    u32 dmcub_version;
    u32 dmcub_inst_const_offset;
    u32 dmcub_inst_const_bytes;
    u32 dmcub_bss_data_offset;
    u32 dmcub_bss_data_bytes;
    u32 external_rev_id;
    u32 chip_id;
    u32 revision;
    struct slate_xtx_display_tiling tiling;
    u64 atom_scratch;
};

struct slate_display_vrr_config {
    u32 supported;
    u32 state;
    u64 min_uhz;
    u64 max_uhz;
    u64 fixed_uhz;
    u32 btr;
    u32 vsif;
};

struct slate_display_output_timing {
    u32 active;
    u32 h_active;
    u32 v_active;
    u32 h_total;
    u32 v_total;
    u32 pixel_clock_khz;
    u32 bpc;
    u32 vrr_state;
    u32 vrr_min_hz;
    u32 vrr_max_hz;
};

struct slate_display_raster {
    u32 clock_khz;
    u32 htotal;
    u32 vdisplay;
    u32 vsync_start;
    u32 vsync_end;
    u32 vtotal;
};

#define SLATE_XTX_DISPLAY_VIDEO_RATES 11

SLATE_RUST_EXPORT u32 slate_xtx_rust_display_fs_modes(const struct slate_display_raster *base, u32 min_hz, u32 max_hz, u32 *vtotals);
SLATE_RUST_EXPORT u64 slate_xtx_rust_display_fixed_uhz(u32 clock_khz, u32 htotal, u32 vtotal);
SLATE_RUST_EXPORT int slate_xtx_rust_display_hdmi_vrr(const u8 *edid, u64 bytes, u32 *min_hz, u32 *max_hz);

/* DP07: the AMD vendor block (FreeSync range) of an EDID; mirrored by kernel/display.rs. */
struct slate_display_amd_vsdb {
    u32 version;
    u32 freesync;
    u32 min_hz;
    u32 max_hz;
};

SLATE_RUST_EXPORT int slate_xtx_rust_display_amd_vsdb(const u8 *edid, u64 bytes, struct slate_display_amd_vsdb *vsdb);

/* DP03/DP02: one DisplayPort MST link and its streams for Rust's bandwidth plan
 * (src/display/mst.rs); mirrored by kernel/display.rs. */
#define SLATE_XTX_DISPLAY_MST_STREAMS 6

struct slate_display_mst_link {
    u32 pbn_div;
    u32 slots;
    u32 fec_x1000;
};

struct slate_display_mst_stream {
    u32 stream_kbps;
    u32 min_kbps;
    u32 max_kbps;
    u32 min_bpp_x16;
    u32 max_bpp_x16;
    u32 compressible;
    u32 fixed_pbn;
    u32 port_full_pbn;
};

struct slate_display_mst_choice {
    u32 pbn;
    u32 dsc;
    u32 bpp_x16;
};

SLATE_RUST_EXPORT u32 slate_xtx_rust_display_mst_pbn_div(u32 link_kbps);
SLATE_RUST_EXPORT u32 slate_xtx_rust_display_mst_mode_pbn(u32 clock_khz, u32 bpp_x16);
SLATE_RUST_EXPORT u32 slate_xtx_rust_display_mst_peak_pbn(u32 kbps, u32 fec_x1000);
SLATE_RUST_EXPORT u32 slate_xtx_rust_display_mst_kbps_for_pbn(u32 pbn);
SLATE_RUST_EXPORT int slate_xtx_rust_display_mst_plan(const struct slate_display_mst_link *link, const struct slate_display_mst_stream *streams, u32 count, struct slate_display_mst_choice *choices, u32 max_compression);
SLATE_RUST_EXPORT int slate_xtx_rust_atom_execute(u64 cookie, u32 index, u32 *params, u32 bytes);
SLATE_RUST_EXPORT int slate_xtx_rust_atom_cmd_header(u64 cookie, u32 index, u8 *frev, u8 *crev);
SLATE_RUST_EXPORT int slate_xtx_rust_display_gpu_alloc(u64 cookie, u64 bytes, u64 align, u64 *offset);
SLATE_RUST_EXPORT void slate_xtx_rust_display_gpu_free(u64 cookie, u64 offset);
SLATE_RUST_EXPORT int slate_xtx_rust_display_arena_begin(u64 cookie);
SLATE_RUST_EXPORT int slate_xtx_rust_display_arena_hold(u64 cookie, u32 arena, u32 kind, u64 object);
SLATE_RUST_EXPORT void slate_xtx_rust_display_arena_end(u64 cookie, u32 arena);
SLATE_RUST_EXPORT u32 slate_xtx_rust_vblank_count(u32 count, u32 line, u32 start, u32 mask);
SLATE_RUST_EXPORT int slate_xtx_rust_scanout_line(u32 line, u32 start, u32 end, u32 total);
SLATE_RUST_EXPORT int slate_xtx_rust_restart_vblank(u64 handle, u32 count);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_replay_clock(u64 handle, u32 index);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_replay_timing(u64 handle, u32 index);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_replay_enable(u64 handle, u32 index);
SLATE_RUST_EXPORT void slate_xtx_rust_display_vrr(u32 min_hz, u32 max_hz, u32 mode_hz, u32 vrr_enabled, u64 fixed_uhz, struct slate_display_vrr_config *config);
SLATE_RUST_EXPORT u32 slate_xtx_rust_display_vrr_capable(u32 min_hz, u32 max_hz);
SLATE_RUST_EXPORT void slate_xtx_rust_display_timings(u64 cookie, const struct slate_display_output_timing *outputs, u32 count, u32 connected);
SLATE_RUST_EXPORT int slate_xtx_rust_display_apply_power(u64 cookie);
SLATE_RUST_EXPORT int slate_xtx_rust_dumb_layout(u32 width, u32 height, u32 bpp, u32 *pitch, u64 *size);
SLATE_RUST_EXPORT s64 slate_xtx_rust_display_report(u8 *buffer, u64 capacity);

SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_display_create(const struct slate_xtx_display_setup *setup, u64 *handle);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_display_op(u64 handle, u32 op, u64 argument, u64 *result);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_display_release(u32 kind, u64 handle);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_display_irq(u64 handle, u32 src_id, u32 context);

/* KFD (M15): /dev/slate_kfd ioctl shapes, mirrored in src/uapi/kfd.rs. */
#define SLATE_XTX_KFD_DIR_SHIFT 30
#define SLATE_XTX_KFD_VALID (1u << 29)
#define SLATE_XTX_KFD_SIZE_MASK (SLATE_XTX_KFD_VALID - 1)
#define SLATE_XTX_KFD_DIR_IN 1u
#define SLATE_XTX_KFD_DIR_OUT 2u
/* AMDKFD_IOC_CREATE_PROCESS's number, which changes the file's process. */
#define SLATE_XTX_KFD_CREATE_PROCESS 0x27

/* Where a KFD mmap points: a range of one BAR of a pci_dev, mapped uncached. */
struct slate_kfd_mapping {
    u64 pdev;
    u32 bar;
    u32 pad;
    u64 offset;
};

/* The PCI identity KFD's gpu_id and topology use. */
struct slate_kfd_pci {
    u32 devfn;
    u32 bus;
    u32 domain;
    u32 vendor;
    u32 device;
    u32 subsystem_vendor;
    u32 subsystem_device;
    u32 revision;
    /* AtomicOp requests to the root are enabled (adev->have_atomics_support). */
    u32 atomics;
};

/* What an HMM fault of an SVM range found (slate_xtx_bridge_kfd_hmm_get). */
#define SLATE_KFD_HMM_SYSTEM 0
#define SLATE_KFD_HMM_VRAM 1
#define SLATE_KFD_HMM_MIXED 2
struct slate_kfd_hmm {
    u64 gem;
    u64 pages;
    u64 seq;
    u64 vram_first;
    u32 writable;
    u32 kind;
    u32 vram_slot;
    /* SLATE_KFD_HMM_MIXED: the pages from the start that share one residency. */
    u32 first_run;
};

/* The CPU node's facts (kfd_create_vcrat_image_cpu inputs). */
struct slate_kfd_cpu {
    u32 cores;
    u32 max_clock_mhz;
    u64 ram_bytes;
    u32 mem_width;
    u32 mem_clock_mhz;
    /* The ACPI DSDT header's OEM id (6 bytes), table id (8 bytes) and revision. */
    u64 oem_id;
    u64 oem_table_id;
    u32 oem_revision;
    u32 pad;
};

SLATE_RUST_EXPORT s64 slate_xtx_rust_kfd_open(u64 mm, u64 tgid);
SLATE_RUST_EXPORT void slate_xtx_rust_kfd_release(u64 handle);
SLATE_RUST_EXPORT u32 slate_xtx_rust_kfd_ioctl_shape(u32 number);
SLATE_RUST_EXPORT int slate_xtx_rust_kfd_ioctl(u64 handle, u64 mm, u32 number, u8 *argument, u32 size);
SLATE_RUST_EXPORT int slate_xtx_rust_kfd_mmap(u64 handle, u64 mm, u64 offset, u64 size, struct slate_kfd_mapping *map);
SLATE_RUST_EXPORT s64 slate_xtx_rust_kfd_topology_show(u32 kind, u32 node, u32 index, u8 *buffer, u64 capacity);
SLATE_RUST_EXPORT u32 slate_xtx_rust_kfd_topology_count(u32 kind, u32 node);
SLATE_RUST_EXPORT void slate_xtx_rust_kfd_irq_work(u32 index);
SLATE_RUST_EXPORT void slate_xtx_rust_kfd_attach_work(u32 index);
SLATE_RUST_EXPORT s64 slate_xtx_rust_kfd_create_process(u64 handle, u64 mm);
SLATE_RUST_EXPORT void slate_xtx_rust_kfd_svm_unmapped(u64 owner, u64 notifier, u64 start, u64 last);
SLATE_RUST_EXPORT void slate_xtx_rust_kfd_svm_invalidate(u32 device, u32 file, u32 userptr, u32 release);
SLATE_RUST_EXPORT void slate_xtx_rust_kfd_svm_page_get(u32 device, u32 slot);
SLATE_RUST_EXPORT void slate_xtx_rust_kfd_svm_page_free(u32 device, u32 slot);
SLATE_RUST_EXPORT int slate_xtx_rust_kfd_svm_cpu_fault(u32 device, u64 fault, u64 address, u64 vma_start, u64 vma_end,
                                                     u64 mm);
SLATE_RUST_EXPORT int slate_xtx_rust_kfd_svm_copy(u32 device, const u64 *vram, u64 count, u64 pages, u32 to_vram);
SLATE_RUST_EXPORT void slate_xtx_rust_kfd_svm_gc_work(u32 device);
SLATE_RUST_EXPORT s64 slate_xtx_rust_kfd_proc_show(u64 owner, u32 kind, u32 queue_id, u8 *buffer, u64 capacity);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_kfd_register(u32 nodes, u32 kfd_name);
SLATE_BRIDGE_CALLBACK u32 slate_xtx_bridge_kfd_name_auto(void);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_kfd_unregister(void);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_kfd_lock(void);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_kfd_unlock(void);
SLATE_BRIDGE_CALLBACK u64 slate_xtx_bridge_kfd_generation(void);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_kfd_wake(void);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_kfd_wait(u64 seen, u64 timeout_ms, u64 *left_ms);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_kfd_irq_queue(u32 index);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_kfd_irq_cancel(u32 index);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_kfd_attach_queue(u32 index);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_kfd_attach_cancel(u32 index);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_kfd_drm_file_get(u32 fd, u64 *drm, u64 *drm_file, u32 *file_id, u64 *filp);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_kfd_file_put(u64 filp);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_kfd_handle_delete(u64 drm_file, u32 handle);
SLATE_BRIDGE_CALLBACK u32 slate_xtx_bridge_kfd_render_minor(u64 drm);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_kfd_pci_facts(u64 pdev, struct slate_kfd_pci *out);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_kfd_cpu_facts(struct slate_kfd_cpu *out);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_kfd_userptr_get(u64 drm, u64 tgid, u64 notifier, u64 user, u64 size,
                                                           u32 with_gem, struct slate_kfd_hmm *out);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_kfd_mmio_pin(u64 drm, u64 pdev, u32 bar, u64 offset, u64 *gem, u64 *handle);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_kfd_userptr_abort(u64 gem, u64 handle);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_kfd_userptr_publish(u64 gem, u64 id, u64 drm_file, u32 *handle);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_kfd_dmabuf_export(u64 drm_file, u32 handle, u32 flags);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_kfd_dmabuf_import(u64 drm, u64 drm_file, u32 fd, u32 *handle);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_kfd_dmabuf_info(u64 drm, u32 fd, u64 *id, u64 *size);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_kfd_smi_open(void);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_kfd_smi_emit(u32 event, u32 tgid, const u8 *line, u32 length);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_kfd_current_comm(u8 *out);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_kfd_pid_lookup(u32 pid, u64 *tgid, u64 *mm, u32 *traced, u8 *comm);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_kfd_event_file_get(u32 fd, u64 *filp);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_kfd_event_file_hold(u64 filp);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_kfd_event_file_write(u64 filp);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_kfd_svm_notifier_insert(u64 owner, u64 tgid, u32 device, u32 file, u64 start,
                                                                   u64 last, u64 *out);
SLATE_BRIDGE_CALLBACK u32 slate_xtx_bridge_kfd_svm_stale(u64 notifier, u64 seq);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_kfd_hmm_read_lock(u32 index);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_kfd_hmm_read_unlock(u32 index);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_kfd_hmm_get(u64 drm, u64 tgid, u32 device, u64 notifier, u64 user, u64 size,
                                                       struct slate_kfd_hmm *out);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_kfd_pgmap_register(u32 index, u64 drm, u64 bytes, u64 *base_pfn);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_kfd_pgmap_unregister(u32 index);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_kfd_svm_gc_queue(u32 index);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_kfd_svm_gc_cancel(u32 index);
SLATE_BRIDGE_CALLBACK long slate_xtx_bridge_kfd_migrate(u32 index, u64 tgid, u64 fault, u64 start, u64 count, u64 *vram,
                                                        u32 slot, u64 first, u32 to_vram);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_kfd_svm_notifier_remove(u64 handle);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_kfd_svm_notifier_retire(u64 handle);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_kfd_remote_access(u64 tgid, u64 address, u8 *buffer, u32 length, u32 write);
SLATE_BRIDGE_CALLBACK u32 slate_xtx_bridge_kfd_traced_by_current(u64 tgid);
SLATE_BRIDGE_CALLBACK u32 slate_xtx_bridge_kfd_checkpoint_capable(void);
SLATE_BRIDGE_CALLBACK u32 slate_xtx_bridge_kfd_perfmon_capable(void);
SLATE_BRIDGE_CALLBACK u64 slate_xtx_bridge_kfd_proc_add(u64 owner, u64 parent, u32 pid, u32 context, u32 gpu_id);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_kfd_proc_remove(u64 handle);
SLATE_BRIDGE_CALLBACK u64 slate_xtx_bridge_kfd_proc_queue_add(u64 handle, u64 owner, u32 queue_id);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_kfd_proc_queue_remove(u64 handle);
SLATE_BRIDGE_CALLBACK u32 slate_xtx_bridge_kfd_task_pid(u64 tgid);
SLATE_BRIDGE_CALLBACK int slate_xtx_bridge_kfd_criu_dmabuf(u64 drm_file, u32 handle, u32 flags, u64 *file);
SLATE_BRIDGE_CALLBACK void slate_xtx_bridge_kfd_fd_commit(u32 fd, u64 file, u32 install);

/* A KFD process's address space by global tgid (kfd_bridge.c, for memory_bridge.c); not part of the Rust ABI. */
struct mm_struct;
struct mm_struct *slate_xtx_kfd_mm_get(u64 tgid);
/* The interval notifier of an SVM range, for HMM faults (kfd_bridge.c, for memory_bridge.c). */
struct mmu_interval_notifier;
struct mmu_interval_notifier *slate_xtx_kfd_svm_mni(u64 handle);
u32 slate_xtx_kfd_svm_device(u64 handle);
/* The system pages of a KFD SVM migration as a DMA-mapped page array (memory_bridge.c). */
struct drm_device;
struct page;
u64 slate_xtx_kfd_pages_wrap(struct drm_device *drm, struct page **list, u64 count);
/* A device's SVM pagemap for HMM, and whether a page is one of its VRAM pages (kfd_bridge.c). */
void *slate_xtx_kfd_pgmap_owner(u32 index);
bool slate_xtx_kfd_svm_page_info(u32 index, struct page *page, u32 *slot, u64 *page_index);

/* KMS objects for drm_bridge.c before drm_dev_register (kms_bridge.c); not part of the Rust ABI. */
int slate_xtx_kms_attach(struct drm_device *drm, u64 cookie);
void slate_xtx_kms_registered(struct drm_device *drm, u64 cookie);
void slate_xtx_kms_unregistering(struct drm_device *drm);
/* drm_driver.debugfs_init (observe_bridge.c): the amdgpu_* files of the primary minor. */
struct drm_minor;
void slate_xtx_bridge_ugem_report_leaks(struct drm_device *drm);
void slate_xtx_observe_debugfs_init(struct drm_minor *minor);
void __iomem *slate_xtx_kms_vram(struct drm_device *drm, resource_size_t *bytes);

/* A BAR's kernel mapping for kernel/dm (pci_bridge.c); not part of the Rust ABI. */
void __iomem *slate_xtx_bar_base(u64 handle, resource_size_t *bytes);

/* The reserve's sysfs group in reserve_bridge.c, created by the driver core. */
struct attribute_group;
extern const struct attribute_group *slate_xtx_reserve_groups[];

/* C-only module services in sys_bridge.c, async_bridge.c and kfd_bridge.c; not part of the Rust ABI. */
int slate_xtx_services_init(void);
void slate_xtx_services_exit(void);
int slate_xtx_async_init(void);
void slate_xtx_async_exit(void);
void slate_xtx_kfd_pgmaps_fini(void);

#endif
