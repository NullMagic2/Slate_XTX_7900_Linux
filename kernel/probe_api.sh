#!/bin/sh
# Module: kernel.probe_api
# Purpose: Probe kernel headers for API shapes and emit kernel_api.h for the bridge.
# Created: 2026-12-09
# Architecture: kernel/Makefile runs this against the target tree; the generated
# header carries one define per optional API and doubles as the per-kernel probe
# report that build.sh saves. Rust never sees these results.

set -eu

if [ "$#" -ne 1 ]; then
    echo "usage: probe_api.sh KERNEL_SOURCE_TREE" >&2
    exit 2
fi

tree=$1

# Each probe: kind|define|header|extended regex, matched against the header with
# newlines folded into spaces so multi-line prototypes match. "optional" emits a
# define when found; "required" stops the build naming the missing API.
probes='
optional|SLATE_XTX_HAVE_PRIME_FD_HELPERS|include/drm/drm_prime.h|int drm_gem_prime_handle_to_fd\(
optional|SLATE_XTX_HAVE_DRM_DRIVER_DATE|include/drm/drm_drv.h|char \*date;
optional|SLATE_XTX_HAVE_WEDGED_EVENT|include/drm/drm_drv.h|int drm_dev_wedged_event\(
optional|SLATE_XTX_HAVE_WEDGED_EVENT_TASK|include/drm/drm_drv.h|drm_dev_wedged_event\([^)]*drm_wedge_task_info
optional|SLATE_XTX_HAVE_IMPORT_NS_STRING|include/linux/module.h|MODULE_INFO\(import_ns, ns\)
optional|SLATE_XTX_HAVE_IOSYS_MAP|include/linux/iosys-map.h|struct iosys_map \{
optional|SLATE_XTX_HAVE_DMA_RESV_SINGLETON|include/linux/dma-resv.h|int dma_resv_get_singleton\(
optional|SLATE_XTX_HAVE_DMA_RESV_USAGE|include/linux/dma-resv.h|enum dma_resv_usage \{
optional|SLATE_XTX_HAVE_FENCE_SET_DEADLINE|include/linux/dma-fence.h|\(\*set_deadline\)
optional|SLATE_XTX_HAVE_SHRINKER_ALLOC|include/linux/shrinker.h|struct shrinker \*shrinker_alloc\(
optional|SLATE_XTX_HAVE_REGISTER_SHRINKER_NAME|include/linux/shrinker.h|register_shrinker\(struct shrinker \*shrinker,[[:space:]]*const char \*fmt
optional|SLATE_XTX_HAVE_TIMER_DELETE_SYNC|include/linux/timer.h|int timer_delete_sync\(
optional|SLATE_XTX_HAVE_TIMER_CONTAINER_OF|include/linux/timer.h|define timer_container_of\(
optional|SLATE_XTX_HAVE_HRTIMER_SETUP|include/linux/hrtimer.h|void hrtimer_setup\(
optional|SLATE_XTX_HAVE_DISABLE_WORK_SYNC|include/linux/workqueue.h|bool disable_work_sync\(
optional|SLATE_XTX_HAVE_DMA_FENCE_UNWRAP|include/linux/dma-fence-unwrap.h|define dma_fence_unwrap_for_each\(
optional|SLATE_XTX_HAVE_DISABLE_DELAYED_WORK_SYNC|include/linux/workqueue.h|bool disable_delayed_work_sync\(
optional|SLATE_XTX_HAVE_VM_FLAGS_SET|include/linux/mm.h|void vm_flags_set\(
optional|SLATE_XTX_HAVE_PCI_APERTURE|include/linux/aperture.h|aperture_remove_conflicting_pci_devices\(
optional|SLATE_XTX_HAVE_PCI_GET_BASE_CLASS|include/linux/pci.h|struct pci_dev \*pci_get_base_class\(
optional|SLATE_XTX_HAVE_FW_SEC_BUSNR|include/linux/pci.h|fw_sec_busnr;
optional|SLATE_XTX_HAVE_PCI_RESIZE_EXCLUDE|include/linux/pci.h|pci_resize_resource\([^)]*exclude_bars
optional|SLATE_XTX_HAVE_DMEM_CGROUP|include/linux/cgroup_dmem.h|bool dmem_cgroup_state_evict_valuable\(
optional|SLATE_XTX_HAVE_DMEM_CGROUP_INIT|include/linux/cgroup_dmem.h|struct dmem_cgroup_init \{
optional|SLATE_XTX_HAVE_DRM_DISPLAY_DIR|include/drm/display/drm_dp_helper.h|drm_dp_dpcd_read
optional|SLATE_XTX_HAVE_LINUX_FPU_H|include/linux/fpu.h|asm/fpu.h
optional|SLATE_XTX_HAVE_KERNEL_FPU_AVAILABLE|arch/x86/include/asm/fpu.h|kernel_fpu_available\(
optional|SLATE_XTX_HAVE_USLEEP_RANGE_STATE|include/linux/delay.h|void usleep_range_state\(
optional|SLATE_XTX_HAVE_STR_YES_NO|include/linux/string_helpers.h|str_yes_no\(
optional|SLATE_XTX_HAVE_STRING_CHOICES|include/linux/string_choices.h|str_yes_no\(
optional|SLATE_XTX_HAVE_DRM_ATOMIC_COMMIT|include/drm/drm_atomic.h|struct drm_atomic_commit \{
optional|SLATE_XTX_HAVE_ATOMIC_CREATE_STATE|include/drm/drm_crtc.h|\(\*atomic_create_state\)
optional|SLATE_XTX_HAVE_MAX_DSC_BPP|include/drm/drm_connector.h|max_dsc_bpp;
optional|SLATE_XTX_HAVE_DRM_ELD_H|include/drm/drm_eld.h|drm_eld_size
optional|SLATE_XTX_HAVE_ELD_MUTEX|include/drm/drm_connector.h|struct mutex eld_mutex;
optional|SLATE_XTX_HAVE_RELAXED_MINMAX|include/linux/minmax.h|__types_ok
optional|SLATE_XTX_HAVE_MST_ATOMIC_PAYLOAD|include/drm/display/drm_dp_mst_helper.h|struct drm_dp_mst_atomic_payload \{
optional|SLATE_XTX_HAVE_MST_REMOVE_PAYLOAD_PART2|include/drm/display/drm_dp_mst_helper.h|void drm_dp_remove_payload_part2\(
optional|SLATE_XTX_HAVE_MST_REMOVE_PAYLOAD_OLD_NEW|include/drm/display/drm_dp_mst_helper.h|void drm_dp_remove_payload\([^)]*old_payload
optional|SLATE_XTX_HAVE_MST_ADD_PAYLOAD_PART2_STATE|include/drm/display/drm_dp_mst_helper.h|int drm_dp_add_payload_part2\(struct drm_dp_mst_topology_mgr \*mgr, struct drm_atomic_(state|commit) \*state
optional|SLATE_XTX_HAVE_MST_PBN_DIV_FIXED|include/drm/display/drm_dp_mst_helper.h|fixed20_12 pbn_div;
optional|SLATE_XTX_HAVE_CLASS_CREATE_NAME_ONLY|include/linux/device/class.h|class_create\(const char \*name\)
optional|SLATE_XTX_HAVE_PAGEMAP_FOLIO_FREE|include/linux/memremap.h|void \(\*folio_free\)\(struct folio
optional|SLATE_XTX_HAVE_ZONE_DEVICE_PAGE_INIT|include/linux/memremap.h|void zone_device_page_init\(struct page \*page\);
optional|SLATE_XTX_HAVE_ZONE_DEVICE_PAGE_INIT_ORDER|include/linux/memremap.h|void zone_device_page_init\(struct page \*page, struct dev_pagemap \*pgmap
optional|SLATE_XTX_HAVE_MIGRATE_FAULT_PAGE|include/linux/migrate.h|struct page[[:space:]]+\*fault_page;
optional|SLATE_XTX_HAVE_MST_HPD_IRQ_HANDLE_EVENT|include/drm/display/drm_dp_mst_helper.h|int drm_dp_mst_hpd_irq_handle_event\(
optional|SLATE_XTX_HAVE_MST_PASSTHROUGH_AUX|include/drm/display/drm_dp_mst_helper.h|struct drm_dp_aux \*passthrough_aux;
optional|SLATE_XTX_HAVE_MST_PASSTHROUGH_AUX|include/drm/drm_dp_mst_helper.h|struct drm_dp_aux \*passthrough_aux;
optional|SLATE_XTX_HAVE_MST_MGR_INIT_LINK_CAPS|include/drm/drm_dp_mst_helper.h|drm_dp_mst_topology_mgr_init\([^)]*max_lane_count
optional|SLATE_XTX_HAVE_MST_ENABLE_DSC_PBN_DIV|include/drm/drm_dp_mst_helper.h|drm_dp_mst_atomic_enable_dsc\([^)]*pbn_div
optional|SLATE_XTX_HAVE_CONNECTOR_DYNAMIC_INIT|include/drm/drm_connector.h|int drm_connector_dynamic_init\(
optional|SLATE_XTX_HAVE_ATOMIC_BEST_ENCODER_STATE|include/drm/drm_modeset_helper_vtables.h|\(\*atomic_best_encoder\)\(struct drm_connector \*connector, struct drm_atomic_(state|commit) \*state\)
optional|SLATE_XTX_HAVE_KZALLOC_OBJ|include/linux/slab.h|define kzalloc_obj\(
optional|SLATE_XTX_HAVE_DRM_EDID_CONNECTOR_UPDATE|include/drm/drm_edid.h|int drm_edid_connector_update\(
optional|SLATE_XTX_HAVE_DRM_EDID_ALLOC|include/drm/drm_edid.h|struct drm_edid \*drm_edid_alloc\(
optional|SLATE_XTX_HAVE_PLANE_HELPER_ATOMIC_STATE|include/drm/drm_modeset_helper_vtables.h|int \(\*atomic_check\)\(struct drm_plane \*plane, struct drm_atomic_(state|commit) \*state\)
optional|SLATE_XTX_HAVE_CRTC_HELPER_ATOMIC_STATE|include/drm/drm_modeset_helper_vtables.h|void \(\*atomic_flush\)\(struct drm_crtc \*crtc, struct drm_atomic_(state|commit) \*state\)
optional|SLATE_XTX_HAVE_CONNECTOR_MODE_VALID_CONST|include/drm/drm_modeset_helper_vtables.h|\(\*mode_valid\)\(struct drm_connector \*connector, const struct drm_display_mode \*mode\)
optional|SLATE_XTX_HAVE_CONNECTOR_DETECT_CTX|include/drm/drm_modeset_helper_vtables.h|int \(\*detect_ctx\)
optional|SLATE_XTX_HAVE_VRR_CAPABLE_PROPERTY|include/drm/drm_connector.h|drm_connector_attach_vrr_capable_property\(
optional|SLATE_XTX_HAVE_DRM_VBLANK_WORK|include/drm/drm_vblank.h|drm_crtc_vblank_count_and_time\(
optional|SLATE_XTX_HAVE_DRM_PRINT_DRM_DBG|include/drm/drm_print.h|define drm_dbg_kms\(
optional|SLATE_XTX_HAVE_DSC_HELPER_DIR|include/drm/display/drm_dsc_helper.h|drm_dsc_pps_payload_pack
optional|SLATE_XTX_HAVE_FB_MODIFIERS_NOT_SUPPORTED|include/drm/drm_mode_config.h|fb_modifiers_not_supported
optional|SLATE_XTX_HAVE_ALLOW_FB_MODIFIERS|include/drm/drm_mode_config.h|bool allow_fb_modifiers;
optional|SLATE_XTX_HAVE_DRM_FBDEV_TTM|include/drm/drm_fbdev_ttm.h|drm_fbdev_ttm_setup
optional|SLATE_XTX_HAVE_DRM_CLIENT_SETUP|include/drm/clients/drm_client_setup.h|void drm_client_setup\(
optional|SLATE_XTX_HAVE_DRM_FBDEV_GENERIC|include/drm/drm_fbdev_generic.h|drm_fbdev_generic_setup
optional|SLATE_XTX_HAVE_FB_HELPER_GENERIC|include/drm/drm_fb_helper.h|void drm_fbdev_generic_setup\(
required|drm_dev_alloc|include/drm/drm_drv.h|struct drm_device \*drm_dev_alloc\(
required|drm_dev_enter|include/drm/drm_drv.h|bool drm_dev_enter\(
required|drm_dev_unplug|include/drm/drm_drv.h|void drm_dev_unplug\(
required|DEFINE_DRM_GEM_FOPS|include/drm/drm_gem.h|define DEFINE_DRM_GEM_FOPS
required|DRIVER_SYNCOBJ_TIMELINE|include/drm/drm_drv.h|DRIVER_SYNCOBJ_TIMELINE
required|DRM_RENDER_ALLOW|include/drm/drm_ioctl.h|DRM_RENDER_ALLOW
required|drmm_mode_config_init|include/drm/drm_mode_config.h|int (__must_check )?drmm_mode_config_init\(
required|drm_atomic_helper_commit|include/drm/drm_atomic_helper.h|int drm_atomic_helper_commit\(
required|drm_atomic_helper_shutdown|include/drm/drm_atomic_helper.h|void drm_atomic_helper_shutdown\(
optional|SLATE_XTX_HAVE_FB_CREATE_INFO|include/drm/drm_gem_framebuffer_helper.h|drm_gem_fb_create\([^;]*const struct drm_format_info \*
optional|SLATE_XTX_HAVE_GET_FORMAT_INFO_MOD|include/drm/drm_mode_config.h|\(\*get_format_info\)\(u32[[:space:]]+pixel_format,[[:space:]]*u64[[:space:]]+modifier\)
optional|SLATE_XTX_HAVE_FILL_FB_STRUCT_INFO|include/drm/drm_modeset_helper.h|drm_helper_mode_fill_fb_struct\([^;]*const struct drm_format_info \*
required|drm_gem_fb_create|include/drm/drm_gem_framebuffer_helper.h|drm_gem_fb_create\(
required|dma_fence_init|include/linux/dma-fence.h|void dma_fence_init\(
required|dma_fence_begin_signalling|include/linux/dma-fence.h|bool dma_fence_begin_signalling\(
required|dma_buf_export|include/linux/dma-buf.h|struct dma_buf \*dma_buf_export\(
required|pci_iomap|include/asm-generic/pci_iomap.h|pci_iomap\(
required|pci_request_region|include/linux/pci.h|int (__must_check )?pci_request_region\(
required|pci_alloc_irq_vectors|include/linux/pci.h|int pci_alloc_irq_vectors\(
required|pci_irq_vector|include/linux/pci.h|int pci_irq_vector\(
required|request_threaded_irq|include/linux/interrupt.h|request_threaded_irq\(
required|dma_map_sgtable|include/linux/dma-mapping.h|int dma_map_sgtable\(
required|dma_set_mask_and_coherent|include/linux/dma-mapping.h|int dma_set_mask_and_coherent\(
required|pci_map_rom|include/linux/pci.h|pci_map_rom\(
required|pcie_aspm_enabled|include/linux/pci.h|bool pcie_aspm_enabled\(
required|request_firmware|include/linux/firmware.h|int request_firmware\(
required|firmware_request_nowarn|include/linux/firmware.h|int firmware_request_nowarn\(
required|alloc_workqueue|include/linux/workqueue.h|alloc_workqueue
required|sysfs_emit|include/linux/sysfs.h|int sysfs_emit\(
'

printf '/* Generated by kernel.probe_api for %s; do not edit. */\n' "$tree"
printf '#ifndef SLATE_XTX_KERNEL_API_H\n#define SLATE_XTX_KERNEL_API_H\n'

# A missing required API also fails the script, so Kbuild stops before compiling.
missing=0
while IFS='|' read -r kind name header pattern; do
    [ -n "$kind" ] || continue

    # A space in a pattern matches any run of blanks, since headers mix tabs and spaces.
    pattern=$(printf '%s' "$pattern" | sed 's/ /[[:space:]]+/g')

    if [ -f "$tree/$header" ] && tr '\n' ' ' < "$tree/$header" | grep -Eq -- "$pattern"; then
        found=yes
    else
        found=no
    fi

    if [ "$kind" = optional ]; then
        if [ "$found" = yes ]; then
            printf '#define %s 1 /* probe: found in %s */\n' "$name" "$header"
        else
            printf '/* probe: %s absent from %s */\n' "$name" "$header"
        fi
    elif [ "$found" = yes ]; then
        printf '/* probe: required %s present in %s */\n' "$name" "$header"
    else
        printf '#error "slate-xtx-7900 needs %s from %s"\n' "$name" "$header"
        echo "probe_api: required kernel API $name not found in $header" >&2
        missing=1
    fi
done <<PROBES
$probes
PROBES

printf '#endif\n'
exit "$missing"
