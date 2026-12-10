// SPDX-License-Identifier: MIT OR GPL-2.0-only
/*
 * Module: kernel.dm.dm_dmub
 * Purpose: the DMUB service (DP04): its windows in the display pool, the firmware
 * start after PSP loaded the instructions, commands from DC and outbox notifications.
 * Created: 2026-12-09
 * Ported from: amdgpu_dm_dmub.c (dm_dmub_sw_init, dm_dmub_hw_init, dm_dmub_hw_resume,
 * dm_execute_dmub_cmd, dm_execute_dmub_cmd_list) and amdgpu_dm.c (dm_dmub_outbox1
 * low-priority interrupt handling), Linux 7.4-rc6.
 * Architecture: Rust's display block requested the DMCUB file and parsed its header;
 * PSP loaded the instruction window with every other ucode. Here the remaining windows
 * are laid out in GPU memory from src/display/pool.rs and DMCUB is started.
 */

#include <linux/io.h>
#include <linux/slab.h>
#include <drm/drm_print.h>

#include "dm.h"
#include "dm_services.h"
#include "dc_dmub_srv.h"
#include "dc_stat.h"

/* Notifications drained per outbox interrupt, as amdgpu_dm's DMUB_TRACE_MAX_READ. */
#define SLATE_DM_OUTBOX_BUDGET 64

/* dmub_srv_wait_for_auto_load timeout, as upstream (100 ms). */
#define SLATE_DM_DMUB_AUTOLOAD_US 100000

/* Every window lives in VRAM, as amdgpu_dm's window_memory_type table says. */
static const enum dmub_window_memory_type slate_dm_window_types[DMUB_WINDOW_TOTAL] = {
    [0 ... DMUB_WINDOW_TOTAL - 1] = DMUB_WINDOW_MEMORY_TYPE_FB,
};

static uint32_t slate_dm_dmub_read(void *ctx, uint32_t address)
{
    struct slate_dm *dm = ctx;
    u64 offset = (u64)address * sizeof(u32);

    if (offset + sizeof(u32) > dm->mmio_bytes)
        return 0;

    return readl(dm->mmio + offset);
}

static void slate_dm_dmub_write(void *ctx, uint32_t address, uint32_t value)
{
    struct slate_dm *dm = ctx;
    u64 offset = (u64)address * sizeof(u32);

    if (offset + sizeof(u32) <= dm->mmio_bytes)
        writel(value, dm->mmio + offset);
}

static const u8 *slate_dm_fw(const struct slate_dm *dm, u32 offset)
{
    return dm->dmub_fw->data + offset;
}

/* dm_dmub_sw_init: create the service and lay its windows out in one pool block. */
int slate_dm_dmub_sw_init(struct slate_dm *dm)
{
    struct dmub_srv_fw_meta_info_params meta_params = { 0 };
    struct dmub_srv_create_params create = { 0 };
    struct dmub_srv_region_params regions = { 0 };
    struct dmub_srv_memory_params memory = { 0 };
    struct dmub_srv_region_info region_info;
    struct dmub_fw_meta_info meta;
    enum dmub_status status;
    u64 offset;

    dm->dmub_srv = kzalloc(sizeof(*dm->dmub_srv), GFP_KERNEL);
    dm->dmub_fb_info = kzalloc(sizeof(*dm->dmub_fb_info), GFP_KERNEL);
    if (!dm->dmub_srv || !dm->dmub_fb_info)
        return -ENOMEM;

    create.user_ctx = dm;
    create.funcs.reg_read = slate_dm_dmub_read;
    create.funcs.reg_write = slate_dm_dmub_write;
    create.asic = DMUB_ASIC_DCN32;

    status = dmub_srv_create(dm->dmub_srv, &create);
    if (status != DMUB_STATUS_OK)
        return -EINVAL;

    /* The instruction region starts after the 256-byte PSP header in the file. */
    meta_params.inst_const_size = dm->setup.dmcub_inst_const_bytes - PSP_HEADER_BYTES_256;
    meta_params.bss_data_size = dm->setup.dmcub_bss_data_bytes;
    meta_params.fw_inst_const = slate_dm_fw(dm, dm->setup.dmcub_inst_const_offset + PSP_HEADER_BYTES_256);
    meta_params.fw_bss_data =
        meta_params.bss_data_size ? slate_dm_fw(dm, dm->setup.dmcub_bss_data_offset) : NULL;

    status = dmub_srv_get_fw_meta_info_from_raw_fw(&meta_params, &meta);

    regions.inst_const_size = meta_params.inst_const_size;
    regions.bss_data_size = meta_params.bss_data_size;
    regions.vbios_size = dm->bios_size;
    regions.fw_inst_const = meta_params.fw_inst_const;
    regions.fw_bss_data = meta_params.fw_bss_data;
    regions.window_memory_type = slate_dm_window_types;
    regions.fw_info = status == DMUB_STATUS_OK ? &meta : NULL;

    status = dmub_srv_calc_region_info(dm->dmub_srv, &regions, &region_info);
    if (status != DMUB_STATUS_OK)
        return -EINVAL;

    if (slate_xtx_rust_display_gpu_alloc(dm->setup.cookie, region_info.fb_size, PAGE_SIZE, &offset))
        return -ENOMEM;

    dm->dmub_fb_offset = offset;
    dm->dmub_fb_allocated = true;

    memory.cpu_fb_addr = (void __force *)(dm->vram + dm->setup.pool_offset + offset);
    memory.gpu_fb_addr = dm->setup.pool_gpu_address + offset;
    memory.region_info = &region_info;
    memory.window_memory_type = slate_dm_window_types;

    status = dmub_srv_calc_mem_info(dm->dmub_srv, &memory, dm->dmub_fb_info);
    return status == DMUB_STATUS_OK ? 0 : -EINVAL;
}

void slate_dm_dmub_sw_fini(struct slate_dm *dm)
{
    if (dm->dmub_srv)
        dmub_srv_destroy(dm->dmub_srv);

    if (dm->dmub_fb_allocated)
        slate_xtx_rust_display_gpu_free(dm->setup.cookie, dm->dmub_fb_offset);

    kfree(dm->dmub_srv);
    kfree(dm->dmub_fb_info);
    dm->dmub_srv = NULL;
    dm->dmub_fb_info = NULL;
    dm->dmub_fb_allocated = false;
}

/* dm_dmub_hw_init with PSP loading: copy BSS data and the VBIOS, clear the mailbox,
 * trace, state and shared windows, start DMCUB and wait for its auto-load. */
int slate_dm_dmub_hw_init(struct slate_dm *dm)
{
    struct dmub_srv_fb_info *fb = dm->dmub_fb_info;
    struct dmub_srv_hw_params params = { 0 };
    enum dmub_status status;
    bool supported = false;

    if (dm->dmub_srv->hw_funcs.init_reg_offsets)
        dm->dmub_srv->hw_funcs.init_reg_offsets(dm->dmub_srv, dm->dc->ctx);

    status = dmub_srv_has_hw_support(dm->dmub_srv, &supported);
    if (status != DMUB_STATUS_OK || !supported)
        return -ENODEV;

    status = dmub_srv_hw_reset(dm->dmub_srv);
    if (status != DMUB_STATUS_OK)
        drm_warn(dm->drm, "DMUB reset failed: %d\n", status);

    if (dm->setup.dmcub_bss_data_bytes)
        memcpy_toio((void __iomem __force *)fb->fb[DMUB_WINDOW_2_BSS_DATA].cpu_addr,
                    slate_dm_fw(dm, dm->setup.dmcub_bss_data_offset), dm->setup.dmcub_bss_data_bytes);

    memcpy_toio((void __iomem __force *)fb->fb[DMUB_WINDOW_3_VBIOS].cpu_addr, dm->bios, dm->bios_size);
    memset_io((void __iomem __force *)fb->fb[DMUB_WINDOW_4_MAILBOX].cpu_addr, 0, fb->fb[DMUB_WINDOW_4_MAILBOX].size);
    memset_io((void __iomem __force *)fb->fb[DMUB_WINDOW_5_TRACEBUFF].cpu_addr, 0,
              fb->fb[DMUB_WINDOW_5_TRACEBUFF].size);
    memset_io((void __iomem __force *)fb->fb[DMUB_WINDOW_6_FW_STATE].cpu_addr, 0,
              fb->fb[DMUB_WINDOW_6_FW_STATE].size);
    memset_io((void __iomem __force *)fb->fb[DMUB_WINDOW_SHARED_STATE].cpu_addr, 0,
              fb->fb[DMUB_WINDOW_SHARED_STATE].size);

    params.soc_fb_info.fb_base = dm->setup.fb_start;
    params.soc_fb_info.fb_offset = dm->setup.fb_offset;
    params.fb_info = fb;
    /* PSP already put the instructions in place (AMDGPU_FW_LOAD_PSP). */
    params.load_inst_const = false;

    status = dmub_srv_hw_init(dm->dmub_srv, &params);
    if (status != DMUB_STATUS_OK) {
        drm_err(dm->drm, "DMUB hardware init failed: %d\n", status);
        return -EINVAL;
    }

    status = dmub_srv_wait_for_auto_load(dm->dmub_srv, SLATE_DM_DMUB_AUTOLOAD_US);
    if (status != DMUB_STATUS_OK)
        drm_warn(dm->drm, "DMUB auto-load did not finish: %d\n", status);

    if (!dm->dc->ctx->dmub_srv)
        dm->dc->ctx->dmub_srv = dc_dmub_srv_create(dm->dc, dm->dmub_srv);

    if (!dm->dc->ctx->dmub_srv)
        return -ENOMEM;

    pr_info("slate_xtx_7900: DMUB hardware initialized: version=0x%08X\n", dm->setup.dmcub_version);
    return 0;
}

bool dm_execute_dmub_cmd(const struct dc_context *ctx, union dmub_rb_cmd *cmd, enum dm_dmub_wait_type wait_type)
{
    return dc_dmub_srv_cmd_run(ctx->dmub_srv, cmd, wait_type);
}

bool dm_execute_dmub_cmd_list(const struct dc_context *ctx, unsigned int count, union dmub_rb_cmd *cmd,
                              enum dm_dmub_wait_type wait_type)
{
    return dc_dmub_srv_cmd_run_list(ctx->dmub_srv, count, cmd, wait_type);
}

/* dm_dmub_outbox1_low_irq: drain DMUB's notifications. AUX replies and DPIA events
 * belong to USB4 links Navi 31 does not have; an HPD notification is passed on. */
void slate_dm_dmub_outbox(struct slate_dm *dm)
{
    struct dmub_notification notify = { 0 };
    int budget = SLATE_DM_OUTBOX_BUDGET;

    if (!dc_is_dmub_outbox_supported(dm->dc))
        return;

    do {
        dc_stat_get_dmub_notification(dm->dc, &notify);

        if (notify.type == DMUB_NOTIFICATION_HPD && notify.link_index < SLATE_DM_MAX_LINKS) {
            set_bit(notify.link_index, &dm->hpd_pending);
            queue_work(dm->wq, &dm->hotplug_work);
        }
    } while (notify.pending_notification && --budget > 0);
}
