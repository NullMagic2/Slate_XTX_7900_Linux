// SPDX-License-Identifier: MIT OR GPL-2.0-only
/*
 * Module: kernel.dm.dm_services
 * Purpose: the OS services DC calls (dm_services.h): register access, timestamps,
 * logs, power-play hooks, and the ATOM command tables the BIOS parser runs.
 * Created: 2026-12-09
 * Ported from: amdgpu_dm_services.c, amdgpu_dm_pp_smu.c (dm_pp_get_funcs) and
 * amdgpu_cgs.c (register access), Linux 7.4-rc6.
 * Architecture: DC reaches the card only through these and the CGS device here.
 * Registers go straight to the BAR mapping Rust handed over; ATOM tables run in
 * Rust's interpreter (slate_xtx_rust_atom_*). DCN 3.2's clock manager talks to the
 * SMU through its own DAL mailbox, so the pp_smu table stays empty, as upstream.
 */

#include <linux/io.h>
#include <linux/ktime.h>
#include <linux/printk.h>

#include "dm.h"
#include "dm_services.h"
#include "dm_helpers.h"

/* The register BAR is 512 KiB; DC's addresses are dword offsets inside it. */
static void __iomem *slate_dm_register(const struct slate_dm *dm, u32 address)
{
    u64 offset = (u64)address * sizeof(u32);

    if (offset + sizeof(u32) > dm->mmio_bytes) {
        WARN_ONCE(1, "slate_xtx_7900: DC register %#x outside the BAR\n", address);
        return NULL;
    }

    return dm->mmio + offset;
}

uint32_t dm_read_reg_func(const struct dc_context *ctx, uint32_t address, const char *func_name)
{
    void __iomem *reg = slate_dm_register(slate_dm_from_ctx(ctx), address);

    return reg ? readl(reg) : 0;
}

void dm_write_reg_func(const struct dc_context *ctx, uint32_t address, uint32_t value, const char *func_name)
{
    void __iomem *reg = slate_dm_register(slate_dm_from_ctx(ctx), address);

    if (reg)
        writel(value, reg);
}

/* CGS, through which DC's indirect accessors go; the same BAR, no indirect spaces. */
static uint32_t slate_dm_cgs_read(struct cgs_device *cgs, unsigned int offset)
{
    struct slate_dm *dm = container_of(cgs, struct slate_dm, cgs);
    void __iomem *reg = slate_dm_register(dm, offset);

    return reg ? readl(reg) : 0;
}

static void slate_dm_cgs_write(struct cgs_device *cgs, unsigned int offset, uint32_t value)
{
    struct slate_dm *dm = container_of(cgs, struct slate_dm, cgs);
    void __iomem *reg = slate_dm_register(dm, offset);

    if (reg)
        writel(value, reg);
}

/* DCN 3.2 programs audio endpoints through direct registers; nothing uses these. */
static uint32_t slate_dm_cgs_read_ind(struct cgs_device *cgs, enum cgs_ind_reg space, unsigned int index)
{
    WARN_ONCE(1, "slate_xtx_7900: DC read indirect space %d\n", space);
    return 0;
}

static void slate_dm_cgs_write_ind(struct cgs_device *cgs, enum cgs_ind_reg space, unsigned int index, uint32_t value)
{
    WARN_ONCE(1, "slate_xtx_7900: DC wrote indirect space %d\n", space);
}

static int slate_dm_cgs_firmware_info(struct cgs_device *cgs, enum cgs_ucode_id type, struct cgs_firmware_info *info)
{
    return -EINVAL;
}

const struct cgs_ops slate_dm_cgs_ops = {
    .read_register = slate_dm_cgs_read,
    .write_register = slate_dm_cgs_write,
    .read_ind_register = slate_dm_cgs_read_ind,
    .write_ind_register = slate_dm_cgs_write_ind,
    .get_firmware_info = slate_dm_cgs_firmware_info,
};

unsigned long long dm_get_elapse_time_in_ns(struct dc_context *ctx, unsigned long long current_time_stamp,
                                            unsigned long long last_time_stamp)
{
    return current_time_stamp - last_time_stamp;
}

/* Slate has no amdgpu_dm tracepoints; DC's performance and SMU traces are dropped. */
void dm_perf_trace_timestamp(const char *func_name, unsigned int line, struct dc_context *ctx)
{
}

void dm_trace_smu_enter(uint32_t msg_id, uint32_t param_in, unsigned int delay, struct dc_context *ctx)
{
}

void dm_trace_smu_exit(bool success, uint32_t response, struct dc_context *ctx)
{
}

/* The DTN log (DC's hardware state dump) goes to the kernel log, as upstream does
 * when no debugfs buffer is given. */
void dm_dtn_log_begin(struct dc_context *ctx, struct dc_log_buffer_ctx *log_ctx)
{
    pr_info("slate_xtx_7900: [dtn begin]\n");
}

void dm_dtn_log_append_v(struct dc_context *ctx, struct dc_log_buffer_ctx *log_ctx, const char *msg, ...)
{
    struct va_format format;
    va_list arguments;

    va_start(arguments, msg);
    format.fmt = msg;
    format.va = &arguments;
    pr_info("slate_xtx_7900: %pV", &format);
    va_end(arguments);
}

void dm_dtn_log_end(struct dc_context *ctx, struct dc_log_buffer_ctx *log_ctx)
{
    pr_info("slate_xtx_7900: [dtn end]\n");
}

/* The PHY interlock is an ACPI handshake for laptop muxes; a desktop card has none. */
void dm_acpi_process_phy_transition_interlock(const struct dc_context *ctx,
                                              struct dm_process_phy_transition_init_params params)
{
}

/* amdgpu_dm leaves this as a TODO; DCN 3.2's clock manager sets its own clocks. */
void dm_set_dcn_clocks(struct dc_context *ctx, struct dc_clocks *clks)
{
}

/* dm_pp_get_funcs has no DCN 3.2 case upstream: the table stays empty. */
void dm_pp_get_funcs(struct dc_context *ctx, struct pp_smu_funcs *funcs)
{
}

/* Only DCN 2.x clock managers ask; DCN 3.2 reads its levels through the DAL mailbox. */
bool dm_pp_get_clock_levels_by_type_with_voltage(const struct dc_context *ctx, enum dm_pp_clock_type clk_type,
                                                 struct dm_pp_clock_levels_with_voltage *clk_level_info)
{
    return false;
}

/* The BIOS parser runs ATOM command tables; Rust's interpreter executes them on the
 * same card, so DC and probe share one implementation. ctx is the slate_dm. */
int amdgpu_atom_execute_table(struct atom_context *ctx, int index, uint32_t *params, int params_size)
{
    struct slate_dm *dm = (struct slate_dm *)ctx;

    if (index < 0 || params_size < 0)
        return -EINVAL;

    return slate_xtx_rust_atom_execute(dm->setup.cookie, index, params, params_size);
}

bool amdgpu_atom_parse_cmd_header(struct atom_context *ctx, int index, uint8_t *frev, uint8_t *crev)
{
    struct slate_dm *dm = (struct slate_dm *)ctx;

    if (index < 0)
        return false;

    return slate_xtx_rust_atom_cmd_header(dm->setup.cookie, index, frev, crev) == 0;
}
