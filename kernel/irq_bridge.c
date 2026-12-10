// SPDX-License-Identifier: MIT OR GPL-2.0-only
/*
 * Module: kernel.irq_bridge
 * Purpose: kernel services of interrupt routing (M08): the per-device delayed work
 * that re-checks the temperature after an over-temperature alert, and the orderly
 * power-off a thermal fault asks for.
 * Created: 2026-12-09
 * Architecture: kernel/irq.rs schedules and cancels the work and decides everything;
 * the work calls slate_xtx_rust_thermal_check, an entry point rather than a callback
 * by pointer, as smu_swctf_delayed_work_handler runs upstream.
 */

#include <linux/kernel.h>
#include <linux/jiffies.h>
#include <linux/reboot.h>
#include <linux/workqueue.h>

#include "bridge.h"

/* Devices the thermal checks serve; mirrored in kernel/freestanding.rs MAX_DEVICES. */
#define SLATE_XTX_THERMAL_SLOTS 4

static void slate_xtx_thermal_check_run(struct work_struct *work);

static struct delayed_work slate_xtx_thermal_checks[SLATE_XTX_THERMAL_SLOTS] = {
    __DELAYED_WORK_INITIALIZER(slate_xtx_thermal_checks[0], slate_xtx_thermal_check_run, 0),
    __DELAYED_WORK_INITIALIZER(slate_xtx_thermal_checks[1], slate_xtx_thermal_check_run, 0),
    __DELAYED_WORK_INITIALIZER(slate_xtx_thermal_checks[2], slate_xtx_thermal_check_run, 0),
    __DELAYED_WORK_INITIALIZER(slate_xtx_thermal_checks[3], slate_xtx_thermal_check_run, 0),
};

static void slate_xtx_thermal_check_run(struct work_struct *work)
{
    struct delayed_work *check = to_delayed_work(work);

    slate_xtx_rust_thermal_check((u32)(check - slate_xtx_thermal_checks));
}

/* A later alert while a check is pending keeps the earlier deadline. */
void slate_xtx_bridge_thermal_check_schedule(u32 index, u64 delay_ms)
{
    if (index >= SLATE_XTX_THERMAL_SLOTS)
        return;

    queue_delayed_work(system_unbound_wq, &slate_xtx_thermal_checks[index], msecs_to_jiffies(delay_ms));
}

void slate_xtx_bridge_thermal_check_cancel(u32 index)
{
    if (index >= SLATE_XTX_THERMAL_SLOTS)
        return;

    cancel_delayed_work_sync(&slate_xtx_thermal_checks[index]);
}

/* orderly_poweroff(true): force the power-off if the user-space shutdown fails. */
void slate_xtx_bridge_orderly_poweroff(void)
{
    orderly_poweroff(true);
}
