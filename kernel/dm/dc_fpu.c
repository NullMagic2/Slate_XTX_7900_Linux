// SPDX-License-Identifier: MIT OR GPL-2.0-only
/*
 * Module: kernel.dm.dc_fpu
 * Purpose: the FPU sections DC's DML code runs in (DC_FP_START and DC_FP_END).
 * Created: 2026-12-09
 * Ported from: amdgpu_dm/dc_fpu.c, Linux 7.4-rc6.
 * Architecture: DML objects are compiled with SSE enabled (kernel/Makefile) and call
 * these around every floating-point section. Sections nest per CPU, so only the
 * outermost one saves the task's FPU state; preemption stays off inside.
 */

#include <linux/bug.h>
#include <linux/percpu.h>
#include <linux/preempt.h>
#include <asm/fpu/api.h>

#include "amdgpu_dm/dc_fpu.h"

/* Without the 7.4 helper, x86_64 can always use the FPU in task context. */
#ifndef kernel_fpu_available
#define kernel_fpu_available() true
#endif

static DEFINE_PER_CPU(int, slate_dc_fpu_depth);

void dc_assert_fp_enabled(void)
{
    WARN_ON_ONCE(this_cpu_read(slate_dc_fpu_depth) < 1);
}

bool dc_is_fp_enabled(void)
{
    return this_cpu_read(slate_dc_fpu_depth) >= 1;
}

/* DML only runs in task context: validation in atomic check and commits. */
void dc_fpu_begin(const char *function_name, const int line)
{
    int depth;

    WARN_ON_ONCE(!in_task());
    preempt_disable();
    depth = this_cpu_inc_return(slate_dc_fpu_depth);

    if (depth == 1) {
        BUG_ON(!kernel_fpu_available());
        kernel_fpu_begin();
    }
}

void dc_fpu_end(const char *function_name, const int line)
{
    int depth = this_cpu_dec_return(slate_dc_fpu_depth);

    if (depth == 0)
        kernel_fpu_end();
    else
        WARN_ON_ONCE(depth < 0);

    preempt_enable();
}
