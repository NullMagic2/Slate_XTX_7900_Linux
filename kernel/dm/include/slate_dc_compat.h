/* SPDX-License-Identifier: MIT OR GPL-2.0-only */
/*
 * Module: kernel.dm.include.slate_dc_compat
 * Purpose: make vendored 7.4-rc6 DC and kernel/dm build on every kernel from 5.15.
 * Created: 2026-12-09
 * Architecture: kernel/Makefile force-includes this into every DC and DM object.
 * It fixes the DC configuration (DCN with FPU, no DCE, SI or secure display)
 * and supplies newer kernel helpers that older trees lack, chosen by the probes
 * in kernel_api.h. Vendored files stay unchanged.
 */

#ifndef SLATE_XTX_DC_COMPAT_H
#define SLATE_XTX_DC_COMPAT_H

#include <linux/kconfig.h>
#include <linux/slab.h>
#include <linux/mm.h>
#include <linux/delay.h>
#include <linux/string_helpers.h>

#include "kernel_api.h"

/* Before 6.7, min() and max() reject operands of different integer types, which the
 * newer DC code mixes (a u8 field against a u32 constant, say); here they compare in
 * the operands' common type, as later kernels do. min_t() and max_t() are unchanged. */
#ifndef SLATE_XTX_HAVE_RELAXED_MINMAX
#include <linux/const.h>
#include <linux/minmax.h>
#undef min
#undef max
#define __slate_dc_cmp(x, y, op)                                                                   \
    __builtin_choose_expr(__is_constexpr(x) && __is_constexpr(y), __cmp(x, y, op),                \
                          __cmp_once(x, y, __UNIQUE_ID(__x), __UNIQUE_ID(__y), op))
#define min(x, y) __slate_dc_cmp(x, y, <)
#define max(x, y) __slate_dc_cmp(x, y, >)
#endif

/* DC as Slate builds it: DCN 3.2 only, DML with the FPU, no legacy DCE or SI. */
#undef CONFIG_DRM_AMD_DC_SI
#undef CONFIG_DRM_AMD_DC_DCE
#undef CONFIG_DRM_AMD_SECURE_DISPLAY
#undef CONFIG_DEBUG_KERNEL_DC
#undef CONFIG_DRM_AMD_DC_KUNIT_TEST
#ifndef CONFIG_DRM_AMD_DC_FP
#define CONFIG_DRM_AMD_DC_FP 1
#endif
#ifndef CONFIG_DRM_AMD_DC
#define CONFIG_DRM_AMD_DC 1
#endif

/* 7.4 renamed struct drm_atomic_state to drm_atomic_commit, with its helpers. */
#ifdef SLATE_XTX_HAVE_DRM_ATOMIC_COMMIT
#define drm_atomic_state drm_atomic_commit
#define drm_atomic_state_get drm_atomic_commit_get
#define drm_atomic_state_put drm_atomic_commit_put
#define drm_atomic_state_init drm_atomic_commit_init
#define drm_atomic_state_default_clear drm_atomic_commit_default_clear
#define drm_atomic_state_default_release drm_atomic_commit_default_release
#endif

/* Attributes newer compilers and kernels annotate structures with. */
#ifndef __counted_by
#define __counted_by(member)
#endif

/* Sleeps with a task state appeared in 5.17; DC only asks for TASK_UNINTERRUPTIBLE. */
#ifndef SLATE_XTX_HAVE_USLEEP_RANGE_STATE
static inline void usleep_range_state(unsigned long min, unsigned long max, unsigned int state)
{
    usleep_range(min, max);
}
#endif

#ifdef SLATE_XTX_HAVE_STRING_CHOICES
#include <linux/string_choices.h>
#elif !defined(SLATE_XTX_HAVE_STR_YES_NO)
static inline const char *str_yes_no(bool value)
{
    return value ? "yes" : "no";
}
#endif

/* The typed allocators of 7.0 (kzalloc_obj and friends), as plain kmalloc calls. */
#ifndef SLATE_XTX_HAVE_KZALLOC_OBJ
#define slate_dc_pick_gfp(_ignored, gfp, ...) gfp
#define slate_dc_default_gfp(...) slate_dc_pick_gfp(_, ##__VA_ARGS__, GFP_KERNEL)
#define kmalloc_obj(P, ...) ((typeof(P) *)kmalloc(sizeof(typeof(P)), slate_dc_default_gfp(__VA_ARGS__)))
#define kzalloc_obj(P, ...) ((typeof(P) *)kzalloc(sizeof(typeof(P)), slate_dc_default_gfp(__VA_ARGS__)))
#define kvmalloc_obj(P, ...) ((typeof(P) *)kvmalloc(sizeof(typeof(P)), slate_dc_default_gfp(__VA_ARGS__)))
#define kvzalloc_obj(P, ...) ((typeof(P) *)kvzalloc(sizeof(typeof(P)), slate_dc_default_gfp(__VA_ARGS__)))
#define kmalloc_objs(P, COUNT, ...) \
    ((typeof(P) *)kmalloc_array((COUNT), sizeof(typeof(P)), slate_dc_default_gfp(__VA_ARGS__)))
#define kzalloc_objs(P, COUNT, ...) \
    ((typeof(P) *)kcalloc((COUNT), sizeof(typeof(P)), slate_dc_default_gfp(__VA_ARGS__)))
#define kvzalloc_objs(P, COUNT, ...) \
    ((typeof(P) *)kvcalloc((COUNT), sizeof(typeof(P)), slate_dc_default_gfp(__VA_ARGS__)))
#endif

#endif
