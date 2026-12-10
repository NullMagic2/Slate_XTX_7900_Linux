/* SPDX-License-Identifier: MIT OR GPL-2.0-only */
/*
 * Module: kernel.dm.include.amdgpu_dm_trace
 * Purpose: the DC trace hooks, compiled out.
 * Created: 2026-12-09
 * Architecture: dc_trace.h includes amdgpu_dm's tracepoint header; Slate has no
 * amdgpu_dm tracepoints, so the five hooks DC calls expand to nothing.
 */

#ifndef SLATE_XTX_DM_TRACE_H
#define SLATE_XTX_DM_TRACE_H

#define trace_amdgpu_dm_dc_pipe_state(...) do { } while (0)
#define trace_amdgpu_dm_dc_clocks_state(...) do { } while (0)
#define trace_amdgpu_dm_dce_clocks_state(...) do { } while (0)
#define trace_dcn_fpu(...) do { } while (0)
#define trace_dcn_optc_lock_unlock_state(...) do { } while (0)

#endif
