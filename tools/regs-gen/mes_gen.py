#!/usr/bin/env python3
"""
Module: tools.regs_gen.mes_gen
Purpose: Generate src/ip/mes11_api.rs, the byte offsets and bit fields of the MES 11
scheduler API frames the driver sends, measured by compiling mes_v11_api_def.h.
Created: 2026-12-09
Architecture: writes a small C probe that offsetof()s every plain field and finds
each bit field by setting it in a zeroed frame; needs a host C compiler (cc).
"""

import argparse
import pathlib
import subprocess
import sys
import tempfile

# (union, Rust module, plain fields, bit fields). Plain fields may index arrays.
FRAMES = [
    ("MESAPI_SET_HW_RESOURCES", "set_hw_resources",
     ["header", "vmid_mask_mmhub", "vmid_mask_gfxhub", "gds_size", "paging_vmid", "compute_hqd_mask",
      "gfx_hqd_mask", "sdma_hqd_mask", "aggregated_doorbells", "g_sch_ctx_gpu_mc_ptr",
      "query_status_fence_gpu_mc_ptr", "gc_base", "mmhub_base", "osssys_base", "api_status",
      "oversubscription_timer", "event_intr_history_gpu_mc_ptr"],
     ["disable_reset", "use_different_vmid_compute", "disable_mes_log", "enable_level_process_quantum_check",
      "enable_mes_event_int_logging", "enable_reg_active_poll", "use_rs64mem_for_proc_gang_ctx",
      "limit_single_process"]),
    ("MESAPI_SET_HW_RESOURCES_1", "set_hw_resources_1",
     ["header", "api_status", "mes_info_ctx_mc_addr", "mes_info_ctx_size", "cleaner_shader_fence_mc_addr"],
     ["enable_mes_info_ctx"]),
    ("MESAPI__ADD_QUEUE", "add_queue",
     ["header", "process_id", "page_table_base_addr", "process_va_start", "process_va_end", "process_quantum",
      "process_context_addr", "gang_quantum", "gang_context_addr", "inprocess_gang_priority",
      "gang_global_priority_level", "doorbell_offset", "mqd_addr", "wptr_addr", "queue_type", "gds_base",
      "gds_size", "gws_base", "gws_size", "trap_handler_addr", "vm_context_cntl", "api_status", "tma_addr",
      "process_context_array_index", "gang_context_array_index", "pipe_id", "queue_id"],
     ["paging", "is_kfd_process", "trap_en", "is_aql_queue", "skip_process_ctx_clear", "map_legacy_kq",
      "exclusively_scheduled"]),
    ("MESAPI__REMOVE_QUEUE", "remove_queue",
     ["header", "doorbell_offset", "gang_context_addr", "api_status", "pipe_id", "queue_id", "tf_addr",
      "tf_data", "queue_type", "gang_context_array_index"],
     ["unmap_legacy_gfx_queue", "unmap_kiq_utility_queue", "preempt_legacy_gfx_queue", "unmap_legacy_queue",
      "remove_queue_after_reset"]),
    ("MESAPI__QUERY_MES_STATUS", "query_mes_status", ["header", "subopcode", "api_status"], []),
    ("MESAPI__RESET", "reset",
     ["header", "gang_context_addr", "doorbell_offset", "doorbell_offset_addr", "queue_type", "pipe_id_lp",
      "queue_id_lp", "vmid_id_lp", "mqd_mc_addr_lp", "doorbell_offset_lp", "wptr_addr_lp", "api_status"],
     ["reset_queue_only", "hang_detect_then_reset", "hang_detect_only", "reset_legacy_gfx"]),
    ("MESAPI__SUSPEND", "suspend",
     ["header", "gang_context_addr", "suspend_fence_addr", "suspend_fence_value", "api_status", "doorbell_offset"],
     ["suspend_all_gangs"]),
    ("MESAPI__RESUME", "resume", ["header", "gang_context_addr", "api_status", "doorbell_offset"],
     ["resume_all_gangs"]),
    # Nested fields are named with their path, dots becoming underscores.
    ("MESAPI__MISC", "misc",
     ["header", "opcode", "api_status", "wait_reg_mem.op", "wait_reg_mem.reference", "wait_reg_mem.mask",
      "wait_reg_mem.reg_offset1", "wait_reg_mem.reg_offset2", "set_shader_debugger.process_context_addr", "set_shader_debugger.flags",
      "set_shader_debugger.spi_gdbg_per_vmid_cntl", "set_shader_debugger.tcp_watch_cntl",
      "set_shader_debugger.trap_en"],
     []),
]

PRELUDE = """
#include <stdint.h>
#include <stdio.h>
#include <stddef.h>
#include <string.h>
#include <stdbool.h>
typedef uint64_t u64; typedef uint32_t u32; typedef uint16_t u16; typedef uint8_t u8;
#include "mes_v11_api_def.h"

static void bits(const char *name, const void *frame, size_t size)
{
    const uint32_t *dw = frame;
    for (size_t i = 0; i < size / 4; i++) {
        if (dw[i]) {
            int shift = __builtin_ctz(dw[i]);
            int width = __builtin_popcount(dw[i]);
            printf("bit %s %zu %d %d\\n", name, i, shift, width);
            return;
        }
    }
}
int main(void)
{
"""


def probe_source():
    lines = [PRELUDE]
    for union, module, plain, bitfields in FRAMES:
        lines.append(f'    printf("frame {module} %zu\\n", sizeof(union {union}));')
        for field in plain:
            lines.append(f'    printf("field {module} {field} %zu\\n", offsetof(union {union}, {field}));')
        for field in bitfields:
            lines.append(f"    {{ union {union} f; memset(&f, 0, sizeof f); f.{field} = ~0u; "
                         f'bits("{module} {field}", &f, sizeof f); }}')
    lines.append("    return 0;\n}\n")
    return "\n".join(lines)


def measure(include_dir):
    with tempfile.TemporaryDirectory() as scratch:
        source = pathlib.Path(scratch) / "probe.c"
        binary = pathlib.Path(scratch) / "probe"
        source.write_text(probe_source(), encoding="utf-8")
        subprocess.run(["cc", "-std=gnu11", "-w", "-I", str(include_dir), "-o", str(binary), str(source)], check=True)
        return subprocess.run([str(binary)], check=True, capture_output=True, text=True).stdout


def render(output, source):
    lines = [
        f"//! Generated by tools/regs-gen/mes_gen.py from mes_v11_api_def.h ({source}).",
        "//! Do not edit: regenerate instead. Offsets are bytes into one API frame; bit",
        "//! fields are (dword, shift, width).",
        "",
        "#![allow(dead_code, non_upper_case_globals)]",
        "",
        "pub const API_FRAME_SIZE_IN_DWORDS: usize = 64;",
        "",
    ]
    current = None

    for line in output.splitlines():
        kind, *rest = line.split()
        if kind == "frame":
            if current:
                lines.append("}")
                lines.append("")
            current = rest[0]
            lines.append(f"pub mod {current} {{")
            lines.append(f"    pub const SIZE: usize = {rest[1]};")
        elif kind == "field":
            lines.append(f"    pub const {rest[1].upper().replace('.', '_')}: usize = {rest[2]};")
        elif kind == "bit":
            lines.append(f"    pub const {rest[1].upper()}: (usize, u32, u32) = ({rest[2]}, {rest[3]}, {rest[4]});")

    lines.append("}")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Generate MES 11 API frame layouts")
    parser.add_argument("--amd", required=True, help="drivers/gpu/drm/amd of the reference kernel")
    parser.add_argument("--out", default="src/ip/mes11_api.rs")
    parser.add_argument("--check", action="store_true")
    arguments = parser.parse_args()

    text = render(measure(pathlib.Path(arguments.amd) / "include"), "Linux 7.4-rc6")
    out = pathlib.Path(arguments.out)
    current = out.read_text(encoding="utf-8") if out.exists() else None

    if arguments.check:
        if current != text:
            print(f"error: {out} is out of date", file=sys.stderr)
            return 1
        print("mes-gen: layouts match the header")
        return 0

    if current != text:
        out.write_text(text, encoding="utf-8")
        print(f"mes-gen: wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
