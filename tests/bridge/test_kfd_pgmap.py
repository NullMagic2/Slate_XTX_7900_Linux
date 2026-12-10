"""Run the bridge's lazy VRAM registration against a fake hotplug API."""
from pathlib import Path
import subprocess
import tempfile

source = (Path(__file__).resolve().parents[2] / "kernel/kfd_bridge.c").read_text()
types = source[source.index("struct slate_kfd_pgmap {"):source.index("static DEFINE_MUTEX(slate_kfd_pgmap_mutex)")]
start = source.index("int slate_xtx_bridge_kfd_pgmap_register(")
functions = source[start:source.index("void *slate_xtx_kfd_pgmap_owner(", start)]
program = """
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
typedef uint64_t u64;
typedef uint32_t u32;
#define SLATE_KFD_DEVICES 1
#define PAGE_SHIFT 12
#define PA_SECTION_SHIFT 27
#define PFN_SECTION_SHIFT (PA_SECTION_SHIFT - PAGE_SHIFT)
#define SECTION (1ULL << PA_SECTION_SHIFT)
#define PAGES (1ULL << PFN_SECTION_SHIFT)
#define PAGE_ALIGNED(x) (!((x) & 4095))
#define ALIGN(x, a) (((x) + (a)-1) & ~((a)-1))
#define WRITE_ONCE(x, v) ((x) = (v))
#define MEMORY_DEVICE_PRIVATE 1
#define IS_ERR(p) ((intptr_t)(p) < 0)
#define PTR_ERR(p) ((intptr_t)(p))
#define kcalloc(n, size, flags) calloc(n, size)
#define kzalloc(size, flags) calloc(1, size)
#define kfree free
#define dev_to_node(dev) 0
static int locked, reserved, installs, removals, fail_at, slate_kfd_pgmap_ops;
#define mutex_lock(m) assert(!locked++)
#define mutex_unlock(m) assert(locked-- == 1)
struct drm_device { int dev; };
struct resource { u64 start, end; };
struct dev_pagemap { int type, nr_range; struct resource range; void *ops, *owner; };
static struct resource aperture;
#define resource_size(r) ((r)->end - (r)->start + 1)
#define request_free_mem_region(root, bytes, name) reserve(bytes)
static struct resource *reserve(u64 bytes) {
    assert(locked && !reserved++);
    aperture.start = 8 * SECTION;
    aperture.end = aperture.start + bytes - 1;
    return &aperture;
}
static void release_mem_region(u64 start, u64 bytes) {
    assert(locked && reserved-- && installs == removals);
    assert(start == aperture.start && bytes == resource_size(&aperture));
}
static void *memremap_pages(struct dev_pagemap *p, int node) {
    assert(locked && reserved && p->type == MEMORY_DEVICE_PRIVATE && p->nr_range == 1);
    assert(p->ops == &slate_kfd_pgmap_ops && resource_size(&p->range) == SECTION);
    if (fail_at == installs + 1) return (void *)(intptr_t)-ENOMEM;
    ++installs;
    return p;
}
static void memunmap_pages(struct dev_pagemap *p) {
    assert(locked && reserved && p && ++removals <= installs);
}
""" + types + functions + """
int main(void) {
    struct slate_kfd_pgmap *map = slate_kfd_pgmaps;
    u64 base, bytes = 3 * SECTION + 4096;
    u64 offsets[] = {PAGES-1, PAGES, PAGES, 3*PAGES, 0};
    assert(!slate_xtx_bridge_kfd_pgmap_register(0, 0, bytes, &base));
    assert(base == 8 * PAGES && resource_size(&aperture) == 4 * SECTION);
    assert(!slate_kfd_prepare_vram(map, NULL, 0) && !installs);
    fail_at = 2;
    assert(slate_kfd_prepare_vram(map, offsets, 5) == -ENOMEM);
    assert(installs == 1 && map->sections[0] && !map->sections[1]);
    fail_at = 0;
    assert(!slate_kfd_prepare_vram(map, offsets, 5));
    assert(!slate_kfd_prepare_vram(map, offsets, 5));
    assert(installs == 3 && !map->sections[2]);
    for (int i = 0; i < 4; ++i) {
        if (i == 2) continue;
        assert(map->sections[i]->owner == map);
        assert(map->sections[i]->range.start == aperture.start + i * SECTION);
    }
    u64 invalid = 3 * PAGES + 1;
    assert(slate_kfd_prepare_vram(map, &invalid, 1) == -EINVAL);
    slate_xtx_bridge_kfd_pgmap_unregister(0);
    assert(removals == 3 && !map->sections && !reserved);
    assert(slate_kfd_prepare_vram(map, offsets, 1) == -ENODEV);
    assert(!slate_xtx_bridge_kfd_pgmap_register(0, 0, bytes, &base));
    slate_xtx_bridge_kfd_pgmap_unregister(0);
    assert(!locked && !reserved && installs == 3);
}
"""
with tempfile.TemporaryDirectory() as work:
    binary = Path(work) / "pgmap"
    subprocess.run(["cc", "-Wall", "-Werror", "-x", "c", "-", "-o", binary],
                   input=program, text=True, check=True)
    subprocess.run([binary], check=True)
print("PASS sparse VRAM sections, boundary, retry, reuse and teardown")
