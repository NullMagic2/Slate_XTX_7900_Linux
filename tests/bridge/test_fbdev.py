"""The kernel fbdev request goes through the user GEM_CREATE validator."""
from pathlib import Path
import re
import subprocess
import tempfile

root = Path(__file__).resolve().parents[2]
source = (root / 'kernel/drm_bridge.c').read_text()
start = source.index('static int slate_xtx_dumb_create(')
callback = source[start:source.index('\n}', start) + 2]
uapi = (root / 'kernel/uapi/drm/amdgpu_drm.h').read_text()
flags = '\n'.join(re.findall(r'^#define AMDGPU_GEM_CREATE_\w+\s+\(1 << \d+\)$', uapi, re.M))
# Compile the actual Rust allowlist so a change to either side is visible.
bo = (root / 'src/memory/bo.rs').read_text()
create = bo[bo.index('pub mod create {'):].split('\n}', 1)[0] + '\n}'
program = flags + """
#include <stdint.h>
#include <errno.h>
#include <assert.h>
typedef uint64_t u64;
typedef uint32_t u32;
#define PAGE_SIZE 4096
#define AMDGPU_GEM_DOMAIN_VRAM 4
#define DRM_AMDGPU_GEM_CREATE 0
struct drm_file { int dummy; };
struct drm_device { int dummy; };
struct drm_mode_create_dumb { u32 width, height, bpp, pitch, handle; u64 size; };
struct drm_gem_object { int dumb; } obj;
union drm_amdgpu_gem_create {
    struct {u64 bo_size, alignment, domains, domain_flags;} in;
    struct {u32 handle;} out;
};
static int slate_xtx_rust_dumb_layout(u32 w, u32 h, u32 b, u32 *p, u64 *s) {
    *p = w * (b / 8); *s = (u64)*p * h; return 0;
}
static int slate_xtx_forward(struct drm_device *d, struct drm_file *f, u32 nr,
                             union drm_amdgpu_gem_create *c, u32 bytes) {
    if (c->in.domain_flags & ~((u64)SETTABLE_MASK)) return -EINVAL;
    assert(c->in.domains == AMDGPU_GEM_DOMAIN_VRAM);
    assert(c->in.domain_flags & AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED);
    c->out.handle = 8; return 0;
}
static struct drm_gem_object *drm_gem_object_lookup(struct drm_file *f, u32 h) {
    assert(h == 8); return &obj;
}
static void slate_xtx_ugem_set_dumb(struct drm_gem_object *o) { o->dumb = 1; }
static void drm_gem_object_put(struct drm_gem_object *o) {}
""" + callback + """
int main(void) {
    struct drm_mode_create_dumb a = {.width=3840, .height=2160, .bpp=32};
    int rc = slate_xtx_dumb_create(0, 0, &a);
    if (rc) return -rc;
    assert(a.handle == 8 && a.pitch == 15360 && a.size == 33177600 && obj.dumb);
}
"""
with tempfile.TemporaryDirectory() as work:
    exe = Path(work) / 'probe'
    subprocess.run(['rustc', '-', '-o', exe], input=create + '\nfn main(){println!("{}",create::SETTABLE_MASK);}', text=True, check=True)
    mask = subprocess.check_output([exe], text=True).strip()
    subprocess.run(['cc', '-Wall', '-Werror', '-DSETTABLE_MASK=' + mask, '-x', 'c', '-', '-o', exe],
                   input=program, text=True, check=True)
    subprocess.run([exe], check=True)
print('PASS fbdev 4K dumb buffer passes the Rust GEM_CREATE mask')
