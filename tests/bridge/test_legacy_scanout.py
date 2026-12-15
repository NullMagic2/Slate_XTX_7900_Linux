"""Exercise Slate's implicit framebuffer layout selection without taking DRM master."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[2]
plane = (root / "kernel/dm/dm_plane.c").read_text()
kms = (root / "kernel/dm/dm_kms.c").read_text()
assert ".fb_create = slate_dm_fb_create," in kms
layouts = plane[plane.index("#define SLATE_DM_MAX_MODIFIERS"):plane.index("/* amdgpu_dm_plane_format_mod_supported")]
create = kms[kms.index("static struct drm_framebuffer *slate_dm_fb_create"):kms.index("static const struct drm_mode_config_funcs")]

program = r"""
#include <assert.h>
#include <errno.h>
#include <stdint.h>
#include <stddef.h>
#include <drm_fourcc.h>
#include <amdgpu_drm.h>
typedef uint32_t u32;
typedef uint64_t u64;
#define ilog2(x) (31 - __builtin_clz(x))
#define ERR_PTR(n) ((void *)(intptr_t)(n))
#define IS_ERR(p) ((intptr_t)(p) < 0)
struct slate_dm { struct { struct { int num_pipes, num_pkrs; } tiling; } setup; };
struct drm_device { struct slate_dm dm; };
struct drm_file { u64 flags; int refs; };
struct drm_gem_object { struct drm_file *file; };
struct drm_framebuffer { u64 modifier; };
static struct drm_gem_object bo;
static struct drm_framebuffer fb;

static struct slate_dm *slate_dm_of(struct drm_device *dev) { return &dev->dm; }
static struct drm_gem_object *drm_gem_object_lookup(struct drm_file *file, u32 handle) {
    if (!handle) return NULL;
    file->refs++;
    bo.file = file;
    return &bo;
}
static void drm_gem_object_put(struct drm_gem_object *obj) { obj->file->refs--; }
static int slate_xtx_scanout_tiling(struct drm_gem_object *obj, u64 *flags) {
    *flags = obj->file->flags;
    return 0;
}
static struct drm_gem_object *drm_gem_fb_get_obj(struct drm_framebuffer *f, int i) { return &bo; }
static void drm_framebuffer_put(struct drm_framebuffer *f) { assert(0); }
static struct drm_framebuffer *drm_gem_fb_create(struct drm_device *dev, struct drm_file *file,
                                                 const struct drm_mode_fb_cmd2 *cmd) {
    assert(cmd->flags & DRM_MODE_FB_MODIFIERS);
    fb.modifier = cmd->modifier[0];
    return &fb;
}
""" + layouts + create + r"""
int main(void) {
    struct drm_device dev = { .dm.setup.tiling = {32, 8} };
    struct drm_file file = {0};
    struct drm_mode_fb_cmd2 cmd = { .handles = {1}, .width = 3840, .height = 2160,
        .pixel_format = DRM_FORMAT_XRGB8888, .pitches = {15360} };

    /* Mesa XRGB8888 on the RX 7900 XTX, scanout + rendering, with and without LINEAR. */
    file.flags = 0x800019ffe000001bULL;
    assert(slate_dm_fb_create(&dev, &file, &cmd) == &fb);
    assert(IS_AMD_FMT_MOD(fb.modifier) && AMD_FMT_MOD_GET(TILE, fb.modifier) == 27);
    assert(!AMD_FMT_MOD_GET(DCC, fb.modifier) && AMD_FMT_MOD_GET(PIPE_XOR_BITS, fb.modifier) == 5);
    assert(!cmd.flags && !cmd.modifier[0]);
    file.flags = 0x8000180000000000ULL;
    assert(slate_dm_fb_create(&dev, &file, &cmd)->modifier == DRM_FORMAT_MOD_LINEAR);
    file.flags = 31;
    assert(AMD_FMT_MOD_GET(TILE, slate_dm_fb_create(&dev, &file, &cmd)->modifier) == 31);
    file.flags = 7;
    assert(slate_dm_fb_create(&dev, &file, &cmd) == ERR_PTR(-EINVAL));
    file.flags = 27 | AMDGPU_TILING_SET(DCC_OFFSET_256B, 128);
    assert(slate_dm_fb_create(&dev, &file, &cmd) == ERR_PTR(-EINVAL));
    cmd.flags = DRM_MODE_FB_MODIFIERS;
    assert(slate_dm_fb_create(&dev, &file, &cmd)->modifier == DRM_FORMAT_MOD_LINEAR);
    cmd.modifier[0] = AMD_FMT_MOD | AMD_FMT_MOD_SET(TILE, 10) | AMD_FMT_MOD_SET(TILE_VERSION, 4);
    assert(slate_dm_fb_create(&dev, &file, &cmd)->modifier == cmd.modifier[0]);
    assert(!file.refs);
}
"""
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / "scanout"
    cflags = subprocess.check_output(["pkg-config", "--cflags", "libdrm"], text=True).split()
    subprocess.run(["cc", "-std=c11", "-Wall", "-Werror", *cflags, "-x", "c", "-", "-o", exe],
                   input=program, text=True, check=True)
    subprocess.run([exe], check=True)
