"""Exercise Slate's framebuffer layout, multi-plane GFX11 DCC, and tiling attributes."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[2]
plane = (root / "kernel/dm/dm_plane.c").read_text()
kms = (root / "kernel/dm/dm_kms.c").read_text()
assert ".fb_create = slate_dm_fb_create," in kms
assert ".get_format_info = slate_dm_get_format_info," in kms
assert ".dirty = drm_atomic_helper_dirtyfb," in kms
assert "old->fb->pitches[1] != new->fb->pitches[1]" in kms
assert "old->visible != new->visible" in kms
assert "slate_dm_crtc_has_plane_update(state, crtc)" in kms
assert "dc_post_update_surfaces_to_stream(dm->dc)" in kms
assert "surface->flip.flip_immediate = crtc_state->base.async_flip;" in kms
layouts = plane[plane.index("#define SLATE_DM_MAX_MODIFIERS"):plane.index("/* amdgpu_dm_plane_format_mod_supported")]
tiling_fn = plane[plane.index("/* fill_gfx9_attrs_from_modifiers"):plane.index("void slate_dm_fill_plane_addr")]
create = kms[kms.index("static const struct drm_framebuffer_funcs slate_dm_fb_funcs"):kms.index("static const struct drm_mode_config_funcs")]

program = r"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <drm_fourcc.h>
#include <amdgpu_drm.h>
typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;
#define ilog2(x) (31 - __builtin_clz(x))
#define min(a, b) ((a) < (b) ? (a) : (b))
#define max_t(type, a, b) ((type)(a) > (type)(b) ? (type)(a) : (type)(b))
#define ALIGN(x, a) (((x) + ((a) - 1)) & ~((a) - 1))
#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))
#define U32_MAX ((u32)~0U)
#define U64_MAX ((u64)~0ULL)
#define ERR_PTR(n) ((void *)(intptr_t)(n))
#define IS_ERR(p) ((intptr_t)(p) < 0)
#define GFP_KERNEL 0
#define kzalloc(sz, gfp) calloc(1, (sz))
#define kfree(p) free(p)
#define SLATE_XTX_HAVE_GET_FORMAT_INFO_MOD 1
#define SLATE_XTX_HAVE_FILL_FB_STRUCT_INFO 1
#define SLATE_XTX_HAVE_FB_CREATE_INFO 1

enum dc_gfx_version { DcGfxVersion9 = 1 };
enum hubp_ind_block_size {
    hubp_ind_block_unconstrained = 0,
    hubp_ind_block_64b,
    hubp_ind_block_128b,
    hubp_ind_block_64b_no_128bcl,
};
struct dc_tiling_info {
    enum dc_gfx_version gfxversion;
    struct {
        unsigned int num_pipes, pipe_interleave, num_shader_engines;
        unsigned int max_compressed_frags, num_rb_per_se, num_pkrs;
        unsigned int swizzle;
        bool shaderEnable, pipe_aligned;
    } gfx9;
};
struct dc_plane_dcc_param {
    bool enable;
    int meta_pitch;
    bool independent_64b_blks;
    enum hubp_ind_block_size dcc_ind_blk;
};
struct drm_format_info {
    u32 format;
    u8 depth;
    u8 num_planes;
    u8 cpp[4];
    u8 hsub;
    u8 vsub;
    bool has_alpha;
};
struct slate_dm {
    struct {
        struct {
            int num_pipes, num_pkrs, num_se, num_rb_per_se, max_compress_frags, pipe_interleave;
        } tiling;
    } setup;
};
struct drm_device { struct slate_dm dm; };
struct drm_file { u64 flags; u64 secondary_dcc_offset; int refs; };
struct drm_gem_object { struct drm_file *file; size_t size; };
struct drm_framebuffer;
struct drm_clip_rect;
struct drm_framebuffer_funcs {
    void (*destroy)(struct drm_framebuffer *fb);
    int (*create_handle)(struct drm_framebuffer *fb, struct drm_file *file, unsigned int *handle);
    int (*dirty)(struct drm_framebuffer *fb, struct drm_file *file, unsigned int flags,
                 unsigned int color, struct drm_clip_rect *clips, unsigned int num_clips);
};
struct drm_framebuffer {
    const struct drm_format_info *format;
    const struct drm_framebuffer_funcs *funcs;
    struct drm_gem_object *obj[4];
    u64 modifier;
    u32 width, height;
    u32 pitches[4];
    u32 offsets[4];
};
static struct drm_gem_object bo = { .size = 3840ULL * 2160ULL * 4ULL + 1048576ULL };
static struct drm_gem_object bo2 = { .size = 3840ULL * 2160ULL * 4ULL + 1048576ULL };
static struct drm_framebuffer linear_fb;
static const struct drm_format_info linear_xrgb = {
    .format = DRM_FORMAT_XRGB8888, .depth = 24, .num_planes = 1, .cpp = { 4 }, .hsub = 1, .vsub = 1,
};

static struct slate_dm *slate_dm_of(struct drm_device *dev) { return &dev->dm; }
static struct drm_gem_object *drm_gem_object_lookup(struct drm_file *file, u32 handle) {
    if (handle == 1) { file->refs++; bo.file = file; return &bo; }
    if (handle == 2) { file->refs++; bo2.file = file; return &bo2; }
    return NULL;
}
static void drm_gem_object_put(struct drm_gem_object *obj) { obj->file->refs--; }
static int slate_xtx_scanout_tiling(struct drm_gem_object *obj, u64 *flags, u64 *secondary_dcc_offset) {
    *flags = obj->file->flags;
    *secondary_dcc_offset = obj->file->secondary_dcc_offset;
    return 0;
}
static int drm_atomic_helper_dirtyfb(struct drm_framebuffer *fb, struct drm_file *file,
                                     unsigned int flags, unsigned int color,
                                     struct drm_clip_rect *clips, unsigned int num_clips) {
    (void)fb; (void)file; (void)flags; (void)color; (void)clips; (void)num_clips;
    return 0;
}
static struct drm_gem_object *drm_gem_fb_get_obj(struct drm_framebuffer *f, int i) { return f->obj[i]; }
static void drm_gem_fb_destroy(struct drm_framebuffer *f) {
    for (int i = 0; i < f->format->num_planes; i++)
        if (f->obj[i]) drm_gem_object_put(f->obj[i]);
    free(f);
}
static int drm_gem_fb_create_handle(struct drm_framebuffer *f, struct drm_file *file, unsigned int *h) {
    (void)f; (void)file; (void)h;
    return 0;
}
static void drm_framebuffer_put(struct drm_framebuffer *f) {
    if (f->funcs && f->funcs->destroy) f->funcs->destroy(f);
}
static void drm_helper_mode_fill_fb_struct(struct drm_device *dev, struct drm_framebuffer *f,
                                           const struct drm_format_info *info,
                                           const struct drm_mode_fb_cmd2 *cmd) {
    (void)dev;
    f->format = info;
    f->width = cmd->width;
    f->height = cmd->height;
    f->modifier = cmd->modifier[0];
    memcpy(f->pitches, cmd->pitches, sizeof(f->pitches));
    memcpy(f->offsets, cmd->offsets, sizeof(f->offsets));
}
static int drm_framebuffer_init(struct drm_device *dev, struct drm_framebuffer *f,
                                const struct drm_framebuffer_funcs *funcs) {
    (void)dev;
    f->funcs = funcs;
    return 0;
}
static struct drm_framebuffer *drm_gem_fb_create(struct drm_device *dev, struct drm_file *file,
                                                 const struct drm_format_info *info,
                                                 const struct drm_mode_fb_cmd2 *cmd) {
    (void)dev; (void)file;
    assert(cmd->flags & DRM_MODE_FB_MODIFIERS);
    /* Real drm_gem_fb_create rejects AMD DCC planes due to pixel meta_pitch + end-of-BO offset. */
    assert(!(IS_AMD_FMT_MOD(cmd->modifier[0]) && AMD_FMT_MOD_GET(DCC, cmd->modifier[0])));
    memset(&linear_fb, 0, sizeof(linear_fb));
    linear_fb.format = info;
    linear_fb.obj[0] = &bo;
    linear_fb.modifier = cmd->modifier[0];
    memcpy(linear_fb.pitches, cmd->pitches, sizeof(linear_fb.pitches));
    memcpy(linear_fb.offsets, cmd->offsets, sizeof(linear_fb.offsets));
    return &linear_fb;
}
""" + layouts + tiling_fn + create + r"""
int main(void) {
    struct drm_device dev = {
        .dm.setup.tiling = {
            .num_pipes = 32, .num_pkrs = 16, .num_se = 6,
            .num_rb_per_se = 4, .max_compress_frags = 4, .pipe_interleave = 512,
        }
    };
    struct drm_file file = {0};
    struct drm_mode_fb_cmd2 cmd = { .handles = {1}, .width = 3840, .height = 2160,
        .pixel_format = DRM_FORMAT_XRGB8888, .pitches = {15360} };

    /* Mesa XRGB8888 on the RX 7900 XTX, scanout + rendering, with and without LINEAR. */
    file.flags = 0x800019ffe000001bULL;
    assert(slate_dm_fb_create(&dev, &file, &linear_xrgb, &cmd) == &linear_fb);
    assert(IS_AMD_FMT_MOD(linear_fb.modifier) && AMD_FMT_MOD_GET(TILE, linear_fb.modifier) == 27);
    assert(!AMD_FMT_MOD_GET(DCC, linear_fb.modifier) && AMD_FMT_MOD_GET(PIPE_XOR_BITS, linear_fb.modifier) == 5);
    assert(!cmd.flags && !cmd.modifier[0]);
    file.flags = 0x8000180000000000ULL;
    assert(slate_dm_fb_create(&dev, &file, &linear_xrgb, &cmd)->modifier == DRM_FORMAT_MOD_LINEAR);
    file.flags = 31;
    assert(AMD_FMT_MOD_GET(TILE, slate_dm_fb_create(&dev, &file, &linear_xrgb, &cmd)->modifier) == 31);
    file.flags = 7;
    assert(slate_dm_fb_create(&dev, &file, &linear_xrgb, &cmd) == ERR_PTR(-EINVAL));
    /* Incomplete legacy DCC metadata (missing pitch max / independent_128b) is rejected. */
    file.flags = 27 | AMDGPU_TILING_SET(DCC_OFFSET_256B, 128);
    assert(slate_dm_fb_create(&dev, &file, &linear_xrgb, &cmd) == ERR_PTR(-EINVAL));

    /* Complete legacy DCC metadata (e.g. xf86-video-amdgpu / drmModeAddFB) builds a 2-plane DCC FB,
     * even when DCC_INDEPENDENT_128B is unset in tiling flags (GFX11 forces ind_128b=1), and adds offsets[0]. */
    u32 dcc_off_256b = (3840U * 2160U * 4U) >> 8;
    file.flags = AMDGPU_TILING_SET(SWIZZLE_MODE, 31) |
                 AMDGPU_TILING_SET(DCC_OFFSET_256B, dcc_off_256b) |
                 AMDGPU_TILING_SET(DCC_PITCH_MAX, 4095);
    file.secondary_dcc_offset = 0;
    struct drm_framebuffer *fb = slate_dm_fb_create(&dev, &file, &linear_xrgb, &cmd);
    assert(!IS_ERR(fb) && fb != &linear_fb);
    assert(fb->format->num_planes == 2);
    assert(AMD_FMT_MOD_GET(DCC, fb->modifier) == 1 && !AMD_FMT_MOD_GET(DCC_RETILE, fb->modifier));
    assert(AMD_FMT_MOD_GET(DCC_INDEPENDENT_128B, fb->modifier) == 1);
    assert(AMD_FMT_MOD_GET(TILE, fb->modifier) == 31);
    assert(fb->pitches[1] == 4096 && fb->offsets[1] == (dcc_off_256b << 8));
    struct dc_tiling_info ti;
    struct dc_plane_dcc_param dcc;
    assert(slate_dm_fill_tiling_attrs(&dev.dm, fb, &ti, &dcc) == 0);
    assert(ti.gfx9.pipe_interleave == 1); /* 512B -> enum 1 */
    assert(ti.gfx9.num_pipes == 32 && ti.gfx9.num_pkrs == 16 && ti.gfx9.swizzle == 31);
    assert(dcc.enable && dcc.meta_pitch == 4096 && dcc.dcc_ind_blk == hubp_ind_block_128b);
    drm_framebuffer_put(fb);
    assert(!file.refs);

    /* Legacy DCC with distinct secondary DCC offset in GEM_METADATA promotes to 3-plane DCC_RETILE. */
    file.secondary_dcc_offset = (dcc_off_256b << 8) + 262144U;
    fb = slate_dm_fb_create(&dev, &file, &linear_xrgb, &cmd);
    assert(!IS_ERR(fb) && fb->format->num_planes == 3);
    assert(AMD_FMT_MOD_GET(DCC_RETILE, fb->modifier) == 1);
    assert(fb->offsets[1] == (dcc_off_256b << 8));
    assert(fb->offsets[2] == file.secondary_dcc_offset);
    assert(fb->pitches[2] >= 3840 && (fb->pitches[2] % 512) == 0);
    drm_framebuffer_put(fb);
    file.secondary_dcc_offset = 0;
    assert(!file.refs);

    /* Explicit-modifier 2-plane DCC and 3-plane DCC_RETILE (Xorg modesetting + Mesa). */
    u64 mods[SLATE_DM_MAX_MODIFIERS];
    int mod_count = slate_dm_gfx11_modifiers(&dev.dm, mods);
    assert(mod_count >= 10);
    u64 dcc_2p = mods[0];
    u64 dcc_3p = mods[2];
    const struct drm_format_info *info2 = slate_dm_get_format_info(DRM_FORMAT_XRGB8888, dcc_2p);
    const struct drm_format_info *info3 = slate_dm_get_format_info(DRM_FORMAT_XRGB8888, dcc_3p);
    assert(info2 && info2->num_planes == 2 && info2->cpp[0] == 4 && info2->cpp[1] == 0);
    assert(info3 && info3->num_planes == 3 && info3->cpp[0] == 4 && info3->cpp[1] == 0 && info3->cpp[2] == 0);
    assert(slate_dm_get_format_info(DRM_FORMAT_RGB565, dcc_2p) == NULL);
    assert(slate_dm_get_format_info(DRM_FORMAT_XRGB8888, DRM_FORMAT_MOD_LINEAR) == NULL);

    struct drm_mode_fb_cmd2 dcc_cmd = {
        .width = 3840, .height = 2160, .pixel_format = DRM_FORMAT_XRGB8888,
        .flags = DRM_MODE_FB_MODIFIERS,
        .handles = { 1, 1, 1 },
        .pitches = { 15360, 4096, 4096 },
        .offsets = { 0, 3840U * 2160U * 4U, 3840U * 2160U * 4U + 524288U },
        .modifier = { dcc_3p, dcc_3p, dcc_3p },
    };
    fb = slate_dm_fb_create(&dev, &file, info3, &dcc_cmd);
    assert(!IS_ERR(fb) && fb->format == info3 && fb->pitches[1] == 4096);
    assert(slate_dm_fill_tiling_attrs(&dev.dm, fb, &ti, &dcc) == 0);
    assert(!ti.gfx9.pipe_aligned && dcc.enable && dcc.meta_pitch == 4096);
    drm_framebuffer_put(fb);
    assert(!file.refs);

    /* Reject mismatched BO handles or out-of-bounds/misaligned DCC offsets. */
    dcc_cmd.handles[1] = 2;
    assert(slate_dm_fb_create(&dev, &file, info3, &dcc_cmd) == ERR_PTR(-EINVAL));
    assert(!file.refs);
    dcc_cmd.handles[1] = 1;
    dcc_cmd.offsets[1] = (u32)bo.size;
    assert(slate_dm_fb_create(&dev, &file, info3, &dcc_cmd) == ERR_PTR(-EINVAL));
    dcc_cmd.offsets[1] = 128;
    assert(slate_dm_fb_create(&dev, &file, info3, &dcc_cmd) == ERR_PTR(-EINVAL));
    assert(!file.refs);

    /* Explicit non-DCC 64K_D must preserve device num_pipes/num_pkrs/num_se (not overwrite to 1). */
    cmd.flags = DRM_MODE_FB_MODIFIERS;
    assert(slate_dm_fb_create(&dev, &file, &linear_xrgb, &cmd)->modifier == DRM_FORMAT_MOD_LINEAR);
    cmd.modifier[0] = AMD_FMT_MOD | AMD_FMT_MOD_SET(TILE, 10) | AMD_FMT_MOD_SET(TILE_VERSION, 4);
    fb = slate_dm_fb_create(&dev, &file, &linear_xrgb, &cmd);
    assert(fb->modifier == cmd.modifier[0]);
    assert(slate_dm_fill_tiling_attrs(&dev.dm, fb, &ti, &dcc) == 0);
    assert(ti.gfx9.swizzle == 10 && ti.gfx9.num_pipes == 32 && ti.gfx9.num_pkrs == 16 && ti.gfx9.num_shader_engines == 6);
    assert(!dcc.enable && !file.refs);
}
"""
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / "scanout"
    cflags = subprocess.check_output(["pkg-config", "--cflags", "libdrm"], text=True).split()
    subprocess.run(["cc", "-std=c11", "-Wall", "-Werror", *cflags, "-x", "c", "-", "-o", exe],
                   input=program, text=True, check=True)
    subprocess.run([exe], check=True)
    print("PASS legacy, explicit multi-plane GFX11 DCC, and tiling attribute checks")
