"""Compile the real C power callbacks and DPMS modeset path against a fake GPU."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[2]
pci = (root / "kernel/pci_bridge.c").read_text()
kms = (root / "kernel/dm/dm_kms.c").read_text()
program = r"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
typedef unsigned long long u64;
struct device { bool asleep; };
static int failure, copies, suspended, woke;
#define dev_info(d, ...) ((void)0)
#define pm_runtime_suspended(d) ((d)->asleep)
#define slate_xtx_pm_cookie(d) 1
static int pm_runtime_resume(struct device *d) {
    if (failure == 1) return -EIO;
    d->asleep = false;
    return 0;
}
static int slate_xtx_rust_pm_prepare(u64 cookie) { return 0; }
static int slate_xtx_rust_pm_freeze(u64 cookie) {
    assert(!copies && !suspended);
    copies++;
    return failure == 2 ? -ENOMEM : 0;
}
static int slate_xtx_rust_pm_suspend(u64 cookie) {
    assert(copies == 1);
    if (failure == 3) return -EBUSY;
    suspended = 1;
    return 0;
}
static void slate_xtx_rust_pm_thaw(u64 cookie) { copies = 0; }
static int slate_xtx_rust_pm_resume(u64 cookie, bool s3) {
    assert(suspended);
    woke = s3 ? 1 : copies ? 2 : 3;
    suspended = copies = 0;
    return 0;
}
""" + pci[pci.index("static int slate_xtx_pm_prepare("):pci.index("/* As in amdgpu_pci_shutdown")] + r"""
struct drm_crtc_state { bool enable, active, active_changed, connectors_changed, mode_changed, color_mgmt_changed; int mode; };
struct dc_stream_state { int refs; } stream_obj;
struct slate_dm_crtc_state { struct drm_crtc_state base; struct dc_stream_state *stream; };
struct drm_atomic_state { struct slate_dm_crtc_state a, b; };
struct slate_dm { int dc; };
struct drm_crtc;
struct drm_connector_state;
struct slate_dm_connector;
#define for_each_oldnew_crtc_in_state(s,c,x,y,i) for (i=0,c=NULL,x=&(s)->a.base,y=&(s)->b.base; i<1; ++i)
#define to_slate_crtc_state(p) ((struct slate_dm_crtc_state *)(p))
#define slate_dm_crtc_connector(s,c,p) ((struct slate_dm_connector *)1)
#define slate_dm_is_freesync_video_mode(c,m) (*(m) == 1)
#define drm_atomic_crtc_needs_modeset(s) ((s)->active_changed || (s)->mode_changed || (s)->connectors_changed)
#define dc_stream_release(s) (--(s)->refs)
#define dc_stream_retain(s) (++(s)->refs)
#define slate_dm_create_stream(c,m,s) (&stream_obj)
#define slate_dm_arena_hold(...) 0
#define dc_validate_stream(...) 0
#define DC_OK 0
#define slate_dm_color_update_crtc(s) 0
#define slate_dm_color_classify_crtc(s) ((void)0)
#define slate_dm_vrr_config(s,c) ((void)0)
""" + kms[kms.index("static int slate_dm_check_streams("):kms.index("/* New DC planes")] + r"""
int main(void) {
    struct device d = {true};
    struct drm_atomic_state state = {0};
    struct slate_dm dm = {0};
    failure = 1;
    assert(slate_xtx_pm_prepare(&d) == -EIO);
    failure = 0;
    assert(!slate_xtx_pm_prepare(&d) && !d.asleep);
    for (failure=2; failure<=3; failure++) {
        assert(slate_xtx_pm_suspend(&d) < 0 && !copies && !suspended);
        assert(slate_xtx_pm_freeze(&d) < 0 && !copies && !suspended);
    }
    failure = 0;
    state.b.base.enable = true;
    state.b.base.active_changed = true;
    for (int i=0; i<100; ++i) {
        state.b.base.active = true;
        assert(!slate_dm_check_streams(&dm,&state,0));
        assert(state.b.stream && stream_obj.refs == 1);
        state.b.base.active = false;
        assert(!slate_dm_check_streams(&dm,&state,0));
        assert(!state.b.stream && !stream_obj.refs);
        assert(!slate_xtx_pm_suspend(&d) && copies);
        assert(!slate_xtx_pm_resume(&d) && woke == 1);
        assert(!slate_xtx_pm_freeze(&d) && copies);
        int image = copies;
        assert(!slate_xtx_pm_thaw(&d) && woke == 3);
        assert(!slate_xtx_pm_suspend(&d) && copies);
        copies = image;
        assert(!slate_xtx_pm_restore(&d) && woke == 2);
    }

    /* Same FreeSync mode, different HDMI sink. The connector change
     * must rebuild the active stream even when timing stays identical. */
    struct dc_stream_state old = {1};
    state.b.stream = &old;
    state.b.base.active_changed = false;
    state.b.base.active = state.a.base.active = true;
    state.b.base.mode = state.a.base.mode = 1;
    state.b.base.mode_changed = true;
    assert(!slate_dm_check_streams(&dm,&state,0));
    assert(state.b.stream == &old && old.refs == 1 && !state.b.base.mode_changed);
    state.b.base.connectors_changed = true;
    assert(!slate_dm_check_streams(&dm,&state,0));
    assert(state.b.stream == &stream_obj && !old.refs && stream_obj.refs == 1);
    dc_stream_release(state.b.stream);
}
"""
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / "sleep"
    subprocess.run(["cc", "-std=c11", "-O2", "-x", "c", "-", "-o", exe],
                   input=program, text=True, check=True)
    subprocess.run([exe], check=True)
print("100 DPMS, suspend and hibernation cycles plus wake and snapshot failures passed")
