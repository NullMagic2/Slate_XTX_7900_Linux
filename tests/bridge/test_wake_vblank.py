"""Replay a DRM state swap before the final hardware vblank sample."""
from pathlib import Path
import subprocess
import tempfile

dm = Path(__file__).resolve().parents[2] / "kernel/dm"
kms = (dm / "dm_kms.c").read_text()
state = (dm / "dm_state.c").read_text()
tail = kms[kms.index("static void slate_dm_commit_tail("):]
off = tail[tail.index("    for_each_oldnew_crtc_in_state"):tail.index("    if (!dm->lost && dm->hw_ready)")]
on = tail[tail.index("    for_each_oldnew_crtc_in_state", tail.index("            slate_dm_report_timings(dm);")):
          tail.index("    for_each_oldnew_plane_in_state")]
program = r"""
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
typedef unsigned int u32;
typedef long ktime_t;
struct dc_stream_state { int refs; u32 count; };
struct slate_dm_crtc_state {
    bool active, modeset;
    struct dc_stream_state *stream;
};
struct drm_crtc {
    int stream_lock, otg_inst;
    struct dc_stream_state *irq_stream;
    struct slate_dm_crtc_state *state;
};
struct drm_display_mode { int crtc_vtotal; };
struct slate_dm { bool hw_ready, lost; };
#define BIT(i) (1UL << (i))
#define WRITE_ONCE(a,b) ((a)=(b))
#define slate_dm_crtc drm_crtc
#define to_slate_crtc(c) (c)
#define to_slate_crtc_state(s) (s)
#define spin_lock_irqsave(l,f) do { (f)=0; assert(!*(l)); *(l)=1; } while(0)
#define spin_unlock_irqrestore(l,f) do { assert(*(l) && (f)==0); *(l)=0; } while(0)
#define dc_stream_retain(s) (++(s)->refs)
#define dc_stream_release(s) do { assert((s)->refs>0); --(s)->refs; } while(0)
#define dc_stream_get_vblank_counter(s) ((s)->count)
#define ktime_get() 1
static bool dc_stream_get_scanoutpos(struct dc_stream_state *s, u32 *start, u32 *end, u32 *h, u32 *v) {
    assert(s->refs && s->count);
    *start=2205; *end=45; *h=4; *v=50;
    return true;
}
""" + state[state.index("void slate_dm_set_irq_stream("):state.index("const struct drm_crtc_funcs")] + \
    kms[kms.index("static bool slate_dm_crtc_scanout_position"):kms.index("static const struct drm_crtc_helper_funcs")] + r"""
static int phase;
static void check(struct drm_crtc *crtc, u32 count) {
    struct drm_display_mode mode={2250};
    int v,h;
    assert(slate_dm_crtc_get_vblank_counter(crtc)==count);
    assert(slate_dm_crtc_scanout_position(crtc,false,&v,&h,NULL,NULL,&mode)==(count!=0));
    if (count) assert(v==5 && h==4);
    assert(!crtc->stream_lock);
}
#define for_each_oldnew_crtc_in_state(s,c,o,n,i) for (int i=0;i<1;i++)
#define drm_atomic_crtc_needs_modeset(s) ((s)->modeset)
#define drm_crtc_vblank_off(c) do { assert(!phase); check(c,old_base->stream->count); } while(0)
#define drm_atomic_helper_calc_timestamping_constants(s) do { phase=1; } while(0)
#define drm_crtc_vblank_on(c) do { assert(phase); check(c,new_base->stream->count); } while(0)
static void swap(struct drm_crtc *crtc, struct slate_dm_crtc_state *new_base) {
    struct slate_dm_crtc_state *old_base=crtc->state;
    struct slate_dm device={true,false}, *dm=&device;
    unsigned long failed=0;
    bool committed=true;
    crtc->state=new_base;
    phase=0;
""" + off + on + r"""
}
int main(void) {
    struct dc_stream_state a={1,731}, b={1,42};
    struct slate_dm_crtc_state off={0}, first={true,true,&a}, second={true,true,&b};
    struct drm_crtc crtc={.state=&off};
    for (int i=0;i<100;i++) {
        swap(&crtc,&first);
        assert(a.refs==2);
        swap(&crtc,&second);
        assert(a.refs==1 && b.refs==2);
        swap(&crtc,&off);
        check(&crtc,0);
        assert(a.refs==1 && b.refs==1);
    }
}
"""
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / "wake"
    subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Werror", "-x", "c", "-", "-o", exe],
                   input=program, text=True, check=True)
    subprocess.run([exe], check=True)
print("100 vblank off/on and replacement cycles passed with balanced stream references")
