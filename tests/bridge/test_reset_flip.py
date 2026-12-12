"""Exercise pending DRM flips against IRQ completion and Mode1 display freeze."""
from pathlib import Path
import subprocess
import tempfile

from vblank_rust import compile_vblank

dm = Path(__file__).resolve().parents[2] / "kernel/dm"
kms = (dm / "dm_kms.c").read_text()
irq = (dm / "dm_irq.c").read_text()
replay = kms[kms.index("int slate_dm_replay("):kms.index("void slate_dm_hold_static(")]
assert replay.index("dc_update_planes_and_stream") < replay.index("slate_xtx_rust_restart_vblank") < replay.index("slate_dm_irq_resume")
program = r"""
#include <assert.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
typedef uint64_t u64;
typedef uint32_t u32;
extern int slate_xtx_rust_restart_vblank(u64, u32);
struct drm_device { pthread_mutex_t event_lock; };
struct drm_display_mode { int crtc_clock; };
struct drm_crtc { int refs, events, clock; bool off; };
struct drm_crtc_state { bool active, modeset; int *event; };
struct dc_stream_state { int otg; };
struct slate_dm_crtc { struct drm_crtc base; struct drm_display_mode replay_mode; bool flip_pending; int *event;
    int otg_inst; pthread_mutex_t stream_lock; struct dc_stream_state *irq_stream; void *irq_tg; };
struct dc_state { int unused; };
struct dc_commit_streams_params { void *streams; int stream_count, power_source; };
struct dc { struct dc_state *current_state; };
struct slate_dm {
    pthread_mutex_t dc_lock;
    struct drm_device *drm;
    struct dc *dc;
    bool hw_ready, frozen, lost;
    int num_crtcs;
    struct slate_dm_crtc *crtcs[2];
};
#define to_slate_crtc(c) ((struct slate_dm_crtc *)(c))
#define drm_atomic_crtc_needs_modeset(s) ((s)->modeset)
#define drm_crtc_vblank_get(b) ((b)->refs++,0)
#define drm_crtc_vblank_put(b) assert((b)->refs--==1)
#define drm_crtc_send_vblank_event(b,e) do { assert((*(e))++==0); (b)->events++; } while (0)
#define drm_WARN_ON_ONCE(d,x) (x)
#define mutex_lock(l) assert(!pthread_mutex_lock(l))
#define mutex_unlock(l) assert(!pthread_mutex_unlock(l))
#define spin_lock_irqsave(l,f) do { (f)=0; mutex_lock(l); } while (0)
#define spin_unlock_irqrestore(l,f) do { assert(!(f)); mutex_unlock(l); } while (0)
#define READ_ONCE(a) (a)
#define WRITE_ONCE(a,b) ((a)=(b))
#define DC_POWER_SOURCE_AC 1
#define DC_OK 0
#define ENOMEM 12
#define dc_allow_idle_optimizations(d,v) ((void)0)
#define dc_state_create_copy(s) (s)
#define drm_warn(...) ((void)0)
#define slate_dm_irq_suspend(dm) assert((dm)->frozen)
static int disable_failed, waits, stopped;
#define EIO 5
#define drm_crtc_vblank_off(c) do { assert(!(c)->off && !stopped); (c)->off=true; (c)->clock=0; } while(0)
#define drm_calc_timestamping_constants(c,m) do { assert((c)->off); (c)->clock=(m)->crtc_clock; } while(0)
#define drm_crtc_vblank_on(c) do { assert((c)->off && !stopped && (c)->clock>0); (c)->off=false; } while(0)
#define slate_dm_bind_otg(c,s,ctx) (((c)->otg_inst=(s)->otg)>=0)
#define slate_dm_set_irq_stream(c,s) ((c)->irq_tg=(s))
static struct slate_dm *device;
static int dc_commit_streams(struct dc *dc, struct dc_commit_streams_params *p) {
    assert(!p->stream_count && !p->streams);
    for (int i=0;i<2;i++) {
        struct slate_dm_crtc *c=device->crtcs[i];
        assert(c->base.off && !c->irq_tg && c->otg_inst==-1);
    }
    stopped=1;
    return disable_failed;
}
/* Simulate a second freeze between wakeup and an attempted lock. */
#define wait_event(q,cond) do { assert(!(cond)); mutex_lock(&dm->dc_lock); \
    dm->frozen=++waits==1; mutex_unlock(&dm->dc_lock); } while(0)
""" + irq[irq.index("void slate_dm_flip_done("):irq.index("static int slate_dm_link_for_hpd(")] + \
    kms[kms.index("static void slate_dm_finish_stopped_flips("):kms.index("/* dm_resume after a reset")] + \
    kms[kms.index("static bool slate_dm_arm_flip("):kms.index("/* An event no flip interrupt")] + \
    kms[kms.index("static void slate_dm_lock_commit("):kms.index("/* amdgpu_dm_atomic_commit_tail, reduced")] + r"""
static void *irq_thread(void *arg) {
    struct slate_dm *dm=arg;
    slate_dm_flip_done(dm, dm->crtcs[0]);
    return NULL;
}
int main(void) {
    struct drm_device drm={PTHREAD_MUTEX_INITIALIZER};
    struct dc_state state={0};
    struct dc dc={&state};
    struct slate_dm_crtc a={0}, b={0};
    struct slate_dm dm={.drm=&drm,.dc_lock=PTHREAD_MUTEX_INITIALIZER,
        .dc=&dc,.num_crtcs=2,.crtcs={&a,&b},.hw_ready=true};
    struct dc_stream_state sa={0},sb={1};
    device=&dm;
    a.irq_tg=a.irq_stream=&sa; b.irq_tg=b.irq_stream=&sb;
    a.replay_mode.crtc_clock=a.base.clock=594000;
    b.replay_mode.crtc_clock=b.base.clock=148500;
    b.otg_inst=1;
    assert(!pthread_mutex_init(&a.stream_lock,NULL) && !pthread_mutex_init(&b.stream_lock,NULL));
    for(int i=0;i<300;i++) {
        int first=0, second=0;
        struct drm_crtc_state one={true,false,&first}, two={true,false,&second};
        u64 copy;
        pthread_t irq;
        assert(slate_dm_arm_flip(&dm,&a.base,&one));
        assert(slate_dm_arm_flip(&dm,&b.base,&two));
        assert(!one.event && !two.event && a.base.refs==1 && b.base.refs==1);
        disable_failed=i%3==2;
        if (i%3==1) assert(!pthread_create(&irq,NULL,irq_thread,&dm));
        assert(!slate_dm_freeze(&dm,&copy) && copy==(uintptr_t)&state);
        if (i%3==1) assert(!pthread_join(irq,NULL));
        assert(dm.frozen && first==!disable_failed && second==!disable_failed);
        /* Only after an actual ASIC reset may failed stream disable retire. */
        slate_dm_finish_stopped_flips(&dm);
        irq_thread(&dm);
        assert(first==1 && second==1 && !a.base.refs && !b.base.refs);
        assert(!a.event && !b.event && !a.flip_pending && !b.flip_pending);
        /* A missing output must leave both timers off. A successful
         * replay must pick up the reassigned OTGs before resuming. */
        sb.otg=-1;
        assert(slate_xtx_rust_restart_vblank((uintptr_t)&dm, dm.num_crtcs)==-EIO && a.base.off && b.base.off);
        sa.otg=(i+1)%2; sb.otg=i%2;
        b.replay_mode.crtc_clock=0;
        assert(slate_xtx_rust_restart_vblank((uintptr_t)&dm, dm.num_crtcs)==-EIO && a.base.off && b.base.off);
        b.replay_mode.crtc_clock=148500;
        stopped=0;
        assert(!slate_xtx_rust_restart_vblank((uintptr_t)&dm, dm.num_crtcs));
        assert(!a.base.off && !b.base.off && a.irq_tg==&sa && b.irq_tg==&sb);
        assert(a.base.clock==594000 && b.base.clock==148500);
        assert(a.otg_inst==sa.otg && b.otg_inst==sb.otg);
        waits=0;
        slate_dm_lock_commit(&dm);
        assert(!dm.frozen && waits==2);
        mutex_unlock(&dm.dc_lock);
    }
    assert(a.base.events==300 && b.base.events==300);
}
"""
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / "reset-flip"
    subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Werror", "-pthread", "-x", "c", "-", "-x", "none", compile_vblank(tmp),
                    "-Wl,--gc-sections", "-o", exe],
                   input=program, text=True, check=True)
    subprocess.run([exe], check=True, timeout=10)
print("300 two-display reset cycles passed, including late IRQ, failed disable and repeated freeze")
