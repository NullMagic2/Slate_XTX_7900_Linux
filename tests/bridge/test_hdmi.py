"""Run the real HDMI hotplug worker with a simulated display and DRM transaction."""
from pathlib import Path
import subprocess
import tempfile

irq = (Path(__file__).resolve().parents[2] / "kernel/dm/dm_irq.c").read_text()
program = r"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
struct dc_sink { int sink_signal; struct { int length; char raw_edid[4]; } dc_edid; };
struct work_struct { int unused; };
struct delayed_work { struct work_struct work; int pending; };
struct slate_dm;
struct dc_link;
struct dc_stream_state { struct dc_sink *sink; };
struct drm_crtc_state { bool enable, active, connectors_changed; struct dc_stream_state *stream; };
struct drm_crtc { struct drm_crtc_state *state; };
struct drm_connector_state { struct drm_crtc *crtc; };
struct drm_device { int dev; };
struct drm_connector { struct drm_device *dev; struct drm_connector_state *state; int connector_type; };
struct slate_dm_connector {
    struct drm_connector base;
    struct dc_sink *sink;
    struct delayed_work hdmi_work;
    struct slate_dm *dm;
    struct dc_link *link;
};
struct drm_modeset_acquire_ctx { int unused; };
struct drm_atomic_state { struct drm_modeset_acquire_ctx *acquire_ctx; };
struct dc_link { void *priv; struct dc_sink *local_sink; int link_index; };
struct slate_dm {
    struct work_struct hotplug_work;
    int hpd_pending, hpd_rx_pending, dc_lock, hdmi_ready;
    bool hw_ready, lost, frozen;
    struct dc_link *dc;
    struct drm_device *drm;
};
enum { SLATE_DM_MAX_LINKS=1, DETECT_REASON_HPD, DRM_MODE_CONNECTOR_HDMIA };
static struct drm_atomic_state state;
static struct drm_crtc_state next;
static struct dc_link link;
static int locked, live, failure, probes, events, attempts, restores, errors, detect_ready;
#define container_of(ptr,t,m) ((t *)((char *)(ptr) - offsetof(t,m)))
#define to_delayed_work(p) container_of(p,struct delayed_work,work)
#define delayed_work_pending(p) ((p)->pending)
#define mod_delayed_work(q,p,ms) do { assert((ms)==1500); (p)->pending=1; } while(0)
#define msecs_to_jiffies(ms) (ms)
#define set_bit(i,p) (*(p)=1)
#define queue_work(q,p) ((void)0)
#define to_slate_crtc_state(s) (s)
#define test_and_clear_bit(i,b) take_bit(b)
static int take_bit(int *p) { int old=*p; *p=0; return old; }
#define dc_get_link_at_index(d,i) (d)
#define slate_dm_mst_handle_irq(c) false
#define dc_link_handle_hpd_rx_irq(...) false
#define dc_link_dp_handle_link_loss(l) assert(false)
#define dc_exit_ips_for_hw_access(d) (detect_ready=1)
static bool dc_link_detect(struct dc_link *l, int reason) {
    assert(detect_ready && locked==1); detect_ready=0; probes++; return failure!=1;
}
#define mutex_lock(p) do { assert(!locked); locked=1; } while (0)
#define mutex_unlock(p) do { assert(locked==1); locked=0; } while (0)
#define DRM_MODESET_LOCK_ALL_BEGIN(d,ctx,flags,ret) do { assert(!locked && (d)); locked=2; ret=0; } while (0)
#define DRM_MODESET_LOCK_ALL_END(d,ctx,ret) do { assert(locked==2 && !live); locked=0; } while (0)
#define dev_info_ratelimited(...) ((void)0)
#define dev_warn_ratelimited(...) (++errors)
#define slate_dm_report_timings(dm) assert(locked==1)
#define drm_kms_helper_hotplug_event(d) do { assert(!locked); events++; } while (0)
#define IS_ERR(v) ((intptr_t)(v)<0)
#define PTR_ERR(v) ((int)(intptr_t)(v))
static void slate_dm_connector_update(struct slate_dm_connector *c) {
    assert(!locked); c->sink=link.local_sink;
}
static struct drm_atomic_state *drm_atomic_state_alloc(struct drm_device *d) {
    assert(locked==2 && !live);
    if (failure==2) return NULL;
    live++; return &state;
}
static void drm_atomic_state_put(struct drm_atomic_state *s) { assert(live==1); live--; }
static struct drm_connector_state *drm_atomic_get_connector_state(struct drm_atomic_state *s, struct drm_connector *c) {
    assert(s->acquire_ctx);
    return failure==3 ? (void *)-ENOMEM : c->state;
}
static struct drm_crtc_state *drm_atomic_get_crtc_state(struct drm_atomic_state *s, struct drm_crtc *c) {
    next=*c->state;
    return failure==4 ? (void *)-ENOMEM : &next;
}
static int drm_atomic_nonblocking_commit(struct drm_atomic_state *s) {
    attempts++;
    assert(locked==2 && live && next.active && next.enable && next.connectors_changed);
    if (failure==5) return -EBUSY;
    next.stream->sink=link.local_sink; restores++; return 0;
}
""" + irq[irq.index("static int slate_dm_restore_hdmi("):] + r"""
static void pulse(struct slate_dm *dm) {
    dm->hpd_pending=1;
    slate_dm_hotplug_work(&dm->hotplug_work);
    assert(!live && !locked);
}
static void settle(struct slate_dm_connector *c) {
    assert(c->hdmi_work.pending);
    c->hdmi_work.pending=0;
    slate_dm_hdmi_work(&c->hdmi_work.work);
    slate_dm_hotplug_work(&c->dm->hotplug_work);
    assert(!c->hdmi_work.pending && !live && !locked);
}
int main(void) {
    struct dc_sink a={1,{3,"abc"}}, b=a, other={1,{3,"xyz"}};
    struct dc_stream_state stream={&a};
    struct drm_crtc_state mode={true,true,false,&stream};
    struct drm_crtc crtc={&mode};
    struct drm_connector_state cs={&crtc};
    struct drm_device drm={0};
    struct slate_dm_connector c={{&drm,&cs,DRM_MODE_CONNECTOR_HDMIA},&a};
    struct slate_dm dm={.hw_ready=true,.dc=&link,.drm=&drm};
    link.priv=&c; c.dm=&dm; c.link=&link;
    for (int i=0; i<100; i++) {
        /* Physical trace on wake: low, high, low, high over 3 seconds. */
        link.local_sink=NULL; pulse(&dm);
        link.local_sink=&b; pulse(&dm);
        link.local_sink=NULL; pulse(&dm);
        link.local_sink=&b; pulse(&dm);
        assert(c.sink==&a && stream.sink==&a && !events);
        settle(&c);
        assert(c.sink==&b && stream.sink==&b && restores==i+1 && !events);
        c.sink=stream.sink=&a;
    }
    assert(events==0 && attempts==100 && probes==200);
    /* A real disconnect or different monitor must still reach userspace. */
    link.local_sink=NULL; pulse(&dm); settle(&c);
    assert(!c.sink && events==1);
    link.local_sink=&a; pulse(&dm);
    assert(c.sink==&a && events==2 && attempts==100);
    link.local_sink=NULL; pulse(&dm); link.local_sink=&other; pulse(&dm); settle(&c);
    assert(events==3 && restores==101 && stream.sink==&other);
    stream.sink=&a; link.local_sink=&b;
    probes=events=attempts=restores=0;
    dm.frozen=true; pulse(&dm); dm.frozen=false;
    dm.hw_ready=false; pulse(&dm); dm.hw_ready=true;
    dm.lost=true; pulse(&dm); dm.lost=false;
    assert(!probes);
    c.sink=&a; failure=1; pulse(&dm); settle(&c);
    assert(c.sink==&a && !events);
    failure=0;
    mode.active=false; pulse(&dm); mode.active=true;
    mode.enable=false; pulse(&dm); mode.enable=true;
    mode.stream=NULL; pulse(&dm); mode.stream=&stream;
    cs.crtc=NULL; pulse(&dm); cs.crtc=&crtc;
    c.base.state=NULL; pulse(&dm); c.base.state=&cs;
    c.base.connector_type=0; pulse(&dm); c.base.connector_type=DRM_MODE_CONNECTOR_HDMIA;
    assert(!attempts && events==6);
    for (failure=2; failure<=5; failure++) pulse(&dm);
    assert(attempts==1 && !restores && errors==5 && events==10);
    failure=0; pulse(&dm);
    assert(restores==1 && stream.sink==&b);
}
"""
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / "hdmi"
    subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Werror", "-x", "c", "-", "-o", exe],
                   input=program, text=True, check=True)
    subprocess.run([exe], check=True)
print("100 HDMI wake sequences, real unplug, replacement display, DPMS, reset and failures passed")
