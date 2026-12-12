"""Run the display resume, cached state and IRQ mapping code with fake devices."""
from pathlib import Path
import subprocess
import tempfile

dm = Path(__file__).resolve().parents[2] / "kernel/dm"
kms = (dm / "dm_kms.c").read_text()
irq = (dm / "dm_irq.c").read_text()
program = r"""
#include <stdint.h>
#include <string.h>
#include <stdbool.h>
#include <assert.h>
typedef uint64_t u64;
#define WRITE_ONCE(x,v) ((x)=(v))
#define READ_ONCE(x) (x)
#define SLATE_DM_MAX_CRTCS 4
enum { DC_IRQ_SOURCE_INVALID, DC_IRQ_SOURCE_HPD1, DC_IRQ_SOURCE_HPD6=6, RX, OUTBOX, DAL_IRQ_SOURCES_NUMBER };
enum { DC_ACPI_CM_POWER_STATE_D0, DETECT_REASON_RESUMEFROMS3S4, DRM_MODE_CONNECTOR_HDMIA };
struct dc_stream_status { int primary_otg_inst; };
struct dc_stream_state { struct dc_stream_status *status; };
struct dc_state { struct dc_stream_status fallback; };
#define dc_stream_get_status(s) ((s)->status)
#define dc_state_get_stream_status(c,s) (&(c)->fallback)
struct drm_crtc_state { bool active_changed, color_mgmt_changed; };
struct drm_plane_state { int fb; };
struct drm_plane { int index; };
struct drm_crtc { int index; };
struct slate_dm_crtc { int otg_inst; };
struct slate_dm_crtc_state {
    struct drm_crtc_state base;
    int freesync_config;
    bool vrr_supported;
    int *stream;
};
struct slate_dm_plane_state { struct drm_plane_state base; int *dc_state; };
struct drm_atomic_state {
    struct slate_dm_crtc_state c[2];
    struct slate_dm_plane_state p[2];
    int refs;
};
#define to_slate_crtc_state(b) ((struct slate_dm_crtc_state *)(b))
#define to_slate_plane_state(b) ((struct slate_dm_plane_state *)(b))
#define for_each_new_crtc_in_state(s,cptr,b,i) for(i=0,cptr=NULL; i<2 && !cptr && ((b)=&(s)->c[i].base); i++)
#define for_each_new_plane_in_state(s,pptr,b,i) for(i=0,pptr=NULL; i<2 && !pptr && ((b)=&(s)->p[i].base); i++)
#define dc_stream_release(p) assert((*(p))--==1)
#define dc_plane_state_release(p) assert((*(p))--==1)
struct link { int link_index; };
struct slate_dm_connector { struct link *link; struct { int connector_type; } base; };
struct slate_dm {
    int dc_lock, dc, drm, num_connectors, num_crtcs, hpd_pending;
    struct slate_dm_connector *connectors[1];
    struct slate_dm_crtc *crtcs[2];
    bool hw_ready, irq_enabled[DAL_IRQ_SOURCES_NUMBER];
};
static int phase, failure, queued, updates, notifications;
static void step(int n) { assert(++phase==n); }
#define mutex_lock(m) assert(!(*(m))++)
#define mutex_unlock(m) assert((*(m))--==1)
#define slate_dm_dmub_hw_init(dm) (step(1),failure==1?-1:0)
#define dc_is_dmub_outbox_supported(d) true
#define dc_enable_dmub_outbox(d) step(2)
#define dc_dmub_srv_set_power_state(s,p) step(3)
#define dc_set_power_state(d,p) step(4)
#define dc_resume(d) step(5)
static void dc_interrupt_set(int dc,int source,bool enable) {
    assert(enable);
    if (source==RX) step(6);
    else if (source==OUTBOX) step(7);
    else { assert(source==DC_IRQ_SOURCE_HPD1); step(13); }
}
#define slate_dm_cec_suspend(d,v) step(8)
#define slate_dm_mst_resume(d) step(9)
#define dc_exit_ips_for_hw_access(d) step(10)
#define dc_link_detect(l,r) (step(11),failure!=2)
#define drm_warn(...) ((void)0)
#define set_bit(i,p) (*(p)|=1<<(i))
#define queue_work(...) (++queued)
#define slate_dm_connector_update(c) (++updates)
#define drm_atomic_state_get(s) (++(s)->refs)
static int drm_atomic_helper_resume(int drm,struct drm_atomic_state *s) {
    step(12);
    assert(s->refs--==2);
    for(int i=0;i<2;i++) {
        assert(s->c[i].base.active_changed && s->c[i].base.color_mgmt_changed);
        assert(!s->c[i].stream && !s->c[i].freesync_config && !s->c[i].vrr_supported);
        assert(!s->p[i].dc_state && s->p[i].base.fb==70+i);
    }
    return failure==3?-3:0;
}
#define slate_dm_report_timings(d) step(14)
#define drm_kms_helper_hotplug_event(d) do { step(15); notifications++; } while(0)
""" + irq[irq.index("void slate_dm_irq_resume("):irq.index("/* amdgpu_dm_hpd_init")] + \
    irq[irq.index("static struct slate_dm_crtc *slate_dm_crtc_at("):irq.index("/* dm_crtc_high_irq")] + \
    kms[kms.index("static void slate_dm_prepare_resume("):kms.index("/* The primary plane must")] + \
    kms[kms.index("static bool slate_dm_bind_otg("):kms.index("static void slate_dm_cache_timing(")] + r"""
int main(void) {
    struct link link={0};
    struct slate_dm_connector hdmi={&link,{DRM_MODE_CONNECTOR_HDMIA}};
    struct slate_dm_crtc a={-1}, b={-1};
    struct slate_dm dm={.drm=1,.num_connectors=1,.num_crtcs=2,.connectors={&hdmi},
                        .crtcs={&a,&b},.irq_enabled={[RX]=1,[OUTBOX]=1,[DC_IRQ_SOURCE_HPD1]=1}};
    struct dc_stream_status status={2};
    struct dc_stream_state stream={&status};
    struct dc_state context={{0}};
    assert(slate_dm_bind_otg(&a,&stream,NULL));
    stream.status=NULL;
    assert(slate_dm_bind_otg(&b,&stream,&context));
    assert(slate_dm_crtc_at(&dm,0)==&b && slate_dm_crtc_at(&dm,2)==&a && !slate_dm_crtc_at(&dm,1));
    context.fallback.primary_otg_inst=4;
    assert(!slate_dm_bind_otg(&a,&stream,&context) && !slate_dm_bind_otg(&a,&stream,NULL));
    for (int n=0;n<100;n++) for (failure=0;failure<4;failure++) {
        int streams=1, surfaces=1;
        struct drm_atomic_state s={.refs=1};
        s.c[0].stream=&streams; s.c[0].freesync_config=5; s.c[0].vrr_supported=true;
        s.p[0].dc_state=&surfaces; s.p[0].base.fb=70; s.p[1].base.fb=71;
        dm.hw_ready=false;
        phase=queued=updates=notifications=dm.hpd_pending=0;
        int r=slate_dm_resume(&dm,(uintptr_t)&s);
        assert(!dm.dc_lock && s.refs==1);
        if (failure==1) {
            assert(r==-1 && phase==1 && !dm.hw_ready && streams==1 && surfaces==1);
            continue;
        }
        assert(r==(failure==3?-3:0) && phase==15 && notifications==1 && dm.hw_ready);
        assert(!streams && !surfaces);
        assert(queued==(failure==2) && updates==(failure!=2) && dm.hpd_pending==queued);
    }
}
"""
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / "display-resume"
    subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Werror", "-x", "c", "-", "-o", exe],
                   input=program, text=True, check=True)
    subprocess.run([exe], check=True)
print("Display resume ordering, stale references, DMUB/detection/replay failures and OTG reassignment passed")
