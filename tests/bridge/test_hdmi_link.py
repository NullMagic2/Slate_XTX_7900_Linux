"""Exercise Slate's EDID and timing policy with DC's real HDMI receiver protocol."""
from pathlib import Path
import subprocess
import tempfile

kernel = Path(__file__).resolve().parents[2] / "kernel"
dc = kernel / "dc/display/dc"
ddc = (dc / "link/protocols/link_ddc.c").read_text()
registers = (dc / "dc_hdmi_types.h").read_text()
helpers = (kernel / "dm/dm_helpers.c").read_text()
conn = (kernel / "dm/dm_connector.c").read_text()
kms = (kernel / "dm/dm_kms.c").read_text()
program = r"""
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
typedef uint8_t u8;
typedef uint32_t u32;
#define min_t(t,a,b) ((t)(a)<(t)(b)?(t)(a):(t)(b))
#define DRM_EDID_YCBCR420_DC_30 1
#define DRM_EDID_YCBCR420_DC_36 2
#define DRM_EDID_YCBCR420_DC_48 4
enum dc_color_depth { COLOR_DEPTH_UNDEFINED, COLOR_DEPTH_666, COLOR_DEPTH_888,
 COLOR_DEPTH_101010, COLOR_DEPTH_121212, COLOR_DEPTH_141414, COLOR_DEPTH_161616 };
enum { PIXEL_ENCODING_RGB, PIXEL_ENCODING_YCBCR444, PIXEL_ENCODING_YCBCR420 };
enum dc_color_space {COLOR_SPACE_SRGB, COLOR_SPACE_YCBCR709, COLOR_SPACE_YCBCR601};
enum dc_aspect_ratio {UNKNOWN};
enum { SIGNAL_TYPE_HDMI_TYPE_A=1, TIMING_3D_FORMAT_NONE, SCANNING_TYPE_NODATA, TF_TYPE_PREDEFINED, TRANSFER_FUNCTION_SRGB };
struct dc_crtc_timing {
    u32 pix_clk_100hz;
    int pixel_encoding, h_border_left,h_border_right,v_border_top,v_border_bottom;
    int timing_3d_format,scan_type,vic,hdmi_vic,aspect_ratio;
    int h_addressable,h_total,h_sync_width,h_front_porch,v_total,v_addressable,v_front_porch,v_sync_width;
    struct { int HSYNC_POSITIVE_POLARITY, VSYNC_POSITIVE_POLARITY; } flags;
    enum dc_color_depth display_color_depth;
};
struct dc_stream_state {
    struct dc_crtc_timing timing;
    int signal, output_color_space;
    struct {int type, tf;} out_transfer_func;
};
struct drm_display_mode {
    int flags,crtc_hdisplay,crtc_htotal,crtc_hsync_end,crtc_hsync_start,crtc_vtotal;
    int crtc_vdisplay,crtc_vsync_start,crtc_vsync_end,crtc_clock,picture_aspect_ratio;
    bool only,also;
};
struct hdmi_avi_infoframe {int video_code;};
struct hdmi_vendor_infoframe {int vic;};
#define drm_mode_is_420_only(i,m) ((m)->only)
#define drm_mode_is_420_also(i,m) ((m)->also)
#define DRM_COLOR_FORMAT_YCBCR444 2
#define DRM_MODE_FLAG_PHSYNC 1
#define DRM_MODE_FLAG_PVSYNC 2
#define drm_match_cea_mode(m) 0
#define drm_hdmi_avi_infoframe_from_display_mode(a,c,m) ((a)->video_code=97,0)
#define drm_hdmi_vendor_infoframe_from_display_mode(v,c,m) (-1)
struct drm_display_info {
    bool is_hdmi, rgb_quant_range_selectable;
    struct { struct { bool supported; } scdc; u8 y420_dc_modes; } hdmi;
    int bpc, max_tmds_clock, color_formats;
};
struct drm_connector { struct drm_display_info display_info; bool ycbcr_420_allowed; };
struct device { struct drm_connector base; };
struct caps { bool edid_hdmi, scdc_present, qs_bit; struct { bool skip_scdc_overwrite; } panel_patch; };
struct sink { struct caps edid_caps; };
struct link { struct sink *local_sink; };
struct ddc_service { struct link *link; };
union hdmi_scdc_status_flags_data { uint8_t byte; };
void parse(struct device *connector, struct caps *edid_caps) {
""" + helpers[helpers.index("    edid_caps->edid_hdmi ="):helpers.index("    sad_count =")] + "}\n" + \
    kms[kms.index("u32 slate_dm_bpc("):kms.index("/* The commit owns new_base")] + \
    conn[conn.index("enum dc_color_depth slate_dm_color_depth("):conn.index("/* update_dsc_caps")] + \
    "\n".join(line for line in registers.splitlines() if line.startswith("#define HDMI_SCDC_")) + r"""
#define hdmi_frl_LTS_clear_Link_Setting(s) ((void)0)
#define hdmi_frl_LTS_clear_Update_flag(s) ((void)0)
static unsigned int writes, reads, status_reads;
static uint8_t receiver[256];
static void link_query_ddc_data(struct ddc_service *s, uint8_t addr, uint8_t *out,
                                int n, uint8_t *in, int len) {
    assert(s->link->local_sink && addr == 0x54);
    if (len) {
        assert(n==1 && len==1);
        *in=receiver[out[0]];
        ++reads;
        if (out[0]==0x21 || out[0]==0x40) ++status_reads;
    } else {
        assert(n==2 && !in);
        receiver[out[0]]=out[1];
        ++writes;
    }
}
""" + ddc[ddc.index("void write_scdc_data("):ddc.index("void write_idcc_data(")] + r"""
int main(void) {
    struct device dev={0};
    struct drm_display_info *info=&dev.base.display_info;
    struct sink monitor={0};
    struct link link={&monitor};
    struct ddc_service bus={&link};
    struct dc_stream_state stream={.signal=SIGNAL_TYPE_HDMI_TYPE_A};
    struct drm_display_mode raster={.crtc_clock=594000};
    info->color_formats=DRM_COLOR_FORMAT_YCBCR444;
    info->is_hdmi=info->hdmi.scdc.supported=true;
    info->max_tmds_clock=600000;
    info->bpc=10;
    parse(&dev,&monitor.edid_caps);
    assert(slate_dm_fill_timing(&stream,&raster,&dev.base,10));
    struct dc_crtc_timing mode=stream.timing;
    assert(mode.pixel_encoding==PIXEL_ENCODING_YCBCR444 && mode.display_color_depth==COLOR_DEPTH_888);
    assert(mode.vic==97 && !mode.hdmi_vic && stream.output_color_space==COLOR_SPACE_YCBCR709);
    for (int i=0;i<100;i++) {
        memset(receiver,0,sizeof(receiver));
        receiver[1]=1;
        write_scdc_data(&bus,mode.pix_clk_100hz/10,false);
        read_scdc_data(&bus);
        if (receiver[0x20]!=3) {
            fprintf(stderr,"4K60 wake %d: TMDS_CONFIG=%u, expected 3 (%u writes)\n",i+1,receiver[0x20],writes);
            return 1;
        }
        assert(receiver[2]==1 && writes==2*(i+1) && reads==4*(i+1) && status_reads==2*(i+1));
    }
    write_scdc_data(&bus,340000,false);
    assert(receiver[0x20]==0);
    write_scdc_data(&bus,297000,true);
    assert(receiver[0x20]==1);
    write_scdc_data(&bus,340001,false);
    assert(receiver[0x20]==3);
    writes=reads=0;
    monitor.edid_caps.panel_patch.skip_scdc_overwrite=true;
    write_scdc_data(&bus,594000,false); read_scdc_data(&bus);
    monitor.edid_caps.panel_patch.skip_scdc_overwrite=false;
    link.local_sink=NULL;
    write_scdc_data(&bus,594000,false); read_scdc_data(&bus);
    link.local_sink=&monitor;
    info->is_hdmi=false;
    parse(&dev,&monitor.edid_caps);
    write_scdc_data(&bus,148500,false); read_scdc_data(&bus);
    info->is_hdmi=true;
    info->hdmi.scdc.supported=false;
    parse(&dev,&monitor.edid_caps);
    write_scdc_data(&bus,148500,false); read_scdc_data(&bus);
    assert(!reads && !writes);
    assert(!slate_dm_fit_hdmi(&mode,info));
    assert(!slate_dm_fill_timing(&stream,&raster,&dev.base,10));
    raster.also=true;
    assert(!slate_dm_fill_timing(&stream,&raster,&dev.base,10));
    dev.base.ycbcr_420_allowed=true;
    assert(slate_dm_fill_timing(&stream,&raster,&dev.base,10));
    assert(stream.timing.pixel_encoding==PIXEL_ENCODING_YCBCR420);
    mode=stream.timing;
    info->hdmi.y420_dc_modes=7;
    mode.display_color_depth=slate_dm_color_depth(&dev.base,true,16);
    assert(mode.display_color_depth==COLOR_DEPTH_161616);
    assert(slate_dm_fit_hdmi(&mode,info) && mode.display_color_depth==COLOR_DEPTH_888);
    info->max_tmds_clock=296999;
    assert(!slate_dm_fit_hdmi(&mode,info));
    info->hdmi.scdc.supported=true;
    info->max_tmds_clock=600000;
    for (int depth=8; depth<=16; depth+=2) {
        mode.display_color_depth=slate_dm_color_depth(&dev.base,true,depth);
        assert(slate_dm_fit_hdmi(&mode,info));
        assert(slate_dm_bpc(mode.display_color_depth)==(depth==14?12:depth));
    }
    info->hdmi.y420_dc_modes=0;
    assert(slate_dm_color_depth(&dev.base,true,12)==COLOR_DEPTH_888);
}
"""
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / "hdmi-link"
    subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Werror", "-x", "c", "-", "-o", exe],
                   input=program, text=True, check=True)
    subprocess.run([exe], check=True)
print("100 simulated HDMI receiver wakes, SCDC readback, rate boundaries, colour depth and exclusions passed")
