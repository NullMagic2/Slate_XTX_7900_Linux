// SPDX-License-Identifier: MIT OR GPL-2.0-only
/*
 * Module: kernel.dm.dm_helpers
 * Purpose: the helpers DC calls back into the display manager (dm_helpers.h): DPCD and
 * I2C access, EDID reading and parsing, GPU memory, DMUB notifications and the MST hooks.
 * Created: 2026-12-09
 * Ported from: amdgpu_dm_helpers.c, amdgpu_dm_mst_types.c (dm_dp_aux_transfer) and
 * amdgpu_dm_connector.c (amdgpu_dm_i2c_xfer, amdgpu_dm_create_i2c), Linux 7.4-rc6.
 * Architecture: every link gets a DRM AUX channel (DP) or I2C adapter (HDMI) whose
 * transfers run on DC's own AUX and DDC engines, so DRM's EDID and DPCD helpers work
 * unchanged. The MST callbacks live in dm_mst.c with the topology managers.
 */

#include <linux/delay.h>
#include <linux/i2c.h>
#include <linux/slab.h>

#include <drm/drm_edid.h>
#include <drm/drm_print.h>

#include "dm.h"
#include "dc_hdmi_types.h"
#include "dm_services.h"
#include "dm_helpers.h"

/* The EDID read is retried this often: some dongles answer wrongly the first time. */
#define SLATE_DM_EDID_RETRIES 25

/* DP DPCD writes and reads are split into AUX transactions of at most 16 bytes. */
#define SLATE_DM_AUX_MAX_BYTES 16

/* dm_dp_aux_transfer_result. */
static ssize_t slate_dm_aux_error(ssize_t result, enum aux_return_code_type operation)
{
    switch (operation) {
    case AUX_RET_SUCCESS:
        return result;
    case AUX_RET_ERROR_INVALID_REPLY:
    case AUX_RET_ERROR_ENGINE_ACQUIRE:
        return -EBUSY;
    case AUX_RET_ERROR_TIMEOUT:
        return -ETIMEDOUT;
    default:
        return -EIO;
    }
}

/* dm_dp_aux_transfer: native AUX and I2C-over-AUX through DC's AUX engine. */
static ssize_t slate_dm_aux_transfer(struct drm_dp_aux *aux, struct drm_dp_aux_msg *msg)
{
    struct slate_dm_connector *connector = container_of(aux, struct slate_dm_connector, aux);
    enum aux_return_code_type operation = AUX_RET_SUCCESS;
    struct aux_payload payload = { 0 };
    u8 copy[SLATE_DM_AUX_MAX_BYTES];
    ssize_t result;

    if (WARN_ON(msg->size > SLATE_DM_AUX_MAX_BYTES))
        return -E2BIG;

    payload.address = msg->address;
    payload.data = msg->buffer;
    payload.length = msg->size;
    payload.reply = &msg->reply;
    payload.i2c_over_aux = (msg->request & DP_AUX_NATIVE_WRITE) == 0;
    payload.write = (msg->request & DP_AUX_I2C_READ) == 0;
    payload.mot = (msg->request & DP_AUX_I2C_MOT) != 0;
    payload.write_status_update = (msg->request & DP_AUX_I2C_WRITE_STATUS_UPDATE) != 0;
    payload.defer_delay = 0;

    if (payload.write) {
        memcpy(copy, msg->buffer, msg->size);
        payload.data = copy;
    }

    result = dc_link_aux_transfer_raw(connector->link->ddc, &payload, &operation);

    /* A write that returned data reports how many bytes the sink took. */
    if (payload.write && result >= 0) {
        if (result)
            result = payload.data[0];
        else if (!payload.reply[0])
            result = msg->size;
    }

    if (result < 0)
        result = slate_dm_aux_error(result, operation);

    return result;
}

/* amdgpu_dm_i2c_xfer: HDMI and DVI DDC through DC's I2C engine. */
static int slate_dm_i2c_xfer(struct i2c_adapter *adapter, struct i2c_msg *msgs, int num)
{
    struct slate_dm_connector *connector = i2c_get_adapdata(adapter);
    struct ddc_service *ddc = connector->link->ddc;
    struct i2c_command command;
    int result = -EIO;
    int index;

    if (!ddc->ddc_pin)
        return result;

    command.payloads = kcalloc(num, sizeof(*command.payloads), GFP_KERNEL);
    if (!command.payloads)
        return -ENOMEM;

    command.number_of_payloads = num;
    command.engine = I2C_COMMAND_ENGINE_DEFAULT;
    command.speed = 100;

    for (index = 0; index < num; index++) {
        command.payloads[index].write = !(msgs[index].flags & I2C_M_RD);
        command.payloads[index].address = msgs[index].addr;
        command.payloads[index].length = msgs[index].len;
        command.payloads[index].data = msgs[index].buf;
    }

    if (dc_submit_i2c(ddc->ctx->dc, ddc->link->link_index, &command))
        result = num;

    kfree(command.payloads);
    return result;
}

static u32 slate_dm_i2c_func(struct i2c_adapter *adapter)
{
    return I2C_FUNC_I2C | I2C_FUNC_SMBUS_EMUL;
}

static const struct i2c_algorithm slate_dm_i2c_algorithm = {
    .master_xfer = slate_dm_i2c_xfer,
    .functionality = slate_dm_i2c_func,
};

/* Called after drm_connector_init, so the AUX channel can name the connector. */
int slate_dm_ddc_init(struct slate_dm_connector *connector)
{
    struct slate_dm *dm = connector->dm;
    int error;

    connector->i2c.owner = THIS_MODULE;
    connector->i2c.dev.parent = &dm->pdev->dev;
    connector->i2c.algo = &slate_dm_i2c_algorithm;
    snprintf(connector->i2c.name, sizeof(connector->i2c.name), "Slate DM i2c hw bus %d",
             connector->link->link_index);
    i2c_set_adapdata(&connector->i2c, connector);

    error = i2c_add_adapter(&connector->i2c);
    if (error)
        return error;

    connector->i2c_registered = true;

    if (!dc_is_dp_signal(connector->link->connector_signal))
        return 0;

    /* DPCD works from here on; the chardev and i2c bus register with the connector. */
    connector->aux.name = connector->base.name;
    connector->aux.dev = &dm->pdev->dev;
    connector->aux.drm_dev = dm->drm;
    connector->aux.transfer = slate_dm_aux_transfer;
    drm_dp_aux_init(&connector->aux);

    return 0;
}

void slate_dm_ddc_fini(struct slate_dm_connector *connector)
{
    if (connector->aux_registered)
        drm_dp_aux_unregister(&connector->aux);

    if (connector->i2c_registered)
        i2c_del_adapter(&connector->i2c);

    connector->aux.transfer = NULL;
    connector->aux_registered = false;
    connector->i2c_registered = false;
}

static struct slate_dm_connector *slate_dm_link_connector(const struct dc_link *link)
{
    return link ? link->priv : NULL;
}

bool dm_helpers_dp_read_dpcd(struct dc_context *ctx, const struct dc_link *link, uint32_t address, uint8_t *data,
                             uint32_t size)
{
    struct slate_dm_connector *connector = slate_dm_link_connector(link);

    if (!connector || !connector->aux.transfer)
        return false;

    return drm_dp_dpcd_read(&connector->aux, address, data, size) == size;
}

bool dm_helpers_dp_write_dpcd(struct dc_context *ctx, const struct dc_link *link, uint32_t address,
                              const uint8_t *data, uint32_t size)
{
    struct slate_dm_connector *connector = slate_dm_link_connector(link);

    if (!connector || !connector->aux.transfer)
        return false;

    return drm_dp_dpcd_write(&connector->aux, address, (uint8_t *)data, size) > 0;
}

bool dm_helpers_submit_i2c(struct dc_context *ctx, const struct dc_link *link, struct i2c_command *cmd)
{
    struct slate_dm_connector *connector = slate_dm_link_connector(link);
    struct i2c_msg *msgs;
    bool result;
    int index;

    if (!connector)
        return false;

    msgs = kcalloc(cmd->number_of_payloads, sizeof(*msgs), GFP_KERNEL);
    if (!msgs)
        return false;

    for (index = 0; index < cmd->number_of_payloads; index++) {
        msgs[index].flags = cmd->payloads[index].write ? 0 : I2C_M_RD;
        msgs[index].addr = cmd->payloads[index].address;
        msgs[index].len = cmd->payloads[index].length;
        msgs[index].buf = cmd->payloads[index].data;
    }

    result = i2c_transfer(&connector->i2c, msgs, cmd->number_of_payloads) == cmd->number_of_payloads;

    /* Trace DC's existing configuration and receiver status transfers.
     * The CRTC can be active even when the receiver has lost its settings. */
    if (cmd->number_of_payloads && msgs[0].addr == HDMI_SCDC_ADDRESS &&
        !msgs[0].flags && msgs[0].len &&
        (msgs[0].buf[0] == HDMI_SCDC_TMDS_CONFIG || msgs[0].buf[0] == HDMI_SCDC_SCRAMBLER_STATUS ||
         msgs[0].buf[0] == HDMI_SCDC_STATUS_FLAGS)) {
        if (!result)
            dev_warn_ratelimited(connector->base.dev->dev, "%s: SCDC register %#x transfer failed\n",
                                 connector->base.name, msgs[0].buf[0]);
        else if (msgs[0].len == 2)
            dev_info_ratelimited(connector->base.dev->dev, "%s: SCDC TMDS write %#x\n",
                                 connector->base.name, msgs[0].buf[1]);
        else if (cmd->number_of_payloads == 2 && msgs[1].flags == I2C_M_RD && msgs[1].len == 1)
            dev_info_ratelimited(connector->base.dev->dev, "%s: SCDC read [%#x] = %#x\n",
                                 connector->base.name, msgs[0].buf[0], msgs[1].buf[0]);
    }

    kfree(msgs);
    return result;
}

/* Upstream leaves I2C-over-AUX for DC's own callers unimplemented too. */
bool dm_helpers_submit_i2c_over_aux(struct ddc_service *ddc, uint32_t address, uint8_t offset, uint8_t *cmdBuffer,
                                    uint32_t len, bool read)
{
    return false;
}

bool dm_helpers_is_dp_sink_present(struct dc_link *link)
{
    struct slate_dm_connector *connector = slate_dm_link_connector(link);
    bool present;

    if (!connector || !connector->aux.transfer)
        return true;

    mutex_lock(&connector->aux.hw_mutex);
    present = dc_link_is_dp_sink_present(link);
    mutex_unlock(&connector->aux.hw_mutex);

    return present;
}

/* dm_helpers_parse_edid_caps without the panel quirk table and HDMI FRL, which
 * Slate does not enable (DC's enable_frl stays off). */
enum dc_edid_status dm_helpers_parse_edid_caps(struct dc_link *link, const struct dc_edid *edid,
                                               struct dc_edid_caps *edid_caps)
{
    struct slate_dm_connector *connector = slate_dm_link_connector(link);
    struct edid *raw = edid ? (struct edid *)edid->raw_edid : NULL;
    enum dc_edid_status result = EDID_OK;
    struct cea_sad *sads = NULL;
    u8 *speakers = NULL;
    int sad_count;
    int speaker_count;
    int index;

    if (!edid_caps || !raw || !connector)
        return EDID_BAD_INPUT;

    if (!drm_edid_is_valid(raw))
        result = EDID_BAD_CHECKSUM;

    edid_caps->manufacturer_id = (u16)raw->mfg_id[0] | ((u16)raw->mfg_id[1] << 8);
    edid_caps->product_id = (u16)raw->prod_code[0] | ((u16)raw->prod_code[1] << 8);
    edid_caps->serial_number = raw->serial;
    edid_caps->manufacture_week = raw->mfg_week;
    edid_caps->manufacture_year = raw->mfg_year;
    edid_caps->analog = !(raw->input & DRM_EDID_INPUT_DIGITAL);
    drm_edid_get_monitor_name(raw, edid_caps->display_name, AUDIO_INFO_DISPLAY_NAME_SIZE_IN_CHARS);
    edid_caps->edid_hdmi = connector->base.display_info.is_hdmi;
    /* amdgpu_dm's populate_hdmi_info_from_connector. Without this bit
     * DC skips the sink-side scrambling and clock ratio on each enable. */
    edid_caps->scdc_present = edid_caps->edid_hdmi && connector->base.display_info.hdmi.scdc.supported;

    if (edid_caps->edid_hdmi)
        edid_caps->qs_bit = connector->base.display_info.rgb_quant_range_selectable;

    sad_count = drm_edid_to_sad(raw, &sads);
    if (sad_count <= 0)
        return result;

    edid_caps->audio_mode_count = min(sad_count, DC_MAX_AUDIO_DESC_COUNT);

    for (index = 0; index < edid_caps->audio_mode_count; index++) {
        edid_caps->audio_modes[index].format_code = sads[index].format;
        edid_caps->audio_modes[index].channel_count = sads[index].channels + 1;
        edid_caps->audio_modes[index].sample_rate = sads[index].freq;
        edid_caps->audio_modes[index].sample_size = sads[index].byte2;
    }

    speaker_count = drm_edid_to_speaker_allocation(raw, &speakers);
    edid_caps->speaker_flags = speaker_count > 0 ? speakers[0] : DEFAULT_SPEAKER_LOCATION;

    kfree(sads);
    kfree(speakers);
    return result;
}

/* dm_helpers_read_local_edid through the connector's AUX or DDC adapter. The EDID
 * property is updated here, so get_modes and the parse see the same blocks. */
enum dc_edid_status dm_helpers_read_local_edid(struct dc_context *ctx, struct dc_link *link, struct dc_sink *sink)
{
    struct slate_dm_connector *connector = slate_dm_link_connector(link);
    enum dc_edid_status status = EDID_NO_RESPONSE;
    struct i2c_adapter *ddc;
    int retry = SLATE_DM_EDID_RETRIES;
    struct edid *edid;
    size_t bytes;

    if (!connector)
        return EDID_BAD_INPUT;

    ddc = link->aux_mode ? &connector->aux.ddc : &connector->i2c;

    if (link->dc->hwss.prepare_ddc)
        link->dc->hwss.prepare_ddc(link);

    do {
        edid = drm_get_edid(&connector->base, ddc);

        if (!edid)
            continue;

        bytes = (size_t)(edid->extensions + 1) * EDID_LENGTH;
        if (bytes > sizeof(sink->dc_edid.raw_edid)) {
            kfree(edid);
            return EDID_BAD_INPUT;
        }

        drm_connector_update_edid_property(&connector->base, edid);
        sink->dc_edid.length = bytes;
        memmove(sink->dc_edid.raw_edid, edid, bytes);
        kfree(edid);

        status = dm_helpers_parse_edid_caps(link, &sink->dc_edid, &sink->edid_caps);
    } while ((status == EDID_BAD_CHECKSUM || status == EDID_NO_RESPONSE) && --retry > 0);

    if (status != EDID_OK)
        drm_err(connector->base.dev, "EDID error %d on connector %s\n", status, connector->base.name);

    return status;
}

/* Monitor control (MCCS) is not used by Slate's FreeSync path. */
void dm_helpers_read_mccs_caps(struct dc_context *ctx, struct dc_link *link, struct dc_sink *sink)
{
}

void dm_helpers_mccs_vcp_set(struct dc_context *ctx, struct dc_link *link, struct dc_sink *sink)
{
}

/* GPU memory for DC comes from the display's pool in kernel VRAM (src/display/pool.rs).
 * The CPU address is the VRAM BAR mapping; every DC request is visible VRAM. */
void *dm_helpers_allocate_gpu_mem(struct dc_context *ctx, enum dc_gpu_mem_alloc_type type, size_t size,
                                  long long *addr)
{
    struct slate_dm *dm = slate_dm_from_ctx(ctx);
    u64 offset;

    if (slate_xtx_rust_display_gpu_alloc(dm->setup.cookie, size, PAGE_SIZE, &offset))
        return NULL;

    if (dm->setup.pool_offset + offset + size > dm->vram_bytes) {
        slate_xtx_rust_display_gpu_free(dm->setup.cookie, offset);
        return NULL;
    }

    *addr = dm->setup.pool_gpu_address + offset;
    memset_io(dm->vram + dm->setup.pool_offset + offset, 0, size);

    return (void __force *)(dm->vram + dm->setup.pool_offset + offset);
}

void dm_helpers_free_gpu_mem(struct dc_context *ctx, enum dc_gpu_mem_alloc_type type, void *pvMem)
{
    struct slate_dm *dm = slate_dm_from_ctx(ctx);
    u64 offset;

    if (!pvMem)
        return;

    offset = (u64)((u8 __force __iomem *)pvMem - (u8 __iomem *)dm->vram) - dm->setup.pool_offset;
    slate_xtx_rust_display_gpu_free(dm->setup.cookie, offset);
}

bool dm_helpers_dmub_outbox_interrupt_control(struct dc_context *ctx, bool enable)
{
    return slate_dm_irq_set(slate_dm_from_ctx(ctx), DC_IRQ_SOURCE_DMCUB_OUTBOX, enable);
}

void dm_helpers_dmu_timeout(struct dc_context *ctx)
{
    drm_err(slate_dm_from_ctx(ctx)->drm, "DMUB command timed out\n");
}

void dm_helpers_smu_timeout(struct dc_context *ctx, unsigned int msg_id, unsigned int param, unsigned int timeout_us)
{
    drm_err(slate_dm_from_ctx(ctx)->drm, "SMU message %#x (param %#x) timed out after %u us\n", msg_id, param,
            timeout_us);
}

/* DMUB AUX and SET_CONFIG serve USB4 DPIA links, which only APUs have. */
int dm_helper_dmub_aux_transfer_sync(struct dc_context *ctx, const struct dc_link *link, struct aux_payload *payload,
                                     enum aux_return_code_type *operation_result)
{
    *operation_result = AUX_RET_ERROR_INVALID_OPERATION;
    return -1;
}

int dm_helpers_dmub_set_config_sync(struct dc_context *ctx, const struct dc_link *link,
                                    struct set_config_cmd_payload *payload, enum set_config_status *operation_result)
{
    *operation_result = SET_CONFIG_UNKNOWN_ERROR;
    return -1;
}

bool dm_helpers_execute_fused_io(struct dc_context *ctx, struct dc_link *link, union dmub_rb_cmd *commands,
                                 uint8_t count, uint32_t timeout_us)
{
    return false;
}

/* dm_helpers_dp_write_dsc_enable: an SST sink decodes DSC itself; behind an MST hub the
 * decoder's AUX takes the write (dm_mst.c). */
bool dm_helpers_dp_write_dsc_enable(struct dc_context *ctx, const struct dc_stream_state *stream, bool enable)
{
    u8 value = enable ? 0x01 : 0x00;

    if (!stream || !dc_is_dp_signal(stream->signal))
        return false;

    if (stream->signal == SIGNAL_TYPE_DISPLAY_PORT_MST)
        return slate_dm_mst_write_dsc_enable(stream, enable);

    return dm_helpers_dp_write_dpcd(ctx, stream->link, DP_DSC_ENABLE, &value, 1);
}

bool dm_helpers_dp_write_hblank_reduction(struct dc_context *ctx, const struct dc_stream_state *stream)
{
    return false;
}

void dm_helpers_dp_update_branch_info(struct dc_context *ctx, const struct dc_link *link)
{
}

bool dm_helpers_dp_handle_test_pattern_request(struct dc_context *ctx, const struct dc_link *link,
                                               union link_test_pattern dpcd_test_pattern,
                                               union test_misc dpcd_test_params)
{
    return false;
}

void dm_helpers_init_panel_settings(struct dc_context *ctx, struct dc_panel_config *config, struct dc_sink *sink)
{
}

void dm_helpers_override_panel_settings(struct dc_context *ctx, struct dc_link *link)
{
}

bool dm_helpers_is_hdr_on(struct dc_context *ctx, struct dc_stream_state *stream)
{
    return false;
}

void dm_helpers_mst_enable_stream_features(const struct dc_stream_state *stream)
{
}

