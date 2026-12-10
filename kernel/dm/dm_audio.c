// SPDX-License-Identifier: MIT OR GPL-2.0-only
/*
 * Module: kernel.dm.dm_audio
 * Purpose: the HDMI and DP audio component: snd-hda-intel binds to it and reads each
 * audio pin's ELD; commits tell it which pins appeared or went away.
 * Created: 2026-12-09
 * Ported from: amdgpu_dm_audio.c (component get_eld, bind, unbind, init, fini,
 * eld_notify, commit_audio), Linux 7.4-rc6.
 * Architecture: DC programs the audio endpoints from each stream's audio_info
 * (dm_connector.c); this file only connects the HDA codec on the card's audio
 * function to those endpoints through the drm_audio_component interface.
 */

#include <linux/component.h>
#include <linux/mutex.h>

#include <drm/drm_atomic.h>
#include <drm/drm_audio_component.h>
#include <drm/drm_edid.h>
#ifdef SLATE_XTX_HAVE_DRM_ELD_H
#include <drm/drm_eld.h>
#endif

#include "dm.h"
#include "inc/core_types.h"

/* amdgpu_dm_audio_component_get_eld: the ELD of the connector driving pin port. */
static int slate_dm_audio_get_eld(struct device *kdev, int port, int pipe, bool *enabled, unsigned char *buffer,
                                  int max_bytes)
{
    struct slate_dm *dm = slate_dm_lookup_device(kdev);
    int bytes = 0;

    *enabled = false;

    if (!dm)
        return 0;

    mutex_lock(&dm->audio_lock);

    /* Connectors behind MST hubs carry audio too, so every connector is looked at. */
    if (dm->drm) {
        struct drm_connector_list_iter iter;
        struct drm_connector *base;

        drm_connector_list_iter_begin(dm->drm, &iter);
        drm_for_each_connector_iter(base, &iter) {
            struct slate_dm_connector *connector = to_slate_connector(base);

            if (connector->audio_inst != port)
                continue;

            *enabled = true;
#ifdef SLATE_XTX_HAVE_ELD_MUTEX
            mutex_lock(&base->eld_mutex);
#endif
            bytes = drm_eld_size(base->eld);
            memcpy(buffer, base->eld, min(max_bytes, bytes));
#ifdef SLATE_XTX_HAVE_ELD_MUTEX
            mutex_unlock(&base->eld_mutex);
#endif
            break;
        }
        drm_connector_list_iter_end(&iter);
    }

    mutex_unlock(&dm->audio_lock);
    return bytes;
}

static const struct drm_audio_component_ops slate_dm_audio_ops = {
    .get_eld = slate_dm_audio_get_eld,
};

static int slate_dm_audio_bind(struct device *kdev, struct device *hda_kdev, void *data)
{
    struct slate_dm *dm = slate_dm_lookup_device(kdev);
    struct drm_audio_component *component = data;

    if (!dm)
        return -ENODEV;

    component->ops = &slate_dm_audio_ops;
    component->dev = kdev;
    dm->audio_component = component;
    return 0;
}

static void slate_dm_audio_unbind(struct device *kdev, struct device *hda_kdev, void *data)
{
    struct slate_dm *dm = slate_dm_lookup_device(kdev);
    struct drm_audio_component *component = data;

    component->ops = NULL;
    component->dev = NULL;

    if (dm)
        dm->audio_component = NULL;
}

static const struct component_ops slate_dm_audio_bind_ops = {
    .bind = slate_dm_audio_bind,
    .unbind = slate_dm_audio_unbind,
};

int slate_dm_audio_init(struct slate_dm *dm)
{
    int error = component_add(&dm->pdev->dev, &slate_dm_audio_bind_ops);

    if (!error)
        dm->audio_registered = true;

    return error;
}

void slate_dm_audio_fini(struct slate_dm *dm)
{
    if (dm->audio_registered)
        component_del(&dm->pdev->dev, &slate_dm_audio_bind_ops);

    dm->audio_registered = false;
}

static void slate_dm_audio_notify(struct slate_dm *dm, int pin)
{
    struct drm_audio_component *component = dm->audio_component;

    if (pin >= 0 && component && component->audio_ops && component->audio_ops->pin_eld_notify)
        component->audio_ops->pin_eld_notify(component->audio_ops->audio_ptr, pin, -1);
}

/* amdgpu_dm_commit_audio: pins of connectors that lost or changed their CRTC go
 * first, then pins of streams this commit enabled, with DC's audio instance. */
void slate_dm_commit_audio(struct slate_dm *dm, struct drm_atomic_state *state)
{
    struct drm_connector_state *old_state, *new_state;
    struct drm_crtc_state *crtc_state;
    struct drm_connector *base;
    int index;
    int pin;

    for_each_oldnew_connector_in_state(state, base, old_state, new_state, index) {
        struct slate_dm_connector *connector = to_slate_connector(base);

        if (old_state->crtc == new_state->crtc) {
            crtc_state = new_state->crtc ? drm_atomic_get_new_crtc_state(state, new_state->crtc) : NULL;

            if (!crtc_state || !drm_atomic_crtc_needs_modeset(crtc_state))
                continue;
        }

        mutex_lock(&dm->audio_lock);
        pin = connector->audio_inst;
        connector->audio_inst = -1;
        mutex_unlock(&dm->audio_lock);
        slate_dm_audio_notify(dm, pin);
    }

    for_each_new_connector_in_state(state, base, new_state, index) {
        struct slate_dm_connector *connector = to_slate_connector(base);
        const struct dc_stream_status *status;
        struct slate_dm_crtc_state *dm_crtc_state;

        if (!new_state->crtc)
            continue;

        crtc_state = drm_atomic_get_new_crtc_state(state, new_state->crtc);
        if (!crtc_state || !drm_atomic_crtc_needs_modeset(crtc_state))
            continue;

        dm_crtc_state = to_slate_crtc_state(crtc_state);
        status = dm_crtc_state->stream ? dc_stream_get_status(dm_crtc_state->stream) : NULL;
        if (!status)
            continue;

        mutex_lock(&dm->audio_lock);
        pin = status->audio_inst;
        connector->audio_inst = pin;
        mutex_unlock(&dm->audio_lock);
        slate_dm_audio_notify(dm, pin);
    }
}
