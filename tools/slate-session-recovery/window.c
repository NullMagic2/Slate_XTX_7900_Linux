/* Module: session-recovery.window
 * Purpose: Keep one xdg-shell window connected across three GL resets.
 * Created: 2026-12-12
 * Runs inside run.sh's isolated GNOME session with reset-test.h.
 */
#define _GNU_SOURCE
#include "xdg-shell.h"
#include <assert.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

enum { W = 193, H = 121 };
static struct wl_compositor *compositor;
static struct wl_shm *shm;
static struct xdg_wm_base *wm;
static int configured, frames, releases;

static void ping(void *data, struct xdg_wm_base *base, uint32_t serial)
{
    xdg_wm_base_pong(base, serial);
}

static void announce(void *data, struct wl_registry *reg, uint32_t id,
                     const char *name, uint32_t version)
{
    static const struct xdg_wm_base_listener events = { .ping = ping };
    if (!strcmp(name, "wl_compositor"))
        compositor = wl_registry_bind(reg, id, &wl_compositor_interface, 1);
    if (!strcmp(name, "wl_shm"))
        shm = wl_registry_bind(reg, id, &wl_shm_interface, 1);
    if (!strcmp(name, "xdg_wm_base")) {
        wm = wl_registry_bind(reg, id, &xdg_wm_base_interface, 1);
        xdg_wm_base_add_listener(wm, &events, NULL);
    }
}

static void configure(void *data, struct xdg_surface *surface, uint32_t serial)
{
    xdg_surface_ack_configure(surface, serial);
    configured = 1;
}

static void size_changed(void *data, struct xdg_toplevel *top, int32_t w,
                         int32_t h, struct wl_array *states)
{
    /* The client uses a fixed size for exact pixel verification. */
}

static void frame_done(void *data, struct wl_callback *cb, uint32_t stamp)
{
    wl_callback_destroy(cb);
    frames++;
}

static void released(void *data, struct wl_buffer *buf)
{
    releases++;
}

int main(void)
{
    struct wl_display *d = wl_display_connect(NULL);
    assert(d);
    struct wl_registry *registry = wl_display_get_registry(d);
    const struct wl_registry_listener globals = { .global = announce };
    wl_registry_add_listener(registry, &globals, NULL);
    assert(wl_display_roundtrip(d) >= 0 && compositor && wm && shm);
    struct wl_surface *surface = wl_compositor_create_surface(compositor);
    struct xdg_surface *xdg = xdg_wm_base_get_xdg_surface(wm, surface);
    const struct xdg_surface_listener xdg_events = { .configure = configure };
    xdg_surface_add_listener(xdg, &xdg_events, NULL);
    struct xdg_toplevel *top = xdg_surface_get_toplevel(xdg);
    const struct xdg_toplevel_listener events = { .configure = size_changed };
    xdg_toplevel_add_listener(top, &events, NULL);
    xdg_toplevel_set_title(top, "Slate recovery test");
    wl_surface_commit(surface);
    while (!configured)
        assert(wl_display_dispatch(d) >= 0);

    int fd = memfd_create("test-window", MFD_CLOEXEC);
    size_t bytes = W * H * 4;
    assert(fd >= 0 && !ftruncate(fd, bytes));
    uint32_t *pixels = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    assert(pixels != MAP_FAILED);
    struct wl_shm_pool *pool = wl_shm_create_pool(shm, fd, bytes);
    close(fd);
    struct wl_buffer *buf = wl_shm_pool_create_buffer(pool, 0, W, H, W * 4, WL_SHM_FORMAT_ARGB8888);
    const struct wl_buffer_listener buffer_events = { .release = released };
    wl_buffer_add_listener(buf, &buffer_events, NULL);
    const struct wl_callback_listener callback = { .done = frame_done };
    int resets = 0;
    for (int n = 0; n < 100; n++) {
        if (n == 10 || n == 35 || n == 60 || n == 75) {
            assert(!access("/tmp/test-done", F_OK) || !resets);
            if (resets)
                assert(!unlink("/tmp/test-done"));
            int marker = open("/tmp/test-reset", O_CREAT | O_EXCL | O_WRONLY, 0600);
            assert(marker >= 0);
            close(marker);
            resets++;
        }
        for (int i = 0; i < W * H; i++)
            pixels[i] = 0xff000000u | ((i * 4567u + (n >= 80 ? n : 0)) & 0xffffffu);
        wl_surface_attach(surface, buf, 0, 0);
        wl_surface_damage(surface, 0, 0, W, H);
        wl_callback_add_listener(wl_surface_frame(surface), &callback, NULL);
        wl_surface_commit(surface);
        while (frames <= n || releases <= n)
            assert(wl_display_dispatch(d) >= 0);
    }
    char result[8] = {0};
    int marker = open("/tmp/test-done", O_RDONLY);
    assert(marker >= 0 && read(marker, result, 7) == 7 && !strcmp(result, "limited"));
    close(marker);
    assert(wl_display_roundtrip(d) >= 0);
    printf("PASS. One xdg-shell window, %d frame callbacks, %d releases.\n", frames, releases);
    wl_display_disconnect(d);
    return 0;
}
