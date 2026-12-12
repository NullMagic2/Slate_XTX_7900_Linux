<!--
Module: session-recovery.mutter
Purpose: Build and validate optional compositor support for Slate recovery.
Created: 2026-12-12
Architecture: Companion source for Mutter 50.1. No GNOME files are installed by DKMS.
-->

# Keeping a Wayland session alive on the XTX

The kernel driver owns queues, fences and GPU address spaces. When recovery loses VRAM, it keeps the AMDGPU reset-in-progress flag set through page-table restoration and invalidates old submissions. A new renderer needs a fresh graphics context and fresh GPU resources.

The companion [Mutter 50.1 patch](mutter-50.1-recovery.patch) opts into EGL reset notification on desktop OpenGL when the compositor starts with `MUTTER_SLATE_RECOVERY=1`. It uses Mesa's existing AMD reset reporting. If EGL refuses the attributes at startup, it retries ordinary context creation. The environment variable alone has no effect on an unmodified Mutter.

At the existing after-paint reset check, Cogl replaces the EGL context without sharing the old namespace. It rebuilds buffers, textures, samplers, vertex array and framebuffer state. Pipelines recompile on demand. Mutter's video-memory-purged signals invalidate effects and request a redraw. Wayland objects remain alive. The patch also invalidates buffer age and reimports cached DMA-BUF and EGL images on the next client attachment.

The renderer keeps up to 128 MiB of CPU upload copies per enabled context. This consumes RAM and CPU bandwidth. GPU-only textures use blank placeholders until repainted. Mapped writes, GPU-side copies and applications' private graphics state are outside this backup. Three rapid replacements are allowed. After that the renderer declines more attempts until there has been a ten-second quiet period. A real fourth failure can still leave a session unusable.

## Private test on Ubuntu 26.04 amd64

Use [the Mutter 50.1 archive](https://download.gnome.org/sources/mutter/50/mutter-50.1.tar.xz). Run from this directory with the archive in the same directory. Build paths below have no whitespace. Use a C toolchain, pkg-config, GLib build tools, the development headers for Graphene, Sysprof capture, Cairo, pixman, GL, GLES, EGL, epoxy and Wayland, plus wayland-protocols, bubblewrap, dbus-run-session and GNOME Shell with Mutter ABI 18.

```sh
set -e
echo '9344502ce473f788795f26b45f8b8ff53c0a36b867470d705a11a3ee0911021e  mutter-50.1.tar.xz' | sha256sum -c
work=$(mktemp -d)
tar xf mutter-50.1.tar.xz -C "$work"
patch --fuzz=0 -p1 -d "$work/mutter-50.1" < mutter-50.1-recovery.patch
SLATE_TEST_BUILD=1 bash build-cogl.sh "$work/mutter-50.1" "$work/out"
testlib="$work/out/test-libmutter-cogl-18.so.0"
bash run.sh shell "$testlib"
```

The shell test uses the system GNOME Shell with a private Cogl library. To exercise the patched Wayland code as well, use Meson, Ninja and the native Mutter build dependencies. With the variables above still set, build the standalone compositor and its default plugin.

```sh
meson setup "$work/full" "$work/mutter-50.1" --wrap-mode=nodownload \
    -Dprefix=/usr -Dtests=disabled -Dprofiler=false -Dxwayland=false \
    -Dstartup_notification=false -Dintrospection=false -Ddevkit=disabled \
    -Dbash_completion=false -Dlibgnome_desktop=false -Dlibwacom=false \
    -Dremote_desktop=false -Dsound_player=false -Dbuildtype=plain
ninja -C "$work/full" src/mutter src/compositor/plugins/libdefault.so
bash run.sh mutter "$testlib" "$work/full"
```

The runner uses a private D-Bus and Wayland socket, a virtual monitor and llvmpipe. It has no DRM device. The test library adds synthetic reset reports at the GL status check. Keep it confined to the runner. The source patch and the ordinary library contain no test trigger. The fourth synthetic report deliberately exercises the retry limit and produces a warning.

## What this validates

On December 12, 2026, both private sessions replaced the GL context three times. Each retained its process, xdg-shell client and surface through 100 frame callbacks and 100 buffer releases. On every replacement the test checked all 23,353 pixels of a shared-memory window texture in the new GL namespace. Both declined the fourth rapid replacement. The software driver remained functional during the test.

This is experimental. It has not been tested against a physical XTX reset, an actual Mesa context loss, a DMA-BUF client or HDMI scanout. A lost display surface, failed allocation, early fatal error, device disappearance or an application losing its only VRAM copy can still interrupt the desktop. A successful texture check does not certify the final composed display. Keep the stock GNOME libraries in place pending that validation.
