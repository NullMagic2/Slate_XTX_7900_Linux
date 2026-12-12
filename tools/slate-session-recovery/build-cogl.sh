#!/bin/bash
# Module: session-recovery.build-cogl
# Purpose: Compile Mutter 50.1's Cogl library for an isolated ABI 18 test.
# Created: 2026-12-12
# The private library links the host's Mtk. Nothing is installed.
set -euo pipefail
here=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
src=$(realpath "$1")
out=$(realpath -m "$2")
if [[ "$src$out" == *[[:space:]]* ]]; then
    echo "Use a temporary source and build path without whitespace." >&2
    exit 1
fi
mkdir -p "$out"/{cogl,objects}
cd "$src"
cat >"$out/config.h" <<'CONFIG'
#define HAVE_GL 1
#define HAVE_PROFILER 1
#define HAVE_EGL 1
#define HAVE_GLES2 1
#define HAVE_XWAYLAND 1
#define HAVE_NATIVE_BACKEND 1
#define GETTEXT_PACKAGE "mutter"
#define PACKAGE_VERSION "50.1"
#define COGL_GL_LIBNAME "libGL.so.1"
#define COGL_GLES2_LIBNAME "libGLESv2.so.2"
CONFIG
for ext in h c; do
    glib-mkenums --template "cogl/cogl/cogl-enum-types.$ext.in" cogl/cogl/{cogl-buffer,cogl-pixel-format,cogl-types}.h > "$out/cogl/cogl-enum-types.$ext"
done
packages=(sysprof-capture-4 glib-2.0 gio-2.0 gobject-2.0 gmodule-no-export-2.0 cairo pixman-1 wayland-server egl gl glesv2)
lib=/usr/lib/x86_64-linux-gnu/mutter-18
export out src
export CFLAGS="-fPIC -O1 -g -fvisibility=hidden -DCOGL_COMPILATION -I$out -I$src -I$src/mtk -I$src/cogl -I$src/cogl/cogl $(pkg-config --cflags "${packages[@]}")"
if [[ -n ${GRAPHENE_ROOT:-} ]]; then
    CFLAGS+=" -I$GRAPHENE_ROOT/usr/include/graphene-1.0 -I$GRAPHENE_ROOT/usr/lib/x86_64-linux-gnu/graphene-1.0/include"
else
    CFLAGS+=" $(pkg-config --cflags graphene-1.0)"
fi
printf '%s\0' cogl/cogl/*.c cogl/cogl/{winsys,deprecated,driver/{nop,gl,gl/gl3,gl/gles2}}/*.c "$out/cogl/cogl-enum-types.c" |
    xargs -0 -n1 -P6 bash -ec 'cc $CFLAGS -c "$1" -o "$out/objects/$(basename "$1").o"' _
name=libmutter-cogl-18.so.0
cc -shared -Wl,-soname,"$name" -Wl,-z,defs -o "$out/$name" "$out"/objects/*.o -L"$lib" -l:libmutter-mtk-18.so.0 -l:libgraphene-1.0.so.0 -lm $(pkg-config --libs "${packages[@]}")
if [[ ${SLATE_TEST_BUILD:-0} = 1 ]]; then
    # Only the disposable test library contains a synthetic reset trigger.
    sed -e '/GE_RET (status, driver, glGetGraphicsResetStatus ());/a\  status = test_reset_status (driver, status);' \
        -e '/^static CoglGraphicsResetStatus$/i #include "reset-test.h"' \
        -e '/^          if (_cogl_recover_gl (ctx))$/s/if (_cogl_recover_gl (ctx))/if (test_rebuild (ctx))/' \
        cogl/cogl/driver/gl/cogl-driver-gl.c > "$out/test-driver.c"
    cc $CFLAGS -I"$here" -c "$out/test-driver.c" -o "$out/objects/cogl-driver-gl.c.o"
    cc -shared -Wl,-soname,"$name" -Wl,-z,defs -o "$out/test-$name" "$out"/objects/*.o -L"$lib" -l:libmutter-mtk-18.so.0 -l:libgraphene-1.0.so.0 -lm $(pkg-config --libs "${packages[@]}")
fi
