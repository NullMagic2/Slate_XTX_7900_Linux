#!/bin/bash
# Build and exercise private userspace, without binding a GPU or desktop socket.
set -euo pipefail
cd -- "$(dirname -- "$0")"
dir=$(mktemp -d)
trap 'rm -f "$dir"/{observe.so,probe,xdg-shell.h,xdg-shell.c}; rmdir "$dir"' EXIT
cc -Wall -Wextra -Werror -O2 -fPIC -shared observe.c -o "$dir/observe.so" $(pkg-config --cflags --libs epoxy) -ldl
sandbox=(bwrap --die-with-parent --new-session --unshare-pid --unshare-net --unshare-ipc
    --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --symlink usr/bin /bin
    --ro-bind /etc /etc --ro-bind "$dir" /lab --dev /dev --tmpfs /dev/shm --tmpfs /tmp --proc /proc
    --clearenv --setenv PATH /usr/bin:/bin --setenv LIBGL_ALWAYS_SOFTWARE 1 --setenv GALLIUM_DRIVER llvmpipe
    --setenv MESA_SHADER_CACHE_DISABLE true --setenv HOME /tmp --setenv XDG_RUNTIME_DIR /tmp/runtime
    --setenv LANG C.UTF-8 --setenv GSETTINGS_BACKEND memory --chdir /tmp)
case "${1:-}" in
    shell|mutter)
        xml=/usr/share/wayland-protocols/stable/xdg-shell/xdg-shell.xml
        wayland-scanner client-header "$xml" "$dir/xdg-shell.h"
        wayland-scanner private-code "$xml" "$dir/xdg-shell.c"
        cc -O2 -Wall -Werror -I"$dir" window.c "$dir/xdg-shell.c" -o "$dir/probe" $(pkg-config --cflags --libs wayland-client)
        lib=/usr/lib/x86_64-linux-gnu/mutter-18/libmutter-cogl-18.so.0
        if [[ $1 = mutter ]]; then
            tree=$(realpath "${3:?pass Mutter build tree}")
            for file in src/mutter src/libmutter-18.so.0 src/compositor/plugins/libdefault.so \
                        clutter/clutter/libmutter-clutter-18.so.0 mtk/mtk/libmutter-mtk-18.so.0; do
                sandbox+=(--ro-bind "$(realpath "$tree/$file")" "/opt/test/${file##*/}")
            done
            sandbox+=(--setenv LD_LIBRARY_PATH /opt/test:/usr/lib/x86_64-linux-gnu/mutter-18)
        fi
        timeout -k 3 30 "${sandbox[@]}" --ro-bind "$(realpath "${2:?pass test Cogl library}")" "$(realpath "$lib")" bash -ec '
            mkdir -m 700 "$XDG_RUNTIME_DIR"
            test ! -e /dev/dri
            ulimit -c 0
            exec dbus-run-session -- bash -ec "$1"
        ' -- '
            export WAYLAND_DISPLAY=private-test
            export DBUS_SYSTEM_BUS_ADDRESS="$DBUS_SESSION_BUS_ADDRESS"
            command=(gnome-shell --no-x11)
            if test -x /opt/test/mutter; then
                command=(/opt/test/mutter --mutter-plugin=/opt/test/libdefault.so)
            fi
            MUTTER_SLATE_RECOVERY=1 LD_PRELOAD=/lab/observe.so "${command[@]}" --headless --virtual-monitor=800x600 --wayland-display=private-test &
            pid=$!
            trap "kill $pid 2>/dev/null || true" EXIT
            for i in {1..200}; do
                if test -S "$XDG_RUNTIME_DIR/private-test"; then
                    /lab/probe
                    kill -0 "$pid"
                    echo "PASS. Same compositor process alive."
                    exit 0
                fi
                kill -0 "$pid"
                sleep 0.1
            done
            exit 1
        '
        ;;
    observe)
        timeout -k 3 20 "${sandbox[@]}" bash -ec '
            mkdir -m 700 "$XDG_RUNTIME_DIR"
            test ! -e /dev/dri
            ulimit -c 0
            exec dbus-run-session -- bash -ec "$1"
        ' -- '
            LD_PRELOAD=/lab/observe.so gnome-shell --headless --virtual-monitor=800x600 --no-x11 --wayland-display=private-test &
            pid=$!
            trap "kill $pid 2>/dev/null || true" EXIT
            for i in {1..100}; do
                if test -S "$XDG_RUNTIME_DIR/private-test"; then
                    echo "OBSERVED private Wayland socket is ready"
                    exit 0
                fi
                kill -0 "$pid" || exit 1
                sleep 0.1
            done
            exit 1
        '
        ;;
    probe)
        cc -O2 -Wall -Wextra -Werror probe.c -o "$dir/probe" $(pkg-config --cflags --libs wayland-client wayland-server epoxy)
        timeout -k 2 30 "${sandbox[@]}" /lab/probe
        ;;
    *) echo "Usage: $0 observe|probe|shell|mutter [test-library] [Mutter-build]"; exit 2;;
esac
