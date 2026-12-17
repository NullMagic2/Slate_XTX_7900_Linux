#!/bin/bash
set -eu
cd "$(dirname "$0")"
dest=${1:?package root}
mkdir -p "$dest/usr/lib/"{x86_64,i386}-linux-gnu
common=(-std=c11 -O2 -fPIC -shared -Wall -Wextra -Werror -Wl,-z,relro,-z,now,-z,defs -Wl,-soname,libVkLayer_SLATE_route.so)
cc "${common[@]}" slate_vk.c -pthread -o "$dest/usr/lib/x86_64-linux-gnu/libVkLayer_SLATE_route.so"
# A 32-bit Vulkan process needs a 32-bit layer even on an amd64 desktop.
i386_flags=()
if [[ -n "${SLATE_I386_CFLAGS:-}" ]]; then
    read -r -a i386_flags <<< "$SLATE_I386_CFLAGS"
elif [[ ! -f /usr/include/i386-linux-gnu/bits/libc-header-start.h && ! -f /usr/include/x86_64-linux-gnu/gnu/stubs-32.h ]]; then
    i386_shim=$(mktemp -d)
    trap 'rm -rf -- "$i386_shim"' EXIT
    mkdir -p "$i386_shim/gnu"
    : > "$i386_shim/gnu/stubs-32.h"
    i386_flags=("-I$i386_shim" -I/usr/include/x86_64-linux-gnu)
fi
cc -m32 "${common[@]}" -nostdlib "${i386_flags[@]}" slate_vk.c /usr/lib32/libc.so.6 \
   -o "$dest/usr/lib/i386-linux-gnu/libVkLayer_SLATE_route.so"
install -Dm644 VkLayer_SLATE_route.json "$dest/usr/share/vulkan/implicit_layer.d/VkLayer_SLATE_route.json"
