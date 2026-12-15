#!/bin/bash
set -eu
cd "$(dirname "$0")"
dest=${1:?package root}
mkdir -p "$dest/usr/lib/"{x86_64,i386}-linux-gnu
common=(-std=c11 -O2 -fPIC -shared -Wall -Wextra -Werror -Wl,-z,relro,-z,now,-z,defs -Wl,-soname,libVkLayer_SLATE_route.so)
cc "${common[@]}" slate_vk.c -pthread -o "$dest/usr/lib/x86_64-linux-gnu/libVkLayer_SLATE_route.so"
# A 32-bit Vulkan process needs a 32-bit layer even on an amd64 desktop.
cc -m32 "${common[@]}" -nostdlib ${SLATE_I386_CFLAGS:-} slate_vk.c /usr/lib32/libc.so.6 \
   -o "$dest/usr/lib/i386-linux-gnu/libVkLayer_SLATE_route.so"
install -Dm644 VkLayer_SLATE_route.json "$dest/usr/share/vulkan/implicit_layer.d/VkLayer_SLATE_route.json"
