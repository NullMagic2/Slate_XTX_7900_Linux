#!/usr/bin/env bash
# Module: packaging.build_deb
# Purpose: Build the slate-xtx-7900 Ubuntu 26.04 .deb (DKMS source, tools, udev and modprobe files).
# Created: 2026-12-10
# Architecture: Stages a package root with dpkg-deb only (no debhelper): the module
# source goes to /usr/src/slate-xtx-7900-VERSION for DKMS, built objects excluded.
# Usage: packaging/build-deb.sh [OUTPUT_DIR]  (default: build/deb)

set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
version=$(sed -n 's/^version = "\(.*\)"$/\1/p' Cargo.toml | head -n 1)
deb_version="$version~ubuntu26.04"
out=$(realpath -m -- "${1:-build/deb}")
root="$out/root"
name=slate-xtx-7900
source_dir="$root/usr/src/$name-$version"

rm -rf -- "$root"
mkdir -p "$source_dir" "$root/DEBIAN"

# Module source: everything Kbuild and cargo need, nothing they produced.
cp -p Cargo.toml Cargo.lock "$source_dir/"
cp -a src "$source_dir/src"
tar -C . -cf - \
    --exclude='kernel/rust/target' --exclude='*.o' --exclude='*.ko' --exclude='*.mod' \
    --exclude='*.mod.c' --exclude='.*.cmd' --exclude='modules.order' --exclude='Module.symvers' \
    --exclude='kernel_api.h' --exclude='core_fingerprint.h' --exclude='__pycache__' kernel |
    tar -C "$source_dir" -xf -
install -m 0755 packaging/dkms-build.sh "$source_dir/dkms-build.sh"
sed "s/@VERSION@/$version/" packaging/dkms.conf > "$source_dir/dkms.conf"

install -D -m 0755 packaging/slate-xtx-bind.sh "$root/usr/sbin/slate-xtx-bind"
install -D -m 0755 tools/slate-xtx-rocm/slate-xtx-rocm "$root/usr/bin/slate-xtx-rocm"
install -D -m 0755 tools/slate-xtx-ctl/slate_xtx_ctl.py "$root/usr/bin/slate-xtx-ctl"
install -D -m 0644 packaging/70-slate-xtx-kfd.rules "$root/usr/lib/udev/rules.d/70-slate-xtx-kfd.rules"
install -D -m 0644 packaging/slate-xtx-7900.modprobe.conf "$root/etc/modprobe.d/slate-xtx-7900.conf"
install -D -m 0644 kernel/uapi/drm/slate_xtx_drm.h "$root/usr/include/slate-xtx-7900/slate_xtx_drm.h"
doc="$root/usr/share/doc/$name"
install -D -m 0644 packaging/debian/README.Debian "$doc/README.Debian"
install -D -m 0644 packaging/debian/copyright "$doc/copyright"
printf '%s (%s) resolute; urgency=medium\n\n  * First Ubuntu 26.04 DKMS package.\n\n -- Slate XTX 7900 contributors <slate-xtx-7900@example.invalid>  %s\n' \
    "$name" "$deb_version" "$(LC_ALL=C date -R)" | gzip -9n > "$doc/changelog.Debian.gz"

for script in postinst prerm postrm; do
    sed "s/@VERSION@/$version/g" "packaging/debian/$script" > "$root/DEBIAN/$script"
    chmod 0755 "$root/DEBIAN/$script"
done
install -m 0644 packaging/debian/conffiles "$root/DEBIAN/conffiles"
size=$(du -sk --exclude=DEBIAN "$root" | cut -f1)
sed -e "s/@DEBVERSION@/$deb_version/" -e "s/@SIZE@/$size/" packaging/debian/control.in > "$root/DEBIAN/control"
(cd "$root" && find . -path ./DEBIAN -prune -o -type f -printf '%P\0' | LC_ALL=C sort -z | xargs -0 md5sum) > "$root/DEBIAN/md5sums"

find "$root" -type d -exec chmod 0755 {} +
deb="$out/${name}_${deb_version}_amd64.deb"
dpkg-deb --root-owner-group -Zxz --build "$root" "$deb"
echo "Built $deb"
