#!/usr/bin/env bash
# Stand-alone user-space panel. No DKMS, privileged helpers or boot changes.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONDONTWRITEBYTECODE=1
export LC_ALL=C
cargo build --release --locked --offline
/usr/bin/python3 -m unittest -q test_backend test_projection
desktop-file-validate assets/*.desktop
out=$(realpath -m -- "${1:-target/packages}")
mkdir -p -- "$out"
root=$(mktemp -d)
trap 'rm -rf -- "$root"' EXIT
app=slate-display
id=io.github.NullMagic2.SlateDisplay
version=$(sed -n 's/^version = "\([0-9.]*\)"$/\1/p' Cargo.toml | head -1)
version=${version%.0}~ubuntu26.04-1
arch=$(dpkg --print-architecture)
doc="$root/usr/share/doc/$app"
mkdir -p "$root/DEBIAN" "$root/usr/bin" "$doc"
install -Dm755 "target/release/$app" "$root/usr/lib/$app/$app"
install -Dm644 backend.py "$root/usr/lib/$app/backend.py"
install -Dm644 projection.py "$root/usr/lib/$app/projection.py"
install -Dm755 shortcut.py "$root/usr/lib/$app/shortcut.py"
ln -s "../lib/$app/shortcut.py" "$root/usr/bin/slate-display-shortcut"
ln -s "../lib/$app/$app" "$root/usr/bin/$app"
install -Dm644 "assets/$id.desktop" "$root/usr/share/applications/$id.desktop"
install -Dm644 "assets/$id.svg" "$root/usr/share/icons/hicolor/scalable/apps/$id.svg"
install -m644 README.md "$doc/"
tar -cJf "$doc/source.tar.xz" .cargo/config.toml src assets Cargo.toml Cargo.lock backend.py projection.py shortcut.py test_backend.py test_projection.py README.md build-deb.sh local-install.sh
{
    echo "Slate Display © 2026 Slate XTX 7900 contributors"
    echo "Licensed under GPL-2.0-only. See /usr/share/common-licenses/GPL-2."
    echo "Buildable panel source included in source.tar.xz. Uses HexTk from libhextk-dev."
    echo "HexTk uses LGPL-2.0-or-later. See /usr/share/common-licenses/LGPL-2."
    cat /usr/share/doc/libhextk-dev/copyright
    echo "Flag icons from flag-icons, used by Keyway and Impress"
    cat assets/flags/LICENSE
} > "$doc/copyright"
(
    cd /usr/share/hextk/rust-vendor
    tar -cJf "$doc/dependency-licenses.tar.xz" -- */LICENSE* */COPYING*
)
cat > "$root/DEBIAN/control" <<CONTROL
Package: $app
Version: $version
Architecture: $arch
Section: utils
Priority: optional
Maintainer: Slate XTX 7900 contributors <slate-xtx-7900@example.invalid>
Depends: libc6, libgcc-s1, python3, python3-gi, gir1.2-glib-2.0, fonts-dejavu-core
Recommends: gnome-shell, xwayland
Installed-Size: $(du -sk "$root/usr" | cut -f1)
Description: Slate display color controls for GNOME
 Preview tone, channel balance and custom profiles with a native HexTk panel.
 Apply temporary adjustments with confirmation through the active GNOME session.
CONTROL
(cd "$root" && find usr -type f -print0 | sort -z | xargs -0 md5sum > DEBIAN/md5sums)
chmod 755 "$root" "$root/DEBIAN"
dpkg-deb --root-owner-group -Zxz --build "$root" "$out/${app}_${version}_${arch}.deb"
(cd "$out" && sha256sum "${app}_${version}_${arch}.deb" > SHA256SUMS)
