#!/usr/bin/env bash
# The Slate driver owns the panel, desktop entry and helper files.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ ${1:-} != --stage ]]; then
    # Preserve the old build entry point, now producing the unified package.
    exec bash "${SLATE_PROJECT_ROOT:-../..}/packaging/build-deb.sh" "$@"
fi
root=$(realpath -- "${2:?missing package staging directory}")
[[ -d "$root/DEBIAN" && -d "$root/usr/src" ]] || { echo 'Expected the driver package staging tree' >&2; exit 2; }
# Release builds can use an extracted libhextk-dev package without installing it.
sdk=${HEXTK_SDK_ROOT:-}
vendor="$sdk/usr/share/hextk/rust-vendor"
[[ -d "$vendor" ]] && compgen -G "$vendor/hex-toolkit*" >/dev/null || { echo "Missing libhextk-dev in $vendor" >&2; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 LC_ALL=C
target_dir=${CARGO_TARGET_DIR:-target}
prebuilt="$sdk/usr/lib/x86_64-linux-gnu/hextk"
if [[ -f "$prebuilt/libhex_toolkit.rlib" ]] && rustc -vV | cmp -s - "$prebuilt/rustc.txt"; then
    mkdir -p "$target_dir/release"
    link=(--edition=2024 --extern "hex_toolkit=$prebuilt/libhex_toolkit.rlib" -L "dependency=$prebuilt/deps")
    rustc "${link[@]}" -C opt-level=2 -C strip=symbols src/main.rs -o "$target_dir/release/slate-display"
    rustc "${link[@]}" --test src/main.rs -o "$target_dir/release/slate-display-tests"
    "$target_dir/release/slate-display-tests"
else
    for action in build test; do
        cargo --config "source.hextk.directory=\"$vendor\"" "$action" --release --locked --offline --target-dir "$target_dir"
    done
fi
/usr/bin/python3 -m unittest -q test_backend test_projection test_routing test_wlr
desktop-file-validate assets/*.desktop
app=slate-display
id=io.github.NullMagic2.SlateDisplay
doc="$root/usr/share/doc/$app"
mkdir -p "$root/usr/bin" "$doc"
install -Dm755 "$target_dir/release/$app" "$root/usr/lib/$app/$app"
install -Dm644 icc.py "$root/usr/lib/$app/icc.py"
install -Dm644 backend.py "$root/usr/lib/$app/backend.py"
install -Dm644 projection.py "$root/usr/lib/$app/projection.py"
install -Dm644 routing.py "$root/usr/lib/$app/routing.py"
install -Dm644 wlr.py "$root/usr/lib/$app/wlr.py"
install -Dm755 shortcut.py "$root/usr/lib/$app/shortcut.py"
ln -s "../lib/$app/shortcut.py" "$root/usr/bin/slate-display-shortcut"
ln -s "../lib/$app/$app" "$root/usr/bin/$app"
install -Dm644 "assets/$id.desktop" "$root/usr/share/applications/$id.desktop"
install -Dm644 "assets/slate-display.png" "$root/usr/share/icons/hicolor/512x512/apps/$id.png"
install -m644 README.md "$doc/"
tar -cJf "$doc/source.tar.xz" .cargo/config.toml src assets Cargo.toml Cargo.lock backend.py icc.py projection.py shortcut.py wlr.py test_backend.py test_projection.py routing.py test_routing.py test_wlr.py README.md build-deb.sh local-install.sh
{
    echo "Slate Display © 2026 Slate XTX 7900 contributors"
    echo "Licensed under GPL-2.0-only. See /usr/share/common-licenses/GPL-2."
    echo "Buildable panel source included in source.tar.xz. Uses HexTk from libhextk-dev."
    echo "HexTk uses LGPL-2.0-or-later. See /usr/share/common-licenses/LGPL-2."
    cat "$sdk/usr/share/doc/libhextk-dev/copyright"
    echo "Flag icons from flag-icons, used by Keyway and Impress"
    cat assets/flags/LICENSE
} > "$doc/copyright"
(
    cd "$vendor"
    tar -cJf "$doc/dependency-licenses.tar.xz" -- */LICENSE* */COPYING*
)
