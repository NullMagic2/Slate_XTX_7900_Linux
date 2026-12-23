#!/usr/bin/env bash
# Optional install for the logged-in desktop account only.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
app="$HOME/.local/lib/slate-display"
share="${XDG_DATA_HOME:-$HOME/.local/share}"
id=io.github.NullMagic2.SlateDisplay
cargo build --release --offline --locked
install -Dm755 target/release/slate-display "$app/slate-display"
install -m644 backend.py icc.py projection.py routing.py wlr.py "$app/"
install -m755 shortcut.py "$app/"
install -Dm644 "assets/slate-display.png" "$share/icons/hicolor/512x512/apps/$id.png"
mkdir -p "$share/applications"
desktop="$share/applications/$id.desktop"
desktop-file-install --dir="$share/applications" --set-key=Exec --set-value="\"$app/slate-display\"" "assets/$id.desktop"
desktop-file-validate "$desktop"
"$app/shortcut.py" enable
"$app/shortcut.py" status
