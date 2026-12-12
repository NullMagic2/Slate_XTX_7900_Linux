#!/usr/bin/env bash
# Optional install for the logged-in desktop account only.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
app="$HOME/.local/lib/slate-display"
share="${XDG_DATA_HOME:-$HOME/.local/share}"
id=io.github.NullMagic2.SlateDisplay
[[ -x target/release/slate-display ]] || cargo build --release --offline --locked
install -Dm755 target/release/slate-display "$app/slate-display"
install -m644 backend.py projection.py "$app/"
install -m755 shortcut.py "$app/"
install -Dm644 "assets/$id.svg" "$share/icons/hicolor/scalable/apps/$id.svg"
mkdir -p "$share/applications"
desktop="$share/applications/$id.desktop"
desktop-file-install --dir="$share/applications" --set-key=Exec --set-value="\"$app/slate-display\"" "assets/$id.desktop"
desktop-file-validate "$desktop"
"$app/shortcut.py" enable
"$app/shortcut.py" status
