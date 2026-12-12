# Slate Display

A HexTk color panel for the GNOME desktop. The panel uses the active session's Mutter display service, so it works independently of the Slate kernel package and needs no root access to adjust a monitor. It uses software rendering for the preview and an X11 window through Xwayland on GNOME Wayland. Installing it leaves the GPU driver, boot menu and login unchanged.

## Switch displays with Super+P

Use **Project** in the panel, or open the separate picker with `slate-display --project`. For a package installation, run `slate-display-shortcut enable` as your desktop user. This assigns Super+P to the Slate picker and preserves the hardware display key. Use `slate-display-shortcut disable` to give the shortcut back to GNOME before uninstalling.

- Press Super+P again or use the arrow keys to move between available modes. Press Enter to preview, then select **Keep changes** within 15 seconds. Escape cancels.
- With two screens, choose either screen alone, Duplicate (mirror) or Extend. Duplicate uses a common resolution. Extend places monitors side by side and takes rotation and scaling into account. Additional connected monitors appear on further pages. Numbers follow connector order, with the built-in panel first when present.
- GNOME checks each proposed layout before applying it for the current session. No monitor layout is written at login. If another display is attached or removed during a preview, GNOME's new topology takes precedence.
- The panel listens for monitor changes. **Detect** also refreshes the available outputs. A single connected monitor leaves multi-display modes unavailable.

Use the sun or moon button for the light or dark palette. The flag opens English, Ελληνικά, Español, Português (Brasil) and Português (Portugal). The panel saves these choices under `~/.config/slate-display/appearance.json` or the equivalent XDG folder. HexTk draws text at the desktop's pixel density and uses additional sampling at glyph edges.

## Adjust a display

1. Select a connected SDR monitor. Move a slider or choose Natural, Warm evening, Cool daylight or Cinema. Use the landscape and the gray steps to check warmth, shadow detail and highlights.
2. Choose **Compare** and drag the divider to compare the preview with the current settings. Brightness changes the image through the display color curve. The monitor's physical backlight and power controls stay unchanged.
3. Save a named profile if you want to reuse the six slider values. Profiles live in `$XDG_CONFIG_HOME/slate-display/profiles.json`, usually `~/.config/slate-display/profiles.json`. They are panel presets. GNOME continues to manage ICC profiles.
4. Choose **Apply changes** to try the adjustment on the selected desktop output. Confirm within 15 seconds or let it revert. Reset to defaults followed by Apply and confirmation restores the original calibration for that output if the active curve still matches the panel's last change.

Adjustments are scoped to the current graphical session. GNOME can replace them when Night Light, display profiles or monitor configuration changes. The panel never automatically reapplies settings at login. If the display is disconnected, switched to HDR or changed by another color manager, the panel avoids overwriting the new state.

## Build and test

Use the locally installed `libhextk-dev` 0.5.0 Rust SDK, Cargo with Rust 1.85 or newer, Python 3, PyGObject and the GLib introspection data. The Cargo configuration uses the distribution's offline HexTk source directory. Run from this folder.

```bash
cargo test --release --locked --offline
/usr/bin/python3 -m unittest -v test_backend test_projection
cargo run --release --locked --offline
```

For a standalone Ubuntu package, install the build tools `desktop-file-utils`, `dpkg-dev` and `xz-utils` and run `bash build-deb.sh`. The result and SHA-256 checksum go to `target/packages/`. The application launcher is **Slate Display** and the command is `slate-display`.

## How adjustments work

The Rust interface draws with HexTk and passes adjustment requests to a user-session Python helper. It queries Mutter for the current output, controller and gamma table. Each control is evaluated against that original table so repeated adjustments do not accumulate. The helper checks the table after writing and again before confirmation. It owns an independent timeout and attempts rollback on loss of the UI connection. This protects against a blocked window while the helper and compositor remain available. No changes are made during preview inside the panel.

On the ASUS PA279, GNOME reports 4,096 points per channel over HDMI. The helper uses the actual table size of each output. HDR, cloned outputs sharing one controller, and outputs without editable tables are unavailable for adjustment.
