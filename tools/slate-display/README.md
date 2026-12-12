# Slate Display

Slate Display is the HexTk control panel included in the Slate XTX 7900 driver package. The panel uses the active session's Mutter display service, so it works independently of the Slate kernel package and needs no root access to adjust a monitor. It uses software rendering for the preview and an X11 window through Xwayland on GNOME Wayland. Opening the panel leaves the boot menu and login settings unchanged.

## Switch displays with Super+P

Use **Project** in the panel, or open the separate picker with `slate-display --project`. For a package installation, run `slate-display-shortcut enable` as your desktop user. This assigns Super+P to the Slate picker and preserves the hardware display key. Use `slate-display-shortcut disable` to give the shortcut back to GNOME before uninstalling.

- Press Super+P again or use the arrow keys to move between available modes. Press Enter to preview, then select **Keep changes** within 30 seconds. Escape cancels.
- With two screens, choose either screen alone, Duplicate (mirror) or Extend. Duplicate uses a common resolution. Extend places monitors side by side and takes rotation and scaling into account. Additional connected monitors appear on further pages. Numbers follow connector order, with the built-in panel first when present.
- GNOME checks each proposed layout before applying it for the current session. No monitor layout is written at login. If another display is attached or removed during a preview, GNOME's new topology takes precedence.
- When you switch the color adjustment target, confirm the monitor within 30 seconds or the panel reselects the previous monitor. This selector never disables an output. Use **Project** to change which outputs are active.
- The panel listens for monitor changes. **Detect** also refreshes the available outputs. A single connected monitor leaves multi-display modes unavailable.

Use the sun or moon button for the light or dark palette. The flag opens English, Ελληνικά, Español, Português (Brasil) and Português (Portugal). The panel saves these choices under `~/.config/slate-display/appearance.json` or the equivalent XDG folder. HexTk draws text at the desktop's pixel density and uses additional sampling at glyph edges.

## Adjust a display

1. Select an SDR monitor. Slider changes and presets update its desktop color curves live. Brightness is digital. The monitor’s physical backlight stays unchanged.
2. Use **Compare** for a split view of the sample image. Save a named preset to reuse the six slider values. Presets live in the configuration directory in `profiles.json`.
3. Choose a monitor ICC profile to assign it through colord. The panel checks the connector and EDID. GNOME and color-managed applications control how they use that assignment. Unmanaged applications may show only calibration changes.
4. **Apply** keeps the current adjustment. Closing the panel or switching displays rolls back an unconfirmed edit when the monitor is still accessible. **Reset to defaults** immediately restores neutral sliders and selects the monitor’s EDID profile when available.

Slider adjustments last for the current graphical session. The panel leaves login settings alone. Night Light, HDR or a monitor configuration change can replace the curves. Confirmed ICC assignments are managed by colord and can persist across logins.

## Build and test

Use the locally installed `libhextk-dev` 0.5.0 Rust SDK, Cargo with Rust 1.85 or newer, Python 3, PyGObject and the GLib introspection data. The Cargo configuration uses the distribution's offline HexTk source directory. Run from this folder.

```bash
cargo test --release --locked --offline
/usr/bin/python3 -m unittest -v test_backend test_projection
cargo run --release --locked --offline
```

To build the combined package from the full driver checkout, install `desktop-file-utils`, `dpkg-dev` and `xz-utils` alongside the build dependencies above. Run `bash packaging/build-deb.sh` from the repository root. The Ubuntu package and checksum go to `build/deb/`. The old panel build entry point also builds this package. The HexTk SDK is needed only at build time. The application launcher is **Slate Display** and the command is `slate-display`.

## How adjustments work

The Rust interface draws with HexTk and passes adjustment requests to a user-session Python helper. It queries Mutter for the current output, controller and gamma table. Each control is evaluated against that original table so repeated adjustments do not accumulate. The helper checks the table after writing and again before confirmation. It owns an independent timeout and attempts rollback on loss of the UI connection. This protects against a blocked window while the helper and compositor remain available.

On the ASUS PA279, GNOME reports 4,096 points per channel over HDMI. The helper uses the actual table size of each output. HDR, cloned outputs sharing one controller, and outputs without editable tables are unavailable for adjustment.
