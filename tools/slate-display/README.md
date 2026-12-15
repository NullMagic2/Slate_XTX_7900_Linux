# Slate Display

Slate Display is the HexTk control panel included in the Slate XTX 7900 driver package. The panel uses the active session's Mutter display service, so it works independently of the Slate kernel package and needs no root access to adjust a monitor. It uses HexTk windows on X11 and Wayland and leaves the window decorations to the desktop or HexTk. Opening the panel leaves the boot menu and login settings unchanged.

## Choose a GPU for an application

Open **Memory** (Ctrl+M), then **Application GPU assignments**. **All applications** shows installed menu entries.
**Running** takes a fresh snapshot of your processes each time you select it. Slate
matches desktop app units and unique executable paths to visible launchers. Processes
without an identifiable launcher may be absent. Type to search by name or desktop ID.

**From file…** accepts a visible `.desktop` launcher, an executable, or a
plain `.txt` file with up to 256 desktop IDs or absolute paths, one per line.
Blank lines and lines beginning with `#` are ignored. Only open files you trust.
Opening the file previews the candidates. For standalone files, choosing a GPU
creates a separate app menu shortcut. Start the app from that shortcut.

Pick an application, then a GPU and a power profile. Select **Apply changes** to save both.
**Reset to defaults** clears both choices in the editor. Apply to confirm.
The per-application power plan controls the Slate XTX. The integrated GPU uses its own driver.
Fully quit the app, including background instances, and reopen it from the app menu.
**Assigned** lists your overrides. Choose **Clear** to remove both settings.
This also removes a shortcut created for a standalone file. The list
starts empty. Changing the memory budget is a separate action.

Slate writes a local desktop entry under `$XDG_DATA_HOME/applications` (normally
`~/.local/share/applications`). It keeps an existing local file's contents in the
entry for restoration and checks for external edits before replacing it. Restore
system defaults before uninstalling the panel to remove overrides. A local copy
can mask changes in an updated system launcher until restored.

Mesa uses DRI_PRIME with the chosen PCI address. Slate also requests PRIME offload
when a single proprietary NVIDIA target is available. Direct terminal launches,
activation by another service, app-specific GPU choices and sandbox restrictions
can bypass the request. Recheck assignments after moving PCI devices.

## Automatic routing

With shared memory enabled, new Mesa OpenGL and Vulkan clients can use the
integrated GPU under VRAM pressure without changing launcher options.
See [routing and overrides](../slate-routing/README.md) for coverage and limits.

### Optional game budget

With shared memory enabled and both GPUs available, a coordinated launch uses
the XTX if the game fits its available VRAM. Otherwise it selects the integrated
GPU. Explicit GPU assignments take priority. The choice is made at launch and
does not migrate a running game. Use `slate-xtx-ctl run --game -- %command%`
in Steam launch options, or run a game from a terminal with

```sh
slate-xtx-ctl run --game -- /path/to/game
slate-xtx-ctl run --game --min-free 6G -- /path/to/game
```

An explicit size overrides the estimate. A VRAM reservation sets a lower bound.
With no measurement or request, the launcher estimates 4 GiB. The kernel reports
available VRAM after display, kernel and client reservations. Older drivers
use the raw free VRAM reading.

Steam game IDs, the Gaming power plan, newly assigned coordinated Game menu
entries and `--game` enable peak sampling on the XTX. A helper samples Slate's
memory counters every two seconds until the game exits. It counts VRAM and
allocations that prefer VRAM but spilled into system RAM. It saves the peak
byte count after at least three nonempty samples under
`$XDG_CACHE_HOME/slate-display/game-vram` (normally in `~/.cache`), keyed
by a hash of the game ID, desktop launcher or executable. Short runs, detached
launchers and changes to graphics settings can make the estimate incomplete.
Integrated GPU runs leave the previous estimate intact.

## Video RAM Coordination

**Memory** controls the desktop budget on a Slate card. A usable integrated GPU
enables shared mode. When disabled in firmware or inaccessible to Linux, the
switch is unavailable. Individual GPU assignments remain independent of this
check. **Apply changes** asks for administrator authentication, updates the live
budget and remembers the choice for this PCI slot. **Reset to defaults** stages
the hardware-dependent default for the next Apply.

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

Use the locally installed `libhextk-dev` 0.6.0 revision 8 Rust SDK, Cargo with Rust 1.85 or newer, Python 3, PyGObject and the GLib introspection data. The Cargo configuration uses the distribution's offline HexTk source directory. Run from this folder.

```bash
cargo test --release --locked --offline
/usr/bin/python3 -m unittest -v test_backend test_projection
cargo run --release --locked --offline
```

To build the combined package from the full driver checkout, install `libvulkan-dev`, `libc6-dev-i386`, `desktop-file-utils`, `dpkg-dev` and `xz-utils` alongside the build dependencies above. Run `bash packaging/build-deb.sh` from the repository root. The Ubuntu package and checksum go to `build/deb/`. The old panel build entry point also builds this package. The HexTk SDK is needed only at build time. The application launcher is **Slate Display** and the command is `slate-display`.

## How adjustments work

The Rust interface draws with HexTk and passes adjustment requests to a user-session Python helper. It queries Mutter for the current output, controller and gamma table. Each control is evaluated against that original table so repeated adjustments do not accumulate. The helper checks the table after writing and again before confirmation. It owns an independent timeout and attempts rollback on loss of the UI connection. This protects against a blocked window while the helper and compositor remain available.

On the ASUS PA279, GNOME reports 4,096 points per channel over HDMI. The helper uses the actual table size of each output. HDR, cloned outputs sharing one controller, and outputs without editable tables are unavailable for adjustment.
