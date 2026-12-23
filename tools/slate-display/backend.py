#!/usr/bin/python3
"""User-session color adjustments for Slate Display. Run as a child of the HexTk panel."""
from array import array
from dataclasses import dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import select
import sys
import time

from gi.repository import Gio, GLib
from icc import Profiles
from projection import Layout, Projection
from wlr import WlrDisplay, wayland_socket_path

BUS = "org.gnome.Mutter.DisplayConfig"
PATH = "/org/gnome/Mutter/DisplayConfig"
KEYS = ("brightness", "contrast", "gamma", "red", "green", "blue")
DEFAULTS = dict(zip(KEYS, (100, 100, 1, 100, 100, 100)))
LIMITS = ((20, 120), (50, 150), (0.5, 2), (0, 125), (0, 125), (0, 125))
PREVIEW_SECONDS = 17
LAYOUT_SECONDS = 30


def validate(values):
    if not isinstance(values, dict) or values.keys() != DEFAULTS.keys():
        raise ValueError("Expected six color settings.")
    for key, (lo, hi) in zip(KEYS, LIMITS):
        value = values[key]
        if type(value) not in (int, float) or not lo <= value <= hi:
            raise ValueError(f"{key.capitalize()} must be between {lo} and {hi}.")
    if max(values[k] for k in KEYS[3:]) < 10:
        raise ValueError("Keep at least one color channel at 10% or higher for visibility.")
    return values


def curves(base, settings):
    """Compose the controls with the original calibration, never a preceding preview."""
    validate(settings)
    if settings == DEFAULTS:
        return base
    result = []
    for key, channel in zip(KEYS[3:], base):
        end = len(channel) - 1
        scale = settings["brightness"] * settings[key] / 10000
        ramp = []
        for i in range(end + 1):
            x = (i / end - .5) * settings["contrast"] / 100 + .5
            x = min(1, max(0, x)) ** (1 / settings["gamma"])
            pos = min(1, x * scale) * end
            lo = math.floor(pos)
            a, b = channel[lo], channel[min(end, lo + 1)]
            ramp.append(round(a + (b - a) * (pos - lo)))
        result.append(ramp)
    return result


class Mutter:
    def __init__(self):
        self.bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
        self.dirty = False
        self.bus.signal_subscribe(BUS, BUS, "MonitorsChanged", PATH, None,
                                  Gio.DBusSignalFlags.NONE, self.monitors_changed)

    def monitors_changed(self, *_):
        self.dirty = True

    def changed(self):
        # Dispatch only pending D-Bus notifications. No repeated gamma reads.
        context = GLib.MainContext.default()
        while context.pending():
            context.iteration(False)
        dirty, self.dirty = self.dirty, False
        return dirty

    def call(self, method, args=None):
        reply = self.bus.call_sync(BUS, PATH, BUS, method, args, None,
                                  Gio.DBusCallFlags.NONE, 8000 if method == "ApplyMonitorsConfig" else 2000, None)
        if method == "GetCrtcGamma":
            return [array("H", reply.get_child_value(i).get_data_as_bytes().get_data()).tolist()
                    for i in range(3)]
        return reply.unpack()

    def outputs(self):
        serial, rows, outputs, modes, _, _ = self.call("GetResources")
        state, monitors, _, _ = self.call("GetCurrentState")
        if state != serial:
            self.dirty = True
            raise RuntimeError("Monitor layout changed. Reopen the panel.")
        hdr = {spec[0] for spec, _, props in monitors if props.get("color-mode", 0) == 1}
        modes = {mode[0]: mode for mode in modes}
        scanout = {row[0]: row[6] for row in rows}
        connected = {spec[0]: spec for spec, _, _ in monitors}
        for _, _, crtc, _, plug, _, _, props in outputs:
            if plug not in connected:
                continue
            identity = [plug, props.get("vendor"), props.get("product"), props.get("serial")]
            key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:20]
            name = props.get("product") or connected[plug][2] or props.get("display-name") or plug
            if crtc < 0 or scanout.get(crtc) not in modes:
                yield dict(id=key, name=name, description=plug,
                           reason="Display disabled", available=False), None
                continue
            _, _, width, height, hz, _ = modes[scanout[crtc]]
            reason = ""
            if plug in hdr:
                reason = "Switch the monitor to SDR before adjusting colors."
            elif sum(out[2] == crtc for out in outputs) > 1:
                reason = "Separate mirrored displays before adjusting colors."
            yield dict(id=key, name=name, description=f"{plug} · {width} × {height} · {hz:g} Hz",
                       reason=reason, available=not reason, connector=plug,
                       edid=hashlib.md5(bytes(props["edid"]), usedforsecurity=False).hexdigest()
                       if props.get("edid") else None), (serial, crtc)

    def read(self, target):
        rgb = list(self.call("GetCrtcGamma", GLib.Variant("(uu)", target)))
        if len(rgb[0]) < 2 or len({len(ch) for ch in rgb}) != 1:
            raise RuntimeError("This display has no editable gamma table.")
        return rgb

    def write(self, target, rgb):
        channels = [GLib.Variant.new_from_bytes(GLib.VariantType.new("aq"),
                    GLib.Bytes.new(array("H", ch).tobytes()), True) for ch in rgb]
        self.call("SetCrtcGamma", GLib.Variant.new_tuple(GLib.Variant("u", target[0]),
                  GLib.Variant("u", target[1]), *channels))


@dataclass
class Preview:
    key: str
    lock: object
    target: tuple
    old: list
    base: list
    live: list
    settings: dict
    profiles: object = None


class Backend:
    def __init__(self, display, folder):
        self.display = display
        self.folder = folder
        self.profiles = None
        self.pending = None
        self.deadline = None

    def list_displays(self):
        result = []
        for item, target in self.display.outputs():
            if item["available"]:
                try:
                    self.display.read(target)
                except (GLib.Error, RuntimeError) as exc:
                    item.update(available=False, reason=str(exc))
            result.append(item)
        return result

    def lookup(self, key):
        for item, target in self.display.outputs():
            if key == item["id"]:
                if not item["available"]:
                    raise RuntimeError(item["reason"])
                return target
        raise RuntimeError("The selected display is no longer connected.")

    def calibration(self, key, live):
        # Ignore stale state if GNOME, Night Light or another tool took over.
        try:
            state = json.loads((self.folder / key).read_text())
            base = state["base"]
            if (len(base) == 3 and all(len(c) == len(live[0]) for c in base)
                    and all(type(v) is int and 0 <= v <= 65535 for c in base for v in c)
                    and curves(base, validate(state["settings"])) == live):
                return base, state["settings"]
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return live, DEFAULTS

    def current(self, key):
        return self.calibration(key, self.display.read(self.lookup(key)))[1]

    def preview_lock(self):
        if self.pending:
            raise RuntimeError("Confirm or revert the other preview first.")
        self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        lock = (self.folder / "preview.lock").open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            lock.close()
            raise RuntimeError("Confirm or revert the other preview first.") from exc
        return lock

    def project(self, mode, selected):
        lock = self.preview_lock()
        try:
            self.pending = Projection(self.display, mode, selected, lock)
            self.pending.before.apply(self.display, self.pending.preview)
            self.deadline = time.monotonic() + LAYOUT_SECONDS
        except Exception:
            if self.pending:
                self.revert()
            else:
                lock.close()
            raise

    def finish_projection(self, keep):
        pending = self.pending
        try:
            pending.finish(keep)
        finally:
            self.pending = self.deadline = None
            pending.lock.close()

    def monitor_profiles(self, key):
        if self.pending:
            raise RuntimeError("Confirm or revert the other preview first.")
        self.profiles = None
        for item, _ in self.display.outputs():
            if item["id"] == key and item["available"] and item.get("edid"):
                try:
                    self.profiles = Profiles(item)
                    return self.profiles.describe()
                except (GLib.Error, RuntimeError, KeyError, OSError):
                    break
        return {}

    def start(self, key):
        lock = self.preview_lock()
        try:
            target = self.lookup(key)
            old = self.display.read(target)
            base, settings = self.calibration(key, old)
            self.pending = Preview(key, lock, target, old, base, old, settings)
        except Exception:
            lock.close()
            raise

    def apply(self, key, settings, profile=None):
        validate(settings)
        if not self.pending:
            self.start(key)
        p = self.pending
        if not isinstance(p, Preview) or p.key != key:
            raise RuntimeError("Confirm or revert the other preview first.")
        try:
            if self.display.read(p.target) != p.live:
                raise RuntimeError("The desktop changed the colors during preview.")
            if profile:
                if not self.profiles or self.profiles.item["id"] != key:
                    raise RuntimeError("Monitor profiles unavailable.")
                if profile != self.profiles.active:
                    p.profiles = self.profiles
                    p.profiles.verify()
                    if p.live != p.base:
                        self.display.write(p.target, p.base)
                        p.live = p.base
                    p.profiles.select(profile)
                    # GNOME receives the profile notification asynchronously.
                    time.sleep(.25)
                    p.target = self.lookup(key)
                    p.base = p.live = self.display.read(p.target)
            new = curves(p.base, settings)
            if p.live != new:
                self.display.write(p.target, new)
                p.live = new
                if self.display.read(p.target) != new:
                    raise RuntimeError("GNOME did not retain the adjustment. Check Night Light or HDR.")
            p.settings = settings
            self.deadline = time.monotonic() + PREVIEW_SECONDS
        except Exception:
            self.revert()
            raise

    def confirm(self):
        if not self.pending or time.monotonic() >= self.deadline:
            self.revert()
            raise RuntimeError("The preview expired. Apply your settings again.")
        if isinstance(self.pending, Projection):
            return self.finish_projection(True)
        p = self.pending
        try:
            if self.display.read(self.lookup(p.key)) != p.live:
                raise RuntimeError("The desktop changed the colors during preview.")
            path = self.folder / p.key
            if p.settings == DEFAULTS:
                path.unlink(missing_ok=True)
            else:
                temp = path.with_suffix(".tmp")
                temp.write_text(json.dumps(dict(base=p.base, settings=p.settings)))
                temp.replace(path)
            if p.profiles:
                p.profiles.finish(True)
        except Exception:
            self.revert()
            raise
        self.pending = self.deadline = None
        p.lock.close()

    def revert(self):
        if isinstance(self.pending, Projection):
            return self.finish_projection(False)
        p = self.pending
        if p:
            try:
                if p.profiles:
                    p.profiles.verify()
                try:
                    target = self.lookup(p.key)
                    owned = self.display.read(target) == p.live
                finally:
                    # An unplug can remove the CRTC while colord still has the device.
                    if p.profiles:
                        p.profiles.finish(False)
                if p.profiles and owned:
                    time.sleep(.25)
                    target = self.lookup(p.key)
                if owned and (p.old != p.live or p.profiles):
                    self.display.write(target, p.old)
            finally:
                self.pending = self.deadline = None
                p.lock.close()

    def request(self, req):
        op = req["op"]
        if op == "icon-theme":
            source = Gio.SettingsSchemaSource.get_default()
            schema = source and source.lookup("org.gnome.desktop.interface", True)
            if schema and schema.has_key("icon-theme"):
                return Gio.Settings.new_full(schema, None, None).get_string("icon-theme")
            return ""
        if op in ("apps", "route"):
            import routing
            return routing.request(req)
        if op == "layout":
            return Layout(self.display.call("GetCurrentState")).describe()
        if op == "project":
            return self.project(req["mode"], req.get("id"))
        if op == "changed":
            changed = self.display.changed()
            if isinstance(self.pending, Preview):
                try:
                    if changed or self.display.read(self.pending.target) != self.pending.live:
                        return True
                except (RuntimeError, GLib.Error):
                    return True
                self.deadline = time.monotonic() + PREVIEW_SECONDS
            return changed
        if op == "icc":
            return self.monitor_profiles(req["id"])
        if op == "reset":
            key = req["id"]
            profile = self.profiles.default if self.profiles and self.profiles.item["id"] == key else None
            self.apply(key, DEFAULTS, profile)
            return self.confirm()
        if op == "list":
            return self.list_displays()
        if op == "current":
            return self.current(req["id"])
        if op == "apply":
            return self.apply(req["id"], req["settings"], req.get("profile"))
        if op == "confirm":
            return self.confirm()
        if op == "revert":
            return self.revert()
        raise ValueError("Unknown display command.")


def serve(backend):
    # The timeout and EOF rollback run independently of the UI's event loop.
    buf = b""
    try:
        while True:
            wait = None if backend.deadline is None else backend.deadline - time.monotonic()
            if wait is not None and wait <= 0:
                backend.revert()
                continue
            if b"\n" not in buf:
                if not select.select([sys.stdin], [], [], wait)[0]:
                    continue
                chunk = os.read(0, 4096)
                if not chunk:
                    break
                buf += chunk
                if len(buf) > 65536:
                    break
                continue
            line, buf = buf.split(b"\n", 1)
            try:
                response = {"result": backend.request(json.loads(line))}
            except GLib.Error as exc:
                response = {"error": "GNOME display controls unavailable. " + exc.message}
            except (RuntimeError, OSError, ValueError, KeyError, TypeError) as exc:
                response = {"error": str(exc)}
            print(json.dumps(response), flush=True)
    finally:
        backend.revert()


def mutter_available():
    try:
        bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
        reply = bus.call_sync(
            "org.freedesktop.DBus",
            "/org/freedesktop/DBus",
            "org.freedesktop.DBus",
            "NameHasOwner",
            GLib.Variant("(s)", (BUS,)),
            GLib.VariantType.new("(b)"),
            Gio.DBusCallFlags.NONE,
            1000,
            None,
        )
        return bool(reply.unpack()[0])
    except GLib.Error:
        return False


def select_display(folder):
    if mutter_available():
        return Mutter()
    wl_path = wayland_socket_path()
    if wl_path is not None and wl_path.exists():
        return WlrDisplay(folder, wl_path)
    return Mutter()


if __name__ == "__main__":
    runtime = Path(GLib.get_user_runtime_dir()) / "slate-display"
    serve(Backend(select_display(runtime), runtime))
