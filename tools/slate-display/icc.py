"""Monitor-specific colord assignments. Profile files are never edited."""
import os
from gi.repository import Gio, GLib

NAME = "org.freedesktop.ColorManager"
ROOT = "/org/freedesktop/ColorManager"


class Profiles:
    def __init__(self, item):
        self.bus = Gio.bus_get_sync(Gio.BusType.SYSTEM, None)
        self.item = item
        devices = self.call("GetDevicesByKind", "(s)", "display")[0]
        matches = [path for path in devices if self.matches(self.props(path, "Device"))]
        if len(matches) != 1:
            raise RuntimeError("No unique monitor profile match.")
        self.device = matches[0]
        self.original = self.active = self.attached()[0]
        self.added = set()
        self.titles = {}
        self.default = None
        for path in self.call("GetProfilesByKind", "(s)", "display-device")[0]:
            p = self.props(path, "Profile")
            meta = p.get("Metadata", {})
            source = meta.get("DATA_source")
            if (p.get("Colorspace") != "rgb" or p.get("Owner") not in (0, os.getuid())
                    or p.get("Warnings") or source == "test"
                    or not os.access(p.get("Filename", ""), os.R_OK)):
                continue
            if source == "edid":
                if meta.get("EDID_md5") != item["edid"]:
                    continue
                self.default = path
            self.titles[path] = p.get("Title") or p["ProfileId"]
        if self.active not in self.titles:
            raise RuntimeError("Active monitor profile unavailable.")

    def call(self, method, signature, *args, path=ROOT, iface=NAME):
        return self.bus.call_sync(NAME, path, iface, method, GLib.Variant(signature, args),
                                  None, Gio.DBusCallFlags.NONE, 2000, None).unpack()

    def props(self, path, kind):
        return self.call("GetAll", "(s)", NAME + "." + kind, path=path,
                         iface="org.freedesktop.DBus.Properties")[0]

    def matches(self, d):
        meta = d.get("Metadata", {})
        return (d.get("Owner") in (0, os.getuid()) and self.item.get("edid")
                and meta.get("OutputEdidMd5") == self.item["edid"]
                and meta.get("XRANDR_name") == self.item["connector"])

    def attached(self):
        d = self.props(self.device, "Device")
        if (not self.matches(d) or not d.get("Enabled") or d.get("ProfilingInhibitors")
                or not d.get("Profiles")):
            raise RuntimeError("Monitor profiles unavailable.")
        return d["Profiles"]

    def describe(self):
        items = sorted(self.titles.items(), key=lambda x: (x[0] != self.default, x[1].casefold()))
        return dict(items=items, active=self.active, default=self.default)

    def change(self, method, signature, *args):
        self.call(method, signature, *args, path=self.device, iface=NAME + ".Device")

    def verify(self):
        paths = self.attached()
        if paths[0] != self.active:
            raise RuntimeError("The desktop changed the colors during preview.")
        return paths

    def select(self, path):
        if path not in self.titles:
            raise ValueError("Unknown monitor profile.")
        paths = self.verify()
        if path == self.active:
            return
        if path not in paths:
            self.change("AddProfile", "(so)", "hard", path)
            self.added.add(path)
        try:
            self.change("MakeProfileDefault", "(o)", path)
        finally:
            if self.attached()[0] == path:
                self.active = path
        if self.active != path:
            raise RuntimeError("Monitor profile change failed.")

    def finish(self, keep):
        self.verify()
        if not keep:
            self.select(self.original)
        for path in self.added - {self.active}:
            self.change("RemoveProfile", "(o)", path)
            self.added.remove(path)
        self.original = self.active
        self.added.clear()
