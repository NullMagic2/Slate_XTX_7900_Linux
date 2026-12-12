"""Translate GNOME's active monitor topology into validated projection layouts."""
from gi.repository import GLib

CHANGED = "The monitor layout changed. Try again."
REJECTED = "GNOME could not apply this layout."
VERIFY, TEMPORARY = 0, 1


def common_scale(modes, wanted):
    shared = set.intersection(*(set(m[5]) for m in modes))
    if not shared:
        raise ValueError("No compatible mirror mode.")
    return min(shared, key=lambda scale: (abs(wanted - scale), scale))


def best_mode(modes):
    return max(modes, key=lambda m: (m[-1].get("is-preferred", False),
                                     m[1] * m[2], m[3]))


class Layout:
    """A single GetCurrentState snapshot. Keep connector numbers stable across mode changes."""
    def __init__(self, state):
        self.serial, monitors, self.groups, self.props = state
        self.leased = [spec for spec, _, opts in monitors if opts.get("is-for-lease")]
        self.devices = {spec[0]: (spec, modes, props) for spec, modes, props in monitors
                        if spec not in self.leased and modes}
        self.plugs = sorted(self.devices, key=lambda k: (not self.devices[k][2].get("is-builtin"), k))
        self.active = {spec[0]: group for group in self.groups for spec in group[5]}
        self.primary = next((plug for plug, group in self.active.items() if group[4]), None)
        self.mode = "custom"
        if len(self.active) == 1:
            self.mode = "single"
        elif len(self.active) == len(self.plugs) and self.plugs:
            if len(self.groups) == 1:
                self.mode = "mirror"
            elif len(self.groups) == len(self.plugs):
                self.mode = "extend"

    def describe(self):
        displays = []
        for i, plug in enumerate(self.plugs, 1):
            spec, _, props = self.devices[plug]
            name = spec[2] or props.get("display-name") or plug
            displays.append(dict(id=plug, name=name, connector=plug,
                                 number=i, active=plug in self.active))
        try:
            self.mirror()
            mirror = True
        except ValueError:
            mirror = False
        return dict(displays=displays, mode=self.mode, mirror=mirror,
                    extend=len(displays) >= 2, selected=self.primary if self.mode == "single" else None)

    def output(self, plug, mode):
        props = self.devices[plug][2]
        options = {key: GLib.Variant("u", props[key]) for key in ("color-mode", "rgb-range")
                   if props.get(key)}
        if props.get("is-underscanning"):
            options["underscanning"] = GLib.Variant("b", True)
        return (plug, mode[0], options)

    def current_mode(self, plug):
        modes = self.devices[plug][1]
        for mode in modes:
            if mode[-1].get("is-current"):
                return mode
        raise RuntimeError(CHANGED)

    def original(self):
        if not self.groups or not self.primary:
            raise RuntimeError(CHANGED)
        return [(*group[:5], [self.output(spec[0], self.current_mode(spec[0]))
                              for spec in group[5]]) for group in self.groups]

    def mirror(self):
        if len(self.plugs) < 2:
            raise ValueError("Connect a second display first.")
        sizes = set.intersection(*({tuple(m[1:3]) for m in modes}
                                   for _, modes, _ in self.devices.values()))
        for size in sorted(sizes, key=lambda s: (s[0]*s[1], s), reverse=True):
            modes = [best_mode([m for m in self.devices[p][1] if tuple(m[1:3]) == size])
                     for p in self.plugs]
            try:
                scale = common_scale(modes, self.active.get(self.primary, (0, 0, 1))[2])
            except ValueError:
                continue
            return [(0, 0, scale, 0, True,
                     [self.output(p, m) for p, m in zip(self.plugs, modes)])]
        raise ValueError("No compatible mirror mode.")

    def plan(self, choice, selected=None):
        if choice not in ("mirror", "extend", "single"):
            raise ValueError(REJECTED)
        if len(self.plugs) < 2:
            raise ValueError("Connect a second display first.")
        if choice == self.mode and (choice != "single" or self.primary == selected):
            raise ValueError("This layout is already active.")
        if choice == "mirror":
            return self.mirror()
        if choice == "single" and selected not in self.devices:
            raise ValueError(CHANGED)
        plugs = [selected] if choice == "single" else self.plugs
        primary = self.primary if self.primary in plugs else plugs[0]
        modes = {p: self.current_mode(p) if p in self.active and len(self.active[p][5]) == 1
                 else best_mode(self.devices[p][1]) for p in plugs}
        global_scale = None
        if self.props.get("global-scale-required"):
            global_scale = common_scale(list(modes.values()), modes[primary][4])
        result = []
        x = 0
        for plug, mode in modes.items():
            old = self.active.get(plug)
            rotation = old[3] if old else 0
            scale = global_scale or (old[2] if old and old[2] in mode[5] else mode[4])
            result.append((x, 0, scale, rotation, plug == primary, [self.output(plug, mode)]))
            width = mode[2] if rotation % 2 else mode[1]
            x += round(width / scale) if self.props.get("layout-mode", 1) == 1 else width
        return result

    def params(self, method, groups):
        options = {}
        if self.props.get("supports-changing-layout-mode"):
            options["layout-mode"] = GLib.Variant("u", self.props.get("layout-mode", 1))
        if self.leased:
            options["monitors-for-lease"] = GLib.Variant("a(ssss)", self.leased)
        return GLib.Variant("(uua(iiduba(ssa{sv}))a{sv})", (self.serial, method, groups, options))

    def apply(self, bus, groups):
        # A modeset can take longer than querying the output properties.
        try:
            for method in (VERIFY, TEMPORARY):
                bus.call("ApplyMonitorsConfig", self.params(method, groups))
        except GLib.Error as error:
            raise RuntimeError(REJECTED) from error


def signature(groups):
    # Mutter can return cloned outputs and logical monitors in a different order.
    return sorted((*group[:5], sorted((p, mode) for p, mode, _ in group[5])) for group in groups)


class Projection:
    def __init__(self, bus, mode, selected, lock):
        self.bus = bus
        self.lock = lock
        self.before = Layout(bus.call("GetCurrentState"))
        self.original = self.before.original()
        self.preview = self.before.plan(mode, selected)

    def finish(self, keep):
        current = Layout(self.bus.call("GetCurrentState"))
        unchanged = all(self.before.devices[p][0] == current.devices[p][0]
                        for p in self.before.plugs if p in current.devices)
        if (not unchanged or self.before.plugs != current.plugs
                or signature(current.original()) != signature(self.preview)):
            if keep:
                raise RuntimeError(CHANGED)
            return
        if not keep:
            current.apply(self.bus, self.original)
