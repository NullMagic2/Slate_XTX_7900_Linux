"""Multi-output planning, stale state and shortcut preservation without touching the desktop."""
import os
import subprocess
import sys
import unittest
from projection import Layout, Projection


def output(plug, sizes, active=True, scale=1.0, serial="one", **options):
    modes = [(f"{w}x{h}", w, h, 60., scale, [1., 2.], {"is-current": active and i==0,
             "is-preferred": i==0}) for i,(w,h) in enumerate(sizes)]
    return ((plug, "vendor", "model", serial), modes, options)


def pair(rotation=0):
    first = output("HDMI-2", [(3840,2160),(1920,1080)], scale=2., **{"color-mode":2})
    second = output("DP-1", [(1920,1080)], active=False)
    return (10, [first,second], [(0,0,2.,rotation,True,[first[0]],{})], {"layout-mode":1})


class LayoutTests(unittest.TestCase):
    def test_mirror_uses_common_resolution_and_scale(self):
        snapshot = Layout(pair())
        groups = snapshot.plan("mirror")
        self.assertEqual(len(groups),1)
        self.assertEqual(groups[0][2],2)
        self.assertEqual([m[1] for m in groups[0][-1]],["1920x1080"]*2)
        self.assertEqual(snapshot.params(0,groups).get_type_string(),"(uua(iiduba(ssa{sv}))a{sv})")

    def test_extend_rotation_and_scaled_spacing(self):
        s,m,g,p=pair(rotation=1)
        first=output("DP-1",[(3840,2160)],scale=2.)
        second=output("HDMI-2",[(1920,1080)],active=False)
        g=[(0,0,2.,1,True,[first[0]],{})]
        plan=Layout((s,[first,second],g,p)).plan("extend")
        self.assertEqual(plan[1][0],1080)
        self.assertEqual(plan[0][3],1)
        self.assertTrue(plan[0][4])
        self.assertFalse(plan[1][4])

    def test_disabled_output_selectable_and_active_id_stable(self):
        current=Layout(pair())
        self.assertEqual(current.describe()["selected"],"HDMI-2")
        self.assertEqual(current.plan("single","DP-1")[0][-1][0][:2],("DP-1","1920x1080"))
        self.assertEqual(current.original()[0][-1][0][-1]["color-mode"].unpack(),2)
        with self.assertRaises(ValueError):
            current.plan("single","missing")

    def test_no_match_or_one_monitor(self):
        s,m,g,p=pair()
        m[1]=output("DP-1",[(800,600)],active=False)
        self.assertFalse(Layout((s,m,g,p)).describe()["mirror"])
        one=Layout((s,m[:1],g,p))
        self.assertFalse(one.describe()["extend"])
        for choice in ("single","mirror","extend"):
            with self.assertRaises(ValueError):
                one.plan(choice,"HDMI-2")

    def test_hotplug_never_replays_old_topology(self):
        class Monitor:
            state=pair()
            def call(self, name):
                assert name=="GetCurrentState"
                return self.state
        bus=Monitor()
        projection=Projection(bus,"single","DP-1",None)
        s,m,g,p=pair()
        bus.state=(s+1,m[:1],g,p)
        projection.finish(False)
        with self.assertRaises(RuntimeError):
            projection.finish(True)

    def test_shortcut_round_trip_isolated(self):
        subprocess.run([sys.executable,"-c", """
from shortcut import *
keyboard = Gio.Settings.new("org.gnome.mutter.keybindings")
media = Gio.Settings.new(MEDIA)
other = "/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/demo/"
put(media,"custom-keybindings",[other])
put(keyboard,"switch-monitor",[KEY,"XF86Display"])
for _ in range(2): change("enable",Path("backend.py").resolve())
assert media.get_strv("custom-keybindings")==[other,SLOT]
assert keyboard.get_strv("switch-monitor")==["XF86Display"]
change("disable",None)
assert media.get_strv("custom-keybindings")==[other]
assert keyboard.get_strv("switch-monitor")==[KEY,"XF86Display"]
"""],check=True,env=dict(os.environ,GSETTINGS_BACKEND="memory"))


class FakeSession:
    """Model Mutter config writes and readback with a new serial for each change."""
    def __init__(self):
        self.state = pair()
        self.applied = []

    def call(self, method, args=None):
        if method == "GetCurrentState":
            return self.state
        assert method == "ApplyMonitorsConfig"
        serial, kind, groups, _ = args.unpack()
        old, devices, _, props = self.state
        assert serial == old
        if not kind:
            return
        self.applied.append(groups)
        outputs = {spec[0]: spec for spec, _, _ in devices}
        active = {plug: mode for *_, items in groups for plug, mode, _ in items}
        for spec, modes, _ in devices:
            for mode in modes:
                mode[-1]["is-current"] = active.get(spec[0]) == mode[0]
        logical = [(*group[:5], [outputs[plug] for plug, _, _ in group[5]], {}) for group in groups]
        self.state = serial + 1, devices, logical, props


class ConfirmationTests(unittest.TestCase):
    def test_timeout_and_keep_for_each_layout(self):
        from backend import Backend, LAYOUT_SECONDS
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        self.assertEqual(LAYOUT_SECONDS, 30)
        for mode in ("single", "mirror", "extend"):
            for keep in (True, False):
                with self.subTest(mode=mode, keep=keep), tempfile.TemporaryDirectory() as folder:
                    bus = FakeSession()
                    b = Backend(bus, Path(folder))
                    with patch("backend.time.monotonic", return_value=10):
                        b.project(mode, "DP-1")
                    self.assertEqual(b.deadline, 40)
                    self.assertEqual(len(bus.applied), 1)
                    with patch("backend.time.monotonic", return_value=39.99 if keep else 40):
                        if keep:
                            b.confirm()
                            self.assertEqual(len(bus.applied), 1)
                        else:
                            with self.assertRaisesRegex(RuntimeError, "expired"):
                                b.confirm()
                            self.assertEqual(len(bus.applied), 2)
                            self.assertEqual(Layout(bus.state).primary, "HDMI-2")
                            self.assertEqual(Layout(bus.state).mode, "single")
                    self.assertIsNone(b.pending)

    def test_layout_daemon_reverts_on_ui_disconnect_or_timeout(self):
        import tempfile, time
        code = """
from test_projection import FakeSession
from backend import Backend, serve
import backend, pathlib, sys
backend.LAYOUT_SECONDS = .15
session = FakeSession()
serve(Backend(session, pathlib.Path(sys.argv[1])))
assert len(session.applied) == 2 and session.applied[-1][0][5][0][0] == 'HDMI-2'
"""
        for stalled in (True, False):
            with tempfile.TemporaryDirectory() as folder, subprocess.Popen(
                    [sys.executable, "-c", code, folder], stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE, text=True) as proc:
                print('{"op":"project","mode":"single","id":"DP-1"}', file=proc.stdin, flush=True)
                self.assertIn("result", proc.stdout.readline())
                if stalled:
                    time.sleep(.35)
                    print('{"op":"confirm"}', file=proc.stdin, flush=True)
                    self.assertIn("expired", proc.stdout.readline())
                proc.stdin.close()
                self.assertEqual(proc.wait(timeout=3), 0)
