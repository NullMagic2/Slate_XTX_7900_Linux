"""Session control tests. All writes target an in-memory monitor."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

from backend import Backend, DEFAULTS, curves, validate

BASE = [[0, 4000, 19000, 42000, 65535], [0, 6000, 21000, 44000, 65000],
        [0, 8000, 24000, 49000, 62000]]
WARM = dict(DEFAULTS, blue=76, green=89, gamma=1.12)


class Display:
    def __init__(self):
        self.rgb = BASE
        self.writes = []
        self.outputs_present = True

    def outputs(self):
        if self.outputs_present:
            yield dict(id="one", name="Panel", description="HDMI", available=True, reason=""), (3, 1)

    def read(self, target):
        return self.rgb

    def write(self, target, rgb):
        assert target == (3, 1)
        self.writes.append(rgb)
        self.rgb = rgb


class DisplayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.display = Display()
        self.b = Backend(self.display, self.path)
        self.addCleanup(self.b.revert)

    def test_icon_theme_needs_no_monitor(self):
        self.display.outputs_present = False
        self.assertIsInstance(self.b.request({"op": "icon-theme"}), str)
        self.assertEqual(self.display.writes, [])

    def test_default_does_not_rewrite_calibration(self):
        self.b.apply("one", DEFAULTS)
        self.b.confirm()
        self.assertEqual(self.display.writes, [])

    def test_neutral_identity_and_channel_independence(self):
        rgb = curves(BASE, dict(DEFAULTS, red=50))
        self.assertEqual(rgb[0][-1], BASE[0][2])
        self.assertEqual(rgb[1:], BASE[1:])

    def test_extreme_controls_produce_monotone_16bit_curves(self):
        ramps = [[i * 65535 // 4095 for i in range(4096)]] * 3
        for v in (dict(WARM, brightness=120, contrast=150, gamma=.5, red=125),
                  dict(WARM, brightness=20, contrast=50, gamma=2., red=0)):
            for ch in curves(ramps, v):
                self.assertEqual(ch, sorted(ch))
                self.assertTrue(0 <= ch[0] <= ch[-1] <= 65535)

    def test_invalid_inputs(self):
        for v in (dict(WARM, red=float("nan")), dict(WARM, gamma=0),
                  dict(WARM, blue=True), dict(WARM, red=0, blue=0, green=0), {}):
            with self.assertRaises(ValueError):
                validate(v)

    def test_rollback_and_keep_original_for_defaults(self):
        self.b.apply("one", WARM)
        self.b.revert()
        self.assertEqual(self.display.rgb, BASE)
        self.b.apply("one", WARM)
        self.b.confirm()
        restarted = Backend(self.display, self.path)
        self.assertEqual(restarted.current("one"), WARM)
        restarted.apply("one", WARM)
        self.assertEqual(self.display.rgb, curves(BASE, WARM))
        restarted.confirm()
        restarted.apply("one", DEFAULTS)
        restarted.confirm()
        self.assertEqual(self.display.rgb, BASE)

    def test_live_edits_are_absolute_and_reset_is_immediate(self):
        self.b.apply("one", WARM)
        cooler = dict(WARM, blue=99)
        self.b.apply("one", cooler)
        self.assertEqual(self.display.rgb, curves(BASE, cooler))
        self.b.confirm()
        self.b.apply("one", WARM)
        self.b.revert()
        self.assertEqual(self.display.rgb, curves(BASE, cooler))
        self.b.request({"op": "reset", "id": "one"})
        self.assertEqual(self.display.rgb, BASE)
        self.assertIsNone(self.b.pending)

    def test_external_takeover_is_reported_to_ui(self):
        self.display.changed = lambda: False
        self.b.apply("one", WARM)
        self.assertFalse(self.b.request({"op": "changed"}))
        self.display.rgb = BASE
        self.assertTrue(self.b.request({"op": "changed"}))
        self.b.revert()
        self.assertEqual(self.display.rgb, BASE)

    def test_icc_preview_removes_only_its_own_assignments(self):
        from icc import Profiles
        profiles = Profiles.__new__(Profiles)
        profiles.active = profiles.original = "factory"
        profiles.titles = {"factory", "existing", "added"}
        profiles.added = set()
        paths = ["factory", "existing"]
        profiles.attached = lambda: paths
        def change(method, signature, *args):
            path = args[-1]
            if method == "AddProfile":
                paths.append(path)
            else:
                paths.remove(path)
                if method == "MakeProfileDefault":
                    paths.insert(0, path)
        profiles.change = change
        profiles.select("added")
        profiles.finish(False)
        self.assertEqual(paths, ["factory", "existing"])
        profiles.select("added")
        profiles.finish(True)
        self.assertEqual(paths, ["added", "factory", "existing"])
        paths.reverse()
        with self.assertRaises(RuntimeError):
            profiles.finish(False)

    def test_external_change_wins(self):
        self.b.apply("one", WARM)
        other = curves(BASE, dict(DEFAULTS, contrast=115))
        self.display.rgb = other
        self.b.revert()
        self.assertEqual(self.display.rgb, other)

    def test_no_writes_after_disconnect(self):
        self.b.apply("one", WARM)
        self.display.outputs_present = False
        with self.assertRaises(RuntimeError):
            self.b.revert()
        self.assertEqual(len(self.display.writes), 1)

    def test_concurrent_preview_is_refused(self):
        self.b.apply("one", WARM)
        with self.assertRaisesRegex(RuntimeError, "other preview"):
            Backend(self.display, self.path).apply("one", DEFAULTS)

    def test_expired_preview_not_confirmed(self):
        self.b.apply("one", WARM)
        self.b.deadline = time.monotonic() - 1
        with self.assertRaises(RuntimeError):
            self.b.confirm()
        self.assertEqual(self.display.rgb, BASE)

    def test_daemon_rolls_back_after_timeout_or_eof(self):
        code = """
import backend, pathlib, sys
from test_backend import Display, BASE
backend.PREVIEW_SECONDS = .15
display = Display()
backend.serve(backend.Backend(display, pathlib.Path(sys.argv[1])))
assert display.rgb == BASE and len(display.writes) == 2
"""
        for timeout in (True, False):
            with subprocess.Popen([sys.executable, "-c", code, str(self.path)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
                print(json.dumps(dict(op="apply", id="one", settings=WARM)), file=proc.stdin, flush=True)
                self.assertEqual(json.loads(proc.stdout.readline()), {"result": None})
                if timeout:
                    time.sleep(.3)
                    print('{"op":"confirm"}', file=proc.stdin, flush=True)
                    self.assertIn("expired", json.loads(proc.stdout.readline())["error"])
                proc.stdin.close()
                self.assertEqual(proc.wait(timeout=3), 0)


if __name__ == "__main__":
    unittest.main()
