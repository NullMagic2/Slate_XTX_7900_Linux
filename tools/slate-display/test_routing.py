import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import routing

APP = "org.example.Editor.desktop"
DATA = b"""[Desktop Entry]
Type=Application
Name=Editor
Exec=/usr/bin/true --test "some text" %U
DBusActivatable=true
PrefersNonDefaultGPU=true
Actions=New;

[Desktop Action New]
Name=New
Exec=/usr/bin/true --new %F
"""


class TestRouting(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.local = self.root / "user/applications" / APP
        self.system = self.root / "system/applications" / APP
        self.system.parent.mkdir(parents=True)
        self.system.write_bytes(DATA)
        self.apps = [(APP, "Editor", self.system)]
        self.targets = []
        for slot in ("03", "11"):
            self.targets.append(dict(name="GPU", id=f"0000:{slot}:00.0",
                                     env=[f"DRI_PRIME=pci-0000_{slot}_00_0"]))
        for obj, attr, value in [(routing, "applications", self.apps), (routing, "gpus", self.targets),
                                 (routing.GLib, "get_user_data_dir", str(self.root / "user")),
                                 (routing.GLib, "get_user_config_dir", str(self.root / "config")),
                                 (routing.GLib, "get_system_data_dirs", [str(self.root / "system")])]:
            ctx = patch.object(obj, attr, return_value=value)
            ctx.start()
            self.addCleanup(ctx.stop)

    def select(self, slot):
        target = "" if slot is None else self.targets[slot]["id"]
        return routing.request(dict(op="route", app=APP, gpu=target))["apps"][0]["gpu"]

    def test_empty_and_reversible(self):
        self.assertFalse(routing.request(dict(op="apps"))["apps"][0]["gpu"])
        self.assertFalse(self.local.exists())
        self.assertEqual(self.select(0), self.targets[0]["id"])
        data = self.local.read_text()
        self.assertIn('00_0 /usr/bin/true --test "some text" %U', data)
        self.assertIn("DBusActivatable=false", data)
        self.assertEqual(data.count("DRI_PRIME="), 2)
        self.assertEqual(self.select(1), self.targets[1]["id"])
        self.assertEqual(self.local.read_text().count("DRI_PRIME="), 2)
        self.assertEqual(self.select(None), "")
        self.assertFalse(self.local.exists())
        self.assertEqual(self.system.read_bytes(), DATA)

    def test_custom_launcher(self):
        self.local.parent.mkdir(parents=True)
        custom = DATA.replace(b"--test", b"--ozone-platform=wayland")
        self.local.write_bytes(custom)
        self.local.chmod(0o755)
        self.select(1)
        self.select(0)
        self.targets.clear()
        self.select(None)
        self.assertEqual(self.local.read_bytes(), custom)
        self.assertEqual(self.local.stat().st_mode & 0o777, 0o755)

    def test_stale_selection(self):
        with self.assertRaises(ValueError):
            routing.request(dict(op="route", app=APP, gpu="0000:01:00.0"))
        with self.assertRaises(ValueError):
            routing.request(dict(op="route", app="../launcher.desktop", gpu=""))
        self.assertFalse(self.local.exists())

    def test_no_overwrite(self):
        self.select(0)
        edited = self.local.read_bytes() + b"# custom\n"
        self.local.write_bytes(edited)
        with self.assertRaises(ValueError):
            self.select(None)
        self.assertEqual(self.local.read_bytes(), edited)

    def test_flatpak(self):
        new = routing.override(DATA.replace(b"/usr/bin/true", b"/usr/bin/flatpak run app.name"),
                               self.targets[1], False)
        self.assertIn(b"flatpak run --env=DRI_PRIME=pci-0000_11_00_0 app.name", new)
        powered = routing.override(DATA.replace(b"/usr/bin/true", b"/usr/bin/flatpak run app.name"),
                                   self.targets[0], False, "gaming")
        self.assertIn(b"/usr/bin/slate-xtx-ctl run --power gaming -- /usr/bin/flatpak run --env=DRI_PRIME=pci-0000_03_00_0 app.name", powered)

    def test_power_profile_with_or_without_gpu(self):
        # Power profile only (GPU left Automatic).
        res = routing.request(dict(op="route", app=APP, gpu="", power="power-saver"))["apps"][0]
        self.assertEqual((res["gpu"], res["power"]), ("", "power-saver"))
        self.assertIn("/usr/bin/slate-xtx-ctl run --power power-saver -- /usr/bin/true", self.local.read_text())

        # Combined GPU + Gaming power profile in the same window.
        res = routing.request(dict(op="route", app=APP, gpu=self.targets[0]["id"], power="gaming"))["apps"][0]
        self.assertEqual((res["gpu"], res["power"]), (self.targets[0]["id"], "gaming"))
        text = self.local.read_text()
        self.assertIn("DRI_PRIME=pci-0000_03_00_0", text)
        self.assertIn("/usr/bin/slate-xtx-ctl run --power gaming -- /usr/bin/true", text)
        table = (self.root / "config/slate-display/gpu-assignments.json").read_text()
        self.assertIn('"gaming"', table)

        # Clearing both removes the override file cleanly.
        res = routing.request(dict(op="route", app=APP, gpu="", power=""))["apps"][0]
        self.assertEqual((res["gpu"], res["power"]), ("", ""))
        self.assertFalse(self.local.exists())

    def test_game_category_enables_peak_measurement_in_auto_mode(self):
        data = DATA + b"Categories=ArcadeGame;Game;\n"
        entry = routing.override(data, dict(id="auto"), False)
        self.assertIn(b"run --offload auto --game -- /usr/bin/true", entry)
        self.assertNotIn(b"--game", routing.override(DATA, dict(id="auto"), False))

    def test_coordinated_auto_offload(self):
        res = routing.request(dict(op="route", app=APP, gpu="auto", power=""))["apps"][0]
        self.assertEqual((res["gpu"], res["power"]), ("auto", ""))
        text = self.local.read_text()
        self.assertIn("/usr/bin/slate-xtx-ctl run --offload auto -- /usr/bin/true", text)
        self.assertNotIn("DRI_PRIME=", text)

        res = routing.request(dict(op="route", app=APP, gpu="auto", power="balanced"))["apps"][0]
        self.assertEqual((res["gpu"], res["power"]), ("auto", "balanced"))
        text = self.local.read_text()
        self.assertIn("/usr/bin/slate-xtx-ctl run --offload auto --power balanced -- /usr/bin/true", text)

        res = routing.request(dict(op="route", app=APP, gpu="", power=""))["apps"][0]
        self.assertEqual((res["gpu"], res["power"]), ("", ""))
        self.assertFalse(self.local.exists())

    def test_app_scope_and_executable(self):
        proc = self.root / "proc"
        pid = proc / "111"
        pid.mkdir(parents=True)
        group = pid / "cgroup"
        group.write_text("0::/user.slice/app.slice/app-gnome-org.example.Editor-123.scope\n")
        self.assertEqual(routing.running(self.apps, proc), {APP})
        group.write_text("0::/user.slice/app.slice/app-gnome-org.example.EditorPlus-123.scope\n")
        self.assertFalse(routing.running(self.apps, proc))
        (pid / "exe").symlink_to(Path("/usr/bin/true").resolve())
        self.assertEqual(routing.running(self.apps, proc), {APP})
        self.apps.append(("other.desktop", "Other", self.system))
        self.assertFalse(routing.running(self.apps, proc))



    def test_file_assignment_preserves_other_gpu_and_power_settings(self):
        routing.request(dict(op="route", app=APP, gpu=self.targets[0]["id"], power="gaming"))
        custom = self.root / "custom.desktop"
        custom.write_bytes(DATA.replace(b"/usr/bin/true", b"/usr/bin/false"))
        key = routing.request(dict(op="apps", file=str(custom)))["apps"][0]["id"]
        req = dict(op="route", file=str(custom), app=key, gpu=self.targets[1]["id"])
        self.assertEqual([row["id"] for row in routing.request(req)["apps"]], [key])
        index = self.root / "config/slate-display/gpu-assignments.json"
        saved = json.loads(index.read_text())
        self.assertEqual(saved["apps"], {APP: self.targets[0]["id"], key: self.targets[1]["id"]})
        self.assertEqual(saved["app_power"], {APP: "gaming"})
        self.assertEqual(saved["executables"][Path("/usr/bin/true").resolve().name], self.targets[0]["id"])
        req["gpu"] = ""
        routing.request(req)
        self.assertEqual(json.loads(index.read_text())["apps"], {APP: self.targets[0]["id"]})

    def test_index_write_failure_is_reported(self):
        (self.root / "config").touch()
        with self.assertRaises(OSError):
            self.select(0)

    def test_file_executable(self):
        exe = self.root / 'Test "app" 100% $ok'
        exe.write_text("#!/bin/sh\nexit 1\n")
        exe.chmod(0o755)
        req = dict(op="apps", file=str(exe))
        app = routing.request(req)["apps"][0]
        dest = self.local.parent / app["id"]
        self.assertFalse(dest.exists())
        req.update(op="route", app=app["id"], gpu=self.targets[0]["id"])
        routing.request(req)
        routing.subprocess.run(["desktop-file-validate", str(dest)], check=True)
        self.assertIn("DRI_PRIME", dest.read_text())
        req["gpu"] = self.targets[1]["id"]
        routing.request(req)
        self.assertEqual(dest.read_text().count("DRI_PRIME"), 1)
        req["gpu"] = ""
        routing.request(req)
        self.assertFalse(dest.exists())
        self.assertTrue(exe.exists())

    def test_file_launcher_and_batch(self):
        custom = self.root / "custom.desktop"
        custom.write_bytes(DATA)
        menu = self.root / "files.txt"
        menu.write_text(f"# Test\n{APP}\n{custom}\n{APP}\n")
        req = dict(op="apps", file=str(menu))
        rows = routing.request(req)["apps"]
        self.assertEqual(len(rows), 2)
        self.assertFalse(self.local.parent.exists())
        key = next(row["id"] for row in rows if row["id"] != APP)
        req.update(op="route", app=key, gpu=self.targets[0]["id"])
        routing.request(req)
        self.assertTrue((self.local.parent / key).exists())
        self.assertFalse(self.local.exists())
        self.assertEqual(custom.read_bytes(), DATA)
        menu.write_text("echo arbitrary command\n")
        with self.assertRaises(ValueError):
            routing.request(req)

    def test_cpu_core_dedication_and_limits(self):
        fake_cores = [
            dict(id=0, cpus=[0, 4]),
            dict(id=1, cpus=[1, 5]),
            dict(id=2, cpus=[2, 6]),
            dict(id=3, cpus=[3, 7]),
        ]
        with patch.object(routing, "cpu_cores", return_value=fake_cores):
            listed = routing.request(dict(op="apps"))
            self.assertEqual(listed["cores"], fake_cores)

            # Cores-only assignment (more than 1 core, fewer than all).
            res = routing.request(dict(op="route", app=APP, gpu="", power="", cores=[2, 0]))["apps"][0]
            self.assertEqual((res["gpu"], res["power"], res["cores"]), ("", "", [0, 2]))
            text = self.local.read_text()
            self.assertIn("/usr/bin/slate-xtx-ctl run --cpus 0,2,4,6 -- /usr/bin/true", text)
            saved = json.loads((self.root / "config/slate-display/gpu-assignments.json").read_text())
            self.assertEqual(saved["app_cores"], {APP: [0, 2]})
            self.assertEqual(saved["executable_cpus"][Path("/usr/bin/true").resolve().name], "0,2,4,6")

            # Combined GPU + Power + 3 cores (max allowed on 4-core CPU).
            res = routing.request(dict(op="route", app=APP, gpu=self.targets[0]["id"],
                                       power="gaming", cores=[0, 1, 3]))["apps"][0]
            self.assertEqual((res["gpu"], res["power"], res["cores"]),
                             (self.targets[0]["id"], "gaming", [0, 1, 3]))
            text = self.local.read_text()
            self.assertIn("DRI_PRIME=pci-0000_03_00_0", text)
            self.assertIn("/usr/bin/slate-xtx-ctl run --power gaming --cpus 0,1,3,4,5,7 -- /usr/bin/true", text)

            # Flatpak with dedicated CPU cores wraps flatpak run with slate-xtx-ctl --cpus.
            fp = routing.override(DATA.replace(b"/usr/bin/true", b"/usr/bin/flatpak run app.name"),
                                  self.targets[0], False, "", [1, 2], fake_cores)
            self.assertIn(b"/usr/bin/slate-xtx-ctl run --cpus 1,2,5,6 -- /usr/bin/flatpak run --env=DRI_PRIME=pci-0000_03_00_0 app.name", fp)

            # Selecting all cores is rejected.
            with self.assertRaises(ValueError):
                routing.request(dict(op="route", app=APP, gpu="", power="", cores=[0, 1, 2, 3]))

            # Out-of-range core is rejected.
            with self.assertRaises(ValueError):
                routing.request(dict(op="route", app=APP, gpu="", power="", cores=[4]))

            # Clearing all settings removes the local override file.
            res = routing.request(dict(op="route", app=APP, gpu="", power="", cores=[]))["apps"][0]
            self.assertEqual((res["gpu"], res["power"], res["cores"]), ("", "", []))
            self.assertFalse(self.local.exists())

        # Single-core CPU cannot dedicate any core (never all of them).
        with patch.object(routing, "cpu_cores", return_value=[dict(id=0, cpus=[0])]):
            with self.assertRaises(ValueError):
                routing.request(dict(op="route", app=APP, gpu="", power="", cores=[0]))

    def test_cpu_core_topology_detection(self):
        sys_cpu = self.root / "sys_cpu"
        sys_cpu.mkdir()
        (sys_cpu / "online").write_text("0-7\n")
        for cpu in range(8):
            topo = sys_cpu / f"cpu{cpu}" / "topology"
            topo.mkdir(parents=True)
            (topo / "physical_package_id").write_text("0\n")
            (topo / "core_id").write_text(f"{cpu % 4}\n")
        self.assertEqual(routing.cpu_cores(sys_cpu), [
            dict(id=0, cpus=[0, 4]),
            dict(id=1, cpus=[1, 5]),
            dict(id=2, cpus=[2, 6]),
            dict(id=3, cpus=[3, 7]),
        ])


class TestGPUs(unittest.TestCase):
    def test_multiple_discrete_devices(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for n in range(3):
                node = f"renderD{128+n}"
                pci = root / f"0000:0{n}:00.0"
                pci.mkdir()
                (pci / "class").write_text("0x030200")
                (pci / "vendor").write_text("0x8086")
                (pci / "device").write_text("0x1234")
                (pci / "driver").symlink_to(root)
                (root / node).mkdir()
                (root / node / "device").symlink_to(pci)
                (root / "dev").mkdir(exist_ok=True)
                if n != 2:
                    (root / "dev" / node).touch()
            with patch.object(routing.subprocess, "check_output", side_effect=FileNotFoundError):
                devices = routing.gpus(root, root / "dev")
            self.assertEqual(len(devices), 2)
            self.assertEqual(
                devices[1]["env"],
                [
                    "DRI_PRIME=pci-0000_01_00_0",
                    "MESA_VK_DEVICE_SELECT=8086:1234!",
                    "SLATE_XTX_FORCE_GPU=0000:01:00.0",
                ],
            )
