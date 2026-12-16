#!/usr/bin/env python3
"""Exercise the real control command against temporary PCI and udev directories."""
import errno
import os
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

source = Path(__file__).resolve().parents[2] / "tools/slate-xtx-ctl/slate_xtx_ctl.py"
spec = importlib.util.spec_from_file_location("slate_ctl", source)
ctl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ctl)


def run(*args, refused=False):
    with patch.object(sys, "argv", ["slate-xtx-ctl", *args]):
        try:
            ctl.main()
        except SystemExit as error:
            assert refused and error.code, error
        else:
            assert not refused, args


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    ctl.DRIVER_DIR = root / "driver"
    ctl.RULES_DIR = root / "rules"
    ctl.MODULE_RESERVE = root / "parameter"
    ctl.MODULE_RESERVE.write_text("2048\n")
    slot = "0000:03:00.0"
    live = ctl.DRIVER_DIR / slot / "reserve/reserved_vram_mb"
    live.parent.mkdir(parents=True)
    live.write_text("2048\n")
    rule = ctl.rule_path(slot)
    run("set-reserved", "512")
    assert live.read_text() == "512\n"
    saved = rule.read_text()
    assert saved == ('ACTION=="bind", SUBSYSTEM=="pci", DRIVER=="slate_xtx_7900", '
                     'KERNEL=="0000:03:00.0", ATTR{reserve/reserved_vram_mb}="512"\n')
    subprocess.run(["udevadm", "verify", rule], check=True)
    run("set-reserved", "1024", "--temporary")
    assert live.read_text() == "1024\n" and rule.read_text() == saved
    for value in ("511", "0", "-1", "1024M", "512\n", "999999999999999999999"):
        run("set-reserved", value, refused=True)
    run("set-reserved", "default", "--temporary", refused=True)
    with patch.object(Path, "write_text", side_effect=OSError(errno.ENOSPC, "kernel refused")):
        run("set-reserved", "24000", refused=True)
    with patch.object(Path, "replace", side_effect=OSError(errno.EROFS, "read-only")):
        run("set-reserved", "1536", refused=True)
    assert list(ctl.RULES_DIR.iterdir()) == [rule]
    assert live.read_text() == "1024\n" and rule.read_text() == saved
    other = "0000:04:00.0"
    second = ctl.DRIVER_DIR / other / "reserve/reserved_vram_mb"
    second.parent.mkdir(parents=True)
    second.write_text("2048\n")
    run("set-reserved", "1024", refused=True)
    run("--card", other, "set-reserved", "768")
    assert second.read_text() == "768\n" and rule.read_text() == saved
    run("--card", slot, "set-reserved", "1536")
    assert rule.read_text().endswith('="1536"\n')
    ctl.MODULE_RESERVE.write_text("1792\n")
    run("--card", slot, "set-reserved", "default")
    assert live.read_text() == "1792\n" and not rule.exists()
    assert ctl.rule_path(other).exists() and second.read_text() == "768\n"
    print("PASS persistence, temporary override, validation, rollback, card isolation and reset")

    # BIOS-off, a second dGPU, or a missing render node cannot enable coordination.
    import ctypes
    import struct
    ctl.DRM_DIR = root / "drm"
    ctl.DRI_DIR = root / "dri"
    ctl.DRI_DIR.mkdir()
    reserve = live.parent
    shared = reserve / "shared_gui_mb"
    shared.write_text("0\n")
    ctl.MODULE_RESERVE.write_text("2048\n")
    live.write_text("2048\n")
    assert not ctl.integrated_gpu()
    run("--card", slot, "set-gui", "shared", "4096", refused=True)
    run("--card", slot, "init-gui")
    assert shared.read_text() == "0\n"
    (ctl.DRM_DIR / "renderD128/device").mkdir(parents=True)
    (ctl.DRM_DIR / "renderD128/device/driver").symlink_to("/sys/bus/pci/drivers/amdgpu")
    assert not ctl.integrated_gpu()
    (ctl.DRI_DIR / "renderD128").touch()
    def reply(fd, op, query):
        assert op == 0x40206445
        addr, size, kind = struct.unpack("<QII16x", query)
        assert size == 144 and kind == 0x16
        ctypes.c_uint64.from_address(addr + 136).value = 1

    with patch.object(ctl.fcntl, "ioctl", return_value=0):
        assert not ctl.integrated_gpu()
    with patch.object(ctl.fcntl, "ioctl", side_effect=reply):
        assert ctl.integrated_gpu()
        run("--card", slot, "init-gui")
        assert shared.read_text() == "4096\n"
        run("--card", slot, "set-gui", "shared", "512")
        assert shared.read_text() == "512\n"
        subprocess.run(["udevadm", "verify", rule], check=True)
        assert "set-gui shared 512 --temporary" in rule.read_text()
        shared.write_text("0\n")
        run("--card", slot, "init-gui")
        assert shared.read_text() == "512\n"
        for value in ("0", "511", "8193", "-1"):
            run("--card", slot, "set-gui", "shared", value, refused=True)
        with patch.object(Path, "replace", side_effect=OSError(errno.EROFS, "read-only")):
            try:
                ctl.set_reserved(slot, "1024", False, True)
            except OSError:
                pass
        assert shared.read_text() == "512\n"
    (ctl.DRI_DIR / "renderD128").unlink()
    shared.write_text("0\n")
    run("--card", slot, "init-gui")
    assert shared.read_text() == "0\n"
    run("--card", slot, "set-gui", "vram", "1024")
    assert live.read_text() == "1024\n"
    assert "reserved_vram_mb" in rule.read_text()
    with patch.object(ctl, "integrated_gpu", return_value=True):
        run("--card", slot, "init-gui")
        assert shared.read_text() == "0\n"
    print("PASS gated hybrid detection, saved preferences, BIOS changes and VRAM fallback")

    # Dynamic launch-time GPU routing in coordinated mode.
    ctl.PCI_DIR = root / "pci"
    igpu = "0000:11:00.0"
    for pci_slot, ven, dev in ((slot, "0x1002", "0x744c"), (igpu, "0x1002", "0x15bf")):
        (ctl.PCI_DIR / pci_slot).mkdir(parents=True, exist_ok=True)
        (ctl.PCI_DIR / pci_slot / "vendor").write_text(f"{ven}\n")
        (ctl.PCI_DIR / pci_slot / "device").write_text(f"{dev}\n")
    card_dir = ctl.DRIVER_DIR / slot
    (card_dir / "mem_info_vram_total").write_text(f"{24 << 30}\n")
    (card_dir / "mem_info_vram_used").write_text(f"{4 << 30}\n")
    (reserve / "vram_moves").write_text("evictions 0\nunder_pressure 0\n")
    shared.write_text("4096\n")
    with patch.object(ctl, "integrated_gpu", return_value=igpu):
        # Plenty of free VRAM -> stays on dGPU.
        target, picked, _ = ctl.choose_render_gpu(slot, "auto", 2 << 30)
        assert (target, picked) == ("dgpu", slot)
        assert ctl.gpu_env(picked) == {
            "DRI_PRIME": "pci-0000_03_00_0",
            "MESA_VK_DEVICE_SELECT": "1002:744c!",
        }
        # Free VRAM below requested threshold -> dynamically offloads to iGPU.
        (card_dir / "mem_info_vram_used").write_text(f"{23 << 30}\n")
        target, picked, _ = ctl.choose_render_gpu(slot, "auto", 2 << 30)
        assert (target, picked) == ("igpu", igpu)
        assert ctl.gpu_env(picked) == {
            "DRI_PRIME": "pci-0000_11_00_0",
            "MESA_VK_DEVICE_SELECT": "1002:15bf!",
        }
        # Explicit dgpu override still targets dGPU even when tight.
        target, picked, _ = ctl.choose_render_gpu(slot, "dgpu", 2 << 30)
        assert (target, picked) == ("dgpu", slot)
        # A current pressure signal takes priority over an estimated working set.
        (card_dir / "mem_info_vram_used").write_text(f"{21 << 30}\n")
        (reserve / "vram_moves").write_text("evictions 1\nunder_pressure 1\n")
        assert ctl.choose_render_gpu(slot, "auto", 2 << 30)[:2] == ("igpu", igpu)
        assert ctl.choose_render_gpu(slot, "auto", 4 << 30)[:2] == ("igpu", igpu)
        # The kernel's ordinary-client budget is authoritative, even if raw free is higher.
        (reserve / "vram_moves").write_text(f"launch_vram_bytes {2 << 30}\nunder_pressure 1\n")
        assert ctl.choose_render_gpu(slot, "auto", 2 << 30)[:2] == ("igpu", igpu)
        assert ctl.choose_render_gpu(slot, "auto", (2 << 30) + 1)[:2] == ("igpu", igpu)
        assert ctl.choose_render_gpu(slot, "auto", 4 << 30, forced=slot)[:2] == ("dgpu", slot)
        assert ctl.choose_render_gpu(slot, "auto", 1 << 30, forced=igpu)[:2] == ("igpu", igpu)
        route = ctl.desktop_route(slot, igpu)
        assert route == "pci-0000_11_00_0"
        ctl.publish_route(root, route)
        assert "pci-0000_11_00_0" in (root / "99-slate.conf").read_text()
        (reserve / "vram_moves").write_text(f"under_pressure 1\nlaunch_vram_bytes {8 << 30}\n")
        assert ctl.choose_render_gpu(slot, "auto", 1)[:2] == ("igpu", igpu)
        assert ctl.desktop_route(slot, igpu) == route
        (reserve / "vram_moves").write_text(f"under_pressure 0\nlaunch_vram_bytes {8 << 30}\n")
        assert ctl.desktop_route(slot, igpu) is None
        ctl.publish_route(root, None)
        assert "device_id" not in (root / "99-slate.conf").read_text()
        with patch.object(ctl, "integrated_gpu", return_value=None):
            assert ctl.choose_render_gpu(slot, "auto", 4 << 30)[:2] == ("dgpu", slot)
        with patch.dict(os.environ, {"XDG_CACHE_HOME": str(root), "SteamAppId": "123"}):
            cache = ctl.game_cache(["proton"], False)
            assert ctl.game_budget(cache, None, 0) == 4 << 30
            cache.parent.mkdir(parents=True)
            cache.write_text(str(1536 << 20))
            assert ctl.game_budget(cache, None, 0) == 1536 << 20
            assert ctl.game_budget(cache, "5G", 0) == 5 << 30
            assert ctl.game_budget(cache, "1G", 2 << 30) == 2 << 30
            os.environ["SteamAppId"] = "456"
            assert ctl.game_cache(["proton"], False) != cache
        clients = "header\n77 1 0 0 512 0 256 256\n78 1 0 0 768 0 0 0\n80 1 0 0 333 0 0 0\n"
        assert ctl.game_usage(clients, {"77", "78"}) == 1536 << 20
        (reserve / "vram_moves").write_text("under_pressure 0\n")
        # Moderate usage (16/24 GiB = 66%, 8 GiB free) keeps apps on the dGPU.
        (card_dir / "mem_info_vram_used").write_text(f"{16 << 30}\n")
        target, picked, _ = ctl.choose_render_gpu(slot, "auto", 4 << 30)
        assert (target, picked) == ("dgpu", slot)
        # With coordinated mode off, auto stays on dGPU.
        (card_dir / "mem_info_vram_used").write_text(f"{21 << 30}\n")
        shared.write_text("0\n")
        target, picked, _ = ctl.choose_render_gpu(slot, "auto", 2 << 30)
        assert (target, picked) == ("dgpu", slot)
    print("PASS dynamic coordinated GPU offload routing")

    # Power plans, dynamic power save toggle, custom power caps and reset.
    perf = card_dir / "power_dpm_force_performance_level"
    prof = card_dir / "pp_power_profile_mode"
    hwmon = card_dir / "hwmon/hwmon0"
    hwmon.mkdir(parents=True)
    perf.write_text("auto\n")
    prof.write_text(" 0 BOOTUP_DEFAULT*:\n 1 3D_FULL_SCREEN :\n 2   POWER_SAVING :\n 5        COMPUTE :\n")
    (hwmon / "power1_average").write_text("42000000\n")
    (hwmon / "power1_cap").write_text("303000000\n")
    (hwmon / "power1_cap_min").write_text("272000000\n")
    (hwmon / "power1_cap_max").write_text("350000000\n")
    (hwmon / "power1_cap_default").write_text("303000000\n")
    (hwmon / "temp1_input").write_text("50000\n")
    (hwmon / "temp2_input").write_text("57000\n")
    (hwmon / "fan1_input").write_text("0\n")
    (hwmon / "pwm1_enable").write_text("1\n")

    def sync_profile():
        chosen = int(prof.read_text().strip())
        lines = []
        for idx, name in ((0, "BOOTUP_DEFAULT"), (1, "3D_FULL_SCREEN"), (2, "POWER_SAVING"), (5, "COMPUTE")):
            mark = "*" if idx == chosen else " "
            lines.append(f"{idx:2d} {name:>14s}{mark}:")
        prof.write_text("\n".join(lines) + "\n")

    run("--card", slot, "init-power")
    sync_profile()
    assert perf.read_text() == "auto\n"
    assert prof.read_text().splitlines()[0].endswith("*:")
    assert (hwmon / "pwm1_enable").read_text() == "2\n"
    state = ctl.power_state(slot)
    assert state["dynamic"] is True and state["plan"] == "balanced" and state["profile"] == 0 and state["cap_w"] == 303

    # Power Saver uses profile 2 (POWER_SAVING) and preserves its plan even with a custom cap (290 W).
    run("--card", slot, "set-power", "on", "power-saver", "290")
    sync_profile()
    assert perf.read_text() == "auto\n"
    assert (hwmon / "power1_cap").read_text() == "290000000\n"
    prule = ctl.power_rule_path(slot)
    subprocess.run(["udevadm", "verify", prule], check=True)
    state = ctl.power_state(slot)
    assert state["dynamic"] is True and state["plan"] == "power-saver" and state["profile"] == 2 and state["cap_w"] == 290

    # Dynamic power save off + Gaming -> profile_peak + profile 1.
    run("--card", slot, "set-power", "off", "gaming", "default")
    sync_profile()
    assert perf.read_text() == "profile_peak\n"
    assert (hwmon / "power1_cap").read_text() == "303000000\n"
    state = ctl.power_state(slot)
    assert state["dynamic"] is False and state["plan"] == "gaming"

    # Reset restores dynamic balanced default and deletes the custom power udev rule.
    run("--card", slot, "set-power", "reset")
    sync_profile()
    assert perf.read_text() == "auto\n" and not prule.exists()
    state = ctl.power_state(slot)
    assert state["dynamic"] is True and state["plan"] == "balanced" and state["cap_w"] == 303
    print("PASS power plans, dynamic power save toggle, custom power cap and reset")

    # Offline / amdgpu-boot configuration: gui-status and set-gui read/write the saved udev rule.
    ctl.DRIVER_DIR = root / "driver-unbound"
    ctl.BOOT_DEVICE = root / "boot-device"
    (ctl.PCI_DIR / slot / "subsystem_vendor").write_text("0x1da2\n")
    (ctl.PCI_DIR / slot / "subsystem_device").write_text("0x471e\n")
    (ctl.PCI_DIR / slot / "mem_info_vram_total").write_text(f"{24 << 30}\n")
    ctl.BOOT_DEVICE.write_text(f"{slot},0x1da2,0x471e\n")
    rule.unlink(missing_ok=True)
    with patch.object(ctl, "integrated_gpu", return_value=igpu):
        assert ctl.configured_cards() == [slot]
        state = ctl.gui_state(ctl.pick_gui_card(None))
        assert state == dict(
            card=slot, supported=True, integrated=True, integrated_card=igpu,
            shared=True, mib=4096, live=False,
        )
        run("--card", slot, "set-gui", "shared", "2048")
        subprocess.run(["udevadm", "verify", rule], check=True)
        assert "set-gui shared 2048 --temporary" in rule.read_text()
        state = ctl.gui_state(ctl.pick_gui_card(None))
        assert state["shared"] is True and state["mib"] == 2048 and state["live"] is False
        run("--card", slot, "set-gui", "vram", "1536")
        subprocess.run(["udevadm", "verify", rule], check=True)
        assert 'ATTR{reserve/reserved_vram_mb}="1536"' in rule.read_text()
        state = ctl.gui_state(ctl.pick_gui_card(None))
        assert state["shared"] is False and state["mib"] == 1536 and state["live"] is False
        run("--card", slot, "set-gui", "shared", "2048", "--temporary", refused=True)
    with patch.object(ctl, "integrated_gpu", return_value=None):
        run("--card", slot, "set-gui", "shared", "2048", refused=True)
        state = ctl.gui_state(ctl.pick_gui_card(None))
        assert state["supported"] is True and state["integrated"] is False and state["shared"] is False
    # Also works without boot-device when a single 24 GiB Navi 31 card is present in PCI sysfs.
    ctl.BOOT_DEVICE.unlink()
    assert ctl.configured_cards() == [slot]
    print("PASS offline/amdgpu-boot memory and shared system memory controls")

    # CPU core dedication via slate-xtx-ctl run --cpus enforces affinity and refuses selecting all CPUs.
    sys_cpu = root / "sys_cpu"
    sys_cpu.mkdir()
    (sys_cpu / "online").write_text("0-7\n")
    applied = []
    with patch.object(ctl.os, "sched_setaffinity", side_effect=lambda pid, mask: applied.append((pid, sorted(mask)))):
        assert ctl.apply_cpu_affinity("0,2,4,6", sys_cpu=sys_cpu) == [0, 2, 4, 6]
        assert applied == [(0, [0, 2, 4, 6])]
        for bad in ("0-7", "0,1,2,3,4,5,6,7", "bad"):
            try:
                ctl.apply_cpu_affinity(bad, sys_cpu=sys_cpu)
            except SystemExit:
                pass
            else:
                raise AssertionError(f"expected --cpus {bad!r} to be rejected")
    print("PASS dedicated CPU core affinity enforcement and never-all validation")
