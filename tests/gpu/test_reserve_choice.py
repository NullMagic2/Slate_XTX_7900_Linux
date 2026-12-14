#!/usr/bin/env python3
"""Exercise the real control command against temporary PCI and udev directories."""
import errno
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
        # Pressure flag alone offloads to iGPU even if instantaneous free looks higher.
        (card_dir / "mem_info_vram_used").write_text(f"{18 << 30}\n")
        (reserve / "vram_moves").write_text("evictions 1\nunder_pressure 1\n")
        target, picked, _ = ctl.choose_render_gpu(slot, "auto", 2 << 30)
        assert (target, picked) == ("igpu", igpu)
        # With coordinated mode off, auto stays on dGPU.
        shared.write_text("0\n")
        target, picked, _ = ctl.choose_render_gpu(slot, "auto", 2 << 30)
        assert (target, picked) == ("dgpu", slot)
    print("PASS dynamic coordinated GPU offload routing")
