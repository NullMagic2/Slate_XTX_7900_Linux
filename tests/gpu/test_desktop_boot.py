#!/usr/bin/env python3
"""Exercise package lifecycle, PCI selection and the boot fallback in a fake root."""
from pathlib import Path
import os
import re
import subprocess
import tempfile
import tomllib

repo = Path(__file__).resolve().parents[2]
version = tomllib.loads((repo / "Cargo.toml").read_text())["package"]["version"].removesuffix(".0")
boot = repo / "packaging/boot"
deb = repo / "packaging/debian"
addr = "0000:03:00.0"
token = f"slate.xtx={addr},0x1da2,0x471e"
with tempfile.TemporaryDirectory() as work:
    root = Path(work)
    def write(name, text="", mode=0o644):
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        p.chmod(mode)
        return p

    def stage(src, name):
        # All mutable absolute paths go into the fixture. Stub privileged programs too.
        text = src.read_text().replace("@VERSION@", version)
        text = re.sub(r"(?<![\w/])/(?:sys|etc|boot|run|var/lib|lib/modules|usr/lib|usr/src|proc)(?=/|\b)",
                      lambda m: work + m[0], text)
        return write(name, text, 0o755)

    env = dict(os.environ, PATH=f"{work}/bin:/usr/bin:/bin", ROOT=work,
               GRUB_DEFAULT="0", GRUB_CMDLINE_LINUX_DEFAULT="quiet splash")
    def run(path, *args, ok=True, **extra):
        result = subprocess.run([path, *args], env={**env, **extra}, text=True, capture_output=True)
        assert bool(result.returncode == 0) == ok, (path, result.stdout, result.stderr)
        return result.stdout

    for cmd in ("dkms", "systemctl", "udevadm", "update-initramfs"):
        write("bin/" + cmd, f'#!/bin/sh\necho "{cmd} $*" >> "$ROOT/calls"\n', 0o755)
    write("bin/update-grub", '''#!/bin/sh
"$ROOT/etc/grub.d/09_slate_xtx" > "$ROOT/boot/grub/grub.cfg"
echo "menuentry 'Ubuntu' { true; }" >> "$ROOT/boot/grub/grub.cfg"
''', 0o755)
    write("etc/grub.d/10_linux", '''#!/bin/sh
echo "menuentry 'Ubuntu' {"
echo "  linux /vmlinuz root=UUID=123 $GRUB_CMDLINE_LINUX_DEFAULT"
echo '  initrd /initrd'
echo '}'
echo 'submenu "Advanced options" {'
echo '}'
''', 0o755)
    write("bin/modprobe", '''#!/bin/sh
echo "$1" >> "$ROOT/modules"
[ "$1" != slate_xtx_7900 ] || [ "$MODE" != missing ] || exit 1
[ "$MODE" != failed_probe ] || exit 0
ln -s "$ROOT/sys/bus/pci/drivers/$1" "$ROOT/sys/bus/pci/devices/0000:03:00.0/driver"
''', 0o755)
    write("sys/module/slate_xtx_7900/parameters/runpm", "-1\n")
    for driver in ("amdgpu", "slate_xtx_7900"):
        (root / "sys/bus/pci/drivers" / driver).mkdir(parents=True)
    for path in ("run/systemd/system", "run/udev"):
        (root / path).mkdir(parents=True)
    write("lib/modules/" + os.uname().release + "/build/Makefile")
    write("boot/initrd.img-" + os.uname().release)
    cfg = write("boot/grub/grub.cfg")
    early = stage(boot / "00-slate-xtx", "init-top/00-slate-xtx")
    activate = stage(boot / "activate", "usr/lib/slate-xtx-7900/activate")
    detect = stage(boot / "detect", "usr/lib/slate-xtx-7900/detect")
    grub = stage(boot / "09_slate_xtx", "etc/grub.d/09_slate_xtx")
    postinst, prerm, postrm = [stage(deb / x, x) for x in ("postinst", "prerm", "postrm")]
    rule = "71-slate-xtx-test-mutter-ignore.rules"
    ignore = write("etc/udev/rules.d/" + rule, (repo / "tests/gpu" / rule).read_text())
    def card(bdf, device):
        path = "sys/bus/pci/devices/" + bdf
        for key, value in dict(vendor="0x1002", device=device, subsystem_vendor="0x1da2",
                               subsystem_device="0x471e", mem_info_vram_total="25753026560",
                               boot_vga="1", driver_override="(null)").items():
            write(path + "/" + key, value + "\n")
        return root / path
    gpu = card(addr, "0x744c")
    integrated = card("0000:11:00.0", "0x15bf")
    driver = gpu / "driver"
    driver.symlink_to(root / "sys/bus/pci/drivers/amdgpu")
    override = gpu / "driver_override"
    marker = root / "run/slate-xtx-device"
    vram = gpu / "mem_info_vram_total"
    vram.write_text("21474836480\n")
    assert "manual mode" in run(postinst, "configure")
    assert ignore.exists()
    vram.write_text("25753026560\n")
    override.write_text("vfio-pci\n")
    run(detect, ok=False)
    override.write_text("(null)\n")
    assert "Reboot" in run(postinst, "configure")
    assert not ignore.exists() and Path(str(ignore) + ".disabled").exists()
    desktop, stock = cfg.read_text().split("menuentry ")[1:]
    assert token in desktop and "systemd.unit=" not in desktop
    assert "slate-xtx-7900-console" not in cfg.read_text()
    assert "Ubuntu" in stock and token not in stock and "systemd.unit=" not in stock
    assert run(grub, GRUB_DEFAULT="saved") == ""
    assert 'then set timeout=10' in cfg.read_text()
    driver.unlink()
    driver.symlink_to(root / "sys/bus/pci/drivers/slate_xtx_7900")
    override.write_text("slate_xtx_7900\n")
    vram.unlink()
    write("bin/slate-xtx-ctl", '#!/bin/sh\n[ "$*" = "--card 0000:03:00.0 query --vram-bytes" ] || exit 2\ncat "$ROOT/size"\n', 0o755)
    size = write("size", "21474836480\n")
    run(detect, ok=False)
    size.write_text("25753026560\n")
    calls = root / "calls"
    calls.write_text("")
    assert "Reboot" in run(postinst, "configure", "previous-version")
    steps = calls.read_text().splitlines()
    for operation in ("build", "install"):
        assert f"dkms {operation} --force -m slate-xtx-7900 -v {version} -k {os.uname().release}" in steps
    assert token in cfg.read_text() and driver.resolve().name == "slate_xtx_7900"
    vfio = root / "sys/bus/pci/drivers/vfio-pci"
    vfio.mkdir()
    driver.unlink()
    driver.symlink_to(vfio)
    override.write_text("vfio-pci\n")
    cmdline = write("proc/cmdline", "quiet slate.vfio=1\n")
    state = root / "var/lib/slate-xtx-7900/boot-device"
    saved = state.read_text()
    state.unlink()
    run(detect, ok=False)
    state.write_text(saved.replace("471e", "471f"))
    run(detect, ok=False)
    state.write_text(saved)
    cmdline.write_text("quiet\n")
    run(detect, ok=False)
    cmdline.write_text("quiet slate.vfio=1\n")
    assert "Reboot" in run(postinst, "configure", "previous-version")
    assert state.read_text() == saved and token in cfg.read_text()
    assert driver.resolve() == vfio and override.read_text() == "vfio-pci\n"
    driver.unlink()
    driver.symlink_to(root / "sys/bus/pci/drivers/amdgpu")
    override.write_text("(null)\n")
    vram.write_text("25753026560\n")
    if Path("/usr/bin/grub-script-check").exists():
        run("grub-script-check", cfg)
    assert "update-initramfs -u -k all" in (root / "calls").read_text()
    cmdline = write("proc/cmdline", token + "\n")
    run(early)
    assert not marker.exists()  # no unbind
    driver.unlink()
    for args in ("quiet splash", token + " recovery", token + " nomodeset",
                 token + " slate.reference=1", token.replace("471e", "471f")):
        cmdline.write_text(args + "\n")
        run(early)
        assert not marker.exists() and override.read_text() == "(null)\n"
    cmdline.write_text(token + "\n")
    other = card("0000:04:00.0", "0x744c")
    run(early)
    assert not marker.exists()
    (other / "device").write_text("0x9999\n")
    override.write_text("vfio-pci\n")
    run(early)
    assert not marker.exists()
    override.write_text("(null)\n")
    run(early)
    assert marker.read_text().strip() == addr and override.read_text().strip() == "slate_xtx_7900"
    assert (integrated / "driver_override").read_text().strip() == "(null)"
    assert "runpm=-1" in run(activate)
    assert driver.resolve().name == "slate_xtx_7900"
    driver.unlink()
    run(activate, MODE="failed_probe", ok=False)
    assert not driver.is_symlink() and override.read_text().strip() == "slate_xtx_7900"
    (root / "sys/module/slate_xtx_7900/parameters/runpm").unlink()
    (root / "sys/module/slate_xtx_7900/parameters").rmdir()
    (root / "sys/module/slate_xtx_7900").rmdir()
    run(activate, MODE="missing")
    assert driver.resolve().name == "amdgpu" and not override.read_text().strip()
    driver.unlink()
    driver.symlink_to(root / "sys/bus/pci/drivers/slate_xtx_7900")
    run(prerm, "remove")
    activate.unlink()
    run(postrm, "remove")
    assert token not in cfg.read_text() and "Ubuntu" in cfg.read_text()
    assert driver.resolve().name == "slate_xtx_7900"
    assert not (root / "var/lib/slate-xtx-7900/boot-device").exists()
    print("PASS desktop install, GRUB, early reservation, fallback, automatic PM and removal")
