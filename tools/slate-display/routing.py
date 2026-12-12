"""Opt-in desktop launcher overrides. Never change the session environment."""
import base64
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from gi.repository import Gio, GLib, GioUnix

MARK = b"# Slate-GPU-v1 "
BDF = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]")


def gpus(drm=Path("/sys/class/drm"), dev=Path("/dev/dri")):
    devices = {}
    for node in drm.glob("renderD[0-9]*"):
        try:
            pci = (node / "device").resolve(strict=True)
            if not BDF.fullmatch(pci.name) or not os.access(dev / node.name, os.R_OK | os.W_OK):
                continue
            driver = (pci / "driver").resolve(strict=True).name
            if not (pci / "class").read_text().startswith("0x03"):
                continue
            model = " ".join((pci / k).read_text().strip() for k in ("vendor", "device"))
            devices[pci.name] = (driver, model)
        except OSError:
            continue
    names = {}
    try:
        for line in subprocess.check_output(["/usr/bin/lspci", "-D"], timeout=2,
                                            text=True, errors="replace").splitlines():
            addr, _, label = line.partition(" ")
            model = label.partition(": ")[2].split(" (rev ")[0]
            # pci.ids usually places the retail name in the last bracket pair.
            names[addr] = model.rsplit("[", 1)[-1].rstrip("]") if model.endswith("]") else model
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        amd = {}
        for line in Path("/usr/share/libdrm/amdgpu.ids").read_text().splitlines():
            fields = [field.strip() for field in line.split(",", 2)]
            if len(fields) == 3:
                amd[tuple(fields[:2])] = fields[2]
        for addr, (_, ids) in devices.items():
            if ids.startswith("0x1002 "):
                revision = (Path("/sys/bus/pci/devices") / addr / "revision").read_text().strip()
                key = (ids.split()[1][2:].upper(), revision[2:].upper())
                if key in amd:
                    names[addr] = amd[key]
    except OSError:
        pass
    nvidia = sum(d == "nvidia" for d, _ in devices.values())
    result = []
    for addr, (driver, model) in sorted(devices.items()):
        if driver == "nvidia":
            # The proprietary offload switch alone cannot identify one of several cards.
            if nvidia != 1:
                continue
            env = ["__NV_PRIME_RENDER_OFFLOAD=1", "__GLX_VENDOR_LIBRARY_NAME=nvidia",
                   "__VK_LAYER_NV_optimus=NVIDIA_only"]
        else:
            env = ["DRI_PRIME=pci-" + addr.replace(":", "_").replace(".", "_")]
        result.append(dict(id=addr, name=names.get(addr) or f"{driver} {model}", env=env))
    return result


def applications():
    for app in Gio.AppInfo.get_all():
        key = app.get_id()
        if (not isinstance(app, GioUnix.DesktopAppInfo) or not key or "/" in key
                or key == "io.github.NullMagic2.SlateDisplay.desktop"
                or not key.endswith(".desktop") or not app.should_show()
                or not app.get_string("Exec") or not app.get_filename()):
            continue
        yield key, app.get_display_name(), Path(app.get_filename())


def original(data):
    if not data.startswith(MARK):
        return "", data
    try:
        header, body = data[len(MARK):].split(b"\n", 1)
        addr, checksum, backup = header.split(b" ")
        if (BDF.fullmatch(addr.decode()) and
                hashlib.sha256(addr + backup + body).hexdigest().encode() == checksum):
            return addr.decode(), None if backup == b"-" else base64.b64decode(backup, validate=True)
    except ValueError:
        pass
    raise ValueError("The launcher changed outside Slate. Check the local file.")


def override(data, gpu, local):
    body = []
    group = False
    found = False
    for line in data.decode().splitlines(keepends=True):
        if line.strip().startswith("["):
            group = line.strip() == "[Desktop Entry]" or line.strip().startswith("[Desktop Action ")
        key, sep, command = line.partition("=")
        if group and sep:
            if key.strip() == "Exec" and command.strip():
                found = True
                command = command.lstrip()
                flatpak = re.match(r"((?:/usr/bin/)?flatpak\s+run\s+)", command)
                if flatpak:
                    args = " ".join("--env=" + item for item in gpu["env"])
                    command = flatpak[1] + args + " " + command[flatpak.end():]
                else:
                    command = "/usr/bin/env " + " ".join(gpu["env"]) + " " + command
                line = "Exec=" + command
            elif key.strip() in ("DBusActivatable", "PrefersNonDefaultGPU", "X-KDE-RunOnDiscreteGpu"):
                line = key.strip() + "=false\n"
        body.append(line)
    if not found:
        raise ValueError("Missing launcher command.")
    body = "".join(body).encode()
    addr = gpu["id"].encode()
    backup = base64.b64encode(data) if local else b"-"
    checksum = hashlib.sha256(addr + backup + body).hexdigest().encode()
    return MARK + b" ".join((addr, checksum, backup)) + b"\n" + body


def assign(dest, source, gpu):
    if dest.is_symlink():
        raise ValueError("This launcher is a symbolic link.")
    exists = dest.exists()
    standalone = dest.name.startswith("slate-file-") and bool(re.fullmatch(r"slate-file-[a-f0-9]{24}\.desktop", dest.name))
    data = dest.read_bytes() if exists else (source if isinstance(source, bytes) else source.read_bytes())
    current, saved = original(data)
    if standalone and exists and not current:
        raise ValueError("The launcher changed outside Slate. Check the local file.")
    if not gpu:
        if not current or not exists:
            return
        if saved is None or standalone:
            dest.unlink()
            return
        updated = saved
    else:
        # A generated system override has no local backup. Strip its own prefix
        # by reading the system entry afresh when changing the target.
        if saved is None:
            system = next((p for folder in GLib.get_system_data_dirs()
                           if (p := Path(folder) / "applications" / dest.name).is_file()), None)
            if not system:
                raise ValueError("Restore system default before changing GPU.")
            saved = system.read_bytes()
            updated = override(saved, gpu, False)
        else:
            updated = override(saved, gpu, exists or standalone)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as temp:
        path = Path(temp.name)
        try:
            temp.write(updated)
            temp.flush()
            if exists:
                os.fchmod(temp.fileno(), dest.stat().st_mode & 0o777)
                if dest.read_bytes() != data:
                    raise ValueError("The launcher changed outside Slate. Check the local file.")
                os.replace(path, dest)
            else:
                os.link(path, dest)
        finally:
            path.unlink(missing_ok=True)


def running(launchers, proc=Path("/proc")):
    """Match this user's systemd app units or unambiguous executable paths.
    Never read process arguments or environment variables.
    """
    ids = {key[:-8]: key for key, _, _ in launchers}
    binaries = {}
    for key, _, file in launchers:
        try:
            app = GioUnix.DesktopAppInfo.new_from_filename(str(file))
            if not app:
                continue
            _, args = GLib.shell_parse_argv(app.get_string("Exec"))
            if Path(args[0]).name == "env":
                args = args[1:]
                while args and "=" in args[0]:
                    args = args[1:]
            if not args or Path(args[0]).name in {
                    "flatpak", "snap", "env", "sh", "bash", "java", "node", "python", "python3", "wine"}:
                continue
            exe = shutil.which(args[0])
            if exe:
                binaries.setdefault(Path(exe).resolve(), set()).add(key)
        except (GLib.Error, OSError, ValueError, TypeError, IndexError):
            continue

    result = set()
    for pid in proc.glob("[0-9]*"):
        try:
            if pid.stat().st_uid != os.getuid():
                continue
            units = (pid / "cgroup").read_text().strip().split("/")
            for unit in units:
                if not unit.startswith("app-"):
                    continue
                name = re.sub(r"\.(scope|service)$", "", unit[4:])
                name = re.sub(r"(?:-|@)(?:[0-9]+|[a-f0-9]{32})$", "", name)
                name = name.removeprefix("gnome-").removeprefix("flatpak-").removeprefix("KDE-")
                name = name.replace("\\x2d", "-")
                if name in ids:
                    result.add(ids[name])
            matches = binaries.get((pid / "exe").readlink(), ())
            if len(matches) == 1:
                result.update(matches)
        except OSError:
            continue  # Process exited or is protected.
    return result


def file_choices(path, launchers):
    """Resolve user-selected files into candidates. Selection alone writes nothing."""
    by_id = {key: (key, name, source) for key, name, source in launchers}
    by_path = {source.resolve(): key for key, _, source in launchers}
    choices = {}
    entries = [str(path)]
    if path.suffix.lower() == ".txt":
        if not path.is_file() or path.stat().st_size > 65536:
            raise ValueError("Invalid application list.")
        entries = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines()
                   if line.strip() and not line.lstrip().startswith("#")]
    if not 1 <= len(entries) <= 256:
        raise ValueError("Invalid application list.")
    for entry in entries:
        if entry in by_id:
            choices[entry] = by_id[entry]
            continue
        source = Path(entry)
        if not source.is_absolute() or not source.is_file() or any(ord(c) < 32 for c in entry):
            raise ValueError("Choose a desktop launcher, executable or text list.")
        key = by_path.get(source.resolve())
        if source.suffix == ".desktop" and source.name in by_id:
            # A per-user override may already shadow the selected system entry.
            if any(source == Path(root) / "applications" / source.name
                   for root in GLib.get_system_data_dirs()):
                key = source.name
        if key is not None:
            choices[key] = by_id[key]
            continue
        # Standalone files get a distinct menu shortcut only after GPU selection.
        if source.suffix == ".desktop":
            if source.stat().st_size > 1048576:
                raise ValueError("Invalid desktop launcher.")
            try:
                app = GioUnix.DesktopAppInfo.new_from_filename(entry)
            except (TypeError, GLib.Error):
                app = None
            if not app or not app.get_string("Exec") or not app.should_show():
                raise ValueError("Invalid desktop launcher.")
            name = app.get_display_name()
            content = source.read_bytes()
        elif os.access(source, os.X_OK):
            name = source.name
            # Escape Exec quoting first, then GLib key-file escaping.
            arg = re.sub(r'(["`$\\])', r'\\\1', entry).replace("%", "%%")
            kf = GLib.KeyFile.new()
            for k, v in {"Type": "Application", "Name": name, "Exec": f'"{arg}"',
                         "Icon": "application-x-executable", "Terminal": "false"}.items():
                kf.set_string("Desktop Entry", k, v)
            content = kf.to_data()[0].encode()
        else:
            raise ValueError("Choose a desktop launcher, executable or text list.")
        key = "slate-file-" + hashlib.sha256(entry.encode() + content).hexdigest()[:24] + ".desktop"
        choices[key] = (key, name, content)
    return list(choices.values())


def request(req):
    folder = Path(GLib.get_user_data_dir()) / "applications"
    targets = gpus()
    rows = []
    changed = False
    launchers = list(applications())
    if req.get("file"):
        launchers = file_choices(Path(req["file"]), launchers)
    active = running(launchers) if req.get("running") else set()
    for key, name, source in launchers:
        dest = folder / key
        if req["op"] == "route" and req["app"] == key:
            target = next((g for g in targets if g["id"] == req["gpu"]), None)
            if target is None and req["gpu"] != "":
                raise ValueError("GPU unavailable. Reopen the list.")
            assign(dest, source, target)
            changed = True
            if target is None and not req.get("file") and key.startswith("slate-file-") and not dest.exists():
                continue
        try:
            gpu = original(dest.read_bytes())[0] if dest.is_file() else ""
        except (OSError, ValueError):
            gpu = "?"
        rows.append(dict(id=key, name=name, gpu=gpu, running=key in active))
    if req["op"] == "route" and not changed:
        raise ValueError("Application unavailable. Reopen the list.")
    return dict(apps=sorted(rows, key=lambda a: (not a["gpu"], a["name"].casefold())),
                gpus=[dict(id=g["id"], name=g["name"]) for g in targets])
