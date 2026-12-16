"""Opt-in desktop launcher overrides. Never change the session environment."""
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from gi.repository import Gio, GLib, GioUnix

MARK = b"# Slate-GPU-v1 "
BDF = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]")
OOM_WRAPPER = "/usr/bin/choom -n 500 " if os.access("/usr/bin/choom", os.X_OK) else ""
POWER_PLANS = ("", "power-saver", "balanced", "gaming", "compute")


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
            parts = model.split()
            if len(parts) == 2 and all(p.startswith("0x") and len(p) > 2 for p in parts):
                vid = parts[0][2:].lower()
                did = parts[1][2:].lower()
                env.append(f"MESA_VK_DEVICE_SELECT={vid}:{did}!")
            env.append(f"SLATE_XTX_FORCE_GPU={addr}")
        result.append(dict(id=addr, name=names.get(addr) or f"{driver} {model}", env=env))
    return result


def parse_cpu_list(text):
    cpus = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, sep, hi_s = part.partition("-")
            if not sep or "-" in hi_s or not lo_s.isdigit() or not hi_s.isdigit():
                raise ValueError(f"Invalid CPU range: {part}")
            lo, hi = int(lo_s), int(hi_s)
            if lo > hi:
                raise ValueError(f"Invalid CPU range: {part}")
            cpus.extend(range(lo, hi + 1))
        else:
            if not part.isdigit():
                raise ValueError(f"Invalid CPU index: {part}")
            cpus.append(int(part))
    return sorted(set(cpus))


def cpu_cores(sys_cpu=Path("/sys/devices/system/cpu")):
    """Auto-detect physical CPU cores and their online logical threads."""
    try:
        online = parse_cpu_list((sys_cpu / "online").read_text().strip())
    except (OSError, ValueError):
        online = []
    if not online:
        online = list(range(os.cpu_count() or 1))
    groups = {}
    for cpu in online:
        topo = sys_cpu / f"cpu{cpu}" / "topology"
        try:
            pkg = int((topo / "physical_package_id").read_text().strip())
            core = int((topo / "core_id").read_text().strip())
            key = (pkg, core)
        except (OSError, ValueError):
            key = (0, cpu)
        groups.setdefault(key, []).append(cpu)
    ordered = sorted(groups.values(), key=lambda threads: threads[0])
    return [dict(id=idx, cpus=sorted(threads)) for idx, threads in enumerate(ordered)]


def validate_cores(cores, detected_cores):
    if cores is None or cores == "":
        return []
    if isinstance(cores, str):
        parsed = parse_cpu_list(cores)
    else:
        parsed = []
        for item in cores:
            if isinstance(item, bool) or not isinstance(item, int):
                raise ValueError("Invalid CPU core selection.")
            parsed.append(item)
        parsed = sorted(set(parsed))
    if not parsed:
        return []
    total = len(detected_cores)
    if total <= 1:
        raise ValueError("At least two CPU cores are required.")
    if any(c < 0 or c >= total for c in parsed):
        raise ValueError("CPU core unavailable. Reopen the list.")
    if len(parsed) >= total:
        raise ValueError("Leave at least one CPU core free for the system.")
    return parsed


def resolve_cpu_spec(selected_cores, detected_cores):
    cpus = []
    for idx in selected_cores:
        cpus.extend(detected_cores[idx]["cpus"])
    return ",".join(str(c) for c in sorted(set(cpus)))


def applications():
    for app in Gio.AppInfo.get_all():
        key = app.get_id()
        if (not isinstance(app, GioUnix.DesktopAppInfo) or not key or "/" in key
                or key == "io.github.NullMagic2.SlateDisplay.desktop"
                or not key.endswith(".desktop") or not app.should_show()
                or not app.get_string("Exec") or not app.get_filename()):
            continue
        yield key, app.get_display_name(), Path(app.get_filename())


def parse_tag(raw):
    text = raw.decode()
    cores = []
    if "#" in text:
        text, core_part = text.split("#", 1)
        if not core_part or not re.fullmatch(r"[0-9]+(?:,[0-9]+)*", core_part):
            return None
        cores = sorted(set(int(c) for c in core_part.split(",")))
    if "@" in text:
        gpu_part, power = text.split("@", 1)
        if (gpu_part in ("-", "auto") or BDF.fullmatch(gpu_part)) and power in POWER_PLANS and power:
            return ("" if gpu_part == "-" else gpu_part), power, cores
        return None
    if text == "-" and cores:
        return "", "", cores
    if text == "auto" or BDF.fullmatch(text):
        return text, "", cores
    return None


def original_entry(data):
    if not data.startswith(MARK):
        return "", "", [], data
    try:
        header, body = data[len(MARK):].split(b"\n", 1)
        tag, checksum, backup = header.split(b" ")
        parsed = parse_tag(tag)
        if parsed and hashlib.sha256(tag + backup + body).hexdigest().encode() == checksum:
            saved = None if backup == b"-" else base64.b64decode(backup, validate=True)
            return parsed[0], parsed[1], parsed[2], saved
    except ValueError:
        pass
    raise ValueError("The launcher changed outside Slate. Check the local file.")


def original(data):
    gpu, _, _, saved = original_entry(data)
    return gpu, saved


def override(data, gpu, local, power="", cores=(), detected_cores=None):
    detected = cpu_cores() if detected_cores is None else detected_cores
    valid_cores = validate_cores(cores, detected)
    if power not in POWER_PLANS or (not gpu and not power and not valid_cores):
        raise ValueError("Invalid GPU, power or CPU core selection.")
    body = []
    group = False
    found = False
    is_auto = bool(gpu and gpu.get("id") == "auto")
    env_items = list(gpu["env"]) if (gpu and not is_auto) else []
    ctl_parts = []
    if is_auto:
        ctl_parts.extend(["--offload", "auto"])
        if any(b"Game" in line.split(b"=", 1)[1].split(b";")
               for line in data.splitlines() if line.startswith(b"Categories=")):
            ctl_parts.append("--game")
    if power:
        ctl_parts.extend(["--power", power])
    if valid_cores:
        ctl_parts.extend(["--cpus", resolve_cpu_spec(valid_cores, detected)])
    ctl_prefix = f"/usr/bin/slate-xtx-ctl run {' '.join(ctl_parts)} -- " if ctl_parts else ""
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
                    args = " ".join("--env=" + item for item in env_items)
                    command = flatpak[1] + (args + " " if args else "") + command[flatpak.end():]
                    if ctl_prefix:
                        command = ctl_prefix + command
                elif ctl_prefix:
                    prefix = ("/usr/bin/env " + " ".join(env_items) + " ") if env_items else ""
                    command = OOM_WRAPPER + prefix + ctl_prefix + command
                else:
                    command = OOM_WRAPPER + "/usr/bin/env " + " ".join(env_items) + " " + command
                line = "Exec=" + command
            elif key.strip() in ("DBusActivatable", "PrefersNonDefaultGPU", "X-KDE-RunOnDiscreteGpu"):
                line = key.strip() + "=false\n"
        body.append(line)
    if not found:
        raise ValueError("Missing launcher command.")
    body = "".join(body).encode()
    gpu_id = gpu["id"] if gpu else "-"
    tag_str = f"{gpu_id}@{power}" if power else gpu_id
    if valid_cores:
        tag_str += "#" + ",".join(str(c) for c in valid_cores)
    tag = tag_str.encode()
    backup = base64.b64encode(data) if local else b"-"
    checksum = hashlib.sha256(tag + backup + body).hexdigest().encode()
    return MARK + b" ".join((tag, checksum, backup)) + b"\n" + body


def assign(dest, source, gpu, power="", cores=(), detected_cores=None):
    detected = cpu_cores() if detected_cores is None else detected_cores
    valid_cores = validate_cores(cores, detected)
    if power not in POWER_PLANS:
        raise ValueError("Power profile unavailable.")
    if dest.is_symlink():
        raise ValueError("This launcher is a symbolic link.")
    exists = dest.exists()
    standalone = dest.name.startswith("slate-file-") and bool(re.fullmatch(r"slate-file-[a-f0-9]{24}\.desktop", dest.name))
    data = dest.read_bytes() if exists else (source if isinstance(source, bytes) else source.read_bytes())
    cur_gpu, cur_power, cur_cores, saved = original_entry(data)
    current = bool(cur_gpu or cur_power or cur_cores)
    if standalone and exists and not current:
        raise ValueError("The launcher changed outside Slate. Check the local file.")
    if not gpu and not power and not valid_cores:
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
            updated = override(saved, gpu, False, power, valid_cores, detected)
        else:
            updated = override(saved, gpu, exists or standalone, power, valid_cores, detected)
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


def strip_wrappers(args):
    if args and Path(args[0]).name == "choom":
        args = args[1:]
        while args and args[0].startswith("-"):
            args = args[2:] if args[0] in ("-n", "--adjust") else args[1:]
    if args and Path(args[0]).name == "env":
        args = args[1:]
        while args and "=" in args[0]:
            args = args[1:]
    if args and Path(args[0]).name == "slate-xtx-ctl":
        args = args[args.index("--") + 1:] if "--" in args else []
    return args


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
            args = strip_wrappers(args)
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


def launcher_executable(source):
    try:
        if isinstance(source, bytes):
            kf = GLib.KeyFile.new()
            kf.load_from_data(source.decode(errors="replace"), len(source), GLib.KeyFileFlags.NONE)
            exec_line = kf.get_string("Desktop Entry", "Exec")
        else:
            app = GioUnix.DesktopAppInfo.new_from_filename(str(source))
            exec_line = app.get_string("Exec") if app else ""
        if not exec_line:
            return None
        _, args = GLib.shell_parse_argv(exec_line)
        args = strip_wrappers(args)
        if not args or Path(args[0]).name in {
                "flatpak", "snap", "env", "sh", "bash", "java", "node", "python", "python3", "wine"}:
            return None
        exe = shutil.which(args[0])
        return str(Path(exe).resolve()) if exe else None
    except (GLib.Error, OSError, ValueError, TypeError, IndexError):
        return None


def save_assignments(rows, sources, detected_cores=None):
    detected = cpu_cores() if detected_cores is None else detected_cores
    config_dir = Path(GLib.get_user_config_dir()) / "slate-display"
    config_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    apps = {row["id"]: row["gpu"] for row in rows if row["gpu"] and row["gpu"] != "?"}
    app_power = {row["id"]: row["power"] for row in rows if row.get("power")}
    app_cores = {row["id"]: row["cores"] for row in rows if row.get("cores")}
    executables = {}
    executable_power = {}
    executable_cpus = {}
    for row in rows:
        has_gpu = bool(row["gpu"] and row["gpu"] != "?")
        has_power = bool(row.get("power"))
        row_cores = [c for c in (row.get("cores") or []) if 0 <= c < len(detected)]
        has_cores = bool(row_cores) and len(row_cores) < len(detected)
        if (has_gpu or has_power or has_cores) and row["id"] in sources:
            exe = launcher_executable(sources[row["id"]])
            if exe:
                if has_gpu:
                    executables[exe] = row["gpu"]
                    executables[Path(exe).name] = row["gpu"]
                if has_power:
                    executable_power[exe] = row["power"]
                    executable_power[Path(exe).name] = row["power"]
                if has_cores:
                    cpu_spec = resolve_cpu_spec(row_cores, detected)
                    executable_cpus[exe] = cpu_spec
                    executable_cpus[Path(exe).name] = cpu_spec
    dest = config_dir / "gpu-assignments.json"
    tmp = dest.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps({
        "apps": apps,
        "app_power": app_power,
        "app_cores": app_cores,
        "executables": executables,
        "executable_power": executable_power,
        "executable_cpus": executable_cpus,
    }, indent=2) + "\n")
    os.replace(tmp, dest)


def request(req):
    folder = Path(GLib.get_user_data_dir()) / "applications"
    targets = gpus()
    detected_cores = cpu_cores()
    rows = []
    sources = {}
    changed = False
    launchers = list(applications())
    selected = None
    if req.get("file"):
        choices = file_choices(Path(req["file"]), launchers)
        selected = {key for key, _, _ in choices}
        # Rebuild the routing index from every launcher, including assignments
        # outside the file picker. Restrict only the selection and response.
        if req["op"] == "route":
            if req["app"] not in selected:
                raise ValueError("Application unavailable. Reopen the list.")
            launchers = [entry for entry in launchers if entry[0] not in selected] + choices
        else:
            launchers = choices
    active = running(launchers) if req.get("running") else set()
    for key, name, source in launchers:
        sources[key] = source
        dest = folder / key
        if req["op"] == "route" and req["app"] == key:
            req_gpu = req.get("gpu", "")
            req_power = req.get("power", "")
            req_cores = validate_cores(req.get("cores", []), detected_cores)
            if req_gpu == "auto":
                target = dict(id="auto", name="Coordinated (Auto-offload)", env=[])
            else:
                target = next((g for g in targets if g["id"] == req_gpu), None)
                if target is None and req_gpu != "":
                    raise ValueError("GPU unavailable. Reopen the list.")
            if req_power not in POWER_PLANS:
                raise ValueError("Power profile unavailable.")
            assign(dest, source, target, req_power, req_cores, detected_cores)
            changed = True
            if target is None and not req_power and not req_cores and not req.get("file") and key.startswith("slate-file-") and not dest.exists():
                continue
        try:
            gpu, power, cores, _ = original_entry(dest.read_bytes()) if dest.is_file() else ("", "", [], b"")
        except (OSError, ValueError):
            gpu, power, cores = "?", "", []
        rows.append(dict(id=key, name=name, gpu=gpu, power=power, cores=cores, running=key in active))
    if req["op"] == "route" and not changed:
        raise ValueError("Application unavailable. Reopen the list.")
    if changed:
        save_assignments(rows, sources, detected_cores)
        if selected is not None:
            rows = [row for row in rows if row["id"] in selected]
    return dict(apps=sorted(rows, key=lambda a: (not (a["gpu"] or a["power"] or a["cores"]), a["name"].casefold())),
                gpus=[dict(id=g["id"], name=g["name"]) for g in targets],
                cores=detected_cores)
