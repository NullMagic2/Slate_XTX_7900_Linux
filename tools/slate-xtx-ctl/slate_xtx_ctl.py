#!/usr/bin/python3 -I
"""Module: tools.slate_xtx_ctl
Purpose: userspace control of the VRAM reserve: show the ledger, set the reserved VRAM
minimum, and run a program with an application reservation.
Created: 2026-12-09
Architecture: reads and writes the reserve/ sysfs directory that kernel/reserve_bridge.c
creates on each bound card, and calls DRM_IOCTL_SLATE_XTX_RESERVE from
kernel/uapi/drm/slate_xtx_drm.h on the card's render node. It touches only cards bound
to slate_xtx_7900; amdgpu cards never have the directory.
"""

import argparse
import ctypes
import hashlib
import json
import re
import fcntl
import os
import pathlib
import select
import shutil
import struct
import sys
import tempfile
import time

DRIVER_DIR = pathlib.Path("/sys/bus/pci/drivers/slate_xtx_7900")
PCI_DIR = pathlib.Path("/sys/bus/pci/devices")
BOOT_DEVICE = pathlib.Path("/var/lib/slate-xtx-7900/boot-device")

RULES_DIR = pathlib.Path("/etc/udev/rules.d")
MODULE_RESERVE = pathlib.Path("/sys/module/slate_xtx_7900/parameters/reserved_vram_mb")
MIN_MIB = 512
MAX_GUI_MIB = 8192
DEFAULT_RESERVED_MIB = 2048
DEFAULT_SHARED_MIB = 4096
XTX_VRAM_MIN = 24696061952
XTX_VRAM_MAX = 25769803776
DEFAULT_MIN_FREE = "4G"
DRM_DIR = pathlib.Path("/sys/class/drm")
DRI_DIR = pathlib.Path("/dev/dri")

# DRM_IOWR(DRM_COMMAND_BASE + DRM_SLATE_XTX_RESERVE, struct drm_slate_xtx_reserve).
DRM_COMMAND_BASE = 0x40
DRM_SLATE_XTX_RESERVE = 0x40
IOC_READ_WRITE = 3
DRM_IOCTL_TYPE = ord("d")
RESERVE_FORMAT = "<II7Q"
RESERVE_BYTES = struct.calcsize(RESERVE_FORMAT)
RESERVE_IOCTL = (
    (IOC_READ_WRITE << 30) | (RESERVE_BYTES << 16) | (DRM_IOCTL_TYPE << 8) | (DRM_COMMAND_BASE + DRM_SLATE_XTX_RESERVE)
)

OP_QUERY = 0
OP_SET_APP = 1
OP_REGISTER_DESKTOP = 2
OP_SET_APP_POWER = 4
APP_POWER_CODES = {"power-saver": 1, "balanced": 2, "gaming": 3, "compute": 4}

FIELDS = ("vram_bytes", "kernel_floor", "reserved_vram", "app_reserved", "protected_total", "client_reserved")
UNITS = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30}


def size_bytes(text):
    """Parses 4G, 512M or a byte count."""
    unit = UNITS.get(text[-1:].upper())
    return int(text[:-1]) * unit if unit else int(text)


def cards():
    """PCI addresses of the cards bound to slate_xtx_7900."""
    if not DRIVER_DIR.is_dir():
        return []

    return sorted(entry.name for entry in DRIVER_DIR.iterdir() if (entry / "reserve").is_dir())


def configured_cards():
    """Bound Slate cards, or the enrolled/eligible Navi 31 XTX card when booted on amdgpu."""
    bound = cards()
    if bound:
        return bound

    if BOOT_DEVICE.is_file():
        try:
            parts = BOOT_DEVICE.read_text().strip().split(",")
            slot = parts[0]
            dev = PCI_DIR / slot
            if (
                dev.is_dir()
                and (dev / "vendor").read_text().strip().lower() == "0x1002"
                and (dev / "device").read_text().strip().lower() == "0x744c"
            ):
                if len(parts) < 3 or (
                    (dev / "subsystem_vendor").read_text().strip().lower() == parts[1].lower()
                    and (dev / "subsystem_device").read_text().strip().lower() == parts[2].lower()
                ):
                    return [slot]
        except OSError:
            pass

    if not PCI_DIR.is_dir():
        return []

    found = []
    for dev in sorted(PCI_DIR.iterdir()):
        try:
            if (
                (dev / "vendor").read_text().strip().lower() != "0x1002"
                or (dev / "device").read_text().strip().lower() != "0x744c"
            ):
                continue
            vram = int((dev / "mem_info_vram_total").read_text().strip())
            if XTX_VRAM_MIN <= vram <= XTX_VRAM_MAX:
                found.append(dev.name)
        except (OSError, ValueError):
            continue
    return found


def pick_card(requested):
    found = cards()

    if requested:
        if requested not in found:
            sys.exit(f"error: {requested} is not bound to slate_xtx_7900 (bound: {', '.join(found) or 'none'})")
        return requested

    if len(found) != 1:
        sys.exit(f"error: choose a card with --card ({', '.join(found) or 'none bound'})")

    return found[0]


def pick_gui_card(requested):
    found = configured_cards()

    if requested:
        if requested not in found:
            sys.exit(f"error: {requested} is not a configured Slate XTX card (found: {', '.join(found) or 'none'})")
        return requested

    if len(found) != 1:
        sys.exit(f"error: choose a card with --card ({', '.join(found) or 'none found'})")

    return found[0]


def render_node(card):
    nodes = sorted((DRIVER_DIR / card / "drm").glob("renderD*"))

    if not nodes:
        sys.exit(f"error: {card} has no render node")

    return pathlib.Path("/dev/dri") / nodes[0].name


def reserve_ioctl(fd, operation, value=0):
    """Runs the reserve ioctl; returns the ledger figures, or raises OSError."""
    request = bytearray(struct.pack(RESERVE_FORMAT, operation, 0, value, 0, 0, 0, 0, 0, 0))
    fcntl.ioctl(fd, RESERVE_IOCTL, request)

    return dict(zip(FIELDS, struct.unpack(RESERVE_FORMAT, request)[3:]))


def print_figures(figures):
    for name in FIELDS:
        print(f"{name}: {figures[name] >> 20} MiB")


def command_show(arguments):
    directory = DRIVER_DIR / pick_card(arguments.card) / "reserve"

    for entry in sorted(directory.iterdir()):
        text = entry.read_text().rstrip("\n")
        separator = "\n  " if "\n" in text else " "
        print(f"{entry.name}:{separator}{text.replace(chr(10), separator)}")


def rule_path(card):
    slot = card.replace(":", "_").replace(".", "_")
    return RULES_DIR / f"80-slate-xtx-vram-{slot}.rules"


def power_rule_path(card):
    slot = card.replace(":", "_").replace(".", "_")
    return RULES_DIR / f"80-slate-xtx-power-{slot}.rules"


POWER_PLANS = ("power-saver", "balanced", "gaming", "compute")


def hwmon_dir(card):
    root = DRIVER_DIR / card / "hwmon"
    if not root.is_dir():
        return None
    dirs = sorted(entry for entry in root.iterdir() if entry.is_dir() and entry.name.startswith("hwmon"))
    return dirs[0] if dirs else None


def read_int(path, scale=1, default=0):
    try:
        return int(path.read_text().strip()) // scale
    except (OSError, ValueError):
        return default


def active_profile_index(card):
    path = DRIVER_DIR / card / "pp_power_profile_mode"
    try:
        for line in path.read_text().splitlines():
            match = re.match(r"^\s*([0-9]+)\s+[A-Z0-9_]+\s*\*:", line)
            if match:
                return int(match.group(1))
    except OSError:
        pass
    return 0


def power_state(card):
    card_dir = DRIVER_DIR / card
    perf_path = card_dir / "power_dpm_force_performance_level"
    prof_path = card_dir / "pp_power_profile_mode"
    supported = perf_path.exists() and prof_path.exists()
    perf_level = perf_path.read_text().strip() if perf_path.exists() else "auto"
    profile = active_profile_index(card) if prof_path.exists() else 0
    hwmon = hwmon_dir(card)
    power_w = read_int(hwmon / "power1_average", 1_000_000) if hwmon else 0
    cap_w = read_int(hwmon / "power1_cap", 1_000_000) if hwmon else 0
    cap_min_w = read_int(hwmon / "power1_cap_min", 1_000_000) if hwmon else 0
    cap_max_w = read_int(hwmon / "power1_cap_max", 1_000_000) if hwmon else 0
    cap_default_w = read_int(hwmon / "power1_cap_default", 1_000_000) if hwmon else 0
    temp_c = read_int(hwmon / "temp1_input", 1000) if hwmon else 0
    hotspot_c = read_int(hwmon / "temp2_input", 1000) if hwmon else 0
    fan_rpm = read_int(hwmon / "fan1_input", 1) if hwmon else 0

    dynamic = perf_level == "auto"
    if profile == 5:
        plan = "compute"
    elif profile == 1:
        plan = "gaming"
    elif perf_level == "low" or profile == 2:
        plan = "power-saver"
    else:
        plan = "balanced"

    return dict(
        card=card,
        supported=supported,
        dynamic=dynamic,
        plan=plan,
        perf_level=perf_level,
        profile=profile,
        power_w=power_w,
        cap_w=cap_w,
        cap_min_w=cap_min_w,
        cap_max_w=cap_max_w,
        cap_default_w=cap_default_w,
        temp_c=temp_c,
        hotspot_c=hotspot_c,
        fan_rpm=fan_rpm,
    )


def power_status(arguments):
    found = cards()
    if not arguments.card and not found:
        print(json.dumps(dict(card="", supported=False, dynamic=True, plan="balanced")))
        return
    print(json.dumps(power_state(pick_card(arguments.card))))


def apply_power(card, dynamic_on, plan, cap_arg="default", temporary=False, reset=False):
    if plan not in POWER_PLANS:
        sys.exit(f"error: unknown power plan {plan}")
    card_dir = DRIVER_DIR / card
    perf_path = card_dir / "power_dpm_force_performance_level"
    prof_path = card_dir / "pp_power_profile_mode"
    if not (perf_path.exists() and prof_path.exists()):
        sys.exit(f"error: {card} does not expose SMU power controls")

    hwmon = hwmon_dir(card)
    cap_min = read_int(hwmon / "power1_cap_min", 1_000_000) if hwmon else 0
    cap_max = read_int(hwmon / "power1_cap_max", 1_000_000) if hwmon else 0
    cap_def = read_int(hwmon / "power1_cap_default", 1_000_000) if hwmon else 0

    if cap_arg == "default":
        target_cap = cap_min if plan == "power-saver" and cap_min > 0 else cap_def
    elif str(cap_arg).isascii() and str(cap_arg).isdecimal():
        target_cap = int(cap_arg)
        if cap_min > 0 and cap_max >= cap_min:
            target_cap = max(cap_min, min(cap_max, target_cap))
    else:
        sys.exit("error: power cap must be an integer watt limit or 'default'")

    if dynamic_on:
        target_level = "auto"
        target_profile = {"power-saver": 2, "balanced": 0, "gaming": 1, "compute": 5}[plan]
    else:
        target_level = {
            "power-saver": "low",
            "balanced": "profile_standard",
            "gaming": "profile_peak",
            "compute": "profile_peak",
        }[plan]
        target_profile = {"power-saver": 2, "balanced": 0, "gaming": 1, "compute": 5}[plan]

    if hwmon and (hwmon / "pwm1_enable").exists():
        try:
            if read_int(hwmon / "pwm1_enable", 1, 2) != 2:
                (hwmon / "pwm1_enable").write_text("2\n")
        except OSError:
            pass

    perf_path.write_text(f"{target_level}\n")
    prof_path.write_text(f"{target_profile}\n")
    if hwmon and target_cap > 0 and (hwmon / "power1_cap").exists():
        (hwmon / "power1_cap").write_text(f"{target_cap * 1_000_000}\n")

    if temporary:
        return

    rule = power_rule_path(card)
    if reset:
        rule.unlink(missing_ok=True)
        return

    RULES_DIR.mkdir(parents=True, exist_ok=True)
    dyn_word = "on" if dynamic_on else "off"
    cap_word = str(target_cap) if cap_arg != "default" and target_cap > 0 else "default"
    pending = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=RULES_DIR, delete=False) as file:
            pending = pathlib.Path(file.name)
            file.write(
                f'ACTION=="bind", SUBSYSTEM=="pci", DRIVER=="slate_xtx_7900", KERNEL=="{card}", '
                f'RUN+="/usr/bin/slate-xtx-ctl --card {card} set-power {dyn_word} {plan} {cap_word} --temporary"\n'
            )
            os.fchmod(file.fileno(), 0o644)
            file.flush()
            os.fsync(file.fileno())
        pending.replace(rule)
        pending = None
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def set_power(arguments):
    card = pick_card(arguments.card)
    if arguments.dynamic == "reset":
        if arguments.temporary:
            sys.exit("error: reset clears the saved choice, omit --temporary")
        apply_power(card, True, "balanced", "default", temporary=False, reset=True)
        return
    apply_power(
        card,
        arguments.dynamic == "on",
        arguments.plan,
        arguments.cap,
        temporary=arguments.temporary,
    )


def init_power(arguments):
    """Enable dynamic power save on bound cards at boot unless a saved rule overrides it."""
    targets = [pick_card(arguments.card)] if arguments.card else cards()
    for card in targets:
        if not (DRIVER_DIR / card / "power_dpm_force_performance_level").exists():
            continue
        rule = power_rule_path(card)
        dynamic_on, plan, cap_word = True, "balanced", "default"
        if rule.exists():
            try:
                match = re.search(
                    r" set-power (on|off) (power-saver|balanced|gaming|compute) ([0-9]+|default) --temporary",
                    rule.read_text(),
                )
                if match:
                    dynamic_on = match.group(1) == "on"
                    plan = match.group(2)
                    cap_word = match.group(3)
            except OSError:
                pass
        try:
            apply_power(card, dynamic_on, plan, cap_word, temporary=True)
        except OSError:
            continue


def integrated_gpu():
    """Require a bound integrated GPU with an accessible render node.
    A second PCI graphics device alone is not evidence of hybrid mode.
    """
    for render in sorted(DRM_DIR.glob("renderD[0-9]*")):
        device = render / "device"
        try:
            driver = (device / "driver").readlink().name
            if driver not in ("amdgpu", "i915", "xe"):
                continue
            with (DRI_DIR / render.name).open("rb") as node:
                if driver in ("i915", "xe"):
                    if device.resolve().name == "0000:00:02.0":
                        return device.resolve().name
                    continue
                # DRM_IOCTL_AMDGPU_INFO, AMDGPU_INFO_DEV_INFO. The Fusion
                # bit in ids_flags distinguishes an APU from another dGPU.
                info = ctypes.create_string_buffer(144)
                query = struct.pack("<QII16x", ctypes.addressof(info), len(info), 0x16)
                fcntl.ioctl(node.fileno(), 0x40206445, query)
                if struct.unpack_from("<Q", info, 136)[0] & 1:
                    return device.resolve().name
        except OSError:
            continue
    return None


def format_vram_rule(card, mib, shared):
    prefix = f'ACTION=="bind", SUBSYSTEM=="pci", DRIVER=="slate_xtx_7900", KERNEL=="{card}", '
    if shared:
        # Recheck the iGPU at each bind, including after a BIOS change.
        return f'{prefix}RUN+="/usr/bin/slate-xtx-ctl --card {card} set-gui shared {mib} --temporary"\n'
    return f'{prefix}ATTR{{reserve/reserved_vram_mb}}="{mib}"\n'


def write_vram_rule(card, mib, shared):
    RULES_DIR.mkdir(parents=True, exist_ok=True)
    rule = rule_path(card)
    pending = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=RULES_DIR, delete=False) as file:
            pending = pathlib.Path(file.name)
            file.write(format_vram_rule(card, mib, shared))
            os.fchmod(file.fileno(), 0o644)
            file.flush()
            os.fsync(file.fileno())
        pending.replace(rule)
        pending = None
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def saved_gui_state(card):
    """Read the persisted Slate memory rule when the card is currently on amdgpu."""
    integrated = integrated_gpu()
    shared = bool(integrated)
    mib = DEFAULT_SHARED_MIB if integrated else DEFAULT_RESERVED_MIB
    rule = rule_path(card)
    if rule.is_file():
        try:
            text = rule.read_text()
            shared_match = re.search(r" set-gui shared ([0-9]{1,4}) --temporary", text)
            vram_match = re.search(r'ATTR\{reserve/reserved_vram_mb\}="([0-9]+)"', text)
            if shared_match:
                shared = bool(integrated)
                mib = int(shared_match[1])
            elif vram_match:
                shared = False
                mib = int(vram_match[1])
        except (OSError, ValueError):
            pass
    return dict(
        card=card,
        supported=True,
        integrated=bool(integrated),
        integrated_card=integrated,
        shared=bool(shared and integrated),
        mib=mib,
        live=False,
    )


def gui_state(card):
    directory = DRIVER_DIR / card / "reserve"
    if not directory.is_dir():
        return saved_gui_state(card)
    shared = directory / "shared_gui_mb"
    amount = int(shared.read_text()) if shared.exists() else 0
    local = int((directory / "reserved_vram_mb").read_text())
    integrated = integrated_gpu()
    return dict(card=card, supported=shared.exists(), integrated=bool(integrated), integrated_card=integrated,
                shared=bool(amount), mib=amount or local, live=True)


def gui_status(arguments):
    print(json.dumps(gui_state(pick_gui_card(arguments.card))))


def set_gui(arguments):
    card = pick_gui_card(arguments.card)
    value = arguments.megabytes
    if not (value.isascii() and value.isdecimal() and len(value) <= 4 and MIN_MIB <= int(value) <= MAX_GUI_MIB):
        sys.exit("error: choose 512 to 8192 MiB")
    shared = arguments.mode == "shared"
    if (DRIVER_DIR / card / "reserve").is_dir():
        set_reserved(card, value, arguments.temporary, shared)
        return
    if arguments.temporary:
        sys.exit(f"error: {card} is not bound to slate_xtx_7900 (--temporary requires a live Slate binding)")
    if shared and not integrated_gpu():
        sys.exit("error: shared mode requires an active integrated GPU")
    write_vram_rule(card, int(value), shared)


def init_gui(arguments):
    """Run after binding, before GNOME. Preserve earlier manual reservations."""
    card = pick_card(arguments.card)
    rule = rule_path(card)
    if not (DRIVER_DIR / card / "reserve/shared_gui_mb").exists():
        return
    if rule.exists():
        match = re.search(r" set-gui shared ([0-9]{1,4}) --temporary", rule.read_text())
        if not match:
            return  # A saved VRAM rule already applies at bind.
        amount = match[1]
    elif int(MODULE_RESERVE.read_text()) == 2048:
        amount = "4096"
    else:
        return
    if integrated_gpu():
        set_reserved(card, amount, True, True)


def set_reserved(card, value, temporary, shared=False):
    # The kernel still checks application reservations and the physical VRAM limit.
    directory = DRIVER_DIR / card / "reserve"
    local = directory / "reserved_vram_mb"
    assist = directory / "shared_gui_mb"
    if shared and (not assist.exists() or not integrated_gpu()):
        sys.exit("error: shared mode requires an active integrated GPU and an updated Slate driver")
    target = assist if shared else local
    reset = value == "default"
    if reset and temporary:
        sys.exit("error: default clears the saved choice, omit --temporary")
    if reset:
        mib = max(MIN_MIB, int(MODULE_RESERVE.read_text()))
    elif value.isascii() and value.isdecimal() and len(value) <= 10 and int(value) >= MIN_MIB:
        mib = int(value)
    else:
        sys.exit(f"error: specify at least {MIN_MIB} MiB or 'default'")

    # udev runs this once after a successful PCI bind, including the normal
    # real-root boot. The rule cannot touch amdgpu or another PCI slot.
    rule = rule_path(card)
    with local.open("r+") as live:
        fcntl.flock(live, fcntl.LOCK_EX)
        if temporary:
            target.write_text(f"{mib}\n")
            return
        RULES_DIR.mkdir(parents=True, exist_ok=True)
        current_shared = int(assist.read_text()) if assist.exists() else 0
        previous_target = assist if current_shared else local
        previous = current_shared or int(live.read())
        pending = None
        try:
            if not reset:
                with tempfile.NamedTemporaryFile("w", dir=RULES_DIR, delete=False) as file:
                    pending = pathlib.Path(file.name)
                    file.write(format_vram_rule(card, mib, shared))
                    os.fchmod(file.fileno(), 0o644)
                    file.flush()
                    os.fsync(file.fileno())
            target.write_text(f"{mib}\n")
            try:
                if reset:
                    rule.unlink(missing_ok=True)
                else:
                    pending.replace(rule)
                    pending = None
            except OSError:
                previous_target.write_text(f"{previous}\n")
                raise
        finally:
            if pending is not None:
                pending.unlink(missing_ok=True)


def command_set_reserved(arguments):
    card = pick_card(arguments.card)
    try:
        set_reserved(card, arguments.megabytes, arguments.temporary)
        active = (DRIVER_DIR / card / "reserve" / "reserved_vram_mb").read_text().strip()
    except OSError as error:
        sys.exit(f"error: {card}: {error} (requires root and enough unreserved VRAM)")
    mode = "temporary" if arguments.temporary else "saved for this PCI slot"
    if arguments.megabytes == "default":
        mode = "module default, saved choice cleared"
    print(f"{card}: reserved_vram_mb = {active} ({mode})")


def command_query(arguments):
    with open(render_node(pick_card(arguments.card)), "rb") as node:
        figures = reserve_ioctl(node.fileno(), OP_QUERY)
    if arguments.vram_bytes:
        print(figures["vram_bytes"])
    else:
        print_figures(figures)


def pci_device_ids(pci_slot):
    """Returns 'vendor:device' hex pair (e.g. '1002:744c') from sysfs, or None."""
    device_dir = PCI_DIR / pci_slot
    try:
        vendor = (device_dir / "vendor").read_text().strip().removeprefix("0x").lower()
        device = (device_dir / "device").read_text().strip().removeprefix("0x").lower()
        return f"{vendor}:{device}" if vendor and device else None
    except OSError:
        return None


def vram_headroom(card):
    """Prefer the kernel's admission budget. Older drivers only report raw usage."""
    directory = DRIVER_DIR / card
    pressure = False
    budget = None
    try:
        for line in (directory / "reserve/vram_moves").read_text().splitlines():
            key, _, value = line.partition(" ")
            if key == "launch_vram_bytes":
                budget = max(0, int(value))
            if key == "under_pressure":
                pressure = int(value) != 0
        if budget is not None:
            return budget, pressure
    except (OSError, ValueError):
        pass
    try:
        total = int((directory / "mem_info_vram_total").read_text())
        used = int((directory / "mem_info_vram_used").read_text())
        if total > 0 and used >= 0:
            return max(0, total - used), pressure
    except (OSError, ValueError):
        pass
    return None, pressure


def game_cache(program, game):
    """Only track identified games. Store a byte count, never launch arguments."""
    steam = os.environ.get("SteamAppId") or os.environ.get("SteamGameId", "")
    if steam.isdecimal() and steam != "0":
        identity = "steam:" + steam
    elif game:
        # Different desktop entries may use the same runner (Flatpak, Wine, etc.).
        identity = (os.environ.get("GIO_LAUNCHED_DESKTOP_FILE")
                    or shutil.which(program[0]) or str(pathlib.Path(program[0]).absolute()))
    else:
        return None
    cache = pathlib.Path(os.environ.get("XDG_CACHE_HOME") or pathlib.Path.home() / ".cache")
    return cache / "slate-display" / "game-vram" / hashlib.sha256(identity.encode()).hexdigest()


def game_budget(cache, minimum, reservation):
    if minimum:
        return max(size_bytes(minimum), reservation)
    if cache:
        try:
            peak = int(cache.read_text())
            if peak > 0:
                return max(peak, reservation)
        except (OSError, ValueError):
            pass
    return reservation or size_bytes(DEFAULT_MIN_FREE)


def game_usage(rows, pids):
    # Count VRAM-preferring allocations even when Slate has moved them to RAM.
    total = 0
    for line in rows.splitlines()[1:]:
        fields = line.split()
        if len(fields) == 8 and fields[0] in pids:
            total += int(fields[4]) + int(fields[6])
    return total << 20


def learn_game_peak(card, cache):
    """Observe this launch while exec preserves the game's PID and exit status."""
    pid = os.getpid()
    try:
        handle = os.pidfd_open(pid)
    except (AttributeError, OSError):
        return
    try:
        child = os.fork()
    except OSError:
        os.close(handle)
        return
    if child:
        os.close(handle)
        return
    try:
        os.setsid()
        os.closerange(0, handle)
        os.closerange(handle + 1, os.sysconf("SC_OPEN_MAX"))
        poll = select.poll()
        poll.register(handle, select.POLLIN)
        clients = DRIVER_DIR / card / "reserve/reserve_clients"
        peak = samples = 0
        while not poll.poll(2000):
            # Include a launcher's children (e.g. Proton), but never other games.
            pending = [str(pid)]
            pids = set()
            while pending:
                proc = pending.pop()
                if proc in pids or proc == str(os.getpid()):
                    continue
                pids.add(proc)
                try:
                    pending.extend(pathlib.Path(f"/proc/{proc}/task/{proc}/children").read_text().split())
                except OSError:
                    pass
            usage = game_usage(clients.read_text(), pids)
            if usage:
                peak = max(peak, usage)
                samples += 1
        if samples >= 3:
            cache.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=cache.parent, mode="w", delete=False) as tmp:
                tmp.write(f"{peak}\n")
            os.replace(tmp.name, cache)
    finally:
        os._exit(0)


def gpu_env(pci_slot):
    """Environment overrides pinning OpenGL/EGL and Vulkan/DXVK to pci_slot."""
    env = {"DRI_PRIME": f"pci-{pci_slot.replace(':', '_').replace('.', '_')}"}
    ids = pci_device_ids(pci_slot)
    if ids:
        env["MESA_VK_DEVICE_SELECT"] = f"{ids}!"
    return env


def parse_cpu_list(spec):
    """Parses a Linux CPU list such as '0,1,8-9' into a set of CPU IDs."""
    cpus = set()
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, sep, hi_s = part.partition("-")
            if not sep or "-" in hi_s or not lo_s.isdigit() or not hi_s.isdigit():
                raise ValueError(f"invalid CPU range: {part}")
            lo, hi = int(lo_s), int(hi_s)
            if lo > hi:
                raise ValueError(f"invalid CPU range: {part}")
            cpus.update(range(lo, hi + 1))
        else:
            if not part.isdigit():
                raise ValueError(f"invalid CPU id: {part}")
            cpus.add(int(part))
    return cpus


def online_cpus(sys_cpu=pathlib.Path("/sys/devices/system/cpu")):
    """Returns the set of online logical CPU IDs."""
    try:
        parsed = parse_cpu_list((sys_cpu / "online").read_text().strip())
        if parsed:
            return parsed
    except (OSError, ValueError):
        pass
    return set(range(os.cpu_count() or 1))


def apply_cpu_affinity(spec, *, sys_cpu=pathlib.Path("/sys/devices/system/cpu")):
    """Pins the current process to a strict subset of online CPUs (never all of them)."""
    if not spec:
        return None
    try:
        requested = parse_cpu_list(spec)
    except ValueError as error:
        sys.exit(f"error: invalid --cpus value: {error}")
    if not requested:
        return None
    avail = online_cpus(sys_cpu)
    if len(avail) <= 1:
        sys.exit("error: --cpus requires at least 2 online CPU cores")
    target = requested & avail
    if not target:
        sys.exit("error: --cpus contains no online CPUs")
    if len(target) >= len(avail):
        sys.exit("error: --cpus must leave at least one CPU core free for the system")
    os.sched_setaffinity(0, target)
    return sorted(target)


def assigned_cpus_for_program(program):
    """Checks SLATE_XTX_APP_CPUS or user gpu-assignments.json for dedicated CPUs."""
    forced = os.environ.get("SLATE_XTX_APP_CPUS", "").strip()
    if forced or not program:
        return forced
    config_root = pathlib.Path(os.environ.get("XDG_CONFIG_HOME") or (pathlib.Path.home() / ".config"))
    table_path = config_root / "slate-display" / "gpu-assignments.json"
    if not table_path.is_file():
        return ""
    try:
        table = json.loads(table_path.read_text())
        by_cpus = table.get("executable_cpus", {})
        if not isinstance(by_cpus, dict):
            return ""
        first = pathlib.Path(program[0])
        candidates = [str(first), first.name]
        try:
            resolved = first.resolve()
            candidates.extend([str(resolved), resolved.name])
        except OSError:
            pass
        for key in candidates:
            if key in by_cpus and isinstance(by_cpus[key], str) and by_cpus[key]:
                return by_cpus[key]
    except (OSError, ValueError, TypeError):
        pass
    return ""


def assigned_policy_for_program(program):
    """Checks environment and gpu-assignments.json for per-app (gpu, power) overrides."""
    forced_gpu = os.environ.get("SLATE_XTX_FORCE_GPU", "").strip()
    forced_power = os.environ.get("SLATE_XTX_APP_POWER", "").strip()
    if forced_power not in APP_POWER_CODES:
        forced_power = ""
    if not program:
        return forced_gpu, forced_power
    config_root = pathlib.Path(os.environ.get("XDG_CONFIG_HOME") or (pathlib.Path.home() / ".config"))
    table_path = config_root / "slate-display" / "gpu-assignments.json"
    if not table_path.is_file():
        return forced_gpu, forced_power
    try:
        table = json.loads(table_path.read_text())
        by_bin = table.get("executables", {})
        by_power = table.get("executable_power", {})
        first = pathlib.Path(program[0])
        candidates = [str(first), first.name]
        try:
            resolved = first.resolve()
            candidates.extend([str(resolved), resolved.name])
        except OSError:
            pass
        if not forced_gpu and isinstance(by_bin, dict):
            for key in candidates:
                if key in by_bin and isinstance(by_bin[key], str) and by_bin[key]:
                    forced_gpu = by_bin[key]
                    break
        if not forced_power and isinstance(by_power, dict):
            for key in candidates:
                if key in by_power and by_power[key] in APP_POWER_CODES:
                    forced_power = by_power[key]
                    break
    except (OSError, ValueError, TypeError):
        pass
    return forced_gpu, forced_power


def assigned_gpu_for_program(program):
    """Checks SLATE_XTX_FORCE_GPU or user gpu-assignments.json for a forced PCI GPU."""
    return assigned_policy_for_program(program)[0]


def raise_oom_score_for_app(score=500):
    """Ensures non-desktop apps are selected before desktop compositors on extreme RAM OOM."""
    adj = pathlib.Path("/proc/self/oom_score_adj")
    try:
        current = int(adj.read_text().strip())
        if current < score:
            adj.write_text(f"{score}\n")
    except (OSError, ValueError):
        pass


def choose_render_gpu(card, mode, required_bytes, program=(), *, forced=None):
    """Selects ('dgpu'|'igpu', pci_slot, reason) dynamically under coordinated mode."""
    state = gui_state(card)
    igpu = state["integrated_card"]
    if mode == "auto":
        if forced is None:
            forced = assigned_gpu_for_program(program)
        if forced == card:
            return "dgpu", card, "pinned to eGPU"
        if igpu and forced == igpu:
            return "igpu", igpu, "pinned to iGPU"
    if mode == "igpu":
        if not igpu:
            sys.exit("error: --offload igpu requested, but no active integrated GPU was found")
        return "igpu", igpu, "requested"
    if mode in ("dgpu", "egpu"):
        return "dgpu", card, "requested"

    if state["shared"] and igpu:
        free, pressure = vram_headroom(card)
        if pressure:
            return "igpu", igpu, "dGPU under memory pressure"
        if free is not None:
            reason = f"dGPU available {free >> 20} MiB, required {required_bytes >> 20} MiB"
            return ("dgpu", card, reason) if free >= required_bytes else ("igpu", igpu, reason)

    return "dgpu", card, "dGPU has headroom"


def desktop_route(card, integrated):
    """Resolve one machine-wide preference, independently of the parent process."""
    if not integrated or int((DRIVER_DIR / card / "reserve/shared_gui_mb").read_text()) <= 0:
        return None
    free, pressure = vram_headroom(card)
    if not pressure and (free is None or free >= size_bytes(DEFAULT_MIN_FREE)):
        return None
    return gpu_env(integrated)["DRI_PRIME"]


def publish_route(directory, route):
    # Mesa reads the device_id default at context startup. Do not edit user drirc.
    data = "<driconf/>"
    if route:
        data = ('<driconf><device><application name="Slate coordinated graphics">'
                f'<option name="device_id" value="{route}"/>'
                '</application></device></driconf>')
    with tempfile.NamedTemporaryFile(dir=directory, mode="w", delete=False) as out:
        out.write(data + "\n")
        os.fchmod(out.fileno(), 0o644)
    os.replace(out.name, directory / "99-slate.conf")


def watch_routing(_args):
    """Publish changes only. Avoid opening a render node on each pressure poll."""
    directory = pathlib.Path("/run/slate-xtx-route")
    previous = object()
    integrated = card = None
    while True:
        try:
            if not card or not integrated or not (PCI_DIR / integrated / "driver").exists():
                bound = cards()
                card = bound[0] if len(bound) == 1 else None
                integrated = integrated_gpu() if card else None
            current = desktop_route(card, integrated) if card else None
        except (OSError, ValueError):
            current = card = integrated = None
        if current != previous:
            publish_route(directory, current)
            previous = current
        time.sleep(0.25 if card and integrated else 5)


def command_run(arguments):
    """Optionally reserves VRAM, selects dGPU or iGPU dynamically in coordinated mode,
    applies dedicated CPU core affinity, and execs the program so any reservation lasts
    exactly as long as the program."""
    if not arguments.program:
        sys.exit("error: give a program after --")

    app_cpus = (getattr(arguments, "cpus", None) or "").strip() or assigned_cpus_for_program(arguments.program)
    if app_cpus:
        pinned = apply_cpu_affinity(app_cpus)
        if pinned:
            os.environ["SLATE_XTX_APP_CPUS"] = ",".join(str(c) for c in pinned)

    if not arguments.card and not cards() and not arguments.reserve and not arguments.desktop:
        # Apps pinned to Coordinated (Auto-offload), a per-app power plan, or dedicated
        # CPU cores must still launch cleanly when booted into the standard amdgpu entry.
        os.execvp(arguments.program[0], arguments.program)

    card = pick_card(arguments.card)
    try:
        reserve_req = size_bytes(arguments.reserve) if arguments.reserve else 0
        if reserve_req < 0 or (arguments.min_free is not None and size_bytes(arguments.min_free) <= 0):
            raise ValueError
    except ValueError:
        sys.exit("error: use a positive VRAM size such as 512M or 4G")
    forced_slot, saved_power = assigned_policy_for_program(arguments.program)
    if arguments.offload != "auto" or forced_slot == "auto":
        forced_slot = ""
    app_power = saved_power if getattr(arguments, "power", "auto") == "auto" else arguments.power
    if app_power == "auto":
        app_power = ""
    effective_mode = "egpu" if forced_slot == card else ("igpu" if forced_slot else arguments.offload)
    cache = game_cache(arguments.program, arguments.game or app_power == "gaming")
    min_free = game_budget(cache, arguments.min_free, reserve_req)
    target, target_slot, reason = choose_render_gpu(card, arguments.offload, min_free, forced=forced_slot)

    fd = None
    if target == "dgpu" and (reserve_req or arguments.desktop):
        fd = os.open(render_node(card), os.O_RDWR)
        os.set_inheritable(fd, True)
        try:
            if arguments.desktop:
                reserve_ioctl(fd, OP_REGISTER_DESKTOP)
            if reserve_req:
                figures = reserve_ioctl(fd, OP_SET_APP, reserve_req)
                print(
                    f"reserved {figures['client_reserved'] >> 20} MiB; "
                    f"protected total {figures['protected_total'] >> 20} MiB",
                    file=sys.stderr,
                )
        except OSError as error:
            os.close(fd)
            fd = None
            state = gui_state(card)
            if effective_mode == "auto" and state["shared"] and state["integrated_card"] and not arguments.desktop:
                target = "igpu"
                target_slot = state["integrated_card"]
                reason = f"dGPU reservation refused ({error.strerror})"
            else:
                sys.exit(f"error: reservation refused: {error.strerror}")

    if target == "dgpu" and app_power in APP_POWER_CODES:
        try:
            if fd is None:
                fd = os.open(render_node(card), os.O_RDWR)
                os.set_inheritable(fd, True)
            reserve_ioctl(fd, OP_SET_APP_POWER, APP_POWER_CODES[app_power])
        except (OSError, SystemExit):
            pass

    if not arguments.desktop:
        raise_oom_score_for_app()
        if cache and target == "dgpu":
            learn_game_peak(card, cache)
    os.environ.update(gpu_env(target_slot))
    if target == "dgpu" and app_power:
        os.environ["SLATE_XTX_APP_POWER"] = app_power
    elif target == "igpu":
        os.environ.pop("SLATE_XTX_APP_POWER", None)
    print(f"slate-xtx-ctl: rendering on {target} {target_slot} ({reason})", file=sys.stderr)
    os.execvp(arguments.program[0], arguments.program)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--card", help="PCI address of the card, such as 0000:03:00.0")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("watch-routing", help="publish Mesa OpenGL desktop GPU preference").set_defaults(run=watch_routing)
    commands.add_parser("show", help="print every reserve sysfs file").set_defaults(run=command_show)
    commands.add_parser("gui-status", help="report GUI memory and hybrid availability").set_defaults(run=gui_status)
    commands.add_parser("init-gui", help="apply the boot default for the current hardware").set_defaults(run=init_gui)
    gui = commands.add_parser("set-gui", help="select the desktop memory budget in MiB (root)")
    gui.add_argument("mode", choices=("shared", "vram"))
    gui.add_argument("megabytes")
    gui.add_argument("--temporary", action="store_true")
    gui.set_defaults(run=set_gui)
    commands.add_parser("power-status", help="report SMU power plan, dynamic power save and sensors").set_defaults(
        run=power_status
    )
    commands.add_parser("init-power", help="enable dynamic power save or restore saved power plan").set_defaults(
        run=init_power
    )
    power = commands.add_parser("set-power", help="configure dynamic power save and power plan (root)")
    power.add_argument("dynamic", choices=("on", "off", "reset"))
    power.add_argument("plan", nargs="?", default="balanced", choices=POWER_PLANS)
    power.add_argument("cap", nargs="?", default="default", help="optional PPT limit in watts, or default")
    power.add_argument("--temporary", action="store_true")
    power.set_defaults(run=set_power)
    query = commands.add_parser("query", help="ledger figures through the ioctl")
    query.add_argument("--vram-bytes", action="store_true", help="print only the physical VRAM size in bytes")
    query.set_defaults(run=command_query)

    set_reserved = commands.add_parser("set-reserved", help="apply and save protected VRAM for this card (root)")
    set_reserved.add_argument("megabytes", help="MiB (minimum 512), or default to clear the saved choice")
    set_reserved.add_argument("--temporary", action="store_true", help="change only the current binding")
    set_reserved.set_defaults(run=command_set_reserved)

    run = commands.add_parser("run", help="run a program with dynamic coordinated GPU routing and optional VRAM reservation")
    run.add_argument("--reserve", help="optional VRAM reservation on the dGPU, such as 4G")
    run.add_argument("--offload", choices=("auto", "egpu", "dgpu", "igpu"), default="auto",
                     help="GPU routing policy (auto offloads to iGPU when coordinated mode is on and eGPU VRAM is tight)")
    run.add_argument("--power", choices=("auto", "power-saver", "balanced", "gaming", "compute"), default="auto",
                     help="optional per-application power plan held while the application runs")
    run.add_argument("--cpus", help="comma-separated logical CPU IDs to dedicate to the application (never all CPUs)")
    run.add_argument("--game", action="store_true", help="learn VRAM demand for later launches (automatic for Steam games and Gaming plan)")
    run.add_argument("--min-free", help=f"required VRAM (default: reservation, previous game peak or {DEFAULT_MIN_FREE})")
    run.add_argument("--desktop", action="store_true", help="also register as a desktop client (root or master)")
    run.add_argument("program", nargs=argparse.REMAINDER)
    run.set_defaults(run=command_run)

    arguments = parser.parse_args()

    if getattr(arguments, "program", None) and arguments.program[0] == "--":
        arguments.program = arguments.program[1:]

    arguments.run(arguments)


if __name__ == "__main__":
    main()
