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
import json
import re
import fcntl
import os
import pathlib
import struct
import sys
import tempfile

DRIVER_DIR = pathlib.Path("/sys/bus/pci/drivers/slate_xtx_7900")
PCI_DIR = pathlib.Path("/sys/bus/pci/devices")

RULES_DIR = pathlib.Path("/etc/udev/rules.d")
MODULE_RESERVE = pathlib.Path("/sys/module/slate_xtx_7900/parameters/reserved_vram_mb")
MIN_MIB = 512
MAX_GUI_MIB = 8192
DEFAULT_MIN_FREE = "2G"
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


def pick_card(requested):
    found = cards()

    if requested:
        if requested not in found:
            sys.exit(f"error: {requested} is not bound to slate_xtx_7900 (bound: {', '.join(found) or 'none'})")
        return requested

    if len(found) != 1:
        sys.exit(f"error: choose a card with --card ({', '.join(found) or 'none bound'})")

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


def gui_state(card):
    directory = DRIVER_DIR / card / "reserve"
    shared = directory / "shared_gui_mb"
    amount = int(shared.read_text()) if shared.exists() else 0
    local = int((directory / "reserved_vram_mb").read_text())
    integrated = integrated_gpu()
    return dict(card=card, supported=shared.exists(), integrated=bool(integrated), integrated_card=integrated,
                shared=bool(amount), mib=amount or local)


def gui_status(arguments):
    print(json.dumps(gui_state(pick_card(arguments.card))))


def set_gui(arguments):
    card = pick_card(arguments.card)
    value = arguments.megabytes
    if not (value.isascii() and value.isdecimal() and len(value) <= 4 and MIN_MIB <= int(value) <= MAX_GUI_MIB):
        sys.exit("error: choose 512 to 8192 MiB")
    set_reserved(card, value, arguments.temporary, arguments.mode == "shared")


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
                    file.write(f'ACTION=="bind", SUBSYSTEM=="pci", DRIVER=="slate_xtx_7900", KERNEL=="{card}", ')
                    if shared:
                        # Recheck the iGPU at each bind, including after a BIOS change.
                        file.write(f'RUN+="/usr/bin/slate-xtx-ctl --card {card} set-gui shared {mib} --temporary"\n')
                    else:
                        file.write(f'ATTR{{reserve/reserved_vram_mb}}="{mib}"\n')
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
    """Returns (free_bytes_or_None, under_pressure) for a Slate card."""
    card_dir = DRIVER_DIR / card
    free_bytes = None
    try:
        total = int((card_dir / "mem_info_vram_total").read_text().strip())
        used = int((card_dir / "mem_info_vram_used").read_text().strip())
        free_bytes = max(0, total - used)
    except (OSError, ValueError):
        pass

    under_pressure = False
    try:
        for line in (card_dir / "reserve" / "vram_moves").read_text().splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0] == "under_pressure":
                under_pressure = int(parts[1]) != 0
                break
    except (OSError, ValueError):
        pass

    return free_bytes, under_pressure


def gpu_env(pci_slot):
    """Environment overrides pinning OpenGL/EGL and Vulkan/DXVK to pci_slot."""
    env = {"DRI_PRIME": f"pci-{pci_slot.replace(':', '_').replace('.', '_')}"}
    ids = pci_device_ids(pci_slot)
    if ids:
        env["MESA_VK_DEVICE_SELECT"] = f"{ids}!"
    return env


def choose_render_gpu(card, mode, required_bytes):
    """Selects ('dgpu'|'igpu', pci_slot, reason) dynamically under coordinated mode."""
    state = gui_state(card)
    igpu = state["integrated_card"]
    if mode == "igpu":
        if not igpu:
            sys.exit("error: --offload igpu requested, but no active integrated GPU was found")
        return "igpu", igpu, "requested"
    if mode == "dgpu":
        return "dgpu", card, "requested"

    if state["shared"] and igpu:
        free_bytes, under_pressure = vram_headroom(card)
        if under_pressure:
            return "igpu", igpu, "dGPU VRAM under pressure"
        if free_bytes is not None and free_bytes < required_bytes:
            return "igpu", igpu, f"dGPU free VRAM {free_bytes >> 20} MiB < {required_bytes >> 20} MiB"

    return "dgpu", card, "dGPU has headroom"


def command_run(arguments):
    """Optionally reserves VRAM, selects dGPU or iGPU dynamically in coordinated mode,
    and execs the program so any reservation lasts exactly as long as the program."""
    if not arguments.program:
        sys.exit("error: give a program after --")

    card = pick_card(arguments.card)
    reserve_req = size_bytes(arguments.reserve) if arguments.reserve else 0
    min_free = size_bytes(arguments.min_free) if arguments.min_free else (reserve_req or size_bytes(DEFAULT_MIN_FREE))
    target, target_slot, reason = choose_render_gpu(card, arguments.offload, min_free)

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
            if arguments.offload == "auto" and state["shared"] and state["integrated_card"] and not arguments.desktop:
                target = "igpu"
                target_slot = state["integrated_card"]
                reason = f"dGPU reservation refused ({error.strerror})"
            else:
                sys.exit(f"error: reservation refused: {error.strerror}")

    os.environ.update(gpu_env(target_slot))
    print(f"slate-xtx-ctl: rendering on {target} {target_slot} ({reason})", file=sys.stderr)
    os.execvp(arguments.program[0], arguments.program)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--card", help="PCI address of the card, such as 0000:03:00.0")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("show", help="print every reserve sysfs file").set_defaults(run=command_show)
    commands.add_parser("gui-status", help="report GUI memory and hybrid availability").set_defaults(run=gui_status)
    commands.add_parser("init-gui", help="apply the boot default for the current hardware").set_defaults(run=init_gui)
    gui = commands.add_parser("set-gui", help="select the desktop memory budget in MiB (root)")
    gui.add_argument("mode", choices=("shared", "vram"))
    gui.add_argument("megabytes")
    gui.add_argument("--temporary", action="store_true")
    gui.set_defaults(run=set_gui)
    query = commands.add_parser("query", help="ledger figures through the ioctl")
    query.add_argument("--vram-bytes", action="store_true", help="print only the physical VRAM size in bytes")
    query.set_defaults(run=command_query)

    set_reserved = commands.add_parser("set-reserved", help="apply and save protected VRAM for this card (root)")
    set_reserved.add_argument("megabytes", help="MiB (minimum 512), or default to clear the saved choice")
    set_reserved.add_argument("--temporary", action="store_true", help="change only the current binding")
    set_reserved.set_defaults(run=command_set_reserved)

    run = commands.add_parser("run", help="run a program with dynamic coordinated GPU routing and optional VRAM reservation")
    run.add_argument("--reserve", help="optional VRAM reservation on the dGPU, such as 4G")
    run.add_argument("--offload", choices=("auto", "dgpu", "igpu"), default="auto",
                     help="GPU routing policy (auto offloads to iGPU when coordinated mode is on and dGPU VRAM is tight)")
    run.add_argument("--min-free", help=f"free dGPU VRAM required before auto-offloading (default: --reserve or {DEFAULT_MIN_FREE})")
    run.add_argument("--desktop", action="store_true", help="also register as a desktop client (root or master)")
    run.add_argument("program", nargs=argparse.REMAINDER)
    run.set_defaults(run=command_run)

    arguments = parser.parse_args()

    if getattr(arguments, "program", None) and arguments.program[0] == "--":
        arguments.program = arguments.program[1:]

    arguments.run(arguments)


if __name__ == "__main__":
    main()
