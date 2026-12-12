#!/usr/bin/env python3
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
import fcntl
import os
import pathlib
import struct
import sys
import tempfile

DRIVER_DIR = pathlib.Path("/sys/bus/pci/drivers/slate_xtx_7900")

RULES_DIR = pathlib.Path("/etc/udev/rules.d")
MODULE_RESERVE = pathlib.Path("/sys/module/slate_xtx_7900/parameters/reserved_vram_mb")
MIN_MIB = 512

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


def set_reserved(card, value, temporary):
    # The kernel still checks application reservations and the physical VRAM limit.
    target = DRIVER_DIR / card / "reserve" / "reserved_vram_mb"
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
    with target.open("r+") as live:
        fcntl.flock(live, fcntl.LOCK_EX)
        if temporary:
            target.write_text(f"{mib}\n")
            return
        RULES_DIR.mkdir(parents=True, exist_ok=True)
        previous = live.read().strip()
        pending = None
        try:
            if not reset:
                with tempfile.NamedTemporaryFile("w", dir=RULES_DIR, delete=False) as file:
                    pending = pathlib.Path(file.name)
                    file.write(f'ACTION=="bind", SUBSYSTEM=="pci", DRIVER=="slate_xtx_7900", '
                               f'KERNEL=="{card}", ATTR{{reserve/reserved_vram_mb}}="{mib}"\n')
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
                target.write_text(f"{previous}\n")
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


def command_run(arguments):
    """Reserves VRAM for this process, then becomes the program; exec keeps the pid and
    the open node, so the reservation lasts exactly as long as the program."""
    if not arguments.program:
        sys.exit("error: give a program after --")

    fd = os.open(render_node(pick_card(arguments.card)), os.O_RDWR)
    os.set_inheritable(fd, True)

    try:
        if arguments.desktop:
            reserve_ioctl(fd, OP_REGISTER_DESKTOP)

        figures = reserve_ioctl(fd, OP_SET_APP, size_bytes(arguments.reserve))
    except OSError as error:
        sys.exit(f"error: reservation refused: {error.strerror}")

    print(f"reserved {figures['client_reserved'] >> 20} MiB; protected total {figures['protected_total'] >> 20} MiB",
          file=sys.stderr)
    os.execvp(arguments.program[0], arguments.program)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--card", help="PCI address of the card, such as 0000:03:00.0")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("show", help="print every reserve sysfs file").set_defaults(run=command_show)
    query = commands.add_parser("query", help="ledger figures through the ioctl")
    query.add_argument("--vram-bytes", action="store_true", help="print only the physical VRAM size in bytes")
    query.set_defaults(run=command_query)

    set_reserved = commands.add_parser("set-reserved", help="apply and save protected VRAM for this card (root)")
    set_reserved.add_argument("megabytes", help="MiB (minimum 512), or default to clear the saved choice")
    set_reserved.add_argument("--temporary", action="store_true", help="change only the current binding")
    set_reserved.set_defaults(run=command_set_reserved)

    run = commands.add_parser("run", help="run a program with a VRAM reservation")
    run.add_argument("--reserve", required=True, help="size such as 4G")
    run.add_argument("--desktop", action="store_true", help="also register as a desktop client (root or master)")
    run.add_argument("program", nargs=argparse.REMAINDER)
    run.set_defaults(run=command_run)

    arguments = parser.parse_args()

    if getattr(arguments, "program", None) and arguments.program[0] == "--":
        arguments.program = arguments.program[1:]

    arguments.run(arguments)


if __name__ == "__main__":
    main()
