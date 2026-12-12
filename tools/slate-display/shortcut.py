#!/usr/bin/python3
"""Assign only Super+P to the user's Slate Display picker, or restore GNOME's mapping."""
import argparse
from pathlib import Path
import shlex
from gi.repository import Gio

MEDIA = "org.gnome.settings-daemon.plugins.media-keys"
CUSTOM = MEDIA + ".custom-keybinding"
SLOT = "/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/slate-display/"
KEY = "<Super>p"


def put(settings, key, value):
    setter = settings.set_string if isinstance(value, str) else settings.set_strv
    if not setter(key, value):
        raise RuntimeError(f"The desktop disallowed a change to {key}.")


def change(action, binary):
    keyboard = Gio.Settings.new("org.gnome.mutter.keybindings")
    media = Gio.Settings.new(MEDIA)
    own = Gio.Settings.new_with_path(CUSTOM, SLOT)
    old_keys = keyboard.get_strv("switch-monitor")
    entries = media.get_strv("custom-keybindings")
    present = SLOT in entries
    if action == "status":
        print("GNOME display keys", old_keys)
        print("Slate", own.get_string("binding"), own.get_string("command") if present else "off")
        return
    if present and own.get_string("name") != "Slate Display":
        raise RuntimeError("A different shortcut occupies the Slate slot.")
    if action == "disable":
        if not present:
            return
        put(media, "custom-keybindings", [path for path in entries if path != SLOT])
        for field in ("binding", "name", "command"):
            own.reset(field)
        if KEY not in old_keys:
            put(keyboard, "switch-monitor", [KEY, *old_keys])
        Gio.Settings.sync()
        return

    if not binary.is_file():
        raise FileNotFoundError(binary)
    if not present and KEY not in old_keys:
        raise RuntimeError("Super+P is no longer assigned to the GNOME monitor switcher.")
    for path in entries:
        if path != SLOT and Gio.Settings.new_with_path(CUSTOM, path).get_string("binding").lower() == KEY.lower():
            raise RuntimeError("Another custom shortcut already owns Super+P.")
    if not all(s.is_writable(k) for s, k in [(keyboard,"switch-monitor"),(media,"custom-keybindings"),
                                             (own,"name"),(own,"binding"),(own,"command")]):
        raise RuntimeError("The desktop locks keyboard shortcut settings.")
    previous = {k: own.get_string(k) for k in ("binding", "command", "name")}
    try:
        put(own, "name", "Slate Display")
        put(own, "command", shlex.join([str(binary), "--project"]))
        put(keyboard, "switch-monitor", [k for k in old_keys if k != KEY])
        Gio.Settings.sync()
        put(own, "binding", KEY)
        if not present:
            put(media, "custom-keybindings", [*entries, SLOT])
        Gio.Settings.sync()
        if SLOT not in media.get_strv("custom-keybindings") or own.get_string("binding") != KEY:
            raise RuntimeError("GNOME did not retain the new shortcut.")
    except Exception:
        put(media, "custom-keybindings", entries)
        for field, value in previous.items():
            put(own, field, value)
        put(keyboard, "switch-monitor", old_keys)
        Gio.Settings.sync()
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["enable", "disable", "status"])
    args = parser.parse_args()
    change(args.action, Path(__file__).resolve().with_name("slate-display"))
