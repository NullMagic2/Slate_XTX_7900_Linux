#!/usr/bin/python3
"""Wayland wlroots display color and layout backend for Slate Display.

Speaks wl_output, zwlr_gamma_control_manager_v1, and zwlr_output_manager_v1
directly over the Wayland Unix socket using only Python's standard library.
A lightweight per-session keeper process owns the single Wayland connection so
confirmed gamma curves remain active after the Slate Display window closes,
while releasing exclusive gamma control whenever outputs are at defaults.
"""
from array import array
import fcntl
import glob
import hashlib
import json
import os
from pathlib import Path
import select
import socket
import struct
import subprocess
import sys
import tempfile
import time

IDLE_EXIT_SECONDS = 5.0
CONNECT_TIMEOUT = 3.0
DEFAULT_SCALES = (1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0)


def wayland_socket_path(display=None, runtime_dir=None):
    disp = display if display is not None else os.environ.get("WAYLAND_DISPLAY")
    if not disp:
        return None
    if os.path.isabs(disp):
        return Path(disp)
    base = runtime_dir if runtime_dir is not None else os.environ.get("XDG_RUNTIME_DIR")
    if not base:
        return None
    return Path(base) / disp


def identity_ramp(size):
    if size < 2:
        raise RuntimeError("This display has no editable gamma table.")
    ramp = [round(i * 65535 / (size - 1)) for i in range(size)]
    return [ramp, list(ramp), list(ramp)]


def read_connector_edid_md5(connector):
    if not connector:
        return None
    candidates = sorted(glob.glob(f"/sys/class/drm/card*-{connector}/edid"))
    for path in candidates:
        status_path = Path(path).with_name("status")
        try:
            if status_path.is_file() and status_path.read_text().strip() != "connected":
                continue
        except OSError:
            pass
        try:
            raw = Path(path).read_bytes()
            if raw:
                return hashlib.md5(raw, usedforsecurity=False).hexdigest()
        except OSError:
            continue
    return None


def _pack_string(text):
    raw = text.encode("utf-8") + b"\x00"
    pad = (-len(raw)) % 4
    return struct.pack("<I", len(raw)) + raw + b"\x00" * pad


def _unpack_string(payload, offset=0):
    length = struct.unpack_from("<I", payload, offset)[0]
    end = offset + 4 + length
    text = payload[offset + 4 : end - 1].decode("utf-8", "replace") if length else ""
    aligned = end + ((-length) % 4)
    return text, aligned


def _friendly_name(plug, make, model, description):
    make = (make or "").strip()
    model = (model or "").strip()
    if model and not model.lower().startswith("0x"):
        if make and make.lower() not in model.lower() and len(make) + len(model) < 28:
            return f"{make} {model}"
        return model
    if make:
        return make
    if description:
        text = description.strip()
        suffix = f" ({plug})"
        if text.endswith(suffix):
            text = text[: -len(suffix)].strip()
        if text:
            return text
    return plug


class WlError(RuntimeError):
    pass


class WlSession:
    """Minimal Wayland client maintaining outputs, wlr-gamma-control, and wlr-output-management."""

    def __init__(self, sock_path):
        self.sock_path = Path(sock_path)
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect(str(self.sock_path))
        self._buf = bytearray()
        self._next_id = 2
        self._free_ids = []

        self.registry_id = self._alloc_id()
        self.gamma_mgr_id = None
        self.gamma_mgr_global = None
        self.output_mgr_id = None
        self.output_mgr_global = None
        self.output_mgr_ver = 0
        self.xdg_output_mgr_id = None

        # wl_output tracking: global_name -> info dict, obj_id -> global_name
        self.wl_outputs = {}
        self._wl_output_by_obj = {}
        self._xdg_output_to_wl = {}

        # zwlr_output_manager_v1 tracking
        self.wlr_serial = 0
        self.wlr_done_seen = False
        self.heads = {}   # head_obj_id -> dict
        self.modes = {}   # mode_obj_id -> dict
        self.primary_plug = None

        # Active gamma controls: connector -> {"ctrl_id", "wl_obj", "size", "rgb"}
        self.active_gamma = {}
        self._gamma_by_ctrl = {}

        # Ephemeral probe / config states
        self._probe_state = {}
        self._config_state = {}

        self.generation = 1
        self.dirty = False
        self._dirty_clients = {}

        # wl_display.get_registry(registry_id)
        self._send(1, 1, struct.pack("<I", self.registry_id))
        self.roundtrip()
        # Second roundtrip receives wl_output / xdg_output / wlr_output_manager initial state.
        self.roundtrip()
        self.dirty = False

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass

    def _alloc_id(self):
        if self._free_ids:
            return self._free_ids.pop()
        oid = self._next_id
        self._next_id += 1
        return oid

    def _send(self, obj, op, payload=b"", fds=()):
        size = 8 + len(payload)
        msg = struct.pack("<II", obj, (size << 16) | op) + payload
        if fds:
            self.sock.sendmsg([msg], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array("i", fds))])
        else:
            self.sock.sendall(msg)

    def _read_some(self, nonblocking=False):
        if nonblocking:
            ready, _, _ = select.select([self.sock], [], [], 0)
            if not ready:
                return False
        chunk = self.sock.recv(65536)
        if not chunk:
            raise EOFError("Wayland compositor disconnected.")
        self._buf.extend(chunk)
        return True

    def _pop_event(self):
        if len(self._buf) < 8:
            return None
        obj, word = struct.unpack_from("<II", self._buf, 0)
        size = word >> 16
        op = word & 0xFFFF
        if size < 8:
            raise WlError("Malformed Wayland message header.")
        if len(self._buf) < size:
            return None
        payload = bytes(self._buf[8:size])
        del self._buf[:size]
        return obj, op, payload

    def drain_events(self):
        while self._read_some(nonblocking=True):
            pass
        while True:
            ev = self._pop_event()
            if ev is None:
                break
            self._dispatch(*ev)

    def roundtrip(self):
        cb_id = self._alloc_id()
        self._send(1, 0, struct.pack("<I", cb_id))
        while True:
            ev = self._pop_event()
            if ev is None:
                self._read_some(nonblocking=False)
                continue
            obj, op, payload = ev
            if obj == cb_id and op == 0:
                return
            self._dispatch(obj, op, payload)

    def _mark_changed(self, bump_generation=False):
        if bump_generation:
            self.generation += 1
        self.dirty = True
        for cid in list(self._dirty_clients):
            self._dirty_clients[cid] = True

    def _bind(self, global_name, iface, version):
        oid = self._alloc_id()
        payload = (
            struct.pack("<I", global_name)
            + _pack_string(iface)
            + struct.pack("<II", version, oid)
        )
        self._send(self.registry_id, 0, payload)
        return oid

    def _dispatch(self, obj, op, payload):
        if obj == 1:
            if op == 0:  # wl_display.error
                err_obj, code = struct.unpack_from("<II", payload, 0)
                msg, _ = _unpack_string(payload, 8)
                raise WlError(f"Wayland protocol error ({code} on object {err_obj}): {msg}")
            if op == 1:  # wl_display.delete_id
                oid = struct.unpack_from("<I", payload, 0)[0]
                if oid < 0xFF000000:
                    self._free_ids.append(oid)
            return

        if obj == self.registry_id:
            if op == 0:  # global
                gname = struct.unpack_from("<I", payload, 0)[0]
                iface, off = _unpack_string(payload, 4)
                ver = struct.unpack_from("<I", payload, off)[0]
                self._on_global(gname, iface, ver)
            elif op == 1:  # global_remove
                gname = struct.unpack_from("<I", payload, 0)[0]
                self._on_global_remove(gname)
            return

        if obj in self._wl_output_by_obj:
            self._on_wl_output(self._wl_output_by_obj[obj], op, payload)
            return

        if obj in self._xdg_output_to_wl:
            self._on_xdg_output(self._xdg_output_to_wl[obj], op, payload)
            return

        if obj == self.output_mgr_id:
            self._on_output_mgr(op, payload)
            return

        if obj in self.heads:
            self._on_head(obj, op, payload)
            return

        if obj in self.modes:
            self._on_mode(obj, op, payload)
            return

        if obj in self._probe_state:
            state = self._probe_state[obj]
            if op == 0:  # gamma_size
                state["size"] = struct.unpack_from("<I", payload, 0)[0]
            elif op == 1:  # failed
                state["failed"] = True
            return

        if obj in self._gamma_by_ctrl:
            connector = self._gamma_by_ctrl[obj]
            entry = self.active_gamma.get(connector)
            if op == 0 and entry is not None:  # gamma_size
                entry["size"] = struct.unpack_from("<I", payload, 0)[0]
            elif op == 1:  # failed (external takeover, mode change, or unplug)
                self._drop_gamma_control(connector, destroy=True)
                self._mark_changed(bump_generation=False)
            return

        if obj in self._config_state:
            if op == 0:
                self._config_state[obj] = "succeeded"
            elif op == 1:
                self._config_state[obj] = "failed"
            elif op == 2:
                self._config_state[obj] = "cancelled"

    def _on_global(self, gname, iface, ver):
        if iface == "zwlr_gamma_control_manager_v1" and self.gamma_mgr_id is None:
            self.gamma_mgr_id = self._bind(gname, iface, 1)
            self.gamma_mgr_global = gname
        elif iface == "zwlr_output_manager_v1" and self.output_mgr_id is None:
            bind_ver = min(ver, 4)
            self.output_mgr_id = self._bind(gname, iface, bind_ver)
            self.output_mgr_global = gname
            self.output_mgr_ver = bind_ver
        elif iface == "zxdg_output_manager_v1" and self.xdg_output_mgr_id is None:
            self.xdg_output_mgr_id = self._bind(gname, iface, min(ver, 3))
            # Attach xdg_output to any already-bound wl_output lacking v4 name.
            for info in self.wl_outputs.values():
                if info["version"] < 4 and not info.get("xdg_obj"):
                    self._bind_xdg_output(info)
        elif iface == "wl_output":
            bind_ver = min(ver, 4)
            oid = self._bind(gname, iface, bind_ver)
            info = dict(
                global_name=gname,
                obj_id=oid,
                version=bind_ver,
                name="",
                description="",
                make="",
                model="",
                x=0,
                y=0,
                transform=0,
                scale=1,
                width=0,
                height=0,
                refresh=0,
                modes=[],
                xdg_obj=None,
            )
            self.wl_outputs[gname] = info
            self._wl_output_by_obj[oid] = gname
            if bind_ver < 4 and self.xdg_output_mgr_id is not None:
                self._bind_xdg_output(info)
            self._mark_changed(bump_generation=True)

    def _bind_xdg_output(self, info):
        xdg_id = self._alloc_id()
        self._send(self.xdg_output_mgr_id, 1, struct.pack("<II", xdg_id, info["obj_id"]))
        info["xdg_obj"] = xdg_id
        self._xdg_output_to_wl[xdg_id] = info["global_name"]

    def _on_global_remove(self, gname):
        if gname in self.wl_outputs:
            info = self.wl_outputs.pop(gname)
            oid = info["obj_id"]
            self._wl_output_by_obj.pop(oid, None)
            if info.get("xdg_obj"):
                xdg_id = info["xdg_obj"]
                self._xdg_output_to_wl.pop(xdg_id, None)
                self._send(xdg_id, 0)  # zxdg_output_v1.destroy
            if info["name"] in self.active_gamma:
                self._drop_gamma_control(info["name"], destroy=True)
            if info["version"] >= 3:
                self._send(oid, 0)  # wl_output.release
            self._mark_changed(bump_generation=True)
        elif gname == self.gamma_mgr_global:
            self.gamma_mgr_id = None
            self.gamma_mgr_global = None
            for connector in list(self.active_gamma):
                self._drop_gamma_control(connector, destroy=False)
            self._mark_changed(bump_generation=True)
        elif gname == self.output_mgr_global:
            self.output_mgr_id = None
            self.output_mgr_global = None
            self.heads.clear()
            self.modes.clear()
            self._mark_changed(bump_generation=True)

    def _on_wl_output(self, gname, op, payload):
        info = self.wl_outputs.get(gname)
        if not info:
            return
        if op == 0:  # geometry
            x, y, _pw, _ph, _sub = struct.unpack_from("<iiiii", payload, 0)
            make, off = _unpack_string(payload, 20)
            model, off = _unpack_string(payload, off)
            transform = struct.unpack_from("<i", payload, off)[0]
            info.update(x=x, y=y, make=make, model=model, transform=transform)
        elif op == 1:  # mode
            flags, width, height, refresh = struct.unpack_from("<Iiii", payload, 0)
            info["modes"].append((flags, width, height, refresh))
            if flags & 1:
                info.update(width=width, height=height, refresh=refresh)
        elif op == 3:  # scale
            info["scale"] = struct.unpack_from("<i", payload, 0)[0]
        elif op == 4:  # name (v4)
            info["name"], _ = _unpack_string(payload, 0)
        elif op == 5:  # description (v4)
            info["description"], _ = _unpack_string(payload, 0)

    def _on_xdg_output(self, gname, op, payload):
        info = self.wl_outputs.get(gname)
        if not info:
            return
        if op == 3 and not info["name"]:
            info["name"], _ = _unpack_string(payload, 0)
        elif op == 4 and not info["description"]:
            info["description"], _ = _unpack_string(payload, 0)

    def _on_output_mgr(self, op, payload):
        if op == 0:  # head(new_id)
            hid = struct.unpack_from("<I", payload, 0)[0]
            self.heads[hid] = dict(
                id=hid,
                name="",
                description="",
                make="",
                model="",
                serial="",
                enabled=False,
                x=0,
                y=0,
                transform=0,
                scale=1.0,
                current_mode=None,
                modes=[],
            )
        elif op == 1:  # done(serial)
            self.wlr_serial = struct.unpack_from("<I", payload, 0)[0]
            if self.wlr_done_seen:
                self._mark_changed(bump_generation=True)
            self.wlr_done_seen = True
        elif op == 2:  # finished
            self.output_mgr_id = None

    def _on_head(self, hid, op, payload):
        head = self.heads.get(hid)
        if not head:
            return
        if op == 0:
            head["name"], _ = _unpack_string(payload, 0)
        elif op == 1:
            head["description"], _ = _unpack_string(payload, 0)
        elif op == 3:  # mode(new_id)
            mid = struct.unpack_from("<I", payload, 0)[0]
            self.modes[mid] = dict(id=mid, head_id=hid, width=0, height=0, refresh=0, preferred=False)
            head["modes"].append(mid)
        elif op == 4:
            head["enabled"] = bool(struct.unpack_from("<i", payload, 0)[0])
        elif op == 5:
            head["current_mode"] = struct.unpack_from("<I", payload, 0)[0]
        elif op == 6:
            head["x"], head["y"] = struct.unpack_from("<ii", payload, 0)
        elif op == 7:
            head["transform"] = struct.unpack_from("<i", payload, 0)[0]
        elif op == 8:
            head["scale"] = struct.unpack_from("<i", payload, 0)[0] / 256.0
        elif op == 9:  # finished
            for mid in head["modes"]:
                self.modes.pop(mid, None)
            self.heads.pop(hid, None)
            if self.output_mgr_ver >= 3:
                self._send(hid, 0)  # zwlr_output_head_v1.release
        elif op == 10:
            head["make"], _ = _unpack_string(payload, 0)
        elif op == 11:
            head["model"], _ = _unpack_string(payload, 0)
        elif op == 12:
            head["serial"], _ = _unpack_string(payload, 0)

    def _on_mode(self, mid, op, payload):
        mode = self.modes.get(mid)
        if not mode:
            return
        if op == 0:
            mode["width"], mode["height"] = struct.unpack_from("<ii", payload, 0)
        elif op == 1:
            mode["refresh"] = struct.unpack_from("<i", payload, 0)[0]
        elif op == 2:
            mode["preferred"] = True
        elif op == 3:  # finished
            head = self.heads.get(mode["head_id"])
            if head and mid in head["modes"]:
                head["modes"].remove(mid)
            self.modes.pop(mid, None)
            if self.output_mgr_ver >= 3:
                self._send(mid, 0)  # zwlr_output_mode_v1.release

    def _drop_gamma_control(self, connector, destroy=True):
        entry = self.active_gamma.pop(connector, None)
        if not entry:
            return
        ctrl_id = entry["ctrl_id"]
        self._gamma_by_ctrl.pop(ctrl_id, None)
        if destroy:
            try:
                self._send(ctrl_id, 1)  # zwlr_gamma_control_v1.destroy
            except OSError:
                pass

    def _wl_output_for_connector(self, connector):
        for info in self.wl_outputs.values():
            if info["name"] == connector:
                return info
        return None

    def _probe_gamma_size(self, wl_obj):
        if self.gamma_mgr_id is None:
            raise RuntimeError("Wayland compositor does not support wlr-gamma-control.")
        ctrl_id = self._alloc_id()
        state = {"size": None, "failed": False}
        self._probe_state[ctrl_id] = state
        try:
            self._send(self.gamma_mgr_id, 0, struct.pack("<II", ctrl_id, wl_obj))
            self.roundtrip()
        finally:
            self._probe_state.pop(ctrl_id, None)
            self._send(ctrl_id, 1)  # destroy probe immediately
            self.roundtrip()
        if state["failed"]:
            raise RuntimeError("Another color service already controls this display.")
        size = state["size"]
        if not size or size < 2:
            raise RuntimeError("This display has no editable gamma table.")
        return size

    def outputs(self):
        self.roundtrip()
        if self.gamma_mgr_id is None and self.output_mgr_id is None:
            raise RuntimeError(
                "Wayland display controls unavailable (compositor lacks wlr-gamma-control)."
            )
        items = []
        if self.heads:
            ordered = sorted(
                self.heads.values(),
                key=lambda h: (not h["name"].startswith(("eDP-", "LVDS-", "DSI-")), h["name"]),
            )
            for head in ordered:
                plug = head["name"] or f"output-{head['id']}"
                identity = [plug, head["make"], head["model"], head["serial"]]
                key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:20]
                name = _friendly_name(plug, head["make"], head["model"], head["description"])
                if not head["enabled"] or head["current_mode"] not in self.modes:
                    items.append((
                        dict(id=key, name=name, description=plug,
                             reason="Display disabled", available=False, connector=plug),
                        None,
                    ))
                    continue
                mode = self.modes[head["current_mode"]]
                hz = mode["refresh"] / 1000.0 if mode["refresh"] else 0.0
                desc = (
                    f"{plug} · {mode['width']} × {mode['height']} · {hz:g} Hz"
                    if hz else f"{plug} · {mode['width']} × {mode['height']}"
                )
                wl = self._wl_output_for_connector(plug)
                reason = ""
                if self.gamma_mgr_id is None:
                    reason = "Compositor does not support Wayland gamma control."
                elif wl is None:
                    reason = "Display output is not ready."
                edid = read_connector_edid_md5(plug)
                items.append((
                    dict(id=key, name=name, description=desc, reason=reason,
                         available=not reason, connector=plug, edid=edid),
                    [self.generation, plug] if not reason else None,
                ))
        else:
            ordered = sorted(
                self.wl_outputs.values(),
                key=lambda o: (not o["name"].startswith(("eDP-", "LVDS-", "DSI-")), o["name"], o["global_name"]),
            )
            for info in ordered:
                plug = info["name"] or f"output-{info['global_name']}"
                identity = [plug, info["make"], info["model"], ""]
                key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:20]
                name = _friendly_name(plug, info["make"], info["model"], info["description"])
                hz = info["refresh"] / 1000.0 if info["refresh"] else 0.0
                desc = (
                    f"{plug} · {info['width']} × {info['height']} · {hz:g} Hz"
                    if info["width"] and info["height"] and hz
                    else (f"{plug} · {info['width']} × {info['height']}" if info["width"] else plug)
                )
                reason = "" if self.gamma_mgr_id is not None else "Compositor does not support Wayland gamma control."
                edid = read_connector_edid_md5(plug)
                items.append((
                    dict(id=key, name=name, description=desc, reason=reason,
                         available=not reason, connector=plug, edid=edid),
                    [self.generation, plug] if not reason else None,
                ))
        return items

    def read_gamma(self, target):
        self.roundtrip()
        gen, plug = target
        if gen != self.generation:
            raise RuntimeError("Monitor layout changed. Reopen the panel.")
        wl = self._wl_output_for_connector(plug)
        if wl is None:
            raise RuntimeError("The selected display is no longer connected.")
        entry = self.active_gamma.get(plug)
        if entry is not None and entry["wl_obj"] == wl["obj_id"]:
            return entry["rgb"]
        size = self._probe_gamma_size(wl["obj_id"])
        return identity_ramp(size)

    def write_gamma(self, target, rgb):
        self.roundtrip()
        gen, plug = target
        if gen != self.generation:
            raise RuntimeError("Monitor layout changed. Reopen the panel.")
        wl = self._wl_output_for_connector(plug)
        if wl is None:
            raise RuntimeError("The selected display is no longer connected.")
        if self.gamma_mgr_id is None:
            raise RuntimeError("Compositor does not support Wayland gamma control.")
        if len(rgb) != 3 or len(rgb[0]) < 2 or len({len(ch) for ch in rgb}) != 1:
            raise RuntimeError("Invalid gamma table.")
        size = len(rgb[0])

        # Writing the identity ramp releases exclusive gamma ownership cleanly.
        if rgb == identity_ramp(size):
            if plug in self.active_gamma:
                self._drop_gamma_control(plug, destroy=True)
                self.roundtrip()
            return

        entry = self.active_gamma.get(plug)
        if entry is None or entry["wl_obj"] != wl["obj_id"]:
            if entry is not None:
                self._drop_gamma_control(plug, destroy=True)
            ctrl_id = self._alloc_id()
            entry = {"ctrl_id": ctrl_id, "wl_obj": wl["obj_id"], "size": None, "rgb": None}
            self.active_gamma[plug] = entry
            self._gamma_by_ctrl[ctrl_id] = plug
            self._send(self.gamma_mgr_id, 0, struct.pack("<II", ctrl_id, wl["obj_id"]))
            self.roundtrip()
            if plug not in self.active_gamma:
                raise RuntimeError("Another color service already controls this display.")
            if entry["size"] != size:
                self._drop_gamma_control(plug, destroy=True)
                self.roundtrip()
                raise RuntimeError("Monitor gamma table size changed. Reopen the panel.")

        raw = b"".join(array("H", ch).tobytes() for ch in rgb)
        fd = None
        tmp_file = None
        try:
            try:
                fd = os.memfd_create("slate-gamma")
            except (AttributeError, OSError):
                tmp_file = tempfile.TemporaryFile()
                fd = tmp_file.fileno()
            view = memoryview(raw)
            written = 0
            while written < len(view):
                written += os.write(fd, view[written:])
            os.lseek(fd, 0, os.SEEK_SET)
            self._send(entry["ctrl_id"], 0, b"", fds=(fd,))
        finally:
            if tmp_file is not None:
                tmp_file.close()
            elif fd is not None:
                os.close(fd)

        entry["rgb"] = [list(ch) for ch in rgb]
        self.roundtrip()
        if plug not in self.active_gamma:
            raise RuntimeError("The desktop rejected the color adjustment.")

    def _mode_id(self, mode):
        return f"{mode['width']}x{mode['height']}@{mode['refresh']}"

    def get_current_state(self):
        self.roundtrip()
        if not self.heads:
            # Read-only fallback when compositor lacks zwlr_output_manager_v1.
            monitors = []
            logical = []
            for idx, info in enumerate(sorted(self.wl_outputs.values(), key=lambda o: o["name"])):
                plug = info["name"] or f"output-{info['global_name']}"
                spec = (plug, info["make"], info["model"], "")
                scale = float(info["scale"] or 1)
                scales = sorted(set(DEFAULT_SCALES) | {scale})
                w, h, r = info["width"], info["height"], info["refresh"]
                mid = f"{w}x{h}@{r}"
                modes = [(mid, w, h, r / 1000.0, scale, scales, {"is-current": True, "is-preferred": True})] if w and h else []
                opts = {"display-name": _friendly_name(plug, info["make"], info["model"], info["description"]),
                        "is-builtin": plug.startswith(("eDP-", "LVDS-", "DSI-"))}
                monitors.append((spec, modes, opts))
                if modes:
                    logical.append((info["x"], info["y"], scale, info["transform"], idx == 0, [spec], {}))
            return (self.generation, monitors, logical, {"layout-mode": 1})

        monitors = []
        grouped = {}
        group_order = []
        ordered = sorted(
            self.heads.values(),
            key=lambda h: (not h["name"].startswith(("eDP-", "LVDS-", "DSI-")), h["name"]),
        )
        for head in ordered:
            plug = head["name"] or f"output-{head['id']}"
            spec = (plug, head["make"], head["model"], head["serial"])
            scale = round(head["scale"], 4) if head["scale"] > 0 else 1.0
            scales = sorted(set(DEFAULT_SCALES) | {scale})
            mode_list = []
            seen_ids = set()
            for mid in head["modes"]:
                mode = self.modes.get(mid)
                if not mode or not mode["width"] or not mode["height"]:
                    continue
                ms = self._mode_id(mode)
                if ms in seen_ids:
                    continue
                seen_ids.add(ms)
                is_cur = head["enabled"] and head["current_mode"] == mid
                mode_list.append((
                    ms,
                    mode["width"],
                    mode["height"],
                    mode["refresh"] / 1000.0,
                    scale,
                    scales,
                    {"is-current": is_cur, "is-preferred": bool(mode["preferred"])},
                ))
            opts = {
                "display-name": _friendly_name(plug, head["make"], head["model"], head["description"]),
                "is-builtin": plug.startswith(("eDP-", "LVDS-", "DSI-")),
            }
            monitors.append((spec, mode_list, opts))
            if head["enabled"] and head["current_mode"] in self.modes:
                gkey = (head["x"], head["y"], scale, head["transform"])
                if gkey not in grouped:
                    grouped[gkey] = []
                    group_order.append(gkey)
                grouped[gkey].append(spec)

        logical = []
        primary_index = None
        if self.primary_plug:
            for idx, gkey in enumerate(group_order):
                if any(spec[0] == self.primary_plug for spec in grouped[gkey]):
                    primary_index = idx
                    break
        if primary_index is None:
            for idx, gkey in enumerate(group_order):
                if gkey[0] == 0 and gkey[1] == 0:
                    primary_index = idx
                    break
        if primary_index is None and group_order:
            primary_index = 0
        for idx, gkey in enumerate(group_order):
            x, y, scale, transform = gkey
            specs = grouped[gkey]
            logical.append((x, y, scale, transform, idx == primary_index, specs, {}))
        return (self.wlr_serial, monitors, logical, {"layout-mode": 1})

    def apply_monitors_config(self, serial, method, groups):
        self.roundtrip()
        if self.output_mgr_id is None or not self.heads:
            raise RuntimeError("This Wayland compositor does not support layout changes.")
        if serial != self.wlr_serial:
            raise RuntimeError("The monitor layout changed. Try again.")

        desired = {}
        new_primary = None
        for x, y, scale, transform, primary, items in groups:
            for plug, mode_id in items:
                desired[plug] = (int(x), int(y), float(scale), int(transform), mode_id)
                if primary and new_primary is None:
                    new_primary = plug

        cfg_id = self._alloc_id()
        self._config_state[cfg_id] = None
        try:
            self._send(self.output_mgr_id, 0, struct.pack("<II", cfg_id, serial))
            for hid, head in self.heads.items():
                plug = head["name"] or f"output-{hid}"
                if plug in desired:
                    x, y, scale, transform, mode_id = desired[plug]
                    hcfg_id = self._alloc_id()
                    self._send(cfg_id, 0, struct.pack("<II", hcfg_id, hid))  # enable_head
                    target_mid = None
                    for mid in head["modes"]:
                        mode = self.modes.get(mid)
                        if mode and self._mode_id(mode) == mode_id:
                            target_mid = mid
                            break
                    if target_mid is None:
                        raise RuntimeError("The monitor layout changed. Try again.")
                    self._send(hcfg_id, 0, struct.pack("<I", target_mid))         # set_mode
                    self._send(hcfg_id, 2, struct.pack("<ii", x, y))              # set_position
                    self._send(hcfg_id, 3, struct.pack("<i", transform))          # set_transform
                    self._send(hcfg_id, 4, struct.pack("<i", round(scale * 256))) # set_scale
                else:
                    self._send(cfg_id, 1, struct.pack("<I", hid))  # disable_head

            # method 0 = VERIFY (test), method 1 = TEMPORARY (apply)
            self._send(cfg_id, 3 if method == 0 else 2)
            while self._config_state.get(cfg_id) is None:
                self.roundtrip()
            outcome = self._config_state[cfg_id]
        finally:
            self._config_state.pop(cfg_id, None)
            try:
                self._send(cfg_id, 4)  # destroy
                self.roundtrip()
            except OSError:
                pass

        if outcome == "cancelled":
            raise RuntimeError("The monitor layout changed. Try again.")
        if outcome != "succeeded":
            raise RuntimeError("The desktop could not apply this layout.")
        # Pull the new wlr_output_manager serial after a successful apply.
        if method != 0:
            self.primary_plug = new_primary
            self.roundtrip()


def _send_frame(sock, obj):
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8") + b"\n"
    sock.sendall(raw)


class KeeperServer:
    """Single-threaded Unix-socket server owning one WlSession for the user session."""

    def __init__(self, sock_path, wl_path, idle_timeout=IDLE_EXIT_SECONDS):
        self.sock_path = Path(sock_path)
        self.wl_path = Path(wl_path)
        self.idle_timeout = idle_timeout
        self.session = WlSession(self.wl_path)
        self.session._dirty_clients = {}
        self.sock_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            self.sock_path.unlink()
        except FileNotFoundError:
            pass
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(str(self.sock_path))
        os.chmod(self.sock_path, 0o600)
        self.server.listen(16)
        self.clients = {}  # fd -> {"sock", "buf"}
        self.idle_since = None

    def close(self):
        for info in list(self.clients.values()):
            try:
                info["sock"].close()
            except OSError:
                pass
        self.clients.clear()
        try:
            self.server.close()
        except OSError:
            pass
        self.session.close()
        try:
            self.sock_path.unlink()
        except OSError:
            pass

    def _handle_req(self, cid, req):
        op = req["op"]
        if op == "ping":
            return {"ok": True}
        if op == "outputs":
            return self.session.outputs()
        if op == "read":
            return self.session.read_gamma(req["target"])
        if op == "write":
            self.session.write_gamma(req["target"], req["rgb"])
            return None
        if op == "changed":
            self.session.drain_events()
            dirty = self.session._dirty_clients.get(cid, False)
            self.session._dirty_clients[cid] = False
            return dirty
        if op == "get_current_state":
            return self.session.get_current_state()
        if op == "apply_monitors_config":
            self.session.apply_monitors_config(req["serial"], req["method"], req["groups"])
            return None
        raise ValueError(f"Unknown keeper command: {op}")

    def serve_forever(self):
        try:
            while True:
                if not self.clients and not self.session.active_gamma:
                    if self.idle_since is None:
                        self.idle_since = time.monotonic()
                    remaining = self.idle_timeout - (time.monotonic() - self.idle_since)
                    if remaining <= 0:
                        break
                    timeout = remaining
                else:
                    self.idle_since = None
                    timeout = None

                rlist = [self.server, self.session.sock] + [c["sock"] for c in self.clients.values()]
                ready, _, _ = select.select(rlist, [], [], timeout)

                if self.session.sock in ready:
                    self.session.drain_events()

                if self.server in ready:
                    conn, _ = self.server.accept()
                    cid = conn.fileno()
                    self.clients[cid] = {"sock": conn, "buf": b""}
                    self.session._dirty_clients[cid] = False

                for cid, info in list(self.clients.items()):
                    conn = info["sock"]
                    if conn not in ready:
                        continue
                    try:
                        chunk = conn.recv(65536)
                    except OSError:
                        chunk = b""
                    if not chunk:
                        self.clients.pop(cid, None)
                        self.session._dirty_clients.pop(cid, None)
                        try:
                            conn.close()
                        except OSError:
                            pass
                        continue
                    info["buf"] += chunk
                    while b"\n" in info["buf"]:
                        line, info["buf"] = info["buf"].split(b"\n", 1)
                        try:
                            res = {"result": self._handle_req(cid, json.loads(line))}
                        except (RuntimeError, OSError, ValueError, KeyError, TypeError) as exc:
                            res = {"error": str(exc)}
                        try:
                            _send_frame(conn, res)
                        except OSError:
                            self.clients.pop(cid, None)
                            self.session._dirty_clients.pop(cid, None)
                            try:
                                conn.close()
                            except OSError:
                                pass
                            break
        except (EOFError, OSError, WlError):
            pass
        finally:
            self.close()


class WlrDisplay:
    """Drop-in alternative to Mutter for wlroots-compatible Wayland compositors."""

    def __init__(self, folder, wl_path=None):
        self.folder = Path(folder)
        self.wl_path = Path(wl_path) if wl_path is not None else wayland_socket_path()
        self._sock = None
        self._buf = b""

    def _keeper_sock_path(self):
        tag = hashlib.sha256(str(self.wl_path).encode("utf-8")).hexdigest()[:12]
        return self.folder / f"wlr-keeper-{tag}.sock"

    def _connect(self):
        if self._sock is not None:
            return self._sock
        if self.wl_path is None or not self.wl_path.exists():
            raise RuntimeError("Wayland display socket is unavailable.")
        sock_path = self._keeper_sock_path()
        self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)

        # Fast path: keeper already running for this Wayland session.
        conn = self._try_connect(sock_path)
        if conn is not None:
            self._sock = conn
            self._buf = b""
            return conn

        lock_path = sock_path.with_suffix(".lock")
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            conn = self._try_connect(sock_path)
            if conn is None:
                res = subprocess.run(
                    [sys.executable, str(Path(__file__).resolve()), "--start-keeper", str(sock_path), str(self.wl_path)],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=CONNECT_TIMEOUT,
                    check=False,
                )
                if res.returncode != 0:
                    detail = (res.stderr or res.stdout or "").strip()
                    raise RuntimeError(detail or "Could not connect to the Wayland display service.")
                conn = self._try_connect(sock_path)
        if conn is None:
            raise RuntimeError("Could not connect to the Wayland display service.")
        self._sock = conn
        self._buf = b""
        return conn

    def _try_connect(self, sock_path):
        if not sock_path.exists():
            return None
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.connect(str(sock_path))
            return s
        except OSError:
            s.close()
            return None

    def _drop(self):
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
            self._buf = b""

    def _rpc(self, req):
        for attempt in range(2):
            conn = self._connect()
            try:
                _send_frame(conn, req)
                while b"\n" not in self._buf:
                    chunk = conn.recv(65536)
                    if not chunk:
                        raise EOFError("Wayland display keeper disconnected.")
                    self._buf += chunk
                line, self._buf = self._buf.split(b"\n", 1)
                reply = json.loads(line)
                if "error" in reply:
                    raise RuntimeError(reply["error"])
                return reply["result"]
            except (EOFError, BrokenPipeError, ConnectionResetError):
                self._drop()
                if attempt == 1:
                    raise RuntimeError("Lost connection to the Wayland display service.")

    def changed(self):
        if self._sock is None:
            return False
        return bool(self._rpc({"op": "changed"}))

    def outputs(self):
        for item, target in self._rpc({"op": "outputs"}):
            yield item, tuple(target) if target is not None else None

    def read(self, target):
        return self._rpc({"op": "read", "target": list(target)})

    def write(self, target, rgb):
        self._rpc({"op": "write", "target": list(target), "rgb": rgb})

    def call(self, method, args=None):
        if method == "GetCurrentState":
            serial, monitors, logical, props = self._rpc({"op": "get_current_state"})
            # Re-tuplize JSON arrays to match Layout's expected tuple structure.
            m_tuples = [
                (
                    tuple(spec),
                    [(m[0], m[1], m[2], m[3], m[4], list(m[5]), dict(m[6])) for m in modes],
                    dict(opts),
                )
                for spec, modes, opts in monitors
            ]
            g_tuples = [
                (g[0], g[1], g[2], g[3], g[4], [tuple(s) for s in g[5]], dict(g[6]))
                for g in logical
            ]
            return (serial, m_tuples, g_tuples, dict(props))
        if method == "ApplyMonitorsConfig":
            serial, method_kind, groups, _options = args.unpack()
            wire_groups = [
                [g[0], g[1], g[2], g[3], g[4], [[p, m] for p, m, _ in g[5]]]
                for g in groups
            ]
            self._rpc({
                "op": "apply_monitors_config",
                "serial": serial,
                "method": method_kind,
                "groups": wire_groups,
            })
            return None
        raise RuntimeError(f"Unsupported Wayland display call: {method}")


def _start_keeper_daemon(sock_path, wl_path):
    r_fd, w_fd = os.pipe()
    pid = os.fork()
    if pid > 0:
        os.close(w_fd)
        os.waitpid(pid, 0)
        chunks = []
        while True:
            data = os.read(r_fd, 4096)
            if not data:
                break
            chunks.append(data)
        os.close(r_fd)
        status = b"".join(chunks).decode("utf-8", "replace").strip()
        if status == "OK":
            return 0
        sys.stderr.write((status or "Failed to start Wayland display keeper.") + "\n")
        return 1

    os.close(r_fd)
    os.setsid()
    pid2 = os.fork()
    if pid2 > 0:
        os._exit(0)

    devnull = os.open(os.devnull, os.O_RDWR)
    for fd in (0, 1, 2):
        os.dup2(devnull, fd)
    if devnull > 2:
        os.close(devnull)
    try:
        server = KeeperServer(sock_path, wl_path)
    except Exception as exc:
        try:
            os.write(w_fd, str(exc).encode("utf-8", "replace"))
        finally:
            os.close(w_fd)
        os._exit(1)
    os.write(w_fd, b"OK")
    os.close(w_fd)
    server.serve_forever()
    os._exit(0)


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--start-keeper":
        sys.exit(_start_keeper_daemon(sys.argv[2], sys.argv[3]))
    elif len(sys.argv) >= 4 and sys.argv[1] == "--keeper":
        KeeperServer(sys.argv[2], sys.argv[3]).serve_forever()
    else:
        sys.exit("Usage: wlr.py --start-keeper <socket-path> <wayland-socket-path>")
