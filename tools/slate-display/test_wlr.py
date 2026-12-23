"""Wayland wlroots backend tests using an in-process mock compositor socket."""
from array import array
import os
from pathlib import Path
import select
import socket
import struct
import tempfile
import threading
import unittest
from unittest.mock import patch

import backend
from backend import Backend, DEFAULTS, curves, select_display
from projection import Layout
import wlr
from wlr import WlrDisplay, identity_ramp


def _pack_str(text):
    raw = text.encode("utf-8") + b"\x00"
    pad = (-len(raw)) % 4
    return struct.pack("<I", len(raw)) + raw + b"\x00" * pad


def _unpack_str(payload, offset=0):
    length = struct.unpack_from("<I", payload, offset)[0]
    end = offset + 4 + length
    text = payload[offset + 4 : end - 1].decode("utf-8", "replace") if length else ""
    return text, end + ((-length) % 4)


def _msg(obj, op, payload=b""):
    return struct.pack("<II", obj, ((8 + len(payload)) << 16) | op) + payload


class MockWaylandCompositor:
    """Minimal wlroots-compatible mock Wayland server for unit testing."""

    def __init__(self, sock_path, gamma_size=16, two_heads=True, allow_gamma=True):
        self.sock_path = Path(sock_path)
        self.gamma_size = gamma_size
        self.allow_gamma = allow_gamma
        self.serial = 1
        self.heads = [
            dict(
                id=0xFF000001,
                name="HDMI-A-2",
                desc="ASUSTek COMPUTER INC ASUS PA279 0x000194ED (HDMI-A-2)",
                make="ASUS PA279",
                model="0x000194ED",
                serial="",
                enabled=True,
                x=0,
                y=0,
                transform=0,
                scale=2.0,
                modes=[
                    dict(id=0xFF000011, w=3840, h=2160, refresh=60000, preferred=True),
                    dict(id=0xFF000012, w=1920, h=1080, refresh=60000, preferred=False),
                ],
                current_mode=0xFF000011,
            ),
        ]
        if two_heads:
            self.heads.append(
                dict(
                    id=0xFF000002,
                    name="DP-1",
                    desc="Dell U2720Q (DP-1)",
                    make="Dell",
                    model="U2720Q",
                    serial="ABC123",
                    enabled=False,
                    x=0,
                    y=0,
                    transform=0,
                    scale=1.0,
                    modes=[
                        dict(id=0xFF000021, w=1920, h=1080, refresh=60000, preferred=True),
                    ],
                    current_mode=None,
                )
            )
        self.gamma_writes = []  # list of (connector, [r, g, b])
        self.active_ctrl = {}   # connector -> (conn, ctrl_id)
        self.config_applies = []
        self.reject_gamma = False

        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._server.bind(str(self.sock_path))
        self._server.listen(8)
        self._clients = []
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def close(self):
        self._stop.set()
        try:
            self._server.close()
        except OSError:
            pass
        for conn in list(self._clients):
            try:
                conn.close()
            except OSError:
                pass
        self._thread.join(timeout=2)

    def simulate_external_takeover(self, connector):
        with self._lock:
            pair = self.active_ctrl.pop(connector, None)
            if pair:
                conn, ctrl_id = pair
                conn.sendall(_msg(ctrl_id, 1))  # zwlr_gamma_control_v1.failed

    def _run(self):
        states = {}
        while not self._stop.is_set():
            rlist = [self._server] + list(states.keys())
            try:
                ready, _, _ = select.select(rlist, [], [], 0.05)
            except OSError:
                break
            if self._server in ready:
                try:
                    conn, _ = self._server.accept()
                except OSError:
                    break
                self._clients.append(conn)
                states[conn] = dict(
                    buf=bytearray(),
                    fds=[],
                    registry_id=None,
                    gamma_mgr_id=None,
                    output_mgr_id=None,
                    wl_outputs={},    # obj_id -> connector
                    gamma_ctrls={},   # ctrl_id -> connector
                    configs={},       # cfg_id -> {"serial", "heads": {}, "hcfgs": {}}
                )
            for conn in list(states.keys()):
                if conn not in ready:
                    continue
                st = states[conn]
                try:
                    data, ancdata, _, _ = conn.recvmsg(65536, socket.CMSG_SPACE(16 * 4))
                except OSError:
                    data = b""
                    ancdata = []
                if not data:
                    with self._lock:
                        for plug, pair in list(self.active_ctrl.items()):
                            if pair[0] is conn:
                                self.active_ctrl.pop(plug, None)
                    states.pop(conn, None)
                    try:
                        conn.close()
                    except OSError:
                        pass
                    continue
                for cmsg_level, cmsg_type, cmsg_data in ancdata:
                    if cmsg_level == socket.SOL_SOCKET and cmsg_type == socket.SCM_RIGHTS:
                        arr = array("i")
                        arr.frombytes(cmsg_data[: len(cmsg_data) - (len(cmsg_data) % arr.itemsize)])
                        st["fds"].extend(arr)
                st["buf"].extend(data)
                while len(st["buf"]) >= 8:
                    obj, word = struct.unpack_from("<II", st["buf"], 0)
                    size = word >> 16
                    op = word & 0xFFFF
                    if len(st["buf"]) < size:
                        break
                    payload = bytes(st["buf"][8:size])
                    del st["buf"][:size]
                    self._handle(conn, st, obj, op, payload)

    def _send_wlr_heads(self, conn, mgr_id):
        out = bytearray()
        for head in self.heads:
            hid = head["id"]
            out += _msg(mgr_id, 0, struct.pack("<I", hid))
            out += _msg(hid, 0, _pack_str(head["name"]))
            out += _msg(hid, 1, _pack_str(head["desc"]))
            out += _msg(hid, 10, _pack_str(head["make"]))
            out += _msg(hid, 11, _pack_str(head["model"]))
            out += _msg(hid, 12, _pack_str(head["serial"]))
            for m in head["modes"]:
                mid = m["id"]
                out += _msg(hid, 3, struct.pack("<I", mid))
                out += _msg(mid, 0, struct.pack("<ii", m["w"], m["h"]))
                out += _msg(mid, 1, struct.pack("<i", m["refresh"]))
                if m["preferred"]:
                    out += _msg(mid, 2)
            out += _msg(hid, 4, struct.pack("<i", 1 if head["enabled"] else 0))
            if head["enabled"] and head["current_mode"]:
                out += _msg(hid, 5, struct.pack("<I", head["current_mode"]))
                out += _msg(hid, 6, struct.pack("<ii", head["x"], head["y"]))
                out += _msg(hid, 7, struct.pack("<i", head["transform"]))
                out += _msg(hid, 8, struct.pack("<i", round(head["scale"] * 256)))
        out += _msg(mgr_id, 1, struct.pack("<I", self.serial))
        conn.sendall(out)

    def _send_wl_output_info(self, conn, oid, head):
        out = bytearray()
        out += _msg(
            oid,
            0,
            struct.pack("<iiiii", head["x"], head["y"], 600, 340, 0)
            + _pack_str(head["make"])
            + _pack_str(head["model"])
            + struct.pack("<i", head["transform"]),
        )
        for m in head["modes"]:
            flags = (1 if head["current_mode"] == m["id"] else 0) | (2 if m["preferred"] else 0)
            out += _msg(oid, 1, struct.pack("<Iiii", flags, m["w"], m["h"], m["refresh"]))
        out += _msg(oid, 3, struct.pack("<i", round(head["scale"])))
        out += _msg(oid, 4, _pack_str(head["name"]))
        out += _msg(oid, 5, _pack_str(head["desc"]))
        out += _msg(oid, 2)
        conn.sendall(out)

    def _handle(self, conn, st, obj, op, payload):
        if obj == 1:
            if op == 0:  # sync
                cb_id = struct.unpack_from("<I", payload, 0)[0]
                conn.sendall(_msg(cb_id, 0, struct.pack("<I", 0)) + _msg(1, 1, struct.pack("<I", cb_id)))
            elif op == 1:  # get_registry
                reg_id = struct.unpack_from("<I", payload, 0)[0]
                st["registry_id"] = reg_id
                out = bytearray()
                for idx, head in enumerate(self.heads, start=10):
                    if head["enabled"]:
                        out += _msg(reg_id, 0, struct.pack("<I", idx) + _pack_str("wl_output") + struct.pack("<I", 4))
                if self.allow_gamma:
                    out += _msg(reg_id, 0, struct.pack("<I", 100) + _pack_str("zwlr_gamma_control_manager_v1") + struct.pack("<I", 1))
                out += _msg(reg_id, 0, struct.pack("<I", 101) + _pack_str("zwlr_output_manager_v1") + struct.pack("<I", 4))
                conn.sendall(out)
            return

        if obj == st["registry_id"] and op == 0:  # bind
            gname = struct.unpack_from("<I", payload, 0)[0]
            iface, off = _unpack_str(payload, 4)
            _ver, oid = struct.unpack_from("<II", payload, off)
            if iface == "zwlr_gamma_control_manager_v1":
                st["gamma_mgr_id"] = oid
            elif iface == "zwlr_output_manager_v1":
                st["output_mgr_id"] = oid
                self._send_wlr_heads(conn, oid)
            elif iface == "wl_output":
                head = self.heads[gname - 10]
                st["wl_outputs"][oid] = head["name"]
                self._send_wl_output_info(conn, oid, head)
            return

        if obj == st["gamma_mgr_id"] and op == 0:  # get_gamma_control
            ctrl_id, out_oid = struct.unpack_from("<II", payload, 0)
            plug = st["wl_outputs"][out_oid]
            with self._lock:
                if self.reject_gamma or plug in self.active_ctrl:
                    conn.sendall(_msg(ctrl_id, 1))  # failed
                else:
                    st["gamma_ctrls"][ctrl_id] = plug
                    self.active_ctrl[plug] = (conn, ctrl_id)
                    conn.sendall(_msg(ctrl_id, 0, struct.pack("<I", self.gamma_size)))
            return

        if obj in st["gamma_ctrls"]:
            plug = st["gamma_ctrls"][obj]
            if op == 0:  # set_gamma(fd)
                fd = st["fds"].pop(0)
                try:
                    raw = os.read(fd, self.gamma_size * 3 * 2 + 16)
                finally:
                    os.close(fd)
                vals = array("H")
                vals.frombytes(raw)
                n = self.gamma_size
                rgb = [list(vals[0:n]), list(vals[n : 2 * n]), list(vals[2 * n : 3 * n])]
                self.gamma_writes.append((plug, rgb))
            elif op == 1:  # destroy
                st["gamma_ctrls"].pop(obj, None)
                with self._lock:
                    if self.active_ctrl.get(plug) == (conn, obj):
                        self.active_ctrl.pop(plug, None)
                conn.sendall(_msg(1, 1, struct.pack("<I", obj)))
            return

        if obj == st["output_mgr_id"] and op == 0:  # create_configuration
            cfg_id, serial = struct.unpack_from("<II", payload, 0)
            st["configs"][cfg_id] = dict(serial=serial, enabled={}, disabled=set(), hcfgs={})
            return

        if obj in st["configs"]:
            cfg = st["configs"][obj]
            if op == 0:  # enable_head
                hcfg_id, hid = struct.unpack_from("<II", payload, 0)
                cfg["enabled"][hid] = {}
                cfg["hcfgs"][hcfg_id] = hid
            elif op == 1:  # disable_head
                hid = struct.unpack_from("<I", payload, 0)[0]
                cfg["disabled"].add(hid)
            elif op in (2, 3):  # apply / test
                if cfg["serial"] != self.serial:
                    conn.sendall(_msg(obj, 2))  # cancelled
                    return
                if op == 3:  # test
                    conn.sendall(_msg(obj, 0))  # succeeded
                    return
                # apply: mutate heads and emit new done(serial)
                self.serial += 1
                self.config_applies.append(cfg["enabled"])
                for head in self.heads:
                    hid = head["id"]
                    if hid in cfg["enabled"]:
                        spec = cfg["enabled"][hid]
                        head["enabled"] = True
                        if "mode" in spec:
                            head["current_mode"] = spec["mode"]
                        if "pos" in spec:
                            head["x"], head["y"] = spec["pos"]
                        if "transform" in spec:
                            head["transform"] = spec["transform"]
                        if "scale" in spec:
                            head["scale"] = spec["scale"]
                    elif hid in cfg["disabled"]:
                        head["enabled"] = False
                        head["current_mode"] = None
                conn.sendall(_msg(obj, 0))  # succeeded
                self._send_wlr_heads(conn, st["output_mgr_id"])
            elif op == 4:  # destroy
                st["configs"].pop(obj, None)
                conn.sendall(_msg(1, 1, struct.pack("<I", obj)))
            return

        for cfg in st["configs"].values():
            if obj in cfg["hcfgs"]:
                hid = cfg["hcfgs"][obj]
                spec = cfg["enabled"][hid]
                if op == 0:
                    spec["mode"] = struct.unpack_from("<I", payload, 0)[0]
                elif op == 2:
                    spec["pos"] = struct.unpack_from("<ii", payload, 0)
                elif op == 3:
                    spec["transform"] = struct.unpack_from("<i", payload, 0)[0]
                elif op == 4:
                    spec["scale"] = struct.unpack_from("<i", payload, 0)[0] / 256.0
                return


class WlrBackendTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.wl_sock = self.root / "wayland-test"
        self.runtime = self.root / "slate-display"

    def _start_comp(self, **kwargs):
        comp = MockWaylandCompositor(self.wl_sock, **kwargs)
        self.addCleanup(comp.close)
        return comp

    def test_outputs_gamma_apply_persist_and_reset(self):
        comp = self._start_comp(gamma_size=16, two_heads=True)
        display = WlrDisplay(self.runtime, self.wl_sock)
        self.addCleanup(display._drop)
        b = Backend(display, self.runtime)
        self.addCleanup(b.revert)

        items = b.list_displays()
        self.assertEqual(len(items), 2)
        active = next(item for item in items if item["connector"] == "HDMI-A-2")
        disabled = next(item for item in items if item["connector"] == "DP-1")
        self.assertTrue(active["available"])
        self.assertEqual(active["name"], "ASUS PA279")
        self.assertIn("3840 × 2160", active["description"])
        self.assertFalse(disabled["available"])
        self.assertEqual(disabled["reason"], "Display disabled")

        # Idle probe must not hold exclusive gamma control.
        self.assertEqual(comp.active_ctrl, {})

        warm = dict(DEFAULTS, red=90, blue=75, gamma=1.15)
        b.apply(active["id"], warm)
        self.assertEqual(len(comp.gamma_writes), 1)
        expected = curves(identity_ramp(16), warm)
        self.assertEqual(comp.gamma_writes[-1], ("HDMI-A-2", expected))
        self.assertIn("HDMI-A-2", comp.active_ctrl)

        b.confirm()
        # Close this UI backend client; keeper must keep gamma active for a new client!
        display._drop()
        self.assertIn("HDMI-A-2", comp.active_ctrl)

        display2 = WlrDisplay(self.runtime, self.wl_sock)
        self.addCleanup(display2._drop)
        b2 = Backend(display2, self.runtime)
        self.assertEqual(b2.current(active["id"]), warm)

        # Resetting to defaults releases exclusive gamma control.
        b2.request({"op": "reset", "id": active["id"]})
        self.assertEqual(comp.active_ctrl, {})
        self.assertEqual(b2.current(active["id"]), DEFAULTS)

    def test_external_gamma_takeover_detected(self):
        comp = self._start_comp(gamma_size=16, two_heads=False)
        display = WlrDisplay(self.runtime, self.wl_sock)
        self.addCleanup(display._drop)
        b = Backend(display, self.runtime)
        self.addCleanup(b.revert)

        active = b.list_displays()[0]
        warm = dict(DEFAULTS, blue=80)
        b.apply(active["id"], warm)
        self.assertFalse(b.request({"op": "changed"}))

        comp.simulate_external_takeover("HDMI-A-2")
        self.assertTrue(b.request({"op": "changed"}))
        # Confirming after external takeover must fail cleanly.
        with self.assertRaisesRegex(RuntimeError, "changed the colors"):
            b.confirm()

    def test_projection_extend_and_revert_over_wlr_output_manager(self):
        comp = self._start_comp(gamma_size=16, two_heads=True)
        display = WlrDisplay(self.runtime, self.wl_sock)
        self.addCleanup(display._drop)
        b = Backend(display, self.runtime)
        self.addCleanup(b.revert)

        desc = b.request({"op": "layout"})
        self.assertEqual(desc["mode"], "single")
        self.assertEqual(desc["selected"], "HDMI-A-2")
        self.assertTrue(desc["extend"])

        b.project("extend", None)
        self.assertEqual(len(comp.config_applies), 1)
        desc_ext = b.request({"op": "layout"})
        self.assertEqual(desc_ext["mode"], "extend")

        b.revert()
        self.assertEqual(len(comp.config_applies), 2)
        desc_after = b.request({"op": "layout"})
        self.assertEqual(desc_after["mode"], "single")
        self.assertEqual(desc_after["selected"], "HDMI-A-2")

    def test_backend_auto_selects_wlr_when_mutter_absent(self):
        self.wl_sock.touch()
        with patch.object(backend, "mutter_available", return_value=False), \
             patch.object(backend, "wayland_socket_path", return_value=self.wl_sock):
            chosen = select_display(self.runtime)
        self.assertIsInstance(chosen, WlrDisplay)

    def test_backend_prefers_mutter_when_available(self):
        sentinel = object()
        with patch.object(backend, "mutter_available", return_value=True), \
             patch.object(backend, "Mutter", return_value=sentinel):
            chosen = select_display(self.runtime)
        self.assertIs(chosen, sentinel)


if __name__ == "__main__":
    unittest.main()
