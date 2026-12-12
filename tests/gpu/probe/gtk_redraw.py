#!/usr/bin/env python3
# Module: tests.gpu.probe.gtk_redraw
# Purpose: A maximized GTK 3 window repainting itself every frame through shared memory,
# so the compositor uploads a full-screen buffer per refresh (the software-rendered
# application case). Prints the frame rate the compositor sustained.
# Created: 2026-12-11
# Architecture: run in the graphical session; `gtk_redraw.py [SECONDS]`.
import sys
import time
import gi

gi.require_version('Gdk', '3.0')
gi.require_version('Gtk', '3.0')
from gi.repository import Gdk, Gtk  # noqa: E402

seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 8.0
stamps = []
completed = False


def focus_changed(window, _property):
    # Wayland can stop frame callbacks for an obscured window while GTK
    # timers continue. Those intervals cannot measure display performance.
    if stamps and not window.is_active():
        print("shm_redraw invalid: window lost focus", file=sys.stderr, flush=True)
        Gtk.main_quit()


def tick(widget, _clock):
    global completed
    if not window.is_active():
        return True
    stamps.append(time.monotonic())
    # A new background colour repaints the whole window without needing pycairo.
    shade = (len(stamps) % 60) / 120
    widget.override_background_color(Gtk.StateFlags.NORMAL, Gdk.RGBA(shade, 0.2, 0.5 - shade, 1))
    if stamps[-1] - stamps[0] > seconds:
        gaps = sorted(b - a for a, b in zip(stamps, stamps[1:]))
        size = widget.get_allocation()
        print(f'shm_redraw {size.width}x{size.height}x{widget.get_scale_factor()} '
              f'fps {len(gaps) / (stamps[-1] - stamps[0]):.1f} median_ms {gaps[len(gaps) // 2] * 1e3:.1f} '
              f'p95_ms {gaps[int(len(gaps) * 0.95)] * 1e3:.1f} '
              f'max_ms {gaps[-1] * 1e3:.1f}', flush=True)
        completed = True
        Gtk.main_quit()
    return True


window = Gtk.Window(title='gtk redraw probe')
area = Gtk.EventBox()
window.add(area)
area.add_tick_callback(tick)
window.connect('destroy', Gtk.main_quit)
window.connect('notify::is-active', focus_changed)
window.maximize()
window.show_all()
Gtk.main()
sys.exit(0 if completed else 1)
