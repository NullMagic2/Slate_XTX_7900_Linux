#!/usr/bin/env python3
# Module: tests.gpu.probe.webkit_scroll
# Purpose: Reproduce a WebKitGTK chat window being scrolled (the PolyStrata desktop case) and
# report frame pacing, so the same run can be compared between amdgpu and Slate.
# Created: 2026-12-11
# Architecture: a GTK 3 window with one WebKit2 view; the page scrolls itself from
# requestAnimationFrame and reports frame intervals through the document title. Run in the
# graphical session as the desktop user. WEBKIT_DISABLE_DMABUF_RENDERER is inherited, so
# both of WebKit's presentation paths can be measured: `webkit_scroll.py [SECONDS] [WxH]`.
import math
import sys
import gi

gi.require_version('Gtk', '3.0')
gi.require_version('WebKit2', '4.1')
from gi.repository import Gtk, WebKit2  # noqa: E402

seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
if not math.isfinite(seconds) or seconds <= 0:
    raise SystemExit('Specify a positive duration in seconds')
width, height = (int(v) for v in (sys.argv[2] if len(sys.argv) > 2 else '1600x1000').split('x'))

rows = ''.join(
    f'<div class="m {"u" if i % 3 == 0 else "a"}"><b>Message {i}</b><p>'
    + ' '.join(f'word{i * 31 + j}' for j in range(120))
    + f'</p><pre>fn step_{i}(x: u32) -> u32 {{\n    x.wrapping_mul({i * 7 + 3}).rotate_left(5)\n}}</pre></div>'
    for i in range(400)
)
PAGE = f'''<!doctype html><html><head><style>
body {{ font: 15px sans-serif; background: #1e1f22; color: #ddd; margin: 0 }}
.m {{ margin: 12px 48px; padding: 14px 18px; border-radius: 12px; box-shadow: 0 2px 8px #0008 }}
.u {{ background: #2b3a55 }} .a {{ background: #2a2b30 }}
pre {{ background: #111; padding: 10px; border-radius: 8px; color: #9cdcfe }}
</style></head><body>{rows}<script>
// Start both the sample count and its clock after one second of scrolling.
// Keep the first gap and warm-up tail visible even if only startup stutters.
const gaps = [];
let first, last, start, firstGap, warmMax = 0, dir = 1;
function frame(now) {{
    if (scrollY + innerHeight >= document.body.scrollHeight - 2) dir = -1;
    if (scrollY <= 0) dir = 1;
    scrollBy(0, dir * 40);

    if (first === undefined) first = now;
    if (last !== undefined) {{
        const gap = now - last;
        if (firstGap === undefined) firstGap = gap;
        if (start === undefined) warmMax = Math.max(warmMax, gap);
        else gaps.push(gap);
    }}
    last = now;
    if (start === undefined && now - first >= 1000) start = now;
    if (start === undefined || now - start < {seconds * 1000}) {{
        requestAnimationFrame(frame);
        return;
    }}
    const fps = gaps.length * 1000 / (now - start);
    const slow = gaps.filter(ms => ms > 25).length;
    const worst = gaps.indexOf(gaps.reduce((a, b) => Math.max(a, b))) + 1;
    gaps.sort((a, b) => a - b);
    const q = p => gaps[Math.ceil(gaps.length * p) - 1].toFixed(1);
    document.title = `RESULT frames ${{gaps.length}} fps ${{fps.toFixed(1)}} ` +
        `median_ms ${{q(0.5)}} p95_ms ${{q(0.95)}} p99_ms ${{q(0.99)}} max_ms ${{q(1)}} ` +
        `worst_interval ${{worst}} over_25ms ${{slow}} first_gap_ms ${{firstGap.toFixed(1)}} ` +
        `warmup_max_ms ${{warmMax.toFixed(1)}}`;
}}
requestAnimationFrame(frame);
</script></body></html>'''


completed = False
lost_focus = False


def focus_changed(window, _param):
    global lost_focus
    if not window.is_active():
        lost_focus = True


def title_changed(view, _param):
    global completed
    title = view.get_title() or ''
    if title.startswith('RESULT'):
        focus = 'partial' if lost_focus or not window.is_active() else 'active'
        print(title[7:], 'focus', focus, flush=True)
        completed = True
        Gtk.main_quit()


window = Gtk.Window(title='webkit scroll probe')
window.set_default_size(width, height)
view = WebKit2.WebView()
view.connect('notify::title', title_changed)
window.add(view)
window.connect('notify::is-active', focus_changed)
window.connect('destroy', Gtk.main_quit)
view.load_html(PAGE, 'about:blank')
window.show_all()
Gtk.main()
sys.exit(0 if completed else 1)
