# Compare OpenGL performance

Run these probes from this directory on a desktop with one Navi 31 card
and an RX 7900 XTX renderer. They use the currently loaded driver and
never switch drivers. Install Mesa utilities, a C compiler and development
headers for OpenGL, EGL and GLES. Install strace and Python 3 for the
optional submission timing measurement.

```bash
./compare-render-clients
./compare-live-glx --pacing
```

The first test alternates two processes drawing into separate 512 × 512
offscreen surfaces and compares their combined latency with a single
process. It checks a pixel from each surface. The timing includes IPC,
CPU scheduling and waiting for the GPU.

The second test runs an unsynchronized 300 × 300 gears window. Keep the
window visible. The mean excludes warm-up. The optional `--pacing` runs
time normal swaps, then draw without presentation with up to one or four
frames in flight. Compare those measurements separately from windowed FPS.

Use separate boots with the same desktop, display wiring, kernel, Mesa,
power settings and compositor GPU. Run each test three times per driver
and compare the median results and tail latencies. Reports in
`glx-results/` include local paths and system identifiers. Review them
before sharing.
