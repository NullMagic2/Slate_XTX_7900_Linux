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

## Check graphics memory and cleanup

Run these tests as the desktop user with one active Slate card. The offscreen
probe briefly puts about 2.4 GiB of pressure on shared GPU memory. Leave
room for the desktop. Use a fresh output directory for each command.

```bash
out=$(mktemp -d)
node=$(readlink -f /sys/bus/pci/drivers/slate_xtx_7900/*/drm/renderD*/device)
render=/dev/dri/by-path/pci-$(basename "$node")-render
test -c "$render" || exit 1
cc -O2 -g ../probe/gl_paths.c -o "$out/gl_paths" -lgbm -lEGL -lGLESv2
cc -O2 -g glx-lifetime.c -o "$out/glx-lifetime" -lGL -lX11
./trace-memory --tool memcheck "$out/egl" "$out/gl_paths" "$render"
vblank_mode=0 ./trace-memory --tool memcheck "$out/glx" "$out/glx-lifetime" 12
./trace-memory --tool massif "$out/heap" "$out/gl_paths" "$render"
ms_print "$out/heap/massif.out"
```

Use `vulkaninfo --summary` to choose the XTX index in the same environment.
Verify the renderer in each program log. On a Wayland session with the XTX
at index 0, run

```bash
./trace-memory --tool memcheck "$out/vk" vkcube --gpu_number 0 --wsi wayland --c 60
./trace-memory --tool massif "$out/vk-heap" vkcube --gpu_number 0 --wsi wayland --c 60
```

Keep other graphics benchmarks closed. The GLX memory test disables swap
throttling for its process to avoid waiting on Xwayland presentation. For a
windowed FPS comparison, use the windowed line from `compare-live-glx`. The
four-frame render-only mode skips presentation.

The recorder samples the device and the direct child PID every 100 ms,
including two seconds of device samples after exit. Client attribution uses
Slate's reserve table. A descriptor received from the window server can
belong to another PID. A missing client row is inconclusive. Device totals
include other applications. Heap profiles cover CPU allocations only.

Review `kernel.log`, `moves.before`, `moves.after`, `memory.csv` and the tool
logs together. Memcheck returns 91 on errors. Use `--no-fds` to separate
memory reports from descriptor tracking. DRM ioctls can return descriptors
or write through nested pointers that Valgrind does not track. Verify the
underlying system calls and output data before attributing warnings.
Exit 3 flags matching kernel messages or a client still listed after exit.
Exit 124 indicates a timeout. Avoid publishing raw logs.

### Optional kernel check

With bpftrace 0.25 and permission to use kernel probes, run
`sudo bpftrace buffers.bt` in this directory in another terminal.
After the probes attach, run `"$out/gl_paths" "$render"` directly in the
original terminal. The trace ends after 15 seconds. Run one instance at
a time. Only bpftrace needs administrator access.

Compare allocated and released bytes, created and freed counts, and
remaining objects. The probes match new private GEM objects created by
a process named `gl_paths` that opens Slate, including frees on worker
threads. They exclude imports and unrelated kernel allocations. A zero
sample count, missing map entries, dropped events or unreadable pointers
make the result inconclusive. Objects outstanding at the cutoff can have
deferred frees. Repeat with a longer interval before diagnosing a leak.
