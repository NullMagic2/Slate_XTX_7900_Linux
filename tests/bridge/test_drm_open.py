"""Exercise the Slate DRM open callback with a mock unplug and Rust allocator."""
from pathlib import Path
import subprocess
import tempfile

source = (Path(__file__).resolve().parents[2] / "kernel/drm_bridge.c").read_text()
start = source.index("static int slate_xtx_drm_open(")
callback = source[start:source.index("\n}", start) + 2]
program = """
#include <assert.h>
#include <errno.h>
#include <stdint.h>
typedef int64_t s64;
typedef uint64_t u64;
struct drm_device { void *dev_private; };
struct drm_file { void *driver_priv; };
static int plugged, held, calls, result;
#define dev_warn_ratelimited(...) ((void)0)
static int drm_dev_enter(struct drm_device *d, int *idx) {
    assert(!held);
    *idx = 42;
    return held = plugged;
}
static void drm_dev_exit(int idx) {
    assert(held && idx == 42);
    held = 0;
}
static s64 slate_xtx_rust_file_open(u64 cookie, u64 file) {
    assert(held && cookie == 7 && file);
    calls++;
    return result;
}
""" + callback + """
int main(void) {
    struct drm_device d = {(void *)7};
    struct drm_file f = {0};
    assert(slate_xtx_drm_open(&d, &f) == -ENODEV);
    assert(!held && !calls && !f.driver_priv);
    plugged = 1;
    result = -ENOMEM;
    assert(slate_xtx_drm_open(&d, &f) == -ENOMEM);
    assert(!held && calls == 1 && !f.driver_priv);
    result = 12;
    assert(slate_xtx_drm_open(&d, &f) == 0);
    assert(!held && calls == 2 && f.driver_priv == (void *)13);
}
"""
with tempfile.TemporaryDirectory() as work:
    binary = Path(work) / "open"
    subprocess.run(["cc", "-Wall", "-Werror", "-x", "c", "-", "-o", binary],
                   input=program, text=True, check=True)
    subprocess.run([binary], check=True)
print("PASS unplugged, allocation error and successful open")
