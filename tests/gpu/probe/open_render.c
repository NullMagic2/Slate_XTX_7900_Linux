/* Module: tests.gpu.probe.open_render
 * Purpose: Bring-up probe: open the card's render node several times in one process and
 * report each result, to tell a per-process open limit from a device-wide failure.
 * Created: 2026-12-10
 * Architecture: run through slate-xtx-rocm (test.sh gpu:bringup ... rocm --hip). */
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

int main(int argc, char **argv)
{
    const char *path = argc > 1 ? argv[1] : "/dev/dri/renderD128";
    int fds[4], failures = 0;

    for (int i = 0; i < 4; i++) {
        fds[i] = open(path, O_RDWR | O_CLOEXEC);
        printf("open %d: %d %s\n", i, fds[i], fds[i] < 0 ? strerror(errno) : "ok");
        failures += fds[i] < 0;
    }
    for (int i = 0; i < 4; i++)
        if (fds[i] >= 0)
            close(fds[i]);
    fds[0] = open(path, O_RDWR | O_CLOEXEC);
    printf("reopen after close: %d %s\n", fds[0], fds[0] < 0 ? strerror(errno) : "ok");
    return failures != 0;
}
