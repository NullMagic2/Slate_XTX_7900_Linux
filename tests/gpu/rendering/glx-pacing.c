/* Process-local glxgears diagnostic. The render-only modes never present frames. */
#define _GNU_SOURCE
#define GL_GLEXT_PROTOTYPES
#include <GL/glx.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t monotonic_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

void glXSwapBuffers(Display *display, GLXDrawable drawable)
{
    static void (*present)(Display *, GLXDrawable);
    static GLsync pending[4];
    static unsigned depth, next, frames;
    static uint64_t start, swap_ns;
    uint64_t now = monotonic_ns();

    if (!start) {
        const char *mode = getenv("SLATE_GLX_PACING");
        if (mode && !strcmp(mode, "swap"))
            present = dlsym(RTLD_NEXT, "glXSwapBuffers");
        else if (mode && !strcmp(mode, "1"))
            depth = 1;
        else if (mode && !strcmp(mode, "4"))
            depth = 4;
        if (!present && !depth) abort();
        fprintf(stderr, "Pacing probe active (mode %s), renderer %s\n", mode, glGetString(GL_RENDERER));
        start = now;
    }
    if (present) {
        present(display, drawable);
        swap_ns += monotonic_ns() - now;
    } else {
        /* Issue one real GPU submission for each drawn frame and bound the
         * backlog. Reuse a slot only after its fence has completed. */
        pending[next] = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        if (!pending[next]) abort();
        glFlush();
        next = (next + 1) % depth;
        if (pending[next]) {
            GLenum result = glClientWaitSync(pending[next], 0, GL_TIMEOUT_IGNORED);
            if (result != GL_ALREADY_SIGNALED && result != GL_CONDITION_SATISFIED) abort();
            glDeleteSync(pending[next]);
            pending[next] = NULL;
        }
    }
    ++frames;
    if (now - start >= UINT64_C(5000000000)) {
        if (present)
            fprintf(stderr, "Mean %.1f us/frame, %.1f us inside glXSwapBuffers\n",
                    (double)(now - start) / frames / 1000, (double)swap_ns / frames / 1000);
        frames = 0;
        swap_ns = 0;
        start = now;
    }
}
