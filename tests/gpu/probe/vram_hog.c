// Module: tests.gpu.probe.vram_hog
// Purpose: An ordinary application that takes more VRAM than the card has and keeps all of
// it in use, so the reserve can be judged: the desktop must stay smooth while this runs.
// Created: 2026-12-11
// Architecture: GLES 3 on a surfaceless EGL context over GBM on the render node argv[1].
// Allocates argv[2] MiB as 256 MiB textures, clearing each so it is really backed, then
// for argv[3] seconds blits from every texture each pass. Prints progress lines; exits on
// its own, and the caller bounds it with timeout(1).
// Build: cc -O2 vram_hog.c -o vram_hog -lgbm -lEGL -lGLESv2
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl3.h>
#include <fcntl.h>
#include <gbm.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include <unistd.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

// Downsample each 256 MiB texture into a 1024-square target. Rotate the last
// source so every allocation is eventually checked with a single read per pass.
static int exercise(int count, double seconds, GLuint *textures) {
    GLuint fb[2];
    int status = 1;
    glGenTextures(count + 1, textures);
    glGenFramebuffers(2, fb);
    glBindFramebuffer(GL_FRAMEBUFFER, fb[0]);
    glDisable(GL_DITHER);
    for (int i = 0; i < count; ++i) {
        glBindTexture(GL_TEXTURE_2D, textures[i]);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 8192, 8192);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[i], 0);
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) goto done;
        glClearColor((i & 255) / 255.f, 0.5f, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        if (glGetError() != GL_NO_ERROR) goto done;
        if (i % 8 == 7) {
            glFinish();
            printf("allocated %d MiB\n", (i + 1) * 256);
            fflush(stdout);
        }
    }

    glBindTexture(GL_TEXTURE_2D, textures[count]);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 1024, 1024);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fb[1]);
    glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[count], 0);
    if (glCheckFramebufferStatus(GL_DRAW_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) goto done;
    glFinish();
    if (glGetError() != GL_NO_ERROR) goto done;
    printf("ready %d MiB\n", count * 256);
    fflush(stdout);

    double start = now(), slowest = 0;
    int passes = 0;
    do {
        double begin = now();
        glBindFramebuffer(GL_READ_FRAMEBUFFER, fb[0]);
        int last = passes % count;
        for (int i = 1; i <= count; ++i) {
            GLuint tex = textures[(last + i) % count];
            glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
            glBlitFramebuffer(0, 0, 8192, 8192, 0, 0, 1024, 1024, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        }
        glBindFramebuffer(GL_READ_FRAMEBUFFER, fb[1]);
        GLubyte pixel[4] = {0};
        glReadPixels(512, 512, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, pixel);
        if (glGetError() != GL_NO_ERROR || pixel[0] != (last & 255) ||
            abs(pixel[1] - 128) > 1 || pixel[2] || pixel[3] != 255) {
            fprintf(stderr, "Readback failed on texture %d at pass %d\n", last, passes);
            goto done;
        }
        double took = now() - begin;
        if (took > slowest) slowest = took;
        ++passes;
    } while (now() - start < seconds);
    printf("hog %d MiB passes %d slowest_pass_ms %.1f\n", count * 256, passes, slowest * 1e3);
    status = 0;
done:
    glDeleteFramebuffers(2, fb);
    glDeleteTextures(count + 1, textures);
    return status;
}

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    int count = atoi(argv[2]) / 256;
    double seconds = atof(argv[3]);
    if (count <= 0 || !isfinite(seconds) || seconds <= 0) return 2;
    int fd = open(argv[1], O_RDWR | O_CLOEXEC);
    if (fd < 0) return 1;
    struct gbm_device *gbm = gbm_create_device(fd);
    if (!gbm) { close(fd); return 1; }
    int status = 1;
    EGLDisplay display = eglGetPlatformDisplay(EGL_PLATFORM_GBM_KHR, gbm, NULL);
    EGLConfig config;
    EGLint n;
    EGLint config_attributes[] = { EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT, EGL_SURFACE_TYPE, 0, EGL_NONE };
    EGLint context_attributes[] = { EGL_CONTEXT_MAJOR_VERSION, 3, EGL_NONE };

    if (!eglInitialize(display, NULL, NULL)) goto finish;
    if (!eglBindAPI(EGL_OPENGL_ES_API) ||
        !eglChooseConfig(display, config_attributes, &config, 1, &n) || n < 1) goto terminate;
    EGLContext context = eglCreateContext(display, config, EGL_NO_CONTEXT, context_attributes);
    if (context == EGL_NO_CONTEXT) goto terminate;
    if (eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, context)) {
        printf("renderer %s\n", glGetString(GL_RENDERER));
        GLuint *textures = calloc(count + 1, sizeof(*textures));
        if (textures) status = exercise(count, seconds, textures);
        free(textures);
        if (!eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT)) status = 1;
    }
    if (!eglDestroyContext(display, context)) status = 1;
terminate:
    if (!eglTerminate(display)) status = 1;
finish:
    eglReleaseThread();
    gbm_device_destroy(gbm);
    close(fd);
    return status;
}
