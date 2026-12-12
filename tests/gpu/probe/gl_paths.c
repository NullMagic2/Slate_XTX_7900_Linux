// Module: tests.gpu.probe.gl_paths
// Purpose: Time the driver paths a desktop leans on, off screen and without vsync: texture
// upload, readback, submit-and-wait round trips, buffer and texture churn. Printed as
// "name value unit" lines so amdgpu and Slate runs compare line by line.
// Created: 2026-12-11
// Architecture: GLES 3 on a surfaceless EGL context over GBM on the render node given as
// argv[1]. Build: cc -O2 gl_paths.c -o gl_paths -lgbm -lEGL -lGLESv2. Each figure is the
// median of its iterations.
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl3.h>
#include <fcntl.h>
#include <gbm.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static int cmp(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median(double *v, int n) {
    qsort(v, n, sizeof(*v), cmp);
    return v[n / 2];
}

#define TIMED(samples, count, body) \
    for (int i = 0; i < (count); i++) { double t0 = now_ms(); body; (samples)[i] = now_ms() - t0; }

int main(int argc, char **argv) {
    int fd = open(argc > 1 ? argv[1] : "/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
    if (fd < 0) { perror("open render node"); return 1; }
    struct gbm_device *gbm = gbm_create_device(fd);
    if (!gbm) { close(fd); return 1; }
    int status = 1;
    EGLDisplay dpy = eglGetPlatformDisplay(EGL_PLATFORM_GBM_KHR, gbm, NULL);
    if (!eglInitialize(dpy, NULL, NULL)) { fprintf(stderr, "eglInitialize failed\n"); goto finish_gbm; }
    if (!eglBindAPI(EGL_OPENGL_ES_API)) goto finish_egl;
    EGLint cfg_attr[] = { EGL_SURFACE_TYPE, 0, EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT, EGL_NONE };
    EGLConfig cfg; EGLint n = 0;
    if (!eglChooseConfig(dpy, cfg_attr, &cfg, 1, &n)) goto finish_egl;
    EGLint ctx_attr[] = { EGL_CONTEXT_MAJOR_VERSION, 3, EGL_NONE };
    EGLContext ctx = eglCreateContext(dpy, n ? cfg : EGL_NO_CONFIG_KHR, EGL_NO_CONTEXT, ctx_attr);
    if (ctx == EGL_NO_CONTEXT) goto finish_egl;
    if (!eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx)) { fprintf(stderr, "eglMakeCurrent failed\n"); goto finish_ctx; }
    printf("renderer %s\n", glGetString(GL_RENDERER));

    enum { W = 3840, H = 2160, N = 40 };
    static double s[4096];
    size_t bytes = (size_t)W * H * 4;
    unsigned char *pixels = malloc(bytes), *back = malloc(bytes);
    if (!pixels || !back) goto finish_buffers;
    memset(pixels, 0x5a, bytes);

    GLuint tex, fbo;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, W, H);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) goto finish_gl;
    glViewport(0, 0, W, H);

    // A compositor uploading a client's shared-memory buffer, then waiting for the GPU.
    TIMED(s, N, { pixels[i] = i; glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, pixels); glFinish(); });
    double ms = median(s, N);
    printf("upload_4k %.2f ms\nupload_rate %.0f MB/s\n", ms, bytes / 1e3 / ms);

    // WebKit's shared-memory presentation and screenshots: render, then read the frame.
    TIMED(s, N, { glClearColor(i / 64.f, 0, 0, 1); glClear(GL_COLOR_BUFFER_BIT); glReadPixels(0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, back); });
    ms = median(s, N);
    printf("readback_4k %.2f ms\nreadback_rate %.0f MB/s\n", ms, bytes / 1e3 / ms);

    // Submit a tiny job and wait for it: command submission plus fence wake-up latency.
    glViewport(0, 0, 16, 16);
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, 16, 16);
    TIMED(s, 3000, { glClearColor(i / 3000.f, 0, 0, 1); glClear(GL_COLOR_BUFFER_BIT); glFinish(); });
    printf("submit_wait %.1f us\n", median(s, 3000) * 1e3);
    TIMED(s, 3000, { glClearColor(i / 3000.f, 0, 0, 1); glClear(GL_COLOR_BUFFER_BIT); glFlush(); });
    glFinish();
    printf("submit_flush %.1f us\n", median(s, 3000) * 1e3);
    glDisable(GL_SCISSOR_TEST);

    // Buffer churn: new 8 MiB buffers, written through a mapping (allocation and faults).
    enum { BUF = 8 << 20 };
    TIMED(s, 300, {
        GLuint b; glGenBuffers(1, &b); glBindBuffer(GL_PIXEL_UNPACK_BUFFER, b);
        glBufferData(GL_PIXEL_UNPACK_BUFFER, BUF, NULL, GL_STREAM_DRAW);
        void *p = glMapBufferRange(GL_PIXEL_UNPACK_BUFFER, 0, BUF, GL_MAP_WRITE_BIT | GL_MAP_INVALIDATE_BUFFER_BIT);
        if (p) memcpy(p, pixels, BUF);
        if (!p || !glUnmapBuffer(GL_PIXEL_UNPACK_BUFFER)) {
            glDeleteBuffers(1, &b);
            goto finish_gl;
        }
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0); glDeleteBuffers(1, &b);
    });
    glFinish();
    printf("buffer_churn_8m %.2f ms\n", median(s, 300));

    // Texture churn: a new 1024x1024 texture uploaded and dropped (tiles, glyph atlases).
    TIMED(s, 500, {
        GLuint t; glGenTextures(1, &t); glBindTexture(GL_TEXTURE_2D, t);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1024, 1024, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
        glFlush(); glDeleteTextures(1, &t);
    });
    glFinish();
    printf("texture_churn_1k %.1f us\n", median(s, 500) * 1e3);
    status = glGetError() != GL_NO_ERROR;
finish_gl:
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
finish_buffers:
    free(back);
    free(pixels);
    if (!eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT)) status = 1;
finish_ctx:
    if (!eglDestroyContext(dpy, ctx)) status = 1;
finish_egl:
    if (!eglTerminate(dpy)) status = 1;
finish_gbm:
    eglReleaseThread();
    gbm_device_destroy(gbm);
    close(fd);
    return status;
}
