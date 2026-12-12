// Module: tests.gpu.probe.vram_hog
// Purpose: An ordinary application that takes more VRAM than the card has and keeps all of
// it in use, so the reserve can be judged: the desktop must stay smooth while this runs.
// Created: 2026-12-11
// Architecture: GLES 3 on a surfaceless EGL context over GBM on the render node argv[1].
// Allocates argv[2] MiB as 256 MiB textures, clearing each so it is really backed, then
// for argv[3] seconds draws from every texture each pass. Prints progress lines; exits on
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

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

static GLuint shader(GLenum type, const char *source) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &source, NULL);
    glCompileShader(s);
    return s;
}

int main(int argc, char **argv) {
    if (argc < 4) return 2;
    int count = atoi(argv[2]) / 256;
    double seconds = atof(argv[3]);
    if (count <= 0 || seconds <= 0) return 2;
    int fd = open(argv[1], O_RDWR);
    struct gbm_device *gbm = fd < 0 ? NULL : gbm_create_device(fd);
    EGLDisplay display = gbm ? eglGetPlatformDisplay(EGL_PLATFORM_GBM_KHR, gbm, NULL) : EGL_NO_DISPLAY;
    EGLConfig config = NULL;
    EGLint n;
    EGLint config_attributes[] = { EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT, EGL_SURFACE_TYPE, 0, EGL_NONE };
    EGLint context_attributes[] = { EGL_CONTEXT_MAJOR_VERSION, 3, EGL_NONE };

    if (!gbm || display == EGL_NO_DISPLAY || !eglInitialize(display, NULL, NULL) || !eglBindAPI(EGL_OPENGL_ES_API) ||
        !eglChooseConfig(display, config_attributes, &config, 1, &n) || n < 1)
        return 1;
    EGLContext context = eglCreateContext(display, config, EGL_NO_CONTEXT, context_attributes);
    if (!eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, context)) return 1;

    GLuint *textures = calloc(count, sizeof(*textures)), target, framebuffer[2];
    if (!textures) return 1;
    glGenTextures(count, textures);
    glGenFramebuffers(2, framebuffer);
    for (int i = 0; i < count; i++) {
        // 8192 x 8192 RGBA8 is 256 MiB; the clear makes the driver back it.
        glBindTexture(GL_TEXTURE_2D, textures[i]);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 8192, 8192);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glBindFramebuffer(GL_FRAMEBUFFER, framebuffer[0]);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[i], 0);
        glClearColor(i / (float)count, 0.5f, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        if (i % 8 == 7) { glFinish(); printf("allocated %d MiB\n", (i + 1) * 256); fflush(stdout); }
    }
    glFinish();

    if (glGetError() != GL_NO_ERROR) return 1;
    glGenTextures(1, &target);
    glBindTexture(GL_TEXTURE_2D, target);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 1024, 1024);
    glBindFramebuffer(GL_FRAMEBUFFER, framebuffer[1]);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, target, 0);
    glViewport(0, 0, 1024, 1024);
    GLuint program = glCreateProgram();
    glAttachShader(program, shader(GL_VERTEX_SHADER,
        "#version 300 es\nout vec2 u;void main(){vec2 q=vec2(gl_VertexID&1,gl_VertexID>>1);u=q;gl_Position=vec4(q*2.-1.,0,1);}"));
    glAttachShader(program, shader(GL_FRAGMENT_SHADER,
        "#version 300 es\nprecision highp float;in vec2 u;out vec4 o;uniform sampler2D s;void main(){o=texture(s,u);}"));
    glLinkProgram(program);
    glUseProgram(program);

    if (glGetError() != GL_NO_ERROR) return 1;
    printf("ready %d MiB\n", count * 256);
    fflush(stdout);
    double start = now(), slowest = 0;
    int passes = 0;
    while (now() - start < seconds) {
        double begin = now();
        for (int i = 0; i < count; i++) {
            glBindTexture(GL_TEXTURE_2D, textures[i]);
            glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        }
        glFinish();
        if (glGetError() != GL_NO_ERROR) return 1;
        double took = now() - begin;
        if (took > slowest) slowest = took;
        passes++;
    }
    printf("hog %d MiB passes %d slowest_pass_ms %.1f\n", count * 256, passes, slowest * 1e3);
    return 0;
}
