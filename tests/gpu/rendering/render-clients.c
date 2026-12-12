// Offscreen graphics latency for one or two independent DRM clients.
// A round trip includes IPC and completion, with no compositor or presentation.
#define _GNU_SOURCE
#include <EGL/egl.h>
#include <GLES3/gl3.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define CHECK(ok) do { if (!(ok)) { fprintf(stderr, "Failed: %s\n", #ok); exit(1); } } while (0)
enum { N = 12000, SIDE = 512 };

static GLuint shader(GLenum type, const char *text) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &text, NULL);
    glCompileShader(s);
    GLint ok;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    CHECK(ok);
    return s;
}

static void client(int fd, int id) {
    EGLDisplay d = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    CHECK(eglInitialize(d, NULL, NULL));
    EGLint config[] = {EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE,
                       EGL_OPENGL_ES3_BIT, EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_NONE};
    EGLint size[] = {EGL_WIDTH, SIDE, EGL_HEIGHT, SIDE, EGL_NONE};
    EGLint attrs[] = {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE};
    EGLConfig c;
    EGLint count;
    CHECK(eglChooseConfig(d, config, &c, 1, &count) && count);
    EGLSurface surf = eglCreatePbufferSurface(d, c, size);
    EGLContext ctx = eglCreateContext(d, c, EGL_NO_CONTEXT, attrs);
    CHECK(surf != EGL_NO_SURFACE && eglMakeCurrent(d, surf, surf, ctx));
    const char *name = (const char *)glGetString(GL_RENDERER);
    CHECK(name && strstr(name, "7900 XTX"));
    fprintf(stderr, "Client %d: %s, %s\n", id, name, glGetString(GL_VERSION));
    GLuint p = glCreateProgram();
    glAttachShader(p, shader(GL_VERTEX_SHADER, "#version 300 es\nvoid main(){"
        "vec2 v=vec2((gl_VertexID<<1)&2, gl_VertexID&2);gl_Position=vec4(v*2.-1.,0.,1.);}"));
    glAttachShader(p, shader(GL_FRAGMENT_SHADER, "#version 300 es\nprecision highp float;"
        "uniform vec2 color; out vec4 o;void main(){o=vec4(color,gl_FragCoord.x/512.,1.);}"));
    glLinkProgram(p);
    GLint ok;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    CHECK(ok);
    glUseProgram(p);
    GLint loc = glGetUniformLocation(p, "color");
    CHECK(loc >= 0);
    glViewport(0, 0, SIDE, SIDE);
    unsigned char signal = 1;
    CHECK(write(fd, &signal, 1) == 1);
    while (read(fd, &signal, 1) == 1) {
        if (signal == 2) break;
        glUniform2f(loc, id, signal);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glFinish();
        CHECK(glGetError() == GL_NO_ERROR);
        CHECK(write(fd, &signal, 1) == 1);
    }
    unsigned char pixel[4];
    glReadPixels(SIDE/2, SIDE/2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, pixel);
    CHECK(glGetError() == GL_NO_ERROR && pixel[0] == 255*id && pixel[1] == 255 && abs(pixel[2]-128) <= 1);
    eglMakeCurrent(d, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    eglDestroySurface(d, surf);
    eglDestroyContext(d, ctx);
    eglTerminate(d);
    _exit(0);
}

static uint64_t now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec*1000000000 + t.tv_nsec;
}

static int cmp(const void *a, const void *b) {
    uint64_t x=*(const uint64_t *)a, y=*(const uint64_t *)b;
    return (x > y) - (x < y);
}

int main(void) {
    int fds[2];
    for (int i=0; i<2; ++i) {
        int pair[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
        pid_t pid = fork();
        CHECK(pid >= 0);
        if (!pid) {
            for (int j=0; j<i; ++j) close(fds[j]);
            close(pair[0]);
            client(pair[1], i);
        }
        close(pair[1]);
        fds[i] = pair[0];
        unsigned char ready;
        CHECK(read(fds[i], &ready, 1) == 1 && ready);
    }
    for (int pass=0; pass<6; pass++) {
        uint64_t times[N], total=0;
        int clients=1+pass%2;
        for (int i=0; i<1000+N; i++) {
            int fd=fds[i%clients];
            unsigned char value=(i/clients)%2, ack;
            uint64_t start=now();
            CHECK(write(fd, &value, 1)==1 && read(fd, &ack, 1)==1 && ack==value);
            if (i>=1000) total+=(times[i-1000]=now()-start);
        }
        qsort(times, N, sizeof(*times), cmp);
        printf("%d client(s), %d draws, us/draw mean %.2f median %.2f p95 %.2f p99 %.2f\n",
               clients, N, total/(1000.*N), times[N/2]/1000., times[N*95/100]/1000., times[N*99/100]/1000.);
    }
    for (int i=0; i<2; i++) {
        unsigned char stop=2;
        CHECK(write(fds[i], &stop, 1)==1);
        close(fds[i]);
    }
    for (int i=0; i<2; i++) {
        int status;
        CHECK(wait(&status)>0 && WIFEXITED(status) && WEXITSTATUS(status)==0);
    }
    puts("Both clients verified their rendered pixels.");
    return 0;
}
