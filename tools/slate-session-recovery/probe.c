// A private Wayland client/server test. Only the compositor's GL objects
// are discarded. The client, its surface, and a CPU copy live across resets.
#define _GNU_SOURCE
#include <epoxy/egl.h>
#include <epoxy/gl.h>
#include <wayland-server.h>
#include <wayland-client.h>
#include <sys/socket.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr,"line %d: %s failed\n",__LINE__,#x); exit(1); } } while (0)
enum { W = 96, H = 64, PIXELS = W * H, N = 20 };
static uint32_t pattern(int i, int frame)
{
    return 0xff000000u | ((i * 4567u + frame * 9867u) & 0xffffffu);
}

static struct wl_shm *shm;
static struct wl_compositor *compositor;
static void announce(void *data, struct wl_registry *reg, uint32_t id,
                     const char *name, uint32_t version)
{
    (void)data; (void)version;
    if (!strcmp(name, "wl_shm"))
        shm = wl_registry_bind(reg, id, &wl_shm_interface, 1);
    if (!strcmp(name, "wl_compositor"))
        compositor = wl_registry_bind(reg, id, &wl_compositor_interface, 1);
}

static void released(void *data, struct wl_buffer *buf)
{
    (void)buf;
    ++*(int *)data;
}

static void run_client(int fd)
{
    struct wl_display *d = wl_display_connect_to_fd(fd);
    CHECK(d);
    struct wl_registry *reg = wl_display_get_registry(d);
    const struct wl_registry_listener listener = { .global = announce };
    CHECK(!wl_registry_add_listener(reg, &listener, NULL));
    CHECK(wl_display_roundtrip(d) >= 0 && shm && compositor);
    struct wl_surface *surf = wl_compositor_create_surface(compositor);
    int mem = memfd_create("slate-session-lab", MFD_CLOEXEC);
    int bytes = PIXELS * 4;
    CHECK(mem >= 0 && !ftruncate(mem, bytes));
    uint32_t *pixels = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, mem, 0);
    CHECK(pixels != MAP_FAILED);
    struct wl_shm_pool *pool = wl_shm_create_pool(shm, mem, bytes);
    close(mem);
    struct wl_buffer *buf = wl_shm_pool_create_buffer(pool, 0, W, H, W * 4, WL_SHM_FORMAT_ARGB8888);
    wl_shm_pool_destroy(pool);
    int releases = 0;
    const struct wl_buffer_listener events = { .release = released };
    CHECK(!wl_buffer_add_listener(buf, &events, &releases));
    for (int frame = 0; frame <= N; ++frame) {
        for (int i = 0; i < PIXELS; ++i)
            pixels[i] = pattern(i, frame);
        wl_surface_attach(surf, buf, 0, 0);
        wl_surface_damage(surf, 0, 0, W, H);
        wl_surface_commit(surf);
        CHECK(wl_display_roundtrip(d) >= 0 && releases == frame + 1);
    }
    wl_buffer_destroy(buf);
    wl_surface_destroy(surf);
    wl_shm_destroy(shm);
    wl_compositor_destroy(compositor);
    wl_registry_destroy(reg);
    wl_display_disconnect(d);
    munmap(pixels, bytes);
}

static EGLDisplay egl;
static EGLContext context;
static GLuint tex, fbo, program, vao;
static uint32_t saved[PIXELS], readback[PIXELS];
static int frames, rebuilds;
static struct wl_resource *pending;
static GLuint shader(GLenum kind, const char *src)
{
    GLuint obj = glCreateShader(kind);
    glShaderSource(obj, 1, &src, NULL);
    glCompileShader(obj);
    GLint ok;
    glGetShaderiv(obj, GL_COMPILE_STATUS, &ok);
    CHECK(ok);
    return obj;
}

static void init_renderer(void)
{
    const EGLint attrs[] = {
        EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 3,
        EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
        EGL_CONTEXT_OPENGL_RESET_NOTIFICATION_STRATEGY, EGL_LOSE_CONTEXT_ON_RESET,
        EGL_NONE
    };
    context = eglCreateContext(egl, EGL_NO_CONFIG_KHR, EGL_NO_CONTEXT, attrs);
    if (!context) fprintf(stderr, "eglCreateContext error %#x\n", eglGetError());
    CHECK(context && eglMakeCurrent(egl, EGL_NO_SURFACE, EGL_NO_SURFACE, context));
    GLint mode = 0;
    glGetIntegerv(GL_RESET_NOTIFICATION_STRATEGY, &mode);
    if (!frames && !rebuilds)
        printf("GL %s, %s, reset strategy %#x\n", glGetString(GL_VERSION), glGetString(GL_RENDERER), mode);
    CHECK(mode == GL_LOSE_CONTEXT_ON_RESET && glGetGraphicsResetStatus() == GL_NO_ERROR);
    program = glCreateProgram();
    GLuint vs = shader(GL_VERTEX_SHADER, "#version 330 core\n"
        "void main(){vec2 p=vec2(gl_VertexID==1?3:-1,gl_VertexID==2?3:-1);"
        "gl_Position=vec4(p,0,1);}");
    GLuint fs = shader(GL_FRAGMENT_SHADER, "#version 330 core\n"
        "out vec4 c; uniform sampler2D pixels;"
        "void main(){ c=texelFetch(pixels,ivec2(gl_FragCoord.xy),0); }");
    glAttachShader(program, vs);
    glAttachShader(program, fs);
    glLinkProgram(program);
    glDeleteShader(vs);
    glDeleteShader(fs);
    GLint ok;
    glGetProgramiv(program, GL_LINK_STATUS, &ok);
    CHECK(ok);
    glUseProgram(program);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    GLuint target;
    glGenTextures(1, &target);
    glBindTexture(GL_TEXTURE_2D, target);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, W, H, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, target, 0);
    CHECK(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glViewport(0, 0, W, H);
    glDisable(GL_DITHER);
    CHECK(glGetError() == GL_NO_ERROR);
}

static void drop_renderer(void)
{
    CHECK(eglMakeCurrent(egl, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT));
    CHECK(eglDestroyContext(egl, context));
    context = EGL_NO_CONTEXT;
}

static void paint(void)
{
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, W, H, 0, GL_BGRA, GL_UNSIGNED_BYTE, saved);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glReadPixels(0, 0, W, H, GL_BGRA, GL_UNSIGNED_BYTE, readback);
    CHECK(glGetError() == GL_NO_ERROR && !memcmp(saved, readback, sizeof(saved)));
}

static void attach(struct wl_client *c, struct wl_resource *s, struct wl_resource *b, int x, int y)
{
    (void)c; (void)s;
    CHECK(!x && !y && b && !pending);
    pending = b;
}

static void damage(struct wl_client *c, struct wl_resource *s, int x, int y, int w, int h)
{
    (void)c; (void)s;
    CHECK(!x && !y && w == W && h == H);
}

static void commit(struct wl_client *c, struct wl_resource *s)
{
    (void)c; (void)s;
    CHECK(pending);
    struct wl_shm_buffer *b = wl_shm_buffer_get(pending);
    CHECK(b && wl_shm_buffer_get_width(b) == W && wl_shm_buffer_get_height(b) == H);
    CHECK(wl_shm_buffer_get_stride(b) == W*4 && wl_shm_buffer_get_format(b) == WL_SHM_FORMAT_ARGB8888);
    wl_shm_buffer_begin_access(b);
    memcpy(saved, wl_shm_buffer_get_data(b), sizeof(saved));
    wl_shm_buffer_end_access(b);
    wl_buffer_send_release(pending);
    pending = NULL;
    for (int i = 0; i < PIXELS; ++i)
        CHECK(saved[i] == pattern(i, frames));
    paint();
    if (frames < N) {
        // Simulate total GL resource loss, without inducing a hardware fault.
        drop_renderer();
        ++rebuilds;
        init_renderer();
        paint();
    }
    ++frames;
}

static void destroy(struct wl_client *c, struct wl_resource *s)
{
    (void)c;
    wl_resource_destroy(s);
}

static void create_surface(struct wl_client *c, struct wl_resource *r, uint32_t id)
{
    (void)r;
    static const struct wl_surface_interface impl = {
        .destroy = destroy, .attach = attach, .damage = damage, .commit = commit
    };
    struct wl_resource *surface = wl_resource_create(c, &wl_surface_interface, 1, id);
    CHECK(surface);
    wl_resource_set_implementation(surface, &impl, NULL, NULL);
}

static void bind_compositor(struct wl_client *c, void *data, uint32_t v, uint32_t id)
{
    (void)data; (void)v;
    static const struct wl_compositor_interface impl = { .create_surface = create_surface };
    struct wl_resource *r = wl_resource_create(c, &wl_compositor_interface, 1, id);
    CHECK(r);
    wl_resource_set_implementation(r, &impl, NULL, NULL);
}

int main(void)
{
    setbuf(stdout, NULL);
    CHECK(access("/dev/dri", F_OK) != 0);
    int pair[2];
    CHECK(!socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, pair));
    pid_t child = fork();
    CHECK(child >= 0);
    if (!child) {
        close(pair[0]);
        run_client(pair[1]);
        return 0;
    }
    close(pair[1]);
    struct wl_display *d = wl_display_create();
    CHECK(d && !wl_display_init_shm(d));
    CHECK(wl_global_create(d, &wl_compositor_interface, 1, NULL, bind_compositor));
    CHECK(wl_client_create(d, pair[0]));
    egl = eglGetPlatformDisplayEXT(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, NULL);
    CHECK(eglInitialize(egl, NULL, NULL) && eglBindAPI(EGL_OPENGL_API));
    init_renderer();
    int status;
    for (;;) {
        wl_display_flush_clients(d);
        pid_t done = waitpid(child, &status, WNOHANG);
        CHECK(done >= 0);
        if (done) break;
        CHECK(wl_event_loop_dispatch(wl_display_get_event_loop(d), 50) >= 0);
    }
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    CHECK(frames == N+1 && rebuilds == N);
    drop_renderer();
    eglTerminate(egl);
    wl_display_destroy_clients(d);
    wl_display_destroy(d);
    printf("PASS. One Wayland client, one surface, %d context replacements, %d commits, "
           "%d exact pixel comparisons.\n", rebuilds, frames, frames + rebuilds);
}
