/*
 * Module: tests.gpu.prime_frame_visibility
 * Purpose: check whether an implicit dma-buf reader sees the frame just drawn.
 * Created: 2026-12-11
 * Architecture: surfaceless EGL draws into a linear GBM buffer on the chosen
 * render node. A separate CPU mapping reads it after waiting on its dma-buf.
 */
#define EGL_EGLEXT_PROTOTYPES
#define GL_GLEXT_PROTOTYPES
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES2/gl2.h>
#include <GLES2/gl2ext.h>
#include <gbm.h>
#include <linux/dma-buf.h>
#include <drm_fourcc.h>
#include <err.h>
#include <fcntl.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

enum { width = 1024, height = 1024, frames = 64 };

static int check_pixels(int fd, const volatile uint32_t *pixels, unsigned int pitch, uint32_t color)
{
    struct dma_buf_sync sync = { .flags = DMA_BUF_SYNC_READ | DMA_BUF_SYNC_START };
    struct pollfd ready = { .fd = fd, .events = POLLIN };
    int stale = 0;

    if (poll(&ready, 1, 2000) != 1 || !(ready.revents & POLLIN))
        errx(2, "dma-buf read fence did not signal");
    if (ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync))
        err(2, "begin CPU access");
    for (int y = 0; y < height; y += 7)
        for (int x = 0; x < width; x += 31)
            stale += (pixels[y * pitch + x] & 0xffffff) != color;
    sync.flags = DMA_BUF_SYNC_READ | DMA_BUF_SYNC_END;
    if (ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync))
        err(2, "end CPU access");
    return stale;
}

int main(int argc, char **argv)
{
    if (argc != 2)
        errx(2, "usage: %s RENDER_NODE", argv[0]);
    int node = open(argv[1], O_RDWR | O_CLOEXEC);
    if (node < 0)
        err(2, "open render node");
    struct gbm_device *gbm = gbm_create_device(node);
    if (!gbm)
        errx(2, "gbm_create_device");
    EGLDisplay display = eglGetPlatformDisplay(EGL_PLATFORM_GBM_KHR, gbm, NULL);
    if (!eglInitialize(display, NULL, NULL) || !eglBindAPI(EGL_OPENGL_ES_API))
        errx(2, "initialize EGL: %#x", eglGetError());
    EGLint config_attrs[] = { EGL_RENDERABLE_TYPE, EGL_OPENGL_ES2_BIT, EGL_SURFACE_TYPE, 0, EGL_NONE };
    EGLint ctx_attrs[] = { EGL_CONTEXT_CLIENT_VERSION, 2, EGL_NONE }, n;
    EGLConfig config;
    if (!eglChooseConfig(display, config_attrs, &config, 1, &n) || n == 0)
        errx(2, "no GLES2 config");
    EGLContext ctx = eglCreateContext(display, config, EGL_NO_CONTEXT, ctx_attrs);
    if (!eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx))
        errx(2, "make current: %#x", eglGetError());
    const uint64_t linear = DRM_FORMAT_MOD_LINEAR;
    struct gbm_bo *bo = gbm_bo_create_with_modifiers2(gbm, width, height, GBM_FORMAT_XRGB8888, &linear, 1, GBM_BO_USE_RENDERING);
    if (!bo || gbm_bo_get_plane_count(bo) != 1 || gbm_bo_get_modifier(bo) != DRM_FORMAT_MOD_LINEAR)
        errx(2, "need one linear XRGB8888 plane (bo=%p, planes=%d, modifier=%#llx)", (void *)bo, bo ? gbm_bo_get_plane_count(bo) : 0, bo ? (unsigned long long)gbm_bo_get_modifier(bo) : 0);
    int fd = gbm_bo_get_fd(bo);
    unsigned int stride = gbm_bo_get_stride(bo);
    if (fd < 0 || gbm_bo_get_offset(bo, 0) != 0)
        errx(2, "cannot map plane zero");
    uint32_t *pixels = mmap(NULL, height * stride, PROT_READ, MAP_SHARED, fd, 0);
    if (pixels == MAP_FAILED)
        err(2, "mmap dma-buf");
    EGLAttrib attrs[] = { EGL_WIDTH, width, EGL_HEIGHT, height, EGL_LINUX_DRM_FOURCC_EXT, DRM_FORMAT_XRGB8888,
                          EGL_DMA_BUF_PLANE0_FD_EXT, fd, EGL_DMA_BUF_PLANE0_OFFSET_EXT, 0,
                          EGL_DMA_BUF_PLANE0_PITCH_EXT, stride, EGL_NONE };
    EGLImage image = eglCreateImage(display, EGL_NO_CONTEXT, EGL_LINUX_DMA_BUF_EXT, NULL, attrs);
    PFNGLEGLIMAGETARGETRENDERBUFFERSTORAGEOESPROC storage =
        (PFNGLEGLIMAGETARGETRENDERBUFFERSTORAGEOESPROC)eglGetProcAddress("glEGLImageTargetRenderbufferStorageOES");
    if (!image || !storage)
        errx(2, "cannot import the dma-buf into EGL");
    GLuint rb, fb;
    glGenRenderbuffers(1, &rb);
    glBindRenderbuffer(GL_RENDERBUFFER, rb);
    storage(GL_RENDERBUFFER, image);
    glGenFramebuffers(1, &fb);
    glBindFramebuffer(GL_FRAMEBUFFER, fb);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rb);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        errx(2, "incomplete framebuffer");
    int stale = 0;
    glEnable(GL_SCISSOR_TEST);
    for (int frame = 0; frame < frames; frame++) {
        uint32_t color = frame % 2 ? 0x00ff00 : 0xff0000;
        glClearColor(!(frame % 2), frame % 2, 0, 1);
        for (int y = 0; y < height; y += 16) {
            glScissor(0, y, width, 16);
            glClear(GL_COLOR_BUFFER_BIT);
        }
        glFlush();
        if (glGetError() != GL_NO_ERROR)
            errx(2, "render error");
        stale += check_pixels(fd, pixels, stride / 4, color) != 0;
        glFinish();
        if (check_pixels(fd, pixels, stride / 4, color))
            errx(2, "frame %d still incorrect after glFinish", frame);
    }
    printf("%s: %d/%d frames stale after dma-buf wait, all correct after glFinish\n", glGetString(GL_RENDERER), stale, frames);
    glDeleteFramebuffers(1, &fb);
    glDeleteRenderbuffers(1, &rb);
    eglDestroyImage(display, image);
    eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    eglDestroyContext(display, ctx);
    eglTerminate(display);
    munmap(pixels, height * stride);
    close(fd);
    gbm_bo_destroy(bo);
    gbm_device_destroy(gbm);
    close(node);
    return stale != 0;
}
