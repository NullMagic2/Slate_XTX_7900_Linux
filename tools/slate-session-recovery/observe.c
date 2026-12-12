// Read the actual GL setting in a disposable GNOME Shell, after Cogl creates it.
// No context attributes or GL objects are changed.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <epoxy/gl.h>
#include <epoxy/egl.h>
#include <stdio.h>

typedef struct _CoglDisplay CoglDisplay;
typedef struct _CoglContext CoglContext;
typedef struct _GError GError;

CoglContext *cogl_context_new(CoglDisplay *display, GError **error)
{
    typedef CoglContext *(*Create)(CoglDisplay *, GError **);
    Create create = (Create)dlsym(RTLD_NEXT, "cogl_context_new");
    if (!create)
        return NULL;
    CoglContext *ctx = create(display, error);
    if (ctx && eglGetCurrentContext() != EGL_NO_CONTEXT) {
        GLint strategy = 0;
        if (epoxy_has_gl_extension("GL_KHR_robustness") ||
            epoxy_has_gl_extension("GL_ARB_robustness") ||
            (epoxy_is_desktop_gl() && epoxy_gl_version() >= 45))
            glGetIntegerv(GL_RESET_NOTIFICATION_STRATEGY, &strategy);
        fprintf(stderr, "OBSERVED renderer=%s GL=%s reset=%#x (%s)\n",
                glGetString(GL_RENDERER), glGetString(GL_VERSION), strategy,
                strategy == GL_NO_RESET_NOTIFICATION ? "NO_RESET_NOTIFICATION" :
                strategy == GL_LOSE_CONTEXT_ON_RESET ? "LOSE_CONTEXT_ON_RESET" : "unknown");
    }
    return ctx;
}
