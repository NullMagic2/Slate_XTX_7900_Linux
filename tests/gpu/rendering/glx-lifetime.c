// Finite GLX window, resource and context lifetimes for Memcheck and Massif.
#include <GL/glx.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int draw(Display *d, XVisualInfo *v, Window window, int pass)
{
    GLXContext ctx = glXCreateContext(d, v, NULL, True);
    if (!ctx) return 1;
    int failed = 1;
    if (!glXMakeCurrent(d, window, ctx)) goto done;
    const char *renderer = (const char *)glGetString(GL_RENDERER);
    if (!renderer || !glXIsDirect(d, ctx) || !strstr(renderer, "7900 XTX")) goto unbind;
    if (!pass) printf("Renderer: %s, %s\n", renderer, glGetString(GL_VERSION));
    glViewport(0, 0, 256, 256);
    glDisable(GL_DITHER);
    glEnable(GL_SCISSOR_TEST);
    glReadBuffer(GL_BACK);
    for (int i = 0; i < 12; ++i) {
        GLubyte rgb[3] = {0};
        int channel = (i + pass) % 3;
        glScissor(0, 0, 256, 256);
        glClearColor(0.11f, 0.15f, 0.18f, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        glScissor(128, 128, 1, 1);
        glColor3f(channel == 0, channel == 1, channel == 2);
        glBegin(GL_TRIANGLES);
        glVertex2f(-1, -1);
        glVertex2f(1, -1);
        glVertex2f(0, 1);
        glEnd();
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        glReadPixels(128, 128, 1, 1, GL_RGB, GL_UNSIGNED_BYTE, rgb);
        if (glGetError() != GL_NO_ERROR || rgb[channel] != 255 ||
            rgb[(channel + 1) % 3] || rgb[(channel + 2) % 3]) goto unbind;
        glXSwapBuffers(d, window);
    }
    glFinish();
    failed = glGetError() != GL_NO_ERROR;
unbind:
    if (!glXMakeCurrent(d, None, NULL)) failed = 1;
done:
    glXDestroyContext(d, ctx);
    return failed;
}

int main(int argc, char **argv)
{
    int passes = argc == 2 ? atoi(argv[1]) : 4;
    if (passes < 1 || passes > 100) return 2;
    Display *d = XOpenDisplay(NULL);
    if (!d) return 1;
    int attrs[] = {GLX_RGBA, GLX_DOUBLEBUFFER, GLX_RED_SIZE, 8, GLX_GREEN_SIZE, 8,
                   GLX_BLUE_SIZE, 8, None};
    XVisualInfo *v = glXChooseVisual(d, DefaultScreen(d), attrs);
    if (!v) { XCloseDisplay(d); return 1; }
    Window root = RootWindow(d, v->screen);
    XSetWindowAttributes a = {.colormap = XCreateColormap(d, root, v->visual, AllocNone)};
    Window w = XCreateWindow(d, root, 0, 0, 256, 256, 0, v->depth, InputOutput,
                             v->visual, CWColormap, &a);
    XStoreName(d, w, "Slate GLX test");
    XMapWindow(d, w);
    XSync(d, False);
    int pass = 0;
    for (; pass < passes && !draw(d, v, w, pass); ++pass) {}
    XDestroyWindow(d, w);
    XFreeColormap(d, a.colormap);
    XFree(v);
    XCloseDisplay(d);
    printf("Verified %d contexts, %d pixel checks and swaps\n", pass, pass * 12);
    return pass != passes;
}
