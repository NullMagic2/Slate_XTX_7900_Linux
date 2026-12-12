/* Module: session-recovery.reset-test
 * Purpose: Inject a reset only in the disposable Cogl test build.
 * Created: 2026-12-12
 * The test checks the private client's texture before the next commit.
 */
#include "cogl/cogl-texture-2d-private.h"
#include <EGL/egl.h>
#include <unistd.h>

static int
test_reset_status (CoglDriver *driver, int status)
{
  static int count;
  if (status == GL_NO_ERROR && unlink ("/tmp/test-reset") == 0)
    {
      const int causes[] = { GL_INNOCENT_CONTEXT_RESET_ARB,
                             GL_GUILTY_CONTEXT_RESET_ARB,
                             GL_UNKNOWN_CONTEXT_RESET_ARB };
      return causes[count++ % 3];
    }
  return status;
}

static gboolean
test_rebuild (CoglContext *ctx)
{
  CoglDriver *driver = cogl_context_get_driver (ctx);
  CoglDriverGLPrivate *gl = cogl_driver_gl_get_private (COGL_DRIVER_GL (driver));
  EGLContext old = eglGetCurrentContext ();
  GHashTableIter iter;
  gpointer key;
  int matches = 0;
  typedef void (*ReadTexture) (GLenum, GLint, GLenum, GLenum, void *);
  ReadTexture read_texture = (ReadTexture) eglGetProcAddress ("glGetTexImage");

  const guint previous_generation = cogl_context_get_reset_generation (ctx);
  gboolean success = _cogl_recover_gl (ctx);

  if (previous_generation == 3)
    {
      /* The synthetic fourth event must hit the restart limit. The
       * software context is still good, so the test can keep drawing. */
      g_assert_false (success);
      g_assert_true (old == eglGetCurrentContext ());
      g_assert_cmpuint (cogl_context_get_reset_generation (ctx), ==, 3);
      g_assert_true (g_file_set_contents ("/tmp/test-done", "limited", -1, NULL));
      g_message ("PASS: fourth rapid replacement declined");
      return FALSE;
    }
  if (!success)
    return FALSE;
  g_assert_cmpuint (cogl_context_get_reset_generation (ctx), ==, previous_generation + 1);
  g_assert_true (old != eglGetCurrentContext ());
  g_hash_table_iter_init (&iter, ctx->reset_textures);
  while (g_hash_table_iter_next (&iter, &key, NULL))
    {
      CoglTexture2D *tex = key;
      if (cogl_texture_get_width (COGL_TEXTURE (tex)) == 193 &&
          cogl_texture_get_height (COGL_TEXTURE (tex)) == 121 && tex->shadow)
        {
          GLint previous;
          g_autofree guint32 *pixels = g_new (guint32, 193 * 121);
          gl->glGetIntegerv (GL_TEXTURE_BINDING_2D, &previous);
          gl->glBindTexture (GL_TEXTURE_2D, tex->gl_texture);
          read_texture (GL_TEXTURE_2D, 0, GL_BGRA, GL_UNSIGNED_BYTE, pixels);
          gl->glBindTexture (GL_TEXTURE_2D, previous);
          g_assert_cmpuint (gl->glGetError (), ==, GL_NO_ERROR);
          for (int i = 0; i < 193 * 121; i++)
            g_assert_cmphex (pixels[i], ==, 0xff000000u | ((i * 4567u) & 0xffffffu));
          matches++;
        }
    }
  g_assert_cmpint (matches, ==, 1);
  g_message ("PASS: new EGL context and 23353 exact client pixels");
  g_assert_true (g_file_set_contents ("/tmp/test-done", "ok", -1, NULL));
  return TRUE;
}
