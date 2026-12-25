package app.steady

import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLContext
import android.opengl.EGLDisplay
import android.opengl.EGLSurface
import android.opengl.GLES20
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.max

// Headless OpenGL ES 2.0 masked Vogel-disc bokeh shader for PORTRAIT mode.
// Packs RGB + (1 - mask) into a single GL_RGBA texture with GL_NEAREST sampling so foreground
// subject colours never bleed into the blurred background, then runs 48 golden-angle taps in
// squared linear-ish light. Returns Result(null, reason) on any EGL/GL error for safe CPU fallback.
internal object PortraitBlurGpu {
    data class Result(val pixels: IntArray?, val note: String)

    private const val VERTEX_SHADER = """
attribute vec2 aPos;
attribute vec2 aUv;
varying vec2 vUv;
void main() {
    vUv = aUv;
    gl_Position = vec4(aPos, 0.0, 1.0);
}
"""

    private const val FRAGMENT_SHADER = """
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
uniform sampler2D uTex;
uniform vec2 uScale;
varying vec2 vUv;

void main() {
    vec4 center = texture2D(uTex, vUv);
    // Solid foreground interior is covered by the full-res subject during compositing.
    if (center.a <= 0.01) {
        gl_FragColor = vec4(center.rgb, 1.0);
        return;
    }

    const float kCosG = -0.73736888;
    const float kSinG =  0.67549032;
    const float kInvTaps = 1.0 / 48.0;

    vec2 dir = vec2(1.0, 0.0);
    vec3 sumRgb = vec3(0.0);
    float sumW = 0.0;

    for (int k = 0; k < 48; k++) {
        float rk = sqrt((float(k) + 0.5) * kInvTaps);
        vec2 uv = clamp(vUv + dir * (rk * uScale), vec2(0.0), vec2(1.0));
        vec4 s = texture2D(uTex, uv);
        float wt = s.a;
        sumRgb += (s.rgb * s.rgb) * wt;
        sumW += wt;

        dir = vec2(dir.x * kCosG - dir.y * kSinG, dir.x * kSinG + dir.y * kCosG);
        if (k == 23) {
            dir = normalize(dir);
        }
    }

    vec3 outRgb = (sumW > 0.001) ? sqrt(clamp(sumRgb / sumW, 0.0, 1.0)) : center.rgb;
    gl_FragColor = vec4(outRgb, 1.0);
}
"""

    // Full-screen triangle strip: identity UV mapping preserves top-down row order across glTexImage2D + glReadPixels.
    private val QUAD_VERTS = floatArrayOf(
        -1f, -1f, 0f, 0f,
         1f, -1f, 1f, 0f,
        -1f,  1f, 0f, 1f,
         1f,  1f, 1f, 1f,
    )

    fun maskedDiscBokeh(
        px: IntArray,
        mask: FloatArray,
        w: Int,
        h: Int,
        radius: Float,
    ): Result {
        val n = w * h
        if (w <= 0 || h <= 0 || px.size < n || mask.size < n) {
            return Result(null, "invalid args")
        }

        var display: EGLDisplay = EGL14.EGL_NO_DISPLAY
        var context: EGLContext = EGL14.EGL_NO_CONTEXT
        var pbuffer: EGLSurface = EGL14.EGL_NO_SURFACE
        var vShader = 0
        var fShader = 0
        var program = 0
        var srcTex = 0
        var dstTex = 0
        var fbo = 0

        try {
            display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
            if (display == EGL14.EGL_NO_DISPLAY) return Result(null, "no EGL display")
            val version = IntArray(2)
            if (!EGL14.eglInitialize(display, version, 0, version, 1)) {
                return Result(null, "eglInitialize failed")
            }

            val cfgAttribs = intArrayOf(
                EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT,
                EGL14.EGL_RENDERABLE_TYPE, EGL14.EGL_OPENGL_ES2_BIT,
                EGL14.EGL_RED_SIZE, 8,
                EGL14.EGL_GREEN_SIZE, 8,
                EGL14.EGL_BLUE_SIZE, 8,
                EGL14.EGL_ALPHA_SIZE, 8,
                EGL14.EGL_NONE,
            )
            val configs = arrayOfNulls<EGLConfig>(1)
            val numCfg = IntArray(1)
            if (!EGL14.eglChooseConfig(display, cfgAttribs, 0, configs, 0, 1, numCfg, 0) || numCfg[0] == 0) {
                return Result(null, "no ES2 EGL config")
            }

            val ctxAttribs = intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 2, EGL14.EGL_NONE)
            context = EGL14.eglCreateContext(display, configs[0], EGL14.EGL_NO_CONTEXT, ctxAttribs, 0)
            if (context == EGL14.EGL_NO_CONTEXT) return Result(null, "eglCreateContext failed")

            val pbAttribs = intArrayOf(EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE)
            pbuffer = EGL14.eglCreatePbufferSurface(display, configs[0], pbAttribs, 0)
            if (pbuffer == EGL14.EGL_NO_SURFACE) return Result(null, "pbuffer failed")

            if (!EGL14.eglMakeCurrent(display, pbuffer, pbuffer, context)) {
                return Result(null, "eglMakeCurrent failed")
            }

            val maxTex = IntArray(1)
            GLES20.glGetIntegerv(GLES20.GL_MAX_TEXTURE_SIZE, maxTex, 0)
            if (maxTex[0] < max(w, h)) return Result(null, "maxTex=${maxTex[0]} < ${max(w, h)}")
            val renderer = GLES20.glGetString(GLES20.GL_RENDERER) ?: "gpu"

            vShader = compileShader(GLES20.GL_VERTEX_SHADER, VERTEX_SHADER)
            if (vShader == 0) return Result(null, "vertex shader failed")
            fShader = compileShader(GLES20.GL_FRAGMENT_SHADER, FRAGMENT_SHADER)
            if (fShader == 0) return Result(null, "fragment shader failed")

            program = GLES20.glCreateProgram()
            GLES20.glAttachShader(program, vShader)
            GLES20.glAttachShader(program, fShader)
            GLES20.glLinkProgram(program)
            val linkStatus = IntArray(1)
            GLES20.glGetProgramiv(program, GLES20.GL_LINK_STATUS, linkStatus, 0)
            if (linkStatus[0] == 0) {
                val log = GLES20.glGetProgramInfoLog(program).trim().take(60)
                return Result(null, "link err: $log")
            }

            // Pack ARGB + (1 - mask) into little-endian RGBA bytes reusing the output IntArray as staging.
            val out = IntArray(n)
            for (i in 0 until n) {
                val c = px[i]
                val bgW = ((1f - mask[i]).coerceIn(0f, 1f) * 255f + 0.5f).toInt()
                out[i] = (bgW shl 24) or ((c and 255) shl 16) or (c and 0xFF00) or ((c ushr 16) and 255)
            }
            val ioBuf = ByteBuffer.allocateDirect(n * 4).order(ByteOrder.LITTLE_ENDIAN)
            ioBuf.asIntBuffer().put(out)
            ioBuf.position(0)

            val texIds = IntArray(2)
            GLES20.glGenTextures(2, texIds, 0)
            srcTex = texIds[0]
            dstTex = texIds[1]

            GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 4)
            GLES20.glPixelStorei(GLES20.GL_PACK_ALIGNMENT, 4)

            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, srcTex)
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_NEAREST)
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_NEAREST)
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
            GLES20.glTexImage2D(
                GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, w, h, 0,
                GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, ioBuf,
            )

            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, dstTex)
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_NEAREST)
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_NEAREST)
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
            GLES20.glTexImage2D(
                GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, w, h, 0,
                GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, null,
            )

            val fboIds = IntArray(1)
            GLES20.glGenFramebuffers(1, fboIds, 0)
            fbo = fboIds[0]
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fbo)
            GLES20.glFramebufferTexture2D(
                GLES20.GL_FRAMEBUFFER, GLES20.GL_COLOR_ATTACHMENT0,
                GLES20.GL_TEXTURE_2D, dstTex, 0,
            )
            val fbStatus = GLES20.glCheckFramebufferStatus(GLES20.GL_FRAMEBUFFER)
            if (fbStatus != GLES20.GL_FRAMEBUFFER_COMPLETE) {
                return Result(null, "fbo=0x${fbStatus.toString(16)}")
            }

            GLES20.glViewport(0, 0, w, h)
            GLES20.glDisable(GLES20.GL_BLEND)
            GLES20.glDisable(GLES20.GL_DEPTH_TEST)
            GLES20.glUseProgram(program)

            val quadBuf = ByteBuffer.allocateDirect(QUAD_VERTS.size * 4)
                .order(ByteOrder.nativeOrder())
                .asFloatBuffer()
            quadBuf.put(QUAD_VERTS)

            val posLoc = GLES20.glGetAttribLocation(program, "aPos")
            val uvLoc = GLES20.glGetAttribLocation(program, "aUv")
            val texLoc = GLES20.glGetUniformLocation(program, "uTex")
            val scaleLoc = GLES20.glGetUniformLocation(program, "uScale")

            quadBuf.position(0)
            GLES20.glVertexAttribPointer(posLoc, 2, GLES20.GL_FLOAT, false, 16, quadBuf)
            GLES20.glEnableVertexAttribArray(posLoc)
            quadBuf.position(2)
            GLES20.glVertexAttribPointer(uvLoc, 2, GLES20.GL_FLOAT, false, 16, quadBuf)
            GLES20.glEnableVertexAttribArray(uvLoc)

            GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, srcTex)
            GLES20.glUniform1i(texLoc, 0)
            GLES20.glUniform2f(scaleLoc, radius / w.toFloat(), radius / h.toFloat())

            GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)

            ioBuf.clear()
            GLES20.glReadPixels(0, 0, w, h, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, ioBuf)
            val glErr = GLES20.glGetError()
            if (glErr != GLES20.GL_NO_ERROR) {
                return Result(null, "glErr=0x${glErr.toString(16)}")
            }

            ioBuf.position(0)
            ioBuf.asIntBuffer().get(out)
            for (i in 0 until n) {
                val v = out[i]
                out[i] = (255 shl 24) or ((v and 255) shl 16) or (v and 0xFF00) or ((v ushr 16) and 255)
            }
            return Result(out, renderer)
        } catch (t: Throwable) {
            return Result(null, t.message ?: t.javaClass.simpleName)
        } finally {
            if (display != EGL14.EGL_NO_DISPLAY) {
                if (fbo != 0) GLES20.glDeleteFramebuffers(1, intArrayOf(fbo), 0)
                if (srcTex != 0) GLES20.glDeleteTextures(1, intArrayOf(srcTex), 0)
                if (dstTex != 0) GLES20.glDeleteTextures(1, intArrayOf(dstTex), 0)
                if (program != 0) GLES20.glDeleteProgram(program)
                if (vShader != 0) GLES20.glDeleteShader(vShader)
                if (fShader != 0) GLES20.glDeleteShader(fShader)
                EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
                if (pbuffer != EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(display, pbuffer)
                if (context != EGL14.EGL_NO_CONTEXT) EGL14.eglDestroyContext(display, context)
                EGL14.eglTerminate(display)
            }
        }
    }

    private fun compileShader(type: Int, src: String): Int {
        val id = GLES20.glCreateShader(type)
        if (id == 0) return 0
        GLES20.glShaderSource(id, src)
        GLES20.glCompileShader(id)
        val ok = IntArray(1)
        GLES20.glGetShaderiv(id, GLES20.GL_COMPILE_STATUS, ok, 0)
        if (ok[0] == 0) {
            GLES20.glDeleteShader(id)
            return 0
        }
        return id
    }
}
