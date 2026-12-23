package app.steady

import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLContext
import android.opengl.EGLDisplay
import android.opengl.EGLExt
import android.opengl.EGLSurface
import android.opengl.GLES30
import android.opengl.GLES31
import java.nio.ByteBuffer
import java.nio.ByteOrder

// Headless OpenGL ES 3.1+ compute smoke-probe (no UI surface) with safe fallback.
object GpuCompute {
    private const val TEST_COUNT = 16
    private const val TEST_SHADER = """#version 310 es
layout(local_size_x = 16) in;
layout(std430, binding = 0) buffer Data {
    uint values[];
};
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < 16u) {
        values[i] = values[i] * 3u + 7u;
    }
}
"""

    @Volatile
    private var cachedReport: String? = null

    fun report(): String {
        cachedReport?.let { return it }
        val res = runProbe()
        cachedReport = res
        return res
    }

    private fun runProbe(): String {
        var display: EGLDisplay = EGL14.EGL_NO_DISPLAY
        var context: EGLContext = EGL14.EGL_NO_CONTEXT
        var pbuffer: EGLSurface = EGL14.EGL_NO_SURFACE
        var shader = 0
        var program = 0
        var ssbo = 0

        try {
            display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
            if (display == EGL14.EGL_NO_DISPLAY) return "GPU Compute: unavailable (no EGL display)"
            val version = IntArray(2)
            if (!EGL14.eglInitialize(display, version, 0, version, 1)) {
                return "GPU Compute: unavailable (eglInitialize failed)"
            }

            val cfgAttribs = intArrayOf(
                EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT,
                EGL14.EGL_RENDERABLE_TYPE, EGLExt.EGL_OPENGL_ES3_BIT_KHR,
                EGL14.EGL_RED_SIZE, 8,
                EGL14.EGL_GREEN_SIZE, 8,
                EGL14.EGL_BLUE_SIZE, 8,
                EGL14.EGL_NONE
            )
            val configs = arrayOfNulls<EGLConfig>(1)
            val numCfg = IntArray(1)
            if (!EGL14.eglChooseConfig(display, cfgAttribs, 0, configs, 0, 1, numCfg, 0) || numCfg[0] == 0) {
                return "GPU Compute: unavailable (no ES3 EGL config)"
            }

            val ctxAttribs = intArrayOf(
                EGL14.EGL_CONTEXT_CLIENT_VERSION, 3,
                EGL14.EGL_NONE
            )
            context = EGL14.eglCreateContext(display, configs[0], EGL14.EGL_NO_CONTEXT, ctxAttribs, 0)
            if (context == EGL14.EGL_NO_CONTEXT) return "GPU Compute: unavailable (eglCreateContext failed)"

            val pbAttribs = intArrayOf(
                EGL14.EGL_WIDTH, 1,
                EGL14.EGL_HEIGHT, 1,
                EGL14.EGL_NONE
            )
            pbuffer = EGL14.eglCreatePbufferSurface(display, configs[0], pbAttribs, 0)
            if (pbuffer == EGL14.EGL_NO_SURFACE) return "GPU Compute: unavailable (pbuffer failed)"

            if (!EGL14.eglMakeCurrent(display, pbuffer, pbuffer, context)) {
                return "GPU Compute: unavailable (eglMakeCurrent failed)"
            }

            val ver = IntArray(2)
            GLES31.glGetIntegerv(GLES31.GL_MAJOR_VERSION, ver, 0)
            GLES31.glGetIntegerv(GLES31.GL_MINOR_VERSION, ver, 1)
            if (ver[0] < 3 || (ver[0] == 3 && ver[1] < 1)) {
                return "GPU Compute: unavailable (GLES ${ver[0]}.${ver[1]} < 3.1)"
            }

            val renderer = GLES31.glGetString(GLES31.GL_RENDERER) ?: "unknown"
            val maxWg = IntArray(1)
            GLES31.glGetIntegerv(GLES31.GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS, maxWg, 0)

            shader = GLES31.glCreateShader(GLES31.GL_COMPUTE_SHADER)
            GLES31.glShaderSource(shader, TEST_SHADER)
            GLES31.glCompileShader(shader)
            val status = IntArray(1)
            GLES31.glGetShaderiv(shader, GLES31.GL_COMPILE_STATUS, status, 0)
            if (status[0] == 0) {
                val log = GLES31.glGetShaderInfoLog(shader).trim().take(80)
                return "GPU Compute: shader err ($log)"
            }

            program = GLES31.glCreateProgram()
            GLES31.glAttachShader(program, shader)
            GLES31.glLinkProgram(program)
            GLES31.glGetProgramiv(program, GLES31.GL_LINK_STATUS, status, 0)
            if (status[0] == 0) {
                val log = GLES31.glGetProgramInfoLog(program).trim().take(80)
                return "GPU Compute: link err ($log)"
            }

            val bytes = TEST_COUNT * 4
            val input = ByteBuffer.allocateDirect(bytes).order(ByteOrder.nativeOrder()).asIntBuffer()
            for (i in 0 until TEST_COUNT) input.put(i, i + 1)

            val bufs = IntArray(1)
            GLES31.glGenBuffers(1, bufs, 0)
            ssbo = bufs[0]
            GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, ssbo)
            GLES31.glBufferData(GLES31.GL_SHADER_STORAGE_BUFFER, bytes, input, GLES31.GL_DYNAMIC_COPY)
            GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 0, ssbo)

            GLES31.glUseProgram(program)
            GLES31.glDispatchCompute(1, 1, 1)
            GLES31.glMemoryBarrier(GLES31.GL_BUFFER_UPDATE_BARRIER_BIT)

            val mapped = GLES30.glMapBufferRange(
                GLES31.GL_SHADER_STORAGE_BUFFER, 0, bytes, GLES30.GL_MAP_READ_BIT
            ) as? ByteBuffer
            var checkOk = false
            if (mapped != null) {
                val out = mapped.order(ByteOrder.nativeOrder()).asIntBuffer()
                checkOk = (0 until TEST_COUNT).all { i -> out.get(i) == (i + 1) * 3 + 7 }
                GLES30.glUnmapBuffer(GLES31.GL_SHADER_STORAGE_BUFFER)
            }

            val glErr = GLES31.glGetError()
            val checkStr = when {
                glErr != GLES31.GL_NO_ERROR -> "glErr=0x${glErr.toString(16)}"
                checkOk -> "ok"
                else -> "mismatch"
            }
            return "GPU Compute: OK ($renderer, GLES ${ver[0]}.${ver[1]}, wg=${maxWg[0]}, check=$checkStr)"
        } catch (t: Throwable) {
            return "GPU Compute: unavailable (${t.message ?: t.javaClass.simpleName})"
        } finally {
            if (display != EGL14.EGL_NO_DISPLAY) {
                if (ssbo != 0) GLES31.glDeleteBuffers(1, intArrayOf(ssbo), 0)
                if (program != 0) GLES31.glDeleteProgram(program)
                if (shader != 0) GLES31.glDeleteShader(shader)
                EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
                if (pbuffer != EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(display, pbuffer)
                if (context != EGL14.EGL_NO_CONTEXT) EGL14.eglDestroyContext(display, context)
                EGL14.eglTerminate(display)
            }
        }
    }
}
