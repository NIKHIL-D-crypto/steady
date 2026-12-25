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
import java.util.Locale

// Headless OpenGL ES 3.1+ compute smoke-probe, still-photo transfer/compute benchmark vs C++17 NEON,
// and NDK Vulkan compute feasibility summary (cached once per process, safe fallback on any error).
object GpuCompute {
    private const val TEST_COUNT = 16
    private const val BENCH_W = 1024
    private const val BENCH_H = 128
    private const val BENCH_PIX = BENCH_W * BENCH_H // 131,072 px (512 KB ARGB strip = 1/96 of 12.5 MP)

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

    // Transfer-bound benchmark: exact Rec.709 ARGB -> packed 8-bit luma matching NativeCore.argbToGrey bit-for-bit.
    // 16x8 = 128 invocations/workgroup (guaranteed minimum by GLES 3.1 spec), 4 pixels per thread.
    private const val LUMA_SHADER = """#version 310 es
layout(local_size_x = 16, local_size_y = 8) in;
layout(std430, binding = 0) readonly buffer InPx {
    uint inPx[];
};
layout(std430, binding = 1) writeonly buffer OutLuma {
    uint outLuma[];
};
uint pxLuma(uint c) {
    uint r = (c >> 16u) & 255u;
    uint g = (c >> 8u) & 255u;
    uint b = c & 255u;
    return (r * 54u + g * 183u + b * 19u) >> 8u;
}
void main() {
    uint gx = gl_GlobalInvocationID.x;
    uint gy = gl_GlobalInvocationID.y;
    if (gx >= 256u || gy >= 128u) return;
    uint base = gy * 1024u + gx * 4u;
    uint y0 = pxLuma(inPx[base]);
    uint y1 = pxLuma(inPx[base + 1u]);
    uint y2 = pxLuma(inPx[base + 2u]);
    uint y3 = pxLuma(inPx[base + 3u]);
    outLuma[gy * 256u + gx] = y0 | (y1 << 8u) | (y2 << 16u) | (y3 << 24u);
}
"""

    // Compute-heavier benchmark: 3x3 edge-preserving bilateral ARGB filter (9 taps/px, 512 KB in -> 512 KB out).
    private const val FILTER3X3_SHADER = """#version 310 es
layout(local_size_x = 16, local_size_y = 8) in;
layout(std430, binding = 0) readonly buffer InPx {
    uint inPx[];
};
layout(std430, binding = 1) writeonly buffer OutPx {
    uint outPx[];
};
vec3 unpackRgb(uint c) {
    return vec3(float((c >> 16u) & 255u), float((c >> 8u) & 255u), float(c & 255u));
}
void main() {
    int x = int(gl_GlobalInvocationID.x);
    int y = int(gl_GlobalInvocationID.y);
    if (x >= 1024 || y >= 128) return;
    vec3 c0 = unpackRgb(inPx[y * 1024 + x]);
    vec3 acc = vec3(0.0);
    float ws = 0.0;
    for (int dy = -1; dy <= 1; dy++) {
        int ny = clamp(y + dy, 0, 127) * 1024;
        for (int dx = -1; dx <= 1; dx++) {
            int nx = clamp(x + dx, 0, 1023);
            vec3 cn = unpackRgb(inPx[ny + nx]);
            vec3 d = cn - c0;
            float w = 1.0 / (1.0 + dot(d, d) * 0.0025);
            acc += cn * w;
            ws += w;
        }
    }
    vec3 res = clamp(acc / ws + vec3(0.5), vec3(0.0), vec3(255.0));
    uint r = uint(res.r);
    uint g = uint(res.g);
    uint b = uint(res.b);
    outPx[y * 1024 + x] = (255u << 24u) | (r << 16u) | (g << 8u) | b;
}
"""

    @Volatile
    private var cachedReport: String? = null

    fun report(): String {
        cachedReport?.let { return it }
        val gles = runProbe()
        val vk = NativeCore.probeVulkan()
        val combined = "$gles\n$vk"
        cachedReport = combined
        return combined
    }

    private fun buildProgram(src: String): Pair<Int, String?> {
        val shader = GLES31.glCreateShader(GLES31.GL_COMPUTE_SHADER)
        if (shader == 0) return 0 to "glCreateShader=0"
        GLES31.glShaderSource(shader, src)
        GLES31.glCompileShader(shader)
        val status = IntArray(1)
        GLES31.glGetShaderiv(shader, GLES31.GL_COMPILE_STATUS, status, 0)
        if (status[0] == 0) {
            val log = GLES31.glGetShaderInfoLog(shader).trim().take(80)
            GLES31.glDeleteShader(shader)
            return 0 to "shader err ($log)"
        }
        val program = GLES31.glCreateProgram()
        GLES31.glAttachShader(program, shader)
        GLES31.glLinkProgram(program)
        GLES31.glDeleteShader(shader)
        GLES31.glGetProgramiv(program, GLES31.GL_LINK_STATUS, status, 0)
        if (status[0] == 0) {
            val log = GLES31.glGetProgramInfoLog(program).trim().take(80)
            GLES31.glDeleteProgram(program)
            return 0 to "link err ($log)"
        }
        return program to null
    }

    private fun runProbe(): String {
        var display: EGLDisplay = EGL14.EGL_NO_DISPLAY
        var context: EGLContext = EGL14.EGL_NO_CONTEXT
        var pbuffer: EGLSurface = EGL14.EGL_NO_SURFACE
        var smokeProg = 0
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

            val (prog, err) = buildProgram(TEST_SHADER)
            if (prog == 0) return "GPU Compute: $err"
            smokeProg = prog

            val bytes = TEST_COUNT * 4
            val input = ByteBuffer.allocateDirect(bytes).order(ByteOrder.nativeOrder()).asIntBuffer()
            for (i in 0 until TEST_COUNT) input.put(i, i + 1)

            val bufs = IntArray(1)
            GLES31.glGenBuffers(1, bufs, 0)
            ssbo = bufs[0]
            GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, ssbo)
            GLES31.glBufferData(GLES31.GL_SHADER_STORAGE_BUFFER, bytes, input, GLES31.GL_DYNAMIC_COPY)
            GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 0, ssbo)

            GLES31.glUseProgram(smokeProg)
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
            val header = "GPU Compute: OK ($renderer, GLES ${ver[0]}.${ver[1]}, wg=${maxWg[0]}, check=$checkStr)"
            if (!checkOk || glErr != GLES31.GL_NO_ERROR) return header

            val benchLine = runStillBench()
            return "$header\n$benchLine"
        } catch (t: Throwable) {
            return "GPU Compute: unavailable (${t.message ?: t.javaClass.simpleName})"
        } finally {
            if (display != EGL14.EGL_NO_DISPLAY) {
                if (ssbo != 0) GLES31.glDeleteBuffers(1, intArrayOf(ssbo), 0)
                if (smokeProg != 0) GLES31.glDeleteProgram(smokeProg)
                EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
                if (pbuffer != EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(display, pbuffer)
                if (context != EGL14.EGL_NO_CONTEXT) EGL14.eglDestroyContext(display, context)
                EGL14.eglTerminate(display)
            }
        }
    }

    // Benchmarks a 1024x128 (512 KB) still-photo strip on GLES 3.1 compute vs C++17 NEON
    // inside the already-current EGL context, measuring upload, GPU run, and readback separately.
    private fun runStillBench(): String {
        var lumaProg = 0
        var filtProg = 0
        val ssbos = IntArray(3) // 0=inPx(512KB), 1=outLuma(128KB), 2=outFilt(512KB)
        try {
            val (lp, lErr) = buildProgram(LUMA_SHADER)
            if (lp == 0) return "GLES31 Bench: skip ($lErr)"
            lumaProg = lp
            val (fp, fErr) = buildProgram(FILTER3X3_SHADER)
            if (fp == 0) return "GLES31 Bench: skip ($fErr)"
            filtProg = fp

            // Synthetic textured strip matching real photo byte distribution.
            val argb = IntArray(BENCH_PIX)
            for (y in 0 until BENCH_H) {
                val row = y * BENCH_W
                for (x in 0 until BENCH_W) {
                    val r = (x * 3 + y * 5) and 255
                    val g = (x * 7 + y * 2 + ((x xor y) and 31)) and 255
                    val b = (x + y * 9) and 255
                    argb[row + x] = (255 shl 24) or (r shl 16) or (g shl 8) or b
                }
            }

            // 1. CPU C++17 NEON baseline (1 warmup + median of 3).
            val cpuGrey = ByteArray(BENCH_PIX)
            val cpuUsedNative = NativeCore.argbToGrey(argb, cpuGrey, 0, BENCH_PIX)
            if (!cpuUsedNative) {
                for (i in 0 until BENCH_PIX) {
                    val c = argb[i]
                    cpuGrey[i] = ((((c ushr 16) and 255) * 54 + ((c ushr 8) and 255) * 183 + (c and 255) * 19) ushr 8).toByte()
                }
            }
            val cpuTimes = DoubleArray(3)
            for (run in 0 until 3) {
                val t0 = System.nanoTime()
                if (cpuUsedNative) {
                    NativeCore.argbToGrey(argb, cpuGrey, 0, BENCH_PIX)
                } else {
                    for (i in 0 until BENCH_PIX) {
                        val c = argb[i]
                        cpuGrey[i] = ((((c ushr 16) and 255) * 54 + ((c ushr 8) and 255) * 183 + (c and 255) * 19) ushr 8).toByte()
                    }
                }
                cpuTimes[run] = (System.nanoTime() - t0) / 1e6
            }
            cpuTimes.sort()
            val cpuMs = cpuTimes[1]

            // Allocate reusable SSBOs + direct upload staging buffer.
            val inBytes = BENCH_PIX * 4
            val lumaBytes = BENCH_PIX
            val inBuf = ByteBuffer.allocateDirect(inBytes).order(ByteOrder.nativeOrder())
            inBuf.asIntBuffer().put(argb)
            inBuf.position(0)

            GLES31.glGenBuffers(3, ssbos, 0)
            GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, ssbos[0])
            GLES31.glBufferData(GLES31.GL_SHADER_STORAGE_BUFFER, inBytes, inBuf, GLES31.GL_STREAM_DRAW)
            GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, ssbos[1])
            GLES31.glBufferData(GLES31.GL_SHADER_STORAGE_BUFFER, lumaBytes, null, GLES31.GL_STREAM_READ)
            GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, ssbos[2])
            GLES31.glBufferData(GLES31.GL_SHADER_STORAGE_BUFFER, inBytes, null, GLES31.GL_STREAM_READ)

            val gpuGrey = ByteArray(lumaBytes)

            // 2. GLES 3.1 Luma warmup + bit-exactness verification.
            GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 0, ssbos[0])
            GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 1, ssbos[1])
            GLES31.glUseProgram(lumaProg)
            GLES31.glDispatchCompute(16, 16, 1)
            GLES31.glMemoryBarrier(GLES31.GL_BUFFER_UPDATE_BARRIER_BIT)
            GLES31.glFinish()

            var lumaExact = false
            GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, ssbos[1])
            (GLES30.glMapBufferRange(GLES31.GL_SHADER_STORAGE_BUFFER, 0, lumaBytes, GLES30.GL_MAP_READ_BIT) as? ByteBuffer)?.let { m ->
                m.get(gpuGrey)
                GLES30.glUnmapBuffer(GLES31.GL_SHADER_STORAGE_BUFFER)
                lumaExact = gpuGrey.contentEquals(cpuGrey)
            }

            // Timed steady-state Luma pass (upload + compute + readback).
            GLES31.glFinish()
            val t0 = System.nanoTime()
            inBuf.position(0)
            GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, ssbos[0])
            GLES31.glBufferSubData(GLES31.GL_SHADER_STORAGE_BUFFER, 0, inBytes, inBuf)
            GLES31.glFinish()
            val t1 = System.nanoTime()
            GLES31.glUseProgram(lumaProg)
            GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 0, ssbos[0])
            GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 1, ssbos[1])
            GLES31.glDispatchCompute(16, 16, 1)
            GLES31.glMemoryBarrier(GLES31.GL_BUFFER_UPDATE_BARRIER_BIT)
            GLES31.glFinish()
            val t2 = System.nanoTime()
            GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, ssbos[1])
            (GLES30.glMapBufferRange(GLES31.GL_SHADER_STORAGE_BUFFER, 0, lumaBytes, GLES30.GL_MAP_READ_BIT) as? ByteBuffer)?.let { m ->
                m.get(gpuGrey)
                GLES30.glUnmapBuffer(GLES31.GL_SHADER_STORAGE_BUFFER)
            }
            val t3 = System.nanoTime()

            val upMs = (t1 - t0) / 1e6
            val runMs = (t2 - t1) / 1e6
            val rdMs = (t3 - t2) / 1e6
            val lumaTotMs = (t3 - t0) / 1e6

            // 3. GLES 3.1 3x3 bilateral ARGB filter warmup + timed pass (512 KB in -> 512 KB out).
            GLES31.glUseProgram(filtProg)
            GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 0, ssbos[0])
            GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 1, ssbos[2])
            GLES31.glDispatchCompute(64, 16, 1)
            GLES31.glMemoryBarrier(GLES31.GL_BUFFER_UPDATE_BARRIER_BIT)
            GLES31.glFinish()

            val filtOut = IntArray(BENCH_PIX)
            val f0 = System.nanoTime()
            inBuf.position(0)
            GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, ssbos[0])
            GLES31.glBufferSubData(GLES31.GL_SHADER_STORAGE_BUFFER, 0, inBytes, inBuf)
            GLES31.glFinish()
            val f1 = System.nanoTime()
            GLES31.glUseProgram(filtProg)
            GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 0, ssbos[0])
            GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 1, ssbos[2])
            GLES31.glDispatchCompute(64, 16, 1)
            GLES31.glMemoryBarrier(GLES31.GL_BUFFER_UPDATE_BARRIER_BIT)
            GLES31.glFinish()
            val f2 = System.nanoTime()
            GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, ssbos[2])
            (GLES30.glMapBufferRange(GLES31.GL_SHADER_STORAGE_BUFFER, 0, inBytes, GLES30.GL_MAP_READ_BIT) as? ByteBuffer)?.let { m ->
                m.order(ByteOrder.nativeOrder()).asIntBuffer().get(filtOut)
                GLES30.glUnmapBuffer(GLES31.GL_SHADER_STORAGE_BUFFER)
            }
            val f3 = System.nanoTime()

            val fRunMs = (f2 - f1) / 1e6
            val fTotMs = (f3 - f0) / 1e6
            val filtOk = ((filtOut[BENCH_W + 1] ushr 24) == 255) && (GLES31.glGetError() == GLES31.GL_NO_ERROR)
            val cpuTag = if (cpuUsedNative) "NEON" else "CPU"
            val okTag = if (lumaExact && filtOk) "ok" else "mismatch"

            return String.format(
                Locale.US,
                "GLES31 Bench (1024x128): luma=%.1fms(up=%.1f run=%.1f rd=%.1f %s) vs %s=%.2fms | f3x3=%.1fms(run=%.1f)",
                lumaTotMs, upMs, runMs, rdMs, okTag, cpuTag, cpuMs, fTotMs, fRunMs
            )
        } catch (t: Throwable) {
            return "GLES31 Bench: err (${t.message ?: t.javaClass.simpleName})"
        } finally {
            if (ssbos[0] != 0 || ssbos[1] != 0 || ssbos[2] != 0) {
                GLES31.glDeleteBuffers(3, ssbos, 0)
            }
            if (filtProg != 0) GLES31.glDeleteProgram(filtProg)
            if (lumaProg != 0) GLES31.glDeleteProgram(lumaProg)
        }
    }
}
