package app.steady

import android.content.Context
import android.graphics.Matrix
import android.graphics.SurfaceTexture
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLContext
import android.opengl.EGLDisplay
import android.opengl.EGLExt
import android.opengl.EGLSurface
import android.opengl.GLES11Ext
import android.opengl.GLES20
import android.os.Handler
import android.os.HandlerThread
import android.view.Surface
import androidx.camera.core.SurfaceOutput
import androidx.camera.core.SurfaceProcessor
import androidx.camera.core.SurfaceRequest
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Executor
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import android.opengl.Matrix as GlMatrix

// shortcut: fixed strength. ZOOM is the crop that gives shake room to be cancelled; TAU is how slowly the "smooth
// path" follows the real one (bigger = steadier but lags slow pans). Make them a slider when the basics work.
private const val ZOOM = 1.1f
private const val TAU = 0.5

// Turns the gyroscope into: "how far was the phone from its own smooth path at time t?"
class Gyro(context: Context) : SensorEventListener {
    private val sensors = context.getSystemService(SensorManager::class.java)
    private val gyro: Sensor? = sensors.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
    private val thread = HandlerThread("steady-gyro").apply { start() }

    val available: Boolean get() = gyro != null

    private val size = 512
    private val times = LongArray(size)
    private val shakeX = FloatArray(size) // radians about the phone's x axis (tilt) that would cancel the shake
    private val shakeY = FloatArray(size) // radians about the phone's y axis (turn) that would cancel the shake
    private var head = 0
    private var filled = 0
    private var angX = 0.0
    private var angY = 0.0
    private var smoothX = 0.0
    private var smoothY = 0.0
    @Volatile private var last = 0L

    fun start() {
        last = 0L
        // 200 Hz is the most Android allows without a special permission, and plenty for hand shake.
        gyro?.let { sensors.registerListener(this, it, 5000, Handler(thread.looper)) }
    }

    fun stop() = sensors.unregisterListener(this)

    fun release() {
        stop()
        thread.quitSafely()
    }

    override fun onSensorChanged(e: SensorEvent) {
        val t = e.timestamp
        if (last != 0L) {
            val dt = (t - last) * 1e-9
            angX += e.values[0] * dt
            angY += e.values[1] * dt
            val a = 1.0 - exp(-dt / TAU)
            smoothX += a * (angX - smoothX)
            smoothY += a * (angY - smoothY)
            synchronized(this) {
                head = (head + 1) % size
                times[head] = t
                shakeX[head] = (smoothX - angX).toFloat()
                shakeY[head] = (smoothY - angY).toFloat()
                filled = min(filled + 1, size)
            }
        }
        last = t
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}

    @Synchronized
    fun newest(): Long = if (filled == 0) 0L else times[head]

    // Fills out[0] (about x) and out[1] (about y) with the shake at time t (ns, same clock as sensor events).
    @Synchronized
    fun shakeAt(t: Long, out: FloatArray) {
        if (filled == 0) {
            out[0] = 0f
            out[1] = 0f
            return
        }
        var i = head
        var steps = 0
        while (times[i] > t && steps < filled - 1) {
            i = (i - 1 + size) % size
            steps++
        }
        out[0] = shakeX[i]
        out[1] = shakeY[i]
    }
}

private class Out(
    val output: SurfaceOutput,
    val eglSurface: EGLSurface,
    val width: Int,
    val height: Int,
    val vectors: Matrix,
    val scale: Float // output pixels per sensor pixel, shown on screen so a wrong mapping is visible
)

// Receives camera frames, shifts each one against the shake the gyroscope measured, and draws the result into the
// single output CameraX shares between the preview and the recording, so both show the same stabilized picture.
class StabilizerProcessor(
    private val gyro: Gyro,
    private val focalPx: Float,         // lens focal length in sensor pixels
    private val sensorOrientation: Int, // degrees the raw sensor image is turned from the phone's upright
    private val clockOffsetNs: Long,    // camera clock -> sensor clock
    private val onMetrics: (String) -> Unit
) : SurfaceProcessor {
    // Set from the UI thread to A/B test and to find the right signs on a real phone.
    @Volatile var enabled = true
    @Volatile var signH = 1f
    @Volatile var signV = 1f

    private val thread = HandlerThread("steady-gl").apply { start() }
    private val handler = Handler(thread.looper)
    val executor = Executor { handler.post(it) }

    private var display: EGLDisplay = EGL14.EGL_NO_DISPLAY
    private var context: EGLContext = EGL14.EGL_NO_CONTEXT
    private var config: EGLConfig? = null
    private var pbuffer: EGLSurface = EGL14.EGL_NO_SURFACE
    private var texId = 0
    private var program = 0
    private var aPos = 0
    private var aTex = 0
    private var uMat = 0
    private var current: SurfaceTexture? = null
    private val outs = ArrayList<Out>()

    private val quad = ByteBuffer.allocateDirect(16 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer().apply {
        put(floatArrayOf(-1f, -1f, 0f, 0f, 1f, -1f, 1f, 0f, -1f, 1f, 0f, 1f, 1f, 1f, 1f, 1f))
        position(0)
    }
    private val texMatrix = FloatArray(16)
    private val outMatrix = FloatArray(16)
    private val shiftMatrix = FloatArray(16)
    private val finalMatrix = FloatArray(16)
    private val shake = FloatArray(2)
    private val vec = FloatArray(2)
    private var frames = 0
    private var windowStartNs = 0L

    override fun onInputSurface(request: SurfaceRequest) {
        try {
            ensureGl()
            val st = SurfaceTexture(texId)
            st.setDefaultBufferSize(request.resolution.width, request.resolution.height)
            val surface = Surface(st)
            request.provideSurface(surface, executor) {
                st.setOnFrameAvailableListener(null)
                st.release()
                surface.release()
                if (current === st) current = null
            }
            st.setOnFrameAvailableListener({ draw(st) }, handler)
            current = st
        } catch (e: Exception) {
            request.willNotProvideSurface()
            onMetrics("Stabilizer error: ${e.message}")
        }
    }

    override fun onOutputSurface(surfaceOutput: SurfaceOutput) {
        try {
            ensureGl()
            val surface = surfaceOutput.getSurface(executor) { removeOutput(surfaceOutput) }
            val eglSurface = EGL14.eglCreateWindowSurface(display, config, surface, intArrayOf(EGL14.EGL_NONE), 0)
            check(eglSurface != EGL14.EGL_NO_SURFACE) { "eglCreateWindowSurface failed" }
            val size = surfaceOutput.getSize()
            // Maps a shift measured in the phone's upright picture to a shift in this output's pixels.
            val vectors = Matrix(surfaceOutput.getSensorToBufferTransform()).apply { preRotate(-sensorOrientation.toFloat()) }
            val unit = floatArrayOf(1f, 0f)
            vectors.mapVectors(unit)
            outs.add(Out(surfaceOutput, eglSurface, size.width, size.height, vectors, hypot(unit[0], unit[1])))
        } catch (e: Exception) {
            surfaceOutput.close()
            onMetrics("Stabilizer error: ${e.message}")
        }
    }

    private fun removeOutput(surfaceOutput: SurfaceOutput) {
        outs.firstOrNull { it.output === surfaceOutput }?.let {
            outs.remove(it)
            EGL14.eglMakeCurrent(display, pbuffer, pbuffer, context)
            EGL14.eglDestroySurface(display, it.eglSurface)
        }
        surfaceOutput.close()
    }

    private fun draw(st: SurfaceTexture) {
        try {
            st.updateTexImage()
            st.getTransformMatrix(texMatrix)
            val frameNs = st.timestamp
            val sensorNs = frameNs + clockOffsetNs
            gyro.shakeAt(sensorNs, shake)
            for (o in outs) {
                o.output.updateTransformMatrix(outMatrix, texMatrix)
                var zoom = 1f
                var shiftS = 0f
                var shiftT = 0f
                if (enabled) {
                    zoom = ZOOM
                    // Phone shake (radians) -> how far the picture must slide (pixels: right, down) -> output texture units.
                    vec[0] = focalPx * shake[1] * signH
                    vec[1] = focalPx * shake[0] * signV
                    o.vectors.mapVectors(vec)
                    val limit = (ZOOM - 1f) / 2f // beyond this the edge of the camera picture would show
                    shiftS = max(-limit, min(limit, vec[0] / o.width))
                    shiftT = max(-limit, min(limit, -vec[1] / o.height))
                }
                GlMatrix.setIdentityM(shiftMatrix, 0)
                shiftMatrix[0] = 1f / zoom
                shiftMatrix[5] = 1f / zoom
                shiftMatrix[12] = 0.5f - 0.5f / zoom - shiftS / zoom
                shiftMatrix[13] = 0.5f - 0.5f / zoom - shiftT / zoom
                GlMatrix.multiplyMM(finalMatrix, 0, outMatrix, 0, shiftMatrix, 0)
                drawQuad(o, frameNs)
            }
            countFrame(sensorNs)
        } catch (e: Exception) {
            onMetrics("Stabilizer error: ${e.message}")
        }
    }

    private fun drawQuad(o: Out, frameNs: Long) {
        EGL14.eglMakeCurrent(display, o.eglSurface, o.eglSurface, context)
        GLES20.glViewport(0, 0, o.width, o.height)
        GLES20.glUseProgram(program)
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, texId)
        quad.position(0)
        GLES20.glVertexAttribPointer(aPos, 2, GLES20.GL_FLOAT, false, 16, quad)
        GLES20.glEnableVertexAttribArray(aPos)
        quad.position(2)
        GLES20.glVertexAttribPointer(aTex, 2, GLES20.GL_FLOAT, false, 16, quad)
        GLES20.glEnableVertexAttribArray(aTex)
        GLES20.glUniformMatrix4fv(uMat, 1, false, finalMatrix, 0)
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
        EGLExt.eglPresentationTimeANDROID(display, o.eglSurface, frameNs)
        EGL14.eglSwapBuffers(display, o.eglSurface)
    }

    // Measured, not guessed: frames per second through this stage, and how far behind the camera frame the newest
    // gyroscope reading is. A "lag" of seconds or negative numbers means the two clocks do not line up.
    private fun countFrame(sensorNs: Long) {
        frames++
        val now = System.nanoTime()
        if (windowStartNs == 0L) windowStartNs = now
        if (now - windowStartNs >= 1_000_000_000L) {
            val fps = frames * 1e9 / (now - windowStartNs)
            val lagMs = (gyro.newest() - sensorNs) / 1e6
            onMetrics("Steady stage: %.0f fps, gyro lag %.0f ms, map x%.2f".format(fps, lagMs, outs.firstOrNull()?.scale ?: 0f))
            frames = 0
            windowStartNs = now
        }
    }

    private fun ensureGl() {
        if (display != EGL14.EGL_NO_DISPLAY) return
        display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
        val version = IntArray(2)
        check(EGL14.eglInitialize(display, version, 0, version, 1)) { "eglInitialize failed" }
        val attribs = intArrayOf(
            EGL14.EGL_RED_SIZE, 8, EGL14.EGL_GREEN_SIZE, 8, EGL14.EGL_BLUE_SIZE, 8, EGL14.EGL_ALPHA_SIZE, 8,
            EGL14.EGL_RENDERABLE_TYPE, EGL14.EGL_OPENGL_ES2_BIT,
            EGLExt.EGL_RECORDABLE_ANDROID, EGL14.EGL_TRUE, // video encoders need this kind of surface
            EGL14.EGL_SURFACE_TYPE, EGL14.EGL_WINDOW_BIT or EGL14.EGL_PBUFFER_BIT,
            EGL14.EGL_NONE
        )
        val configs = arrayOfNulls<EGLConfig>(1)
        val count = IntArray(1)
        check(EGL14.eglChooseConfig(display, attribs, 0, configs, 0, 1, count, 0) && count[0] > 0) { "no EGL config" }
        config = configs[0]
        context = EGL14.eglCreateContext(
            display, config, EGL14.EGL_NO_CONTEXT, intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 2, EGL14.EGL_NONE), 0
        )
        pbuffer = EGL14.eglCreatePbufferSurface(
            display, config, intArrayOf(EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE), 0
        )
        check(EGL14.eglMakeCurrent(display, pbuffer, pbuffer, context)) { "eglMakeCurrent failed" }

        val tex = IntArray(1)
        GLES20.glGenTextures(1, tex, 0)
        texId = tex[0]
        val target = GLES11Ext.GL_TEXTURE_EXTERNAL_OES
        GLES20.glBindTexture(target, texId)
        GLES20.glTexParameteri(target, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(target, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(target, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(target, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)

        program = GLES20.glCreateProgram()
        GLES20.glAttachShader(program, compile(GLES20.GL_VERTEX_SHADER, VERTEX))
        GLES20.glAttachShader(program, compile(GLES20.GL_FRAGMENT_SHADER, FRAGMENT))
        GLES20.glLinkProgram(program)
        val linked = IntArray(1)
        GLES20.glGetProgramiv(program, GLES20.GL_LINK_STATUS, linked, 0)
        check(linked[0] != 0) { "shader link: " + GLES20.glGetProgramInfoLog(program) }
        aPos = GLES20.glGetAttribLocation(program, "aPos")
        aTex = GLES20.glGetAttribLocation(program, "aTex")
        uMat = GLES20.glGetUniformLocation(program, "uMat")
    }

    private fun compile(type: Int, source: String): Int {
        val shader = GLES20.glCreateShader(type)
        GLES20.glShaderSource(shader, source)
        GLES20.glCompileShader(shader)
        val ok = IntArray(1)
        GLES20.glGetShaderiv(shader, GLES20.GL_COMPILE_STATUS, ok, 0)
        check(ok[0] != 0) { "shader compile: " + GLES20.glGetShaderInfoLog(shader) }
        return shader
    }

    fun release() {
        handler.post {
            if (display != EGL14.EGL_NO_DISPLAY) {
                EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
                outs.forEach { EGL14.eglDestroySurface(display, it.eglSurface) }
                outs.clear()
                EGL14.eglDestroySurface(display, pbuffer)
                EGL14.eglDestroyContext(display, context)
                EGL14.eglTerminate(display)
                display = EGL14.EGL_NO_DISPLAY
            }
            thread.quitSafely()
        }
    }

    private companion object {
        const val VERTEX = """
attribute vec4 aPos;
attribute vec4 aTex;
uniform mat4 uMat;
varying vec2 vTex;
void main() {
    gl_Position = aPos;
    vTex = (uMat * aTex).xy;
}
"""
        const val FRAGMENT = """
#extension GL_OES_EGL_image_external : require
precision mediump float;
varying vec2 vTex;
uniform samplerExternalOES uTexture;
void main() {
    gl_FragColor = texture2D(uTexture, vTex);
}
"""
    }
}
