package app.steady

import android.content.Context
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
import android.opengl.GLES30
import android.opengl.GLES31
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.view.Surface
import androidx.camera.core.SurfaceOutput
import androidx.camera.core.SurfaceProcessor
import androidx.camera.core.SurfaceRequest
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Executor
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sign
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tanh
import android.opengl.Matrix as GlMatrix

// Adaptive steady-path time constants: very smooth near center, accelerating smoothly near crop margins
// with a zero-overshoot pan-velocity follower and tanh soft-knee wall so fast pans never slam the border.
private const val TAU_CENTER = 1.05
private const val TAU_ROLL = 0.95
private const val TAU_VEL_S = 0.45
private const val TAU_VEL_T = 0.55
private const val SOFT_KNEE_XY = 0.72f
private const val SOFT_KNEE_ROLL = 0.80f
private const val ACCEL_STILL_MS2 = 0.045f // m/s^2 change from gravity that wakes stabilization (catches handheld tremor, sleeps on desk/tripod)
private const val ACCEL_SHOCK_MS2 = 3.2f   // footstep impact threshold that damps blurry roll spikes
private const val STILL_HOLD_NS = 600_000_000L // 600 ms of physical stillness before gating vision (prevents handheld false-still)

private class Out(val output: SurfaceOutput, val eglSurface: EGLSurface, val width: Int, val height: Int)

// Receives camera frames, slides each one against the shake measured in the picture itself, and draws the result into
// the single output CameraX shares between the preview and the recording, so both show the same steadied picture.
class StabilizerProcessor(context: Context, private val onMetrics: (String) -> Unit) : SurfaceProcessor {
    // Set from the UI thread: switches the stabilizer on and off so you can compare.
    @Volatile
    var enabled = true
        set(value) {
            field = value
            resetPending = true
        }
    // Set from the UI thread: how much the picture is enlarged, which is the room shake can be cancelled in (1.1 = 10%).
    @Volatile var zoom = 1.1f
    @Volatile var look = Look.NONE
    @Volatile var enhance = Enhance.OFF
    @Volatile var framesDrawn = 0
    @Volatile private var resetPending = true
    @Volatile private var released = false

    private val thread = HandlerThread("steady-gl").apply { start() }
    private val handler = Handler(thread.looper)
    val executor = Executor { handler.post(it) }

    // Physical stillness gate using the phone's accelerometer (available even without a gyroscope/OIS).
    // Runs on the GL handler so all state stays single-threaded; falls back to vision-only if no sensor delivers events.
    // shortcut: pure horizontal yaw around exact gravity on a smooth tripod head won't wake this gate (usually desirable).
    private val sensors = context.applicationContext.getSystemService(SensorManager::class.java)
    private val accel = sensors?.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
    private var hasAccelEvent = false
    private var lastMotionNs = SystemClock.elapsedRealtimeNanos()
    private var gx = 0f
    private var gy = 0f
    private var gz = 0f
    private var hasG = false
    private var isStill = false
    private var peakShockMs2 = 0f
    private val accelListener = object : SensorEventListener {
        override fun onSensorChanged(e: SensorEvent) {
            val x = e.values[0]
            val y = e.values[1]
            val z = e.values[2]
            hasAccelEvent = true
            if (!hasG) {
                gx = x; gy = y; gz = z; hasG = true
                lastMotionNs = SystemClock.elapsedRealtimeNanos()
                return
            }
            val dx = x - gx
            val dy = y - gy
            val dz = z - gz
            gx += 0.1f * dx
            gy += 0.1f * dy
            gz += 0.1f * dz
            val d2 = dx * dx + dy * dy + dz * dz
            // Vector diff catches both linear shake and ~1 deg tilt (g*sin(1 deg) ~ 0.17 m/s^2).
            if (d2 > ACCEL_STILL_MS2 * ACCEL_STILL_MS2) {
                lastMotionNs = SystemClock.elapsedRealtimeNanos()
                val mag = sqrt(d2)
                if (mag > peakShockMs2) peakShockMs2 = mag
            }
        }
        override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}
    }

    init {
        accel?.let { sensor ->
            handler.post {
                sensors?.registerListener(accelListener, sensor, SensorManager.SENSOR_DELAY_GAME, handler)
            }
        }
    }

    private var display: EGLDisplay = EGL14.EGL_NO_DISPLAY
    private var context: EGLContext = EGL14.EGL_NO_CONTEXT
    private var config: EGLConfig? = null
    private var pbuffer: EGLSurface = EGL14.EGL_NO_SURFACE
    private var texId = 0
    private var mainProgram = 0
    private var mainPos = 0
    private var mainTex = 0
    private var mainMat = 0
    private var mainLook = 0
    private var mainEnhOn = -1
    private var mainStepX = -1
    private var mainStepY = -1
    private var mainEnhA = -1
    private var mainEnhB = -1
    private var fastEnhance = false
    private var greyProgram = 0
    private var greyPos = 0
    private var greyTex = 0
    private var greyMat = 0
    private var greyStep = 0
    private var current: SurfaceTexture? = null
    private val outs = ArrayList<Out>()

    // OpenGL ES 3.1+ compute shader state for on-GPU tile profile summation (replaces full RGBA glReadPixels).
    private var computeReady = false
    private var computeVerified = false
    private var computeStatus = "cpu(init)"
    private var profileProgram = 0
    private var profileWLoc = -1
    private var profileHLoc = -1
    private var profileGxLoc = -1
    private var profileGyLoc = -1
    private var profileTwLoc = -1
    private var profileThLoc = -1
    private var profileSsbo = 0
    private var colSumBuf = IntArray(0)
    private var rowSumBuf = IntArray(0)
    private var verifyColBuf = IntArray(0)
    private var verifyRowBuf = IntArray(0)

    // The tiny grey copy of each frame that the movement is measured on.
    private var fbo = 0
    private var analysisTex = 0
    private var smallW = 0
    private var smallH = 0
    private var estimator: ShiftEstimator? = null
    private lateinit var readBuf: ByteBuffer

    private val quad = ByteBuffer.allocateDirect(16 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer().apply {
        put(floatArrayOf(-1f, -1f, 0f, 0f, 1f, -1f, 1f, 0f, -1f, 1f, 0f, 1f, 1f, 1f, 1f, 1f))
        position(0)
    }
    private val texMatrix = FloatArray(16)
    private val outMatrix = FloatArray(16)
    private val shiftMatrix = FloatArray(16)
    private val finalMatrix = FloatArray(16)
    private val motion = FloatArray(4) // dx, dy, roll(rad), confidence[0..1]
    private var fixS = 0f // how far the picture is currently slid, as a fraction of its width
    private var fixT = 0f // ... and of its height (up is positive)
    private var fixR = 0f // how far it is currently turned, in radians (anticlockwise is positive)
    private var velS = 0f // low-passed horizontal pan velocity (fraction of width per frame)
    private var velT = 0f // low-passed vertical pan velocity (fraction of height per frame)
    private var lastFrameNs = 0L
    private var frames = 0
    private var windowStartNs = 0L

    override fun onInputSurface(request: SurfaceRequest) {
        if (released) {
            request.willNotProvideSurface()
            return
        }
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
            if (!released) onMetrics("Stabilizer error: ${e.message}")
        }
    }

    override fun onOutputSurface(surfaceOutput: SurfaceOutput) {
        if (released) {
            surfaceOutput.close()
            return
        }
        try {
            ensureGl()
            val surface = surfaceOutput.getSurface(executor) { removeOutput(surfaceOutput) }
            val eglSurface = EGL14.eglCreateWindowSurface(display, config, surface, intArrayOf(EGL14.EGL_NONE), 0)
            check(eglSurface != EGL14.EGL_NO_SURFACE) { "eglCreateWindowSurface failed" }
            val size = surfaceOutput.getSize()
            if (estimator == null) createAnalysis(size.width, size.height)
            outs.add(Out(surfaceOutput, eglSurface, size.width, size.height))
        } catch (e: Exception) {
            surfaceOutput.close()
            if (!released) onMetrics("Stabilizer error: ${e.message}")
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
        if (released || display == EGL14.EGL_NO_DISPLAY || current !== st) return
        try {
            // Rebind our pbuffer before updateTexImage so a torn-down output surface never breaks the EGL context.
            if (!EGL14.eglMakeCurrent(display, pbuffer, pbuffer, context)) return
            st.updateTexImage()
            st.getTransformMatrix(texMatrix)
            val frameNs = st.timestamp
            if (resetPending) {
                resetPending = false
                fixS = 0f
                fixT = 0f
                fixR = 0f
                velS = 0f
                velT = 0f
                peakShockMs2 = 0f
                lastFrameNs = 0L
                estimator?.reset()
            }
            val z = if (enabled) zoom else 1f // read once, so the measurement and the picture agree
            var measured = false
            for (o in outs) {
                o.output.updateTransformMatrix(outMatrix, texMatrix)
                if (!measured) {
                    measured = true
                    if (enabled) follow(o, frameNs, z)
                }
                val s = if (enabled) fixS else 0f
                val t = if (enabled) fixT else 0f
                val r = if (enabled) fixR else 0f
                // Texture coordinates run opposite to the picture, so this zooms and turns about the centre and slides
                // by (s, t). The turn uses the picture's real proportions, so it is a true rotation, not a skew.
                val aspect = o.width.toFloat() / o.height
                val c = cos(r) / z
                val sn = sin(r) / z
                GlMatrix.setIdentityM(shiftMatrix, 0)
                shiftMatrix[0] = c
                shiftMatrix[1] = -sn * aspect
                shiftMatrix[4] = sn / aspect
                shiftMatrix[5] = c
                shiftMatrix[12] = 0.5f - 0.5f * (c + sn / aspect) - s / z
                shiftMatrix[13] = 0.5f - 0.5f * (c - sn * aspect) - t / z
                GlMatrix.multiplyMM(finalMatrix, 0, outMatrix, 0, shiftMatrix, 0)
                drawQuad(o, frameNs)
            }
            if (outs.isNotEmpty()) framesDrawn++ // frames with nowhere to go do not count as a working stabilizer
            countFrame()
        } catch (e: Exception) {
            if (!released) onMetrics("Stabilizer error: ${e.message}")
        }
    }

    // Dispatches the GLES 3.1 compute shader to sum tile columns & rows on-GPU (~5.6 KB readback vs ~170 KB RGBA).
    private fun readProfilesGpu(est: ShiftEstimator): Boolean {
        val colCount = colSumBuf.size
        val rowCount = rowSumBuf.size
        val total = colCount + rowCount
        if (profileSsbo == 0 || total <= 0) return false
        GLES31.glMemoryBarrier(GLES31.GL_TEXTURE_FETCH_BARRIER_BIT)
        GLES20.glUseProgram(profileProgram)
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, analysisTex)
        GLES20.glUniform1i(profileWLoc, smallW)
        GLES20.glUniform1i(profileHLoc, smallH)
        GLES20.glUniform1i(profileGxLoc, est.gx)
        GLES20.glUniform1i(profileGyLoc, est.gy)
        GLES20.glUniform1i(profileTwLoc, est.tw)
        GLES20.glUniform1i(profileThLoc, est.th)
        GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 0, profileSsbo)
        GLES31.glDispatchCompute((total + 63) / 64, 1, 1)
        GLES31.glMemoryBarrier(GLES31.GL_BUFFER_UPDATE_BARRIER_BIT)
        GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, profileSsbo)
        val mapped = GLES30.glMapBufferRange(
            GLES31.GL_SHADER_STORAGE_BUFFER, 0, total * 4, GLES30.GL_MAP_READ_BIT
        ) as? ByteBuffer
        val ok = if (mapped != null) {
            val ints = mapped.order(ByteOrder.nativeOrder()).asIntBuffer()
            ints.get(colSumBuf, 0, colCount)
            ints.get(rowSumBuf, 0, rowCount)
            GLES30.glUnmapBuffer(GLES31.GL_SHADER_STORAGE_BUFFER)
            true
        } else {
            false
        }
        GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, 0)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, 0)
        return ok
    }

    // One-time parity check on the first non-black frame: confirms GPU profile sums match CPU glReadPixels.
    private fun verifyComputeOnce(est: ShiftEstimator): Boolean {
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fbo)
        readBuf.clear()
        GLES20.glReadPixels(0, 0, smallW, smallH, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, readBuf)
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)
        est.computeSums(readBuf, verifyColBuf, verifyRowBuf)
        var maxDiff = 0
        var maxVal = 0
        for (i in colSumBuf.indices) {
            val d = abs(colSumBuf[i] - verifyColBuf[i])
            if (d > maxDiff) maxDiff = d
            if (verifyColBuf[i] > maxVal) maxVal = verifyColBuf[i]
        }
        for (i in rowSumBuf.indices) {
            val d = abs(rowSumBuf[i] - verifyRowBuf[i])
            if (d > maxDiff) maxDiff = d
            if (verifyRowBuf[i] > maxVal) maxVal = verifyRowBuf[i]
        }
        if (maxDiff > 2) {
            computeReady = false
            computeStatus = "cpu(mismatch:$maxDiff)"
            return false
        }
        if (maxVal > 0) {
            computeVerified = true
            computeStatus = "gpu(ok)"
        }
        return true
    }

    // Measures how far the picture jumped since the last frame, and slides it back by most of that jump. The slide
    // then relaxes towards zero, so slow, deliberate movement still gets through and only quick shake is cancelled.
    private fun follow(o: Out, frameNs: Long, z: Float) {
        if (estimator == null) return
        // Measure on our own 1x1 surface, never on an output's, which may already be gone.
        EGL14.eglMakeCurrent(display, pbuffer, pbuffer, context)
        // Turning the phone changes the picture's shape (portrait <-> landscape): measure afresh in the new shape.
        if ((o.width >= o.height) != (smallW >= smallH)) createAnalysis(o.width, o.height)
        val est = estimator ?: return
        val still = hasAccelEvent && (SystemClock.elapsedRealtimeNanos() - lastMotionNs) > STILL_HOLD_NS
        isStill = still
        if (still) {
            motion[0] = 0f
            motion[1] = 0f
            motion[2] = 0f
            motion[3] = 1f
            velS = 0f
            velT = 0f
            est.reset()
        } else {
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fbo)
            GLES20.glViewport(0, 0, smallW, smallH)
            GLES20.glUseProgram(greyProgram)
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
            GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, texId)
            bindQuad(greyPos, greyTex)
            GLES20.glUniformMatrix4fv(greyMat, 1, false, outMatrix, 0)
            GLES20.glUniform2f(greyStep, 1f / (4 * smallW), 1f / (4 * smallH))
            GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)

            if (computeReady && profileSsbo != 0) {
                GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)
                if (readProfilesGpu(est)) {
                    if (!computeVerified && !verifyComputeOnce(est)) {
                        est.estimateFromSums(verifyColBuf, verifyRowBuf, motion)
                    } else {
                        est.estimateFromSums(colSumBuf, rowSumBuf, motion)
                    }
                } else {
                    computeReady = false
                    computeStatus = "cpu(mapfail)"
                    GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fbo)
                    readBuf.clear()
                    GLES20.glReadPixels(0, 0, smallW, smallH, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, readBuf)
                    GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)
                    est.estimate(readBuf, motion)
                }
            } else {
                readBuf.clear()
                GLES20.glReadPixels(0, 0, smallW, smallH, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, readBuf)
                GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)
                est.estimate(readBuf, motion)
            }
        }

        val dt = if (lastFrameNs == 0L) 0.033 else ((frameNs - lastFrameNs) * 1e-9).coerceIn(0.001, 0.2)
        lastFrameNs = frameNs
        val conf = motion[3].coerceIn(0f, 1f)
        val shock = peakShockMs2
        peakShockMs2 *= 0.45f

        // Confidence gate damps blurry/ambiguous outlier frames instead of snapping the crop window.
        val trust = ((conf - 0.15f) / 0.35f).coerceIn(0f, 1f)
        val shockDampR = if (shock > ACCEL_SHOCK_MS2) (1f - ((shock - ACCEL_SHOCK_MS2) / 5f).coerceIn(0f, 0.75f)) else 1f
        val trustR = ((conf - 0.30f) / 0.35f).coerceIn(0f, 1f) * shockDampR

        // Roll may use up to half the crop room; turning costs the most room along the picture's long side.
        val rollLimit = max(0f, (z - 1f) / 2f * min(smallW, smallH) / max(smallW, smallH))
        val occR = if (rollLimit > 1e-5f) abs(fixR) / rollLimit else 0f
        val tauR = TAU_ROLL / (1.0 + 1.2 * occR * occR * occR)
        val keepR = exp(-dt / tauR).toFloat()
        fixR = softClamp(keepR * (fixR - motion[2] * trustR), rollLimit, SOFT_KNEE_ROLL)

        // What is left for sliding; beyond this the edge of the camera picture would show.
        val c = cos(fixR)
        val sn = abs(sin(fixR))
        val limitS = max(0f, (z - c - sn * smallH / smallW) / 2f)
        val limitT = max(0f, (z - c - sn * smallW / smallH) / 2f)

        val effS = (z * motion[0] / smallW) * trust
        val effT = (z * motion[1] / smallH) * trust

        // Zero-overshoot pan-intent velocity tracker: oscillatory hand tremor averages to ~0 (100% cancelled),
        // while sustained directional pans ramp panFollow smoothly so crop stays centered with zero stop bounce.
        val aVelS = (1.0 - exp(-dt / TAU_VEL_S)).toFloat()
        val aVelT = (1.0 - exp(-dt / TAU_VEL_T)).toFloat()
        velS += aVelS * (effS - velS)
        velT += aVelT * (effT - velT)

        val panGainS = 0.85f * smoothstep(0.0025f, 0.0075f, abs(velS))
        val panGainT = 0.80f * smoothstep(0.0020f, 0.0065f, abs(velT))
        val panFollowS = if (effS * velS > 0f) sign(effS) * min(abs(effS), panGainS * abs(velS)) else 0f
        val panFollowT = if (effT * velT > 0f) sign(effT) * min(abs(effT), panGainT * abs(velT)) else 0f

        val occS = if (limitS > 1e-5f) abs(fixS) / limitS else 0f
        val occT = if (limitT > 1e-5f) abs(fixT) / limitT else 0f
        val tauS = TAU_CENTER / (1.0 + 3.0 * occS * occS * occS)
        val tauT = TAU_CENTER / (1.0 + 3.0 * occT * occT * occT)
        val keepS = exp(-dt / tauS).toFloat()
        val keepT = exp(-dt / tauT).toFloat()

        fixS = softClamp(keepS * fixS - (effS - panFollowS), limitS, SOFT_KNEE_XY)
        fixT = softClamp(keepT * fixT - (effT - panFollowT), limitT, SOFT_KNEE_XY)
    }

    private fun smoothstep(e0: Float, e1: Float, x: Float): Float {
        val u = ((x - e0) / (e1 - e0)).coerceIn(0f, 1f)
        return u * u * (3f - 2f * u)
    }

    private fun softClamp(v: Float, limit: Float, kneeFrac: Float): Float {
        if (limit <= 1e-6f) return 0f
        val knee = kneeFrac * limit
        val av = abs(v)
        if (av <= knee) return v
        val room = limit - knee
        return sign(v) * (knee + room * tanh(((av - knee) / room).toDouble()).toFloat())
    }

    private fun bindQuad(pos: Int, tex: Int) {
        quad.position(0)
        GLES20.glVertexAttribPointer(pos, 2, GLES20.GL_FLOAT, false, 16, quad)
        GLES20.glEnableVertexAttribArray(pos)
        quad.position(2)
        GLES20.glVertexAttribPointer(tex, 2, GLES20.GL_FLOAT, false, 16, quad)
        GLES20.glEnableVertexAttribArray(tex)
    }

    private fun drawQuad(o: Out, frameNs: Long) {
        EGL14.eglMakeCurrent(display, o.eglSurface, o.eglSurface, context)
        GLES20.glViewport(0, 0, o.width, o.height)
        GLES20.glUseProgram(mainProgram)
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, texId)
        bindQuad(mainPos, mainTex)
        GLES20.glUniformMatrix4fv(mainMat, 1, false, finalMatrix, 0)
        GLES20.glUniform1i(mainLook, look.ordinal)
        val enh = enhance
        if (enh == Enhance.OFF) {
            GLES20.glUniform1i(mainEnhOn, 0)
        } else {
            val invW = 1f / max(1, o.width)
            val invH = 1f / max(1, o.height)
            val sigma = 0.015f + 0.085f * enh.denoise
            val inv = 0.5f / (sigma * sigma)
            val mixStrength = min(1f, enh.denoise * 2f)
            val coreLevel = enh.core * sigma
            GLES20.glUniform1i(mainEnhOn, 1)
            GLES20.glUniform2f(mainStepX, finalMatrix[0] * invW, finalMatrix[1] * invW)
            GLES20.glUniform2f(mainStepY, finalMatrix[4] * invH, finalMatrix[5] * invH)
            GLES20.glUniform4f(mainEnhA, enh.sharpen, coreLevel, enh.contrast, enh.saturation)
            GLES20.glUniform4f(mainEnhB, inv, mixStrength, 0f, 0f)
        }
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
        EGLExt.eglPresentationTimeANDROID(display, o.eglSurface, frameNs)
        EGL14.eglSwapBuffers(display, o.eglSurface)
    }

    // Measured, not guessed: frames per second through this stage, the latest measured shake (in measurement
    // pixels) and how far the picture is slid to cancel it. All zeros while the phone is still.
    private fun countFrame() {
        frames++
        val now = System.nanoTime()
        if (windowStartNs == 0L) windowStartNs = now
        if (now - windowStartNs >= 1_000_000_000L) {
            val fps = frames * 1e9 / (now - windowStartNs)
            val enhTag = if (enhance == Enhance.OFF) enhance.label else "${enhance.label}(${if (fastEnhance) "5t" else "9t"})"
            if (!released) onMetrics(
                "Steady stage: %.0f fps%s | shake %+.1f,%+.1f (c=%.2f) | slide %+.1f%%,%+.1f%% | roll %+.2f° | compute=%s | enh=%s"
                    .format(
                        fps,
                        if (enabled && isStill) " [STILL]" else "",
                        motion[0],
                        motion[1],
                        motion[3],
                        fixS * 100,
                        fixT * 100,
                        Math.toDegrees(fixR.toDouble()),
                        computeStatus,
                        enhTag
                    )
            )
            frames = 0
            windowStartNs = now
        }
    }

    private fun createAnalysis(outW: Int, outH: Int) {
        if (fbo != 0) { // a rebuild after the phone was turned: drop the old buffer
            GLES20.glDeleteFramebuffers(1, intArrayOf(fbo), 0)
            GLES20.glDeleteTextures(1, intArrayOf(analysisTex), 0)
            fbo = 0
            analysisTex = 0
        }
        if (profileSsbo != 0) {
            GLES20.glDeleteBuffers(1, intArrayOf(profileSsbo), 0)
            profileSsbo = 0
        }
        fixS = 0f
        fixT = 0f
        fixR = 0f
        velS = 0f
        velT = 0f
        peakShockMs2 = 0f
        lastFrameNs = 0L
        val longSide = max(outW, outH).toFloat()
        smallW = max(16, (outW * SMALL / longSide).roundToInt())
        smallH = max(16, (outH * SMALL / longSide).roundToInt())
        val ids = IntArray(1)
        GLES20.glGenTextures(1, ids, 0)
        val tex = ids[0]
        analysisTex = tex
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, tex)
        GLES20.glTexImage2D(
            GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, smallW, smallH, 0, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, null
        )
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_NEAREST)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_NEAREST)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glGenFramebuffers(1, ids, 0)
        fbo = ids[0]
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fbo)
        GLES20.glFramebufferTexture2D(
            GLES20.GL_FRAMEBUFFER, GLES20.GL_COLOR_ATTACHMENT0, GLES20.GL_TEXTURE_2D, tex, 0
        )
        val complete = GLES20.glCheckFramebufferStatus(GLES20.GL_FRAMEBUFFER) == GLES20.GL_FRAMEBUFFER_COMPLETE
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)
        check(complete) { "measurement buffer is incomplete" }
        readBuf = ByteBuffer.allocateDirect(smallW * smallH * 4)
        val est = ShiftEstimator(smallW, smallH)
        estimator = est
        colSumBuf = IntArray(est.gy * smallW)
        rowSumBuf = IntArray(est.gx * smallH)
        verifyColBuf = IntArray(est.gy * smallW)
        verifyRowBuf = IntArray(est.gx * smallH)
        computeVerified = false
        if (computeReady) {
            val totalBytes = (colSumBuf.size + rowSumBuf.size) * 4
            GLES20.glGenBuffers(1, ids, 0)
            profileSsbo = ids[0]
            GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, profileSsbo)
            GLES31.glBufferData(GLES31.GL_SHADER_STORAGE_BUFFER, totalBytes, null, GLES30.GL_DYNAMIC_READ)
            GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, 0)
            computeStatus = "gpu(init)"
        }
    }

    private fun tryInitEs3Context(): Boolean {
        val es3Attribs = intArrayOf(
            EGL14.EGL_RED_SIZE, 8, EGL14.EGL_GREEN_SIZE, 8, EGL14.EGL_BLUE_SIZE, 8, EGL14.EGL_ALPHA_SIZE, 8,
            EGL14.EGL_RENDERABLE_TYPE, EGLExt.EGL_OPENGL_ES3_BIT_KHR,
            EGLExt.EGL_RECORDABLE_ANDROID, EGL14.EGL_TRUE, // video encoders need this kind of surface
            EGL14.EGL_SURFACE_TYPE, EGL14.EGL_WINDOW_BIT or EGL14.EGL_PBUFFER_BIT,
            EGL14.EGL_NONE
        )
        val configs = arrayOfNulls<EGLConfig>(1)
        val count = IntArray(1)
        if (!EGL14.eglChooseConfig(display, es3Attribs, 0, configs, 0, 1, count, 0) || count[0] <= 0) {
            return false
        }
        val cfg = configs[0] ?: return false
        val ctx = EGL14.eglCreateContext(
            display, cfg, EGL14.EGL_NO_CONTEXT, intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, EGL14.EGL_NONE), 0
        )
        if (ctx == EGL14.EGL_NO_CONTEXT) return false
        val pb = EGL14.eglCreatePbufferSurface(
            display, cfg, intArrayOf(EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE), 0
        )
        if (pb == EGL14.EGL_NO_SURFACE || !EGL14.eglMakeCurrent(display, pb, pb, ctx)) {
            if (pb != EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(display, pb)
            EGL14.eglDestroyContext(display, ctx)
            return false
        }
        config = cfg
        context = ctx
        pbuffer = pb
        return true
    }

    private fun tryInitComputeShader() {
        val ver = IntArray(2)
        GLES31.glGetIntegerv(GLES31.GL_MAJOR_VERSION, ver, 0)
        GLES31.glGetIntegerv(GLES31.GL_MINOR_VERSION, ver, 1)
        if (ver[0] < 3 || (ver[0] == 3 && ver[1] < 1)) {
            computeReady = false
            computeStatus = "cpu(es${ver[0]}.${ver[1]})"
            return
        }
        var cs = 0
        var prog = 0
        try {
            cs = GLES31.glCreateShader(GLES31.GL_COMPUTE_SHADER)
            GLES31.glShaderSource(cs, StabilizerShaders.PROFILE_COMPUTE)
            GLES31.glCompileShader(cs)
            val ok = IntArray(1)
            GLES31.glGetShaderiv(cs, GLES31.GL_COMPILE_STATUS, ok, 0)
            check(ok[0] != 0) { "compile" }
            prog = GLES31.glCreateProgram()
            GLES31.glAttachShader(prog, cs)
            GLES31.glLinkProgram(prog)
            GLES31.glGetProgramiv(prog, GLES31.GL_LINK_STATUS, ok, 0)
            check(ok[0] != 0) { "link" }
            GLES31.glDeleteShader(cs)
            cs = 0
            profileProgram = prog
            profileWLoc = GLES20.glGetUniformLocation(prog, "uW")
            profileHLoc = GLES20.glGetUniformLocation(prog, "uH")
            profileGxLoc = GLES20.glGetUniformLocation(prog, "uGx")
            profileGyLoc = GLES20.glGetUniformLocation(prog, "uGy")
            profileTwLoc = GLES20.glGetUniformLocation(prog, "uTw")
            profileThLoc = GLES20.glGetUniformLocation(prog, "uTh")
            computeReady = true
            computeStatus = "gpu(init)"
        } catch (_: Throwable) {
            if (cs != 0) GLES31.glDeleteShader(cs)
            if (prog != 0) GLES31.glDeleteProgram(prog)
            profileProgram = 0
            computeReady = false
            computeStatus = "cpu(shader)"
        }
    }

    // Uses the 5-tap rational ENH shader on entry-level GPUs (e.g. PowerVR GE8320 / wg<=512)
    // so live stabilized preview/video stays near 25-30 fps while mid-range+ GPUs keep full 9-tap.
    private fun detectEntryLevelGpu(isEs3: Boolean): Boolean {
        if (!isEs3) return true
        val renderer = GLES20.glGetString(GLES20.GL_RENDERER)?.lowercase().orEmpty()
        if ("powervr" in renderer || "mali-4" in renderer || "mali-t7" in renderer ||
            "mali-t8" in renderer || "mali-g31" in renderer || "mali-g51" in renderer ||
            "mali-g52" in renderer || "adreno (tm) 3" in renderer ||
            "adreno (tm) 4" in renderer || "adreno (tm) 50" in renderer
        ) {
            return true
        }
        val ver = IntArray(2)
        GLES31.glGetIntegerv(GLES31.GL_MAJOR_VERSION, ver, 0)
        GLES31.glGetIntegerv(GLES31.GL_MINOR_VERSION, ver, 1)
        if (ver[0] > 3 || (ver[0] == 3 && ver[1] >= 1)) {
            val wg = IntArray(1)
            GLES31.glGetIntegerv(GLES31.GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS, wg, 0)
            if (wg[0] in 1..512) return true
        }
        return false
    }

    private fun ensureGl() {
        if (display != EGL14.EGL_NO_DISPLAY) return
        display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
        val version = IntArray(2)
        check(EGL14.eglInitialize(display, version, 0, version, 1)) { "eglInitialize failed" }
        val isEs3 = tryInitEs3Context()
        if (!isEs3) {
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
            computeReady = false
            computeStatus = "cpu(es2)"
        } else {
            tryInitComputeShader()
        }

        val tex = IntArray(1)
        GLES20.glGenTextures(1, tex, 0)
        texId = tex[0]
        val target = GLES11Ext.GL_TEXTURE_EXTERNAL_OES
        GLES20.glBindTexture(target, texId)
        GLES20.glTexParameteri(target, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(target, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(target, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(target, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)

        fastEnhance = detectEntryLevelGpu(isEs3)
        mainProgram = link(StabilizerShaders.MAIN_VERTEX, if (fastEnhance) StabilizerShaders.MAIN_FRAGMENT_FAST else StabilizerShaders.MAIN_FRAGMENT)
        mainPos = GLES20.glGetAttribLocation(mainProgram, "aPos")
        mainTex = GLES20.glGetAttribLocation(mainProgram, "aTex")
        mainMat = GLES20.glGetUniformLocation(mainProgram, "uMat")
        mainLook = GLES20.glGetUniformLocation(mainProgram, "uLook")
        mainEnhOn = GLES20.glGetUniformLocation(mainProgram, "uEnhOn")
        mainStepX = GLES20.glGetUniformLocation(mainProgram, "uStepX")
        mainStepY = GLES20.glGetUniformLocation(mainProgram, "uStepY")
        mainEnhA = GLES20.glGetUniformLocation(mainProgram, "uEnhA")
        mainEnhB = GLES20.glGetUniformLocation(mainProgram, "uEnhB")
        greyProgram = link(StabilizerShaders.GREY_VERTEX, StabilizerShaders.GREY_FRAGMENT)
        greyPos = GLES20.glGetAttribLocation(greyProgram, "aPos")
        greyTex = GLES20.glGetAttribLocation(greyProgram, "aTex")
        greyMat = GLES20.glGetUniformLocation(greyProgram, "uMat")
        greyStep = GLES20.glGetUniformLocation(greyProgram, "uStep")
    }

    private fun link(vertex: String, fragment: String): Int {
        val vs = compile(GLES20.GL_VERTEX_SHADER, vertex)
        val fs = compile(GLES20.GL_FRAGMENT_SHADER, fragment)
        val program = GLES20.glCreateProgram()
        GLES20.glAttachShader(program, vs)
        GLES20.glAttachShader(program, fs)
        GLES20.glLinkProgram(program)
        val linked = IntArray(1)
        GLES20.glGetProgramiv(program, GLES20.GL_LINK_STATUS, linked, 0)
        GLES20.glDeleteShader(vs)
        GLES20.glDeleteShader(fs)
        check(linked[0] != 0) { "shader link: " + GLES20.glGetProgramInfoLog(program) }
        return program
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
        released = true
        handler.post {
            sensors?.unregisterListener(accelListener)
            current?.setOnFrameAvailableListener(null)
            if (display != EGL14.EGL_NO_DISPLAY) {
                if (EGL14.eglMakeCurrent(display, pbuffer, pbuffer, context)) {
                    if (profileSsbo != 0) {
                        GLES20.glDeleteBuffers(1, intArrayOf(profileSsbo), 0)
                        profileSsbo = 0
                    }
                    if (profileProgram != 0) {
                        GLES20.glDeleteProgram(profileProgram)
                        profileProgram = 0
                    }
                    if (mainProgram != 0) {
                        GLES20.glDeleteProgram(mainProgram)
                        mainProgram = 0
                    }
                    if (greyProgram != 0) {
                        GLES20.glDeleteProgram(greyProgram)
                        greyProgram = 0
                    }
                    if (fbo != 0) {
                        GLES20.glDeleteFramebuffers(1, intArrayOf(fbo), 0)
                        GLES20.glDeleteTextures(1, intArrayOf(analysisTex), 0)
                        fbo = 0
                        analysisTex = 0
                    }
                    if (texId != 0) {
                        GLES20.glDeleteTextures(1, intArrayOf(texId), 0)
                        texId = 0
                    }
                }
                EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
                outs.forEach {
                    EGL14.eglDestroySurface(display, it.eglSurface)
                    it.output.close() // tells CameraX we are done with it
                }
                outs.clear()
                current?.release()
                current = null
                EGL14.eglDestroySurface(display, pbuffer)
                EGL14.eglDestroyContext(display, context)
                EGL14.eglTerminate(display)
                display = EGL14.EGL_NO_DISPLAY
            }
            thread.quitSafely()
        }
    }
}
