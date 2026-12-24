package app.steady

import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CaptureRequest
import androidx.annotation.OptIn
import androidx.camera.camera2.interop.Camera2CameraControl
import androidx.camera.camera2.interop.CaptureRequestOptions
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.Camera
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow

// Manages manual ISO, shutter speed, and focus ranges and applies Camera2 overrides via CameraX interop.
internal class ProControls {
    var enabled = false
    var exposureSupported = false
        private set
    var focusSupported = false
        private set
    val supported: Boolean
        get() = exposureSupported || focusSupported

    private var isoMin = 100
    private var isoMax = 3200
    private var expMinNs = 100_000L
    private var expMaxNs = 500_000_000L
    private var maxFocusDist = 0f

    fun syncLimits(characteristics: CameraCharacteristics?) {
        if (characteristics == null) {
            exposureSupported = false
            focusSupported = false
            return
        }
        try {
            val caps = characteristics.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)?.toList() ?: emptyList()
            val isoRange = characteristics.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)
            val expRange = characteristics.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)
            exposureSupported = CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR in caps &&
                isoRange != null && expRange != null
            if (isoRange != null) {
                isoMin = max(1, isoRange.lower)
                isoMax = max(isoMin, isoRange.upper)
            }
            if (expRange != null) {
                expMinNs = max(10_000L, expRange.lower)
                expMaxNs = max(expMinNs, min(expRange.upper, 1_000_000_000L))
            }
            maxFocusDist = characteristics.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f
            focusSupported = maxFocusDist > 0f
        } catch (_: Exception) {
            exposureSupported = false
            focusSupported = false
        }
    }

    fun selectedIso(pos: Int): Int? {
        if (pos <= 0 || !exposureSupported) return null
        val t = (pos - 1) / 99.0
        return (isoMin * (isoMax.toDouble() / isoMin).pow(t)).toInt().coerceIn(isoMin, isoMax)
    }

    fun selectedShutterNs(pos: Int): Long? {
        if (pos <= 0 || !exposureSupported) return null
        val t = (pos - 1) / 99.0
        return (expMinNs * (expMaxNs.toDouble() / expMinNs).pow(t)).toLong().coerceIn(expMinNs, expMaxNs)
    }

    fun selectedFocusDiopters(pos: Int): Float? {
        if (pos <= 0 || !focusSupported) return null
        return ((pos - 1) / 99f) * maxFocusDist
    }

    private fun formatShutter(ns: Long): String =
        if (ns >= 500_000_000L) "%.1fs".format(ns / 1e9)
        else "1/${max(1L, (1_000_000_000.0 / ns).toLong())}s"

    private fun formatFocus(d: Float): String = when {
        d < 0.05f -> "∞"
        1f / d >= 1f -> "%.1fm".format(1f / d)
        else -> "%.0fcm".format(100f / d)
    }

    fun isoLabel(isoPos: Int, shutterPos: Int): String {
        val iso = selectedIso(isoPos)
        val ns = selectedShutterNs(shutterPos)
        return when {
            iso != null -> "ISO $iso"
            ns != null -> "ISO ${200.coerceIn(isoMin, isoMax)}*"
            else -> "ISO AUTO"
        }
    }

    fun shutterLabel(isoPos: Int, shutterPos: Int): String {
        val iso = selectedIso(isoPos)
        val ns = selectedShutterNs(shutterPos)
        return when {
            ns != null -> "Shutter ${formatShutter(ns)}"
            iso != null -> "Shutter ${formatShutter(16_666_666L.coerceIn(expMinNs, expMaxNs))}*"
            else -> "Shutter AUTO"
        }
    }

    fun focusLabel(focusPos: Int): String {
        val focus = selectedFocusDiopters(focusPos)
        return if (focus != null) "Focus ${formatFocus(focus)}" else "Focus AF"
    }

    @OptIn(ExperimentalCamera2Interop::class)
    fun clear(camera: Camera?) {
        val cam = camera ?: return
        runCatching { Camera2CameraControl.from(cam.cameraControl).clearCaptureRequestOptions() }
    }

    @OptIn(ExperimentalCamera2Interop::class)
    fun apply(camera: Camera?, shot: Shot, isoPos: Int, shutterPos: Int, focusPos: Int) {
        val cam = camera ?: return
        if (!enabled) {
            clear(cam)
            return
        }
        val iso = selectedIso(isoPos)
        val ns = selectedShutterNs(shutterPos)
        val focus = selectedFocusDiopters(focusPos)
        if (iso == null && ns == null && focus == null) {
            clear(cam)
            return
        }
        val b = CaptureRequestOptions.Builder()
        if (iso != null || ns != null) {
            val useIso = iso ?: 200.coerceIn(isoMin, isoMax)
            val useNs = ns ?: 16_666_666L.coerceIn(expMinNs, expMaxNs)
            b.setCaptureRequestOption(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
            b.setCaptureRequestOption(CaptureRequest.SENSOR_SENSITIVITY, useIso)
            b.setCaptureRequestOption(CaptureRequest.SENSOR_EXPOSURE_TIME, useNs)
        } else {
            b.setCaptureRequestOption(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
        }
        if (focus != null) {
            b.setCaptureRequestOption(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF)
            b.setCaptureRequestOption(CaptureRequest.LENS_FOCUS_DISTANCE, focus)
        } else {
            val af = if (shot == Shot.VIDEO) CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO
            else CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE
            b.setCaptureRequestOption(CaptureRequest.CONTROL_AF_MODE, af)
        }
        runCatching { Camera2CameraControl.from(cam.cameraControl).setCaptureRequestOptions(b.build()) }
    }
}
