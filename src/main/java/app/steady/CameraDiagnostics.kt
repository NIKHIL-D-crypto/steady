package app.steady

import android.app.ActivityManager
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.ImageFormat
import android.hardware.Sensor
import android.hardware.SensorManager
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.os.Build
import androidx.annotation.OptIn
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.Camera
import androidx.camera.core.ImageCapture

// Read-only Camera2, sensor, GLES/Vulkan, native, and GPU compute diagnostics for the INFO overlay.
internal object CameraDiagnostics {
    @OptIn(ExperimentalCamera2Interop::class)
    fun boundCameraId(camera: Camera?): String? =
        camera?.let { runCatching { Camera2CameraInfo.from(it.cameraInfo).cameraId }.getOrNull() }

    fun backCamera(context: Context, camera: Camera?): CameraCharacteristics {
        val cm = context.getSystemService(CameraManager::class.java)
        boundCameraId(camera)?.let { id ->
            runCatching { cm.getCameraCharacteristics(id) }.getOrNull()?.let { return it }
        }
        return cm.cameraIdList
            .map { cm.getCameraCharacteristics(it) }
            .first { it.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK }
    }

    fun hardwareReport(context: Context, camera: Camera?): String = try {
        val back = backCamera(context, camera)
        val electronic = back.get(CameraCharacteristics.CONTROL_AVAILABLE_VIDEO_STABILIZATION_MODES)?.toList()
        val optical = back.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION)?.toList()
        val sm = context.getSystemService(SensorManager::class.java)
        val gyroscope = sm.getDefaultSensor(Sensor.TYPE_GYROSCOPE) != null
        val accelerometer = sm.getDefaultSensor(Sensor.TYPE_ACCELEROMETER) != null
        "Camera hardware: electronic modes=$electronic, optical modes=$optical, gyroscope=$gyroscope, accelerometer=$accelerometer"
    } catch (e: Exception) {
        "Camera hardware: unreadable (${e.message})"
    }

    private fun graphicsReport(context: Context): String = try {
        val gles = context.getSystemService(ActivityManager::class.java)?.deviceConfigurationInfo?.glEsVersion ?: "?"
        val feats = context.packageManager.systemAvailableFeatures ?: emptyArray()
        val vkVer = feats.firstOrNull { it.name == PackageManager.FEATURE_VULKAN_HARDWARE_VERSION }?.version
        val vkLvl = feats.firstOrNull { it.name == PackageManager.FEATURE_VULKAN_HARDWARE_LEVEL }?.version
        val vkComp = feats.firstOrNull { it.name == PackageManager.FEATURE_VULKAN_HARDWARE_COMPUTE }?.version
        val vkStr = if (vkVer != null) {
            val maj = (vkVer ushr 22) and 0x3FF
            val min = (vkVer ushr 12) and 0x3FF
            val pat = vkVer and 0xFFF
            "$maj.$min.$pat (lvl=${vkLvl ?: "-"}, compute=${vkComp ?: "-"})"
        } else "none"
        "GPU: GLES=$gles, Vulkan=$vkStr"
    } catch (e: Exception) {
        "GPU: unreadable (${e.message})"
    }

    fun capabilityReport(context: Context, camera: Camera?, photo: ImageCapture?): String = try {
        val cm = context.getSystemService(CameraManager::class.java)
        val backIds = cm.cameraIdList.filter {
            cm.getCameraCharacteristics(it).get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK
        }
        val boundId = boundCameraId(camera)
        val mainId = boundId ?: backIds.first()
        val main = cm.getCameraCharacteristics(mainId)
        val hwLevel = when (main.get(CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL)) {
            CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_LEGACY -> "LEGACY"
            CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_LIMITED -> "LIMITED"
            CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_FULL -> "FULL"
            CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_3 -> "LEVEL_3"
            CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_EXTERNAL -> "EXTERNAL"
            else -> "UNKNOWN"
        }
        val sensorPx = main.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE)
        val caps = main.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)?.toList() ?: emptyList()
        fun has(c: Int) = if (c in caps) "yes" else "no"
        val ultraHiRes = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            has(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_ULTRA_HIGH_RESOLUTION_SENSOR)
        } else "api<31"
        val focus = if ((main.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f) > 0f) "yes" else "no"
        val zoom = camera?.cameraInfo?.zoomState?.value
        val cxFormats = camera?.cameraInfo?.let { info ->
            val fmts = ImageCapture.getImageCaptureCapabilities(info).supportedOutputFormats
            buildList {
                if (ImageCapture.OUTPUT_FORMAT_JPEG in fmts) add("JPEG")
                if (ImageCapture.OUTPUT_FORMAT_JPEG_ULTRA_HDR in fmts) add("ULTRA_HDR")
                if (ImageCapture.OUTPUT_FORMAT_RAW in fmts) add("RAW")
                if (ImageCapture.OUTPUT_FORMAT_RAW_JPEG in fmts) add("RAW_JPEG")
            }.joinToString(",")
        } ?: "-"
        val boundPhotoSize = photo?.resolutionInfo?.resolution
        val map = main.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
        val topJpegs = map?.getOutputSizes(ImageFormat.JPEG)
            ?.sortedByDescending { it.width.toLong() * it.height }
            ?.take(4)
            ?.joinToString(",") { "${it.width}x${it.height}" } ?: "-"
        val maxRaw = map?.getOutputSizes(ImageFormat.RAW_SENSOR)?.maxByOrNull { it.width.toLong() * it.height }
        val maxJpegR = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            map?.getOutputSizes(ImageFormat.JPEG_R)?.maxByOrNull { it.width.toLong() * it.height }
        } else null
        val maxResMap = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            main.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP_MAXIMUM_RESOLUTION)
        } else null
        val maxHiResJpeg = maxResMap?.getOutputSizes(ImageFormat.JPEG)?.maxByOrNull { it.width.toLong() * it.height }
        val maxHiResRaw = maxResMap?.getOutputSizes(ImageFormat.RAW_SENSOR)?.maxByOrNull { it.width.toLong() * it.height }
        val expRange = main.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)
        val shutter = if (expRange != null && expRange.lower > 0L) {
            "1/${1_000_000_000L / expRange.lower}s..${expRange.upper / 1_000_000L}ms"
        } else "unknown"
        "Device: ${Build.MANUFACTURER} ${Build.MODEL} | Android ${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT})\n" +
            "Camera id=$mainId (bound=${boundId ?: "-"}, backs=${backIds.joinToString(",")}) | hw=$hwLevel | sensor=${sensorPx ?: "-"}\n" +
            "Capabilities: RAW=${has(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_RAW)}, " +
            "ultraHiRes=$ultraHiRes, manual=${has(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR)} " +
            "(ISO ${main.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)}), focus=$focus, " +
            "burst=${has(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_BURST_CAPTURE)}\n" +
            "CameraX: formats=[$cxFormats], boundPhoto=${boundPhotoSize ?: "-"}, " +
            "lenses=${main.physicalCameraIds.size}, zoom=${zoom?.minZoomRatio}-${zoom?.maxZoomRatio}x\n" +
            "JPEG top4: $topJpegs\n" +
            "Sizes: RAW=${maxRaw ?: "-"}, JPEG_R=${maxJpegR ?: "-"}, hiResJPEG=${maxHiResJpeg ?: "-"}, hiResRAW=${maxHiResRaw ?: "-"}, shutter=$shutter\n" +
            graphicsReport(context) + "\n" + NativeCore.report() + "\n" + GpuCompute.report()
    } catch (e: Exception) {
        "Capabilities: unreadable (${e.message})"
    }
}
