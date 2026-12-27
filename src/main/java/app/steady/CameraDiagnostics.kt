package app.steady

import android.app.ActivityManager
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.ImageFormat
import android.graphics.SurfaceTexture
import android.hardware.Sensor
import android.hardware.SensorManager
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import android.hardware.camera2.params.StreamConfigurationMap
import android.media.ImageReader
import android.os.Build
import android.util.Size
import androidx.annotation.OptIn
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.Camera
import androidx.camera.core.ImageCapture
import java.lang.reflect.InvocationTargetException
import java.util.Locale
import java.util.concurrent.Executor

// Read-only Camera2, RAW video stream, depth, sensor, GLES/Vulkan, native, and GPU compute diagnostics for INFO.
internal object CameraDiagnostics {
    @Volatile
    private var cachedSessionKey: String? = null

    @Volatile
    private var cachedSessionReport: String? = null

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

    private fun formatStreamSizes(
        map: StreamConfigurationMap?,
        format: Int,
        bytesPerPixel: Double,
        limit: Int = 3,
    ): String {
        val sizes = map?.getOutputSizes(format)
            ?.sortedByDescending { it.width.toLong() * it.height }
            ?: return "-"
        if (sizes.isEmpty()) return "-"
        return sizes.take(limit).joinToString(",") { sz ->
            val minDurNs = runCatching { map.getOutputMinFrameDuration(format, sz) }.getOrDefault(0L)
            val stallNs = runCatching { map.getOutputStallDuration(format, sz) }.getOrDefault(0L)
            val fpsStr = if (minDurNs > 0L) {
                val fps = 1_000_000_000.0 / minDurNs.toDouble()
                if (fps >= 10.0) String.format(Locale.US, "%.0ffps", fps)
                else String.format(Locale.US, "%.1ffps", fps)
            } else "?fps"
            val stallMs = stallNs / 1_000_000L
            val mb = (sz.width.toDouble() * sz.height.toDouble() * bytesPerPixel) / 1_000_000.0
            String.format(Locale.US, "%dx%d(%s,st=%dms,%.1fMB)", sz.width, sz.height, fpsStr, stallMs, mb)
        }
    }

    private fun pickPreviewSize(map: StreamConfigurationMap?): Size? {
        val sizes = map?.getOutputSizes(SurfaceTexture::class.java) ?: return null
        if (sizes.isEmpty()) return null
        sizes.firstOrNull { it.width == 1920 && it.height == 1080 }?.let { return it }
        val upTo1080 = sizes.filter { it.width <= 1920 && it.height <= 1080 }
        return upTo1080.maxByOrNull { it.width.toLong() * it.height }
            ?: sizes.minByOrNull { it.width.toLong() * it.height }
    }

    // Uses Android 15+ CameraDeviceSetup via reflection so CameraX does not need to be unbound
    // and builds stay compatible with compileSdk 34, 35, and 36.
    private fun probeRawSessionSupport(
        cm: CameraManager,
        cameraId: String,
        map: StreamConfigurationMap?,
    ): String {
        if (Build.VERSION.SDK_INT < 35) return "RAW Session: n/a (API ${Build.VERSION.SDK_INT} < 35)"
        val previewSize = pickPreviewSize(map) ?: return "RAW Session: no preview size"
        val key = "$cameraId:${previewSize.width}x${previewSize.height}"
        if (cachedSessionKey == key) cachedSessionReport?.let { return it }

        val report = try {
            val isSuppMethod = cm.javaClass.getMethod("isCameraDeviceSetupSupported", String::class.java)
            val supported = (isSuppMethod.invoke(cm, cameraId) as? Boolean) ?: false
            if (!supported) {
                "RAW Session (prev=${previewSize.width}x${previewSize.height}): setup=unsupported"
            } else {
                val getSetupMethod = cm.javaClass.getMethod("getCameraDeviceSetup", String::class.java)
                val setup = getSetupMethod.invoke(cm, cameraId)
                    ?: return "RAW Session: setup=null"
                val checkMethod = setup.javaClass.getMethod(
                    "isSessionConfigurationSupported",
                    SessionConfiguration::class.java,
                )
                val directExec = Executor { it.run() }
                val dummyCb = object : CameraCaptureSession.StateCallback() {
                    override fun onConfigured(session: CameraCaptureSession) {}
                    override fun onConfigureFailed(session: CameraCaptureSession) {}
                }

                fun testCombo(fmt: Int, rawSize: Size): String {
                    var reader: ImageReader? = null
                    return try {
                        reader = ImageReader.newInstance(rawSize.width, rawSize.height, fmt, 1)
                        val outputs = listOf(
                            OutputConfiguration(previewSize, SurfaceTexture::class.java),
                            OutputConfiguration(reader.surface),
                        )
                        val cfg = SessionConfiguration(
                            SessionConfiguration.SESSION_REGULAR,
                            outputs,
                            directExec,
                            dummyCb,
                        )
                        val ok = (checkMethod.invoke(setup, cfg) as? Boolean) ?: false
                        if (ok) "yes" else "no"
                    } catch (e: InvocationTargetException) {
                        "err(${e.targetException?.javaClass?.simpleName ?: "invoke"})"
                    } catch (e: Throwable) {
                        "err(${e.javaClass.simpleName})"
                    } finally {
                        runCatching { reader?.close() }
                    }
                }

                val checks = ArrayList<String>(4)
                val raw16Sizes = map?.getOutputSizes(ImageFormat.RAW_SENSOR)
                    ?.sortedByDescending { it.width.toLong() * it.height }
                    .orEmpty()
                if (raw16Sizes.isNotEmpty()) {
                    val maxS = raw16Sizes.first()
                    checks.add("prev+RAW16=${testCombo(ImageFormat.RAW_SENSOR, maxS)}")
                    val minS = raw16Sizes.last()
                    if (minS != maxS) {
                        checks.add("prev+RAW16(${minS.width}x${minS.height})=${testCombo(ImageFormat.RAW_SENSOR, minS)}")
                    }
                }
                val raw10Max = map?.getOutputSizes(ImageFormat.RAW10)
                    ?.maxByOrNull { it.width.toLong() * it.height }
                if (raw10Max != null) {
                    checks.add("prev+RAW10=${testCombo(ImageFormat.RAW10, raw10Max)}")
                }
                val raw12Max = map?.getOutputSizes(ImageFormat.RAW12)
                    ?.maxByOrNull { it.width.toLong() * it.height }
                if (raw12Max != null) {
                    checks.add("prev+RAW12=${testCombo(ImageFormat.RAW12, raw12Max)}")
                }
                val body = if (checks.isEmpty()) "no RAW formats" else checks.joinToString(", ")
                "RAW Session (prev=${previewSize.width}x${previewSize.height}): $body"
            }
        } catch (e: InvocationTargetException) {
            "RAW Session: err (${e.targetException?.message ?: e.targetException?.javaClass?.simpleName})"
        } catch (e: Throwable) {
            "RAW Session: err (${e.message ?: e.javaClass.simpleName})"
        }

        cachedSessionKey = key
        cachedSessionReport = report
        return report
    }

    private fun rawVideoAndDepthReport(
        cm: CameraManager,
        cameraId: String,
        main: CameraCharacteristics,
        caps: List<Int>,
        map: StreamConfigurationMap?,
    ): String = try {
        val maxRawOut = main.get(CameraCharacteristics.REQUEST_MAX_NUM_OUTPUT_RAW) ?: 0
        val active = main.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)
        val activeStr = if (active != null) "${active.width()}x${active.height()}" else "-"
        val whiteLvl = main.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL)
        val bitStr = if (whiteLvl != null && whiteLvl > 0) {
            "${32 - Integer.numberOfLeadingZeros(whiteLvl)}b(wht=$whiteLvl)"
        } else "-"

        val raw16Str = formatStreamSizes(map, ImageFormat.RAW_SENSOR, 2.0)
        val raw10Str = formatStreamSizes(map, ImageFormat.RAW10, 1.25)
        val raw12Str = formatStreamSizes(map, ImageFormat.RAW12, 1.5)
        val sessionStr = probeRawSessionSupport(cm, cameraId, map)

        val hasDepthCap = CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_DEPTH_OUTPUT in caps
        val depth16Str = formatStreamSizes(map, ImageFormat.DEPTH16, 2.0, limit = 2)

        "RAW Video: maxOut=$maxRawOut, active=$activeStr, sensor=$bitStr\n" +
            "RAW Streams: RAW16=[$raw16Str] | RAW10=[$raw10Str] | RAW12=[$raw12Str]\n" +
            "$sessionStr\n" +
            "Depth: cap=${if (hasDepthCap) "yes" else "no"}, DEPTH16=[$depth16Str]"
    } catch (e: Exception) {
        "RAW Video: unreadable (${e.message})"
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
            rawVideoAndDepthReport(cm, mainId, main, caps, map) + "\n" +
            graphicsReport(context) + "\n" + NativeCore.report() + "\n" + GpuCompute.report()
    } catch (e: Exception) {
        "Capabilities: unreadable (${e.message})"
    }
}
