package app.steady

import android.app.ActivityManager
import android.content.Context
import android.os.Handler
import android.util.Size
import androidx.annotation.OptIn
import androidx.camera.camera2.interop.Camera2Interop
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.Camera
import androidx.camera.core.CameraEffect
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageCapture
import androidx.camera.core.Preview
import androidx.camera.core.UseCaseGroup
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.extensions.ExtensionMode
import androidx.camera.extensions.ExtensionSessionConfig
import androidx.camera.extensions.ExtensionsManager
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.video.Recorder
import androidx.camera.video.VideoCapture
import androidx.core.util.Consumer
import androidx.lifecycle.LifecycleOwner
import java.util.concurrent.Executor

// Best first: the phone's own stabilizer if it has one, else ours (it measures shake in the picture), else none.
internal enum class Stab(val label: String) {
    OS_BOTH("phone's own, on for preview and video"),
    OS_VIDEO("phone's own, on for video only (preview may not be stabilized)"),
    OWN("Steady's own, measured from the picture"),
    OFF("off (not supported, or refused, by this phone)")
}

internal enum class HdrEngine(val label: String, val tag: String) {
    STEADY("STEADY", "HDR"),
    ULTRA_HDR("ULTRA HDR", "UHDR"),
    OEM_HDR("OEM HDR", "OEMHDR"),
    OEM_NIGHT("OEM NIGHT", "NIGHT"),
}

internal enum class RawMode(val label: String, val tag: String) {
    SINGLE("RAW", "RAW"),
    PLUS_JPEG("RAW+JPG", "RAW+JPG"),
    STACK("RAW STACK", "RAWSTACK"),
    HDR("RAW HDR", "RAWHDR"),
}

// Owns CameraX ProcessCameraProvider binding, ExtensionsManager probing, stabilizer fallback chain,
// photo capture configuration, and rotation tracking without depending on MainActivity.
internal class CameraSession(
    private val context: Context,
    private val lifecycleOwner: LifecycleOwner,
    private val surfaceProvider: () -> Preview.SurfaceProvider,
    private val mainExecutor: Executor,
    private val handler: Handler,
    private val rawResultCache: RawResultCache,
    private val screenRotation: () -> Int,
    private val onMetrics: (String) -> Unit,
    private val onExtensionsUpdated: () -> Unit,
    private val onBound: () -> Unit,
    private val onStatus: (String) -> Unit,
) {
    var camera: Camera? = null
        private set
    var video: VideoCapture<Recorder>? = null
        private set
    var photo: ImageCapture? = null
        private set
    var processor: StabilizerProcessor? = null
        private set
    var stabLine = ""
        private set
    var extensionsLine = ""
        private set

    var ownAllowed = true // false once Steady's stabilizer drew nothing on this phone
        private set
    var preferSteadyStab = false
    var osStabAvailable = false
        private set
    var boundStab = Stab.OFF
        private set

    var hdrEngine = HdrEngine.STEADY
    var boundHdrEngine = HdrEngine.STEADY
        private set
    var rawMode = RawMode.PLUS_JPEG
    var boundRawMode = RawMode.SINGLE
        private set

    private var cameraProvider: ProcessCameraProvider? = null
    private var boundRotation = -1
    private var extensionsProbed = false
    private var extensionsManager: ExtensionsManager? = null
    private var oemHdrAvailable = false
    private var oemNightAvailable = false
    private var ultraHdrSupported = false
    private var rawSupported = false
    private var rawJpegSupported = false
    private var released = false

    fun needsRotationRebind(): Boolean = cameraProvider != null && screenRotation() != boundRotation

    fun availableHdrEngines(): List<HdrEngine> = buildList {
        add(HdrEngine.STEADY)
        if (ultraHdrSupported) add(HdrEngine.ULTRA_HDR)
        if (oemHdrAvailable) add(HdrEngine.OEM_HDR)
        if (oemNightAvailable) add(HdrEngine.OEM_NIGHT)
    }

    fun activeHdrEngine(): HdrEngine {
        val opts = availableHdrEngines()
        return if (hdrEngine in opts) hdrEngine else HdrEngine.STEADY
    }

    fun availableRawModes(): List<RawMode> = buildList {
        if (rawSupported) add(RawMode.SINGLE)
        if (rawJpegSupported) add(RawMode.PLUS_JPEG)
        if (rawSupported) add(RawMode.STACK)
        if (rawSupported) add(RawMode.HDR)
    }

    fun activeRawMode(): RawMode {
        val opts = availableRawModes()
        return when {
            opts.isEmpty() -> RawMode.SINGLE
            rawMode in opts -> rawMode
            else -> opts.first()
        }
    }

    fun start(shot: Shot, cropPct: Int, look: Look, enhance: Enhance) {
        val future = ProcessCameraProvider.getInstance(context)
        future.addListener({
            if (released) return@addListener
            try {
                val provider = future.get()
                probeExtensions(provider)
                bind(provider, shot, cropPct, look, enhance)
            } catch (e: Exception) {
                onStatus("Camera error: ${e.message}")
            }
        }, mainExecutor)
    }

    // Rebuilds CameraX use cases (for orientation or mode change), preserving STAB on/off and zoom.
    fun rebind(shot: Shot, cropPct: Int, look: Look, enhance: Enhance) {
        val provider = cameraProvider ?: return
        val enabled = processor?.enabled ?: true
        val zoom = camera?.cameraInfo?.zoomState?.value?.zoomRatio
        processor?.release()
        processor = null
        bind(provider, shot, cropPct, look, enhance, initialStabEnabled = enabled)
        if (shot != Shot.TELEPORT) zoom?.let { camera?.cameraControl?.setZoomRatio(it) }
    }

    fun release() {
        released = true
        processor?.release()
        processor = null
    }

    private fun probeExtensions(provider: ProcessCameraProvider) {
        if (extensionsProbed) return
        extensionsProbed = true
        extensionsLine = "Extensions (back): checking…"
        val future = ExtensionsManager.getInstanceAsync(context, provider)
        future.addListener({
            if (released) return@addListener
            extensionsLine = try {
                val mgr = future.get()
                extensionsManager = mgr
                val sel = CameraSelector.DEFAULT_BACK_CAMERA
                oemHdrAvailable = mgr.isExtensionAvailable(sel, ExtensionMode.HDR)
                oemNightAvailable = mgr.isExtensionAvailable(sel, ExtensionMode.NIGHT)
                val modes = listOf(
                    "AUTO" to ExtensionMode.AUTO,
                    "HDR" to ExtensionMode.HDR,
                    "NIGHT" to ExtensionMode.NIGHT,
                    "BOKEH" to ExtensionMode.BOKEH,
                    "RETOUCH" to ExtensionMode.FACE_RETOUCH
                )
                val supported = modes.filter { (_, m) -> mgr.isExtensionAvailable(sel, m) }.map { it.first }
                "Extensions (back): " + if (supported.isEmpty()) "none" else supported.joinToString(", ")
            } catch (e: Exception) {
                extensionsManager = null
                oemHdrAvailable = false
                oemNightAvailable = false
                "Extensions (back): unavailable (${e.message})"
            }
            onExtensionsUpdated()
        }, mainExecutor)
    }

    private fun bind(
        provider: ProcessCameraProvider,
        shot: Shot,
        cropPct: Int,
        look: Look,
        enhance: Enhance,
        allowOwn: Boolean = ownAllowed,
        initialStabEnabled: Boolean = true,
    ) {
        cameraProvider = provider
        boundRotation = screenRotation()
        val selector = CameraSelector.DEFAULT_BACK_CAMERA
        if (shot != Shot.VIDEO) {
            bindPhoto(provider, selector, shot)
            return
        }
        val info = provider.getCameraInfo(selector)
        val previewStab = Preview.getPreviewCapabilities(info).isStabilizationSupported
        val videoStab = Recorder.getVideoCapabilities(info).isStabilizationSupported
        osStabAvailable = previewStab || videoStab
        val modes = if (preferSteadyStab && allowOwn) {
            listOfNotNull(
                Stab.OWN,
                Stab.OS_BOTH.takeIf { previewStab },
                Stab.OS_VIDEO.takeIf { videoStab },
                Stab.OFF
            )
        } else {
            listOfNotNull(
                Stab.OS_BOTH.takeIf { previewStab },
                Stab.OS_VIDEO.takeIf { videoStab },
                Stab.OWN.takeIf { allowOwn },
                Stab.OFF
            )
        }
        var lastError: Exception? = null
        for (mode in modes) {
            val preview = Preview.Builder()
                .apply { if (mode == Stab.OS_BOTH) setPreviewStabilizationEnabled(true) }
                .build()
            val capture = VideoCapture.Builder(Recorder.Builder().build())
                .apply { if (mode == Stab.OS_VIDEO) setVideoStabilizationEnabled(true) }
                .build()
            preview.setSurfaceProvider(surfaceProvider())
            var own: StabilizerProcessor? = null
            try {
                provider.unbindAll()
                camera = if (mode == Stab.OWN) {
                    val p = StabilizerProcessor(context) { line -> handler.post { if (!released) onMetrics(line) } }
                    p.zoom = 1f + cropPct / 100f
                    p.look = look
                    p.enhance = enhance
                    p.enabled = initialStabEnabled
                    own = p
                    val effect = object : CameraEffect(
                        CameraEffect.PREVIEW or CameraEffect.VIDEO_CAPTURE,
                        p.executor,
                        p,
                        Consumer<Throwable> { e -> handler.post { if (!released) onMetrics("Stabilizer error: ${e.message}") } }
                    ) {}
                    val group = UseCaseGroup.Builder().addUseCase(preview).addUseCase(capture).addEffect(effect).build()
                    provider.bindToLifecycle(lifecycleOwner, selector, group)
                } else {
                    provider.bindToLifecycle(lifecycleOwner, selector, preview, capture)
                }
            } catch (e: Exception) {
                lastError = e
                own?.release()
                continue
            }
            processor = own
            boundStab = mode
            video = capture
            photo = null
            stabLine = "Stabilization: ${mode.label}\n" +
                "CameraX says: preview=$previewStab, video=$videoStab\n" +
                CameraDiagnostics.hardwareReport(context, camera) + "\n" +
                CameraDiagnostics.capabilityReport(context, camera, photo) +
                (lastError?.let { "\nRefused: ${it.message}" } ?: "")
            onBound()
            val guarded = own
            if (guarded != null) {
                handler.postDelayed({
                    if (!released && processor === guarded && guarded.framesDrawn == 0) {
                        guarded.release()
                        processor = null
                        ownAllowed = false
                        try {
                            bind(provider, shot, cropPct, look, enhance, allowOwn = false)
                            onStatus("Steady's stabilizer drew no picture, so it was switched off.")
                        } catch (e: Exception) {
                            onStatus("Camera error: ${e.message}")
                        }
                    }
                }, 3000)
            }
            return
        }
        onStatus("Camera error: ${lastError?.message}")
    }

    // shortcut: photo pipelines cap capture size by device RAM to keep peak memory safe on 3 GB phones.
    private fun photoResolutionStrategy(directSingleShot: Boolean): ResolutionStrategy {
        if (directSingleShot) return ResolutionStrategy.HIGHEST_AVAILABLE_STRATEGY
        val am = context.getSystemService(ActivityManager::class.java)
        val memInfo = ActivityManager.MemoryInfo()
        am?.getMemoryInfo(memInfo)
        val totalBytes = memInfo.totalMem
        val largeHeapMb = am?.largeMemoryClass ?: 256
        val target = when {
            (totalBytes > 0L && totalBytes < 3_500_000_000L) || largeHeapMb < 256 -> Size(3264, 2448)
            (totalBytes > 0L && totalBytes < 5_500_000_000L) || largeHeapMb < 384 -> Size(4096, 3072)
            else -> Size(4608, 3456)
        }
        return ResolutionStrategy(target, ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER)
    }

    @OptIn(ExperimentalCamera2Interop::class)
    private fun buildRawStackCapture(): ImageCapture {
        val builder = ImageCapture.Builder().setOutputFormat(ImageCapture.OUTPUT_FORMAT_RAW)
        Camera2Interop.Extender(builder).setSessionCaptureCallback(rawResultCache.callback)
        return builder.build()
    }

    private fun buildStandardPhotoCapture(
        fastBurst: Boolean,
        directSingleShot: Boolean,
        ultraHdr: Boolean = false,
    ): ImageCapture = ImageCapture.Builder()
        .setCaptureMode(
            if (fastBurst) ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY
            else ImageCapture.CAPTURE_MODE_MAXIMIZE_QUALITY
        )
        .setJpegQuality(97)
        .apply {
            if (ultraHdr) setOutputFormat(ImageCapture.OUTPUT_FORMAT_JPEG_ULTRA_HDR)
        }
        .setResolutionSelector(
            ResolutionSelector.Builder()
                .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
                .setResolutionStrategy(photoResolutionStrategy(directSingleShot))
                .build()
        )
        .build()

    private fun bindPhoto(provider: ProcessCameraProvider, selector: CameraSelector, shot: Shot) {
        val preview = Preview.Builder().build()
        val info = provider.getCameraInfo(selector)
        val formats = ImageCapture.getImageCaptureCapabilities(info).supportedOutputFormats
        rawSupported = ImageCapture.OUTPUT_FORMAT_RAW in formats
        rawJpegSupported = ImageCapture.OUTPUT_FORMAT_RAW_JPEG in formats
        ultraHdrSupported = ImageCapture.OUTPUT_FORMAT_JPEG_ULTRA_HDR in formats

        var activeEngine = if (shot == Shot.HDR) activeHdrEngine() else HdrEngine.STEADY
        var activeRaw = if (shot == Shot.RAW) activeRawMode() else RawMode.SINGLE
        var capture: ImageCapture? = when (shot) {
            Shot.RAW -> when {
                activeRaw == RawMode.PLUS_JPEG && rawJpegSupported -> ImageCapture.Builder()
                    .setOutputFormat(ImageCapture.OUTPUT_FORMAT_RAW_JPEG)
                    .setJpegQuality(97)
                    .build()
                (activeRaw == RawMode.STACK || activeRaw == RawMode.HDR) && rawSupported -> buildRawStackCapture()
                rawSupported -> {
                    if (activeRaw == RawMode.PLUS_JPEG) activeRaw = RawMode.SINGLE
                    ImageCapture.Builder()
                        .setOutputFormat(ImageCapture.OUTPUT_FORMAT_RAW)
                        .build()
                }
                else -> null
            }
            Shot.HDR -> buildStandardPhotoCapture(
                fastBurst = false,
                directSingleShot = activeEngine != HdrEngine.STEADY,
                ultraHdr = activeEngine == HdrEngine.ULTRA_HDR,
            )
            else -> buildStandardPhotoCapture(
                fastBurst = shot == Shot.TELEPORT || shot == Shot.DETAIL,
                directSingleShot = false,
            )
        }
        preview.setSurfaceProvider(surfaceProvider())
        try {
            provider.unbindAll()
            val extMode = when (activeEngine) {
                HdrEngine.OEM_HDR -> ExtensionMode.HDR
                HdrEngine.OEM_NIGHT -> ExtensionMode.NIGHT
                else -> null
            }
            val mgr = extensionsManager
            var boundViaExt = false
            if (shot == Shot.HDR && extMode != null && mgr != null && capture != null &&
                mgr.isExtensionAvailable(selector, extMode)
            ) {
                val extConfig = ExtensionSessionConfig(extMode, mgr, preview, capture)
                val supported = runCatching {
                    provider.getCameraInfo(selector, extConfig).isSessionConfigSupported(extConfig)
                }.getOrDefault(false)
                if (supported) {
                    val bound = runCatching { provider.bindToLifecycle(lifecycleOwner, selector, extConfig) }.getOrNull()
                    if (bound != null) {
                        camera = bound
                        boundViaExt = true
                    }
                }
                if (!boundViaExt) {
                    // Fall back cleanly to Steady's own HDR bracket when the OEM extension rejects this config.
                    activeEngine = HdrEngine.STEADY
                    capture = buildStandardPhotoCapture(fastBurst = false, directSingleShot = false)
                }
            }
            if (!boundViaExt) {
                camera = if (capture != null) {
                    try {
                        provider.bindToLifecycle(lifecycleOwner, selector, preview, capture)
                    } catch (e: Exception) {
                        when {
                            shot == Shot.HDR && activeEngine == HdrEngine.ULTRA_HDR -> {
                                activeEngine = HdrEngine.STEADY
                                capture = buildStandardPhotoCapture(fastBurst = false, directSingleShot = false)
                                provider.bindToLifecycle(lifecycleOwner, selector, preview, capture)
                            }
                            shot == Shot.RAW && activeRaw == RawMode.PLUS_JPEG && rawSupported -> {
                                activeRaw = RawMode.SINGLE
                                capture = ImageCapture.Builder().setOutputFormat(ImageCapture.OUTPUT_FORMAT_RAW).build()
                                provider.bindToLifecycle(lifecycleOwner, selector, preview, capture)
                            }
                            else -> throw e
                        }
                    }
                } else {
                    provider.bindToLifecycle(lifecycleOwner, selector, preview)
                }
            }
        } catch (e: Exception) {
            onStatus("Camera error: ${e.message}")
            return
        }
        processor = null
        video = null
        photo = capture
        boundRawMode = activeRaw
        boundHdrEngine = activeEngine
        stabLine = when (shot) {
            Shot.PORTRAIT -> "Photo mode: PORTRAIT (subject bokeh blur)"
            Shot.DETAIL -> "Photo mode: DETAIL (4-frame low-noise burst stack)"
            Shot.TELEPORT -> "Photo mode: TELEPORT (4-frame fast telephoto stack)"
            Shot.RAW -> when (boundRawMode) {
                RawMode.PLUS_JPEG -> "Photo mode: RAW+JPEG (DNG + preview JPEG)"
                RawMode.STACK -> "Photo mode: RAW STACK (4-frame 16-bit Bayer stack)"
                RawMode.HDR -> "Photo mode: RAW HDR (3-frame 14-bit linear Bayer HDR)"
                RawMode.SINGLE -> "Photo mode: RAW (unprocessed DNG)"
            }
            else -> when (boundHdrEngine) {
                HdrEngine.ULTRA_HDR -> "Photo mode: ULTRA HDR (native JPEG_R gain map)"
                HdrEngine.OEM_HDR -> "Photo mode: OEM HDR (CameraX Extension)"
                HdrEngine.OEM_NIGHT -> "Photo mode: OEM NIGHT (CameraX Extension)"
                HdrEngine.STEADY -> "Photo mode: HDR (normal, then 2 stops darker and brighter)"
            }
        } + "\n" + CameraDiagnostics.capabilityReport(context, camera, photo)
        onBound()
    }
}
