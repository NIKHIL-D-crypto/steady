package app.steady

import android.Manifest
import android.content.ContentValues
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.ImageFormat
import android.hardware.display.DisplayManager
import android.hardware.Sensor
import android.hardware.SensorManager
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.os.Build
import android.os.Bundle
import android.provider.MediaStore
import android.util.Size
import android.view.GestureDetector
import android.view.Gravity
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.view.View
import android.os.Handler
import android.os.Looper
import android.widget.ProgressBar
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.widget.Button
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.SeekBar
import android.widget.TextView
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.annotation.OptIn
import androidx.camera.camera2.interop.Camera2CameraControl
import androidx.camera.camera2.interop.CaptureRequestOptions
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.Camera
import androidx.camera.core.CameraEffect
import androidx.camera.core.CameraSelector
import androidx.camera.core.FocusMeteringAction
import androidx.camera.core.ImageCapture
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.core.Preview
import androidx.camera.core.UseCaseGroup
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.video.MediaStoreOutputOptions
import androidx.camera.video.Recorder
import androidx.camera.video.Recording
import androidx.camera.video.VideoCapture
import androidx.camera.video.VideoRecordEvent
import androidx.camera.view.PreviewView
import androidx.core.util.Consumer
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow

// Best first: the phone's own stabilizer if it has one, else ours (it measures shake in the picture), else none.
private enum class Stab(val label: String) {
    OS_BOTH("phone's own, on for preview and video"),
    OS_VIDEO("phone's own, on for video only (preview may not be stabilized)"),
    OWN("Steady's own, measured from the picture"),
    OFF("off (not supported, or refused, by this phone)")
}

// shortcut: back camera, portrait, default quality. Upgrade when you add camera switch or a resolution picker.
class MainActivity : ComponentActivity() {
    private lateinit var previewView: PreviewView
    private lateinit var status: TextView
    private lateinit var recButton: Button
    private lateinit var stabButton: Button
    private lateinit var cropLabel: TextView
    private lateinit var cropBar: SeekBar
    private lateinit var cropRow: LinearLayout
    private lateinit var lightLabel: TextView
    private lateinit var lightBar: SeekBar
    private lateinit var lightRow: LinearLayout
    private lateinit var proButton: Button
    private lateinit var proPanel: LinearLayout
    private lateinit var isoLabel: TextView
    private lateinit var isoBar: SeekBar
    private lateinit var shutterLabel: TextView
    private lateinit var shutterBar: SeekBar
    private lateinit var focusLabel: TextView
    private lateinit var focusBar: SeekBar
    private var proOn = false
    private var proExposureSupported = false
    private var proFocusSupported = false
    private var isoMin = 100
    private var isoMax = 3200
    private var expMinNs = 100_000L
    private var expMaxNs = 500_000_000L
    private var maxFocusDist = 0f
    private var camera: Camera? = null
    private val prefs by lazy { getSharedPreferences("steady", MODE_PRIVATE) }
    private var showInfo = false
    private var cropPct = 10
    private var blurPct = 65
    private var teleportZoom = 20
    private lateinit var video: VideoCapture<Recorder>
    private var cameraProvider: ProcessCameraProvider? = null
    private var recording: Recording? = null
    private var processor: StabilizerProcessor? = null
    private var stabLine = ""
    private var metrics = ""
    private var message = ""
    private var powerLine = ""
    private val meter by lazy { PowerMeter(this) }
    private var boundRotation = -1
    private var ownAllowed = true // false once Steady's stabilizer drew nothing on this phone
    private val analyzer by lazy { ShakeAnalyzer(this) }
    private val renderer by lazy { VideoRenderer(this) }
    private lateinit var importButton: Button
    private lateinit var enhButton: Button
    private var enhance = Enhance.LIGHT
    private lateinit var lookButton: Button
    private lateinit var modeButton: Button
    private var shot = Shot.VIDEO
    private var photo: ImageCapture? = null
    private var busy = false // a photo bracket is being taken or merged
    private var look = Look.NONE

    private var importing = false
    private var phase = ""
    private var progressSource: (() -> Int)? = null
    private val handler = Handler(Looper.getMainLooper())
    private lateinit var importBar: ProgressBar

    // Imported videos: pick one, measure its shake, then render a steadied copy into Movies/Steady.
    private val pickVideo =
        registerForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
            if (uri != null) startImport(uri)
        }

    private val tickPower = object : Runnable {
        override fun run() {
            powerLine = meter.line()
            if (showInfo) render()
            handler.postDelayed(this, 2000)
        }
    }

    // Turning the phone: build the camera again for the new orientation (about half a second of black).
    // Changing the rotation of a live pipeline left the preview sideways once our own GL step was in it.
    private val displayListener = object : DisplayManager.DisplayListener {
        override fun onDisplayChanged(displayId: Int) = followRotation()
        override fun onDisplayAdded(displayId: Int) {}
        override fun onDisplayRemoved(displayId: Int) {}
    }

    private fun screenRotation(): Int {
        @Suppress("DEPRECATION")
        return windowManager.defaultDisplay.rotation
    }

    private fun followRotation() {
        if (cameraProvider == null) return
        // Never during a recording: the file keeps the shape it started with. Done again when the recording ends.
        if (recording != null || busy || screenRotation() == boundRotation) return
        rebind()
    }

    // Builds the camera again (new orientation, or a different mode), keeping STAB on/off and the zoom.
    private fun rebind() {
        val provider = cameraProvider ?: return
        val enabled = processor?.enabled ?: true
        val zoom = camera?.cameraInfo?.zoomState?.value?.zoomRatio
        val keep = message
        processor?.release()
        processor = null
        bind(provider)
        processor?.enabled = enabled
        showStabButton()
        showStatus(keep)
        if (shot != Shot.TELEPORT) zoom?.let { camera?.cameraControl?.setZoomRatio(it) }
    }

    private val pollProgress = object : Runnable {
        override fun run() {
            val percent = progressSource?.invoke() ?: return
            if (percent >= 0) {
                importBar.progress = percent
                showStatus("$phase $percent%")
            }
            handler.postDelayed(this, 500)
        }
    }

    // While importing, the IMPORT button becomes CANCEL and the bar at the top shows the current phase.
    private fun setImporting(on: Boolean) {
        importing = on
        if (!on) meter.stop()
        importButton.isEnabled = true
        importButton.text = if (on) "CANCEL" else "IMPORT"
        importBar.visibility = if (on) View.VISIBLE else View.GONE
        if (!on) startPhase("", null)
    }

    private fun startPhase(name: String, source: (() -> Int)?) {
        phase = name
        progressSource = source
        importBar.progress = 0
        handler.removeCallbacks(pollProgress)
        if (source != null) {
            showStatus("$name 0%")
            handler.post(pollProgress)
        }
    }

    private fun cancelImport() {
        analyzer.cancel()
        renderer.cancel()
        setImporting(false)
        showStatus("Import cancelled.")
    }

    private fun startImport(uri: android.net.Uri) {
        setImporting(true)
        meter.start("IMPORT")
        val startMs = System.currentTimeMillis()
        val enhanceNow = enhance // the buttons may be pressed while this runs
        val lookNow = look
        startPhase("Measuring video…") { analyzer.percent() }
        analyzer.start(uri) { shake, error ->
            if (!importing) return@start
            if (shake == null || shake.timesUs.isEmpty()) {
                setImporting(false)
                showStatus("Import failed: ${if (shake == null) error else "no video frames found"}")
                return@start
            }
            val summary = describe(shake, System.currentTimeMillis() - startMs)
            startPhase(if (enhanceNow == Enhance.OFF && lookNow == Look.NONE) "Steadying video…" else "Steadying and enhancing video…") { renderer.percent() }
            val plan = planCorrections(shake, 1f + cropPct / 100f)
            renderer.start(uri, plan, enhanceNow, lookNow) { file, renderError ->
                if (!importing) return@start
                if (file == null) {
                    setImporting(false)
                    showStatus("Import failed: $renderError")
                    return@start
                }
                startPhase("Saving…", null)
                showStatus("Saving…")
                importButton.isEnabled = false // too late to cancel
                val name = "STEADY_" + System.currentTimeMillis() + ".mp4"
                Thread {
                    val ok = saveToMovies(this, file, name)
                    file.delete()
                    runOnUiThread {
                        setImporting(false)
                        showStatus(
                            if (ok) "Saved $name to Movies/Steady\n$summary\nEnhance: ${enhanceNow.label}, look: ${lookNow.label}\n${meter.line()}"
                            else "Saving failed"
                        )
                    }
                }.start()
            }
        }
    }

    private val askPermissions =
        registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { granted ->
            if (granted[Manifest.permission.CAMERA] == true) {
                startCamera()
            } else {
                showStatus("Steady needs camera permission.")
            }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        showInfo = prefs.getBoolean("info", false)
        cropPct = prefs.getInt("crop", 10)
        blurPct = prefs.getInt("blur", 65)
        teleportZoom = prefs.getInt("teleport_zoom", 20).coerceIn(15, 40)
        enhance = Enhance.entries.getOrElse(prefs.getInt("enhance", 1)) { Enhance.LIGHT }
        look = Look.entries.getOrElse(prefs.getInt("look", 0)) { Look.NONE }
        // FIT_CENTER shows the whole recorded frame, so the crop stabilization costs is visible.
        previewView = PreviewView(this).apply { scaleType = PreviewView.ScaleType.FIT_CENTER }
        status = TextView(this).apply {
            textSize = 12f
            setTextColor(Color.WHITE)
            setBackgroundColor(Color.argb(150, 0, 0, 0))
            setPadding(24, 24, 24, 24)
        }
        recButton = Button(this).apply {
            text = "REC"
            isEnabled = false // until the camera is bound
            setOnClickListener {
                when (shot) {
                    Shot.VIDEO -> toggleRecording()
                    Shot.DETAIL -> shootDetail()
                    Shot.TELEPORT -> shootTeleport()
                    Shot.HDR -> shootHdr()
                    Shot.PORTRAIT -> shootPortrait()
                    Shot.RAW -> shootRaw()
                }
            }
        }
        stabButton = Button(this).apply {
            text = "STAB ON"
            isEnabled = false // only when Steady's own stabilizer is running
            setOnClickListener {
                processor?.let { it.enabled = !it.enabled }
                showStabButton()
            }
        }
        val infoButton = Button(this).apply {
            text = "INFO"
            setOnClickListener {
                showInfo = !showInfo
                prefs.edit().putBoolean("info", showInfo).apply()
                render()
            }
        }
        cropLabel = TextView(this).apply {
            setTextColor(Color.WHITE)
            setPadding(24, 0, 0, 0)
        }
        cropBar = SeekBar(this).apply {
            min = 2
            max = 30
            progress = cropPct
            isEnabled = false // only when Steady's own stabilizer is running
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(bar: SeekBar, value: Int, fromUser: Boolean) {
                    if (!fromUser) return
                    when (shot) {
                        Shot.PORTRAIT -> setBlur(value)
                        Shot.TELEPORT -> setTeleportZoom(value)
                        else -> setCrop(value)
                    }
                }
                override fun onStartTrackingTouch(bar: SeekBar) {}
                override fun onStopTrackingTouch(bar: SeekBar) {}
            })
        }
        setCrop(cropPct)
        lightLabel = TextView(this).apply {
            setTextColor(Color.WHITE)
            setPadding(24, 0, 0, 0)
        }
        lightBar = SeekBar(this).apply {
            isEnabled = false // until the camera says it can
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(bar: SeekBar, value: Int, fromUser: Boolean) {
                    if (fromUser) camera?.cameraControl?.setExposureCompensationIndex(value)
                    showLight(value)
                }
                override fun onStartTrackingTouch(bar: SeekBar) {}
                override fun onStopTrackingTouch(bar: SeekBar) {}
            })
        }
        showLight(0)
        isoLabel = TextView(this).apply {
            setTextColor(Color.WHITE)
            setPadding(24, 0, 8, 0)
            text = "ISO AUTO"
        }
        isoBar = SeekBar(this).apply {
            min = 0
            max = 100
            progress = 0
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(bar: SeekBar, value: Int, fromUser: Boolean) {
                    if (fromUser) applyPro() else updateProLabels()
                }
                override fun onStartTrackingTouch(bar: SeekBar) {}
                override fun onStopTrackingTouch(bar: SeekBar) {}
            })
        }
        shutterLabel = TextView(this).apply {
            setTextColor(Color.WHITE)
            setPadding(24, 0, 8, 0)
            text = "Shutter AUTO"
        }
        shutterBar = SeekBar(this).apply {
            min = 0
            max = 100
            progress = 0
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(bar: SeekBar, value: Int, fromUser: Boolean) {
                    if (fromUser) applyPro() else updateProLabels()
                }
                override fun onStartTrackingTouch(bar: SeekBar) {}
                override fun onStopTrackingTouch(bar: SeekBar) {}
            })
        }
        focusLabel = TextView(this).apply {
            setTextColor(Color.WHITE)
            setPadding(24, 0, 8, 0)
            text = "Focus AF"
        }
        focusBar = SeekBar(this).apply {
            min = 0
            max = 100
            progress = 0
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(bar: SeekBar, value: Int, fromUser: Boolean) {
                    if (fromUser) applyPro() else updateProLabels()
                }
                override fun onStartTrackingTouch(bar: SeekBar) {}
                override fun onStopTrackingTouch(bar: SeekBar) {}
            })
        }
        watchGestures()
        importButton = Button(this).apply {
            text = "IMPORT"
            setOnClickListener {
                if (importing) cancelImport()
                else pickVideo.launch(
                    PickVisualMediaRequest.Builder().setMediaType(ActivityResultContracts.PickVisualMedia.VideoOnly).build()
                )
            }
        }
        enhButton = Button(this).apply {
            text = "ENH " + enhance.label
            setOnClickListener {
                enhance = enhance.next()
                prefs.edit().putInt("enhance", enhance.ordinal).apply()
                text = "ENH " + enhance.label
            }
        }
        lookButton = Button(this).apply {
            text = "LOOK " + look.label
            setOnClickListener {
                look = look.next()
                prefs.edit().putInt("look", look.ordinal).apply()
                text = "LOOK " + look.label
                processor?.look = look
            }
        }
        modeButton = Button(this).apply {
            text = "MODE " + shot.label
            setOnClickListener {
                if (recording != null || busy) return@setOnClickListener
                val wasTeleport = shot == Shot.TELEPORT
                shot = shot.next()
                text = "MODE " + shot.label
                rebind()
                if (wasTeleport) camera?.cameraControl?.setZoomRatio(1.0f)
            }
        }
        proButton = Button(this).apply {
            text = "PRO OFF"
            isEnabled = false
            setOnClickListener {
                proOn = !proOn
                updateProVisibility()
                applyPro()
            }
        }
        importBar = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 100
            visibility = View.GONE
        }
        setContentView(FrameLayout(this).apply {
            setBackgroundColor(Color.BLACK)
            fitsSystemWindows = true
            addView(previewView, FrameLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT))
            val statusLp = FrameLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT, Gravity.TOP)
            statusLp.marginEnd = (120 * resources.displayMetrics.density).toInt() // room for IMPORT and ENH
            statusLp.topMargin = (10 * resources.displayMetrics.density).toInt() // room for the progress bar
            addView(status, statusLp)
            addView(importBar, FrameLayout.LayoutParams(MATCH_PARENT, (8 * resources.displayMetrics.density).toInt(), Gravity.TOP))
            val importLp = FrameLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT, Gravity.TOP or Gravity.END)
            importLp.marginEnd = 24
            addView(importButton, importLp)
            val enhLp = FrameLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT, Gravity.TOP or Gravity.END)
            enhLp.marginEnd = 24
            enhLp.topMargin = (44 * resources.displayMetrics.density).toInt() // just under IMPORT
            addView(enhButton, enhLp)
            val lookLp = FrameLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT, Gravity.TOP or Gravity.END)
            lookLp.marginEnd = 24
            lookLp.topMargin = (88 * resources.displayMetrics.density).toInt() // under ENH
            addView(lookButton, lookLp)
            val modeLp = FrameLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT, Gravity.TOP or Gravity.END)
            modeLp.marginEnd = 24
            modeLp.topMargin = (132 * resources.displayMetrics.density).toInt() // under LOOK
            addView(modeButton, modeLp)
            val proLp = FrameLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT, Gravity.TOP or Gravity.END)
            proLp.marginEnd = 24
            proLp.topMargin = (176 * resources.displayMetrics.density).toInt() // under MODE
            addView(proButton, proLp)
            val recLp = FrameLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT, Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL)
            recLp.bottomMargin = 48
            addView(recButton, recLp)
            val stabLp = FrameLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT, Gravity.BOTTOM or Gravity.END)
            stabLp.bottomMargin = 48
            stabLp.marginEnd = 24
            addView(stabButton, stabLp)
            val infoLp = FrameLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT, Gravity.BOTTOM or Gravity.START)
            infoLp.bottomMargin = 48
            infoLp.marginStart = 24
            addView(infoButton, infoLp)
            cropRow = LinearLayout(context).apply {
                gravity = Gravity.CENTER_VERTICAL
                addView(cropLabel)
                addView(cropBar, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
            }
            val cropLp = FrameLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT, Gravity.BOTTOM)
            cropLp.bottomMargin = 48 + (64 * resources.displayMetrics.density).toInt() // just above the buttons
            addView(cropRow, cropLp)
            lightRow = LinearLayout(context).apply {
                gravity = Gravity.CENTER_VERTICAL
                addView(lightLabel)
                addView(lightBar, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
            }
            val lightLp = FrameLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT, Gravity.BOTTOM)
            lightLp.bottomMargin = 48 + (104 * resources.displayMetrics.density).toInt() // above the crop row
            addView(lightRow, lightLp)
            proPanel = LinearLayout(context).apply {
                orientation = LinearLayout.VERTICAL
                setBackgroundColor(Color.argb(150, 0, 0, 0))
                setPadding(0, 12, 16, 12)
                visibility = View.GONE
                addView(LinearLayout(context).apply {
                    gravity = Gravity.CENTER_VERTICAL
                    addView(isoLabel)
                    addView(isoBar, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
                })
                addView(LinearLayout(context).apply {
                    gravity = Gravity.CENTER_VERTICAL
                    addView(shutterLabel)
                    addView(shutterBar, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
                })
                addView(LinearLayout(context).apply {
                    gravity = Gravity.CENTER_VERTICAL
                    addView(focusLabel)
                    addView(focusBar, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
                })
            }
            val proPanelLp = FrameLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT, Gravity.BOTTOM)
            proPanelLp.bottomMargin = 48 + (64 * resources.displayMetrics.density).toInt()
            addView(proPanel, proPanelLp)
        })
        // Audio is optional: if it is denied we still record, silently.
        meter.start("launch")
        handler.post(tickPower)
        askPermissions.launch(arrayOf(Manifest.permission.CAMERA, Manifest.permission.RECORD_AUDIO))
    }

    // Exposure goes back to normal when you leave, so the slider never disagrees with the camera.
    override fun onPause() {
        camera?.cameraControl?.setExposureCompensationIndex(0)
        lightBar.progress = 0
        clearProCapture()
        super.onPause()
    }

    // Leaving the app (Home, lock, close) ends the recording cleanly, so the file is always finished and saved.
    override fun onStart() {
        super.onStart()
        getSystemService(DisplayManager::class.java).registerDisplayListener(displayListener, handler)
        followRotation() // the phone may have been turned while the app was away
    }

    override fun onStop() {
        recording?.stop()
        getSystemService(DisplayManager::class.java).unregisterDisplayListener(displayListener)
        super.onStop()
    }

    override fun onDestroy() {
        analyzer.cancel()
        renderer.cancel()
        handler.removeCallbacksAndMessages(null)
        processor?.release()
        super.onDestroy()
    }

    // Diagnostics only when INFO is on; messages (saved, errors) always show.
    private fun render() {
        val lines = if (showInfo) listOf(stabLine, metrics, powerLine, message) else listOf(message)
        status.text = lines.filter { it.isNotEmpty() }.joinToString("\n")
        status.visibility = if (status.text.isEmpty()) View.GONE else View.VISIBLE
    }

    // One-line summary of an imported video's measured shake.
    private fun describe(shake: Shake, tookMs: Long): String {
        val n = shake.timesUs.size
        if (n == 0) return "Import: no video frames found."
        val avg = (0 until n).sumOf { kotlin.math.hypot(shake.dx[it], shake.dy[it]).toDouble() } / n
        val maxRoll = shake.roll.maxOf { kotlin.math.abs(it) }
        return "Measured %d frames in %.1f s (%.0f fps) | avg shake %.2f px | max roll %.2f°".format(
            n, tookMs / 1000.0, n * 1000.0 / maxOf(1L, tookMs), avg, Math.toDegrees(maxRoll.toDouble())
        )
    }

    private fun showStatus(msg: String) {
        message = msg
        render()
    }

    // More crop gives shake more room to be cancelled, at the cost of a narrower picture.
    private fun setCrop(pct: Int) {
        cropPct = pct
        prefs.edit().putInt("crop", pct).apply()
        cropLabel.text = "Crop $pct%"
        processor?.zoom = 1f + pct / 100f
    }

    private fun setBlur(pct: Int) {
        blurPct = pct
        prefs.edit().putInt("blur", pct).apply()
        cropLabel.text = "Blur $pct%"
    }

    private fun setTeleportZoom(tenths: Int) {
        teleportZoom = tenths.coerceIn(15, 40)
        prefs.edit().putInt("teleport_zoom", teleportZoom).apply()
        val z = teleportZoom / 10f
        cropLabel.text = "Zoom %.1fx".format(z)
        camera?.cameraInfo?.zoomState?.value?.let {
            camera?.cameraControl?.setZoomRatio(z.coerceIn(it.minZoomRatio, it.maxZoomRatio))
        }
    }

    private fun showLight(index: Int) {
        val step = camera?.cameraInfo?.exposureState?.exposureCompensationStep?.toFloat() ?: 0f
        lightLabel.text = "Light %+.1f".format(index * step)
    }

    // Reads the back camera's real ISO, shutter, and focus limits once so Pro sliders never send unsupported values.
    private fun syncProLimits() {
        try {
            val back = backCamera()
            val caps = back.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)?.toList() ?: emptyList()
            val isoRange = back.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)
            val expRange = back.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)
            proExposureSupported = CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR in caps &&
                isoRange != null && expRange != null
            if (isoRange != null) {
                isoMin = max(1, isoRange.lower)
                isoMax = max(isoMin, isoRange.upper)
            }
            if (expRange != null) {
                expMinNs = max(10_000L, expRange.lower)
                expMaxNs = max(expMinNs, min(expRange.upper, 1_000_000_000L))
            }
            maxFocusDist = back.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f
            proFocusSupported = maxFocusDist > 0f
        } catch (_: Exception) {
            proExposureSupported = false
            proFocusSupported = false
        }
        proButton.isEnabled = proExposureSupported || proFocusSupported
        isoBar.isEnabled = proExposureSupported
        shutterBar.isEnabled = proExposureSupported
        focusBar.isEnabled = proFocusSupported
        updateProVisibility()
        applyPro()
    }

    private fun updateProVisibility() {
        proButton.text = if (proOn) "PRO ON" else "PRO OFF"
        proPanel.visibility = if (proOn) View.VISIBLE else View.GONE
        cropRow.visibility = if (proOn) View.GONE else View.VISIBLE
        lightRow.visibility = if (proOn) View.GONE else View.VISIBLE
    }

    private fun selectedIso(): Int? {
        val pos = isoBar.progress
        if (pos <= 0 || !proExposureSupported) return null
        val t = (pos - 1) / 99.0
        return (isoMin * (isoMax.toDouble() / isoMin).pow(t)).toInt().coerceIn(isoMin, isoMax)
    }

    private fun selectedShutterNs(): Long? {
        val pos = shutterBar.progress
        if (pos <= 0 || !proExposureSupported) return null
        val t = (pos - 1) / 99.0
        return (expMinNs * (expMaxNs.toDouble() / expMinNs).pow(t)).toLong().coerceIn(expMinNs, expMaxNs)
    }

    private fun selectedFocusDiopters(): Float? {
        val pos = focusBar.progress
        if (pos <= 0 || !proFocusSupported) return null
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

    private fun updateProLabels() {
        val iso = selectedIso()
        val ns = selectedShutterNs()
        val focus = selectedFocusDiopters()
        isoLabel.text = when {
            iso != null -> "ISO $iso"
            ns != null -> "ISO ${200.coerceIn(isoMin, isoMax)}*"
            else -> "ISO AUTO"
        }
        shutterLabel.text = when {
            ns != null -> "Shutter ${formatShutter(ns)}"
            iso != null -> "Shutter ${formatShutter(16_666_666L.coerceIn(expMinNs, expMaxNs))}*"
            else -> "Shutter AUTO"
        }
        focusLabel.text = if (focus != null) "Focus ${formatFocus(focus)}" else "Focus AF"
    }

    @OptIn(ExperimentalCamera2Interop::class)
    private fun clearProCapture() {
        val cam = camera ?: return
        runCatching { Camera2CameraControl.from(cam.cameraControl).clearCaptureRequestOptions() }
    }

    // Sends manual ISO/shutter/focus to Camera2 when PRO is on; clears cleanly back to Auto when off.
    @OptIn(ExperimentalCamera2Interop::class)
    private fun applyPro() {
        updateProLabels()
        val cam = camera ?: return
        if (!proOn) {
            clearProCapture()
            return
        }
        val iso = selectedIso()
        val ns = selectedShutterNs()
        val focus = selectedFocusDiopters()
        if (iso == null && ns == null && focus == null) {
            clearProCapture()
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

    // Pinch to zoom, tap to focus and meter.
    private fun watchGestures() {
        val pinch = ScaleGestureDetector(this, object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
            override fun onScale(detector: ScaleGestureDetector): Boolean {
                val cam = camera ?: return true
                val zoom = cam.cameraInfo.zoomState.value ?: return true
                val ratio = zoom.zoomRatio * detector.scaleFactor
                val clamped = if (shot == Shot.TELEPORT) ratio.coerceIn(1.5f, min(4.0f, zoom.maxZoomRatio))
                else ratio.coerceIn(zoom.minZoomRatio, zoom.maxZoomRatio)
                cam.cameraControl.setZoomRatio(clamped)
                if (shot == Shot.TELEPORT) {
                    teleportZoom = (clamped * 10f).toInt().coerceIn(15, 40)
                    cropBar.progress = teleportZoom
                    cropLabel.text = "Zoom %.1fx".format(teleportZoom / 10f)
                }
                return true
            }
        })
        val tap = GestureDetector(this, object : GestureDetector.SimpleOnGestureListener() {
            override fun onSingleTapUp(e: MotionEvent): Boolean {
                focusAt(e.x, e.y)
                return true
            }
        })
        previewView.setOnTouchListener { _, event ->
            pinch.onTouchEvent(event)
            tap.onTouchEvent(event)
            true
        }
    }

    private fun focusAt(x: Float, y: Float) {
        if (proOn && focusBar.progress > 0) {
            Toast.makeText(this, "Manual focus is on", Toast.LENGTH_SHORT).show()
            return
        }
        val cam = camera ?: return
        // Our stabilizer enlarges the picture about its centre, so the camera sees the touched spot nearer the centre.
        // shortcut: ignores the small live slide and roll.
        val z = if (processor?.enabled == true) 1f + cropPct / 100f else 1f
        val cx = previewView.width / 2f
        val cy = previewView.height / 2f
        val point = previewView.meteringPointFactory.createPoint(cx + (x - cx) / z, cy + (y - cy) / z)
        val result = cam.cameraControl.startFocusAndMetering(FocusMeteringAction.Builder(point).build())
        result.addListener({
            // No answer (a newer tap, or a tap on the black border) says nothing.
            val ok = runCatching { result.get().isFocusSuccessful }.getOrNull() ?: return@addListener
            Toast.makeText(this, if (ok) "Focused" else "Could not focus", Toast.LENGTH_SHORT).show()
        }, mainExecutor)
    }

    private fun showStabButton() {
        stabButton.text = if (shot != Shot.VIDEO) "STAB -" else if (processor?.enabled == false) "STAB OFF" else "STAB ON"
    }

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            try {
                bind(future.get())
            } catch (e: Exception) {
                showStatus("Camera error: ${e.message}")
            }
        }, mainExecutor)
    }

    // Tries the best stabilizer this phone can run, then steps down if CameraX refuses the combination.
    private fun bind(provider: ProcessCameraProvider, allowOwn: Boolean = ownAllowed) {
        cameraProvider = provider
        boundRotation = screenRotation()
        val selector = CameraSelector.DEFAULT_BACK_CAMERA
        if (shot != Shot.VIDEO) {
            bindPhoto(provider, selector)
            return
        }
        val info = provider.getCameraInfo(selector)
        val previewStab = Preview.getPreviewCapabilities(info).isStabilizationSupported
        val videoStab = Recorder.getVideoCapabilities(info).isStabilizationSupported
        val modes = listOfNotNull(
            Stab.OS_BOTH.takeIf { previewStab },
            Stab.OS_VIDEO.takeIf { videoStab },
            Stab.OWN.takeIf { allowOwn },
            Stab.OFF
        )
        var lastError: Exception? = null
        for (mode in modes) {
            // For OS_BOTH, VideoCapture stays "unspecified": setting it to false would switch everything off.
            val preview = Preview.Builder()
                .apply { if (mode == Stab.OS_BOTH) setPreviewStabilizationEnabled(true) }
                .build()
            val capture = VideoCapture.Builder(Recorder.Builder().build())
                .apply { if (mode == Stab.OS_VIDEO) setVideoStabilizationEnabled(true) }
                .build()
            preview.setSurfaceProvider(previewView.surfaceProvider)
            var own: StabilizerProcessor? = null
            try {
                provider.unbindAll()
                camera = if (mode == Stab.OWN) {
                    val p = StabilizerProcessor(this) { line -> runOnUiThread { metrics = line; render() } }
                    p.zoom = 1f + cropPct / 100f
                    p.look = look
                    own = p
                    val effect = object : CameraEffect(
                        CameraEffect.PREVIEW or CameraEffect.VIDEO_CAPTURE,
                        p.executor,
                        p,
                        Consumer<Throwable> { e -> runOnUiThread { metrics = "Stabilizer error: ${e.message}"; render() } }
                    ) {}
                    val group = UseCaseGroup.Builder().addUseCase(preview).addUseCase(capture).addEffect(effect).build()
                    provider.bindToLifecycle(this, selector, group)
                } else {
                    provider.bindToLifecycle(this, selector, preview, capture)
                }
            } catch (e: Exception) {
                lastError = e
                own?.release()
                continue
            }
            processor = own
            video = capture
            photo = null
            syncLight()
            syncProLimits()
            stabLine = "Stabilization: ${mode.label}\n" +
                "CameraX says: preview=$previewStab, video=$videoStab\n" +
                hardwareReport() + "\n" + capabilityReport() +
                (lastError?.let { "\nRefused: ${it.message}" } ?: "")
            stabButton.isEnabled = own != null
            cropBar.min = 2
            cropBar.max = 30
            cropBar.progress = cropPct
            cropLabel.text = "Crop $cropPct%"
            cropBar.isEnabled = own != null
            showStabButton()
            showStatus("")
            recButton.text = "REC"
            recButton.isEnabled = true
            // The stabilizer has never been proven on every phone: if it draws nothing, carry on without it.
            val guarded = own
            if (guarded != null) {
                previewView.postDelayed({
                    if (processor === guarded && guarded.framesDrawn == 0) {
                        guarded.release()
                        ownAllowed = false
                        try {
                            bind(provider, allowOwn = false)
                            showStatus("Steady's stabilizer drew no picture, so it was switched off.")
                        } catch (e: Exception) {
                            showStatus("Camera error: ${e.message}")
                        }
                    }
                }, 3000)
            }
            return
        }
        showStatus("Camera error: ${lastError?.message}")
    }

    // The Light slider follows what the camera says it can do.
    private fun syncLight() {
        camera?.cameraInfo?.exposureState?.let {
            lightBar.min = it.exposureCompensationRange.lower
            lightBar.max = it.exposureCompensationRange.upper
            lightBar.progress = it.exposureCompensationIndex
            lightBar.isEnabled = it.isExposureCompensationSupported
            showLight(it.exposureCompensationIndex)
        }
    }

    // Photo modes: preview + photo stream (no video, no stabilizer). RAW uses native sensor DNG; others use 12 MP JPEG.
    private fun bindPhoto(provider: ProcessCameraProvider, selector: CameraSelector) {
        val preview = Preview.Builder().build()
        val info = provider.getCameraInfo(selector)
        val rawSupported = ImageCapture.OUTPUT_FORMAT_RAW in
            ImageCapture.getImageCaptureCapabilities(info).supportedOutputFormats
        val capture = if (shot == Shot.RAW) {
            if (!rawSupported) null
            else ImageCapture.Builder()
                .setOutputFormat(ImageCapture.OUTPUT_FORMAT_RAW)
                .build()
        } else {
            ImageCapture.Builder()
                .setCaptureMode(ImageCapture.CAPTURE_MODE_MAXIMIZE_QUALITY)
                .setJpegQuality(97)
                .setResolutionSelector(
                    ResolutionSelector.Builder()
                        .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
                        .setResolutionStrategy(
                            ResolutionStrategy(Size(4096, 3072), ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER)
                        )
                        .build()
                )
                .build()
        }
        preview.setSurfaceProvider(previewView.surfaceProvider)
        try {
            provider.unbindAll()
            camera = if (capture != null) provider.bindToLifecycle(this, selector, preview, capture)
            else provider.bindToLifecycle(this, selector, preview)
        } catch (e: Exception) {
            showStatus("Camera error: ${e.message}")
            return
        }
        processor = null
        photo = capture
        syncLight()
        syncProLimits()
        stabLine = when (shot) {
            Shot.PORTRAIT -> "Photo mode: PORTRAIT (subject bokeh blur)"
            Shot.DETAIL -> "Photo mode: DETAIL (4-frame low-noise burst stack)"
            Shot.TELEPORT -> "Photo mode: TELEPORT (6-frame sub-pixel super-res zoom)"
            Shot.RAW -> "Photo mode: RAW (unprocessed DNG)"
            else -> "Photo mode: HDR (normal, then 2 stops darker and brighter)"
        } + "\n" + capabilityReport()
        stabButton.isEnabled = false
        if (shot == Shot.PORTRAIT) {
            cropBar.min = 10
            cropBar.max = 100
            cropBar.progress = blurPct
            cropLabel.text = "Blur $blurPct%"
            cropBar.isEnabled = true
        } else if (shot == Shot.TELEPORT) {
            cropBar.min = 15
            cropBar.max = 40
            cropBar.progress = teleportZoom
            setTeleportZoom(teleportZoom)
            cropBar.isEnabled = true
        } else {
            cropLabel.text = "Crop $cropPct%"
            cropBar.isEnabled = false
        }
        stabButton.text = "STAB -"
        recButton.text = "SHOOT"
        recButton.isEnabled = capture != null
        showStatus(if (shot == Shot.RAW && capture == null) "RAW (DNG) is not supported by CameraX on this phone." else "")
    }

    private fun shootDetail() {
        val cap = photo ?: return
        if (busy) return
        busy = true
        recButton.isEnabled = false
        meter.start("DETAIL")
        BurstShooter(this, cap, handler, mainExecutor, { showStatus(it) }) { result ->
            busy = false
            recButton.isEnabled = true
            meter.stop()
            showStatus(result + "\n" + meter.line())
            followRotation()
        }.start()
    }

    private fun shootTeleport() {
        val cam = camera ?: return
        val cap = photo ?: return
        if (busy) return
        busy = true
        recButton.isEnabled = false
        meter.start("TELEPORT")
        TeleportShooter(this, cam, cap, teleportZoom / 10f, handler, mainExecutor, { showStatus(it) }) { result ->
            busy = false
            recButton.isEnabled = true
            meter.stop()
            showStatus(result + "\n" + meter.line())
            followRotation()
        }.start()
    }

    private fun shootRaw() {
        val cap = photo ?: return
        if (busy) return
        busy = true
        recButton.isEnabled = false
        meter.start("RAW")
        RawShooter(this, cap, handler, mainExecutor, { showStatus(it) }) { result ->
            busy = false
            recButton.isEnabled = true
            meter.stop()
            showStatus(result + "\n" + meter.line())
            followRotation()
        }.start()
    }

    private fun shootHdr() {
        val cam = camera ?: return
        val cap = photo ?: return
        if (busy) return
        if (proOn && (isoBar.progress > 0 || shutterBar.progress > 0)) {
            showStatus("Set ISO & Shutter to AUTO (or PRO OFF) before shooting HDR.")
            return
        }
        busy = true
        recButton.isEnabled = false
        meter.start("HDR")
        HdrShooter(this, cam, cap, handler, mainExecutor, { showStatus(it) }) { result ->
            busy = false
            recButton.isEnabled = true
            meter.stop()
            showStatus(result + "\n" + meter.line())
            followRotation() // turned meanwhile? build the camera for the new orientation now
        }.start()
    }

    private fun shootPortrait() {
        val cap = photo ?: return
        if (busy) return
        busy = true
        recButton.isEnabled = false
        meter.start("PORTRAIT")
        PortraitShooter(this, cap, blurPct, handler, mainExecutor, { showStatus(it) }) { result ->
            busy = false
            recButton.isEnabled = true
            meter.stop()
            showStatus(result + "\n" + meter.line())
            followRotation()
        }.start()
    }

    private fun backCamera(): CameraCharacteristics {
        val cm = getSystemService(CameraManager::class.java)
        return cm.cameraIdList
            .map { cm.getCameraCharacteristics(it) }
            .first { it.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK }
    }

    // What the camera hardware itself lists (0 = off, 1 = on, 2 = preview stabilization), to explain an "off".
    private fun hardwareReport(): String = try {
        val back = backCamera()
        val electronic = back.get(CameraCharacteristics.CONTROL_AVAILABLE_VIDEO_STABILIZATION_MODES)?.toList()
        val optical = back.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION)?.toList()
        val sm = getSystemService(SensorManager::class.java)
        val gyroscope = sm.getDefaultSensor(Sensor.TYPE_GYROSCOPE) != null
        val accelerometer = sm.getDefaultSensor(Sensor.TYPE_ACCELEROMETER) != null
        "Camera hardware: electronic modes=$electronic, optical modes=$optical, gyroscope=$gyroscope, accelerometer=$accelerometer"
    } catch (e: Exception) {
        "Camera hardware: unreadable (${e.message})"
    }

    // What the back camera offers beyond plain video: this decides how far the quality features can go.
    private fun capabilityReport(): String = try {
        val cm = getSystemService(CameraManager::class.java)
        val backs = cm.cameraIdList.map { cm.getCameraCharacteristics(it) }
            .filter { it.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK }
        val main = backs.first()
        val caps = main.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)?.toList() ?: emptyList()
        fun has(c: Int) = if (c in caps) "yes" else "no"
        val focus = if ((main.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f) > 0f) "yes" else "no"
        val zoom = camera?.cameraInfo?.zoomState?.value
        val map = main.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
        val maxJpeg = map?.getOutputSizes(ImageFormat.JPEG)?.maxByOrNull { it.width.toLong() * it.height }
        val maxRaw = map?.getOutputSizes(ImageFormat.RAW_SENSOR)?.maxByOrNull { it.width.toLong() * it.height }
        val maxHiRes = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            main.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP_MAXIMUM_RESOLUTION)
                ?.getOutputSizes(ImageFormat.JPEG)?.maxByOrNull { it.width.toLong() * it.height }
        } else null
        val expRange = main.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)
        val shutter = if (expRange != null && expRange.lower > 0L) {
            "1/${1_000_000_000L / expRange.lower}s..${expRange.upper / 1_000_000L}ms"
        } else "unknown"
        "Capabilities: RAW=${has(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_RAW)}, " +
            "manual exposure=${has(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR)} " +
            "(ISO ${main.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)}), manual focus=$focus, " +
            "burst=${has(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_BURST_CAPTURE)}\n" +
            "Back cameras: ${backs.size} listed, ${main.physicalCameraIds.size} lenses behind the main one, " +
            "zoom ${zoom?.minZoomRatio}-${zoom?.maxZoomRatio}x\n" +
            "Max sizes: JPEG=${maxJpeg ?: "-"}, hi-res=${maxHiRes ?: "-"}, RAW=${maxRaw ?: "-"}, shutter=$shutter"
    } catch (e: Exception) {
        "Capabilities: unreadable (${e.message})"
    }

    private fun toggleRecording() {
        val active = recording
        if (active != null) {
            active.stop()
            return
        }
        // Same recipe as CameraX's own sample: explicit .mp4 name and video/mp4, so no phone has to guess the type.
        val values = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, "STEADY_${System.currentTimeMillis()}.mp4")
            put(MediaStore.MediaColumns.MIME_TYPE, "video/mp4")
            put(MediaStore.MediaColumns.RELATIVE_PATH, "Movies/Steady")
        }
        val output = MediaStoreOutputOptions
            .Builder(contentResolver, MediaStore.Video.Media.EXTERNAL_CONTENT_URI)
            .setContentValues(values)
            .build()
        var pending = video.output.prepareRecording(this, output)
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
            pending = pending.withAudioEnabled()
        }
        recording = pending.start(mainExecutor) { event ->
            if (event is VideoRecordEvent.Finalize) {
                recording = null
                meter.stop()
                recButton.text = "REC"
                // The cause is the phone's real reason; it stays on screen so you can screenshot it.
                showStatus(
                    if (event.hasError()) "Save failed (error ${event.error}): ${event.cause}\n${meter.line()}"
                    else "Saved to Movies/Steady\n${meter.line()}"
                )
                followRotation() // turned during the recording? build the camera for the new orientation now
            }
        }
        recButton.text = "STOP"
        meter.start("REC")
    }
}