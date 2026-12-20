package app.steady

import android.Manifest
import android.content.ContentUris
import android.content.ContentValues
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Outline
import android.graphics.Color
import android.graphics.ImageFormat
import android.graphics.Paint
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.hardware.display.DisplayManager
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.net.Uri
import android.os.Looper
import android.provider.MediaStore
import android.util.Size
import android.view.GestureDetector
import android.view.Gravity
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.view.View
import android.view.ViewOutlineProvider
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.widget.FrameLayout
import android.widget.HorizontalScrollView
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ProgressBar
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
import androidx.camera.core.Preview
import androidx.camera.core.UseCaseGroup
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.video.MediaStoreOutputOptions
import androidx.camera.video.Recorder
import androidx.camera.video.Recording
import androidx.camera.video.VideoCapture
import androidx.camera.video.VideoRecordEvent
import androidx.camera.view.PreviewView
import androidx.core.util.Consumer
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot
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

// Lightweight viewfinder overlay: rule-of-thirds 3x3 grid + accelerometer horizon level bar.
private class GridLevelView(context: Context) : View(context) {
    private val d = resources.displayMetrics.density
    private val gridPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#40FFFFFF")
        strokeWidth = d
    }
    private val tickPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#66FFFFFF")
        strokeWidth = 1.5f * d
        strokeCap = Paint.Cap.ROUND
    }
    private val levelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        strokeCap = Paint.Cap.ROUND
    }
    private var smoothTilt = 0f
    private var hasLevel = false

    fun updateAccel(ax: Float, ay: Float) {
        val planar = hypot(ax.toDouble(), ay.toDouble()).toFloat()
        if (planar < 3.0f) {
            if (hasLevel) {
                hasLevel = false
                invalidate()
            }
            return
        }
        val raw = Math.toDegrees(atan2(ax.toDouble(), ay.toDouble()))
        val tilt = (((raw + 45.0) % 90.0 + 90.0) % 90.0 - 45.0).toFloat()
        smoothTilt = if (!hasLevel) tilt else smoothTilt + 0.18f * (tilt - smoothTilt)
        hasLevel = true
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= 0f || h <= 0f) return
        // Rule-of-thirds lines
        canvas.drawLine(w / 3f, 0f, w / 3f, h, gridPaint)
        canvas.drawLine(w * 2f / 3f, 0f, w * 2f / 3f, h, gridPaint)
        canvas.drawLine(0f, h / 3f, w, h / 3f, gridPaint)
        canvas.drawLine(0f, h * 2f / 3f, w, h * 2f / 3f, gridPaint)

        // Center horizon level
        if (!hasLevel) return
        val cx = w / 2f
        val cy = h / 2f
        val barHalf = 34f * d
        val tickGap = 42f * d
        val tickLen = 10f * d
        canvas.drawLine(cx - tickGap - tickLen, cy, cx - tickGap, cy, tickPaint)
        canvas.drawLine(cx + tickGap, cy, cx + tickGap + tickLen, cy, tickPaint)

        val level = abs(smoothTilt) <= 1.2f
        levelPaint.color = if (level) Color.parseColor("#34D399") else Color.parseColor("#CCFFFFFF")
        levelPaint.strokeWidth = if (level) 2.5f * d else 1.5f * d
        canvas.save()
        canvas.rotate(if (level) 0f else smoothTilt, cx, cy)
        canvas.drawLine(cx - barHalf, cy, cx + barHalf, cy, levelPaint)
        canvas.restore()
    }
}

class MainActivity : ComponentActivity() {
    // Palette: dark glass camera chrome with warm amber accents and crimson video shutter.
    private val colAmber = Color.parseColor("#FFB300")
    private val colRed = Color.parseColor("#FF3B30")
    private val colGreen = Color.parseColor("#34C759")
    private val colGlass = Color.parseColor("#B8101014")
    private val colDock = Color.parseColor("#CC09090C")
    private val colPillOff = Color.parseColor("#26FFFFFF")
    private val colBorder = Color.parseColor("#30FFFFFF")
    private val colMuted = Color.parseColor("#99FFFFFF")

    private lateinit var previewView: PreviewView
    private lateinit var focusRing: View
    private lateinit var focusEvLabel: TextView
    private lateinit var aeAfLockBadge: TextView
    private var focusLocked = false
    private var evDragStartY = 0f
    private var evDragStartIdx = 0
    private var evDragging = false
    private val focusHideTask = Runnable {
        if (!focusLocked) {
            focusRing.animate().alpha(0f).setDuration(250).withEndAction {
                if (!focusLocked) {
                    focusRing.visibility = View.GONE
                    focusEvLabel.visibility = View.GONE
                }
            }.start()
            focusEvLabel.animate().alpha(0f).setDuration(250).start()
        }
    }
    private lateinit var status: TextView
    private lateinit var shutterRing: FrameLayout
    private lateinit var shutterInner: View
    private lateinit var galleryThumb: ImageView
    private var lastMediaUri: Uri? = null
    private var lastMediaMime: String = "image/*"
    private lateinit var leftAction: TextView
    private lateinit var gridOverlay: GridLevelView
    private lateinit var infoButton: TextView
    private lateinit var gridButton: TextView
    private lateinit var importButton: TextView
    private lateinit var enhButton: TextView
    private lateinit var lookButton: TextView
    private lateinit var flashButton: TextView
    private lateinit var proButton: TextView
    private var flashMode = ImageCapture.FLASH_MODE_OFF
    private var torchOn = false
    private lateinit var modeScroll: HorizontalScrollView
    private val modeTabs = HashMap<Shot, TextView>()
    private lateinit var cropLabel: TextView
    private lateinit var cropBar: SeekBar
    private lateinit var cropRow: LinearLayout
    private lateinit var lightLabel: TextView
    private lateinit var lightBar: SeekBar
    private lateinit var lightRow: LinearLayout
    private lateinit var proPanel: LinearLayout
    private lateinit var isoLabel: TextView
    private lateinit var isoBar: SeekBar
    private lateinit var shutterLabel: TextView
    private lateinit var shutterBar: SeekBar
    private lateinit var focusLabel: TextView
    private lateinit var focusBar: SeekBar
    private lateinit var importBar: ProgressBar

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
    private var showGrid = true
    private var levelRegistered = false
    private val levelListener = object : SensorEventListener {
        override fun onSensorChanged(e: SensorEvent) {
            if (showGrid) gridOverlay.updateAccel(e.values[0], e.values[1])
        }
        override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}
    }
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
    private var enhance = Enhance.LIGHT
    private var shot = Shot.VIDEO
    private var photo: ImageCapture? = null
    private var busy = false // a photo capture or merge is running
    private var look = Look.NONE
    private var shutterReady = false

    private var importing = false
    private var phase = ""
    private var progressSource: (() -> Int)? = null
    private val handler = Handler(Looper.getMainLooper())

    private fun dp(v: Int): Int = (v * resources.displayMetrics.density).toInt()

    private fun pillBg(fill: Int, stroke: Int = colBorder, radiusDp: Int = 20): GradientDrawable =
        GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = dp(radiusDp).toFloat()
            setColor(fill)
            setStroke(dp(1), stroke)
        }

    private fun makePill(label: String, onClick: () -> Unit): TextView = TextView(this).apply {
        text = label
        textSize = 11.5f
        typeface = Typeface.create("sans-serif-medium", Typeface.BOLD)
        setTextColor(Color.WHITE)
        gravity = Gravity.CENTER
        setPadding(dp(12), dp(7), dp(12), dp(7))
        background = pillBg(colPillOff)
        setOnClickListener { onClick() }
    }

    private fun stylePill(view: TextView, active: Boolean, accent: Int = colAmber) {
        if (active) {
            val tintFill = Color.argb(56, Color.red(accent), Color.green(accent), Color.blue(accent))
            view.background = pillBg(tintFill, accent)
            view.setTextColor(accent)
        } else {
            view.background = pillBg(colPillOff, colBorder)
            view.setTextColor(Color.WHITE)
        }
    }

    private fun makeSlider(minVal: Int, maxVal: Int, initVal: Int, onChange: (Int, Boolean) -> Unit): SeekBar =
        SeekBar(this).apply {
            min = minVal
            max = maxVal
            progress = initVal
            progressTintList = ColorStateList.valueOf(colAmber)
            thumbTintList = ColorStateList.valueOf(Color.WHITE)
            progressBackgroundTintList = ColorStateList.valueOf(Color.parseColor("#44FFFFFF"))
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(bar: SeekBar, value: Int, fromUser: Boolean) = onChange(value, fromUser)
                override fun onStartTrackingTouch(bar: SeekBar) {}
                override fun onStopTrackingTouch(bar: SeekBar) {}
            })
        }

    private fun makeSliderLabel(initText: String, accent: Boolean = false): TextView = TextView(this).apply {
        text = initText
        textSize = 11.5f
        typeface = Typeface.MONOSPACE
        setTextColor(if (accent) colAmber else Color.WHITE)
        minWidth = dp(92)
        setPadding(dp(4), 0, dp(8), 0)
    }

    private fun updateShutterVisual() {
        val isVideo = shot == Shot.VIDEO
        val isRec = recording != null
        val ringDrawable = GradientDrawable().apply {
            shape = GradientDrawable.OVAL
            setColor(Color.TRANSPARENT)
            setStroke(dp(3), if (shutterReady && !busy) Color.WHITE else Color.parseColor("#55FFFFFF"))
        }
        shutterRing.background = ringDrawable
        shutterRing.isEnabled = shutterReady && !busy
        shutterRing.alpha = if (shutterReady && !busy) 1f else 0.45f

        val innerSize = if (isRec) dp(28) else dp(56)
        val lp = FrameLayout.LayoutParams(innerSize, innerSize, Gravity.CENTER)
        shutterInner.layoutParams = lp
        shutterInner.background = GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = if (isRec) dp(8).toFloat() else dp(28).toFloat()
            setColor(if (isVideo) colRed else Color.WHITE)
        }
    }

    private fun updateModeTabs() {
        for ((mode, tab) in modeTabs) {
            val active = mode == shot
            tab.setTextColor(if (active) colAmber else colMuted)
            tab.background = if (active) pillBg(Color.parseColor("#29FFB300"), colAmber, 16) else null
        }
        modeTabs[shot]?.let { tab ->
            modeScroll.post {
                val targetX = tab.left - (modeScroll.width - tab.width) / 2
                modeScroll.smoothScrollTo(max(0, targetX), 0)
            }
        }
    }

    private fun selectMode(target: Shot) {
        if (recording != null || busy || target == shot) return
        val wasTeleport = shot == Shot.TELEPORT
        shot = target
        updateModeTabs()
        rebind()
        if (wasTeleport) camera?.cameraControl?.setZoomRatio(1.0f)
    }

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
        showLeftAction()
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

    // While importing, the IMPORT pill becomes CANCEL and the slim bar at the top tracks progress.
    private fun setImporting(on: Boolean) {
        importing = on
        if (!on) meter.stop()
        importButton.isEnabled = true
        importButton.text = if (on) "CANCEL" else "IMPORT"
        stylePill(importButton, on, colRed)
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
        val enhanceNow = enhance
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
                importButton.isEnabled = false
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
        showGrid = prefs.getBoolean("grid", true)
        flashMode = prefs.getInt("flash", ImageCapture.FLASH_MODE_OFF).let {
            if (it == ImageCapture.FLASH_MODE_AUTO || it == ImageCapture.FLASH_MODE_ON) it
            else ImageCapture.FLASH_MODE_OFF
        }
        cropPct = prefs.getInt("crop", 10)
        blurPct = prefs.getInt("blur", 65)
        teleportZoom = prefs.getInt("teleport_zoom", 20).coerceIn(15, 60)
        enhance = Enhance.entries.getOrElse(prefs.getInt("enhance", 1)) { Enhance.LIGHT }
        look = Look.entries.getOrElse(prefs.getInt("look", 0)) { Look.NONE }

        previewView = PreviewView(this).apply { scaleType = PreviewView.ScaleType.FIT_CENTER }
        gridOverlay = GridLevelView(this).apply {
            isClickable = false
            visibility = if (showGrid) View.VISIBLE else View.GONE
        }

        focusRing = View(this).apply {
            background = GradientDrawable().apply {
                shape = GradientDrawable.OVAL
                setColor(Color.TRANSPARENT)
                setStroke(dp(2), colAmber)
            }
            visibility = View.GONE
            isClickable = false
        }

        focusEvLabel = TextView(this).apply {
            textSize = 11f
            typeface = Typeface.create("sans-serif-medium", Typeface.BOLD)
            setTextColor(colAmber)
            background = pillBg(colGlass, colBorder, 10)
            setPadding(dp(8), dp(2), dp(8), dp(2))
            visibility = View.GONE
        }

        aeAfLockBadge = TextView(this).apply {
            text = "AE/AF LOCK  ✕"
            textSize = 11f
            letterSpacing = 0.05f
            typeface = Typeface.create("sans-serif-medium", Typeface.BOLD)
            setTextColor(Color.BLACK)
            background = pillBg(colAmber, colAmber, 14)
            setPadding(dp(12), dp(5), dp(12), dp(5))
            visibility = View.GONE
            setOnClickListener { clearFocusLock() }
        }

        status = TextView(this).apply {
            textSize = 11.5f
            typeface = Typeface.MONOSPACE
            setTextColor(Color.WHITE)
            background = pillBg(colGlass, colBorder, 14)
            setPadding(dp(14), dp(10), dp(14), dp(10))
            visibility = View.GONE
        }

        // Top bar pills: INFO | GRID | LOOK | ENH | IMPORT
        infoButton = makePill("INFO") {
            showInfo = !showInfo
            prefs.edit().putBoolean("info", showInfo).apply()
            stylePill(infoButton, showInfo)
            render()
        }
        stylePill(infoButton, showInfo)

        gridButton = makePill("GRID") {
            showGrid = !showGrid
            prefs.edit().putBoolean("grid", showGrid).apply()
            gridOverlay.visibility = if (showGrid) View.VISIBLE else View.GONE
            stylePill(gridButton, showGrid)
            syncLevelSensor(showGrid)
        }
        stylePill(gridButton, showGrid)

        lookButton = makePill(if (look == Look.NONE) "LOOK" else look.label) {
            look = look.next()
            prefs.edit().putInt("look", look.ordinal).apply()
            lookButton.text = if (look == Look.NONE) "LOOK" else look.label
            stylePill(lookButton, look != Look.NONE)
            processor?.look = look
        }
        stylePill(lookButton, look != Look.NONE)

        enhButton = makePill("ENH " + enhance.label) {
            enhance = enhance.next()
            prefs.edit().putInt("enhance", enhance.ordinal).apply()
            enhButton.text = "ENH " + enhance.label
            stylePill(enhButton, enhance != Enhance.OFF)
        }
        stylePill(enhButton, enhance != Enhance.OFF)

        importButton = makePill("IMPORT") {
            if (importing) cancelImport()
            else pickVideo.launch(
                PickVisualMediaRequest.Builder().setMediaType(ActivityResultContracts.PickVisualMedia.VideoOnly).build()
            )
        }

        // Quick gallery thumbnail (opens last saved Steady photo/video)
        galleryThumb = ImageView(this).apply {
            scaleType = ImageView.ScaleType.CENTER_CROP
            background = pillBg(colGlass, colBorder, 12)
            foreground = GradientDrawable().apply {
                setColor(Color.TRANSPARENT)
                setStroke(dp(1), Color.parseColor("#66FFFFFF"))
                cornerRadius = dp(12).toFloat()
            }
            outlineProvider = object : ViewOutlineProvider() {
                override fun getOutline(view: View, outline: Outline) {
                    outline.setRoundRect(0, 0, view.width, view.height, dp(12).toFloat())
                }
            }
            clipToOutline = true
            alpha = 0.45f
            setOnClickListener { openLastMedia() }
        }

        // Bottom left action: STAB ON/OFF in VIDEO, quick 2x/3x/4x/6x preset in TELEPORT.
        leftAction = makePill("STAB ON") {
            if (shot == Shot.VIDEO) {
                processor?.let { it.enabled = !it.enabled }
                showLeftAction()
            } else if (shot == Shot.TELEPORT) {
                val nextPreset = when {
                    teleportZoom < 20 -> 20
                    teleportZoom < 30 -> 30
                    teleportZoom < 40 -> 40
                    teleportZoom < 60 -> 60
                    else -> 20
                }
                cropBar.progress = nextPreset
                setTeleportZoom(nextPreset)
                showLeftAction()
            }
        }

        // Center circular flagship shutter button
        shutterInner = View(this)
        shutterRing = FrameLayout(this).apply {
            addView(shutterInner)
            setOnClickListener {
                if (!shutterReady || busy) return@setOnClickListener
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
        updateShutterVisual()

        // Bottom right action: PRO ON/OFF
        flashButton = makePill("⚡ OFF") { toggleFlashOrTorch() }

        proButton = makePill("PRO") {
            proOn = !proOn
            updateProVisibility()
            applyPro()
        }
        proButton.isEnabled = false
        proButton.alpha = 0.4f

        // Sliders
        cropLabel = makeSliderLabel("Crop $cropPct%")
        cropBar = makeSlider(2, 30, cropPct) { value, fromUser ->
            if (!fromUser) return@makeSlider
            when (shot) {
                Shot.PORTRAIT -> setBlur(value)
                Shot.TELEPORT -> {
                    setTeleportZoom(value)
                    showLeftAction()
                }
                else -> setCrop(value)
            }
        }
        cropBar.isEnabled = false
        setCrop(cropPct)

        lightLabel = makeSliderLabel("EV +0.0")
        lightBar = makeSlider(-12, 12, 0) { value, fromUser ->
            if (fromUser) camera?.cameraControl?.setExposureCompensationIndex(value)
            showLight(value)
        }
        lightBar.isEnabled = false
        showLight(0)

        isoLabel = makeSliderLabel("ISO AUTO", accent = true)
        isoBar = makeSlider(0, 100, 0) { _, fromUser -> if (fromUser) applyPro() else updateProLabels() }

        shutterLabel = makeSliderLabel("Shutter AUTO", accent = true)
        shutterBar = makeSlider(0, 100, 0) { _, fromUser -> if (fromUser) applyPro() else updateProLabels() }

        focusLabel = makeSliderLabel("Focus AF", accent = true)
        focusBar = makeSlider(0, 100, 0) { _, fromUser -> if (fromUser) applyPro() else updateProLabels() }

        importBar = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 100
            progressTintList = ColorStateList.valueOf(colAmber)
            visibility = View.GONE
        }

        // Horizontal 1-tap mode rail
        val modeRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(16), dp(4), dp(16), dp(4))
            for (m in Shot.entries) {
                val tab = TextView(context).apply {
                    text = m.label
                    textSize = 12f
                    typeface = Typeface.create("sans-serif-medium", Typeface.BOLD)
                    letterSpacing = 0.06f
                    setPadding(dp(14), dp(6), dp(14), dp(6))
                    setOnClickListener { selectMode(m) }
                }
                modeTabs[m] = tab
                val lp = LinearLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT)
                lp.marginEnd = dp(6)
                addView(tab, lp)
            }
        }
        modeScroll = HorizontalScrollView(this).apply {
            isHorizontalScrollBarEnabled = false
            addView(modeRow)
        }
        updateModeTabs()

        watchGestures()

        // Assemble clean edge-to-edge camera layout
        val topBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            background = pillBg(colGlass, colBorder, 24)
            setPadding(dp(8), dp(6), dp(8), dp(6))
            val gap = dp(4)
            addView(infoButton, LinearLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT).apply { marginEnd = gap })
            addView(gridButton, LinearLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT).apply { marginEnd = gap })
            addView(lookButton, LinearLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT).apply { marginEnd = gap })
            addView(enhButton, LinearLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT).apply { marginEnd = gap })
            addView(importButton, LinearLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT))
        }

        cropRow = LinearLayout(this).apply {
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(16), dp(2), dp(16), dp(2))
            addView(cropLabel)
            addView(cropBar, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
        }

        lightRow = LinearLayout(this).apply {
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(16), dp(2), dp(16), dp(2))
            addView(lightLabel)
            addView(lightBar, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
        }

        proPanel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = pillBg(colGlass, colBorder, 16)
            setPadding(dp(12), dp(8), dp(12), dp(8))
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

        val leftCluster = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            addView(galleryThumb, LinearLayout.LayoutParams(dp(44), dp(44)))
            addView(leftAction, LinearLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT).apply { marginStart = dp(8) })
        }

        val rightCluster = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            addView(flashButton, LinearLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT).apply { marginEnd = dp(6) })
            addView(proButton, LinearLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT))
        }

        val shutterRow = FrameLayout(this).apply {
            setPadding(dp(16), dp(8), dp(16), dp(14))
            addView(leftCluster, FrameLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT, Gravity.START or Gravity.CENTER_VERTICAL))
            addView(shutterRing, FrameLayout.LayoutParams(dp(72), dp(72), Gravity.CENTER))
            addView(rightCluster, FrameLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT, Gravity.END or Gravity.CENTER_VERTICAL))
        }

        val bottomDock = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(colDock)
            setPadding(0, dp(8), 0, dp(8))
            addView(proPanel, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT).apply {
                marginStart = dp(12); marginEnd = dp(12); bottomMargin = dp(6)
            })
            addView(lightRow, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT))
            addView(cropRow, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT))
            addView(modeScroll, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT).apply {
                topMargin = dp(4); bottomMargin = dp(4)
            })
            addView(shutterRow, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT))
        }

        setContentView(FrameLayout(this).apply {
            setBackgroundColor(Color.BLACK)
            fitsSystemWindows = true
            addView(previewView, FrameLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT))
            addView(gridOverlay, FrameLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT))
            addView(focusRing, FrameLayout.LayoutParams(dp(68), dp(68), Gravity.TOP or Gravity.START))
            addView(focusEvLabel, FrameLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT, Gravity.TOP or Gravity.START))
            addView(importBar, FrameLayout.LayoutParams(MATCH_PARENT, dp(4), Gravity.TOP))
            addView(topBar, FrameLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT, Gravity.TOP or Gravity.CENTER_HORIZONTAL).apply {
                topMargin = dp(12)
            })
            addView(aeAfLockBadge, FrameLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT, Gravity.TOP or Gravity.CENTER_HORIZONTAL).apply {
                topMargin = dp(60)
            })
            addView(status, FrameLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT, Gravity.TOP).apply {
                topMargin = dp(62); marginStart = dp(14); marginEnd = dp(14)
            })
            addView(bottomDock, FrameLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT, Gravity.BOTTOM))
        })

        meter.start("launch")
        handler.post(tickPower)
        askPermissions.launch(arrayOf(Manifest.permission.CAMERA, Manifest.permission.RECORD_AUDIO))
    }

    override fun onPause() {
        camera?.cameraControl?.setExposureCompensationIndex(0)
        lightBar.progress = 0
        if (torchOn) {
            torchOn = false
            camera?.cameraControl?.enableTorch(false)
            syncFlashUi()
        }
        clearProCapture()
        super.onPause()
    }

    private fun syncLevelSensor(active: Boolean) {
        val sm = getSystemService(SensorManager::class.java) ?: return
        if (active && !levelRegistered) {
            sm.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)?.let {
                sm.registerListener(levelListener, it, SensorManager.SENSOR_DELAY_UI)
                levelRegistered = true
            }
        } else if (!active && levelRegistered) {
            sm.unregisterListener(levelListener)
            levelRegistered = false
        }
    }

    override fun onStart() {
        super.onStart()
        getSystemService(DisplayManager::class.java).registerDisplayListener(displayListener, handler)
        syncLevelSensor(showGrid)
        refreshGalleryThumb()
        followRotation()
    }

    override fun onStop() {
        recording?.stop()
        syncLevelSensor(false)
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

    private fun render() {
        val lines = if (showInfo) listOf(stabLine, metrics, powerLine, message) else listOf(message)
        status.text = lines.filter { it.isNotEmpty() }.joinToString("\n")
        status.visibility = if (status.text.isEmpty()) View.GONE else View.VISIBLE
    }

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
        teleportZoom = tenths.coerceIn(15, 60)
        prefs.edit().putInt("teleport_zoom", teleportZoom).apply()
        val z = teleportZoom / 10f
        cropLabel.text = "Zoom %.1fx".format(z)
        camera?.cameraInfo?.zoomState?.value?.let {
            camera?.cameraControl?.setZoomRatio(z.coerceIn(it.minZoomRatio, it.maxZoomRatio))
        }
    }

    private fun showLight(index: Int) {
        val step = camera?.cameraInfo?.exposureState?.exposureCompensationStep?.toFloat() ?: 0f
        lightLabel.text = "EV %+.1f".format(index * step)
    }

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
        val canPro = proExposureSupported || proFocusSupported
        proButton.isEnabled = canPro
        proButton.alpha = if (canPro) 1f else 0.35f
        isoBar.isEnabled = proExposureSupported
        shutterBar.isEnabled = proExposureSupported
        focusBar.isEnabled = proFocusSupported
        updateProVisibility()
        applyPro()
    }

    private fun modeUsesSecondarySlider(): Boolean =
        (shot == Shot.VIDEO && processor != null) || shot == Shot.PORTRAIT || shot == Shot.TELEPORT

    private fun updateProVisibility() {
        proButton.text = if (proOn) "PRO ON" else "PRO"
        stylePill(proButton, proOn)
        proPanel.visibility = if (proOn) View.VISIBLE else View.GONE
        lightRow.visibility = if (proOn) View.GONE else View.VISIBLE
        cropRow.visibility = if (!proOn && modeUsesSecondarySlider()) View.VISIBLE else View.GONE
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

    private fun watchGestures() {
        val pinch = ScaleGestureDetector(this, object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
            override fun onScale(detector: ScaleGestureDetector): Boolean {
                evDragging = false
                val cam = camera ?: return true
                val zoom = cam.cameraInfo.zoomState.value ?: return true
                val ratio = zoom.zoomRatio * detector.scaleFactor
                val clamped = if (shot == Shot.TELEPORT) ratio.coerceIn(1.5f, min(6.0f, zoom.maxZoomRatio))
                else ratio.coerceIn(zoom.minZoomRatio, zoom.maxZoomRatio)
                cam.cameraControl.setZoomRatio(clamped)
                if (shot == Shot.TELEPORT) {
                    teleportZoom = (clamped * 10f).toInt().coerceIn(15, 60)
                    cropBar.progress = teleportZoom
                    cropLabel.text = "Zoom %.1fx".format(teleportZoom / 10f)
                    showLeftAction()
                }
                return true
            }
        })
        val tap = GestureDetector(this, object : GestureDetector.SimpleOnGestureListener() {
            override fun onSingleTapUp(e: MotionEvent): Boolean {
                focusAt(e.x, e.y, lock = false)
                return true
            }

            override fun onLongPress(e: MotionEvent) {
                focusAt(e.x, e.y, lock = true)
            }
        })
        previewView.setOnTouchListener { _, event ->
            pinch.onTouchEvent(event)
            tap.onTouchEvent(event)
            if (event.pointerCount == 1 && !pinch.isInProgress && focusRing.visibility == View.VISIBLE) {
                when (event.actionMasked) {
                    MotionEvent.ACTION_DOWN -> {
                        evDragStartY = event.y
                        evDragStartIdx = camera?.cameraInfo?.exposureState?.exposureCompensationIndex ?: 0
                        evDragging = false
                    }
                    MotionEvent.ACTION_MOVE -> {
                        val dy = evDragStartY - event.y
                        if (evDragging || kotlin.math.abs(dy) > dp(14)) {
                            evDragging = true
                            val cam = camera
                            val st = cam?.cameraInfo?.exposureState
                            if (cam != null && st != null && st.isExposureCompensationSupported) {
                                val range = st.exposureCompensationRange
                                val span = max(1, range.upper - range.lower)
                                val delta = (dy / dp(180).toFloat() * span).toInt()
                                val target = (evDragStartIdx + delta).coerceIn(range.lower, range.upper)
                                cam.cameraControl.setExposureCompensationIndex(target)
                                lightBar.progress = target
                                showLight(target)
                                val evVal = target * st.exposureCompensationStep.toFloat()
                                focusEvLabel.text = "%+.1f EV".format(evVal)
                                focusEvLabel.alpha = 1f
                                focusEvLabel.visibility = View.VISIBLE
                                handler.removeCallbacks(focusHideTask)
                                if (!focusLocked) handler.postDelayed(focusHideTask, 1800L)
                            }
                        }
                    }
                    MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> evDragging = false
                }
            }
            true
        }
    }

    private fun clearFocusLock() {
        focusLocked = false
        aeAfLockBadge.visibility = View.GONE
        handler.removeCallbacks(focusHideTask)
        focusRing.visibility = View.GONE
        focusEvLabel.visibility = View.GONE
        camera?.cameraControl?.cancelFocusAndMetering()
    }

    private fun styleFocusRing(color: Int) {
        (focusRing.background as? GradientDrawable)?.setStroke(dp(2), color)
    }

    private fun focusAt(x: Float, y: Float, lock: Boolean) {
        if (proOn && focusBar.progress > 0) {
            Toast.makeText(this, "Manual focus is on", Toast.LENGTH_SHORT).show()
            return
        }
        val cam = camera ?: return
        focusLocked = lock
        aeAfLockBadge.visibility = if (lock) View.VISIBLE else View.GONE
        handler.removeCallbacks(focusHideTask)

        val ringSize = dp(68)
        val rx = (x - ringSize / 2f).coerceIn(0f, max(0f, previewView.width - ringSize.toFloat()))
        val ry = (y - ringSize / 2f).coerceIn(0f, max(0f, previewView.height - ringSize.toFloat()))
        focusRing.animate().cancel()
        focusEvLabel.animate().cancel()
        styleFocusRing(colAmber)
        focusRing.x = rx
        focusRing.y = ry
        focusRing.scaleX = 1.35f
        focusRing.scaleY = 1.35f
        focusRing.alpha = 1f
        focusRing.visibility = View.VISIBLE
        focusRing.animate().scaleX(1f).scaleY(1f).setDuration(180).start()

        val st = cam.cameraInfo.exposureState
        if (st.isExposureCompensationSupported) {
            val evVal = st.exposureCompensationIndex * st.exposureCompensationStep.toFloat()
            focusEvLabel.text = if (lock) "LOCKED  %+.1f EV".format(evVal) else "%+.1f EV".format(evVal)
            focusEvLabel.x = rx
            focusEvLabel.y = (ry + ringSize + dp(6)).coerceAtMost(max(0f, previewView.height - dp(32).toFloat()))
            focusEvLabel.alpha = 1f
            focusEvLabel.visibility = View.VISIBLE
        } else {
            focusEvLabel.visibility = View.GONE
        }

        val z = if (processor?.enabled == true) 1f + cropPct / 100f else 1f
        val cx = previewView.width / 2f
        val cy = previewView.height / 2f
        val point = previewView.meteringPointFactory.createPoint(cx + (x - cx) / z, cy + (y - cy) / z)
        val builder = FocusMeteringAction.Builder(point, FocusMeteringAction.FLAG_AF or FocusMeteringAction.FLAG_AE)
        if (lock) builder.disableAutoCancel()
        val result = cam.cameraControl.startFocusAndMetering(builder.build())
        result.addListener({
            val ok = runCatching { result.get().isFocusSuccessful }.getOrNull() ?: return@addListener
            styleFocusRing(if (lock) colAmber else if (ok) colGreen else colRed)
            if (lock) {
                focusRing.animate().alpha(0.75f).setDuration(250).start()
            } else {
                handler.removeCallbacks(focusHideTask)
                handler.postDelayed(focusHideTask, 1600L)
            }
        }, mainExecutor)
    }

    private fun showLeftAction() {
        when (shot) {
            Shot.VIDEO -> {
                val hasOwn = processor != null
                val on = processor?.enabled != false
                leftAction.visibility = View.VISIBLE
                leftAction.isEnabled = hasOwn
                leftAction.alpha = if (hasOwn) 1f else 0.35f
                leftAction.text = if (!hasOwn) "STAB -" else if (on) "STAB ON" else "STAB OFF"
                stylePill(leftAction, hasOwn && on, colGreen)
            }
            Shot.TELEPORT -> {
                leftAction.visibility = View.VISIBLE
                leftAction.isEnabled = true
                leftAction.alpha = 1f
                leftAction.text = "%.1fx".format(teleportZoom / 10f)
                stylePill(leftAction, true, colAmber)
            }
            else -> {
                leftAction.visibility = View.INVISIBLE
                leftAction.isEnabled = false
            }
        }
        syncFlashUi()
    }

    private fun toggleFlashOrTorch() {
        val cam = camera ?: return
        if (!cam.cameraInfo.hasFlashUnit()) return
        if (shot == Shot.VIDEO) {
            torchOn = !torchOn
            cam.cameraControl.enableTorch(torchOn)
        } else {
            flashMode = when (flashMode) {
                ImageCapture.FLASH_MODE_OFF -> ImageCapture.FLASH_MODE_AUTO
                ImageCapture.FLASH_MODE_AUTO -> ImageCapture.FLASH_MODE_ON
                else -> ImageCapture.FLASH_MODE_OFF
            }
            prefs.edit().putInt("flash", flashMode).apply()
            photo?.flashMode = flashMode
        }
        syncFlashUi()
    }

    private fun syncFlashUi() {
        val hasFlash = camera?.cameraInfo?.hasFlashUnit() == true
        flashButton.isEnabled = hasFlash
        flashButton.alpha = if (hasFlash) 1f else 0.35f
        if (shot == Shot.VIDEO) {
            flashButton.text = if (torchOn && hasFlash) "⚡ ON" else "⚡ OFF"
            stylePill(flashButton, torchOn && hasFlash, colAmber)
        } else {
            flashButton.text = when (flashMode) {
                ImageCapture.FLASH_MODE_AUTO -> "⚡ AUTO"
                ImageCapture.FLASH_MODE_ON -> "⚡ ON"
                else -> "⚡ OFF"
            }
            stylePill(flashButton, hasFlash && flashMode != ImageCapture.FLASH_MODE_OFF, colAmber)
        }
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

    private fun bind(provider: ProcessCameraProvider, allowOwn: Boolean = ownAllowed) {
        cameraProvider = provider
        boundRotation = screenRotation()
        clearFocusLock()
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
            if (torchOn && camera?.cameraInfo?.hasFlashUnit() == true) camera?.cameraControl?.enableTorch(true)
            syncLight()
            syncProLimits()
            stabLine = "Stabilization: ${mode.label}\n" +
                "CameraX says: preview=$previewStab, video=$videoStab\n" +
                hardwareReport() + "\n" + capabilityReport() +
                (lastError?.let { "\nRefused: ${it.message}" } ?: "")
            cropBar.min = 2
            cropBar.max = 30
            cropBar.progress = cropPct
            cropLabel.text = "Crop $cropPct%"
            cropBar.isEnabled = own != null
            updateProVisibility()
            showLeftAction()
            showStatus("")
            shutterReady = true
            updateShutterVisual()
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

    private fun syncLight() {
        camera?.cameraInfo?.exposureState?.let {
            lightBar.min = it.exposureCompensationRange.lower
            lightBar.max = it.exposureCompensationRange.upper
            lightBar.progress = it.exposureCompensationIndex
            lightBar.isEnabled = it.isExposureCompensationSupported
            showLight(it.exposureCompensationIndex)
        }
    }

    private fun bindPhoto(provider: ProcessCameraProvider, selector: CameraSelector) {
        val preview = Preview.Builder().build()
        val info = provider.getCameraInfo(selector)
        val rawSupported = ImageCapture.OUTPUT_FORMAT_RAW in
            ImageCapture.getImageCaptureCapabilities(info).supportedOutputFormats
        val capture = if (shot == Shot.RAW) {
            if (!rawSupported) null
            else ImageCapture.Builder()
                .setOutputFormat(ImageCapture.OUTPUT_FORMAT_RAW)
                .setFlashMode(flashMode)
                .build()
        } else {
            val fastBurst = shot == Shot.TELEPORT || shot == Shot.DETAIL
            ImageCapture.Builder()
                .setCaptureMode(
                    if (fastBurst) ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY
                    else ImageCapture.CAPTURE_MODE_MAXIMIZE_QUALITY
                )
                .setJpegQuality(97)
                .setFlashMode(flashMode)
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
        torchOn = false
        syncLight()
        syncProLimits()
        stabLine = when (shot) {
            Shot.PORTRAIT -> "Photo mode: PORTRAIT (subject bokeh blur)"
            Shot.DETAIL -> "Photo mode: DETAIL (4-frame low-noise burst stack)"
            Shot.TELEPORT -> "Photo mode: TELEPORT (4-frame fast telephoto stack)"
            Shot.RAW -> "Photo mode: RAW (unprocessed DNG)"
            else -> "Photo mode: HDR (normal, then 2 stops darker and brighter)"
        } + "\n" + capabilityReport()
        if (shot == Shot.PORTRAIT) {
            cropBar.min = 10
            cropBar.max = 100
            cropBar.progress = blurPct
            cropLabel.text = "Blur $blurPct%"
            cropBar.isEnabled = true
        } else if (shot == Shot.TELEPORT) {
            cropBar.min = 15
            cropBar.max = 60
            cropBar.progress = teleportZoom
            setTeleportZoom(teleportZoom)
            cropBar.isEnabled = true
        } else {
            cropLabel.text = "Crop $cropPct%"
            cropBar.isEnabled = false
        }
        updateProVisibility()
        showLeftAction()
        shutterReady = capture != null
        updateShutterVisual()
        showStatus(if (shot == Shot.RAW && capture == null) "RAW (DNG) is not supported by CameraX on this phone." else "")
    }

    private fun openLastMedia() {
        val uri = lastMediaUri
        if (uri == null) {
            Toast.makeText(this, "No Steady photos or videos yet", Toast.LENGTH_SHORT).show()
            return
        }
        val intent = Intent(Intent.ACTION_VIEW).apply {
            setDataAndType(uri, lastMediaMime)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        runCatching { startActivity(intent) }.onFailure {
            Toast.makeText(this, "No viewer app found", Toast.LENGTH_SHORT).show()
        }
    }

    private fun refreshGalleryThumb() {
        Thread {
            fun latest(collection: Uri, relPrefix: String, fallbackMime: String): Triple<Uri, String, Long>? {
                val proj = arrayOf(
                    MediaStore.MediaColumns._ID,
                    MediaStore.MediaColumns.MIME_TYPE,
                    MediaStore.MediaColumns.DATE_ADDED,
                )
                val sel = "${MediaStore.MediaColumns.RELATIVE_PATH} LIKE ?"
                val args = arrayOf("$relPrefix%")
                return runCatching {
                    contentResolver.query(
                        collection, proj, sel, args,
                        "${MediaStore.MediaColumns.DATE_ADDED} DESC"
                    )?.use { c ->
                        if (c.moveToFirst()) {
                            val id = c.getLong(0)
                            val mime = c.getString(1) ?: fallbackMime
                            val added = c.getLong(2)
                            Triple(ContentUris.withAppendedId(collection, id), mime, added)
                        } else null
                    }
                }.getOrNull()
            }

            val img = latest(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, "Pictures/Steady", "image/jpeg")
            val vid = latest(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, "Movies/Steady", "video/mp4")
            val best = when {
                img == null -> vid
                vid == null -> img
                img.third >= vid.third -> img
                else -> vid
            }
            val bmp: Bitmap? = best?.let {
                runCatching { contentResolver.loadThumbnail(it.first, Size(128, 128), null) }.getOrNull()
            }
            handler.post {
                lastMediaUri = best?.first
                lastMediaMime = best?.second ?: "image/*"
                if (bmp != null) {
                    galleryThumb.setImageBitmap(bmp)
                    galleryThumb.alpha = 1f
                } else {
                    galleryThumb.setImageDrawable(null)
                    galleryThumb.alpha = 0.45f
                }
            }
        }.start()
    }

    private fun finishPhoto(result: String) {
        busy = false
        updateShutterVisual()
        meter.stop()
        showStatus(result + "\n" + meter.line())
        refreshGalleryThumb()
        followRotation()
    }

    private fun shootDetail() {
        val cap = photo ?: return
        if (busy) return
        busy = true
        updateShutterVisual()
        meter.start("DETAIL")
        BurstShooter(this, cap, handler, mainExecutor, { showStatus(it) }) { finishPhoto(it) }.start()
    }

    private fun shootTeleport() {
        val cap = photo ?: return
        if (busy) return
        busy = true
        updateShutterVisual()
        meter.start("TELEPORT")
        TeleportShooter(this, cap, teleportZoom / 10f, handler, mainExecutor, { showStatus(it) }) { finishPhoto(it) }.start()
    }

    private fun shootRaw() {
        val cap = photo ?: return
        if (busy) return
        busy = true
        updateShutterVisual()
        meter.start("RAW")
        RawShooter(this, cap, handler, mainExecutor, { showStatus(it) }) { finishPhoto(it) }.start()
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
        updateShutterVisual()
        meter.start("HDR")
        HdrShooter(this, cam, cap, handler, mainExecutor, { showStatus(it) }) { finishPhoto(it) }.start()
    }

    private fun shootPortrait() {
        val cap = photo ?: return
        if (busy) return
        busy = true
        updateShutterVisual()
        meter.start("PORTRAIT")
        PortraitShooter(this, cap, blurPct, handler, mainExecutor, { showStatus(it) }) { finishPhoto(it) }.start()
    }

    private fun backCamera(): CameraCharacteristics {
        val cm = getSystemService(CameraManager::class.java)
        return cm.cameraIdList
            .map { cm.getCameraCharacteristics(it) }
            .first { it.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK }
    }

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
                updateShutterVisual()
                showStatus(
                    if (event.hasError()) "Save failed (error ${event.error}): ${event.cause}\n${meter.line()}"
                    else "Saved to Movies/Steady\n${meter.line()}"
                )
                if (!event.hasError()) refreshGalleryThumb()
                followRotation()
            }
        }
        updateShutterVisual()
        meter.start("REC")
    }
}