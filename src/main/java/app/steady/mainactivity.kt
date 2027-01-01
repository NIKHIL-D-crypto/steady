package app.steady

import android.Manifest
import android.content.ClipData
import android.content.ClipboardManager
import android.content.ContentValues
import android.content.pm.ActivityInfo
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.hardware.display.DisplayManager
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.MediaStore
import android.text.method.ScrollingMovementMethod
import android.view.GestureDetector
import android.view.Gravity
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.view.View
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.widget.FrameLayout
import android.widget.HorizontalScrollView
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.SeekBar
import android.widget.TextView
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.FocusMeteringAction
import androidx.camera.video.MediaStoreOutputOptions
import androidx.camera.video.Recording
import androidx.camera.video.VideoRecordEvent
import androidx.camera.view.PreviewView
import kotlin.math.max
import kotlin.math.min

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
    private lateinit var status: TextView
    private lateinit var shutterRing: FrameLayout
    private lateinit var shutterInner: View
    private lateinit var leftAction: TextView
    private lateinit var infoButton: TextView
    private lateinit var importButton: TextView
    private lateinit var enhButton: TextView
    private lateinit var lookButton: TextView
    private lateinit var proButton: TextView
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

    private val pro = ProControls()
    private val prefs by lazy { getSharedPreferences("steady", MODE_PRIVATE) }
    private var showInfo = false
    private var cropPct = 10
    private var blurPct = 65
    private var portraitFocusX = -1f
    private var portraitFocusY = -1f
    private var teleportZoom = 20
    private var defaultOrientation = ActivityInfo.SCREEN_ORIENTATION_UNSPECIFIED
    private var recording: Recording? = null
    private val rawResultCache = RawResultCache()
    private var metrics = ""
    private var message = ""
    private var powerLine = ""
    private val meter by lazy { PowerMeter(this) }
    private var enhance = Enhance.LIGHT
    private var shot = Shot.VIDEO
    private var busy = false // a photo capture or merge is running
    private var look = Look.NONE
    private var shutterReady = false

    private val handler = Handler(Looper.getMainLooper())
    private val session: CameraSession by lazy {
        CameraSession(
            context = this,
            lifecycleOwner = this,
            surfaceProvider = { previewView.surfaceProvider },
            mainExecutor = mainExecutor,
            handler = handler,
            rawResultCache = rawResultCache,
            screenRotation = ::screenRotation,
            onMetrics = { metrics = it; render() },
            onExtensionsUpdated = {
                if (shot == Shot.HDR) {
                    if (!busy && recording == null && session.activeHdrEngine() != session.boundHdrEngine) rebind()
                    else showLeftAction()
                }
                if (showInfo) render()
            },
            onBound = ::onCameraBound,
            onStatus = ::showStatus,
        )
    }
    private val videoImport by lazy {
        VideoImportUi(
            context = this,
            handler = handler,
            onState = { active, canCancel ->
                if (!active) {
                    meter.stop()
                    powerLine = meter.line()
                }
                importButton.isEnabled = canCancel || !active
                importButton.text = if (active) "CANCEL" else "IMPORT"
                stylePill(importButton, active, colRed)
                importBar.visibility = if (active) View.VISIBLE else View.GONE
            },
            onProgress = { importBar.progress = it },
            onStatus = { showStatus(it) },
        )
    }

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
        val wasPortrait = shot == Shot.PORTRAIT
        portraitFocusX = -1f
        portraitFocusY = -1f
        shot = target
        if (wasPortrait) PortraitDepth.release()
        updateModeTabs()
        rebind(keepStatus = false)
        if (wasTeleport) session.camera?.cameraControl?.setZoomRatio(1.0f)
    }

    // Imported videos: pick one, measure its shake, then render a steadied copy into Movies/Steady.
    private val pickVideo =
        registerForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
            if (uri != null) {
                meter.start("IMPORT")
                videoImport.start(uri, cropPct, enhance, look)
            }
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

    // Locks window rotation while recording or shooting a burst so PreviewView never drifts out of sync
    // with a bound camera session that cannot rebind mid-capture.
    private fun updateOrientationLock() {
        val want = if (recording != null || busy) ActivityInfo.SCREEN_ORIENTATION_LOCKED else defaultOrientation
        if (requestedOrientation != want) requestedOrientation = want
    }

    private fun followRotation() {
        if (recording != null || busy || !session.needsRotationRebind()) return
        rebind()
    }

    // Builds the camera again (new orientation, or a different mode), keeping STAB on/off and the zoom.
    private fun rebind(keepStatus: Boolean = true) {
        val keep = if (keepStatus) message else ""
        metrics = ""
        session.rebind(shot, cropPct, look, enhance)
        if (keep.isNotEmpty() && message.isEmpty()) showStatus(keep)
    }

    private val askPermissions =
        registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { granted ->
            if (granted[Manifest.permission.CAMERA] == true) {
                session.start(shot, cropPct, look, enhance)
            } else {
                showStatus("Steady needs camera permission.")
            }
        }

    private var lastCrashLine = ""

    private fun initCrashRecorder() {
        val sp = getSharedPreferences("steady_crash", MODE_PRIVATE)
        val prevExc = sp.getString("last_exc", null)
        val prevStage = sp.getString("portrait_stage", null)
        val parts = ArrayList<String>()
        if (!prevExc.isNullOrBlank()) parts.add(prevExc)
        if (!prevStage.isNullOrBlank()) parts.add("stuck_stage=$prevStage")
        if (parts.isNotEmpty()) {
            lastCrashLine = "Last crash: " + parts.joinToString(" | ")
            sp.edit().remove("last_exc").remove("portrait_stage").commit()
        }
        val prevHandler = Thread.getDefaultUncaughtExceptionHandler()
        Thread.setDefaultUncaughtExceptionHandler { thread, ex ->
            runCatching {
                val top = ex.stackTrace.firstOrNull { it.className.startsWith("app.steady") }
                    ?: ex.stackTrace.firstOrNull()
                val where = top?.let { "${it.fileName}:${it.lineNumber}" } ?: "?"
                val summary = "${ex.javaClass.simpleName}@$where: ${ex.message?.take(120) ?: ""}"
                getSharedPreferences("steady_crash", MODE_PRIVATE)
                    .edit()
                    .putString("last_exc", summary)
                    .commit()
            }
            prevHandler?.uncaughtException(thread, ex)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        initCrashRecorder()
        defaultOrientation = requestedOrientation
        showInfo = prefs.getBoolean("info", false)
        cropPct = prefs.getInt("crop", 10)
        blurPct = prefs.getInt("blur", 65)
        teleportZoom = prefs.getInt("teleport_zoom", 20).coerceIn(15, 60)
        enhance = Enhance.entries.getOrElse(prefs.getInt("enhance", 1)) { Enhance.LIGHT }
        look = Look.entries.getOrElse(prefs.getInt("look", 0)) { Look.NONE }
        session.rawMode = if (prefs.contains("raw_mode")) {
            RawMode.entries.getOrElse(prefs.getInt("raw_mode", 0)) { RawMode.SINGLE }
        } else if (prefs.getBoolean("raw_plus_jpeg", true)) {
            RawMode.PLUS_JPEG
        } else {
            RawMode.SINGLE
        }
        session.preferSteadyStab = prefs.getBoolean("prefer_steady_stab", false)
        session.hdrEngine = HdrEngine.entries.getOrElse(prefs.getInt("hdr_engine", 0)) { HdrEngine.STEADY }

        previewView = PreviewView(this).apply { scaleType = PreviewView.ScaleType.FIT_CENTER }

        status = TextView(this).apply {
            textSize = 11f
            typeface = Typeface.MONOSPACE
            setTextColor(Color.WHITE)
            background = pillBg(colGlass, colBorder, 14)
            setPadding(dp(14), dp(10), dp(14), dp(10))
            maxLines = 22
            isVerticalScrollBarEnabled = true
            movementMethod = ScrollingMovementMethod()
            setOnLongClickListener {
                val txt = text?.toString().orEmpty()
                if (txt.isNotEmpty()) {
                    val cm = getSystemService(ClipboardManager::class.java)
                    cm?.setPrimaryClip(ClipData.newPlainText("Steady Info", txt))
                    Toast.makeText(this@MainActivity, "Copied info to clipboard", Toast.LENGTH_SHORT).show()
                }
                true
            }
            visibility = View.GONE
        }

        // Top bar pills: INFO | LOOK | ENH | IMPORT
        infoButton = makePill("INFO") {
            showInfo = !showInfo
            prefs.edit().putBoolean("info", showInfo).apply()
            stylePill(infoButton, showInfo)
            render()
        }
        stylePill(infoButton, showInfo)

        lookButton = makePill(if (look == Look.NONE) "LOOK" else look.label) {
            look = look.next()
            prefs.edit().putInt("look", look.ordinal).apply()
            lookButton.text = if (look == Look.NONE) "LOOK" else look.label
            stylePill(lookButton, look != Look.NONE)
            session.processor?.look = look
        }
        stylePill(lookButton, look != Look.NONE)

        enhButton = makePill("ENH " + enhance.label) {
            enhance = enhance.next()
            prefs.edit().putInt("enhance", enhance.ordinal).apply()
            enhButton.text = "ENH " + enhance.label
            stylePill(enhButton, enhance != Enhance.OFF)
            session.processor?.enhance = enhance
        }
        stylePill(enhButton, enhance != Enhance.OFF)

        importButton = makePill("IMPORT") {
            if (videoImport.active) videoImport.cancel()
            else pickVideo.launch(
                PickVisualMediaRequest.Builder().setMediaType(ActivityResultContracts.PickVisualMedia.VideoOnly).build()
            )
        }

        // Bottom left action: STAB in VIDEO, zoom preset in TELEPORT, HDR engine in HDR, RAW+JPG toggle in RAW.
        leftAction = makePill("STAB ON") {
            if (recording != null || busy) return@makePill
            when (shot) {
                Shot.VIDEO -> {
                    val p = session.processor
                    if (p != null) {
                        if (p.enabled) {
                            p.enabled = false
                            showLeftAction()
                        } else if (session.osStabAvailable) {
                            session.preferSteadyStab = false
                            prefs.edit().putBoolean("prefer_steady_stab", false).apply()
                            rebind(keepStatus = false)
                        } else {
                            p.enabled = true
                            showLeftAction()
                        }
                    } else if (session.osStabAvailable && session.ownAllowed) {
                        session.preferSteadyStab = true
                        prefs.edit().putBoolean("prefer_steady_stab", true).apply()
                        rebind(keepStatus = false)
                    }
                }
                Shot.TELEPORT -> {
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
                Shot.HDR -> {
                    val opts = session.availableHdrEngines()
                    if (opts.size > 1) {
                        val cur = opts.indexOf(session.boundHdrEngine).coerceAtLeast(0)
                        session.hdrEngine = opts[(cur + 1) % opts.size]
                        prefs.edit().putInt("hdr_engine", session.hdrEngine.ordinal).apply()
                        rebind(keepStatus = false)
                    }
                }
                Shot.RAW -> {
                    val opts = session.availableRawModes()
                    if (opts.size > 1) {
                        val cur = opts.indexOf(session.boundRawMode).coerceAtLeast(0)
                        session.rawMode = opts[(cur + 1) % opts.size]
                        prefs.edit().putInt("raw_mode", session.rawMode.ordinal).apply()
                        rebind(keepStatus = false)
                    }
                }
                Shot.PORTRAIT -> {
                    if (portraitFocusX >= 0f) {
                        portraitFocusX = -1f
                        portraitFocusY = -1f
                        showLeftAction()
                        Toast.makeText(this, "Portrait focus: Auto", Toast.LENGTH_SHORT).show()
                    }
                }
                else -> {}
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
        proButton = makePill("PRO") {
            pro.enabled = !pro.enabled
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
            if (fromUser) session.camera?.cameraControl?.setExposureCompensationIndex(value)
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
            val gap = dp(6)
            addView(infoButton, LinearLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT).apply { marginEnd = gap })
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

        val shutterRow = FrameLayout(this).apply {
            setPadding(dp(24), dp(8), dp(24), dp(14))
            addView(leftAction, FrameLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT, Gravity.START or Gravity.CENTER_VERTICAL))
            addView(shutterRing, FrameLayout.LayoutParams(dp(72), dp(72), Gravity.CENTER))
            addView(proButton, FrameLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT, Gravity.END or Gravity.CENTER_VERTICAL))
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
            addView(importBar, FrameLayout.LayoutParams(MATCH_PARENT, dp(4), Gravity.TOP))
            addView(topBar, FrameLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT, Gravity.TOP or Gravity.CENTER_HORIZONTAL).apply {
                topMargin = dp(12)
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
        portraitFocusX = -1f
        portraitFocusY = -1f
        session.camera?.cameraControl?.setExposureCompensationIndex(0)
        lightBar.progress = 0
        pro.clear(session.camera)
        super.onPause()
    }

    override fun onStart() {
        super.onStart()
        getSystemService(DisplayManager::class.java).registerDisplayListener(displayListener, handler)
        followRotation()
    }

    override fun onStop() {
        recording?.stop()
        if (requestedOrientation != defaultOrientation) requestedOrientation = defaultOrientation
        getSystemService(DisplayManager::class.java).unregisterDisplayListener(displayListener)
        super.onStop()
    }

    override fun onDestroy() {
        PortraitDepth.release()
        videoImport.release()
        handler.removeCallbacksAndMessages(null)
        rawResultCache.clear()
        session.release()
        super.onDestroy()
    }

    private fun render() {
        val visibleMsg = if (showInfo) {
            message
        } else {
            message.lineSequence()
                .filterNot { it.startsWith("Profile(") }
                .joinToString("\n")
                .trim()
        }
        val lines = if (showInfo) {
            listOf(lastCrashLine, session.stabLine, session.extensionsLine, metrics, powerLine, visibleMsg, "(long-press info to copy)")
        } else {
            listOf(lastCrashLine, visibleMsg)
        }
        status.text = lines.filter { it.isNotEmpty() }.joinToString("\n")
        status.visibility = if (status.text.isEmpty()) View.GONE else View.VISIBLE
    }

    private fun showStatus(msg: String) {
        message = msg
        render()
    }

    private fun setCrop(pct: Int) {
        cropPct = pct
        prefs.edit().putInt("crop", pct).apply()
        cropLabel.text = "Crop $pct%"
        session.processor?.zoom = 1f + pct / 100f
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
        session.camera?.cameraInfo?.zoomState?.value?.let {
            session.camera?.cameraControl?.setZoomRatio(z.coerceIn(it.minZoomRatio, it.maxZoomRatio))
        }
    }

    private fun showLight(index: Int) {
        val step = session.camera?.cameraInfo?.exposureState?.exposureCompensationStep?.toFloat() ?: 0f
        lightLabel.text = "EV %+.1f".format(index * step)
    }

    private fun syncProLimits() {
        pro.syncLimits(runCatching { CameraDiagnostics.backCamera(this, session.camera) }.getOrNull())
        proButton.isEnabled = pro.supported
        proButton.alpha = if (pro.supported) 1f else 0.35f
        isoBar.isEnabled = pro.exposureSupported
        shutterBar.isEnabled = pro.exposureSupported
        focusBar.isEnabled = pro.focusSupported
        updateProVisibility()
        applyPro()
    }

    private fun modeUsesSecondarySlider(): Boolean =
        (shot == Shot.VIDEO && session.processor != null) || shot == Shot.PORTRAIT || shot == Shot.TELEPORT

    private fun updateProVisibility() {
        proButton.text = if (pro.enabled) "PRO ON" else "PRO"
        stylePill(proButton, pro.enabled)
        proPanel.visibility = if (pro.enabled) View.VISIBLE else View.GONE
        lightRow.visibility = if (pro.enabled) View.GONE else View.VISIBLE
        cropRow.visibility = if (!pro.enabled && modeUsesSecondarySlider()) View.VISIBLE else View.GONE
    }

    private fun updateProLabels() {
        val isoPos = isoBar.progress
        val shutterPos = shutterBar.progress
        isoLabel.text = pro.isoLabel(isoPos, shutterPos)
        shutterLabel.text = pro.shutterLabel(isoPos, shutterPos)
        focusLabel.text = pro.focusLabel(focusBar.progress)
    }

    private fun applyPro() {
        updateProLabels()
        pro.apply(session.camera, shot, isoBar.progress, shutterBar.progress, focusBar.progress)
    }

    private fun watchGestures() {
        val pinch = ScaleGestureDetector(this, object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
            override fun onScale(detector: ScaleGestureDetector): Boolean {
                val cam = session.camera ?: return true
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
        if (shot == Shot.PORTRAIT && previewView.width > 0 && previewView.height > 0) {
            val vw = previewView.width.toFloat()
            val vh = previewView.height.toFloat()
            val resInfo = session.photo?.resolutionInfo
            val res = resInfo?.resolution
            val rot = resInfo?.rotationDegrees ?: 0
            val imgAspect = if (res != null && res.width > 0 && res.height > 0) {
                val upW = if (rot == 90 || rot == 270) res.height else res.width
                val upH = if (rot == 90 || rot == 270) res.width else res.height
                upW.toFloat() / upH.toFloat()
            } else {
                if (vw >= vh) 4f / 3f else 3f / 4f
            }
            val viewAspect = vw / vh
            val dispW: Float
            val dispH: Float
            val left: Float
            val top: Float
            if (viewAspect > imgAspect) {
                dispH = vh
                dispW = vh * imgAspect
                left = (vw - dispW) * 0.5f
                top = 0f
            } else {
                dispW = vw
                dispH = vw / imgAspect
                left = 0f
                top = (vh - dispH) * 0.5f
            }
            portraitFocusX = ((x - left) / dispW).coerceIn(0f, 1f)
            portraitFocusY = ((y - top) / dispH).coerceIn(0f, 1f)
            showLeftAction()
        }
        if (pro.enabled && focusBar.progress > 0) {
            Toast.makeText(this, if (shot == Shot.PORTRAIT) "Depth focus locked (manual AF)" else "Manual focus is on", Toast.LENGTH_SHORT).show()
            return
        }
        val cam = session.camera ?: return
        val z = if (session.processor?.enabled == true) 1f + cropPct / 100f else 1f
        val cx = previewView.width / 2f
        val cy = previewView.height / 2f
        val point = previewView.meteringPointFactory.createPoint(cx + (x - cx) / z, cy + (y - cy) / z)
        val result = cam.cameraControl.startFocusAndMetering(FocusMeteringAction.Builder(point).build())
        result.addListener({
            val ok = runCatching { result.get().isFocusSuccessful }.getOrNull() ?: return@addListener
            val msg = if (shot == Shot.PORTRAIT) {
                if (ok) "Depth focus locked" else "Depth locked (AF missed)"
            } else {
                if (ok) "Focused" else "Could not focus"
            }
            Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()
        }, mainExecutor)
    }

    private fun showLeftAction() {
        when (shot) {
            Shot.VIDEO -> {
                val hasOwn = session.processor != null
                val on = session.processor?.enabled != false
                val canSwitch = session.osStabAvailable && session.ownAllowed
                leftAction.visibility = View.VISIBLE
                leftAction.isEnabled = hasOwn || canSwitch
                leftAction.alpha = if (hasOwn || canSwitch) 1f else 0.35f
                when {
                    hasOwn -> {
                        leftAction.text = if (canSwitch) {
                            if (on) "STEADY ON" else "STEADY OFF"
                        } else {
                            if (on) "STAB ON" else "STAB OFF"
                        }
                        stylePill(leftAction, on, colGreen)
                    }
                    session.boundStab == Stab.OS_BOTH || session.boundStab == Stab.OS_VIDEO -> {
                        leftAction.text = "OS EIS"
                        stylePill(leftAction, true, colAmber)
                    }
                    else -> {
                        leftAction.text = "STAB -"
                        stylePill(leftAction, false, colGreen)
                    }
                }
            }
            Shot.TELEPORT -> {
                leftAction.visibility = View.VISIBLE
                leftAction.isEnabled = true
                leftAction.alpha = 1f
                leftAction.text = "%.1fx".format(teleportZoom / 10f)
                stylePill(leftAction, true, colAmber)
            }
            Shot.HDR -> {
                val opts = session.availableHdrEngines()
                if (opts.size > 1) {
                    leftAction.visibility = View.VISIBLE
                    leftAction.isEnabled = true
                    leftAction.alpha = 1f
                    leftAction.text = session.boundHdrEngine.label
                    stylePill(leftAction, session.boundHdrEngine != HdrEngine.STEADY, colAmber)
                } else {
                    leftAction.visibility = View.INVISIBLE
                    leftAction.isEnabled = false
                }
            }
            Shot.RAW -> {
                val opts = session.availableRawModes()
                if (opts.size > 1) {
                    leftAction.visibility = View.VISIBLE
                    leftAction.isEnabled = true
                    leftAction.alpha = 1f
                    leftAction.text = session.boundRawMode.label
                    stylePill(leftAction, session.boundRawMode != RawMode.SINGLE, colAmber)
                } else {
                    leftAction.visibility = View.INVISIBLE
                    leftAction.isEnabled = false
                }
            }
            Shot.PORTRAIT -> {
                val tapped = portraitFocusX >= 0f
                leftAction.visibility = View.VISIBLE
                leftAction.isEnabled = tapped
                leftAction.alpha = if (tapped) 1f else 0.7f
                leftAction.text = if (tapped) "TAP FOCUS" else "AUTO FOCUS"
                stylePill(leftAction, tapped, colAmber)
            }
            else -> {
                leftAction.visibility = View.INVISIBLE
                leftAction.isEnabled = false
            }
        }
    }

    private fun onCameraBound() {
        syncLight()
        syncProLimits()
        when (shot) {
            Shot.VIDEO -> {
                cropBar.min = 2
                cropBar.max = 30
                cropBar.progress = cropPct
                cropLabel.text = "Crop $cropPct%"
                cropBar.isEnabled = session.processor != null
            }
            Shot.PORTRAIT -> {
                cropBar.min = 10
                cropBar.max = 100
                cropBar.progress = blurPct
                cropLabel.text = "Blur $blurPct%"
                cropBar.isEnabled = true
            }
            Shot.TELEPORT -> {
                cropBar.min = 15
                cropBar.max = 60
                cropBar.progress = teleportZoom
                setTeleportZoom(teleportZoom)
                cropBar.isEnabled = true
            }
            else -> {
                cropLabel.text = "Crop $cropPct%"
                cropBar.isEnabled = false
            }
        }
        updateProVisibility()
        showLeftAction()
        shutterReady = (shot == Shot.VIDEO) || (session.photo != null)
        updateShutterVisual()
        showStatus(if (shot == Shot.RAW && session.photo == null) "RAW (DNG) is not supported by CameraX on this phone." else "")
    }

    private fun syncLight() {
        session.camera?.cameraInfo?.exposureState?.let {
            lightBar.min = it.exposureCompensationRange.lower
            lightBar.max = it.exposureCompensationRange.upper
            lightBar.progress = it.exposureCompensationIndex
            lightBar.isEnabled = it.isExposureCompensationSupported
            showLight(it.exposureCompensationIndex)
        }
    }

    private fun finishPhoto(result: String) {
        busy = false
        updateOrientationLock()
        updateShutterVisual()
        meter.stop()
        powerLine = meter.line()
        showStatus(result)
        followRotation()
    }

    private fun shootDetail() {
        val cap = session.photo ?: return
        if (busy) return
        busy = true
        updateOrientationLock()
        updateShutterVisual()
        meter.start("DETAIL")
        BurstShooter(this, cap, handler, mainExecutor, { showStatus(it) }) { finishPhoto(it) }.start()
    }

    private fun shootTeleport() {
        val cap = session.photo ?: return
        if (busy) return
        busy = true
        updateOrientationLock()
        updateShutterVisual()
        meter.start("TELEPORT")
        TeleportShooter(this, cap, teleportZoom / 10f, handler, mainExecutor, { showStatus(it) }) { finishPhoto(it) }.start()
    }

    private fun shootRaw() {
        val cap = session.photo ?: return
        if (busy) return
        val mode = session.boundRawMode
        if (mode == RawMode.HDR && pro.enabled && (isoBar.progress > 0 || shutterBar.progress > 0)) {
            showStatus("Set ISO & Shutter to AUTO (or PRO OFF) before shooting RAW HDR.")
            return
        }
        val cam = session.camera
        if (mode == RawMode.HDR && cam == null) return
        busy = true
        updateOrientationLock()
        updateShutterVisual()
        meter.start(mode.tag)
        when (mode) {
            RawMode.STACK -> {
                val chars = runCatching { CameraDiagnostics.backCamera(this, cam) }.getOrNull()
                if (chars == null) {
                    finishPhoto("RAW stack failed: camera characteristics unreadable")
                    return
                }
                RawStackShooter(this, cap, chars, rawResultCache, handler, { showStatus(it) }) { finishPhoto(it) }.start()
            }
            RawMode.HDR -> {
                val chars = runCatching { CameraDiagnostics.backCamera(this, cam) }.getOrNull()
                if (chars == null) {
                    finishPhoto("RAW HDR failed: camera characteristics unreadable")
                    return
                }
                RawHdrShooter(this, cam!!, cap, chars, rawResultCache, handler, { showStatus(it) }) { finishPhoto(it) }.start()
            }
            else -> RawShooter(
                this, cap, handler, mainExecutor, { showStatus(it) }, { finishPhoto(it) },
                mode == RawMode.PLUS_JPEG
            ).start()
        }
    }

    private fun shootHdr() {
        val cam = session.camera ?: return
        val cap = session.photo ?: return
        if (busy) return
        val engine = session.boundHdrEngine
        if (engine == HdrEngine.STEADY && pro.enabled && (isoBar.progress > 0 || shutterBar.progress > 0)) {
            showStatus("Set ISO & Shutter to AUTO (or PRO OFF) before shooting HDR.")
            return
        }
        busy = true
        updateOrientationLock()
        updateShutterVisual()
        meter.start(engine.tag)
        if (engine == HdrEngine.STEADY) {
            HdrShooter(this, cam, cap, handler, mainExecutor, { showStatus(it) }) { finishPhoto(it) }.start()
        } else {
            SinglePhotoShooter(
                this, cap, engine.tag, engine.label, handler, mainExecutor, { showStatus(it) }
            ) { finishPhoto(it) }.start()
        }
    }

    private fun shootPortrait() {
        val cap = session.photo ?: return
        if (busy) return
        busy = true
        updateOrientationLock()
        updateShutterVisual()
        meter.start("PORTRAIT")
        PortraitShooter(
            this, cap, blurPct, handler, mainExecutor,
            { showStatus(it) }, { finishPhoto(it) },
            portraitFocusX, portraitFocusY
        ).start()
    }

    private fun toggleRecording() {
        val active = recording
        if (active != null) {
            active.stop()
            return
        }
        val vid = session.video ?: return
        val values = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, "STEADY_${System.currentTimeMillis()}.mp4")
            put(MediaStore.MediaColumns.MIME_TYPE, "video/mp4")
            put(MediaStore.MediaColumns.RELATIVE_PATH, "Movies/Steady")
        }
        val output = MediaStoreOutputOptions
            .Builder(contentResolver, MediaStore.Video.Media.EXTERNAL_CONTENT_URI)
            .setContentValues(values)
            .build()
        var pending = vid.output.prepareRecording(this, output)
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
            pending = pending.withAudioEnabled()
        }
        recording = pending.start(mainExecutor) { event ->
            if (event is VideoRecordEvent.Finalize) {
                recording = null
                updateOrientationLock()
                meter.stop()
                powerLine = meter.line()
                updateShutterVisual()
                showStatus(
                    if (event.hasError()) "Save failed (error ${event.error}): ${event.cause}"
                    else "Saved to Movies/Steady"
                )
                followRotation()
            }
        }
        updateOrientationLock()
        updateShutterVisual()
        meter.start("REC")
    }
}