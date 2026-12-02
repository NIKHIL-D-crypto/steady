package app.steady

import android.Manifest
import android.content.ContentValues
import android.content.pm.PackageManager
import android.graphics.Color
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.os.Bundle
import android.provider.MediaStore
import android.view.Gravity
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.widget.Button
import android.widget.FrameLayout
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.video.MediaStoreOutputOptions
import androidx.camera.video.Recorder
import androidx.camera.video.Recording
import androidx.camera.video.VideoCapture
import androidx.camera.video.VideoRecordEvent
import androidx.camera.view.PreviewView

// The phone's own stabilizer does the correcting; we ask for the best one it reports and show what we got.
private enum class Stab(val label: String) {
    BOTH("on for preview and video"),
    VIDEO("on for video only (preview may not be stabilized)"),
    OFF("off (not supported, or refused, by this phone)")
}

// shortcut: back camera, portrait, default quality. Upgrade when you add camera switch or a resolution picker.
class MainActivity : ComponentActivity() {
    private lateinit var previewView: PreviewView
    private lateinit var status: TextView
    private lateinit var recButton: Button
    private lateinit var video: VideoCapture<Recorder>
    private var recording: Recording? = null
    private var stabLine = ""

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
            setOnClickListener { toggleRecording() }
        }
        setContentView(FrameLayout(this).apply {
            setBackgroundColor(Color.BLACK)
            fitsSystemWindows = true
            addView(previewView, FrameLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT))
            addView(status, FrameLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT, Gravity.TOP))
            val lp = FrameLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT, Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL)
            lp.bottomMargin = 48
            addView(recButton, lp)
        })
        // Audio is optional: if it is denied we still record, silently.
        askPermissions.launch(arrayOf(Manifest.permission.CAMERA, Manifest.permission.RECORD_AUDIO))
    }

    // shortcut: diagnostics are always on while we learn what phones allow; hide them behind a toggle for real users.
    private fun showStatus(msg: String) {
        status.text = "$stabLine\n$msg".trim()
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

    // Tries the strongest stabilization the phone reports, then steps down if CameraX refuses the combination.
    private fun bind(provider: ProcessCameraProvider) {
        val selector = CameraSelector.DEFAULT_BACK_CAMERA
        val info = provider.getCameraInfo(selector)
        val previewStab = Preview.getPreviewCapabilities(info).isStabilizationSupported
        val videoStab = Recorder.getVideoCapabilities(info).isStabilizationSupported
        val modes = listOfNotNull(
            Stab.BOTH.takeIf { previewStab },
            Stab.VIDEO.takeIf { videoStab },
            Stab.OFF
        )
        var lastError: Exception? = null
        for (mode in modes) {
            // For BOTH, VideoCapture stays "unspecified": setting it to false would switch everything off.
            val preview = Preview.Builder()
                .apply { if (mode == Stab.BOTH) setPreviewStabilizationEnabled(true) }
                .build()
            val capture = VideoCapture.Builder(Recorder.Builder().build())
                .apply { if (mode == Stab.VIDEO) setVideoStabilizationEnabled(true) }
                .build()
            preview.setSurfaceProvider(previewView.surfaceProvider)
            try {
                provider.unbindAll()
                provider.bindToLifecycle(this, selector, preview, capture)
            } catch (e: Exception) {
                lastError = e
                continue
            }
            video = capture
            stabLine = "Stabilization: ${mode.label}\n" +
                "CameraX says: preview=$previewStab, video=$videoStab\n" +
                hardwareReport() +
                (lastError?.let { "\nRefused: ${it.message}" } ?: "")
            showStatus("")
            recButton.isEnabled = true
            return
        }
        showStatus("Camera error: ${lastError?.message}")
    }

    // What the camera hardware itself lists (0 = off, 1 = on, 2 = preview stabilization), to explain an "off".
    private fun hardwareReport(): String = try {
        val cm = getSystemService(CameraManager::class.java)
        val back = cm.cameraIdList
            .map { cm.getCameraCharacteristics(it) }
            .first { it.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK }
        val electronic = back.get(CameraCharacteristics.CONTROL_AVAILABLE_VIDEO_STABILIZATION_MODES)?.toList()
        val optical = back.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION)?.toList()
        "Camera hardware: electronic modes=$electronic, optical modes=$optical"
    } catch (e: Exception) {
        "Camera hardware: unreadable (${e.message})"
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
                recButton.text = "REC"
                // The cause is the phone's real reason; it stays on screen so you can screenshot it.
                showStatus(
                    if (event.hasError()) "Save failed (error ${event.error}): ${event.cause}"
                    else "Saved to Movies/Steady"
                )
            }
        }
        recButton.text = "STOP"
    }
}
