package app.steady

import android.content.Context
import android.net.Uri
import android.os.Handler
import kotlin.math.abs
import kotlin.math.hypot

// Coordinates imported-video stabilization (ShakeAnalyzer -> planCorrections -> VideoRenderer -> MediaStore)
// and periodic progress polling on the main Handler, without depending on MainActivity.
internal class VideoImportUi(
    private val context: Context,
    private val handler: Handler,
    private val onState: (active: Boolean, canCancel: Boolean) -> Unit,
    private val onProgress: (Int) -> Unit,
    private val onStatus: (String) -> Unit,
) {
    private var analyzer: ShakeAnalyzer? = null
    private var renderer: VideoRenderer? = null
    private var importing = false
    private var released = false
    private var phase = ""
    private var progressSource: (() -> Int)? = null

    val active: Boolean
        get() = importing

    private val pollProgress = object : Runnable {
        override fun run() {
            val percent = progressSource?.invoke() ?: return
            if (percent >= 0) {
                onProgress(percent)
                onStatus("$phase $percent%")
            }
            handler.postDelayed(this, 500)
        }
    }

    private fun startPhase(name: String, source: (() -> Int)?) {
        phase = name
        progressSource = source
        onProgress(0)
        handler.removeCallbacks(pollProgress)
        if (source != null) {
            onStatus("$name 0%")
            handler.post(pollProgress)
        }
    }

    private fun finish(msg: String) {
        importing = false
        startPhase("", null)
        onState(false, true)
        onStatus(msg)
    }

    fun start(uri: Uri, cropPct: Int, enhance: Enhance, look: Look) {
        if (importing || released) return
        val a = analyzer ?: ShakeAnalyzer(context).also { analyzer = it }
        val r = renderer ?: VideoRenderer(context).also { renderer = it }
        importing = true
        onState(true, true)
        val startMs = System.currentTimeMillis()
        startPhase("Measuring video…") { a.percent() }
        a.start(uri) { shake, error ->
            if (!importing || released) return@start
            if (shake == null || shake.timesUs.isEmpty()) {
                finish("Import failed: ${if (shake == null) error else "no video frames found"}")
                return@start
            }
            val summary = describe(shake, System.currentTimeMillis() - startMs)
            startPhase(
                if (enhance == Enhance.OFF && look == Look.NONE) "Steadying video…"
                else "Steadying and enhancing video…"
            ) { r.percent() }
            val plan = planCorrections(shake, 1f + cropPct / 100f)
            r.start(uri, plan, enhance, look) { file, renderError ->
                if (!importing || released) return@start
                if (file == null) {
                    finish("Import failed: $renderError")
                    return@start
                }
                startPhase("Saving…", null)
                onStatus("Saving…")
                onState(true, false)
                val name = "STEADY_" + System.currentTimeMillis() + ".mp4"
                Thread {
                    val ok = saveToMovies(context, file, name)
                    file.delete()
                    handler.post {
                        if (released) return@post
                        finish(
                            if (ok) "Saved $name to Movies/Steady\n$summary\nEnhance: ${enhance.label}, look: ${look.label}"
                            else "Saving failed"
                        )
                    }
                }.start()
            }
        }
    }

    fun cancel() {
        analyzer?.cancel()
        renderer?.cancel()
        if (!released) finish("Import cancelled.")
    }

    fun release() {
        released = true
        importing = false
        progressSource = null
        handler.removeCallbacks(pollProgress)
        analyzer?.cancel()
        renderer?.cancel()
    }

    private fun describe(shake: Shake, tookMs: Long): String {
        val n = shake.timesUs.size
        if (n == 0) return "Import: no video frames found."
        val avg = (0 until n).sumOf { hypot(shake.dx[it], shake.dy[it]).toDouble() } / n
        val maxRoll = shake.roll.maxOf { abs(it) }
        return "Measured %d frames in %.1f s (%.0f fps) | avg shake %.2f px | max roll %.2f°".format(
            n, tookMs / 1000.0, n * 1000.0 / maxOf(1L, tookMs), avg, Math.toDegrees(maxRoll.toDouble())
        )
    }
}
