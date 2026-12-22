package app.steady

import android.content.ContentValues
import android.content.Context
import android.graphics.Matrix
import android.net.Uri
import android.provider.MediaStore
import androidx.annotation.OptIn
import androidx.media3.common.Effect
import androidx.media3.common.GlTextureInfo
import androidx.media3.common.MediaItem
import androidx.media3.common.util.ExperimentalApi
import androidx.media3.common.util.GlRect
import androidx.media3.common.util.Size
import androidx.media3.common.util.UnstableApi
import androidx.media3.effect.ByteBufferGlEffect
import androidx.media3.effect.MatrixTransformation
import androidx.media3.transformer.Composition
import androidx.media3.transformer.EditedMediaItem
import androidx.media3.transformer.Effects
import androidx.media3.transformer.ExperimentalAnalyzerModeFactory
import androidx.media3.transformer.ExportException
import androidx.media3.transformer.ExportResult
import androidx.media3.transformer.ProgressHolder
import androidx.media3.transformer.Transformer
import com.google.common.util.concurrent.Futures
import com.google.common.util.concurrent.ListenableFuture
import java.io.File
import java.nio.ByteBuffer
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin

// The shake measured in one imported video. Per frame, since the previous one: movement right (dx) and up (dy) in
// pixels of the small measuring picture (smallW x smallH), and roll in radians, anticlockwise.
class Shake(
    val timesUs: LongArray, val dx: FloatArray, val dy: FloatArray, val roll: FloatArray,
    val smallW: Int, val smallH: Int,
)

// Percent done (0-100) of a running Transformer, or -1 when not known yet. Call from the main thread.
@OptIn(UnstableApi::class)
private fun percentDone(t: Transformer?): Int {
    if (t == null) return -1
    val holder = ProgressHolder()
    return if (t.getProgress(holder) == Transformer.PROGRESS_STATE_AVAILABLE) holder.progress else -1
}

// What to do to each frame of an imported video. fs/ft: move the picture right/up by this fraction of its width/height;
// fr: turn it anticlockwise by this many radians; zoom: enlarge it by this factor, which hides the empty edges.
class Plan(
    val timesUs: LongArray, val fs: FloatArray, val ft: FloatArray, val fr: FloatArray,
    val zoom: Float, val aspect: Float,
) {
    // The 3x3 matrix (row by row) Media3 wants, for the frame nearest this time. It acts on points of the picture in
    // -1..1 coordinates: turn (with the picture's real proportions, so it is a true rotation), enlarge, then move.
    fun matrixValues(presentationTimeUs: Long, v: FloatArray) {
        var lo = 0
        var hi = timesUs.size - 1
        while (lo < hi) {
            val mid = (lo + hi) / 2
            if (timesUs[mid] < presentationTimeUs) lo = mid + 1 else hi = mid
        }
        if (lo > 0 && presentationTimeUs - timesUs[lo - 1] < timesUs[lo] - presentationTimeUs) lo--
        val c = cos(fr[lo]) * zoom
        val s = sin(fr[lo]) * zoom
        v[0] = c; v[1] = -s / aspect; v[2] = 2f * fs[lo]
        v[3] = s * aspect; v[4] = c; v[5] = 2f * ft[lo]
        v[6] = 0f; v[7] = 0f; v[8] = 1f
    }
}

// Offline smoothing: each frame is steadied against the average position of the frames within windowSec before and
// after it, which the live camera cannot do. Limits are the same as live: roll may use up to half the crop room.
fun planCorrections(shake: Shake, zoom: Float, windowSec: Float = 0.5f): Plan {
    val n = shake.timesUs.size
    val w = shake.smallW.toFloat()
    val h = shake.smallH.toFloat()
    val x = DoubleArray(n)
    val y = DoubleArray(n)
    val r = DoubleArray(n)
    for (i in 1 until n) { // where the picture has drifted to, adding up every frame's movement
        x[i] = x[i - 1] + shake.dx[i]
        y[i] = y[i - 1] + shake.dy[i]
        r[i] = r[i - 1] + shake.roll[i]
    }
    val fps = if (n > 1) (n - 1) * 1e6 / (shake.timesUs[n - 1] - shake.timesUs[0]) else 30.0
    val half = max(1, (windowSec * fps).roundToInt())
    fun smooth(a: DoubleArray): DoubleArray {
        val sum = DoubleArray(n + 1)
        for (i in 0 until n) sum[i + 1] = sum[i] + a[i]
        return DoubleArray(n) {
            val from = max(0, it - half)
            val to = min(n - 1, it + half)
            (sum[to + 1] - sum[from]) / (to - from + 1)
        }
    }
    val sx = smooth(x)
    val sy = smooth(y)
    val sr = smooth(r)
    val rollLimit = (zoom - 1f) / 2f * min(w, h) / max(w, h)
    val fs = FloatArray(n)
    val ft = FloatArray(n)
    val fr = FloatArray(n)
    for (i in 0 until n) {
        fr[i] = ((sr[i] - r[i]).toFloat()).coerceIn(-rollLimit, rollLimit)
        val c = cos(fr[i])
        val sn = abs(sin(fr[i]))
        // Beyond these the empty edge of the picture would show; 10% kept spare because the sum is approximate.
        val limitS = 0.9f * (zoom - c - sn * h / w) / 2f
        val limitT = 0.9f * (zoom - c - sn * w / h) / 2f
        // Enlarging also enlarges the shake, so the move must be zoom times bigger to cancel it.
        fs[i] = (zoom * (sx[i] - x[i]) / w).toFloat().coerceIn(-limitS, limitS)
        ft[i] = (zoom * (sy[i] - y[i]) / h).toFloat().coerceIn(-limitT, limitT)
    }
    return Plan(shake.timesUs, fs, ft, fr, zoom, w / h)
}

// Second half: Media3 decodes the video again, moves each frame as the Plan says, cleans it up (Enhance), gives it a colour look (Look), re-encodes it
// and keeps the audio.
@OptIn(UnstableApi::class)
class VideoRenderer(private val context: Context) {
    private var transformer: Transformer? = null

    // onDone runs on the thread that called start (the main thread): the finished file, or null and an error message.
    fun start(uri: Uri, plan: Plan, enhance: Enhance, look: Look, onDone: (File?, String) -> Unit) {
        val out = File(context.cacheDir, "steady_out.mp4")
        out.delete()
        val values = FloatArray(9)
        val matrix = Matrix()
        val effects = ArrayList<Effect>()
        effects.add(MatrixTransformation { timeUs ->
            plan.matrixValues(timeUs, values)
            matrix.setValues(values)
            matrix
        })
        // After the move, so the sharpening also undoes the softness that enlarging adds.
        if (enhance != Enhance.OFF) effects.add(EnhanceEffect(enhance))
        look.lut()?.let { effects.add(it) }
        val item = EditedMediaItem.Builder(MediaItem.fromUri(uri))
            .setEffects(Effects(emptyList(), effects))
            .build()
        val t = Transformer.Builder(context).addListener(object : Transformer.Listener {
            override fun onCompleted(composition: Composition, exportResult: ExportResult) {
                transformer = null
                onDone(out, "")
            }

            override fun onError(composition: Composition, exportResult: ExportResult, exportException: ExportException) {
                transformer = null
                onDone(null, exportException.message ?: "unknown error")
            }
        }).build()
        transformer = t
        t.start(item, out.path)
    }

    fun percent() = percentDone(transformer)

    fun cancel() {
        transformer?.cancel()
        transformer = null
    }
}

// Copies a finished video into Movies/Steady, where the gallery finds it. Blocks while copying: call off the main thread.
fun saveToMovies(context: Context, file: File, name: String): Boolean {
    val values = ContentValues().apply {
        put(MediaStore.Video.Media.DISPLAY_NAME, name)
        put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
        put(MediaStore.Video.Media.RELATIVE_PATH, "Movies/Steady")
        put(MediaStore.Video.Media.IS_PENDING, 1)
    }
    val resolver = context.contentResolver
    val uri = resolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values) ?: return false
    val copied = try {
        resolver.openOutputStream(uri)?.use { out -> file.inputStream().use { it.copyTo(out) } } != null
    } catch (_: Exception) {
        false
    }
    if (!copied) {
        runCatching { resolver.delete(uri, null, null) }
        return false
    }
    values.clear()
    values.put(MediaStore.Video.Media.IS_PENDING, 0)
    resolver.update(uri, values, null, null)
    return true
}

// First half of stabilizing an imported video: Media3 decodes it (writing nothing) and every frame goes through
// the same ShiftEstimator the live camera uses.
@OptIn(UnstableApi::class, ExperimentalApi::class)
class ShakeAnalyzer(private val context: Context) {
    private var transformer: Transformer? = null

    // onDone runs on the thread that called start (the main thread): the result, or null and an error message.
    fun start(uri: Uri, onDone: (Shake?, String) -> Unit) {
        val probe = ShakeProbe()
        val item = EditedMediaItem.Builder(MediaItem.fromUri(uri))
            .setRemoveAudio(true)
            .setEffects(Effects(emptyList(), listOf(ByteBufferGlEffect(probe))))
            .build()
        val listener = object : Transformer.Listener {
            override fun onCompleted(composition: Composition, exportResult: ExportResult) {
                transformer = null
                onDone(probe.result(), "")
            }

            override fun onError(composition: Composition, exportResult: ExportResult, exportException: ExportException) {
                transformer = null
                onDone(null, exportException.message ?: "unknown error")
            }
        }
        val t = ExperimentalAnalyzerModeFactory.buildAnalyzer(
            context, Transformer.Builder(context).addListener(listener).build()
        )
        transformer = t
        // Analyzer mode writes no file, but Media3 still wants a path.
        t.start(item, File(context.cacheDir, "analysis.mp4").path)
    }

    fun percent() = percentDone(transformer)

    fun cancel() {
        transformer?.cancel()
        transformer = null
    }
}

// Called by Media3 on its GL thread, one frame at a time, in order.
@OptIn(UnstableApi::class)
private class ShakeProbe : ByteBufferGlEffect.Processor<Unit> {
    private var inW = 0
    private var inH = 0
    private var smallW = 0
    private var smallH = 0
    private var estimator: ShiftEstimator? = null
    private var grey: ByteBuffer? = null
    private val out = FloatArray(3)
    private val times = ArrayList<Long>()
    private val dx = ArrayList<Float>()
    private val dy = ArrayList<Float>()
    private val roll = ArrayList<Float>()

    override fun configure(inputWidth: Int, inputHeight: Int): Size {
        inW = inputWidth
        inH = inputHeight
        val longSide = max(inputWidth, inputHeight).toFloat()
        smallW = max(16, (inputWidth * SMALL / longSide).roundToInt())
        smallH = max(16, (inputHeight * SMALL / longSide).roundToInt())
        estimator = ShiftEstimator(smallW, smallH)
        grey = ByteBuffer.allocateDirect(smallW * smallH * 4)
        // Ask for 4x the size and average 4x4 blocks below: plain GL scaling skips pixels, which adds flicker.
        return Size(smallW * 4, smallH * 4)
    }

    override fun getScaledRegion(presentationTimeUs: Long) = GlRect(inW, inH)

    override fun processImage(image: ByteBufferGlEffect.Image, presentationTimeUs: Long): ListenableFuture<Unit> {
        val est = estimator
        val g = grey
        if (est != null && g != null && image.width == smallW * 4 && image.height == smallH * 4) {
            val src = image.pixelBuffer // bottom row first, 4 bytes per pixel (R, G, B, A)
            for (y in 0 until smallH) for (x in 0 until smallW) {
                var sum = 0
                for (j in 0 until 4) {
                    val row = (y * 4 + j) * image.width + x * 4
                    for (i in 0 until 4) sum += src.get((row + i) * 4 + 1).toInt() and 0xFF // green ~ brightness
                }
                g.put((y * smallW + x) * 4, (sum shr 4).toByte())
            }
            est.estimate(g, out)
            times.add(presentationTimeUs)
            dx.add(out[0])
            dy.add(out[1])
            roll.add(out[2])
        }
        return Futures.immediateFuture(Unit)
    }

    override fun finishProcessingAndBlend(outputFrame: GlTextureInfo, presentationTimeUs: Long, result: Unit) {}

    override fun release() {}

    fun result() = Shake(
        times.toLongArray(), dx.toFloatArray(), dy.toFloatArray(), roll.toFloatArray(), smallW, smallH,
    )
}
