package app.steady

import android.content.Context
import android.net.Uri
import androidx.annotation.OptIn
import androidx.media3.common.GlTextureInfo
import androidx.media3.common.MediaItem
import androidx.media3.common.util.ExperimentalApi
import androidx.media3.common.util.GlRect
import androidx.media3.common.util.Size
import androidx.media3.common.util.UnstableApi
import androidx.media3.effect.ByteBufferGlEffect
import androidx.media3.transformer.Composition
import androidx.media3.transformer.EditedMediaItem
import androidx.media3.transformer.Effects
import androidx.media3.transformer.ExperimentalAnalyzerModeFactory
import androidx.media3.transformer.ExportException
import androidx.media3.transformer.ExportResult
import androidx.media3.transformer.Transformer
import com.google.common.util.concurrent.Futures
import com.google.common.util.concurrent.ListenableFuture
import java.io.File
import java.nio.ByteBuffer
import kotlin.math.max
import kotlin.math.roundToInt

// The shake measured in one imported video. Per frame, since the previous one: movement right (dx) and up (dy) in
// pixels of the small measuring picture (smallW x smallH), and roll in radians, anticlockwise.
class Shake(
    val timesUs: LongArray, val dx: FloatArray, val dy: FloatArray, val roll: FloatArray,
    val smallW: Int, val smallH: Int,
)

// First half of stabilizing an imported video: Media3 decodes it (writing nothing) and every frame goes through
// the same ShiftEstimator the live camera uses. Rendering the steadied copy is the next step.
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
