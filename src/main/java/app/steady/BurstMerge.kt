package app.steady

import java.util.concurrent.Callable
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

// Stacks a burst of equal-exposure shots with Lucky Imaging (anchors on sharpest frame, drops shaky ones)
// and 4x3 tile alignment (fixes handheld wrist roll & tilt), averaging away noise with zero ghosting.
class BurstMerge(
    private val sources: List<PhotoSource>,
    private val sink: PhotoSink,
    private val progress: (Int) -> Unit = {},
) {
    private val w = sources[0].width
    private val h = sources[0].height
    private val n = sources.size
    private val strip = 128

    val shifts = Array(n) { IntArray(2) }
    var timing: String = ""
        private set

    fun run(): String? {
        if (n < 2) return "Need at least two shots"
        if (sources.any { it.width != w || it.height != h }) return "The shots have different sizes"
        val t0 = System.currentTimeMillis()
        val pool = Executors.newFixedThreadPool(max(2, min(4, Runtime.getRuntime().availableProcessors())))
        try {
            val allGreys = sources.map { src -> pool.submit(Callable { readGrey(src, w, h, strip) }) }.map { it.get() }
            val tGrey = System.currentTimeMillis()
            progress(15)

            val scores = DoubleArray(n) { k -> centerSharpness(allGreys[k], w, h) }
            val order = (0 until n).sortedByDescending { scores[it] }
            val bestScore = scores[order[0]]
            val kept = order.filterIndexed { rank, idx -> rank < 2 || scores[idx] >= bestScore * 0.72 }
            val keptSources = kept.map { sources[it] }
            val keptGreys = kept.map { allGreys[it] }
            val m = keptSources.size
            val keptFields = Array(m) { zeroField() }

            val alignFutures = (1 until m).map { k ->
                pool.submit(Callable {
                    val s = alignGrey(keptGreys[0], keptGreys[k], w, h)
                    Triple(k, s, alignTiles(keptGreys[0], keptGreys[k], w, h, s[0], s[1]))
                })
            }
            for (f in alignFutures) {
                val (k, s, field) = f.get()
                shifts[kept[k]][0] = s[0]
                shifts[kept[k]][1] = s[1]
                keptFields[k] = field
            }
            val tAlign = System.currentTimeMillis()
            progress(40)

            val weights = FloatArray(256) { d ->
                when {
                    d <= 12 -> 1f
                    d <= 56 -> {
                        val t = (d - 12f) / 22f
                        exp(-t * t)
                    }
                    else -> 0f
                }
            }

            val jobs = ArrayList<Callable<Unit>>()
            var y = 0
            var done = 0
            val total = ceil(h / strip.toDouble()).toInt()
            while (y < h) {
                val y0 = y
                val y1 = min(h, y + strip)
                jobs.add(Callable {
                    mergeStrip(keptSources, keptFields, y0, y1, weights)
                    synchronized(this) {
                        done++
                        progress(40 + 60 * done / total)
                    }
                })
                y = y1
            }
            for (f in pool.invokeAll(jobs)) f.get()
            val tMerge = System.currentTimeMillis()
            timing = "Profile(native=${NativeCore.available}): grey=${tGrey - t0}ms align=${tAlign - tGrey}ms merge=${tMerge - tAlign}ms"
            progress(100)
            return null
        } finally {
            pool.shutdown()
        }
    }

    private fun mergeStrip(
        keptSources: List<PhotoSource>,
        keptFields: Array<TileField>,
        y0: Int,
        y1: Int,
        weights: FloatArray,
    ) {
        val m = keptSources.size
        val frames = Array(m) { k -> alignedStripTiled(keptSources[k], keptFields[k], w, h, y0, y1) }
        NativeCore.burstMergeStrip(frames, w * (y1 - y0), weights)?.let {
            sink.put(y0, it)
            return
        }
        val ref = frames[0]
        val out = IntArray(w * (y1 - y0))
        for (i in out.indices) {
            val c0 = ref[i]
            val r0 = (c0 shr 16) and 255
            val g0 = (c0 shr 8) and 255
            val b0 = c0 and 255
            var sr = r0.toFloat()
            var sg = g0.toFloat()
            var sb = b0.toFloat()
            var ws = 1f
            for (k in 1 until m) {
                val ck = frames[k][i]
                val rk = (ck shr 16) and 255
                val gk = (ck shr 8) and 255
                val bk = ck and 255
                val d = max(abs(rk - r0), max(abs(gk - g0), abs(bk - b0)))
                val wt = weights[d]
                if (wt > 0f) {
                    sr += rk * wt
                    sg += gk * wt
                    sb += bk * wt
                    ws += wt
                }
            }
            out[i] = (255 shl 24) or
                (((sr / ws + 0.5f).toInt().coerceIn(0, 255)) shl 16) or
                (((sg / ws + 0.5f).toInt().coerceIn(0, 255)) shl 8) or
                ((sb / ws + 0.5f).toInt().coerceIn(0, 255))
        }
        sink.put(y0, out)
    }
}

// Telephoto-grade multi-frame stack for TELEPORT mode:
//  1. Lucky Imaging: scores center sharpness of every burst frame, picks the sharpest frame as anchor,
//     and drops motion-blurred frames (< 75% of peak sharpness).
//  2. Aligns surviving sharp frames with global MTB + 4x3 local tile alignment (fixes wrist roll & tilt).
//  3. Separates Y/Cb/Cr: denoises chroma in zoomed shadows without touching luma detail.
//  4. Runs 2-pass halo-clamped luma deconvolution + gentle micro-contrast so text & fine edges pop.
class SuperResMerge(
    private val sources: List<PhotoSource>,
    private val sink: PhotoSink,
    private val progress: (Int) -> Unit = {},
) {
    private val w = sources[0].width
    private val h = sources[0].height
    private val n = sources.size
    private val strip = 128

    val shifts = Array(n) { IntArray(2) }
    var timing: String = ""
        private set

    fun run(): String? {
        if (n < 2) return "Need at least two shots"
        if (sources.any { it.width != w || it.height != h }) return "The shots have different sizes"

        val t0 = System.currentTimeMillis()
        var tGrey = t0
        var tAlign = t0
        val pool = Executors.newFixedThreadPool(max(2, min(4, Runtime.getRuntime().availableProcessors())))
        try {
            // Decode greyscale thumbnails in parallel for fast sharpness scoring & alignment.
            val greyFutures = sources.map { src -> pool.submit(Callable { readGrey(src, w, h, strip) }) }
            val allGreys = greyFutures.map { it.get() }
            tGrey = System.currentTimeMillis()
            progress(15)

            val scores = DoubleArray(n) { k -> centerSharpness(allGreys[k], w, h) }
            val order = (0 until n).sortedByDescending { scores[it] }
            val bestScore = scores[order[0]]
            val kept = order.filterIndexed { rank, idx -> rank < 2 || scores[idx] >= bestScore * 0.78 }
            val keptSources = kept.map { sources[it] }
            val keptGreys = kept.map { allGreys[it] }
            val m = keptSources.size
            val frameW = FloatArray(m) { k ->
                if (bestScore > 0.0) (scores[kept[k]] / bestScore).toFloat().coerceIn(0.4f, 1.0f) else 1f
            }

            // Exact 1-pixel global alignment in parallel (avoids quarter-res tile quantization blur).
            val keptFields = Array(m) { zeroField() }
            val alignFutures = (1 until m).map { k ->
                pool.submit(Callable { k to alignGrey(keptGreys[0], keptGreys[k], w, h) })
            }
            for (f in alignFutures) {
                val (k, s) = f.get()
                shifts[kept[k]][0] = s[0]
                shifts[kept[k]][1] = s[1]
                keptFields[k] = TileField(
                    1, 1,
                    floatArrayOf(s[0].toFloat()),
                    floatArrayOf(s[1].toFloat()),
                    s[1], s[1],
                    s[0] == 0 && s[1] == 0
                )
            }
            tAlign = System.currentTimeMillis()
            progress(35)

            // Tight detail-preserving weights: denoise flat areas without smearing fine edges/texture.
            val weights = FloatArray(256) { d ->
                when {
                    d <= 6 -> 1f
                    d <= 22 -> {
                        val t = (d - 6f) / 8f
                        exp(-t * t)
                    }
                    else -> 0f
                }
            }

            val jobs = ArrayList<Callable<Unit>>()
            var y = 0
            var done = 0
            val total = ceil(h / strip.toDouble()).toInt()
            while (y < h) {
                val y0 = y
                val y1 = min(h, y + strip)
                jobs.add(Callable {
                    mergeAndDeconvolveStrip(keptSources, keptFields, frameW, y0, y1, weights)
                    synchronized(this) {
                        done++
                        progress(35 + 65 * done / total)
                    }
                })
                y = y1
            }
            for (f in pool.invokeAll(jobs)) f.get()
        } finally {
            pool.shutdown()
        }
        val tMerge = System.currentTimeMillis()
        timing = "Profile(native=${NativeCore.available}): grey=${tGrey - t0}ms align=${tAlign - tGrey}ms merge=${tMerge - tAlign}ms"
        progress(100)
        return null
    }

    private fun mergeAndDeconvolveStrip(
        keptSources: List<PhotoSource>,
        keptFields: Array<TileField>,
        frameW: FloatArray,
        y0: Int,
        y1: Int,
        weights: FloatArray,
    ) {
        val py0 = max(0, y0 - 6)
        val py1 = min(h, y1 + 6)
        val ph = py1 - py0
        val m = keptSources.size

        val frames = Array(m) { k -> alignedStripTiled(keptSources[k], keptFields[k], w, h, py0, py1) }
        NativeCore.superResStrip(frames, frameW, w, ph, y0 - py0, y1 - y0, weights)?.let {
            sink.put(y0, it)
            return
        }
        val ref = frames[0]
        val yBuf = FloatArray(w * ph)
        val cbBuf = FloatArray(w * ph)
        val crBuf = FloatArray(w * ph)

        // Anchor-first blend (2x weight on sharpest frame) keeps fine edges & plaster/wood grain crisp.
        for (i in yBuf.indices) {
            val c0 = ref[i]
            val r0 = (c0 shr 16) and 255
            val g0 = (c0 shr 8) and 255
            val b0 = c0 and 255
            var sr = r0 * 2f
            var sg = g0 * 2f
            var sb = b0 * 2f
            var ws = 2f
            for (k in 1 until m) {
                val ck = frames[k][i]
                val rk = (ck shr 16) and 255
                val gk = (ck shr 8) and 255
                val bk = ck and 255
                val d = max(abs(rk - r0), max(abs(gk - g0), abs(bk - b0)))
                val wt = weights[d] * frameW[k]
                if (wt > 0f) {
                    sr += rk * wt
                    sg += gk * wt
                    sb += bk * wt
                    ws += wt
                }
            }
            val r = sr / ws
            val g = sg / ws
            val b = sb / ws
            val yv = 0.299f * r + 0.587f * g + 0.114f * b
            yBuf[i] = yv
            cbBuf[i] = (b - yv) * 0.564f
            crBuf[i] = (r - yv) * 0.713f
        }

        // Two-scale halo-clamped deconvolution:
        // Pass 0 (radius 1): micro-edge crispness.
        // Pass 1 (radius 2): directly reverses 2x ISP digital upscale blur.
        var curY = yBuf
        var nextY = FloatArray(w * ph)
        val passRad = intArrayOf(1, 2)
        val passGain = floatArrayOf(0.50f, 0.85f)
        val passClamp = floatArrayOf(18f, 28f)
        val passThresh = floatArrayOf(1.5f, 2.0f)
        for (pass in 0..1) {
            val rad = passRad[pass]
            val gain = passGain[pass]
            val lim = passClamp[pass]
            val thresh = passThresh[pass]
            for (y in 0 until ph) {
                val ym = max(0, y - rad) * w
                val yc = y * w
                val yp = min(ph - 1, y + rad) * w
                for (x in 0 until w) {
                    val xm = max(0, x - rad)
                    val xp = min(w - 1, x + rad)
                    val idx = yc + x
                    val c = curY[idx]
                    val blur = (4f * c + curY[yc + xm] + curY[yc + xp] + curY[ym + x] + curY[yp + x]) * 0.125f
                    val diff = c - blur
                    val boost = if (abs(diff) > thresh) (diff * gain).coerceIn(-lim, lim) else 0f
                    nextY[idx] = (c + boost).coerceIn(0f, 255f)
                }
            }
            val tmp = curY
            curY = nextY
            nextY = tmp
        }

        val out = IntArray(w * (y1 - y0))
        for (y in y0 until y1) {
            val ly = y - py0
            val ym4 = max(0, ly - 4) * w
            val yc = ly * w
            val yp4 = min(ph - 1, ly + 4) * w
            val ym2 = max(0, ly - 2) * w
            val yp2 = min(ph - 1, ly + 2) * w
            val oRow = (y - y0) * w
            for (x in 0 until w) {
                val i = yc + x
                val xm4 = max(0, x - 4)
                val xp4 = min(w - 1, x + 4)
                val xm2 = max(0, x - 2)
                val xp2 = min(w - 1, x + 2)

                val yNow = curY[i]
                val yWide = (2f * yNow + curY[yc + xm4] + curY[yc + xp4] + curY[ym4 + x] + curY[yp4 + x]) / 6f
                val dWide = yNow - yWide
                val yFinal = (yNow + if (abs(dWide) > 3.5f) (dWide * 0.22f).coerceIn(-14f, 14f) else 0f).coerceIn(0f, 255f)

                val yRef = yBuf[i]
                var sCb = cbBuf[i] * 2f
                var sCr = crBuf[i] * 2f
                var cw = 2f
                val n1 = yc + xm2
                if (abs(yBuf[n1] - yRef) < 18f) { sCb += cbBuf[n1]; sCr += crBuf[n1]; cw += 1f }
                val n2 = yc + xp2
                if (abs(yBuf[n2] - yRef) < 18f) { sCb += cbBuf[n2]; sCr += crBuf[n2]; cw += 1f }
                val n3 = ym2 + x
                if (abs(yBuf[n3] - yRef) < 18f) { sCb += cbBuf[n3]; sCr += crBuf[n3]; cw += 1f }
                val n4 = yp2 + x
                if (abs(yBuf[n4] - yRef) < 18f) { sCb += cbBuf[n4]; sCr += crBuf[n4]; cw += 1f }
                val cb = sCb / cw
                val cr = sCr / cw

                val r = (yFinal + cr * 1.403f + 0.5f).toInt().coerceIn(0, 255)
                val g = (yFinal - cb * 0.344f - cr * 0.714f + 0.5f).toInt().coerceIn(0, 255)
                val b = (yFinal + cb * 1.773f + 0.5f).toInt().coerceIn(0, 255)
                out[oRow + x] = (255 shl 24) or (r shl 16) or (g shl 8) or b
            }
        }
        sink.put(y0, out)
    }
}
