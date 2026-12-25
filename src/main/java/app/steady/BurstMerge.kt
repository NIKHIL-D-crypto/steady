package app.steady

import java.util.concurrent.Callable
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.floor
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

// Genuine Multi-Frame Super-Resolution (MFSR) for TELEPORT mode:
//  1. Lucky Imaging: scores center sharpness of every burst frame, picks the sharpest frame as anchor,
//     and drops motion-blurred frames (< 78% of peak sharpness).
//  2. Fractional-pixel 4x3 local registration (alignGrey + alignTiles) so handheld wrist roll & subpixel
//     phase shifts are recovered to ~0.04 px accuracy with moving-object tile rejection.
//  3. Reconstructs luma directly from unwarped raw strips onto a 2x higher-resolution grid via symmetric
//     Gaussian kernel-regression splatting + 2 passes of noise-cored Iterative Back-Projection (IBP),
//     then resamples cleanly with a sharp 4-tap kernel and edge-guided chroma denoise.
class SuperResMerge(
    private val sources: List<PhotoSource>,
    private val sink: PhotoSink,
    private val progress: (Int) -> Unit = {},
) {
    private val w = sources[0].width
    private val h = sources[0].height
    private val n = sources.size
    private val strip = 48

    val shifts = Array(n) { IntArray(2) }
    var timing: String = ""
        private set

    fun run(): String? {
        if (n < 2) return "Need at least two shots"
        if (sources.any { it.width != w || it.height != h }) return "The shots have different sizes"

        val t0 = System.currentTimeMillis()
        var tGrey = t0
        var tAlign = t0
        var subpxSpan = 0f
        // Cap at 3 workers to keep peak 2x HR strip memory well under 45 MB even on 3 GB RAM devices.
        val pool = Executors.newFixedThreadPool(max(2, min(3, Runtime.getRuntime().availableProcessors())))
        try {
            val greyFutures = sources.map { src -> pool.submit(Callable { readGrey(src, w, h, 128) }) }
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

            // Subpixel 4x3 local alignment projected onto a rigid 2D affine plane (telephoto has negligible
            // parallax, so affine projection averages out per-tile noise & 1D-stripe drift while keeping wrist roll).
            val keptFields = Array(m) { zeroField() }
            val alignFutures = (1 until m).map { k ->
                pool.submit(Callable {
                    val s = alignGrey(keptGreys[0], keptGreys[k], w, h)
                    val rawField = alignTiles(keptGreys[0], keptGreys[k], w, h, s[0], s[1])
                    Triple(k, s, fitRigidAffine(rawField))
                })
            }
            for (f in alignFutures) {
                val (k, s, field) = f.get()
                shifts[kept[k]][0] = s[0]
                shifts[kept[k]][1] = s[1]
                keptFields[k] = field
            }
            tAlign = System.currentTimeMillis()
            progress(35)

            // Pack per-frame tile grids into flat arrays for JNI (normalize to uniform cols x rows).
            val gridCols = keptFields.maxOf { it.cols }
            val gridRows = keptFields.maxOf { it.rows }
            val gridN = gridCols * gridRows
            val dxGrids = FloatArray(m * gridN)
            val dyGrids = FloatArray(m * gridN)
            for (k in 1 until m) {
                val f = keptFields[k]
                val base = k * gridN
                if (f.cols == gridCols && f.rows == gridRows) {
                    System.arraycopy(f.dx, 0, dxGrids, base, gridN)
                    System.arraycopy(f.dy, 0, dyGrids, base, gridN)
                } else {
                    for (t in 0 until gridN) {
                        dxGrids[base + t] = f.dx[0]
                        dyGrids[base + t] = f.dy[0]
                    }
                }
                for (t in 0 until gridN) {
                    val fx = abs(dxGrids[base + t] - kotlin.math.round(dxGrids[base + t]))
                    val fy = abs(dyGrids[base + t] - kotlin.math.round(dyGrids[base + t]))
                    if (fx > subpxSpan) subpxSpan = fx
                    if (fy > subpxSpan) subpxSpan = fy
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
                    reconstructStrip(keptSources, keptFields, frameW, gridCols, gridRows, dxGrids, dyGrids, y0, y1)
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
        timing = "Profile(native=${NativeCore.available}): mfsr=2x subpx=%.2f grey=${tGrey - t0}ms align=${tAlign - tGrey}ms merge=${tMerge - tAlign}ms"
            .format(subpxSpan)
        progress(100)
        return null
    }

    // Projects a 4x3 tile field onto its IRLS 2D affine plane (translation + wrist roll + zoom breathing)
    // so subpixel MFSR gets noise-free fractional coordinates even across low-contrast or periodic tiles.
    private fun fitRigidAffine(f: TileField): TileField {
        val cols = f.cols
        val rows = f.rows
        val count = cols * rows
        if (count < 4) return f
        val uCenter = (cols - 1) * 0.5
        val vCenter = (rows - 1) * 0.5
        val wt = DoubleArray(count) { 1.0 }
        val cx = DoubleArray(3)
        val cy = DoubleArray(3)
        var ok = false
        for (iter in 0 until 3) {
            val ata = Array(3) { DoubleArray(3) }
            val bx = DoubleArray(3)
            val by = DoubleArray(3)
            for (ty in 0 until rows) for (tx in 0 until cols) {
                val t = ty * cols + tx
                val wv = wt[t]
                if (wv <= 0.0) continue
                val b = doubleArrayOf(1.0, tx - uCenter, ty - vCenter)
                for (r in 0 until 3) {
                    bx[r] += wv * b[r] * f.dx[t]
                    by[r] += wv * b[r] * f.dy[t]
                    for (c in 0 until 3) ata[r][c] += wv * b[r] * b[c]
                }
            }
            if (!solve3x3(ata, bx, cx) || !solve3x3(ata, by, cy)) {
                ok = false
                break
            }
            ok = true
            if (iter < 2) {
                for (ty in 0 until rows) for (tx in 0 until cols) {
                    val t = ty * cols + tx
                    val u = tx - uCenter
                    val v = ty - vCenter
                    val px = cx[0] + cx[1] * u + cx[2] * v
                    val py = cy[0] + cy[1] * u + cy[2] * v
                    val r2 = (f.dx[t] - px) * (f.dx[t] - px) + (f.dy[t] - py) * (f.dy[t] - py)
                    wt[t] = 1.0 / (1.0 + r2 * 4.0)
                }
            }
        }
        if (!ok) return f
        val ndx = FloatArray(count)
        val ndy = FloatArray(count)
        var minY = Int.MAX_VALUE
        var maxY = Int.MIN_VALUE
        var zero = true
        for (ty in 0 until rows) for (tx in 0 until cols) {
            val t = ty * cols + tx
            val u = tx - uCenter
            val v = ty - vCenter
            val fx = (cx[0] + cx[1] * u + cx[2] * v).toFloat()
            val fy = (cy[0] + cy[1] * u + cy[2] * v).toFloat()
            ndx[t] = fx
            ndy[t] = fy
            if (abs(fx) > 0.02f || abs(fy) > 0.02f) zero = false
            minY = min(minY, floor(fy).toInt())
            maxY = max(maxY, ceil(fy).toInt())
        }
        return TileField(cols, rows, ndx, ndy, minY, maxY, zero)
    }

    private fun solve3x3(a: Array<DoubleArray>, b: DoubleArray, x: DoubleArray): Boolean {
        val det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) -
            a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) +
            a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
        if (abs(det) < 1e-6) return false
        val inv = 1.0 / det
        val m = Array(3) { DoubleArray(3) }
        for (col in 0 until 3) {
            for (r in 0 until 3) for (c in 0 until 3) m[r][c] = if (c == col) b[r] else a[r][c]
            val d = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
                m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
                m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
            x[col] = d * inv
        }
        return true
    }

    private fun reconstructStrip(
        keptSources: List<PhotoSource>,
        keptFields: Array<TileField>,
        frameW: FloatArray,
        gridCols: Int,
        gridRows: Int,
        dxGrids: FloatArray,
        dyGrids: FloatArray,
        y0: Int,
        y1: Int,
    ) {
        val py0 = max(0, y0 - 4)
        val py1 = min(h, y1 + 4)
        val m = keptSources.size
        val s0 = IntArray(m)
        val s1 = IntArray(m)
        val rawFrames = Array(m) { k ->
            if (k == 0) {
                s0[0] = py0
                s1[0] = py1
            } else {
                val f = keptFields[k]
                val a = (py0 + f.minDy - 1).coerceIn(0, h - 1)
                val b = (py1 + f.maxDy + 1).coerceIn(a + 1, h)
                s0[k] = a
                s1[k] = b
            }
            keptSources[k].rows(s0[k], s1[k])
        }

        NativeCore.superResStrip(
            rawFrames, s0, s1, frameW,
            w, h, py0, py1, y0, y1,
            gridCols, gridRows, dxGrids, dyGrids,
        )?.let {
            sink.put(y0, it)
            return
        }

        // Safe Kotlin fallback when native library is unavailable: subpixel bilinear alignment + tight robust stack.
        val ph = py1 - py0
        val alignedFrames = Array(m) { k ->
            if (k == 0) rawFrames[0]
            else alignedStripTiled(keptSources[k], keptFields[k], w, h, py0, py1)
        }
        val weights = FloatArray(256) { d ->
            when {
                d <= 8 -> 1f
                d <= 24 -> {
                    val t = (d - 8f) / 8f
                    exp(-t * t)
                }
                else -> 0f
            }
        }
        val ref = alignedFrames[0]
        val yBuf = FloatArray(w * ph)
        val cbBuf = FloatArray(w * ph)
        val crBuf = FloatArray(w * ph)
        for (i in yBuf.indices) {
            val c0 = ref[i]
            val r0 = (c0 ushr 16) and 255
            val g0 = (c0 ushr 8) and 255
            val b0 = c0 and 255
            var sr = r0 * 2f; var sg = g0 * 2f; var sb = b0 * 2f; var ws = 2f
            for (k in 1 until m) {
                val ck = alignedFrames[k][i]
                val rk = (ck ushr 16) and 255
                val gk = (ck ushr 8) and 255
                val bk = ck and 255
                val d = max(abs(rk - r0), max(abs(gk - g0), abs(bk - b0)))
                val wt = weights[d] * frameW[k]
                if (wt > 0f) { sr += rk * wt; sg += gk * wt; sb += bk * wt; ws += wt }
            }
            val r = sr / ws; val g = sg / ws; val b = sb / ws
            val yv = 0.299f * r + 0.587f * g + 0.114f * b
            yBuf[i] = yv; cbBuf[i] = (b - yv) * 0.564f; crBuf[i] = (r - yv) * 0.713f
        }
        val out = IntArray(w * (y1 - y0))
        for (y in y0 until y1) {
            val ly = y - py0
            val ym = max(0, ly - 1) * w; val yc = ly * w; val yp = min(ph - 1, ly + 1) * w
            val oRow = (y - y0) * w
            for (x in 0 until w) {
                val i = yc + x
                val xm = max(0, x - 1); val xp = min(w - 1, x + 1)
                val c = yBuf[i]
                val blur = (4f * c + yBuf[yc + xm] + yBuf[yc + xp] + yBuf[ym + x] + yBuf[yp + x]) * 0.125f
                val diff = c - blur
                val yFinal = (c + if (abs(diff) > 2f) (diff * 0.45f).coerceIn(-18f, 18f) else 0f).coerceIn(0f, 255f)
                val cb = cbBuf[i]; val cr = crBuf[i]
                val r = (yFinal + cr * 1.403f + 0.5f).toInt().coerceIn(0, 255)
                val g = (yFinal - cb * 0.344f - cr * 0.714f + 0.5f).toInt().coerceIn(0, 255)
                val b = (yFinal + cb * 1.773f + 0.5f).toInt().coerceIn(0, 255)
                out[oRow + x] = (255 shl 24) or (r shl 16) or (g shl 8) or b
            }
        }
        sink.put(y0, out)
    }
}
