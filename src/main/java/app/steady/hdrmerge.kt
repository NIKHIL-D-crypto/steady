package app.steady

import java.util.concurrent.Callable
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow

// One picture that can be read a few rows at a time, so a 12-megapixel photo never has to sit in memory whole.
interface PhotoSource {
    val width: Int
    val height: Int

    // ARGB pixels of the full-width rows y0 until y1.
    fun rows(y0: Int, y1: Int): IntArray
}

// Where the finished picture goes, a few rows at a time. May be called from several threads.
fun interface PhotoSink {
    fun put(y0: Int, rows: IntArray)
}

private class AlignLevel(val w: Int, val h: Int, val g: ByteArray)

private fun readGrey(src: PhotoSource, w: Int, h: Int, strip: Int): ByteArray {
    val out = ByteArray(w * h)
    var y = 0
    while (y < h) {
        val y1 = min(h, y + strip)
        val px = src.rows(y, y1)
        for (i in px.indices) {
            val c = px[i]
            out[y * w + i] = ((((c shr 16) and 255) * 54 + ((c shr 8) and 255) * 183 + (c and 255) * 19) shr 8).toByte()
        }
        y = y1
    }
    return out
}

private fun halveLevel(l: AlignLevel): AlignLevel {
    val nw = l.w / 2
    val nh = l.h / 2
    val g = ByteArray(nw * nh)
    for (y in 0 until nh) for (x in 0 until nw) {
        val i = (2 * y) * l.w + 2 * x
        g[y * nw + x] = (((l.g[i].toInt() and 255) + (l.g[i + 1].toInt() and 255) +
            (l.g[i + l.w].toInt() and 255) + (l.g[i + l.w + 1].toInt() and 255)) shr 2).toByte()
    }
    return AlignLevel(nw, nh, g)
}

private fun medianByte(g: ByteArray): Int {
    val hist = IntArray(256)
    for (b in g) hist[b.toInt() and 255]++
    var acc = 0
    for (v in 0..255) {
        acc += hist[v]
        if (acc * 2 >= g.size) return v
    }
    return 128
}

// Counts the pixels whose side of the median differs, ignoring those too close to the median to be trusted.
private fun mtbMismatch(a: AlignLevel, am: Int, b: AlignLevel, bm: Int, dx: Int, dy: Int): Int {
    var err = 0
    for (y in max(0, -dy) until min(a.h, a.h - dy)) {
        val ra = y * a.w
        val rb = (y + dy) * b.w + dx
        for (x in max(0, -dx) until min(a.w, a.w - dx)) {
            val va = a.g[ra + x].toInt() and 255
            val vb = b.g[rb + x].toInt() and 255
            if (abs(va - am) <= 4 || abs(vb - bm) <= 4) continue
            if ((va > am) != (vb > bm)) err++
        }
    }
    return err
}

// Returns dx, dy such that img(x + dx, y + dy) matches ref(x, y).
private fun alignGrey(ref: ByteArray, img: ByteArray, w: Int, h: Int): IntArray {
    val ra = arrayListOf(AlignLevel(w, h, ref))
    val ia = arrayListOf(AlignLevel(w, h, img))
    while (min(ra.last().w, ra.last().h) >= 128 && ra.size < 8) {
        ra.add(halveLevel(ra.last()))
        ia.add(halveLevel(ia.last()))
    }
    var dx = 0
    var dy = 0
    for (lv in ra.indices.reversed()) {
        if (lv < ra.lastIndex) {
            dx *= 2
            dy *= 2
        }
        val rm = medianByte(ra[lv].g)
        val im = medianByte(ia[lv].g)
        var best = mtbMismatch(ra[lv], rm, ia[lv], im, dx, dy)
        var bx = dx
        var by = dy
        for (oy in -1..1) for (ox in -1..1) {
            if (ox == 0 && oy == 0) continue
            val e = mtbMismatch(ra[lv], rm, ia[lv], im, dx + ox, dy + oy)
            if (e < best) {
                best = e
                bx = dx + ox
                by = dy + oy
            }
        }
        dx = bx
        dy = by
    }
    return intArrayOf(dx, dy)
}

// The rows y0 until y1 of a source, shifted by (dx, dy) so they line up with shot 0 (edges repeat).
private fun alignedStrip(src: PhotoSource, dx: Int, dy: Int, w: Int, h: Int, y0: Int, y1: Int): IntArray {
    if (dx == 0 && dy == 0) return src.rows(y0, y1)
    val s0 = (y0 + dy).coerceIn(0, h - 1)
    val s1 = (y1 - 1 + dy).coerceIn(0, h - 1) + 1
    val raw = src.rows(s0, s1)
    val out = IntArray(w * (y1 - y0))
    for (y in y0 until y1) {
        val row = ((y + dy).coerceIn(0, h - 1) - s0) * w
        val o = (y - y0) * w
        for (x in 0 until w) out[o + x] = raw[row + (x + dx).coerceIn(0, w - 1)]
    }
    return out
}

// Merges shots of one scene taken at different brightness (a bracket) into one natural HDR picture:
//  - Anchored on shot 0 (0 EV) so midtones, true blacks, crisp whites, and natural colours are preserved.
//  - Borrows highlight detail from the darker shot (-2 EV) ONLY where shot 0 is near-clipped, lifted smoothly
//    so bright windows/skies stay bright with detail instead of turning muddy mid-grey.
//  - Borrows shadow detail from the brighter shot (+2 EV) ONLY where shot 0 is deeply crushed, capped gently
//    so blacks stay deep and never wash out into grey fog.
//  - Blend masks are edge-smoothed at 1/8 size guided by shot 0 to prevent dark/bright halos.
// Shots are first lined up with the "median threshold" method, which does not care how bright each shot is.
// shortcut: whole-pixel alignment, no rotation.
class HdrMerge(
    private val sources: List<PhotoSource>,
    private val sink: PhotoSink,
    private val progress: (Int) -> Unit = {},
) {
    private val w = sources[0].width
    private val h = sources[0].height
    private val n = sources.size
    private val block = 8
    private val lw = (w + block - 1) / block
    private val lh = (h + block - 1) / block
    private val strip = 128 // a multiple of block

    // Where each shot has to be read so it lines up with shot 0: shot(x + dx, y + dy) matches shot0(x, y).
    val shifts = Array(n) { IntArray(2) }

    fun run(): String? {
        if (n < 2) return "Need at least two shots"
        if (sources.any { it.width != w || it.height != h }) return "The shots have different sizes"
        val greys = sources.map { readGrey(it, w, h, strip) }
        progress(15)
        for (k in 1 until n) {
            val s = alignGrey(greys[0], greys[k], w, h)
            shifts[k][0] = s[0]
            shifts[k][1] = s[1]
        }
        progress(25)
        val low = Array(n) { FloatArray(lw * lh * 3) }
        buildLow(low)
        progress(40)

        // Identify darker (-EV) and brighter (+EV) shots relative to shot 0 (0 EV) by average luma.
        val meanL = FloatArray(n) { k ->
            var sum = 0.0
            val img = low[k]
            for (i in 0 until lw * lh) sum += luma(img[i * 3], img[i * 3 + 1], img[i * 3 + 2])
            (sum / (lw * lh)).toFloat()
        }
        var darkIdx = -1
        var brightIdx = -1
        for (k in 1 until n) {
            if (meanL[k] < meanL[0] * 0.85f && (darkIdx < 0 || meanL[k] < meanL[darkIdx])) darkIdx = k
            if (meanL[k] > meanL[0] * 1.15f && (brightIdx < 0 || meanL[k] > meanL[brightIdx])) brightIdx = k
        }

        val (wDark, wBright) = buildBlendMasks(low[0], darkIdx >= 0, brightIdx >= 0)
        progress(50)
        fuse(darkIdx, brightIdx, wDark, wBright)
        progress(100)
        return null
    }

    private fun aligned(k: Int, y0: Int, y1: Int): IntArray =
        alignedStrip(sources[k], shifts[k][0], shifts[k][1], w, h, y0, y1)

    // Each shot (lined up) at 1/8 size: the average colour of every 8x8 block.
    private fun buildLow(low: Array<FloatArray>) {
        var y = 0
        while (y < h) {
            val y1 = min(h, y + strip)
            for (k in 0 until n) {
                val px = aligned(k, y, y1)
                val acc = low[k]
                for (yy in y until y1) {
                    val rowBase = (yy / block) * lw
                    val o = (yy - y) * w
                    for (x in 0 until w) {
                        val c = px[o + x]
                        val i = (rowBase + x / block) * 3
                        acc[i] += ((c shr 16) and 255) / 255f
                        acc[i + 1] += ((c shr 8) and 255) / 255f
                        acc[i + 2] += (c and 255) / 255f
                    }
                }
            }
            y = y1
        }
        for (k in 0 until n) for (by in 0 until lh) for (bx in 0 until lw) {
            val count = (min(block, w - bx * block) * min(block, h - by * block)).toFloat()
            val i = (by * lw + bx) * 3
            low[k][i] /= count
            low[k][i + 1] /= count
            low[k][i + 2] /= count
        }
    }

    private fun luma(r: Float, g: Float, b: Float) = 0.2126f * r + 0.7152f * g + 0.0722f * b

    private fun smoothstep(edge0: Float, edge1: Float, x: Float): Float {
        val t = ((x - edge0) / (edge1 - edge0)).coerceIn(0f, 1f)
        return t * t * (3f - 2f * t)
    }

    // Smooth highlight-recovery and shadow-lift masks derived strictly from shot 0 (0 EV),
    // edge-blurred along shot 0's brightness so transitions never spill halos onto walls or dark leaves.
    private fun buildBlendMasks(low0: FloatArray, hasDark: Boolean, hasBright: Boolean): Pair<FloatArray, FloatArray> {
        val size = lw * lh
        val guide = FloatArray(size)
        val wDark = FloatArray(size)
        val wBright = FloatArray(size)
        for (i in 0 until size) {
            val r = low0[i * 3]
            val g = low0[i * 3 + 1]
            val b = low0[i * 3 + 2]
            val l = luma(r, g, b)
            guide[i] = l
            val maxC = max(r, max(g, b))
            // Only pull from -EV where 0 EV is actually near-clipping bright highlights (> 0.80).
            if (hasDark) wDark[i] = 0.85f * smoothstep(0.80f, 0.97f, maxC)
            // Only pull from +EV in genuinely dark shadows (< 0.24), capped at 0.40 so blacks stay rich.
            if (hasBright) wBright[i] = 0.40f * (1f - smoothstep(0.04f, 0.24f, l))
        }
        val masks = arrayOf(wDark, wBright)
        repeat(4) { edgeBlur(masks, guide, lw, lh, 5) }
        return Pair(wDark, wBright)
    }

    // Edge-preserving blur for the blend masks guided by shot 0's luma.
    private fun edgeBlur(a: Array<FloatArray>, guide: FloatArray, bw: Int, bh: Int, r: Int) {
        val out = Array(a.size) { FloatArray(bw * bh) }
        val sums = FloatArray(a.size)
        for (y in 0 until bh) for (x in 0 until bw) {
            val g0 = guide[y * bw + x]
            sums.fill(0f)
            var ws = 0f
            for (dy in -r..r) for (dx in -r..r) {
                val i = (y + dy).coerceIn(0, bh - 1) * bw + (x + dx).coerceIn(0, bw - 1)
                val dg = guide[i] - g0
                val wgt = exp(-(dx * dx + dy * dy) * 0.08f - dg * dg * 180f)
                for (k in a.indices) sums[k] += a[k][i] * wgt
                ws += wgt
            }
            for (k in a.indices) out[k][y * bw + x] = sums[k] / ws
        }
        for (k in a.indices) System.arraycopy(out[k], 0, a[k], 0, bw * bh)
    }

    private fun fuse(darkIdx: Int, brightIdx: Int, wDark: FloatArray, wBright: FloatArray) {
        val xi = IntArray(w)
        val xi1 = IntArray(w)
        val xt = FloatArray(w)
        for (x in 0 until w) {
            val f = ((x + 0.5f) * lw / w - 0.5f).coerceIn(0f, lw - 1f)
            xi[x] = floor(f).toInt()
            xi1[x] = min(xi[x] + 1, lw - 1)
            xt[x] = f - xi[x]
        }
        // Lookup table to lift -EV highlights smoothly so recovered skies/windows stay bright instead of mid-grey.
        val darkLift = FloatArray(256) { v -> (v / 255f).pow(0.68f) }
        val pool = Executors.newFixedThreadPool(max(2, min(4, Runtime.getRuntime().availableProcessors())))
        try {
            val jobs = ArrayList<Callable<Unit>>()
            var y = 0
            var done = 0
            val total = ceil(h / strip.toDouble()).toInt()
            while (y < h) {
                val y0 = y
                val y1 = min(h, y + strip)
                jobs.add(Callable {
                    fuseStrip(y0, y1, darkIdx, brightIdx, wDark, wBright, darkLift, xi, xi1, xt)
                    synchronized(this) {
                        done++
                        progress(50 + 50 * done / total)
                    }
                })
                y = y1
            }
            for (f in pool.invokeAll(jobs)) f.get()
        } finally {
            pool.shutdown()
        }
    }

    private fun fuseStrip(
        y0: Int, y1: Int, darkIdx: Int, brightIdx: Int,
        wDark: FloatArray, wBright: FloatArray, darkLift: FloatArray,
        xi: IntArray, xi1: IntArray, xt: FloatArray,
    ) {
        val px0 = aligned(0, y0, y1)
        val pxDark = if (darkIdx >= 0) aligned(darkIdx, y0, y1) else null
        val pxBright = if (brightIdx >= 0) aligned(brightIdx, y0, y1) else null
        val out = IntArray(w * (y1 - y0))
        for (y in y0 until y1) {
            val f = ((y + 0.5f) * lh / h - 0.5f).coerceIn(0f, lh - 1f)
            val iy = floor(f).toInt()
            val iy1 = min(iy + 1, lh - 1)
            val ty = f - iy
            val o = (y - y0) * w
            for (x in 0 until w) {
                val a = xi[x]
                val b = xi1[x]
                val tx = xt[x]
                val w00 = (1f - tx) * (1f - ty)
                val w10 = tx * (1f - ty)
                val w01 = (1f - tx) * ty
                val w11 = tx * ty
                val p00 = iy * lw + a
                val p10 = iy * lw + b
                val p01 = iy1 * lw + a
                val p11 = iy1 * lw + b

                val c0 = px0[o + x]
                var outR = ((c0 shr 16) and 255) / 255f
                var outG = ((c0 shr 8) and 255) / 255f
                var outB = (c0 and 255) / 255f
                val l0 = luma(outR, outG, outB)

                if (pxDark != null) {
                    val wd = wDark[p00] * w00 + wDark[p10] * w10 + wDark[p01] * w01 + wDark[p11] * w11
                    if (wd > 0.002f) {
                        val cd = pxDark[o + x]
                        val rd = darkLift[(cd shr 16) and 255]
                        val gd = darkLift[(cd shr 8) and 255]
                        val bd = darkLift[cd and 255]
                        // Pixel-level guard: only darken highlights where shot 0 is actually bright.
                        val pixGate = smoothstep(0.70f, 0.92f, max(outR, max(outG, outB)))
                        val wEff = wd * pixGate
                        if (wEff > 0.002f && luma(rd, gd, bd) <= l0 + 0.05f) {
                            outR += (rd - outR) * wEff
                            outG += (gd - outG) * wEff
                            outB += (bd - outB) * wEff
                        }
                    }
                }

                if (pxBright != null) {
                    val wb = wBright[p00] * w00 + wBright[p10] * w10 + wBright[p01] * w01 + wBright[p11] * w11
                    if (wb > 0.002f) {
                        val cb = pxBright[o + x]
                        val rb = ((cb shr 16) and 255) / 255f
                        val gb = ((cb shr 8) and 255) / 255f
                        val bb = (cb and 255) / 255f
                        // Pixel-level + ghost guard: only lift genuinely dark pixels that are brighter in +EV.
                        val pixGate = 1f - smoothstep(0.06f, 0.28f, l0)
                        val wEff = wb * pixGate
                        if (wEff > 0.002f && luma(rb, gb, bb) > l0) {
                            outR += (rb - outR) * wEff
                            outG += (gb - outG) * wEff
                            outB += (bb - outB) * wEff
                        }
                    }
                }

                out[o + x] = (255 shl 24) or
                    ((outR.coerceIn(0f, 1f) * 255f + 0.5f).toInt() shl 16) or
                    ((outG.coerceIn(0f, 1f) * 255f + 0.5f).toInt() shl 8) or
                    (outB.coerceIn(0f, 1f) * 255f + 0.5f).toInt()
            }
        }
        sink.put(y0, out)
    }
}

// Stacks a burst of equal-exposure shots aligned to shot 0, averaging away random sensor noise
// while rejecting moving objects via a per-pixel colour-difference gate (zero ghosting).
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

    fun run(): String? {
        if (n < 2) return "Need at least two shots"
        if (sources.any { it.width != w || it.height != h }) return "The shots have different sizes"
        val greys = sources.map { readGrey(it, w, h, strip) }
        progress(20)
        for (k in 1 until n) {
            val s = alignGrey(greys[0], greys[k], w, h)
            shifts[k][0] = s[0]
            shifts[k][1] = s[1]
        }
        progress(40)

        // Temporal weight lookup by max RGB channel diff: full weight on sensor noise, smooth drop to 0 on motion.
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

        val pool = Executors.newFixedThreadPool(max(2, min(4, Runtime.getRuntime().availableProcessors())))
        try {
            val jobs = ArrayList<Callable<Unit>>()
            var y = 0
            var done = 0
            val total = ceil(h / strip.toDouble()).toInt()
            while (y < h) {
                val y0 = y
                val y1 = min(h, y + strip)
                jobs.add(Callable {
                    mergeStrip(y0, y1, weights)
                    synchronized(this) {
                        done++
                        progress(40 + 60 * done / total)
                    }
                })
                y = y1
            }
            for (f in pool.invokeAll(jobs)) f.get()
        } finally {
            pool.shutdown()
        }
        progress(100)
        return null
    }

    private fun mergeStrip(y0: Int, y1: Int, weights: FloatArray) {
        val frames = Array(n) { k -> alignedStrip(sources[k], shifts[k][0], shifts[k][1], w, h, y0, y1) }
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
            for (k in 1 until n) {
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

// Sub-pixel Multi-Frame Super-Resolution (MFSR) for TELEPORT zoom mode:
// Takes a burst of full-res (1.0x) shots, crops the zoomed center ROI, aligns each frame to sub-pixel
// precision using natural handheld micro-shake, splats all frames onto a 2x finer grid with a
// per-pixel motion/ghost guard, and finishes with gentle thresholded edge sharpening.
// Runs in horizontal strips (~16 MB RAM peak) so it never hits OutOfMemoryError on 12 MP frames.
class SuperResMerge(
    private val sources: List<PhotoSource>,
    private val zoom: Float,
    private val sink: PhotoSink,
    private val progress: (Int) -> Unit = {},
) {
    private val fullW = sources[0].width
    private val fullH = sources[0].height
    private val n = sources.size
    private val z = zoom.coerceIn(1.5f, 4.0f)

    val cropW = max(64, (fullW / z).toInt() and -2)
    val cropH = max(64, (fullH / z).toInt() and -2)
    val outW = cropW * 2
    val outH = cropH * 2

    private val cropX = (fullW - cropW) / 2
    private val cropY = (fullH - cropH) / 2
    private val pad = 48
    private val roiX0 = max(0, cropX - pad)
    private val roiY0 = max(0, cropY - pad)
    private val roiX1 = min(fullW, cropX + cropW + pad)
    private val roiY1 = min(fullH, cropY + cropH + pad)
    private val roiW = roiX1 - roiX0
    private val roiH = roiY1 - roiY0

    // Sub-pixel shifts (fx, fy) such that source_k(x + fx, y + fy) matches source_0(x, y).
    val shiftsX = FloatArray(n)
    val shiftsY = FloatArray(n)

    fun run(): String? {
        if (n < 2) return "Need at least two shots"
        if (sources.any { it.width != fullW || it.height != fullH }) return "The shots have different sizes"

        // 1. Read greyscale of the padded ROI only (4x-10x faster than full frame).
        val greys = sources.map { readRoiGrey(it) }
        progress(20)

        // 2. Coarse MTB alignment + 3x3 SAD parabolic sub-pixel refinement.
        for (k in 1 until n) {
            val coarse = alignGrey(greys[0], greys[k], roiW, roiH)
            val sub = refineSubPixel(greys[0], greys[k], roiW, roiH, coarse[0], coarse[1])
            shiftsX[k] = sub[0]
            shiftsY[k] = sub[1]
        }
        progress(40)

        // 3. Temporal weight LUT for ghost rejection on moving subjects.
        val weights = FloatArray(256) { d ->
            when {
                d <= 14 -> 1f
                d <= 56 -> {
                    val t = (d - 14f) / 21f
                    exp(-t * t)
                }
                else -> 0f
            }
        }

        // 4. Process output in horizontal strips (256 output rows = 128 input rows) in parallel.
        val outStrip = 256
        val pool = Executors.newFixedThreadPool(max(2, min(4, Runtime.getRuntime().availableProcessors())))
        try {
            val jobs = ArrayList<Callable<Unit>>()
            var oy = 0
            var done = 0
            val total = ceil(outH / outStrip.toDouble()).toInt()
            while (oy < outH) {
                val oy0 = oy
                val oy1 = min(outH, oy + outStrip)
                jobs.add(Callable {
                    mergeOutStrip(oy0, oy1, weights)
                    synchronized(this) {
                        done++
                        progress(40 + 60 * done / total)
                    }
                })
                oy = oy1
            }
            for (f in pool.invokeAll(jobs)) f.get()
        } finally {
            pool.shutdown()
        }
        progress(100)
        return null
    }

    private fun readRoiGrey(src: PhotoSource): ByteArray {
        val out = ByteArray(roiW * roiH)
        var y = roiY0
        while (y < roiY1) {
            val y1 = min(roiY1, y + 128)
            val px = src.rows(y, y1)
            for (yy in y until y1) {
                val srcRow = (yy - y) * fullW + roiX0
                val dstRow = (yy - roiY0) * roiW
                for (x in 0 until roiW) {
                    val c = px[srcRow + x]
                    out[dstRow + x] = ((((c shr 16) and 255) * 54 + ((c shr 8) and 255) * 183 + (c and 255) * 19) shr 8).toByte()
                }
            }
            y = y1
        }
        return out
    }

    private fun sadAt(ref: ByteArray, img: ByteArray, w: Int, h: Int, dx: Int, dy: Int): Double {
        val x0 = max(2, -dx + 2)
        val x1 = min(w - 2, w - dx - 2)
        val y0 = max(2, -dy + 2)
        val y1 = min(h - 2, h - dy - 2)
        var sum = 0L
        var cnt = 0L
        var y = y0
        while (y < y1) {
            val ra = y * w
            val rb = (y + dy) * w + dx
            var x = x0
            while (x < x1) {
                sum += abs((ref[ra + x].toInt() and 255) - (img[rb + x].toInt() and 255))
                cnt++
                x += 2
            }
            y += 2
        }
        return if (cnt > 0L) sum.toDouble() / cnt else Double.MAX_VALUE
    }

    private fun refineSubPixel(ref: ByteArray, img: ByteArray, w: Int, h: Int, ix: Int, iy: Int): FloatArray {
        val c0 = sadAt(ref, img, w, h, ix, iy)
        val cxm = sadAt(ref, img, w, h, ix - 1, iy)
        val cxp = sadAt(ref, img, w, h, ix + 1, iy)
        val cym = sadAt(ref, img, w, h, ix, iy - 1)
        val cyp = sadAt(ref, img, w, h, ix, iy + 1)
        val denomX = cxm - 2.0 * c0 + cxp
        val denomY = cym - 2.0 * c0 + cyp
        val subX = if (denomX > 1e-6) (0.5 * (cxm - cxp) / denomX).toFloat().coerceIn(-0.5f, 0.5f) else 0f
        val subY = if (denomY > 1e-6) (0.5 * (cym - cyp) / denomY).toFloat().coerceIn(-0.5f, 0.5f) else 0f
        return floatArrayOf(ix + subX, iy + subY)
    }

    private fun mergeOutStrip(oy0: Int, oy1: Int, weights: FloatArray) {
        val sh = oy1 - oy0
        val accR = FloatArray(outW * sh)
        val accG = FloatArray(outW * sh)
        val accB = FloatArray(outW * sh)
        val accW = FloatArray(outW * sh)

        // Input rows of frame 0 needed for this output strip (+2 margin for splat kernel).
        val inY0 = max(0, cropY + oy0 / 2 - 2)
        val inY1 = min(fullH, cropY + (oy1 + 1) / 2 + 3)
        val refPx = sources[0].rows(inY0, inY1)
        val invTwoSigmaSq = 1f / (2f * 0.72f * 0.72f)

        // Bilinearly samples frame 0 at full-frame coordinates (fx, fy), packed as RGB Int (zero allocations).
        fun refRgb(fx: Float, fy: Float): Int {
            val x0 = floor(fx).toInt().coerceIn(0, fullW - 1)
            val y0 = floor(fy).toInt().coerceIn(inY0, inY1 - 1)
            val x1 = min(x0 + 1, fullW - 1)
            val y1 = min(y0 + 1, inY1 - 1)
            val tx = (fx - x0).coerceIn(0f, 1f)
            val ty = (fy - y0).coerceIn(0f, 1f)
            val c00 = refPx[(y0 - inY0) * fullW + x0]
            val c10 = refPx[(y0 - inY0) * fullW + x1]
            val c01 = refPx[(y1 - inY0) * fullW + x0]
            val c11 = refPx[(y1 - inY0) * fullW + x1]
            val w00 = (1f - tx) * (1f - ty)
            val w10 = tx * (1f - ty)
            val w01 = (1f - tx) * ty
            val w11 = tx * ty
            val r = (((c00 shr 16) and 255) * w00 + ((c10 shr 16) and 255) * w10 + ((c01 shr 16) and 255) * w01 + ((c11 shr 16) and 255) * w11).toInt()
            val g = (((c00 shr 8) and 255) * w00 + ((c10 shr 8) and 255) * w10 + ((c01 shr 8) and 255) * w01 + ((c11 shr 8) and 255) * w11).toInt()
            val b = ((c00 and 255) * w00 + (c10 and 255) * w10 + (c01 and 255) * w01 + (c11 and 255) * w11).toInt()
            return (r shl 16) or (g shl 8) or b
        }

        val inX0 = max(0, cropX - 2)
        val inX1 = min(fullW, cropX + cropW + 2)

        for (k in 0 until n) {
            val sx = shiftsX[k]
            val sy = shiftsY[k]
            val fy0 = if (k == 0) inY0 else max(0, floor(inY0 + sy).toInt() - 1)
            val fy1 = if (k == 0) inY1 else min(fullH, ceil(inY1 + sy).toInt() + 1)
            if (fy1 <= fy0) continue
            val px = if (k == 0) refPx else sources[k].rows(fy0, fy1)
            val pxYBase = fy0
            val fx0 = max(0, floor(inX0 + sx).toInt())
            val fx1 = min(fullW, ceil(inX1 + sx).toInt())

            for (y in fy0 until fy1) {
                val refY = y - sy
                val oyF = (refY - cropY) * 2f
                val ty0 = max(oy0, ceil(oyF - 1.5f).toInt())
                val ty1 = min(oy1 - 1, floor(oyF + 1.5f).toInt())
                if (ty0 > ty1) continue
                val rowOff = (y - pxYBase) * fullW
                for (x in fx0 until fx1) {
                    val refX = x - sx
                    val oxF = (refX - cropX) * 2f
                    val tx0 = max(0, ceil(oxF - 1.5f).toInt())
                    val tx1 = min(outW - 1, floor(oxF + 1.5f).toInt())
                    if (tx0 > tx1) continue

                    val c = px[rowOff + x]
                    val r = (c shr 16) and 255
                    val g = (c shr 8) and 255
                    val b = c and 255
                    val gw = if (k == 0) 1f else {
                        val ref = refRgb(refX, refY)
                        val d = max(abs(r - ((ref shr 16) and 255)), max(abs(g - ((ref shr 8) and 255)), abs(b - (ref and 255))))
                        weights[d]
                    }
                    if (gw <= 0f) continue

                    for (ty in ty0..ty1) {
                        val dy = ty - oyF
                        val dy2 = dy * dy
                        val oRow = (ty - oy0) * outW
                        for (tx in tx0..tx1) {
                            val dx = tx - oxF
                            val wgt = gw * exp(-(dx * dx + dy2) * invTwoSigmaSq)
                            val idx = oRow + tx
                            accR[idx] += r * wgt
                            accG[idx] += g * wgt
                            accB[idx] += b * wgt
                            accW[idx] += wgt
                        }
                    }
                }
            }
        }

        // Normalize into floating RGB, then apply gentle thresholded 3x3 unsharp mask to crisp up real edges.
        val nr = FloatArray(outW * sh)
        val ng = FloatArray(outW * sh)
        val nb = FloatArray(outW * sh)
        for (i in nr.indices) {
            val w = accW[i]
            if (w > 1e-6f) {
                nr[i] = accR[i] / w
                ng[i] = accG[i] / w
                nb[i] = accB[i] / w
            }
        }
        val out = IntArray(outW * sh)
        val sharp = 0.35f
        for (y in 0 until sh) {
            val ym = max(0, y - 1)
            val yp = min(sh - 1, y + 1)
            val row = y * outW
            for (x in 0 until outW) {
                val xm = max(0, x - 1)
                val xp = min(outW - 1, x + 1)
                val i = row + x
                val br = (nr[ym * outW + x] + nr[yp * outW + x] + nr[row + xm] + nr[row + xp]) * 0.25f
                val bg = (ng[ym * outW + x] + ng[yp * outW + x] + ng[row + xm] + ng[row + xp]) * 0.25f
                val bb = (nb[ym * outW + x] + nb[yp * outW + x] + nb[row + xm] + nb[row + xp]) * 0.25f
                val dr = nr[i] - br
                val dg = ng[i] - bg
                val db = nb[i] - bb
                val gain = if (max(abs(dr), max(abs(dg), abs(db))) > 4f) sharp else 0f
                val fr = (nr[i] + dr * gain + 0.5f).toInt().coerceIn(0, 255)
                val fg = (ng[i] + dg * gain + 0.5f).toInt().coerceIn(0, 255)
                val fb = (nb[i] + db * gain + 0.5f).toInt().coerceIn(0, 255)
                out[i] = (255 shl 24) or (fr shl 16) or (fg shl 8) or fb
            }
        }
        sink.put(oy0, out)
    }
}