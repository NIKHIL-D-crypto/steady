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

// Telephoto-grade multi-frame stack for TELEPORT mode:
//  1. Lucky Imaging: scores center sharpness of every burst frame, picks the sharpest frame as anchor
//     (eliminating finger-tap blur on shot 1), and drops motion-blurred frames (< 75% of peak sharpness).
//  2. Aligns surviving sharp frames via MTB pyramid and averages with a tight per-pixel ghost guard.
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

    fun run(): String? {
        if (n < 2) return "Need at least two shots"
        if (sources.any { it.width != w || it.height != h }) return "The shots have different sizes"

        val allGreys = sources.map { readGrey(it, w, h, strip) }
        progress(15)

        // 1. Lucky Imaging: rank frames by center-region gradient sharpness; anchor on the sharpest frame.
        val scores = DoubleArray(n) { k -> sharpnessScore(allGreys[k]) }
        val order = (0 until n).sortedByDescending { scores[it] }
        val bestScore = scores[order[0]]
        // Always keep at least the top 2 sharpest frames; drop any extra frame blurred by hand-shake.
        val kept = order.filterIndexed { rank, idx -> rank < 2 || scores[idx] >= bestScore * 0.75 }
        val keptSources = kept.map { sources[it] }
        val keptGreys = kept.map { allGreys[it] }
        val m = keptSources.size
        // Weight sharper frames slightly higher than borderline frames.
        val frameW = FloatArray(m) { k ->
            if (bestScore > 0.0) (scores[kept[k]] / bestScore).toFloat().coerceIn(0.4f, 1.0f) else 1f
        }

        val keptShifts = Array(m) { IntArray(2) }
        for (k in 1 until m) {
            val s = alignGrey(keptGreys[0], keptGreys[k], w, h)
            keptShifts[k][0] = s[0]
            keptShifts[k][1] = s[1]
            shifts[kept[k]][0] = s[0]
            shifts[kept[k]][1] = s[1]
        }
        progress(35)

        // Tight motion/ghost guard so zoomed edges stay crisp.
        val weights = FloatArray(256) { d ->
            when {
                d <= 10 -> 1f
                d <= 40 -> {
                    val t = (d - 10f) / 15f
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
                    mergeAndDeconvolveStrip(keptSources, keptShifts, frameW, y0, y1, weights)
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
        progress(100)
        return null
    }

    // Fast Tenengrad/Laplacian sharpness score on the center 50% of the frame (sampled every 2 px).
    private fun sharpnessScore(g: ByteArray): Double {
        val x0 = max(2, w / 4)
        val x1 = min(w - 2, (w * 3) / 4)
        val y0 = max(2, h / 4)
        val y1 = min(h - 2, (h * 3) / 4)
        var sum = 0.0
        var cnt = 0L
        var y = y0
        while (y < y1) {
            val row = y * w
            var x = x0
            while (x < x1) {
                val c = g[row + x].toInt() and 255
                val gx = (g[row + x + 1].toInt() and 255) - (g[row + x - 1].toInt() and 255)
                val gy = (g[row + w + x].toInt() and 255) - (g[row - w + x].toInt() and 255)
                val lap = abs(4 * c - (g[row + x - 1].toInt() and 255) - (g[row + x + 1].toInt() and 255) -
                    (g[row - w + x].toInt() and 255) - (g[row + w + x].toInt() and 255))
                sum += gx * gx + gy * gy + lap * lap * 0.5
                cnt++
                x += 2
            }
            y += 2
        }
        return if (cnt > 0L) sum / cnt else 0.0
    }

    private fun mergeAndDeconvolveStrip(
        keptSources: List<PhotoSource>,
        keptShifts: Array<IntArray>,
        frameW: FloatArray,
        y0: Int,
        y1: Int,
        weights: FloatArray,
    ) {
        // 4-row overlap top & bottom so 2-pass deconvolution + 5x5 chroma denoise have zero strip seams.
        val py0 = max(0, y0 - 4)
        val py1 = min(h, y1 + 4)
        val ph = py1 - py0
        val m = keptSources.size

        val frames = Array(m) { k -> alignedStrip(keptSources[k], keptShifts[k][0], keptShifts[k][1], w, h, py0, py1) }
        val ref = frames[0]
        val yBuf = FloatArray(w * ph)
        val cbBuf = FloatArray(w * ph)
        val crBuf = FloatArray(w * ph)

        // 1. Sharpness-weighted, ghost-guarded stack -> YCbCr.
        for (i in yBuf.indices) {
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

        // 2. Two-pass halo-clamped luma deconvolution (undoes mild f/1.8 lens PSF blur without ringing).
        var curY = yBuf
        var nextY = FloatArray(w * ph)
        val passGain = floatArrayOf(0.65f, 0.50f)
        val passClamp = floatArrayOf(22f, 16f)
        for (pass in 0..1) {
            val gain = passGain[pass]
            val lim = passClamp[pass]
            for (y in 0 until ph) {
                val ym = max(0, y - 1) * w
                val yc = y * w
                val yp = min(ph - 1, y + 1) * w
                for (x in 0 until w) {
                    val xm = max(0, x - 1)
                    val xp = min(w - 1, x + 1)
                    val idx = yc + x
                    val c = curY[idx]
                    val blur = (4f * c + curY[yc + xm] + curY[yc + xp] + curY[ym + x] + curY[yp + x]) * 0.125f
                    val diff = c - blur
                    val boost = if (abs(diff) > 2.0f) (diff * gain).coerceIn(-lim, lim) else 0f
                    nextY[idx] = (c + boost).coerceIn(0f, 255f)
                }
            }
            val tmp = curY
            curY = nextY
            nextY = tmp
        }

        // 3. Local micro-contrast + edge-aware chroma denoise -> RGB output strip.
        val out = IntArray(w * (y1 - y0))
        for (y in y0 until y1) {
            val ly = y - py0
            val ym3 = max(0, ly - 3) * w
            val yc = ly * w
            val yp3 = min(ph - 1, ly + 3) * w
            val ym2 = max(0, ly - 2) * w
            val yp2 = min(ph - 1, ly + 2) * w
            val oRow = (y - y0) * w
            for (x in 0 until w) {
                val i = yc + x
                val xm3 = max(0, x - 3)
                val xp3 = min(w - 1, x + 3)
                val xm2 = max(0, x - 2)
                val xp2 = min(w - 1, x + 2)

                // Micro-contrast on luma (gives crisp telephoto separation on text/cables/bezels).
                val yNow = curY[i]
                val yWide = (2f * yNow + curY[yc + xm3] + curY[yc + xp3] + curY[ym3 + x] + curY[yp3 + x]) / 6f
                val dWide = yNow - yWide
                val yFinal = (yNow + if (abs(dWide) > 3.5f) (dWide * 0.30f).coerceIn(-16f, 16f) else 0f).coerceIn(0f, 255f)

                // Edge-aware chroma denoise (smooths color speckle in zoomed shadows without bleeding across edges).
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