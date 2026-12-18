package app.steady

import java.util.concurrent.Callable
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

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

// Merges shots of one scene taken at different brightness (a bracket) into one picture that keeps the bright and the
// dark parts: "exposure fusion" in two bands.
//  - Rough tones (the picture seen at 1/8 size): each shot counts most where it is well exposed, with the weights
//    blurred so the change from one shot to the next is smooth.
//  - Fine detail (what is left after taking the rough tones away): at each pixel the shot with the strongest,
//    best exposed detail wins, so texture is as sharp as the sharpest shot.
// Shots are first lined up with the "median threshold" method, which does not care how bright each shot is.
// shortcut: whole-pixel alignment, no rotation, no ghost removal for things that moved between shots.
class HdrMerge(
    private val sources: List<PhotoSource>,
    private val sink: PhotoSink,
    private val progress: (Int) -> Unit = {},
) {
    private val w = sources[0].width
    private val h = sources[0].height
    private val n = sources.size
    private val block = 4
    private val lw = (w + block - 1) / block
    private val lh = (h + block - 1) / block
    private val strip = 128 // a multiple of block

    // Where each shot has to be read so it lines up with shot 0: shot(x + dx, y + dy) matches shot0(x, y).
    val shifts = Array(n) { IntArray(2) }

    fun run(): String? {
        if (n < 2) return "Need at least two shots"
        if (sources.any { it.width != w || it.height != h }) return "The shots have different sizes"
        val greys = sources.map { grey(it) }
        progress(15)
        for (k in 1 until n) {
            val s = align(greys[0], greys[k], w, h)
            shifts[k][0] = s[0]
            shifts[k][1] = s[1]
        }
        progress(25)
        val low = Array(n) { FloatArray(lw * lh * 3) }
        buildLow(low)
        progress(40)
        val weights = lowWeights(low)
        progress(45)
        fuse(low, weights)
        progress(100)
        return null
    }

    private fun grey(src: PhotoSource): ByteArray {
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

    private class Level(val w: Int, val h: Int, val g: ByteArray)

    private fun halve(l: Level): Level {
        val nw = l.w / 2
        val nh = l.h / 2
        val g = ByteArray(nw * nh)
        for (y in 0 until nh) for (x in 0 until nw) {
            val i = (2 * y) * l.w + 2 * x
            g[y * nw + x] = (((l.g[i].toInt() and 255) + (l.g[i + 1].toInt() and 255) +
                (l.g[i + l.w].toInt() and 255) + (l.g[i + l.w + 1].toInt() and 255)) shr 2).toByte()
        }
        return Level(nw, nh, g)
    }

    private fun median(g: ByteArray): Int {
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
    private fun mismatch(a: Level, am: Int, b: Level, bm: Int, dx: Int, dy: Int): Int {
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
    private fun align(ref: ByteArray, img: ByteArray, w: Int, h: Int): IntArray {
        val ra = arrayListOf(Level(w, h, ref))
        val ia = arrayListOf(Level(w, h, img))
        while (min(ra.last().w, ra.last().h) >= 128 && ra.size < 8) {
            ra.add(halve(ra.last()))
            ia.add(halve(ia.last()))
        }
        var dx = 0
        var dy = 0
        for (lv in ra.indices.reversed()) {
            if (lv < ra.lastIndex) {
                dx *= 2
                dy *= 2
            }
            val rm = median(ra[lv].g)
            val im = median(ia[lv].g)
            var best = mismatch(ra[lv], rm, ia[lv], im, dx, dy)
            var bx = dx
            var by = dy
            for (oy in -1..1) for (ox in -1..1) {
                if (ox == 0 && oy == 0) continue
                val e = mismatch(ra[lv], rm, ia[lv], im, dx + ox, dy + oy)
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

    // The rows y0 until y1 of shot k, moved so they line up with shot 0 (edges repeat).
    private fun aligned(k: Int, y0: Int, y1: Int): IntArray {
        val dx = shifts[k][0]
        val dy = shifts[k][1]
        if (dx == 0 && dy == 0) return sources[k].rows(y0, y1)
        val s0 = (y0 + dy).coerceIn(0, h - 1)
        val s1 = (y1 - 1 + dy).coerceIn(0, h - 1) + 1
        val src = sources[k].rows(s0, s1)
        val out = IntArray(w * (y1 - y0))
        for (y in y0 until y1) {
            val row = ((y + dy).coerceIn(0, h - 1) - s0) * w
            val o = (y - y0) * w
            for (x in 0 until w) out[o + x] = src[row + (x + dx).coerceIn(0, w - 1)]
        }
        return out
    }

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

    // How much each shot counts at each 1/8-size spot: well exposed, contrasty and colourful counts more.
    // Weights add up to 1 over the shots, and are blurred so one shot hands over to the next gradually.
    private fun lowWeights(low: Array<FloatArray>): Array<FloatArray> {
        val wt = Array(n) { FloatArray(lw * lh) }
        for (k in 0 until n) {
            val img = low[k]
            val lum = FloatArray(lw * lh) { luma(img[it * 3], img[it * 3 + 1], img[it * 3 + 2]) }
            for (y in 0 until lh) for (x in 0 until lw) {
                val i = y * lw + x
                val r = img[i * 3]
                val g = img[i * 3 + 1]
                val b = img[i * 3 + 2]
                val e = exp(-((r - 0.5f) * (r - 0.5f) + (g - 0.5f) * (g - 0.5f) + (b - 0.5f) * (b - 0.5f)) * 12.5f)
                val up = lum[max(0, y - 1) * lw + x]
                val dn = lum[min(lh - 1, y + 1) * lw + x]
                val lf = lum[y * lw + max(0, x - 1)]
                val rt = lum[y * lw + min(lw - 1, x + 1)]
                val contrast = abs(up + dn + lf + rt - 4 * lum[i])
                val mean = (r + g + b) / 3f
                val sat = sqrt(((r - mean) * (r - mean) + (g - mean) * (g - mean) + (b - mean) * (b - mean)) / 3f)
                wt[k][i] = e * (contrast + 0.005f) * (sat + 0.02f)
            }
        }
        normalize(wt)
        // Blur only between spots of similar brightness (average over the shots), so a bright window's weights
        // do not leak onto the dark wall beside it and leave a halo.
        val guide = FloatArray(lw * lh) { i ->
            var s = 0f
            for (k in 0 until n) s += luma(low[k][i * 3], low[k][i * 3 + 1], low[k][i * 3 + 2])
            s / n
        }
        repeat(5) {
            edgeBlur(wt, guide, lw, lh, 4)
            normalize(wt)
        }
        return wt
    }

    // One blur step for all shots' weights at once; the neighbour weights are worked out once and shared.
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
                val wgt = exp(-(dx * dx + dy * dy) * 0.18f - dg * dg * 150f)
                for (k in a.indices) sums[k] += a[k][i] * wgt
                ws += wgt
            }
            for (k in a.indices) out[k][y * bw + x] = sums[k] / ws
        }
        for (k in a.indices) System.arraycopy(out[k], 0, a[k], 0, bw * bh)
    }

    private fun normalize(wt: Array<FloatArray>) {
        for (i in wt[0].indices) {
            var s = 0f
            for (k in 0 until n) s += wt[k][i]
            if (s < 1e-12f) for (k in 0 until n) wt[k][i] = 1f / n else for (k in 0 until n) wt[k][i] /= s
        }
    }

    private fun fuse(low: Array<FloatArray>, weights: Array<FloatArray>) {
        val xi = IntArray(w)
        val xi1 = IntArray(w)
        val xt = FloatArray(w)
        for (x in 0 until w) {
            val f = ((x + 0.5f) * lw / w - 0.5f).coerceIn(0f, lw - 1f)
            xi[x] = floor(f).toInt()
            xi1[x] = min(xi[x] + 1, lw - 1)
            xt[x] = f - xi[x]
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
                    fuseStrip(y0, y1, low, weights, xi, xi1, xt)
                    synchronized(this) {
                        done++
                        progress(45 + 55 * done / total)
                    }
                })
                y = y1
            }
            for (f in pool.invokeAll(jobs)) f.get()
        } finally {
            pool.shutdown()
        }
    }

    private fun fuseStrip(y0: Int, y1: Int, low: Array<FloatArray>, weights: Array<FloatArray>, xi: IntArray, xi1: IntArray, xt: FloatArray) {
        val px = Array(n) { aligned(it, y0, y1) }
        val out = IntArray(w * (y1 - y0))
        val dr = FloatArray(n)
        val dg = FloatArray(n)
        val db = FloatArray(n)
        val wd = FloatArray(n)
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
                val w00 = (1 - tx) * (1 - ty)
                val w10 = tx * (1 - ty)
                val w01 = (1 - tx) * ty
                val w11 = tx * ty
                val p00 = iy * lw + a
                val p10 = iy * lw + b
                val p01 = iy1 * lw + a
                val p11 = iy1 * lw + b
                var outR = 0f
                var outG = 0f
                var outB = 0f
                var wdSum = 0f
                for (k in 0 until n) {
                    val c = px[k][o + x]
                    val r = ((c shr 16) and 255) / 255f
                    val g = ((c shr 8) and 255) / 255f
                    val bl = (c and 255) / 255f
                    val lo = low[k]
                    val br = lo[p00 * 3] * w00 + lo[p10 * 3] * w10 + lo[p01 * 3] * w01 + lo[p11 * 3] * w11
                    val bg = lo[p00 * 3 + 1] * w00 + lo[p10 * 3 + 1] * w10 + lo[p01 * 3 + 1] * w01 + lo[p11 * 3 + 1] * w11
                    val bb = lo[p00 * 3 + 2] * w00 + lo[p10 * 3 + 2] * w10 + lo[p01 * 3 + 2] * w01 + lo[p11 * 3 + 2] * w11
                    val wk = weights[k]
                    val wb = wk[p00] * w00 + wk[p10] * w10 + wk[p01] * w01 + wk[p11] * w11
                    outR += wb * br
                    outG += wb * bg
                    outB += wb * bb
                    dr[k] = r - br
                    dg[k] = g - bg
                    db[k] = bl - bb
                    val l = luma(r, g, bl)
                    wd[k] = exp(-(l - 0.5f) * (l - 0.5f) * 12.5f) * (min(abs(luma(dr[k], dg[k], db[k])), 0.05f) + 0.01f)
                    wdSum += wd[k]
                }
                for (k in 0 until n) {
                    val s = wd[k] / wdSum
                    outR += s * dr[k]
                    outG += s * dg[k]
                    outB += s * db[k]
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
