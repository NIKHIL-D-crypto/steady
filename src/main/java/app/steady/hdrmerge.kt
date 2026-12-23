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
import kotlin.math.roundToInt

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

// 4x3 local shift grid: starts from global MTB (gx, gy) and refines each tile locally so handheld
// wrist roll, tilt, and rolling-shutter wobble align cleanly across corners as well as the centre.
private class TileField(
    val cols: Int,
    val rows: Int,
    val dx: FloatArray,
    val dy: FloatArray,
    val minDy: Int,
    val maxDy: Int,
    val isZero: Boolean,
)

private fun zeroField(): TileField = TileField(1, 1, floatArrayOf(0f), floatArrayOf(0f), 0, 0, true)

private fun readGrey(src: PhotoSource, w: Int, h: Int, strip: Int): ByteArray {
    val out = ByteArray(w * h)
    var y = 0
    while (y < h) {
        val y1 = min(h, y + strip)
        val px = src.rows(y, y1)
        if (!NativeCore.argbToGrey(px, out, y * w, px.size)) {
            for (i in px.indices) {
                val c = px[i]
                out[y * w + i] = ((((c shr 16) and 255) * 54 + ((c shr 8) and 255) * 183 + (c and 255) * 19) shr 8).toByte()
            }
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
    val step = if (a.w > 1200) 2 else 1
    var err = 0
    var y = max(0, -dy)
    val yEnd = min(a.h, a.h - dy)
    val xStart = max(0, -dx)
    val xEnd = min(a.w, a.w - dx)
    while (y < yEnd) {
        val ra = y * a.w
        val rb = (y + dy) * b.w + dx
        var x = xStart
        while (x < xEnd) {
            val va = a.g[ra + x].toInt() and 255
            val vb = b.g[rb + x].toInt() and 255
            if (abs(va - am) > 4 && abs(vb - bm) > 4 && (va > am) != (vb > bm)) err++
            x += step
        }
        y += step
    }
    return err
}

// Returns global dx, dy such that img(x + dx, y + dy) matches ref(x, y).
private fun alignGrey(ref: ByteArray, img: ByteArray, w: Int, h: Int): IntArray {
    NativeCore.alignGrey(ref, img, w, h)?.let { return it }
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

// Builds a smooth 4x3 local alignment field around global MTB (gx, gy) to absorb handheld roll & tilt.
private fun alignTiles(ref: ByteArray, img: ByteArray, w: Int, h: Int, gx: Int, gy: Int): TileField {
    val cols = 4
    val rows = 3
    if (w < 256 || h < 256) {
        return TileField(1, 1, floatArrayOf(gx.toFloat()), floatArrayOf(gy.toFloat()), gy, gy, gx == 0 && gy == 0)
    }
    NativeCore.alignTiles(ref, img, w, h, gx, gy)?.let { (sdx, sdy) ->
        var minY = Int.MAX_VALUE
        var maxY = Int.MIN_VALUE
        var zero = true
        for (i in sdx.indices) {
            if (abs(sdx[i]) > 0.25f || abs(sdy[i]) > 0.25f) zero = false
            minY = min(minY, floor(sdy[i]).toInt())
            maxY = max(maxY, ceil(sdy[i]).toInt())
        }
        return TileField(cols, rows, sdx, sdy, minY, maxY, zero)
    }
    // Downsample by 4x for fast local search (±6 quarter-res px = ±24 full-res px, ~1.5 deg wrist roll).
    val r2 = halveLevel(halveLevel(AlignLevel(w, h, ref)))
    val i2 = halveLevel(halveLevel(AlignLevel(w, h, img)))
    val sw = r2.w
    val sh = r2.h
    val bx = (gx / 4f).roundToInt()
    val by = (gy / 4f).roundToInt()
    val tw = sw / cols
    val th = sh / rows
    val dx = FloatArray(cols * rows) { gx.toFloat() }
    val dy = FloatArray(cols * rows) { gy.toFloat() }

    for (ty in 0 until rows) for (tx in 0 until cols) {
        val x0 = tx * tw + 8
        val x1 = min(sw - 8, (tx + 1) * tw - 8)
        val y0 = ty * th + 8
        val y1 = min(sh - 8, (ty + 1) * th - 8)
        if (x1 <= x0 || y1 <= y0) continue

        // Skip flat textureless tiles (like plain walls) so noise never pulls them off the global shift.
        var grad = 0L
        var gCnt = 0L
        var yy = y0
        while (yy < y1) {
            val rRow = yy * sw
            var xx = x0
            while (xx < x1) {
                grad += abs((r2.g[rRow + xx + 1].toInt() and 255) - (r2.g[rRow + xx].toInt() and 255))
                gCnt++
                xx += 2
            }
            yy += 2
        }
        if (gCnt == 0L || grad.toDouble() / gCnt < 3.0) continue

        fun tileCost(ox: Int, oy: Int): Double {
            val sdx = bx + ox
            val sdy = by + oy
            var sum = 0L
            var cnt = 0L
            var y = max(y0, -sdy)
            val yEnd = min(y1, sh - sdy)
            val xStart = max(x0, -sdx)
            val xEnd = min(x1, sw - sdx)
            while (y < yEnd) {
                val ra = y * sw
                val rb = (y + sdy) * sw + sdx
                var x = xStart
                while (x < xEnd) {
                    sum += abs((r2.g[ra + x].toInt() and 255) - (i2.g[rb + x].toInt() and 255))
                    cnt++
                    x += 2
                }
                y += 2
            }
            return if (cnt > 20L) sum.toDouble() / cnt else Double.MAX_VALUE
        }

        val baseCost = tileCost(0, 0)
        var bestCost = baseCost
        var bestOx = 0
        var bestOy = 0
        // Coarse step-2 search then ±1 refinement (fast: only 49 + 8 = 57 tiny checks per tile).
        for (oy in -6..6 step 2) for (ox in -6..6 step 2) {
            if (ox == 0 && oy == 0) continue
            val c = tileCost(ox, oy)
            if (c < bestCost) {
                bestCost = c
                bestOx = ox
                bestOy = oy
            }
        }
        val cx = bestOx
        val cy = bestOy
        for (oy in (cy - 1)..(cy + 1)) for (ox in (cx - 1)..(cx + 1)) {
            if (ox < -6 || ox > 6 || oy < -6 || oy > 6) continue
            val c = tileCost(ox, oy)
            if (c < bestCost) {
                bestCost = c
                bestOx = ox
                bestOy = oy
            }
        }
        if (bestCost < baseCost * 0.94) {
            dx[ty * cols + tx] = (gx + bestOx * 4).toFloat()
            dy[ty * cols + tx] = (gy + bestOy * 4).toFloat()
        }
    }

    // One gentle smoothing pass across neighbours so local shifts never tear straight lines.
    val sdx = FloatArray(cols * rows)
    val sdy = FloatArray(cols * rows)
    for (ty in 0 until rows) for (tx in 0 until cols) {
        var ax = 0f
        var ay = 0f
        var ws = 0f
        for (oy in -1..1) for (ox in -1..1) {
            val nx = (tx + ox).coerceIn(0, cols - 1)
            val ny = (ty + oy).coerceIn(0, rows - 1)
            val wgt = if (ox == 0 && oy == 0) 4f else 1f
            ax += dx[ny * cols + nx] * wgt
            ay += dy[ny * cols + nx] * wgt
            ws += wgt
        }
        sdx[ty * cols + tx] = ax / ws
        sdy[ty * cols + tx] = ay / ws
    }

    var minY = Int.MAX_VALUE
    var maxY = Int.MIN_VALUE
    var zero = true
    for (i in sdx.indices) {
        if (abs(sdx[i]) > 0.25f || abs(sdy[i]) > 0.25f) zero = false
        minY = min(minY, floor(sdy[i]).toInt())
        maxY = max(maxY, ceil(sdy[i]).toInt())
    }
    return TileField(cols, rows, sdx, sdy, minY, maxY, zero)
}

// Reads rows y0..y1 of src warped by the smooth 4x3 TileField so translated + slightly rotated frames line up cleanly.
private fun alignedStripTiled(src: PhotoSource, f: TileField, w: Int, h: Int, y0: Int, y1: Int): IntArray {
    if (f.isZero) return src.rows(y0, y1)
    val s0 = (y0 + f.minDy).coerceIn(0, h - 1)
    val s1 = (y1 - 1 + f.maxDy).coerceIn(0, h - 1) + 1
    val raw = src.rows(s0, s1)
    NativeCore.warpStrip(raw, w, h, s0, s1, y0, y1, f.cols, f.rows, f.dx, f.dy)?.let { return it }
    val out = IntArray(w * (y1 - y0))

    val cols = f.cols
    val rows = f.rows
    val xi0 = IntArray(w)
    val xi1 = IntArray(w)
    val xt = FloatArray(w)
    for (x in 0 until w) {
        val u = ((x + 0.5f) * cols / w - 0.5f).coerceIn(0f, (cols - 1).toFloat())
        xi0[x] = floor(u).toInt()
        xi1[x] = min(xi0[x] + 1, cols - 1)
        xt[x] = u - xi0[x]
    }

    for (y in y0 until y1) {
        val v = ((y + 0.5f) * rows / h - 0.5f).coerceIn(0f, (rows - 1).toFloat())
        val yi0 = floor(v).toInt()
        val yi1 = min(yi0 + 1, rows - 1)
        val ty = v - yi0
        val oRow = (y - y0) * w
        val r0 = yi0 * cols
        val r1 = yi1 * cols
        for (x in 0 until w) {
            val a = xi0[x]
            val b = xi1[x]
            val tx = xt[x]
            val w00 = (1f - tx) * (1f - ty)
            val w10 = tx * (1f - ty)
            val w01 = (1f - tx) * ty
            val w11 = tx * ty
            val dxf = f.dx[r0 + a] * w00 + f.dx[r0 + b] * w10 + f.dx[r1 + a] * w01 + f.dx[r1 + b] * w11
            val dyf = f.dy[r0 + a] * w00 + f.dy[r0 + b] * w10 + f.dy[r1 + a] * w01 + f.dy[r1 + b] * w11
            val sx = (x + dxf + 0.5f).toInt().coerceIn(0, w - 1)
            val sy = ((y + dyf + 0.5f).toInt().coerceIn(0, h - 1) - s0).coerceIn(0, s1 - s0 - 1)
            out[oRow + x] = raw[sy * w + sx]
        }
    }
    return out
}

// Fast Tenengrad/Laplacian sharpness score on the center 50% of a greyscale frame (sampled every 2 px).
private fun centerSharpness(g: ByteArray, w: Int, h: Int): Double {
    NativeCore.centerSharpness(g, w, h)?.let { return it }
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

// Merges shots of one scene taken at different brightness (a bracket) into one natural HDR picture:
//  - Anchored on shot 0 (0 EV) so midtones, true blacks, crisp whites, and natural colours are preserved.
//  - Borrows highlight detail from the darker shot (-2 EV) ONLY where shot 0 is near-clipped, lifted smoothly
//    so bright windows/skies stay bright with detail instead of turning muddy mid-grey.
//  - Borrows shadow detail from the brighter shot (+2 EV) ONLY where shot 0 is deeply crushed, capped gently
//    so blacks stay deep and never wash out into grey fog.
//  - Uses 4x3 local tile alignment on top of MTB so handheld wrist roll between bracket shots stays sharp.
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

    val shifts = Array(n) { IntArray(2) }
    private val fields = Array(n) { zeroField() }
    var timing: String = ""
        private set

    fun run(): String? {
        if (n < 2) return "Need at least two shots"
        if (sources.any { it.width != w || it.height != h }) return "The shots have different sizes"
        val t0 = System.currentTimeMillis()
        val pool = Executors.newFixedThreadPool(max(2, min(4, Runtime.getRuntime().availableProcessors())))
        try {
            val greys = sources.map { src -> pool.submit(Callable { readGrey(src, w, h, strip) }) }.map { it.get() }
            val tGrey = System.currentTimeMillis()
            progress(15)

            val alignFutures = (1 until n).map { k ->
                pool.submit(Callable {
                    val s = alignGrey(greys[0], greys[k], w, h)
                    Triple(k, s, alignTiles(greys[0], greys[k], w, h, s[0], s[1]))
                })
            }
            for (f in alignFutures) {
                val (k, s, field) = f.get()
                shifts[k][0] = s[0]
                shifts[k][1] = s[1]
                fields[k] = field
            }
            val tAlign = System.currentTimeMillis()
            progress(25)

            val low = Array(n) { FloatArray(lw * lh * 3) }
            buildLow(low, pool)
            val tLow = System.currentTimeMillis()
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
            val tBlur = System.currentTimeMillis()
            progress(50)
            fuse(darkIdx, brightIdx, wDark, wBright, pool)
            val tFuse = System.currentTimeMillis()
            timing = "Profile(native=${NativeCore.available}): grey=${tGrey - t0}ms align=${tAlign - tGrey}ms low=${tLow - tAlign}ms blur=${tBlur - tLow}ms fuse=${tFuse - tBlur}ms"
            progress(100)
            return null
        } finally {
            pool.shutdown()
        }
    }

    private fun aligned(k: Int, y0: Int, y1: Int): IntArray =
        alignedStripTiled(sources[k], fields[k], w, h, y0, y1)

    // Each shot (lined up) at 1/8 size: one worker per shot keeps each BitmapRegionDecoder single-threaded.
    private fun buildLow(low: Array<FloatArray>, pool: java.util.concurrent.ExecutorService) {
        val jobs = (0 until n).map { k ->
            pool.submit(Callable {
                val acc = low[k]
                var y = 0
                while (y < h) {
                    val y1 = min(h, y + strip)
                    val px = aligned(k, y, y1)
                    if (!NativeCore.accumulateLow(px, w, y, y1, block, lw, acc)) {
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
                for (by in 0 until lh) for (bx in 0 until lw) {
                    val count = (min(block, w - bx * block) * min(block, h - by * block)).toFloat()
                    val i = (by * lw + bx) * 3
                    acc[i] /= count
                    acc[i + 1] /= count
                    acc[i + 2] /= count
                }
            })
        }
        for (f in jobs) f.get()
    }

    private fun luma(r: Float, g: Float, b: Float) = 0.2126f * r + 0.7152f * g + 0.0722f * b

    private fun smoothstep(edge0: Float, edge1: Float, x: Float): Float {
        val t = ((x - edge0) / (edge1 - edge0)).coerceIn(0f, 1f)
        return t * t * (3f - 2f * t)
    }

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
            if (hasDark) wDark[i] = 0.85f * smoothstep(0.80f, 0.97f, maxC)
            if (hasBright) wBright[i] = 0.40f * (1f - smoothstep(0.04f, 0.24f, l))
        }
        if (!NativeCore.edgeBlur(wDark, wBright, guide, lw, lh, 5, 4)) {
            val masks = arrayOf(wDark, wBright)
            repeat(4) { edgeBlur(masks, guide, lw, lh, 5) }
        }
        return Pair(wDark, wBright)
    }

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

    private fun fuse(
        darkIdx: Int, brightIdx: Int, wDark: FloatArray, wBright: FloatArray,
        pool: java.util.concurrent.ExecutorService,
    ) {
        val xi = IntArray(w)
        val xi1 = IntArray(w)
        val xt = FloatArray(w)
        for (x in 0 until w) {
            val f = ((x + 0.5f) * lw / w - 0.5f).coerceIn(0f, lw - 1f)
            xi[x] = floor(f).toInt()
            xi1[x] = min(xi[x] + 1, lw - 1)
            xt[x] = f - xi[x]
        }
        val darkLift = FloatArray(256) { v -> (v / 255f).pow(0.68f) }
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
    }

    private fun fuseStrip(
        y0: Int, y1: Int, darkIdx: Int, brightIdx: Int,
        wDark: FloatArray, wBright: FloatArray, darkLift: FloatArray,
        xi: IntArray, xi1: IntArray, xt: FloatArray,
    ) {
        val px0 = aligned(0, y0, y1)
        val pxDark = if (darkIdx >= 0) aligned(darkIdx, y0, y1) else null
        val pxBright = if (brightIdx >= 0) aligned(brightIdx, y0, y1) else null
        NativeCore.hdrFuseStrip(px0, pxDark, pxBright, w, h, y0, y1, lw, lh, wDark, wBright, darkLift)?.let {
            sink.put(y0, it)
            return
        }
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