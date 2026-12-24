package app.steady

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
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
internal class TileField(
    val cols: Int,
    val rows: Int,
    val dx: FloatArray,
    val dy: FloatArray,
    val minDy: Int,
    val maxDy: Int,
    val isZero: Boolean,
)

internal fun zeroField(): TileField = TileField(1, 1, floatArrayOf(0f), floatArrayOf(0f), 0, 0, true)

internal fun readGrey(src: PhotoSource, w: Int, h: Int, strip: Int): ByteArray {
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
internal fun alignGrey(ref: ByteArray, img: ByteArray, w: Int, h: Int): IntArray {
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
internal fun alignTiles(ref: ByteArray, img: ByteArray, w: Int, h: Int, gx: Int, gy: Int): TileField {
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
internal fun alignedStripTiled(src: PhotoSource, f: TileField, w: Int, h: Int, y0: Int, y1: Int): IntArray {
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
internal fun centerSharpness(g: ByteArray, w: Int, h: Int): Double {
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
