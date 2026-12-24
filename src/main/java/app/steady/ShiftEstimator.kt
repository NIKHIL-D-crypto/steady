package app.steady

import java.nio.ByteBuffer
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

internal const val SMALL = 240 // long side, in pixels, of the tiny picture we measure motion on (1.5x sharper micro-shake detection)
private const val SLIDE_SCALE = 3f   // pixels; how fast a vote for sliding loses weight the bigger the movement it claims
private const val ROLL_SCALE = 0.01f // radians, the same for roll votes
private const val RANGE = 18  // biggest jump between two frames the measurement looks for, in those pixels (same 7.5% frame span)
private const val STILL_PX = 0.06f // tile shift small enough to count as tripod-still (~0.5 px on 1080p) without swallowing hand tremor
private const val MIN_STILL_BORDER = 4 // textured border tiles locked near zero prove the camera is truly stationary

// Measures how far the picture moved between two tiny grey frames, by sliding brightness profiles against each other.
// The picture is cut into tiles and each tile is measured on its own; the middle value of all the tiles wins, so a
// subject moving through a few tiles is outvoted by the still background. The tiles also give roll (turning about the
// lens): tiles further right move up/down by more when the picture turns.
class ShiftEstimator(private val w: Int, private val h: Int) {
    internal val gx = if (w >= h) 4 else 3 // tiles across and down
    internal val gy = if (w >= h) 3 else 4
    internal val tw = w / gx
    internal val th = h / gy
    private val tiles = gx * gy
    // Per tile: brightness differences along its columns (to find sideways movement) and along its rows (up/down).
    private var colP = Array(tiles) { FloatArray(tw - 1) }
    private var rowP = Array(tiles) { FloatArray(th - 1) }
    private var prevColP = Array(tiles) { FloatArray(tw - 1) }
    private var prevRowP = Array(tiles) { FloatArray(th - 1) }
    private val cpuColSum = IntArray(gy * w)
    private val cpuRowSum = IntArray(gx * h)
    private val tileX = FloatArray(tiles) { (it % gx * tw + tw / 2f) - w / 2f } // tile centres, from the picture centre
    private val tileY = FloatArray(tiles) { (it / gx * th + th / 2f) - h / 2f } // (y up, like the rows)
    private val dxs = FloatArray(tiles)
    private val dys = FloatArray(tiles)
    private val votes = FloatArray(tiles * tiles)
    private val weights = FloatArray(tiles * tiles)
    private var hasPrev = false

    fun reset() {
        hasPrev = false
    }

    internal fun computeSums(rgba: ByteBuffer, colOut: IntArray, rowOut: IntArray) {
        colOut.fill(0)
        rowOut.fill(0)
        for (y in 0 until gy * th) {
            for (x in 0 until gx * tw) {
                val v = rgba.get((y * w + x) * 4).toInt() and 0xFF
                colOut[(y / th) * w + x] += v
                rowOut[(x / tw) * h + y] += v
            }
        }
    }

    // rgba holds w*h pixels, bottom row first. out[0] = movement to the right, out[1] = movement up, in pixels;
    // out[2] = roll, anticlockwise, in radians.
    fun estimate(rgba: ByteBuffer, out: FloatArray) {
        computeSums(rgba, cpuColSum, cpuRowSum)
        estimateFromSums(cpuColSum, cpuRowSum, out)
    }

    // Same motion estimate driven directly from pre-summed tile profiles (computed on GPU or CPU).
    internal fun estimateFromSums(colSum: IntArray, rowSum: IntArray, out: FloatArray) {
        out[0] = 0f
        out[1] = 0f
        out[2] = 0f
        // Differences between neighbours keep the edges and drop overall brightness, so exposure changes matter less.
        // Scaled up to what a whole picture would add up to, so the "enough detail" test in shift() fits a tile.
        val scaleCol = h.toFloat() / th
        val scaleRow = w.toFloat() / tw
        for (i in 0 until tiles) {
            val x0 = i % gx * tw
            val y0 = i / gx * th
            for (k in 0 until tw - 1) colP[i][k] = scaleCol * (colSum[i / gx * w + x0 + k + 1] - colSum[i / gx * w + x0 + k])
            for (k in 0 until th - 1) rowP[i][k] = scaleRow * (rowSum[i % gx * h + y0 + k + 1] - rowSum[i % gx * h + y0 + k])
        }
        if (hasPrev) {
            for (i in 0 until tiles) {
                dxs[i] = shift(colP[i], prevColP[i])
                dys[i] = shift(rowP[i], prevRowP[i])
            }
            // Border still-anchor veto: if enough textured border tiles are locked near zero, the camera is still
            // and a moving foreground subject must not drag translation or inject fake roll.
            var stillBorderX = 0
            var stillBorderY = 0
            var stillBorderBoth = 0
            for (i in 0 until tiles) {
                val tx = i % gx
                val ty = i / gx
                if (tx == 0 || tx == gx - 1 || ty == 0 || ty == gy - 1) {
                    val sx = !dxs[i].isNaN() && abs(dxs[i]) <= STILL_PX
                    val sy = !dys[i].isNaN() && abs(dys[i]) <= STILL_PX
                    if (sx) stillBorderX++
                    if (sy) stillBorderY++
                    if (sx && sy) stillBorderBoth++
                }
            }
            val lockedX = stillBorderX >= MIN_STILL_BORDER
            val lockedY = stillBorderY >= MIN_STILL_BORDER
            if (stillBorderBoth < MIN_STILL_BORDER && !(lockedX && lockedY)) {
                // Roll: how much each tile's up/down movement changes per pixel sideways (tiles in the same row), and its
                // sideways movement per pixel up (tiles in the same column). The middle of all those pairs is the roll.
                var n = 0
                for (i in 0 until tiles) for (j in i + 1 until tiles) {
                    if (i / gx == j / gx && !dys[i].isNaN() && !dys[j].isNaN()) votes[n++] = (dys[j] - dys[i]) / (tileX[j] - tileX[i])
                    if (i % gx == j % gx && !dxs[i].isNaN() && !dxs[j].isNaN()) votes[n++] = -(dxs[j] - dxs[i]) / (tileY[j] - tileY[i])
                }
                val roll = if (n >= 3) middle(votes, n, ROLL_SCALE) else 0f
                out[2] = roll
                // Sideways and up/down: each tile's movement minus the part that roll explains, then the middle value.
                if (!lockedX) {
                    n = 0
                    for (i in 0 until tiles) if (!dxs[i].isNaN()) votes[n++] = dxs[i] + roll * tileY[i]
                    if (n >= 3) out[0] = middle(votes, n, SLIDE_SCALE)
                }
                if (!lockedY) {
                    n = 0
                    for (i in 0 until tiles) if (!dys[i].isNaN()) votes[n++] = dys[i] - roll * tileX[i]
                    if (n >= 3) out[1] = middle(votes, n, SLIDE_SCALE)
                }
            }
        }
        val c = prevColP
        prevColP = colP
        colP = c
        val r = prevRowP
        prevRowP = rowP
        rowP = r
        hasPrev = true
    }

    // The middle value of the first n numbers (they get sorted), where a number counts for less the further it is from
    // zero. When all tiles agree this changes nothing; when they disagree (a subject moving through the picture) the
    // smaller movement wins, because the camera is usually steadier than what it films.
    private fun middle(a: FloatArray, n: Int, scale: Float): Float {
        for (i in 1 until n) { // sort, keeping each weight with its value
            val v = a[i]
            var j = i - 1
            while (j >= 0 && a[j] > v) {
                a[j + 1] = a[j]
                j--
            }
            a[j + 1] = v
        }
        var total = 0f
        for (i in 0 until n) {
            weights[i] = 1f / (1f + abs(a[i]) / scale)
            total += weights[i]
        }
        var sum = 0f
        for (i in 0 until n) {
            sum += weights[i]
            if (sum >= total / 2f) return a[i]
        }
        return a[n - 1]
    }

    // How far (in samples, + = towards higher index) the content of prev has moved to give cur. NaN when unsure.
    private fun shift(cur: FloatArray, prev: FloatArray): Float {
        val n = cur.size
        val cost = FloatArray(2 * RANGE + 1)
        var total = 0f
        var best = Float.MAX_VALUE
        var bestS = 0
        for (s in -RANGE..RANGE) {
            var sum = 0f
            var count = 0
            for (i in max(0, s) until min(n, n + s)) {
                sum += abs(cur[i] - prev[i - s])
                count++
            }
            val c = sum / max(count, 1)
            cost[s + RANGE] = c
            total += c
            if (c < best) {
                best = c
                bestS = s
            }
        }
        val mean = total / cost.size
        // Subtly textured still walls/desks (mean 8..20) still dip sharply at s=0; keep them as 0-votes instead of NaN.
        val subtleStill = bestS == 0 && mean >= 8f && mean - best >= 0.5f * mean
        // A flat picture, or no clear winner among the candidates: better to say "no movement" than to guess.
        if (!subtleStill && (mean < 20f || mean - best < 0.35f * mean)) return Float.NaN
        val k = bestS + RANGE
        if (k in 1 until cost.size - 1) {
            val a = cost[k - 1]
            val b = cost[k]
            val c = cost[k + 1]
            val d = a - 2 * b + c
            if (d > 0f) return bestS + 0.5f * (a - c) / d // sub-pixel: the bottom of the curve through the 3 costs
        }
        return bestS.toFloat()
    }
}
