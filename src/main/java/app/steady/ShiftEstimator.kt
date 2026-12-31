package app.steady

import java.nio.ByteBuffer
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

internal const val SMALL = 240 // long side, in pixels, of the tiny picture we measure motion on (1.5x sharper micro-shake detection)
private const val RANGE = 20   // biggest jump between two frames in small pixels (~160 px on 1080p)
private const val LOCAL_RANGE = 5 // tile search radius around the full-frame coarse shift (blocks periodic foliage aliasing)
private const val MAX_PEN_DIST = 8f // caps distance tiebreaker so sudden footsteps are never suppressed
private const val STILL_PX = 0.06f // tile shift small enough to count as tripod-still (~0.5 px on 1080p) without swallowing hand tremor
private const val MIN_STILL_BORDER = 4 // textured border tiles locked near zero prove the camera is truly stationary

// Measures how far the picture moved between two tiny grey frames using coarse-to-fine normalized
// cross-correlation (NCC) on tile brightness-difference profiles:
//  1. Sums the existing tile profiles into full-frame X/Y profiles (zero extra GPU/CPU readback) for
//     a blur-tolerant coarse shift that resists cross-axis tile loss during fast pans and footsteps.
//  2. Refines each tile with guided NCC around the coarse shift, then aggregates via MAD-rejected
//     confidence-weighted median/mean (eliminating zero-pull bias during fast pans).
//  3. Estimates roll from long-baseline (b^2-weighted) confident tile pairs and writes overall
//     tracking confidence to out[3] (when out.size >= 4) so the stabilizer damps blurry outlier frames.
class ShiftEstimator(private val w: Int, private val h: Int) {
    internal val gx = if (w >= h) 4 else 3 // tiles across and down
    internal val gy = if (w >= h) 3 else 4
    internal val tw = w / gx
    internal val th = h / gy
    private val usedW = gx * tw
    private val usedH = gy * th
    private val tiles = gx * gy

    // Per-tile and full-frame brightness-difference profiles (pre-allocated for GC-free 30 fps operation).
    private var colP = Array(tiles) { FloatArray(tw - 1) }
    private var rowP = Array(tiles) { FloatArray(th - 1) }
    private var prevColP = Array(tiles) { FloatArray(tw - 1) }
    private var prevRowP = Array(tiles) { FloatArray(th - 1) }
    private var gColP = FloatArray(max(1, usedW - 1))
    private var gRowP = FloatArray(max(1, usedH - 1))
    private var prevGColP = FloatArray(max(1, usedW - 1))
    private var prevGRowP = FloatArray(max(1, usedH - 1))
    private val gColTmp = IntArray(usedW)
    private val gRowTmp = IntArray(usedH)

    private val cpuColSum = IntArray(gy * w)
    private val cpuRowSum = IntArray(gx * h)
    private val tileX = FloatArray(tiles) { (it % gx * tw + tw / 2f) - w / 2f } // tile centres, from the picture centre
    private val tileY = FloatArray(tiles) { (it / gx * th + th / 2f) - h / 2f } // (y up, like the rows)
    private val dxs = FloatArray(tiles)
    private val dys = FloatArray(tiles)
    private val confX = FloatArray(tiles)
    private val confY = FloatArray(tiles)
    private val nccBuf = FloatArray(2 * RANGE + 1)
    private val votes = FloatArray(tiles * tiles)
    private val weights = FloatArray(tiles * tiles)
    private val sortVals = FloatArray(tiles * tiles)
    private val sortWeights = FloatArray(tiles * tiles)
    private val absDev = FloatArray(tiles * tiles)
    private val shiftRes = FloatArray(2)
    private val robustRes = FloatArray(2)

    private var prevDx = 0f
    private var prevDy = 0f
    private var hasPrev = false

    fun reset() {
        hasPrev = false
        prevDx = 0f
        prevDy = 0f
    }

    internal fun computeSums(rgba: ByteBuffer, colOut: IntArray, rowOut: IntArray) {
        colOut.fill(0)
        rowOut.fill(0)
        for (y in 0 until usedH) {
            for (x in 0 until usedW) {
                val v = rgba.get((y * w + x) * 4).toInt() and 0xFF
                colOut[(y / th) * w + x] += v
                rowOut[(x / tw) * h + y] += v
            }
        }
    }

    // rgba holds w*h pixels, bottom row first. out[0] = movement to the right, out[1] = movement up, in pixels;
    // out[2] = roll, anticlockwise, in radians; optional out[3] = tracking confidence in [0, 1].
    fun estimate(rgba: ByteBuffer, out: FloatArray) {
        computeSums(rgba, cpuColSum, cpuRowSum)
        estimateFromSums(cpuColSum, cpuRowSum, out)
    }

    // Same motion estimate driven directly from pre-summed tile profiles (computed on GPU or CPU).
    internal fun estimateFromSums(colSum: IntArray, rowSum: IntArray, out: FloatArray) {
        out[0] = 0f
        out[1] = 0f
        out[2] = 0f
        if (out.size >= 4) out[3] = 0f

        // Full-frame profiles summed from the existing tile sums (zero extra GPU work or readback).
        gColTmp.fill(0)
        for (ty in 0 until gy) {
            val base = ty * w
            for (x in 0 until usedW) gColTmp[x] += colSum[base + x]
        }
        for (k in 0 until usedW - 1) gColP[k] = (gColTmp[k + 1] - gColTmp[k]).toFloat()

        gRowTmp.fill(0)
        for (tx in 0 until gx) {
            val base = tx * h
            for (y in 0 until usedH) gRowTmp[y] += rowSum[base + y]
        }
        for (k in 0 until usedH - 1) gRowP[k] = (gRowTmp[k + 1] - gRowTmp[k]).toFloat()

        // Per-tile neighbour differences drop overall brightness so exposure flicker matters less.
        val scaleCol = h.toFloat() / th
        val scaleRow = w.toFloat() / tw
        for (i in 0 until tiles) {
            val x0 = i % gx * tw
            val y0 = i / gx * th
            val cBase = i / gx * w + x0
            val rBase = i % gx * h + y0
            val cp = colP[i]
            val rp = rowP[i]
            for (k in 0 until tw - 1) cp[k] = scaleCol * (colSum[cBase + k + 1] - colSum[cBase + k])
            for (k in 0 until th - 1) rp[k] = scaleRow * (rowSum[rBase + k + 1] - rowSum[rBase + k])
        }

        if (hasPrev) {
            // 1. Full-frame coarse NCC shift with gentle capped continuity tiebreaker to avoid periodic foliage aliasing.
            shiftNcc(gColP, prevGColP, -RANGE, RANGE, prevDx, 0.004f, 8f, 0.32f, shiftRes)
            val gdx = shiftRes[0]
            val gcx = shiftRes[1]
            shiftNcc(gRowP, prevGRowP, -RANGE, RANGE, prevDy, 0.004f, 8f, 0.32f, shiftRes)
            val gdy = shiftRes[0]
            val gcy = shiftRes[1]
            val hasGx = !gdx.isNaN()
            val hasGy = !gdy.isNaN()

            val sxLo = if (hasGx) gdx.roundToInt() - LOCAL_RANGE else -RANGE
            val sxHi = if (hasGx) gdx.roundToInt() + LOCAL_RANGE else RANGE
            val syLo = if (hasGy) gdy.roundToInt() - LOCAL_RANGE else -RANGE
            val syHi = if (hasGy) gdy.roundToInt() + LOCAL_RANGE else RANGE
            val priorX = if (hasGx) gdx else prevDx
            val priorY = if (hasGy) gdy else prevDy

            // 2. Guided per-tile NCC refinement.
            for (i in 0 until tiles) {
                shiftNcc(colP[i], prevColP[i], sxLo, sxHi, priorX, 0.002f, 10f, 0.40f, shiftRes)
                dxs[i] = shiftRes[0]
                confX[i] = shiftRes[1]
                shiftNcc(rowP[i], prevRowP[i], syLo, syHi, priorY, 0.002f, 10f, 0.40f, shiftRes)
                dys[i] = shiftRes[0]
                confY[i] = shiftRes[1]
            }

            // Border still-anchor veto: only engages when global shift also agrees near zero (prevents false mid-pan resets).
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
            val lockedX = stillBorderX >= MIN_STILL_BORDER && (!hasGx || abs(gdx) <= 0.35f)
            val lockedY = stillBorderY >= MIN_STILL_BORDER && (!hasGy || abs(gdy) <= 0.35f)

            if (stillBorderBoth >= MIN_STILL_BORDER && lockedX && lockedY) {
                if (out.size >= 4) out[3] = 1f
                prevDx *= 0.5f
                prevDy *= 0.5f
            } else {
                // 3. Roll from long-baseline (b^2-weighted) confident tile pairs; MAD trimming rejects moving-object outliers.
                var rn = 0
                for (i in 0 until tiles) {
                    for (j in i + 1 until tiles) {
                        if (i / gx == j / gx && !dys[i].isNaN() && !dys[j].isNaN()) {
                            val cMin = min(confY[i], confY[j])
                            if (cMin > 0.30f) {
                                val b = tileX[j] - tileX[i]
                                votes[rn] = (dys[j] - dys[i]) / b
                                weights[rn] = (b * b) * cMin
                                rn++
                            }
                        }
                        if (i % gx == j % gx && !dxs[i].isNaN() && !dxs[j].isNaN()) {
                            val cMin = min(confX[i], confX[j])
                            if (cMin > 0.30f) {
                                val b = tileY[j] - tileY[i]
                                votes[rn] = -(dxs[j] - dxs[i]) / b
                                weights[rn] = (b * b) * cMin
                                rn++
                            }
                        }
                    }
                }
                var roll = 0f
                if (rn >= 6) {
                    robustWeighted(votes, weights, rn, 0.003f, robustRes)
                    val pairScale = ((rn - 4) / 10f).coerceIn(0f, 1f)
                    val candRoll = robustRes[0] * pairScale * robustRes[1]
                    if (abs(candRoll) <= 0.035f) roll = candRoll
                }
                out[2] = roll

                // 4. Unbiased MAD-filtered translation from tiles, falling back gracefully to full-frame coarse shift on blur.
                var cxOut = 0f
                if (lockedX) {
                    cxOut = 1f
                } else {
                    var nx = 0
                    var cSumX = 0f
                    for (i in 0 until tiles) {
                        if (!dxs[i].isNaN()) {
                            votes[nx] = dxs[i] + roll * tileY[i]
                            weights[nx] = 0.2f + confX[i]
                            cSumX += confX[i]
                            nx++
                        }
                    }
                    if (nx >= 3) {
                        robustWeighted(votes, weights, nx, 0.40f, robustRes)
                        out[0] = robustRes[0]
                        cxOut = min(1f, nx / 6f) * (0.4f + 0.6f * (cSumX / nx)) * robustRes[1]
                    } else if (hasGx) {
                        out[0] = gdx
                        cxOut = 0.55f * gcx
                    }
                }

                var cyOut = 0f
                if (lockedY) {
                    cyOut = 1f
                } else {
                    var ny = 0
                    var cSumY = 0f
                    for (i in 0 until tiles) {
                        if (!dys[i].isNaN()) {
                            votes[ny] = dys[i] - roll * tileX[i]
                            weights[ny] = 0.2f + confY[i]
                            cSumY += confY[i]
                            ny++
                        }
                    }
                    if (ny >= 3) {
                        robustWeighted(votes, weights, ny, 0.40f, robustRes)
                        out[1] = robustRes[0]
                        cyOut = min(1f, ny / 6f) * (0.4f + 0.6f * (cSumY / ny)) * robustRes[1]
                    } else if (hasGy) {
                        out[1] = gdy
                        cyOut = 0.55f * gcy
                    }
                }

                val overallConf = 0.5f * (cxOut + cyOut)
                if (out.size >= 4) out[3] = overallConf
                prevDx = 0.55f * prevDx + 0.45f * out[0]
                prevDy = 0.55f * prevDy + 0.45f * out[1]
            }
        } else if (out.size >= 4) {
            out[3] = 1f
        }

        val c = prevColP; prevColP = colP; colP = c
        val r = prevRowP; prevRowP = rowP; rowP = r
        val gc = prevGColP; prevGColP = gColP; gColP = gc
        val gr = prevGRowP; prevGRowP = gRowP; gRowP = gr
        hasPrev = true
    }

    // Weighted median followed by MAD-inlier weighted mean (unbiased on fast pans, immune to moving-subject outliers).
    // Writes res[0] = value, res[1] = inlier fraction in [0, 1].
    private fun robustWeighted(vals: FloatArray, ws: FloatArray, n: Int, baseTol: Float, res: FloatArray) {
        if (n <= 0) {
            res[0] = 0f
            res[1] = 0f
            return
        }
        for (i in 0 until n) {
            sortVals[i] = vals[i]
            sortWeights[i] = ws[i]
        }
        for (i in 1 until n) {
            val v = sortVals[i]
            val wt = sortWeights[i]
            var j = i - 1
            while (j >= 0 && sortVals[j] > v) {
                sortVals[j + 1] = sortVals[j]
                sortWeights[j + 1] = sortWeights[j]
                j--
            }
            sortVals[j + 1] = v
            sortWeights[j + 1] = wt
        }
        var totalW = 0f
        for (i in 0 until n) totalW += sortWeights[i]
        val halfW = totalW * 0.5f
        var accW = 0f
        var med = sortVals[n - 1]
        for (i in 0 until n) {
            accW += sortWeights[i]
            if (accW >= halfW) {
                med = sortVals[i]
                break
            }
        }
        for (i in 0 until n) absDev[i] = abs(vals[i] - med)
        for (i in 1 until n) {
            val d = absDev[i]
            var j = i - 1
            while (j >= 0 && absDev[j] > d) {
                absDev[j + 1] = absDev[j]
                j--
            }
            absDev[j + 1] = d
        }
        val mad = absDev[n / 2]
        val tol = max(baseTol, 2.2f * mad)
        var num = 0f
        var den = 0f
        var inliers = 0
        for (i in 0 until n) {
            if (abs(vals[i] - med) <= tol) {
                num += vals[i] * ws[i]
                den += ws[i]
                inliers++
            }
        }
        res[0] = if (den > 1e-9f) num / den else med
        res[1] = inliers.toFloat() / n.toFloat()
    }

    // Scale- and exposure-invariant normalized cross-correlation (NCC) shift in [sLo..sHi] with parabolic sub-pixel peak.
    // Writes res[0] = shift (NaN if unsure), res[1] = confidence in [0, 1].
    private fun shiftNcc(
        cur: FloatArray,
        prev: FloatArray,
        sLoIn: Int,
        sHiIn: Int,
        priorS: Float,
        priorPen: Float,
        minEnergy: Float,
        minNcc: Float,
        res: FloatArray,
    ) {
        val len = cur.size
        val maxLag = min(RANGE, max(0, len - 12))
        val sLo = max(-maxLag, sLoIn)
        val sHi = min(maxLag, sHiIn)
        if (sLo > sHi || len < 12) {
            res[0] = Float.NaN
            res[1] = 0f
            return
        }
        var eCur = 0f
        var ePrev = 0f
        for (i in 0 until len) {
            eCur += abs(cur[i])
            ePrev += abs(prev[i])
        }
        val invLen = 1f / len
        if (eCur * invLen < minEnergy || ePrev * invLen < minEnergy) {
            res[0] = Float.NaN
            res[1] = 0f
            return
        }

        val count = sHi - sLo + 1
        var sumNcc = 0f
        var bestScore = -1e9f
        var bestNcc = -1f
        var bestS = sLo
        for (s in sLo..sHi) {
            val i0 = max(0, s)
            val i1 = min(len, len + s)
            var dot = 0f
            var aa = 0f
            var bb = 0f
            for (i in i0 until i1) {
                val a = cur[i]
                val b = prev[i - s]
                dot += a * b
                aa += a * a
                bb += b * b
            }
            val den = sqrt(aa * bb)
            val r = if (den > 1e-6f) dot / den else 0f
            nccBuf[s - sLo] = r
            sumNcc += r
            val score = r - priorPen * min(MAX_PEN_DIST, abs(s - priorS))
            if (score > bestScore) {
                bestScore = score
                bestNcc = r
                bestS = s
            }
        }
        if (bestNcc < minNcc) {
            res[0] = Float.NaN
            res[1] = 0f
            return
        }
        val meanNcc = sumNcc / count
        if (bestNcc - meanNcc < 0.12f && bestNcc < 0.85f) {
            res[0] = Float.NaN
            res[1] = 0f
            return
        }

        val k = bestS - sLo
        var sub = bestS.toFloat()
        if (k in 1 until count - 1) {
            val a = nccBuf[k - 1]
            val b = nccBuf[k]
            val c = nccBuf[k + 1]
            val d = a - 2f * b + c
            if (d < -1e-5f) {
                sub = bestS + (0.5f * (a - c) / d).coerceIn(-0.5f, 0.5f)
            }
        }
        res[0] = sub
        res[1] = ((bestNcc - minNcc) / (1f - minNcc)).coerceIn(0f, 1f)
    }
}
