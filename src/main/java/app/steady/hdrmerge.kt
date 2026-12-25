package app.steady

import java.util.concurrent.Callable
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow

// Merges shots of one scene taken at different brightness (a bracket) into one natural HDR picture:
//  - Anchored on shot 0 (0 EV) in linearized sRGB light so midtones, true blacks, and natural hues stay intact.
//  - Calibrates true linear exposure ratios (darkGain, brightGain) from overlapping well-exposed blocks.
//  - Rejects moving objects at both 1/8-res block level and per-pixel level (linear radiance + chromaticity deghosting).
//  - Recovers highlights above 1.0 in linear light and applies a C1 photographic log-shoulder with hue preservation.
//  - Verified against native photo_merge.cpp (<= 1 LSB parity).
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

            val darkGain = if (darkIdx >= 0) estimateLinearRatio(low[0], low[darkIdx], true, meanL[0], meanL[darkIdx]) else 1f
            val brightGain = if (brightIdx >= 0) estimateLinearRatio(low[0], low[brightIdx], false, meanL[0], meanL[brightIdx]) else 1f

            val (wDark, wBright) = buildBlendMasks(
                low[0],
                if (darkIdx >= 0) low[darkIdx] else null,
                if (brightIdx >= 0) low[brightIdx] else null,
                darkGain,
                brightGain,
            )
            // Skip highlight shoulder compression if the scene has no meaningful near-clipped highlights.
            val activeDarkIdx = if (darkIdx >= 0 && wDark.any { it > 0.05f }) darkIdx else -1
            val activeBrightIdx = if (brightIdx >= 0 && wBright.any { it > 0.02f }) brightIdx else -1
            val tBlur = System.currentTimeMillis()
            progress(50)
            fuse(activeDarkIdx, activeBrightIdx, darkGain, brightGain, wDark, wBright, pool)
            val tFuse = System.currentTimeMillis()
            timing = "Profile(native=${NativeCore.available}): grey=${tGrey - t0}ms align=${tAlign - tGrey}ms low=${tLow - tAlign}ms blur=${tBlur - tLow}ms fuse=${tFuse - tBlur}ms gD=%.2f gB=%.2f"
                .format(if (activeDarkIdx >= 0) darkGain else 1f, if (activeBrightIdx >= 0) brightGain else 1f)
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

    private fun srgbToLin(u: Float): Float {
        val c = u.coerceIn(0f, 1f)
        return if (c <= 0.04045f) c / 12.92f else ((c + 0.055f) / 1.055f).pow(2.4f)
    }

    private fun linToSrgbByte(l: Float): Int {
        if (l <= 0f) return 0
        if (l >= 1f) return 255
        val u = if (l <= 0.0031308f) l * 12.92f else 1.055f * l.pow(1f / 2.4f) - 0.055f
        return (u * 255f + 0.5f).toInt().coerceIn(0, 255)
    }

    private fun smoothstep(edge0: Float, edge1: Float, x: Float): Float {
        val t = ((x - edge0) / (edge1 - edge0)).coerceIn(0f, 1f)
        return t * t * (3f - 2f * t)
    }

    // Estimates the linear exposure ratio (E0/Edark when isDark, Ebright/E0 otherwise) using median
    // across non-clipped, non-crushed, color-consistent 1/8-res blocks so moving objects cannot bias it.
    private fun estimateLinearRatio(
        low0: FloatArray,
        lowK: FloatArray,
        isDark: Boolean,
        mean0: Float,
        meanK: Float,
    ): Float {
        val size = lw * lh
        val step = max(1, size / 4096)
        val ratios = ArrayList<Float>(min(size, 4096))
        var i = 0
        while (i < size) {
            val r0 = low0[i * 3]; val g0 = low0[i * 3 + 1]; val b0 = low0[i * 3 + 2]
            val rk = lowK[i * 3]; val gk = lowK[i * 3 + 1]; val bk = lowK[i * 3 + 2]
            val max0 = max(r0, max(g0, b0))
            val maxK = max(rk, max(gk, bk))
            val l0 = luma(r0, g0, b0)
            val lk = luma(rk, gk, bk)
            val ok = if (isDark) {
                l0 > 0.12f && max0 < 0.88f && lk > 0.04f && maxK < 0.88f
            } else {
                l0 > 0.04f && max0 < 0.58f && lk > 0.12f && maxK < 0.88f
            }
            if (ok) {
                val s0 = r0 + g0 + b0 + 1e-4f
                val sk = rk + gk + bk + 1e-4f
                val chDiff = abs(r0 / s0 - rk / sk) + abs(g0 / s0 - gk / sk)
                if (chDiff < 0.14f) {
                    val y0 = luma(srgbToLin(r0), srgbToLin(g0), srgbToLin(b0))
                    val yk = luma(srgbToLin(rk), srgbToLin(gk), srgbToLin(bk))
                    if (y0 > 1e-4f && yk > 1e-4f) {
                        val ratio = if (isDark) y0 / yk else yk / y0
                        if (ratio in 1.15f..16.0f) ratios.add(ratio)
                    }
                }
            }
            i += step
        }
        if (ratios.size >= 16) {
            ratios.sort()
            return ratios[ratios.size / 2].coerceIn(1.25f, 12.0f)
        }
        val y0 = max(1e-4f, srgbToLin(mean0))
        val yk = max(1e-4f, srgbToLin(meanK))
        return (if (isDark) y0 / yk else yk / y0).coerceIn(1.25f, 12.0f)
    }

    // 3x3 morphological erosion of a motion-consistency mask so moving-object halos stay suppressed.
    private fun erode3x3(src: FloatArray): FloatArray {
        val out = FloatArray(src.size)
        for (y in 0 until lh) {
            val y0 = max(0, y - 1)
            val y1 = min(lh - 1, y + 1)
            for (x in 0 until lw) {
                val x0 = max(0, x - 1)
                val x1 = min(lw - 1, x + 1)
                var m = 1f
                for (yy in y0..y1) {
                    val row = yy * lw
                    for (xx in x0..x1) {
                        val v = src[row + xx]
                        if (v < m) m = v
                    }
                }
                out[y * lw + x] = m
            }
        }
        return out
    }

    private fun buildBlendMasks(
        low0: FloatArray,
        lowDark: FloatArray?,
        lowBright: FloatArray?,
        darkGain: Float,
        brightGain: Float,
    ): Pair<FloatArray, FloatArray> {
        val size = lw * lh
        val guide = FloatArray(size)
        val wDark = FloatArray(size)
        val wBright = FloatArray(size)
        val cDark = if (lowDark != null) FloatArray(size) { 1f } else null
        val cBright = if (lowBright != null) FloatArray(size) { 1f } else null
        val invBrightGain = 1f / max(1f, brightGain)

        for (i in 0 until size) {
            val r = low0[i * 3]
            val g = low0[i * 3 + 1]
            val b = low0[i * 3 + 2]
            val l = luma(r, g, b)
            guide[i] = l
            val maxC = max(r, max(g, b))
            val l0R = srgbToLin(r); val l0G = srgbToLin(g); val l0B = srgbToLin(b)
            val y0 = luma(l0R, l0G, l0B)

            if (lowDark != null && cDark != null) {
                val baseW = 0.90f * smoothstep(0.76f, 0.96f, maxC)
                val dr = srgbToLin(lowDark[i * 3]) * darkGain
                val dg = srgbToLin(lowDark[i * 3 + 1]) * darkGain
                val db = srgbToLin(lowDark[i * 3 + 2]) * darkGain
                val yD = luma(dr, dg, db)
                val ratio = yD / max(y0, 0.02f)
                var cons = smoothstep(0.42f, 0.72f, ratio)
                val unclipped = 1f - smoothstep(0.84f, 0.97f, maxC)
                if (unclipped > 0.01f && cons > 0.002f) {
                    val hiGate = 1f - smoothstep(1.75f, 3.00f, ratio)
                    val s0 = l0R + l0G + l0B + 1e-4f
                    val sd = dr + dg + db + 1e-4f
                    val chDiff = abs(l0R / s0 - dr / sd) + abs(l0G / s0 - dg / sd) + abs(l0B / s0 - db / sd)
                    val chGate = 1f - smoothstep(0.22f, 0.50f, chDiff)
                    cons *= (1f - unclipped) + unclipped * hiGate * chGate
                }
                cDark[i] = cons
                wDark[i] = baseW * cons
            }

            if (lowBright != null && cBright != null) {
                val baseW = 0.75f * (1f - smoothstep(0.03f, 0.28f, l))
                val brS = lowBright[i * 3]; val bgS = lowBright[i * 3 + 1]; val bbS = lowBright[i * 3 + 2]
                val maxBs = max(brS, max(bgS, bbS))
                val br = srgbToLin(brS) * invBrightGain
                val bg = srgbToLin(bgS) * invBrightGain
                val bb = srgbToLin(bbS) * invBrightGain
                val yB = luma(br, bg, bb)
                var cons = 1f - smoothstep(0.86f, 0.98f, maxBs)
                if (cons > 0.002f) {
                    val ratio = (yB + 0.006f) / (y0 + 0.006f)
                    cons *= (1f - smoothstep(1.85f, 3.20f, ratio)) * smoothstep(0.25f, 0.50f, ratio)
                }
                if (cons > 0.002f && y0 > 0.012f && yB > 0.012f) {
                    val s0 = l0R + l0G + l0B + 1e-4f
                    val sb = br + bg + bb + 1e-4f
                    val chDiff = abs(l0R / s0 - br / sb) + abs(l0G / s0 - bg / sb) + abs(l0B / s0 - bb / sb)
                    cons *= 1f - smoothstep(0.28f, 0.60f, chDiff)
                }
                cBright[i] = cons
                wBright[i] = baseW * cons
            }
        }

        if (!NativeCore.edgeBlur(wDark, wBright, guide, lw, lh, 5, 4)) {
            val masks = arrayOf(wDark, wBright)
            repeat(4) { edgeBlur(masks, guide, lw, lh, 5) }
        }

        // Clamp post-blur masks by eroded consistency so moving silhouettes cannot bleed back across edges.
        if (cDark != null) {
            val eroded = erode3x3(cDark)
            for (i in 0 until size) wDark[i] *= smoothstep(0.05f, 0.45f, eroded[i])
        }
        if (cBright != null) {
            val eroded = erode3x3(cBright)
            for (i in 0 until size) wBright[i] *= smoothstep(0.05f, 0.45f, eroded[i])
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

    private fun solveShoulderC(knee: Float, whitePt: Float): Float {
        if (whitePt <= 1.001f) return 0f
        var lo = 1e-4f
        var hi = 64f
        val span = whitePt - knee
        val head = 1f - knee
        repeat(40) {
            val mid = 0.5f * (lo + hi)
            if (head * mid < ln(1f + mid * span)) lo = mid else hi = mid
        }
        return 0.5f * (lo + hi)
    }

    private fun fuse(
        darkIdx: Int, brightIdx: Int, darkGain: Float, brightGain: Float,
        wDark: FloatArray, wBright: FloatArray,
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
        // darkLift[1..255] = srgbToLin * darkGain (so [255] == darkGain); [0] = -brightGain to keep JNI ABI unchanged.
        val toLin = FloatArray(256) { v -> srgbToLin(v / 255f) }
        val darkLift = FloatArray(256) { v -> if (v == 0) -brightGain else toLin[v] * darkGain }
        val jobs = ArrayList<Callable<Unit>>()
        var y = 0
        var done = 0
        val total = ceil(h / strip.toDouble()).toInt()
        while (y < h) {
            val y0 = y
            val y1 = min(h, y + strip)
            jobs.add(Callable {
                fuseStrip(y0, y1, darkIdx, brightIdx, darkGain, brightGain, wDark, wBright, darkLift, toLin, xi, xi1, xt)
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
        darkGain: Float, brightGain: Float,
        wDark: FloatArray, wBright: FloatArray, darkLift: FloatArray, toLin: FloatArray,
        xi: IntArray, xi1: IntArray, xt: FloatArray,
    ) {
        val px0 = aligned(0, y0, y1)
        val pxDark = if (darkIdx >= 0) aligned(darkIdx, y0, y1) else null
        val pxBright = if (brightIdx >= 0) aligned(brightIdx, y0, y1) else null
        NativeCore.hdrFuseStrip(px0, pxDark, pxBright, w, h, y0, y1, lw, lh, wDark, wBright, darkLift)?.let {
            sink.put(y0, it)
            return
        }

        val knee = 0.55f
        val useShoulder = pxDark != null && darkGain > 1.05f
        val whitePt = if (useShoulder) max(1.25f, darkGain) else 1f
        val shC = if (useShoulder) solveShoulderC(knee, whitePt) else 0f
        val shInvDen = if (useShoulder) 1f / ln(1f + shC * (whitePt - knee)) else 0f
        val invBrightGain = 1f / max(1f, brightGain)

        fun applyShoulder(v: Float): Float {
            if (!useShoulder || v <= knee) return v
            if (v >= whitePt) return 1f
            return knee + (1f - knee) * (ln(1f + shC * (v - knee)) * shInvDen)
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
                val r0u = (c0 ushr 16) and 255
                val g0u = (c0 ushr 8) and 255
                val b0u = c0 and 255
                val r0s = r0u / 255f
                val g0s = g0u / 255f
                val b0s = b0u / 255f
                val max0s = max(r0s, max(g0s, b0s))
                val l0s = luma(r0s, g0s, b0s)

                val lin0R = toLin[r0u]
                val lin0G = toLin[g0u]
                val lin0B = toLin[b0u]
                val y0Lin = luma(lin0R, lin0G, lin0B)

                var hdrR = lin0R
                var hdrG = lin0G
                var hdrB = lin0B
                var touched = false

                if (pxDark != null && max0s > 0.66f) {
                    val wd = wDark[p00] * w00 + wDark[p10] * w10 + wDark[p01] * w01 + wDark[p11] * w11
                    if (wd > 0.002f) {
                        val cd = pxDark[o + x]
                        val dR = toLin[(cd ushr 16) and 255] * darkGain
                        val dG = toLin[(cd ushr 8) and 255] * darkGain
                        val dB = toLin[cd and 255] * darkGain
                        val yD = luma(dR, dG, dB)

                        val dropRatio = yD / max(y0Lin, 0.02f)
                        var gDark = smoothstep(0.42f, 0.72f, dropRatio)
                        val unclipped = 1f - smoothstep(0.86f, 0.98f, max0s)
                        if (unclipped > 0.01f && gDark > 0.002f) {
                            val hiGate = 1f - smoothstep(1.75f, 3.00f, dropRatio)
                            val s0 = lin0R + lin0G + lin0B + 1e-4f
                            val sd = dR + dG + dB + 1e-4f
                            val cDiff = abs(lin0R / s0 - dR / sd) + abs(lin0G / s0 - dG / sd) + abs(lin0B / s0 - dB / sd)
                            val chGate = 1f - smoothstep(0.22f, 0.50f, cDiff)
                            gDark *= (1f - unclipped) + unclipped * hiGate * chGate
                        }
                        if (gDark > 0.002f) {
                            fun checkCh(s0Ch: Float, l0Ch: Float, dCh: Float) {
                                if (s0Ch < 0.85f) {
                                    val hiLim = l0Ch * 2.2f + 0.08f
                                    if (dCh > hiLim) gDark *= 1f - smoothstep(hiLim, hiLim * 1.7f + 0.06f, dCh)
                                    val loLim = l0Ch * 0.42f - 0.03f
                                    if (dCh < loLim) gDark *= smoothstep(max(0f, loLim * 0.4f), loLim, dCh)
                                }
                            }
                            checkCh(r0s, lin0R, dR)
                            checkCh(g0s, lin0G, dG)
                            checkCh(b0s, lin0B, dB)
                        }
                        val wEff = wd * smoothstep(0.68f, 0.94f, max0s) * gDark
                        if (wEff > 0.002f) {
                            hdrR += (dR - hdrR) * wEff
                            hdrG += (dG - hdrG) * wEff
                            hdrB += (dB - hdrB) * wEff
                            touched = true
                        }
                    }
                }

                if (pxBright != null && l0s < 0.31f) {
                    val wb = wBright[p00] * w00 + wBright[p10] * w10 + wBright[p01] * w01 + wBright[p11] * w11
                    if (wb > 0.002f) {
                        val cb = pxBright[o + x]
                        val rbu = (cb ushr 16) and 255
                        val gbu = (cb ushr 8) and 255
                        val bbu = cb and 255
                        val maxBs = max(rbu, max(gbu, bbu)) / 255f
                        val bR = toLin[rbu] * invBrightGain
                        val bG = toLin[gbu] * invBrightGain
                        val bB = toLin[bbu] * invBrightGain
                        val yB = luma(bR, bG, bB)

                        var gBright = 1f - smoothstep(0.86f, 0.98f, maxBs)
                        if (gBright > 0.002f) {
                            val ratio = (yB + 0.006f) / (y0Lin + 0.006f)
                            gBright *= (1f - smoothstep(1.85f, 3.20f, ratio)) * smoothstep(0.25f, 0.50f, ratio)
                        }
                        if (gBright > 0.002f && y0Lin > 0.012f && yB > 0.012f) {
                            val s0 = lin0R + lin0G + lin0B + 1e-4f
                            val sb = bR + bG + bB + 1e-4f
                            val cDiff = abs(lin0R / s0 - bR / sb) + abs(lin0G / s0 - bG / sb) + abs(lin0B / s0 - bB / sb)
                            gBright *= 1f - smoothstep(0.28f, 0.60f, cDiff)
                        }
                        val wEff = wb * (1f - smoothstep(0.04f, 0.30f, l0s)) * gBright
                        if (wEff > 0.002f) {
                            val cleanR = hdrR + (bR - hdrR) * wEff
                            val cleanG = hdrG + (bG - hdrG) * wEff
                            val cleanB = hdrB + (bB - hdrB) * wEff
                            val yClean = luma(cleanR, cleanG, cleanB)
                            val lift = 1f + wEff * 1.15f * (1f - smoothstep(0f, 0.10f, yClean))
                            hdrR = cleanR * lift
                            hdrG = cleanG * lift
                            hdrB = cleanB * lift
                            touched = true
                        }
                    }
                }

                val mIn = max(hdrR, max(hdrG, hdrB))
                if (useShoulder && mIn > knee) {
                    val yIn = luma(hdrR, hdrG, hdrB)
                    if (yIn > knee) {
                        val yOut = applyShoulder(yIn)
                        val sc = yOut / yIn
                        hdrR *= sc
                        hdrG *= sc
                        hdrB *= sc
                        val mScaled = max(hdrR, max(hdrG, hdrB))
                        if (mScaled > 1f && mScaled > yOut + 1e-5f) {
                            val desat = (1f - yOut) / (mScaled - yOut)
                            hdrR = yOut + (hdrR - yOut) * desat
                            hdrG = yOut + (hdrG - yOut) * desat
                            hdrB = yOut + (hdrB - yOut) * desat
                        }
                    } else if (mIn > 1f) {
                        val mOut = applyShoulder(mIn)
                        val desat = (mOut - yIn) / max(1e-5f, mIn - yIn)
                        hdrR = yIn + (hdrR - yIn) * desat
                        hdrG = yIn + (hdrG - yIn) * desat
                        hdrB = yIn + (hdrB - yIn) * desat
                    }
                    touched = true
                }

                out[o + x] = if (!touched) {
                    c0 or (255 shl 24)
                } else {
                    (255 shl 24) or (linToSrgbByte(hdrR) shl 16) or (linToSrgbByte(hdrG) shl 8) or linToSrgbByte(hdrB)
                }
            }
        }
        sink.put(y0, out)
    }
}
