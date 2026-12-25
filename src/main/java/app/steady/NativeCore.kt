package app.steady

import android.os.Build

// Bridge to libsteady_native.so (pure C++17 + ARM NEON) with safe Kotlin fallback.
object NativeCore {
    val available: Boolean
    private val loadError: String?

    init {
        var ok = false
        var err: String? = null
        try {
            System.loadLibrary("steady_native")
            ok = true
        } catch (t: Throwable) {
            err = t.message ?: t.javaClass.simpleName
        }
        available = ok
        loadError = err
    }

    private external fun nativeInfo(): String
    private external fun nativeArgbToGrey(argb: IntArray, out: ByteArray, outOffset: Int, count: Int)
    private external fun nativeAccumulateLow(
        argb: IntArray, w: Int, y0: Int, y1: Int, block: Int, lw: Int, low: FloatArray
    )
    private external fun nativeCenterSharpness(grey: ByteArray, w: Int, h: Int): Double
    private external fun nativeAlignGrey(
        refGrey: ByteArray, imgGrey: ByteArray, w: Int, h: Int, outShift: IntArray
    )
    private external fun nativeAlignTiles(
        refGrey: ByteArray, imgGrey: ByteArray, w: Int, h: Int, gx: Int, gy: Int,
        outDx: FloatArray, outDy: FloatArray
    )
    private external fun nativeWarpStrip(
        raw: IntArray, w: Int, h: Int, s0: Int, s1: Int, y0: Int, y1: Int,
        cols: Int, rows: Int, dx: FloatArray, dy: FloatArray, out: IntArray
    )
    private external fun nativeEdgeBlur(
        wDark: FloatArray, wBright: FloatArray, guide: FloatArray,
        bw: Int, bh: Int, radius: Int, passes: Int
    )
    private external fun nativeHdrFuseStrip(
        px0: IntArray, pxDark: IntArray?, pxBright: IntArray?,
        w: Int, h: Int, y0: Int, y1: Int, lw: Int, lh: Int,
        wDark: FloatArray, wBright: FloatArray, darkLift: FloatArray, out: IntArray
    )
    private external fun nativeBurstMergeStrip(
        frames: Array<IntArray>, count: Int, weights: FloatArray, out: IntArray
    )
    private external fun nativeSuperResStrip(
        frames: Array<IntArray>, s0: IntArray, s1: IntArray, frameW: FloatArray,
        w: Int, h: Int, py0: Int, py1: Int, y0: Int, y1: Int,
        gridCols: Int, gridRows: Int, dxGrids: FloatArray, dyGrids: FloatArray, out: IntArray
    )
    private external fun nativeProbeDng(path: String): String
    private external fun nativeProbeVulkan(): String
    private external fun nativeStackRawFiles(
        paths: Array<String>, outPath: String, w: Int, h: Int,
        cfa: Int, blackLevel: Float, whiteLevel: Int, outRefIdx: IntArray
    ): String
    private external fun nativeMergeRawHdr(
        paths: Array<String>, relExp: FloatArray, outPath: String, w: Int, h: Int,
        cfa: Int, blackLevel: Float, whiteLevel: Int, outMeta: IntArray
    ): String
    private external fun nativePatchHdrDng(
        path: String, newWhiteLevel: Int, addBaselineEvCenti: Int
    ): String

    fun argbToGrey(argb: IntArray, out: ByteArray, outOffset: Int, count: Int = argb.size): Boolean {
        if (!available || count <= 0 || count > argb.size || outOffset < 0 || outOffset > out.size - count) {
            return false
        }
        return runCatching {
            nativeArgbToGrey(argb, out, outOffset, count)
            true
        }.getOrDefault(false)
    }

    fun accumulateLow(
        argb: IntArray, w: Int, y0: Int, y1: Int, block: Int, lw: Int, low: FloatArray
    ): Boolean {
        if (!available || w <= 0 || y1 <= y0 || block <= 0 || lw <= 0) return false
        return runCatching {
            nativeAccumulateLow(argb, w, y0, y1, block, lw, low)
            true
        }.getOrDefault(false)
    }

    fun centerSharpness(grey: ByteArray, w: Int, h: Int): Double? {
        if (!available || w < 5 || h < 5 || grey.size < w * h) return null
        return runCatching { nativeCenterSharpness(grey, w, h) }.getOrNull()
    }

    fun alignGrey(refGrey: ByteArray, imgGrey: ByteArray, w: Int, h: Int): IntArray? {
        if (!available || w <= 0 || h <= 0 || refGrey.size < w * h || imgGrey.size < w * h) return null
        val out = IntArray(2)
        return runCatching {
            nativeAlignGrey(refGrey, imgGrey, w, h, out)
            out
        }.getOrNull()
    }

    fun alignTiles(
        refGrey: ByteArray, imgGrey: ByteArray, w: Int, h: Int, gx: Int, gy: Int
    ): Pair<FloatArray, FloatArray>? {
        if (!available || w < 256 || h < 256 || refGrey.size < w * h || imgGrey.size < w * h) return null
        val sdx = FloatArray(12)
        val sdy = FloatArray(12)
        return runCatching {
            nativeAlignTiles(refGrey, imgGrey, w, h, gx, gy, sdx, sdy)
            sdx to sdy
        }.getOrNull()
    }

    fun warpStrip(
        raw: IntArray, w: Int, h: Int, s0: Int, s1: Int, y0: Int, y1: Int,
        cols: Int, rows: Int, dx: FloatArray, dy: FloatArray
    ): IntArray? {
        if (!available || w <= 0 || h <= 0 || s1 <= s0 || y1 <= y0) return null
        val out = IntArray(w * (y1 - y0))
        return runCatching {
            nativeWarpStrip(raw, w, h, s0, s1, y0, y1, cols, rows, dx, dy, out)
            out
        }.getOrNull()
    }

    fun edgeBlur(
        wDark: FloatArray, wBright: FloatArray, guide: FloatArray,
        bw: Int, bh: Int, radius: Int, passes: Int
    ): Boolean {
        if (!available || bw <= 0 || bh <= 0 || radius < 0 || passes <= 0) return false
        return runCatching {
            nativeEdgeBlur(wDark, wBright, guide, bw, bh, radius, passes)
            true
        }.getOrDefault(false)
    }

    fun hdrFuseStrip(
        px0: IntArray, pxDark: IntArray?, pxBright: IntArray?,
        w: Int, h: Int, y0: Int, y1: Int, lw: Int, lh: Int,
        wDark: FloatArray, wBright: FloatArray, darkLift: FloatArray
    ): IntArray? {
        if (!available || w <= 0 || h <= 0 || y1 <= y0 || lw <= 0 || lh <= 0) return null
        val out = IntArray(w * (y1 - y0))
        return runCatching {
            nativeHdrFuseStrip(px0, pxDark, pxBright, w, h, y0, y1, lw, lh, wDark, wBright, darkLift, out)
            out
        }.getOrNull()
    }

    fun burstMergeStrip(frames: Array<IntArray>, count: Int, weights: FloatArray): IntArray? {
        if (!available || frames.isEmpty() || count <= 0 || weights.size < 256) return null
        val out = IntArray(count)
        return runCatching {
            nativeBurstMergeStrip(frames, count, weights, out)
            out
        }.getOrNull()
    }

    // Unwarped raw-strip 2x MFSR + IBP telephoto reconstruction.
    fun superResStrip(
        frames: Array<IntArray>, s0: IntArray, s1: IntArray, frameW: FloatArray,
        w: Int, h: Int, py0: Int, py1: Int, y0: Int, y1: Int,
        gridCols: Int, gridRows: Int, dxGrids: FloatArray, dyGrids: FloatArray
    ): IntArray? {
        val m = frames.size
        val gridN = gridCols * gridRows
        if (!available || m <= 0 || w <= 0 || h <= 0 || py1 <= py0 || y1 <= y0 || gridN <= 0) return null
        if (s0.size < m || s1.size < m || frameW.size < m || dxGrids.size < m * gridN || dyGrids.size < m * gridN) {
            return null
        }
        val out = IntArray(w * (y1 - y0))
        return runCatching {
            nativeSuperResStrip(frames, s0, s1, frameW, w, h, py0, py1, y0, y1, gridCols, gridRows, dxGrids, dyGrids, out)
            out
        }.getOrNull()
    }

    data class RawStackResult(val ok: Boolean, val refIdx: Int, val profile: String, val error: String?)
    data class RawHdrResult(
        val ok: Boolean, val outWhiteLevel: Int, val baselineEvCenti: Int,
        val profile: String, val error: String?
    )

    fun probeDng(path: String): String {
        if (!available) return "native unavailable"
        if (path.isBlank()) return "err: empty path"
        return runCatching { nativeProbeDng(path) }.getOrElse { "err: ${it.message ?: it.javaClass.simpleName}" }
    }

    fun probeVulkan(): String {
        if (!available) return "Vulkan Compute: unavailable (native lib unavailable)"
        return runCatching { nativeProbeVulkan() }
            .getOrElse { "Vulkan Compute: err (${it.message ?: it.javaClass.simpleName})" }
    }

    fun stackRawFiles(
        paths: Array<String>, outPath: String, w: Int, h: Int,
        cfa: Int, blackLevel: Float, whiteLevel: Int
    ): RawStackResult {
        if (!available) return RawStackResult(false, 0, "", "native library unavailable")
        if (paths.size < 2 || outPath.isBlank() || w < 16 || h < 16) {
            return RawStackResult(false, 0, "", "invalid RAW stack arguments")
        }
        val refOut = IntArray(1)
        val raw = runCatching {
            nativeStackRawFiles(paths, outPath, w, h, cfa, blackLevel, whiteLevel, refOut)
        }.getOrElse { "err: ${it.message ?: it.javaClass.simpleName}" }
        return if (raw.startsWith("ok|")) {
            RawStackResult(true, refOut[0].coerceIn(0, paths.lastIndex), raw.removePrefix("ok|"), null)
        } else {
            RawStackResult(false, 0, "", raw)
        }
    }

    fun mergeRawHdr(
        paths: Array<String>, relExp: FloatArray, outPath: String, w: Int, h: Int,
        cfa: Int, blackLevel: Float, whiteLevel: Int
    ): RawHdrResult {
        if (!available) return RawHdrResult(false, 16383, 0, "", "native library unavailable")
        if (paths.size < 2 || relExp.size < paths.size || outPath.isBlank() || w < 16 || h < 16) {
            return RawHdrResult(false, 16383, 0, "", "invalid RAW HDR arguments")
        }
        val meta = IntArray(2)
        val raw = runCatching {
            nativeMergeRawHdr(paths, relExp, outPath, w, h, cfa, blackLevel, whiteLevel, meta)
        }.getOrElse { "err: ${it.message ?: it.javaClass.simpleName}" }
        return if (raw.startsWith("ok|")) {
            RawHdrResult(true, meta[0], meta[1], raw.removePrefix("ok|"), null)
        } else {
            RawHdrResult(false, 16383, 0, "", raw)
        }
    }

    fun patchHdrDng(path: String, newWhiteLevel: Int, addBaselineEvCenti: Int): String {
        if (!available) return "err: native unavailable"
        if (path.isBlank()) return "err: empty path"
        return runCatching { nativePatchHdrDng(path, newWhiteLevel, addBaselineEvCenti) }
            .getOrElse { "err: ${it.message ?: it.javaClass.simpleName}" }
    }

    // Exercises 2 full 8-pixel NEON lanes plus a 1-pixel scalar tail against Kotlin luma math.
    private fun selfCheck(): Boolean {
        val sample = IntArray(17) { i ->
            when (i) {
                0 -> 0xFF000000.toInt()
                1 -> 0xFFFFFFFF.toInt()
                2 -> 0xFFFF0000.toInt()
                3 -> 0xFF00FF00.toInt()
                4 -> 0xFF0000FF.toInt()
                else -> (0xFF shl 24) or (((i * 37) and 255) shl 16) or (((i * 73) and 255) shl 8) or ((i * 19) and 255)
            }
        }
        val nativeOut = ByteArray(sample.size)
        if (!argbToGrey(sample, nativeOut, 0, sample.size)) return false
        for (i in sample.indices) {
            val c = sample[i]
            val expected = ((((c ushr 16) and 255) * 54 + ((c ushr 8) and 255) * 183 + (c and 255) * 19) ushr 8).toByte()
            if (nativeOut[i] != expected) return false
        }
        return true
    }

    fun report(): String {
        val abis = Build.SUPPORTED_ABIS.joinToString(",")
        if (!available) return "Native: fallback ($loadError) | ABIs=[$abis]"
        val info = runCatching { nativeInfo() }.getOrElse { "err:${it.message}" }
        val check = if (selfCheck()) "ok" else "mismatch"
        return "Native: OK ($info, check=$check) | ABIs=[$abis]"
    }
}
