package app.steady

import android.content.Context
import android.graphics.Bitmap
import org.json.JSONObject
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.gpu.GpuDelegate
import java.io.BufferedInputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import java.util.Arrays
import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow

// Portrait 2.0 monocular relative inverse-depth estimation via LiteRT (MiDaS Small fp16).
// Model lookup order:
//   1. Bundled asset (`src/main/assets/midas_small.tflite` or any `*midas*`/`*depth*.tflite`)
//   2. Cached file (`filesDir/models/midas_small.tflite`)
//   3. One-time on-demand download from Hugging Face (`litert-community/MiDaS-small`), verified
//      by TFLite FlatBuffer magic ("TFL3") and cached atomically.
// Fails safely to null on offline/error so Portrait mode falls back seamlessly to mask-only bokeh.
internal object PortraitDepth {
    private const val MODEL_NAME = "midas_small.tflite"
    private const val HF_API_URL = "https://huggingface.co/api/models/litert-community/MiDaS-small"
    private const val HF_RESOLVE_BASE = "https://huggingface.co/litert-community/MiDaS-small/resolve/main/"
    private const val MIN_MODEL_BYTES = 1_000_000L

    data class DepthResult(
        val map: FloatArray?,   // normalized relative inverse depth in [0..1], 1 = nearest, 0 = farthest
        val width: Int,
        val height: Int,
        val note: String,
    )

    data class CocResult(
        val coc: FloatArray,
        val focusDepth: Float,
        val dofHalf: Float,
    )

    fun estimate(
        context: Context,
        upright: Bitmap,
        onStatus: (String) -> Unit,
    ): DepthResult {
        val t0 = System.currentTimeMillis()
        val mapped = loadOrDownloadModel(context, onStatus)
            ?: return DepthResult(null, 0, 0, "off(no model)")

        var gpuDelegate: GpuDelegate? = null
        var interpreter: Interpreter? = null
        var scaled: Bitmap? = null
        var accel = "cpu"
        try {
            val compat = CompatibilityList()
            val gpuSupported = try {
                compat.isDelegateSupportedOnThisDevice
            } catch (_: Throwable) {
                false
            }
            if (gpuSupported) {
                try {
                    val gOpts = compat.bestOptionsForThisDevice
                    val dg = GpuDelegate(gOpts)
                    val iOpts = Interpreter.Options().apply {
                        addDelegate(dg)
                        setNumThreads(4)
                    }
                    interpreter = Interpreter(mapped, iOpts)
                    gpuDelegate = dg
                    accel = "gpu"
                } catch (_: Throwable) {
                    runCatching { interpreter?.close() }
                    runCatching { gpuDelegate?.close() }
                    interpreter = null
                    gpuDelegate = null
                }
            }
            runCatching { compat.close() }

            if (interpreter == null) {
                val cpuOpts = Interpreter.Options().apply { setNumThreads(4) }
                interpreter = Interpreter(mapped, cpuOpts)
                accel = "cpu"
            }

            val inTensor = interpreter.getInputTensor(0)
            val inShape = inTensor.shape()
            val inType = inTensor.dataType()
            val isNchw = inShape.size == 4 && inShape[1] == 3 && inShape[3] != 3
            val inH = when {
                inShape.size == 4 && isNchw -> inShape[2]
                inShape.size == 4 -> inShape[1]
                else -> 256
            }
            val inW = when {
                inShape.size == 4 && isNchw -> inShape[3]
                inShape.size == 4 -> inShape[2]
                else -> 256
            }

            scaled = Bitmap.createScaledBitmap(upright, inW, inH, true)
            val px = IntArray(inW * inH)
            scaled.getPixels(px, 0, inW, 0, 0, inW, inH)
            scaled.recycle()
            scaled = null

            val inputBuf = buildInputBuffer(px, inW, inH, inType, isNchw)

            val outTensor = interpreter.getOutputTensor(0)
            val outShape = outTensor.shape()
            val outType = outTensor.dataType()
            val (outH, outW) = parseOutputDims(outShape, inH, inW)
            val outCount = outH * outW
            val outElemBytes = if (outType == DataType.UINT8) 1 else 4
            val outBuf = ByteBuffer.allocateDirect(outCount * outElemBytes).order(ByteOrder.nativeOrder())

            interpreter.run(inputBuf, outBuf)

            val rawDepth = FloatArray(outCount)
            outBuf.rewind()
            if (outType == DataType.UINT8) {
                for (i in 0 until outCount) rawDepth[i] = (outBuf.get().toInt() and 0xFF) / 255f
            } else {
                outBuf.asFloatBuffer().get(rawDepth)
            }

            // Normalize affine-invariant inverse depth via 1st..99th percentiles into [0..1] (1 = nearest).
            val norm = normalizeRobust(rawDepth)
            val ms = System.currentTimeMillis() - t0
            return DepthResult(norm, outW, outH, "$accel ${ms}ms ${outW}x$outH")
        } catch (t: Throwable) {
            return DepthResult(null, 0, 0, "err(${t.javaClass.simpleName})")
        } finally {
            scaled?.recycle()
            runCatching { interpreter?.close() }
            runCatching { gpuDelegate?.close() }
        }
    }

    // Un-rotates the upright depth map back to sensor orientation and bilinearly upscales to (bw x bh).
    fun unrotateAndUpscale(
        upDepth: FloatArray,
        upW: Int,
        upH: Int,
        deg: Int,
        bw: Int,
        bh: Int,
    ): FloatArray {
        val sw = if (deg == 90 || deg == 270) upH else upW
        val sh = if (deg == 90 || deg == 270) upW else upH
        val sensor = if (deg == 0) {
            upDepth
        } else {
            val tmp = FloatArray(sw * sh)
            for (sy in 0 until sh) {
                for (sx in 0 until sw) {
                    val ux: Int
                    val uy: Int
                    when (deg) {
                        90 -> { ux = sh - 1 - sy; uy = sx }
                        180 -> { ux = sw - 1 - sx; uy = sh - 1 - sy }
                        270 -> { ux = sy; uy = sw - 1 - sx }
                        else -> { ux = sx; uy = sy }
                    }
                    tmp[sy * sw + sx] = upDepth[uy * upW + ux]
                }
            }
            tmp
        }
        val out = FloatArray(bw * bh)
        val xi0 = IntArray(bw)
        val xi1 = IntArray(bw)
        val xt = FloatArray(bw)
        for (x in 0 until bw) {
            val fx = ((x + 0.5f) * sw / bw - 0.5f).coerceIn(0f, sw - 1f)
            xi0[x] = floor(fx).toInt()
            xi1[x] = min(xi0[x] + 1, sw - 1)
            xt[x] = fx - xi0[x]
        }
        for (y in 0 until bh) {
            val fy = ((y + 0.5f) * sh / bh - 0.5f).coerceIn(0f, sh - 1f)
            val y0 = floor(fy).toInt()
            val y1 = min(y0 + 1, sh - 1)
            val ty = fy - y0
            val omtY = 1f - ty
            val r0 = y0 * sw
            val r1 = y1 * sw
            val dstRow = y * bw
            for (x in 0 until bw) {
                val a = xi0[x]
                val b = xi1[x]
                val tx = xt[x]
                val omtX = 1f - tx
                out[dstRow + x] =
                    sensor[r0 + a] * (omtX * omtY) +
                    sensor[r0 + b] * (tx * omtY) +
                    sensor[r1 + a] * (omtX * ty) +
                    sensor[r1 + b] * (tx * ty)
            }
        }
        return out
    }

    // Derives a smooth per-pixel Circle of Confusion map [0..1] from edge-snapped relative inverse depth
    // anchored at the ML Kit subject's median depth plane (near/focus/mid/far gradual transition).
    fun buildCocMap(depth: FloatArray, fgMask: FloatArray, w: Int, h: Int): CocResult {
        val n = w * h
        var fgCount = 0
        for (i in 0 until n) if (fgMask[i] >= 0.70f) fgCount++

        val focusDepth: Float
        val subjSpread: Float
        if (fgCount >= 32) {
            val samples = FloatArray(fgCount)
            var idx = 0
            for (i in 0 until n) if (fgMask[i] >= 0.70f) samples[idx++] = depth[i]
            Arrays.sort(samples)
            focusDepth = samples[fgCount / 2]
            subjSpread = samples[(fgCount * 3) / 4] - samples[fgCount / 4]
        } else {
            val x0 = w / 3
            val x1 = (w * 2) / 3
            val y0 = h / 3
            val y1 = (h * 2) / 3
            val samples = FloatArray(max(1, (x1 - x0) * (y1 - y0)))
            var idx = 0
            for (y in y0 until y1) {
                val row = y * w
                for (x in x0 until x1) samples[idx++] = depth[row + x]
            }
            Arrays.sort(samples, 0, idx)
            focusDepth = samples[idx / 2]
            subjSpread = 0.08f
        }

        val dofHalf = (0.35f * subjSpread + 0.035f).coerceIn(0.045f, 0.090f)
        val farSpan = (focusDepth * 0.75f).coerceIn(0.28f, 0.60f)
        val nearSpan = max(0.25f, (1f - focusDepth) * 0.85f)

        val coc = FloatArray(n)
        val nearTol = dofHalf * 1.15f
        val frontDead = dofHalf * 1.4f
        for (i in 0 until n) {
            val d = depth[i]
            val m = fgMask[i]
            val behind = focusDepth - d
            val inFront = d - focusDepth

            val cocFar = if (behind > dofHalf) {
                ((behind - dofHalf) / farSpan).coerceIn(0f, 1f).pow(0.85f)
            } else 0f
            val cocNear = if (inFront > frontDead) {
                0.55f * ((inFront - frontDead) / nearSpan).coerceIn(0f, 1f)
            } else 0f
            var c = max(cocFar, cocNear)

            // Anchor in-focus subject core sharply while giving true background a gentle minimum defocus floor.
            if (m > 0.75f && abs(d - focusDepth) <= nearTol) {
                c = 0f
            } else if (m < 0.25f) {
                val bgFloor = 0.14f * (1f - m)
                if (c < bgFloor) c = bgFloor
            }
            coc[i] = c.coerceIn(0f, 1f)
        }
        return CocResult(coc, focusDepth, dofHalf)
    }

    private fun buildInputBuffer(
        px: IntArray,
        w: Int,
        h: Int,
        type: DataType,
        isNchw: Boolean,
    ): ByteBuffer {
        val count = w * h
        if (type == DataType.UINT8) {
            val buf = ByteBuffer.allocateDirect(count * 3).order(ByteOrder.nativeOrder())
            if (!isNchw) {
                for (i in 0 until count) {
                    val c = px[i]
                    buf.put(((c ushr 16) and 255).toByte())
                    buf.put(((c ushr 8) and 255).toByte())
                    buf.put((c and 255).toByte())
                }
            } else {
                for (i in 0 until count) buf.put(((px[i] ushr 16) and 255).toByte())
                for (i in 0 until count) buf.put(((px[i] ushr 8) and 255).toByte())
                for (i in 0 until count) buf.put((px[i] and 255).toByte())
            }
            buf.rewind()
            return buf
        }

        // Standard ImageNet normalization expected by MiDaS Small fp16/fp32 weights.
        val buf = ByteBuffer.allocateDirect(count * 3 * 4).order(ByteOrder.nativeOrder())
        val fb = buf.asFloatBuffer()
        val inv255 = 1f / 255f
        val invStdR = 1f / 0.229f
        val invStdG = 1f / 0.224f
        val invStdB = 1f / 0.225f
        if (!isNchw) {
            for (i in 0 until count) {
                val c = px[i]
                fb.put((((c ushr 16) and 255) * inv255 - 0.485f) * invStdR)
                fb.put((((c ushr 8) and 255) * inv255 - 0.456f) * invStdG)
                fb.put(((c and 255) * inv255 - 0.406f) * invStdB)
            }
        } else {
            for (i in 0 until count) fb.put((((px[i] ushr 16) and 255) * inv255 - 0.485f) * invStdR)
            for (i in 0 until count) fb.put((((px[i] ushr 8) and 255) * inv255 - 0.456f) * invStdG)
            for (i in 0 until count) fb.put(((px[i] and 255) * inv255 - 0.406f) * invStdB)
        }
        buf.rewind()
        return buf
    }

    private fun parseOutputDims(shape: IntArray, fallbackH: Int, fallbackW: Int): Pair<Int, Int> = when (shape.size) {
        4 -> if (shape[1] == 1 && shape[3] > 1) shape[2] to shape[3] else shape[1] to shape[2]
        3 -> shape[1] to shape[2]
        2 -> shape[0] to shape[1]
        else -> fallbackH to fallbackW
    }

    private fun normalizeRobust(raw: FloatArray): FloatArray {
        val n = raw.size
        val copy = raw.copyOf()
        for (i in 0 until n) if (!copy[i].isFinite()) copy[i] = 0f
        Arrays.sort(copy)
        val lo = copy[(n * 1) / 100]
        val hi = copy[(n * 99) / 100]
        val span = max(1e-5f, hi - lo)
        val invSpan = 1f / span
        val out = FloatArray(n)
        for (i in 0 until n) {
            val v = if (raw[i].isFinite()) raw[i] else lo
            out[i] = ((v - lo) * invSpan).coerceIn(0f, 1f)
        }
        return out
    }

    private fun loadOrDownloadModel(context: Context, onStatus: (String) -> Unit): MappedByteBuffer? {
        // 1. Prefer bundled asset if packaged inside src/main/assets/.
        loadBundledAsset(context)?.let { return it }

        // 2. Check locally cached model in filesDir/models/.
        val dir = File(context.filesDir, "models")
        val modelFile = File(dir, MODEL_NAME)
        if (isValidTfliteFile(modelFile)) {
            return mapFile(modelFile)
        } else if (modelFile.exists()) {
            modelFile.delete()
        }

        // 3. Download once from Hugging Face litert-community/MiDaS-small.
        if (!dir.exists()) dir.mkdirs()
        val part = File(dir, "$MODEL_NAME.part")
        try {
            onStatus("Downloading depth model…")
            val filename = resolveHfTfliteFilename() ?: return null
            val ok = downloadWithRedirects("$HF_RESOLVE_BASE$filename", part, onStatus)
            if (!ok || !isValidTfliteFile(part)) {
                part.delete()
                return null
            }
            if (modelFile.exists()) modelFile.delete()
            if (!part.renameTo(modelFile)) {
                part.copyTo(modelFile, overwrite = true)
                part.delete()
            }
            return mapFile(modelFile)
        } catch (_: Throwable) {
            part.delete()
            return null
        }
    }

    private fun loadBundledAsset(context: Context): MappedByteBuffer? = try {
        val list = context.assets.list("") ?: emptyArray()
        val match = list.firstOrNull { it.equals(MODEL_NAME, ignoreCase = true) }
            ?: list.firstOrNull {
                it.endsWith(".tflite", ignoreCase = true) &&
                    (it.contains("midas", ignoreCase = true) || it.contains("depth", ignoreCase = true))
            }
        if (match != null) {
            context.assets.openFd(match).use { afd ->
                FileInputStream(afd.fileDescriptor).channel.use { ch ->
                    ch.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength)
                }
            }
        } else null
    } catch (_: Throwable) {
        null
    }

    private fun mapFile(file: File): MappedByteBuffer? = try {
        FileInputStream(file).channel.use { ch ->
            ch.map(FileChannel.MapMode.READ_ONLY, 0L, ch.size())
        }
    } catch (_: Throwable) {
        null
    }

    // Verifies size and standard TFLite FlatBuffer file identifier ("TFL3" at offset 4..7).
    private fun isValidTfliteFile(file: File): Boolean {
        if (!file.exists() || file.length() < MIN_MODEL_BYTES) return false
        return try {
            val hdr = ByteArray(8)
            FileInputStream(file).use { inp ->
                if (inp.read(hdr) < 8) return false
            }
            hdr[4] == 'T'.code.toByte() && hdr[5] == 'F'.code.toByte() &&
                hdr[6] == 'L'.code.toByte() && hdr[7] == '3'.code.toByte()
        } catch (_: Throwable) {
            false
        }
    }

    private fun openFollowingRedirects(startUrl: String, timeoutMs: Int): HttpURLConnection? {
        var current = startUrl
        for (hop in 0 until 6) {
            val conn = (URL(current).openConnection() as HttpURLConnection).apply {
                instanceFollowRedirects = false
                connectTimeout = timeoutMs
                readTimeout = timeoutMs
                setRequestProperty("User-Agent", "SteadyCamera/0.1")
            }
            val code = conn.responseCode
            if (code in listOf(301, 302, 303, 307, 308)) {
                val loc = conn.getHeaderField("Location")
                conn.disconnect()
                if (loc.isNullOrBlank()) return null
                current = URL(URL(current), loc).toString()
                continue
            }
            if (code == HttpURLConnection.HTTP_OK) return conn
            conn.disconnect()
            return null
        }
        return null
    }

    private fun resolveHfTfliteFilename(): String? {
        val conn = openFollowingRedirects(HF_API_URL, 10_000) ?: return null
        return try {
            val text = conn.inputStream.bufferedReader().use { it.readText() }
            val siblings = JSONObject(text).optJSONArray("siblings") ?: return null
            val candidates = ArrayList<String>()
            for (i in 0 until siblings.length()) {
                val name = siblings.optJSONObject(i)?.optString("rfilename").orEmpty()
                if (name.endsWith(".tflite", ignoreCase = true)) candidates.add(name)
            }
            candidates.firstOrNull { it.contains("fp16", ignoreCase = true) }
                ?: candidates.firstOrNull { it.contains("small", ignoreCase = true) }
                ?: candidates.firstOrNull()
        } finally {
            conn.disconnect()
        }
    }

    private fun downloadWithRedirects(url: String, dst: File, onStatus: (String) -> Unit): Boolean {
        val conn = openFollowingRedirects(url, 25_000) ?: return false
        return try {
            val total = conn.contentLengthLong
            BufferedInputStream(conn.inputStream, 65536).use { inp ->
                FileOutputStream(dst).use { out ->
                    val buf = ByteArray(65536)
                    var readTotal = 0L
                    var lastPct = -10
                    while (true) {
                        val n = inp.read(buf)
                        if (n <= 0) break
                        out.write(buf, 0, n)
                        readTotal += n
                        if (total > 0L) {
                            val pct = ((readTotal * 100L) / total).toInt().coerceIn(0, 100)
                            if (pct - lastPct >= 10) {
                                lastPct = pct
                                onStatus("Downloading depth model ($pct%)…")
                            }
                        }
                    }
                    out.flush()
                }
            }
            true
        } finally {
            conn.disconnect()
        }
    }
}
