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
import java.util.Locale
import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt

// Portrait 2.0 monocular relative inverse-depth estimation via LiteRT:
//  - Primary model: Depth Anything V2 Small (up to 518x686, Apache-2.0, sharper thin edges & gaps).
//  - Automatic fallback: MiDaS Small fp16 (256x256) if offline with MiDaS cached or if DA2 fails.
//  - Caches both the .tflite file permanently in filesDir/models/ (100% offline after first fetch)
//    and the compiled LiteRT Interpreter + Adreno GPU shader cache across back-to-back Portrait shots.
//  - Produces signed Circle of Confusion maps (bgCoc behind focus, nearCoc in front of focus) with
//    optional tap-to-focus depth anchoring.
internal object PortraitDepth {
    private data class ModelSpec(
        val id: String,
        val fileName: String,
        val assetKeyword: String,
        val hfApiUrl: String,
        val hfResolveBase: String,
    )

    private val DA2_SMALL = ModelSpec(
        id = "da2",
        fileName = "depth_anything_v2_small.tflite",
        assetKeyword = "depth_anything",
        hfApiUrl = "https://huggingface.co/api/models/litert-community/depth-anything-v2-small",
        hfResolveBase = "https://huggingface.co/litert-community/depth-anything-v2-small/resolve/main/",
    )

    private val MIDAS_SMALL = ModelSpec(
        id = "midas",
        fileName = "midas_small.tflite",
        assetKeyword = "midas",
        hfApiUrl = "https://huggingface.co/api/models/litert-community/MiDaS-small",
        hfResolveBase = "https://huggingface.co/litert-community/MiDaS-small/resolve/main/",
    )

    private const val MIN_MODEL_BYTES = 1_000_000L

    private val sessionLock = Any()
    private var cachedSpecId: String? = null
    private var cachedAccel: String = "cpu"
    private var cachedInterpreter: Interpreter? = null
    private var cachedGpuDelegate: GpuDelegate? = null
    private var da2RuntimeBlocked = false

    data class DepthResult(
        val map: FloatArray?,   // normalized relative inverse depth in [0..1], 1 = nearest, 0 = farthest
        val width: Int,
        val height: Int,
        val note: String,
    )

    data class CocResult(
        val bgCoc: FloatArray,
        val nearCoc: FloatArray,
        val focusDepth: Float,
        val dofHalf: Float,
        val tapped: Boolean,
    )

    fun release() {
        synchronized(sessionLock) {
            runCatching { cachedInterpreter?.close() }
            runCatching { cachedGpuDelegate?.close() }
            cachedInterpreter = null
            cachedGpuDelegate = null
            cachedSpecId = null
            cachedAccel = "cpu"
        }
    }

    fun estimate(
        context: Context,
        upright: Bitmap,
        onStatus: (String) -> Unit,
    ): DepthResult {
        val specs = if (da2RuntimeBlocked) listOf(MIDAS_SMALL) else listOf(DA2_SMALL, MIDAS_SMALL)
        var lastErr = "off(no model)"
        for (spec in specs) {
            val res = runWithSpec(context, spec, upright, onStatus)
            if (res.map != null) return res
            lastErr = res.note
        }
        return DepthResult(null, 0, 0, lastErr)
    }

    private fun runWithSpec(
        context: Context,
        spec: ModelSpec,
        upright: Bitmap,
        onStatus: (String) -> Unit,
    ): DepthResult {
        val tInit0 = System.currentTimeMillis()
        var initMs = 0L

        synchronized(sessionLock) {
            val cached = cachedInterpreter
            val activeInterp: Interpreter
            val accel: String
            if (cached != null && cachedSpecId == spec.id) {
                activeInterp = cached
                accel = cachedAccel
            } else {
                val mapped = loadOrDownloadModel(context, spec, onStatus)
                    ?: return DepthResult(null, 0, 0, "${spec.id}:no-model")
                val opened = openInterpreter(context, spec, mapped, allowGpu = true)
                    ?: return DepthResult(null, 0, 0, "${spec.id}:init-err")
                releaseLocked()
                cachedInterpreter = opened.first
                cachedGpuDelegate = opened.second
                cachedSpecId = spec.id
                cachedAccel = opened.third
                activeInterp = opened.first
                accel = opened.third
                initMs = System.currentTimeMillis() - tInit0
            }

            val firstTry = runInference(activeInterp, upright)
            if (firstTry != null) {
                return DepthResult(
                    map = firstTry.map,
                    width = firstTry.w,
                    height = firstTry.h,
                    note = "${spec.id}/$accel init=${initMs}ms run=${firstTry.runMs}ms ${firstTry.w}x${firstTry.h}",
                )
            }

            // If GPU delegate compiled the graph but failed at runtime, transparently retry once on 4-thread CPU.
            if (accel == "gpu") {
                val mapped = loadExistingModel(context, spec)
                if (mapped != null) {
                    val cpuOpened = openInterpreter(context, spec, mapped, allowGpu = false)
                    if (cpuOpened != null) {
                        releaseLocked()
                        cachedInterpreter = cpuOpened.first
                        cachedGpuDelegate = null
                        cachedSpecId = spec.id
                        cachedAccel = "cpu"
                        val retry = runInference(cpuOpened.first, upright)
                        if (retry != null) {
                            val totalInit = System.currentTimeMillis() - tInit0 - retry.runMs
                            return DepthResult(
                                map = retry.map,
                                width = retry.w,
                                height = retry.h,
                                note = "${spec.id}/cpu init=${max(0L, totalInit)}ms run=${retry.runMs}ms ${retry.w}x${retry.h}",
                            )
                        }
                    }
                }
            }

            releaseLocked()
            if (spec.id == DA2_SMALL.id) da2RuntimeBlocked = true
            return DepthResult(null, 0, 0, "${spec.id}:run-err")
        }
    }

    private fun releaseLocked() {
        runCatching { cachedInterpreter?.close() }
        runCatching { cachedGpuDelegate?.close() }
        cachedInterpreter = null
        cachedGpuDelegate = null
        cachedSpecId = null
        cachedAccel = "cpu"
    }

    private data class QuadResult(val map: FloatArray, val w: Int, val h: Int, val runMs: Long)

    private fun runInference(interpreter: Interpreter, upright: Bitmap): QuadResult? {
        var scaled: Bitmap? = null
        return try {
            val tRun0 = System.currentTimeMillis()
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

            val norm = normalizeRobust(rawDepth)
            val runMs = System.currentTimeMillis() - tRun0
            QuadResult(norm, outW, outH, runMs)
        } catch (_: Throwable) {
            null
        } finally {
            scaled?.recycle()
        }
    }

    private fun openInterpreter(
        context: Context,
        spec: ModelSpec,
        mapped: MappedByteBuffer,
        allowGpu: Boolean,
    ): Triple<Interpreter, GpuDelegate?, String>? {
        val threads = max(2, min(4, Runtime.getRuntime().availableProcessors()))
        if (allowGpu) {
            var compat: CompatibilityList? = null
            var gpuDelegate: GpuDelegate? = null
            var interpreter: Interpreter? = null
            try {
                compat = CompatibilityList()
                val gpuSupported = try {
                    compat.isDelegateSupportedOnThisDevice
                } catch (_: Throwable) {
                    false
                }
                if (gpuSupported) {
                    val gOpts = compat.bestOptionsForThisDevice
                    // Enable on-disk GPU shader binary caching so cold launches reuse Adreno compiled kernels.
                    runCatching {
                        val cacheDir = File(context.codeCacheDir, "litert_gpu_cache")
                        if (!cacheDir.exists()) cacheDir.mkdirs()
                        gOpts.javaClass
                            .getMethod("setSerializationParams", String::class.java, String::class.java)
                            .invoke(gOpts, cacheDir.absolutePath, "steady_${spec.id}_v2")
                    }
                    gpuDelegate = GpuDelegate(gOpts)
                    val iOpts = Interpreter.Options().apply {
                        addDelegate(gpuDelegate)
                        setNumThreads(threads)
                    }
                    interpreter = Interpreter(mapped, iOpts)
                    runCatching { compat.close() }
                    return Triple(interpreter, gpuDelegate, "gpu")
                }
            } catch (_: Throwable) {
                runCatching { interpreter?.close() }
                runCatching { gpuDelegate?.close() }
            } finally {
                runCatching { compat?.close() }
            }
        }
        return try {
            val cpuOpts = Interpreter.Options().apply { setNumThreads(threads) }
            Triple(Interpreter(mapped, cpuOpts), null, "cpu")
        } catch (_: Throwable) {
            null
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

    // Maps an upright normalized tap coordinate (ux, uy) in [0..1] into sensor-oriented pixel coordinates.
    private fun uprightTapToSensor(ux: Float, uy: Float, deg: Int, w: Int, h: Int): Pair<Int, Int> {
        val sxNorm: Float
        val syNorm: Float
        when (deg) {
            90 -> { sxNorm = uy; syNorm = 1f - ux }
            180 -> { sxNorm = 1f - ux; syNorm = 1f - uy }
            270 -> { sxNorm = 1f - uy; syNorm = ux }
            else -> { sxNorm = ux; syNorm = uy }
        }
        val sx = (sxNorm * (w - 1)).roundToInt().coerceIn(0, w - 1)
        val sy = (syNorm * (h - 1)).roundToInt().coerceIn(0, h - 1)
        return sx to sy
    }

    // Derives signed per-pixel Circle of Confusion maps:
    //  - bgCoc   : background defocus behind focusDepth (including narrow-gap floor on non-subject holes)
    //  - nearCoc : foreground defocus strictly closer than focusDepth (gentler on angled subject edges,
    //              fuller on closer foreground elements that optically bleed over the focus plane)
    fun buildCocMap(
        depth: FloatArray,
        fgMask: FloatArray,
        w: Int,
        h: Int,
        tapUprightX: Float = -1f,
        tapUprightY: Float = -1f,
        deg: Int = 0,
    ): CocResult {
        val n = w * h
        val hasTap = tapUprightX in 0f..1f && tapUprightY in 0f..1f

        var fgCount = 0
        for (i in 0 until n) if (fgMask[i] >= 0.70f) fgCount++

        var subjSpread = 0.08f
        var autoFocus = 0.65f
        if (fgCount >= 32) {
            val samples = FloatArray(fgCount)
            var idx = 0
            for (i in 0 until n) if (fgMask[i] >= 0.70f) samples[idx++] = depth[i]
            Arrays.sort(samples)
            autoFocus = samples[fgCount / 2]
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
            autoFocus = samples[idx / 2]
        }

        val focusDepth = if (hasTap) {
            val (tx, ty) = uprightTapToSensor(tapUprightX, tapUprightY, deg, w, h)
            val rad = max(4, min(w, h) / 48)
            val x0 = max(0, tx - rad)
            val x1 = min(w - 1, tx + rad)
            val y0 = max(0, ty - rad)
            val y1 = min(h - 1, ty + rad)
            val patch = FloatArray((x1 - x0 + 1) * (y1 - y0 + 1))
            var idx = 0
            for (y in y0..y1) {
                val row = y * w
                for (x in x0..x1) patch[idx++] = depth[row + x]
            }
            Arrays.sort(patch, 0, idx)
            patch[idx / 2]
        } else {
            autoFocus
        }

        val dofHalf = (0.35f * subjSpread + 0.038f).coerceIn(0.048f, 0.095f)
        val farSpan = (focusDepth * 0.72f).coerceIn(0.28f, 0.58f)
        val nearSpan = max(0.24f, (1f - focusDepth) * 0.82f)

        val bgCoc = FloatArray(n)
        val nearCoc = FloatArray(n)
        val nearTol = dofHalf * 1.30f
        val fgFrontDead = dofHalf * 2.0f
        val nonFgFrontDead = dofHalf * 1.35f

        for (i in 0 until n) {
            val d = depth[i]
            val m = fgMask[i]
            val behind = focusDepth - d
            val inFront = d - focusDepth

            var cBg = if (behind > dofHalf) {
                ((behind - dofHalf) / farSpan).coerceIn(0f, 1f).pow(0.85f)
            } else 0f

            // Narrow-gap fix: when ML Kit is confident a pixel is background (e.g., floor visible under an
            // armrest or between stems) and it is not strictly closer foreground, guarantee clean background blur.
            if (!hasTap && m < 0.20f && d <= focusDepth + 0.04f) {
                val bgFloor = 0.45f * (1f - m / 0.20f)
                if (cBg < bgFloor) cBg = bgFloor
            }

            // Near-foreground CoC: gentler on angled high-confidence foreground edges (keeps subjects like
            // angled frames/flowers intact), fuller on closer foreground objects in front of focus.
            val fDead = if (m > 0.75f) fgFrontDead else nonFgFrontDead
            val nCap = if (m > 0.75f) 0.32f else 0.62f
            var cNear = if (inFront > fDead) {
                nCap * ((inFront - fDead) / nearSpan).coerceIn(0f, 1f)
            } else 0f

            if (m > 0.75f && abs(d - focusDepth) <= nearTol) {
                cBg = 0f
                cNear = 0f
            }

            bgCoc[i] = cBg.coerceIn(0f, 1f)
            nearCoc[i] = cNear.coerceIn(0f, 1f)
        }
        return CocResult(bgCoc, nearCoc, focusDepth, dofHalf, hasTap)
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

        // Standard ImageNet normalization expected by Depth Anything V2 (DINOv2) and MiDaS Small.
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

    private fun loadExistingModel(context: Context, spec: ModelSpec): MappedByteBuffer? {
        loadBundledAsset(context, spec)?.let { return it }
        val modelFile = File(File(context.filesDir, "models"), spec.fileName)
        return if (isValidTfliteFile(modelFile)) mapFile(modelFile) else null
    }

    private fun loadOrDownloadModel(
        context: Context,
        spec: ModelSpec,
        onStatus: (String) -> Unit,
    ): MappedByteBuffer? {
        loadBundledAsset(context, spec)?.let { return it }

        val dir = File(context.filesDir, "models")
        val modelFile = File(dir, spec.fileName)
        if (isValidTfliteFile(modelFile)) {
            return mapFile(modelFile)
        } else if (modelFile.exists()) {
            modelFile.delete()
        }

        if (!dir.exists()) dir.mkdirs()
        val part = File(dir, "${spec.fileName}.part")
        try {
            val label = if (spec.id == DA2_SMALL.id) "Depth Anything V2" else "MiDaS depth"
            onStatus("Downloading $label model…")
            val filename = resolveHfTfliteFilename(spec.hfApiUrl) ?: return null
            val ok = downloadWithRedirects("${spec.hfResolveBase}$filename", part, label, onStatus)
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

    private fun loadBundledAsset(context: Context, spec: ModelSpec): MappedByteBuffer? = try {
        val list = context.assets.list("") ?: emptyArray()
        val match = list.firstOrNull { it.equals(spec.fileName, ignoreCase = true) }
            ?: list.firstOrNull {
                it.endsWith(".tflite", ignoreCase = true) && it.contains(spec.assetKeyword, ignoreCase = true)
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

    // Verifies file size and TFLite FlatBuffer magic ("TFL3" at offset 4..7).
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

    private fun resolveHfTfliteFilename(apiUrl: String): String? {
        val conn = openFollowingRedirects(apiUrl, 10_000) ?: return null
        return try {
            val text = conn.inputStream.bufferedReader().use { it.readText() }
            val siblings = JSONObject(text).optJSONArray("siblings") ?: return null
            val candidates = ArrayList<String>()
            for (i in 0 until siblings.length()) {
                val name = siblings.optJSONObject(i)?.optString("rfilename").orEmpty()
                if (name.endsWith(".tflite", ignoreCase = true)) candidates.add(name)
            }
            candidates.firstOrNull { it.lowercase(Locale.US).contains("fp16") }
                ?: candidates.firstOrNull { it.lowercase(Locale.US).contains("wi8") }
                ?: candidates.firstOrNull { it.lowercase(Locale.US).contains("small") }
                ?: candidates.firstOrNull()
        } finally {
            conn.disconnect()
        }
    }

    private fun downloadWithRedirects(
        url: String,
        dst: File,
        label: String,
        onStatus: (String) -> Unit,
    ): Boolean {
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
                                onStatus("Downloading $label ($pct%)…")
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
