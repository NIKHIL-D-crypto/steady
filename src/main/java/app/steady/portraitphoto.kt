package app.steady

import android.app.ActivityManager
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.media.ExifInterface
import android.os.Handler
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.segmentation.subject.SubjectSegmentation
import com.google.mlkit.vision.segmentation.subject.SubjectSegmenter
import com.google.mlkit.vision.segmentation.subject.SubjectSegmenterOptions
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Callable
import java.util.concurrent.Executor
import java.util.concurrent.Executors
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

// Portrait 2.0 shooter:
//  - Decodes a lightweight subsampled working bitmap first (keeping the 50 MB full-res JPEG decode
//    deferred until final compositing so peak RAM stays well below Android's LMK kill limit).
//  - Runs ML Kit Subject Segmentation (with per-subject masks), frees ML Kit before running LiteRT
//    Depth Anything V2 Small (or MiDaS Small fallback) so two TFLite/GPU engines never compete.
//  - Refines both the segmentation mask and upscaled depth map with a fast 3-channel RGB-guided
//    filter, supports tap-to-focus depth anchoring, and renders 4-pass layered 7-blade bokeh on GPU.
class PortraitShooter(
    private val context: Context,
    private val capture: ImageCapture,
    private val blurPct: Int,
    private val handler: Handler,
    private val mainExecutor: Executor,
    private val say: (String) -> Unit,
    private val finished: (String) -> Unit,
    private val tapFocusX: Float = -1f,
    private val tapFocusY: Float = -1f,
) {
    private val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())

    fun start() {
        say("Shooting portrait…")
        val raw = File(context.cacheDir, "portrait_${stamp}_raw.jpg")
        val options = ImageCapture.OutputFileOptions.Builder(raw).build()
        capture.takePicture(options, mainExecutor, object : ImageCapture.OnImageSavedCallback {
            override fun onImageSaved(output: ImageCapture.OutputFileResults) = process(raw)

            override fun onError(exception: ImageCaptureException) {
                raw.delete()
                finished("Portrait shot failed: ${exception.message}")
            }
        })
    }

    private fun pickWorkLongSide(): Float {
        val am = context.getSystemService(ActivityManager::class.java)
        val memInfo = ActivityManager.MemoryInfo()
        am?.getMemoryInfo(memInfo)
        val totalBytes = memInfo.totalMem
        val largeHeapMb = am?.largeMemoryClass ?: 256
        return if (totalBytes >= 5_500_000_000L && largeHeapMb >= 384) 1280f else 1024f
    }

    // Decodes the captured JPEG directly into a small working bitmap via inSampleSize without
    // allocating the 50 MB full-resolution 12 MP bitmap during ML Kit + Depth inference.
    private fun decodeWorkBitmap(raw: File, targetLong: Float): Triple<Bitmap, Int, Int> {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(raw.absolutePath, bounds)
        val fullW = bounds.outWidth
        val fullH = bounds.outHeight
        if (fullW <= 0 || fullH <= 0) throw IllegalStateException("Cannot read photo bounds")

        val longSide = max(fullW, fullH)
        var sample = 1
        while ((longSide / (sample * 2)) >= targetLong.toInt()) sample *= 2

        val decOpts = BitmapFactory.Options().apply {
            inPreferredConfig = Bitmap.Config.ARGB_8888
            inSampleSize = sample
        }
        val sampled = BitmapFactory.decodeFile(raw.absolutePath, decOpts)
            ?: throw IllegalStateException("Cannot decode working photo")

        val scale = min(1f, targetLong / longSide)
        val bw = max(16, (fullW * scale).roundToInt())
        val bh = max(16, (fullH * scale).roundToInt())
        if (sampled.width == bw && sampled.height == bh) {
            return Triple(sampled, fullW, fullH)
        }
        val resized = Bitmap.createScaledBitmap(sampled, bw, bh, true)
        sampled.recycle()
        return Triple(resized, fullW, fullH)
    }

    private fun setStage(stage: String?) {
        val sp = context.applicationContext.getSharedPreferences("steady_crash", Context.MODE_PRIVATE)
        val ed = sp.edit()
        if (stage == null) ed.remove("portrait_stage") else ed.putString("portrait_stage", stage)
        ed.commit()
    }

    private fun process(raw: File) {
        say("Finding subject…")
        val started = System.currentTimeMillis()
        Thread {
            var message: String
            val resultFile = File(context.cacheDir, "portrait_${stamp}_out.jpg")
            var segmenter: SubjectSegmenter? = null
            var full: Bitmap? = null
            var work: Bitmap? = null
            var upright: Bitmap? = null
            var mlUpright: Bitmap? = null
            try {
                setStage("decode_work")
                val deg = exifDegrees(raw)
                val targetLong = pickWorkLongSide()
                val (workBmp, w, h) = decodeWorkBitmap(raw, targetLong)
                work = workBmp
                val bw = workBmp.width
                val bh = workBmp.height

                // Upright copy for ML Kit and Depth; run sequentially to keep native & GPU RAM low.
                val upBmp = rotateBitmap(workBmp, deg)
                upright = upBmp
                val uw = upBmp.width
                val uh = upBmp.height
                val mlScale = min(1f, 1024f / max(uw, uh))
                val mlW = max(16, (uw * mlScale).roundToInt())
                val mlH = max(16, (uh * mlScale).roundToInt())
                val mlBmp = if (mlScale < 0.99f) Bitmap.createScaledBitmap(upBmp, mlW, mlH, true) else upBmp
                mlUpright = mlBmp

                val hasTap = tapFocusX in 0f..1f && tapFocusY in 0f..1f

                // Step 1: ML Kit Subject Segmentation (safely falls back to foreground-only if multi-subject fails).
                setStage("seg_init")
                segmenter = try {
                    if (hasTap) {
                        val subjectOpts = SubjectSegmenterOptions.SubjectResultOptions.Builder()
                            .enableConfidenceMask()
                            .build()
                        SubjectSegmentation.getClient(
                            SubjectSegmenterOptions.Builder()
                                .enableForegroundConfidenceMask()
                                .enableMultipleSubjects(subjectOpts)
                                .build()
                        )
                    } else {
                        SubjectSegmentation.getClient(
                            SubjectSegmenterOptions.Builder()
                                .enableForegroundConfidenceMask()
                                .build()
                        )
                    }
                } catch (_: Throwable) {
                    SubjectSegmentation.getClient(
                        SubjectSegmenterOptions.Builder()
                            .enableForegroundConfidenceMask()
                            .build()
                    )
                }

                setStage("seg_run")
                val tSeg0 = System.currentTimeMillis()
                val activeSeg = segmenter ?: throw IllegalStateException("Segmenter unavailable")
                val segResult = Tasks.await(activeSeg.process(InputImage.fromBitmap(mlBmp, 0)))
                val segMs = System.currentTimeMillis() - tSeg0

                // Pick tapped per-subject mask when multiple subjects exist; otherwise full foreground mask.
                var pickedSubj = false
                val upMaskRaw: FloatArray = run {
                    if (hasTap && segResult.subjects.size > 1) {
                        val tx = (tapFocusX * (mlW - 1)).roundToInt().coerceIn(0, mlW - 1)
                        val ty = (tapFocusY * (mlH - 1)).roundToInt().coerceIn(0, mlH - 1)
                        val hit = segResult.subjects.firstOrNull { subj ->
                            val cm = subj.confidenceMask ?: return@firstOrNull false
                            val lx = tx - subj.startX
                            val ly = ty - subj.startY
                            if (lx !in 0 until subj.width || ly !in 0 until subj.height) return@firstOrNull false
                            cm.get(ly * subj.width + lx) >= 0.45f
                        }
                        val hitMask = hit?.confidenceMask
                        if (hit != null && hitMask != null) {
                            val m = FloatArray(mlW * mlH)
                            val cm = hitMask
                            cm.rewind()
                            val sw = hit.width
                            val sh = hit.height
                            val sx0 = hit.startX
                            val sy0 = hit.startY
                            for (y in 0 until sh) {
                                val dstY = sy0 + y
                                if (dstY !in 0 until mlH) continue
                                for (x in 0 until sw) {
                                    val dstX = sx0 + x
                                    if (dstX in 0 until mlW) m[dstY * mlW + dstX] = cm.get(y * sw + x)
                                }
                            }
                            pickedSubj = true
                            m
                        } else {
                            val buf = segResult.foregroundConfidenceMask
                                ?: throw IllegalStateException("Subject mask unavailable")
                            val m = FloatArray(mlW * mlH)
                            buf.rewind()
                            buf.get(m)
                            m
                        }
                    } else {
                        val buf = segResult.foregroundConfidenceMask
                            ?: throw IllegalStateException("Subject mask unavailable")
                        val m = FloatArray(mlW * mlH)
                        buf.rewind()
                        buf.get(m)
                        m
                    }
                }

                runCatching { segmenter?.close() }
                segmenter = null
                if (mlBmp !== upBmp) mlBmp.recycle()
                mlUpright = null

                val mask = PortraitDepth.unrotateAndUpscale(upMaskRaw, mlW, mlH, deg, bw, bh)

                var maxConf = 0f
                for (v in mask) if (v > maxConf) maxConf = v
                if (maxConf < 0.5f && !hasTap) {
                    message = "No foreground subject detected — try getting closer or better light"
                } else {
                    // Step 2: LiteRT depth estimation (full-res 50 MB bitmap is NOT decoded yet).
                    setStage("depth")
                    val tDepth0 = System.currentTimeMillis()
                    val depthRes = PortraitDepth.estimate(context, upBmp) { status ->
                        handler.post { say(status) }
                    }
                    val depthMs = System.currentTimeMillis() - tDepth0
                    upBmp.recycle()
                    upright = null

                    if (maxConf < 0.5f && depthRes.map == null) {
                        message = "No foreground subject detected — try getting closer or better light"
                    } else {
                        setStage("rgb_guided")
                        handler.post { say("Rendering depth bokeh…") }
                        val smallPx = IntArray(bw * bh)
                        workBmp.getPixels(smallPx, 0, bw, 0, 0, bw, bh)
                        workBmp.recycle()
                        work = null

                        // Fast 3-channel RGB-guided filter snaps soft mask & depth edges to true color boundaries.
                        val refinedMask = refineGuidedRgb(smallPx, mask, bw, bh, rSub = 4, eps = 0.0018f)
                        for (i in mask.indices) mask[i] = smoothstep(0.28f, 0.76f, refinedMask[i])

                        // Scale bokeh radius proportionally with working resolution (~12..72 px equivalent at 12 MP).
                        val resScale = max(bw, bh) / 1024f
                        val radius = (3f + (blurPct.coerceIn(10, 100) - 10) * 15f / 90f) * resScale
                        val tBlur0 = System.currentTimeMillis()

                        var focusTag = ""
                        var usedDepth = false
                        var gpuRes: PortraitBlurGpu.Result? = null
                        var sharpWeight = mask

                        if (depthRes.map != null) {
                            val rawDepthFull = PortraitDepth.unrotateAndUpscale(
                                depthRes.map, depthRes.width, depthRes.height, deg, bw, bh
                            )
                            val snappedDepth = refineGuidedRgb(smallPx, rawDepthFull, bw, bh, rSub = 5, eps = 0.0022f)
                            val cocRes = PortraitDepth.buildCocMap(
                                snappedDepth, mask, bw, bh, tapFocusX, tapFocusY, deg
                            )
                            val srcTag = when {
                                cocRes.tapped && pickedSubj -> "tap+subj"
                                cocRes.tapped -> "tap"
                                else -> "auto"
                            }
                            focusTag = " focus=%.2f($srcTag)".format(Locale.US, cocRes.focusDepth)
                            setStage("gpu_bokeh")
                            val dGpu = PortraitBlurGpu.depthAwareBokeh(
                                smallPx, snappedDepth, cocRes.bgCoc, cocRes.nearCoc, bw, bh, radius
                            )
                            if (dGpu.pixels != null) {
                                gpuRes = dGpu
                                usedDepth = true
                                val nearHalo = maxPool3x3(cocRes.nearCoc, bw, bh)
                                sharpWeight = FloatArray(bw * bh) { i ->
                                    val cMax = max(cocRes.bgCoc[i], nearHalo[i])
                                    1f - smoothstep(0.02f, 0.16f, cMax)
                                }
                            }
                        }

                        if (gpuRes == null) {
                            gpuRes = PortraitBlurGpu.maskedDiscBokeh(smallPx, mask, bw, bh, radius)
                        }
                        val usedGpu = gpuRes.pixels != null
                        val bgBlur = gpuRes.pixels ?: maskedDiscBokeh(smallPx, mask, bw, bh, radius)
                        val tBlur1 = System.currentTimeMillis()

                        // Step 3: Decode full-resolution photo ONLY now for strip compositing + JPEG save.
                        setStage("full_composite")
                        val fullOpts = BitmapFactory.Options().apply {
                            inPreferredConfig = Bitmap.Config.ARGB_8888
                            inMutable = true
                        }
                        val fullBmp = BitmapFactory.decodeFile(raw.absolutePath, fullOpts)
                            ?: throw IllegalStateException("Cannot decode full photo")
                        full = fullBmp
                        compositeFull(fullBmp, bgBlur, sharpWeight, bw, bh)
                        val tComp1 = System.currentTimeMillis()

                        FileOutputStream(resultFile).use { fullBmp.compress(Bitmap.CompressFormat.JPEG, 97, it) }
                        fullBmp.recycle()
                        full = null
                        copyExif(raw, resultFile)

                        val name = "STEADY_PORTRAIT_$stamp.jpg"
                        val ok = saveToPictures(context, resultFile, name)
                        val secs = (System.currentTimeMillis() - started) / 1000.0
                        val depthTag = "depth=${depthRes.note}$focusTag${if (!usedDepth && depthRes.map != null) " (fallback)" else ""}"
                        val profile = "Profile(gpu=$usedGpu, ${gpuRes.note} | $depthTag): seg=${segMs}ms depth=${depthMs}ms blur=${tBlur1 - tBlur0}ms comp=${tComp1 - tBlur1}ms (${bw}x$bh)"
                        message = if (ok) "Saved $name to Pictures/Steady\n${w}x$h, blur $blurPct%%, done in %.1f s".format(secs) + "\n" + profile
                        else "Saving the portrait photo failed"
                    }
                }
            } catch (e: OutOfMemoryError) {
                message = "Portrait blur ran out of memory on this phone"
            } catch (t: Throwable) {
                message = "Portrait failed (${t.javaClass.simpleName}): ${t.message}"
            } finally {
                setStage(null)
                runCatching { segmenter?.close() }
                if (mlUpright != null && mlUpright !== upright) mlUpright.recycle()
                upright?.recycle()
                work?.recycle()
                full?.recycle()
                raw.delete()
                resultFile.delete()
            }
            handler.post { finished(message) }
        }.start()
    }

    private fun exifDegrees(file: File): Int = when (
        ExifInterface(file.absolutePath).getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)
    ) {
        ExifInterface.ORIENTATION_ROTATE_90 -> 90
        ExifInterface.ORIENTATION_ROTATE_180 -> 180
        ExifInterface.ORIENTATION_ROTATE_270 -> 270
        else -> 0
    }

    private fun rotateBitmap(src: Bitmap, deg: Int): Bitmap {
        if (deg == 0) return src.copy(Bitmap.Config.ARGB_8888, false)
        val m = Matrix().apply { postRotate(deg.toFloat()) }
        return Bitmap.createBitmap(src, 0, 0, src.width, src.height, m, true)
    }

    private fun smoothstep(edge0: Float, edge1: Float, x: Float): Float {
        val t = ((x - edge0) / (edge1 - edge0)).coerceIn(0f, 1f)
        return t * t * (3f - 2f * t)
    }

    // Separable radius-4 max dilation on nearCoc so full-res compositing preserves the soft near-foreground bleed band.
    private fun maxPool3x3(src: FloatArray, w: Int, h: Int): FloatArray {
        val n = w * h
        val tmp = FloatArray(n)
        val rad = 4
        for (y in 0 until h) {
            val row = y * w
            for (x in 0 until w) {
                var m = src[row + x]
                val x0 = max(0, x - rad)
                val x1 = min(w - 1, x + rad)
                for (nx in x0..x1) {
                    val v = src[row + nx]
                    if (v > m) m = v
                }
                tmp[row + x] = m
            }
        }
        val out = FloatArray(n)
        for (y in 0 until h) {
            val y0 = max(0, y - rad)
            val y1 = min(h - 1, y + rad)
            val row = y * w
            for (x in 0 until w) {
                var m = tmp[row + x]
                for (ny in y0..y1) {
                    val v = tmp[ny * w + x]
                    if (v > m) m = v
                }
                out[row + x] = m
            }
        }
        return out
    }

    // O(N) sliding-window separable box blur.
    private fun boxBlur2d(src: FloatArray, w: Int, h: Int, r: Int, tmp: FloatArray, out: FloatArray) {
        val inv = 1f / (2 * r + 1)
        for (y in 0 until h) {
            val row = y * w
            var acc = src[row] * (r + 1)
            for (k in 1..r) acc += src[row + min(w - 1, k)]
            for (x in 0 until w) {
                tmp[row + x] = acc * inv
                acc += src[row + min(w - 1, x + r + 1)] - src[row + max(0, x - r)]
            }
        }
        for (x in 0 until w) {
            var acc = tmp[x] * (r + 1)
            for (k in 1..r) acc += tmp[min(h - 1, k) * w + x]
            for (y in 0 until h) {
                out[y * w + x] = acc * inv
                acc += tmp[min(h - 1, y + r + 1) * w + x] - tmp[max(0, y - r) * w + x]
            }
        }
    }

    // Fast 3-channel RGB-guided filter (He & Sun, 2x subsampled solver + full-resolution RGB application):
    // solves the 3x3 color covariance system per pixel so depth & mask snap cleanly onto isoluminant color edges.
    private fun refineGuidedRgb(px: IntArray, input: FloatArray, w: Int, h: Int, rSub: Int, eps: Float): FloatArray {
        val sw = max(8, w / 2)
        val sh = max(8, h / 2)
        val sn = sw * sh
        val rS = FloatArray(sn)
        val gS = FloatArray(sn)
        val bS = FloatArray(sn)
        val pS = FloatArray(sn)
        val inv255 = 1f / 255f

        for (sy in 0 until sh) {
            val y0 = min(h - 1, sy * 2)
            val y1 = min(h - 1, y0 + 1)
            val r0 = y0 * w
            val r1 = y1 * w
            val dRow = sy * sw
            for (sx in 0 until sw) {
                val x0 = min(w - 1, sx * 2)
                val x1 = min(w - 1, x0 + 1)
                val c00 = px[r0 + x0]; val c10 = px[r0 + x1]
                val c01 = px[r1 + x0]; val c11 = px[r1 + x1]
                val di = dRow + sx
                rS[di] = (((c00 ushr 16) and 255) + ((c10 ushr 16) and 255) + ((c01 ushr 16) and 255) + ((c11 ushr 16) and 255)) * (0.25f * inv255)
                gS[di] = (((c00 ushr 8) and 255) + ((c10 ushr 8) and 255) + ((c01 ushr 8) and 255) + ((c11 ushr 8) and 255)) * (0.25f * inv255)
                bS[di] = ((c00 and 255) + (c10 and 255) + (c01 and 255) + (c11 and 255)) * (0.25f * inv255)
                pS[di] = (input[r0 + x0] + input[r0 + x1] + input[r1 + x0] + input[r1 + x1]) * 0.25f
            }
        }

        val tmp = FloatArray(sn)
        val prod = FloatArray(sn)
        val mR = FloatArray(sn); val mG = FloatArray(sn); val mB = FloatArray(sn); val mP = FloatArray(sn)
        boxBlur2d(rS, sw, sh, rSub, tmp, mR)
        boxBlur2d(gS, sw, sh, rSub, tmp, mG)
        boxBlur2d(bS, sw, sh, rSub, tmp, mB)
        boxBlur2d(pS, sw, sh, rSub, tmp, mP)

        fun blurProd(a: FloatArray, b: FloatArray, out: FloatArray) {
            for (i in 0 until sn) prod[i] = a[i] * b[i]
            boxBlur2d(prod, sw, sh, rSub, tmp, out)
        }

        val vRR = FloatArray(sn); val vRG = FloatArray(sn); val vRB = FloatArray(sn)
        val vGG = FloatArray(sn); val vGB = FloatArray(sn); val vBB = FloatArray(sn)
        val cRP = FloatArray(sn); val cGP = FloatArray(sn); val cBP = FloatArray(sn)

        blurProd(rS, rS, vRR); blurProd(rS, gS, vRG); blurProd(rS, bS, vRB)
        blurProd(gS, gS, vGG); blurProd(gS, bS, vGB); blurProd(bS, bS, vBB)
        blurProd(rS, pS, cRP); blurProd(gS, pS, cGP); blurProd(bS, pS, cBP)

        for (i in 0 until sn) {
            val rr = vRR[i] - mR[i] * mR[i] + eps
            val rg = vRG[i] - mR[i] * mG[i]
            val rb = vRB[i] - mR[i] * mB[i]
            val gg = vGG[i] - mG[i] * mG[i] + eps
            val gb = vGB[i] - mG[i] * mB[i]
            val bb = vBB[i] - mB[i] * mB[i] + eps

            val cr = cRP[i] - mR[i] * mP[i]
            val cg = cGP[i] - mG[i] * mP[i]
            val cb = cBP[i] - mB[i] * mP[i]

            val cof00 = gg * bb - gb * gb
            val cof01 = rb * gb - rg * bb
            val cof02 = rg * gb - rb * gg
            val cof11 = rr * bb - rb * rb
            val cof12 = rb * rg - rr * gb
            val cof22 = rr * gg - rg * rg
            val det = max(1e-9f, rr * cof00 + rg * cof01 + rb * cof02)
            val invDet = 1f / det

            val aR = (cof00 * cr + cof01 * cg + cof02 * cb) * invDet
            val aG = (cof01 * cr + cof11 * cg + cof12 * cb) * invDet
            val aB = (cof02 * cr + cof12 * cg + cof22 * cb) * invDet
            rS[i] = aR
            gS[i] = aG
            bS[i] = aB
            pS[i] = mP[i] - (aR * mR[i] + aG * mG[i] + aB * mB[i])
        }

        boxBlur2d(rS, sw, sh, rSub, tmp, mR)
        boxBlur2d(gS, sw, sh, rSub, tmp, mG)
        boxBlur2d(bS, sw, sh, rSub, tmp, mB)
        boxBlur2d(pS, sw, sh, rSub, tmp, mP)

        val xi0 = IntArray(w)
        val xi1 = IntArray(w)
        val xt = FloatArray(w)
        for (x in 0 until w) {
            val fx = ((x + 0.5f) * sw / w - 0.5f).coerceIn(0f, sw - 1f)
            xi0[x] = floor(fx).toInt()
            xi1[x] = min(xi0[x] + 1, sw - 1)
            xt[x] = fx - xi0[x]
        }

        val out = FloatArray(w * h)
        for (y in 0 until h) {
            val fy = ((y + 0.5f) * sh / h - 0.5f).coerceIn(0f, sh - 1f)
            val y0 = floor(fy).toInt()
            val y1 = min(y0 + 1, sh - 1)
            val ty = fy - y0
            val omtY = 1f - ty
            val sr0 = y0 * sw
            val sr1 = y1 * sw
            val dRow = y * w
            for (x in 0 until w) {
                val a = xi0[x]
                val b = xi1[x]
                val tx = xt[x]
                val omtX = 1f - tx
                val w00 = omtX * omtY
                val w10 = tx * omtY
                val w01 = omtX * ty
                val w11 = tx * ty
                val p00 = sr0 + a; val p10 = sr0 + b; val p01 = sr1 + a; val p11 = sr1 + b

                val aR = mR[p00] * w00 + mR[p10] * w10 + mR[p01] * w01 + mR[p11] * w11
                val aG = mG[p00] * w00 + mG[p10] * w10 + mG[p01] * w01 + mG[p11] * w11
                val aB = mB[p00] * w00 + mB[p10] * w10 + mB[p01] * w01 + mB[p11] * w11
                val b0 = mP[p00] * w00 + mP[p10] * w10 + mP[p01] * w01 + mP[p11] * w11

                val c = px[dRow + x]
                val r = ((c ushr 16) and 255) * inv255
                val g = ((c ushr 8) and 255) * inv255
                val bl = (c and 255) * inv255
                out[dRow + x] = (aR * r + aG * g + aB * bl + b0).coerceIn(0f, 1f)
            }
        }
        return out
    }

    // CPU fallback circular Vogel-disc bokeh when GPU EGL/GLES is unavailable.
    private fun maskedDiscBokeh(px: IntArray, mask: FloatArray, w: Int, h: Int, radius: Float): IntArray {
        val n = w * h
        val lr = FloatArray(n)
        val lg = FloatArray(n)
        val lb = FloatArray(n)
        val bgW = PortraitBlurGpu.buildHaloFreeBgWeight(mask, w, h)
        for (i in 0 until n) {
            val c = px[i]
            val r = ((c shr 16) and 255) / 255f
            val g = ((c shr 8) and 255) / 255f
            val b = (c and 255) / 255f
            lr[i] = r * r
            lg[i] = g * g
            lb[i] = b * b
        }
        val taps = 48
        val golden = 2.3999632f
        val ox = IntArray(taps)
        val oy = IntArray(taps)
        for (k in 0 until taps) {
            val r = radius * sqrt((k + 0.5f) / taps)
            val a = k * golden
            ox[k] = (r * cos(a)).roundToInt()
            oy[k] = (r * sin(a)).roundToInt()
        }
        val out = IntArray(n)
        val threads = max(2, min(4, Runtime.getRuntime().availableProcessors()))
        val pool = Executors.newFixedThreadPool(threads)
        try {
            val strip = (h + threads - 1) / threads
            val jobs = ArrayList<Callable<Unit>>(threads)
            for (t in 0 until threads) {
                val y0 = t * strip
                val y1 = min(h, y0 + strip)
                if (y0 >= y1) continue
                jobs.add(Callable {
                    for (y in y0 until y1) {
                        val row = y * w
                        for (x in 0 until w) {
                            val idx = row + x
                            if (mask[idx] >= 0.99f) {
                                out[idx] = px[idx]
                                continue
                            }
                            var sr = 0f
                            var sg = 0f
                            var sb = 0f
                            var sw = 0f
                            for (k in 0 until taps) {
                                val sx = (x + ox[k]).coerceIn(0, w - 1)
                                val sy = (y + oy[k]).coerceIn(0, h - 1)
                                val j = sy * w + sx
                                val wt = bgW[j]
                                if (wt > 0.001f) {
                                    sr += lr[j] * wt
                                    sg += lg[j] * wt
                                    sb += lb[j] * wt
                                    sw += wt
                                }
                            }
                            if (sw > 0.001f) {
                                val r = (sqrt(sr / sw).coerceIn(0f, 1f) * 255f + 0.5f).toInt()
                                val g = (sqrt(sg / sw).coerceIn(0f, 1f) * 255f + 0.5f).toInt()
                                val b = (sqrt(sb / sw).coerceIn(0f, 1f) * 255f + 0.5f).toInt()
                                out[idx] = (255 shl 24) or (r shl 16) or (g shl 8) or b
                            } else {
                                out[idx] = px[idx]
                            }
                        }
                    }
                })
            }
            for (f in pool.invokeAll(jobs)) f.get()
        } finally {
            pool.shutdown()
        }
        return out
    }

    // Blends the depth-blurred image onto the full-resolution bitmap in strips so peak memory stays low.
    private fun compositeFull(full: Bitmap, bg: IntArray, mask: FloatArray, bw: Int, bh: Int) {
        val w = full.width
        val h = full.height
        val xi = IntArray(w)
        val xi1 = IntArray(w)
        val xt = FloatArray(w)
        for (x in 0 until w) {
            val f = ((x + 0.5f) * bw / w - 0.5f).coerceIn(0f, bw - 1f)
            xi[x] = floor(f).toInt()
            xi1[x] = min(xi[x] + 1, bw - 1)
            xt[x] = f - xi[x]
        }
        val threads = max(2, min(4, Runtime.getRuntime().availableProcessors()))
        val pool = Executors.newFixedThreadPool(threads)
        try {
            val strip = 128
            val jobs = ArrayList<Callable<Unit>>()
            var y0 = 0
            while (y0 < h) {
                val sy0 = y0
                val rows = min(strip, h - sy0)
                jobs.add(Callable {
                    val rowBuf = IntArray(w * rows)
                    synchronized(full) { full.getPixels(rowBuf, 0, w, 0, sy0, w, rows) }
                    for (dy in 0 until rows) {
                        val fy = ((sy0 + dy + 0.5f) * bh / h - 0.5f).coerceIn(0f, bh - 1f)
                        val iy = floor(fy).toInt()
                        val iy1 = min(iy + 1, bh - 1)
                        val ty = fy - iy
                        val omtY = 1f - ty
                        val o = dy * w
                        val r0 = iy * bw
                        val r1 = iy1 * bw
                        for (x in 0 until w) {
                            val a = xi[x]
                            val b = xi1[x]
                            val tx = xt[x]
                            val omtX = 1f - tx
                            val w00 = omtX * omtY
                            val w10 = tx * omtY
                            val w01 = omtX * ty
                            val w11 = tx * ty
                            val p00 = r0 + a
                            val p10 = r0 + b
                            val p01 = r1 + a
                            val p11 = r1 + b
                            val m = mask[p00] * w00 + mask[p10] * w10 + mask[p01] * w01 + mask[p11] * w11
                            if (m >= 0.995f) continue
                            val c00 = bg[p00]; val c10 = bg[p10]; val c01 = bg[p01]; val c11 = bg[p11]
                            val br = ((c00 ushr 16) and 255) * w00 + ((c10 ushr 16) and 255) * w10 +
                                ((c01 ushr 16) and 255) * w01 + ((c11 ushr 16) and 255) * w11
                            val bgr = ((c00 ushr 8) and 255) * w00 + ((c10 ushr 8) and 255) * w10 +
                                ((c01 ushr 8) and 255) * w01 + ((c11 ushr 8) and 255) * w11
                            val bb = (c00 and 255) * w00 + (c10 and 255) * w10 +
                                (c01 and 255) * w01 + (c11 and 255) * w11
                            val fg = rowBuf[o + x]
                            val r = (br + (((fg ushr 16) and 255) - br) * m + 0.5f).toInt().coerceIn(0, 255)
                            val g = (bgr + (((fg ushr 8) and 255) - bgr) * m + 0.5f).toInt().coerceIn(0, 255)
                            val bl = (bb + ((fg and 255) - bb) * m + 0.5f).toInt().coerceIn(0, 255)
                            rowBuf[o + x] = (255 shl 24) or (r shl 16) or (g shl 8) or bl
                        }
                    }
                    synchronized(full) { full.setPixels(rowBuf, 0, w, 0, sy0, w, rows) }
                })
                y0 += rows
            }
            for (f in pool.invokeAll(jobs)) f.get()
        } finally {
            pool.shutdown()
        }
    }
}
