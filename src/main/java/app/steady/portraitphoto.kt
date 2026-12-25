package app.steady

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

// Takes one full-resolution photo, finds the foreground subject on-device with ML Kit Subject Segmentation
// (people, pets, or objects), blurs only the background with a masked circular disc bokeh in linear light,
// and composites the sharp full-resolution subject back on top.
// shortcut: uniform background blur (no hardware depth map); requires Play Services to fetch the model once.
class PortraitShooter(
    private val context: Context,
    private val capture: ImageCapture,
    private val blurPct: Int,
    private val handler: Handler,
    private val mainExecutor: Executor,
    private val say: (String) -> Unit,
    private val finished: (String) -> Unit,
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

    private fun process(raw: File) {
        say("Blurring background…")
        val started = System.currentTimeMillis()
        Thread {
            var message: String
            val resultFile = File(context.cacheDir, "portrait_${stamp}_out.jpg")
            val segmenter = SubjectSegmentation.getClient(
                SubjectSegmenterOptions.Builder().enableForegroundConfidenceMask().build()
            )
            var full: Bitmap? = null
            var work: Bitmap? = null
            var upright: Bitmap? = null
            try {
                val deg = exifDegrees(raw)
                val opts = BitmapFactory.Options().apply {
                    inPreferredConfig = Bitmap.Config.ARGB_8888
                    inMutable = true
                }
                full = BitmapFactory.decodeFile(raw.absolutePath, opts)
                    ?: throw IllegalStateException("Cannot decode photo")
                val w = full.width
                val h = full.height

                // Downsample to <= 1024 px long side for fast segmentation and bokeh (blurred bg has no fine detail).
                val longSide = max(w, h)
                val scale = min(1f, 1024f / longSide)
                val bw = max(16, (w * scale).roundToInt())
                val bh = max(16, (h * scale).roundToInt())
                work = Bitmap.createScaledBitmap(full, bw, bh, true)

                // ML Kit segments subjects more accurately upright; rotate the small copy, then un-rotate its mask.
                upright = rotateBitmap(work, deg)
                val segResult = Tasks.await(segmenter.process(InputImage.fromBitmap(upright, 0)))
                val buf = segResult.foregroundConfidenceMask
                    ?: throw IllegalStateException("Subject mask unavailable")
                val upMask = FloatArray(upright.width * upright.height)
                buf.rewind()
                buf.get(upMask)
                val mask = unrotateMask(upMask, upright.width, upright.height, deg)
                upright.recycle()
                upright = null

                var maxConf = 0f
                for (v in mask) if (v > maxConf) maxConf = v
                if (maxConf < 0.5f) {
                    message = "No foreground subject detected — try getting closer or better light"
                } else {
                    // Smoothstep feathering removes cardboard-cutout edges while keeping the subject solid.
                    for (i in mask.indices) mask[i] = smoothstep(0.35f, 0.75f, mask[i])

                    val smallPx = IntArray(bw * bh)
                    work.getPixels(smallPx, 0, bw, 0, 0, bw, bh)
                    work.recycle()
                    work = null

                    // Radius 3..18 px at 1024-px scale (~12..72 px equivalent bokeh at 12 MP).
                    val radius = 3f + (blurPct.coerceIn(10, 100) - 10) * 15f / 90f
                    val tBlur0 = System.currentTimeMillis()
                    val gpuRes = PortraitBlurGpu.maskedDiscBokeh(smallPx, mask, bw, bh, radius)
                    val usedGpu = gpuRes.pixels != null
                    val bgBlur = gpuRes.pixels ?: maskedDiscBokeh(smallPx, mask, bw, bh, radius)
                    val tBlur1 = System.currentTimeMillis()
                    compositeFull(full, bgBlur, mask, bw, bh)
                    val tComp1 = System.currentTimeMillis()

                    FileOutputStream(resultFile).use { full.compress(Bitmap.CompressFormat.JPEG, 97, it) }
                    full.recycle()
                    full = null
                    copyExif(raw, resultFile)

                    val name = "STEADY_PORTRAIT_$stamp.jpg"
                    val ok = saveToPictures(context, resultFile, name)
                    val secs = (System.currentTimeMillis() - started) / 1000.0
                    val profile = "Profile(gpu=$usedGpu, ${gpuRes.note}): seg=${tBlur0 - started}ms blur=${tBlur1 - tBlur0}ms comp=${tComp1 - tBlur1}ms (${bw}x$bh)"
                    message = if (ok) "Saved $name to Pictures/Steady\n${w}x$h, blur $blurPct%%, done in %.1f s".format(secs) + "\n" + profile
                    else "Saving the portrait photo failed"
                }
            } catch (e: OutOfMemoryError) {
                message = "Portrait blur ran out of memory on this phone"
            } catch (e: Exception) {
                message = "Portrait failed: ${e.message}"
            } finally {
                segmenter.close()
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

    // Maps an upright (uw x uh) mask back into sensor orientation before postRotate(deg).
    private fun unrotateMask(up: FloatArray, uw: Int, uh: Int, deg: Int): FloatArray {
        if (deg == 0) return up
        val sw = if (deg == 90 || deg == 270) uh else uw
        val sh = if (deg == 90 || deg == 270) uw else uh
        val out = FloatArray(sw * sh)
        for (sy in 0 until sh) for (sx in 0 until sw) {
            val ux: Int
            val uy: Int
            when (deg) {
                90 -> { ux = sh - 1 - sy; uy = sx }
                180 -> { ux = sw - 1 - sx; uy = sh - 1 - sy }
                270 -> { ux = sy; uy = sw - 1 - sx }
                else -> { ux = sx; uy = sy }
            }
            out[sy * sw + sx] = up[uy * uw + ux]
        }
        return out
    }

    private fun smoothstep(edge0: Float, edge1: Float, x: Float): Float {
        val t = ((x - edge0) / (edge1 - edge0)).coerceIn(0f, 1f)
        return t * t * (3f - 2f * t)
    }

    // Circular Vogel-disc bokeh in squared (linear-ish) light, weighted by (1 - mask) so foreground colours
    // never bleed a glowing halo into the blurred background.
    private fun maskedDiscBokeh(px: IntArray, mask: FloatArray, w: Int, h: Int, radius: Float): IntArray {
        val n = w * h
        val lr = FloatArray(n)
        val lg = FloatArray(n)
        val lb = FloatArray(n)
        val bgW = FloatArray(n)
        for (i in 0 until n) {
            val c = px[i]
            val r = ((c shr 16) and 255) / 255f
            val g = ((c shr 8) and 255) / 255f
            val b = (c and 255) / 255f
            lr[i] = r * r
            lg[i] = g * g
            lb[i] = b * b
            bgW[i] = 1f - mask[i]
        }
        // 48 golden-angle taps cover a circular disc evenly at constant O(1) cost for any blur radius.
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
                            // Solid interior of the subject is never visible in the background layer.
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

    // Blends the blurred background onto the full-resolution bitmap in strips so peak memory stays low.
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
        val strip = 128
        val rowBuf = IntArray(w * strip)
        var y0 = 0
        while (y0 < h) {
            val rows = min(strip, h - y0)
            full.getPixels(rowBuf, 0, w, 0, y0, w, rows)
            for (dy in 0 until rows) {
                val fy = ((y0 + dy + 0.5f) * bh / h - 0.5f).coerceIn(0f, bh - 1f)
                val iy = floor(fy).toInt()
                val iy1 = min(iy + 1, bh - 1)
                val ty = fy - iy
                val o = dy * w
                for (x in 0 until w) {
                    val a = xi[x]
                    val b = xi1[x]
                    val tx = xt[x]
                    val w00 = (1f - tx) * (1f - ty)
                    val w10 = tx * (1f - ty)
                    val w01 = (1f - tx) * ty
                    val w11 = tx * ty
                    val p00 = iy * bw + a
                    val p10 = iy * bw + b
                    val p01 = iy1 * bw + a
                    val p11 = iy1 * bw + b
                    val m = mask[p00] * w00 + mask[p10] * w10 + mask[p01] * w01 + mask[p11] * w11
                    if (m >= 0.995f) continue
                    val c00 = bg[p00]; val c10 = bg[p10]; val c01 = bg[p01]; val c11 = bg[p11]
                    val br = ((c00 shr 16) and 255) * w00 + ((c10 shr 16) and 255) * w10 +
                        ((c01 shr 16) and 255) * w01 + ((c11 shr 16) and 255) * w11
                    val bgr = ((c00 shr 8) and 255) * w00 + ((c10 shr 8) and 255) * w10 +
                        ((c01 shr 8) and 255) * w01 + ((c11 shr 8) and 255) * w11
                    val bb = (c00 and 255) * w00 + (c10 and 255) * w10 +
                        (c01 and 255) * w01 + (c11 and 255) * w11
                    val fg = rowBuf[o + x]
                    val r = (br + (((fg shr 16) and 255) - br) * m + 0.5f).toInt().coerceIn(0, 255)
                    val g = (bgr + (((fg shr 8) and 255) - bgr) * m + 0.5f).toInt().coerceIn(0, 255)
                    val bl = (bb + ((fg and 255) - bb) * m + 0.5f).toInt().coerceIn(0, 255)
                    rowBuf[o + x] = (255 shl 24) or (r shl 16) or (g shl 8) or bl
                }
            }
            full.setPixels(rowBuf, 0, w, 0, y0, w, rows)
            y0 += rows
        }
    }
}