package app.steady

import android.content.Context
import android.graphics.ImageFormat
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.DngCreator
import android.hardware.camera2.TotalCaptureResult
import android.media.ExifInterface
import android.os.Handler
import android.util.Size
import androidx.camera.core.Camera
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt

private fun hdrExifOrientation(rotationDegrees: Int): Int = when (((rotationDegrees % 360) + 360) % 360) {
    90 -> ExifInterface.ORIENTATION_ROTATE_90
    180 -> ExifInterface.ORIENTATION_ROTATE_180
    270 -> ExifInterface.ORIENTATION_ROTATE_270
    else -> ExifInterface.ORIENTATION_NORMAL
}

// Captures a 3-frame exposure-bracketed RAW_SENSOR burst (0 EV, -2 EV, +2 EV), merges linear 16-bit Bayer
// planes natively in C++17 (raw_hdr.cpp) with 4x3 tile alignment and anti-ghosting, exports a 14-bit linear DNG
// via DngCreator, and patches WhiteLevel + BaselineExposure in-place for full highlight headroom.
class RawHdrShooter(
    private val context: Context,
    private val camera: Camera,
    private val capture: ImageCapture,
    private val characteristics: CameraCharacteristics,
    private val rawResults: RawResultCache,
    private val handler: Handler,
    private val say: (String) -> Unit,
    private val finished: (String) -> Unit,
) {
    private var base = 0
    private var steps = listOf<Int>()
    private var stepEv = 0f
    private val files = ArrayList<File>()
    private var timestamps = LongArray(0)
    private var rotations = IntArray(0)
    private val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
    private val ioExecutor = Executors.newSingleThreadExecutor()
    private var captureStartMs = 0L
    private var frameW = 0
    private var frameH = 0

    fun start() {
        val ev = camera.cameraInfo.exposureState
        if (!ev.isExposureCompensationSupported) {
            finished("RAW HDR needs exposure compensation, which this camera does not offer")
            return
        }
        stepEv = ev.exposureCompensationStep.toFloat()
        if (stepEv <= 0f) {
            finished("Exposure steps unknown, so RAW HDR cannot be set up")
            return
        }
        base = ev.exposureCompensationIndex
        val span = (2f / stepEv).roundToInt()
        steps = listOf(
            base,
            max(ev.exposureCompensationRange.lower, base - span),
            min(ev.exposureCompensationRange.upper, base + span),
        ).distinct()
        if (steps.size < 2) {
            finished("This phone's exposure range is too small for RAW HDR")
            return
        }
        timestamps = LongArray(steps.size)
        rotations = IntArray(steps.size)
        say("Steadying…")
        rawResults.start()
        waitUntilSteady(context, handler) {
            captureStartMs = System.currentTimeMillis()
            shoot(0)
        }
    }

    private fun writeRawPlane(plane: ImageProxy.PlaneProxy, w: Int, h: Int, dst: File) {
        val buf = plane.buffer.duplicate()
        buf.rewind()
        val rowBytes = w * 2
        val rowStride = plane.rowStride
        if (rowStride == rowBytes) {
            FileOutputStream(dst).channel.use { ch ->
                buf.limit(min(buf.capacity(), rowBytes * h))
                while (buf.hasRemaining()) {
                    if (ch.write(buf) <= 0) break
                }
            }
        } else {
            val row = ByteArray(rowBytes)
            BufferedOutputStream(FileOutputStream(dst), 65536).use { out ->
                for (y in 0 until h) {
                    buf.position(y * rowStride)
                    buf.get(row, 0, rowBytes)
                    out.write(row)
                }
            }
        }
    }

    private fun shoot(i: Int) {
        if (i == steps.size) {
            camera.cameraControl.setExposureCompensationIndex(base)
            val capMs = System.currentTimeMillis() - captureStartMs
            ioExecutor.shutdown()
            mergeAndSave(capMs)
            return
        }
        say("Hold still… RAW HDR ${i + 1} of ${steps.size}")
        camera.cameraControl.setExposureCompensationIndex(steps[i])
        // Let AE settle after EV shifts; shot 0 uses the current base exposure.
        handler.postDelayed({ take(i) }, if (i == 0) 60L else 380L)
    }

    private fun take(i: Int) {
        val file = File(context.cacheDir, "rawhdr_${stamp}_$i.raw")
        files.add(file)
        capture.takePicture(ioExecutor, object : ImageCapture.OnImageCapturedCallback() {
            override fun onCaptureSuccess(image: ImageProxy) {
                var err: String? = null
                try {
                    if (image.format != ImageFormat.RAW_SENSOR) {
                        err = "Expected RAW_SENSOR, got format ${image.format}"
                    } else if (image.planes.isEmpty()) {
                        err = "RAW image has no pixel plane"
                    } else {
                        val w = image.width
                        val h = image.height
                        if (w < 16 || h < 16 || (w and 1) != 0 || (h and 1) != 0) {
                            err = "Invalid RAW size ${w}x$h"
                        } else if (i == 0) {
                            frameW = w
                            frameH = h
                        } else if (w != frameW || h != frameH) {
                            err = "Mismatched RAW size ${w}x$h (expected ${frameW}x$frameH)"
                        }
                        if (err == null) {
                            timestamps[i] = image.imageInfo.timestamp
                            rotations[i] = image.imageInfo.rotationDegrees
                            writeRawPlane(image.planes[0], w, h, file)
                        }
                    }
                } catch (e: Exception) {
                    err = "RAW HDR read failed: ${e.message}"
                } finally {
                    image.close()
                }
                handler.post {
                    if (err != null) abort(err)
                    else shoot(i + 1)
                }
            }

            override fun onError(exception: ImageCaptureException) {
                handler.post { abort("RAW HDR shot ${i + 1} failed: ${exception.message}") }
            }
        })
    }

    private fun abort(msg: String) {
        camera.cameraControl.setExposureCompensationIndex(base)
        rawResults.clear()
        ioExecutor.shutdown()
        cleanUp()
        finished(msg)
    }

    private fun cleanUp() {
        for (f in files) f.delete()
    }

    private fun matchCaptureResult(
        results: List<Pair<Long, TotalCaptureResult>>,
        targetTs: Long,
    ): Pair<TotalCaptureResult?, Long> {
        if (results.isEmpty()) return null to -1L
        results.firstOrNull { it.first == targetTs }?.let { return it.second to 0L }
        val withWb = results.filter { it.second.get(CaptureResult.SENSOR_NEUTRAL_COLOR_POINT) != null }
        val pool = if (withWb.isNotEmpty()) withWb else results
        val best = pool.minByOrNull { abs(it.first - targetTs) } ?: return null to -1L
        return best.second to (abs(best.first - targetTs) / 1_000_000L)
    }

    private fun exposureProduct(result: TotalCaptureResult?): Double? {
        if (result == null) return null
        val expNs = result.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: return null
        val iso = result.get(CaptureResult.SENSOR_SENSITIVITY) ?: return null
        if (expNs <= 0L || iso <= 0) return null
        val boost = result.get(CaptureResult.CONTROL_POST_RAW_SENSITIVITY_BOOST) ?: 100
        return expNs.toDouble() * iso.toDouble() * (max(1, boost) / 100.0)
    }

    private fun mergeAndSave(captureMs: Long) {
        say("Merging ${steps.size} linear RAW frames…")
        Thread {
            var message: String
            val mergedRaw = File(context.cacheDir, "rawhdr_${stamp}_merged.raw")
            val dngFile = File(context.cacheDir, "rawhdr_${stamp}_out.dng")
            try {
                val lastTs = timestamps.lastOrNull() ?: 0L
                if (lastTs != 0L && !rawResults.hasTimestamp(lastTs)) {
                    runCatching { Thread.sleep(50L) }
                }
                val capturedResults = rawResults.stopAndSnapshot()

                val matched = Array<TotalCaptureResult?>(steps.size) { null }
                var maxTsDiffMs = 0L
                for (i in steps.indices) {
                    val (res, diffMs) = matchCaptureResult(capturedResults, timestamps[i])
                    matched[i] = res
                    if (diffMs > maxTsDiffMs) maxTsDiffMs = diffMs
                }
                val baseResult = matched[0]
                if (baseResult == null) {
                    message = "RAW HDR failed: no Camera2 CaptureResult metadata captured"
                } else {
                    val exp0 = exposureProduct(baseResult)
                    val relExp = FloatArray(steps.size) { i ->
                        if (i == 0) {
                            1f
                        } else {
                            val expK = exposureProduct(matched[i])
                            if (exp0 != null && expK != null && exp0 > 0.0) {
                                (expK / exp0).toFloat()
                            } else {
                                2.0.pow(((steps[i] - base) * stepEv).toDouble()).toFloat()
                            }
                        }
                    }

                    val cfa = characteristics.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT) ?: -1
                    val blkPattern = characteristics.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN)
                    val blk = if (blkPattern != null) {
                        val vals = IntArray(4)
                        blkPattern.copyTo(vals, 0)
                        vals.average().toFloat()
                    } else -1f
                    val wht = characteristics.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL) ?: 0

                    val res = NativeCore.mergeRawHdr(
                        files.map { it.absolutePath }.toTypedArray(),
                        relExp,
                        mergedRaw.absolutePath,
                        frameW,
                        frameH,
                        cfa,
                        blk,
                        wht,
                    )
                    if (!res.ok) {
                        message = "RAW HDR merge failed: ${res.error}"
                    } else {
                        handler.post { say("Writing 14-bit HDR DNG…") }
                        val tDng0 = System.currentTimeMillis()
                        val rawBytes = frameW.toLong() * frameH.toLong() * 2L
                        DngCreator(characteristics, baseResult).use { dng ->
                            dng.setOrientation(hdrExifOrientation(rotations[0]))
                            RandomAccessFile(mergedRaw, "r").use { raf ->
                                val rawBuf: ByteBuffer = try {
                                    raf.channel.map(FileChannel.MapMode.READ_ONLY, 0L, rawBytes)
                                        .order(ByteOrder.nativeOrder())
                                } catch (_: Throwable) {
                                    ByteBuffer.allocateDirect(rawBytes.toInt())
                                        .order(ByteOrder.nativeOrder())
                                        .also { direct ->
                                            while (direct.hasRemaining()) {
                                                if (raf.channel.read(direct) <= 0) break
                                            }
                                            direct.flip()
                                        }
                                }
                                FileOutputStream(dngFile).use { out ->
                                    dng.writeByteBuffer(out, Size(frameW, frameH), rawBuf, 0L)
                                }
                            }
                        }
                        val patchInfo = NativeCore.patchHdrDng(
                            dngFile.absolutePath,
                            res.outWhiteLevel,
                            res.baselineEvCenti,
                        )
                        val dngMs = System.currentTimeMillis() - tDng0
                        val outProbe = NativeCore.probeDng(dngFile.absolutePath)
                        val mb = dngFile.length() / (1024.0 * 1024.0)
                        val name = "STEADY_RAWHDR_$stamp.dng"
                        val ok = saveToPictures(context, dngFile, name, "image/x-adobe-dng")
                        val totalS = (System.currentTimeMillis() - captureStartMs) / 1000.0
                        val down = (steps[1] - base) * stepEv
                        val up = (steps.getOrElse(2) { base } - base) * stepEv
                        message = if (ok) {
                            "Saved $name to Pictures/Steady\n${frameW}x$frameH, ${steps.size}-shot RAW HDR (%+.1f / %+.1f EV, %.1f MB DNG) in %.1f s\nProfile(rawhdr): cap=${captureMs}ms ${res.profile} dng=${dngMs}ms patch=[$patchInfo] tsDiff=${maxTsDiffMs}ms | $outProbe"
                                .format(down, up, mb, totalS)
                        } else {
                            "Saving the RAW HDR DNG failed"
                        }
                    }
                }
            } catch (e: OutOfMemoryError) {
                message = "RAW HDR ran out of memory on this phone"
            } catch (e: Exception) {
                message = "RAW HDR failed: ${e.message}"
            } finally {
                rawResults.clear()
                cleanUp()
                mergedRaw.delete()
                dngFile.delete()
            }
            handler.post { finished(message) }
        }.start()
    }
}
