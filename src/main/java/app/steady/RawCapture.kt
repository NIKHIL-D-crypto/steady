package app.steady

import android.content.Context
import android.graphics.ImageFormat
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.DngCreator
import android.hardware.camera2.TotalCaptureResult
import android.os.Handler
import android.util.Size
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.OutputStream
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executor
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.abs
import kotlin.math.min

private fun isJpegFile(file: File): Boolean = runCatching {
    file.inputStream().use { inp -> inp.read() == 0xFF && inp.read() == 0xD8 }
}.getOrDefault(false)

// Captures an unprocessed RAW (DNG) or simultaneous RAW+JPEG pair via CameraX into Pictures/Steady.
class RawShooter(
    private val context: Context,
    private val capture: ImageCapture,
    private val handler: Handler,
    private val mainExecutor: Executor,
    private val say: (String) -> Unit,
    private val finished: (String) -> Unit,
    private val saveJpeg: Boolean = false,
) {
    private val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())

    fun start() {
        say("Steadying…")
        waitUntilSteady(context, handler) { captureNow() }
    }

    private fun captureNow() {
        if (!saveJpeg) {
            say("Capturing RAW…")
            val file = File(context.cacheDir, "raw_$stamp.dng")
            val options = ImageCapture.OutputFileOptions.Builder(file).build()
            capture.takePicture(options, mainExecutor, object : ImageCapture.OnImageSavedCallback {
                override fun onImageSaved(output: ImageCapture.OutputFileResults) {
                    say("Saving DNG…")
                    Thread {
                        var message: String
                        try {
                            val mb = file.length() / (1024.0 * 1024.0)
                            val probe = NativeCore.probeDng(file.absolutePath)
                            val name = "STEADY_RAW_$stamp.dng"
                            val ok = saveToPictures(context, file, name, "image/x-adobe-dng")
                            message = if (ok) "Saved $name to Pictures/Steady\n%.1f MB DNG (open in Lightroom/Snapseed)\nProfile(dng): $probe".format(mb)
                            else "Saving the RAW file failed"
                        } catch (e: Exception) {
                            message = "RAW save failed: ${e.message}"
                        } finally {
                            file.delete()
                        }
                        handler.post { finished(message) }
                    }.start()
                }

                override fun onError(exception: ImageCaptureException) {
                    file.delete()
                    finished("RAW capture failed: ${exception.message}")
                }
            })
            return
        }

        say("Capturing RAW+JPEG…")
        val fileA = File(context.cacheDir, "raw_${stamp}_a.bin")
        val fileB = File(context.cacheDir, "raw_${stamp}_b.bin")
        val rawOptions = ImageCapture.OutputFileOptions.Builder(fileA).build()
        val jpgOptions = ImageCapture.OutputFileOptions.Builder(fileB).build()
        val saved = AtomicInteger(0)
        val done = AtomicBoolean(false)
        capture.takePicture(rawOptions, jpgOptions, mainExecutor, object : ImageCapture.OnImageSavedCallback {
            override fun onImageSaved(output: ImageCapture.OutputFileResults) {
                if (saved.incrementAndGet() < 2) return
                if (!done.compareAndSet(false, true)) return
                say("Saving RAW+JPEG…")
                Thread {
                    var message: String
                    try {
                        // Identify JPEG by SOI magic bytes so DNG and JPEG extensions can never be swapped.
                        val (jpgFile, dngFile) = if (isJpegFile(fileA) && !isJpegFile(fileB)) fileA to fileB else fileB to fileA
                        val dngMb = dngFile.length() / (1024.0 * 1024.0)
                        val jpgMb = jpgFile.length() / (1024.0 * 1024.0)
                        val probe = NativeCore.probeDng(dngFile.absolutePath)
                        val dngName = "STEADY_RAW_$stamp.dng"
                        val jpgName = "STEADY_RAW_$stamp.jpg"
                        val okDng = saveToPictures(context, dngFile, dngName, "image/x-adobe-dng")
                        val okJpg = saveToPictures(context, jpgFile, jpgName, "image/jpeg")
                        message = when {
                            okDng && okJpg -> "Saved $dngName + $jpgName to Pictures/Steady\n%.1f MB DNG + %.1f MB JPEG\nProfile(dng): $probe".format(dngMb, jpgMb)
                            okDng -> "Saved $dngName to Pictures/Steady (JPEG copy failed)"
                            okJpg -> "Saved $jpgName to Pictures/Steady (DNG copy failed)"
                            else -> "Saving the RAW+JPEG files failed"
                        }
                    } catch (e: Exception) {
                        message = "RAW+JPEG save failed: ${e.message}"
                    } finally {
                        fileA.delete()
                        fileB.delete()
                    }
                    handler.post { finished(message) }
                }.start()
            }

            override fun onError(exception: ImageCaptureException) {
                if (!done.compareAndSet(false, true)) return
                fileA.delete()
                fileB.delete()
                finished("RAW+JPEG capture failed: ${exception.message}")
            }
        })
    }
}

// Ring-buffers Camera2 TotalCaptureResult metadata only while a RAW STACK burst is running,
// letting DngCreator write OEM-calibrated DNG tags around our C++-stacked 16-bit Bayer pixels.
class RawResultCache {
    private val active = AtomicBoolean(false)
    private val lock = Any()
    // 192 entries keep frame 0 metadata alive across 2x380ms HDR EV settle pauses.
    private val entries = ArrayDeque<Pair<Long, TotalCaptureResult>>(192)

    val callback = object : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureCompleted(
            session: CameraCaptureSession,
            request: CaptureRequest,
            result: TotalCaptureResult,
        ) {
            if (!active.get()) return
            val ts = result.get(CaptureResult.SENSOR_TIMESTAMP) ?: return
            synchronized(lock) {
                if (entries.size >= 192) entries.removeFirst()
                entries.addLast(ts to result)
            }
        }
    }

    fun start() {
        synchronized(lock) { entries.clear() }
        active.set(true)
    }

    fun hasTimestamp(targetTs: Long): Boolean = synchronized(lock) {
        entries.any { it.first == targetTs }
    }

    fun stopAndSnapshot(): List<Pair<Long, TotalCaptureResult>> {
        active.set(false)
        synchronized(lock) {
            val copy = entries.toList()
            entries.clear()
            return copy
        }
    }

    fun clear() {
        active.set(false)
        synchronized(lock) { entries.clear() }
    }
}

// Streams a tightly packed 16-bit RAW_SENSOR plane to disk, stripping rowStride padding if present.
internal fun writeRawPlane(plane: ImageProxy.PlaneProxy, w: Int, h: Int, dst: File) {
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

// Finds the exact Camera2 TotalCaptureResult for targetTs, falling back to the nearest WB-populated result.
internal fun matchCaptureResult(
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

// Writes a packed 16-bit Bayer .raw file into DngCreator via memory-map (with direct ByteBuffer fallback).
internal fun writeDngFromRawFile(
    characteristics: CameraCharacteristics,
    result: TotalCaptureResult,
    rotationDegrees: Int,
    rawFile: File,
    w: Int,
    h: Int,
    out: OutputStream,
) {
    val rawBytes = w.toLong() * h.toLong() * 2L
    DngCreator(characteristics, result).use { dng ->
        dng.setOrientation(exifOrientation(rotationDegrees))
        RandomAccessFile(rawFile, "r").use { raf ->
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
            dng.writeByteBuffer(out, Size(w, h), rawBuf, 0L)
        }
    }
}

// Captures 4 uncompressed RAW_SENSOR frames in memory, streams tightly packed 16-bit Bayer planes to cacheDir,
// stacks them natively in C++17 + NEON with Bayer-locked shifts, and exports a single OEM-calibrated DNG via DngCreator.
class RawStackShooter(
    private val context: Context,
    private val capture: ImageCapture,
    private val characteristics: CameraCharacteristics,
    private val rawResults: RawResultCache,
    private val handler: Handler,
    private val say: (String) -> Unit,
    private val finished: (String) -> Unit,
) {
    private val count = 4
    private val files = ArrayList<File>()
    private val timestamps = LongArray(count)
    private val rotations = IntArray(count)
    private val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
    private val ioExecutor = Executors.newSingleThreadExecutor()
    private var captureStartMs = 0L
    private var frameW = 0
    private var frameH = 0

    fun start() {
        say("Steadying…")
        rawResults.start()
        waitUntilSteady(context, handler) {
            captureStartMs = System.currentTimeMillis()
            shoot(0)
        }
    }

    private fun shoot(i: Int) {
        if (i == count) {
            val capMs = System.currentTimeMillis() - captureStartMs
            ioExecutor.shutdown()
            stackAndSave(capMs)
            return
        }
        say("Hold still… RAW ${i + 1} of $count")
        val file = File(context.cacheDir, "rawstack_${stamp}_$i.raw")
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
                    err = "RAW read failed: ${e.message}"
                } finally {
                    image.close()
                }
                handler.post {
                    if (err != null) {
                        abort(err)
                    } else {
                        shoot(i + 1)
                    }
                }
            }

            override fun onError(exception: ImageCaptureException) {
                handler.post { abort("RAW stack shot ${i + 1} failed: ${exception.message}") }
            }
        })
    }

    private fun abort(msg: String) {
        rawResults.clear()
        ioExecutor.shutdown()
        cleanUp()
        finished(msg)
    }

    private fun cleanUp() {
        for (f in files) f.delete()
    }

    private fun stackAndSave(captureMs: Long) {
        say("Stacking $count 16-bit RAW frames…")
        Thread {
            var message: String
            val stackedRaw = File(context.cacheDir, "rawstack_${stamp}_stacked.raw")
            try {
                // Allow a brief grace window if the last frame's Camera2 CaptureResult arrives right after ImageProxy.
                val lastTs = timestamps[count - 1]
                if (lastTs != 0L && !rawResults.hasTimestamp(lastTs)) {
                    runCatching { Thread.sleep(40L) }
                }
                val capturedResults = rawResults.stopAndSnapshot()

                val cfa = characteristics.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT) ?: -1
                val blkPattern = characteristics.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN)
                val blk = if (blkPattern != null) {
                    val vals = IntArray(4)
                    blkPattern.copyTo(vals, 0)
                    vals.average().toFloat()
                } else -1f
                val wht = characteristics.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL) ?: 0

                val res = NativeCore.stackRawFiles(
                    files.map { it.absolutePath }.toTypedArray(),
                    stackedRaw.absolutePath,
                    frameW,
                    frameH,
                    cfa,
                    blk,
                    wht,
                )
                if (!res.ok) {
                    message = "RAW stack failed: ${res.error}"
                } else {
                    val (matchedResult, tsDiffMs) = matchCaptureResult(capturedResults, timestamps[res.refIdx])
                    if (matchedResult == null) {
                        message = "RAW stack failed: no Camera2 CaptureResult metadata captured"
                    } else {
                        handler.post { say("Saving 16-bit DNG…") }
                        val tDng0 = System.currentTimeMillis()
                        val name = "STEADY_RAWSTACK_$stamp.dng"
                        val writtenBytes = saveStreamToPictures(context, name, "image/x-adobe-dng") { out ->
                            writeDngFromRawFile(
                                characteristics, matchedResult, rotations[res.refIdx],
                                stackedRaw, frameW, frameH, out,
                            )
                        }
                        val dngMs = System.currentTimeMillis() - tDng0
                        val totalS = (System.currentTimeMillis() - captureStartMs) / 1000.0
                        message = if (writtenBytes > 0L) {
                            val mb = writtenBytes / (1024.0 * 1024.0)
                            "Saved $name to Pictures/Steady\n${frameW}x$frameH, $count-frame 16-bit RAW stack (%.1f MB DNG) in %.1f s\nProfile(rawstack): cap=${captureMs}ms ${res.profile} dng=${dngMs}ms(direct) tsDiff=${tsDiffMs}ms"
                                .format(mb, totalS)
                        } else {
                            "Saving the stacked DNG failed"
                        }
                    }
                }
            } catch (e: OutOfMemoryError) {
                message = "RAW stack ran out of memory on this phone"
            } catch (e: Exception) {
                message = "RAW stack failed: ${e.message}"
            } finally {
                rawResults.clear()
                cleanUp()
                stackedRaw.delete()
            }
            handler.post { finished(message) }
        }.start()
    }
}
