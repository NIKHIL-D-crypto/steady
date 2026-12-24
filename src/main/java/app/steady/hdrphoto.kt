package app.steady

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.BitmapRegionDecoder
import android.graphics.ImageFormat
import android.graphics.Rect
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.DngCreator
import android.hardware.camera2.TotalCaptureResult
import android.media.ExifInterface
import android.os.Handler
import android.provider.MediaStore
import android.util.Size
import androidx.camera.core.Camera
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
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

// What the shutter does.
enum class Shot(val label: String) {
    VIDEO("VIDEO"), DETAIL("DETAIL"), TELEPORT("TELEPORT"), HDR("HDR"), PORTRAIT("PORTRAIT"), RAW("RAW");

    fun next() = entries[(ordinal + 1) % entries.size]
}

// A JPEG file read a few rows at a time, so the merge never holds a whole 12-megapixel picture.
@Suppress("DEPRECATION")
class JpegSource(path: String) : PhotoSource {
    private val decoder = BitmapRegionDecoder.newInstance(path, false) ?: throw IllegalStateException("Cannot open $path")
    override val width = decoder.width
    override val height = decoder.height

    override fun rows(y0: Int, y1: Int): IntArray {
        val options = BitmapFactory.Options().apply { inPreferredConfig = Bitmap.Config.ARGB_8888 }
        val bmp = decoder.decodeRegion(Rect(0, y0, width, y1), options) ?: throw IllegalStateException("Cannot read rows")
        val px = IntArray(width * (y1 - y0))
        bmp.getPixels(px, 0, width, 0, 0, width, y1 - y0)
        bmp.recycle()
        return px
    }

    fun close() = decoder.recycle()
}

class BitmapSink(private val bitmap: Bitmap) : PhotoSink {
    override fun put(y0: Int, rows: IntArray) {
        val w = bitmap.width
        synchronized(bitmap) { bitmap.setPixels(rows, 0, w, 0, y0, w, rows.size / w) }
    }
}

// Copies a finished photo into Pictures/Steady. Blocks while copying: call off the main thread.
fun saveToPictures(context: Context, file: File, name: String, mime: String = "image/jpeg"): Boolean {
    val values = ContentValues().apply {
        put(MediaStore.Images.Media.DISPLAY_NAME, name)
        put(MediaStore.Images.Media.MIME_TYPE, mime)
        put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/Steady")
        put(MediaStore.Images.Media.IS_PENDING, 1)
    }
    val resolver = context.contentResolver
    val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values) ?: return false
    val copied = try {
        resolver.openOutputStream(uri)?.use { out -> file.inputStream().use { it.copyTo(out) } } != null
    } catch (_: Exception) {
        false
    }
    if (!copied) {
        runCatching { resolver.delete(uri, null, null) }
        return false
    }
    values.clear()
    values.put(MediaStore.Images.Media.IS_PENDING, 0)
    resolver.update(uri, values, null, null)
    return true
}

private class CountingOutputStream(private val delegate: OutputStream) : OutputStream() {
    var bytesWritten: Long = 0L
        private set

    override fun write(b: Int) {
        delegate.write(b)
        bytesWritten++
    }

    override fun write(b: ByteArray, off: Int, len: Int) {
        delegate.write(b, off, len)
        bytesWritten += len
    }

    override fun flush() = delegate.flush()

    override fun close() = delegate.close()
}

// Streams output directly into Pictures/Steady via a 256 KB buffered MediaStore stream,
// avoiding a temporary cache file and second full-file copy on eMMC storage.
internal fun saveStreamToPictures(
    context: Context,
    name: String,
    mime: String,
    writer: (OutputStream) -> Unit,
): Long {
    val values = ContentValues().apply {
        put(MediaStore.Images.Media.DISPLAY_NAME, name)
        put(MediaStore.Images.Media.MIME_TYPE, mime)
        put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/Steady")
        put(MediaStore.Images.Media.IS_PENDING, 1)
    }
    val resolver = context.contentResolver
    val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values) ?: return -1L
    try {
        val rawOut = resolver.openOutputStream(uri)
            ?: throw IllegalStateException("Cannot open MediaStore output stream")
        var written = 0L
        CountingOutputStream(BufferedOutputStream(rawOut, 262_144)).use { out ->
            writer(out)
            out.flush()
            written = out.bytesWritten
        }
        if (written <= 0L) {
            runCatching { resolver.delete(uri, null, null) }
            return -1L
        }
        values.clear()
        values.put(MediaStore.Images.Media.IS_PENDING, 0)
        resolver.update(uri, values, null, null)
        return written
    } catch (t: Throwable) {
        runCatching { resolver.delete(uri, null, null) }
        throw t
    }
}

// Takes the bracket (normal, darker, brighter), then merges and saves it.
// say: progress text; finished: the final message. Both are called on the main thread.
class HdrShooter(
    private val context: Context,
    private val camera: Camera,
    private val capture: ImageCapture,
    private val handler: Handler,
    private val mainExecutor: Executor,
    private val say: (String) -> Unit,
    private val finished: (String) -> Unit,
) {
    private var base = 0
    private var steps = listOf<Int>()
    private var stepEv = 0f
    private val files = ArrayList<File>()
    private val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())

    fun start() {
        val ev = camera.cameraInfo.exposureState
        if (!ev.isExposureCompensationSupported) {
            finished("HDR needs exposure compensation, which this camera does not offer")
            return
        }
        stepEv = ev.exposureCompensationStep.toFloat()
        if (stepEv <= 0f) {
            finished("Exposure steps unknown, so HDR cannot be set up")
            return
        }
        base = ev.exposureCompensationIndex
        val span = (2f / stepEv).roundToInt() // two stops either side, as far as the phone allows
        steps = listOf(base, max(ev.exposureCompensationRange.lower, base - span), min(ev.exposureCompensationRange.upper, base + span)).distinct()
        if (steps.size < 2) {
            finished("This phone's exposure range is too small for HDR")
            return
        }
        say("Steadying…")
        waitUntilSteady(context, handler) { shoot(0) }
    }

    private fun shoot(i: Int) {
        if (i == steps.size) {
            camera.cameraControl.setExposureCompensationIndex(base)
            merge()
            return
        }
        say("Hold still… shot ${i + 1} of ${steps.size}")
        camera.cameraControl.setExposureCompensationIndex(steps[i])
        // The camera needs a moment to settle on the new brightness; the first shot changes nothing.
        handler.postDelayed({ take(i) }, if (i == 0) 60L else 380L)
    }

    private fun take(i: Int) {
        val file = File(context.cacheDir, "hdr_${stamp}_$i.jpg")
        files.add(file)
        val options = ImageCapture.OutputFileOptions.Builder(file).build()
        capture.takePicture(options, mainExecutor, object : ImageCapture.OnImageSavedCallback {
            override fun onImageSaved(output: ImageCapture.OutputFileResults) = shoot(i + 1)

            override fun onError(exception: ImageCaptureException) {
                camera.cameraControl.setExposureCompensationIndex(base)
                cleanUp()
                finished("Shot ${i + 1} failed: ${exception.message}")
            }
        })
    }

    private fun cleanUp() {
        for (f in files) f.delete()
    }

    private fun merge() {
        say("Merging… 0%")
        val started = System.currentTimeMillis()
        Thread {
            var message: String
            val result = File(context.cacheDir, "hdr_${stamp}_merged.jpg")
            try {
                val sources = files.map { JpegSource(it.absolutePath) }
                val w = sources[0].width
                val h = sources[0].height
                val bitmap = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
                var last = -1
                val merger = HdrMerge(sources, BitmapSink(bitmap)) { percent ->
                    if (percent / 5 != last) {
                        last = percent / 5
                        handler.post { say("Merging… $percent%") }
                    }
                }
                val error = merger.run()
                sources.forEach { it.close() }
                if (error != null) {
                    message = "HDR merge failed: $error"
                } else {
                    FileOutputStream(result).use { bitmap.compress(Bitmap.CompressFormat.JPEG, 97, it) }
                    bitmap.recycle()
                    copyExif(files[0], result)
                    val name = "STEADY_HDR_$stamp.jpg"
                    val ok = saveToPictures(context, result, name)
                    val seconds = (System.currentTimeMillis() - started) / 1000
                    val down = (steps[1] - base) * stepEv
                    val up = (steps.getOrElse(2) { base } - base) * stepEv
                    message = if (ok) "Saved $name to Pictures/Steady\n${w}x$h, ${steps.size} shots (%+.1f / %+.1f EV), merged in $seconds s\n${merger.timing}".format(down, up)
                    else "Saving the HDR photo failed"
                }
            } catch (e: OutOfMemoryError) {
                message = "HDR merge ran out of memory on this phone"
            } catch (e: Exception) {
                message = "HDR merge failed: ${e.message}"
            } finally {
                cleanUp()
                result.delete()
            }
            handler.post { finished(message) }
        }.start()
    }

}

// Takes a fast equal-exposure burst, aligns it, and stacks it to cut noise while keeping detail sharp.
class BurstShooter(
    private val context: Context,
    private val capture: ImageCapture,
    private val handler: Handler,
    private val mainExecutor: Executor,
    private val say: (String) -> Unit,
    private val finished: (String) -> Unit,
) {
    private val count = 4
    private val files = ArrayList<File>()
    private val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())

    fun start() {
        say("Steadying…")
        waitUntilSteady(context, handler) { shoot(0) }
    }

    private fun shoot(i: Int) {
        if (i == count) {
            merge()
            return
        }
        say("Hold still… burst ${i + 1} of $count")
        val file = File(context.cacheDir, "detail_${stamp}_$i.jpg")
        files.add(file)
        val options = ImageCapture.OutputFileOptions.Builder(file).build()
        capture.takePicture(options, mainExecutor, object : ImageCapture.OnImageSavedCallback {
            override fun onImageSaved(output: ImageCapture.OutputFileResults) = shoot(i + 1)

            override fun onError(exception: ImageCaptureException) {
                cleanUp()
                finished("Burst shot ${i + 1} failed: ${exception.message}")
            }
        })
    }

    private fun cleanUp() {
        for (f in files) f.delete()
    }

    private fun merge() {
        say("Stacking… 0%")
        val started = System.currentTimeMillis()
        Thread {
            var message: String
            val result = File(context.cacheDir, "detail_${stamp}_merged.jpg")
            val sources = ArrayList<JpegSource>()
            try {
                for (f in files) sources.add(JpegSource(f.absolutePath))
                val w = sources[0].width
                val h = sources[0].height
                val bitmap = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
                var last = -1
                val merger = BurstMerge(sources, BitmapSink(bitmap)) { percent ->
                    if (percent / 5 != last) {
                        last = percent / 5
                        handler.post { say("Stacking… $percent%") }
                    }
                }
                val error = merger.run()
                if (error != null) {
                    bitmap.recycle()
                    message = "Detail stack failed: $error"
                } else {
                    FileOutputStream(result).use { bitmap.compress(Bitmap.CompressFormat.JPEG, 97, it) }
                    bitmap.recycle()
                    copyExif(files[0], result)
                    val name = "STEADY_DETAIL_$stamp.jpg"
                    val ok = saveToPictures(context, result, name)
                    val seconds = (System.currentTimeMillis() - started) / 1000
                    message = if (ok) "Saved $name to Pictures/Steady\n${w}x$h, $count-frame stack in $seconds s\n${merger.timing}"
                    else "Saving the detail photo failed"
                }
            } catch (e: OutOfMemoryError) {
                message = "Detail stack ran out of memory on this phone"
            } catch (e: Exception) {
                message = "Detail stack failed: ${e.message}"
            } finally {
                sources.forEach { runCatching { it.close() } }
                cleanUp()
                result.delete()
            }
            handler.post { finished(message) }
        }.start()
    }
}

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

private fun exifOrientation(rotationDegrees: Int): Int = when (((rotationDegrees % 360) + 360) % 360) {
    90 -> ExifInterface.ORIENTATION_ROTATE_90
    180 -> ExifInterface.ORIENTATION_ROTATE_180
    270 -> ExifInterface.ORIENTATION_ROTATE_270
    else -> ExifInterface.ORIENTATION_NORMAL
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
                        val rawBytes = frameW.toLong() * frameH.toLong() * 2L
                        val name = "STEADY_RAWSTACK_$stamp.dng"
                        val writtenBytes = saveStreamToPictures(context, name, "image/x-adobe-dng") { out ->
                            DngCreator(characteristics, matchedResult).use { dng ->
                                dng.setOrientation(exifOrientation(rotations[res.refIdx]))
                                RandomAccessFile(stackedRaw, "r").use { raf ->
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
                                    dng.writeByteBuffer(out, Size(frameW, frameH), rawBuf, 0L)
                                }
                            }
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

// Captures a single hardware-processed JPEG (Ultra HDR or OEM CameraX Extension) without re-encoding,
// preserving Ultra HDR gain maps and OEM metadata intact.
class SinglePhotoShooter(
    private val context: Context,
    private val capture: ImageCapture,
    private val modeTag: String,
    private val modeLabel: String,
    private val handler: Handler,
    private val mainExecutor: Executor,
    private val say: (String) -> Unit,
    private val finished: (String) -> Unit,
) {
    private val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())

    fun start() {
        say("Steadying…")
        waitUntilSteady(context, handler) { captureNow() }
    }

    private fun captureNow() {
        say("Capturing $modeLabel…")
        val started = System.currentTimeMillis()
        val file = File(context.cacheDir, "${modeTag.lowercase(Locale.US)}_$stamp.jpg")
        val options = ImageCapture.OutputFileOptions.Builder(file).build()
        capture.takePicture(options, mainExecutor, object : ImageCapture.OnImageSavedCallback {
            override fun onCaptureProcessProgressed(progress: Int) {
                say("Processing $modeLabel… $progress%")
            }

            override fun onImageSaved(output: ImageCapture.OutputFileResults) {
                say("Saving $modeLabel…")
                Thread {
                    var message: String
                    try {
                        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
                        BitmapFactory.decodeFile(file.absolutePath, bounds)
                        val mb = file.length() / (1024.0 * 1024.0)
                        val name = "STEADY_${modeTag}_$stamp.jpg"
                        val ok = saveToPictures(context, file, name, "image/jpeg")
                        val secs = (System.currentTimeMillis() - started) / 1000.0
                        message = if (ok) {
                            "Saved $name to Pictures/Steady\n${bounds.outWidth}x${bounds.outHeight} ($modeLabel, %.1f MB) in %.1f s".format(mb, secs)
                        } else {
                            "Saving the $modeLabel photo failed"
                        }
                    } catch (e: Exception) {
                        message = "$modeLabel save failed: ${e.message}"
                    } finally {
                        file.delete()
                    }
                    handler.post { finished(message) }
                }.start()
            }

            override fun onError(exception: ImageCaptureException) {
                file.delete()
                finished("$modeLabel capture failed: ${exception.message}")
            }
        })
    }
}


// Captures 6 full-resolution frames directly at the active zoom (preserving in-sensor 2x crop),
// then runs SuperResMerge to strip zoomed noise and sharpen real edge detail.
class TeleportShooter(
    private val context: Context,
    private val capture: ImageCapture,
    private val zoom: Float,
    private val handler: Handler,
    private val mainExecutor: Executor,
    private val say: (String) -> Unit,
    private val finished: (String) -> Unit,
) {
    private val count = 4
    private val files = ArrayList<File>()
    private val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())

    fun start() {
        say("Steadying…")
        waitUntilSteady(context, handler, 250L) { shoot(0) }
    }

    private fun shoot(i: Int) {
        if (i == count) {
            merge()
            return
        }
        say("Hold still… teleport ${i + 1} of $count")
        val file = File(context.cacheDir, "teleport_${stamp}_$i.jpg")
        files.add(file)
        val options = ImageCapture.OutputFileOptions.Builder(file).build()
        capture.takePicture(options, mainExecutor, object : ImageCapture.OnImageSavedCallback {
            override fun onImageSaved(output: ImageCapture.OutputFileResults) = shoot(i + 1)

            override fun onError(exception: ImageCaptureException) {
                cleanUp()
                finished("Teleport shot ${i + 1} failed: ${exception.message}")
            }
        })
    }

    private fun cleanUp() {
        for (f in files) f.delete()
    }

    private fun merge() {
        say("Sharpening… 0%")
        val started = System.currentTimeMillis()
        Thread {
            var message: String
            val result = File(context.cacheDir, "teleport_${stamp}_merged.jpg")
            val sources = ArrayList<JpegSource>()
            try {
                for (f in files) sources.add(JpegSource(f.absolutePath))
                val w = sources[0].width
                val h = sources[0].height
                val bitmap = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
                var last = -1
                val merger = SuperResMerge(sources, BitmapSink(bitmap)) { percent ->
                    if (percent / 5 != last) {
                        last = percent / 5
                        handler.post { say("Sharpening… $percent%") }
                    }
                }
                val error = merger.run()
                if (error != null) {
                    bitmap.recycle()
                    message = "Teleport zoom failed: $error"
                } else {
                    FileOutputStream(result).use { bitmap.compress(Bitmap.CompressFormat.JPEG, 97, it) }
                    bitmap.recycle()
                    copyExif(files[0], result)
                    val name = "STEADY_TELEPORT_$stamp.jpg"
                    val ok = saveToPictures(context, result, name)
                    val seconds = (System.currentTimeMillis() - started) / 1000
                    message = if (ok) "Saved $name to Pictures/Steady\n${w}x$h, %.1fx teleport ($count frames) in $seconds s\n${merger.timing}".format(zoom)
                    else "Saving the teleport photo failed"
                }
            } catch (e: OutOfMemoryError) {
                message = "Teleport merge ran out of memory on this phone"
            } catch (e: Exception) {
                message = "Teleport zoom failed: ${e.message}"
            } finally {
                sources.forEach { runCatching { it.close() } }
                cleanUp()
                result.delete()
            }
            handler.post { finished(message) }
        }.start()
    }
}

// Waits until finger-tap shake settles on the accelerometer (< 0.28 m/s^2 for 3 samples),
// or fires after maxWaitMs if the user is moving. Guarantees onReady runs exactly once on handler.
internal fun waitUntilSteady(context: Context, handler: Handler, maxWaitMs: Long = 450L, onReady: () -> Unit) {
    val sm = context.applicationContext.getSystemService(SensorManager::class.java)
    val accel = sm?.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
    if (sm == null || accel == null) {
        handler.postDelayed(onReady, 120L)
        return
    }
    var fired = false
    var hasPrev = false
    var px = 0f
    var py = 0f
    var pz = 0f
    var calm = 0
    lateinit var listener: SensorEventListener
    val finish = Runnable {
        if (fired) return@Runnable
        fired = true
        sm.unregisterListener(listener)
        onReady()
    }
    listener = object : SensorEventListener {
        override fun onSensorChanged(e: SensorEvent) {
            if (fired) return
            val x = e.values[0]
            val y = e.values[1]
            val z = e.values[2]
            if (!hasPrev) {
                px = x; py = y; pz = z; hasPrev = true
                return
            }
            val dx = x - px
            val dy = y - py
            val dz = z - pz
            px = x; py = y; pz = z
            if (dx * dx + dy * dy + dz * dz < 0.28f * 0.28f) {
                calm++
                if (calm >= 3) {
                    handler.removeCallbacks(finish)
                    finish.run()
                }
            } else {
                calm = 0
            }
        }
        override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}
    }
    sm.registerListener(listener, accel, SensorManager.SENSOR_DELAY_GAME, handler)
    handler.postDelayed(finish, maxWaitMs)
}

// Preserves camera orientation, timestamps, and exposure/lens metadata on merged outputs.
internal fun copyExif(from: File, to: File) {
    runCatching {
        val src = ExifInterface(from.absolutePath)
        val dst = ExifInterface(to.absolutePath)
        val tags = listOf(
            ExifInterface.TAG_ORIENTATION,
            ExifInterface.TAG_DATETIME,
            ExifInterface.TAG_DATETIME_ORIGINAL,
            ExifInterface.TAG_DATETIME_DIGITIZED,
            ExifInterface.TAG_SUBSEC_TIME,
            ExifInterface.TAG_SUBSEC_TIME_ORIGINAL,
            ExifInterface.TAG_MAKE,
            ExifInterface.TAG_MODEL,
            ExifInterface.TAG_EXPOSURE_TIME,
            ExifInterface.TAG_F_NUMBER,
            ExifInterface.TAG_ISO_SPEED_RATINGS,
            ExifInterface.TAG_EXPOSURE_BIAS_VALUE,
            ExifInterface.TAG_FOCAL_LENGTH,
            ExifInterface.TAG_FOCAL_LENGTH_IN_35MM_FILM,
            ExifInterface.TAG_WHITE_BALANCE,
            ExifInterface.TAG_FLASH,
            ExifInterface.TAG_METERING_MODE,
            ExifInterface.TAG_EXPOSURE_PROGRAM,
            ExifInterface.TAG_COLOR_SPACE,
            ExifInterface.TAG_DIGITAL_ZOOM_RATIO,
            ExifInterface.TAG_GPS_LATITUDE,
            ExifInterface.TAG_GPS_LATITUDE_REF,
            ExifInterface.TAG_GPS_LONGITUDE,
            ExifInterface.TAG_GPS_LONGITUDE_REF,
            ExifInterface.TAG_GPS_ALTITUDE,
            ExifInterface.TAG_GPS_ALTITUDE_REF,
            ExifInterface.TAG_GPS_TIMESTAMP,
            ExifInterface.TAG_GPS_DATESTAMP,
        )
        for (tag in tags) {
            src.getAttribute(tag)?.let { dst.setAttribute(tag, it) }
        }
        dst.saveAttributes()
    }
}