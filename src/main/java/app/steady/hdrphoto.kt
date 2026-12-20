package app.steady

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.BitmapRegionDecoder
import android.graphics.Rect
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.media.ExifInterface
import android.os.Handler
import android.provider.MediaStore
import androidx.camera.core.Camera
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executor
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
    val copied = resolver.openOutputStream(uri)?.use { out -> file.inputStream().use { it.copyTo(out) } } != null
    if (!copied) {
        resolver.delete(uri, null, null)
        return false
    }
    values.clear()
    values.put(MediaStore.Images.Media.IS_PENDING, 0)
    resolver.update(uri, values, null, null)
    return true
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
                val error = HdrMerge(sources, BitmapSink(bitmap)) { percent ->
                    if (percent / 5 != last) {
                        last = percent / 5
                        handler.post { say("Merging… $percent%") }
                    }
                }.run()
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
                    message = if (ok) "Saved $name to Pictures/Steady\n${w}x$h, ${steps.size} shots (%+.1f / %+.1f EV), merged in $seconds s".format(down, up)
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
                val error = BurstMerge(sources, BitmapSink(bitmap)) { percent ->
                    if (percent / 5 != last) {
                        last = percent / 5
                        handler.post { say("Stacking… $percent%") }
                    }
                }.run()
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
                    message = if (ok) "Saved $name to Pictures/Steady\n${w}x$h, $count-frame stack in $seconds s"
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

// Captures an unprocessed RAW (DNG) image directly via CameraX and copies it into Pictures/Steady.
class RawShooter(
    private val context: Context,
    private val capture: ImageCapture,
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
                        val name = "STEADY_RAW_$stamp.dng"
                        val ok = saveToPictures(context, file, name, "image/x-adobe-dng")
                        message = if (ok) "Saved $name to Pictures/Steady\n%.1f MB DNG (open in Lightroom/Snapseed)".format(mb)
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
                val error = SuperResMerge(sources, BitmapSink(bitmap)) { percent ->
                    if (percent / 5 != last) {
                        last = percent / 5
                        handler.post { say("Sharpening… $percent%") }
                    }
                }.run()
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
                    message = if (ok) "Saved $name to Pictures/Steady\n${w}x$h, %.1fx teleport ($count frames) in $seconds s".format(zoom)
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

// Keeps the camera's own record of orientation and time, so the gallery shows the photo the right way up.
internal fun copyExif(from: File, to: File) {
    val src = ExifInterface(from.absolutePath)
    val dst = ExifInterface(to.absolutePath)
    for (tag in listOf(ExifInterface.TAG_ORIENTATION, ExifInterface.TAG_DATETIME, ExifInterface.TAG_DATETIME_ORIGINAL, ExifInterface.TAG_MAKE, ExifInterface.TAG_MODEL)) {
        src.getAttribute(tag)?.let { dst.setAttribute(tag, it) }
    }
    dst.saveAttributes()
}