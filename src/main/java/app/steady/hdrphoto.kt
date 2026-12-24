package app.steady

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Handler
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
