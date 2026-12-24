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
import java.io.BufferedOutputStream
import java.io.File
import java.io.OutputStream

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

internal fun exifOrientation(rotationDegrees: Int): Int = when (((rotationDegrees % 360) + 360) % 360) {
    90 -> ExifInterface.ORIENTATION_ROTATE_90
    180 -> ExifInterface.ORIENTATION_ROTATE_180
    270 -> ExifInterface.ORIENTATION_ROTATE_270
    else -> ExifInterface.ORIENTATION_NORMAL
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
