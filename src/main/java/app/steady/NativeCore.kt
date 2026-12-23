package app.steady

import android.os.Build

// Bridge to libsteady_native.so (pure C++17 + ARM NEON) with safe Kotlin fallback.
object NativeCore {
    val available: Boolean
    private val loadError: String?

    init {
        var ok = false
        var err: String? = null
        try {
            System.loadLibrary("steady_native")
            ok = true
        } catch (t: Throwable) {
            err = t.message ?: t.javaClass.simpleName
        }
        available = ok
        loadError = err
    }

    private external fun nativeInfo(): String
    private external fun nativeArgbToGrey(argb: IntArray, out: ByteArray, outOffset: Int, count: Int)

    fun argbToGrey(argb: IntArray, out: ByteArray, outOffset: Int, count: Int = argb.size): Boolean {
        if (!available || count <= 0 || count > argb.size || outOffset < 0 || outOffset > out.size - count) {
            return false
        }
        return runCatching {
            nativeArgbToGrey(argb, out, outOffset, count)
            true
        }.getOrDefault(false)
    }

    // Exercises 2 full 8-pixel NEON lanes plus a 1-pixel scalar tail against Kotlin luma math.
    private fun selfCheck(): Boolean {
        val sample = IntArray(17) { i ->
            when (i) {
                0 -> 0xFF000000.toInt()
                1 -> 0xFFFFFFFF.toInt()
                2 -> 0xFFFF0000.toInt()
                3 -> 0xFF00FF00.toInt()
                4 -> 0xFF0000FF.toInt()
                else -> (0xFF shl 24) or (((i * 37) and 255) shl 16) or (((i * 73) and 255) shl 8) or ((i * 19) and 255)
            }
        }
        val nativeOut = ByteArray(sample.size)
        if (!argbToGrey(sample, nativeOut, 0, sample.size)) return false
        for (i in sample.indices) {
            val c = sample[i]
            val expected = ((((c ushr 16) and 255) * 54 + ((c ushr 8) and 255) * 183 + (c and 255) * 19) ushr 8).toByte()
            if (nativeOut[i] != expected) return false
        }
        return true
    }

    fun report(): String {
        val abis = Build.SUPPORTED_ABIS.joinToString(",")
        if (!available) return "Native: fallback ($loadError) | ABIs=[$abis]"
        val info = runCatching { nativeInfo() }.getOrElse { "err:${it.message}" }
        val check = if (selfCheck()) "ok" else "mismatch"
        return "Native: OK ($info, check=$check) | ABIs=[$abis]"
    }
}
