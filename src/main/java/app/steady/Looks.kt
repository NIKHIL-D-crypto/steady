package app.steady

import android.graphics.Color
import androidx.annotation.OptIn
import androidx.media3.common.util.UnstableApi
import androidx.media3.effect.SingleColorLut

// Colour looks for imported videos. Each one is made as a colour cube (a LUT) that the GPU applies to every frame,
// the same form a .cube file from the web has, so loading such files can be added later.
enum class Look(val label: String) {
    NONE("NONE"), WARM("WARM"), COOL("COOL"), FILM("FILM"), MONO("B&W"), VIVID("VIVID");

    fun next() = entries[(ordinal + 1) % entries.size]

    @OptIn(UnstableApi::class)
    fun lut(): SingleColorLut? {
        if (this == NONE) return null
        val n = 33
        val cube = Array(n) { r ->
            Array(n) { g ->
                IntArray(n) { b ->
                    val c = grade(r / (n - 1f), g / (n - 1f), b / (n - 1f))
                    Color.rgb(to255(c[0]), to255(c[1]), to255(c[2]))
                }
            }
        }
        return SingleColorLut.createFromCube(cube)
    }

    private fun to255(v: Float) = (v.coerceIn(0f, 1f) * 255f + 0.5f).toInt()

    // Gentle S-curve: k = 0 leaves x alone, 1 is a full smoothstep.
    private fun curve(x: Float, k: Float): Float {
        val c = x.coerceIn(0f, 1f)
        return c + (c * c * (3f - 2f * c) - c) * k
    }

    private fun grade(r: Float, g: Float, b: Float): FloatArray {
        val l = 0.2126f * r + 0.7152f * g + 0.0722f * b
        return when (this) {
            NONE -> floatArrayOf(r, g, b)
            WARM -> floatArrayOf(r * 1.06f + 0.01f, g * 1.01f, b * 0.91f)
            COOL -> floatArrayOf(r * 0.93f, g, b * 1.07f + 0.01f)
            FILM -> { // lifted blacks, softer whites, warm highlights, cool shadows
                val t = (l - 0.5f) * 0.06f
                floatArrayOf(
                    curve(r, 0.35f) * 0.93f + 0.045f + t,
                    curve(g, 0.35f) * 0.93f + 0.045f,
                    curve(b, 0.35f) * 0.93f + 0.050f - t,
                )
            }
            MONO -> {
                val v = curve(l, 0.4f)
                floatArrayOf(v, v, v)
            }
            VIVID -> floatArrayOf(
                curve(l + (r - l) * 1.3f, 0.25f), curve(l + (g - l) * 1.3f, 0.25f), curve(l + (b - l) * 1.3f, 0.25f)
            )
        }
    }
}
