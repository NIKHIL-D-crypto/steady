package app.steady

import android.content.Context
import android.opengl.GLES20
import androidx.annotation.OptIn
import androidx.media3.common.VideoFrameProcessingException
import androidx.media3.common.util.GlProgram
import androidx.media3.common.util.GlUtil
import androidx.media3.common.util.Size
import androidx.media3.common.util.UnstableApi
import androidx.media3.effect.BaseGlShaderProgram
import androidx.media3.effect.GlEffect
import androidx.media3.effect.GlShaderProgram

// How much to clean up an imported video. denoise: how far a brightness difference still counts as noise (0-1);
// sharpen: strength of the edge boost; core: edge detail smaller than this share of the noise level is not boosted,
// so leftover noise is not sharpened; contrast: 0 = unchanged; saturation: 1 = unchanged.
// Numbers picked on a synthetic noisy picture (flat areas, a sharp edge, fine texture), not yet on real footage.
enum class Enhance(
    val label: String, val denoise: Float, val sharpen: Float, val core: Float,
    val contrast: Float, val saturation: Float,
) {
    OFF("OFF", 0f, 0f, 0f, 0f, 1f),
    LIGHT("LIGHT", 0.35f, 0.7f, 0.3f, 0.04f, 1.05f),
    STRONG("STRONG", 0.6f, 0.8f, 0.5f, 0.08f, 1.10f);

    fun next() = entries[(ordinal + 1) % entries.size]
}

// Media3 video effect: denoise, sharpen, contrast and colour in one pass on the GPU.
// shortcut: spatial only (each frame alone). Averaging over neighbouring frames would clean noise better; later.
@OptIn(UnstableApi::class)
class EnhanceEffect(private val level: Enhance) : GlEffect {
    override fun toGlShaderProgram(context: Context, useHdr: Boolean): GlShaderProgram {
        if (useHdr) throw VideoFrameProcessingException("Enhancement does not support HDR video yet")
        return EnhanceShader(level)
    }

    override fun isNoOp(inputWidth: Int, inputHeight: Int) = level == Enhance.OFF
}

private const val VERTEX = """
attribute vec4 aFramePosition;
varying vec2 vTexCoords;
void main() {
  gl_Position = aFramePosition;
  vTexCoords = aFramePosition.xy * 0.5 + 0.5;
}
"""

// 5x5 edge-preserving smoothing (a neighbour counts less the more its brightness differs from the centre's), then an
// unsharp mask against the 3x3 average with the small differences removed, then contrast and saturation.
private const val FRAGMENT = """
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
uniform sampler2D uTexSampler;
uniform vec2 uTexel;
uniform float uDenoise;
uniform float uSharpen;
uniform float uCore;
uniform float uContrast;
uniform float uSaturation;
varying vec2 vTexCoords;

float luma(vec3 c) {
  return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

void main() {
  vec3 centre = texture2D(uTexSampler, vTexCoords).rgb;
  float lc = luma(centre);
  float sigma = 0.015 + 0.085 * uDenoise;
  float inv = 0.5 / (sigma * sigma);
  vec3 sum = vec3(0.0);
  vec3 ring = vec3(0.0);
  float weights = 0.0;
  for (int j = -2; j <= 2; j++) {
    for (int i = -2; i <= 2; i++) {
      vec3 c = texture2D(uTexSampler, vTexCoords + vec2(float(i), float(j)) * uTexel).rgb;
      float d = luma(c) - lc;
      float w = exp(-float(i * i + j * j) * 0.25 - d * d * inv);
      sum += c * w;
      weights += w;
      if (i >= -1 && i <= 1 && j >= -1 && j <= 1) {
        ring += c;
      }
    }
  }
  vec3 base = mix(centre, sum / weights, min(1.0, uDenoise * 2.0));
  vec3 detail = base - ring / 9.0;
  detail = sign(detail) * max(abs(detail) - uCore * sigma, 0.0);
  vec3 c = base + clamp(detail, -0.08, 0.08) * uSharpen;
  c = (c - 0.5) * (1.0 + uContrast) + 0.5;
  float l = luma(c);
  c = mix(vec3(l), c, uSaturation);
  gl_FragColor = vec4(clamp(c, 0.0, 1.0), 1.0);
}
"""

@OptIn(UnstableApi::class)
private class EnhanceShader(private val level: Enhance) :
    BaseGlShaderProgram(/* useHighPrecisionColorComponents= */ false, /* texturePoolCapacity= */ 1) {
    private val program: GlProgram = try {
        GlProgram(VERTEX, FRAGMENT)
    } catch (e: GlUtil.GlException) {
        throw VideoFrameProcessingException(e)
    }

    init {
        program.setBufferAttribute(
            "aFramePosition", GlUtil.getNormalizedCoordinateBounds(), GlUtil.HOMOGENEOUS_COORDINATE_VECTOR_SIZE
        )
        program.setFloatUniform("uDenoise", level.denoise)
        program.setFloatUniform("uSharpen", level.sharpen)
        program.setFloatUniform("uCore", level.core)
        program.setFloatUniform("uContrast", level.contrast)
        program.setFloatUniform("uSaturation", level.saturation)
    }

    override fun configure(inputWidth: Int, inputHeight: Int): Size {
        program.setFloatsUniform("uTexel", floatArrayOf(1f / inputWidth, 1f / inputHeight))
        return Size(inputWidth, inputHeight)
    }

    override fun drawFrame(inputTexId: Int, presentationTimeUs: Long) {
        try {
            program.use()
            program.setSamplerTexIdUniform("uTexSampler", inputTexId, /* texUnitIndex= */ 0)
            program.bindAttributesAndUniforms()
            GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, /* first= */ 0, /* count= */ 4)
        } catch (e: GlUtil.GlException) {
            throw VideoFrameProcessingException(e, presentationTimeUs)
        }
    }

    override fun release() {
        super.release()
        try {
            program.delete()
        } catch (e: GlUtil.GlException) {
            throw VideoFrameProcessingException(e)
        }
    }
}
