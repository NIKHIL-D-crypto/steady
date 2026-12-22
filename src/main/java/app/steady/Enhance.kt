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

// How much to clean up an imported video.
// denoise: how far a brightness difference still counts as noise in one frame (0-1).
// temporal: how much of the previous cleaned frame is mixed in where nothing moved (0-1).
// sharpen: strength of the edge boost; core: edge detail smaller than this share of the noise level is not boosted.
// contrast: 0 = unchanged; saturation: 1 = unchanged.
// Numbers picked on a synthetic noisy clip (flat areas, an edge, fine texture, a moving square, leftover shake),
// not yet on real footage.
enum class Enhance(
    val label: String, val denoise: Float, val temporal: Float, val sharpen: Float, val core: Float,
    val contrast: Float, val saturation: Float,
) {
    OFF("OFF", 0f, 0f, 0f, 0f, 0f, 1f),
    LIGHT("LIGHT", 0.3f, 0.45f, 0.7f, 0.3f, 0.04f, 1.05f),
    STRONG("STRONG", 0.4f, 0.7f, 0.8f, 0.5f, 0.08f, 1.10f);

    fun next() = entries[(ordinal + 1) % entries.size]
}

// Media3 video effect, on the GPU, two passes per frame:
// 1. clean: edge-preserving smoothing, then mixed with the previous cleaned frame wherever the two agree (no motion);
// 2. polish: sharpen, contrast, colour. Kept apart so the polish is never fed back into the next frame.
// shortcut: the frame is compared with the last one as it is, so a moving subject is simply not averaged (no ghost
// trail seen in tests), and a cut between scenes needs one frame to settle.
@OptIn(UnstableApi::class)
class EnhanceEffect(private val level: Enhance) : GlEffect {
    override fun toGlShaderProgram(context: Context, useHdr: Boolean): GlShaderProgram {
        // shortcut: HDR videos pass through un-enhanced until Enhance shaders handle PQ/HLG transfer functions.
        if (useHdr) return HdrPassthroughShader()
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

private const val CLEAN = """
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
uniform sampler2D uTexSampler;
uniform sampler2D uHistory;
uniform vec2 uTexel;
uniform float uDenoise;
uniform float uTemporal;
uniform float uHasHistory;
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
  vec3 oldRing = vec3(0.0);
  float weights = 0.0;
  for (int j = -2; j <= 2; j++) {
    for (int i = -2; i <= 2; i++) {
      vec2 at = vTexCoords + vec2(float(i), float(j)) * uTexel;
      vec3 c = texture2D(uTexSampler, at).rgb;
      float d = luma(c) - lc;
      float w = exp(-float(i * i + j * j) * 0.25 - d * d * inv);
      sum += c * w;
      weights += w;
      if (i >= -1 && i <= 1 && j >= -1 && j <= 1) {
        ring += c;
        oldRing += texture2D(uHistory, at).rgb;
      }
    }
  }
  vec3 base = mix(centre, sum / weights, min(1.0, uDenoise * 2.0));
  float moved = luma(ring) - luma(oldRing);
  moved = moved / 9.0;
  float keep = uHasHistory * uTemporal * exp(-moved * moved * 555.0);
  gl_FragColor = vec4(mix(base, texture2D(uHistory, vTexCoords).rgb, keep), 1.0);
}
"""

private const val POLISH = """
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
uniform sampler2D uTexSampler;
uniform vec2 uTexel;
uniform float uSharpen;
uniform float uCoreLevel;
uniform float uContrast;
uniform float uSaturation;
varying vec2 vTexCoords;

float luma(vec3 c) {
  return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

void main() {
  vec3 centre = texture2D(uTexSampler, vTexCoords).rgb;
  vec3 ring = vec3(0.0);
  for (int j = -1; j <= 1; j++) {
    for (int i = -1; i <= 1; i++) {
      ring += texture2D(uTexSampler, vTexCoords + vec2(float(i), float(j)) * uTexel).rgb;
    }
  }
  vec3 detail = centre - ring / 9.0;
  detail = sign(detail) * max(abs(detail) - uCoreLevel, 0.0);
  vec3 c = centre + clamp(detail, -0.08, 0.08) * uSharpen;
  c = (c - 0.5) * (1.0 + uContrast) + 0.5;
  float l = luma(c);
  c = mix(vec3(l), c, uSaturation);
  gl_FragColor = vec4(clamp(c, 0.0, 1.0), 1.0);
}
"""

private const val PASSTHROUGH = """
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
uniform sampler2D uTexSampler;
varying vec2 vTexCoords;
void main() {
  gl_FragColor = texture2D(uTexSampler, vTexCoords);
}
"""

@OptIn(UnstableApi::class)
private class HdrPassthroughShader :
    BaseGlShaderProgram(/* useHighPrecisionColorComponents= */ true, /* texturePoolCapacity= */ 1) {
    private val pass = build(PASSTHROUGH).apply {
        setBufferAttribute(
            "aFramePosition", GlUtil.getNormalizedCoordinateBounds(), GlUtil.HOMOGENEOUS_COORDINATE_VECTOR_SIZE
        )
    }

    override fun configure(inputWidth: Int, inputHeight: Int) = Size(inputWidth, inputHeight)

    override fun drawFrame(inputTexId: Int, presentationTimeUs: Long) {
        try {
            pass.use()
            pass.setSamplerTexIdUniform("uTexSampler", inputTexId, /* texUnitIndex= */ 0)
            pass.bindAttributesAndUniforms()
            GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, /* first= */ 0, /* count= */ 4)
        } catch (e: GlUtil.GlException) {
            throw VideoFrameProcessingException(e, presentationTimeUs)
        }
    }

    override fun release() {
        super.release()
        try {
            pass.delete()
        } catch (e: GlUtil.GlException) {
            throw VideoFrameProcessingException(e)
        }
    }
}

@OptIn(UnstableApi::class)
private fun build(fragment: String): GlProgram = try {
    GlProgram(VERTEX, fragment)
} catch (e: GlUtil.GlException) {
    throw VideoFrameProcessingException(e)
}

@OptIn(UnstableApi::class)
private class EnhanceShader(level: Enhance) :
    BaseGlShaderProgram(/* useHighPrecisionColorComponents= */ false, /* texturePoolCapacity= */ 1) {
    private val clean = build(CLEAN)
    private val polish = build(POLISH)

    // Two pictures of the cleaned frame: [0] is the last one, [1] is the one being made. Swapped after every frame.
    private val pictures = IntArray(2)
    private var fbo = 0
    private var width = 0
    private var height = 0
    private var hasHistory = false
    private var fboChecked = false
    private val savedFbo = IntArray(1)
    private val savedViewport = IntArray(4)

    init {
        for (p in listOf(clean, polish)) {
            p.setBufferAttribute(
                "aFramePosition", GlUtil.getNormalizedCoordinateBounds(), GlUtil.HOMOGENEOUS_COORDINATE_VECTOR_SIZE
            )
        }
        clean.setFloatUniform("uDenoise", level.denoise)
        clean.setFloatUniform("uTemporal", level.temporal)
        polish.setFloatUniform("uSharpen", level.sharpen)
        polish.setFloatUniform("uCoreLevel", level.core * (0.015f + 0.085f * level.denoise))
        polish.setFloatUniform("uContrast", level.contrast)
        polish.setFloatUniform("uSaturation", level.saturation)
    }

    override fun configure(inputWidth: Int, inputHeight: Int): Size {
        freeBuffers()
        width = inputWidth
        height = inputHeight
        val texel = floatArrayOf(1f / inputWidth, 1f / inputHeight)
        clean.setFloatsUniform("uTexel", texel)
        polish.setFloatsUniform("uTexel", texel)
        GLES20.glGenTextures(2, pictures, 0)
        for (id in pictures) {
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, id)
            GLES20.glTexImage2D(
                GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, inputWidth, inputHeight, 0,
                GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, null
            )
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
        }
        val ids = IntArray(1)
        GLES20.glGenFramebuffers(1, ids, 0)
        fbo = ids[0]
        hasHistory = false
        fboChecked = false
        return Size(inputWidth, inputHeight)
    }

    override fun drawFrame(inputTexId: Int, presentationTimeUs: Long) {
        try {
            // Media3 has already pointed the drawing at its own output; remember where, to go back for pass 2.
            GLES20.glGetIntegerv(GLES20.GL_FRAMEBUFFER_BINDING, savedFbo, 0)
            GLES20.glGetIntegerv(GLES20.GL_VIEWPORT, savedViewport, 0)
            val last = pictures[0]
            val next = pictures[1]

            // Pass 1: clean, into our own picture.
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fbo)
            GLES20.glFramebufferTexture2D(
                GLES20.GL_FRAMEBUFFER, GLES20.GL_COLOR_ATTACHMENT0, GLES20.GL_TEXTURE_2D, next, 0
            )
            if (!fboChecked) {
                if (GLES20.glCheckFramebufferStatus(GLES20.GL_FRAMEBUFFER) != GLES20.GL_FRAMEBUFFER_COMPLETE) {
                    throw VideoFrameProcessingException("Enhancement: this phone cannot draw to a second picture")
                }
                fboChecked = true
            }
            GLES20.glViewport(0, 0, width, height)
            clean.use()
            clean.setSamplerTexIdUniform("uTexSampler", inputTexId, /* texUnitIndex= */ 0)
            clean.setSamplerTexIdUniform("uHistory", last, /* texUnitIndex= */ 1)
            clean.setFloatUniform("uHasHistory", if (hasHistory) 1f else 0f)
            clean.bindAttributesAndUniforms()
            GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, /* first= */ 0, /* count= */ 4)

            // Pass 2: polish, into Media3's output.
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, savedFbo[0])
            GLES20.glViewport(savedViewport[0], savedViewport[1], savedViewport[2], savedViewport[3])
            polish.use()
            polish.setSamplerTexIdUniform("uTexSampler", next, /* texUnitIndex= */ 0)
            polish.bindAttributesAndUniforms()
            GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, /* first= */ 0, /* count= */ 4)
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0)

            pictures[0] = next
            pictures[1] = last
            hasHistory = true
        } catch (e: GlUtil.GlException) {
            throw VideoFrameProcessingException(e, presentationTimeUs)
        }
    }

    private fun freeBuffers() {
        if (fbo != 0) {
            GLES20.glDeleteFramebuffers(1, intArrayOf(fbo), 0)
            GLES20.glDeleteTextures(2, pictures, 0)
            fbo = 0
        }
    }

    override fun release() {
        super.release()
        freeBuffers()
        try {
            clean.delete()
            polish.delete()
        } catch (e: GlUtil.GlException) {
            throw VideoFrameProcessingException(e)
        }
    }
}
