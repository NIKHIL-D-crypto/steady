package app.steady

import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLContext
import android.opengl.EGLDisplay
import android.opengl.EGLSurface
import android.opengl.GLES20
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min

// Headless OpenGL ES 2.0 multi-pass optical bokeh renderer for PORTRAIT mode:
//  - Primary path (`depthAwareBokeh`, Portrait 2.0 Layered):
//      * Texture 1 packs (R=depth, G=bgCoc, B=nearCoc).
//      * Pass 1 (Background + Focus): 64-tap IGN-rotated rounded 7-blade polygonal aperture bokeh in
//        exact piecewise sRGB-linear light with depth-aware foreground-occlusion gating (zero halos).
//      * Pass 2H & 2V: 9-tap separable CoC-scaled depth-gated Gaussian polish on the background layer.
//      * Pass 3 (Near-Foreground Layer): 32-tap scatter-as-gather soft optical bleed of closer
//        out-of-focus foreground elements composited over the sharp focus plane back-to-front.
//  - Fallback path (`maskedDiscBokeh`): mask-only 64-tap soft-aperture Vogel disc + 2-pass polish.
// Returns Result(null, reason) on any EGL/GL error for safe CPU fallback.
internal object PortraitBlurGpu {
    data class Result(val pixels: IntArray?, val note: String)

    private const val VERTEX_SHADER = """
attribute vec2 aPos;
attribute vec2 aUv;
varying vec2 vUv;
void main() {
    vUv = aUv;
    gl_Position = vec4(aPos, 0.0, 1.0);
}
"""

    private const val BOKEH_FRAGMENT_SHADER = """
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
uniform sampler2D uTex;
uniform vec2 uScale;
varying vec2 vUv;

void main() {
    const float kCosG = -0.73736888;
    const float kSinG =  0.67549032;
    const float kInvTaps = 1.0 / 64.0;

    float ign = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    float ang = ign * 6.2831853;
    vec2 dir = vec2(cos(ang), sin(ang));

    vec3 sumRgb = vec3(0.0);
    float sumW = 0.0;

    for (int k = 0; k < 64; k++) {
        float u = (float(k) + 0.5) * kInvTaps;
        float rk = sqrt(u);
        float apW = 1.0 - 0.18 * u;
        vec2 uv = clamp(vUv + dir * (rk * uScale), vec2(0.0), vec2(1.0));
        vec4 s = texture2D(uTex, uv);
        float wt = s.a * apW;
        sumRgb += (s.rgb * s.rgb) * wt;
        sumW += wt;

        dir = vec2(dir.x * kCosG - dir.y * kSinG, dir.x * kSinG + dir.y * kCosG);
        if (k == 31) {
            dir = normalize(dir);
        }
    }

    if (sumW > 0.001) {
        vec3 outRgb = sqrt(clamp(sumRgb / sumW, 0.0, 1.0));
        gl_FragColor = vec4(outRgb, 1.0);
    } else {
        gl_FragColor = vec4(texture2D(uTex, vUv).rgb, 0.0);
    }
}
"""

    private const val POLISH_FRAGMENT_SHADER = """
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
uniform sampler2D uTex;
uniform vec2 uStep;
uniform float uInvTwoSigma2;
varying vec2 vUv;

void main() {
    vec4 center = texture2D(uTex, vUv);
    vec3 acc = vec3(0.0);
    float ws = 0.0;
    for (int k = -4; k <= 4; k++) {
        float fk = float(k);
        float g = exp(-(fk * fk) * uInvTwoSigma2);
        vec2 uv = clamp(vUv + uStep * fk, vec2(0.0), vec2(1.0));
        vec4 s = texture2D(uTex, uv);
        float w = g * s.a;
        acc += s.rgb * w;
        ws += w;
    }
    if (ws > 0.001) {
        gl_FragColor = vec4(acc / ws, 1.0);
    } else {
        gl_FragColor = vec4(center.rgb, 0.0);
    }
}
"""

    // Portrait 2.0 Pass 1: Background + Focus layer with 7-blade rounded polygonal aperture,
    // exact piecewise sRGB-linear light, variable per-pixel bgCoc, and foreground-occlusion gating.
    private const val DEPTH_BOKEH_FRAGMENT_SHADER = """
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
uniform sampler2D uColorTex;
uniform sampler2D uDepthTex;
uniform vec2 uMaxScale;
varying vec2 vUv;

vec3 toLinear(vec3 c) {
    vec3 cl = max(c, vec3(0.0));
    vec3 lo = cl / 12.92;
    vec3 hi = pow((cl + 0.055) / 1.055, vec3(2.4));
    return mix(lo, hi, step(vec3(0.04045), cl));
}

vec3 toSrgb(vec3 c) {
    vec3 cl = clamp(c, 0.0, 1.0);
    vec3 lo = cl * 12.92;
    vec3 hi = 1.055 * pow(max(cl, vec3(0.000001)), vec3(1.0 / 2.4)) - 0.055;
    return mix(lo, hi, step(vec3(0.0031308), cl));
}

// Rounded 7-blade lens aperture radial envelope (65% heptagon + 35% circle for smooth real-lens discs).
float bladeScale(float ang) {
    const float kSector = 0.8975979;   // 2 * pi / 7
    const float kHalf   = 0.44879895;  // pi / 7
    const float kCosH   = 0.90096887;  // cos(pi / 7)
    float aMod = mod(ang + 6.2831853, kSector) - kHalf;
    float poly = kCosH / max(0.5, cos(aMod));
    return 0.65 * poly + 0.35;
}

void main() {
    vec3 centerRgb = texture2D(uColorTex, vUv).rgb;
    vec3 centerMeta = texture2D(uDepthTex, vUv).rgb;
    float centerDepth = centerMeta.r;
    float centerBgCoc = centerMeta.g;

    if (centerBgCoc <= 0.015) {
        gl_FragColor = vec4(centerRgb, 0.0);
        return;
    }

    const float kCosG = -0.73736888;
    const float kSinG =  0.67549032;
    const float kGolden = 2.3999632;
    const float kInvTaps = 1.0 / 64.0;

    float ign = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    float ang0 = ign * 6.2831853;
    vec2 dir = vec2(cos(ang0), sin(ang0));
    vec2 radScale = uMaxScale * centerBgCoc;

    vec3 sumRgb = vec3(0.0);
    float sumW = 0.0;

    for (int k = 0; k < 64; k++) {
        float u = (float(k) + 0.5) * kInvTaps;
        float rk = sqrt(u);
        float rPoly = rk * bladeScale(ang0 + float(k) * kGolden);
        float apW = 1.0 - 0.16 * u;
        vec2 uv = clamp(vUv + dir * (rPoly * radScale), vec2(0.0), vec2(1.0));

        vec3 sRgb = texture2D(uColorTex, uv).rgb;
        vec3 sMeta = texture2D(uDepthTex, uv).rgb;
        float sDepth = sMeta.r;
        float sBgCoc = sMeta.g;

        // Prevent sharp focus/near pixels from bleeding a halo onto deeper background layers.
        float inFront = smoothstep(0.025, 0.075, sDepth - centerDepth);
        float reach = smoothstep(rk * centerBgCoc * 0.70, rk * centerBgCoc * 1.15 + 0.02, sBgCoc);
        float occW = (1.0 - inFront) + inFront * reach;

        float wt = apW * occW;
        sumRgb += toLinear(sRgb) * wt;
        sumW += wt;

        dir = vec2(dir.x * kCosG - dir.y * kSinG, dir.x * kSinG + dir.y * kCosG);
        if (k == 31) {
            dir = normalize(dir);
        }
    }

    vec3 outRgb = (sumW > 0.001) ? toSrgb(sumRgb / sumW) : centerRgb;
    gl_FragColor = vec4(outRgb, centerBgCoc);
}
"""

    // Portrait 2.0 Pass 2H/2V: CoC-scaled, depth-gated separable 9-tap polish on background layer.
    private const val DEPTH_POLISH_FRAGMENT_SHADER = """
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
uniform sampler2D uTex;
uniform sampler2D uDepthTex;
uniform vec2 uStep;
uniform float uMaxRadius;
varying vec2 vUv;

void main() {
    vec4 center = texture2D(uTex, vUv);
    float centerCoc = center.a;
    if (centerCoc <= 0.015) {
        gl_FragColor = vec4(center.rgb, 0.0);
        return;
    }
    float centerDepth = texture2D(uDepthTex, vUv).r;
    float sigma = clamp(centerCoc * uMaxRadius * 0.14, 0.35, 2.2);
    float invTwoSigma2 = 0.5 / (sigma * sigma);

    vec3 acc = vec3(0.0);
    float ws = 0.0;
    for (int k = -4; k <= 4; k++) {
        float fk = float(k);
        float g = exp(-(fk * fk) * invTwoSigma2);
        vec2 uv = clamp(vUv + uStep * fk, vec2(0.0), vec2(1.0));
        vec4 s = texture2D(uTex, uv);
        float sDepth = texture2D(uDepthTex, uv).r;
        float isBlur = smoothstep(0.015, 0.06, s.a);
        float depOk = 1.0 - smoothstep(0.04, 0.12, sDepth - centerDepth);
        float w = g * isBlur * depOk;
        acc += s.rgb * w;
        ws += w;
    }
    vec3 outRgb = (ws > 0.001) ? (acc / ws) : center.rgb;
    gl_FragColor = vec4(outRgb, centerCoc);
}
"""

    // Portrait 2.0 Pass 3: Near-foreground optical bleed layer composited back-to-front OVER the
    // sharp focus plane so closer out-of-focus elements soften smoothly over behind-focus edges.
    private const val NEAR_BLEED_FRAGMENT_SHADER = """
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
uniform sampler2D uBgFocusTex;
uniform sampler2D uColorTex;
uniform sampler2D uDepthTex;
uniform vec2 uMaxScale;
uniform float uMaxRadius;
varying vec2 vUv;

vec3 toLinear(vec3 c) {
    vec3 cl = max(c, vec3(0.0));
    vec3 lo = cl / 12.92;
    vec3 hi = pow((cl + 0.055) / 1.055, vec3(2.4));
    return mix(lo, hi, step(vec3(0.04045), cl));
}

vec3 toSrgb(vec3 c) {
    vec3 cl = clamp(c, 0.0, 1.0);
    vec3 lo = cl * 12.92;
    vec3 hi = 1.055 * pow(max(cl, vec3(0.000001)), vec3(1.0 / 2.4)) - 0.055;
    return mix(lo, hi, step(vec3(0.0031308), cl));
}

void main() {
    vec3 bgFocus = texture2D(uBgFocusTex, vUv).rgb;
    vec3 centerMeta = texture2D(uDepthTex, vUv).rgb;
    float centerDepth = centerMeta.r;
    float centerNearCoc = centerMeta.b;

    const float kCosG = -0.73736888;
    const float kSinG =  0.67549032;
    const float kInvTaps = 1.0 / 32.0;
    const float kNearSearchFrac = 0.62;

    float ign = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    float ang0 = ign * 6.2831853;
    vec2 dir = vec2(cos(ang0), sin(ang0));
    vec2 searchScale = uMaxScale * kNearSearchFrac;
    float searchRadPx = uMaxRadius * kNearSearchFrac;

    vec3 nSum = vec3(0.0);
    float nW = 0.0;

    for (int k = 0; k < 32; k++) {
        float u = (float(k) + 0.5) * kInvTaps;
        float rk = sqrt(u);
        float distPx = rk * searchRadPx;
        vec2 uv = clamp(vUv + dir * (rk * searchScale), vec2(0.0), vec2(1.0));

        vec3 sMeta = texture2D(uDepthTex, uv).rgb;
        float sDepth = sMeta.r;
        float sNearCoc = sMeta.b;

        if (sNearCoc > 0.03) {
            float sRadPx = sNearCoc * uMaxRadius;
            float inDisc = (1.0 - smoothstep(sRadPx * 0.75, sRadPx + 1.0, distPx)) * smoothstep(0.03, 0.12, sNearCoc);
            float depOver = smoothstep(-0.04, 0.04, sDepth - centerDepth);
            float w = inDisc * depOver;
            if (w > 0.001) {
                nSum += toLinear(texture2D(uColorTex, uv).rgb) * w;
                nW += w;
            }
        }

        dir = vec2(dir.x * kCosG - dir.y * kSinG, dir.x * kSinG + dir.y * kCosG);
    }

    if (nW <= 0.001 && centerNearCoc <= 0.02) {
        gl_FragColor = vec4(bgFocus, 1.0);
        return;
    }

    float nearAlpha = clamp((nW * kInvTaps) * 1.85, 0.0, 1.0);
    float alpha = max(nearAlpha, smoothstep(0.08, 0.25, centerNearCoc));
    vec3 nearLin = (nW > 0.001) ? (nSum / nW) : toLinear(texture2D(uColorTex, vUv).rgb);
    vec3 outLin = mix(toLinear(bgFocus), nearLin, alpha);
    gl_FragColor = vec4(toSrgb(outLin), 1.0);
}
"""

    // Full-screen triangle strip: identity UV mapping preserves top-down row order across glTexImage2D + glReadPixels.
    private val QUAD_VERTS = floatArrayOf(
        -1f, -1f, 0f, 0f,
         1f, -1f, 1f, 0f,
        -1f,  1f, 0f, 1f,
         1f,  1f, 1f, 1f,
    )

    // Separable radius-2 max dilation of foreground mask -> squared background weight for mask-only fallback.
    internal fun buildHaloFreeBgWeight(mask: FloatArray, w: Int, h: Int): FloatArray {
        val n = w * h
        val tmp = FloatArray(n)
        for (y in 0 until h) {
            val row = y * w
            for (x in 0 until w) {
                var m = mask[row + x]
                val x0 = max(0, x - 2)
                val x1 = min(w - 1, x + 2)
                for (nx in x0..x1) {
                    val v = mask[row + nx]
                    if (v > m) m = v
                }
                tmp[row + x] = m
            }
        }
        val bgW = FloatArray(n)
        for (y in 0 until h) {
            val y0 = max(0, y - 2)
            val y1 = min(h - 1, y + 2)
            val row = y * w
            for (x in 0 until w) {
                var m = tmp[row + x]
                for (ny in y0..y1) {
                    val v = tmp[ny * w + x]
                    if (v > m) m = v
                }
                val inv = (1f - m * 1.25f).coerceIn(0f, 1f)
                bgW[row + x] = inv * inv
            }
        }
        return bgW
    }

    // Portrait 2.0 4-pass layered depth-of-field bokeh (7-blade aperture + bg polish + near-foreground soft bleed).
    fun depthAwareBokeh(
        px: IntArray,
        depth: FloatArray,
        bgCoc: FloatArray,
        nearCoc: FloatArray,
        w: Int,
        h: Int,
        maxRadius: Float,
    ): Result {
        val n = w * h
        if (w <= 0 || h <= 0 || px.size < n || depth.size < n || bgCoc.size < n || nearCoc.size < n) {
            return Result(null, "invalid args")
        }

        var display: EGLDisplay = EGL14.EGL_NO_DISPLAY
        var context: EGLContext = EGL14.EGL_NO_CONTEXT
        var pbuffer: EGLSurface = EGL14.EGL_NO_SURFACE
        var vShader = 0
        var bokehShader = 0
        var polishShader = 0
        var nearShader = 0
        var bokehProg = 0
        var polishProg = 0
        var nearProg = 0
        val texIds = IntArray(4) // 0=colorTex, 1=depthCocTex, 2=texA, 3=texB
        val fboIds = IntArray(2) // 0=fboA(texA), 1=fboB(texB)

        try {
            val egl = initHeadlessEgl(w, h)
            if (egl.error != null) return Result(null, egl.error)
            display = egl.display
            context = egl.context
            pbuffer = egl.pbuffer

            vShader = compileShader(GLES20.GL_VERTEX_SHADER, VERTEX_SHADER)
            if (vShader == 0) return Result(null, "vertex shader failed")
            bokehShader = compileShader(GLES20.GL_FRAGMENT_SHADER, DEPTH_BOKEH_FRAGMENT_SHADER)
            if (bokehShader == 0) return Result(null, "depth bokeh shader failed")
            polishShader = compileShader(GLES20.GL_FRAGMENT_SHADER, DEPTH_POLISH_FRAGMENT_SHADER)
            if (polishShader == 0) return Result(null, "depth polish shader failed")
            nearShader = compileShader(GLES20.GL_FRAGMENT_SHADER, NEAR_BLEED_FRAGMENT_SHADER)
            if (nearShader == 0) return Result(null, "near bleed shader failed")

            bokehProg = linkProgram(vShader, bokehShader)
            if (bokehProg == 0) return Result(null, "depth bokeh link failed")
            polishProg = linkProgram(vShader, polishShader)
            if (polishProg == 0) return Result(null, "depth polish link failed")
            nearProg = linkProgram(vShader, nearShader)
            if (nearProg == 0) return Result(null, "near bleed link failed")

            val out = IntArray(n)
            for (i in 0 until n) {
                val c = px[i]
                out[i] = (255 shl 24) or ((c and 255) shl 16) or (c and 0xFF00) or ((c ushr 16) and 255)
            }
            val ioBuf = ByteBuffer.allocateDirect(n * 4).order(ByteOrder.LITTLE_ENDIAN)
            ioBuf.asIntBuffer().put(out)
            ioBuf.position(0)

            GLES20.glGenTextures(4, texIds, 0)
            GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 4)
            GLES20.glPixelStorei(GLES20.GL_PACK_ALIGNMENT, 4)

            initTexture(texIds[0], w, h, ioBuf)

            // Pack little-endian RGBA: R=depth, G=bgCoc, B=nearCoc, A=255 (reuses `out` + `ioBuf`).
            var hasNearLayer = false
            for (i in 0 until n) {
                val dU8 = (depth[i].coerceIn(0f, 1f) * 255f + 0.5f).toInt()
                val bgU8 = (bgCoc[i].coerceIn(0f, 1f) * 255f + 0.5f).toInt()
                val nrU8 = (nearCoc[i].coerceIn(0f, 1f) * 255f + 0.5f).toInt()
                if (nrU8 > 8) hasNearLayer = true
                out[i] = (255 shl 24) or (nrU8 shl 16) or (bgU8 shl 8) or dU8
            }
            ioBuf.clear()
            ioBuf.asIntBuffer().put(out)
            ioBuf.position(0)
            initTexture(texIds[1], w, h, ioBuf)

            initTexture(texIds[2], w, h, null)
            initTexture(texIds[3], w, h, null)

            GLES20.glGenFramebuffers(2, fboIds, 0)
            for (idx in 0 until 2) {
                GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fboIds[idx])
                GLES20.glFramebufferTexture2D(
                    GLES20.GL_FRAMEBUFFER, GLES20.GL_COLOR_ATTACHMENT0,
                    GLES20.GL_TEXTURE_2D, texIds[idx + 2], 0,
                )
                val fbStatus = GLES20.glCheckFramebufferStatus(GLES20.GL_FRAMEBUFFER)
                if (fbStatus != GLES20.GL_FRAMEBUFFER_COMPLETE) {
                    return Result(null, "fbo$idx=0x${fbStatus.toString(16)}")
                }
            }

            GLES20.glViewport(0, 0, w, h)
            GLES20.glDisable(GLES20.GL_BLEND)
            GLES20.glDisable(GLES20.GL_DEPTH_TEST)

            val quadBuf = ByteBuffer.allocateDirect(QUAD_VERTS.size * 4)
                .order(ByteOrder.nativeOrder())
                .asFloatBuffer()
            quadBuf.put(QUAD_VERTS)

            // Pass 1: (colorTex, depthCocTex) -> fboA (texA) via 7-blade depth-aware bokeh.
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fboIds[0])
            GLES20.glUseProgram(bokehProg)
            bindQuad(bokehProg, quadBuf)
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texIds[0])
            GLES20.glActiveTexture(GLES20.GL_TEXTURE1)
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texIds[1])
            GLES20.glUniform1i(GLES20.glGetUniformLocation(bokehProg, "uColorTex"), 0)
            GLES20.glUniform1i(GLES20.glGetUniformLocation(bokehProg, "uDepthTex"), 1)
            GLES20.glUniform2f(GLES20.glGetUniformLocation(bokehProg, "uMaxScale"), maxRadius / w.toFloat(), maxRadius / h.toFloat())
            GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)

            // Pass 2H (texA -> fboB/texB) + Pass 2V (texB -> fboA/texA): separable background polish.
            GLES20.glUseProgram(polishProg)
            bindQuad(polishProg, quadBuf)
            val pTexLoc = GLES20.glGetUniformLocation(polishProg, "uTex")
            val pDepLoc = GLES20.glGetUniformLocation(polishProg, "uDepthTex")
            val pStepLoc = GLES20.glGetUniformLocation(polishProg, "uStep")
            val pRadLoc = GLES20.glGetUniformLocation(polishProg, "uMaxRadius")
            GLES20.glUniform1i(pTexLoc, 0)
            GLES20.glUniform1i(pDepLoc, 1)
            GLES20.glUniform1f(pRadLoc, maxRadius)

            GLES20.glActiveTexture(GLES20.GL_TEXTURE1)
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texIds[1])

            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fboIds[1])
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texIds[2])
            GLES20.glUniform2f(pStepLoc, 1f / w.toFloat(), 0f)
            GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)

            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fboIds[0])
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texIds[3])
            GLES20.glUniform2f(pStepLoc, 0f, 1f / h.toFloat())
            GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)

            // Pass 3 (conditional): Near-foreground soft optical bleed over focus plane (texA -> fboB/texB).
            if (hasNearLayer) {
                GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fboIds[1])
                GLES20.glUseProgram(nearProg)
                bindQuad(nearProg, quadBuf)
                GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
                GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texIds[2])
                GLES20.glActiveTexture(GLES20.GL_TEXTURE1)
                GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texIds[0])
                GLES20.glActiveTexture(GLES20.GL_TEXTURE2)
                GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texIds[1])
                GLES20.glUniform1i(GLES20.glGetUniformLocation(nearProg, "uBgFocusTex"), 0)
                GLES20.glUniform1i(GLES20.glGetUniformLocation(nearProg, "uColorTex"), 1)
                GLES20.glUniform1i(GLES20.glGetUniformLocation(nearProg, "uDepthTex"), 2)
                GLES20.glUniform2f(GLES20.glGetUniformLocation(nearProg, "uMaxScale"), maxRadius / w.toFloat(), maxRadius / h.toFloat())
                GLES20.glUniform1f(GLES20.glGetUniformLocation(nearProg, "uMaxRadius"), maxRadius)
                GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
            }

            ioBuf.clear()
            GLES20.glReadPixels(0, 0, w, h, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, ioBuf)
            val glErr = GLES20.glGetError()
            if (glErr != GLES20.GL_NO_ERROR) {
                return Result(null, "glErr=0x${glErr.toString(16)}")
            }

            ioBuf.position(0)
            ioBuf.asIntBuffer().get(out)
            for (i in 0 until n) {
                val v = out[i]
                out[i] = (255 shl 24) or ((v and 255) shl 16) or (v and 0xFF00) or ((v ushr 16) and 255)
            }
            val tag = if (hasNearLayer) "layer7b+near" else "layer7b"
            return Result(out, "${egl.renderer} $tag")
        } catch (t: Throwable) {
            return Result(null, t.message ?: t.javaClass.simpleName)
        } finally {
            if (display != EGL14.EGL_NO_DISPLAY) {
                if (fboIds[0] != 0 || fboIds[1] != 0) GLES20.glDeleteFramebuffers(2, fboIds, 0)
                if (texIds[0] != 0 || texIds[1] != 0 || texIds[2] != 0 || texIds[3] != 0) {
                    GLES20.glDeleteTextures(4, texIds, 0)
                }
                if (nearProg != 0) GLES20.glDeleteProgram(nearProg)
                if (polishProg != 0) GLES20.glDeleteProgram(polishProg)
                if (bokehProg != 0) GLES20.glDeleteProgram(bokehProg)
                if (nearShader != 0) GLES20.glDeleteShader(nearShader)
                if (polishShader != 0) GLES20.glDeleteShader(polishShader)
                if (bokehShader != 0) GLES20.glDeleteShader(bokehShader)
                if (vShader != 0) GLES20.glDeleteShader(vShader)
                EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
                if (pbuffer != EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(display, pbuffer)
                if (context != EGL14.EGL_NO_CONTEXT) EGL14.eglDestroyContext(display, context)
                EGL14.eglTerminate(display)
            }
        }
    }

    // Mask-only fallback bokeh (used when depth estimation is unavailable).
    fun maskedDiscBokeh(
        px: IntArray,
        mask: FloatArray,
        w: Int,
        h: Int,
        radius: Float,
    ): Result {
        val n = w * h
        if (w <= 0 || h <= 0 || px.size < n || mask.size < n) {
            return Result(null, "invalid args")
        }

        var display: EGLDisplay = EGL14.EGL_NO_DISPLAY
        var context: EGLContext = EGL14.EGL_NO_CONTEXT
        var pbuffer: EGLSurface = EGL14.EGL_NO_SURFACE
        var vShader = 0
        var bokehShader = 0
        var polishShader = 0
        var bokehProg = 0
        var polishProg = 0
        val texIds = IntArray(3)
        val fboIds = IntArray(2)

        try {
            val egl = initHeadlessEgl(w, h)
            if (egl.error != null) return Result(null, egl.error)
            display = egl.display
            context = egl.context
            pbuffer = egl.pbuffer

            vShader = compileShader(GLES20.GL_VERTEX_SHADER, VERTEX_SHADER)
            if (vShader == 0) return Result(null, "vertex shader failed")
            bokehShader = compileShader(GLES20.GL_FRAGMENT_SHADER, BOKEH_FRAGMENT_SHADER)
            if (bokehShader == 0) return Result(null, "bokeh shader failed")
            polishShader = compileShader(GLES20.GL_FRAGMENT_SHADER, POLISH_FRAGMENT_SHADER)
            if (polishShader == 0) return Result(null, "polish shader failed")

            bokehProg = linkProgram(vShader, bokehShader)
            if (bokehProg == 0) return Result(null, "bokeh link failed")
            polishProg = linkProgram(vShader, polishShader)
            if (polishProg == 0) return Result(null, "polish link failed")

            val bgW = buildHaloFreeBgWeight(mask, w, h)
            val out = IntArray(n)
            for (i in 0 until n) {
                val c = px[i]
                val bwU8 = (bgW[i] * 255f + 0.5f).toInt().coerceIn(0, 255)
                out[i] = (bwU8 shl 24) or ((c and 255) shl 16) or (c and 0xFF00) or ((c ushr 16) and 255)
            }
            val ioBuf = ByteBuffer.allocateDirect(n * 4).order(ByteOrder.LITTLE_ENDIAN)
            ioBuf.asIntBuffer().put(out)
            ioBuf.position(0)

            GLES20.glGenTextures(3, texIds, 0)
            GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 4)
            GLES20.glPixelStorei(GLES20.GL_PACK_ALIGNMENT, 4)

            initTexture(texIds[0], w, h, ioBuf)
            initTexture(texIds[1], w, h, null)
            initTexture(texIds[2], w, h, null)

            GLES20.glGenFramebuffers(2, fboIds, 0)
            for (idx in 0 until 2) {
                GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fboIds[idx])
                GLES20.glFramebufferTexture2D(
                    GLES20.GL_FRAMEBUFFER, GLES20.GL_COLOR_ATTACHMENT0,
                    GLES20.GL_TEXTURE_2D, texIds[idx + 1], 0,
                )
                val fbStatus = GLES20.glCheckFramebufferStatus(GLES20.GL_FRAMEBUFFER)
                if (fbStatus != GLES20.GL_FRAMEBUFFER_COMPLETE) {
                    return Result(null, "fbo$idx=0x${fbStatus.toString(16)}")
                }
            }

            GLES20.glViewport(0, 0, w, h)
            GLES20.glDisable(GLES20.GL_BLEND)
            GLES20.glDisable(GLES20.GL_DEPTH_TEST)

            val quadBuf = ByteBuffer.allocateDirect(QUAD_VERTS.size * 4)
                .order(ByteOrder.nativeOrder())
                .asFloatBuffer()
            quadBuf.put(QUAD_VERTS)

            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fboIds[0])
            GLES20.glUseProgram(bokehProg)
            bindQuad(bokehProg, quadBuf)
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texIds[0])
            GLES20.glUniform1i(GLES20.glGetUniformLocation(bokehProg, "uTex"), 0)
            GLES20.glUniform2f(GLES20.glGetUniformLocation(bokehProg, "uScale"), radius / w.toFloat(), radius / h.toFloat())
            GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)

            val sigma = (radius * 0.14f).coerceIn(0.8f, 2.2f)
            val invTwoSigma2 = 0.5f / (sigma * sigma)
            GLES20.glUseProgram(polishProg)
            bindQuad(polishProg, quadBuf)
            val pTexLoc = GLES20.glGetUniformLocation(polishProg, "uTex")
            val pStepLoc = GLES20.glGetUniformLocation(polishProg, "uStep")
            val pSigLoc = GLES20.glGetUniformLocation(polishProg, "uInvTwoSigma2")
            GLES20.glUniform1i(pTexLoc, 0)
            GLES20.glUniform1f(pSigLoc, invTwoSigma2)

            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fboIds[1])
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texIds[1])
            GLES20.glUniform2f(pStepLoc, 1f / w.toFloat(), 0f)
            GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)

            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fboIds[0])
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texIds[2])
            GLES20.glUniform2f(pStepLoc, 0f, 1f / h.toFloat())
            GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)

            ioBuf.clear()
            GLES20.glReadPixels(0, 0, w, h, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, ioBuf)
            val glErr = GLES20.glGetError()
            if (glErr != GLES20.GL_NO_ERROR) {
                return Result(null, "glErr=0x${glErr.toString(16)}")
            }

            ioBuf.position(0)
            ioBuf.asIntBuffer().get(out)
            for (i in 0 until n) {
                val v = out[i]
                out[i] = (255 shl 24) or ((v and 255) shl 16) or (v and 0xFF00) or ((v ushr 16) and 255)
            }
            return Result(out, "${egl.renderer} 64t+2p")
        } catch (t: Throwable) {
            return Result(null, t.message ?: t.javaClass.simpleName)
        } finally {
            if (display != EGL14.EGL_NO_DISPLAY) {
                if (fboIds[0] != 0 || fboIds[1] != 0) GLES20.glDeleteFramebuffers(2, fboIds, 0)
                if (texIds[0] != 0 || texIds[1] != 0 || texIds[2] != 0) GLES20.glDeleteTextures(3, texIds, 0)
                if (polishProg != 0) GLES20.glDeleteProgram(polishProg)
                if (bokehProg != 0) GLES20.glDeleteProgram(bokehProg)
                if (polishShader != 0) GLES20.glDeleteShader(polishShader)
                if (bokehShader != 0) GLES20.glDeleteShader(bokehShader)
                if (vShader != 0) GLES20.glDeleteShader(vShader)
                EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
                if (pbuffer != EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(display, pbuffer)
                if (context != EGL14.EGL_NO_CONTEXT) EGL14.eglDestroyContext(display, context)
                EGL14.eglTerminate(display)
            }
        }
    }

    private data class EglSession(
        val display: EGLDisplay,
        val context: EGLContext,
        val pbuffer: EGLSurface,
        val renderer: String,
        val error: String?,
    )

    private fun initHeadlessEgl(w: Int, h: Int): EglSession {
        val display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
        if (display == EGL14.EGL_NO_DISPLAY) {
            return EglSession(display, EGL14.EGL_NO_CONTEXT, EGL14.EGL_NO_SURFACE, "", "no EGL display")
        }
        val version = IntArray(2)
        if (!EGL14.eglInitialize(display, version, 0, version, 1)) {
            return EglSession(display, EGL14.EGL_NO_CONTEXT, EGL14.EGL_NO_SURFACE, "", "eglInitialize failed")
        }
        val cfgAttribs = intArrayOf(
            EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT,
            EGL14.EGL_RENDERABLE_TYPE, EGL14.EGL_OPENGL_ES2_BIT,
            EGL14.EGL_RED_SIZE, 8,
            EGL14.EGL_GREEN_SIZE, 8,
            EGL14.EGL_BLUE_SIZE, 8,
            EGL14.EGL_ALPHA_SIZE, 8,
            EGL14.EGL_NONE,
        )
        val configs = arrayOfNulls<EGLConfig>(1)
        val numCfg = IntArray(1)
        if (!EGL14.eglChooseConfig(display, cfgAttribs, 0, configs, 0, 1, numCfg, 0) || numCfg[0] == 0) {
            return EglSession(display, EGL14.EGL_NO_CONTEXT, EGL14.EGL_NO_SURFACE, "", "no ES2 EGL config")
        }
        val ctxAttribs = intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 2, EGL14.EGL_NONE)
        val context = EGL14.eglCreateContext(display, configs[0], EGL14.EGL_NO_CONTEXT, ctxAttribs, 0)
        if (context == EGL14.EGL_NO_CONTEXT) {
            return EglSession(display, context, EGL14.EGL_NO_SURFACE, "", "eglCreateContext failed")
        }
        val pbAttribs = intArrayOf(EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE)
        val pbuffer = EGL14.eglCreatePbufferSurface(display, configs[0], pbAttribs, 0)
        if (pbuffer == EGL14.EGL_NO_SURFACE) {
            return EglSession(display, context, pbuffer, "", "pbuffer failed")
        }
        if (!EGL14.eglMakeCurrent(display, pbuffer, pbuffer, context)) {
            return EglSession(display, context, pbuffer, "", "eglMakeCurrent failed")
        }
        val maxTex = IntArray(1)
        GLES20.glGetIntegerv(GLES20.GL_MAX_TEXTURE_SIZE, maxTex, 0)
        if (maxTex[0] < max(w, h)) {
            return EglSession(display, context, pbuffer, "", "maxTex=${maxTex[0]} < ${max(w, h)}")
        }
        val renderer = GLES20.glGetString(GLES20.GL_RENDERER) ?: "gpu"
        return EglSession(display, context, pbuffer, renderer, null)
    }

    private fun initTexture(id: Int, w: Int, h: Int, data: ByteBuffer?) {
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, id)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_NEAREST)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_NEAREST)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexImage2D(
            GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, w, h, 0,
            GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, data,
        )
    }

    private fun bindQuad(program: Int, quadBuf: FloatBuffer) {
        val posLoc = GLES20.glGetAttribLocation(program, "aPos")
        val uvLoc = GLES20.glGetAttribLocation(program, "aUv")
        quadBuf.position(0)
        GLES20.glVertexAttribPointer(posLoc, 2, GLES20.GL_FLOAT, false, 16, quadBuf)
        GLES20.glEnableVertexAttribArray(posLoc)
        quadBuf.position(2)
        GLES20.glVertexAttribPointer(uvLoc, 2, GLES20.GL_FLOAT, false, 16, quadBuf)
        GLES20.glEnableVertexAttribArray(uvLoc)
    }

    private fun compileShader(type: Int, src: String): Int {
        val id = GLES20.glCreateShader(type)
        if (id == 0) return 0
        GLES20.glShaderSource(id, src)
        GLES20.glCompileShader(id)
        val ok = IntArray(1)
        GLES20.glGetShaderiv(id, GLES20.GL_COMPILE_STATUS, ok, 0)
        if (ok[0] == 0) {
            GLES20.glDeleteShader(id)
            return 0
        }
        return id
    }

    private fun linkProgram(vShader: Int, fShader: Int): Int {
        val program = GLES20.glCreateProgram()
        if (program == 0) return 0
        GLES20.glAttachShader(program, vShader)
        GLES20.glAttachShader(program, fShader)
        GLES20.glLinkProgram(program)
        val ok = IntArray(1)
        GLES20.glGetProgramiv(program, GLES20.GL_LINK_STATUS, ok, 0)
        if (ok[0] == 0) {
            GLES20.glDeleteProgram(program)
            return 0
        }
        return program
    }
}
