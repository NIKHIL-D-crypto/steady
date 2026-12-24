package app.steady

internal object StabilizerShaders {
    // The picture you see and record: one camera sample per pixel, moved by the matrix.
    const val MAIN_VERTEX = """
attribute vec4 aPos;
attribute vec4 aTex;
uniform mat4 uMat;
varying vec2 vTex;
void main() {
    gl_Position = aPos;
    vTex = (uMat * aTex).xy;
}
"""
    const val MAIN_FRAGMENT = """
#extension GL_OES_EGL_image_external : require
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
varying vec2 vTex;
uniform samplerExternalOES uTexture;
uniform int uLook;
uniform int uEnhOn;
uniform vec2 uStepX;
uniform vec2 uStepY;
uniform vec4 uEnhA; // sharpen, coreLevel, contrast, saturation
uniform vec4 uEnhB; // invTwoSigmaSq, mixStrength, 0, 0
vec3 curve3(vec3 x, float k) {
    vec3 c = clamp(x, 0.0, 1.0);
    return c + (c * c * (3.0 - 2.0 * c) - c) * k;
}
float curve1(float x, float k) {
    float c = clamp(x, 0.0, 1.0);
    return c + (c * c * (3.0 - 2.0 * c) - c) * k;
}
void main() {
    vec4 s = texture2D(uTexture, vTex);
    vec3 c = s.rgb;
    if (uEnhOn != 0) {
        vec3 bilatSum = c;
        float bilatW = 1.0;
        vec3 ringSum = c;
        for (int j = -1; j <= 1; j++) {
            for (int i = -1; i <= 1; i++) {
                if (i != 0 || j != 0) {
                    vec3 n = texture2D(uTexture, vTex + float(i) * uStepX + float(j) * uStepY).rgb;
                    ringSum += n;
                    float d = dot(n - c, vec3(0.2126, 0.7152, 0.0722));
                    float sp = (i != 0 && j != 0) ? 0.60653 : 0.77880;
                    float w = sp * exp(-d * d * uEnhB.x);
                    bilatSum += n * w;
                    bilatW += w;
                }
            }
        }
        vec3 base = mix(c, bilatSum / bilatW, uEnhB.y);
        vec3 detail = base - ringSum * (1.0 / 9.0);
        detail = sign(detail) * max(abs(detail) - uEnhA.y, 0.0);
        c = base + clamp(detail, -0.08, 0.08) * uEnhA.x;
        c = (c - 0.5) * (1.0 + uEnhA.z) + 0.5;
        float lEnh = dot(c, vec3(0.2126, 0.7152, 0.0722));
        c = clamp(mix(vec3(lEnh), c, uEnhA.w), 0.0, 1.0);
    }
    if (uLook != 0) {
        float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
        if (uLook == 1) {
            c = vec3(c.r * 1.06 + 0.01, c.g * 1.01, c.b * 0.91);
        } else if (uLook == 2) {
            c = vec3(c.r * 0.93, c.g, c.b * 1.07 + 0.01);
        } else if (uLook == 3) {
            float t = (l - 0.5) * 0.06;
            c = curve3(c, 0.35) * 0.93 + vec3(0.045 + t, 0.045, 0.050 - t);
        } else if (uLook == 4) {
            float v = curve1(l, 0.4);
            c = vec3(v, v, v);
        } else if (uLook == 5) {
            c = curve3(vec3(l) + (c - vec3(l)) * 1.3, 0.25);
        }
        c = clamp(c, 0.0, 1.0);
    }
    gl_FragColor = vec4(c, s.a);
}
"""
    // Entry-level GPU live shader: unrolled 5-tap cross with quartic rational weight (1 + x/4)^-4
    // matching exp(-x) closely with half the external-OES fetches and zero exp() instructions.
    const val MAIN_FRAGMENT_FAST = """
#extension GL_OES_EGL_image_external : require
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
varying vec2 vTex;
uniform samplerExternalOES uTexture;
uniform int uLook;
uniform int uEnhOn;
uniform vec2 uStepX;
uniform vec2 uStepY;
uniform vec4 uEnhA; // sharpen, coreLevel, contrast, saturation
uniform vec4 uEnhB; // invTwoSigmaSq, mixStrength, 0, 0
vec3 curve3(vec3 x, float k) {
    vec3 c = clamp(x, 0.0, 1.0);
    return c + (c * c * (3.0 - 2.0 * c) - c) * k;
}
float curve1(float x, float k) {
    float c = clamp(x, 0.0, 1.0);
    return c + (c * c * (3.0 - 2.0 * c) - c) * k;
}
void main() {
    vec4 s = texture2D(uTexture, vTex);
    vec3 c = s.rgb;
    if (uEnhOn != 0) {
        vec3 n0 = texture2D(uTexture, vTex - uStepX).rgb;
        vec3 n1 = texture2D(uTexture, vTex + uStepX).rgb;
        vec3 n2 = texture2D(uTexture, vTex - uStepY).rgb;
        vec3 n3 = texture2D(uTexture, vTex + uStepY).rgb;
        vec3 lumaW = vec3(0.2126, 0.7152, 0.0722);
        float lc = dot(c, lumaW);
        vec4 dv = vec4(dot(n0, lumaW), dot(n1, lumaW), dot(n2, lumaW), dot(n3, lumaW)) - vec4(lc);
        vec4 tv = vec4(1.0) / (vec4(1.0) + (0.25 * uEnhB.x) * (dv * dv));
        tv *= tv;
        vec4 wv = 0.77880 * (tv * tv);
        vec3 bilatSum = c + n0 * wv.x + n1 * wv.y + n2 * wv.z + n3 * wv.w;
        float bilatW = 1.0 + wv.x + wv.y + wv.z + wv.w;
        vec3 base = mix(c, bilatSum / bilatW, uEnhB.y);
        vec3 ringSum = c + n0 + n1 + n2 + n3;
        vec3 detail = base - ringSum * 0.2;
        detail = sign(detail) * max(abs(detail) - uEnhA.y, 0.0);
        c = base + clamp(detail, -0.08, 0.08) * uEnhA.x;
        c = (c - 0.5) * (1.0 + uEnhA.z) + 0.5;
        float lEnh = dot(c, lumaW);
        c = clamp(mix(vec3(lEnh), c, uEnhA.w), 0.0, 1.0);
    }
    if (uLook != 0) {
        float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
        if (uLook == 1) {
            c = vec3(c.r * 1.06 + 0.01, c.g * 1.01, c.b * 0.91);
        } else if (uLook == 2) {
            c = vec3(c.r * 0.93, c.g, c.b * 1.07 + 0.01);
        } else if (uLook == 3) {
            float t = (l - 0.5) * 0.06;
            c = curve3(c, 0.35) * 0.93 + vec3(0.045 + t, 0.045, 0.050 - t);
        } else if (uLook == 4) {
            float v = curve1(l, 0.4);
            c = vec3(v, v, v);
        } else if (uLook == 5) {
            c = curve3(vec3(l) + (c - vec3(l)) * 1.3, 0.25);
        }
        c = clamp(c, 0.0, 1.0);
    }
    gl_FragColor = vec4(c, s.a);
}
"""
    // The tiny grey copy: each of its pixels averages a 4 x 4 patch of the camera picture.
    const val GREY_VERTEX = """
attribute vec4 aPos;
attribute vec4 aTex;
varying vec2 vOut;
void main() {
    gl_Position = aPos;
    vOut = aTex.xy;
}
"""
    const val GREY_FRAGMENT = """
#extension GL_OES_EGL_image_external : require
precision mediump float;
varying vec2 vOut;
uniform samplerExternalOES uTexture;
uniform mat4 uMat;
uniform vec2 uStep;
void main() {
    float sum = 0.0;
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            vec2 p = vOut + (vec2(float(i), float(j)) - 1.5) * uStep;
            vec3 c = texture2D(uTexture, (uMat * vec4(p, 0.0, 1.0)).xy).rgb;
            sum += dot(c, vec3(0.299, 0.587, 0.114));
        }
    }
    float g = sum / 16.0;
    gl_FragColor = vec4(g, g, g, 1.0);
}
"""
    // GLES 3.1 compute shader: sums tile columns and rows directly from the analysis FBO texture
    // without atomics, shrinking per-frame CPU readback from ~170 KB RGBA to ~5.6 KB of ints.
    const val PROFILE_COMPUTE = """#version 310 es
precision highp float;
precision highp int;
layout(local_size_x = 64) in;
layout(binding = 0) uniform highp sampler2D uTex;
layout(std430, binding = 0) writeonly buffer Profiles {
    int sums[];
};
uniform int uW;
uniform int uH;
uniform int uGx;
uniform int uGy;
uniform int uTw;
uniform int uTh;
void main() {
    int id = int(gl_GlobalInvocationID.x);
    int colCount = uGy * uW;
    int rowCount = uGx * uH;
    if (id < colCount) {
        int ty = id / uW;
        int x = id - ty * uW;
        int s = 0;
        if (x < uGx * uTw) {
            int y0 = ty * uTh;
            int y1 = y0 + uTh;
            for (int y = y0; y < y1; y++) {
                s += int(texelFetch(uTex, ivec2(x, y), 0).r * 255.0 + 0.5);
            }
        }
        sums[id] = s;
    } else {
        int rId = id - colCount;
        if (rId < rowCount) {
            int tx = rId / uH;
            int y = rId - tx * uH;
            int s = 0;
            if (y < uGy * uTh) {
                int x0 = tx * uTw;
                int x1 = x0 + uTw;
                for (int x = x0; x < x1; x++) {
                    s += int(texelFetch(uTex, ivec2(x, y), 0).r * 255.0 + 0.5);
                }
            }
            sums[id] = s;
        }
    }
}
"""
}
