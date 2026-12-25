// Native still-photo fusion, burst stacking, and super-resolution kernels.
#include <jni.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include "steady_common.h"

using namespace steady_internal;

namespace {

inline float lumaF(float r, float g, float b) {
    return 0.2126f * r + 0.7152f * g + 0.0722f * b;
}

void edgeBlurImpl(
    float* wDark,
    float* wBright,
    const float* guide,
    int bw,
    int bh,
    int radius,
    int passes
) {
    const int n = bw * bh;
    const int kSpan = 2 * radius + 1;
    std::vector<float> sp(static_cast<size_t>(kSpan) * kSpan);
    for (int dy = -radius; dy <= radius; ++dy) {
        for (int dx = -radius; dx <= radius; ++dx) {
            sp[(dy + radius) * kSpan + (dx + radius)] = std::exp(-static_cast<float>(dx * dx + dy * dy) * 0.08f);
        }
    }

    // exp(-dg^2 * 180) drops below 3e-10 for |dg| >= 0.35; LUT avoids ~95M exp() calls on 12.5 MP.
    constexpr int kLutSize = 512;
    constexpr float kMaxDg = 0.35f;
    constexpr float kInvStep = static_cast<float>(kLutSize - 1) / kMaxDg;
    float rangeLut[kLutSize];
    for (int i = 0; i < kLutSize; ++i) {
        const float dg = static_cast<float>(i) / kInvStep;
        rangeLut[i] = std::exp(-dg * dg * 180.0f);
    }

    std::vector<float> outD(n);
    std::vector<float> outB(n);
    const unsigned hw = std::thread::hardware_concurrency();
    const int numThreads = (n >= 4096) ? static_cast<int>(std::min(4u, std::max(1u, hw))) : 1;

    auto blurRows = [&](int yStart, int yEnd) {
        for (int y = yStart; y < yEnd; ++y) {
            const int rowOff = y * bw;
            for (int x = 0; x < bw; ++x) {
                const float g0 = guide[rowOff + x];
                float sumD = 0.0f;
                float sumB = 0.0f;
                float ws = 0.0f;
                for (int dy = -radius; dy <= radius; ++dy) {
                    const int ny = clampInt(y + dy, 0, bh - 1) * bw;
                    const float* spRow = sp.data() + (dy + radius) * kSpan;
                    for (int dx = -radius; dx <= radius; ++dx) {
                        const int idx = ny + clampInt(x + dx, 0, bw - 1);
                        const float adg = std::fabs(guide[idx] - g0);
                        if (adg >= kMaxDg) continue;
                        const float wgt = spRow[dx + radius] * rangeLut[static_cast<int>(adg * kInvStep + 0.5f)];
                        sumD += wDark[idx] * wgt;
                        sumB += wBright[idx] * wgt;
                        ws += wgt;
                    }
                }
                const float invWs = (ws > 0.0f) ? (1.0f / ws) : 0.0f;
                outD[rowOff + x] = sumD * invWs;
                outB[rowOff + x] = sumB * invWs;
            }
        }
    };

    for (int p = 0; p < passes; ++p) {
        if (numThreads <= 1) {
            blurRows(0, bh);
        } else {
            std::vector<std::thread> workers;
            workers.reserve(static_cast<size_t>(numThreads - 1));
            for (int t = 1; t < numThreads; ++t) {
                const int ys = (bh * t) / numThreads;
                const int ye = (bh * (t + 1)) / numThreads;
                workers.emplace_back(blurRows, ys, ye);
            }
            blurRows(0, bh / numThreads);
            for (auto& th : workers) th.join();
        }
        std::memcpy(wDark, outD.data(), static_cast<size_t>(n) * sizeof(float));
        std::memcpy(wBright, outB.data(), static_cast<size_t>(n) * sizeof(float));
    }
}

inline float srgbToLinScalar(float u) {
    return (u <= 0.04045f) ? (u * (1.0f / 12.92f)) : std::pow((u + 0.055f) * (1.0f / 1.055f), 2.4f);
}

struct SrgbLuts {
    static constexpr int kEncSize = 4096;
    static constexpr float kEncMin = 0.0031308f;
    static constexpr float kEncScale = static_cast<float>(kEncSize) / (1.0f - kEncMin);
    float toLin[256];
    uint8_t toSrgb[kEncSize + 1];

    SrgbLuts() {
        for (int v = 0; v < 256; ++v) {
            toLin[v] = srgbToLinScalar(static_cast<float>(v) * (1.0f / 255.0f));
        }
        for (int i = 0; i <= kEncSize; ++i) {
            const float l = kEncMin + (1.0f - kEncMin) * (static_cast<float>(i) / static_cast<float>(kEncSize));
            const float u = 1.055f * std::pow(l, 1.0f / 2.4f) - 0.055f;
            toSrgb[i] = static_cast<uint8_t>(clampInt(static_cast<int>(u * 255.0f + 0.5f), 0, 255));
        }
    }

    inline uint8_t encode(float l) const {
        if (l <= 0.0f) return 0u;
        if (l >= 1.0f) return 255u;
        if (l <= kEncMin) return static_cast<uint8_t>(clampInt(static_cast<int>(l * (12.92f * 255.0f) + 0.5f), 0, 255));
        const int idx = clampInt(static_cast<int>((l - kEncMin) * kEncScale + 0.5f), 0, kEncSize);
        return toSrgb[idx];
    }
};

const SrgbLuts& srgbLuts() {
    static const SrgbLuts kLuts;
    return kLuts;
}

// Solves c > 0 for C1-continuous photographic log-shoulder: (1 - K) * c = ln(1 + c * (W - K)).
float solveShoulderC(float knee, float whitePt) {
    if (whitePt <= 1.001f) return 0.0f;
    float lo = 1e-4f;
    float hi = 64.0f;
    const float span = whitePt - knee;
    const float head = 1.0f - knee;
    for (int iter = 0; iter < 40; ++iter) {
        const float mid = 0.5f * (lo + hi);
        if (head * mid < std::log(1.0f + mid * span)) lo = mid;
        else hi = mid;
    }
    return 0.5f * (lo + hi);
}

// Linearized exposure-aware HDR strip fusion with per-pixel motion/chromaticity deghosting
// and C1 photographic log-shoulder highlight compression.
// Convention (keeps JNI ABI unchanged): darkLift[1..255] = srgbToLin(v/255) * darkGain (so [255] == darkGain),
// and darkLift[0] = -brightGain (< 0). Falls back cleanly if a legacy [0..1] LUT is passed.
void hdrFuseStripImpl(
    const int32_t* px0,
    const int32_t* pxDark,
    const int32_t* pxBright,
    int w,
    int h,
    int y0,
    int y1,
    int lw,
    int lh,
    const float* wDark,
    const float* wBright,
    const float* darkLift,
    int32_t* out
) {
    constexpr float kInv255 = 1.0f / 255.0f;
    constexpr float kKnee = 0.55f;  // ~sRGB 196/255: leaves midtones untouched (C1 slope=1 at knee)
    const SrgbLuts& luts = srgbLuts();

    const bool hasLinearMeta = (darkLift[0] < -0.5f);
    const float darkGain = clampFloat(darkLift[255], 1.0f, 16.0f);
    const float brightGain = hasLinearMeta ? clampFloat(-darkLift[0], 1.0f, 16.0f) : 4.0f;
    const float invBrightGain = 1.0f / brightGain;

    // Precompute 1024-entry shoulder LUT on [kKnee, whitePt] so highlight tone-mapping needs zero logf() per pixel.
    const bool useShoulder = (pxDark != nullptr && darkGain > 1.05f);
    const float whitePt = useShoulder ? std::max(1.25f, darkGain) : 1.0f;
    constexpr int kShSize = 1024;
    float shLut[kShSize + 1];
    float shInvSpan = 0.0f;
    if (useShoulder) {
        const float span = whitePt - kKnee;
        shInvSpan = static_cast<float>(kShSize) / span;
        const float c = solveShoulderC(kKnee, whitePt);
        const float invDen = 1.0f / std::log(1.0f + c * span);
        for (int i = 0; i <= kShSize; ++i) {
            const float dx = span * (static_cast<float>(i) / static_cast<float>(kShSize));
            shLut[i] = kKnee + (1.0f - kKnee) * (std::log(1.0f + c * dx) * invDen);
        }
    }

    auto applyShoulder = [&](float v) -> float {
        if (!useShoulder || v <= kKnee) return v;
        if (v >= whitePt) return 1.0f;
        const float pos = (v - kKnee) * shInvSpan;
        const int idx = std::min(kShSize - 1, static_cast<int>(pos));
        const float frac = pos - static_cast<float>(idx);
        return shLut[idx] + (shLut[idx + 1] - shLut[idx]) * frac;
    };

    std::vector<int> xi(w);
    std::vector<int> xi1(w);
    std::vector<float> xt(w);
    const float maxLw = static_cast<float>(lw - 1);
    const float maxLh = static_cast<float>(lh - 1);
    for (int x = 0; x < w; ++x) {
        const float f = clampFloat((x + 0.5f) * static_cast<float>(lw) / static_cast<float>(w) - 0.5f, 0.0f, maxLw);
        const int i0 = static_cast<int>(std::floor(f));
        xi[x] = i0;
        xi1[x] = std::min(i0 + 1, lw - 1);
        xt[x] = f - static_cast<float>(i0);
    }

    for (int y = y0; y < y1; ++y) {
        const float f = clampFloat((y + 0.5f) * static_cast<float>(lh) / static_cast<float>(h) - 0.5f, 0.0f, maxLh);
        const int iy = static_cast<int>(std::floor(f));
        const int iy1 = std::min(iy + 1, lh - 1);
        const float ty = f - static_cast<float>(iy);
        const float omtY = 1.0f - ty;
        const int o = (y - y0) * w;
        const int r0 = iy * lw;
        const int r1 = iy1 * lw;
        for (int x = 0; x < w; ++x) {
            const int a = xi[x];
            const int b = xi1[x];
            const float tx = xt[x];
            const float omtX = 1.0f - tx;
            const float w00 = omtX * omtY;
            const float w10 = tx * omtY;
            const float w01 = omtX * ty;
            const float w11 = tx * ty;
            const int p00 = r0 + a;
            const int p10 = r0 + b;
            const int p01 = r1 + a;
            const int p11 = r1 + b;

            const uint32_t c0 = static_cast<uint32_t>(px0[o + x]);
            const uint32_t r0u = (c0 >> 16) & 255u;
            const uint32_t g0u = (c0 >> 8) & 255u;
            const uint32_t b0u = c0 & 255u;
            const float r0s = static_cast<float>(r0u) * kInv255;
            const float g0s = static_cast<float>(g0u) * kInv255;
            const float b0s = static_cast<float>(b0u) * kInv255;
            const float max0s = std::max(r0s, std::max(g0s, b0s));
            const float l0s = lumaF(r0s, g0s, b0s);

            const float lin0R = luts.toLin[r0u];
            const float lin0G = luts.toLin[g0u];
            const float lin0B = luts.toLin[b0u];
            const float y0Lin = lumaF(lin0R, lin0G, lin0B);

            float hdrR = lin0R;
            float hdrG = lin0G;
            float hdrB = lin0B;
            bool touched = false;

            // 1. Highlight recovery from darker shot (-EV) in linear light with deghosting.
            if (pxDark != nullptr && max0s > 0.66f) {
                const float wd = wDark[p00] * w00 + wDark[p10] * w10 + wDark[p01] * w01 + wDark[p11] * w11;
                if (wd > 0.002f) {
                    const uint32_t cd = static_cast<uint32_t>(pxDark[o + x]);
                    const uint32_t rdu = (cd >> 16) & 255u;
                    const uint32_t gdu = (cd >> 8) & 255u;
                    const uint32_t bdu = cd & 255u;
                    const float dR = luts.toLin[rdu] * darkGain;
                    const float dG = luts.toLin[gdu] * darkGain;
                    const float dB = luts.toLin[bdu] * darkGain;
                    const float yD = lumaF(dR, dG, dB);

                    // Deghost 1A: reject dark moving object stepping in front of a bright highlight.
                    const float dropRatio = yD / std::max(y0Lin, 0.02f);
                    float gDark = smoothstepF(0.42f, 0.72f, dropRatio);

                    // Deghost 1B: where shot 0 is not yet fully clipped, reject bright/colored moving objects.
                    const float unclipped = 1.0f - smoothstepF(0.86f, 0.98f, max0s);
                    if (unclipped > 0.01f && gDark > 0.002f) {
                        const float hiGate = 1.0f - smoothstepF(1.75f, 3.00f, dropRatio);
                        const float s0Sum = lin0R + lin0G + lin0B + 1e-4f;
                        const float sDSum = dR + dG + dB + 1e-4f;
                        const float cDiff = std::fabs(lin0R / s0Sum - dR / sDSum) +
                                            std::fabs(lin0G / s0Sum - dG / sDSum) +
                                            std::fabs(lin0B / s0Sum - dB / sDSum);
                        const float chGate = 1.0f - smoothstepF(0.22f, 0.50f, cDiff);
                        const float uGate = hiGate * chGate;
                        gDark *= (1.0f - unclipped) + unclipped * uGate;
                    }

                    // Deghost 1C: check individually unclipped channels (catches colored ghost over partial-clip sunset).
                    if (gDark > 0.002f) {
                        auto checkCh = [&](float s0Ch, float l0Ch, float dCh) {
                            if (s0Ch < 0.85f) {
                                const float hiLim = l0Ch * 2.2f + 0.08f;
                                if (dCh > hiLim) {
                                    gDark *= (1.0f - smoothstepF(hiLim, hiLim * 1.7f + 0.06f, dCh));
                                }
                                const float loLim = l0Ch * 0.42f - 0.03f;
                                if (dCh < loLim) {
                                    gDark *= smoothstepF(std::max(0.0f, loLim * 0.4f), loLim, dCh);
                                }
                            }
                        };
                        checkCh(r0s, lin0R, dR);
                        checkCh(g0s, lin0G, dG);
                        checkCh(b0s, lin0B, dB);
                    }

                    const float pixGate = smoothstepF(0.68f, 0.94f, max0s);
                    const float wEff = wd * pixGate * gDark;
                    if (wEff > 0.002f) {
                        hdrR += (dR - hdrR) * wEff;
                        hdrG += (dG - hdrG) * wEff;
                        hdrB += (dB - hdrB) * wEff;
                        touched = true;
                    }
                }
            }

            // 2. Shadow recovery from brighter shot (+EV) in linear light with deghosting + black-preserving lift.
            if (pxBright != nullptr && l0s < 0.31f) {
                const float wb = wBright[p00] * w00 + wBright[p10] * w10 + wBright[p01] * w01 + wBright[p11] * w11;
                if (wb > 0.002f) {
                    const uint32_t cb = static_cast<uint32_t>(pxBright[o + x]);
                    const uint32_t rbu = (cb >> 16) & 255u;
                    const uint32_t gbu = (cb >> 8) & 255u;
                    const uint32_t bbu = cb & 255u;
                    const float maxBs = static_cast<float>(std::max(rbu, std::max(gbu, bbu))) * kInv255;

                    const float bR = luts.toLin[rbu] * invBrightGain;
                    const float bG = luts.toLin[gbu] * invBrightGain;
                    const float bB = luts.toLin[bbu] * invBrightGain;
                    const float yB = lumaF(bR, bG, bB);

                    // Deghost 2A: bright shot clipped white inside a dark shadow = bright moving ghost.
                    float gBright = 1.0f - smoothstepF(0.86f, 0.98f, maxBs);
                    // Deghost 2B: linear radiance consistency with 0.006 quantization floor.
                    if (gBright > 0.002f) {
                        const float ratio = (yB + 0.006f) / (y0Lin + 0.006f);
                        const float hiGate = 1.0f - smoothstepF(1.85f, 3.20f, ratio);
                        const float loGate = smoothstepF(0.25f, 0.50f, ratio);
                        gBright *= hiGate * loGate;
                    }
                    // Deghost 2C: chromaticity consistency above deep shadow noise floor.
                    if (gBright > 0.002f && y0Lin > 0.012f && yB > 0.012f) {
                        const float s0Sum = lin0R + lin0G + lin0B + 1e-4f;
                        const float sBSum = bR + bG + bB + 1e-4f;
                        const float cDiff = std::fabs(lin0R / s0Sum - bR / sBSum) +
                                            std::fabs(lin0G / s0Sum - bG / sBSum) +
                                            std::fabs(lin0B / s0Sum - bB / sBSum);
                        gBright *= (1.0f - smoothstepF(0.28f, 0.60f, cDiff));
                    }

                    const float pixGate = 1.0f - smoothstepF(0.04f, 0.30f, l0s);
                    const float wEff = wb * pixGate * gBright;
                    if (wEff > 0.002f) {
                        // Replace noisy 8-bit shot-0 shadow with clean exposure-matched linear shadow, then lift gently.
                        const float cleanR = hdrR + (bR - hdrR) * wEff;
                        const float cleanG = hdrG + (bG - hdrG) * wEff;
                        const float cleanB = hdrB + (bB - hdrB) * wEff;
                        const float yClean = lumaF(cleanR, cleanG, cleanB);
                        const float lift = 1.0f + wEff * 1.15f * (1.0f - smoothstepF(0.0f, 0.10f, yClean));
                        hdrR = cleanR * lift;
                        hdrG = cleanG * lift;
                        hdrB = cleanB * lift;
                        touched = true;
                    }
                }
            }

            // 3. Hue-preserving photographic shoulder compression (strictly monotonic above kKnee).
            const float mIn = std::max(hdrR, std::max(hdrG, hdrB));
            if (useShoulder && mIn > kKnee) {
                const float yIn = lumaF(hdrR, hdrG, hdrB);
                if (yIn > kKnee) {
                    const float yOut = applyShoulder(yIn);
                    const float sc = yOut / yIn;
                    hdrR *= sc;
                    hdrG *= sc;
                    hdrB *= sc;
                    const float mScaled = std::max(hdrR, std::max(hdrG, hdrB));
                    if (mScaled > 1.0f && mScaled > yOut + 1e-5f) {
                        const float desat = (1.0f - yOut) / (mScaled - yOut);
                        hdrR = yOut + (hdrR - yOut) * desat;
                        hdrG = yOut + (hdrG - yOut) * desat;
                        hdrB = yOut + (hdrB - yOut) * desat;
                    }
                } else if (mIn > 1.0f) {
                    // Vivid saturated color with yIn <= kKnee but one channel > 1.0: compress peak smoothly.
                    const float mOut = applyShoulder(mIn);
                    const float desat = (mOut - yIn) / std::max(1e-5f, mIn - yIn);
                    hdrR = yIn + (hdrR - yIn) * desat;
                    hdrG = yIn + (hdrG - yIn) * desat;
                    hdrB = yIn + (hdrB - yIn) * desat;
                }
                touched = true;
            }

            if (!touched) {
                out[o + x] = static_cast<int32_t>(c0 | (255u << 24));
            } else {
                const uint32_t ir = luts.encode(hdrR);
                const uint32_t ig = luts.encode(hdrG);
                const uint32_t ib = luts.encode(hdrB);
                out[o + x] = static_cast<int32_t>((255u << 24) | (ir << 16) | (ig << 8) | ib);
            }
        }
    }
}

void burstMergeStripImpl(
    const int32_t* const* frames,
    int m,
    int count,
    const float* weights,
    int32_t* out
) {
    const int32_t* ref = frames[0];
    for (int i = 0; i < count; ++i) {
        const uint32_t c0 = static_cast<uint32_t>(ref[i]);
        const int r0 = static_cast<int>((c0 >> 16) & 255u);
        const int g0 = static_cast<int>((c0 >> 8) & 255u);
        const int b0 = static_cast<int>(c0 & 255u);
        float sr = static_cast<float>(r0);
        float sg = static_cast<float>(g0);
        float sb = static_cast<float>(b0);
        float ws = 1.0f;
        for (int k = 1; k < m; ++k) {
            const uint32_t ck = static_cast<uint32_t>(frames[k][i]);
            const int rk = static_cast<int>((ck >> 16) & 255u);
            const int gk = static_cast<int>((ck >> 8) & 255u);
            const int bk = static_cast<int>(ck & 255u);
            const int d = std::max(std::abs(rk - r0), std::max(std::abs(gk - g0), std::abs(bk - b0)));
            const float wt = weights[d];
            if (wt > 0.0f) {
                sr += static_cast<float>(rk) * wt;
                sg += static_cast<float>(gk) * wt;
                sb += static_cast<float>(bk) * wt;
                ws += wt;
            }
        }
        const float invWs = 1.0f / ws;
        const int ir = clampInt(static_cast<int>(sr * invWs + 0.5f), 0, 255);
        const int ig = clampInt(static_cast<int>(sg * invWs + 0.5f), 0, 255);
        const int ib = clampInt(static_cast<int>(sb * invWs + 0.5f), 0, 255);
        out[i] = static_cast<int32_t>((255u << 24) | (static_cast<uint32_t>(ir) << 16) |
                                      (static_cast<uint32_t>(ig) << 8) | static_cast<uint32_t>(ib));
    }
}

// Separable 3x3 binomial forward PSF ([0.25, 0.5, 0.25] H then V) on the 2x HR luma grid.
void blurHrBinomial(const float* src, float* tmp, float* dst, int hrW, int hrH) {
    for (int y = 0; y < hrH; ++y) {
        const float* s = src + static_cast<size_t>(y) * hrW;
        float* t = tmp + static_cast<size_t>(y) * hrW;
        if (hrW == 1) {
            t[0] = s[0];
        } else {
            t[0] = 0.75f * s[0] + 0.25f * s[1];
            for (int x = 1; x < hrW - 1; ++x) {
                t[x] = 0.25f * s[x - 1] + 0.50f * s[x] + 0.25f * s[x + 1];
            }
            t[hrW - 1] = 0.25f * s[hrW - 2] + 0.75f * s[hrW - 1];
        }
    }
    for (int y = 0; y < hrH; ++y) {
        const float* r0 = tmp + static_cast<size_t>(std::max(0, y - 1)) * hrW;
        const float* r1 = tmp + static_cast<size_t>(y) * hrW;
        const float* r2 = tmp + static_cast<size_t>(std::min(hrH - 1, y + 1)) * hrW;
        float* d = dst + static_cast<size_t>(y) * hrW;
        int x = 0;
#if STEADY_HAS_NEON
        const float32x4_t c25 = vdupq_n_f32(0.25f);
        const float32x4_t c50 = vdupq_n_f32(0.50f);
        for (; x + 4 <= hrW; x += 4) {
            float32x4_t v = vmulq_f32(vld1q_f32(r1 + x), c50);
            v = vmlaq_f32(v, vaddq_f32(vld1q_f32(r0 + x), vld1q_f32(r2 + x)), c25);
            vst1q_f32(d + x, v);
        }
#endif
        for (; x < hrW; ++x) {
            d[x] = 0.25f * (r0[x] + r2[x]) + 0.50f * r1[x];
        }
    }
}

// Genuine 2x Multi-Frame Super-Resolution (MFSR) strip reconstruction from unwarped raw frames:
//  1. Directly scatters raw unwarped subpixel samples onto a 2x finer HR luma grid using a sharp 2x2
//     bilinear splat (zero bilinear pre-warp blur, zero holes even at zero shift, 4x fewer writes than 4x4).
//  2. Gates moving objects by comparing each frame pixel against bilinearly interpolated ref luma with
//     2x2-max local-gradient tolerance so sharp 1-px edges keep full weight while ghosts are dropped.
//  3. Runs 2 fast passes of noise-cored Iterative Back-Projection (IBP) on the 2x HR luma grid using
//     cached subpixel HR coordinates (zero per-iteration warp/grid math) and NEON separable binomial PSF.
//  4. Downsamples 2x HR luma cleanly with a centered 4-tap [-1, 9, 9, -1]/16 kernel and merges
//     edge-guided denoised 1x chroma back into ARGB output.
void superResStripImpl(
    const int32_t* const* frames,
    const int32_t* s0Arr,
    const int32_t* s1Arr,
    const float* frameW,
    int m,
    int w,
    int h,
    int py0,
    int py1,
    int y0,
    int y1,
    int gridCols,
    int gridRows,
    const float* dxGrids,
    const float* dyGrids,
    int32_t* out
) {
    const int ph = py1 - py0;
    const int outRows = y1 - y0;
    const int hrW = w * 2;
    const int hrH = ph * 2;
    const int nPix = w * ph;
    const int hrPix = hrW * hrH;
    const int gridN = gridCols * gridRows;

    // Extract reference strip (frame 0) luma + chroma and local luma gradient for edge-aware deghosting.
    std::vector<float> refY(static_cast<size_t>(nPix));
    std::vector<float> cbSum(static_cast<size_t>(nPix));
    std::vector<float> crSum(static_cast<size_t>(nPix));
    std::vector<float> cW(static_cast<size_t>(nPix), 2.0f);

    const int32_t* refRaw = frames[0];
    const int refOff = (py0 - s0Arr[0]) * w;
    for (int i = 0; i < nPix; ++i) {
        const uint32_t c = static_cast<uint32_t>(refRaw[refOff + i]);
        const float r = static_cast<float>((c >> 16) & 255u);
        const float g = static_cast<float>((c >> 8) & 255u);
        const float b = static_cast<float>(c & 255u);
        const float yv = 0.299f * r + 0.587f * g + 0.114f * b;
        refY[i] = yv;
        cbSum[i] = (b - yv) * (0.564f * 2.0f);
        crSum[i] = (r - yv) * (0.713f * 2.0f);
    }

    std::vector<float> refGrad(static_cast<size_t>(nPix), 0.0f);
    for (int y = 0; y < ph; ++y) {
        const int row = y * w;
        const int rowN = std::min(ph - 1, y + 1) * w;
        for (int x = 0; x < w; ++x) {
            const int xn = std::min(w - 1, x + 1);
            const float gx = std::fabs(refY[row + xn] - refY[row + x]);
            const float gy = std::fabs(refY[rowN + x] - refY[row + x]);
            refGrad[row + x] = std::max(gx, gy);
        }
    }

    // 2x HR luma accumulators and compact valid-sample cache for fast IBP passes.
    std::vector<float> hrSum(static_cast<size_t>(hrPix), 0.0f);
    std::vector<float> hrWt(static_cast<size_t>(hrPix), 0.0f);

    struct CachedSample {
        uint32_t hrIdx;  // y0i * hrW + x0i (top-left of 2x2 HR cell)
        uint8_t wx;      // 0..255 fractional X weight
        uint8_t wy;      // 0..255 fractional Y weight
        uint8_t yVal;    // observed luma 0..255
        uint8_t wEff;    // robustness * frameW scaled 1..255
    };
    std::vector<CachedSample> shiftedSamples;
    if (m > 1) shiftedSamples.reserve(static_cast<size_t>(m - 1) * static_cast<size_t>(nPix));

    // Pass 1A: Fast exact 2x2 splat for reference frame (k = 0) at (2*x + 0.5, 2*y + 0.5) -> w = 0.25 * fw0.
    const float fw0 = std::max(0.5f, frameW[0]);
    const float w0Corner = 0.25f * fw0;
    for (int y = 0; y < ph; ++y) {
        const float* rRow = refY.data() + static_cast<size_t>(y) * w;
        float* s0 = hrSum.data() + static_cast<size_t>(y * 2) * hrW;
        float* s1 = s0 + hrW;
        float* wt0 = hrWt.data() + static_cast<size_t>(y * 2) * hrW;
        float* wt1 = wt0 + hrW;
        for (int x = 0; x < w; ++x) {
            const float vw = rRow[x] * w0Corner;
            const int hx = x * 2;
            s0[hx]     += vw; wt0[hx]     += w0Corner;
            s0[hx + 1] += vw; wt0[hx + 1] += w0Corner;
            s1[hx]     += vw; wt1[hx]     += w0Corner;
            s1[hx + 1] += vw; wt1[hx + 1] += w0Corner;
        }
    }

    // Pass 1B: Direct unwarped 2x2 bilinear splat for shifted frames (k = 1..m-1) with edge-aware deghosting.
    const float maxColF = static_cast<float>(gridCols - 1);
    const float maxRowF = static_cast<float>(gridRows - 1);
    const float maxW1 = static_cast<float>(w - 1) - 1e-3f;
    const float maxPh1 = static_cast<float>(ph - 1) - 1e-3f;
    const float maxHrX = static_cast<float>(hrW - 1) - 1e-3f;
    const float maxHrY = static_cast<float>(hrH - 1) - 1e-3f;
    std::vector<int> xi0(static_cast<size_t>(w));
    std::vector<int> xi1(static_cast<size_t>(w));
    std::vector<float> xt(static_cast<size_t>(w));
    std::vector<float> rowDx(static_cast<size_t>(gridCols));
    std::vector<float> rowDy(static_cast<size_t>(gridCols));

    for (int k = 1; k < m; ++k) {
        const int fS0 = s0Arr[k];
        const int fS1 = s1Arr[k];
        const int fRows = fS1 - fS0;
        if (fRows <= 0) continue;

        const float* fdx = dxGrids + static_cast<size_t>(k) * gridN;
        const float* fdy = dyGrids + static_cast<size_t>(k) * gridN;
        float sumGx = 0.0f, sumGy = 0.0f;
        for (int t = 0; t < gridN; ++t) { sumGx += fdx[t]; sumGy += fdy[t]; }
        const float gx = sumGx / static_cast<float>(gridN);
        const float gy = sumGy / static_cast<float>(gridN);

        for (int x = 0; x < w; ++x) {
            const float u = clampFloat((static_cast<float>(x) - gx + 0.5f) * static_cast<float>(gridCols) / static_cast<float>(w) - 0.5f, 0.0f, maxColF);
            const int i0 = static_cast<int>(std::floor(u));
            xi0[x] = i0;
            xi1[x] = std::min(i0 + 1, gridCols - 1);
            xt[x] = u - static_cast<float>(i0);
        }

        const int32_t* rawK = frames[k];
        const float fwk = frameW[k];

        for (int r = 0; r < fRows; ++r) {
            const int sy = fS0 + r;
            const float v = clampFloat((static_cast<float>(sy) - gy + 0.5f) * static_cast<float>(gridRows) / static_cast<float>(h) - 0.5f, 0.0f, maxRowF);
            const int yi0 = static_cast<int>(std::floor(v));
            const int yi1 = std::min(yi0 + 1, gridRows - 1);
            const float ty = v - static_cast<float>(yi0);
            const float omtY = 1.0f - ty;
            const int gr0 = yi0 * gridCols;
            const int gr1 = yi1 * gridCols;
            for (int c = 0; c < gridCols; ++c) {
                rowDx[c] = fdx[gr0 + c] * omtY + fdx[gr1 + c] * ty;
                rowDy[c] = fdy[gr0 + c] * omtY + fdy[gr1 + c] * ty;
            }

            const int32_t* srcRow = rawK + static_cast<size_t>(r) * w;
            const float syF = static_cast<float>(sy);

            for (int sx = 0; sx < w; ++sx) {
                const int a = xi0[sx];
                const int b = xi1[sx];
                const float tx = xt[sx];
                const float dxf = rowDx[a] + (rowDx[b] - rowDx[a]) * tx;
                const float dyf = rowDy[a] + (rowDy[b] - rowDy[a]) * tx;

                const float rx = static_cast<float>(sx) - dxf;
                const float lry = (syF - dyf) - static_cast<float>(py0);
                if (rx < 0.0f || rx > maxW1 || lry < 0.0f || lry > maxPh1) continue;

                const uint32_t ck = static_cast<uint32_t>(srcRow[sx]);
                const float rk = static_cast<float>((ck >> 16) & 255u);
                const float gk = static_cast<float>((ck >> 8) & 255u);
                const float bk = static_cast<float>(ck & 255u);
                const float yk = 0.299f * rk + 0.587f * gk + 0.114f * bk;

                // Bilinear reference lookup + 2x2-max gradient tolerance (preserves sharp 1-px subpixel edges).
                const int ix0 = static_cast<int>(rx);
                const int iy0 = static_cast<int>(lry);
                const int ix1 = std::min(w - 1, ix0 + 1);
                const int iy1 = std::min(ph - 1, iy0 + 1);
                const float fx = rx - static_cast<float>(ix0);
                const float fy = lry - static_cast<float>(iy0);
                const float omx = 1.0f - fx;
                const float omy = 1.0f - fy;
                const int row0 = iy0 * w;
                const int row1 = iy1 * w;
                const float refInterp =
                    refY[row0 + ix0] * (omx * omy) + refY[row0 + ix1] * (fx * omy) +
                    refY[row1 + ix0] * (omx * fy)  + refY[row1 + ix1] * (fx * fy);

                const float gLoc = std::max(
                    std::max(refGrad[row0 + ix0], refGrad[row0 + ix1]),
                    std::max(refGrad[row1 + ix0], refGrad[row1 + ix1])
                );
                const float tol = 16.0f + 0.55f * gLoc;
                const float diff = std::fabs(yk - refInterp);
                float rob = 0.0f;
                if (diff <= tol) {
                    rob = 1.0f;
                } else if (diff < tol * 2.5f) {
                    const float u = (diff - tol) / (tol * 1.5f);
                    const float s = 1.0f - u * u;
                    rob = s * s;
                }
                const float wEff = rob * fwk;
                if (wEff <= 0.004f) continue;

                // Direct 2x2 bilinear scatter onto 2x HR luma grid
                const float hx = clampFloat(rx * 2.0f + 0.5f, 0.0f, maxHrX);
                const float hy = clampFloat(lry * 2.0f + 0.5f, 0.0f, maxHrY);
                const int x0i = static_cast<int>(hx);
                const int y0i = static_cast<int>(hy);
                const float wx = hx - static_cast<float>(x0i);
                const float wy = hy - static_cast<float>(y0i);
                const float omhx = 1.0f - wx;
                const float omhy = 1.0f - wy;
                const size_t hr0 = static_cast<size_t>(y0i) * hrW + x0i;
                const size_t hr1 = hr0 + hrW;
                const float w00 = wEff * omhx * omhy;
                const float w10 = wEff * wx * omhy;
                const float w01 = wEff * omhx * wy;
                const float w11 = wEff * wx * wy;
                hrSum[hr0]     += yk * w00; hrWt[hr0]     += w00;
                hrSum[hr0 + 1] += yk * w10; hrWt[hr0 + 1] += w10;
                hrSum[hr1]     += yk * w01; hrWt[hr1]     += w01;
                hrSum[hr1 + 1] += yk * w11; hrWt[hr1 + 1] += w11;

                shiftedSamples.push_back(CachedSample{
                    static_cast<uint32_t>(hr0),
                    static_cast<uint8_t>(clampInt(static_cast<int>(wx * 255.0f + 0.5f), 0, 255)),
                    static_cast<uint8_t>(clampInt(static_cast<int>(wy * 255.0f + 0.5f), 0, 255)),
                    static_cast<uint8_t>(clampInt(static_cast<int>(yk + 0.5f), 0, 255)),
                    static_cast<uint8_t>(clampInt(static_cast<int>(wEff * 255.0f + 0.5f), 1, 255)),
                });

                // Accumulate chroma on 1x grid at nearest aligned pixel.
                const int ncx = clampInt(static_cast<int>(rx + 0.5f), 0, w - 1);
                const int ncy = clampInt(static_cast<int>(lry + 0.5f), 0, ph - 1);
                const int ci = ncy * w + ncx;
                cbSum[ci] += (bk - yk) * 0.564f * wEff;
                crSum[ci] += (rk - yk) * 0.713f * wEff;
                cW[ci] += wEff;
            }
        }
    }

    // Normalize initial 2x HR luma grid (hrSum becomes hrY in-place).
    for (int i = 0; i < hrPix; ++i) {
        hrSum[i] = (hrWt[i] > 1e-6f) ? (hrSum[i] / hrWt[i]) : 0.0f;
    }

    // Measure subpixel phase diversity across shifted frames (0 = integer/tripod, 0.5 = half-pixel handheld).
    float maxSubpx = 0.0f;
    for (int k = 1; k < m; ++k) {
        const float* fdx = dxGrids + static_cast<size_t>(k) * gridN;
        const float* fdy = dyGrids + static_cast<size_t>(k) * gridN;
        for (int t = 0; t < gridN; ++t) {
            const float fx = std::fabs(fdx[t] - std::round(fdx[t]));
            const float fy = std::fabs(fdy[t] - std::round(fdy[t]));
            if (fx > maxSubpx) maxSubpx = fx;
            if (fy > maxSubpx) maxSubpx = fy;
        }
    }
    const float subpxAlpha = smoothstepF(0.08f, 0.30f, maxSubpx);

    // Pass 2: 2 fast iterations of Iterative Back-Projection (IBP) on the 2x HR luma grid.
    // Reuses total splat weights hrWt as the fixed denominator and cores the averaged multi-frame update
    // so agreeing frames always damp noisy outliers while true subpixel edges converge cleanly.
    std::vector<float> hrSim(static_cast<size_t>(hrPix));
    std::vector<float> errSum(static_cast<size_t>(hrPix));
    const float ibpStep = 0.72f + 0.16f * subpxAlpha;
    const float updCore = 3.2f;
    constexpr float kInv255 = 1.0f / 255.0f;

    for (int iter = 0; iter < 2; ++iter) {
        // Use errSum temporarily as separable blur scratch buffer, then zero it.
        blurHrBinomial(hrSum.data(), errSum.data(), hrSim.data(), hrW, hrH);
        std::fill(errSum.begin(), errSum.end(), 0.0f);

        // Reference frame back-projection: exact 2x2 cell average at (2*x, 2*y) — zero coordinate math!
        for (int y = 0; y < ph; ++y) {
            const float* rRow = refY.data() + static_cast<size_t>(y) * w;
            const size_t hrRow0 = static_cast<size_t>(y * 2) * hrW;
            const size_t hrRow1 = hrRow0 + hrW;
            const float* sim0 = hrSim.data() + hrRow0;
            const float* sim1 = hrSim.data() + hrRow1;
            float* es0 = errSum.data() + hrRow0;
            float* es1 = errSum.data() + hrRow1;
            for (int x = 0; x < w; ++x) {
                const int hx = x * 2;
                const float simV = 0.25f * (sim0[hx] + sim0[hx + 1] + sim1[hx] + sim1[hx + 1]);
                const float rw = clampFloat(rRow[x] - simV, -32.0f, 32.0f) * w0Corner;
                es0[hx]     += rw;
                es0[hx + 1] += rw;
                es1[hx]     += rw;
                es1[hx + 1] += rw;
            }
        }

        // Shifted frames back-projection over flat cached samples (zero grid/floor/clamp math!)
        const float* simPtr = hrSim.data();
        float* esPtr = errSum.data();
        for (const CachedSample& cs : shiftedSamples) {
            const size_t hr0 = cs.hrIdx;
            const size_t hr1 = hr0 + hrW;
            const float wx = static_cast<float>(cs.wx) * kInv255;
            const float wy = static_cast<float>(cs.wy) * kInv255;
            const float omx = 1.0f - wx;
            const float omy = 1.0f - wy;
            const float c00 = omx * omy;
            const float c10 = wx * omy;
            const float c01 = omx * wy;
            const float c11 = wx * wy;
            const float simV = simPtr[hr0] * c00 + simPtr[hr0 + 1] * c10 + simPtr[hr1] * c01 + simPtr[hr1 + 1] * c11;
            const float res = clampFloat(static_cast<float>(cs.yVal) - simV, -32.0f, 32.0f);
            const float rw = res * (static_cast<float>(cs.wEff) * kInv255);
            esPtr[hr0]     += rw * c00;
            esPtr[hr0 + 1] += rw * c10;
            esPtr[hr1]     += rw * c01;
            esPtr[hr1 + 1] += rw * c11;
        }

        for (int i = 0; i < hrPix; ++i) {
            const float wTot = hrWt[i];
            if (wTot > 1e-4f) {
                const float denom = std::max(wTot, 0.25f);
                const float u = errSum[i] / denom;
                const float au = std::fabs(u);
                if (au > updCore) {
                    const float cored = (u > 0.0f) ? (au - updCore) : -(au - updCore);
                    hrSum[i] = clampFloat(hrSum[i] + ibpStep * cored, 0.0f, 255.0f);
                }
            }
        }
    }

    // Pass 3: Phase-adaptive centered 4-tap downsample [-cE, 0.5+cE, 0.5+cE, -cE] of 2x HR luma -> 1x strip:
    //  - Exact 2x2 box (cE=0) on zero-shift tripod stacks (zero overshoot on 2x2 constant cells).
    //  - Crisp 4-tap Lanczos-like resample (cE=0.055) when subpixel phase diversity populates the 2x HR grid.
    const float cEdge = 0.055f * subpxAlpha;
    const float cMid = 0.5f + cEdge;
    const int yOffset = y0 - py0;
    const int yNeed0 = std::max(0, yOffset - 2);
    const int yNeed1 = std::min(ph, yOffset + outRows + 2);
    const int hyNeed0 = std::max(0, yNeed0 * 2 - 1);
    const int hyNeed1 = std::min(hrH, yNeed1 * 2 + 1);

    std::vector<float> yHoriz(static_cast<size_t>(w) * hrH);
    for (int hy = hyNeed0; hy < hyNeed1; ++hy) {
        const float* s = hrSum.data() + static_cast<size_t>(hy) * hrW;
        float* d = yHoriz.data() + static_cast<size_t>(hy) * w;
        for (int x = 0; x < w; ++x) {
            const int i1 = x * 2;
            const int i0 = std::max(0, i1 - 1);
            const int i2 = i1 + 1;
            const int i3 = std::min(hrW - 1, i1 + 2);
            d[x] = cMid * (s[i1] + s[i2]) - cEdge * (s[i0] + s[i3]);
        }
    }

    std::vector<float> yOut(static_cast<size_t>(nPix), 0.0f);
    for (int y = yNeed0; y < yNeed1; ++y) {
        const int r1 = y * 2;
        const int r0 = std::max(0, r1 - 1);
        const int r2 = r1 + 1;
        const int r3 = std::min(hrH - 1, r1 + 2);
        const float* s0 = yHoriz.data() + static_cast<size_t>(r0) * w;
        const float* s1 = yHoriz.data() + static_cast<size_t>(r1) * w;
        const float* s2 = yHoriz.data() + static_cast<size_t>(r2) * w;
        const float* s3 = yHoriz.data() + static_cast<size_t>(r3) * w;
        float* d = yOut.data() + static_cast<size_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            d[x] = clampFloat(cMid * (s1[x] + s2[x]) - cEdge * (s0[x] + s3[x]), 0.0f, 255.0f);
        }
    }

    // Normalize 1x chroma accumulators in-place.
    for (int i = 0; i < nPix; ++i) {
        const float invW = 1.0f / cW[i];
        cbSum[i] *= invW;
        crSum[i] *= invW;
    }

    // Pack output rows y0..y1 with edge-guided chroma denoise (reduces zoomed shadow color noise).
    for (int r = 0; r < outRows; ++r) {
        const int ly = yOffset + r;
        const int ym2 = std::max(0, ly - 2) * w;
        const int yc = ly * w;
        const int yp2 = std::min(ph - 1, ly + 2) * w;
        int32_t* dstRow = out + static_cast<size_t>(r) * w;
        for (int x = 0; x < w; ++x) {
            const int i = yc + x;
            const int xm2 = std::max(0, x - 2);
            const int xp2 = std::min(w - 1, x + 2);
            const float yFinal = yOut[i];

            float sCb = cbSum[i] * 2.0f;
            float sCr = crSum[i] * 2.0f;
            float cw = 2.0f;
            const int n1 = yc + xm2;
            if (std::fabs(yOut[n1] - yFinal) < 18.0f) { sCb += cbSum[n1]; sCr += crSum[n1]; cw += 1.0f; }
            const int n2 = yc + xp2;
            if (std::fabs(yOut[n2] - yFinal) < 18.0f) { sCb += cbSum[n2]; sCr += crSum[n2]; cw += 1.0f; }
            const int n3 = ym2 + x;
            if (std::fabs(yOut[n3] - yFinal) < 18.0f) { sCb += cbSum[n3]; sCr += crSum[n3]; cw += 1.0f; }
            const int n4 = yp2 + x;
            if (std::fabs(yOut[n4] - yFinal) < 18.0f) { sCb += cbSum[n4]; sCr += crSum[n4]; cw += 1.0f; }
            const float cb = sCb / cw;
            const float cr = sCr / cw;

            const int ir = clampInt(static_cast<int>(yFinal + cr * 1.403f + 0.5f), 0, 255);
            const int ig = clampInt(static_cast<int>(yFinal - cb * 0.344f - cr * 0.714f + 0.5f), 0, 255);
            const int ib = clampInt(static_cast<int>(yFinal + cb * 1.773f + 0.5f), 0, 255);
            dstRow[x] = static_cast<int32_t>((255u << 24) | (static_cast<uint32_t>(ir) << 16) |
                                             (static_cast<uint32_t>(ig) << 8) | static_cast<uint32_t>(ib));
        }
    }
}
}  // namespace

extern "C" JNIEXPORT void JNICALL
Java_app_steady_NativeCore_nativeEdgeBlur(
    JNIEnv* env,
    jobject /* thiz */,
    jfloatArray wDark,
    jfloatArray wBright,
    jfloatArray guide,
    jint bw,
    jint bh,
    jint radius,
    jint passes
) {
    if (wDark == nullptr || wBright == nullptr || guide == nullptr) return;
    if (bw <= 0 || bh <= 0 || radius < 0 || passes <= 0) return;
    const jsize n = bw * bh;
    if (env->GetArrayLength(wDark) < n || env->GetArrayLength(wBright) < n || env->GetArrayLength(guide) < n) return;

    // Copy via standard JNI array access so worker threads never sit inside a GC-pinned critical section.
    std::vector<float> d(n);
    std::vector<float> b(n);
    std::vector<float> g(n);
    env->GetFloatArrayRegion(wDark, 0, n, d.data());
    env->GetFloatArrayRegion(wBright, 0, n, b.data());
    env->GetFloatArrayRegion(guide, 0, n, g.data());

    edgeBlurImpl(d.data(), b.data(), g.data(), bw, bh, radius, passes);

    env->SetFloatArrayRegion(wDark, 0, n, d.data());
    env->SetFloatArrayRegion(wBright, 0, n, b.data());
}

extern "C" JNIEXPORT void JNICALL
Java_app_steady_NativeCore_nativeHdrFuseStrip(
    JNIEnv* env,
    jobject /* thiz */,
    jintArray px0,
    jintArray pxDark,
    jintArray pxBright,
    jint w,
    jint h,
    jint y0,
    jint y1,
    jint lw,
    jint lh,
    jfloatArray wDark,
    jfloatArray wBright,
    jfloatArray darkLift,
    jintArray out
) {
    if (px0 == nullptr || wDark == nullptr || wBright == nullptr || darkLift == nullptr || out == nullptr) return;
    if (w <= 0 || h <= 0 || y1 <= y0 || lw <= 0 || lh <= 0) return;
    const jsize pix = w * (y1 - y0);
    const jsize lowN = lw * lh;
    if (env->GetArrayLength(px0) < pix || env->GetArrayLength(out) < pix) return;
    if (pxDark != nullptr && env->GetArrayLength(pxDark) < pix) return;
    if (pxBright != nullptr && env->GetArrayLength(pxBright) < pix) return;
    if (env->GetArrayLength(wDark) < lowN || env->GetArrayLength(wBright) < lowN || env->GetArrayLength(darkLift) < 256) return;

    jint* p0 = env->GetIntArrayElements(px0, nullptr);
    jint* pD = pxDark != nullptr ? env->GetIntArrayElements(pxDark, nullptr) : nullptr;
    jint* pB = pxBright != nullptr ? env->GetIntArrayElements(pxBright, nullptr) : nullptr;
    jfloat* wd = env->GetFloatArrayElements(wDark, nullptr);
    jfloat* wb = env->GetFloatArrayElements(wBright, nullptr);
    jfloat* dl = env->GetFloatArrayElements(darkLift, nullptr);
    jint* pOut = env->GetIntArrayElements(out, nullptr);

    if (p0 != nullptr && (pxDark == nullptr || pD != nullptr) && (pxBright == nullptr || pB != nullptr) &&
        wd != nullptr && wb != nullptr && dl != nullptr && pOut != nullptr) {
        hdrFuseStripImpl(
            reinterpret_cast<const int32_t*>(p0),
            reinterpret_cast<const int32_t*>(pD),
            reinterpret_cast<const int32_t*>(pB),
            w, h, y0, y1, lw, lh,
            wd, wb, dl,
            reinterpret_cast<int32_t*>(pOut)
        );
    }

    if (pOut != nullptr) env->ReleaseIntArrayElements(out, pOut, 0);
    if (dl != nullptr) env->ReleaseFloatArrayElements(darkLift, dl, JNI_ABORT);
    if (wb != nullptr) env->ReleaseFloatArrayElements(wBright, wb, JNI_ABORT);
    if (wd != nullptr) env->ReleaseFloatArrayElements(wDark, wd, JNI_ABORT);
    if (pB != nullptr) env->ReleaseIntArrayElements(pxBright, pB, JNI_ABORT);
    if (pD != nullptr) env->ReleaseIntArrayElements(pxDark, pD, JNI_ABORT);
    if (p0 != nullptr) env->ReleaseIntArrayElements(px0, p0, JNI_ABORT);
}

extern "C" JNIEXPORT void JNICALL
Java_app_steady_NativeCore_nativeBurstMergeStrip(
    JNIEnv* env,
    jobject /* thiz */,
    jobjectArray framesArr,
    jint count,
    jfloatArray weights,
    jintArray out
) {
    if (framesArr == nullptr || weights == nullptr || out == nullptr || count <= 0) return;
    const jsize m = env->GetArrayLength(framesArr);
    if (m <= 0 || env->GetArrayLength(weights) < 256 || env->GetArrayLength(out) < count) return;

    std::vector<jintArray> handles(static_cast<size_t>(m), nullptr);
    for (jsize k = 0; k < m; ++k) {
        handles[k] = static_cast<jintArray>(env->GetObjectArrayElement(framesArr, k));
        if (handles[k] == nullptr || env->GetArrayLength(handles[k]) < count) return;
    }

    std::vector<jint*> ptrs(static_cast<size_t>(m), nullptr);
    bool ok = true;
    for (jsize k = 0; k < m; ++k) {
        ptrs[k] = env->GetIntArrayElements(handles[k], nullptr);
        if (ptrs[k] == nullptr) { ok = false; break; }
    }
    jfloat* wPtr = ok ? env->GetFloatArrayElements(weights, nullptr) : nullptr;
    jint* outPtr = (ok && wPtr != nullptr) ? env->GetIntArrayElements(out, nullptr) : nullptr;

    if (ok && wPtr != nullptr && outPtr != nullptr) {
        std::vector<const int32_t*> rawFrames(static_cast<size_t>(m));
        for (jsize k = 0; k < m; ++k) rawFrames[k] = reinterpret_cast<const int32_t*>(ptrs[k]);
        burstMergeStripImpl(rawFrames.data(), static_cast<int>(m), count, wPtr, reinterpret_cast<int32_t*>(outPtr));
    }

    if (outPtr != nullptr) env->ReleaseIntArrayElements(out, outPtr, 0);
    if (wPtr != nullptr) env->ReleaseFloatArrayElements(weights, wPtr, JNI_ABORT);
    for (jsize k = m - 1; k >= 0; --k) {
        if (ptrs[k] != nullptr) env->ReleaseIntArrayElements(handles[k], ptrs[k], JNI_ABORT);
    }
}

extern "C" JNIEXPORT void JNICALL
Java_app_steady_NativeCore_nativeSuperResStrip(
    JNIEnv* env,
    jobject /* thiz */,
    jobjectArray framesArr,
    jintArray s0Arr,
    jintArray s1Arr,
    jfloatArray frameW,
    jint w,
    jint h,
    jint py0,
    jint py1,
    jint y0,
    jint y1,
    jint gridCols,
    jint gridRows,
    jfloatArray dxGrids,
    jfloatArray dyGrids,
    jintArray out
) {
    if (framesArr == nullptr || s0Arr == nullptr || s1Arr == nullptr || frameW == nullptr ||
        dxGrids == nullptr || dyGrids == nullptr || out == nullptr) {
        return;
    }
    if (w <= 0 || h <= 0 || py1 <= py0 || y1 <= y0 || y0 < py0 || y1 > py1 || gridCols <= 0 || gridRows <= 0) return;
    const jsize m = env->GetArrayLength(framesArr);
    const jsize gridN = gridCols * gridRows;
    if (m <= 0 || env->GetArrayLength(s0Arr) < m || env->GetArrayLength(s1Arr) < m ||
        env->GetArrayLength(frameW) < m || env->GetArrayLength(dxGrids) < m * gridN ||
        env->GetArrayLength(dyGrids) < m * gridN || env->GetArrayLength(out) < w * (y1 - y0)) {
        return;
    }

    jint* s0Ptr = env->GetIntArrayElements(s0Arr, nullptr);
    jint* s1Ptr = s0Ptr != nullptr ? env->GetIntArrayElements(s1Arr, nullptr) : nullptr;
    if (s0Ptr == nullptr || s1Ptr == nullptr) {
        if (s1Ptr != nullptr) env->ReleaseIntArrayElements(s1Arr, s1Ptr, JNI_ABORT);
        if (s0Ptr != nullptr) env->ReleaseIntArrayElements(s0Arr, s0Ptr, JNI_ABORT);
        return;
    }

    std::vector<jintArray> handles(static_cast<size_t>(m), nullptr);
    bool ok = (s0Ptr[0] <= py0 && s1Ptr[0] >= py1);
    for (jsize k = 0; ok && k < m; ++k) {
        handles[k] = static_cast<jintArray>(env->GetObjectArrayElement(framesArr, k));
        const jint fRows = s1Ptr[k] - s0Ptr[k];
        if (handles[k] == nullptr || fRows <= 0 || env->GetArrayLength(handles[k]) < w * fRows) {
            ok = false;
        }
    }

    std::vector<jint*> ptrs(static_cast<size_t>(m), nullptr);
    for (jsize k = 0; ok && k < m; ++k) {
        ptrs[k] = env->GetIntArrayElements(handles[k], nullptr);
        if (ptrs[k] == nullptr) ok = false;
    }
    jfloat* fwPtr = ok ? env->GetFloatArrayElements(frameW, nullptr) : nullptr;
    jfloat* dxPtr = (ok && fwPtr != nullptr) ? env->GetFloatArrayElements(dxGrids, nullptr) : nullptr;
    jfloat* dyPtr = (ok && dxPtr != nullptr) ? env->GetFloatArrayElements(dyGrids, nullptr) : nullptr;
    jint* outPtr = (ok && dyPtr != nullptr) ? env->GetIntArrayElements(out, nullptr) : nullptr;

    if (ok && fwPtr != nullptr && dxPtr != nullptr && dyPtr != nullptr && outPtr != nullptr) {
        std::vector<const int32_t*> rawFrames(static_cast<size_t>(m));
        for (jsize k = 0; k < m; ++k) rawFrames[k] = reinterpret_cast<const int32_t*>(ptrs[k]);
        superResStripImpl(
            rawFrames.data(),
            reinterpret_cast<const int32_t*>(s0Ptr),
            reinterpret_cast<const int32_t*>(s1Ptr),
            fwPtr,
            static_cast<int>(m),
            w, h, py0, py1, y0, y1,
            gridCols, gridRows,
            dxPtr, dyPtr,
            reinterpret_cast<int32_t*>(outPtr)
        );
    }

    if (outPtr != nullptr) env->ReleaseIntArrayElements(out, outPtr, 0);
    if (dyPtr != nullptr) env->ReleaseFloatArrayElements(dyGrids, dyPtr, JNI_ABORT);
    if (dxPtr != nullptr) env->ReleaseFloatArrayElements(dxGrids, dxPtr, JNI_ABORT);
    if (fwPtr != nullptr) env->ReleaseFloatArrayElements(frameW, fwPtr, JNI_ABORT);
    for (jsize k = m - 1; k >= 0; --k) {
        if (ptrs[k] != nullptr) env->ReleaseIntArrayElements(handles[k], ptrs[k], JNI_ABORT);
    }
    env->ReleaseIntArrayElements(s1Arr, s1Ptr, JNI_ABORT);
    env->ReleaseIntArrayElements(s0Arr, s0Ptr, JNI_ABORT);
}
