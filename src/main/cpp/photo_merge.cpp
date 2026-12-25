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

void superResStripImpl(
    const int32_t* const* frames,
    const float* frameW,
    int m,
    int w,
    int ph,
    int yOffset,
    int outRows,
    const float* weights,
    int32_t* out
) {
    const int nPix = w * ph;
    std::vector<float> yBuf(nPix);
    std::vector<float> cbBuf(nPix);
    std::vector<float> crBuf(nPix);
    std::vector<float> tmpY(nPix);

    const int32_t* ref = frames[0];
    for (int i = 0; i < nPix; ++i) {
        const uint32_t c0 = static_cast<uint32_t>(ref[i]);
        const int r0 = static_cast<int>((c0 >> 16) & 255u);
        const int g0 = static_cast<int>((c0 >> 8) & 255u);
        const int b0 = static_cast<int>(c0 & 255u);
        float sr = static_cast<float>(r0) * 2.0f;
        float sg = static_cast<float>(g0) * 2.0f;
        float sb = static_cast<float>(b0) * 2.0f;
        float ws = 2.0f;
        for (int k = 1; k < m; ++k) {
            const uint32_t ck = static_cast<uint32_t>(frames[k][i]);
            const int rk = static_cast<int>((ck >> 16) & 255u);
            const int gk = static_cast<int>((ck >> 8) & 255u);
            const int bk = static_cast<int>(ck & 255u);
            const int d = std::max(std::abs(rk - r0), std::max(std::abs(gk - g0), std::abs(bk - b0)));
            const float wt = weights[d] * frameW[k];
            if (wt > 0.0f) {
                sr += static_cast<float>(rk) * wt;
                sg += static_cast<float>(gk) * wt;
                sb += static_cast<float>(bk) * wt;
                ws += wt;
            }
        }
        const float invWs = 1.0f / ws;
        const float r = sr * invWs;
        const float g = sg * invWs;
        const float b = sb * invWs;
        const float yv = 0.299f * r + 0.587f * g + 0.114f * b;
        yBuf[i] = yv;
        cbBuf[i] = (b - yv) * 0.564f;
        crBuf[i] = (r - yv) * 0.713f;
    }

    float* curY = yBuf.data();
    float* nextY = tmpY.data();
    constexpr int passRad[2] = {1, 2};
    constexpr float passGain[2] = {0.50f, 0.85f};
    constexpr float passClamp[2] = {18.0f, 28.0f};
    constexpr float passThresh[2] = {1.5f, 2.0f};
    for (int pass = 0; pass < 2; ++pass) {
        const int rad = passRad[pass];
        const float gain = passGain[pass];
        const float lim = passClamp[pass];
        const float thresh = passThresh[pass];
        for (int y = 0; y < ph; ++y) {
            const int ym = std::max(0, y - rad) * w;
            const int yc = y * w;
            const int yp = std::min(ph - 1, y + rad) * w;
            for (int x = 0; x < w; ++x) {
                const int xm = std::max(0, x - rad);
                const int xp = std::min(w - 1, x + rad);
                const int idx = yc + x;
                const float c = curY[idx];
                const float blur = (4.0f * c + curY[yc + xm] + curY[yc + xp] + curY[ym + x] + curY[yp + x]) * 0.125f;
                const float diff = c - blur;
                const float boost = (std::fabs(diff) > thresh) ? clampFloat(diff * gain, -lim, lim) : 0.0f;
                nextY[idx] = clampFloat(c + boost, 0.0f, 255.0f);
            }
        }
        std::swap(curY, nextY);
    }

    // After two swaps curY points back to yBuf.data(), matching hdrmerge.kt.
    for (int r = 0; r < outRows; ++r) {
        const int ly = yOffset + r;
        const int ym4 = std::max(0, ly - 4) * w;
        const int yc = ly * w;
        const int yp4 = std::min(ph - 1, ly + 4) * w;
        const int ym2 = std::max(0, ly - 2) * w;
        const int yp2 = std::min(ph - 1, ly + 2) * w;
        int32_t* dstRow = out + r * w;
        for (int x = 0; x < w; ++x) {
            const int i = yc + x;
            const int xm4 = std::max(0, x - 4);
            const int xp4 = std::min(w - 1, x + 4);
            const int xm2 = std::max(0, x - 2);
            const int xp2 = std::min(w - 1, x + 2);

            const float yNow = curY[i];
            const float yWide = (2.0f * yNow + curY[yc + xm4] + curY[yc + xp4] + curY[ym4 + x] + curY[yp4 + x]) / 6.0f;
            const float dWide = yNow - yWide;
            const float yFinal = clampFloat(
                yNow + ((std::fabs(dWide) > 3.5f) ? clampFloat(dWide * 0.22f, -14.0f, 14.0f) : 0.0f),
                0.0f,
                255.0f
            );

            const float yRef = curY[i];
            float sCb = cbBuf[i] * 2.0f;
            float sCr = crBuf[i] * 2.0f;
            float cw = 2.0f;
            const int n1 = yc + xm2;
            if (std::fabs(curY[n1] - yRef) < 18.0f) { sCb += cbBuf[n1]; sCr += crBuf[n1]; cw += 1.0f; }
            const int n2 = yc + xp2;
            if (std::fabs(curY[n2] - yRef) < 18.0f) { sCb += cbBuf[n2]; sCr += crBuf[n2]; cw += 1.0f; }
            const int n3 = ym2 + x;
            if (std::fabs(curY[n3] - yRef) < 18.0f) { sCb += cbBuf[n3]; sCr += crBuf[n3]; cw += 1.0f; }
            const int n4 = yp2 + x;
            if (std::fabs(curY[n4] - yRef) < 18.0f) { sCb += cbBuf[n4]; sCr += crBuf[n4]; cw += 1.0f; }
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
    jfloatArray frameW,
    jint w,
    jint ph,
    jint yOffset,
    jint outRows,
    jfloatArray weights,
    jintArray out
) {
    if (framesArr == nullptr || frameW == nullptr || weights == nullptr || out == nullptr) return;
    if (w <= 0 || ph <= 0 || outRows <= 0 || yOffset < 0 || yOffset + outRows > ph) return;
    const jsize m = env->GetArrayLength(framesArr);
    const jsize nPix = w * ph;
    if (m <= 0 || env->GetArrayLength(frameW) < m || env->GetArrayLength(weights) < 256 ||
        env->GetArrayLength(out) < w * outRows) {
        return;
    }

    std::vector<jintArray> handles(static_cast<size_t>(m), nullptr);
    for (jsize k = 0; k < m; ++k) {
        handles[k] = static_cast<jintArray>(env->GetObjectArrayElement(framesArr, k));
        if (handles[k] == nullptr || env->GetArrayLength(handles[k]) < nPix) return;
    }

    std::vector<jint*> ptrs(static_cast<size_t>(m), nullptr);
    bool ok = true;
    for (jsize k = 0; k < m; ++k) {
        ptrs[k] = env->GetIntArrayElements(handles[k], nullptr);
        if (ptrs[k] == nullptr) { ok = false; break; }
    }
    jfloat* fwPtr = ok ? env->GetFloatArrayElements(frameW, nullptr) : nullptr;
    jfloat* wPtr = (ok && fwPtr != nullptr) ? env->GetFloatArrayElements(weights, nullptr) : nullptr;
    jint* outPtr = (ok && wPtr != nullptr) ? env->GetIntArrayElements(out, nullptr) : nullptr;

    if (ok && fwPtr != nullptr && wPtr != nullptr && outPtr != nullptr) {
        std::vector<const int32_t*> rawFrames(static_cast<size_t>(m));
        for (jsize k = 0; k < m; ++k) rawFrames[k] = reinterpret_cast<const int32_t*>(ptrs[k]);
        superResStripImpl(
            rawFrames.data(), fwPtr, static_cast<int>(m),
            w, ph, yOffset, outRows,
            wPtr, reinterpret_cast<int32_t*>(outPtr)
        );
    }

    if (outPtr != nullptr) env->ReleaseIntArrayElements(out, outPtr, 0);
    if (wPtr != nullptr) env->ReleaseFloatArrayElements(weights, wPtr, JNI_ABORT);
    if (fwPtr != nullptr) env->ReleaseFloatArrayElements(frameW, fwPtr, JNI_ABORT);
    for (jsize k = m - 1; k >= 0; --k) {
        if (ptrs[k] != nullptr) env->ReleaseIntArrayElements(handles[k], ptrs[k], JNI_ABORT);
    }
}
