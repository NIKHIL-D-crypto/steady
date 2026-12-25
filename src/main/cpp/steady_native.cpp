#include <jni.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <unistd.h>
#include <vector>

#if __has_include(<vulkan/vulkan.h>)
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#define STEADY_HAS_VULKAN_HEADER 1
#else
#define STEADY_HAS_VULKAN_HEADER 0
#endif

#include "steady_common.h"

using namespace steady_internal;

namespace {

inline const char* compiledAbi() {
#if defined(__aarch64__)
    return "arm64-v8a";
#elif defined(__arm__)
    return "armeabi-v7a";
#elif defined(__x86_64__)
    return "x86_64";
#elif defined(__i386__)
    return "x86";
#else
    return "unknown";
#endif
}


// Converts packed little-endian ARGB (0xAARRGGBB -> bytes B, G, R, A) to Rec.709 luma:
// (R * 54 + G * 183 + B * 19) >> 8, matching hdrmerge.kt bit-for-bit.
void argbToGreyImpl(const int32_t* src, uint8_t* dst, int32_t count) {
    int32_t i = 0;
#if STEADY_HAS_NEON
    const uint8x8_t wB = vdup_n_u8(19);
    const uint8x8_t wG = vdup_n_u8(183);
    const uint8x8_t wR = vdup_n_u8(54);
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(src);
    for (; i + 8 <= count; i += 8) {
        uint8x8x4_t px = vld4_u8(bytes + i * 4);
        uint16x8_t acc = vmull_u8(px.val[2], wR);
        acc = vmlal_u8(acc, px.val[1], wG);
        acc = vmlal_u8(acc, px.val[0], wB);
        vst1_u8(dst + i, vshrn_n_u16(acc, 8));
    }
#endif
    for (; i < count; ++i) {
        const uint32_t c = static_cast<uint32_t>(src[i]);
        const uint32_t r = (c >> 16) & 255u;
        const uint32_t g = (c >> 8) & 255u;
        const uint32_t b = c & 255u;
        dst[i] = static_cast<uint8_t>((r * 54u + g * 183u + b * 19u) >> 8);
    }
}

void accumulateLowImpl(
    const int32_t* src,
    int w,
    int y0,
    int y1,
    int block,
    int lw,
    float* low
) {
    constexpr float kInv255 = 1.0f / 255.0f;
    for (int yy = y0; yy < y1; ++yy) {
        const int rowBase = (yy / block) * lw;
        const int32_t* row = src + (yy - y0) * w;
        for (int x = 0; x < w; ++x) {
            const uint32_t c = static_cast<uint32_t>(row[x]);
            const int idx = (rowBase + x / block) * 3;
            low[idx] += static_cast<float>((c >> 16) & 255u) * kInv255;
            low[idx + 1] += static_cast<float>((c >> 8) & 255u) * kInv255;
            low[idx + 2] += static_cast<float>(c & 255u) * kInv255;
        }
    }
}


}  // namespace

namespace steady_internal {

GreyLevel halveGrey(const uint8_t* src, int w, int h) {
    const int nw = w / 2;
    const int nh = h / 2;
    GreyLevel out{nw, nh, std::vector<uint8_t>(static_cast<size_t>(nw) * nh)};
    for (int y = 0; y < nh; ++y) {
        const uint8_t* r0 = src + (2 * y) * w;
        const uint8_t* r1 = r0 + w;
        uint8_t* dst = out.g.data() + y * nw;
        int x = 0;
#if STEADY_HAS_NEON
        for (; x + 8 <= nw; x += 8) {
            const uint8x16_t a0 = vld1q_u8(r0 + 2 * x);
            const uint8x16_t a1 = vld1q_u8(r1 + 2 * x);
            const uint16x8_t sum = vaddq_u16(vpaddlq_u8(a0), vpaddlq_u8(a1));
            vst1_u8(dst + x, vshrn_n_u16(sum, 2));
        }
#endif
        for (; x < nw; ++x) {
            const int i = 2 * x;
            dst[x] = static_cast<uint8_t>((r0[i] + r0[i + 1] + r1[i] + r1[i + 1]) >> 2);
        }
    }
    return out;
}

}  // namespace steady_internal

namespace {

int medianByteImpl(const uint8_t* g, int len) {
    int hist[256] = {};
    for (int i = 0; i < len; ++i) {
        hist[g[i]]++;
    }
    int acc = 0;
    for (int v = 0; v < 256; ++v) {
        acc += hist[v];
        if (acc * 2 >= len) return v;
    }
    return 128;
}

int mtbMismatchImpl(
    const uint8_t* a,
    const uint8_t* b,
    int w,
    int h,
    int am,
    int bm,
    int dx,
    int dy
) {
    const int step = (w > 1200) ? 2 : 1;
    int err = 0;
    const int yStart = std::max(0, -dy);
    const int yEnd = std::min(h, h - dy);
    const int xStart = std::max(0, -dx);
    const int xEnd = std::min(w, w - dx);
    for (int y = yStart; y < yEnd; y += step) {
        const uint8_t* ra = a + y * w;
        const uint8_t* rb = b + (y + dy) * w + dx;
        for (int x = xStart; x < xEnd; x += step) {
            const int va = ra[x];
            const int vb = rb[x];
            if (std::abs(va - am) > 4 && std::abs(vb - bm) > 4 && ((va > am) != (vb > bm))) {
                err++;
            }
        }
    }
    return err;
}

}  // namespace

namespace steady_internal {

void alignGreyImpl(const uint8_t* ref, const uint8_t* img, int w, int h, int& outDx, int& outDy) {
    std::vector<GreyLevel> ra;
    std::vector<GreyLevel> ia;
    // Level 0 uses the caller's pointers directly to avoid copying the full-res greyscale frame.
    int curW = w;
    int curH = h;
    int levels = 1;
    while (std::min(curW, curH) >= 128 && levels < 8) {
        const uint8_t* prevR = ra.empty() ? ref : ra.back().g.data();
        const uint8_t* prevI = ia.empty() ? img : ia.back().g.data();
        ra.push_back(halveGrey(prevR, curW, curH));
        ia.push_back(halveGrey(prevI, curW, curH));
        curW = ra.back().w;
        curH = ra.back().h;
        levels++;
    }

    int dx = 0;
    int dy = 0;
    for (int lv = levels - 1; lv >= 0; --lv) {
        if (lv < levels - 1) {
            dx *= 2;
            dy *= 2;
        }
        const uint8_t* rPtr = (lv == 0) ? ref : ra[lv - 1].g.data();
        const uint8_t* iPtr = (lv == 0) ? img : ia[lv - 1].g.data();
        const int lw = (lv == 0) ? w : ra[lv - 1].w;
        const int lh = (lv == 0) ? h : ra[lv - 1].h;
        const int rm = medianByteImpl(rPtr, lw * lh);
        const int im = medianByteImpl(iPtr, lw * lh);
        int best = mtbMismatchImpl(rPtr, iPtr, lw, lh, rm, im, dx, dy);
        int bx = dx;
        int by = dy;
        for (int oy = -1; oy <= 1; ++oy) {
            for (int ox = -1; ox <= 1; ++ox) {
                if (ox == 0 && oy == 0) continue;
                const int e = mtbMismatchImpl(rPtr, iPtr, lw, lh, rm, im, dx + ox, dy + oy);
                if (e < best) {
                    best = e;
                    bx = dx + ox;
                    by = dy + oy;
                }
            }
        }
        dx = bx;
        dy = by;
    }
    outDx = dx;
    outDy = dy;
}

}  // namespace steady_internal

namespace {

// Solves a 3x3 linear system A*x = b via Cramer's rule for affine tile-field fitting.
bool solve3x3(const double a[3][3], const double b[3], double x[3]) {
    const double det =
        a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) -
        a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) +
        a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    if (std::fabs(det) < 1e-6) return false;
    const double invDet = 1.0 / det;
    for (int col = 0; col < 3; ++col) {
        double m[3][3];
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) m[r][c] = (c == col) ? b[r] : a[r][c];
        }
        const double d =
            m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
            m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
            m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        x[col] = d * invDet;
    }
    return true;
}

// Builds a monotonic 256-entry histogram-CDF LUT mapping img intensities onto ref's tone curve
// when exposures differ (HDR brackets); stays identity when exposures match (burst stacks).
bool buildExposureLut(
    const uint8_t* ref,
    const uint8_t* img,
    int len,
    uint8_t (&lut)[256]
) {
    int histR[256] = {};
    int histI[256] = {};
    int64_t sumR = 0;
    int64_t sumI = 0;
    for (int i = 0; i < len; ++i) {
        const uint8_t r = ref[i];
        const uint8_t v = img[i];
        histR[r]++;
        histI[v]++;
        sumR += r;
        sumI += v;
    }
    const double meanDiff = (len > 0) ? std::fabs(static_cast<double>(sumR - sumI) / static_cast<double>(len)) : 0.0;
    if (meanDiff < 8.0) {
        for (size_t v = 0; v < 256; ++v) lut[v] = static_cast<uint8_t>(v);
        return false;
    }
    int cdfR[256];
    int cdfI[256];
    int accR = 0;
    int accI = 0;
    for (size_t v = 0; v < 256; ++v) {
        accR += histR[v];
        accI += histI[v];
        cdfR[v] = accR;
        cdfI[v] = accI;
    }
    int rIdx = 0;
    for (size_t v = 0; v < 256; ++v) {
        const int target = cdfI[v];
        while (rIdx < 255 && cdfR[rIdx] < target) rIdx++;
        lut[v] = static_cast<uint8_t>(rIdx);
    }
    return true;
}

void alignTilesImpl(
    const uint8_t* ref,
    const uint8_t* img,
    int w,
    int h,
    int gx,
    int gy,
    float* outDx,
    float* outDy
) {
    constexpr int cols = 4;
    constexpr int rows = 3;
    constexpr int kTiles = cols * rows;
    constexpr int kMaxLocalQ = 6;    // +/-24 full-res px coarse search
    constexpr int kMaxLocalPx = 28;  // +/-28 full-res px final clamp

    const GreyLevel r1 = halveGrey(ref, w, h);
    const GreyLevel r2 = halveGrey(r1.g.data(), r1.w, r1.h);
    const GreyLevel i1 = halveGrey(img, w, h);
    const GreyLevel i2 = halveGrey(i1.g.data(), i1.w, i1.h);

    uint8_t iLut[256];
    const bool diffExposure = buildExposureLut(r2.g.data(), i2.g.data(), r2.w * r2.h, iLut);

    auto tileCost = [&](const uint8_t* rBuf, const uint8_t* iBuf, int lw, int lh,
                        int tx, int ty, int sdx, int sdy, int step, bool useL2) -> double {
        const int tw = lw / cols;
        const int th = lh / rows;
        const int pad = std::max(4, std::min(16, std::min(tw, th) / 10));
        const int x0 = tx * tw + pad;
        const int x1 = std::min(lw - pad, (tx + 1) * tw - pad);
        const int y0 = ty * th + pad;
        const int y1 = std::min(lh - pad, (ty + 1) * th - pad);
        if (x1 <= x0 || y1 <= y0) return 1e300;

        const int yStart = std::max(y0, -sdy);
        const int yEnd = std::min(y1, lh - sdy);
        const int xStart = std::max(x0, -sdx);
        const int xEnd = std::min(x1, lw - sdx);
        int64_t sum = 0;
        int64_t cnt = 0;
        for (int y = yStart; y < yEnd; y += step) {
            const uint8_t* ra = rBuf + static_cast<size_t>(y) * lw;
            const uint8_t* rb = iBuf + static_cast<size_t>(y + sdy) * lw + sdx;
            for (int x = xStart; x < xEnd; x += step) {
                const uint8_t va = ra[x];
                const uint8_t vbRaw = rb[x];
                if (diffExposure && (va < 6 || va > 249 || vbRaw < 6 || vbRaw > 249)) continue;
                const int d = static_cast<int>(va) - static_cast<int>(diffExposure ? iLut[vbRaw] : vbRaw);
                sum += useL2 ? (d * d) : std::abs(d);
                cnt++;
            }
        }
        return (cnt > 24) ? (static_cast<double>(sum) / static_cast<double>(cnt)) : 1e300;
    };

    float mDx[kTiles];
    float mDy[kTiles];
    double tileConf[kTiles]{};
    bool measured[kTiles]{};
    int measuredCount = 0;

    const int b2x = static_cast<int>(std::lround(gx * 0.25f));
    const int b2y = static_cast<int>(std::lround(gy * 0.25f));
    const int b1x = static_cast<int>(std::lround(gx * 0.5f));
    const int b1y = static_cast<int>(std::lround(gy * 0.5f));
    const int stepL2 = (r2.w >= 640) ? 2 : 1;
    const int stepL1 = (r1.w >= 1200) ? 3 : 2;
    const int stepL0 = (w >= 2400) ? 4 : 2;

    for (int ty = 0; ty < rows; ++ty) {
        for (int tx = 0; tx < cols; ++tx) {
            const int t = ty * cols + tx;
            mDx[t] = static_cast<float>(gx);
            mDy[t] = static_cast<float>(gy);

            // Texture check on 1/4-res proxy so sensor noise on flat walls never looks like texture.
            const int tw2 = r2.w / cols;
            const int th2 = r2.h / rows;
            const int pad2 = std::max(4, std::min(16, std::min(tw2, th2) / 10));
            const int x0 = tx * tw2 + pad2;
            const int x1 = std::min(r2.w - pad2 - 1, (tx + 1) * tw2 - pad2);
            const int y0 = ty * th2 + pad2;
            const int y1 = std::min(r2.h - pad2 - 1, (ty + 1) * th2 - pad2);
            if (x1 <= x0 || y1 <= y0) continue;

            int64_t gradX = 0;
            int64_t gradY = 0;
            int64_t gCnt = 0;
            for (int yy = y0; yy < y1; yy += stepL2) {
                const uint8_t* row = r2.g.data() + static_cast<size_t>(yy) * r2.w;
                const uint8_t* rowN = row + r2.w;
                for (int xx = x0; xx < x1; xx += stepL2) {
                    const uint8_t v = row[xx];
                    if (diffExposure && (v < 6 || v > 249)) continue;
                    gradX += std::abs(static_cast<int>(row[xx + 1]) - static_cast<int>(v));
                    gradY += std::abs(static_cast<int>(rowN[xx]) - static_cast<int>(v));
                    gCnt++;
                }
            }
            if (gCnt < 24) continue;
            const double meanGx = static_cast<double>(gradX) / static_cast<double>(gCnt);
            const double meanGy = static_cast<double>(gradY) / static_cast<double>(gCnt);
            if (meanGx + meanGy < 3.0) continue;
            // Weight affine fit by 2D isotropy min(gx, gy) so 1D stripes (aperture problem) never pull the fit.
            const double minG = std::min(meanGx, meanGy);
            const double maxG = std::max(meanGx, meanGy) + 0.5;
            const double iso = minG / maxG;
            tileConf[t] = std::max(0.15, std::min(1.0, (minG / 4.0) * (0.35 + 0.65 * iso)));

            // Level 2 (1/4 res): step-2 coarse then +/-1 refinement around global shift.
            double best2 = tileCost(r2.g.data(), i2.g.data(), r2.w, r2.h, tx, ty, b2x, b2y, stepL2, false);
            if (best2 >= 1e299) continue;
            int ox2 = 0, oy2 = 0;
            for (int oy = -kMaxLocalQ; oy <= kMaxLocalQ; oy += 2) {
                for (int ox = -kMaxLocalQ; ox <= kMaxLocalQ; ox += 2) {
                    if (ox == 0 && oy == 0) continue;
                    const double c = tileCost(r2.g.data(), i2.g.data(), r2.w, r2.h, tx, ty, b2x + ox, b2y + oy, stepL2, false);
                    if (c < best2) { best2 = c; ox2 = ox; oy2 = oy; }
                }
            }
            const int cx2 = ox2, cy2 = oy2;
            for (int oy = cy2 - 1; oy <= cy2 + 1; ++oy) {
                for (int ox = cx2 - 1; ox <= cx2 + 1; ++ox) {
                    if (ox < -kMaxLocalQ || ox > kMaxLocalQ || oy < -kMaxLocalQ || oy > kMaxLocalQ) continue;
                    if (ox == cx2 && oy == cy2) continue;
                    const double c = tileCost(r2.g.data(), i2.g.data(), r2.w, r2.h, tx, ty, b2x + ox, b2y + oy, stepL2, false);
                    if (c < best2) { best2 = c; ox2 = ox; oy2 = oy; }
                }
            }

            // Level 1 (1/2 res): +/-2 refinement around 2 * level-2 shift.
            const int c1x = clampInt((b2x + ox2) * 2, b1x - kMaxLocalQ * 2, b1x + kMaxLocalQ * 2);
            const int c1y = clampInt((b2y + oy2) * 2, b1y - kMaxLocalQ * 2, b1y + kMaxLocalQ * 2);
            int best1x = c1x, best1y = c1y;
            double best1 = tileCost(r1.g.data(), i1.g.data(), r1.w, r1.h, tx, ty, c1x, c1y, stepL1, false);
            for (int oy = -2; oy <= 2; ++oy) {
                for (int ox = -2; ox <= 2; ++ox) {
                    if (ox == 0 && oy == 0) continue;
                    const int nx = c1x + ox;
                    const int ny = c1y + oy;
                    if (std::abs(nx - b1x) > kMaxLocalQ * 2 || std::abs(ny - b1y) > kMaxLocalQ * 2) continue;
                    const double c = tileCost(r1.g.data(), i1.g.data(), r1.w, r1.h, tx, ty, nx, ny, stepL1, false);
                    if (c < best1) { best1 = c; best1x = nx; best1y = ny; }
                }
            }

            // Level 0 (full res): +/-1 L2 refinement + parabolic subpixel fit.
            const int c0x = clampInt(best1x * 2, gx - kMaxLocalPx + 2, gx + kMaxLocalPx - 2);
            const int c0y = clampInt(best1y * 2, gy - kMaxLocalPx + 2, gy + kMaxLocalPx - 2);
            double grid[3][3];
            double best0 = 1e300;
            int bOx = 0, bOy = 0;
            for (int oy = -1; oy <= 1; ++oy) {
                for (int ox = -1; ox <= 1; ++ox) {
                    const double c = tileCost(ref, img, w, h, tx, ty, c0x + ox, c0y + oy, stepL0, true);
                    grid[oy + 1][ox + 1] = c;
                    if (c < best0) { best0 = c; bOx = ox; bOy = oy; }
                }
            }
            if (best0 >= 1e299) continue;

            const int best0x = c0x + bOx;
            const int best0y = c0y + bOy;
            auto fineAt = [&](int ox, int oy) -> double {
                const int lx = (best0x + ox) - c0x;
                const int ly = (best0y + oy) - c0y;
                if (lx >= -1 && lx <= 1 && ly >= -1 && ly <= 1) return grid[ly + 1][lx + 1];
                return tileCost(ref, img, w, h, tx, ty, best0x + ox, best0y + oy, stepL0, true);
            };
            const double cC = best0;
            const double cL = fineAt(-1, 0);
            const double cR = fineAt(1, 0);
            const double cU = fineAt(0, -1);
            const double cD = fineAt(0, 1);

            double subX = 0.0;
            if (cL < 1e299 && cR < 1e299) {
                const double denX = cL - 2.0 * cC + cR;
                if (denX > 1e-6) subX = clampFloat(static_cast<float>(0.5 * (cL - cR) / (denX + 1.0)), -0.5f, 0.5f);
            }
            double subY = 0.0;
            if (cU < 1e299 && cD < 1e299) {
                const double denY = cU - 2.0 * cC + cD;
                if (denY > 1e-6) subY = clampFloat(static_cast<float>(0.5 * (cU - cD) / (denY + 1.0)), -0.5f, 0.5f);
            }

            // Require clear cost drop before moving >1 px off global shift so weak-contrast tiles stay anchored.
            if (std::abs(best0x - gx) > 1 || std::abs(best0y - gy) > 1) {
                const double baseCost = tileCost(ref, img, w, h, tx, ty, gx, gy, stepL0, true);
                if (baseCost < 1e299 && best0 > baseCost * 0.96) {
                    mDx[t] = static_cast<float>(gx);
                    mDy[t] = static_cast<float>(gy);
                    measured[t] = true;
                    measuredCount++;
                    continue;
                }
            }
            mDx[t] = static_cast<float>(best0x + subX);
            mDy[t] = static_cast<float>(best0y + subY);
            measured[t] = true;
            measuredCount++;
        }
    }

    // 3-pass IRLS 2D affine regularization: fills flat corner tiles cleanly and rejects moving-object
    // or repeating-texture alias jumps (> 2.5 px off the rigid affine motion plane).
    bool hasAffine = false;
    double cxFit[3] = {static_cast<double>(gx), 0.0, 0.0};
    double cyFit[3] = {static_cast<double>(gy), 0.0, 0.0};
    if (measuredCount >= 4) {
        double wt[kTiles];
        for (int t = 0; t < kTiles; ++t) wt[t] = measured[t] ? tileConf[t] : 0.0;
        for (int iter = 0; iter < 3; ++iter) {
            double ata[3][3] = {};
            double bx[3] = {};
            double by[3] = {};
            for (int ty = 0; ty < rows; ++ty) {
                for (int tx = 0; tx < cols; ++tx) {
                    const int t = ty * cols + tx;
                    if (wt[t] <= 0.0) continue;
                    const double bVec[3] = {1.0, static_cast<double>(tx) - 1.5, static_cast<double>(ty) - 1.0};
                    for (int r = 0; r < 3; ++r) {
                        bx[r] += wt[t] * bVec[r] * mDx[t];
                        by[r] += wt[t] * bVec[r] * mDy[t];
                        for (int c = 0; c < 3; ++c) ata[r][c] += wt[t] * bVec[r] * bVec[c];
                    }
                }
            }
            if (!solve3x3(ata, bx, cxFit) || !solve3x3(ata, by, cyFit)) {
                hasAffine = false;
                break;
            }
            hasAffine = true;
            if (iter < 2) {
                for (int ty = 0; ty < rows; ++ty) {
                    for (int tx = 0; tx < cols; ++tx) {
                        const int t = ty * cols + tx;
                        if (!measured[t]) continue;
                        const double u = static_cast<double>(tx) - 1.5;
                        const double v = static_cast<double>(ty) - 1.0;
                        const double px = cxFit[0] + cxFit[1] * u + cxFit[2] * v;
                        const double py = cyFit[0] + cyFit[1] * u + cyFit[2] * v;
                        const double r2d = (mDx[t] - px) * (mDx[t] - px) + (mDy[t] - py) * (mDy[t] - py);
                        wt[t] = tileConf[t] / (1.0 + r2d * 0.35);
                    }
                }
            }
        }
    }

    const float minDx = static_cast<float>(gx - kMaxLocalPx);
    const float maxDx = static_cast<float>(gx + kMaxLocalPx);
    const float minDy = static_cast<float>(gy - kMaxLocalPx);
    const float maxDy = static_cast<float>(gy + kMaxLocalPx);

    if (hasAffine) {
        for (int ty = 0; ty < rows; ++ty) {
            for (int tx = 0; tx < cols; ++tx) {
                const int t = ty * cols + tx;
                const double u = static_cast<double>(tx) - 1.5;
                const double v = static_cast<double>(ty) - 1.0;
                const float px = static_cast<float>(cxFit[0] + cxFit[1] * u + cxFit[2] * v);
                const float py = static_cast<float>(cyFit[0] + cyFit[1] * u + cyFit[2] * v);
                float fx = mDx[t];
                float fy = mDy[t];
                if (!measured[t]) {
                    fx = px;
                    fy = py;
                } else {
                    const float dist = std::hypot(fx - px, fy - py);
                    if (dist > 2.5f) {
                        fx = px;
                        fy = py;
                    } else {
                        fx = 0.70f * fx + 0.30f * px;
                        fy = 0.70f * fy + 0.30f * py;
                    }
                }
                outDx[t] = clampFloat(fx, minDx, maxDx);
                outDy[t] = clampFloat(fy, minDy, maxDy);
            }
        }
    } else {
        for (int ty = 0; ty < rows; ++ty) {
            for (int tx = 0; tx < cols; ++tx) {
                float ax = 0.0f;
                float ay = 0.0f;
                float ws = 0.0f;
                for (int oy = -1; oy <= 1; ++oy) {
                    for (int ox = -1; ox <= 1; ++ox) {
                        const int nx = clampInt(tx + ox, 0, cols - 1);
                        const int ny = clampInt(ty + oy, 0, rows - 1);
                        const float wgt = (ox == 0 && oy == 0) ? 4.0f : 1.0f;
                        ax += mDx[ny * cols + nx] * wgt;
                        ay += mDy[ny * cols + nx] * wgt;
                        ws += wgt;
                    }
                }
                outDx[ty * cols + tx] = clampFloat(ax / ws, minDx, maxDx);
                outDy[ty * cols + tx] = clampFloat(ay / ws, minDy, maxDy);
            }
        }
    }
}

}  // namespace

namespace steady_internal {

double centerSharpnessImpl(const uint8_t* g, int w, int h) {
    const int x0 = std::max(2, w / 4);
    const int x1 = std::min(w - 2, (w * 3) / 4);
    const int y0 = std::max(2, h / 4);
    const int y1 = std::min(h - 2, (h * 3) / 4);
    double sum = 0.0;
    int64_t cnt = 0;
    for (int y = y0; y < y1; y += 2) {
        const uint8_t* row = g + y * w;
        const uint8_t* rowUp = row - w;
        const uint8_t* rowDn = row + w;
        for (int x = x0; x < x1; x += 2) {
            const int c = row[x];
            const int l = row[x - 1];
            const int r = row[x + 1];
            const int u = rowUp[x];
            const int d = rowDn[x];
            const int gx = r - l;
            const int gy = d - u;
            const int lap = std::abs(4 * c - l - r - u - d);
            sum += static_cast<double>(gx * gx + gy * gy) + static_cast<double>(lap * lap) * 0.5;
            cnt++;
        }
    }
    return cnt > 0 ? (sum / static_cast<double>(cnt)) : 0.0;
}

}  // namespace steady_internal

namespace {

// Exact 16-bit fixed-point bilinear interpolation on packed ARGB pixels (wx, wy in 0..256).
inline int32_t bilerpArgb(
    uint32_t c00,
    uint32_t c10,
    uint32_t c01,
    uint32_t c11,
    uint32_t wx,
    uint32_t wy
) {
    const uint32_t omx = 256u - wx;
    const uint32_t omy = 256u - wy;
    const uint32_t w00 = omx * omy;
    const uint32_t w10 = wx * omy;
    const uint32_t w01 = omx * wy;
    const uint32_t w11 = wx * wy;
    const uint32_t r = (((c00 >> 16) & 255u) * w00 + ((c10 >> 16) & 255u) * w10 +
                        ((c01 >> 16) & 255u) * w01 + ((c11 >> 16) & 255u) * w11 + 32768u) >> 16;
    const uint32_t g = (((c00 >> 8) & 255u) * w00 + ((c10 >> 8) & 255u) * w10 +
                        ((c01 >> 8) & 255u) * w01 + ((c11 >> 8) & 255u) * w11 + 32768u) >> 16;
    const uint32_t b = ((c00 & 255u) * w00 + (c10 & 255u) * w10 +
                        (c01 & 255u) * w01 + (c11 & 255u) * w11 + 32768u) >> 16;
    return static_cast<int32_t>((255u << 24) | (r << 16) | (g << 8) | b);
}

void warpStripImpl(
    const int32_t* raw,
    int w,
    int h,
    int s0,
    int s1,
    int y0,
    int y1,
    int cols,
    int rows,
    const float* fdx,
    const float* fdy,
    int32_t* out
) {
    const int rawRows = s1 - s0;
    const float maxX = static_cast<float>(w - 1);
    const float maxH = static_cast<float>(h - 1);
    const float maxRawY = static_cast<float>(rawRows - 1);

    if (cols == 1 && rows == 1) {
        const float dxf = fdx[0];
        const float dyf = fdy[0];
        const float rdx = std::round(dxf);
        const float rdy = std::round(dyf);
        if (std::fabs(dxf - rdx) < 1e-3f && std::fabs(dyf - rdy) < 1e-3f) {
            const int idx = static_cast<int>(rdx);
            const int idy = static_cast<int>(rdy);
            for (int y = y0; y < y1; ++y) {
                const int sy = clampInt(clampInt(y + idy, 0, h - 1) - s0, 0, rawRows - 1);
                const int32_t* srcRow = raw + sy * w;
                int32_t* dstRow = out + (y - y0) * w;
                for (int x = 0; x < w; ++x) {
                    dstRow[x] = srcRow[clampInt(x + idx, 0, w - 1)];
                }
            }
            return;
        }
        for (int y = y0; y < y1; ++y) {
            const float fy = clampFloat(clampFloat(static_cast<float>(y) + dyf, 0.0f, maxH) - static_cast<float>(s0), 0.0f, maxRawY);
            const int sy0 = static_cast<int>(fy);
            const int sy1 = (sy0 + 1 < rawRows) ? (sy0 + 1) : sy0;
            const uint32_t wy = static_cast<uint32_t>((fy - static_cast<float>(sy0)) * 256.0f + 0.5f);
            const uint32_t* row0 = reinterpret_cast<const uint32_t*>(raw + sy0 * w);
            const uint32_t* row1 = reinterpret_cast<const uint32_t*>(raw + sy1 * w);
            int32_t* dstRow = out + (y - y0) * w;
            for (int x = 0; x < w; ++x) {
                const float fx = clampFloat(static_cast<float>(x) + dxf, 0.0f, maxX);
                const int sx0 = static_cast<int>(fx);
                const int sx1 = (sx0 + 1 < w) ? (sx0 + 1) : sx0;
                const uint32_t wx = static_cast<uint32_t>((fx - static_cast<float>(sx0)) * 256.0f + 0.5f);
                dstRow[x] = bilerpArgb(row0[sx0], row0[sx1], row1[sx0], row1[sx1], wx, wy);
            }
        }
        return;
    }

    std::vector<int> xi0(w);
    std::vector<int> xi1(w);
    std::vector<float> xt(w);
    const float maxCol = static_cast<float>(cols - 1);
    const float maxRow = static_cast<float>(rows - 1);
    for (int x = 0; x < w; ++x) {
        const float u = clampFloat((x + 0.5f) * static_cast<float>(cols) / static_cast<float>(w) - 0.5f, 0.0f, maxCol);
        const int i0 = static_cast<int>(std::floor(u));
        xi0[x] = i0;
        xi1[x] = std::min(i0 + 1, cols - 1);
        xt[x] = u - static_cast<float>(i0);
    }

    std::vector<float> rowDx(static_cast<size_t>(cols));
    std::vector<float> rowDy(static_cast<size_t>(cols));
    const uint32_t* rawU = reinterpret_cast<const uint32_t*>(raw);

    for (int y = y0; y < y1; ++y) {
        const float v = clampFloat((y + 0.5f) * static_cast<float>(rows) / static_cast<float>(h) - 0.5f, 0.0f, maxRow);
        const int yi0 = static_cast<int>(std::floor(v));
        const int yi1 = std::min(yi0 + 1, rows - 1);
        const float ty = v - static_cast<float>(yi0);
        const float omtY = 1.0f - ty;
        const int r0 = yi0 * cols;
        const int r1 = yi1 * cols;
        for (int c = 0; c < cols; ++c) {
            rowDx[c] = fdx[r0 + c] * omtY + fdx[r1 + c] * ty;
            rowDy[c] = fdy[r0 + c] * omtY + fdy[r1 + c] * ty;
        }
        int32_t* dstRow = out + (y - y0) * w;
        const float yf = static_cast<float>(y);
        for (int x = 0; x < w; ++x) {
            const int a = xi0[x];
            const int b = xi1[x];
            const float tx = xt[x];
            const float dxf = rowDx[a] + (rowDx[b] - rowDx[a]) * tx;
            const float dyf = rowDy[a] + (rowDy[b] - rowDy[a]) * tx;

            const float fx = clampFloat(static_cast<float>(x) + dxf, 0.0f, maxX);
            const float fy = clampFloat(clampFloat(yf + dyf, 0.0f, maxH) - static_cast<float>(s0), 0.0f, maxRawY);
            const int sx0 = static_cast<int>(fx);
            const int sy0 = static_cast<int>(fy);
            const int sx1 = (sx0 + 1 < w) ? (sx0 + 1) : sx0;
            const int sy1 = (sy0 + 1 < rawRows) ? (sy0 + 1) : sy0;
            const uint32_t wx = static_cast<uint32_t>((fx - static_cast<float>(sx0)) * 256.0f + 0.5f);
            const uint32_t wy = static_cast<uint32_t>((fy - static_cast<float>(sy0)) * 256.0f + 0.5f);
            const uint32_t* src0 = rawU + static_cast<size_t>(sy0) * w;
            const uint32_t* src1 = rawU + static_cast<size_t>(sy1) * w;
            dstRow[x] = bilerpArgb(src0[sx0], src0[sx1], src1[sx0], src1[sx1], wx, wy);
        }
    }
}

}  // namespace

namespace steady_internal {

// Estimates 4x3 Bayer-locked tile shifts on half-res green proxies (1 half-res px = 2 full-res Bayer px),
// with coarse-to-fine pyramid search and 2-pass IRLS affine regularization to fill flat tiles and reject moving objects.
void alignRawTiles(
    const uint8_t* ref0,
    const GreyLevel* ref1,
    const GreyLevel* ref2,
    const uint8_t* img0,
    int hw,
    int hh,
    int gHdx,
    int gHdy,
    float gainK,
    RawTileGrid& out
) {
    out.gdx = gHdx * 2;
    out.gdy = gHdy * 2;
    out.maxDeltaPx = 0;
    for (int t = 0; t < kRawTileCount; ++t) {
        out.dx[t] = out.gdx;
        out.dy[t] = out.gdy;
    }
    if (ref1 == nullptr || hw < 96 || hh < 96) return;

    uint8_t gLut[256];
    const float sqrtG = std::sqrt(std::max(0.25f, gainK));
    for (int v = 0; v < 256; ++v) {
        gLut[v] = static_cast<uint8_t>(clampInt(static_cast<int>(std::lround(v * sqrtG)), 0, 255));
    }

    const GreyLevel img1 = halveGrey(img0, hw, hh);
    const bool useL2 = (ref2 != nullptr && ref2->w >= 64 && ref2->h >= 48);
    GreyLevel img2{0, 0, {}};
    if (useL2) img2 = halveGrey(img1.g.data(), img1.w, img1.h);

    auto sadLevel = [&](const uint8_t* r, const uint8_t* im, int lw, int lh,
                        int tx, int ty, int sdx, int sdy, int step) -> double {
        const int tw = lw / kRawTileCols;
        const int th = lh / kRawTileRows;
        const int pad = std::max(2, std::min(6, std::min(tw, th) / 10));
        const int x0 = tx * tw + pad;
        const int x1 = std::min(lw - pad, (tx + 1) * tw - pad);
        const int y0 = ty * th + pad;
        const int y1 = std::min(lh - pad, (ty + 1) * th - pad);
        const int yStart = std::max(y0, -sdy);
        const int yEnd = std::min(y1, lh - sdy);
        const int xStart = std::max(x0, -sdx);
        const int xEnd = std::min(x1, lw - sdx);
        int64_t sum = 0;
        int64_t cnt = 0;
        for (int y = yStart; y < yEnd; y += step) {
            const uint8_t* ra = r + static_cast<size_t>(y) * lw;
            const uint8_t* rb = im + static_cast<size_t>(y + sdy) * lw + sdx;
            for (int x = xStart; x < xEnd; x += step) {
                sum += std::abs(static_cast<int>(ra[x]) - static_cast<int>(gLut[rb[x]]));
                cnt++;
            }
        }
        return (cnt > 24) ? (static_cast<double>(sum) / static_cast<double>(cnt)) : 1e300;
    };

    float mDx[kRawTileCount];
    float mDy[kRawTileCount];
    bool measured[kRawTileCount]{};
    int measuredCount = 0;

    const int stepL0 = (hw >= 1000) ? 4 : 2;
    const int stepL1 = (ref1->w >= 600) ? 3 : 2;
    const int stepL2 = (useL2 && ref2->w >= 400) ? 2 : 1;

    for (int ty = 0; ty < kRawTileRows; ++ty) {
        for (int tx = 0; tx < kRawTileCols; ++tx) {
            const int t = ty * kRawTileCols + tx;
            mDx[t] = static_cast<float>(gHdx);
            mDy[t] = static_cast<float>(gHdy);

            // Check texture on 2x2-averaged L1 proxy so high-ISO pixel noise doesn't look like texture.
            const int tw1 = ref1->w / kRawTileCols;
            const int th1 = ref1->h / kRawTileRows;
            const int pad1 = std::max(2, std::min(6, std::min(tw1, th1) / 10));
            const int x0 = tx * tw1 + pad1;
            const int x1 = std::min(ref1->w - pad1 - 1, (tx + 1) * tw1 - pad1);
            const int y0 = ty * th1 + pad1;
            const int y1 = std::min(ref1->h - pad1 - 1, (ty + 1) * th1 - pad1);
            if (x1 <= x0 || y1 <= y0) continue;

            int64_t grad = 0;
            int64_t gCnt = 0;
            for (int yy = y0; yy < y1; yy += stepL1) {
                const uint8_t* row = ref1->g.data() + static_cast<size_t>(yy) * ref1->w;
                const uint8_t* rowN = row + ref1->w;
                for (int xx = x0; xx < x1; xx += stepL1) {
                    grad += std::abs(static_cast<int>(row[xx + 1]) - static_cast<int>(row[xx])) +
                            std::abs(static_cast<int>(rowN[xx]) - static_cast<int>(row[xx]));
                    gCnt++;
                }
            }
            if (gCnt == 0 || static_cast<double>(grad) / static_cast<double>(gCnt) < 2.5) continue;

            int best1x = static_cast<int>(std::lround(gHdx * 0.5f));
            int best1y = static_cast<int>(std::lround(gHdy * 0.5f));
            const int min1x = best1x - (kRawMaxLocalHalf / 2);
            const int max1x = best1x + (kRawMaxLocalHalf / 2);
            const int min1y = best1y - (kRawMaxLocalHalf / 2);
            const int max1y = best1y + (kRawMaxLocalHalf / 2);

            if (useL2) {
                const int b2x = static_cast<int>(std::lround(gHdx * 0.25f));
                const int b2y = static_cast<int>(std::lround(gHdy * 0.25f));
                double best2 = sadLevel(ref2->g.data(), img2.g.data(), ref2->w, ref2->h, tx, ty, b2x, b2y, stepL2);
                int ox2 = 0, oy2 = 0;
                for (int oy = -4; oy <= 4; ++oy) {
                    for (int ox = -4; ox <= 4; ++ox) {
                        if (ox == 0 && oy == 0) continue;
                        const double c = sadLevel(ref2->g.data(), img2.g.data(), ref2->w, ref2->h, tx, ty, b2x + ox, b2y + oy, stepL2);
                        if (c < best2) { best2 = c; ox2 = ox; oy2 = oy; }
                    }
                }
                const int c1x = clampInt((b2x + ox2) * 2, min1x, max1x);
                const int c1y = clampInt((b2y + oy2) * 2, min1y, max1y);
                double best1 = sadLevel(ref1->g.data(), img1.g.data(), ref1->w, ref1->h, tx, ty, c1x, c1y, stepL1);
                best1x = c1x; best1y = c1y;
                for (int oy = -2; oy <= 2; ++oy) {
                    for (int ox = -2; ox <= 2; ++ox) {
                        if (ox == 0 && oy == 0) continue;
                        const int nx = c1x + ox;
                        const int ny = c1y + oy;
                        if (nx < min1x || nx > max1x || ny < min1y || ny > max1y) continue;
                        const double c = sadLevel(ref1->g.data(), img1.g.data(), ref1->w, ref1->h, tx, ty, nx, ny, stepL1);
                        if (c < best1) { best1 = c; best1x = nx; best1y = ny; }
                    }
                }
            } else {
                const int b1x = best1x, b1y = best1y;
                double best1 = sadLevel(ref1->g.data(), img1.g.data(), ref1->w, ref1->h, tx, ty, b1x, b1y, stepL1);
                int cx = b1x, cy = b1y;
                for (int oy = -8; oy <= 8; oy += 2) {
                    for (int ox = -8; ox <= 8; ox += 2) {
                        if (ox == 0 && oy == 0) continue;
                        const double c = sadLevel(ref1->g.data(), img1.g.data(), ref1->w, ref1->h, tx, ty, b1x + ox, b1y + oy, stepL1);
                        if (c < best1) { best1 = c; cx = b1x + ox; cy = b1y + oy; }
                    }
                }
                best1x = cx; best1y = cy;
                for (int oy = -1; oy <= 1; ++oy) {
                    for (int ox = -1; ox <= 1; ++ox) {
                        if (ox == 0 && oy == 0) continue;
                        const int nx = cx + ox;
                        const int ny = cy + oy;
                        if (nx < min1x || nx > max1x || ny < min1y || ny > max1y) continue;
                        const double c = sadLevel(ref1->g.data(), img1.g.data(), ref1->w, ref1->h, tx, ty, nx, ny, stepL1);
                        if (c < best1) { best1 = c; best1x = nx; best1y = ny; }
                    }
                }
            }

            // Fine refinement at half-res (exact 2 full-res Bayer px step).
            const int c0x = clampInt(best1x * 2, gHdx - kRawMaxLocalHalf, gHdx + kRawMaxLocalHalf);
            const int c0y = clampInt(best1y * 2, gHdy - kRawMaxLocalHalf, gHdy + kRawMaxLocalHalf);
            const double baseCost = sadLevel(ref0, img0, hw, hh, tx, ty, gHdx, gHdy, stepL0);
            double bestCost = sadLevel(ref0, img0, hw, hh, tx, ty, c0x, c0y, stepL0);
            int best0x = c0x, best0y = c0y;
            for (int oy = -1; oy <= 1; ++oy) {
                for (int ox = -1; ox <= 1; ++ox) {
                    if (ox == 0 && oy == 0) continue;
                    const int nx = c0x + ox;
                    const int ny = c0y + oy;
                    if (std::abs(nx - gHdx) > kRawMaxLocalHalf || std::abs(ny - gHdy) > kRawMaxLocalHalf) continue;
                    const double c = sadLevel(ref0, img0, hw, hh, tx, ty, nx, ny, stepL0);
                    if (c < bestCost) { bestCost = c; best0x = nx; best0y = ny; }
                }
            }
            if (bestCost < baseCost * 0.96) {
                mDx[t] = static_cast<float>(best0x);
                mDy[t] = static_cast<float>(best0y);
            }
            measured[t] = true;
            measuredCount++;
        }
    }

    // 2-pass IRLS 2D affine regularization: predicts flat corner tiles and rejects moving-subject tile spikes.
    bool hasAffine = false;
    double cxFit[3] = {static_cast<double>(gHdx), 0.0, 0.0};
    double cyFit[3] = {static_cast<double>(gHdy), 0.0, 0.0};
    if (measuredCount >= 4) {
        double wt[kRawTileCount];
        for (int t = 0; t < kRawTileCount; ++t) wt[t] = measured[t] ? 1.0 : 0.0;
        for (int iter = 0; iter < 2; ++iter) {
            double ata[3][3] = {};
            double bx[3] = {};
            double by[3] = {};
            for (int ty = 0; ty < kRawTileRows; ++ty) {
                for (int tx = 0; tx < kRawTileCols; ++tx) {
                    const int t = ty * kRawTileCols + tx;
                    if (wt[t] <= 0.0) continue;
                    const double bVec[3] = {1.0, static_cast<double>(tx) - 1.5, static_cast<double>(ty) - 1.0};
                    for (int r = 0; r < 3; ++r) {
                        bx[r] += wt[t] * bVec[r] * mDx[t];
                        by[r] += wt[t] * bVec[r] * mDy[t];
                        for (int c = 0; c < 3; ++c) ata[r][c] += wt[t] * bVec[r] * bVec[c];
                    }
                }
            }
            if (!solve3x3(ata, bx, cxFit) || !solve3x3(ata, by, cyFit)) {
                hasAffine = false;
                break;
            }
            hasAffine = true;
            if (iter == 0) {
                for (int ty = 0; ty < kRawTileRows; ++ty) {
                    for (int tx = 0; tx < kRawTileCols; ++tx) {
                        const int t = ty * kRawTileCols + tx;
                        if (!measured[t]) continue;
                        const double u = static_cast<double>(tx) - 1.5;
                        const double v = static_cast<double>(ty) - 1.0;
                        const double px = cxFit[0] + cxFit[1] * u + cxFit[2] * v;
                        const double py = cyFit[0] + cyFit[1] * u + cyFit[2] * v;
                        const double r2 = (mDx[t] - px) * (mDx[t] - px) + (mDy[t] - py) * (mDy[t] - py);
                        wt[t] = 1.0 / (1.0 + r2 * 0.25);
                    }
                }
            }
        }
    }

    int maxDelta = 0;
    for (int ty = 0; ty < kRawTileRows; ++ty) {
        for (int tx = 0; tx < kRawTileCols; ++tx) {
            const int t = ty * kRawTileCols + tx;
            float fx = mDx[t];
            float fy = mDy[t];
            if (hasAffine) {
                const double u = static_cast<double>(tx) - 1.5;
                const double v = static_cast<double>(ty) - 1.0;
                const float px = static_cast<float>(cxFit[0] + cxFit[1] * u + cxFit[2] * v);
                const float py = static_cast<float>(cyFit[0] + cyFit[1] * u + cyFit[2] * v);
                if (!measured[t]) {
                    fx = px;
                    fy = py;
                } else {
                    const float dist = std::hypot(fx - px, fy - py);
                    if (dist > 3.5f) {
                        fx = px;
                        fy = py;
                    } else {
                        fx = 0.75f * fx + 0.25f * px;
                        fy = 0.75f * fy + 0.25f * py;
                    }
                }
            }
            const int hx = clampInt(static_cast<int>(std::lround(fx)), gHdx - kRawMaxLocalHalf, gHdx + kRawMaxLocalHalf);
            const int hy = clampInt(static_cast<int>(std::lround(fy)), gHdy - kRawMaxLocalHalf, gHdy + kRawMaxLocalHalf);
            out.dx[t] = hx * 2;
            out.dy[t] = hy * 2;
            maxDelta = std::max(maxDelta, std::max(std::abs(out.dx[t] - out.gdx), std::abs(out.dy[t] - out.gdy)));
        }
    }
    out.maxDeltaPx = maxDelta;
}

}  // namespace steady_internal

extern "C" JNIEXPORT jstring JNICALL
Java_app_steady_NativeCore_nativeInfo(JNIEnv* env, jobject /* thiz */) {
    const long pageKb = sysconf(_SC_PAGESIZE) / 1024;
    char buf[96];
    std::snprintf(
        buf,
        sizeof(buf),
        "%s, NEON=%s, page=%ldKB",
        compiledAbi(),
        STEADY_HAS_NEON ? "yes" : "no",
        pageKb
    );
    return env->NewStringUTF(buf);
}

extern "C" JNIEXPORT void JNICALL
Java_app_steady_NativeCore_nativeArgbToGrey(
    JNIEnv* env,
    jobject /* thiz */,
    jintArray argb,
    jbyteArray out,
    jint outOffset,
    jint count
) {
    if (argb == nullptr || out == nullptr || count <= 0 || outOffset < 0) return;
    const jsize srcLen = env->GetArrayLength(argb);
    const jsize dstLen = env->GetArrayLength(out);
    if (count > srcLen || outOffset > dstLen - count) return;

    jint* srcPtr = env->GetIntArrayElements(argb, nullptr);
    if (srcPtr == nullptr) return;
    jbyte* dstPtr = env->GetByteArrayElements(out, nullptr);
    if (dstPtr == nullptr) {
        env->ReleaseIntArrayElements(argb, srcPtr, JNI_ABORT);
        return;
    }

    argbToGreyImpl(
        reinterpret_cast<const int32_t*>(srcPtr),
        reinterpret_cast<uint8_t*>(dstPtr) + outOffset,
        count
    );

    env->ReleaseByteArrayElements(out, dstPtr, 0);
    env->ReleaseIntArrayElements(argb, srcPtr, JNI_ABORT);
}

extern "C" JNIEXPORT void JNICALL
Java_app_steady_NativeCore_nativeAccumulateLow(
    JNIEnv* env,
    jobject /* thiz */,
    jintArray argb,
    jint w,
    jint y0,
    jint y1,
    jint block,
    jint lw,
    jfloatArray low
) {
    if (argb == nullptr || low == nullptr || w <= 0 || y1 <= y0 || block <= 0 || lw <= 0) return;
    const int rows = y1 - y0;
    if (env->GetArrayLength(argb) < w * rows) return;
    const int neededLow = (((y1 - 1) / block) * lw + ((w - 1) / block) + 1) * 3;
    if (env->GetArrayLength(low) < neededLow) return;

    jint* srcPtr = env->GetIntArrayElements(argb, nullptr);
    if (srcPtr == nullptr) return;
    jfloat* lowPtr = env->GetFloatArrayElements(low, nullptr);
    if (lowPtr == nullptr) {
        env->ReleaseIntArrayElements(argb, srcPtr, JNI_ABORT);
        return;
    }

    accumulateLowImpl(reinterpret_cast<const int32_t*>(srcPtr), w, y0, y1, block, lw, lowPtr);

    env->ReleaseFloatArrayElements(low, lowPtr, 0);
    env->ReleaseIntArrayElements(argb, srcPtr, JNI_ABORT);
}

extern "C" JNIEXPORT jdouble JNICALL
Java_app_steady_NativeCore_nativeCenterSharpness(
    JNIEnv* env,
    jobject /* thiz */,
    jbyteArray grey,
    jint w,
    jint h
) {
    if (grey == nullptr || w < 5 || h < 5 || env->GetArrayLength(grey) < w * h) return 0.0;
    jbyte* ptr = env->GetByteArrayElements(grey, nullptr);
    if (ptr == nullptr) return 0.0;
    const double score = centerSharpnessImpl(reinterpret_cast<const uint8_t*>(ptr), w, h);
    env->ReleaseByteArrayElements(grey, ptr, JNI_ABORT);
    return score;
}

extern "C" JNIEXPORT void JNICALL
Java_app_steady_NativeCore_nativeAlignGrey(
    JNIEnv* env,
    jobject /* thiz */,
    jbyteArray refGrey,
    jbyteArray imgGrey,
    jint w,
    jint h,
    jintArray outShift
) {
    if (refGrey == nullptr || imgGrey == nullptr || outShift == nullptr || w <= 0 || h <= 0) return;
    const jsize n = w * h;
    if (env->GetArrayLength(refGrey) < n || env->GetArrayLength(imgGrey) < n || env->GetArrayLength(outShift) < 2) return;

    jbyte* rPtr = env->GetByteArrayElements(refGrey, nullptr);
    if (rPtr == nullptr) return;
    jbyte* iPtr = env->GetByteArrayElements(imgGrey, nullptr);
    if (iPtr == nullptr) {
        env->ReleaseByteArrayElements(refGrey, rPtr, JNI_ABORT);
        return;
    }

    int dx = 0;
    int dy = 0;
    alignGreyImpl(reinterpret_cast<const uint8_t*>(rPtr), reinterpret_cast<const uint8_t*>(iPtr), w, h, dx, dy);

    env->ReleaseByteArrayElements(imgGrey, iPtr, JNI_ABORT);
    env->ReleaseByteArrayElements(refGrey, rPtr, JNI_ABORT);

    jint res[2] = {dx, dy};
    env->SetIntArrayRegion(outShift, 0, 2, res);
}

extern "C" JNIEXPORT void JNICALL
Java_app_steady_NativeCore_nativeAlignTiles(
    JNIEnv* env,
    jobject /* thiz */,
    jbyteArray refGrey,
    jbyteArray imgGrey,
    jint w,
    jint h,
    jint gx,
    jint gy,
    jfloatArray outDx,
    jfloatArray outDy
) {
    if (refGrey == nullptr || imgGrey == nullptr || outDx == nullptr || outDy == nullptr || w < 256 || h < 256) return;
    const jsize n = w * h;
    if (env->GetArrayLength(refGrey) < n || env->GetArrayLength(imgGrey) < n ||
        env->GetArrayLength(outDx) < 12 || env->GetArrayLength(outDy) < 12) {
        return;
    }

    jbyte* rPtr = env->GetByteArrayElements(refGrey, nullptr);
    if (rPtr == nullptr) return;
    jbyte* iPtr = env->GetByteArrayElements(imgGrey, nullptr);
    if (iPtr == nullptr) {
        env->ReleaseByteArrayElements(refGrey, rPtr, JNI_ABORT);
        return;
    }

    float sdx[12];
    float sdy[12];
    alignTilesImpl(reinterpret_cast<const uint8_t*>(rPtr), reinterpret_cast<const uint8_t*>(iPtr), w, h, gx, gy, sdx, sdy);

    env->ReleaseByteArrayElements(imgGrey, iPtr, JNI_ABORT);
    env->ReleaseByteArrayElements(refGrey, rPtr, JNI_ABORT);

    env->SetFloatArrayRegion(outDx, 0, 12, sdx);
    env->SetFloatArrayRegion(outDy, 0, 12, sdy);
}

extern "C" JNIEXPORT void JNICALL
Java_app_steady_NativeCore_nativeWarpStrip(
    JNIEnv* env,
    jobject /* thiz */,
    jintArray raw,
    jint w,
    jint h,
    jint s0,
    jint s1,
    jint y0,
    jint y1,
    jint cols,
    jint rows,
    jfloatArray dx,
    jfloatArray dy,
    jintArray out
) {
    if (raw == nullptr || dx == nullptr || dy == nullptr || out == nullptr) return;
    if (w <= 0 || h <= 0 || s1 <= s0 || y1 <= y0 || cols <= 0 || rows <= 0) return;
    if (env->GetArrayLength(raw) < w * (s1 - s0) || env->GetArrayLength(out) < w * (y1 - y0)) return;
    if (env->GetArrayLength(dx) < cols * rows || env->GetArrayLength(dy) < cols * rows) return;

    jint* rawPtr = env->GetIntArrayElements(raw, nullptr);
    if (rawPtr == nullptr) return;
    jfloat* dxPtr = env->GetFloatArrayElements(dx, nullptr);
    if (dxPtr == nullptr) {
        env->ReleaseIntArrayElements(raw, rawPtr, JNI_ABORT);
        return;
    }
    jfloat* dyPtr = env->GetFloatArrayElements(dy, nullptr);
    if (dyPtr == nullptr) {
        env->ReleaseFloatArrayElements(dx, dxPtr, JNI_ABORT);
        env->ReleaseIntArrayElements(raw, rawPtr, JNI_ABORT);
        return;
    }
    jint* outPtr = env->GetIntArrayElements(out, nullptr);
    if (outPtr == nullptr) {
        env->ReleaseFloatArrayElements(dy, dyPtr, JNI_ABORT);
        env->ReleaseFloatArrayElements(dx, dxPtr, JNI_ABORT);
        env->ReleaseIntArrayElements(raw, rawPtr, JNI_ABORT);
        return;
    }

    warpStripImpl(
        reinterpret_cast<const int32_t*>(rawPtr),
        w, h, s0, s1, y0, y1, cols, rows,
        dxPtr, dyPtr,
        reinterpret_cast<int32_t*>(outPtr)
    );

    env->ReleaseIntArrayElements(out, outPtr, 0);
    env->ReleaseFloatArrayElements(dy, dyPtr, JNI_ABORT);
    env->ReleaseFloatArrayElements(dx, dxPtr, JNI_ABORT);
    env->ReleaseIntArrayElements(raw, rawPtr, JNI_ABORT);
}


namespace {

// Dynamic NDK Vulkan compute feasibility probe (zero link-time libvulkan.so dependency):
// verifies instance creation, physical GPU selection, VK_QUEUE_COMPUTE_BIT queue family,
// device creation, compute command pool, and HOST_VISIBLE | HOST_COHERENT (+ UMA) SSBO mapping.
std::string probeVulkanImpl() {
#if !STEADY_HAS_VULKAN_HEADER
    return "Vulkan Compute: unavailable (no vulkan.h in toolchain)";
#else
    void* lib = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
#if !defined(__ANDROID__)
    if (lib == nullptr) lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
#endif
    if (lib == nullptr) return "Vulkan Compute: unavailable (libvulkan.so not found)";

    VkInstance instance = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkCommandPool cmdPool = VK_NULL_HANDLE;

    PFN_vkDestroyInstance pDestroyInstance = nullptr;
    PFN_vkDestroyDevice pDestroyDevice = nullptr;
    PFN_vkDestroyBuffer pDestroyBuffer = nullptr;
    PFN_vkFreeMemory pFreeMemory = nullptr;
    PFN_vkDestroyCommandPool pDestroyCommandPool = nullptr;

    struct Cleanup {
        void*& lib;
        VkInstance& inst;
        VkDevice& dev;
        VkBuffer& buf;
        VkDeviceMemory& mem;
        VkCommandPool& pool;
        PFN_vkDestroyCommandPool& dPool;
        PFN_vkDestroyBuffer& dBuf;
        PFN_vkFreeMemory& dMem;
        PFN_vkDestroyDevice& dDev;
        PFN_vkDestroyInstance& dInst;
        ~Cleanup() {
            if (dev != VK_NULL_HANDLE) {
                if (pool != VK_NULL_HANDLE && dPool != nullptr) dPool(dev, pool, nullptr);
                if (buf != VK_NULL_HANDLE && dBuf != nullptr) dBuf(dev, buf, nullptr);
                if (mem != VK_NULL_HANDLE && dMem != nullptr) dMem(dev, mem, nullptr);
                if (dDev != nullptr) dDev(dev, nullptr);
            }
            if (inst != VK_NULL_HANDLE && dInst != nullptr) dInst(inst, nullptr);
            if (lib != nullptr) dlclose(lib);
        }
    } guard{lib, instance, device, buf, mem, cmdPool,
            pDestroyCommandPool, pDestroyBuffer, pFreeMemory, pDestroyDevice, pDestroyInstance};

    auto pGetInstProc = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(lib, "vkGetInstanceProcAddr"));
    if (pGetInstProc == nullptr) return "Vulkan Compute: unavailable (no vkGetInstanceProcAddr)";

    auto pCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(pGetInstProc(nullptr, "vkCreateInstance"));
    if (pCreateInstance == nullptr) return "Vulkan Compute: unavailable (no vkCreateInstance)";

    uint32_t loaderVer = VK_API_VERSION_1_0;
    auto pEnumVer = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(pGetInstProc(nullptr, "vkEnumerateInstanceVersion"));
    if (pEnumVer != nullptr) {
        uint32_t v = 0;
        if (pEnumVer(&v) == VK_SUCCESS && v != 0) loaderVer = v;
    }

    VkApplicationInfo appInfo{};
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName = "Steady";
    appInfo.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    appInfo.pEngineName = "SteadyProbe";
    appInfo.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    appInfo.apiVersion = VK_API_VERSION_1_0;

    VkInstanceCreateInfo instInfo{};
    instInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instInfo.pApplicationInfo = &appInfo;

    VkResult vr = pCreateInstance(&instInfo, nullptr, &instance);
    if (vr != VK_SUCCESS || instance == VK_NULL_HANDLE) {
        char msg[128];
        std::snprintf(msg, sizeof(msg), "Vulkan Compute: unavailable (vkCreateInstance=%d)", static_cast<int>(vr));
        return msg;
    }

    pDestroyInstance = reinterpret_cast<PFN_vkDestroyInstance>(pGetInstProc(instance, "vkDestroyInstance"));
    auto pEnumPhys = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(pGetInstProc(instance, "vkEnumeratePhysicalDevices"));
    auto pGetProps = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(pGetInstProc(instance, "vkGetPhysicalDeviceProperties"));
    auto pGetQueueProps = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(pGetInstProc(instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
    auto pGetMemProps = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(pGetInstProc(instance, "vkGetPhysicalDeviceMemoryProperties"));
    auto pCreateDevice = reinterpret_cast<PFN_vkCreateDevice>(pGetInstProc(instance, "vkCreateDevice"));
    auto pGetDevProc = reinterpret_cast<PFN_vkGetDeviceProcAddr>(pGetInstProc(instance, "vkGetDeviceProcAddr"));
    if (!pEnumPhys || !pGetProps || !pGetQueueProps || !pGetMemProps || !pCreateDevice || !pGetDevProc) {
        return "Vulkan Compute: unavailable (missing instance entry points)";
    }

    uint32_t physCount = 0;
    vr = pEnumPhys(instance, &physCount, nullptr);
    if (vr != VK_SUCCESS || physCount == 0) {
        return "Vulkan Compute: unavailable (0 physical devices)";
    }
    std::vector<VkPhysicalDevice> physList(physCount);
    if (pEnumPhys(instance, &physCount, physList.data()) != VK_SUCCESS || physCount == 0) {
        return "Vulkan Compute: unavailable (enumerate devices failed)";
    }

    // Prefer hardware integrated/discrete GPU over software/CPU Vulkan implementations.
    VkPhysicalDevice phys = physList[0];
    VkPhysicalDeviceProperties props{};
    pGetProps(phys, &props);
    auto rankType = [](VkPhysicalDeviceType t) -> int {
        switch (t) {
            case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 3;
            case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:   return 3;
            case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:    return 2;
            case VK_PHYSICAL_DEVICE_TYPE_CPU:            return 1;
            default:                                     return 0;
        }
    };
    int bestRank = rankType(props.deviceType);
    for (uint32_t i = 1; i < physCount; ++i) {
        VkPhysicalDeviceProperties p{};
        pGetProps(physList[i], &p);
        const int r = rankType(p.deviceType);
        if (r > bestRank) {
            bestRank = r;
            phys = physList[i];
            props = p;
        }
    }

    uint32_t qCount = 0;
    pGetQueueProps(phys, &qCount, nullptr);
    if (qCount == 0) return "Vulkan Compute: unavailable (0 queue families)";
    std::vector<VkQueueFamilyProperties> qProps(qCount);
    pGetQueueProps(phys, &qCount, qProps.data());

    int computeQ = -1;
    bool dedicatedCompute = false;
    uint32_t computeQCnt = 0;
    for (uint32_t i = 0; i < qCount; ++i) {
        if (qProps[i].queueCount == 0) continue;
        const bool hasCompute = (qProps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0;
        if (!hasCompute) continue;
        const bool isDedicated = (qProps[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0;
        if (computeQ < 0 || (isDedicated && !dedicatedCompute)) {
            computeQ = static_cast<int>(i);
            dedicatedCompute = isDedicated;
            computeQCnt = qProps[i].queueCount;
        }
    }
    if (computeQ < 0) {
        char msg[384];
        std::snprintf(msg, sizeof(msg), "Vulkan Compute: unsupported (%.96s, no VK_QUEUE_COMPUTE_BIT)", props.deviceName);
        return msg;
    }

    // Create a real logical VkDevice with the compute queue family and verify SSBO + command pool.
    float qPrio = 1.0f;
    VkDeviceQueueCreateInfo qInfo{};
    qInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qInfo.queueFamilyIndex = static_cast<uint32_t>(computeQ);
    qInfo.queueCount = 1;
    qInfo.pQueuePriorities = &qPrio;

    VkDeviceCreateInfo devInfo{};
    devInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    devInfo.queueCreateInfoCount = 1;
    devInfo.pQueueCreateInfos = &qInfo;

    vr = pCreateDevice(phys, &devInfo, nullptr, &device);
    if (vr != VK_SUCCESS || device == VK_NULL_HANDLE) {
        char msg[384];
        std::snprintf(msg, sizeof(msg), "Vulkan Compute: dev err=%d (%.96s)", static_cast<int>(vr), props.deviceName);
        return msg;
    }

    pDestroyDevice = reinterpret_cast<PFN_vkDestroyDevice>(pGetDevProc(device, "vkDestroyDevice"));
    auto pGetQueue = reinterpret_cast<PFN_vkGetDeviceQueue>(pGetDevProc(device, "vkGetDeviceQueue"));
    auto pCreateBuffer = reinterpret_cast<PFN_vkCreateBuffer>(pGetDevProc(device, "vkCreateBuffer"));
    pDestroyBuffer = reinterpret_cast<PFN_vkDestroyBuffer>(pGetDevProc(device, "vkDestroyBuffer"));
    auto pGetBufMemReq = reinterpret_cast<PFN_vkGetBufferMemoryRequirements>(pGetDevProc(device, "vkGetBufferMemoryRequirements"));
    auto pAllocMem = reinterpret_cast<PFN_vkAllocateMemory>(pGetDevProc(device, "vkAllocateMemory"));
    pFreeMemory = reinterpret_cast<PFN_vkFreeMemory>(pGetDevProc(device, "vkFreeMemory"));
    auto pBindBufMem = reinterpret_cast<PFN_vkBindBufferMemory>(pGetDevProc(device, "vkBindBufferMemory"));
    auto pMapMem = reinterpret_cast<PFN_vkMapMemory>(pGetDevProc(device, "vkMapMemory"));
    auto pUnmapMem = reinterpret_cast<PFN_vkUnmapMemory>(pGetDevProc(device, "vkUnmapMemory"));
    auto pCreateCmdPool = reinterpret_cast<PFN_vkCreateCommandPool>(pGetDevProc(device, "vkCreateCommandPool"));
    pDestroyCommandPool = reinterpret_cast<PFN_vkDestroyCommandPool>(pGetDevProc(device, "vkDestroyCommandPool"));

    if (!pGetQueue || !pCreateBuffer || !pDestroyBuffer || !pGetBufMemReq || !pAllocMem ||
        !pFreeMemory || !pBindBufMem || !pMapMem || !pUnmapMem || !pCreateCmdPool || !pDestroyCommandPool) {
        return "Vulkan Compute: unavailable (missing device entry points)";
    }

    VkQueue queue = VK_NULL_HANDLE;
    pGetQueue(device, static_cast<uint32_t>(computeQ), 0, &queue);

    VkBufferCreateInfo bufInfo{};
    bufInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufInfo.size = 4096;
    bufInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bufInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    bool ssboOk = false;
    bool uma = false;
    if (pCreateBuffer(device, &bufInfo, nullptr, &buf) == VK_SUCCESS) {
        VkMemoryRequirements req{};
        pGetBufMemReq(device, buf, &req);
        VkPhysicalDeviceMemoryProperties memProps{};
        pGetMemProps(phys, &memProps);

        int bestMem = -1;
        const VkMemoryPropertyFlags wantUma =
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const VkMemoryPropertyFlags wantHost =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
            if ((req.memoryTypeBits & (1u << i)) == 0) continue;
            const VkMemoryPropertyFlags f = memProps.memoryTypes[i].propertyFlags;
            if ((f & wantUma) == wantUma) {
                bestMem = static_cast<int>(i);
                uma = true;
                break;
            }
            if (bestMem < 0 && (f & wantHost) == wantHost) {
                bestMem = static_cast<int>(i);
            }
        }
        if (bestMem >= 0) {
            VkMemoryAllocateInfo allocInfo{};
            allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            allocInfo.allocationSize = req.size;
            allocInfo.memoryTypeIndex = static_cast<uint32_t>(bestMem);
            if (pAllocMem(device, &allocInfo, nullptr, &mem) == VK_SUCCESS &&
                pBindBufMem(device, buf, mem, 0) == VK_SUCCESS) {
                void* mapped = nullptr;
                if (pMapMem(device, mem, 0, 64, 0, &mapped) == VK_SUCCESS && mapped != nullptr) {
                    auto* u32 = reinterpret_cast<uint32_t*>(mapped);
                    for (uint32_t k = 0; k < 16; ++k) u32[k] = k * 3u + 7u;
                    bool match = true;
                    for (uint32_t k = 0; k < 16; ++k) {
                        if (u32[k] != k * 3u + 7u) match = false;
                    }
                    pUnmapMem(device, mem);
                    ssboOk = match;
                }
            }
        }
    }

    VkCommandPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.queueFamilyIndex = static_cast<uint32_t>(computeQ);
    const bool poolOk = (pCreateCmdPool(device, &poolInfo, nullptr, &cmdPool) == VK_SUCCESS);

    const uint32_t apiVer = std::min(loaderVer, props.apiVersion);
    const uint32_t vMaj = VK_VERSION_MAJOR(apiVer);
    const uint32_t vMin = VK_VERSION_MINOR(apiVer);
    const uint32_t vPat = VK_VERSION_PATCH(apiVer);
    const uint32_t shmKb = props.limits.maxComputeSharedMemorySize / 1024u;
    const uint32_t wg = props.limits.maxComputeWorkGroupInvocations;
    const char* qKind = dedicatedCompute ? "ded" : "gfx";

    char outBuf[512];
    std::snprintf(
        outBuf,
        sizeof(outBuf),
        "Vulkan Compute: %s (%.96s, vk=%u.%u.%u, q=%d[%s,%u], wg=%u, shm=%uKB, uma=%s)",
        (queue != VK_NULL_HANDLE && ssboOk && poolOk) ? "OK" : "PARTIAL",
        props.deviceName,
        vMaj, vMin, vPat,
        computeQ, qKind, computeQCnt,
        wg, shmKb,
        uma ? "yes" : "no"
    );
    return outBuf;
#endif
}

}  // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_app_steady_NativeCore_nativeProbeVulkan(JNIEnv* env, jobject /* thiz */) {
    const std::string report = probeVulkanImpl();
    return env->NewStringUTF(report.c_str());
}
