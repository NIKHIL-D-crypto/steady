#include <jni.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define STEADY_HAS_NEON 1
#else
#define STEADY_HAS_NEON 0
#endif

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

inline int clampInt(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline float clampFloat(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline float lumaF(float r, float g, float b) {
    return 0.2126f * r + 0.7152f * g + 0.0722f * b;
}

inline float smoothstepF(float edge0, float edge1, float x) {
    const float t = clampFloat((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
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

struct GreyLevel {
    int w;
    int h;
    std::vector<uint8_t> g;
};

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
    const GreyLevel r1 = halveGrey(ref, w, h);
    const GreyLevel r2 = halveGrey(r1.g.data(), r1.w, r1.h);
    const GreyLevel i1 = halveGrey(img, w, h);
    const GreyLevel i2 = halveGrey(i1.g.data(), i1.w, i1.h);

    const int sw = r2.w;
    const int sh = r2.h;
    const int bx = static_cast<int>(std::lround(gx / 4.0f));
    const int by = static_cast<int>(std::lround(gy / 4.0f));
    const int tw = sw / cols;
    const int th = sh / rows;

    float dx[cols * rows];
    float dy[cols * rows];
    for (int k = 0; k < cols * rows; ++k) {
        dx[k] = static_cast<float>(gx);
        dy[k] = static_cast<float>(gy);
    }

    auto tileCost = [&](int x0, int x1, int y0, int y1, int ox, int oy) -> double {
        const int sdx = bx + ox;
        const int sdy = by + oy;
        int64_t sum = 0;
        int64_t cnt = 0;
        const int yStart = std::max(y0, -sdy);
        const int yEnd = std::min(y1, sh - sdy);
        const int xStart = std::max(x0, -sdx);
        const int xEnd = std::min(x1, sw - sdx);
        for (int y = yStart; y < yEnd; y += 2) {
            const uint8_t* ra = r2.g.data() + y * sw;
            const uint8_t* rb = i2.g.data() + (y + sdy) * sw + sdx;
            for (int x = xStart; x < xEnd; x += 2) {
                sum += std::abs(static_cast<int>(ra[x]) - static_cast<int>(rb[x]));
                cnt++;
            }
        }
        return (cnt > 20) ? (static_cast<double>(sum) / static_cast<double>(cnt)) : 1e300;
    };

    for (int ty = 0; ty < rows; ++ty) {
        for (int tx = 0; tx < cols; ++tx) {
            const int x0 = tx * tw + 8;
            const int x1 = std::min(sw - 8, (tx + 1) * tw - 8);
            const int y0 = ty * th + 8;
            const int y1 = std::min(sh - 8, (ty + 1) * th - 8);
            if (x1 <= x0 || y1 <= y0) continue;

            int64_t grad = 0;
            int64_t gCnt = 0;
            for (int yy = y0; yy < y1; yy += 2) {
                const uint8_t* row = r2.g.data() + yy * sw;
                for (int xx = x0; xx < x1; xx += 2) {
                    grad += std::abs(static_cast<int>(row[xx + 1]) - static_cast<int>(row[xx]));
                    gCnt++;
                }
            }
            if (gCnt == 0 || static_cast<double>(grad) / static_cast<double>(gCnt) < 3.0) continue;

            const double baseCost = tileCost(x0, x1, y0, y1, 0, 0);
            double bestCost = baseCost;
            int bestOx = 0;
            int bestOy = 0;
            for (int oy = -6; oy <= 6; oy += 2) {
                for (int ox = -6; ox <= 6; ox += 2) {
                    if (ox == 0 && oy == 0) continue;
                    const double c = tileCost(x0, x1, y0, y1, ox, oy);
                    if (c < bestCost) {
                        bestCost = c;
                        bestOx = ox;
                        bestOy = oy;
                    }
                }
            }
            const int cx = bestOx;
            const int cy = bestOy;
            for (int oy = cy - 1; oy <= cy + 1; ++oy) {
                for (int ox = cx - 1; ox <= cx + 1; ++ox) {
                    if (ox < -6 || ox > 6 || oy < -6 || oy > 6) continue;
                    const double c = tileCost(x0, x1, y0, y1, ox, oy);
                    if (c < bestCost) {
                        bestCost = c;
                        bestOx = ox;
                        bestOy = oy;
                    }
                }
            }
            if (bestCost < baseCost * 0.94) {
                dx[ty * cols + tx] = static_cast<float>(gx + bestOx * 4);
                dy[ty * cols + tx] = static_cast<float>(gy + bestOy * 4);
            }
        }
    }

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
                    ax += dx[ny * cols + nx] * wgt;
                    ay += dy[ny * cols + nx] * wgt;
                    ws += wgt;
                }
            }
            outDx[ty * cols + tx] = ax / ws;
            outDy[ty * cols + tx] = ay / ws;
        }
    }
}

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
    if (cols == 1 && rows == 1) {
        const float dxf = fdx[0];
        const float dyf = fdy[0];
        for (int y = y0; y < y1; ++y) {
            const int sy = clampInt(clampInt(static_cast<int>(y + dyf + 0.5f), 0, h - 1) - s0, 0, rawRows - 1);
            const int32_t* srcRow = raw + sy * w;
            int32_t* dstRow = out + (y - y0) * w;
            for (int x = 0; x < w; ++x) {
                const int sx = clampInt(static_cast<int>(x + dxf + 0.5f), 0, w - 1);
                dstRow[x] = srcRow[sx];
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

    for (int y = y0; y < y1; ++y) {
        const float v = clampFloat((y + 0.5f) * static_cast<float>(rows) / static_cast<float>(h) - 0.5f, 0.0f, maxRow);
        const int yi0 = static_cast<int>(std::floor(v));
        const int yi1 = std::min(yi0 + 1, rows - 1);
        const float ty = v - static_cast<float>(yi0);
        const float omtY = 1.0f - ty;
        const int r0 = yi0 * cols;
        const int r1 = yi1 * cols;
        int32_t* dstRow = out + (y - y0) * w;
        for (int x = 0; x < w; ++x) {
            const int a = xi0[x];
            const int b = xi1[x];
            const float tx = xt[x];
            const float omtX = 1.0f - tx;
            const float w00 = omtX * omtY;
            const float w10 = tx * omtY;
            const float w01 = omtX * ty;
            const float w11 = tx * ty;
            const float dxf = fdx[r0 + a] * w00 + fdx[r0 + b] * w10 + fdx[r1 + a] * w01 + fdx[r1 + b] * w11;
            const float dyf = fdy[r0 + a] * w00 + fdy[r0 + b] * w10 + fdy[r1 + a] * w01 + fdy[r1 + b] * w11;
            const int sx = clampInt(static_cast<int>(x + dxf + 0.5f), 0, w - 1);
            const int sy = clampInt(clampInt(static_cast<int>(y + dyf + 0.5f), 0, h - 1) - s0, 0, rawRows - 1);
            dstRow[x] = raw[sy * w + sx];
        }
    }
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
            float outR = static_cast<float>((c0 >> 16) & 255u) * kInv255;
            float outG = static_cast<float>((c0 >> 8) & 255u) * kInv255;
            float outB = static_cast<float>(c0 & 255u) * kInv255;
            const float l0 = lumaF(outR, outG, outB);

            if (pxDark != nullptr) {
                const float wd = wDark[p00] * w00 + wDark[p10] * w10 + wDark[p01] * w01 + wDark[p11] * w11;
                if (wd > 0.002f) {
                    const uint32_t cd = static_cast<uint32_t>(pxDark[o + x]);
                    const float rd = darkLift[(cd >> 16) & 255u];
                    const float gd = darkLift[(cd >> 8) & 255u];
                    const float bd = darkLift[cd & 255u];
                    const float pixGate = smoothstepF(0.70f, 0.92f, std::max(outR, std::max(outG, outB)));
                    const float wEff = wd * pixGate;
                    if (wEff > 0.002f && lumaF(rd, gd, bd) <= l0 + 0.05f) {
                        outR += (rd - outR) * wEff;
                        outG += (gd - outG) * wEff;
                        outB += (bd - outB) * wEff;
                    }
                }
            }

            if (pxBright != nullptr) {
                const float wb = wBright[p00] * w00 + wBright[p10] * w10 + wBright[p01] * w01 + wBright[p11] * w11;
                if (wb > 0.002f) {
                    const uint32_t cb = static_cast<uint32_t>(pxBright[o + x]);
                    const float rb = static_cast<float>((cb >> 16) & 255u) * kInv255;
                    const float gb = static_cast<float>((cb >> 8) & 255u) * kInv255;
                    const float bb = static_cast<float>(cb & 255u) * kInv255;
                    const float pixGate = 1.0f - smoothstepF(0.06f, 0.28f, l0);
                    const float wEff = wb * pixGate;
                    if (wEff > 0.002f && lumaF(rb, gb, bb) > l0) {
                        outR += (rb - outR) * wEff;
                        outG += (gb - outG) * wEff;
                        outB += (bb - outB) * wEff;
                    }
                }
            }

            const int ir = static_cast<int>(clampFloat(outR, 0.0f, 1.0f) * 255.0f + 0.5f);
            const int ig = static_cast<int>(clampFloat(outG, 0.0f, 1.0f) * 255.0f + 0.5f);
            const int ib = static_cast<int>(clampFloat(outB, 0.0f, 1.0f) * 255.0f + 0.5f);
            out[o + x] = static_cast<int32_t>((255u << 24) | (static_cast<uint32_t>(ir) << 16) |
                                              (static_cast<uint32_t>(ig) << 8) | static_cast<uint32_t>(ib));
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


struct DngInfo {
    bool littleEndian = true;
    int32_t width = 0;
    int32_t height = 0;
    int32_t bitsPerSample = 0;
    int32_t samplesPerPixel = 1;
    int32_t compression = 0;
    int32_t photometric = 0;
    int32_t rowsPerStrip = 0;
    int32_t tileWidth = 0;
    int32_t tileLength = 0;
    int32_t cfaRepeatW = 0;
    int32_t cfaRepeatH = 0;
    uint8_t cfaPattern[4] = {255, 255, 255, 255};
    bool hasCfaPattern = false;
    float blackLevel = -1.0f;
    int32_t whiteLevel = -1;
    bool hasLinearizationTable = false;
    int64_t fileSize = 0;
    std::vector<uint32_t> stripOffsets;
    std::vector<uint32_t> stripByteCounts;
    std::vector<uint32_t> tileOffsets;
    std::vector<uint32_t> tileByteCounts;
    bool stripsValid = false;
    bool stripsContiguous = false;
    bool tilesValid = false;
    bool stackable = false;
};

inline uint16_t readU16(const uint8_t* p, bool le) {
    return le ? static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8))
              : static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8) | p[1]);
}

inline uint32_t readU32(const uint8_t* p, bool le) {
    return le ? (static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                 (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24))
              : ((static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
                 (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]));
}

inline size_t tiffTypeSize(uint16_t type) {
    switch (type) {
        case 1: case 2: case 6: case 7: return 1;
        case 3: case 8: return 2;
        case 4: case 9: case 11: case 13: return 4;
        case 5: case 10: case 12: return 8;
        default: return 0;
    }
}

bool readFileAt(FILE* fp, int64_t fileSize, uint64_t offset, void* dst, size_t len) {
    if (len == 0) return true;
    if (offset > static_cast<uint64_t>(fileSize) || len > static_cast<uint64_t>(fileSize) - offset) {
        return false;
    }
    if (std::fseek(fp, static_cast<long>(offset), SEEK_SET) != 0) return false;
    return std::fread(dst, 1, len, fp) == len;
}

bool readTagRawBytes(
    FILE* fp,
    int64_t fileSize,
    bool le,
    uint16_t type,
    uint32_t count,
    const uint8_t inlineBytes[4],
    std::vector<uint8_t>& out,
    uint32_t maxCount = 65536
) {
    const size_t elemSz = tiffTypeSize(type);
    if (elemSz == 0 || count == 0 || count > maxCount) return false;
    const uint64_t total = static_cast<uint64_t>(count) * elemSz;
    if (total > 4 * 1024 * 1024ULL) return false;
    out.resize(static_cast<size_t>(total));
    if (total <= 4) {
        std::memcpy(out.data(), inlineBytes, static_cast<size_t>(total));
        return true;
    }
    const uint32_t off = readU32(inlineBytes, le);
    return readFileAt(fp, fileSize, off, out.data(), static_cast<size_t>(total));
}

bool readTagU32List(
    FILE* fp,
    int64_t fileSize,
    bool le,
    uint16_t type,
    uint32_t count,
    const uint8_t inlineBytes[4],
    std::vector<uint32_t>& out,
    uint32_t maxCount = 65536
) {
    if (type != 1 && type != 3 && type != 4 && type != 13) return false;
    std::vector<uint8_t> raw;
    if (!readTagRawBytes(fp, fileSize, le, type, count, inlineBytes, raw, maxCount)) return false;
    out.resize(count);
    for (uint32_t i = 0; i < count; ++i) {
        if (type == 1) out[i] = raw[i];
        else if (type == 3) out[i] = readU16(raw.data() + static_cast<size_t>(i) * 2, le);
        else out[i] = readU32(raw.data() + static_cast<size_t>(i) * 4, le);
    }
    return true;
}

bool parseDngFile(const char* path, DngInfo& best, std::string& err) {
    if (path == nullptr || path[0] == '\0') {
        err = "empty path";
        return false;
    }
    FILE* fp = std::fopen(path, "rb");
    if (fp == nullptr) {
        err = "open failed";
        return false;
    }
    struct FileCloser {
        FILE* f;
        ~FileCloser() { if (f != nullptr) std::fclose(f); }
    } closer{fp};

    if (std::fseek(fp, 0, SEEK_END) != 0) {
        err = "seek failed";
        return false;
    }
    const long sz = std::ftell(fp);
    if (sz < 8) {
        err = "file too small";
        return false;
    }
    const int64_t fileSize = static_cast<int64_t>(sz);

    uint8_t hdr[8];
    if (!readFileAt(fp, fileSize, 0, hdr, 8)) {
        err = "header read failed";
        return false;
    }
    bool le = true;
    if (hdr[0] == 'I' && hdr[1] == 'I') le = true;
    else if (hdr[0] == 'M' && hdr[1] == 'M') le = false;
    else {
        err = "bad TIFF endian";
        return false;
    }
    if (readU16(hdr + 2, le) != 42) {
        err = "bad TIFF magic";
        return false;
    }

    std::vector<uint32_t> queue;
    std::vector<uint32_t> visited;
    const uint32_t ifd0 = readU32(hdr + 4, le);
    if (ifd0 != 0) queue.push_back(ifd0);

    bool foundAny = false;
    while (!queue.empty() && visited.size() < 32) {
        const uint32_t off = queue.back();
        queue.pop_back();
        if (off == 0 || std::find(visited.begin(), visited.end(), off) != visited.end()) continue;
        visited.push_back(off);

        uint8_t cntBuf[2];
        if (!readFileAt(fp, fileSize, off, cntBuf, 2)) continue;
        const uint16_t numEntries = readU16(cntBuf, le);
        if (numEntries == 0 || numEntries > 4096) continue;

        const size_t tableBytes = static_cast<size_t>(numEntries) * 12 + 4;
        std::vector<uint8_t> table(tableBytes);
        if (!readFileAt(fp, fileSize, static_cast<uint64_t>(off) + 2, table.data(), tableBytes)) continue;

        DngInfo cur;
        cur.littleEndian = le;
        cur.fileSize = fileSize;

        for (uint16_t e = 0; e < numEntries; ++e) {
            const uint8_t* ent = table.data() + static_cast<size_t>(e) * 12;
            const uint16_t tag = readU16(ent, le);
            const uint16_t type = readU16(ent + 2, le);
            const uint32_t count = readU32(ent + 4, le);
            const uint8_t* inlineBytes = ent + 8;

            std::vector<uint32_t> vals;
            switch (tag) {
                case 256:  // ImageWidth
                    if (readTagU32List(fp, fileSize, le, type, count, inlineBytes, vals, 4) && !vals.empty())
                        cur.width = static_cast<int32_t>(vals[0]);
                    break;
                case 257:  // ImageLength
                    if (readTagU32List(fp, fileSize, le, type, count, inlineBytes, vals, 4) && !vals.empty())
                        cur.height = static_cast<int32_t>(vals[0]);
                    break;
                case 258:  // BitsPerSample
                    if (readTagU32List(fp, fileSize, le, type, count, inlineBytes, vals, 8) && !vals.empty())
                        cur.bitsPerSample = static_cast<int32_t>(vals[0]);
                    break;
                case 259:  // Compression
                    if (readTagU32List(fp, fileSize, le, type, count, inlineBytes, vals, 4) && !vals.empty())
                        cur.compression = static_cast<int32_t>(vals[0]);
                    break;
                case 262:  // PhotometricInterpretation
                    if (readTagU32List(fp, fileSize, le, type, count, inlineBytes, vals, 4) && !vals.empty())
                        cur.photometric = static_cast<int32_t>(vals[0]);
                    break;
                case 273:  // StripOffsets
                    readTagU32List(fp, fileSize, le, type, count, inlineBytes, cur.stripOffsets);
                    break;
                case 277:  // SamplesPerPixel
                    if (readTagU32List(fp, fileSize, le, type, count, inlineBytes, vals, 4) && !vals.empty())
                        cur.samplesPerPixel = static_cast<int32_t>(vals[0]);
                    break;
                case 278:  // RowsPerStrip
                    if (readTagU32List(fp, fileSize, le, type, count, inlineBytes, vals, 4) && !vals.empty())
                        cur.rowsPerStrip = static_cast<int32_t>(vals[0]);
                    break;
                case 279:  // StripByteCounts
                    readTagU32List(fp, fileSize, le, type, count, inlineBytes, cur.stripByteCounts);
                    break;
                case 322:  // TileWidth
                    if (readTagU32List(fp, fileSize, le, type, count, inlineBytes, vals, 4) && !vals.empty())
                        cur.tileWidth = static_cast<int32_t>(vals[0]);
                    break;
                case 323:  // TileLength
                    if (readTagU32List(fp, fileSize, le, type, count, inlineBytes, vals, 4) && !vals.empty())
                        cur.tileLength = static_cast<int32_t>(vals[0]);
                    break;
                case 324:  // TileOffsets
                    readTagU32List(fp, fileSize, le, type, count, inlineBytes, cur.tileOffsets);
                    break;
                case 325:  // TileByteCounts
                    readTagU32List(fp, fileSize, le, type, count, inlineBytes, cur.tileByteCounts);
                    break;
                case 330:  // SubIFDs
                    if (readTagU32List(fp, fileSize, le, type, count, inlineBytes, vals, 16)) {
                        for (uint32_t subOff : vals) {
                            if (subOff != 0) queue.push_back(subOff);
                        }
                    }
                    break;
                case 33421:  // CFARepeatPatternDim
                    if (readTagU32List(fp, fileSize, le, type, count, inlineBytes, vals, 4) && vals.size() >= 2) {
                        cur.cfaRepeatH = static_cast<int32_t>(vals[0]);
                        cur.cfaRepeatW = static_cast<int32_t>(vals[1]);
                    }
                    break;
                case 33422: {  // CFAPattern
                    std::vector<uint8_t> raw;
                    if (readTagRawBytes(fp, fileSize, le, type, count, inlineBytes, raw, 16) && raw.size() >= 4) {
                        for (int k = 0; k < 4; ++k) cur.cfaPattern[k] = raw[k];
                        cur.hasCfaPattern = true;
                    }
                    break;
                }
                case 50712:  // LinearizationTable
                    if (count > 0) cur.hasLinearizationTable = true;
                    break;
                case 50714: {  // BlackLevel
                    if (type == 5) {
                        std::vector<uint8_t> raw;
                        if (readTagRawBytes(fp, fileSize, le, type, count, inlineBytes, raw, 16) && count > 0) {
                            double sum = 0.0;
                            int valid = 0;
                            for (uint32_t k = 0; k < count; ++k) {
                                const uint32_t num = readU32(raw.data() + static_cast<size_t>(k) * 8, le);
                                const uint32_t den = readU32(raw.data() + static_cast<size_t>(k) * 8 + 4, le);
                                if (den != 0) {
                                    sum += static_cast<double>(num) / static_cast<double>(den);
                                    valid++;
                                }
                            }
                            if (valid > 0) cur.blackLevel = static_cast<float>(sum / valid);
                        }
                    } else if (readTagU32List(fp, fileSize, le, type, count, inlineBytes, vals, 16) && !vals.empty()) {
                        double sum = 0.0;
                        for (uint32_t v : vals) sum += static_cast<double>(v);
                        cur.blackLevel = static_cast<float>(sum / static_cast<double>(vals.size()));
                    }
                    break;
                }
                case 50717:  // WhiteLevel
                    if (readTagU32List(fp, fileSize, le, type, count, inlineBytes, vals, 8) && !vals.empty())
                        cur.whiteLevel = static_cast<int32_t>(vals[0]);
                    break;
                default:
                    break;
            }
        }

        const uint32_t nextIfd = readU32(table.data() + static_cast<size_t>(numEntries) * 12, le);
        if (nextIfd != 0) queue.push_back(nextIfd);

        if (cur.width > 0 && cur.height > 0) {
            if (cur.rowsPerStrip <= 0) cur.rowsPerStrip = cur.height;
            const bool curIsCfa = (cur.photometric == 32803);
            const bool bestIsCfa = (best.photometric == 32803);
            const int64_t curPx = static_cast<int64_t>(cur.width) * cur.height;
            const int64_t bestPx = static_cast<int64_t>(best.width) * best.height;
            if (!foundAny || (curIsCfa && !bestIsCfa) || (curIsCfa == bestIsCfa && curPx > bestPx)) {
                best = std::move(cur);
                foundAny = true;
            }
        }
    }

    if (!foundAny) {
        err = "no image IFD found";
        return false;
    }

    const uint64_t expectedBytes =
        static_cast<uint64_t>(best.width) * static_cast<uint64_t>(best.height) *
        static_cast<uint64_t>(std::max(1, best.bitsPerSample / 8)) *
        static_cast<uint64_t>(std::max(1, best.samplesPerPixel));

    if (!best.stripOffsets.empty() && best.stripOffsets.size() == best.stripByteCounts.size()) {
        uint64_t sumBytes = 0;
        bool inBounds = true;
        bool contig = true;
        for (size_t i = 0; i < best.stripOffsets.size(); ++i) {
            const uint64_t sOff = best.stripOffsets[i];
            const uint64_t sCnt = best.stripByteCounts[i];
            if (sOff > static_cast<uint64_t>(best.fileSize) ||
                sCnt > static_cast<uint64_t>(best.fileSize) - sOff) {
                inBounds = false;
                break;
            }
            if (i > 0) {
                const uint64_t prevEnd =
                    static_cast<uint64_t>(best.stripOffsets[i - 1]) + best.stripByteCounts[i - 1];
                if (prevEnd != sOff) contig = false;
            }
            sumBytes += sCnt;
        }
        best.stripsValid = inBounds && (best.compression != 1 || sumBytes == expectedBytes);
        best.stripsContiguous = best.stripsValid && contig;
    }

    if (!best.tileOffsets.empty() && best.tileOffsets.size() == best.tileByteCounts.size()) {
        bool inBounds = true;
        for (size_t i = 0; i < best.tileOffsets.size(); ++i) {
            const uint64_t tOff = best.tileOffsets[i];
            const uint64_t tCnt = best.tileByteCounts[i];
            if (tOff > static_cast<uint64_t>(best.fileSize) ||
                tCnt > static_cast<uint64_t>(best.fileSize) - tOff) {
                inBounds = false;
                break;
            }
        }
        best.tilesValid = inBounds && best.tileWidth > 0 && best.tileLength > 0;
    }

    best.stackable = (best.photometric == 32803) &&
                     (best.samplesPerPixel == 1) &&
                     (best.compression == 1) &&
                     (best.bitsPerSample == 16) &&
                     !best.hasLinearizationTable &&
                     best.stripsValid;
    return true;
}

std::string formatDngProbe(const DngInfo& d) {
    char cfaStr[8] = "-";
    if (d.hasCfaPattern) {
        for (int i = 0; i < 4; ++i) {
            cfaStr[i] = (d.cfaPattern[i] == 0) ? 'R'
                      : (d.cfaPattern[i] == 1) ? 'G'
                      : (d.cfaPattern[i] == 2) ? 'B' : '?';
        }
        cfaStr[4] = '\0';
    }
    char layout[48];
    if (!d.stripOffsets.empty()) {
        std::snprintf(
            layout, sizeof(layout), "strips=%zu(%s)",
            d.stripOffsets.size(),
            d.stripsContiguous ? "contig" : (d.stripsValid ? "split" : "bad")
        );
    } else if (!d.tileOffsets.empty()) {
        std::snprintf(
            layout, sizeof(layout), "tiles=%zu(%dx%d%s)",
            d.tileOffsets.size(), d.tileWidth, d.tileLength,
            d.tilesValid ? "" : ",bad"
        );
    } else {
        std::snprintf(layout, sizeof(layout), "layout=none");
    }

    char reason[64] = "";
    if (!d.stackable) {
        std::string r;
        if (d.photometric != 32803) r += "non-cfa,";
        if (d.compression != 1) r += "comp=" + std::to_string(d.compression) + ",";
        if (d.bitsPerSample != 16) r += std::to_string(d.bitsPerSample) + "b,";
        if (d.hasLinearizationTable) r += "lin-lut,";
        if (!d.stripsValid) r += (!d.tileOffsets.empty() ? "tiled," : "bad-strips,");
        if (!r.empty()) r.pop_back();
        std::snprintf(reason, sizeof(reason), "(%s)", r.c_str());
    }

    char buf[224];
    std::snprintf(
        buf, sizeof(buf),
        "%dx%d %db %s comp=%d cfa=%s %s blk=%.0f wht=%d stackable=%s%s",
        d.width, d.height, d.bitsPerSample, d.littleEndian ? "LE" : "BE",
        d.compression, cfaStr, layout,
        d.blackLevel >= 0.0f ? d.blackLevel : -1.0f,
        d.whiteLevel,
        d.stackable ? "yes" : "no",
        reason
    );
    return std::string(buf);
}

}  // namespace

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

extern "C" JNIEXPORT jstring JNICALL
Java_app_steady_NativeCore_nativeProbeDng(
    JNIEnv* env,
    jobject /* thiz */,
    jstring pathStr
) {
    if (pathStr == nullptr) return env->NewStringUTF("err: null path");
    const char* path = env->GetStringUTFChars(pathStr, nullptr);
    if (path == nullptr) return env->NewStringUTF("err: utf chars");

    DngInfo info;
    std::string err;
    std::string out;
    if (parseDngFile(path, info, err)) {
        out = formatDngProbe(info);
    } else {
        out = "err: " + err;
    }

    env->ReleaseStringUTFChars(pathStr, path);
    return env->NewStringUTF(out.c_str());
}
