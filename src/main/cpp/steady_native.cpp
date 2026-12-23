#include <jni.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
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


inline void readRawRows(
    FILE* fp,
    int w,
    int sy0,
    int count,
    uint16_t* dst
) {
    if (count <= 0) return;
    const uint64_t byteOff = static_cast<uint64_t>(sy0) * static_cast<uint64_t>(w) * sizeof(uint16_t);
    const size_t totalSamples = static_cast<size_t>(count) * static_cast<size_t>(w);
    if (std::fseek(fp, static_cast<long>(byteOff), SEEK_SET) == 0) {
        const size_t got = std::fread(dst, sizeof(uint16_t), totalSamples, fp);
        if (got < totalSamples) {
            std::memset(dst + got, 0, (totalSamples - got) * sizeof(uint16_t));
        }
    } else {
        std::memset(dst, 0, totalSamples * sizeof(uint16_t));
    }
}

// Refines an initial half-res shift by +/-1 pixel using L1 SAD when exposure matches closely.
void refineHalfShiftSad(
    const uint8_t* ref,
    const uint8_t* img,
    int hw,
    int hh,
    int& dx,
    int& dy
) {
    auto sadCost = [&](int sdx, int sdy) -> double {
        const int yStart = std::max(0, -sdy);
        const int yEnd = std::min(hh, hh - sdy);
        const int xStart = std::max(0, -sdx);
        const int xEnd = std::min(hw, hw - sdx);
        int64_t sum = 0;
        int64_t cnt = 0;
        for (int y = yStart; y < yEnd; y += 4) {
            const uint8_t* ra = ref + static_cast<size_t>(y) * hw;
            const uint8_t* rb = img + static_cast<size_t>(y + sdy) * hw + sdx;
            for (int x = xStart; x < xEnd; x += 4) {
                sum += std::abs(static_cast<int>(ra[x]) - static_cast<int>(rb[x]));
                cnt++;
            }
        }
        return (cnt > 64) ? (static_cast<double>(sum) / static_cast<double>(cnt)) : 1e300;
    };

    double best = sadCost(dx, dy);
    int bx = dx;
    int by = dy;
    for (int oy = -1; oy <= 1; ++oy) {
        for (int ox = -1; ox <= 1; ++ox) {
            if (ox == 0 && oy == 0) continue;
            const double c = sadCost(dx + ox, dy + oy);
            if (c < best * 0.995) {
                best = c;
                bx = dx + ox;
                by = dy + oy;
            }
        }
    }
    dx = bx;
    dy = by;
}

#if STEADY_HAS_NEON
inline float32x4_t neonRecip(float32x4_t x) {
    float32x4_t inv = vrecpeq_f32(x);
    inv = vmulq_f32(inv, vrecpsq_f32(x, inv));
    inv = vmulq_f32(inv, vrecpsq_f32(x, inv));
    return inv;
}
#endif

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

constexpr int kRawTileCols = 4;
constexpr int kRawTileRows = 3;
constexpr int kRawTileCount = kRawTileCols * kRawTileRows;
constexpr int kRawMaxLocalHalf = 16;  // +/-32 full-res Bayer px local delta from global shift

struct RawTileGrid {
    int dx[kRawTileCount]{};
    int dy[kRawTileCount]{};
    int gdx = 0;
    int gdy = 0;
    int maxDeltaPx = 0;
};

inline int quantEven(float v) {
    return static_cast<int>(std::lround(v * 0.5f)) * 2;
}

// Bilinearly interpolates (and gently extrapolates at outer borders) a 4x3 tile grid at full-res (x, y),
// returning strictly even Bayer-locked integer shifts clamped within safe strip-read margins.
inline void evalEvenTileShift(
    const RawTileGrid& grid,
    int w,
    int h,
    int x,
    int y,
    int& outDx,
    int& outDy
) {
    const float u = (static_cast<float>(x) + 0.5f) * static_cast<float>(kRawTileCols) / static_cast<float>(w) - 0.5f;
    const float v = (static_cast<float>(y) + 0.5f) * static_cast<float>(kRawTileRows) / static_cast<float>(h) - 0.5f;

    int i0, i1;
    float tx;
    if (u <= 0.0f) {
        i0 = 0; i1 = 1; tx = std::max(-0.5f, u);
    } else if (u >= static_cast<float>(kRawTileCols - 1)) {
        i0 = kRawTileCols - 2; i1 = kRawTileCols - 1; tx = std::min(1.5f, u - static_cast<float>(i0));
    } else {
        i0 = static_cast<int>(std::floor(u));
        i1 = i0 + 1;
        tx = u - static_cast<float>(i0);
    }

    int j0, j1;
    float ty;
    if (v <= 0.0f) {
        j0 = 0; j1 = 1; ty = std::max(-0.5f, v);
    } else if (v >= static_cast<float>(kRawTileRows - 1)) {
        j0 = kRawTileRows - 2; j1 = kRawTileRows - 1; ty = std::min(1.5f, v - static_cast<float>(j0));
    } else {
        j0 = static_cast<int>(std::floor(v));
        j1 = j0 + 1;
        ty = v - static_cast<float>(j0);
    }

    const float omtX = 1.0f - tx;
    const float omtY = 1.0f - ty;
    const float w00 = omtX * omtY;
    const float w10 = tx * omtY;
    const float w01 = omtX * ty;
    const float w11 = tx * ty;

    const int r0 = j0 * kRawTileCols;
    const int r1 = j1 * kRawTileCols;
    const float fdx = grid.dx[r0 + i0] * w00 + grid.dx[r0 + i1] * w10 +
                      grid.dx[r1 + i0] * w01 + grid.dx[r1 + i1] * w11;
    const float fdy = grid.dy[r0 + i0] * w00 + grid.dy[r0 + i1] * w10 +
                      grid.dy[r1 + i0] * w01 + grid.dy[r1 + i1] * w11;

    constexpr int kMaxExtrapPx = (kRawMaxLocalHalf + 4) * 2;  // +/-40 full-res px max from global shift
    outDx = clampInt(quantEven(fdx), grid.gdx - kMaxExtrapPx, grid.gdx + kMaxExtrapPx);
    outDy = clampInt(quantEven(fdy), grid.gdy - kMaxExtrapPx, grid.gdy + kMaxExtrapPx);
}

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

// Merges a horizontal segment [segX0, segX1) of a 2-row Bayer pair across m aligned frames
// using 2x2 quad-coupled Tukey biweight rejection so all 4 Bayer phases share one motion weight.
void mergeBayerSegment(
    const uint16_t* const* row0Ptrs,
    const uint16_t* const* row1Ptrs,
    const uint8_t* rowValid,
    const int* dx,
    const float* gain,
    int m,
    int refIdx,
    int w,
    int segX0,
    int segX1,
    bool allHorizInBounds,
    float blk,
    float wht,
    float clipThresh,
    float sigmaSq,
    float shotSlope,
    uint16_t* out0,
    uint16_t* out1
) {
    constexpr float kTukeyScale = 24.5f;  // (3.5^2) * 2 (pairwise noise variance)
    const uint16_t* ref0 = row0Ptrs[refIdx];
    const uint16_t* ref1 = row1Ptrs[refIdx];

    auto mergeScalarRange = [&](int xStart, int xEnd) {
        for (int x = xStart; x < xEnd; x += 2) {
            const float f00 = static_cast<float>(ref0[x]);
            const float f01 = static_cast<float>(ref0[x + 1]);
            const float f10 = static_cast<float>(ref1[x]);
            const float f11 = static_cast<float>(ref1[x + 1]);

            const float avgSig = std::max(0.0f, 0.25f * (f00 + f01 + f10 + f11) - blk);
            const float invLimitSq = 1.0f / (kTukeyScale * (sigmaSq + shotSlope * avgSig));
            const bool refClipped = (f00 >= clipThresh) || (f01 >= clipThresh) ||
                                    (f10 >= clipThresh) || (f11 >= clipThresh);

            float s00 = f00;
            float s01 = f01;
            float s10 = f10;
            float s11 = f11;
            float wSum = 1.0f;

            for (int k = 0; k < m; ++k) {
                if (k == refIdx || !rowValid[k]) continue;
                const int sx = x + dx[k];
                if (sx < 0 || sx + 1 >= w) continue;

                const float raw00 = static_cast<float>(row0Ptrs[k][sx]);
                const float raw01 = static_cast<float>(row0Ptrs[k][sx + 1]);
                const float raw10 = static_cast<float>(row1Ptrs[k][sx]);
                const float raw11 = static_cast<float>(row1Ptrs[k][sx + 1]);

                const bool kClipped = (raw00 >= clipThresh) || (raw01 >= clipThresh) ||
                                      (raw10 >= clipThresh) || (raw11 >= clipThresh);
                if (refClipped || kClipped) continue;

                const float gk = gain[k];
                const float k00 = (gk == 1.0f) ? raw00 : (blk + (raw00 - blk) * gk);
                const float k01 = (gk == 1.0f) ? raw01 : (blk + (raw01 - blk) * gk);
                const float k10 = (gk == 1.0f) ? raw10 : (blk + (raw10 - blk) * gk);
                const float k11 = (gk == 1.0f) ? raw11 : (blk + (raw11 - blk) * gk);

                const float d00 = k00 - f00;
                const float d01 = k01 - f01;
                const float d10 = k10 - f10;
                const float d11 = k11 - f11;
                const float meanD2 = 0.25f * (d00 * d00 + d01 * d01 + d10 * d10 + d11 * d11);
                const float u = meanD2 * invLimitSq;
                if (u < 1.0f) {
                    const float t = 1.0f - u;
                    const float wt = t * t;
                    s00 += k00 * wt;
                    s01 += k01 * wt;
                    s10 += k10 * wt;
                    s11 += k11 * wt;
                    wSum += wt;
                }
            }

            const float invW = 1.0f / wSum;
            out0[x]     = static_cast<uint16_t>(clampFloat(s00 * invW, 0.0f, wht) + 0.5f);
            out0[x + 1] = static_cast<uint16_t>(clampFloat(s01 * invW, 0.0f, wht) + 0.5f);
            out1[x]     = static_cast<uint16_t>(clampFloat(s10 * invW, 0.0f, wht) + 0.5f);
            out1[x + 1] = static_cast<uint16_t>(clampFloat(s11 * invW, 0.0f, wht) + 0.5f);
        }
    };

    if (!allHorizInBounds) {
        mergeScalarRange(segX0, segX1);
        return;
    }

    int x = segX0;
#if STEADY_HAS_NEON
    const float32x4_t vZero = vdupq_n_f32(0.0f);
    const float32x4_t vOne = vdupq_n_f32(1.0f);
    const float32x4_t vQuarter = vdupq_n_f32(0.25f);
    const float32x4_t vHalf = vdupq_n_f32(0.5f);
    const float32x4_t vBlk = vdupq_n_f32(blk);
    const float32x4_t vWht = vdupq_n_f32(wht);
    const float32x4_t vClip = vdupq_n_f32(clipThresh);
    const float32x4_t vSigmaSq = vdupq_n_f32(sigmaSq);
    const float32x4_t vShotSlope = vdupq_n_f32(shotSlope);
    const float32x4_t vTukey = vdupq_n_f32(kTukeyScale);

    for (; x + 8 <= segX1; x += 8) {
        const uint16x4x2_t r0Pair = vld2_u16(ref0 + x);
        const uint16x4x2_t r1Pair = vld2_u16(ref1 + x);
        const float32x4_t f00 = vcvtq_f32_u32(vmovl_u16(r0Pair.val[0]));
        const float32x4_t f01 = vcvtq_f32_u32(vmovl_u16(r0Pair.val[1]));
        const float32x4_t f10 = vcvtq_f32_u32(vmovl_u16(r1Pair.val[0]));
        const float32x4_t f11 = vcvtq_f32_u32(vmovl_u16(r1Pair.val[1]));

        const float32x4_t qSum = vaddq_f32(vaddq_f32(f00, f01), vaddq_f32(f10, f11));
        const float32x4_t avgSig = vmaxq_f32(vZero, vsubq_f32(vmulq_f32(qSum, vQuarter), vBlk));
        const float32x4_t limitSq = vmulq_f32(vTukey, vmlaq_f32(vSigmaSq, vShotSlope, avgSig));
        const float32x4_t invLimitSq = neonRecip(limitSq);

        const uint32x4_t refClipMask = vorrq_u32(
            vorrq_u32(vcgeq_f32(f00, vClip), vcgeq_f32(f01, vClip)),
            vorrq_u32(vcgeq_f32(f10, vClip), vcgeq_f32(f11, vClip))
        );

        float32x4_t s00 = f00;
        float32x4_t s01 = f01;
        float32x4_t s10 = f10;
        float32x4_t s11 = f11;
        float32x4_t wSum = vOne;

        for (int k = 0; k < m; ++k) {
            if (k == refIdx || !rowValid[k]) continue;
            const int sx = x + dx[k];
            const uint16x4x2_t k0Pair = vld2_u16(row0Ptrs[k] + sx);
            const uint16x4x2_t k1Pair = vld2_u16(row1Ptrs[k] + sx);
            float32x4_t k00 = vcvtq_f32_u32(vmovl_u16(k0Pair.val[0]));
            float32x4_t k01 = vcvtq_f32_u32(vmovl_u16(k0Pair.val[1]));
            float32x4_t k10 = vcvtq_f32_u32(vmovl_u16(k1Pair.val[0]));
            float32x4_t k11 = vcvtq_f32_u32(vmovl_u16(k1Pair.val[1]));

            const uint32x4_t kClipMask = vorrq_u32(
                vorrq_u32(vcgeq_f32(k00, vClip), vcgeq_f32(k01, vClip)),
                vorrq_u32(vcgeq_f32(k10, vClip), vcgeq_f32(k11, vClip))
            );
            const uint32x4_t validMask = vmvnq_u32(vorrq_u32(refClipMask, kClipMask));

            const float gk = gain[k];
            if (gk != 1.0f) {
                const float32x4_t vGk = vdupq_n_f32(gk);
                k00 = vmlaq_f32(vBlk, vsubq_f32(k00, vBlk), vGk);
                k01 = vmlaq_f32(vBlk, vsubq_f32(k01, vBlk), vGk);
                k10 = vmlaq_f32(vBlk, vsubq_f32(k10, vBlk), vGk);
                k11 = vmlaq_f32(vBlk, vsubq_f32(k11, vBlk), vGk);
            }

            const float32x4_t d00 = vsubq_f32(k00, f00);
            const float32x4_t d01 = vsubq_f32(k01, f01);
            const float32x4_t d10 = vsubq_f32(k10, f10);
            const float32x4_t d11 = vsubq_f32(k11, f11);
            float32x4_t d2 = vmulq_f32(d00, d00);
            d2 = vmlaq_f32(d2, d01, d01);
            d2 = vmlaq_f32(d2, d10, d10);
            d2 = vmlaq_f32(d2, d11, d11);

            const float32x4_t u = vmulq_f32(vmulq_f32(d2, vQuarter), invLimitSq);
            const float32x4_t t = vmaxq_f32(vZero, vsubq_f32(vOne, u));
            float32x4_t wt = vmulq_f32(t, t);
            wt = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(wt), validMask));

            s00 = vmlaq_f32(s00, k00, wt);
            s01 = vmlaq_f32(s01, k01, wt);
            s10 = vmlaq_f32(s10, k10, wt);
            s11 = vmlaq_f32(s11, k11, wt);
            wSum = vaddq_f32(wSum, wt);
        }

        const float32x4_t invW = neonRecip(wSum);
        const float32x4_t o00 = vaddq_f32(vminq_f32(vWht, vmaxq_f32(vZero, vmulq_f32(s00, invW))), vHalf);
        const float32x4_t o01 = vaddq_f32(vminq_f32(vWht, vmaxq_f32(vZero, vmulq_f32(s01, invW))), vHalf);
        const float32x4_t o10 = vaddq_f32(vminq_f32(vWht, vmaxq_f32(vZero, vmulq_f32(s10, invW))), vHalf);
        const float32x4_t o11 = vaddq_f32(vminq_f32(vWht, vmaxq_f32(vZero, vmulq_f32(s11, invW))), vHalf);

        uint16x4x2_t dst0;
        dst0.val[0] = vmovn_u32(vcvtq_u32_f32(o00));
        dst0.val[1] = vmovn_u32(vcvtq_u32_f32(o01));
        vst2_u16(out0 + x, dst0);

        uint16x4x2_t dst1;
        dst1.val[0] = vmovn_u32(vcvtq_u32_f32(o10));
        dst1.val[1] = vmovn_u32(vcvtq_u32_f32(o11));
        vst2_u16(out1 + x, dst1);
    }
#endif

    if (x < segX1) mergeScalarRange(x, segX1);
}

std::string stackRawFilesImpl(
    const std::vector<std::string>& paths,
    const std::string& outPath,
    int w,
    int h,
    int cfa,
    float blackLevel,
    int whiteLevel,
    int& outRefIdx
) {
    auto nowMs = []() -> int64_t {
        struct timespec ts{};
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return static_cast<int64_t>(ts.tv_sec) * 1000LL + static_cast<int64_t>(ts.tv_nsec) / 1000000LL;
    };

    const int m = static_cast<int>(paths.size());
    if (m < 2 || m > 8) return "err: need 2..8 RAW frames";
    if (w < 16 || h < 16 || (w & 1) != 0 || (h & 1) != 0) return "err: invalid RAW dimensions";
    if (outPath.empty()) return "err: empty output path";

    const uint64_t expectedBytes = static_cast<uint64_t>(w) * static_cast<uint64_t>(h) * sizeof(uint16_t);
    for (int k = 0; k < m; ++k) {
        FILE* fp = std::fopen(paths[k].c_str(), "rb");
        if (fp == nullptr) return "err: open input failed";
        std::fseek(fp, 0, SEEK_END);
        const long sz = std::ftell(fp);
        std::fclose(fp);
        if (sz < 0 || static_cast<uint64_t>(sz) < expectedBytes) {
            return "err: input RAW truncated";
        }
    }

    const float blk = (blackLevel >= 0.0f) ? blackLevel : 0.0f;
    const float wht = (whiteLevel > static_cast<int>(blk) + 16) ? static_cast<float>(whiteLevel) : 1023.0f;
    const float dynRange = std::max(64.0f, wht - blk);
    const float clipThresh = wht - 2.0f;

    // Precompute sqrt-gamma LUT (uint16 -> uint8) so half-res green proxies have clean shadow contrast.
    std::vector<uint8_t> lut(65536);
    const float invRange = 1.0f / dynRange;
    for (int v = 0; v < 65536; ++v) {
        const float norm = clampFloat((static_cast<float>(v) - blk) * invRange, 0.0f, 1.0f);
        lut[v] = static_cast<uint8_t>(clampInt(static_cast<int>(std::sqrt(norm) * 255.0f + 0.5f), 0, 255));
    }

    // Stage 1: Build half-res 8-bit green frames in parallel (3.1 MB each for 4080x3072).
    const int64_t tRead0 = nowMs();
    const int hw = w / 2;
    const int hh = h / 2;
    std::vector<std::vector<uint8_t>> halfGrey(static_cast<size_t>(m));
    std::vector<double> meanLin(static_cast<size_t>(m), 0.0);
    std::vector<uint8_t> readOk(static_cast<size_t>(m), 0);

    auto buildHalf = [&](int k) {
        FILE* fp = std::fopen(paths[k].c_str(), "rb");
        if (fp == nullptr) return;
        halfGrey[k].resize(static_cast<size_t>(hw) * static_cast<size_t>(hh));
        constexpr int kReadRows = 64;
        std::vector<uint16_t> buf(static_cast<size_t>(kReadRows) * static_cast<size_t>(w));
        double linSum = 0.0;
        int64_t linCnt = 0;
        const bool antiDiagG = (cfa == 0 || cfa == 3);  // RGGB or BGGR
        const bool mainDiagG = (cfa == 1 || cfa == 2);  // GRBG or GBRG
        const uint16_t blkU = static_cast<uint16_t>(clampInt(static_cast<int>(blk), 0, 65535));
        const uint16_t clipU = static_cast<uint16_t>(clampInt(static_cast<int>(clipThresh), 0, 65535));

        for (int y0 = 0; y0 < h; y0 += kReadRows) {
            const int rows = std::min(kReadRows, h - y0);
            const size_t need = static_cast<size_t>(rows) * static_cast<size_t>(w);
            if (std::fread(buf.data(), sizeof(uint16_t), need, fp) != need) {
                std::fclose(fp);
                return;
            }
            for (int r = 0; r < rows; r += 2) {
                const uint16_t* r0 = buf.data() + static_cast<size_t>(r) * w;
                const uint16_t* r1 = r0 + w;
                uint8_t* dst = halfGrey[k].data() + static_cast<size_t>((y0 + r) / 2) * hw;
                if (antiDiagG) {
                    for (int hx = 0; hx < hw; ++hx) {
                        const int x = hx * 2;
                        const uint32_t g = (static_cast<uint32_t>(r0[x + 1]) + r1[x] + 1u) >> 1;
                        dst[hx] = lut[g];
                        if ((hx & 3) == 0 && g > blkU && g < clipU) {
                            linSum += static_cast<double>(g) - blk;
                            linCnt++;
                        }
                    }
                } else if (mainDiagG) {
                    for (int hx = 0; hx < hw; ++hx) {
                        const int x = hx * 2;
                        const uint32_t g = (static_cast<uint32_t>(r0[x]) + r1[x + 1] + 1u) >> 1;
                        dst[hx] = lut[g];
                        if ((hx & 3) == 0 && g > blkU && g < clipU) {
                            linSum += static_cast<double>(g) - blk;
                            linCnt++;
                        }
                    }
                } else {
                    for (int hx = 0; hx < hw; ++hx) {
                        const int x = hx * 2;
                        const uint32_t g = (static_cast<uint32_t>(r0[x]) + r0[x + 1] + r1[x] + r1[x + 1] + 2u) >> 2;
                        dst[hx] = lut[g];
                        if ((hx & 3) == 0 && g > blkU && g < clipU) {
                            linSum += static_cast<double>(g) - blk;
                            linCnt++;
                        }
                    }
                }
            }
        }
        std::fclose(fp);
        meanLin[k] = (linCnt > 0) ? (linSum / static_cast<double>(linCnt)) : 0.0;
        readOk[k] = 1;
    };

    {
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(m - 1));
        for (int k = 1; k < m; ++k) workers.emplace_back(buildHalf, k);
        buildHalf(0);
        for (auto& th : workers) th.join();
    }
    for (int k = 0; k < m; ++k) {
        if (!readOk[k]) return "err: read input failed";
    }
    const int64_t readMs = nowMs() - tRead0;

    // Stage 2: Pick sharpest anchor, align global shift, then refine 4x3 Bayer-locked tile grid in parallel.
    const int64_t tAlign0 = nowMs();
    std::vector<double> sharp(static_cast<size_t>(m), 0.0);
    for (int k = 0; k < m; ++k) {
        sharp[k] = centerSharpnessImpl(halfGrey[k].data(), hw, hh);
    }
    int refIdx = 0;
    double bestSharp = sharp[0];
    for (int k = 1; k < m; ++k) {
        if (sharp[k] > bestSharp * 1.04) {
            bestSharp = sharp[k];
            refIdx = k;
        }
    }
    outRefIdx = refIdx;

    std::vector<float> gain(static_cast<size_t>(m), 1.0f);
    for (int k = 0; k < m; ++k) {
        if (k == refIdx) continue;
        if (meanLin[refIdx] > 4.0 && meanLin[k] > 4.0) {
            const float g = static_cast<float>(meanLin[refIdx] / meanLin[k]);
            if (g >= 0.80f && g <= 1.25f) {
                gain[k] = (std::fabs(g - 1.0f) < 0.015f) ? 1.0f : g;
            } else {
                gain[k] = clampFloat(g, 0.70f, 1.40f);
            }
        }
    }

    GreyLevel refL1{0, 0, {}};
    GreyLevel refL2{0, 0, {}};
    const bool hasL1 = (hw >= 96 && hh >= 96);
    const bool hasL2 = (hw >= 256 && hh >= 256);
    if (hasL1) {
        refL1 = halveGrey(halfGrey[refIdx].data(), hw, hh);
        if (hasL2) refL2 = halveGrey(refL1.g.data(), refL1.w, refL1.h);
    }

    std::vector<RawTileGrid> tileGrids(static_cast<size_t>(m));
    auto alignFrame = [&](int k) {
        int hdx = 0;
        int hdy = 0;
        alignGreyImpl(halfGrey[refIdx].data(), halfGrey[k].data(), hw, hh, hdx, hdy);
        if (std::fabs(gain[k] - 1.0f) < 0.08f) {
            refineHalfShiftSad(halfGrey[refIdx].data(), halfGrey[k].data(), hw, hh, hdx, hdy);
        }
        alignRawTiles(
            halfGrey[refIdx].data(),
            hasL1 ? &refL1 : nullptr,
            hasL2 ? &refL2 : nullptr,
            halfGrey[k].data(),
            hw, hh, hdx, hdy, gain[k],
            tileGrids[k]
        );
    };

    {
        std::vector<std::thread> workers;
        for (int k = 0; k < m; ++k) {
            if (k != refIdx) workers.emplace_back(alignFrame, k);
        }
        for (auto& th : workers) th.join();
    }
    int maxTileDeltaPx = 0;
    for (int k = 0; k < m; ++k) {
        if (k != refIdx) maxTileDeltaPx = std::max(maxTileDeltaPx, tileGrids[k].maxDeltaPx);
    }

    // Release half-res proxies before allocating strip merge buffers (keeps peak RAM low).
    halfGrey.clear();
    halfGrey.shrink_to_fit();
    refL1.g.clear();
    refL1.g.shrink_to_fit();
    refL2.g.clear();
    refL2.g.shrink_to_fit();
    const int64_t alignMs = nowMs() - tAlign0;

    // Stage 3: Calibrate sensor noise floor and stream 128-row Bayer strips to output.
    const int64_t tMerge0 = nowMs();
    std::vector<FILE*> inFps(static_cast<size_t>(m), nullptr);
    FILE* outFp = nullptr;
    struct MultiCloser {
        std::vector<FILE*>& ins;
        FILE*& out;
        ~MultiCloser() {
            for (FILE* f : ins) if (f != nullptr) std::fclose(f);
            if (out != nullptr) std::fclose(out);
        }
    } closer{inFps, outFp};

    for (int k = 0; k < m; ++k) {
        inFps[k] = std::fopen(paths[k].c_str(), "rb");
        if (inFps[k] == nullptr) return "err: reopen input failed";
    }
    outFp = std::fopen(outPath.c_str(), "wb");
    if (outFp == nullptr) return "err: open output failed";

    // Estimate read-noise sigma from the 40th percentile of aligned diffs on a 32-row middle band.
    float sigmaEst = 0.012f * dynRange;
    {
        const int calIdx = (refIdx == 0) ? 1 : 0;
        const int midY = ((h / 2) & ~1);
        const int calRows = std::min(32, h - midY);
        int cdx = 0, cdy = 0;
        evalEvenTileShift(tileGrids[calIdx], w, h, w / 2, midY, cdx, cdy);
        const int sy = midY + cdy;
        if (calRows >= 4 && sy >= 0 && sy + calRows <= h) {
            std::vector<uint16_t> bRef(static_cast<size_t>(calRows) * w);
            std::vector<uint16_t> bCmp(static_cast<size_t>(calRows) * w);
            readRawRows(inFps[refIdx], w, midY, calRows, bRef.data());
            readRawRows(inFps[calIdx], w, sy, calRows, bCmp.data());
            std::vector<float> diffs;
            diffs.reserve(4096);
            const int xStart = std::max(w / 4, -cdx);
            const int xEnd = std::min((w * 3) / 4, w - cdx);
            const int xStep = std::max(2, ((xEnd - xStart) / 256) & ~1);
            const float lowCut = blk + 0.35f * dynRange;
            const float gk = gain[calIdx];
            for (int r = 0; r < calRows; r += 2) {
                const uint16_t* p0 = bRef.data() + static_cast<size_t>(r) * w;
                const uint16_t* p1 = bCmp.data() + static_cast<size_t>(r) * w;
                for (int x = xStart; x < xEnd; x += xStep) {
                    const float v0 = static_cast<float>(p0[x]);
                    const float vkRaw = static_cast<float>(p1[x + cdx]);
                    if (v0 < lowCut && vkRaw < clipThresh) {
                        const float vk = (gk == 1.0f) ? vkRaw : (blk + (vkRaw - blk) * gk);
                        diffs.push_back(std::fabs(vk - v0));
                    }
                }
            }
            if (diffs.size() >= 64) {
                const size_t idx40 = (diffs.size() * 40) / 100;
                std::nth_element(diffs.begin(), diffs.begin() + idx40, diffs.end());
                // For N(0, 2*sigma^2), P(|X| <= 0.7416*sigma) = 0.40.
                sigmaEst = clampFloat(diffs[idx40] / 0.7416f, 0.004f * dynRange, 0.055f * dynRange);
            }
        }
    }
    const float sigmaSq = sigmaEst * sigmaEst;
    const float shotSlope = std::max(dynRange / 2500.0f, sigmaEst * 0.18f);

    constexpr int kStripRows = 128;  // Always even
    constexpr int kSegWidth = 64;    // Even and multiple of 8 for contiguous NEON vld2_u16/vst2_u16
    const int numSegs = (w + kSegWidth - 1) / kSegWidth;

    std::vector<std::vector<uint16_t>> strips(static_cast<size_t>(m));
    strips[refIdx].resize(static_cast<size_t>(kStripRows) * static_cast<size_t>(w));
    std::vector<uint16_t> outStrip(static_cast<size_t>(kStripRows) * static_cast<size_t>(w));
    std::vector<int> readS0(static_cast<size_t>(m), 0);
    std::vector<int> readS1(static_cast<size_t>(m), 0);

    const unsigned hwThreads = std::thread::hardware_concurrency();
    const int numThreads = static_cast<int>(std::min(4u, std::max(1u, hwThreads)));

    for (int y0 = 0; y0 < h; y0 += kStripRows) {
        const int rows = std::min(kStripRows, h - y0);
        readRawRows(inFps[refIdx], w, y0, rows, strips[refIdx].data());
        readS0[refIdx] = y0;
        readS1[refIdx] = y0 + rows;

        // Compute exact vertical read window [readS0[k], readS1[k]) covering all tile shifts in this strip.
        const int yLast = y0 + rows - 2;
        for (int k = 0; k < m; ++k) {
            if (k == refIdx) continue;
            int minSy = h;
            int maxSy = -2;
            for (int s = 0; s < numSegs; ++s) {
                const int segX0 = s * kSegWidth;
                const int segX1 = std::min(w, segX0 + kSegWidth);
                const int midX = (segX0 + segX1) / 2;
                int d0x, d0y, d1x, d1y;
                evalEvenTileShift(tileGrids[k], w, h, midX, y0, d0x, d0y);
                evalEvenTileShift(tileGrids[k], w, h, midX, yLast, d1x, d1y);
                minSy = std::min(minSy, std::min(y0 + d0y, yLast + d1y));
                maxSy = std::max(maxSy, std::max(y0 + d0y, yLast + d1y));
            }
            const int s0 = clampInt(minSy, 0, h);
            const int s1 = clampInt(maxSy + 2, s0, h);
            readS0[k] = s0;
            readS1[k] = s1;
            const size_t needSamples = static_cast<size_t>(s1 - s0) * static_cast<size_t>(w);
            if (strips[k].size() < needSamples) strips[k].resize(needSamples);
            if (s1 > s0) readRawRows(inFps[k], w, s0, s1 - s0, strips[k].data());
        }

        const int rowPairs = rows / 2;
        auto workPairs = [&](int pStart, int pEnd) {
            const uint16_t* r0Ptrs[8];
            const uint16_t* r1Ptrs[8];
            uint8_t rValid[8];
            int segDx[8];
            for (int p = pStart; p < pEnd; ++p) {
                const int r = p * 2;
                const int y = y0 + r;
                const uint16_t* refR0 = strips[refIdx].data() + static_cast<size_t>(r) * w;
                const uint16_t* refR1 = strips[refIdx].data() + static_cast<size_t>(r + 1) * w;
                uint16_t* outR0 = outStrip.data() + static_cast<size_t>(r) * w;
                uint16_t* outR1 = outStrip.data() + static_cast<size_t>(r + 1) * w;

                for (int s = 0; s < numSegs; ++s) {
                    const int segX0 = s * kSegWidth;
                    const int segX1 = std::min(w, segX0 + kSegWidth);
                    const int midX = (segX0 + segX1) / 2;
                    bool allInBounds = true;

                    for (int k = 0; k < m; ++k) {
                        if (k == refIdx) {
                            rValid[k] = 1;
                            r0Ptrs[k] = refR0;
                            r1Ptrs[k] = refR1;
                            segDx[k] = 0;
                        } else {
                            int sdx = 0, sdy = 0;
                            evalEvenTileShift(tileGrids[k], w, h, midX, y, sdx, sdy);
                            const int sy = y + sdy;
                            const bool ok = (sy >= readS0[k] && (sy + 1) < readS1[k]);
                            rValid[k] = ok ? 1 : 0;
                            segDx[k] = sdx;
                            if (ok) {
                                const size_t localRow = static_cast<size_t>(sy - readS0[k]);
                                r0Ptrs[k] = strips[k].data() + localRow * w;
                                r1Ptrs[k] = strips[k].data() + (localRow + 1) * w;
                                if (segX0 + sdx < 0 || segX1 + sdx > w) allInBounds = false;
                            } else {
                                r0Ptrs[k] = nullptr;
                                r1Ptrs[k] = nullptr;
                            }
                        }
                    }

                    mergeBayerSegment(
                        r0Ptrs, r1Ptrs, rValid, segDx, gain.data(),
                        m, refIdx, w, segX0, segX1, allInBounds,
                        blk, wht, clipThresh, sigmaSq, shotSlope,
                        outR0, outR1
                    );
                }
            }
        };

        if (numThreads <= 1 || rowPairs < 8) {
            workPairs(0, rowPairs);
        } else {
            std::vector<std::thread> workers;
            workers.reserve(static_cast<size_t>(numThreads - 1));
            for (int t = 1; t < numThreads; ++t) {
                const int ps = (rowPairs * t) / numThreads;
                const int pe = (rowPairs * (t + 1)) / numThreads;
                workers.emplace_back(workPairs, ps, pe);
            }
            workPairs(0, rowPairs / numThreads);
            for (auto& th : workers) th.join();
        }

        const size_t writeCount = static_cast<size_t>(rows) * static_cast<size_t>(w);
        if (std::fwrite(outStrip.data(), sizeof(uint16_t), writeCount, outFp) != writeCount) {
            return "err: write output failed";
        }
    }

    if (std::fflush(outFp) != 0 || std::ferror(outFp) != 0) {
        return "err: flush output failed";
    }
    const int64_t mergeMs = nowMs() - tMerge0;

    std::string shiftStr;
    for (int k = 0; k < m; ++k) {
        if (k > 0) shiftStr += ",";
        char sb[32];
        std::snprintf(sb, sizeof(sb), "(%+d,%+d)", tileGrids[k].gdx, tileGrids[k].gdy);
        shiftStr += sb;
    }
    char summary[288];
    std::snprintf(
        summary, sizeof(summary),
        "ok|ref=%d|sig=%.1f|read=%lldms align=%lldms merge=%lldms|shifts=%s|tiles=4x3(maxd=%dpx)",
        refIdx, sigmaEst,
        static_cast<long long>(readMs),
        static_cast<long long>(alignMs),
        static_cast<long long>(mergeMs),
        shiftStr.c_str(),
        maxTileDeltaPx
    );
    return std::string(summary);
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

extern "C" JNIEXPORT jstring JNICALL
Java_app_steady_NativeCore_nativeStackRawFiles(
    JNIEnv* env,
    jobject /* thiz */,
    jobjectArray pathsArr,
    jstring outPathStr,
    jint w,
    jint h,
    jint cfa,
    jfloat blackLevel,
    jint whiteLevel,
    jintArray outRefIdxArr
) {
    if (pathsArr == nullptr || outPathStr == nullptr) {
        return env->NewStringUTF("err: null args");
    }
    const jsize m = env->GetArrayLength(pathsArr);
    if (m < 2 || m > 8) {
        return env->NewStringUTF("err: bad frame count");
    }

    std::vector<std::string> paths;
    paths.reserve(static_cast<size_t>(m));
    for (jsize k = 0; k < m; ++k) {
        jstring s = static_cast<jstring>(env->GetObjectArrayElement(pathsArr, k));
        if (s == nullptr) return env->NewStringUTF("err: null input path");
        const char* cs = env->GetStringUTFChars(s, nullptr);
        if (cs == nullptr) {
            env->DeleteLocalRef(s);
            return env->NewStringUTF("err: utf chars");
        }
        paths.emplace_back(cs);
        env->ReleaseStringUTFChars(s, cs);
        env->DeleteLocalRef(s);
    }

    const char* outCs = env->GetStringUTFChars(outPathStr, nullptr);
    if (outCs == nullptr) return env->NewStringUTF("err: out utf chars");
    std::string outPath(outCs);
    env->ReleaseStringUTFChars(outPathStr, outCs);

    int refIdx = 0;
    const std::string res = stackRawFilesImpl(paths, outPath, w, h, cfa, blackLevel, whiteLevel, refIdx);
    if (outRefIdxArr != nullptr && env->GetArrayLength(outRefIdxArr) >= 1) {
        jint idxVal = static_cast<jint>(refIdx);
        env->SetIntArrayRegion(outRefIdxArr, 0, 1, &idxVal);
    }
    return env->NewStringUTF(res.c_str());
}
