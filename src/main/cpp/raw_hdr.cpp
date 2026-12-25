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
#include <vector>

#include "steady_common.h"

using namespace steady_internal;

namespace {

inline int64_t monotonicMs() {
    struct timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1000LL + static_cast<int64_t>(ts.tv_nsec) / 1000000LL;
}

// Computes raw per-quad motion acceptance weight (0..255) for one bracket frame row-pair
// using worst-case per-channel Bayer consistency (catches colored motion like orange petals
// swaying over green leaves where G matches across frames).
void computeRawMotionRow(
    const uint16_t* ref0,
    const uint16_t* ref1,
    const uint16_t* stripK,
    int stripS0,
    int stripS1,
    const RawTileGrid& grid,
    int w,
    int h,
    int y,
    float invExpK,
    int8_t roleK,
    float blk,
    float invDyn,
    float sigmaNormSq,
    float shotNorm,
    uint8_t* dstRow
) {
    const int qw = w / 2;
    if (stripK == nullptr || roleK == 0) {
        std::memset(dstRow, 0, static_cast<size_t>(qw));
        return;
    }

    constexpr int kSegWidth = 64;
    const int numSegs = (w + kSegWidth - 1) / kSegWidth;
    const float scale = invExpK * invDyn;
    const float pairScale = std::sqrt(1.0f + invExpK * invExpK);

    for (int s = 0; s < numSegs; ++s) {
        const int segX0 = s * kSegWidth;
        const int segX1 = std::min(w, segX0 + kSegWidth);
        const int midX = (segX0 + segX1) / 2;
        int sdx = 0, sdy = 0;
        evalEvenTileShift(grid, w, h, midX, y, sdx, sdy);
        const int sy = y + sdy;
        if (sy < stripS0 || (sy + 1) >= stripS1) {
            for (int x = segX0; x < segX1; x += 2) dstRow[x >> 1] = 0u;
            continue;
        }
        const uint16_t* cmp0 = stripK + static_cast<size_t>(sy - stripS0) * w;
        const uint16_t* cmp1 = cmp0 + w;

        for (int x = segX0; x < segX1; x += 2) {
            const int qx = x >> 1;
            const int sx = x + sdx;
            if (sx < 0 || sx + 1 >= w) {
                dstRow[qx] = 0u;
                continue;
            }

            const float b[4] = {
                (static_cast<float>(ref0[x]) - blk) * invDyn,
                (static_cast<float>(ref0[x + 1]) - blk) * invDyn,
                (static_cast<float>(ref1[x]) - blk) * invDyn,
                (static_cast<float>(ref1[x + 1]) - blk) * invDyn
            };
            const float c[4] = {
                (static_cast<float>(cmp0[sx]) - blk) * scale,
                (static_cast<float>(cmp0[sx + 1]) - blk) * scale,
                (static_cast<float>(cmp1[sx]) - blk) * scale,
                (static_cast<float>(cmp1[sx + 1]) - blk) * scale
            };

            float maxRatio = 0.0f;
            if (roleK == 1) {
                // Bright (+EV) shadow frame: tight per-channel noise + 6.5% radiance consistency.
                for (int j = 0; j < 4; ++j) {
                    const float chRef = std::max(0.0f, std::max(b[j], c[j]));
                    const float tol = 2.6f * std::sqrt(sigmaNormSq + shotNorm * chRef) * pairScale + 0.065f * chRef;
                    const float r = std::fabs(c[j] - b[j]) / std::max(tol, 1e-5f);
                    if (r > maxRatio) maxRatio = r;
                }
            } else {
                // Dark (-EV) highlight frame: check every unclipped base channel individually AND
                // reject dark moving objects stepping in front of hard-clipped base highlights.
                for (int j = 0; j < 4; ++j) {
                    if (b[j] < 0.92f) {
                        const float chRef = std::max(0.0f, std::max(b[j], c[j]));
                        const float tol = 2.8f * std::sqrt(sigmaNormSq + shotNorm * chRef) * pairScale + 0.09f * chRef;
                        const float r = std::fabs(c[j] - b[j]) / std::max(tol, 1e-5f);
                        if (r > maxRatio) maxRatio = r;
                    } else {
                        const float drop = (b[j] - c[j]) - 0.12f;
                        if (drop > 0.0f) {
                            const float r = 1.0f + drop / 0.10f;
                            if (r > maxRatio) maxRatio = r;
                        }
                    }
                }
            }

            if (maxRatio <= 1.0f) {
                dstRow[qx] = 255u;
            } else if (maxRatio >= 1.75f) {
                dstRow[qx] = 0u;
            } else {
                const float u = (maxRatio - 1.0f) * (1.0f / 0.75f);
                const float t = 1.0f - u * u;
                dstRow[qx] = static_cast<uint8_t>(clampInt(static_cast<int>(t * t * 255.0f + 0.5f), 0, 255));
            }
        }
    }
}

// Separable 5x5 quad min erosion (expands motion rejection by 4 full-res px to remove soft
// moving-petal rims) followed by a 3x3 binomial feather multiplied by rawMot so no zeroed
// motion quad can ever leak back in.
void refineMotionMask(
    const uint8_t* rawMot,
    int qw,
    int qRows,
    int yOffQ,
    int outQR,
    std::vector<uint8_t>& erodeH,
    std::vector<uint8_t>& erodeV,
    uint8_t* cleanOut
) {
    const size_t totalQ = static_cast<size_t>(qw) * static_cast<size_t>(qRows);
    if (erodeH.size() < totalQ) erodeH.resize(totalQ);
    if (erodeV.size() < totalQ) erodeV.resize(totalQ);

    // 1. Horizontal 5-tap min over all haloed quad rows.
    for (int qy = 0; qy < qRows; ++qy) {
        const uint8_t* src = rawMot + static_cast<size_t>(qy) * qw;
        uint8_t* dst = erodeH.data() + static_cast<size_t>(qy) * qw;
        if (qw < 5) {
            for (int x = 0; x < qw; ++x) {
                uint8_t mn = src[x];
                for (int dx = -2; dx <= 2; ++dx) {
                    mn = std::min(mn, src[clampInt(x + dx, 0, qw - 1)]);
                }
                dst[x] = mn;
            }
        } else {
            for (int x = 0; x < 2; ++x) {
                uint8_t mn = src[0];
                for (int nx = 1; nx <= x + 2; ++nx) mn = std::min(mn, src[nx]);
                dst[x] = mn;
            }
            for (int x = 2; x < qw - 2; ++x) {
                const uint8_t m0 = std::min(src[x - 2], src[x - 1]);
                const uint8_t m1 = std::min(src[x], src[x + 1]);
                dst[x] = std::min(std::min(m0, m1), src[x + 2]);
            }
            for (int x = qw - 2; x < qw; ++x) {
                uint8_t mn = src[qw - 1];
                for (int nx = x - 2; nx < qw - 1; ++nx) mn = std::min(mn, src[nx]);
                dst[x] = mn;
            }
        }
    }

    // 2. Vertical 5-tap min on rows needed for the 3x3 output feather.
    const int vStart = std::max(0, yOffQ - 1);
    const int vEnd = std::min(qRows, yOffQ + outQR + 1);
    for (int qy = vStart; qy < vEnd; ++qy) {
        const uint8_t* r0 = erodeH.data() + static_cast<size_t>(clampInt(qy - 2, 0, qRows - 1)) * qw;
        const uint8_t* r1 = erodeH.data() + static_cast<size_t>(clampInt(qy - 1, 0, qRows - 1)) * qw;
        const uint8_t* r2 = erodeH.data() + static_cast<size_t>(qy) * qw;
        const uint8_t* r3 = erodeH.data() + static_cast<size_t>(clampInt(qy + 1, 0, qRows - 1)) * qw;
        const uint8_t* r4 = erodeH.data() + static_cast<size_t>(clampInt(qy + 2, 0, qRows - 1)) * qw;
        uint8_t* dst = erodeV.data() + static_cast<size_t>(qy) * qw;
        for (int x = 0; x < qw; ++x) {
            const uint8_t m0 = std::min(r0[x], r1[x]);
            const uint8_t m1 = std::min(r2[x], r3[x]);
            dst[x] = std::min(std::min(m0, m1), r4[x]);
        }
    }

    // 3. 3x3 [1 2 1; 2 4 2; 1 2 1]/16 feather gated by rawMot on output quad rows.
    for (int p = 0; p < outQR; ++p) {
        const int qy = yOffQ + p;
        const uint8_t* ru = erodeV.data() + static_cast<size_t>(clampInt(qy - 1, 0, qRows - 1)) * qw;
        const uint8_t* rc = erodeV.data() + static_cast<size_t>(qy) * qw;
        const uint8_t* rd = erodeV.data() + static_cast<size_t>(clampInt(qy + 1, 0, qRows - 1)) * qw;
        const uint8_t* rRaw = rawMot + static_cast<size_t>(qy) * qw;
        uint8_t* dst = cleanOut + static_cast<size_t>(p) * qw;
        for (int x = 0; x < qw; ++x) {
            const int xm = (x > 0) ? (x - 1) : 0;
            const int xp = (x + 1 < qw) ? (x + 1) : (qw - 1);
            const uint32_t acc =
                static_cast<uint32_t>(ru[xm]) + 2u * ru[x] + ru[xp] +
                2u * rc[xm] + 4u * rc[x] + 2u * rc[xp] +
                rd[xm] + 2u * rd[x] + rd[xp];
            const uint32_t f = (acc + 8u) >> 4;
            dst[x] = static_cast<uint8_t>((f * static_cast<uint32_t>(rRaw[x]) + 127u) / 255u);
        }
    }
}

// Merges one 64-pixel horizontal segment of a 2-row Bayer pair across an exposure bracket
// anchored at frame 0 (0 EV), preserving exact R:G:B ratios via spatially-eroded quad-coupled
// motion weights and writing 14-bit linear values with highlight headroom above 1.0.
void mergeHdrBayerSegment(
    const uint16_t* const* row0Ptrs,
    const uint16_t* const* row1Ptrs,
    const uint8_t* const* motPtrs,
    const uint8_t* rowValid,
    const int* dx,
    const float* invExp,
    const int8_t* role,  // 0 = base, -1 = dark (highlights), +1 = bright (shadows)
    int m,
    int w,
    int segX0,
    int segX1,
    float blk,
    float invDyn,
    float radToOut,
    float whtOutF,
    uint16_t* out0,
    uint16_t* out1,
    uint16_t& maxOutVal
) {
    const uint16_t* ref0 = row0Ptrs[0];
    const uint16_t* ref1 = row1Ptrs[0];
    uint16_t localMax = maxOutVal;
    constexpr float kInv255 = 1.0f / 255.0f;

    for (int x = segX0; x < segX1; x += 2) {
        const int qx = x >> 1;
        const float b00 = (static_cast<float>(ref0[x]) - blk) * invDyn;
        const float b01 = (static_cast<float>(ref0[x + 1]) - blk) * invDyn;
        const float b10 = (static_cast<float>(ref1[x]) - blk) * invDyn;
        const float b11 = (static_cast<float>(ref1[x + 1]) - blk) * invDyn;
        const float bMax = std::max(std::max(b00, b01), std::max(b10, b11));

        // Pass A: Shadow noise reduction from bright (+EV) frame(s).
        // Anchors well-exposed midtones (bMax >= 0.38) cleanly to 0 EV so bright subjects never ghost.
        float acc00 = b00;
        float acc01 = b01;
        float acc10 = b10;
        float acc11 = b11;
        float wSum = 1.0f;

        const float baseShadowGate = 1.0f - smoothstepF(0.16f, 0.38f, bMax);
        if (baseShadowGate > 0.001f) {
            for (int k = 1; k < m; ++k) {
                if (role[k] != 1 || !rowValid[k]) continue;
                const uint8_t mU8 = motPtrs[k][qx];
                if (mU8 == 0u) continue;
                const int sx = x + dx[k];
                if (sx < 0 || sx + 1 >= w) continue;

                const float r00 = static_cast<float>(row0Ptrs[k][sx]);
                const float r01 = static_cast<float>(row0Ptrs[k][sx + 1]);
                const float r10 = static_cast<float>(row1Ptrs[k][sx]);
                const float r11 = static_cast<float>(row1Ptrs[k][sx + 1]);

                const float pRawMax = std::max(std::max(r00, r01), std::max(r10, r11));
                const float sGate = (1.0f - smoothstepF(0.55f, 0.84f, (pRawMax - blk) * invDyn)) * baseShadowGate;
                if (sGate <= 0.001f) continue;

                const float ie = invExp[k];
                const float scale = ie * invDyn;
                const float wMot = static_cast<float>(mU8) * kInv255;
                const float wB = std::min(3.0f, 1.0f / ie) * sGate * wMot;
                acc00 += (r00 - blk) * scale * wB;
                acc01 += (r01 - blk) * scale * wB;
                acc10 += (r10 - blk) * scale * wB;
                acc11 += (r11 - blk) * scale * wB;
                wSum += wB;
            }
        }

        const float invW = 1.0f / wSum;
        float outR00 = acc00 * invW;
        float outR01 = acc01 * invW;
        float outR10 = acc10 * invW;
        float outR11 = acc11 * invW;

        // Pass B: Highlight recovery from dark (-EV) frame(s) wherever any phase of the base quad nears saturation.
        const float hGate = smoothstepF(0.74f, 0.94f, bMax);
        if (hGate > 0.001f) {
            for (int k = 1; k < m; ++k) {
                if (role[k] != -1 || !rowValid[k]) continue;
                const uint8_t mU8 = motPtrs[k][qx];
                if (mU8 == 0u) break;
                const int sx = x + dx[k];
                if (sx < 0 || sx + 1 >= w) break;

                const float ie = invExp[k];
                const float scale = ie * invDyn;
                const float d00 = (static_cast<float>(row0Ptrs[k][sx]) - blk) * scale;
                const float d01 = (static_cast<float>(row0Ptrs[k][sx + 1]) - blk) * scale;
                const float d10 = (static_cast<float>(row1Ptrs[k][sx]) - blk) * scale;
                const float d11 = (static_cast<float>(row1Ptrs[k][sx + 1]) - blk) * scale;

                const float wH = hGate * (static_cast<float>(mU8) * kInv255);
                if (wH > 0.001f) {
                    outR00 += (d00 - outR00) * wH;
                    outR01 += (d01 - outR01) * wH;
                    outR10 += (d10 - outR10) * wH;
                    outR11 += (d11 - outR11) * wH;
                }
                break;  // One dark frame per bracket
            }
        }

        const uint16_t q00 = static_cast<uint16_t>(clampFloat(blk + outR00 * radToOut, 0.0f, whtOutF) + 0.5f);
        const uint16_t q01 = static_cast<uint16_t>(clampFloat(blk + outR01 * radToOut, 0.0f, whtOutF) + 0.5f);
        const uint16_t q10 = static_cast<uint16_t>(clampFloat(blk + outR10 * radToOut, 0.0f, whtOutF) + 0.5f);
        const uint16_t q11 = static_cast<uint16_t>(clampFloat(blk + outR11 * radToOut, 0.0f, whtOutF) + 0.5f);

        out0[x] = q00;
        out0[x + 1] = q01;
        out1[x] = q10;
        out1[x + 1] = q11;

        const uint16_t qMax = std::max(std::max(q00, q01), std::max(q10, q11));
        if (qMax > localMax) localMax = qMax;
    }

    maxOutVal = localMax;
}

std::string mergeRawHdrImpl(
    const std::vector<std::string>& paths,
    const std::vector<float>& relExpIn,
    const std::string& outPath,
    int w,
    int h,
    int cfa,
    float blackLevel,
    int whiteLevel,
    int& outWhiteLevel,
    int& outBaselineEvCenti
) {
    const int m = static_cast<int>(paths.size());
    if (m < 2 || m > 4 || static_cast<int>(relExpIn.size()) < m) {
        return "err: need 2..4 RAW HDR frames";
    }
    if (w < 16 || h < 16 || (w & 1) != 0 || (h & 1) != 0) {
        return "err: invalid RAW dimensions";
    }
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
    const float invDyn = 1.0f / dynRange;

    // 14-bit linear DNG output (16383) gives >4x finer quantization than 10-bit even with +2 EV highlight headroom.
    const int outWhite = (wht <= 4095.0f) ? 16383 : ((wht <= 16383.0f) ? 32767 : 65535);
    const float outDyn = std::max(64.0f, static_cast<float>(outWhite) - blk);

    std::vector<float> invExp(static_cast<size_t>(m), 1.0f);
    for (int k = 1; k < m; ++k) {
        const float re = clampFloat(relExpIn[k], 0.04f, 25.0f);
        invExp[k] = 1.0f / re;
    }

    // Stage 1: Build exposure-normalized half-res green proxies in parallel for accurate ±2 EV alignment.
    const int64_t tRead0 = monotonicMs();
    const int hw = w / 2;
    const int hh = h / 2;
    std::vector<std::vector<uint8_t>> halfGrey(static_cast<size_t>(m));
    std::vector<uint8_t> readOk(static_cast<size_t>(m), 0);

    auto buildHalf = [&](int k) {
        FILE* fp = std::fopen(paths[k].c_str(), "rb");
        if (fp == nullptr) return;
        std::vector<uint8_t> lut(65536);
        const float scaleK = invExp[k] * invDyn;
        for (int v = 0; v < 65536; ++v) {
            const float norm = clampFloat((static_cast<float>(v) - blk) * scaleK, 0.0f, 1.0f);
            lut[v] = static_cast<uint8_t>(clampInt(static_cast<int>(std::sqrt(norm) * 255.0f + 0.5f), 0, 255));
        }

        halfGrey[k].resize(static_cast<size_t>(hw) * static_cast<size_t>(hh));
        constexpr int kReadRows = 64;
        std::vector<uint16_t> buf(static_cast<size_t>(kReadRows) * static_cast<size_t>(w));
        const bool antiDiagG = (cfa == 0 || cfa == 3);  // RGGB or BGGR
        const bool mainDiagG = (cfa == 1 || cfa == 2);  // GRBG or GBRG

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
                        dst[hx] = lut[(static_cast<uint32_t>(r0[x + 1]) + r1[x] + 1u) >> 1];
                    }
                } else if (mainDiagG) {
                    for (int hx = 0; hx < hw; ++hx) {
                        const int x = hx * 2;
                        dst[hx] = lut[(static_cast<uint32_t>(r0[x]) + r1[x + 1] + 1u) >> 1];
                    }
                } else {
                    for (int hx = 0; hx < hw; ++hx) {
                        const int x = hx * 2;
                        dst[hx] = lut[(static_cast<uint32_t>(r0[x]) + r0[x + 1] + r1[x] + r1[x + 1] + 2u) >> 2];
                    }
                }
            }
        }
        std::fclose(fp);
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
    const int64_t readMs = monotonicMs() - tRead0;

    // Stage 2: Align bracketed frames to base 0 EV (frame 0) using shared MTB + 4x3 Bayer-locked tile grid.
    const int64_t tAlign0 = monotonicMs();
    GreyLevel refL1{0, 0, {}};
    GreyLevel refL2{0, 0, {}};
    const bool hasL1 = (hw >= 96 && hh >= 96);
    const bool hasL2 = (hw >= 256 && hh >= 256);
    if (hasL1) {
        refL1 = halveGrey(halfGrey[0].data(), hw, hh);
        if (hasL2) refL2 = halveGrey(refL1.g.data(), refL1.w, refL1.h);
    }

    std::vector<RawTileGrid> tileGrids(static_cast<size_t>(m));
    auto alignFrame = [&](int k) {
        int hdx = 0;
        int hdy = 0;
        alignGreyImpl(halfGrey[0].data(), halfGrey[k].data(), hw, hh, hdx, hdy);
        alignRawTiles(
            halfGrey[0].data(),
            hasL1 ? &refL1 : nullptr,
            hasL2 ? &refL2 : nullptr,
            halfGrey[k].data(),
            hw, hh, hdx, hdy, 1.0f,  // halfGrey[k] is already exposure-normalized to frame 0
            tileGrids[k]
        );
    };

    {
        std::vector<std::thread> workers;
        for (int k = 1; k < m; ++k) workers.emplace_back(alignFrame, k);
        for (auto& th : workers) th.join();
    }
    int maxTileDeltaPx = 0;
    for (int k = 1; k < m; ++k) maxTileDeltaPx = std::max(maxTileDeltaPx, tileGrids[k].maxDeltaPx);

    halfGrey.clear();
    halfGrey.shrink_to_fit();
    refL1.g.clear();
    refL1.g.shrink_to_fit();
    refL2.g.clear();
    refL2.g.shrink_to_fit();
    const int64_t alignMs = monotonicMs() - tAlign0;

    // Stage 3: Refine exact linear exposure ratios & motion-immune intra-frame noise floor, then stream strips.
    const int64_t tMerge0 = monotonicMs();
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

    // Motion-immune intra-frame sensor noise floor from |G1 - G2| / sqrt(2) across 3 bands of Frame 0.
    // Never inflated by wind or handheld motion, keeping deghosting thresholds razor-tight.
    float sigmaNorm = 0.005f;
    {
        const bool antiDiagG = (cfa == 0 || cfa == 3);
        std::vector<float> gDiffs;
        gDiffs.reserve(4096);
        const int bandYs[3] = {((h / 4) & ~1), ((h / 2) & ~1), (((h * 3) / 4) & ~1)};
        std::vector<uint16_t> bandBuf(static_cast<size_t>(16) * w);
        const int xStep = std::max(2, ((w - 8) / 256) & ~1);
        for (int bIdx = 0; bIdx < 3; ++bIdx) {
            const int by = bandYs[bIdx];
            const int bRows = std::min(16, h - by) & ~1;
            if (bRows < 2) continue;
            readRawRows(inFps[0], w, by, bRows, bandBuf.data());
            for (int r = 0; r < bRows; r += 2) {
                const uint16_t* r0 = bandBuf.data() + static_cast<size_t>(r) * w;
                const uint16_t* r1 = r0 + w;
                for (int x = 4; x + 2 < w; x += xStep) {
                    const float g1 = (static_cast<float>(antiDiagG ? r0[x + 1] : r0[x]) - blk) * invDyn;
                    const float g2 = (static_cast<float>(antiDiagG ? r1[x] : r1[x + 1]) - blk) * invDyn;
                    const float gAvg = 0.5f * (g1 + g2);
                    if (gAvg > 0.008f && gAvg < 0.25f) {
                        gDiffs.push_back(std::fabs(g1 - g2) * 0.70710678f);
                    }
                }
            }
        }
        if (gDiffs.size() >= 64) {
            const size_t idx40 = (gDiffs.size() * 40) / 100;
            std::nth_element(gDiffs.begin(), gDiffs.begin() + idx40, gDiffs.end());
            sigmaNorm = clampFloat(gDiffs[idx40] / 0.5244f, 0.0015f, 0.025f);
        }
    }

    // Empirical linear exposure ratio refinement on unclipped overlap pixels for seamless tone handoffs.
    {
        const int midY = ((h / 2) & ~1);
        const int calRows = std::min(32, h - midY);
        if (calRows >= 4) {
            std::vector<uint16_t> bRef(static_cast<size_t>(calRows) * w);
            std::vector<uint16_t> bCmp(static_cast<size_t>(calRows) * w);
            readRawRows(inFps[0], w, midY, calRows, bRef.data());
            const float loOverlap = blk + 0.06f * dynRange;
            const float hiOverlap = blk + 0.78f * dynRange;

            for (int k = 1; k < m; ++k) {
                int cdx = 0, cdy = 0;
                evalEvenTileShift(tileGrids[k], w, h, w / 2, midY, cdx, cdy);
                const int sy = midY + cdy;
                if (sy < 0 || sy + calRows > h) continue;
                readRawRows(inFps[k], w, sy, calRows, bCmp.data());

                const int xStart = std::max(w / 6, -cdx);
                const int xEnd = std::min((w * 5) / 6, w - cdx);
                const int xStep = std::max(2, ((xEnd - xStart) / 256) & ~1);
                std::vector<float> ratios;
                ratios.reserve(2048);
                for (int r = 0; r < calRows; r += 2) {
                    const uint16_t* p0 = bRef.data() + static_cast<size_t>(r) * w;
                    const uint16_t* pk = bCmp.data() + static_cast<size_t>(r) * w;
                    for (int x = xStart; x < xEnd; x += xStep) {
                        const float v0 = static_cast<float>(p0[x]);
                        const float vk = static_cast<float>(pk[x + cdx]);
                        if (v0 > loOverlap && v0 < hiOverlap && vk > loOverlap && vk < hiOverlap) {
                            ratios.push_back((v0 - blk) / (vk - blk));
                        }
                    }
                }
                if (ratios.size() >= 128) {
                    const size_t mid = ratios.size() / 2;
                    std::nth_element(ratios.begin(), ratios.begin() + mid, ratios.end());
                    const float emp = ratios[mid];
                    if (emp >= invExp[k] * 0.65f && emp <= invExp[k] * 1.35f) {
                        invExp[k] = emp;
                    }
                }
            }
        }
    }

    std::vector<int8_t> role(static_cast<size_t>(m), 0);
    float headroom = 1.0f;
    for (int k = 1; k < m; ++k) {
        if (invExp[k] > 1.15f) {
            role[k] = -1;  // Dark frame for highlight recovery
            headroom = std::max(headroom, clampFloat(invExp[k], 1.0f, 6.0f));
        } else if (invExp[k] < 0.85f) {
            role[k] = 1;   // Bright frame for shadow noise reduction
        }
    }

    const float baselineEv = (headroom > 1.01f) ? std::log2(headroom) : 0.0f;
    outWhiteLevel = outWhite;
    outBaselineEvCenti = static_cast<int>(std::lround(baselineEv * 100.0f));

    const float radToOut = outDyn / headroom;
    const float whtOutF = static_cast<float>(outWhite);
    const float sigmaNormSq = sigmaNorm * sigmaNorm;
    const float shotNorm = std::max(1.0f / 3500.0f, sigmaNorm * 0.12f);

    constexpr int kStripRows = 128;
    constexpr int kHaloRows = 6;   // 3 quad rows = exact radius of 5x5 erosion (2) + 3x3 feather (1) -> 0 seam
    constexpr int kSegWidth = 64;
    const int numSegs = (w + kSegWidth - 1) / kSegWidth;
    const int qw = w / 2;

    std::vector<std::vector<uint16_t>> strips(static_cast<size_t>(m));
    strips[0].resize(static_cast<size_t>(kStripRows + 2 * kHaloRows) * static_cast<size_t>(w));
    std::vector<uint16_t> outStrip(static_cast<size_t>(kStripRows) * static_cast<size_t>(w));
    std::vector<int> readS0(static_cast<size_t>(m), 0);
    std::vector<int> readS1(static_cast<size_t>(m), 0);

    std::vector<std::vector<uint8_t>> rawMot(static_cast<size_t>(m));
    std::vector<std::vector<uint8_t>> cleanMot(static_cast<size_t>(m));
    std::vector<uint8_t> erodeH;
    std::vector<uint8_t> erodeV;

    const unsigned hwThreads = std::thread::hardware_concurrency();
    const int numThreads = static_cast<int>(std::min(4u, std::max(1u, hwThreads)));
    uint16_t globalMaxOut = 0;

    for (int y0 = 0; y0 < h; y0 += kStripRows) {
        const int rows = std::min(kStripRows, h - y0);
        const int py0 = std::max(0, y0 - kHaloRows);
        const int py1 = std::min(h, y0 + rows + kHaloRows);
        const int pRows = py1 - py0;
        const int qRows = pRows / 2;
        const int yOffQ = (y0 - py0) / 2;
        const int outQR = rows / 2;

        readRawRows(inFps[0], w, py0, pRows, strips[0].data());
        readS0[0] = py0;
        readS1[0] = py1;

        const int pyLast = py1 - 2;
        for (int k = 1; k < m; ++k) {
            if (role[k] == 0) continue;
            int minSy = h;
            int maxSy = -2;
            for (int s = 0; s < numSegs; ++s) {
                const int segX0 = s * kSegWidth;
                const int segX1 = std::min(w, segX0 + kSegWidth);
                const int midX = (segX0 + segX1) / 2;
                int d0x, d0y, d1x, d1y;
                evalEvenTileShift(tileGrids[k], w, h, midX, py0, d0x, d0y);
                evalEvenTileShift(tileGrids[k], w, h, midX, pyLast, d1x, d1y);
                minSy = std::min(minSy, std::min(py0 + d0y, pyLast + d1y));
                maxSy = std::max(maxSy, std::max(py0 + d0y, pyLast + d1y));
            }
            const int s0 = clampInt(minSy, 0, h);
            const int s1 = clampInt(maxSy + 2, s0, h);
            readS0[k] = s0;
            readS1[k] = s1;
            const size_t needSamples = static_cast<size_t>(s1 - s0) * static_cast<size_t>(w);
            if (strips[k].size() < needSamples) strips[k].resize(needSamples);
            if (s1 > s0) readRawRows(inFps[k], w, s0, s1 - s0, strips[k].data());

            const size_t needRawMot = static_cast<size_t>(qRows) * static_cast<size_t>(qw);
            const size_t needCleanMot = static_cast<size_t>(outQR) * static_cast<size_t>(qw);
            if (rawMot[k].size() < needRawMot) rawMot[k].resize(needRawMot);
            if (cleanMot[k].size() < needCleanMot) cleanMot[k].resize(needCleanMot);
        }

        // Step A: Parallel per-quad raw motion detection across haloed strip rows.
        auto workMot = [&](int qStart, int qEnd) {
            for (int qy = qStart; qy < qEnd; ++qy) {
                const int r = qy * 2;
                const int y = py0 + r;
                const uint16_t* refR0 = strips[0].data() + static_cast<size_t>(r) * w;
                const uint16_t* refR1 = refR0 + w;
                for (int k = 1; k < m; ++k) {
                    if (role[k] == 0) continue;
                    computeRawMotionRow(
                        refR0, refR1,
                        (readS1[k] > readS0[k]) ? strips[k].data() : nullptr,
                        readS0[k], readS1[k],
                        tileGrids[k], w, h, y,
                        invExp[k], role[k], blk, invDyn, sigmaNormSq, shotNorm,
                        rawMot[k].data() + static_cast<size_t>(qy) * qw
                    );
                }
            }
        };

        if (numThreads <= 1 || qRows < 8) {
            workMot(0, qRows);
        } else {
            std::vector<std::thread> workers;
            workers.reserve(static_cast<size_t>(numThreads - 1));
            for (int t = 1; t < numThreads; ++t) {
                const int qs = (qRows * t) / numThreads;
                const int qe = (qRows * (t + 1)) / numThreads;
                workers.emplace_back(workMot, qs, qe);
            }
            workMot(0, qRows / numThreads);
            for (auto& th : workers) th.join();
        }

        // Step B: Spatial 5x5 quad erosion + 3x3 feather per active bracket frame.
        for (int k = 1; k < m; ++k) {
            if (role[k] == 0) continue;
            refineMotionMask(rawMot[k].data(), qw, qRows, yOffQ, outQR, erodeH, erodeV, cleanMot[k].data());
        }

        // Step C: Parallel Bayer HDR strip fusion using the spatially-cleaned motion weights.
        std::vector<uint16_t> threadMax(static_cast<size_t>(numThreads), 0);
        auto workPairs = [&](int tid, int pStart, int pEnd) {
            const uint16_t* r0Ptrs[4];
            const uint16_t* r1Ptrs[4];
            const uint8_t* motPtrs[4];
            uint8_t rValid[4];
            int segDx[4];
            uint16_t localMax = 0;

            for (int p = pStart; p < pEnd; ++p) {
                const int rOut = p * 2;
                const int rRef = (yOffQ + p) * 2;
                const int y = y0 + rOut;
                const uint16_t* refR0 = strips[0].data() + static_cast<size_t>(rRef) * w;
                const uint16_t* refR1 = refR0 + w;
                uint16_t* outR0 = outStrip.data() + static_cast<size_t>(rOut) * w;
                uint16_t* outR1 = outR0 + w;

                motPtrs[0] = nullptr;
                for (int k = 1; k < m; ++k) {
                    motPtrs[k] = (role[k] != 0) ? (cleanMot[k].data() + static_cast<size_t>(p) * qw) : nullptr;
                }

                for (int s = 0; s < numSegs; ++s) {
                    const int segX0 = s * kSegWidth;
                    const int segX1 = std::min(w, segX0 + kSegWidth);
                    const int midX = (segX0 + segX1) / 2;

                    rValid[0] = 1;
                    r0Ptrs[0] = refR0;
                    r1Ptrs[0] = refR1;
                    segDx[0] = 0;

                    for (int k = 1; k < m; ++k) {
                        if (role[k] == 0) {
                            rValid[k] = 0;
                            r0Ptrs[k] = nullptr;
                            r1Ptrs[k] = nullptr;
                            segDx[k] = 0;
                            continue;
                        }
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
                        } else {
                            r0Ptrs[k] = nullptr;
                            r1Ptrs[k] = nullptr;
                        }
                    }

                    mergeHdrBayerSegment(
                        r0Ptrs, r1Ptrs, motPtrs, rValid, segDx, invExp.data(), role.data(),
                        m, w, segX0, segX1,
                        blk, invDyn, radToOut, whtOutF,
                        outR0, outR1, localMax
                    );
                }
            }
            threadMax[static_cast<size_t>(tid)] = localMax;
        };

        if (numThreads <= 1 || outQR < 8) {
            workPairs(0, 0, outQR);
        } else {
            std::vector<std::thread> workers;
            workers.reserve(static_cast<size_t>(numThreads - 1));
            for (int t = 1; t < numThreads; ++t) {
                const int ps = (outQR * t) / numThreads;
                const int pe = (outQR * (t + 1)) / numThreads;
                workers.emplace_back(workPairs, t, ps, pe);
            }
            workPairs(0, 0, outQR / numThreads);
            for (auto& th : workers) th.join();
        }
        for (uint16_t mx : threadMax) {
            if (mx > globalMaxOut) globalMaxOut = mx;
        }

        const size_t writeCount = static_cast<size_t>(rows) * static_cast<size_t>(w);
        if (std::fwrite(outStrip.data(), sizeof(uint16_t), writeCount, outFp) != writeCount) {
            return "err: write output failed";
        }
    }

    if (std::fflush(outFp) != 0 || std::ferror(outFp) != 0) {
        return "err: flush output failed";
    }
    const int64_t mergeMs = monotonicMs() - tMerge0;

    std::string evStr;
    for (int k = 1; k < m; ++k) {
        if (k > 1) evStr += ",";
        char eb[24];
        std::snprintf(eb, sizeof(eb), "%+.2f", -std::log2(invExp[k]));
        evStr += eb;
    }
    char summary[288];
    std::snprintf(
        summary, sizeof(summary),
        "ok|ev=[%s]|head=%.2fx(+%.2fEV)|wht=%d|max=%u|sig=%.1f|read=%lldms align=%lldms merge=%lldms|tiles=4x3(maxd=%dpx)",
        evStr.c_str(),
        headroom, baselineEv,
        outWhite, static_cast<unsigned>(globalMaxOut),
        sigmaNorm * dynRange,
        static_cast<long long>(readMs),
        static_cast<long long>(alignMs),
        static_cast<long long>(mergeMs),
        maxTileDeltaPx
    );
    return std::string(summary);
}

bool readAt(FILE* fp, int64_t fileSize, uint64_t off, void* dst, size_t len) {
    if (len == 0) return true;
    if (off > static_cast<uint64_t>(fileSize) || len > static_cast<uint64_t>(fileSize) - off) return false;
    if (std::fseek(fp, static_cast<long>(off), SEEK_SET) != 0) return false;
    return std::fread(dst, 1, len, fp) == len;
}

bool writeAt(FILE* fp, int64_t fileSize, uint64_t off, const void* src, size_t len) {
    if (len == 0) return true;
    if (off > static_cast<uint64_t>(fileSize) || len > static_cast<uint64_t>(fileSize) - off) return false;
    if (std::fseek(fp, static_cast<long>(off), SEEK_SET) != 0) return false;
    return std::fwrite(src, 1, len, fp) == len;
}

// Updates WhiteLevel (50717) and BaselineExposure (50730) in-place inside a DngCreator-written DNG
// without resizing the file or shifting any TIFF offsets.
std::string patchHdrDngImpl(const char* path, int newWhiteLevel, int addBaselineEvCenti) {
    if (path == nullptr || path[0] == '\0') return "err: empty path";
    if (newWhiteLevel < 255 || newWhiteLevel > 65535) return "err: invalid white level";

    FILE* fp = std::fopen(path, "r+b");
    if (fp == nullptr) return "err: open r+b failed";
    struct FileCloser {
        FILE* f;
        ~FileCloser() { if (f != nullptr) std::fclose(f); }
    } closer{fp};

    if (std::fseek(fp, 0, SEEK_END) != 0) return "err: seek failed";
    const long sz = std::ftell(fp);
    if (sz < 8) return "err: file too small";
    const int64_t fileSize = static_cast<int64_t>(sz);

    uint8_t hdr[8];
    if (!readAt(fp, fileSize, 0, hdr, 8)) return "err: header read failed";
    bool le = true;
    if (hdr[0] == 'I' && hdr[1] == 'I') le = true;
    else if (hdr[0] == 'M' && hdr[1] == 'M') le = false;
    else return "err: bad TIFF endian";
    if (readU16(hdr + 2, le) != 42) return "err: bad TIFF magic";

    std::vector<uint32_t> queue;
    std::vector<uint32_t> visited;
    const uint32_t ifd0 = readU32(hdr + 4, le);
    if (ifd0 != 0) queue.push_back(ifd0);

    bool patchedWhite = false;
    bool patchedBase = false;
    double finalEv = 0.0;

    while (!queue.empty() && visited.size() < 32) {
        const uint32_t off = queue.back();
        queue.pop_back();
        if (off == 0 || std::find(visited.begin(), visited.end(), off) != visited.end()) continue;
        visited.push_back(off);

        uint8_t cntBuf[2];
        if (!readAt(fp, fileSize, off, cntBuf, 2)) continue;
        const uint16_t numEntries = readU16(cntBuf, le);
        if (numEntries == 0 || numEntries > 4096) continue;

        const size_t tableBytes = static_cast<size_t>(numEntries) * 12 + 4;
        std::vector<uint8_t> table(tableBytes);
        if (!readAt(fp, fileSize, static_cast<uint64_t>(off) + 2, table.data(), tableBytes)) continue;

        for (uint16_t e = 0; e < numEntries; ++e) {
            const uint64_t entOff = static_cast<uint64_t>(off) + 2 + static_cast<uint64_t>(e) * 12;
            const uint8_t* ent = table.data() + static_cast<size_t>(e) * 12;
            const uint16_t tag = readU16(ent, le);
            const uint16_t type = readU16(ent + 2, le);
            const uint32_t count = readU32(ent + 4, le);

            if (tag == 330 && count > 0 && count <= 16 && (type == 4 || type == 13)) {  // SubIFDs
                if (count == 1) {
                    const uint32_t subOff = readU32(ent + 8, le);
                    if (subOff != 0) queue.push_back(subOff);
                } else {
                    const uint32_t listOff = readU32(ent + 8, le);
                    std::vector<uint8_t> raw(static_cast<size_t>(count) * 4);
                    if (readAt(fp, fileSize, listOff, raw.data(), raw.size())) {
                        for (uint32_t i = 0; i < count; ++i) {
                            const uint32_t subOff = readU32(raw.data() + static_cast<size_t>(i) * 4, le);
                            if (subOff != 0) queue.push_back(subOff);
                        }
                    }
                }
            } else if (tag == 50717 && count >= 1 && count <= 8 && (type == 3 || type == 4)) {  // WhiteLevel
                const size_t elemSz = (type == 3) ? 2 : 4;
                const size_t total = static_cast<size_t>(count) * elemSz;
                const uint64_t valOff = (total <= 4) ? (entOff + 8) : static_cast<uint64_t>(readU32(ent + 8, le));
                std::vector<uint8_t> out(total, 0);
                for (uint32_t i = 0; i < count; ++i) {
                    if (type == 3) writeU16(out.data() + static_cast<size_t>(i) * 2, static_cast<uint16_t>(newWhiteLevel), le);
                    else writeU32(out.data() + static_cast<size_t>(i) * 4, static_cast<uint32_t>(newWhiteLevel), le);
                }
                if (writeAt(fp, fileSize, valOff, out.data(), out.size())) {
                    patchedWhite = true;
                }
            } else if (tag == 50730 && count == 1 && type == 10) {  // BaselineExposure (SRATIONAL)
                const uint64_t valOff = static_cast<uint64_t>(readU32(ent + 8, le));
                uint8_t rat[8];
                if (readAt(fp, fileSize, valOff, rat, 8)) {
                    int32_t num = static_cast<int32_t>(readU32(rat, le));
                    int32_t den = static_cast<int32_t>(readU32(rat + 4, le));
                    if (den == 0) {
                        den = 100;
                        num = addBaselineEvCenti;
                    } else {
                        num += static_cast<int32_t>(std::lround(
                            static_cast<double>(addBaselineEvCenti) * (static_cast<double>(den) / 100.0)
                        ));
                    }
                    writeU32(rat, static_cast<uint32_t>(num), le);
                    writeU32(rat + 4, static_cast<uint32_t>(den), le);
                    if (writeAt(fp, fileSize, valOff, rat, 8)) {
                        patchedBase = true;
                        finalEv = static_cast<double>(num) / static_cast<double>(den);
                    }
                }
            }
        }

        const uint32_t nextIfd = readU32(table.data() + static_cast<size_t>(numEntries) * 12, le);
        if (nextIfd != 0) queue.push_back(nextIfd);
    }

    if (std::fflush(fp) != 0 || std::ferror(fp) != 0) return "err: flush failed";
    if (!patchedWhite) return "err: WhiteLevel tag not found";

    char buf[96];
    if (patchedBase) {
        std::snprintf(buf, sizeof(buf), "ok|wht=%d|baseEv=%+.2f", newWhiteLevel, finalEv);
    } else {
        std::snprintf(buf, sizeof(buf), "ok|wht=%d|baseEv=missing", newWhiteLevel);
    }
    return std::string(buf);
}

}  // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_app_steady_NativeCore_nativeMergeRawHdr(
    JNIEnv* env,
    jobject /* thiz */,
    jobjectArray pathsArr,
    jfloatArray relExpArr,
    jstring outPathStr,
    jint w,
    jint h,
    jint cfa,
    jfloat blackLevel,
    jint whiteLevel,
    jintArray outMetaArr
) {
    if (pathsArr == nullptr || relExpArr == nullptr || outPathStr == nullptr) {
        return env->NewStringUTF("err: null args");
    }
    const jsize m = env->GetArrayLength(pathsArr);
    if (m < 2 || m > 4 || env->GetArrayLength(relExpArr) < m) {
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

    std::vector<float> relExp(static_cast<size_t>(m), 1.0f);
    env->GetFloatArrayRegion(relExpArr, 0, m, relExp.data());

    const char* outCs = env->GetStringUTFChars(outPathStr, nullptr);
    if (outCs == nullptr) return env->NewStringUTF("err: out utf chars");
    std::string outPath(outCs);
    env->ReleaseStringUTFChars(outPathStr, outCs);

    int outWhite = 16383;
    int outBaseCenti = 0;
    const std::string res = mergeRawHdrImpl(
        paths, relExp, outPath, w, h, cfa, blackLevel, whiteLevel, outWhite, outBaseCenti
    );
    if (outMetaArr != nullptr && env->GetArrayLength(outMetaArr) >= 2) {
        jint meta[2] = {static_cast<jint>(outWhite), static_cast<jint>(outBaseCenti)};
        env->SetIntArrayRegion(outMetaArr, 0, 2, meta);
    }
    return env->NewStringUTF(res.c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_app_steady_NativeCore_nativePatchHdrDng(
    JNIEnv* env,
    jobject /* thiz */,
    jstring pathStr,
    jint newWhiteLevel,
    jint addBaselineEvCenti
) {
    if (pathStr == nullptr) return env->NewStringUTF("err: null path");
    const char* path = env->GetStringUTFChars(pathStr, nullptr);
    if (path == nullptr) return env->NewStringUTF("err: utf chars");
    const std::string res = patchHdrDngImpl(path, newWhiteLevel, addBaselineEvCenti);
    env->ReleaseStringUTFChars(pathStr, path);
    return env->NewStringUTF(res.c_str());
}
