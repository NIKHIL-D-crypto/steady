#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define STEADY_HAS_NEON 1
#else
#define STEADY_HAS_NEON 0
#endif

namespace steady_internal {

inline int clampInt(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline float clampFloat(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline float smoothstepF(float edge0, float edge1, float x) {
    const float t = clampFloat((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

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

inline void writeU16(uint8_t* p, uint16_t v, bool le) {
    if (le) {
        p[0] = static_cast<uint8_t>(v & 0xFFu);
        p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    } else {
        p[0] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        p[1] = static_cast<uint8_t>(v & 0xFFu);
    }
}

inline void writeU32(uint8_t* p, uint32_t v, bool le) {
    if (le) {
        p[0] = static_cast<uint8_t>(v & 0xFFu);
        p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
        p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    } else {
        p[0] = static_cast<uint8_t>((v >> 24) & 0xFFu);
        p[1] = static_cast<uint8_t>((v >> 16) & 0xFFu);
        p[2] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        p[3] = static_cast<uint8_t>(v & 0xFFu);
    }
}

struct GreyLevel {
    int w;
    int h;
    std::vector<uint8_t> g;
};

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

#if STEADY_HAS_NEON
inline float32x4_t neonRecip(float32x4_t x) {
    float32x4_t inv = vrecpeq_f32(x);
    inv = vmulq_f32(inv, vrecpsq_f32(x, inv));
    inv = vmulq_f32(inv, vrecpsq_f32(x, inv));
    return inv;
}
#endif

// Shared alignment & sharpness primitives defined in steady_native.cpp.
GreyLevel halveGrey(const uint8_t* src, int w, int h);
double centerSharpnessImpl(const uint8_t* g, int w, int h);
void alignGreyImpl(const uint8_t* ref, const uint8_t* img, int w, int h, int& outDx, int& outDy);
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
);

}  // namespace steady_internal
