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
