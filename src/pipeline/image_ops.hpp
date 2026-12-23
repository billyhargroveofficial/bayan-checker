#pragma once

#include "../common/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace bayan {

struct DecodedImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb; // width * height * 3
};

// Implemented in image_ops.cpp (compiles stb_image.h once + zero-temp-file stdin PGM Tesseract TSV OCR)
bool decode_image_memory(const uint8_t* data, size_t size, DecodedImage& out);
bool decode_image_file(const std::string& path, DecodedImage& out);
OcrResult extract_image_ocr_tsv(const DecodedImage& img, size_t max_bytes = 1200);

// Fast L1-Resident Row-Major Sliding Ring-Buffer Letterbox + Antialiased Separable Bilinear Resize -> 224x224 CHW
inline void preprocess_image_224_chw(const DecodedImage& img, float out_chw[3 * 224 * 224]) {
    constexpr int DST = 224;
    static constexpr float MEAN[3] = {0.485f, 0.456f, 0.406f};
    static constexpr float STD[3] = {0.229f, 0.224f, 0.225f};

    static const struct NormLut {
        float lut[3][256];
        NormLut() {
            for (int c = 0; c < 3; ++c) {
                for (int v = 0; v < 256; ++v) {
                    lut[c][v] = (static_cast<float>(v) / 255.0f - MEAN[c]) / STD[c];
                }
            }
        }
    } kNorm;

    for (int c = 0; c < 3; ++c) {
        const float bg = kNorm.lut[c][0];
        float* dst_ch = out_chw + static_cast<size_t>(c) * DST * DST;
        std::fill(dst_ch, dst_ch + DST * DST, bg);
    }

    if (img.width <= 0 || img.height <= 0 || img.rgb.empty()) return;

    const int W = img.width;
    const int H = img.height;
    const double scale = static_cast<double>(DST) / std::max(W, H);
    const int nw = std::max(1, static_cast<int>(std::llround(W * scale)));
    const int nh = std::max(1, static_cast<int>(std::llround(H * scale)));
    const int ox = (DST - nw) / 2;
    const int oy = (DST - nh) / 2;

    struct TapSpan { int start; int len; int offset; };
    std::vector<TapSpan> x_spans(static_cast<size_t>(nw));
    std::vector<int16_t> x_weights;
    x_weights.reserve(static_cast<size_t>(nw) * 16);
    {
        const double inv_scale_x = static_cast<double>(W) / nw;
        const double fscale_x = std::max(1.0, inv_scale_x);
        const double support_x = fscale_x;
        for (int x = 0; x < nw; ++x) {
            const double center = (x + 0.5) * inv_scale_x;
            const int xmin = std::max(0, static_cast<int>(std::floor(center - support_x)));
            const int xmax = std::min(W, static_cast<int>(std::ceil(center + support_x)));
            const int len = std::max(1, xmax - xmin);
            x_spans[static_cast<size_t>(x)] = {xmin, len, static_cast<int>(x_weights.size())};
            double wsum = 0.0;
            std::vector<double> dw(static_cast<size_t>(len), 0.0);
            for (int k = 0; k < len; ++k) {
                double d = std::fabs((xmin + k + 0.5 - center) / fscale_x);
                double w = (d < 1.0) ? (1.0 - d) : 0.0;
                dw[static_cast<size_t>(k)] = w;
                wsum += w;
            }
            const double inv = (wsum > 0.0) ? (16384.0 / wsum) : 0.0;
            int qsum = 0;
            int max_idx = 0;
            for (int k = 0; k < len; ++k) {
                int16_t qw = static_cast<int16_t>(std::llround(dw[static_cast<size_t>(k)] * inv));
                x_weights.push_back(qw);
                qsum += qw;
                if (dw[static_cast<size_t>(k)] > dw[static_cast<size_t>(max_idx)]) max_idx = k;
            }
            if (len > 0 && qsum != 16384) {
                x_weights[static_cast<size_t>(x_spans[static_cast<size_t>(x)].offset + max_idx)] +=
                    static_cast<int16_t>(16384 - qsum);
            }
        }
    }

    std::vector<TapSpan> y_spans(static_cast<size_t>(nh));
    std::vector<int16_t> y_weights;
    y_weights.reserve(static_cast<size_t>(nh) * 16);
    int max_y_len = 1;
    {
        const double inv_scale_y = static_cast<double>(H) / nh;
        const double fscale_y = std::max(1.0, inv_scale_y);
        const double support_y = fscale_y;
        for (int y = 0; y < nh; ++y) {
            const double center = (y + 0.5) * inv_scale_y;
            const int ymin = std::max(0, static_cast<int>(std::floor(center - support_y)));
            const int ymax = std::min(H, static_cast<int>(std::ceil(center + support_y)));
            const int len = std::max(1, ymax - ymin);
            max_y_len = std::max(max_y_len, len);
            y_spans[static_cast<size_t>(y)] = {ymin, len, static_cast<int>(y_weights.size())};
            double wsum = 0.0;
            std::vector<double> dw(static_cast<size_t>(len), 0.0);
            for (int k = 0; k < len; ++k) {
                double d = std::fabs((ymin + k + 0.5 - center) / fscale_y);
                double w = (d < 1.0) ? (1.0 - d) : 0.0;
                dw[static_cast<size_t>(k)] = w;
                wsum += w;
            }
            const double inv = (wsum > 0.0) ? (16384.0 / wsum) : 0.0;
            int qsum = 0;
            int max_idx = 0;
            for (int k = 0; k < len; ++k) {
                int16_t qw = static_cast<int16_t>(std::llround(dw[static_cast<size_t>(k)] * inv));
                y_weights.push_back(qw);
                qsum += qw;
                if (dw[static_cast<size_t>(k)] > dw[static_cast<size_t>(max_idx)]) max_idx = k;
            }
            if (len > 0 && qsum != 16384) {
                y_weights[static_cast<size_t>(y_spans[static_cast<size_t>(y)].offset + max_idx)] +=
                    static_cast<int16_t>(16384 - qsum);
            }
        }
    }

    int ring_cap = 16;
    while (ring_cap < max_y_len + 2) ring_cap <<= 1;
    const int ring_mask = ring_cap - 1;
    const int nw_pad = (nw + 7) & ~7;
    std::vector<uint16_t> ring(static_cast<size_t>(ring_cap) * 3 * nw_pad, 0);

    auto compute_horiz_row = [&](int sy) {
        const uint8_t* src_row = img.rgb.data() + static_cast<size_t>(sy) * W * 3;
        uint16_t* slot_base = ring.data() + static_cast<size_t>(sy & ring_mask) * 3 * nw_pad;
        uint16_t* dst_r = slot_base + 0 * nw_pad;
        uint16_t* dst_g = slot_base + 1 * nw_pad;
        uint16_t* dst_b = slot_base + 2 * nw_pad;

        for (int x = 0; x < nw; ++x) {
            const auto& sp = x_spans[static_cast<size_t>(x)];
            const int16_t* wp = x_weights.data() + sp.offset;
            const uint8_t* p = src_row + static_cast<size_t>(sp.start) * 3;
            int32_t ar = 128, ag = 128, ab = 128;
            int k = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
            if (sp.len >= 8) {
                int32x4_t vr = vdupq_n_s32(0), vg = vdupq_n_s32(0), vb = vdupq_n_s32(0);
                for (; k + 8 <= sp.len; k += 8) {
                    uint8x8x3_t rgb = vld3_u8(p + k * 3);
                    int16x8_t wv = vld1q_s16(wp + k);
                    int16x8_t r16 = vreinterpretq_s16_u16(vmovl_u8(rgb.val[0]));
                    int16x8_t g16 = vreinterpretq_s16_u16(vmovl_u8(rgb.val[1]));
                    int16x8_t b16 = vreinterpretq_s16_u16(vmovl_u8(rgb.val[2]));
                    vr = vmlal_s16(vr, vget_low_s16(r16), vget_low_s16(wv));
                    vr = vmlal_high_s16(vr, r16, wv);
                    vg = vmlal_s16(vg, vget_low_s16(g16), vget_low_s16(wv));
                    vg = vmlal_high_s16(vg, g16, wv);
                    vb = vmlal_s16(vb, vget_low_s16(b16), vget_low_s16(wv));
                    vb = vmlal_high_s16(vb, b16, wv);
                }
                ar += vaddvq_s32(vr);
                ag += vaddvq_s32(vg);
                ab += vaddvq_s32(vb);
            }
#endif
            for (; k < sp.len; ++k) {
                const int32_t w = wp[k];
                const uint8_t* pk = p + k * 3;
                ar += pk[0] * w;
                ag += pk[1] * w;
                ab += pk[2] * w;
            }
            dst_r[x] = static_cast<uint16_t>(std::clamp(ar >> 8, 0, 16320));
            dst_g[x] = static_cast<uint16_t>(std::clamp(ag >> 8, 0, 16320));
            dst_b[x] = static_cast<uint16_t>(std::clamp(ab >> 8, 0, 16320));
        }
    };

    int next_sy = 0;
    float* ch0 = out_chw + 0 * DST * DST;
    float* ch1 = out_chw + 1 * DST * DST;
    float* ch2 = out_chw + 2 * DST * DST;

    for (int y = 0; y < nh; ++y) {
        const auto& ysp = y_spans[static_cast<size_t>(y)];
        const int y_end = ysp.start + ysp.len;
        while (next_sy < y_end) {
            compute_horiz_row(next_sy++);
        }

        const int16_t* ywp = y_weights.data() + ysp.offset;
        const size_t dst_row_off = static_cast<size_t>(oy + y) * DST + ox;
        float* out_r = ch0 + dst_row_off;
        float* out_g = ch1 + dst_row_off;
        float* out_b = ch2 + dst_row_off;

        int x = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
        for (; x + 8 <= nw; x += 8) {
            int32x4_t r0 = vdupq_n_s32(1 << 19), r1 = vdupq_n_s32(1 << 19);
            int32x4_t g0 = vdupq_n_s32(1 << 19), g1 = vdupq_n_s32(1 << 19);
            int32x4_t b0 = vdupq_n_s32(1 << 19), b1 = vdupq_n_s32(1 << 19);
            for (int k = 0; k < ysp.len; ++k) {
                const int32x4_t wv = vdupq_n_s32(ywp[k]);
                const uint16_t* slot = ring.data() + static_cast<size_t>((ysp.start + k) & ring_mask) * 3 * nw_pad;
                uint16x8_t vr = vld1q_u16(slot + 0 * nw_pad + x);
                uint16x8_t vg = vld1q_u16(slot + 1 * nw_pad + x);
                uint16x8_t vb = vld1q_u16(slot + 2 * nw_pad + x);
                r0 = vmlaq_s32(r0, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(vr))), wv);
                r1 = vmlaq_s32(r1, vreinterpretq_s32_u32(vmovl_high_u16(vr)), wv);
                g0 = vmlaq_s32(g0, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(vg))), wv);
                g1 = vmlaq_s32(g1, vreinterpretq_s32_u32(vmovl_high_u16(vg)), wv);
                b0 = vmlaq_s32(b0, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(vb))), wv);
                b1 = vmlaq_s32(b1, vreinterpretq_s32_u32(vmovl_high_u16(vb)), wv);
            }
            alignas(16) int32_t rr[8], gg[8], bb[8];
            vst1q_s32(rr + 0, vshrq_n_s32(r0, 20)); vst1q_s32(rr + 4, vshrq_n_s32(r1, 20));
            vst1q_s32(gg + 0, vshrq_n_s32(g0, 20)); vst1q_s32(gg + 4, vshrq_n_s32(g1, 20));
            vst1q_s32(bb + 0, vshrq_n_s32(b0, 20)); vst1q_s32(bb + 4, vshrq_n_s32(b1, 20));
            for (int i = 0; i < 8; ++i) {
                out_r[x + i] = kNorm.lut[0][std::clamp(rr[i], 0, 255)];
                out_g[x + i] = kNorm.lut[1][std::clamp(gg[i], 0, 255)];
                out_b[x + i] = kNorm.lut[2][std::clamp(bb[i], 0, 255)];
            }
        }
#endif
        for (; x < nw; ++x) {
            int32_t ar = 1 << 19, ag = 1 << 19, ab = 1 << 19;
            for (int k = 0; k < ysp.len; ++k) {
                const int32_t w = ywp[k];
                const uint16_t* slot = ring.data() + static_cast<size_t>((ysp.start + k) & ring_mask) * 3 * nw_pad;
                ar += slot[0 * nw_pad + x] * w;
                ag += slot[1 * nw_pad + x] * w;
                ab += slot[2 * nw_pad + x] * w;
            }
            out_r[x] = kNorm.lut[0][std::clamp(ar >> 20, 0, 255)];
            out_g[x] = kNorm.lut[1][std::clamp(ag >> 20, 0, 255)];
            out_b[x] = kNorm.lut[2][std::clamp(ab >> 20, 0, 255)];
        }
    }
}

// Fast 64-bit dHash (9x8 grayscale bilinear resize, < 0.05 ms)
inline uint64_t compute_dhash64(const DecodedImage& img) {
    if (img.width <= 0 || img.height <= 0 || img.rgb.empty()) return 0;
    float gray[8][9];
    for (int y = 0; y < 8; ++y) {
        float fy = (y + 0.5f) * img.height / 8.0f - 0.5f;
        int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, img.height - 1);
        int y1 = std::min(y0 + 1, img.height - 1);
        float wy = std::clamp(fy - y0, 0.0f, 1.0f);
        for (int x = 0; x < 9; ++x) {
            float fx = (x + 0.5f) * img.width / 9.0f - 0.5f;
            int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, img.width - 1);
            int x1 = std::min(x0 + 1, img.width - 1);
            float wx = std::clamp(fx - x0, 0.0f, 1.0f);
            auto lum = [&](int ix, int iy) {
                const uint8_t* p = img.rgb.data() + (static_cast<size_t>(iy) * img.width + ix) * 3;
                return 0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2];
            };
            float top = lum(x0, y0) * (1.0f - wx) + lum(x1, y0) * wx;
            float bot = lum(x0, y1) * (1.0f - wx) + lum(x1, y1) * wx;
            gray[y][x] = top * (1.0f - wy) + bot * wy;
        }
    }
    uint64_t bits = 0;
    int idx = 0;
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            if (gray[y][x] > gray[y][x + 1]) bits |= (1ULL << idx);
            ++idx;
        }
    }
    return bits;
}

inline uint64_t dct_phash_from_32x32(const float g[32][32]) {
    static const struct DctCos {
        float t[8][32];
        DctCos() {
            constexpr float PI = 3.14159265358979323846f;
            for (int u = 0; u < 8; ++u)
                for (int n = 0; n < 32; ++n)
                    t[u][n] = std::cos(PI * (2 * n + 1) * u / 64.0f);
        }
    } kCos;
    float tmp[32][8];
    for (int y = 0; y < 32; ++y) {
        for (int u = 0; u < 8; ++u) {
            float s = 0.0f;
            for (int x = 0; x < 32; ++x) s += g[y][x] * kCos.t[u][x];
            tmp[y][u] = s;
        }
    }
    float dct[64];
    for (int v = 0; v < 8; ++v) {
        for (int u = 0; u < 8; ++u) {
            float s = 0.0f;
            for (int y = 0; y < 32; ++y) s += tmp[y][u] * kCos.t[v][y];
            dct[v * 8 + u] = s;
        }
    }
    float ac[63];
    std::memcpy(ac, dct + 1, sizeof(ac));
    std::nth_element(ac, ac + 31, ac + 63);
    float med = ac[31];
    uint64_t bits = 0;
    for (int i = 0; i < 64; ++i) {
        if (dct[i] > med) bits |= (1ULL << i);
    }
    return bits;
}

// Compute 64-bit 2D DCT pHash for all 8 D4 orientations from ONE 32x32 box-area downsample (~0.2 ms):
//   0: id, 1: hflip, 2: vflip, 3: rot180, 4: transpose, 5: rot90_cw, 6: rot270_cw, 7: transverse.
// Matches transform_image_d4(img, k, false) 1:1!
inline void compute_phash64_d4(const DecodedImage& img, uint64_t out_d4[8]) {
    std::memset(out_d4, 0, sizeof(uint64_t) * 8);
    if (img.width <= 0 || img.height <= 0 || img.rgb.empty()) return;
    float g[32][32];
    const int W = img.width;
    const int H = img.height;
    for (int y = 0; y < 32; ++y) {
        const int y0 = (y * H) / 32;
        const int y1 = std::max(y0 + 1, ((y + 1) * H) / 32);
        const int y_step = std::max(1, (y1 - y0) / 4);
        for (int x = 0; x < 32; ++x) {
            const int x0 = (x * W) / 32;
            const int x1 = std::max(x0 + 1, ((x + 1) * W) / 32);
            const int x_step = std::max(1, (x1 - x0) / 4);
            float sum = 0.0f;
            int cnt = 0;
            for (int sy = y0; sy < y1; sy += y_step) {
                const uint8_t* row = img.rgb.data() + static_cast<size_t>(sy) * W * 3;
                for (int sx = x0; sx < x1; sx += x_step) {
                    const uint8_t* p = row + sx * 3;
                    sum += 0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2];
                    ++cnt;
                }
            }
            g[y][x] = sum / static_cast<float>(std::max(1, cnt));
        }
    }
    out_d4[0] = dct_phash_from_32x32(g);
    float gt[32][32];
    for (int k = 1; k < 8; ++k) {
        for (int y = 0; y < 32; ++y) {
            for (int x = 0; x < 32; ++x) {
                int sx = x, sy = y;
                switch (k) {
                    case 1: sx = 31 - x; sy = y; break;
                    case 2: sx = x; sy = 31 - y; break;
                    case 3: sx = 31 - x; sy = 31 - y; break;
                    case 4: sx = y; sy = x; break;
                    case 5: sx = y; sy = 31 - x; break;
                    case 6: sx = 31 - y; sy = x; break;
                    case 7: sx = 31 - y; sy = 31 - x; break;
                    default: break;
                }
                gt[y][x] = g[sy][sx];
            }
        }
        out_d4[k] = dct_phash_from_32x32(gt);
    }
}

inline uint64_t compute_phash64(const DecodedImage& img) {
    uint64_t d4[8];
    compute_phash64_d4(img, d4);
    return d4[0];
}

// Apply D4 orientation k (0..7) and optional color inversion (255 - rgb) in RAM (< 1 ms)
inline DecodedImage transform_image_d4(const DecodedImage& src, int d4_idx, bool invert = false) {
    DecodedImage dst;
    if (src.width <= 0 || src.height <= 0 || src.rgb.empty()) return dst;
    const int W = src.width;
    const int H = src.height;
    const bool swap_wh = (d4_idx >= 4);
    dst.width = swap_wh ? H : W;
    dst.height = swap_wh ? W : H;
    dst.rgb.resize(static_cast<size_t>(dst.width) * dst.height * 3);

    for (int y = 0; y < dst.height; ++y) {
        uint8_t* drow = dst.rgb.data() + static_cast<size_t>(y) * dst.width * 3;
        for (int x = 0; x < dst.width; ++x) {
            int sx = x, sy = y;
            switch (d4_idx) {
                case 0: sx = x; sy = y; break;
                case 1: sx = W - 1 - x; sy = y; break;
                case 2: sx = x; sy = H - 1 - y; break;
                case 3: sx = W - 1 - x; sy = H - 1 - y; break;
                case 4: sx = y; sy = x; break;
                case 5: sx = y; sy = H - 1 - x; break;
                case 6: sx = W - 1 - y; sy = x; break;
                case 7: sx = W - 1 - y; sy = H - 1 - x; break;
                default: break;
            }
            const uint8_t* sp = src.rgb.data() + (static_cast<size_t>(sy) * W + sx) * 3;
            uint8_t* dp = drow + x * 3;
            if (invert) {
                dp[0] = static_cast<uint8_t>(255 - sp[0]);
                dp[1] = static_cast<uint8_t>(255 - sp[1]);
                dp[2] = static_cast<uint8_t>(255 - sp[2]);
            } else {
                dp[0] = sp[0];
                dp[1] = sp[1];
                dp[2] = sp[2];
            }
        }
    }
    return dst;
}

inline uint16_t compute_aspect_q8(int w, int h) {
    if (w <= 0 || h <= 0) return 0;
    int v = static_cast<int>(std::llround((static_cast<double>(w) / h) * 256.0));
    return static_cast<uint16_t>(std::clamp(v, 1, 65535));
}

inline float hamming_sim64(uint64_t a, uint64_t b) {
    return 1.0f - static_cast<float>(__builtin_popcountll(a ^ b)) / 64.0f;
}

} // namespace bayan
