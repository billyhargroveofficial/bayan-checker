#pragma once

#include "gemm_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace bayan {

// ============================================================================
// 1. Fast NEON exp(x) for Softmax (x <= 0): Cody-Waite + Estrin deg-5 minimax
//    Max relative error on [-87, 0]: 3.30e-7 (~2.8 ULP), zero branches/subnormals
// ============================================================================
#if defined(__aarch64__) || defined(_M_ARM64)

inline float32x4_t vexpq_f32_nonpos(float32x4_t x) {
    x = vmaxq_f32(x, vdupq_n_f32(-87.33654475f));

    const float32x4_t inv_ln2 = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2_hi  = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo  = vdupq_n_f32(1.428606765330187045e-6f);

    float32x4_t fn = vrndnq_f32(vmulq_f32(x, inv_ln2));
    float32x4_t r  = vfmsq_f32(x, fn, ln2_hi);
    r = vfmsq_f32(r, fn, ln2_lo);

    const float32x4_t c0 = vdupq_n_f32(1.0f);
    const float32x4_t c2 = vdupq_n_f32(0.499999910593032837f);
    const float32x4_t c3 = vdupq_n_f32(0.166666805744171143f);
    const float32x4_t c4 = vdupq_n_f32(0.041670072823762894f);
    const float32x4_t c5 = vdupq_n_f32(0.008333367984342196f);
    const float32x4_t c6 = vdupq_n_f32(0.001388894908637772f);

    float32x4_t r2   = vmulq_f32(r, r);
    float32x4_t r4   = vmulq_f32(r2, r2);
    float32x4_t p01  = vaddq_f32(c0, r);
    float32x4_t p23  = vfmaq_f32(c2, c3, r);
    float32x4_t p45  = vfmaq_f32(c4, c5, r);
    float32x4_t p03  = vfmaq_f32(p01, p23, r2);
    float32x4_t p46  = vfmaq_f32(p45, c6, r2);
    float32x4_t poly = vfmaq_f32(p03, p46, r4);

    int32x4_t ni = vcvtq_s32_f32(fn);
    int32x4_t exp_bits = vshlq_n_s32(vaddq_s32(ni, vdupq_n_s32(127)), 23);
    return vmulq_f32(poly, vreinterpretq_f32_s32(exp_bits));
}

// ============================================================================
// 2. Vectorized NEON erf(x) & gelu_exact_neon(x): Rational Minimax [5/5]
//    NO exp(), NO branches, ALL-POSITIVE coeffs, max abs err(GELU) = 8.98e-7
// ============================================================================
inline float32x4_t verfq_f32_rational55(float32x4_t x) {
    const float32x4_t lim = vdupq_n_f32(4.0f);
    float32x4_t z  = vmaxq_f32(vminq_f32(x, lim), vnegq_f32(lim));
    float32x4_t z2 = vmulq_f32(z, z);

    const float32x4_t p0 = vdupq_n_f32(1.128378975e+00f);
    const float32x4_t p1 = vdupq_n_f32(1.962526876e-01f);
    const float32x4_t p2 = vdupq_n_f32(5.347041478e-02f);
    const float32x4_t p3 = vdupq_n_f32(4.004404758e-03f);
    const float32x4_t p4 = vdupq_n_f32(2.881645252e-04f);
    const float32x4_t p5 = vdupq_n_f32(1.976247617e-06f);

    const float32x4_t q0 = vdupq_n_f32(1.000000000e+00f);
    const float32x4_t q1 = vdupq_n_f32(5.072555592e-01f);
    const float32x4_t q2 = vdupq_n_f32(1.164801713e-01f);
    const float32x4_t q3 = vdupq_n_f32(1.544594237e-02f);
    const float32x4_t q4 = vdupq_n_f32(1.216735882e-03f);
    const float32x4_t q5 = vdupq_n_f32(3.750185682e-05f);

    float32x4_t z4  = vmulq_f32(z2, z2);
    float32x4_t z8  = vmulq_f32(z4, z4);
    float32x4_t p01 = vfmaq_f32(p0, p1, z2);
    float32x4_t q01 = vfmaq_f32(q0, q1, z2);
    float32x4_t p23 = vfmaq_f32(p2, p3, z2);
    float32x4_t q23 = vfmaq_f32(q2, q3, z2);
    float32x4_t p45 = vfmaq_f32(p4, p5, z2);
    float32x4_t q45 = vfmaq_f32(q4, q5, z2);

    float32x4_t p = vfmaq_f32(vfmaq_f32(p01, p23, z4), p45, z8);
    float32x4_t q = vfmaq_f32(vfmaq_f32(q01, q23, z4), q45, z8);

    float32x4_t inv_q = vrecpeq_f32(q);
    inv_q = vmulq_f32(inv_q, vrecpsq_f32(q, inv_q));
    inv_q = vmulq_f32(inv_q, vrecpsq_f32(q, inv_q));

    float32x4_t res = vmulq_f32(vmulq_f32(z, p), inv_q);
    const float32x4_t one = vdupq_n_f32(1.0f);
    return vmaxq_f32(vminq_f32(res, one), vnegq_f32(one));
}

inline float32x4_t vgeluq_f32_exact(float32x4_t x) {
    const float32x4_t inv_sqrt2 = vdupq_n_f32(0.7071067811865475244f);
    const float32x4_t half      = vdupq_n_f32(0.5f);
    const float32x4_t one       = vdupq_n_f32(1.0f);
    float32x4_t e = verfq_f32_rational55(vmulq_f32(x, inv_sqrt2));
    return vmulq_f32(vmulq_f32(half, x), vaddq_f32(one, e));
}

#endif // __aarch64__

// --- Parallel In-Place GELU (fallback when fc2 is FP16/FP32) ---
inline void gelu_inplace_neon(float* x, size_t n, ThreadPool& pool) {
    const int n_int = static_cast<int>(n);
    auto run_range = [&](int s, int e) {
        int i = s;
#if defined(__aarch64__) || defined(_M_ARM64)
        for (; i + 8 <= e; i += 8) {
            float32x4_t v0 = vgeluq_f32_exact(vld1q_f32(x + i));
            float32x4_t v1 = vgeluq_f32_exact(vld1q_f32(x + i + 4));
            vst1q_f32(x + i,     v0);
            vst1q_f32(x + i + 4, v1);
        }
        for (; i + 4 <= e; i += 4) {
            vst1q_f32(x + i, vgeluq_f32_exact(vld1q_f32(x + i)));
        }
#endif
        for (; i < e; ++i) x[i] = gelu_exact(x[i]);
    };
    if (n_int <= 4096) run_range(0, n_int);
    else               pool.parallel_for(n_int, 4096, run_range);
}

// --- Parallel Fused GeGLU (fallback when mlp_wo is FP16/FP32) ---
inline void geglu_neon(const float* wi, float* act, int L, int inter, ThreadPool& pool) {
    auto run_range = [&](int p0, int p1) {
        for (int p = p0; p < p1; ++p) {
            const float* g = wi + static_cast<size_t>(p) * 2 * inter;
            const float* u = g + inter;
            float* dst = act + static_cast<size_t>(p) * inter;
            int c = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
            for (; c + 8 <= inter; c += 8) {
                float32x4_t y0 = vmulq_f32(vgeluq_f32_exact(vld1q_f32(g + c)),     vld1q_f32(u + c));
                float32x4_t y1 = vmulq_f32(vgeluq_f32_exact(vld1q_f32(g + c + 4)), vld1q_f32(u + c + 4));
                vst1q_f32(dst + c,     y0);
                vst1q_f32(dst + c + 4, y1);
            }
            for (; c + 4 <= inter; c += 4) {
                vst1q_f32(dst + c, vmulq_f32(vgeluq_f32_exact(vld1q_f32(g + c)), vld1q_f32(u + c)));
            }
#endif
            for (; c < inter; ++c) dst[c] = gelu_exact(g[c]) * u[c];
        }
    };
    if (L <= 8) run_range(0, L);
    else        pool.parallel_for(L, 8, run_range);
}

// ============================================================================
// 2b. ULTRA-FUSED GELU/GeGLU -> Q8_0 Quantization (writes BOTH scales and scales_pack!)
//     Eliminates ~38 MB L3 traffic in DINOv2 and feeds linear_forward_prequant_packed directly.
// ============================================================================
inline void gelu_and_quantize_q8_0_neon(
    const float* src, int M, int K, QuantizedAct& dst, ThreadPool& pool) {
    const int nb = K / 32;
    const int m_full4 = M & ~3;
    dst.quants.resize(static_cast<size_t>(M) * K);
    dst.scales_pack.resize(static_cast<size_t>(M >> 2) * nb * 4);
    dst.scales.resize(static_cast<size_t>(M) * nb);

    int8_t* dst_q = dst.quants.data();
    float* dst_sp = dst.scales_pack.data();
    float* dst_sr = dst.scales.data();

    auto run_range = [=](int m0, int m1) {
        for (int m = m0; m < m1; ++m) {
            const float* row = src + static_cast<size_t>(m) * K;
            float* s_row = dst_sr + static_cast<size_t>(m) * nb;
            int8_t* q_row = dst_q + static_cast<size_t>(m) * K;
            const bool in_pack = (m < m_full4);
            float* s_pack_base = in_pack
                ? (dst_sp + static_cast<size_t>(m >> 2) * nb * 4 + (m & 3))
                : nullptr;

            for (int b = 0; b < nb; ++b) {
                const float* blk = row + b * 32;
                int8_t* qblk = q_row + b * 32;
#if defined(__aarch64__) || defined(_M_ARM64)
                float32x4_t g0 = vgeluq_f32_exact(vld1q_f32(blk + 0));
                float32x4_t g1 = vgeluq_f32_exact(vld1q_f32(blk + 4));
                float32x4_t g2 = vgeluq_f32_exact(vld1q_f32(blk + 8));
                float32x4_t g3 = vgeluq_f32_exact(vld1q_f32(blk + 12));
                float32x4_t g4 = vgeluq_f32_exact(vld1q_f32(blk + 16));
                float32x4_t g5 = vgeluq_f32_exact(vld1q_f32(blk + 20));
                float32x4_t g6 = vgeluq_f32_exact(vld1q_f32(blk + 24));
                float32x4_t g7 = vgeluq_f32_exact(vld1q_f32(blk + 28));

                float32x4_t m01 = vmaxq_f32(vabsq_f32(g0), vabsq_f32(g1));
                float32x4_t m23 = vmaxq_f32(vabsq_f32(g2), vabsq_f32(g3));
                float32x4_t m45 = vmaxq_f32(vabsq_f32(g4), vabsq_f32(g5));
                float32x4_t m67 = vmaxq_f32(vabsq_f32(g6), vabsq_f32(g7));
                float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m01, m23), vmaxq_f32(m45, m67)));

                float scale = amax / 127.0f;
                float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
                s_row[b] = scale;
                if (in_pack) s_pack_base[b * 4] = scale;
                float32x4_t vinv = vdupq_n_f32(inv);

                int16x8_t s01 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(g0, vinv))),
                                             vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(g1, vinv))));
                int16x8_t s23 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(g2, vinv))),
                                             vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(g3, vinv))));
                vst1q_s8(qblk + 0, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));

                int16x8_t s45 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(g4, vinv))),
                                             vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(g5, vinv))));
                int16x8_t s67 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(g6, vinv))),
                                             vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(g7, vinv))));
                vst1q_s8(qblk + 16, vcombine_s8(vqmovn_s16(s45), vqmovn_s16(s67)));
#else
                float tmp[32], amax = 0.0f;
                for (int k = 0; k < 32; ++k) { tmp[k] = gelu_exact(blk[k]); amax = std::max(amax, std::fabs(tmp[k])); }
                float scale = amax / 127.0f;
                float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
                s_row[b] = scale;
                if (in_pack) s_pack_base[b * 4] = scale;
                for (int k = 0; k < 32; ++k) qblk[k] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lround(tmp[k] * inv)), -127, 127));
#endif
            }
        }
    };

    if (M <= 8) run_range(0, M);
    else        pool.parallel_for(M, 16, run_range); // chunk=16 (mult of 4 -> 0 false sharing in scales_pack!)
}

inline void geglu_and_quantize_q8_0_neon(
    const float* wi, int L, int inter, QuantizedAct& dst, ThreadPool& pool) {
    const int nb = inter / 32;
    const int m_full4 = L & ~3;
    dst.quants.resize(static_cast<size_t>(L) * inter);
    dst.scales_pack.resize(static_cast<size_t>(L >> 2) * nb * 4);
    dst.scales.resize(static_cast<size_t>(L) * nb);

    int8_t* dst_q = dst.quants.data();
    float* dst_sp = dst.scales_pack.data();
    float* dst_sr = dst.scales.data();

    auto run_range = [=](int m0, int m1) {
        for (int m = m0; m < m1; ++m) {
            const float* wi_row = wi + static_cast<size_t>(m) * 2 * inter;
            float* s_row = dst_sr + static_cast<size_t>(m) * nb;
            int8_t* q_row = dst_q + static_cast<size_t>(m) * inter;
            const bool in_pack = (m < m_full4);
            float* s_pack_base = in_pack
                ? (dst_sp + static_cast<size_t>(m >> 2) * nb * 4 + (m & 3))
                : nullptr;

            for (int b = 0; b < nb; ++b) {
                const float* g = wi_row + b * 32;
                const float* u = wi_row + inter + b * 32;
                int8_t* qblk = q_row + b * 32;
#if defined(__aarch64__) || defined(_M_ARM64)
                float32x4_t a0 = vmulq_f32(vgeluq_f32_exact(vld1q_f32(g + 0)),  vld1q_f32(u + 0));
                float32x4_t a1 = vmulq_f32(vgeluq_f32_exact(vld1q_f32(g + 4)),  vld1q_f32(u + 4));
                float32x4_t a2 = vmulq_f32(vgeluq_f32_exact(vld1q_f32(g + 8)),  vld1q_f32(u + 8));
                float32x4_t a3 = vmulq_f32(vgeluq_f32_exact(vld1q_f32(g + 12)), vld1q_f32(u + 12));
                float32x4_t a4 = vmulq_f32(vgeluq_f32_exact(vld1q_f32(g + 16)), vld1q_f32(u + 16));
                float32x4_t a5 = vmulq_f32(vgeluq_f32_exact(vld1q_f32(g + 20)), vld1q_f32(u + 20));
                float32x4_t a6 = vmulq_f32(vgeluq_f32_exact(vld1q_f32(g + 24)), vld1q_f32(u + 24));
                float32x4_t a7 = vmulq_f32(vgeluq_f32_exact(vld1q_f32(g + 28)), vld1q_f32(u + 28));

                float32x4_t m01 = vmaxq_f32(vabsq_f32(a0), vabsq_f32(a1));
                float32x4_t m23 = vmaxq_f32(vabsq_f32(a2), vabsq_f32(a3));
                float32x4_t m45 = vmaxq_f32(vabsq_f32(a4), vabsq_f32(a5));
                float32x4_t m67 = vmaxq_f32(vabsq_f32(a6), vabsq_f32(a7));
                float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m01, m23), vmaxq_f32(m45, m67)));

                float scale = amax / 127.0f;
                float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
                s_row[b] = scale;
                if (in_pack) s_pack_base[b * 4] = scale;
                float32x4_t vinv = vdupq_n_f32(inv);

                int16x8_t s01 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(a0, vinv))),
                                             vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(a1, vinv))));
                int16x8_t s23 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(a2, vinv))),
                                             vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(a3, vinv))));
                vst1q_s8(qblk + 0, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));

                int16x8_t s45 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(a4, vinv))),
                                             vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(a5, vinv))));
                int16x8_t s67 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(a6, vinv))),
                                             vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(a7, vinv))));
                vst1q_s8(qblk + 16, vcombine_s8(vqmovn_s16(s45), vqmovn_s16(s67)));
#else
                float tmp[32], amax = 0.0f;
                for (int k = 0; k < 32; ++k) { tmp[k] = gelu_exact(g[k]) * u[k]; amax = std::max(amax, std::fabs(tmp[k])); }
                float scale = amax / 127.0f;
                float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
                s_row[b] = scale;
                if (in_pack) s_pack_base[b * 4] = scale;
                for (int k = 0; k < 32; ++k) qblk[k] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lround(tmp[k] * inv)), -127, 127));
#endif
            }
        }
    };

    if (L <= 8) run_range(0, L);
    else        pool.parallel_for(L, 16, run_range);
}

// ============================================================================
// 3. NEON LayerNorm + Fused (LayerScale +) Residual + LayerNorm (4-core)
// ============================================================================
inline void layernorm_row_neon(
    const float* __restrict xr, float* __restrict yr,
    int D, const float* __restrict gamma, const float* __restrict beta, float eps) {
#if defined(__aarch64__) || defined(_M_ARM64)
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 16 <= D; i += 16) {
        s0 = vaddq_f32(s0, vld1q_f32(xr + i + 0));
        s1 = vaddq_f32(s1, vld1q_f32(xr + i + 4));
        s2 = vaddq_f32(s2, vld1q_f32(xr + i + 8));
        s3 = vaddq_f32(s3, vld1q_f32(xr + i + 12));
    }
    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; i < D; ++i) sum += xr[i];
    const float mean = sum / static_cast<float>(D);
    const float32x4_t vmean = vdupq_n_f32(mean);

    float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
    float32x4_t v2 = vdupq_n_f32(0.0f), v3 = vdupq_n_f32(0.0f);
    i = 0;
    for (; i + 16 <= D; i += 16) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(xr + i + 0),  vmean);
        float32x4_t d1 = vsubq_f32(vld1q_f32(xr + i + 4),  vmean);
        float32x4_t d2 = vsubq_f32(vld1q_f32(xr + i + 8),  vmean);
        float32x4_t d3 = vsubq_f32(vld1q_f32(xr + i + 12), vmean);
        v0 = vfmaq_f32(v0, d0, d0);
        v1 = vfmaq_f32(v1, d1, d1);
        v2 = vfmaq_f32(v2, d2, d2);
        v3 = vfmaq_f32(v3, d3, d3);
    }
    float var_sum = vaddvq_f32(vaddq_f32(vaddq_f32(v0, v1), vaddq_f32(v2, v3)));
    for (; i < D; ++i) { float d = xr[i] - mean; var_sum += d * d; }
    const float inv_std = 1.0f / std::sqrt(var_sum / static_cast<float>(D) + eps);
    const float32x4_t vinv = vdupq_n_f32(inv_std);

    i = 0;
    if (beta) {
        for (; i + 16 <= D; i += 16) {
            float32x4_t n0 = vmulq_f32(vsubq_f32(vld1q_f32(xr + i + 0),  vmean), vinv);
            float32x4_t n1 = vmulq_f32(vsubq_f32(vld1q_f32(xr + i + 4),  vmean), vinv);
            float32x4_t n2 = vmulq_f32(vsubq_f32(vld1q_f32(xr + i + 8),  vmean), vinv);
            float32x4_t n3 = vmulq_f32(vsubq_f32(vld1q_f32(xr + i + 12), vmean), vinv);
            vst1q_f32(yr + i + 0,  vfmaq_f32(vld1q_f32(beta + i + 0),  n0, vld1q_f32(gamma + i + 0)));
            vst1q_f32(yr + i + 4,  vfmaq_f32(vld1q_f32(beta + i + 4),  n1, vld1q_f32(gamma + i + 4)));
            vst1q_f32(yr + i + 8,  vfmaq_f32(vld1q_f32(beta + i + 8),  n2, vld1q_f32(gamma + i + 8)));
            vst1q_f32(yr + i + 12, vfmaq_f32(vld1q_f32(beta + i + 12), n3, vld1q_f32(gamma + i + 12)));
        }
        for (; i < D; ++i) yr[i] = (xr[i] - mean) * inv_std * gamma[i] + beta[i];
    } else {
        for (; i + 16 <= D; i += 16) {
            float32x4_t n0 = vmulq_f32(vsubq_f32(vld1q_f32(xr + i + 0),  vmean), vinv);
            float32x4_t n1 = vmulq_f32(vsubq_f32(vld1q_f32(xr + i + 4),  vmean), vinv);
            float32x4_t n2 = vmulq_f32(vsubq_f32(vld1q_f32(xr + i + 8),  vmean), vinv);
            float32x4_t n3 = vmulq_f32(vsubq_f32(vld1q_f32(xr + i + 12), vmean), vinv);
            vst1q_f32(yr + i + 0,  vmulq_f32(n0, vld1q_f32(gamma + i + 0)));
            vst1q_f32(yr + i + 4,  vmulq_f32(n1, vld1q_f32(gamma + i + 4)));
            vst1q_f32(yr + i + 8,  vmulq_f32(n2, vld1q_f32(gamma + i + 8)));
            vst1q_f32(yr + i + 12, vmulq_f32(n3, vld1q_f32(gamma + i + 12)));
        }
        for (; i < D; ++i) yr[i] = (xr[i] - mean) * inv_std * gamma[i];
    }
#else
    layernorm_rows(xr, 1, D, gamma, beta, eps, yr);
#endif
}

inline void layernorm_rows_neon(
    const float* x, int M, int D, const float* gamma, const float* beta,
    float eps, float* y, ThreadPool& pool) {
    if (M <= 8) {
        for (int m = 0; m < M; ++m)
            layernorm_row_neon(x + static_cast<size_t>(m) * D, y + static_cast<size_t>(m) * D, D, gamma, beta, eps);
        return;
    }
    pool.parallel_for(M, 16, [=](int m0, int m1) {
        for (int m = m0; m < m1; ++m)
            layernorm_row_neon(x + static_cast<size_t>(m) * D, y + static_cast<size_t>(m) * D, D, gamma, beta, eps);
    });
}

inline void fused_residual_layernorm_neon(
    float* h, const float* proj, const float* ls,
    int M, int D, const float* gamma, const float* beta, float eps,
    float* y, ThreadPool& pool) {
    auto run_range = [=](int m0, int m1) {
        for (int m = m0; m < m1; ++m) {
            float* __restrict hr = h + static_cast<size_t>(m) * D;
            const float* __restrict pr = proj + static_cast<size_t>(m) * D;
            float* __restrict yr = y + static_cast<size_t>(m) * D;
#if defined(__aarch64__) || defined(_M_ARM64)
            float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
            float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
            int i = 0;
            if (ls) {
                for (; i + 16 <= D; i += 16) {
                    float32x4_t h0 = vfmaq_f32(vld1q_f32(hr + i + 0),  vld1q_f32(ls + i + 0),  vld1q_f32(pr + i + 0));
                    float32x4_t h1 = vfmaq_f32(vld1q_f32(hr + i + 4),  vld1q_f32(ls + i + 4),  vld1q_f32(pr + i + 4));
                    float32x4_t h2 = vfmaq_f32(vld1q_f32(hr + i + 8),  vld1q_f32(ls + i + 8),  vld1q_f32(pr + i + 8));
                    float32x4_t h3 = vfmaq_f32(vld1q_f32(hr + i + 12), vld1q_f32(ls + i + 12), vld1q_f32(pr + i + 12));
                    vst1q_f32(hr + i + 0,  h0); s0 = vaddq_f32(s0, h0);
                    vst1q_f32(hr + i + 4,  h1); s1 = vaddq_f32(s1, h1);
                    vst1q_f32(hr + i + 8,  h2); s2 = vaddq_f32(s2, h2);
                    vst1q_f32(hr + i + 12, h3); s3 = vaddq_f32(s3, h3);
                }
                float sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
                for (; i < D; ++i) { hr[i] += ls[i] * pr[i]; sum += hr[i]; }
                const float mean = sum / static_cast<float>(D);
                const float32x4_t vmean = vdupq_n_f32(mean);
                float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
                float32x4_t v2 = vdupq_n_f32(0.0f), v3 = vdupq_n_f32(0.0f);
                i = 0;
                for (; i + 16 <= D; i += 16) {
                    float32x4_t d0 = vsubq_f32(vld1q_f32(hr + i + 0),  vmean);
                    float32x4_t d1 = vsubq_f32(vld1q_f32(hr + i + 4),  vmean);
                    float32x4_t d2 = vsubq_f32(vld1q_f32(hr + i + 8),  vmean);
                    float32x4_t d3 = vsubq_f32(vld1q_f32(hr + i + 12), vmean);
                    v0 = vfmaq_f32(v0, d0, d0); v1 = vfmaq_f32(v1, d1, d1);
                    v2 = vfmaq_f32(v2, d2, d2); v3 = vfmaq_f32(v3, d3, d3);
                }
                float vs = vaddvq_f32(vaddq_f32(vaddq_f32(v0, v1), vaddq_f32(v2, v3)));
                for (; i < D; ++i) { float d = hr[i] - mean; vs += d * d; }
                const float inv_std = 1.0f / std::sqrt(vs / static_cast<float>(D) + eps);
                const float32x4_t vinv = vdupq_n_f32(inv_std);
                i = 0;
                for (; i + 16 <= D; i += 16) {
                    vst1q_f32(yr + i + 0,  vfmaq_f32(vld1q_f32(beta + i + 0),  vmulq_f32(vsubq_f32(vld1q_f32(hr + i + 0),  vmean), vinv), vld1q_f32(gamma + i + 0)));
                    vst1q_f32(yr + i + 4,  vfmaq_f32(vld1q_f32(beta + i + 4),  vmulq_f32(vsubq_f32(vld1q_f32(hr + i + 4),  vmean), vinv), vld1q_f32(gamma + i + 4)));
                    vst1q_f32(yr + i + 8,  vfmaq_f32(vld1q_f32(beta + i + 8),  vmulq_f32(vsubq_f32(vld1q_f32(hr + i + 8),  vmean), vinv), vld1q_f32(gamma + i + 8)));
                    vst1q_f32(yr + i + 12, vfmaq_f32(vld1q_f32(beta + i + 12), vmulq_f32(vsubq_f32(vld1q_f32(hr + i + 12), vmean), vinv), vld1q_f32(gamma + i + 12)));
                }
                for (; i < D; ++i) yr[i] = (hr[i] - mean) * inv_std * gamma[i] + beta[i];
            } else {
                for (; i + 16 <= D; i += 16) {
                    float32x4_t h0 = vaddq_f32(vld1q_f32(hr + i + 0),  vld1q_f32(pr + i + 0));
                    float32x4_t h1 = vaddq_f32(vld1q_f32(hr + i + 4),  vld1q_f32(pr + i + 4));
                    float32x4_t h2 = vaddq_f32(vld1q_f32(hr + i + 8),  vld1q_f32(pr + i + 8));
                    float32x4_t h3 = vaddq_f32(vld1q_f32(hr + i + 12), vld1q_f32(pr + i + 12));
                    vst1q_f32(hr + i + 0,  h0); s0 = vaddq_f32(s0, h0);
                    vst1q_f32(hr + i + 4,  h1); s1 = vaddq_f32(s1, h1);
                    vst1q_f32(hr + i + 8,  h2); s2 = vaddq_f32(s2, h2);
                    vst1q_f32(hr + i + 12, h3); s3 = vaddq_f32(s3, h3);
                }
                float sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
                for (; i < D; ++i) { hr[i] += pr[i]; sum += hr[i]; }
                const float mean = sum / static_cast<float>(D);
                const float32x4_t vmean = vdupq_n_f32(mean);
                float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
                float32x4_t v2 = vdupq_n_f32(0.0f), v3 = vdupq_n_f32(0.0f);
                i = 0;
                for (; i + 16 <= D; i += 16) {
                    float32x4_t d0 = vsubq_f32(vld1q_f32(hr + i + 0),  vmean);
                    float32x4_t d1 = vsubq_f32(vld1q_f32(hr + i + 4),  vmean);
                    float32x4_t d2 = vsubq_f32(vld1q_f32(hr + i + 8),  vmean);
                    float32x4_t d3 = vsubq_f32(vld1q_f32(hr + i + 12), vmean);
                    v0 = vfmaq_f32(v0, d0, d0); v1 = vfmaq_f32(v1, d1, d1);
                    v2 = vfmaq_f32(v2, d2, d2); v3 = vfmaq_f32(v3, d3, d3);
                }
                float vs = vaddvq_f32(vaddq_f32(vaddq_f32(v0, v1), vaddq_f32(v2, v3)));
                for (; i < D; ++i) { float d = hr[i] - mean; vs += d * d; }
                const float inv_std = 1.0f / std::sqrt(vs / static_cast<float>(D) + eps);
                const float32x4_t vinv = vdupq_n_f32(inv_std);
                i = 0;
                for (; i + 16 <= D; i += 16) {
                    vst1q_f32(yr + i + 0,  vmulq_f32(vmulq_f32(vsubq_f32(vld1q_f32(hr + i + 0),  vmean), vinv), vld1q_f32(gamma + i + 0)));
                    vst1q_f32(yr + i + 4,  vmulq_f32(vmulq_f32(vsubq_f32(vld1q_f32(hr + i + 4),  vmean), vinv), vld1q_f32(gamma + i + 4)));
                    vst1q_f32(yr + i + 8,  vmulq_f32(vmulq_f32(vsubq_f32(vld1q_f32(hr + i + 8),  vmean), vinv), vld1q_f32(gamma + i + 8)));
                    vst1q_f32(yr + i + 12, vmulq_f32(vmulq_f32(vsubq_f32(vld1q_f32(hr + i + 12), vmean), vinv), vld1q_f32(gamma + i + 12)));
                }
                for (; i < D; ++i) yr[i] = (hr[i] - mean) * inv_std * gamma[i];
            }
#else
            if (ls) { for (int i = 0; i < D; ++i) hr[i] += ls[i] * pr[i]; }
            else    { for (int i = 0; i < D; ++i) hr[i] += pr[i]; }
            layernorm_rows(hr, 1, D, gamma, beta, eps, yr);
#endif
        }
    };
    if (M <= 8) run_range(0, M);
    else        pool.parallel_for(M, 16, run_range);
}

inline void layerscale_residual_neon(
    float* h, const float* proj, const float* ls, int M, int D, ThreadPool& pool) {
    auto run_range = [=](int m0, int m1) {
        for (int m = m0; m < m1; ++m) {
            float* __restrict hr = h + static_cast<size_t>(m) * D;
            const float* __restrict pr = proj + static_cast<size_t>(m) * D;
            int i = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
            if (ls) {
                for (; i + 16 <= D; i += 16) {
                    vst1q_f32(hr + i + 0,  vfmaq_f32(vld1q_f32(hr + i + 0),  vld1q_f32(ls + i + 0),  vld1q_f32(pr + i + 0)));
                    vst1q_f32(hr + i + 4,  vfmaq_f32(vld1q_f32(hr + i + 4),  vld1q_f32(ls + i + 4),  vld1q_f32(pr + i + 4)));
                    vst1q_f32(hr + i + 8,  vfmaq_f32(vld1q_f32(hr + i + 8),  vld1q_f32(ls + i + 8),  vld1q_f32(pr + i + 8)));
                    vst1q_f32(hr + i + 12, vfmaq_f32(vld1q_f32(hr + i + 12), vld1q_f32(ls + i + 12), vld1q_f32(pr + i + 12)));
                }
            } else {
                for (; i + 16 <= D; i += 16) {
                    vst1q_f32(hr + i + 0,  vaddq_f32(vld1q_f32(hr + i + 0),  vld1q_f32(pr + i + 0)));
                    vst1q_f32(hr + i + 4,  vaddq_f32(vld1q_f32(hr + i + 4),  vld1q_f32(pr + i + 4)));
                    vst1q_f32(hr + i + 8,  vaddq_f32(vld1q_f32(hr + i + 8),  vld1q_f32(pr + i + 8)));
                    vst1q_f32(hr + i + 12, vaddq_f32(vld1q_f32(hr + i + 12), vld1q_f32(pr + i + 12)));
                }
            }
#endif
            if (ls) { for (; i < D; ++i) hr[i] += ls[i] * pr[i]; }
            else    { for (; i < D; ++i) hr[i] += pr[i]; }
        }
    };
    if (M <= 8) run_range(0, M);
    else        pool.parallel_for(M, 16, run_range);
}

// ============================================================================
// 4. Fused NEON RoPE + Head-Pack QKV (q_h[H,N,64], k_h[H,N,64], v_h[H,4,N,16])
// ============================================================================
inline void rope_and_pack_qkv_hd64_neon(
    const float* qkv, int N, int heads,
    const float* rcos, const float* rsin,
    float* q_h, float* k_h, float* v_h, ThreadPool& pool) {
    constexpr int HD = 64;
    constexpr int HALF = 32;
    const int d = heads * HD;
    const size_t head_stride  = static_cast<size_t>(N) * HD;
    const size_t strip_stride = static_cast<size_t>(N) * 16;

    auto run_range = [=](int p0, int p1) {
        for (int p = p0; p < p1; ++p) {
            const float* __restrict row = qkv + static_cast<size_t>(p) * 3 * d;
            const float* __restrict cs  = rcos ? (rcos + static_cast<size_t>(p) * HALF) : nullptr;
            const float* __restrict sn  = rsin ? (rsin + static_cast<size_t>(p) * HALF) : nullptr;

            for (int h = 0; h < heads; ++h) {
                const float* __restrict qs = row + h * HD;
                const float* __restrict ks = row + d + h * HD;
                const float* __restrict vs = row + 2 * d + h * HD;
                float* __restrict qd = q_h + static_cast<size_t>(h) * head_stride + static_cast<size_t>(p) * HD;
                float* __restrict kd = k_h + static_cast<size_t>(h) * head_stride + static_cast<size_t>(p) * HD;
                float* __restrict vh_base = v_h + static_cast<size_t>(h) * head_stride;

#if defined(__aarch64__) || defined(_M_ARM64)
                if (cs) {
                    for (int i = 0; i < HALF; i += 4) {
                        float32x4_t c  = vld1q_f32(cs + i);
                        float32x4_t s  = vld1q_f32(sn + i);
                        float32x4_t q0 = vld1q_f32(qs + i);
                        float32x4_t q1 = vld1q_f32(qs + i + HALF);
                        vst1q_f32(qd + i,        vfmsq_f32(vmulq_f32(q0, c), q1, s));
                        vst1q_f32(qd + i + HALF, vfmaq_f32(vmulq_f32(q1, c), q0, s));
                        float32x4_t k0 = vld1q_f32(ks + i);
                        float32x4_t k1 = vld1q_f32(ks + i + HALF);
                        vst1q_f32(kd + i,        vfmsq_f32(vmulq_f32(k0, c), k1, s));
                        vst1q_f32(kd + i + HALF, vfmaq_f32(vmulq_f32(k1, c), k0, s));
                    }
                } else {
                    for (int i = 0; i < HD; i += 16) {
                        vst1q_f32(qd + i + 0,  vld1q_f32(qs + i + 0));
                        vst1q_f32(qd + i + 4,  vld1q_f32(qs + i + 4));
                        vst1q_f32(qd + i + 8,  vld1q_f32(qs + i + 8));
                        vst1q_f32(qd + i + 12, vld1q_f32(qs + i + 12));
                        vst1q_f32(kd + i + 0,  vld1q_f32(ks + i + 0));
                        vst1q_f32(kd + i + 4,  vld1q_f32(ks + i + 4));
                        vst1q_f32(kd + i + 8,  vld1q_f32(ks + i + 8));
                        vst1q_f32(kd + i + 12, vld1q_f32(ks + i + 12));
                    }
                }
                for (int st = 0; st < 4; ++st) {
                    const float* vp = vs + st * 16;
                    float* vd = vh_base + static_cast<size_t>(st) * strip_stride + static_cast<size_t>(p) * 16;
                    vst1q_f32(vd + 0,  vld1q_f32(vp + 0));
                    vst1q_f32(vd + 4,  vld1q_f32(vp + 4));
                    vst1q_f32(vd + 8,  vld1q_f32(vp + 8));
                    vst1q_f32(vd + 12, vld1q_f32(vp + 12));
                }
#else
                if (cs) {
                    for (int i = 0; i < HALF; ++i) {
                        float c = cs[i], s = sn[i];
                        qd[i] = qs[i]*c - qs[i+HALF]*s; qd[i+HALF] = qs[i+HALF]*c + qs[i]*s;
                        kd[i] = ks[i]*c - ks[i+HALF]*s; kd[i+HALF] = ks[i+HALF]*c + ks[i]*s;
                    }
                } else {
                    std::memcpy(qd, qs, sizeof(float) * HD);
                    std::memcpy(kd, ks, sizeof(float) * HD);
                }
                for (int st = 0; st < 4; ++st) {
                    std::memcpy(vh_base + static_cast<size_t>(st) * strip_stride + static_cast<size_t>(p) * 16,
                                vs + st * 16, sizeof(float) * 16);
                }
#endif
            }
        }
    };
    if (N <= 8) run_range(0, N);
    else        pool.parallel_for(N, 16, run_range);
}

// ============================================================================
// 5. Vectorized L1-Resident NEON Multi-Head Attention (head_dim == 64)
//    Supports q_rows < N for exact DINOv2 Layer 11 [CLS]-only fast-path!
// ============================================================================
inline void mha_hd64_neon(
    const float* q_h, const float* k_h, const float* v_h,
    float* attn_out,
    int N, int q_rows, int heads, float attn_scale,
    bool is_global, int local_half_win, ThreadPool& pool) {
    constexpr int HD = 64;
    constexpr int QT = 16;
    constexpr int MAX_N_STACK = 516;
    const int d = heads * HD;
    const size_t head_stride  = static_cast<size_t>(N) * HD;
    const size_t strip_stride = static_cast<size_t>(N) * 16;
    const int num_qt = (q_rows + QT - 1) / QT;
    const int total_tasks = heads * num_qt;

    pool.parallel_for(total_tasks, 1, [=](int t_start, int t_end) {
        alignas(16) float scores[4][MAX_N_STACK];
        alignas(16) float w_pack[MAX_N_STACK][4];

        for (int task = t_start; task < t_end; ++task) {
            const int h  = task / num_qt;
            const int qt = task % num_qt;
            const int i_begin = qt * QT;
            const int i_end   = std::min(q_rows, i_begin + QT);
            const int q_off   = h * HD;

            const float* __restrict q_head = q_h + static_cast<size_t>(h) * head_stride;
            const float* __restrict k_head = k_h + static_cast<size_t>(h) * head_stride;
            const float* __restrict v_head = v_h + static_cast<size_t>(h) * head_stride;

            int i = i_begin;
#if defined(__aarch64__) || defined(_M_ARM64)
            const float32x4_t vscale = vdupq_n_f32(attn_scale);

            for (; i + 4 <= i_end; i += 4) {
                const int j0_r[4] = {
                    is_global ? 0 : std::max(0, (i + 0) - local_half_win),
                    is_global ? 0 : std::max(0, (i + 1) - local_half_win),
                    is_global ? 0 : std::max(0, (i + 2) - local_half_win),
                    is_global ? 0 : std::max(0, (i + 3) - local_half_win)
                };
                const int j1_r[4] = {
                    is_global ? N : std::min(N, (i + 0) + local_half_win + 1),
                    is_global ? N : std::min(N, (i + 1) + local_half_win + 1),
                    is_global ? N : std::min(N, (i + 2) + local_half_win + 1),
                    is_global ? N : std::min(N, (i + 3) + local_half_win + 1)
                };
                const int j0_min = j0_r[0];
                const int j1_max = j1_r[3];
                const int j_len  = j1_max - j0_min;

                const float* q0 = q_head + static_cast<size_t>(i + 0) * HD;
                const float* q1 = q_head + static_cast<size_t>(i + 1) * HD;
                const float* q2 = q_head + static_cast<size_t>(i + 2) * HD;
                const float* q3 = q_head + static_cast<size_t>(i + 3) * HD;

                int j = j0_min;
                for (; j + 4 <= j1_max; j += 4) {
                    const float* k0 = k_head + static_cast<size_t>(j + 0) * HD;
                    const float* k1 = k_head + static_cast<size_t>(j + 1) * HD;
                    const float* k2 = k_head + static_cast<size_t>(j + 2) * HD;
                    const float* k3 = k_head + static_cast<size_t>(j + 3) * HD;

                    float32x4_t a00 = vdupq_n_f32(0.0f), a01 = vdupq_n_f32(0.0f), a02 = vdupq_n_f32(0.0f), a03 = vdupq_n_f32(0.0f);
                    float32x4_t a10 = vdupq_n_f32(0.0f), a11 = vdupq_n_f32(0.0f), a12 = vdupq_n_f32(0.0f), a13 = vdupq_n_f32(0.0f);
                    float32x4_t a20 = vdupq_n_f32(0.0f), a21 = vdupq_n_f32(0.0f), a22 = vdupq_n_f32(0.0f), a23 = vdupq_n_f32(0.0f);
                    float32x4_t a30 = vdupq_n_f32(0.0f), a31 = vdupq_n_f32(0.0f), a32 = vdupq_n_f32(0.0f), a33 = vdupq_n_f32(0.0f);

                    for (int k = 0; k < HD; k += 4) {
                        float32x4_t qv0 = vld1q_f32(q0 + k);
                        float32x4_t qv1 = vld1q_f32(q1 + k);
                        float32x4_t qv2 = vld1q_f32(q2 + k);
                        float32x4_t qv3 = vld1q_f32(q3 + k);

                        float32x4_t kv0 = vld1q_f32(k0 + k);
                        a00 = vfmaq_f32(a00, qv0, kv0); a10 = vfmaq_f32(a10, qv1, kv0);
                        a20 = vfmaq_f32(a20, qv2, kv0); a30 = vfmaq_f32(a30, qv3, kv0);

                        float32x4_t kv1 = vld1q_f32(k1 + k);
                        a01 = vfmaq_f32(a01, qv0, kv1); a11 = vfmaq_f32(a11, qv1, kv1);
                        a21 = vfmaq_f32(a21, qv2, kv1); a31 = vfmaq_f32(a31, qv3, kv1);

                        float32x4_t kv2 = vld1q_f32(k2 + k);
                        a02 = vfmaq_f32(a02, qv0, kv2); a12 = vfmaq_f32(a12, qv1, kv2);
                        a22 = vfmaq_f32(a22, qv2, kv2); a32 = vfmaq_f32(a32, qv3, kv2);

                        float32x4_t kv3 = vld1q_f32(k3 + k);
                        a03 = vfmaq_f32(a03, qv0, kv3); a13 = vfmaq_f32(a13, qv1, kv3);
                        a23 = vfmaq_f32(a23, qv2, kv3); a33 = vfmaq_f32(a33, qv3, kv3);
                    }

                    const int jj = j - j0_min;
                    vst1q_f32(&scores[0][jj], vmulq_f32(vpaddq_f32(vpaddq_f32(a00, a01), vpaddq_f32(a02, a03)), vscale));
                    vst1q_f32(&scores[1][jj], vmulq_f32(vpaddq_f32(vpaddq_f32(a10, a11), vpaddq_f32(a12, a13)), vscale));
                    vst1q_f32(&scores[2][jj], vmulq_f32(vpaddq_f32(vpaddq_f32(a20, a21), vpaddq_f32(a22, a23)), vscale));
                    vst1q_f32(&scores[3][jj], vmulq_f32(vpaddq_f32(vpaddq_f32(a30, a31), vpaddq_f32(a32, a33)), vscale));
                }
                for (; j < j1_max; ++j) {
                    const float* kj = k_head + static_cast<size_t>(j) * HD;
                    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
                    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
                    for (int k = 0; k < HD; k += 4) {
                        float32x4_t kv = vld1q_f32(kj + k);
                        s0 = vfmaq_f32(s0, vld1q_f32(q0 + k), kv);
                        s1 = vfmaq_f32(s1, vld1q_f32(q1 + k), kv);
                        s2 = vfmaq_f32(s2, vld1q_f32(q2 + k), kv);
                        s3 = vfmaq_f32(s3, vld1q_f32(q3 + k), kv);
                    }
                    const int jj = j - j0_min;
                    scores[0][jj] = vaddvq_f32(s0) * attn_scale;
                    scores[1][jj] = vaddvq_f32(s1) * attn_scale;
                    scores[2][jj] = vaddvq_f32(s2) * attn_scale;
                    scores[3][jj] = vaddvq_f32(s3) * attn_scale;
                }

                if (!is_global) {
                    for (int r = 0; r < 4; ++r) {
                        for (int jj = 0; jj < j0_r[r] - j0_min; ++jj) scores[r][jj] = -1e30f;
                        for (int jj = j1_r[r] - j0_min; jj < j_len; ++jj) scores[r][jj] = -1e30f;
                    }
                }

                float inv_sums[4];
                for (int r = 0; r < 4; ++r) {
                    float* sr = scores[r];
                    float32x4_t vmax = vdupq_n_f32(-1e30f);
                    int jj = 0;
                    for (; jj + 4 <= j_len; jj += 4) vmax = vmaxq_f32(vmax, vld1q_f32(sr + jj));
                    float max_s = vmaxvq_f32(vmax);
                    for (; jj < j_len; ++jj) if (sr[jj] > max_s) max_s = sr[jj];

                    float32x4_t vms = vdupq_n_f32(max_s);
                    float32x4_t vsum = vdupq_n_f32(0.0f);
                    jj = 0;
                    for (; jj + 4 <= j_len; jj += 4) {
                        float32x4_t e = vexpq_f32_nonpos(vsubq_f32(vld1q_f32(sr + jj), vms));
                        vst1q_f32(sr + jj, e);
                        vsum = vaddq_f32(vsum, e);
                    }
                    float sum_e = vaddvq_f32(vsum);
                    for (; jj < j_len; ++jj) {
                        float e = std::exp(sr[jj] - max_s);
                        sr[jj] = e;
                        sum_e += e;
                    }
                    if (!is_global) {
                        for (int m = 0; m < j0_r[r] - j0_min; ++m) sr[m] = 0.0f;
                        for (int m = j1_r[r] - j0_min; m < j_len; ++m) sr[m] = 0.0f;
                    }
                    inv_sums[r] = 1.0f / sum_e;
                }

                const float32x4_t vi0 = vdupq_n_f32(inv_sums[0]);
                const float32x4_t vi1 = vdupq_n_f32(inv_sums[1]);
                const float32x4_t vi2 = vdupq_n_f32(inv_sums[2]);
                const float32x4_t vi3 = vdupq_n_f32(inv_sums[3]);
                int jj = 0;
                for (; jj + 4 <= j_len; jj += 4) {
                    float32x4_t r0 = vmulq_f32(vld1q_f32(&scores[0][jj]), vi0);
                    float32x4_t r1 = vmulq_f32(vld1q_f32(&scores[1][jj]), vi1);
                    float32x4_t r2 = vmulq_f32(vld1q_f32(&scores[2][jj]), vi2);
                    float32x4_t r3 = vmulq_f32(vld1q_f32(&scores[3][jj]), vi3);
                    float32x4_t t0 = vtrn1q_f32(r0, r1), t1 = vtrn2q_f32(r0, r1);
                    float32x4_t t2 = vtrn1q_f32(r2, r3), t3 = vtrn2q_f32(r2, r3);
                    vst1q_f32(w_pack[jj + 0], vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2))));
                    vst1q_f32(w_pack[jj + 1], vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3))));
                    vst1q_f32(w_pack[jj + 2], vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2))));
                    vst1q_f32(w_pack[jj + 3], vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3))));
                }
                for (; jj < j_len; ++jj) {
                    w_pack[jj][0] = scores[0][jj] * inv_sums[0];
                    w_pack[jj][1] = scores[1][jj] * inv_sums[1];
                    w_pack[jj][2] = scores[2][jj] * inv_sums[2];
                    w_pack[jj][3] = scores[3][jj] * inv_sums[3];
                }

                for (int st = 0; st < 4; ++st) {
                    const float* vs = v_head + static_cast<size_t>(st) * strip_stride + static_cast<size_t>(j0_min) * 16;
                    float32x4_t o00 = vdupq_n_f32(0.0f), o01 = vdupq_n_f32(0.0f), o02 = vdupq_n_f32(0.0f), o03 = vdupq_n_f32(0.0f);
                    float32x4_t o10 = vdupq_n_f32(0.0f), o11 = vdupq_n_f32(0.0f), o12 = vdupq_n_f32(0.0f), o13 = vdupq_n_f32(0.0f);
                    float32x4_t o20 = vdupq_n_f32(0.0f), o21 = vdupq_n_f32(0.0f), o22 = vdupq_n_f32(0.0f), o23 = vdupq_n_f32(0.0f);
                    float32x4_t o30 = vdupq_n_f32(0.0f), o31 = vdupq_n_f32(0.0f), o32 = vdupq_n_f32(0.0f), o33 = vdupq_n_f32(0.0f);

                    for (int t = 0; t < j_len; ++t) {
                        float32x4_t wv = vld1q_f32(w_pack[t]);
                        const float* vj = vs + static_cast<size_t>(t) * 16;
                        float32x4_t v0 = vld1q_f32(vj + 0);
                        float32x4_t v1 = vld1q_f32(vj + 4);
                        float32x4_t v2 = vld1q_f32(vj + 8);
                        float32x4_t v3 = vld1q_f32(vj + 12);

                        o00 = vfmaq_laneq_f32(o00, v0, wv, 0); o01 = vfmaq_laneq_f32(o01, v1, wv, 0);
                        o02 = vfmaq_laneq_f32(o02, v2, wv, 0); o03 = vfmaq_laneq_f32(o03, v3, wv, 0);

                        o10 = vfmaq_laneq_f32(o10, v0, wv, 1); o11 = vfmaq_laneq_f32(o11, v1, wv, 1);
                        o12 = vfmaq_laneq_f32(o12, v2, wv, 1); o13 = vfmaq_laneq_f32(o13, v3, wv, 1);

                        o20 = vfmaq_laneq_f32(o20, v0, wv, 2); o21 = vfmaq_laneq_f32(o21, v1, wv, 2);
                        o22 = vfmaq_laneq_f32(o22, v2, wv, 2); o23 = vfmaq_laneq_f32(o23, v3, wv, 2);

                        o30 = vfmaq_laneq_f32(o30, v0, wv, 3); o31 = vfmaq_laneq_f32(o31, v1, wv, 3);
                        o32 = vfmaq_laneq_f32(o32, v2, wv, 3); o33 = vfmaq_laneq_f32(o33, v3, wv, 3);
                    }

                    float* d0 = attn_out + static_cast<size_t>(i + 0) * d + q_off + st * 16;
                    float* d1 = attn_out + static_cast<size_t>(i + 1) * d + q_off + st * 16;
                    float* d2 = attn_out + static_cast<size_t>(i + 2) * d + q_off + st * 16;
                    float* d3 = attn_out + static_cast<size_t>(i + 3) * d + q_off + st * 16;
                    vst1q_f32(d0 + 0, o00); vst1q_f32(d0 + 4, o01); vst1q_f32(d0 + 8, o02); vst1q_f32(d0 + 12, o03);
                    vst1q_f32(d1 + 0, o10); vst1q_f32(d1 + 4, o11); vst1q_f32(d1 + 8, o12); vst1q_f32(d1 + 12, o13);
                    vst1q_f32(d2 + 0, o20); vst1q_f32(d2 + 4, o21); vst1q_f32(d2 + 8, o22); vst1q_f32(d2 + 12, o23);
                    vst1q_f32(d3 + 0, o30); vst1q_f32(d3 + 4, o31); vst1q_f32(d3 + 8, o32); vst1q_f32(d3 + 12, o33);
                }
            }
#endif
            for (; i < i_end; ++i) {
                const int j0 = is_global ? 0 : std::max(0, i - local_half_win);
                const int j1 = is_global ? N : std::min(N, i + local_half_win + 1);
                const int j_len = j1 - j0;
                const float* qi = q_head + static_cast<size_t>(i) * HD;
                float* sr = scores[0];
#if defined(__aarch64__) || defined(_M_ARM64)
                int j = j0;
                for (; j + 4 <= j1; j += 4) {
                    const float* k0 = k_head + static_cast<size_t>(j + 0) * HD;
                    const float* k1 = k_head + static_cast<size_t>(j + 1) * HD;
                    const float* k2 = k_head + static_cast<size_t>(j + 2) * HD;
                    const float* k3 = k_head + static_cast<size_t>(j + 3) * HD;
                    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                    for (int k = 0; k < HD; k += 4) {
                        float32x4_t qv = vld1q_f32(qi + k);
                        a0 = vfmaq_f32(a0, qv, vld1q_f32(k0 + k));
                        a1 = vfmaq_f32(a1, qv, vld1q_f32(k1 + k));
                        a2 = vfmaq_f32(a2, qv, vld1q_f32(k2 + k));
                        a3 = vfmaq_f32(a3, qv, vld1q_f32(k3 + k));
                    }
                    vst1q_f32(sr + (j - j0), vmulq_f32(vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3)), vscale));
                }
                for (; j < j1; ++j) sr[j - j0] = dot_f32_f32(qi, k_head + static_cast<size_t>(j) * HD, HD) * attn_scale;

                float32x4_t vmax = vdupq_n_f32(-1e30f);
                int jj = 0;
                for (; jj + 4 <= j_len; jj += 4) vmax = vmaxq_f32(vmax, vld1q_f32(sr + jj));
                float max_s = vmaxvq_f32(vmax);
                for (; jj < j_len; ++jj) if (sr[jj] > max_s) max_s = sr[jj];

                float32x4_t vms = vdupq_n_f32(max_s), vsum = vdupq_n_f32(0.0f);
                jj = 0;
                for (; jj + 4 <= j_len; jj += 4) {
                    float32x4_t e = vexpq_f32_nonpos(vsubq_f32(vld1q_f32(sr + jj), vms));
                    vst1q_f32(sr + jj, e);
                    vsum = vaddq_f32(vsum, e);
                }
                float sum_e = vaddvq_f32(vsum);
                for (; jj < j_len; ++jj) { float e = std::exp(sr[jj] - max_s); sr[jj] = e; sum_e += e; }
                float inv_s = 1.0f / sum_e;
                float32x4_t vinv = vdupq_n_f32(inv_s);
                jj = 0;
                for (; jj + 4 <= j_len; jj += 4) vst1q_f32(sr + jj, vmulq_f32(vld1q_f32(sr + jj), vinv));
                for (; jj < j_len; ++jj) sr[jj] *= inv_s;

                for (int st = 0; st < 4; ++st) {
                    const float* vs = v_head + static_cast<size_t>(st) * strip_stride + static_cast<size_t>(j0) * 16;
                    float32x4_t o0 = vdupq_n_f32(0.0f), o1 = vdupq_n_f32(0.0f);
                    float32x4_t o2 = vdupq_n_f32(0.0f), o3 = vdupq_n_f32(0.0f);
                    for (int t = 0; t < j_len; ++t) {
                        float32x4_t wv = vdupq_n_f32(sr[t]);
                        const float* vj = vs + static_cast<size_t>(t) * 16;
                        o0 = vfmaq_f32(o0, wv, vld1q_f32(vj + 0));
                        o1 = vfmaq_f32(o1, wv, vld1q_f32(vj + 4));
                        o2 = vfmaq_f32(o2, wv, vld1q_f32(vj + 8));
                        o3 = vfmaq_f32(o3, wv, vld1q_f32(vj + 12));
                    }
                    float* dst = attn_out + static_cast<size_t>(i) * d + q_off + st * 16;
                    vst1q_f32(dst + 0, o0); vst1q_f32(dst + 4, o1);
                    vst1q_f32(dst + 8, o2); vst1q_f32(dst + 12, o3);
                }
#else
                float max_s = -1e30f;
                for (int j = j0; j < j1; ++j) {
                    float s = dot_f32_f32(qi, k_head + static_cast<size_t>(j) * HD, HD) * attn_scale;
                    sr[j - j0] = s; if (s > max_s) max_s = s;
                }
                float sum_e = 0.0f;
                for (int t = 0; t < j_len; ++t) { sr[t] = std::exp(sr[t] - max_s); sum_e += sr[t]; }
                float inv_s = 1.0f / sum_e;
                float* dst = attn_out + static_cast<size_t>(i) * d + q_off;
                std::memset(dst, 0, sizeof(float) * HD);
                for (int st = 0; st < 4; ++st) {
                    const float* vs = v_head + static_cast<size_t>(st) * strip_stride + static_cast<size_t>(j0) * 16;
                    for (int t = 0; t < j_len; ++t) {
                        float w = sr[t] * inv_s;
                        const float* vj = vs + static_cast<size_t>(t) * 16;
                        for (int c = 0; c < 16; ++c) dst[st * 16 + c] += w * vj[c];
                    }
                }
#endif
            }
        }
    });
}

} // namespace bayan
