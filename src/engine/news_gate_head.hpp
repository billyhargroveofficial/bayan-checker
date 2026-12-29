#pragma once

#include "byan_format.hpp"
#include "gemm_kernels.hpp"
#include "../common/types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace bayan {

// Zero-allocation C++20 implementation of NewsGateHead (111,826 FP32 params, 0.428 MiB, ~0.05 ms on SD860).
// Temperature scaling T_news is baked into n.out.weight / n.out.bias during .byan export.
class NewsGateHead {
public:
    struct Input {
        const float* e_t   = nullptr; // [384] or nullptr
        const float* e_ocr = nullptr; // [384] or nullptr
        const float* e_v   = nullptr; // [384] or nullptr
        float has_t   = 0.0f;
        float has_ocr = 0.0f;
        float has_v   = 0.0f;
        float meta[NEWS_META_DIM] = {0.0f};
    };

    struct Output {
        float news_logit = 0.0f;
        float p_news     = 1.0f;
        std::array<float, NEWS_AUX_CLASSES> aux_logits{};
        std::array<float, NEWS_AUX_CLASSES> aux_probs{};
        NewsAuxClass aux_cls = NewsAuxClass::NewsText;
        std::array<float, 3> gate_weights{};
    };

    // Returns true on valid v3 init AND on v1/v2 .byan (with enabled_ = false for 100% compatibility).
    bool init(const ByanFile& f) {
        enabled_ = false;
        if (!f.has("n.out.weight")) {
            return true;
        }
        const auto& hdr = f.header();
        if (hdr.news_meta_dim != 0 && hdr.news_meta_dim != NEWS_META_DIM) return false;
        if (hdr.news_aux_classes != 0 && hdr.news_aux_classes != NEWS_AUX_CLASSES) return false;

        auto bind_2d = [&](const char* name, uint32_t d0, uint32_t d1, const float*& dst) -> bool {
            if (!f.has(name)) return false;
            const auto& tv = f.get(name);
            if (tv.dtype != DTYPE_FP32 || tv.d0 != d0 || tv.d1 != d1) return false;
            dst = tv.f32();
            return true;
        };
        auto bind_1d = [&](const char* name, uint32_t d0, const float*& dst) -> bool {
            if (!f.has(name)) return false;
            const auto& tv = f.get(name);
            if (tv.dtype != DTYPE_FP32 || tv.d0 != d0) return false;
            dst = tv.f32();
            return true;
        };

        if (!bind_2d("n.proj_t.weight",    NEWS_PROJ_DIM, EMB_DIM, proj_t_w_))    return false;
        if (!bind_1d("n.proj_t.bias",      NEWS_PROJ_DIM,          proj_t_b_))    return false;
        if (!bind_1d("n.proj_t_ln.weight", NEWS_PROJ_DIM,          proj_t_ln_w_)) return false;
        if (!bind_1d("n.proj_t_ln.bias",   NEWS_PROJ_DIM,          proj_t_ln_b_)) return false;

        if (!bind_2d("n.proj_ocr.weight",    NEWS_PROJ_DIM, EMB_DIM, proj_ocr_w_))    return false;
        if (!bind_1d("n.proj_ocr.bias",      NEWS_PROJ_DIM,          proj_ocr_b_))    return false;
        if (!bind_1d("n.proj_ocr_ln.weight", NEWS_PROJ_DIM,          proj_ocr_ln_w_)) return false;
        if (!bind_1d("n.proj_ocr_ln.bias",   NEWS_PROJ_DIM,          proj_ocr_ln_b_)) return false;

        if (!bind_2d("n.proj_v.weight",    NEWS_PROJ_DIM, EMB_DIM, proj_v_w_))    return false;
        if (!bind_1d("n.proj_v.bias",      NEWS_PROJ_DIM,          proj_v_b_))    return false;
        if (!bind_1d("n.proj_v_ln.weight", NEWS_PROJ_DIM,          proj_v_ln_w_)) return false;
        if (!bind_1d("n.proj_v_ln.bias",   NEWS_PROJ_DIM,          proj_v_ln_b_)) return false;

        if (!bind_2d("n.gate.weight", 3, NEWS_IN_DIM, gate_w_)) return false;
        if (!bind_1d("n.gate.bias",   3,              gate_b_)) return false;

        if (!bind_2d("n.fc1.weight", NEWS_H1_DIM, NEWS_IN_DIM, fc1_w_)) return false;
        if (!bind_1d("n.fc1.bias",   NEWS_H1_DIM,              fc1_b_)) return false;
        if (!bind_1d("n.ln1.weight", NEWS_H1_DIM,              ln1_w_)) return false;
        if (!bind_1d("n.ln1.bias",   NEWS_H1_DIM,              ln1_b_)) return false;

        if (!bind_2d("n.fc2.weight", NEWS_H2_DIM, NEWS_H1_DIM, fc2_w_)) return false;
        if (!bind_1d("n.fc2.bias",   NEWS_H2_DIM,              fc2_b_)) return false;
        if (!bind_1d("n.ln2.weight", NEWS_H2_DIM,              ln2_w_)) return false;
        if (!bind_1d("n.ln2.bias",   NEWS_H2_DIM,              ln2_b_)) return false;

        if (!bind_2d("n.out.weight", 1,                NEWS_H2_DIM, out_w_)) return false;
        if (!bind_1d("n.out.bias",   1,                             out_b_)) return false;
        if (!bind_2d("n.aux.weight", NEWS_AUX_CLASSES, NEWS_H2_DIM, aux_w_)) return false;
        if (!bind_1d("n.aux.bias",   NEWS_AUX_CLASSES,              aux_b_)) return false;

        tau_news_ = (hdr.tau_news > 0.0f && hdr.tau_news < 1.0f) ? hdr.tau_news : 0.50f;
        tau_news_floor_ = (hdr.tau_news_floor > 0.0f && hdr.tau_news_floor < tau_news_)
                              ? hdr.tau_news_floor : 0.15f;
        enabled_ = true;
        return true;
    }

    bool  is_enabled()     const { return enabled_; }
    float tau_news()       const { return tau_news_; }
    float tau_news_floor() const { return tau_news_floor_; }

    void forward(const Input& in, Output& out) const {
        if (!enabled_) {
            out = Output{};
            out.p_news = 1.0f;
            return;
        }

        auto linear_1d = [](const float* x, int in_d, const float* w, const float* b, float* y, int out_d) {
            for (int o = 0; o < out_d; ++o) {
                y[o] = dot_f32_f32(x, w + static_cast<size_t>(o) * in_d, in_d) + b[o];
            }
        };

        alignas(16) float z_t[NEWS_PROJ_DIM]   = {0.0f};
        alignas(16) float z_ocr[NEWS_PROJ_DIM] = {0.0f};
        alignas(16) float z_v[NEWS_PROJ_DIM]   = {0.0f};

        const float ht = (in.has_t   > 0.5f && in.e_t   != nullptr) ? 1.0f : 0.0f;
        const float ho = (in.has_ocr > 0.5f && in.e_ocr != nullptr) ? 1.0f : 0.0f;
        const float hv = (in.has_v   > 0.5f && in.e_v   != nullptr) ? 1.0f : 0.0f;

        if (ht > 0.5f) {
            linear_1d(in.e_t, EMB_DIM, proj_t_w_, proj_t_b_, z_t, NEWS_PROJ_DIM);
            layernorm_rows(z_t, 1, NEWS_PROJ_DIM, proj_t_ln_w_, proj_t_ln_b_, 1e-5f, z_t);
        }
        if (ho > 0.5f) {
            linear_1d(in.e_ocr, EMB_DIM, proj_ocr_w_, proj_ocr_b_, z_ocr, NEWS_PROJ_DIM);
            layernorm_rows(z_ocr, 1, NEWS_PROJ_DIM, proj_ocr_ln_w_, proj_ocr_ln_b_, 1e-5f, z_ocr);
        }
        if (hv > 0.5f) {
            linear_1d(in.e_v, EMB_DIM, proj_v_w_, proj_v_b_, z_v, NEWS_PROJ_DIM);
            layernorm_rows(z_v, 1, NEWS_PROJ_DIM, proj_v_ln_w_, proj_v_ln_b_, 1e-5f, z_v);
        }

        alignas(16) float u_raw[NEWS_IN_DIM];
        std::memcpy(u_raw + 0 * NEWS_PROJ_DIM, z_t,   sizeof(float) * NEWS_PROJ_DIM);
        std::memcpy(u_raw + 1 * NEWS_PROJ_DIM, z_ocr, sizeof(float) * NEWS_PROJ_DIM);
        std::memcpy(u_raw + 2 * NEWS_PROJ_DIM, z_v,   sizeof(float) * NEWS_PROJ_DIM);
        std::memcpy(u_raw + 3 * NEWS_PROJ_DIM, in.meta, sizeof(float) * NEWS_META_DIM);

        const float mask[3] = {ht, ho, hv};
        const float present_sum = ht + ho + hv;
        float w_norm[3] = {0.0f, 0.0f, 0.0f};

        if (present_sum > 0.5f) {
            float g_logits[3];
            linear_1d(u_raw, NEWS_IN_DIM, gate_w_, gate_b_, g_logits, 3);
            for (int m = 0; m < 3; ++m) {
                g_logits[m] += (1.0f - mask[m]) * (-1e9f);
            }
            float max_g = std::max({g_logits[0], g_logits[1], g_logits[2]});
            float alpha[3];
            float sum_e = 0.0f;
            for (int m = 0; m < 3; ++m) {
                alpha[m] = (mask[m] > 0.5f) ? std::exp(g_logits[m] - max_g) : 0.0f;
                sum_e += alpha[m];
            }
            float inv_e = 1.0f / std::max(sum_e, 1e-9f);
            float sq_sum = 0.0f;
            for (int m = 0; m < 3; ++m) {
                alpha[m] *= inv_e;
                sq_sum += alpha[m] * alpha[m];
            }
            float inv_l2 = 1.0f / std::sqrt(sq_sum + 1e-12f);
            for (int m = 0; m < 3; ++m) {
                w_norm[m] = alpha[m] * inv_l2;
            }
        }
        out.gate_weights = {w_norm[0], w_norm[1], w_norm[2]};

        alignas(16) float x[NEWS_IN_DIM];
        for (int i = 0; i < NEWS_PROJ_DIM; ++i) x[0 * NEWS_PROJ_DIM + i] = w_norm[0] * z_t[i];
        for (int i = 0; i < NEWS_PROJ_DIM; ++i) x[1 * NEWS_PROJ_DIM + i] = w_norm[1] * z_ocr[i];
        for (int i = 0; i < NEWS_PROJ_DIM; ++i) x[2 * NEWS_PROJ_DIM + i] = w_norm[2] * z_v[i];
        std::memcpy(x + 3 * NEWS_PROJ_DIM, in.meta, sizeof(float) * NEWS_META_DIM);

        alignas(16) float h1[NEWS_H1_DIM];
        linear_1d(x, NEWS_IN_DIM, fc1_w_, fc1_b_, h1, NEWS_H1_DIM);
        layernorm_rows(h1, 1, NEWS_H1_DIM, ln1_w_, ln1_b_, 1e-5f, h1);
        for (int i = 0; i < NEWS_H1_DIM; ++i) h1[i] = gelu_exact(h1[i]);

        alignas(16) float h2[NEWS_H2_DIM];
        linear_1d(h1, NEWS_H1_DIM, fc2_w_, fc2_b_, h2, NEWS_H2_DIM);
        layernorm_rows(h2, 1, NEWS_H2_DIM, ln2_w_, ln2_b_, 1e-5f, h2);
        for (int i = 0; i < NEWS_H2_DIM; ++i) h2[i] = gelu_exact(h2[i]);

        out.news_logit = dot_f32_f32(h2, out_w_, NEWS_H2_DIM) + out_b_[0];
        out.p_news = 1.0f / (1.0f + std::exp(-std::clamp(out.news_logit, -30.0f, 30.0f)));

        linear_1d(h2, NEWS_H2_DIM, aux_w_, aux_b_, out.aux_logits.data(), NEWS_AUX_CLASSES);
        float max_l = out.aux_logits[0];
        int best_c = 0;
        for (int c = 1; c < NEWS_AUX_CLASSES; ++c) {
            if (out.aux_logits[c] > max_l) { max_l = out.aux_logits[c]; best_c = c; }
        }
        float sum_aux = 0.0f;
        for (int c = 0; c < NEWS_AUX_CLASSES; ++c) {
            out.aux_probs[c] = std::exp(out.aux_logits[c] - max_l);
            sum_aux += out.aux_probs[c];
        }
        for (int c = 0; c < NEWS_AUX_CLASSES; ++c) out.aux_probs[c] /= sum_aux;
        out.aux_cls = static_cast<NewsAuxClass>(best_c);
    }

private:
    bool  enabled_        = false;
    float tau_news_       = 0.50f;
    float tau_news_floor_ = 0.15f;

    const float *proj_t_w_    = nullptr, *proj_t_b_    = nullptr;
    const float *proj_t_ln_w_ = nullptr, *proj_t_ln_b_ = nullptr;
    const float *proj_ocr_w_  = nullptr, *proj_ocr_b_  = nullptr;
    const float *proj_ocr_ln_w_=nullptr, *proj_ocr_ln_b_=nullptr;
    const float *proj_v_w_    = nullptr, *proj_v_b_    = nullptr;
    const float *proj_v_ln_w_ = nullptr, *proj_v_ln_b_ = nullptr;
    const float *gate_w_      = nullptr, *gate_b_      = nullptr;
    const float *fc1_w_       = nullptr, *fc1_b_       = nullptr;
    const float *ln1_w_       = nullptr, *ln1_b_       = nullptr;
    const float *fc2_w_       = nullptr, *fc2_b_       = nullptr;
    const float *ln2_w_       = nullptr, *ln2_b_       = nullptr;
    const float *out_w_       = nullptr, *out_b_       = nullptr;
    const float *aux_w_       = nullptr, *aux_b_       = nullptr;
};

} // namespace bayan
