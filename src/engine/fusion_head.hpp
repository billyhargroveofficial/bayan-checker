#pragma once

#include "byan_format.hpp"
#include "gemm_kernels.hpp"
#include "../common/types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace bayan {

// Exact C++20 implementation of BayanFusionHead (136K params, FP32, < 0.1 ms).
// Temperature scaling is already baked into final_out weights during export.
class FusionHead {
public:
    bool init(const ByanFile& f) {
        proj_t_w_ = f.get("h.proj_t.weight").f32();
        proj_t_b_ = f.get("h.proj_t.bias").f32();
        proj_v_w_ = f.get("h.proj_v.weight").f32();
        proj_v_b_ = f.get("h.proj_v.bias").f32();
        cand_fc1_w_ = f.get("h.cand_fc1.weight").f32();
        cand_fc1_b_ = f.get("h.cand_fc1.bias").f32();
        cand_ln_w_ = f.get("h.cand_ln.weight").f32();
        cand_ln_b_ = f.get("h.cand_ln.bias").f32();
        cand_fc2_w_ = f.get("h.cand_fc2.weight").f32();
        cand_fc2_b_ = f.get("h.cand_fc2.bias").f32();
        att_w_ = f.get("h.att_w.weight").f32();
        att_b_ = f.get("h.att_w.bias").f32();
        final_fc1_w_ = f.get("h.final_fc1.weight").f32();
        final_fc1_b_ = f.get("h.final_fc1.bias").f32();
        final_ln_w_ = f.get("h.final_ln.weight").f32();
        final_ln_b_ = f.get("h.final_ln.bias").f32();
        final_out_w_ = f.get("h.final_out.weight").f32();
        final_out_b_ = f.get("h.final_out.bias").f32();
        tau_bayan_ = f.header().tau_bayan;
        return true;
    }

    float tau_bayan() const { return tau_bayan_; }

    struct Input {
        const float* e_t_q = nullptr; // [384]
        const float* e_v_q = nullptr; // [384]
        float has_t_q = 0.0f;
        float has_v_q = 0.0f;
        const float* e_t_k[TOP_K] = {nullptr}; // each [384] or nullptr
        const float* e_v_k[TOP_K] = {nullptr}; // each [384] or nullptr
        float has_t_k[TOP_K] = {0};
        float has_v_k[TOP_K] = {0};
        float pair_feats[TOP_K][PAIR_FEAT_DIM] = {{0}};
        float valid_mask[TOP_K] = {0};
        float global_feats[GLOBAL_FEAT_DIM] = {0};
    };

    void forward(const Input& in, std::array<float, NUM_CLASSES>& logits,
                 std::array<float, NUM_CLASSES>& probs) const {
        auto linear_1d = [](const float* x, int in_d, const float* w, const float* b, float* y, int out_d) {
            for (int o = 0; o < out_d; ++o) {
                y[o] = dot_f32_f32(x, w + static_cast<size_t>(o) * in_d, in_d) + b[o];
            }
        };

        float z_t_q[PROJ_DIM] = {0};
        float z_v_q[PROJ_DIM] = {0};
        if (in.has_t_q > 0.5f && in.e_t_q) {
            linear_1d(in.e_t_q, EMB_DIM, proj_t_w_, proj_t_b_, z_t_q, PROJ_DIM);
        }
        if (in.has_v_q > 0.5f && in.e_v_q) {
            linear_1d(in.e_v_q, EMB_DIM, proj_v_w_, proj_v_b_, z_v_q, PROJ_DIM);
        }

        float h[TOP_K][64];
        float att_logits[TOP_K];
        float valid_sum = 0.0f;

        for (int k = 0; k < TOP_K; ++k) {
            valid_sum += in.valid_mask[k];
            float z_t_k[PROJ_DIM] = {0};
            float z_v_k[PROJ_DIM] = {0};
            if (in.has_t_k[k] > 0.5f && in.e_t_k[k]) {
                linear_1d(in.e_t_k[k], EMB_DIM, proj_t_w_, proj_t_b_, z_t_k, PROJ_DIM);
            }
            if (in.has_v_k[k] > 0.5f && in.e_v_k[k]) {
                linear_1d(in.e_v_k[k], EMB_DIM, proj_v_w_, proj_v_b_, z_v_k, PROJ_DIM);
            }

            float both_t = in.has_t_q * in.has_t_k[k];
            float both_v = in.has_v_q * in.has_v_k[k];

            // Build u_k [536]
            float u[4 * PROJ_DIM + 4 * PROJ_DIM + PAIR_FEAT_DIM];
            int off = 0;
            for (int i = 0; i < PROJ_DIM; ++i) u[off++] = z_t_q[i];
            for (int i = 0; i < PROJ_DIM; ++i) u[off++] = z_t_k[i];
            for (int i = 0; i < PROJ_DIM; ++i) u[off++] = std::fabs(z_t_q[i] - z_t_k[i]) * both_t;
            for (int i = 0; i < PROJ_DIM; ++i) u[off++] = (z_t_q[i] * z_t_k[i]) * both_t;
            for (int i = 0; i < PROJ_DIM; ++i) u[off++] = z_v_q[i];
            for (int i = 0; i < PROJ_DIM; ++i) u[off++] = z_v_k[i];
            for (int i = 0; i < PROJ_DIM; ++i) u[off++] = std::fabs(z_v_q[i] - z_v_k[i]) * both_v;
            for (int i = 0; i < PROJ_DIM; ++i) u[off++] = (z_v_q[i] * z_v_k[i]) * both_v;
            for (int i = 0; i < PAIR_FEAT_DIM; ++i) u[off++] = in.pair_feats[k][i];

            float mid[128];
            linear_1d(u, 536, cand_fc1_w_, cand_fc1_b_, mid, 128);
            layernorm_rows(mid, 1, 128, cand_ln_w_, cand_ln_b_, 1e-5f, mid);
            for (int i = 0; i < 128; ++i) mid[i] = gelu_exact(mid[i]);
            linear_1d(mid, 128, cand_fc2_w_, cand_fc2_b_, h[k], 64);

            float al = dot_f32_f32(h[k], att_w_, 64) + att_b_[0];
            att_logits[k] = al + (1.0f - in.valid_mask[k]) * (-1e9f);
        }

        // Masked attention & max pooling
        float h_att[64] = {0};
        float h_max[64] = {0};
        if (valid_sum > 0.0f) {
            float max_a = att_logits[0];
            for (int k = 1; k < TOP_K; ++k) max_a = std::max(max_a, att_logits[k]);
            float w_a[TOP_K];
            float sum_a = 0.0f;
            for (int k = 0; k < TOP_K; ++k) {
                w_a[k] = std::exp(att_logits[k] - max_a) * in.valid_mask[k];
                sum_a += w_a[k];
            }
            float inv_a = 1.0f / std::max(sum_a, 1e-9f);
            for (int c = 0; c < 64; ++c) h_max[c] = -1e9f;
            for (int k = 0; k < TOP_K; ++k) {
                float wk = w_a[k] * inv_a;
                for (int c = 0; c < 64; ++c) {
                    h_att[c] += wk * h[k][c];
                    if (in.valid_mask[k] > 0.5f) {
                        h_max[c] = std::max(h_max[c], h[k][c]);
                    }
                }
            }
        }

        // Final MLP: [h_att(64), h_max(64), global(16)] -> 64 -> 4
        float v[144];
        std::memcpy(v + 0, h_att, sizeof(float) * 64);
        std::memcpy(v + 64, h_max, sizeof(float) * 64);
        std::memcpy(v + 128, in.global_feats, sizeof(float) * GLOBAL_FEAT_DIM);

        float fmid[64];
        linear_1d(v, 144, final_fc1_w_, final_fc1_b_, fmid, 64);
        layernorm_rows(fmid, 1, 64, final_ln_w_, final_ln_b_, 1e-5f, fmid);
        for (int i = 0; i < 64; ++i) fmid[i] = gelu_exact(fmid[i]);
        linear_1d(fmid, 64, final_out_w_, final_out_b_, logits.data(), NUM_CLASSES);

        float max_l = logits[0];
        for (int c = 1; c < NUM_CLASSES; ++c) max_l = std::max(max_l, logits[c]);
        float sum_e = 0.0f;
        for (int c = 0; c < NUM_CLASSES; ++c) {
            probs[c] = std::exp(logits[c] - max_l);
            sum_e += probs[c];
        }
        for (int c = 0; c < NUM_CLASSES; ++c) probs[c] /= sum_e;
    }

private:
    const float *proj_t_w_ = nullptr, *proj_t_b_ = nullptr;
    const float *proj_v_w_ = nullptr, *proj_v_b_ = nullptr;
    const float *cand_fc1_w_ = nullptr, *cand_fc1_b_ = nullptr;
    const float *cand_ln_w_ = nullptr, *cand_ln_b_ = nullptr;
    const float *cand_fc2_w_ = nullptr, *cand_fc2_b_ = nullptr;
    const float *att_w_ = nullptr, *att_b_ = nullptr;
    const float *final_fc1_w_ = nullptr, *final_fc1_b_ = nullptr;
    const float *final_ln_w_ = nullptr, *final_ln_b_ = nullptr;
    const float *final_out_w_ = nullptr, *final_out_b_ = nullptr;
    float tau_bayan_ = 0.72f;
};

} // namespace bayan
