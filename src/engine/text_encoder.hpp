#pragma once

#include "byan_format.hpp"
#include "gemm_kernels.hpp"
#include "neon_ops.hpp"
#include "../common/types.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace bayan {

// Exact C++20 implementation of deepvk/USER2-small (ModernBertModel):
//   - 12 layers, d=384, 6 heads (head_dim=64), GeGLU inter=576
//   - Layer 0 skips attn_norm (skip_first_prenorm = true)
//   - Bias-free LayerNorm (eps=1e-5, with mean subtraction)
//   - Non-interleaved RoPE: global (l%3==0) theta=160000, local theta=10000
//   - Local sliding window: |i - j| <= local_win / 2 (= 128)
//   - Mean pooling + L2 norm
// Optimized with:
//   - N8xK4 pre-packed Q8_0 weights + 4x8 vdotq_laneq_s32 GEMM
//   - L1-resident NEON MHA + fused RoPE/head-pack
//   - Rational [5/5] NEON GeGLU fused directly into Q8_0 quantization
//   - Fused Residual + LayerNorm + Lock-Free BurstGuard ThreadPool
class TextEncoder {
public:
    static constexpr int MAX_SEQ = 512;

    bool init(const ByanFile& f) {
        const auto& h = f.header();
        d_ = static_cast<int>(h.text_d);
        layers_ = static_cast<int>(h.text_layers);
        heads_ = static_cast<int>(h.text_heads);
        head_dim_ = d_ / heads_;
        inter_ = static_cast<int>(h.text_inter);
        local_half_win_ = static_cast<int>(h.text_local_win) / 2;
        eps_ = h.text_norm_eps;

        tok_emb_ = f.get("t.tok_emb");
        emb_norm_ = f.get("t.emb_norm").f32();
        final_norm_ = f.get("t.final_norm").f32();

        layer_w_.resize(static_cast<size_t>(layers_));
        for (int l = 0; l < layers_; ++l) {
            auto& lw = layer_w_[static_cast<size_t>(l)];
            std::string p = "t.l" + std::to_string(l) + ".";
            lw.attn_norm = (l > 0) ? f.get(p + "attn_norm").f32() : nullptr;
            lw.wqkv = f.get(p + "wqkv");
            lw.wo = f.get(p + "wo");
            lw.mlp_norm = f.get(p + "mlp_norm").f32();
            lw.wi = f.get(p + "wi");
            lw.mlp_wo = f.get(p + "mlp_wo");
            lw.is_global = (l % 3 == 0);

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
            if (lw.wqkv.dtype == DTYPE_Q8_0) { lw.pwqkv = pack_q8_0_n8k4(lw.wqkv); f.advise_dontneed(lw.wqkv); }
            if (lw.wo.dtype == DTYPE_Q8_0) { lw.pwo = pack_q8_0_n8k4(lw.wo); f.advise_dontneed(lw.wo); }
            if (lw.wi.dtype == DTYPE_Q8_0) { lw.pwi = pack_q8_0_n8k4(lw.wi); f.advise_dontneed(lw.wi); }
            if (lw.mlp_wo.dtype == DTYPE_Q8_0) { lw.pmlp_wo = pack_q8_0_n8k4(lw.mlp_wo); f.advise_dontneed(lw.mlp_wo); }
#endif
        }

        precompute_rope(h.text_global_theta, rope_cos_g_, rope_sin_g_);
        precompute_rope(h.text_local_theta, rope_cos_l_, rope_sin_l_);
        return true;
    }

    struct Scratch {
        std::vector<float> h;        // [L, 384]
        std::vector<float> norm_buf; // [L, 384]
        std::vector<float> qkv;      // [L, 1152]
        std::vector<float> q_h;      // [heads, L, 64]
        std::vector<float> k_h;      // [heads, L, 64]
        std::vector<float> v_h;      // [heads, 4, L, 16]
        std::vector<float> attn_out; // [L, 384]
        std::vector<float> proj_out; // [L, 384]
        std::vector<float> mlp_wi;   // [L, 1152]
        std::vector<float> mlp_act;  // [L, 576] (used only for FP16/FP32/scalar fallback)
        QuantizedAct qact;
    };

    void encode(const std::vector<int32_t>& ids, float out_emb[EMB_DIM],
                ThreadPool& pool, Scratch& sc, bool force_scalar = false) const {
        const int L = std::min(static_cast<int>(ids.size()), MAX_SEQ);
        if (L <= 0) {
            std::memset(out_emb, 0, sizeof(float) * EMB_DIM);
            return;
        }

        ThreadPool::BurstGuard burst(pool);

        sc.h.resize(static_cast<size_t>(L) * d_);
        sc.norm_buf.resize(static_cast<size_t>(L) * d_);
        sc.qkv.resize(static_cast<size_t>(L) * 3 * d_);
        sc.q_h.resize(static_cast<size_t>(L) * d_);
        sc.k_h.resize(static_cast<size_t>(L) * d_);
        sc.v_h.resize(static_cast<size_t>(L) * d_);
        sc.attn_out.resize(static_cast<size_t>(L) * d_);
        sc.proj_out.resize(static_cast<size_t>(L) * d_);
        sc.mlp_wi.resize(static_cast<size_t>(L) * 2 * inter_);

        // 1. Token embedding lookup (FP16 -> FP32)
        const uint16_t* emb_tbl = tok_emb_.f16();
        for (int p = 0; p < L; ++p) {
            int tid = std::clamp(static_cast<int>(ids[static_cast<size_t>(p)]), 0, static_cast<int>(tok_emb_.d0) - 1);
            fp16_row_to_f32(emb_tbl + static_cast<size_t>(tid) * d_, sc.h.data() + static_cast<size_t>(p) * d_, d_);
        }
        // Embedding LayerNorm (bias-free)
        layernorm_rows_neon(sc.h.data(), L, d_, emb_norm_, nullptr, eps_, sc.h.data(), pool);

        // 2. 12 ModernBERT layers
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));

        for (int l = 0; l < layers_; ++l) {
            const auto& lw = layer_w_[static_cast<size_t>(l)];

            // Layer 0 uses sc.h directly; Layer l > 0 already has attn_norm(h) in sc.norm_buf!
            const float* attn_in = (l == 0) ? sc.h.data() : sc.norm_buf.data();

            // QKV GEMM: [L, 384] -> [L, 1152]
            linear_forward_packed(attn_in, L, d_, lw.pwqkv, lw.wqkv, nullptr, sc.qkv.data(), pool, sc.qact, force_scalar);

            // Fused NEON RoPE + Head-Pack Q/K/V
            const auto& rcos = lw.is_global ? rope_cos_g_ : rope_cos_l_;
            const auto& rsin = lw.is_global ? rope_sin_g_ : rope_sin_l_;
            rope_and_pack_qkv_hd64_neon(sc.qkv.data(), L, heads_, rcos.data(), rsin.data(),
                                        sc.q_h.data(), sc.k_h.data(), sc.v_h.data(), pool);

            // L1-Resident NEON Multi-Head Attention
            mha_hd64_neon(sc.q_h.data(), sc.k_h.data(), sc.v_h.data(), sc.attn_out.data(),
                          L, L, heads_, attn_scale, lw.is_global, local_half_win_, pool);

            // Output projection + Fused Residual 1 + MLP LayerNorm
            linear_forward_packed(sc.attn_out.data(), L, d_, lw.pwo, lw.wo, nullptr, sc.proj_out.data(), pool, sc.qact, force_scalar);
            fused_residual_layernorm_neon(sc.h.data(), sc.proj_out.data(), nullptr, L, d_,
                                          lw.mlp_norm, nullptr, eps_, sc.norm_buf.data(), pool);

            // MLP Wi GEMM
            linear_forward_packed(sc.norm_buf.data(), L, d_, lw.pwi, lw.wi, nullptr, sc.mlp_wi.data(), pool, sc.qact, force_scalar);

            // GeGLU -> mlp_wo GEMM (ultra-fused GeGLU->Q8_0 when packed Q8_0 is active!)
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
            if (!force_scalar && !lw.pmlp_wo.empty()) {
                geglu_and_quantize_q8_0_neon(sc.mlp_wi.data(), L, inter_, sc.qact, pool);
                linear_forward_prequant_packed(sc.qact, L, inter_, lw.pmlp_wo, nullptr, sc.proj_out.data(), pool);
            } else
#endif
            {
                sc.mlp_act.resize(static_cast<size_t>(L) * inter_);
                geglu_neon(sc.mlp_wi.data(), sc.mlp_act.data(), L, inter_, pool);
                linear_forward(sc.mlp_act.data(), L, inter_, lw.mlp_wo, nullptr, sc.proj_out.data(), pool, sc.qact, force_scalar);
            }

            // Fused Residual 2 + Next Layer attn_norm (or final_norm on last layer)
            const float* next_norm = (l + 1 < layers_) ? layer_w_[static_cast<size_t>(l + 1)].attn_norm : final_norm_;
            fused_residual_layernorm_neon(sc.h.data(), sc.proj_out.data(), nullptr, L, d_,
                                          next_norm, nullptr, eps_, sc.norm_buf.data(), pool);
        }

        // 3. Mean Pool over sc.norm_buf (already has final_norm(h)!) + L2 Norm
        std::memset(out_emb, 0, sizeof(float) * d_);
#if defined(__aarch64__) || defined(_M_ARM64)
        for (int p = 0; p < L; ++p) {
            const float* row = sc.norm_buf.data() + static_cast<size_t>(p) * d_;
            for (int c = 0; c < d_; c += 4) {
                vst1q_f32(out_emb + c, vaddq_f32(vld1q_f32(out_emb + c), vld1q_f32(row + c)));
            }
        }
#else
        for (int p = 0; p < L; ++p) {
            const float* row = sc.norm_buf.data() + static_cast<size_t>(p) * d_;
            for (int c = 0; c < d_; ++c) out_emb[c] += row[c];
        }
#endif
        const float inv_l = 1.0f / static_cast<float>(L);
        for (int c = 0; c < d_; ++c) out_emb[c] *= inv_l;
        l2_normalize(out_emb, d_);
    }

private:
    struct LayerWeights {
        const float* attn_norm = nullptr;
        TensorView wqkv;
        TensorView wo;
        const float* mlp_norm = nullptr;
        TensorView wi;
        TensorView mlp_wo;
        PackedQ8Weight pwqkv;
        PackedQ8Weight pwo;
        PackedQ8Weight pwi;
        PackedQ8Weight pmlp_wo;
        bool is_global = false;
    };

    void precompute_rope(float theta, std::vector<float>& cos_tbl, std::vector<float>& sin_tbl) const {
        int half = head_dim_ / 2;
        cos_tbl.resize(static_cast<size_t>(MAX_SEQ) * half);
        sin_tbl.resize(static_cast<size_t>(MAX_SEQ) * half);
        std::vector<double> inv_freq(static_cast<size_t>(half));
        for (int k = 0; k < half; ++k) {
            inv_freq[static_cast<size_t>(k)] = 1.0 / std::pow(static_cast<double>(theta), static_cast<double>(2 * k) / head_dim_);
        }
        for (int p = 0; p < MAX_SEQ; ++p) {
            for (int k = 0; k < half; ++k) {
                double ang = static_cast<double>(p) * inv_freq[static_cast<size_t>(k)];
                cos_tbl[static_cast<size_t>(p) * half + k] = static_cast<float>(std::cos(ang));
                sin_tbl[static_cast<size_t>(p) * half + k] = static_cast<float>(std::sin(ang));
            }
        }
    }

    int d_ = 384, layers_ = 12, heads_ = 6, head_dim_ = 64, inter_ = 576, local_half_win_ = 128;
    float eps_ = 1e-5f;
    TensorView tok_emb_;
    const float* emb_norm_ = nullptr;
    const float* final_norm_ = nullptr;
    std::vector<LayerWeights> layer_w_;
    std::vector<float> rope_cos_g_, rope_sin_g_, rope_cos_l_, rope_sin_l_;
};

} // namespace bayan
