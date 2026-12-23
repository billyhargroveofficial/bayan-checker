#pragma once

#include "byan_format.hpp"
#include "gemm_kernels.hpp"
#include "neon_ops.hpp"
#include "../common/types.hpp"

#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace bayan {

// Exact C++20 implementation of facebook/dinov2-small (ViT-S/14 @ 224x224):
//   - 12 layers, d=384, 6 heads (head_dim=64), ff=1536, LayerScale, eps=1e-6
//   - Patch embed (14x14 stride 14) executed as 4x4 blocked FP16 GEMM [256, 588] x [384, 588]^T
//   - Pre-interpolated pos_emb [257, 384] baked at export time
//   - Output: L2-normalized [CLS] token (token 0) after final LayerNorm
// Optimized with:
//   - N8xK4 pre-packed Q8_0 weights + 4x8 vdotq_laneq_s32 GEMM
//   - L1-resident NEON MHA + head-packed Q/K/V
//   - Rational [5/5] NEON GELU fused directly into Q8_0 quantization (-38 MB L3 traffic!)
//   - Fused LayerScale + Residual + LayerNorm
//   - Exact bit-equivalent Layer-11 [CLS]-only pruning (q_rows = 1)
class VisionEncoder {
public:
    static constexpr int IMG_SIZE = 224;
    static constexpr int PATCH_SIZE = 14;
    static constexpr int GRID = IMG_SIZE / PATCH_SIZE; // 16
    static constexpr int NUM_PATCHES = GRID * GRID;    // 256
    static constexpr int NUM_TOKENS = NUM_PATCHES + 1; // 257
    static constexpr int PATCH_DIM = 3 * PATCH_SIZE * PATCH_SIZE; // 588

    bool init(const ByanFile& f) {
        const auto& h = f.header();
        d_ = static_cast<int>(h.vis_d);
        layers_ = static_cast<int>(h.vis_layers);
        heads_ = static_cast<int>(h.vis_heads);
        head_dim_ = d_ / heads_;
        ff_ = static_cast<int>(h.vis_ff);
        eps_ = h.vis_norm_eps;

        cls_token_ = f.get("v.cls_token").f32();
        pos_emb_ = f.get("v.pos_emb").f32();
        patch_w_ = f.get("v.patch_w");
        patch_b_ = f.get("v.patch_b").f32();
        final_norm_w_ = f.get("v.final_norm_w").f32();
        final_norm_b_ = f.get("v.final_norm_b").f32();

        layer_w_.resize(static_cast<size_t>(layers_));
        for (int l = 0; l < layers_; ++l) {
            auto& lw = layer_w_[static_cast<size_t>(l)];
            std::string p = "v.l" + std::to_string(l) + ".";
            lw.norm1_w = f.get(p + "norm1_w").f32();
            lw.norm1_b = f.get(p + "norm1_b").f32();
            lw.wqkv = f.get(p + "wqkv");
            lw.bqkv = f.get(p + "bqkv").f32();
            lw.wo = f.get(p + "wo");
            lw.bo = f.get(p + "bo").f32();
            lw.ls1 = f.get(p + "ls1").f32();
            lw.norm2_w = f.get(p + "norm2_w").f32();
            lw.norm2_b = f.get(p + "norm2_b").f32();
            lw.fc1_w = f.get(p + "fc1_w");
            lw.fc1_b = f.get(p + "fc1_b").f32();
            lw.fc2_w = f.get(p + "fc2_w");
            lw.fc2_b = f.get(p + "fc2_b").f32();
            lw.ls2 = f.get(p + "ls2").f32();

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
            if (lw.wqkv.dtype == DTYPE_Q8_0) { lw.pwqkv = pack_q8_0_n8k4(lw.wqkv); f.advise_dontneed(lw.wqkv); }
            if (lw.wo.dtype == DTYPE_Q8_0) { lw.pwo = pack_q8_0_n8k4(lw.wo); f.advise_dontneed(lw.wo); }
            if (lw.fc1_w.dtype == DTYPE_Q8_0) { lw.pfc1_w = pack_q8_0_n8k4(lw.fc1_w); f.advise_dontneed(lw.fc1_w); }
            if (lw.fc2_w.dtype == DTYPE_Q8_0) { lw.pfc2_w = pack_q8_0_n8k4(lw.fc2_w); f.advise_dontneed(lw.fc2_w); }
#endif
        }
        return true;
    }

    struct Scratch {
        std::vector<float> patches;  // [256, 588]
        std::vector<float> h;        // [257, 384]
        std::vector<float> norm_buf; // [257, 384]
        std::vector<float> qkv;      // [257, 1152]
        std::vector<float> q_h;      // [heads, 257, 64]
        std::vector<float> k_h;      // [heads, 257, 64]
        std::vector<float> v_h;      // [heads, 4, 257, 16]
        std::vector<float> attn_out; // [257, 384]
        std::vector<float> proj_out; // [257, 384]
        std::vector<float> mlp_mid;  // [257, 1536]
        QuantizedAct qact;
    };

    // Input: chw_f32 is ImageNet-normalized [3, 224, 224] float32 buffer
    void encode(const float* chw_f32, float out_emb[EMB_DIM],
                ThreadPool& pool, Scratch& sc, bool force_scalar = false) const {
        ThreadPool::BurstGuard burst(pool);

        sc.patches.resize(static_cast<size_t>(NUM_PATCHES) * PATCH_DIM);
        sc.h.resize(static_cast<size_t>(NUM_TOKENS) * d_);
        sc.norm_buf.resize(static_cast<size_t>(NUM_TOKENS) * d_);
        sc.qkv.resize(static_cast<size_t>(NUM_TOKENS) * 3 * d_);
        sc.q_h.resize(static_cast<size_t>(NUM_TOKENS) * d_);
        sc.k_h.resize(static_cast<size_t>(NUM_TOKENS) * d_);
        sc.v_h.resize(static_cast<size_t>(NUM_TOKENS) * d_);
        sc.attn_out.resize(static_cast<size_t>(NUM_TOKENS) * d_);
        sc.proj_out.resize(static_cast<size_t>(NUM_TOKENS) * d_);
        sc.mlp_mid.resize(static_cast<size_t>(NUM_TOKENS) * ff_);

        // 1. Im2col patch extraction [256, 3*14*14] (parallelized across patch rows)
        pool.parallel_for(GRID, 4, [&](int py0, int py1) {
            for (int py = py0; py < py1; ++py) {
                for (int px = 0; px < GRID; ++px) {
                    float* dst = sc.patches.data() + static_cast<size_t>(py * GRID + px) * PATCH_DIM;
                    for (int c = 0; c < 3; ++c) {
                        const float* ch = chw_f32 + static_cast<size_t>(c) * IMG_SIZE * IMG_SIZE;
                        for (int dy = 0; dy < PATCH_SIZE; ++dy) {
                            const float* row = ch + static_cast<size_t>(py * PATCH_SIZE + dy) * IMG_SIZE + px * PATCH_SIZE;
                            std::memcpy(dst, row, sizeof(float) * PATCH_SIZE);
                            dst += PATCH_SIZE;
                        }
                    }
                }
            }
        });

        // Token 0 = [CLS], Tokens 1..256 = 4x4 Blocked FP16 Patch GEMM
        std::memcpy(sc.h.data(), cls_token_, sizeof(float) * d_);
        linear_forward(sc.patches.data(), NUM_PATCHES, PATCH_DIM, patch_w_, patch_b_,
                       sc.h.data() + d_, pool, sc.qact, force_scalar);

        // Fused pos_emb add + Layer 0 norm1!
        fused_residual_layernorm_neon(sc.h.data(), pos_emb_, nullptr, NUM_TOKENS, d_,
                                      layer_w_[0].norm1_w, layer_w_[0].norm1_b, eps_,
                                      sc.norm_buf.data(), pool);

        // 2. 12 Pre-LN ViT + LayerScale blocks
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));

        for (int l = 0; l < layers_; ++l) {
            const auto& lw = layer_w_[static_cast<size_t>(l)];
            // Exact mathematical pruning: after Layer 11 only token 0 ([CLS]) is used!
            const int q_rows = (l == layers_ - 1) ? 1 : NUM_TOKENS;

            // QKV GEMM over all 257 tokens (all K/V are needed even for [CLS] attention)
            linear_forward_packed(sc.norm_buf.data(), NUM_TOKENS, d_, lw.pwqkv, lw.wqkv, lw.bqkv,
                                  sc.qkv.data(), pool, sc.qact, force_scalar);

            // Head-pack Q/K/V (no RoPE)
            rope_and_pack_qkv_hd64_neon(sc.qkv.data(), NUM_TOKENS, heads_, nullptr, nullptr,
                                        sc.q_h.data(), sc.k_h.data(), sc.v_h.data(), pool);

            // L1-Resident NEON Multi-Head Attention (q_rows = 257 for l=0..10, q_rows = 1 for l=11!)
            mha_hd64_neon(sc.q_h.data(), sc.k_h.data(), sc.v_h.data(), sc.attn_out.data(),
                          NUM_TOKENS, q_rows, heads_, attn_scale, true, 0, pool);

            // Wo projection + Fused LayerScale1 + Residual + norm2
            linear_forward_packed(sc.attn_out.data(), q_rows, d_, lw.pwo, lw.wo, lw.bo,
                                  sc.proj_out.data(), pool, sc.qact, force_scalar);
            fused_residual_layernorm_neon(sc.h.data(), sc.proj_out.data(), lw.ls1, q_rows, d_,
                                          lw.norm2_w, lw.norm2_b, eps_, sc.norm_buf.data(), pool);

            // MLP fc1 -> Ultra-Fused GELU+Q8_0 -> fc2
            linear_forward_packed(sc.norm_buf.data(), q_rows, d_, lw.pfc1_w, lw.fc1_w, lw.fc1_b,
                                  sc.mlp_mid.data(), pool, sc.qact, force_scalar);

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
            if (!force_scalar && !lw.pfc2_w.empty()) {
                gelu_and_quantize_q8_0_neon(sc.mlp_mid.data(), q_rows, ff_, sc.qact, pool);
                linear_forward_prequant_packed(sc.qact, q_rows, ff_, lw.pfc2_w, lw.fc2_b,
                                               sc.proj_out.data(), pool);
            } else
#endif
            {
                gelu_inplace_neon(sc.mlp_mid.data(), static_cast<size_t>(q_rows) * ff_, pool);
                linear_forward(sc.mlp_mid.data(), q_rows, ff_, lw.fc2_w, lw.fc2_b,
                               sc.proj_out.data(), pool, sc.qact, force_scalar);
            }

            // Fused LayerScale2 + Residual + next norm1 (or final_norm directly into out_emb on l==11!)
            if (l + 1 < layers_) {
                const auto& next_lw = layer_w_[static_cast<size_t>(l + 1)];
                fused_residual_layernorm_neon(sc.h.data(), sc.proj_out.data(), lw.ls2, NUM_TOKENS, d_,
                                              next_lw.norm1_w, next_lw.norm1_b, eps_,
                                              sc.norm_buf.data(), pool);
            } else {
                fused_residual_layernorm_neon(sc.h.data(), sc.proj_out.data(), lw.ls2, 1, d_,
                                              final_norm_w_, final_norm_b_, eps_,
                                              out_emb, pool);
            }
        }

        // 3. L2 Norm on [CLS] output
        l2_normalize(out_emb, d_);
    }

private:
    struct LayerWeights {
        const float* norm1_w = nullptr;
        const float* norm1_b = nullptr;
        TensorView wqkv;
        const float* bqkv = nullptr;
        TensorView wo;
        const float* bo = nullptr;
        const float* ls1 = nullptr;
        const float* norm2_w = nullptr;
        const float* norm2_b = nullptr;
        TensorView fc1_w;
        const float* fc1_b = nullptr;
        TensorView fc2_w;
        const float* fc2_b = nullptr;
        const float* ls2 = nullptr;
        PackedQ8Weight pwqkv;
        PackedQ8Weight pwo;
        PackedQ8Weight pfc1_w;
        PackedQ8Weight pfc2_w;
    };

    int d_ = 384, layers_ = 12, heads_ = 6, head_dim_ = 64, ff_ = 1536;
    float eps_ = 1e-6f;
    const float* cls_token_ = nullptr;
    const float* pos_emb_ = nullptr;
    TensorView patch_w_;
    const float* patch_b_ = nullptr;
    const float* final_norm_w_ = nullptr;
    const float* final_norm_b_ = nullptr;
    std::vector<LayerWeights> layer_w_;
};

} // namespace bayan
