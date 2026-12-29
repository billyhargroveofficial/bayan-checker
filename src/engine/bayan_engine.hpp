#pragma once

#include "byan_format.hpp"
#include "fusion_head.hpp"
#include "gemm_kernels.hpp"
#include "news_gate_head.hpp"
#include "text_encoder.hpp"
#include "tokenizer.hpp"
#include "vision_encoder.hpp"

#include <memory>
#include <mutex>
#include <string>
#include <string_view>

namespace bayan {

class BayanEngine {
public:
    bool load(const std::string& byan_path, int num_threads = 4, bool pin_gold_cores = true) {
        if (!file_.open(byan_path)) return false;
        if (!tok_.load_from_memory(file_.tok_data(), file_.tok_size())) return false;
        if (!text_enc_.init(file_)) return false;
        if (!vis_enc_.init(file_)) return false;
        if (!head_.init(file_)) return false;
        if (!news_head_.init(file_)) return false;
        pool_ = std::make_unique<ThreadPool>(num_threads, pin_gold_cores);
        loaded_ = true;
        return true;
    }

    bool is_loaded() const { return loaded_; }
    const ByanFile& file() const { return file_; }
    const ByteLevelBpeTokenizer& tokenizer() const { return tok_; }
    const FusionHead& head() const { return head_; }
    const NewsGateHead& news_head() const { return news_head_; }
    bool has_news_gate() const { return news_head_.is_enabled(); }
    int num_threads() const { return pool_ ? pool_->num_threads() : 1; }

    void set_force_scalar(bool v) { force_scalar_ = v; }

    void encode_text(std::string_view clean_text, float out_emb[EMB_DIM], int max_len = 256) {
        std::lock_guard<std::mutex> lk(mu_);
        std::string prefixed = "clustering: ";
        prefixed.append(clean_text.data(), clean_text.size());
        auto ids = tok_.encode_with_specials(prefixed, max_len, true);
        text_enc_.encode(ids, out_emb, *pool_, text_sc_, force_scalar_);
    }

    void encode_text_ids(const std::vector<int32_t>& ids, float out_emb[EMB_DIM]) {
        std::lock_guard<std::mutex> lk(mu_);
        text_enc_.encode(ids, out_emb, *pool_, text_sc_, force_scalar_);
    }

    void encode_image_chw(const float* chw_224, float out_emb[EMB_DIM]) {
        std::lock_guard<std::mutex> lk(mu_);
        vis_enc_.encode(chw_224, out_emb, *pool_, vis_sc_, force_scalar_);
    }

    void predict_head(const FusionHead::Input& in, std::array<float, NUM_CLASSES>& logits,
                      std::array<float, NUM_CLASSES>& probs) const {
        head_.forward(in, logits, probs);
    }

    void predict_news(const NewsGateHead::Input& in, NewsGateHead::Output& out) const {
        news_head_.forward(in, out);
    }

private:
    ByanFile file_;
    ByteLevelBpeTokenizer tok_;
    TextEncoder text_enc_;
    VisionEncoder vis_enc_;
    FusionHead head_;
    NewsGateHead news_head_;
    std::unique_ptr<ThreadPool> pool_;
    TextEncoder::Scratch text_sc_;
    VisionEncoder::Scratch vis_sc_;
    std::mutex mu_;
    bool loaded_ = false;
    bool force_scalar_ = false;
};

} // namespace bayan
