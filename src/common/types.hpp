#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace bayan {

constexpr int EMB_DIM = 384;
constexpr int PROJ_DIM = 64;
constexpr int TOP_K = 5;
constexpr int PAIR_FEAT_DIM = 24;
constexpr int GLOBAL_FEAT_DIM = 16;
constexpr int NUM_CLASSES = 4;
constexpr int64_t SEVEN_DAYS_SEC = 7 * 86400;

enum class BayanClass : int {
    Norm = 0,       // Свежак — бот молчит
    Bayan = 1,      // 🪗
    SuperBayan = 2, // 🪗🪗
    GigaBayan = 3,  // 🪗🪗🪗
};

inline const char* bayan_emoji(BayanClass cls) {
    switch (cls) {
        case BayanClass::Bayan: return "\xF0\x9F\xAA\x97";                     // 🪗
        case BayanClass::SuperBayan: return "\xF0\x9F\xAA\x97\xF0\x9F\xAA\x97"; // 🪗🪗
        case BayanClass::GigaBayan: return "\xF0\x9F\xAA\x97\xF0\x9F\xAA\x97\xF0\x9F\xAA\x97"; // 🪗🪗🪗
        default: return "";
    }
}

inline const char* bayan_label_ru(BayanClass cls) {
    switch (cls) {
        case BayanClass::Norm: return "норм";
        case BayanClass::Bayan: return "баян";
        case BayanClass::SuperBayan: return "супер баян";
        case BayanClass::GigaBayan: return "гигабаян";
        default: return "?";
    }
}

struct LogicalPost {
    int64_t chat_id = 0;
    int64_t msg_id = 0;
    int64_t ts = 0;
    int64_t from_id = 0;
    std::string media_group_id;

    // Forward / Repost origin metadata
    bool is_forwarded = false;
    int64_t fwd_chat_id = 0;
    int64_t fwd_msg_id = 0;
    int64_t fwd_date = 0;
    std::string fwd_type; // channel, chat, user, hidden_user, external_reply

    // Content
    std::string raw_text;
    std::string clean_text;
    std::string canon_text;
    std::string text_sha16;
    std::vector<std::string> canonical_urls;

    // Media
    bool has_image = false;
    std::string file_unique_id;
    std::vector<uint8_t> image_bytes; // Raw JPEG/PNG in RAM (optional)
    uint64_t dhash64 = 0;
    uint64_t phash64 = 0;
    uint16_t aspect_q8 = 0;
};

struct CachedEntry {
    int64_t chat_id = 0;
    int64_t msg_id = 0;
    int64_t ts = 0;
    int64_t from_id = 0;
    int64_t fwd_chat_id = 0;
    int64_t fwd_msg_id = 0;
    std::string media_group_id;
    std::string text_sha16;
    std::string file_unique_id;
    std::string canon_prefix; // up to 300 bytes for trigram Jaccard
    std::vector<std::string> canonical_urls;
    uint32_t text_len = 0;
    uint8_t has_text = 0;
    uint8_t has_vis = 0;
    uint8_t prev_bayan_class = 0;
    uint8_t vis_origin = 0; // 0 = computed by DINOv2 / exact file_unique_id, 1 = borrowed_perceptual
    uint16_t aspect_q8 = 0;
    uint64_t dhash64 = 0;
    uint64_t phash64 = 0;
    alignas(16) std::array<float, EMB_DIM> text_emb{};
    alignas(16) std::array<float, EMB_DIM> vis_emb{};
};

struct CandidateMatch {
    int64_t msg_id = 0;
    int64_t ts = 0;
    float rank_score = 0.0f;
    float cos_t = 0.0f;
    float cos_v = 0.0f;
    float phash_sim = 0.0f;
    float trigram_jacc = 0.0f;
    bool exact_text = false;
    bool exact_media = false;
    bool url_match = false;
    bool same_fwd_channel = false;
    bool same_fwd_msg_id = false;
    bool same_sender = false;
    double dt_sec = 0.0;
    uint8_t has_text = 0;
    uint8_t has_vis = 0;
    uint32_t text_len = 0;
    const CachedEntry* entry = nullptr;
};

struct BayanResult {
    BayanClass cls = BayanClass::Norm;
    std::array<float, NUM_CLASSES> logits{};
    std::array<float, NUM_CLASSES> probs{1.0f, 0.0f, 0.0f, 0.0f};
    float p_bayan = 0.0f; // 1 - probs[0]
    int64_t best_match_msg_id = 0;
    double best_match_dt_sec = 0.0;
    float best_cos_t = 0.0f;
    float best_cos_v = 0.0f;
    int repeats_7d = 0;
    bool gated_out = false;
    std::string reason;
    double latency_text_ms = 0.0;
    double latency_vis_ms = 0.0;
    double latency_head_ms = 0.0;
    double latency_total_ms = 0.0;
};

} // namespace bayan
