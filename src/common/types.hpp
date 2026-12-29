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
constexpr int NEWS_PROJ_DIM = 64;
constexpr int NEWS_META_DIM = 24;
constexpr int NEWS_IN_DIM = 3 * NEWS_PROJ_DIM + NEWS_META_DIM; // 216
constexpr int NEWS_H1_DIM = 128;
constexpr int NEWS_H2_DIM = 64;
constexpr int NEWS_AUX_CLASSES = 6;
constexpr int64_t SEVEN_DAYS_SEC = 7 * 86400;

enum class BayanClass : int {
    Norm = 0,       // Свежак — бот молчит
    Bayan = 1,      // 🪗
    SuperBayan = 2, // 🪗🪗
    GigaBayan = 3,  // 🪗🪗🪗
};

inline const char* bayan_emoji(BayanClass cls) {
    switch (cls) {
        case BayanClass::Bayan: return "\xF0\x9F\xAA\x97";                                     // 🪗
        case BayanClass::SuperBayan: return "\xF0\x9F\xAA\x97\xF0\x9F\xAA\x97";                 // 🪗🪗
        case BayanClass::GigaBayan: return "\xF0\x9F\xAA\x97\xF0\x9F\xAA\x97\xF0\x9F\xAA\x97";  // 🪗🪗🪗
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

enum class OcrQualityTier : uint8_t {
    None = 0,           // Dirty / flipped / rotated / non-text photo — NEVER used
    Usable = 1,         // Partially readable OCR — can support/rescue, CANNOT veto high cosV
    CleanVetoGrade = 2, // Clean dense OCR — can both rescue and veto same-template diff tweets
};

enum class MediaKind : uint8_t {
    None      = 0,
    Photo     = 1,
    ImageDoc  = 2,
    Video     = 3,
    Animation = 4,
    VideoNote = 5,
    Document  = 6,
    Audio     = 7,
    Sticker   = 8,
};

enum class NewsAuxClass : uint8_t {
    NewsText          = 0,
    NewsScreenBench   = 1,
    PersonalVideo     = 2,
    MathStudy         = 3,
    UiLeaderboard     = 4,
    PersonalPhotoChat = 5,
};

inline const char* news_aux_name(NewsAuxClass c) {
    switch (c) {
        case NewsAuxClass::NewsText: return "news_text";
        case NewsAuxClass::NewsScreenBench: return "news_screen_bench";
        case NewsAuxClass::PersonalVideo: return "personal_video";
        case NewsAuxClass::MathStudy: return "math_study";
        case NewsAuxClass::UiLeaderboard: return "ui_leaderboard";
        case NewsAuxClass::PersonalPhotoChat: return "personal_photo_chat";
        default: return "unknown";
    }
}

enum class CaptionKind : uint8_t {
    Empty = 0,     // < 12 bytes canonical caption and no URLs
    Stub = 1,      // < 80 UTF-8 bytes OR < 6 words ("сука", "погода огонь", "пиздец глянь")
    Editorial = 2, // >= 80 UTF-8 bytes AND >= 6 words (real user prose, NOT bare URL!)
    UrlOnly = 3,   // < 12 bytes canonical caption WITH URL(s) -> never encode into text_emb!
};

struct OcrResult {
    std::string raw_clean_text;
    std::string body_canon;
    OcrQualityTier tier = OcrQualityTier::None;
    float w_mean_conf = 0.0f;
    float med_conf = 0.0f;
    float garbage_ratio = 1.0f;
    uint16_t total_tokens = 0;
    uint16_t clean_words = 0;
    uint16_t clean_alpha = 0;
};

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

    // User-authored text / caption channel (NEVER concatenated with OCR!)
    std::string raw_text;
    std::string clean_text;
    std::string canon_text;
    std::string text_sha16;
    CaptionKind cap_kind = CaptionKind::Empty;
    std::vector<std::string> canonical_urls;

    // OCR channel (extracted strictly from image via TSV confidence-gated Tesseract)
    std::string ocr_clean_text;
    std::string ocr_body_canon;
    OcrQualityTier ocr_tier = OcrQualityTier::None;
    float ocr_mean_conf = 0.0f;

    // Media channel
    MediaKind media_kind = MediaKind::None;
    bool has_image = false;
    bool is_reply_in_chat = false;
    bool has_bot_ping = false;
    bool has_external_url = false;
    bool had_tg_footer = false;
    float p_is_news = 1.0f;
    NewsAuxClass news_aux_cls = NewsAuxClass::NewsText;
    std::array<float, NEWS_AUX_CLASSES> news_aux_probs{};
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
    std::string canon_prefix;     // user caption up to 300 UTF-8 codepoints
    std::string ocr_body_prefix;  // clean OCR body up to 400 UTF-8 codepoints
    std::vector<std::string> canonical_urls;
    uint32_t text_len = 0;
    uint8_t has_text = 0;         // has user caption embedding
    uint8_t has_vis = 0;
    uint8_t has_ocr = 0;          // has clean/usable OCR embedding
    uint8_t prev_bayan_class = 0;
    uint8_t vis_origin = 0;       // 0 = computed / exact file_unique_id, 1 = borrowed_perceptual
    uint8_t cap_kind = 0;         // CaptionKind
    uint8_t ocr_tier = 0;         // OcrQualityTier
    uint8_t media_kind = 0;       // MediaKind
    uint8_t is_forwarded = 0;     // 1 for any forward (incl. hidden_user)
    uint8_t is_reply = 0;         // 1 for in-chat reply
    uint8_t news_aux_cls = 0;     // NewsAuxClass
    float p_is_news = 1.0f;       // NewsGateHead score at ingest (1.0f default for legacy v2 rows)
    float ocr_mean_conf = 0.0f;
    uint16_t aspect_q8 = 0;
    uint64_t dhash64 = 0;
    uint64_t phash64 = 0;
    alignas(16) std::array<float, EMB_DIM> text_emb{};
    alignas(16) std::array<float, EMB_DIM> vis_emb{};
    alignas(16) std::array<float, EMB_DIM> ocr_emb{};
};

struct CandidateMatch {
    int64_t msg_id = 0;
    int64_t ts = 0;
    float rank_score = 0.0f;
    float cos_t = 0.0f;       // user caption vs user caption
    float cos_v = 0.0f;       // visual vs visual
    float cos_ocr = 0.0f;     // image OCR vs image OCR
    float cos_xm = 0.0f;      // cross-modal (query cap <-> cand ocr OR query ocr <-> cand cap)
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
    uint8_t has_ocr = 0;
    uint32_t text_len = 0;
    const CachedEntry* entry = nullptr;
};

struct BayanResult {
    BayanClass cls = BayanClass::Norm;
    std::array<float, NUM_CLASSES> logits{};
    std::array<float, NUM_CLASSES> probs{1.0f, 0.0f, 0.0f, 0.0f};
    float p_bayan = 0.0f; // 1 - probs[0]
    float p_is_news = 1.0f;
    float cand_p_is_news = 1.0f;
    NewsAuxClass news_aux_cls = NewsAuxClass::NewsText;
    bool ingested = false;
    int64_t best_match_msg_id = 0;
    double best_match_dt_sec = 0.0;
    float best_cos_t = 0.0f;
    float best_cos_v = 0.0f;
    int repeats_7d = 0;
    bool gated_out = false;
    std::string reason;
    double latency_text_ms = 0.0;
    double latency_vis_ms = 0.0;
    double latency_news_ms = 0.0;
    double latency_head_ms = 0.0;
    double latency_total_ms = 0.0;
};

} // namespace bayan
