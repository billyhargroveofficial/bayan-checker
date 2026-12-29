#pragma once

#include "../common/types.hpp"

#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

struct sqlite3;

namespace bayan {

// Persistent SQLite WAL + fast 7-day in-memory Ring Buffer for O(N_7d) NEON similarity scans.
class CacheStore {
public:
    static constexpr size_t MAX_RING_ENTRIES = 25000;

    CacheStore() = default;
    ~CacheStore();

    bool open(const std::string& db_path);
    void close();

    // Load last 7 days from SQLite into RAM ring buffer
    size_t warmup_from_db(int64_t now_ts);

    // One-time startup backfill for legacy pre-v3 DB rows (p_is_news == 0.65 default)
    size_t rescore_legacy_news_gate(
        const std::function<void(const CachedEntry&, float& out_p_news, uint8_t& out_aux)>& scorer);

    // Insert or update a post in both RAM ring buffer and SQLite WAL
    void insert(const CachedEntry& entry, bool persist_db = true);

    // Prune entries older than now_ts - 7 days from RAM (and >14d from SQLite periodically)
    void prune(int64_t now_ts);

    // Stage-0a: Exact file_unique_id visual + OCR embedding lookup (skip download, decode, DINOv2 & OCR!)
    bool has_vis_for_file_unique_id(const std::string& file_unique_id) const;
    bool lookup_vis_by_file_unique_id(
        const std::string& file_unique_id,
        std::array<float, EMB_DIM>& out_emb,
        uint64_t& out_dhash,
        uint64_t& out_phash,
        uint16_t& out_aspect_q8,
        OcrQualityTier& out_ocr_tier,
        float& out_ocr_mean_conf,
        std::string& out_ocr_body_prefix,
        bool& out_has_ocr,
        std::array<float, EMB_DIM>& out_ocr_emb) const;

    // Stage-0b: Perceptual dHash+pHash visual embedding lookup (same-chat only, hd==0 && hp<=1)
    bool lookup_vis_by_perceptual(
        int64_t chat_id,
        uint64_t dhash64, uint64_t phash64, uint16_t aspect_q8,
        std::array<float, EMB_DIM>& out_emb) const;

    // Stage-0.5: Cheap D4 x ~pHash orientation & inversion probe across 7d ring (< 0.05 ms)
    bool find_best_d4_match(
        int64_t chat_id, int64_t now_ts, int64_t exclude_msg_id,
        const std::string& media_group_id,
        const uint64_t phash_d4[8],
        int& out_d4_idx, bool& out_invert, float& out_sim) const;

    // Stage-0c: Exact canonical text embedding lookup (skip USER2-small!)
    bool lookup_text_by_exact(
        const std::string& text_sha16, uint32_t text_len, const std::string& canon_prefix,
        std::array<float, EMB_DIM>& out_emb) const;

    struct SearchStats {
        int cnt_75 = 0, cnt_82 = 0, cnt_88 = 0, cnt_94 = 0;
        int cnt_dup = 0; // true duplicates only (exempt from USER2-small 0.79 anisotropy!)
        int cnt_1h = 0, cnt_24h = 0, cnt_72h = 0;
        int distinct_authors = 0;
        float max_cos_t = 0.0f;
        float max_cos_v = 0.0f;
        float max_cos_ocr = 0.0f;
        float max_cos_xm = 0.0f;
        float max_phash_sim = 0.0f;
        double first_dt = 0.0;
        double last_dt = 0.0;
        double dup_first_dt = 0.0;
        bool has_match = false;
    };

    std::vector<CandidateMatch> search_7d(
        const LogicalPost& post,
        const float* text_emb, bool has_text,
        const float* vis_emb, bool has_vis,
        const float* ocr_emb, bool has_ocr,
        SearchStats& out_stats,
        double same_sender_grace_sec = 60.0) const;

    size_t ram_size() const;
    size_t chat_ram_size(int64_t chat_id) const;

    // Bot state key/value persistence (e.g. telegram update_offset)
    int64_t get_meta_i64(const std::string& key, int64_t def = 0);
    void set_meta_i64(const std::string& key, int64_t val);

private:
    sqlite3* db_ = nullptr;
    mutable std::mutex mu_;
    // Strictly isolated 7-day ring buffers per chat_id so groups never mix or evict each other
    std::unordered_map<int64_t, std::deque<CachedEntry>> rings_;
    int64_t last_db_prune_ts_ = 0;
};

} // namespace bayan
