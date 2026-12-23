#pragma once

#include "../common/types.hpp"

#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

struct sqlite3;

namespace bayan {

// Persistent SQLite WAL + fast 7-day in-memory Ring Buffer for O(N_7d) NEON similarity scans.
class CacheStore {
public:
    CacheStore() = default;
    ~CacheStore();

    bool open(const std::string& db_path);
    void close();

    // Load last 7 days from SQLite into RAM ring buffer
    size_t warmup_from_db(int64_t now_ts);

    // Insert a post into both RAM ring buffer and SQLite WAL
    void insert(const CachedEntry& entry, bool persist_db = true);

    // Prune entries older than now_ts - 7 days from RAM
    void prune(int64_t now_ts);

    // Stage-0a: Exact file_unique_id visual embedding lookup (skip download + decode + DINOv2!)
    bool has_vis_for_file_unique_id(const std::string& file_unique_id) const;
    bool lookup_vis_by_file_unique_id(
        const std::string& file_unique_id,
        std::array<float, EMB_DIM>& out_emb,
        uint64_t& out_dhash,
        uint64_t& out_phash,
        uint16_t& out_aspect_q8) const;

    // Stage-0b: Perceptual dHash+pHash visual embedding lookup (skip preprocess + DINOv2!)
    // Strictly forbids transitive borrowing (vis_origin == 0 only) + aspect ratio guard.
    bool lookup_vis_by_perceptual(
        uint64_t dhash64, uint64_t phash64, uint16_t aspect_q8,
        std::array<float, EMB_DIM>& out_emb) const;

    // Stage-0c: Exact canonical text embedding lookup (skip USER2-small!)
    bool lookup_text_by_exact(
        const std::string& text_sha16, uint32_t text_len, const std::string& canon_prefix,
        std::array<float, EMB_DIM>& out_emb) const;

    // Scan 7-day window in RAM using NEON cosine dot-product + exact indices
    struct SearchStats {
        int cnt_75 = 0, cnt_82 = 0, cnt_88 = 0, cnt_94 = 0;
        int cnt_1h = 0, cnt_24h = 0, cnt_72h = 0;
        int distinct_authors = 0;
        float max_cos_t = 0.0f;
        float max_cos_v = 0.0f;
        float max_phash_sim = 0.0f;
        double first_dt = 0.0;
        double last_dt = 0.0;
        bool has_match = false;
    };

    std::vector<CandidateMatch> search_7d(
        const LogicalPost& post,
        const float* text_emb, bool has_text,
        const float* vis_emb, bool has_vis,
        SearchStats& out_stats,
        double same_sender_grace_sec = 60.0) const;

    size_t ram_size() const;

    // Bot state key/value persistence (e.g. telegram update_offset)
    int64_t get_meta_i64(const std::string& key, int64_t def = 0);
    void set_meta_i64(const std::string& key, int64_t val);

private:
    sqlite3* db_ = nullptr;
    mutable std::mutex mu_;
    std::deque<CachedEntry> ring_;
};

} // namespace bayan
