#include "cache_store.hpp"
#include "image_ops.hpp"
#include "text_normalizer.hpp"
#include "../engine/gemm_kernels.hpp"
#include "../../third_party/sqlite3.h"

#include <algorithm>
#include <cstring>
#include <unordered_set>

namespace bayan {

CacheStore::~CacheStore() { close(); }

bool CacheStore::open(const std::string& db_path) {
    close();
    if (sqlite3_open(db_path.c_str(), &db_) != SQLITE_OK) {
        close();
        return false;
    }
    const char* init_sql = R"SQL(
        PRAGMA journal_mode=WAL;
        PRAGMA synchronous=NORMAL;
        PRAGMA temp_store=MEMORY;
        PRAGMA cache_size=-16000;
        CREATE TABLE IF NOT EXISTS posts (
            chat_id INTEGER NOT NULL,
            msg_id INTEGER NOT NULL,
            ts INTEGER NOT NULL,
            from_id INTEGER NOT NULL,
            fwd_chat_id INTEGER NOT NULL DEFAULT 0,
            fwd_msg_id INTEGER NOT NULL DEFAULT 0,
            media_group_id TEXT NOT NULL DEFAULT '',
            text_sha16 TEXT NOT NULL DEFAULT '',
            file_unique_id TEXT NOT NULL DEFAULT '',
            canon_prefix TEXT NOT NULL DEFAULT '',
            urls_joined TEXT NOT NULL DEFAULT '',
            text_len INTEGER NOT NULL DEFAULT 0,
            has_text INTEGER NOT NULL DEFAULT 0,
            has_vis INTEGER NOT NULL DEFAULT 0,
            prev_bayan_class INTEGER NOT NULL DEFAULT 0,
            dhash64 INTEGER NOT NULL DEFAULT 0,
            phash64 INTEGER NOT NULL DEFAULT 0,
            text_emb BLOB,
            vis_emb BLOB,
            PRIMARY KEY (chat_id, msg_id)
        );
        CREATE INDEX IF NOT EXISTS idx_posts_ts ON posts(ts);
        CREATE TABLE IF NOT EXISTS meta (
            k TEXT PRIMARY KEY,
            v INTEGER NOT NULL
        );
    )SQL";
    char* err = nullptr;
    if (sqlite3_exec(db_, init_sql, nullptr, nullptr, &err) != SQLITE_OK) {
        if (err) sqlite3_free(err);
        close();
        return false;
    }
    return true;
}

void CacheStore::close() {
    if (db_) {
        sqlite3_close(db_);
        db_ = nullptr;
    }
}

static std::string join_urls(const std::vector<std::string>& urls) {
    std::string s;
    for (size_t i = 0; i < urls.size(); ++i) {
        if (i) s.push_back('\n');
        s += urls[i];
    }
    return s;
}

static std::vector<std::string> split_urls(const char* raw) {
    std::vector<std::string> out;
    if (!raw || !*raw) return out;
    std::string_view sv(raw);
    size_t pos = 0;
    while (pos <= sv.size()) {
        size_t nl = sv.find('\n', pos);
        auto sub = (nl == std::string_view::npos) ? sv.substr(pos) : sv.substr(pos, nl - pos);
        if (!sub.empty()) out.emplace_back(sub);
        if (nl == std::string_view::npos) break;
        pos = nl + 1;
    }
    return out;
}

size_t CacheStore::warmup_from_db(int64_t now_ts) {
    if (!db_) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    ring_.clear();
    const char* sql =
        "SELECT chat_id, msg_id, ts, from_id, fwd_chat_id, fwd_msg_id, media_group_id, "
        "text_sha16, file_unique_id, canon_prefix, urls_joined, text_len, has_text, has_vis, "
        "prev_bayan_class, dhash64, phash64, text_emb, vis_emb "
        "FROM posts WHERE ts >= ? ORDER BY ts ASC, msg_id ASC";
    sqlite3_stmt* st = nullptr;
    if (sqlite3_prepare_v2(db_, sql, -1, &st, nullptr) != SQLITE_OK) return 0;
    sqlite3_bind_int64(st, 1, now_ts - SEVEN_DAYS_SEC);
    while (sqlite3_step(st) == SQLITE_ROW) {
        CachedEntry e;
        e.chat_id = sqlite3_column_int64(st, 0);
        e.msg_id = sqlite3_column_int64(st, 1);
        e.ts = sqlite3_column_int64(st, 2);
        e.from_id = sqlite3_column_int64(st, 3);
        e.fwd_chat_id = sqlite3_column_int64(st, 4);
        e.fwd_msg_id = sqlite3_column_int64(st, 5);
        if (auto* p = reinterpret_cast<const char*>(sqlite3_column_text(st, 6))) e.media_group_id = p;
        if (auto* p = reinterpret_cast<const char*>(sqlite3_column_text(st, 7))) e.text_sha16 = p;
        if (auto* p = reinterpret_cast<const char*>(sqlite3_column_text(st, 8))) e.file_unique_id = p;
        if (auto* p = reinterpret_cast<const char*>(sqlite3_column_text(st, 9))) e.canon_prefix = p;
        e.canonical_urls = split_urls(reinterpret_cast<const char*>(sqlite3_column_text(st, 10)));
        e.text_len = static_cast<uint32_t>(sqlite3_column_int(st, 11));
        e.has_text = static_cast<uint8_t>(sqlite3_column_int(st, 12));
        e.has_vis = static_cast<uint8_t>(sqlite3_column_int(st, 13));
        e.prev_bayan_class = static_cast<uint8_t>(sqlite3_column_int(st, 14));
        e.dhash64 = static_cast<uint64_t>(sqlite3_column_int64(st, 15));
        e.phash64 = static_cast<uint64_t>(sqlite3_column_int64(st, 16));
        if (e.has_text && sqlite3_column_bytes(st, 17) == static_cast<int>(sizeof(float) * EMB_DIM)) {
            std::memcpy(e.text_emb.data(), sqlite3_column_blob(st, 17), sizeof(float) * EMB_DIM);
        }
        if (e.has_vis && sqlite3_column_bytes(st, 18) == static_cast<int>(sizeof(float) * EMB_DIM)) {
            std::memcpy(e.vis_emb.data(), sqlite3_column_blob(st, 18), sizeof(float) * EMB_DIM);
        }
        ring_.push_back(std::move(e));
    }
    sqlite3_finalize(st);
    return ring_.size();
}

void CacheStore::insert(const CachedEntry& entry, bool persist_db) {
    std::lock_guard<std::mutex> lk(mu_);
    ring_.push_back(entry);
    if (persist_db && db_) {
        const char* sql =
            "INSERT OR REPLACE INTO posts "
            "(chat_id,msg_id,ts,from_id,fwd_chat_id,fwd_msg_id,media_group_id,"
            "text_sha16,file_unique_id,canon_prefix,urls_joined,text_len,has_text,has_vis,"
            "prev_bayan_class,dhash64,phash64,text_emb,vis_emb) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)";
        sqlite3_stmt* st = nullptr;
        if (sqlite3_prepare_v2(db_, sql, -1, &st, nullptr) == SQLITE_OK) {
            std::string uj = join_urls(entry.canonical_urls);
            sqlite3_bind_int64(st, 1, entry.chat_id);
            sqlite3_bind_int64(st, 2, entry.msg_id);
            sqlite3_bind_int64(st, 3, entry.ts);
            sqlite3_bind_int64(st, 4, entry.from_id);
            sqlite3_bind_int64(st, 5, entry.fwd_chat_id);
            sqlite3_bind_int64(st, 6, entry.fwd_msg_id);
            sqlite3_bind_text(st, 7, entry.media_group_id.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_text(st, 8, entry.text_sha16.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_text(st, 9, entry.file_unique_id.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_text(st, 10, entry.canon_prefix.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_text(st, 11, uj.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_int(st, 12, static_cast<int>(entry.text_len));
            sqlite3_bind_int(st, 13, entry.has_text);
            sqlite3_bind_int(st, 14, entry.has_vis);
            sqlite3_bind_int(st, 15, entry.prev_bayan_class);
            sqlite3_bind_int64(st, 16, static_cast<int64_t>(entry.dhash64));
            sqlite3_bind_int64(st, 17, static_cast<int64_t>(entry.phash64));
            if (entry.has_text) {
                sqlite3_bind_blob(st, 18, entry.text_emb.data(), sizeof(float) * EMB_DIM, SQLITE_TRANSIENT);
            } else {
                sqlite3_bind_null(st, 18);
            }
            if (entry.has_vis) {
                sqlite3_bind_blob(st, 19, entry.vis_emb.data(), sizeof(float) * EMB_DIM, SQLITE_TRANSIENT);
            } else {
                sqlite3_bind_null(st, 19);
            }
            sqlite3_step(st);
            sqlite3_finalize(st);
        }
    }
}

void CacheStore::prune(int64_t now_ts) {
    std::lock_guard<std::mutex> lk(mu_);
    int64_t cutoff = now_ts - SEVEN_DAYS_SEC;
    while (!ring_.empty() && ring_.front().ts < cutoff) {
        ring_.pop_front();
    }
}

bool CacheStore::has_vis_for_file_unique_id(const std::string& file_unique_id) const {
    if (file_unique_id.empty()) return false;
    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = ring_.rbegin(); it != ring_.rend(); ++it) {
        if (it->has_vis && it->file_unique_id == file_unique_id) {
            return true;
        }
    }
    return false;
}

bool CacheStore::lookup_vis_by_file_unique_id(
    const std::string& file_unique_id,
    std::array<float, EMB_DIM>& out_emb,
    uint64_t& out_dhash,
    uint64_t& out_phash,
    uint16_t& out_aspect_q8) const {
    if (file_unique_id.empty()) return false;
    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = ring_.rbegin(); it != ring_.rend(); ++it) {
        if (it->has_vis && it->file_unique_id == file_unique_id) {
            float n2 = dot_f32_f32(it->vis_emb.data(), it->vis_emb.data(), EMB_DIM);
            if (n2 > 0.25f) {
                out_emb = it->vis_emb;
                out_dhash = it->dhash64;
                out_phash = it->phash64;
                out_aspect_q8 = it->aspect_q8;
                return true;
            }
        }
    }
    return false;
}

bool CacheStore::lookup_vis_by_perceptual(
    uint64_t dhash64, uint64_t phash64, uint16_t aspect_q8,
    std::array<float, EMB_DIM>& out_emb) const {
    if (dhash64 == 0 || phash64 == 0) return false;
    int dp = __builtin_popcountll(dhash64);
    int pp = __builtin_popcountll(phash64);
    // Reject degenerate flat/solid images
    if (dp < 8 || dp > 56 || pp < 8 || pp > 56) return false;

    std::lock_guard<std::mutex> lk(mu_);
    const CachedEntry* best = nullptr;
    int best_score = 1000;
    for (auto it = ring_.rbegin(); it != ring_.rend(); ++it) {
        const auto& e = *it;
        if (!e.has_vis || e.vis_origin != 0 || e.dhash64 == 0 || e.phash64 == 0) continue;
        if (aspect_q8 != 0 && e.aspect_q8 != 0) {
            int diff = std::abs(static_cast<int>(aspect_q8) - static_cast<int>(e.aspect_q8));
            if (diff * 100 > static_cast<int>(e.aspect_q8) * 8) continue; // >8% aspect change -> run DINOv2
        }
        int hd = __builtin_popcountll(dhash64 ^ e.dhash64);
        if (hd > 2) continue;
        int hp = __builtin_popcountll(phash64 ^ e.phash64);
        if (hp > 3) continue;
        int sc = hd * 2 + hp;
        if (sc < best_score) {
            float n2 = dot_f32_f32(e.vis_emb.data(), e.vis_emb.data(), EMB_DIM);
            if (n2 > 0.25f) {
                best_score = sc;
                best = &e;
                if (sc == 0) break;
            }
        }
    }
    if (!best) return false;
    out_emb = best->vis_emb;
    return true;
}

bool CacheStore::lookup_text_by_exact(
    const std::string& text_sha16, uint32_t text_len, const std::string& canon_prefix,
    std::array<float, EMB_DIM>& out_emb) const {
    if (text_sha16.empty() || text_len == 0) return false;
    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = ring_.rbegin(); it != ring_.rend(); ++it) {
        const auto& e = *it;
        if (e.has_text && e.text_len == text_len && e.text_sha16 == text_sha16 &&
            e.canon_prefix == canon_prefix) {
            float n2 = dot_f32_f32(e.text_emb.data(), e.text_emb.data(), EMB_DIM);
            if (n2 > 0.25f) {
                out_emb = e.text_emb;
                return true;
            }
        }
    }
    return false;
}

std::vector<CandidateMatch> CacheStore::search_7d(
    const LogicalPost& post,
    const float* text_emb, bool has_text,
    const float* vis_emb, bool has_vis,
    SearchStats& out_stats,
    double same_sender_grace_sec) const {
    std::lock_guard<std::mutex> lk(mu_);
    out_stats = SearchStats{};
    out_stats.last_dt = static_cast<double>(SEVEN_DAYS_SEC);

    std::vector<CandidateMatch> all;
    std::unordered_set<int64_t> match_authors;

    for (const auto& e : ring_) {
        if (post.chat_id != 0 && e.chat_id != 0 && e.chat_id != post.chat_id) continue;
        if (e.msg_id == post.msg_id && post.msg_id != 0) continue;
        if (!post.media_group_id.empty() && e.media_group_id == post.media_group_id) continue;

        double dt = static_cast<double>(post.ts - e.ts);
        if (dt < 0.0 || dt > static_cast<double>(SEVEN_DAYS_SEC)) continue;

        bool same_sender = (post.from_id != 0 && e.from_id == post.from_id);
        // Same-user rapid double-tap grace (disabled when same_sender_grace_sec <= 0)
        if (same_sender && same_sender_grace_sec > 0.0 && dt < same_sender_grace_sec) continue;

        float cos_t = (has_text && e.has_text && text_emb) ? dot_f32_f32(text_emb, e.text_emb.data(), EMB_DIM) : 0.0f;
        float cos_v = (has_vis && e.has_vis && vis_emb) ? dot_f32_f32(vis_emb, e.vis_emb.data(), EMB_DIM) : 0.0f;
        float psim = 0.0f;
        if (has_vis && e.has_vis && post.dhash64 != 0 && e.dhash64 != 0) {
            psim = std::max(hamming_sim64(post.dhash64, e.dhash64),
                            (post.phash64 && e.phash64) ? hamming_sim64(post.phash64, e.phash64) : 0.0f);
        }

        bool ex_txt = (!post.text_sha16.empty() && post.text_sha16 == e.text_sha16);
        bool ex_med = (!post.file_unique_id.empty() && post.file_unique_id == e.file_unique_id);
        bool same_fwd_ch = (post.fwd_chat_id != 0 && post.fwd_chat_id == e.fwd_chat_id);
        bool same_fwd_id = (same_fwd_ch && post.fwd_msg_id != 0 && post.fwd_msg_id == e.fwd_msg_id);
        bool url_m = false;
        if (!post.canonical_urls.empty() && !e.canonical_urls.empty()) {
            for (const auto& u1 : post.canonical_urls) {
                for (const auto& u2 : e.canonical_urls) {
                    if (u1 == u2) { url_m = true; break; }
                }
                if (url_m) break;
            }
        }

        // URL-only / stub-caption guardrail: if a post is primarily a link (short non-URL canon_text < 55 bytes)
        // and both posts carry DIFFERENT canonical URLs, do NOT treat URL-format similarity as a text duplicate!
        if (!url_m && !post.canonical_urls.empty() && !e.canonical_urls.empty() &&
            (post.canon_text.size() < 55 || e.canon_prefix.size() < 55)) {
            cos_t = 0.0f;
            ex_txt = false;
        }
        // Also if post has URLs and almost no real non-URL text (< 25 bytes), require exact URL or visual match
        if (!url_m && !post.canonical_urls.empty() && post.canon_text.size() < 25) {
            cos_t = 0.0f;
            ex_txt = false;
        }

        float sim_comb = 0.0f;
        if (has_text && e.has_text && has_vis && e.has_vis) {
            sim_comb = std::max(cos_t, cos_v) + 0.15f * std::min(cos_t, cos_v);
        } else if (has_text && e.has_text) {
            sim_comb = cos_t;
        } else if (has_vis && e.has_vis) {
            sim_comb = cos_v;
        }
        float effective_sim = std::max({sim_comb, ex_txt ? 1.0f : 0.0f, ex_med ? 1.0f : 0.0f,
                                        same_fwd_id ? 1.0f : 0.0f, url_m ? 1.0f : 0.0f});

        if (cos_t > out_stats.max_cos_t) out_stats.max_cos_t = cos_t;
        if (cos_v > out_stats.max_cos_v) out_stats.max_cos_v = cos_v;
        if (psim > out_stats.max_phash_sim) out_stats.max_phash_sim = psim;

        if (effective_sim >= 0.75f) out_stats.cnt_75++;
        if (effective_sim >= 0.82f) {
            out_stats.cnt_82++;
            out_stats.has_match = true;
            if (dt <= 3600.0) out_stats.cnt_1h++;
            if (dt <= 86400.0) out_stats.cnt_24h++;
            if (dt <= 3.0 * 86400.0) out_stats.cnt_72h++;
            match_authors.insert(e.from_id);
            if (dt > out_stats.first_dt) out_stats.first_dt = dt;
            if (dt < out_stats.last_dt) out_stats.last_dt = dt;
        }
        if (effective_sim >= 0.88f) out_stats.cnt_88++;
        if (effective_sim >= 0.94f) out_stats.cnt_94++;

        // Only keep plausible candidates to sort
        if (effective_sim >= 0.45f || psim >= 0.82f || all.size() < TOP_K) {
            CandidateMatch cm;
            cm.msg_id = e.msg_id;
            cm.ts = e.ts;
            cm.rank_score = effective_sim;
            cm.cos_t = cos_t;
            cm.cos_v = cos_v;
            cm.phash_sim = psim;
            cm.exact_text = ex_txt;
            cm.exact_media = ex_med;
            cm.url_match = url_m;
            cm.same_fwd_channel = same_fwd_ch;
            cm.same_fwd_msg_id = same_fwd_id;
            cm.same_sender = same_sender;
            cm.dt_sec = dt;
            cm.has_text = e.has_text;
            cm.has_vis = e.has_vis;
            cm.text_len = e.text_len;
            cm.entry = &e;
            all.push_back(cm);
        }
    }

    out_stats.distinct_authors = static_cast<int>(match_authors.size());
    if (!out_stats.has_match) out_stats.last_dt = 0.0;

    std::sort(all.begin(), all.end(), [](const CandidateMatch& a, const CandidateMatch& b) {
        return a.rank_score > b.rank_score;
    });
    if (all.size() > TOP_K) all.resize(TOP_K);

    // Compute trigram Jaccard only for Top-K winners
    for (auto& cm : all) {
        if (cm.entry && !post.canon_text.empty() && !cm.entry->canon_prefix.empty()) {
            cm.trigram_jacc = trigram_jaccard(post.canon_text, cm.entry->canon_prefix);
        }
    }
    return all;
}

size_t CacheStore::ram_size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return ring_.size();
}

int64_t CacheStore::get_meta_i64(const std::string& key, int64_t def) {
    if (!db_) return def;
    sqlite3_stmt* st = nullptr;
    if (sqlite3_prepare_v2(db_, "SELECT v FROM meta WHERE k=?", -1, &st, nullptr) != SQLITE_OK) return def;
    sqlite3_bind_text(st, 1, key.c_str(), -1, SQLITE_TRANSIENT);
    int64_t out = def;
    if (sqlite3_step(st) == SQLITE_ROW) out = sqlite3_column_int64(st, 0);
    sqlite3_finalize(st);
    return out;
}

void CacheStore::set_meta_i64(const std::string& key, int64_t val) {
    if (!db_) return;
    sqlite3_stmt* st = nullptr;
    if (sqlite3_prepare_v2(db_, "INSERT OR REPLACE INTO meta(k,v) VALUES(?,?)", -1, &st, nullptr) != SQLITE_OK) return;
    sqlite3_bind_text(st, 1, key.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int64(st, 2, val);
    sqlite3_step(st);
    sqlite3_finalize(st);
}

} // namespace bayan
