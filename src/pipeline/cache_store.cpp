#include "cache_store.hpp"
#include "image_ops.hpp"
#include "text_normalizer.hpp"
#include "../engine/gemm_kernels.hpp"
#include "../../third_party/sqlite3.h"

#include <algorithm>
#include <cmath>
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
        PRAGMA busy_timeout=3000;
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
    // Backwards-compatible v2 & v3 schema migrations (ignore error when column already exists)
    const char* migrations[] = {
        "ALTER TABLE posts ADD COLUMN cap_kind INTEGER NOT NULL DEFAULT 0;",
        "ALTER TABLE posts ADD COLUMN ocr_tier INTEGER NOT NULL DEFAULT 0;",
        "ALTER TABLE posts ADD COLUMN ocr_mean_conf REAL NOT NULL DEFAULT 0.0;",
        "ALTER TABLE posts ADD COLUMN ocr_body_prefix TEXT NOT NULL DEFAULT '';",
        "ALTER TABLE posts ADD COLUMN has_ocr INTEGER NOT NULL DEFAULT 0;",
        "ALTER TABLE posts ADD COLUMN ocr_emb BLOB;",
        "ALTER TABLE posts ADD COLUMN aspect_q8 INTEGER NOT NULL DEFAULT 0;",
        "ALTER TABLE posts ADD COLUMN media_kind INTEGER NOT NULL DEFAULT 0;",
        "ALTER TABLE posts ADD COLUMN is_forwarded INTEGER NOT NULL DEFAULT 0;",
        "ALTER TABLE posts ADD COLUMN is_reply INTEGER NOT NULL DEFAULT 0;",
        "ALTER TABLE posts ADD COLUMN news_aux_cls INTEGER NOT NULL DEFAULT 0;",
        "ALTER TABLE posts ADD COLUMN p_is_news REAL NOT NULL DEFAULT 0.65;",
    };
    for (const char* msql : migrations) {
        char* merr = nullptr;
        sqlite3_exec(db_, msql, nullptr, nullptr, &merr);
        if (merr) sqlite3_free(merr);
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
    rings_.clear();
    const char* sql =
        "SELECT chat_id, msg_id, ts, from_id, fwd_chat_id, fwd_msg_id, media_group_id, "
        "text_sha16, file_unique_id, canon_prefix, urls_joined, text_len, has_text, has_vis, "
        "prev_bayan_class, dhash64, phash64, text_emb, vis_emb, "
        "cap_kind, ocr_tier, ocr_mean_conf, ocr_body_prefix, has_ocr, ocr_emb, aspect_q8, "
        "media_kind, is_forwarded, is_reply, news_aux_cls, p_is_news "
        "FROM posts WHERE ts >= ? ORDER BY ts ASC, msg_id ASC";
    sqlite3_stmt* st = nullptr;
    if (sqlite3_prepare_v2(db_, sql, -1, &st, nullptr) != SQLITE_OK) return 0;
    sqlite3_bind_int64(st, 1, now_ts - SEVEN_DAYS_SEC);
    size_t total = 0;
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
        e.cap_kind = static_cast<uint8_t>(sqlite3_column_int(st, 19));
        if (e.cap_kind == 0 && e.has_text) {
            e.cap_kind = static_cast<uint8_t>(classify_caption(e.canon_prefix, !e.canonical_urls.empty()));
        }
        e.ocr_tier = static_cast<uint8_t>(sqlite3_column_int(st, 20));
        e.ocr_mean_conf = static_cast<float>(sqlite3_column_double(st, 21));
        if (auto* p = reinterpret_cast<const char*>(sqlite3_column_text(st, 22))) e.ocr_body_prefix = p;
        e.has_ocr = static_cast<uint8_t>(sqlite3_column_int(st, 23));
        if (e.has_ocr && sqlite3_column_bytes(st, 24) == static_cast<int>(sizeof(float) * EMB_DIM)) {
            std::memcpy(e.ocr_emb.data(), sqlite3_column_blob(st, 24), sizeof(float) * EMB_DIM);
        } else {
            e.has_ocr = 0;
        }
        e.aspect_q8 = static_cast<uint16_t>(sqlite3_column_int(st, 25));
        e.media_kind = static_cast<uint8_t>(sqlite3_column_int(st, 26));
        e.is_forwarded = static_cast<uint8_t>(sqlite3_column_int(st, 27));
        if (e.is_forwarded == 0 && e.fwd_chat_id != 0) e.is_forwarded = 1;
        e.is_reply = static_cast<uint8_t>(sqlite3_column_int(st, 28));
        e.news_aux_cls = static_cast<uint8_t>(sqlite3_column_int(st, 29));
        e.p_is_news = static_cast<float>(sqlite3_column_double(st, 30));
        auto& dq = rings_[e.chat_id];
        dq.push_back(std::move(e));
        if (dq.size() > MAX_RING_ENTRIES) dq.pop_front();
        ++total;
    }
    sqlite3_finalize(st);
    return total;
}

size_t CacheStore::rescore_legacy_news_gate(
    const std::function<void(const CachedEntry&, float& out_p_news, uint8_t& out_aux)>& scorer)
{
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<std::tuple<int64_t, int64_t, float, uint8_t>> updates;
    for (auto& [cid, dq] : rings_) {
        for (auto& e : dq) {
            if (std::fabs(e.p_is_news - 0.65f) < 1e-4f) {
                float pn = e.p_is_news;
                uint8_t aux = e.news_aux_cls;
                scorer(e, pn, aux);
                e.p_is_news = pn;
                e.news_aux_cls = aux;
                updates.emplace_back(e.chat_id, e.msg_id, pn, aux);
            }
        }
    }
    if (!updates.empty() && db_) {
        sqlite3_exec(db_, "BEGIN IMMEDIATE;", nullptr, nullptr, nullptr);
        sqlite3_stmt* st = nullptr;
        if (sqlite3_prepare_v2(
                db_,
                "UPDATE posts SET p_is_news=?, news_aux_cls=? WHERE chat_id=? AND msg_id=?",
                -1, &st, nullptr) == SQLITE_OK) {
            for (const auto& [cid, mid, pn, aux] : updates) {
                sqlite3_reset(st);
                sqlite3_bind_double(st, 1, static_cast<double>(pn));
                sqlite3_bind_int(st, 2, static_cast<int>(aux));
                sqlite3_bind_int64(st, 3, cid);
                sqlite3_bind_int64(st, 4, mid);
                sqlite3_step(st);
            }
            sqlite3_finalize(st);
        }
        sqlite3_exec(db_, "COMMIT;", nullptr, nullptr, nullptr);
    }
    return updates.size();
}

void CacheStore::insert(const CachedEntry& entry, bool persist_db) {
    std::lock_guard<std::mutex> lk(mu_);
    auto& dq = rings_[entry.chat_id];
    // Upsert in per-chat ring when edited_message updates an existing (chat_id, msg_id)
    bool updated = false;
    if (entry.msg_id != 0) {
        for (auto it = dq.rbegin(); it != dq.rend(); ++it) {
            if (it->msg_id == entry.msg_id) {
                *it = entry;
                updated = true;
                break;
            }
        }
    }
    if (!updated) {
        dq.push_back(entry);
        while (dq.size() > MAX_RING_ENTRIES) dq.pop_front();
    }

    if (persist_db && db_) {
        const char* sql =
            "INSERT OR REPLACE INTO posts "
            "(chat_id,msg_id,ts,from_id,fwd_chat_id,fwd_msg_id,media_group_id,"
            "text_sha16,file_unique_id,canon_prefix,urls_joined,text_len,has_text,has_vis,"
            "prev_bayan_class,dhash64,phash64,text_emb,vis_emb,"
            "cap_kind,ocr_tier,ocr_mean_conf,ocr_body_prefix,has_ocr,ocr_emb,aspect_q8,"
            "media_kind,is_forwarded,is_reply,news_aux_cls,p_is_news) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)";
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
            sqlite3_bind_int(st, 20, entry.cap_kind);
            sqlite3_bind_int(st, 21, entry.ocr_tier);
            sqlite3_bind_double(st, 22, entry.ocr_mean_conf);
            sqlite3_bind_text(st, 23, entry.ocr_body_prefix.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_int(st, 24, entry.has_ocr);
            if (entry.has_ocr) {
                sqlite3_bind_blob(st, 25, entry.ocr_emb.data(), sizeof(float) * EMB_DIM, SQLITE_TRANSIENT);
            } else {
                sqlite3_bind_null(st, 25);
            }
            sqlite3_bind_int(st, 26, entry.aspect_q8);
            sqlite3_bind_int(st, 27, entry.media_kind);
            sqlite3_bind_int(st, 28, entry.is_forwarded);
            sqlite3_bind_int(st, 29, entry.is_reply);
            sqlite3_bind_int(st, 30, entry.news_aux_cls);
            sqlite3_bind_double(st, 31, entry.p_is_news);
            sqlite3_step(st);
            sqlite3_finalize(st);
        }
    }
}

void CacheStore::prune(int64_t now_ts) {
    std::lock_guard<std::mutex> lk(mu_);
    int64_t cutoff = now_ts - SEVEN_DAYS_SEC;
    for (auto& [cid, dq] : rings_) {
        while (!dq.empty() && dq.front().ts < cutoff) {
            dq.pop_front();
        }
    }
    // Periodically prune >14d rows from SQLite so flash/disk usage never grows unbounded
    if (db_ && (now_ts - last_db_prune_ts_) >= 3600) {
        last_db_prune_ts_ = now_ts;
        sqlite3_stmt* st = nullptr;
        if (sqlite3_prepare_v2(db_, "DELETE FROM posts WHERE ts < ?", -1, &st, nullptr) == SQLITE_OK) {
            sqlite3_bind_int64(st, 1, now_ts - 2 * SEVEN_DAYS_SEC);
            sqlite3_step(st);
            sqlite3_finalize(st);
        }
    }
}

bool CacheStore::has_vis_for_file_unique_id(const std::string& file_unique_id) const {
    if (file_unique_id.empty()) return false;
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& [cid, dq] : rings_) {
        for (auto it = dq.rbegin(); it != dq.rend(); ++it) {
            if (it->has_vis && it->file_unique_id == file_unique_id) {
                return true;
            }
        }
    }
    return false;
}

bool CacheStore::lookup_vis_by_file_unique_id(
    const std::string& file_unique_id,
    std::array<float, EMB_DIM>& out_emb,
    uint64_t& out_dhash,
    uint64_t& out_phash,
    uint16_t& out_aspect_q8,
    OcrQualityTier& out_ocr_tier,
    float& out_ocr_mean_conf,
    std::string& out_ocr_body_prefix,
    bool& out_has_ocr,
    std::array<float, EMB_DIM>& out_ocr_emb) const {
    if (file_unique_id.empty()) return false;
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& [cid, dq] : rings_) {
        for (auto it = dq.rbegin(); it != dq.rend(); ++it) {
            if (it->has_vis && it->file_unique_id == file_unique_id) {
                float n2 = dot_f32_f32(it->vis_emb.data(), it->vis_emb.data(), EMB_DIM);
                if (n2 > 0.25f) {
                    out_emb = it->vis_emb;
                    out_dhash = it->dhash64;
                    out_phash = it->phash64;
                    out_aspect_q8 = it->aspect_q8;
                    out_ocr_tier = static_cast<OcrQualityTier>(it->ocr_tier);
                    out_ocr_mean_conf = it->ocr_mean_conf;
                    out_ocr_body_prefix = it->ocr_body_prefix;
                    out_has_ocr = (it->has_ocr != 0);
                    if (out_has_ocr) out_ocr_emb = it->ocr_emb;
                    return true;
                }
            }
        }
    }
    return false;
}

bool CacheStore::lookup_vis_by_perceptual(
    int64_t chat_id,
    uint64_t dhash64, uint64_t phash64, uint16_t aspect_q8,
    std::array<float, EMB_DIM>& out_emb) const {
    if (dhash64 == 0 || phash64 == 0) return false;
    int dp = __builtin_popcountll(dhash64);
    int pp = __builtin_popcountll(phash64);
    if (dp < 8 || dp > 56 || pp < 8 || pp > 56) return false;

    std::lock_guard<std::mutex> lk(mu_);
    auto rit = rings_.find(chat_id);
    if (rit == rings_.end()) return false;
    const auto& dq = rit->second;

    const CachedEntry* best = nullptr;
    int best_score = 1000;
    for (auto it = dq.rbegin(); it != dq.rend(); ++it) {
        const auto& e = *it;
        if (!e.has_vis || e.vis_origin != 0 || e.dhash64 == 0 || e.phash64 == 0) continue;
        if (aspect_q8 != 0 && e.aspect_q8 != 0) {
            int diff = std::abs(static_cast<int>(aspect_q8) - static_cast<int>(e.aspect_q8));
            if (diff * 100 > static_cast<int>(e.aspect_q8) * 5) continue;
        }
        // Tightened: hd==0 && hp<=1 prevents same-template X-tweet perceptual collisions!
        int hd = __builtin_popcountll(dhash64 ^ e.dhash64);
        if (hd > 0) continue;
        int hp = __builtin_popcountll(phash64 ^ e.phash64);
        if (hp > 1) continue;
        int sc = hp;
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

bool CacheStore::find_best_d4_match(
    int64_t chat_id, int64_t now_ts, int64_t exclude_msg_id,
    const std::string& media_group_id,
    const uint64_t phash_d4[8],
    int& out_d4_idx, bool& out_invert, float& out_sim) const {
    out_d4_idx = 0;
    out_invert = false;
    out_sim = 0.0f;
    if (phash_d4[0] == 0) return false;
    int pp0 = __builtin_popcountll(phash_d4[0]);
    if (pp0 < 8 || pp0 > 56) return false;

    std::lock_guard<std::mutex> lk(mu_);
    auto rit = rings_.find(chat_id);
    if (rit == rings_.end()) return false;
    const auto& dq = rit->second;

    for (const auto& e : dq) {
        if (exclude_msg_id != 0 && e.msg_id == exclude_msg_id) continue;
        if (!media_group_id.empty() && e.media_group_id == media_group_id) continue;
        if (!e.has_vis || e.phash64 == 0) continue;
        double dt = static_cast<double>(now_ts - e.ts);
        if (dt < 0.0 || dt > static_cast<double>(SEVEN_DAYS_SEC)) continue;
        int ep = __builtin_popcountll(e.phash64);
        if (ep < 8 || ep > 56) continue;

        for (int k = 0; k < 8; ++k) {
            float s_norm = hamming_sim64(phash_d4[k], e.phash64);
            if (s_norm > out_sim) {
                out_sim = s_norm;
                out_d4_idx = k;
                out_invert = false;
            }
            float s_inv = hamming_sim64(~phash_d4[k], e.phash64);
            if (s_inv > out_sim) {
                out_sim = s_inv;
                out_d4_idx = k;
                out_invert = true;
            }
        }
    }
    return out_sim > 0.0f;
}

bool CacheStore::lookup_text_by_exact(
    const std::string& text_sha16, uint32_t text_len, const std::string& canon_prefix,
    std::array<float, EMB_DIM>& out_emb) const {
    if (text_sha16.empty() || text_len == 0) return false;
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& [cid, dq] : rings_) {
        for (auto it = dq.rbegin(); it != dq.rend(); ++it) {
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
    }
    return false;
}

std::vector<CandidateMatch> CacheStore::search_7d(
    const LogicalPost& post,
    const float* text_emb, bool has_text,
    const float* vis_emb, bool has_vis,
    const float* ocr_emb, bool has_ocr,
    SearchStats& out_stats,
    double same_sender_grace_sec) const {
    std::lock_guard<std::mutex> lk(mu_);
    out_stats = SearchStats{};
    out_stats.last_dt = static_cast<double>(SEVEN_DAYS_SEC);

    auto rit = rings_.find(post.chat_id);
    if (rit == rings_.end()) {
        out_stats.last_dt = 0.0;
        return {};
    }
    const auto& dq = rit->second;

    std::vector<CandidateMatch> all;
    std::unordered_set<int64_t> match_authors;
    std::unordered_set<std::string> dup_media_groups;
    std::unordered_set<int64_t> dup_parent_msgs;

    for (const auto& e : dq) {
        if (e.chat_id != post.chat_id) continue;
        if (e.msg_id == post.msg_id && post.msg_id != 0) continue;
        if (!post.media_group_id.empty() && e.media_group_id == post.media_group_id) continue;

        double dt = static_cast<double>(post.ts - e.ts);
        if (dt < 0.0 || dt > static_cast<double>(SEVEN_DAYS_SEC)) continue;

        bool same_sender = (post.from_id != 0 && e.from_id == post.from_id);
        if (same_sender && same_sender_grace_sec > 0.0 && dt < same_sender_grace_sec) continue;

        float cos_t = (has_text && e.has_text && text_emb)
                          ? dot_f32_f32(text_emb, e.text_emb.data(), EMB_DIM) : 0.0f;
        float cos_v = (has_vis && e.has_vis && vis_emb)
                          ? dot_f32_f32(vis_emb, e.vis_emb.data(), EMB_DIM) : 0.0f;
        float cos_ocr = (has_ocr && e.has_ocr && ocr_emb)
                            ? dot_f32_f32(ocr_emb, e.ocr_emb.data(), EMB_DIM) : 0.0f;

        // Cross-modal similarity: ONLY Editorial user text with non-empty canon_text <-> Usable+ OCR
        float cos_xm = 0.0f;
        if (has_text && post.cap_kind == CaptionKind::Editorial && !post.canon_text.empty() &&
            text_emb && e.has_ocr &&
            e.ocr_tier >= static_cast<uint8_t>(OcrQualityTier::Usable)) {
            cos_xm = std::max(cos_xm, dot_f32_f32(text_emb, e.ocr_emb.data(), EMB_DIM));
        }
        if (has_ocr && post.ocr_tier >= OcrQualityTier::Usable && ocr_emb && e.has_text &&
            e.cap_kind == static_cast<uint8_t>(CaptionKind::Editorial) && !e.canon_prefix.empty()) {
            cos_xm = std::max(cos_xm, dot_f32_f32(ocr_emb, e.text_emb.data(), EMB_DIM));
        }

        float psim = 0.0f;
        if (has_vis && e.has_vis) {
            const bool has_dct = (post.phash64 != 0 && e.phash64 != 0);
            float dct_sim = 0.0f;
            if (has_dct) {
                float sim_raw = hamming_sim64(post.phash64, e.phash64);
                float sim_inv = hamming_sim64(~post.phash64, e.phash64);
                // Only treat inverted pHash as color-inversion when strongly close (>= 0.78, <=14/64 bits, p<1e-6);
                // otherwise dark-vs-light polarity noise (e.g. 0.375 -> 0.625) defeats VETO 1f!
                dct_sim = (sim_inv >= 0.78f && sim_inv > sim_raw) ? sim_inv : sim_raw;
            }
            const float d_sim = (post.dhash64 != 0 && e.dhash64 != 0)
                                    ? hamming_sim64(post.dhash64, e.dhash64)
                                    : 0.0f;
            // Flat/dark-mode UI screenshots collapse dHash to mostly 0 bits, yielding
            // bogus dHash=8..17 collisions even when DCT pHash=34..36 (~0.45 noise).
            // Only let dHash boost psim when DCT pHash corroborates structural similarity.
            if (has_dct) {
                psim = (dct_sim >= 0.65f) ? std::max(dct_sim, d_sim) : dct_sim;
            } else {
                psim = d_sim;
            }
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

        // URL-only / stub-caption guardrail: different URLs + short non-URL text -> never text-match
        if (!url_m && !post.canonical_urls.empty() && !e.canonical_urls.empty() &&
            (post.canon_text.size() < 55 || e.canon_prefix.size() < 55)) {
            cos_t = 0.0f;
            ex_txt = false;
        }
        if (!url_m && !post.canonical_urls.empty() && post.canon_text.size() < 25) {
            cos_t = 0.0f;
            ex_txt = false;
        }
        // Stub/UrlOnly trap guardrail (fixes #5697 vs #1096 and M32-M35!):
        const bool q_stub_or_url = (post.cap_kind == CaptionKind::Stub || post.cap_kind == CaptionKind::UrlOnly);
        const bool k_stub_or_url = (e.cap_kind == static_cast<uint8_t>(CaptionKind::Stub) ||
                                    e.cap_kind == static_cast<uint8_t>(CaptionKind::UrlOnly));
        if ((q_stub_or_url && k_stub_or_url && !(has_vis && e.has_vis && cos_v >= 0.72f)) ||
            (has_vis && e.has_vis && cos_v < 0.72f && (q_stub_or_url || k_stub_or_url) && cos_ocr < 0.88f)) {
            cos_t = 0.0f;
            ex_txt = false;
        }

        float sim_comb = 0.0f;
        float best_text_channel = std::max({cos_t, cos_ocr, cos_xm});
        if ((has_text || has_ocr) && (e.has_text || e.has_ocr) && has_vis && e.has_vis) {
            sim_comb = std::max(best_text_channel, cos_v) + 0.15f * std::min(best_text_channel, cos_v);
        } else if (has_vis && e.has_vis) {
            sim_comb = cos_v;
        } else {
            sim_comb = best_text_channel;
        }
        float effective_sim = std::max({sim_comb, cos_ocr, cos_xm, ex_txt ? 1.0f : 0.0f,
                                        ex_med ? 1.0f : 0.0f, same_fwd_id ? 1.0f : 0.0f,
                                        url_m ? 1.0f : 0.0f});

        if (cos_t > out_stats.max_cos_t) out_stats.max_cos_t = cos_t;
        if (cos_v > out_stats.max_cos_v) out_stats.max_cos_v = cos_v;
        if (cos_ocr > out_stats.max_cos_ocr) out_stats.max_cos_ocr = cos_ocr;
        if (cos_xm > out_stats.max_cos_xm) out_stats.max_cos_xm = cos_xm;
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

        // True duplicate counter immune to USER2-small 0.79-0.91 casual-chat anisotropy & DINOv2 UI anisotropy!
        bool dup_text = ex_txt ||
                        (has_text && e.has_text &&
                         post.cap_kind == CaptionKind::Editorial &&
                         e.cap_kind == static_cast<uint8_t>(CaptionKind::Editorial) &&
                         cos_t >= 0.92f &&
                         !(has_vis && e.has_vis && cos_v < 0.75f));
        bool dup_vis = ex_med ||
                       (has_vis && e.has_vis &&
                        (cos_v >= 0.965f || (cos_v >= 0.90f && psim >= 0.75f)));
        bool dup_ocr = (has_ocr && e.has_ocr &&
                        post.ocr_tier >= OcrQualityTier::Usable &&
                        e.ocr_tier >= static_cast<uint8_t>(OcrQualityTier::Usable) &&
                        cos_ocr >= 0.90f);
        bool dup_xm = (cos_xm >= 0.885f);
        bool is_true_dup = dup_text || dup_vis || dup_ocr || dup_xm || url_m || same_fwd_id;
        if (is_true_dup) {
            bool already_counted = false;
            if (!e.media_group_id.empty()) {
                already_counted = !dup_media_groups.insert(e.media_group_id).second;
            } else {
                int64_t parent_id = (e.msg_id < 0) ? ((-e.msg_id - 1) / 10) : e.msg_id;
                if (parent_id > 0) {
                    already_counted = !dup_parent_msgs.insert(parent_id).second;
                }
            }
            if (!already_counted) {
                out_stats.cnt_dup++;
            }
            if (dt > out_stats.dup_first_dt) out_stats.dup_first_dt = dt;
        }

        if (effective_sim >= 0.45f || psim >= 0.82f || all.size() < TOP_K) {
            CandidateMatch cm;
            cm.msg_id = e.msg_id;
            cm.ts = e.ts;
            cm.rank_score = effective_sim;
            cm.cos_t = cos_t;
            cm.cos_v = cos_v;
            cm.cos_ocr = cos_ocr;
            cm.cos_xm = cos_xm;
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
            cm.has_ocr = e.has_ocr;
            cm.text_len = e.text_len;
            cm.entry = &e;
            all.push_back(cm);
        }
    }

    out_stats.distinct_authors = static_cast<int>(match_authors.size());
    if (!out_stats.has_match) out_stats.last_dt = 0.0;

    std::sort(all.begin(), all.end(), [](const CandidateMatch& a, const CandidateMatch& b) {
        if (std::fabs(a.rank_score - b.rank_score) > 1e-4f) {
            return a.rank_score > b.rank_score;
        }
        return a.ts < b.ts; // Tie-break equal scores to the earliest original post for Proof!
    });
    if (all.size() > TOP_K) all.resize(TOP_K);

    for (auto& cm : all) {
        if (cm.entry && !post.canon_text.empty() && !cm.entry->canon_prefix.empty()) {
            cm.trigram_jacc = trigram_jaccard(post.canon_text, cm.entry->canon_prefix);
        }
    }
    return all;
}

size_t CacheStore::ram_size() const {
    std::lock_guard<std::mutex> lk(mu_);
    size_t total = 0;
    for (const auto& [cid, dq] : rings_) total += dq.size();
    return total;
}

size_t CacheStore::chat_ram_size(int64_t chat_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = rings_.find(chat_id);
    return (it != rings_.end()) ? it->second.size() : 0;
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
