#include "classifier.hpp"
#include "image_ops.hpp"
#include "text_normalizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace bayan {

BayanResult BayanClassifier::classify(LogicalPost& post, bool ingest_after, float tau_override,
                                      double same_sender_grace_sec) {
    using Clock = std::chrono::steady_clock;
    auto t_start = Clock::now();

    BayanResult res;
    post.clean_text = clean_neural_text(post.raw_text);
    post.canon_text = canonical_text(post.raw_text);
    post.text_sha16 = hash16_hex(post.canon_text);
    if (post.canonical_urls.empty() && !post.raw_text.empty()) {
        post.canonical_urls = extract_canonical_urls(post.raw_text);
    }

    bool has_text = post.canon_text.size() >= 12 || !post.canonical_urls.empty();
    bool has_vis = false;
    uint8_t vis_origin = 0;

    alignas(16) std::array<float, EMB_DIM> text_emb{};
    alignas(16) std::array<float, EMB_DIM> vis_emb{};

    if (post.has_image) {
        auto t0 = Clock::now();
        // Stage-0a: Exact file_unique_id fast-path (skips download, decode, resize & DINOv2!)
        if (!post.file_unique_id.empty() &&
            cache_.lookup_vis_by_file_unique_id(post.file_unique_id, vis_emb,
                                                post.dhash64, post.phash64, post.aspect_q8)) {
            has_vis = true;
            vis_origin = 0;
        } else if (!post.image_bytes.empty()) {
            DecodedImage img;
            if (decode_image_memory(post.image_bytes.data(), post.image_bytes.size(), img)) {
                post.dhash64 = compute_dhash64(img);
                post.phash64 = compute_phash64(img);
                post.aspect_q8 = compute_aspect_q8(img.width, img.height);
                // Stage-0b: Perceptual dHash+pHash fast-path (skips resize & DINOv2 on re-encoded/resized reposts!)
                if (cache_.lookup_vis_by_perceptual(post.dhash64, post.phash64, post.aspect_q8, vis_emb)) {
                    has_vis = true;
                    vis_origin = 1;
                } else {
                    std::vector<float> chw(3 * 224 * 224);
                    preprocess_image_224_chw(img, chw.data());
                    engine_.encode_image_chw(chw.data(), vis_emb.data());
                    has_vis = true;
                    vis_origin = 0;
                }
            }
            // Cross-modal / Cross-lingual OCR for text screenshots (e.g. EN tweet screenshot <-> RU TG repost!)
            if (post.canon_text.size() < 40) {
                std::string ocr = extract_image_ocr_text(post.image_bytes.data(), post.image_bytes.size());
                if (!ocr.empty()) {
                    if (!post.raw_text.empty()) post.raw_text += " ";
                    post.raw_text += ocr;
                    post.clean_text = clean_neural_text(post.raw_text);
                    post.canon_text = canonical_text(post.raw_text);
                    post.text_sha16 = hash16_hex(post.canon_text);
                    auto ocr_urls = extract_canonical_urls(ocr);
                    if (!ocr_urls.empty()) {
                        post.canonical_urls.insert(post.canonical_urls.end(), ocr_urls.begin(), ocr_urls.end());
                        std::sort(post.canonical_urls.begin(), post.canonical_urls.end());
                        post.canonical_urls.erase(std::unique(post.canonical_urls.begin(), post.canonical_urls.end()),
                                                  post.canonical_urls.end());
                    }
                    has_text = post.canon_text.size() >= 12 || !post.canonical_urls.empty();
                }
            }
        }
        res.latency_vis_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }

    if (has_text) {
        auto t0 = Clock::now();
        std::string cpref = post.canon_text.substr(0, 300);
        if (!cache_.lookup_text_by_exact(post.text_sha16, static_cast<uint32_t>(post.clean_text.size()),
                                         cpref, text_emb)) {
            engine_.encode_text(post.clean_text, text_emb.data(), 256);
        }
        res.latency_text_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }

    if (!has_text && !has_vis) {
        res.reason = "empty_or_too_short";
        res.latency_total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
        return res;
    }

    // 7-day rolling cache search + BayanFusionHead
    auto th0 = Clock::now();
    CacheStore::SearchStats stats;
    auto cands = cache_.search_7d(post, has_text ? text_emb.data() : nullptr, has_text,
                                  has_vis ? vis_emb.data() : nullptr, has_vis, stats,
                                  same_sender_grace_sec);

    if (!cands.empty()) {
        res.best_match_msg_id = cands[0].msg_id;
        res.best_match_dt_sec = cands[0].dt_sec;
        res.best_cos_t = cands[0].cos_t;
        res.best_cos_v = cands[0].cos_v;
        res.repeats_7d = stats.cnt_82;

        // Build exact BayanFusionHead input matching Python 01_mine_and_train.py
        const double log_7d = std::log1p(static_cast<double>(SEVEN_DAYS_SEC));
        FusionHead::Input hin;
        hin.e_t_q = text_emb.data();
        hin.e_v_q = vis_emb.data();
        hin.has_t_q = has_text ? 1.0f : 0.0f;
        hin.has_v_q = has_vis ? 1.0f : 0.0f;

        for (size_t i = 0; i < cands.size() && i < TOP_K; ++i) {
            const auto& c = cands[i];
            hin.valid_mask[i] = 1.0f;
            hin.e_t_k[i] = (c.entry && c.has_text) ? c.entry->text_emb.data() : nullptr;
            hin.e_v_k[i] = (c.entry && c.has_vis) ? c.entry->vis_emb.data() : nullptr;
            hin.has_t_k[i] = c.has_text ? 1.0f : 0.0f;
            hin.has_v_k[i] = c.has_vis ? 1.0f : 0.0f;

            double dt = std::clamp(c.dt_sec, 0.0, static_cast<double>(SEVEN_DAYS_SEC));
            double dt_log = std::log1p(dt) / log_7d;
            double dt_days = dt / static_cast<double>(SEVEN_DAYS_SEC);
            float* pf = hin.pair_feats[i];
            pf[0] = c.cos_t;
            pf[1] = c.cos_v;
            pf[2] = std::max(c.cos_t, c.cos_v);
            pf[3] = c.exact_text ? 1.0f : 0.0f;
            pf[4] = c.exact_media ? 1.0f : 0.0f;
            pf[5] = c.phash_sim;
            pf[6] = c.trigram_jacc;
            pf[7] = c.url_match ? 1.0f : 0.0f;
            pf[8] = c.same_fwd_channel ? 1.0f : 0.0f;
            pf[9] = c.same_fwd_msg_id ? 1.0f : 0.0f;
            pf[10] = c.same_sender ? 1.0f : 0.0f;
            pf[11] = static_cast<float>(dt_log);
            pf[12] = static_cast<float>(dt_days);
            pf[13] = static_cast<float>(std::sin(3.14159265358979323846 * dt_log));
            pf[14] = static_cast<float>(std::cos(3.14159265358979323846 * dt_log));
            pf[15] = (dt < 600.0) ? 1.0f : 0.0f;
            pf[16] = (dt < 86400.0) ? 1.0f : 0.0f;
            pf[17] = (dt >= 3.0 * 86400.0) ? 1.0f : 0.0f;
            pf[18] = hin.has_t_q;
            pf[19] = hin.has_t_k[i];
            pf[20] = hin.has_v_q;
            pf[21] = hin.has_v_k[i];
            uint32_t ql = static_cast<uint32_t>(post.clean_text.size());
            pf[22] = static_cast<float>(std::min(ql, c.text_len)) /
                     static_cast<float>(std::max({ql, c.text_len, 1u}));
            pf[23] = 1.0f;
        }

        float* g = hin.global_feats;
        g[0] = static_cast<float>(std::log1p(stats.cnt_75));
        g[1] = static_cast<float>(std::log1p(stats.cnt_82));
        g[2] = static_cast<float>(std::log1p(stats.cnt_88));
        g[3] = static_cast<float>(std::log1p(stats.cnt_94));
        g[4] = static_cast<float>(std::log1p(stats.cnt_1h));
        g[5] = static_cast<float>(std::log1p(stats.cnt_24h));
        g[6] = static_cast<float>(std::log1p(stats.cnt_72h));
        g[7] = static_cast<float>(std::log1p(stats.distinct_authors));
        g[8] = stats.max_cos_t;
        g[9] = stats.max_cos_v;
        g[10] = stats.max_phash_sim;
        g[11] = stats.has_match ? static_cast<float>(std::log1p(stats.first_dt) / log_7d) : 0.0f;
        g[12] = stats.has_match ? static_cast<float>(std::log1p(stats.last_dt) / log_7d) : 0.0f;
        g[13] = post.is_forwarded ? 1.0f : 0.0f;
        g[14] = static_cast<float>(std::min<size_t>(post.clean_text.size(), 1000)) / 1000.0f;
        g[15] = 1.0f;

        engine_.predict_head(hin, res.logits, res.probs);
        res.p_bayan = 1.0f - res.probs[0];

        float tau = (tau_override > 0.0f) ? tau_override : engine_.head().tau_bayan();
        // Precision-first guardrail: trigger only when neural probability >= tau AND real evidence exists
        bool strong_evidence = cands[0].exact_text || cands[0].exact_media || cands[0].url_match ||
                               cands[0].same_fwd_msg_id || cands[0].cos_t >= 0.86f ||
                               cands[0].cos_v >= 0.86f || cands[0].phash_sim >= 0.90f;

        // Cross-lingual (EN <-> RU) high-confidence semantic match (e.g. EN X screenshot -> RU TG repost):
        // trigram_jacc is ~0 across Latin/Cyrillic alphabets, lowering raw head score despite cos_t >= 0.91.
        auto is_mostly_latin = [](const std::string& s) {
            int lat = 0, cyr = 0;
            for (size_t i = 0; i < s.size(); ++i) {
                unsigned char c = static_cast<unsigned char>(s[i]);
                if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) ++lat;
                else if ((c == 0xD0 || c == 0xD1) && i + 1 < s.size()) { ++cyr; ++i; }
            }
            return (lat + cyr >= 20) && (lat * 3 > (lat + cyr) * 2);
        };
        auto is_mostly_cyrillic = [](const std::string& s) {
            int lat = 0, cyr = 0;
            for (size_t i = 0; i < s.size(); ++i) {
                unsigned char c = static_cast<unsigned char>(s[i]);
                if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) ++lat;
                else if ((c == 0xD0 || c == 0xD1) && i + 1 < s.size()) { ++cyr; ++i; }
            }
            return (lat + cyr >= 20) && (cyr * 3 > (lat + cyr) * 2);
        };
        bool cross_script = cands[0].entry &&
            ((is_mostly_latin(post.canon_text) && is_mostly_cyrillic(cands[0].entry->canon_prefix)) ||
             (is_mostly_cyrillic(post.canon_text) && is_mostly_latin(cands[0].entry->canon_prefix)));
        bool cross_lingual_match = cross_script && cands[0].cos_t >= 0.91f && res.p_bayan >= 0.50f;

        if ((res.p_bayan >= tau && strong_evidence) || cross_lingual_match) {
            // Calibrate severity tier against actual 7-day repeat count & age so first same-day
            // repost gets single 🪗 instead of jumping straight to 🪗🪗 on high cosine confidence.
            int reps = std::max(1, stats.cnt_82);
            double oldest_dt = std::max(cands[0].dt_sec, stats.first_dt);
            if (reps >= 3 || (reps >= 2 && oldest_dt >= 3.0 * 86400.0)) {
                res.cls = BayanClass::GigaBayan;
            } else if (reps >= 2 || oldest_dt >= 86400.0) {
                res.cls = BayanClass::SuperBayan;
            } else {
                res.cls = BayanClass::Bayan;
            }
            res.reason = cross_lingual_match && res.p_bayan < tau ? "cross_lingual_bayan" : "neural_bayan";
        } else {
            res.cls = BayanClass::Norm;
            res.gated_out = (res.p_bayan >= 0.50f);
            res.reason = res.gated_out ? "gated_precision_guardrail" : "fresh";
        }
    } else {
        res.reason = "no_candidates_7d";
    }
    res.latency_head_ms = std::chrono::duration<double, std::milli>(Clock::now() - th0).count();

    if (ingest_after) {
        CachedEntry ce;
        ce.chat_id = post.chat_id;
        ce.msg_id = post.msg_id;
        ce.ts = post.ts;
        ce.from_id = post.from_id;
        ce.fwd_chat_id = post.fwd_chat_id;
        ce.fwd_msg_id = post.fwd_msg_id;
        ce.media_group_id = post.media_group_id;
        ce.text_sha16 = post.text_sha16;
        ce.file_unique_id = post.file_unique_id;
        ce.canon_prefix = post.canon_text.substr(0, 300);
        ce.canonical_urls = post.canonical_urls;
        ce.text_len = static_cast<uint32_t>(post.clean_text.size());
        ce.has_text = has_text ? 1 : 0;
        ce.has_vis = has_vis ? 1 : 0;
        ce.prev_bayan_class = static_cast<uint8_t>(res.cls);
        ce.vis_origin = vis_origin;
        ce.aspect_q8 = post.aspect_q8;
        ce.dhash64 = post.dhash64;
        ce.phash64 = post.phash64;
        if (has_text) ce.text_emb = text_emb;
        if (has_vis) ce.vis_emb = vis_emb;
        cache_.insert(ce, true);
    }

    res.latency_total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
    return res;
}

} // namespace bayan
