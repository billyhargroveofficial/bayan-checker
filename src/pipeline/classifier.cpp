#include "classifier.hpp"
#include "image_ops.hpp"
#include "text_normalizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace bayan {

namespace {

enum class PolicyVerdict { DeferToHead, ForceBayan, ForceNormVeto };

struct PolicyDecision {
    PolicyVerdict verdict = PolicyVerdict::DeferToHead;
    const char* reason = "defer_head";
    bool suppress_text_in_head = false;
};

// Floor-Guarded Asymmetric Log-Linear News Gate (V3-N10 + V3-N06 Verified-News-Match Rescue):
//   G_0.65(p_q, p_k) = I[min(p_q, p_k) >= floor_eff] * max(p_q, p_k)^0.65 * min(p_q, p_k)^0.35
// Kills asymmetric traps (Math Academy p_q=0.02 colliding with old fwd post p_k=0.92 -> 0.0)
// while preserving cross-modal EN<->RU (0.65, 0.98 -> 0.85) & adversarial #402971 crops!
inline float compute_news_pair_gate(
    float p_q, float p_k, float base_floor,
    const std::array<float, NEWS_AUX_CLASSES>& q_aux_probs,
    bool strong_match_rescue_ok)
{
    const float p_max = std::max(p_q, p_k);
    const float p_min = std::min(p_q, p_k);
    const float p_non_news_hard_aux =
        q_aux_probs[static_cast<size_t>(NewsAuxClass::PersonalVideo)] +
        q_aux_probs[static_cast<size_t>(NewsAuxClass::MathStudy)] +
        q_aux_probs[static_cast<size_t>(NewsAuxClass::UiLeaderboard)];
    // Verified-News-Match Rescue: if the cached original k is high-confidence news (p_k >= 0.78)
    // AND query tightly matches k visually (blurred/recompressed/cropped news image) or lexically
    // (short partial quote) AND query is NOT confidently personal_video / math_study / ui_leaderboard:
    // shift weight toward the verified news original (0.82/0.18) with floor 0.04.
    if (strong_match_rescue_ok && p_k >= 0.78f && p_non_news_hard_aux < 0.70f) {
        if (p_min < 0.04f) return 0.0f;
        return std::pow(std::max(p_max, 1e-6f), 0.82f) * std::pow(std::max(p_min, 1e-6f), 0.18f);
    }
    if (p_min < base_floor) return 0.0f;
    return std::pow(std::max(p_max, 1e-6f), 0.65f) * std::pow(std::max(p_min, 1e-6f), 0.35f);
}

PolicyDecision evaluate_multimodal_policy(
    const LogicalPost& q, const CandidateMatch& cand,
    bool has_news_gate, float tau_news, float tau_news_floor,
    float cos_cap, float cos_ocr, float cos_xm,
    float ocr_wc, float ocr_tc, int ocr_wi, bool same_ocr_script,
    float cap_wc, float cap_tc, int cap_wi, bool same_cap_script,
    float xm_wc, float xm_tc, int xm_wi, bool xm_script_diff,
    float& out_g_news)
{
    const auto* e = cand.entry;
    if (!e) return {};

    const bool both_vis = (q.has_image && e->has_vis);
    const bool either_video =
        (q.media_kind == MediaKind::Video ||
         e->media_kind == static_cast<uint8_t>(MediaKind::Video));

    // Aspect-ratio & visual match checks (computed early for NewsGate rescue & Video guard)
    const bool extreme_aspect =
        (q.aspect_q8 != 0 && (q.aspect_q8 >= 768 || q.aspect_q8 <= 85)) ||
        (e->aspect_q8 != 0 && (e->aspect_q8 >= 768 || e->aspect_q8 <= 85));
    bool aspect_mismatch = false;
    if (q.aspect_q8 > 0 && e->aspect_q8 > 0) {
        uint32_t hi = std::max(q.aspect_q8, e->aspect_q8);
        uint32_t lo = std::min(q.aspect_q8, e->aspect_q8);
        aspect_mismatch = (hi * 100 > lo * 210);
    }
    const bool strong_vis_match = extreme_aspect
        ? ((cand.cos_v >= 0.965f && cand.phash_sim >= 0.66f) || (cand.cos_v >= 0.91f && cand.phash_sim >= 0.78f))
        : ((cand.cos_v >= 0.965f && cand.phash_sim >= 0.60f) ||
           (cand.cos_v >= 0.935f && cand.phash_sim >= 0.65f) ||
           (cand.cos_v >= 0.885f && cand.phash_sim >= 0.72f));

    // Compute News-Only pair gate score
    const float q_news = has_news_gate ? q.p_is_news : 1.0f;
    const float k_news = has_news_gate ? e->p_is_news : 1.0f;
    const bool vis_rescue_ok = !either_video && (
        cand.exact_media || cand.same_fwd_msg_id ||
        (both_vis && (strong_vis_match || (cand.cos_v >= 0.84f && cand.phash_sim >= 0.60f))));
    const bool text_quote_rescue_ok = !both_vis && same_cap_script &&
        cos_cap >= 0.875f && (cap_wc >= 0.45f || cap_tc >= 0.45f);
    out_g_news = has_news_gate
        ? compute_news_pair_gate(q_news, k_news, tau_news_floor, q.news_aux_probs,
                                 vis_rescue_ok || text_quote_rescue_ok)
        : 1.0f;

    // Exact match paths NOW strictly gated by NewsGate!
    if (cand.same_fwd_msg_id) {
        const bool fwd_ch = (q.fwd_chat_id < 0 || q.fwd_type == "channel" || q.fwd_type == "legacy_chat");
        const float req = fwd_ch ? std::min(tau_news * 0.70f, 0.35f) : tau_news;
        if (has_news_gate && out_g_news < req) {
            return {PolicyVerdict::ForceNormVeto, "veto_not_news_exact_fwd", false};
        }
        return {PolicyVerdict::ForceBayan, "exact_fwd_msg_id", false};
    }
    if (cand.url_match) {
        if (has_news_gate && out_g_news < tau_news) {
            return {PolicyVerdict::ForceNormVeto, "veto_not_news_exact_url", false};
        }
        return {PolicyVerdict::ForceBayan, "exact_media_or_url", false};
    }
    if (cand.exact_media) {
        const float req = q.is_forwarded ? std::min(tau_news * 0.80f, 0.40f) : tau_news;
        if (has_news_gate && (either_video && !q.is_forwarded ? true : (out_g_news < req))) {
            return {PolicyVerdict::ForceNormVeto, "veto_not_news_exact_media", false};
        }
        return {PolicyVerdict::ForceBayan, "exact_media_or_url", false};
    }

    // VETO 0 (News-Only Gate): blocks ALL downstream ACCEPT 1..4 AND neural_bayan for non-news!
    if (has_news_gate && out_g_news < tau_news) {
        return {PolicyVerdict::ForceNormVeto, "veto_not_news", false};
    }

    const auto q_ot = q.ocr_tier;
    const auto k_ot = static_cast<OcrQualityTier>(e->ocr_tier);
    const bool q_readable_ocr =
        (q_ot == OcrQualityTier::CleanVetoGrade) ||
        (q_ot >= OcrQualityTier::Usable && q.ocr_mean_conf >= 78.0f && q.ocr_body_canon.size() >= 35);
    const bool k_readable_ocr =
        (k_ot == OcrQualityTier::CleanVetoGrade) ||
        (k_ot >= OcrQualityTier::Usable && e->ocr_mean_conf >= 78.0f && e->ocr_body_prefix.size() >= 35);

    // VETO 1a: High-confidence same-template different-tweet OCR conflict (raised ceiling 0.93 -> 0.975!)
    if (q_ot == OcrQualityTier::CleanVetoGrade && k_ot == OcrQualityTier::CleanVetoGrade &&
        same_ocr_script && cos_ocr < 0.975f && ocr_wc < 0.24f && ocr_tc < 0.35f) {
        return {PolicyVerdict::ForceNormVeto, "veto_ocr_same_template_diff_text", false};
    }
    // VETO 1b: Graded OCR conflict for borderline visual matches (0.80 <= cosV < 0.90)
    if (both_vis && cand.cos_v >= 0.80f && cand.cos_v < 0.90f &&
        ((q_ot == OcrQualityTier::CleanVetoGrade && k_ot >= OcrQualityTier::Usable && e->ocr_mean_conf >= 75.0f) ||
         (k_ot == OcrQualityTier::CleanVetoGrade && q_ot >= OcrQualityTier::Usable && q.ocr_mean_conf >= 75.0f)) &&
        same_ocr_script && cos_ocr < 0.85f && ocr_wc < 0.15f && ocr_tc < 0.20f) {
        return {PolicyVerdict::ForceNormVeto, "veto_ocr_borderline_vis_conflict", false};
    }
    // VETO 1b2: Two readable OCR screenshots whose text clearly conflicts (raised cross-script 0.82 -> 0.87!)
    if (both_vis && q_readable_ocr && k_readable_ocr &&
        cand.cos_v < 0.955f && cand.phash_sim < 0.72f) {
        if (same_ocr_script && cos_ocr < 0.85f && ocr_wc < 0.15f && ocr_tc < 0.22f) {
            return {PolicyVerdict::ForceNormVeto, "veto_ocr_diff_screenshot_text", false};
        }
        if (!same_ocr_script && cos_ocr < 0.87f && (cand.cos_v < 0.935f || cand.phash_sim < 0.58f)) {
            return {PolicyVerdict::ForceNormVeto, "veto_ocr_cross_script_diff_text", false};
        }
    }
    if (both_vis &&
        ((q_ot == OcrQualityTier::CleanVetoGrade && k_ot >= OcrQualityTier::Usable) ||
         (k_ot == OcrQualityTier::CleanVetoGrade && q_ot >= OcrQualityTier::Usable)) &&
        cand.phash_sim < 0.62f) {
        if (same_ocr_script && cos_ocr < 0.83f && ocr_wc < 0.12f && ocr_tc < 0.18f) {
            return {PolicyVerdict::ForceNormVeto, "veto_ocr_diff_screenshot_text", false};
        }
        if (!same_ocr_script && cos_ocr < 0.87f) {
            return {PolicyVerdict::ForceNormVeto, "veto_ocr_cross_script_diff_text", false};
        }
    }

    // VETO 2a: Story Update on same image (BOTH posts carry long editorial user captions >= 180B that clearly conflict)
    const bool q_long_ed = (q.cap_kind == CaptionKind::Editorial && q.canon_text.size() >= 180);
    const bool k_long_ed = (e->cap_kind == static_cast<uint8_t>(CaptionKind::Editorial) && e->text_len >= 180);
    if (both_vis && q_long_ed && k_long_ed && cos_cap < 0.85f && cap_wc < 0.16f) {
        return {PolicyVerdict::ForceNormVeto, "veto_story_update_editorial_conflict", false};
    }

    // VETO 2b: Same-topic / story-update text-only conflict (immune to USER2-small 0.87..0.92 topic anisotropy)
    if (!both_vis && !cand.exact_text && q.cap_kind == CaptionKind::Editorial &&
        e->cap_kind == static_cast<uint8_t>(CaptionKind::Editorial) &&
        same_cap_script && cos_cap < 0.925f && cos_xm < 0.885f &&
        cap_wc < 0.17f && cap_tc < 0.28f) {
        return {PolicyVerdict::ForceNormVeto, "veto_same_topic_low_lexical_overlap", false};
    }

    // VETO 3: Stub/UrlOnly Trap (fixes #5697 vs #1096 even when !both_vis, AND M32..M35!)
    const bool has_clean_ocr_match =
        (q_ot >= OcrQualityTier::Usable && k_ot >= OcrQualityTier::Usable &&
         ((cos_ocr >= 0.90f && ocr_wc >= 0.50f && ocr_tc >= 0.50f && ocr_wi >= 6) ||
          (ocr_wc >= 0.70f && ocr_tc >= 0.70f && ocr_wi >= 8) ||
          (same_ocr_script && cos_ocr >= 0.80f && ocr_wc >= 0.75f && ocr_tc >= 0.70f && ocr_wi >= 6) ||
          (same_ocr_script && cos_ocr >= 0.83f && ocr_wc >= 0.65f && ocr_tc >= 0.62f && ocr_wi >= 5)));
    const bool has_xm_verbatim_quote =
        (!xm_script_diff && cos_xm >= 0.80f && xm_wi >= 6 && xm_wc >= 0.72f && xm_tc >= 0.68f);
    const bool q_is_stub = (q.cap_kind == CaptionKind::Stub || q.cap_kind == CaptionKind::UrlOnly);
    const bool k_is_stub = (e->cap_kind == static_cast<uint8_t>(CaptionKind::Stub) ||
                            e->cap_kind == static_cast<uint8_t>(CaptionKind::UrlOnly));
    if (q_is_stub && k_is_stub && !(both_vis && !either_video && strong_vis_match) &&
        !has_clean_ocr_match && !has_xm_verbatim_quote) {
        return {PolicyVerdict::ForceNormVeto, "veto_stub_caption_diff_image", false};
    }
    if (both_vis && cand.cos_v < 0.72f && (q_is_stub || k_is_stub) &&
        !has_clean_ocr_match && !has_xm_verbatim_quote) {
        return {PolicyVerdict::ForceNormVeto, "veto_stub_caption_diff_image", false};
    }

    // VETO 1c: Grossly incompatible aspect ratios without strong visual/perceptual/OCR/cross-modal evidence
    if (both_vis && aspect_mismatch && cand.cos_v < 0.94f && cand.phash_sim < 0.78f &&
        !has_clean_ocr_match && !has_xm_verbatim_quote && cos_xm < 0.86f) {
        return {PolicyVerdict::ForceNormVeto, "veto_aspect_ratio_mismatch", false};
    }

    // VETO 1d: One-sided readable/CleanVetoGrade text screenshot vs non-OCR image
    const bool one_sided_clean_ocr =
        ((q_ot == OcrQualityTier::CleanVetoGrade && k_ot == OcrQualityTier::None) ||
         (k_ot == OcrQualityTier::CleanVetoGrade && q_ot == OcrQualityTier::None));
    const bool one_sided_readable_ocr =
        ((q_readable_ocr && k_ot == OcrQualityTier::None) ||
         (k_readable_ocr && q_ot == OcrQualityTier::None));
    if (both_vis &&
        ((one_sided_clean_ocr && cand.cos_v < 0.935f && cand.phash_sim < 0.75f) ||
         (one_sided_readable_ocr && cand.cos_v < 0.925f && cand.phash_sim < 0.56f)) &&
        !has_xm_verbatim_quote && cos_xm < 0.86f) {
        return {PolicyVerdict::ForceNormVeto, "veto_ocr_screenshot_diff_image", false};
    }

    // VETO 1d2: Asymmetric Editorial caption vs Usable OCR screenshot on unrelated topics
    const bool asym_ed_vs_ocr =
        (q_long_ed && k_ot >= OcrQualityTier::Usable && e->ocr_body_prefix.size() >= 80 && q_ot == OcrQualityTier::None) ||
        (k_long_ed && q_ot >= OcrQualityTier::Usable && q.ocr_body_canon.size() >= 80 && k_ot == OcrQualityTier::None);
    if (both_vis && asym_ed_vs_ocr && !strong_vis_match &&
        cand.cos_v < 0.91f && cand.phash_sim < 0.65f &&
        !has_xm_verbatim_quote && cos_xm < 0.82f && xm_wc < 0.10f) {
        return {PolicyVerdict::ForceNormVeto, "veto_asymmetric_editorial_vs_ocr_conflict", false};
    }

    // VETO 1e: Extreme aspect banner strips (>= 4:1)
    if (both_vis && extreme_aspect && !strong_vis_match && !has_clean_ocr_match &&
        !has_xm_verbatim_quote && cos_xm < 0.86f) {
        return {PolicyVerdict::ForceNormVeto, "veto_extreme_aspect_letterbox", false};
    }

    // VETO 1f: Uncorroborated visual-only match / dark-UI anisotropy (cosV < 0.955 & pHash noise < 0.56)
    if (both_vis && !cand.exact_text &&
        ((cand.cos_v < 0.885f && cand.phash_sim < 0.58f) ||
         (cand.cos_v < 0.955f && cand.phash_sim < 0.56f)) &&
        !has_clean_ocr_match && !has_xm_verbatim_quote &&
        cos_ocr < 0.86f && cos_xm < 0.86f && cos_cap < 0.86f) {
        return {PolicyVerdict::ForceNormVeto, "veto_weak_vis_no_perceptual_match", false};
    }

    // VETO 1g: Disjoint platform post IDs (expanded to ig:, yt:, x:, tg:!)
    if (!cand.url_match && !cand.exact_media && !cand.exact_text &&
        !q.canonical_urls.empty() && !e->canonical_urls.empty() &&
        !has_clean_ocr_match) {
        for (const char* pref : {"ig:", "yt:", "x:", "tg:"}) {
            bool q_has = false, k_has = false;
            for (const auto& u : q.canonical_urls) if (u.rfind(pref, 0) == 0) { q_has = true; break; }
            for (const auto& u : e->canonical_urls) if (u.rfind(pref, 0) == 0) { k_has = true; break; }
            if (q_has && k_has) {
                return {PolicyVerdict::ForceNormVeto, "veto_different_platform_post_id", false};
            }
        }
    }

    // ACCEPT 1: Visual Bayan (FORBIDDEN for Video thumbnails, already NewsGate-verified above!)
    if (both_vis && !either_video && strong_vis_match) {
        return {PolicyVerdict::ForceBayan, "visual_bayan_protected", true};
    }

    // ACCEPT 2: Clean OCR-to-OCR Rescue (NewsGate-verified above!)
    if (has_clean_ocr_match) {
        return {PolicyVerdict::ForceBayan, "clean_ocr_rescue", false};
    }

    // ACCEPT 3: Cross-Modal (EN screenshot <-> RU editorial text, M36..M55)
    if ((cos_xm >= 0.880f && xm_script_diff) || cos_xm >= 0.895f || has_xm_verbatim_quote) {
        return {PolicyVerdict::ForceBayan, has_xm_verbatim_quote ? "cross_modal_verbatim_quote" : "cross_modal_en_ru_bayan", false};
    }

    // ACCEPT 4: Verbatim partial quote
    if (!both_vis && same_cap_script && cos_cap >= 0.82f &&
        cap_wc >= 0.85f && cap_tc >= 0.80f && cap_wi >= 10) {
        return {PolicyVerdict::ForceBayan, "verbatim_partial_quote", false};
    }

    // Visual match in [0.80..0.88) with bait/asymmetric caption -> evaluate head on clean vision channel
    bool suppress_t = both_vis && cand.cos_v >= 0.80f &&
                      (q_is_stub || k_is_stub ||
                       (q.cap_kind != static_cast<CaptionKind>(e->cap_kind)));
    return {PolicyVerdict::DeferToHead, "defer_head", suppress_t};
}

} // namespace

BayanResult BayanClassifier::classify(LogicalPost& post, bool ingest_after, float tau_override,
                                      double same_sender_grace_sec) {
    using Clock = std::chrono::steady_clock;
    auto t_start = Clock::now();

    BayanResult res;
    // Channel 1: User-authored caption/text ONLY (NEVER concatenated with OCR!)
    // Detect footer & bot pings BEFORE clean_neural_text strips them!
    post.had_tg_footer = post.had_tg_footer || detect_tg_footer(post.raw_text);
    post.has_bot_ping = post.has_bot_ping || has_bot_mention_or_cmd(post.raw_text);
    post.clean_text = clean_neural_text(post.raw_text, true);
    post.canon_text = canonical_text(post.raw_text);
    post.text_sha16 = hash16_hex(post.canon_text);
    if (post.canonical_urls.empty() && !post.raw_text.empty()) {
        post.canonical_urls = extract_canonical_urls(post.raw_text);
    }
    post.cap_kind = classify_caption(post.canon_text, !post.canonical_urls.empty());

    // UrlOnly is NEVER encoded into text_emb (fixes bare-URL -> Editorial bug!)
    bool has_text = (post.cap_kind == CaptionKind::Stub || post.cap_kind == CaptionKind::Editorial);
    bool has_vis = false;
    bool has_ocr = false;
    uint8_t vis_origin = 0;

    alignas(16) std::array<float, EMB_DIM> text_emb{};
    alignas(16) std::array<float, EMB_DIM> vis_emb{};
    alignas(16) std::array<float, EMB_DIM> ocr_emb{};

    // Channel 2 & 3: Vision (DINOv2 + D4x~pHash) & Independent OCR (zero-temp-file TSV)
    if (post.has_image) {
        auto t0 = Clock::now();
        // Stage-0a: Exact file_unique_id fast-path (skips download, decode, DINOv2 AND OCR!)
        if (!post.file_unique_id.empty() &&
            cache_.lookup_vis_by_file_unique_id(post.file_unique_id, vis_emb,
                                                post.dhash64, post.phash64, post.aspect_q8,
                                                post.ocr_tier, post.ocr_mean_conf,
                                                post.ocr_body_canon, has_ocr, ocr_emb)) {
            has_vis = true;
            vis_origin = 0;
        } else if (!post.image_bytes.empty()) {
            DecodedImage img;
            if (decode_image_memory(post.image_bytes.data(), post.image_bytes.size(), img)) {
                if (post.media_kind == MediaKind::Video && is_flat_or_black_frame(img)) {
                    // Skip black/solid video cover frames (prevents dhash=0 / cosV=0.999 video collapses!)
                    has_vis = false;
                } else {
                post.dhash64 = compute_dhash64(img);
                uint64_t phash_d4[8];
                compute_phash64_d4(img, phash_d4);
                post.phash64 = phash_d4[0];
                post.aspect_q8 = compute_aspect_q8(img.width, img.height);

                // Stage-0b: Strict same-chat perceptual cache (hd==0 && hp<=1)
                if (cache_.lookup_vis_by_perceptual(post.chat_id, post.dhash64, post.phash64,
                                                    post.aspect_q8, vis_emb)) {
                    has_vis = true;
                    vis_origin = 1;
                } else {
                    std::vector<float> chw(3 * 224 * 224);
                    preprocess_image_224_chw(img, chw.data());
                    engine_.encode_image_chw(chw.data(), vis_emb.data());
                    has_vis = true;
                    vis_origin = 0;
                }

                // Stage-0.5: D4 x ~pHash guided orientation/inversion recovery (~0.2 ms probe!)
                // Beats h_flip, v_flip, rot90, rot180, invert_colors, mirror+sticker (#403003)!
                DecodedImage ocr_img;
                bool use_ocr_alt_img = false;
                int best_d4 = 0;
                bool best_inv = false;
                float best_d4_sim = 0.0f;
                if (cache_.find_best_d4_match(post.chat_id, post.ts, post.msg_id, post.media_group_id,
                                              phash_d4, best_d4, best_inv, best_d4_sim) &&
                    best_d4_sim >= 0.84f && (best_d4 != 0 || best_inv)) {
                    DecodedImage alt = transform_image_d4(img, best_d4, best_inv);
                    alignas(16) std::array<float, EMB_DIM> alt_emb{};
                    std::vector<float> chw(3 * 224 * 224);
                    preprocess_image_224_chw(alt, chw.data());
                    engine_.encode_image_chw(chw.data(), alt_emb.data());

                    // Keep whichever orientation gives stronger visual match against 7d cache
                    CacheStore::SearchStats s_orig, s_alt;
                    cache_.search_7d(post, nullptr, false, vis_emb.data(), true, nullptr, false,
                                     s_orig, same_sender_grace_sec);
                    cache_.search_7d(post, nullptr, false, alt_emb.data(), true, nullptr, false,
                                     s_alt, same_sender_grace_sec);
                    if (s_alt.max_cos_v > s_orig.max_cos_v + 0.01f) {
                        vis_emb = alt_emb;
                        post.dhash64 = compute_dhash64(alt);
                        post.phash64 = compute_phash64(alt);
                        post.aspect_q8 = compute_aspect_q8(alt.width, alt.height);
                        ocr_img = std::move(alt);
                        use_ocr_alt_img = true;
                    }
                }

                // Stage-0.6: Arbitrary-angle Deskew (~1-2 ms Sobel gradient histogram mod 90 deg)
                // Snaps 15/30/45/135/210 deg tilted screenshots back onto orthogonal axes BEFORE OCR + Tier-2!
                DecodedImage deskew_img;
                bool used_deskew = false;
                if (!use_ocr_alt_img) {
                    float skew_deg = detect_skew_angle_deg(img);
                    if (std::fabs(skew_deg) >= 8.0f) {
                        deskew_img = rotate_image_deg(img, skew_deg);
                        if (deskew_img.width > 0 && deskew_img.height > 0) {
                            alignas(16) std::array<float, EMB_DIM> dk_emb{};
                            std::vector<float> chw(3 * 224 * 224);
                            preprocess_image_224_chw(deskew_img, chw.data());
                            engine_.encode_image_chw(chw.data(), dk_emb.data());
                            CacheStore::SearchStats s_orig, s_dk;
                            cache_.search_7d(post, nullptr, false, vis_emb.data(), true, nullptr, false,
                                             s_orig, same_sender_grace_sec);
                            cache_.search_7d(post, nullptr, false, dk_emb.data(), true, nullptr, false,
                                             s_dk, same_sender_grace_sec);
                            if (s_dk.max_cos_v > s_orig.max_cos_v + 0.01f) {
                                vis_emb = dk_emb;
                                post.dhash64 = compute_dhash64(deskew_img);
                                post.phash64 = compute_phash64(deskew_img);
                                post.aspect_q8 = compute_aspect_q8(deskew_img.width, deskew_img.height);
                            }
                            used_deskew = true;
                        }
                    }
                }

                const DecodedImage& ocr_base_img = use_ocr_alt_img ? ocr_img : (used_deskew ? deskew_img : img);

                // Independent OCR channel with 3200ms Pass #1 timeout (covers dense benchmark tables on SD860!)
                auto t_ocr_budget_start = Clock::now();
                OcrResult ocr_res = extract_image_ocr_tsv(ocr_base_img, 1200, 3200);

                // Pre-Tier-2 NewsGate Skip (~0.05 ms): skip 4.5s multi-orientation OCR probe on clear non-news photos
                // unless D4 matched an existing cached image or the post was forwarded!
                bool pre_ocr_news_skip = false;
                if (ocr_res.tier == OcrQualityTier::None && !use_ocr_alt_img && engine_.has_news_gate() &&
                    best_d4_sim < 0.60f && !post.is_forwarded) {
                    NewsGateHead::Input pre_in;
                    pre_in.e_v = has_vis ? vis_emb.data() : nullptr;
                    pre_in.has_v = has_vis ? 1.0f : 0.0f;
                    extract_news_meta_features(post, false, has_vis, false, pre_in.meta);
                    NewsGateHead::Output pre_out;
                    engine_.predict_news(pre_in, pre_out);
                    if (pre_out.p_news < 0.15f) {
                        pre_ocr_news_skip = true;
                    }
                }

                // Tier-2 Multi-Orientation Anti-Troll OCR Probe (strictly bounded budget!)
                double ocr_pass1_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_ocr_budget_start).count();
                if (!pre_ocr_news_skip && ocr_res.tier == OcrQualityTier::None && !use_ocr_alt_img &&
                    ocr_pass1_ms < 2800.0 &&
                    (best_d4_sim >= 0.58f || used_deskew ||
                     (ocr_res.total_tokens >= 10 && ocr_res.w_mean_conf < 54.0f &&
                      ocr_res.garbage_ratio >= 0.48f))) {
                    const DecodedImage& probe_src = used_deskew ? deskew_img : img;
                    int probe_order[6];
                    int n_probes = 0;
                    auto add_probe = [&](int k) {
                        if (k <= 0 || k > 7) return;
                        for (int i = 0; i < n_probes; ++i) {
                            if (probe_order[i] == k) return;
                        }
                        if (n_probes < 6) probe_order[n_probes++] = k;
                    };
                    if (best_d4 != 0 && best_d4_sim >= 0.55f) add_probe(best_d4);
                    add_probe(3); // 180° rotation
                    add_probe(1); // horizontal mirror
                    add_probe(5); // 90° CW
                    add_probe(6); // 90° CCW
                    add_probe(2); // vertical flip

                    const int max_probes = (best_d4_sim >= 0.58f || used_deskew || post.is_forwarded) ? n_probes : std::min(n_probes, 2);
                    const double budget_cap = (best_d4_sim >= 0.58f || used_deskew) ? 4500.0 : 3500.0;
                    for (int pi = 0; pi < max_probes; ++pi) {
                        double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_ocr_budget_start).count();
                        if (pi > 0 && elapsed_ms >= budget_cap) break;
                        int rem_ms = std::clamp(static_cast<int>(budget_cap - elapsed_ms), 400, 1400);

                        int k = probe_order[pi];
                        DecodedImage cand_img = transform_image_d4(probe_src, k, false);
                        OcrResult cand_ocr = extract_image_ocr_tsv(cand_img, 1200, rem_ms);
                        if (cand_ocr.tier >= OcrQualityTier::Usable) {
                            ocr_res = std::move(cand_ocr);
                            alignas(16) std::array<float, EMB_DIM> alt_emb{};
                            std::vector<float> chw(3 * 224 * 224);
                            preprocess_image_224_chw(cand_img, chw.data());
                            engine_.encode_image_chw(chw.data(), alt_emb.data());
                            CacheStore::SearchStats s_orig, s_alt;
                            cache_.search_7d(post, nullptr, false, vis_emb.data(), true, nullptr, false,
                                             s_orig, same_sender_grace_sec);
                            cache_.search_7d(post, nullptr, false, alt_emb.data(), true, nullptr, false,
                                             s_alt, same_sender_grace_sec);
                            if (s_alt.max_cos_v > s_orig.max_cos_v) {
                                vis_emb = alt_emb;
                                post.dhash64 = compute_dhash64(cand_img);
                                post.phash64 = compute_phash64(cand_img);
                                post.aspect_q8 = compute_aspect_q8(cand_img.width, cand_img.height);
                            }
                            break;
                        }
                    }
                }
                // If deskewed OCR + Tier-2 still yielded None, fall back to raw upright img if budget remains
                double ocr_after_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_ocr_budget_start).count();
                if (used_deskew && ocr_res.tier == OcrQualityTier::None && ocr_after_ms < 2200.0) {
                    OcrResult raw_ocr = extract_image_ocr_tsv(img, 1200, 1000);
                    if (raw_ocr.tier > ocr_res.tier) {
                        ocr_res = std::move(raw_ocr);
                    }
                }

                post.ocr_tier = ocr_res.tier;
                post.ocr_mean_conf = ocr_res.w_mean_conf;
                if (ocr_res.tier >= OcrQualityTier::Usable) {
                    post.ocr_clean_text = std::move(ocr_res.raw_clean_text);
                    post.ocr_body_canon = std::move(ocr_res.body_canon);
                    // Extract any URLs visible inside screenshot OCR
                    auto ocr_urls = extract_canonical_urls(post.ocr_clean_text);
                    if (!ocr_urls.empty()) {
                        post.canonical_urls.insert(post.canonical_urls.end(), ocr_urls.begin(), ocr_urls.end());
                        std::sort(post.canonical_urls.begin(), post.canonical_urls.end());
                        post.canonical_urls.erase(std::unique(post.canonical_urls.begin(), post.canonical_urls.end()),
                                                  post.canonical_urls.end());
                    }
                    has_ocr = !post.ocr_body_canon.empty();
                }
                } // end non-flat frame
            }
        }
        res.latency_vis_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }

    // Encode user caption channel & OCR channel independently
    {
        auto t0 = Clock::now();
        if (has_text) {
            std::string cpref = utf8_truncate_codepoints(post.canon_text, 300);
            if (!cache_.lookup_text_by_exact(post.text_sha16, static_cast<uint32_t>(post.clean_text.size()),
                                             cpref, text_emb)) {
                engine_.encode_text(post.clean_text, text_emb.data(), 256);
            }
        }
        if (has_ocr && post.ocr_tier >= OcrQualityTier::Usable) {
            // Check if OCR embedding was already loaded from Stage-0a
            float n2 = dot_f32_f32(ocr_emb.data(), ocr_emb.data(), EMB_DIM);
            if (n2 < 0.25f) {
                // Encode cased, punctuated clean_neural_text (matches USER2-small training distribution!)
                std::string ocr_neural = clean_neural_text(post.ocr_clean_text, false);
                engine_.encode_text(ocr_neural.empty() ? post.ocr_body_canon : ocr_neural,
                                    ocr_emb.data(), 256);
            }
        }
        res.latency_text_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }

    // Native NewsGateHead v3 (~0.05 ms FP32 on SD860, zero extra encoder passes!)
    if (engine_.has_news_gate()) {
        auto tn0 = Clock::now();
        NewsGateHead::Input nin;
        nin.e_t   = has_text ? text_emb.data() : nullptr;
        nin.e_ocr = has_ocr  ? ocr_emb.data()  : nullptr;
        nin.e_v   = has_vis  ? vis_emb.data()  : nullptr;
        nin.has_t   = has_text ? 1.0f : 0.0f;
        nin.has_ocr = has_ocr  ? 1.0f : 0.0f;
        nin.has_v   = has_vis  ? 1.0f : 0.0f;
        extract_news_meta_features(post, has_text, has_vis, has_ocr, nin.meta);
        NewsGateHead::Output nout;
        engine_.predict_news(nin, nout);
        // Anti-bait-caption guard (0.01 ms): when a screenshot has readable OCR AND a user caption
        // (e.g. casual chat comment pasted on top of an AI benchmark / X news screenshot), also score
        // the screenshot itself without the user caption so bait chatter cannot hide a news screenshot!
        if (has_vis && has_ocr && has_text && post.media_kind != MediaKind::Video) {
            LogicalPost vis_only_post = post;
            vis_only_post.raw_text.clear();
            vis_only_post.clean_text.clear();
            vis_only_post.canon_text.clear();
            vis_only_post.has_bot_ping = false;
            vis_only_post.is_reply_in_chat = false;
            NewsGateHead::Input nin_vo;
            nin_vo.e_ocr = ocr_emb.data();
            nin_vo.e_v   = vis_emb.data();
            nin_vo.has_ocr = 1.0f;
            nin_vo.has_v   = 1.0f;
            extract_news_meta_features(vis_only_post, false, true, true, nin_vo.meta);
            NewsGateHead::Output nout_vo;
            engine_.predict_news(nin_vo, nout_vo);
            if (nout_vo.p_news > nout.p_news) {
                nout = nout_vo;
            }
        }
        post.p_is_news = nout.p_news;
        post.news_aux_cls = nout.aux_cls;
        post.news_aux_probs = nout.aux_probs;
        res.p_is_news = nout.p_news;
        res.news_aux_cls = nout.aux_cls;
        res.latency_news_ms = std::chrono::duration<double, std::milli>(Clock::now() - tn0).count();
    }

    // Allow Stage-0 identity checks (file_unique_id / fwd_msg_id / url) even if image decode failed (e.g. WebP sticker)
    bool has_stage0_id = !post.file_unique_id.empty() || post.fwd_msg_id != 0 || !post.canonical_urls.empty();
    if (!has_text && !has_vis && !has_ocr && !has_stage0_id) {
        res.reason = "empty_or_too_short";
        res.latency_total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
        return res;
    }

    // 7-day rolling cache search across all 3 channels
    auto th0 = Clock::now();
    CacheStore::SearchStats stats;
    auto cands = cache_.search_7d(post,
                                  has_text ? text_emb.data() : nullptr, has_text,
                                  has_vis ? vis_emb.data() : nullptr, has_vis,
                                  has_ocr ? ocr_emb.data() : nullptr, has_ocr,
                                  stats, same_sender_grace_sec);

    if (!cands.empty()) {
        const auto& top = cands[0];
        res.best_match_msg_id = top.msg_id;
        res.best_match_dt_sec = top.dt_sec;
        res.best_cos_t = std::max({top.cos_t, top.cos_ocr, top.cos_xm});
        res.best_cos_v = top.cos_v;
        res.repeats_7d = std::max(1, stats.cnt_dup);

        // Compute clean OCR & Caption containment metrics for top candidate
        float ocr_wc = 0.0f, ocr_tc = 0.0f;
        int ocr_wi = 0;
        bool same_ocr_script = true;
        if (top.entry && has_ocr && top.entry->has_ocr &&
            !post.ocr_body_canon.empty() && !top.entry->ocr_body_prefix.empty()) {
            // Symmetric 400-codepoint comparison (fixes #5274 vs #4722 length asymmetry!)
            std::string q_ocr_400 = utf8_truncate_codepoints(post.ocr_body_canon, 400);
            auto wo = content_word_overlap(q_ocr_400, top.entry->ocr_body_prefix);
            ocr_wc = wo.containment;
            ocr_wi = wo.inter;
            ocr_tc = trigram_containment(q_ocr_400, top.entry->ocr_body_prefix);
            int qa = 0, ka = 0;
            float ql = text_script_lat_frac(q_ocr_400, qa);
            float kl = text_script_lat_frac(top.entry->ocr_body_prefix, ka);
            same_ocr_script = (std::fabs(ql - kl) < 0.35f);
        }

        float cap_wc = 0.0f, cap_tc = 0.0f;
        int cap_wi = 0;
        bool same_cap_script = true;
        if (top.entry && has_text && top.entry->has_text &&
            !post.canon_text.empty() && !top.entry->canon_prefix.empty()) {
            auto wo = content_word_overlap(post.canon_text, top.entry->canon_prefix);
            cap_wc = wo.containment;
            cap_wi = wo.inter;
            cap_tc = trigram_containment(post.canon_text, top.entry->canon_prefix);
            int qa = 0, ka = 0;
            float ql = text_script_lat_frac(post.canon_text, qa);
            float kl = text_script_lat_frac(top.entry->canon_prefix, ka);
            if (qa >= 15 && ka >= 15) same_cap_script = (std::fabs(ql - kl) < 0.35f);
        }

        float xm_wc = 0.0f, xm_tc = 0.0f;
        int xm_wi = 0;
        bool xm_script_diff = false;
        if (top.entry && top.cos_xm > 0.0f) {
            int qa = 0, ka = 0;
            if (has_text && post.cap_kind == CaptionKind::Editorial && top.entry->has_ocr &&
                !post.canon_text.empty() && !top.entry->ocr_body_prefix.empty()) {
                float ql = text_script_lat_frac(post.canon_text, qa);
                float kl = text_script_lat_frac(top.entry->ocr_body_prefix, ka);
                if (qa >= 15 && ka >= 15 && std::fabs(ql - kl) >= 0.35f) xm_script_diff = true;
                auto wo = content_word_overlap(post.canon_text, top.entry->ocr_body_prefix);
                float tc = trigram_containment(post.canon_text, top.entry->ocr_body_prefix);
                if (wo.containment > xm_wc) { xm_wc = wo.containment; xm_wi = wo.inter; xm_tc = tc; }
            }
            if (has_ocr && top.entry->has_text && top.entry->cap_kind == static_cast<uint8_t>(CaptionKind::Editorial) &&
                !post.ocr_body_canon.empty() && !top.entry->canon_prefix.empty()) {
                float ql = text_script_lat_frac(post.ocr_body_canon, qa);
                float kl = text_script_lat_frac(top.entry->canon_prefix, ka);
                if (qa >= 15 && ka >= 15 && std::fabs(ql - kl) >= 0.35f) xm_script_diff = true;
                auto wo = content_word_overlap(post.ocr_body_canon, top.entry->canon_prefix);
                float tc = trigram_containment(post.ocr_body_canon, top.entry->canon_prefix);
                if (wo.containment > xm_wc) { xm_wc = wo.containment; xm_wi = wo.inter; xm_tc = tc; }
            }
        }

        res.cand_p_is_news = top.entry ? top.entry->p_is_news : 1.0f;
        float g_news = 1.0f;
        PolicyDecision pol = evaluate_multimodal_policy(
            post, top,
            engine_.has_news_gate(),
            engine_.news_head().tau_news(),
            engine_.news_head().tau_news_floor(),
            top.cos_t, top.cos_ocr, top.cos_xm,
            ocr_wc, ocr_tc, ocr_wi, same_ocr_script,
            cap_wc, cap_tc, cap_wi, same_cap_script,
            xm_wc, xm_tc, xm_wi, xm_script_diff,
            g_news);

        // Build clean BayanFusionHead input (strictly respecting suppress_text_in_head & separate channels!)
        const double log_7d = std::log1p(static_cast<double>(SEVEN_DAYS_SEC));
        const bool use_q_text = has_text && !pol.suppress_text_in_head;
        const bool use_q_ocr_as_t = (!use_q_text && has_ocr && !pol.suppress_text_in_head);

        FusionHead::Input hin;
        hin.e_t_q = use_q_text ? text_emb.data() : (use_q_ocr_as_t ? ocr_emb.data() : nullptr);
        hin.e_v_q = has_vis ? vis_emb.data() : nullptr;
        hin.has_t_q = (hin.e_t_q != nullptr) ? 1.0f : 0.0f;
        hin.has_v_q = has_vis ? 1.0f : 0.0f;

        for (size_t i = 0; i < cands.size() && i < TOP_K; ++i) {
            const auto& c = cands[i];
            hin.valid_mask[i] = 1.0f;

            // Choose matched text embedding for candidate i (caption if caption query, else OCR)
            const float* ck_t = nullptr;
            float eff_cos_t = 0.0f;
            float eff_jacc = c.trigram_jacc;
            uint32_t eff_klen = c.text_len;
            uint32_t eff_qlen = static_cast<uint32_t>(post.clean_text.size());

            if (!pol.suppress_text_in_head && c.entry) {
                if (use_q_text && c.has_text && c.cos_t >= c.cos_xm) {
                    ck_t = c.entry->text_emb.data();
                    eff_cos_t = c.cos_t;
                } else if (use_q_text && c.has_ocr && c.cos_xm > c.cos_t) {
                    ck_t = c.entry->ocr_emb.data();
                    eff_cos_t = c.cos_xm;
                    eff_klen = static_cast<uint32_t>(c.entry->ocr_body_prefix.size());
                } else if (use_q_ocr_as_t && c.has_ocr && c.cos_ocr >= c.cos_xm) {
                    ck_t = c.entry->ocr_emb.data();
                    eff_cos_t = c.cos_ocr;
                    eff_qlen = static_cast<uint32_t>(post.ocr_body_canon.size());
                    eff_klen = static_cast<uint32_t>(c.entry->ocr_body_prefix.size());
                    eff_jacc = trigram_jaccard(post.ocr_body_canon, c.entry->ocr_body_prefix);
                } else if (use_q_ocr_as_t && c.has_text && c.cos_xm > c.cos_ocr) {
                    ck_t = c.entry->text_emb.data();
                    eff_cos_t = c.cos_xm;
                    eff_qlen = static_cast<uint32_t>(post.ocr_body_canon.size());
                }
            }

            hin.e_t_k[i] = ck_t;
            hin.e_v_k[i] = (c.entry && c.has_vis) ? c.entry->vis_emb.data() : nullptr;
            hin.has_t_k[i] = (ck_t != nullptr) ? 1.0f : 0.0f;
            hin.has_v_k[i] = c.has_vis ? 1.0f : 0.0f;

            double dt = std::clamp(c.dt_sec, 0.0, static_cast<double>(SEVEN_DAYS_SEC));
            double dt_log = std::log1p(dt) / log_7d;
            double dt_days = dt / static_cast<double>(SEVEN_DAYS_SEC);
            float* pf = hin.pair_feats[i];
            pf[0] = eff_cos_t;
            pf[1] = c.cos_v;
            pf[2] = std::max(eff_cos_t, c.cos_v);
            pf[3] = c.exact_text ? 1.0f : 0.0f;
            pf[4] = c.exact_media ? 1.0f : 0.0f;
            pf[5] = c.phash_sim;
            pf[6] = eff_jacc;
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
            pf[22] = static_cast<float>(std::min(eff_qlen, eff_klen)) /
                     static_cast<float>(std::max({eff_qlen, eff_klen, 1u}));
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
        g[8] = std::max({stats.max_cos_t, stats.max_cos_ocr, stats.max_cos_xm});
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

        // Cross-lingual text-to-text match (EN caption <-> RU caption)
        bool cross_script_cap = false;
        if (top.entry && has_text && top.entry->has_text) {
            int qa = 0, ka = 0;
            float ql = text_script_lat_frac(post.canon_text, qa);
            float kl = text_script_lat_frac(top.entry->canon_prefix, ka);
            cross_script_cap = (qa >= 18 && ka >= 18 && std::fabs(ql - kl) >= 0.35f);
        }
        bool cross_lingual_match = cross_script_cap && top.cos_t >= 0.90f && res.p_bayan >= 0.45f;

        bool strong_evidence = top.exact_text || top.exact_media || top.url_match ||
                               top.same_fwd_msg_id || top.cos_t >= 0.86f ||
                               top.cos_v >= 0.82f || top.cos_ocr >= 0.88f ||
                               top.cos_xm >= 0.885f ||
                               (xm_script_diff && top.cos_xm >= 0.855f && res.p_bayan >= 0.90f) ||
                               top.phash_sim >= 0.88f;

        bool is_bayan = false;
        if (pol.verdict == PolicyVerdict::ForceNormVeto) {
            is_bayan = false;
            res.gated_out = true;
            res.reason = pol.reason;
        } else if (pol.verdict == PolicyVerdict::ForceBayan) {
            is_bayan = true;
            res.reason = pol.reason;
            if (res.p_bayan < 0.85f) res.p_bayan = 0.85f; // reflect policy certainty for logging
        } else if ((res.p_bayan >= tau && strong_evidence) || cross_lingual_match) {
            is_bayan = true;
            res.reason = (cross_lingual_match && res.p_bayan < tau) ? "cross_lingual_bayan" : "neural_bayan";
        } else {
            is_bayan = false;
            res.gated_out = (res.p_bayan >= 0.50f);
            res.reason = res.gated_out ? "gated_precision_guardrail" : "fresh";
        }

        if (is_bayan) {
            // Calibrate severity tier from TRUE duplicate count (stats.cnt_dup), age, and v2 head posterior
            int reps = std::max(1, stats.cnt_dup);
            double oldest_dt = std::max(top.dt_sec, stats.dup_first_dt);
            if (reps >= 3 || (reps >= 2 && oldest_dt >= 2.0 * 86400.0)) {
                res.cls = BayanClass::GigaBayan;
            } else if (reps >= 2 || oldest_dt >= 86400.0 ||
                       (res.probs[2] >= 0.80f && oldest_dt >= 18000.0)) {
                res.cls = BayanClass::SuperBayan;
            } else {
                res.cls = BayanClass::Bayan;
            }
        } else {
            res.cls = BayanClass::Norm;
        }
    } else {
        res.reason = "no_candidates_7d";
    }
    res.latency_head_ms = std::chrono::duration<double, std::milli>(Clock::now() - th0).count();

    // Smart Cache Hygiene: avoid polluting the 7d ring buffer with obvious non-news personal videos/chatter
    const bool is_unfwd_video = (!post.is_forwarded &&
        (post.media_kind == MediaKind::Video || post.media_kind == MediaKind::Animation ||
         post.media_kind == MediaKind::VideoNote));
    const float news_ingest_floor = engine_.has_news_gate()
        ? std::min(engine_.news_head().tau_news_floor() + 0.05f, 0.20f)
        : 0.0f;
    const bool should_ingest = ingest_after && !is_unfwd_video &&
        (!engine_.has_news_gate() || post.is_forwarded || post.p_is_news >= news_ingest_floor);

    if (should_ingest) {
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
        ce.canon_prefix = utf8_truncate_codepoints(post.canon_text, 450);
        ce.ocr_body_prefix = utf8_truncate_codepoints(post.ocr_body_canon, 400);
        ce.canonical_urls = post.canonical_urls;
        ce.text_len = static_cast<uint32_t>(post.clean_text.size());
        ce.has_text = has_text ? 1 : 0;
        ce.has_vis = has_vis ? 1 : 0;
        ce.has_ocr = has_ocr ? 1 : 0;
        ce.prev_bayan_class = static_cast<uint8_t>(res.cls);
        ce.vis_origin = vis_origin;
        ce.cap_kind = static_cast<uint8_t>(post.cap_kind);
        ce.ocr_tier = static_cast<uint8_t>(post.ocr_tier);
        ce.media_kind = static_cast<uint8_t>(post.media_kind);
        ce.is_forwarded = post.is_forwarded ? 1 : 0;
        ce.is_reply = post.is_reply_in_chat ? 1 : 0;
        ce.news_aux_cls = static_cast<uint8_t>(post.news_aux_cls);
        ce.p_is_news = post.p_is_news;
        ce.ocr_mean_conf = post.ocr_mean_conf;
        ce.aspect_q8 = post.aspect_q8;
        ce.dhash64 = post.dhash64;
        ce.phash64 = post.phash64;
        if (has_text) ce.text_emb = text_emb;
        if (has_vis) ce.vis_emb = vis_emb;
        if (has_ocr) ce.ocr_emb = ocr_emb;
        cache_.insert(ce, true);
        res.ingested = true;
    }

    res.latency_total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
    return res;
}

} // namespace bayan
