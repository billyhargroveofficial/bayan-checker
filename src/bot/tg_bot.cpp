#include "tg_bot.hpp"
#include "../pipeline/text_normalizer.hpp"

#include <algorithm>
#include <cstdio>
#include <ctime>
#include <thread>

namespace bayan {

static uint64_t reply_key(int64_t chat_id, int64_t msg_id) {
    return (static_cast<uint64_t>(chat_id) * 1099511628211ULL) ^ static_cast<uint64_t>(msg_id);
}

static std::string format_age_ru(double dt_sec) {
    int64_t s = std::max<int64_t>(0, static_cast<int64_t>(dt_sec + 0.5));
    if (s < 60) return std::to_string(s) + " сек назад";
    int64_t m = s / 60;
    if (m < 60) return std::to_string(m) + " мин назад";
    int64_t h = m / 60;
    int64_t rem_m = m % 60;
    if (h < 24) {
        return rem_m > 0 ? (std::to_string(h) + " ч " + std::to_string(rem_m) + " мин назад")
                         : (std::to_string(h) + " ч назад");
    }
    int64_t d = h / 24;
    int64_t rem_h = h % 24;
    return rem_h > 0 ? (std::to_string(d) + " дн " + std::to_string(rem_h) + " ч назад")
                     : (std::to_string(d) + " дн назад");
}

static std::string format_proof_html(const BayanResult& res) {
    int nth = std::max(1, res.repeats_7d) + 1;
    auto pct = [](float v) {
        return static_cast<int>(std::clamp(v * 100.0f, 0.0f, 100.0f) + 0.5f);
    };

    std::string match_tag;
    if (res.reason == "exact_fwd_msg_id") {
        match_tag = "точный репост";
    } else if (res.reason == "exact_media_or_url") {
        match_tag = "файл/ссылка 100%";
    } else if (res.reason == "visual_bayan_protected") {
        match_tag = "картинка " + std::to_string(pct(res.best_cos_v)) + "%";
    } else if (res.reason == "clean_ocr_rescue") {
        match_tag = "OCR скрина " + std::to_string(pct(res.best_cos_t)) + "%";
    } else if (res.reason == "cross_modal_en_ru_bayan" || res.reason == "cross_modal_verbatim_quote") {
        match_tag = "EN↔RU " + std::to_string(pct(res.best_cos_t)) + "%";
    } else if (res.reason == "verbatim_partial_quote") {
        match_tag = "копипаст " + std::to_string(pct(res.best_cos_t)) + "%";
    } else if (res.reason == "cross_lingual_bayan") {
        match_tag = "перевод " + std::to_string(pct(res.best_cos_t)) + "%";
    } else if (res.best_cos_v > res.best_cos_t) {
        match_tag = "картинка " + std::to_string(pct(res.best_cos_v)) + "%";
    } else {
        match_tag = "смысл " + std::to_string(pct(res.best_cos_t)) + "%";
    }

    char lat_buf[32];
    if (res.latency_total_ms < 100.0) {
        std::snprintf(lat_buf, sizeof(lat_buf), "%.1f ms", res.latency_total_ms);
    } else {
        std::snprintf(lat_buf, sizeof(lat_buf), "%.0f ms", res.latency_total_ms);
    }

    std::string out = "<b>Proof</b> · было " + format_age_ru(res.best_match_dt_sec) +
                      " (" + std::to_string(nth) + "-й раз за 7д)\n<code>" +
                      match_tag + " · баян " + std::to_string(pct(res.p_bayan)) +
                      "% · новость " + std::to_string(pct(res.p_is_news)) +
                      "% · " + lat_buf + "</code>";
    return out;
}

static bool is_allowed_twitter_media_url(const std::string& u) {
    return u.rfind("https://pbs.twimg.com/", 0) == 0 ||
           u.rfind("https://video.twimg.com/", 0) == 0;
}

bool TelegramBotRunner::already_replied(int64_t chat_id, int64_t msg_id) const {
    return replied_set_.count(reply_key(chat_id, msg_id)) > 0;
}

void TelegramBotRunner::mark_replied(int64_t chat_id, int64_t msg_id) {
    uint64_t k = reply_key(chat_id, msg_id);
    if (replied_set_.insert(k).second) {
        replied_fifo_.push_back(k);
        while (replied_fifo_.size() > 4096) {
            replied_set_.erase(replied_fifo_.front());
            replied_fifo_.pop_front();
        }
    }
}

bool TelegramBotRunner::is_chat_allowed(int64_t chat_id) const {
    if (cfg_.allowed_chat_ids.empty()) return true;
    for (int64_t id : cfg_.allowed_chat_ids) {
        if (id == chat_id) return true;
    }
    return false;
}

bool TelegramBotRunner::parse_message(const Json& msg, LogicalPost& out, std::string& file_id_out, bool is_edit) {
    if (!msg.is_object()) return false;
    const auto& chat = msg.at("chat");
    out.chat_id = chat.at("id").as_int(0);
    std::string chat_type = chat.at("type").as_str();
    bool is_e2e_dm = (cfg_.e2e_dm_user_id != 0 && out.chat_id == cfg_.e2e_dm_user_id);
    // Block random private DMs from strangers when --chat-id 0 (anti-DoS)
    if (chat_type == "private" && !is_e2e_dm) return false;
    if (!is_chat_allowed(out.chat_id) && !is_e2e_dm) return false;

    out.msg_id = msg.at("message_id").as_int(0);
    int64_t msg_date = msg.at("date").as_int(static_cast<int64_t>(std::time(nullptr)));
    if (is_edit && msg.has("edit_date")) {
        int64_t ed = msg.at("edit_date").as_int(msg_date);
        // Ignore necro-edits of messages older than 24h; use edit_date so dt >= 0 against recent posts
        if (ed - msg_date > 86400) return false;
        out.ts = std::max(msg_date, ed);
    } else {
        out.ts = msg_date;
    }

    if (msg.has("sender_chat") && msg.at("sender_chat").is_object()) {
        // Anonymous admin (GroupAnonymousBot) or channel post (Channel_Bot) — DO NOT drop!
        out.from_id = msg.at("sender_chat").at("id").as_int(0);
    } else if (msg.has("from")) {
        if (msg.at("from").at("is_bot").as_bool(false)) return false;
        out.from_id = msg.at("from").at("id").as_int(0);
    }
    if (msg.has("media_group_id")) {
        out.media_group_id = msg.at("media_group_id").as_str();
    }

    // Text or caption + quote-reply text
    if (msg.has("text")) out.raw_text = msg.at("text").as_str();
    else if (msg.has("caption")) out.raw_text = msg.at("caption").as_str();

    if (msg.has("quote") && msg.at("quote").is_object()) {
        std::string qt = msg.at("quote").at("text").as_str();
        if (!qt.empty()) {
            if (!out.raw_text.empty()) out.raw_text += "\n";
            out.raw_text += qt;
        }
    }

    // Detect ANY repost / forward from another group or channel (Bot API 7.x - 10.x)
    if (msg.has("forward_origin") && msg.at("forward_origin").is_object()) {
        const auto& fo = msg.at("forward_origin");
        out.is_forwarded = true;
        out.fwd_type = fo.at("type").as_str();
        out.fwd_date = fo.at("date").as_int(0);
        if (out.fwd_type == "channel") {
            out.fwd_chat_id = fo.at("chat").at("id").as_int(0);
            out.fwd_msg_id = fo.at("message_id").as_int(0);
        } else if (out.fwd_type == "chat") {
            out.fwd_chat_id = fo.at("sender_chat").at("id").as_int(0);
        } else if (out.fwd_type == "user") {
            out.fwd_chat_id = fo.at("sender_user").at("id").as_int(0);
        }
    } else if (msg.has("forward_from_chat") && msg.at("forward_from_chat").is_object()) {
        out.is_forwarded = true;
        out.fwd_type = "legacy_chat";
        out.fwd_chat_id = msg.at("forward_from_chat").at("id").as_int(0);
        out.fwd_msg_id = msg.at("forward_from_message_id").as_int(0);
        out.fwd_date = msg.at("forward_date").as_int(0);
    } else if (msg.has("external_reply") && msg.at("external_reply").is_object()) {
        const auto& er = msg.at("external_reply");
        int64_t er_chat = er.at("chat").at("id").as_int(0);
        if (er_chat == 0 && er.has("origin") && er.at("origin").is_object()) {
            const auto& o = er.at("origin");
            std::string ot = o.at("type").as_str();
            if (ot == "channel") er_chat = o.at("chat").at("id").as_int(0);
            else if (ot == "chat") er_chat = o.at("sender_chat").at("id").as_int(0);
            else if (ot == "user") er_chat = o.at("sender_user").at("id").as_int(0);
        }
        if (er_chat != 0 && er_chat != out.chat_id) {
            out.is_forwarded = true;
            out.fwd_type = "external_reply";
            out.fwd_chat_id = er_chat;
            out.fwd_msg_id = er.at("message_id").as_int(0);
        }
    }

    // Extract URLs from raw text, entities, caption_entities, and link_preview_options
    out.canonical_urls = extract_canonical_urls(out.raw_text);
    auto scan_entities = [&](const Json& ents) {
        if (!ents.is_array()) return;
        for (const auto& e : ents.arr) {
            if (e.has("url")) {
                auto more = extract_canonical_urls(e.at("url").as_str());
                out.canonical_urls.insert(out.canonical_urls.end(), more.begin(), more.end());
            }
        }
    };
    scan_entities(msg.at("entities"));
    scan_entities(msg.at("caption_entities"));
    if (msg.has("link_preview_options") && msg.at("link_preview_options").has("url")) {
        auto more = extract_canonical_urls(msg.at("link_preview_options").at("url").as_str());
        out.canonical_urls.insert(out.canonical_urls.end(), more.begin(), more.end());
    }
    std::sort(out.canonical_urls.begin(), out.canonical_urls.end());
    out.canonical_urls.erase(std::unique(out.canonical_urls.begin(), out.canonical_urls.end()), out.canonical_urls.end());

    // Helper: pick largest PhotoSize <= 1280px (optimal for both DINOv2 & crisp Tesseract OCR)
    auto pick_photo_size = [](const Json& arr) -> const Json* {
        if (!arr.is_array() || arr.arr.empty()) return nullptr;
        const Json* best = nullptr;
        int best_dim = 0;
        for (const auto& ps : arr.arr) {
            int dim = std::max(static_cast<int>(ps.at("width").as_int(0)),
                               static_cast<int>(ps.at("height").as_int(0)));
            if (dim <= 1280 && dim >= best_dim) { best = &ps; best_dim = dim; }
        }
        return best ? best : &arr.arr.back();
    };

    // Detect in-chat reply & bot pings
    if (msg.has("reply_to_message") && msg.at("reply_to_message").is_object()) {
        out.is_reply_in_chat = true;
    }
    if (msg.has("via_bot") && msg.at("via_bot").is_object()) {
        out.has_bot_ping = true;
    }
    if (!out.raw_text.empty() && has_bot_mention_or_cmd(out.raw_text)) {
        out.has_bot_ping = true;
    }

    // Strict MediaKind classification (NEVER conflate Video/Animation with Photo!)
    out.media_kind = MediaKind::None;
    out.has_image = false;
    if (msg.has("photo") && msg.at("photo").is_array() && !msg.at("photo").arr.empty()) {
        const Json* chosen = pick_photo_size(msg.at("photo"));
        out.media_kind = MediaKind::Photo;
        out.has_image = true;
        file_id_out = chosen->at("file_id").as_str();
        out.file_unique_id = chosen->at("file_unique_id").as_str();
    } else if (msg.has("document") && msg.at("document").is_object()) {
        const auto& doc = msg.at("document");
        out.file_unique_id = doc.at("file_unique_id").as_str();
        std::string mime = doc.at("mime_type").as_str();
        if (mime.rfind("image/", 0) == 0) {
            out.media_kind = MediaKind::ImageDoc;
            int64_t fsz = doc.at("file_size").as_int(0);
            if (fsz > 0 && fsz <= 2 * 1024 * 1024) {
                out.has_image = true;
                file_id_out = doc.at("file_id").as_str();
            } else if (doc.has("thumbnail") && doc.at("thumbnail").is_object()) {
                out.has_image = true;
                file_id_out = doc.at("thumbnail").at("file_id").as_str();
            }
        } else {
            out.media_kind = MediaKind::Document;
        }
    } else if (msg.has("video") && msg.at("video").is_object()) {
        const auto& v = msg.at("video");
        out.media_kind = MediaKind::Video;
        out.file_unique_id = v.at("file_unique_id").as_str();
        // Save cover/thumbnail file_id, but download ONLY if pre-encoder media gate allows!
        if (const Json* cov = pick_photo_size(v.at("cover"))) {
            file_id_out = cov->at("file_id").as_str();
        } else if (v.has("thumbnail") && v.at("thumbnail").is_object()) {
            file_id_out = v.at("thumbnail").at("file_id").as_str();
        }
    } else if (msg.has("animation") && msg.at("animation").is_object()) {
        out.media_kind = MediaKind::Animation;
        if (out.is_forwarded) {
            out.file_unique_id = msg.at("animation").at("file_unique_id").as_str();
        }
    } else if (msg.has("video_note") && msg.at("video_note").is_object()) {
        out.media_kind = MediaKind::VideoNote;
        if (out.is_forwarded) {
            out.file_unique_id = msg.at("video_note").at("file_unique_id").as_str();
        }
    } else if (msg.has("sticker") && msg.at("sticker").is_object()) {
        out.media_kind = MediaKind::Sticker;
        if (out.raw_text.empty() && out.canonical_urls.empty()) return false;
    } else if ((msg.has("audio") && msg.at("audio").is_object()) ||
               (msg.has("voice") && msg.at("voice").is_object())) {
        out.media_kind = MediaKind::Audio;
        if (out.raw_text.empty() && out.canonical_urls.empty()) return false;
    }
    return true;
}

bool TelegramBotRunner::download_tg_file(const std::string& file_id, std::vector<uint8_t>& out_bytes) {
    if (file_id.empty()) return false;
    std::string api_url = "https://api.telegram.org/bot" + cfg_.token + "/getFile";
    Json req = Json::make_obj();
    req.obj["file_id"] = Json::make_str(file_id);
    auto r = http_.post_json(api_url, req.dump(), 15);
    if (r.status != 200) return false;
    Json resp;
    if (!Json::parse(r.body, resp) || !resp.at("ok").as_bool(false)) return false;
    std::string fpath = resp.at("result").at("file_path").as_str();
    if (fpath.empty()) return false;
    std::string dl_url = "https://api.telegram.org/file/bot" + cfg_.token + "/" + fpath;
    auto dr = http_.get_bytes(dl_url, out_bytes, 2 * 1024 * 1024, 20);
    return dr.status == 200 && !out_bytes.empty();
}

bool TelegramBotRunner::rate_limit_allow(int64_t chat_id) {
    auto now = std::chrono::steady_clock::now();
    if (now < flood_wait_until_) return false;
    auto& q = sent_times_by_chat_[chat_id];
    while (!q.empty() &&
           std::chrono::duration_cast<std::chrono::seconds>(now - q.front()).count() >= 60) {
        q.pop_front();
    }
    if (q.size() >= 15) return false; // safely below TG 20 msg/min per-group limit
    q.push_back(now);
    return true;
}

void TelegramBotRunner::send_bayan_reply(const LogicalPost& post, const BayanResult& res) {
    if (res.cls == BayanClass::Norm) return;
    if (already_replied(post.chat_id, post.msg_id)) return;

    const int tier_idx = static_cast<int>(res.cls) - 1;
    const std::string& sticker_id =
        (tier_idx >= 0 && tier_idx < 3) ? cfg_.tier_sticker_ids[static_cast<size_t>(tier_idx)] : std::string{};
    const bool use_sticker = !sticker_id.empty();

    std::string text = bayan_emoji(res.cls);
    if (cfg_.show_origin_link && res.best_match_msg_id > 0 && post.chat_id < -1000000000000LL) {
        int64_t internal_id = -(post.chat_id + 1000000000000LL);
        text += " https://t.me/c/" + std::to_string(internal_id) + "/" + std::to_string(res.best_match_msg_id);
    }

    int64_t proof_target_id = res.best_match_msg_id;
    if (proof_target_id < 0) {
        // Negative sub-ID from multi-image X post: -(orig_msg_id * 10 + idx + 1)
        proof_target_id = (-proof_target_id - 1) / 10;
    }

    if (cfg_.shadow_mode) {
        std::fprintf(stdout,
            "[SHADOW] chat=%lld msg=%lld cls=%d(%s) p_bayan=%.3f match=#%lld dt=%.0fs cosT=%.3f cosV=%.3f reason=%s %.1fms -> WOULD REPLY: %s%s\n",
            static_cast<long long>(post.chat_id), static_cast<long long>(post.msg_id),
            static_cast<int>(res.cls), bayan_label_ru(res.cls), res.p_bayan,
            static_cast<long long>(res.best_match_msg_id), res.best_match_dt_sec,
            res.best_cos_t, res.best_cos_v, res.reason.c_str(), res.latency_total_ms,
            use_sticker ? ("STICKER:" + std::to_string(tier_idx + 1)).c_str() : text.c_str(),
            (cfg_.send_proof_reply && proof_target_id > 0 && proof_target_id != post.msg_id)
                ? (" + Proof->#" + std::to_string(proof_target_id)).c_str() : "");
        std::fflush(stdout);
        mark_replied(post.chat_id, post.msg_id);
        return;
    }

    if (!rate_limit_allow(post.chat_id)) {
        std::fprintf(stderr, "[RateLimit] Skipping reply to chat=%lld msg=%lld\n",
                     static_cast<long long>(post.chat_id), static_cast<long long>(post.msg_id));
        return;
    }

    std::string msg_url = "https://api.telegram.org/bot" + cfg_.token + "/sendMessage";
    HttpClient::Response r;
    bool sent_as_sticker = false;

    if (use_sticker) {
        Json sp = Json::make_obj();
        sp.obj["chat_id"] = Json::make_int(post.chat_id);
        sp.obj["sticker"] = Json::make_str(sticker_id);
        sp.obj["disable_notification"] = Json::make_bool(true);
        Json rp = Json::make_obj();
        rp.obj["message_id"] = Json::make_int(post.msg_id);
        rp.obj["allow_sending_without_reply"] = Json::make_bool(false);
        sp.obj["reply_parameters"] = std::move(rp);

        std::string st_url = "https://api.telegram.org/bot" + cfg_.token + "/sendSticker";
        r = http_.post_json(st_url, sp.dump(), 15);
        if (r.status == 200) {
            sent_as_sticker = true;
        } else if (r.status != 429) {
            std::fprintf(stderr, "[TG sendSticker err -> fallback text] tier=%d status=%ld err=%s body=%s\n",
                         tier_idx + 1, r.status, r.error.c_str(), r.body.c_str());
        }
    }

    if (!sent_as_sticker && r.status != 429) {
        Json payload = Json::make_obj();
        payload.obj["chat_id"] = Json::make_int(post.chat_id);
        payload.obj["text"] = Json::make_str(text);
        payload.obj["disable_notification"] = Json::make_bool(true);

        Json rp = Json::make_obj();
        rp.obj["message_id"] = Json::make_int(post.msg_id);
        rp.obj["allow_sending_without_reply"] = Json::make_bool(false);
        payload.obj["reply_parameters"] = std::move(rp);

        Json lpo = Json::make_obj();
        lpo.obj["is_disabled"] = Json::make_bool(true);
        payload.obj["link_preview_options"] = std::move(lpo);

        r = http_.post_json(msg_url, payload.dump(), 15);
    }

    if (r.status == 429) {
        Json jr;
        int retry = 5;
        if (Json::parse(r.body, jr)) {
            retry = static_cast<int>(jr.at("parameters").at("retry_after").as_int(5));
        }
        flood_wait_until_ = std::chrono::steady_clock::now() + std::chrono::seconds(std::clamp(retry, 1, 120));
        std::fprintf(stderr, "[TG 429] retry_after=%ds (backing off)\n", retry);
    } else if (r.status != 200) {
        std::fprintf(stderr, "[TG sendMessage err] status=%ld err=%s body=%s\n", r.status, r.error.c_str(), r.body.c_str());
    } else {
        mark_replied(post.chat_id, post.msg_id);
        std::fprintf(stdout,
            "[SENT] chat=%lld msg=%lld -> %s%s (p=%.3f p_news=%.3f[%s] match=#%lld dt=%.0fs reason=%s %.1fms)\n",
            static_cast<long long>(post.chat_id), static_cast<long long>(post.msg_id),
            sent_as_sticker ? ("STICKER_T" + std::to_string(tier_idx + 1) + " ").c_str() : "",
            text.c_str(), res.p_bayan, res.p_is_news, news_aux_name(res.news_aux_cls),
            static_cast<long long>(res.best_match_msg_id),
            res.best_match_dt_sec, res.reason.c_str(), res.latency_total_ms);
        std::fflush(stdout);

        // Follow-up message: reply informative "Proof" card directly to the earlier original message
        if (cfg_.send_proof_reply && proof_target_id > 0 && proof_target_id != post.msg_id &&
            rate_limit_allow(post.chat_id)) {
            Json proof_payload = Json::make_obj();
            proof_payload.obj["chat_id"] = Json::make_int(post.chat_id);
            proof_payload.obj["text"] = Json::make_str(format_proof_html(res));
            proof_payload.obj["parse_mode"] = Json::make_str("HTML");
            proof_payload.obj["disable_notification"] = Json::make_bool(true);

            Json plpo = Json::make_obj();
            plpo.obj["is_disabled"] = Json::make_bool(true);
            proof_payload.obj["link_preview_options"] = std::move(plpo);

            Json prp = Json::make_obj();
            prp.obj["message_id"] = Json::make_int(proof_target_id);
            prp.obj["allow_sending_without_reply"] = Json::make_bool(false);
            proof_payload.obj["reply_parameters"] = std::move(prp);

            auto pr = http_.post_json(msg_url, proof_payload.dump(), 15);
            if (pr.status == 429) {
                Json jr;
                int retry = 5;
                if (Json::parse(pr.body, jr)) {
                    retry = static_cast<int>(jr.at("parameters").at("retry_after").as_int(5));
                }
                flood_wait_until_ = std::chrono::steady_clock::now() + std::chrono::seconds(std::clamp(retry, 1, 120));
                std::fprintf(stderr, "[TG 429 proof] retry_after=%ds\n", retry);
            } else if (pr.status != 200) {
                std::fprintf(stderr, "[TG proof err] target=#%lld status=%ld err=%s body=%s\n",
                             static_cast<long long>(proof_target_id), pr.status, pr.error.c_str(), pr.body.c_str());
            } else {
                std::fprintf(stdout, "[SENT:PROOF] chat=%lld target=#%lld (for bayan=#%lld)\n",
                             static_cast<long long>(post.chat_id),
                             static_cast<long long>(proof_target_id),
                             static_cast<long long>(post.msg_id));
                std::fflush(stdout);
            }
        }
    }
}

void TelegramBotRunner::enrich_x_links(LogicalPost& post, std::vector<std::vector<uint8_t>>& extra_images) {
    if (post.canonical_urls.empty()) return;
    int enriched_cnt = 0;
    for (const auto& u : post.canonical_urls) {
        if (u.rfind("x:", 0) != 0) continue;
        std::string status_id = u.substr(2);
        if (status_id.size() < 6) continue;

        std::string api_url = "https://api.fxtwitter.com/i/status/" + status_id;
        std::vector<uint8_t> raw;
        auto r = http_.get_bytes(api_url, raw, 256 * 1024, 5);
        if (r.status != 200 || raw.empty()) {
            std::fprintf(stderr, "[X-Enrich] status=%ld err=%s for %s\n", r.status, r.error.c_str(), api_url.c_str());
            continue;
        }

        Json root;
        std::string body(reinterpret_cast<const char*>(raw.data()), raw.size());
        if (!Json::parse(body, root) || !root.has("tweet") || !root.at("tweet").is_object()) continue;
        const auto& tw = root.at("tweet");
        std::string tw_text = tw.at("text").as_str();
        if (tw.has("quote") && tw.at("quote").is_object()) {
            std::string qt = tw.at("quote").at("text").as_str();
            if (!qt.empty()) {
                if (!tw_text.empty()) tw_text += " ";
                tw_text += qt;
            }
        }
        if (!tw_text.empty()) {
            if (!post.raw_text.empty()) post.raw_text += "\n";
            post.raw_text += tw_text;
        }

        int fetched_imgs = 0;
        if (tw.has("media") && tw.at("media").is_object()) {
            const auto& med = tw.at("media");
            std::vector<std::string> img_urls;
            if (med.has("photos") && med.at("photos").is_array()) {
                for (const auto& ph : med.at("photos").arr) {
                    std::string iu = ph.at("url").as_str();
                    if (!iu.empty() && is_allowed_twitter_media_url(iu) && img_urls.size() < 4) {
                        img_urls.push_back(std::move(iu));
                    }
                }
            }
            if (img_urls.empty() && med.has("videos") && med.at("videos").is_array() && !med.at("videos").arr.empty()) {
                std::string iu = med.at("videos").arr.front().at("thumbnail_url").as_str();
                if (!iu.empty() && is_allowed_twitter_media_url(iu)) img_urls.push_back(std::move(iu));
            }
            for (std::string img_url : img_urls) {
                size_t orig_pos = img_url.find("name=orig");
                if (orig_pos != std::string::npos) img_url.replace(orig_pos, 9, "name=medium");
                std::vector<uint8_t> ib;
                auto ir = http_.get_bytes(img_url, ib, 3 * 1024 * 1024, 6);
                if (ir.status == 200 && !ib.empty()) {
                    if (!post.has_image) {
                        post.image_bytes = std::move(ib);
                        post.has_image = true;
                    } else {
                        extra_images.push_back(std::move(ib));
                    }
                    ++fetched_imgs;
                }
            }
        }

        std::fprintf(stdout, "[X-Enrich] x:%s text=%zuB imgs=%d\n",
                     status_id.c_str(), tw_text.size(), fetched_imgs);
        std::fflush(stdout);
        if (++enriched_cnt >= 2) break; // Enrich up to 2 X links per message
    }
}

void TelegramBotRunner::handle_logical_post(LogicalPost& post, const std::string& file_id, bool is_edit) {
    bool is_e2e_dm = (cfg_.e2e_dm_user_id != 0 && post.chat_id == cfg_.e2e_dm_user_id);
    bool has_external_url = !post.canonical_urls.empty();
    if (has_external_url && post.chat_id < -1000000000000LL) {
        std::string self_prefix = "tg:" + std::to_string(-(post.chat_id + 1000000000000LL)) + "/";
        bool any_non_self = false;
        for (const auto& u : post.canonical_urls) {
            if (u.rfind(self_prefix, 0) != 0) { any_non_self = true; break; }
        }
        has_external_url = any_non_self;
    }
    post.has_external_url = has_external_url;
    const std::string pre_canon = canonical_text(post.raw_text);
    const CaptionKind pre_cap = classify_caption(pre_canon, has_external_url);

    // Stage-0 Pre-Encoder Media Gate (0 ms drop for personal videos/GIFs/circles/stickers & short chat!)
    if (!is_e2e_dm) {
        if (post.media_kind == MediaKind::Animation ||
            post.media_kind == MediaKind::VideoNote ||
            post.media_kind == MediaKind::Sticker ||
            post.media_kind == MediaKind::Audio) {
            if (!post.is_forwarded && !has_external_url && pre_cap != CaptionKind::Editorial) {
                return;
            }
        }
        if (post.media_kind == MediaKind::Video) {
            const bool video_eligible =
                post.is_forwarded || has_external_url || (pre_cap == CaptionKind::Editorial);
            if (!video_eligible) {
                return; // Zero-cost drop of personal unforwarded videos (#5697, #405079, etc.)
            }
            if (!file_id.empty()) post.has_image = true;
        }
        if (post.media_kind == MediaKind::None || post.media_kind == MediaKind::Document) {
            if (!post.is_forwarded && !has_external_url && pre_cap != CaptionKind::Editorial) {
                return; // Drop short unforwarded personal chat (#1096) before USER2 & cache!
            }
        }
    } else if (post.media_kind == MediaKind::Video && !file_id.empty()) {
        post.has_image = true;
    }

    const bool media_can_react =
        (post.media_kind == MediaKind::Photo || post.media_kind == MediaKind::ImageDoc) ||
        (post.media_kind == MediaKind::Video && (post.is_forwarded || has_external_url || pre_cap == CaptionKind::Editorial));
    bool should_react = is_e2e_dm || (!cfg_.only_forwards) || post.is_forwarded || media_can_react || has_external_url;

    if (!should_react && !post.has_image && post.canonical_urls.empty() && post.raw_text.size() < 50) {
        return;
    }

    if (post.has_image && !file_id.empty()) {
        if (post.file_unique_id.empty() || !cache_.has_vis_for_file_unique_id(post.file_unique_id)) {
            download_tg_file(file_id, post.image_bytes);
        }
    }

    std::vector<std::vector<uint8_t>> extra_x_images;
    if (has_external_url) {
        enrich_x_links(post, extra_x_images);
    }

    double grace = is_e2e_dm ? 0.0 : cfg_.same_sender_grace_sec;
    auto res = clf_.classify(post, true, cfg_.tau_override, grace);

    // Index extra photos from multi-image X posts using unique negative sub-IDs so SQLite PK never overwrites main post!
    for (size_t idx = 0; idx < extra_x_images.size(); ++idx) {
        LogicalPost ep;
        ep.chat_id = post.chat_id;
        ep.msg_id = -(post.msg_id * 10 + static_cast<int64_t>(idx) + 1);
        ep.ts = post.ts;
        ep.from_id = post.from_id;
        ep.has_image = true;
        ep.image_bytes = std::move(extra_x_images[idx]);
        auto er = clf_.classify(ep, true, cfg_.tau_override, grace);
        if (res.cls == BayanClass::Norm && er.cls != BayanClass::Norm) {
            res = er;
        }
    }
    cache_.prune(post.ts);

    bool copypaste_bayan = (!should_react && post.raw_text.size() >= 80 &&
                            res.cls != BayanClass::Norm && res.p_bayan >= 0.88f && res.best_cos_t >= 0.91f);

    bool not_stale = is_e2e_dm || (static_cast<int64_t>(std::time(nullptr)) - post.ts <= cfg_.stale_reply_max_age_sec);
    if ((should_react || copypaste_bayan) && res.cls != BayanClass::Norm && not_stale) {
        send_bayan_reply(post, res);
    } else if (post.is_forwarded || post.has_image || has_external_url || is_e2e_dm || is_edit) {
        std::fprintf(stdout,
            "[CHECK%s] chat=%lld msg=%lld med=%d fwd=%d img=%d url=%d cls=%d(%s) p_news=%.3f(%s) p_bayan=%.3f cosT=%.3f cosV=%.3f reason=%s ing=%d %.1fms\n",
            is_edit ? ":EDIT" : "",
            static_cast<long long>(post.chat_id), static_cast<long long>(post.msg_id),
            static_cast<int>(post.media_kind),
            post.is_forwarded ? 1 : 0, post.has_image ? 1 : 0, has_external_url ? 1 : 0,
            static_cast<int>(res.cls), bayan_label_ru(res.cls),
            res.p_is_news, news_aux_name(res.news_aux_cls),
            res.p_bayan, res.best_cos_t, res.best_cos_v,
            res.reason.c_str(), res.ingested ? 1 : 0, res.latency_total_ms);
        std::fflush(stdout);
    }
}

void TelegramBotRunner::handle_album(PendingAlbum& pa) {
    if (pa.items.empty()) return;
    bool is_e2e_dm = (cfg_.e2e_dm_user_id != 0 && pa.post.chat_id == cfg_.e2e_dm_user_id);
    double grace = is_e2e_dm ? 0.0 : cfg_.same_sender_grace_sec;

    bool has_external_url = !pa.post.canonical_urls.empty();
    if (has_external_url && pa.post.chat_id < -1000000000000LL) {
        std::string self_prefix = "tg:" + std::to_string(-(pa.post.chat_id + 1000000000000LL)) + "/";
        bool any_non_self = false;
        for (const auto& u : pa.post.canonical_urls) {
            if (u.rfind(self_prefix, 0) != 0) { any_non_self = true; break; }
        }
        has_external_url = any_non_self;
    }
    pa.post.has_external_url = has_external_url;
    const CaptionKind album_cap = classify_caption(canonical_text(pa.post.raw_text), has_external_url);

    BayanResult best_bayan;
    LogicalPost reply_target = pa.post;
    bool found_bayan = false;

    for (size_t i = 0; i < pa.items.size(); ++i) {
        const auto& it = pa.items[i];
        // Pre-encoder media gate for album items (drop unforwarded personal videos in albums!)
        if (!is_e2e_dm && it.media_kind == MediaKind::Video &&
            !pa.post.is_forwarded && !has_external_url && album_cap != CaptionKind::Editorial) {
            continue;
        }
        LogicalPost item_post = pa.post;
        item_post.msg_id = it.msg_id; // Distinct PK per album photo in SQLite!
        item_post.media_kind = it.media_kind;
        item_post.has_image = it.has_image || (it.media_kind == MediaKind::Video && !it.file_id.empty());
        item_post.file_unique_id = it.file_unique_id;
        // Keep parent album canonical_urls on i > 0 so VETO 1g (ig:/x:/yt:) & NewsGate preserve URL context!
        if (i > 0) {
            item_post.raw_text.clear();
        }
        if (item_post.has_image && !it.file_id.empty()) {
            if (item_post.file_unique_id.empty() || !cache_.has_vis_for_file_unique_id(item_post.file_unique_id)) {
                download_tg_file(it.file_id, item_post.image_bytes);
            }
        }
        std::vector<std::vector<uint8_t>> extra_x;
        if (i == 0 && !item_post.canonical_urls.empty()) {
            enrich_x_links(item_post, extra_x);
        }
        auto res = clf_.classify(item_post, true, cfg_.tau_override, grace);
        if (res.cls != BayanClass::Norm &&
            (!found_bayan || static_cast<int>(res.cls) > static_cast<int>(best_bayan.cls))) {
            found_bayan = true;
            best_bayan = res;
            reply_target = item_post;
        }
        for (size_t xi = 0; xi < extra_x.size(); ++xi) {
            LogicalPost ep;
            ep.chat_id = item_post.chat_id;
            ep.msg_id = -(item_post.msg_id * 10 + static_cast<int64_t>(xi) + 1);
            ep.ts = item_post.ts;
            ep.from_id = item_post.from_id;
            ep.has_image = true;
            ep.image_bytes = std::move(extra_x[xi]);
            auto er = clf_.classify(ep, true, cfg_.tau_override, grace);
            if (er.cls != BayanClass::Norm &&
                (!found_bayan || static_cast<int>(er.cls) > static_cast<int>(best_bayan.cls))) {
                found_bayan = true;
                best_bayan = er;
                reply_target = item_post;
            }
        }
    }
    cache_.prune(pa.post.ts);

    bool not_stale = is_e2e_dm || (static_cast<int64_t>(std::time(nullptr)) - reply_target.ts <= cfg_.stale_reply_max_age_sec);
    if (found_bayan && not_stale && !already_replied(reply_target.chat_id, pa.post.msg_id)) {
        send_bayan_reply(reply_target, best_bayan);
        mark_replied(reply_target.chat_id, pa.post.msg_id);
    } else {
        std::fprintf(stdout,
            "[CHECK:ALBUM] chat=%lld msg=%lld items=%zu cls=0(норм)\n",
            static_cast<long long>(pa.post.chat_id), static_cast<long long>(pa.post.msg_id),
            pa.items.size());
        std::fflush(stdout);
    }
}

int TelegramBotRunner::run(std::atomic<bool>& stop_flag) {
    if (!http_.init()) {
        std::fprintf(stderr, "[Bot] Fatal: failed to dlopen libcurl\n");
        return 1;
    }
    int64_t offset = cache_.get_meta_i64("tg_update_offset", 0);
    std::string chats_str = "ALL";
    if (!cfg_.allowed_chat_ids.empty()) {
        chats_str.clear();
        for (size_t i = 0; i < cfg_.allowed_chat_ids.size(); ++i) {
            if (i) chats_str.push_back(',');
            chats_str += std::to_string(cfg_.allowed_chat_ids[i]);
        }
    }
    int n_stickers = 0;
    for (const auto& s : cfg_.tier_sticker_ids) if (!s.empty()) ++n_stickers;
    std::fprintf(stdout, "[Bot] Started long-polling v3 (news_gate=ON, stickers=%d/3, proof=%s, shadow=%s, only_forwards=%s, chats=[%s], offset=%lld)\n",
                 n_stickers,
                 cfg_.send_proof_reply ? "ON" : "OFF",
                 cfg_.shadow_mode ? "ON" : "OFF",
                 cfg_.only_forwards ? "ON" : "OFF",
                 chats_str.c_str(),
                 static_cast<long long>(offset));
    std::fflush(stdout);

    std::string poll_url = "https://api.telegram.org/bot" + cfg_.token + "/getUpdates";
    while (!stop_flag.load()) {
        auto now = std::chrono::steady_clock::now();
        for (auto it = albums_.begin(); it != albums_.end(); ) {
            auto age_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - it->second.last_update).count();
            auto total_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - it->second.first_seen).count();
            if (age_ms >= 900 || total_ms >= 3500) {
                handle_album(it->second);
                it = albums_.erase(it);
            } else {
                ++it;
            }
        }

        Json req = Json::make_obj();
        req.obj["offset"] = Json::make_int(offset);
        req.obj["timeout"] = Json::make_int(albums_.empty() ? 25 : 1);
        Json allowed = Json::make_arr();
        allowed.arr.push_back(Json::make_str("message"));
        allowed.arr.push_back(Json::make_str("edited_message"));
        req.obj["allowed_updates"] = std::move(allowed);

        auto resp = http_.post_json(poll_url, req.dump(), 35);
        if (resp.status != 200) {
            std::fprintf(stderr, "[Bot] getUpdates failed: status=%ld err=%s\n", resp.status, resp.error.c_str());
            std::this_thread::sleep_for(std::chrono::seconds(3));
            continue;
        }
        Json root;
        if (!Json::parse(resp.body, root) || !root.at("ok").as_bool(false)) {
            std::this_thread::sleep_for(std::chrono::seconds(2));
            continue;
        }

        bool offset_dirty = false;
        for (const auto& upd : root.at("result").arr) {
            if (stop_flag.load()) break;
            int64_t uid = upd.at("update_id").as_int(0);
            if (uid >= offset) {
                offset = uid + 1;
                offset_dirty = true;
            }
            bool is_edit = upd.has("edited_message") && !upd.has("message");
            if (!upd.has("message") && !is_edit) continue;
            const Json& jmsg = is_edit ? upd.at("edited_message") : upd.at("message");

            LogicalPost post;
            std::string file_id;
            if (!parse_message(jmsg, post, file_id, is_edit)) continue;

            if (!is_edit && !post.media_group_id.empty()) {
                std::string album_key = std::to_string(post.chat_id) + ":" + post.media_group_id;
                auto& pa = albums_[album_key];
                auto now_tp = std::chrono::steady_clock::now();
                if (pa.items.empty()) {
                    pa.post = post;
                    pa.first_seen = now_tp;
                } else {
                    pa.post.msg_id = std::min(pa.post.msg_id, post.msg_id);
                    if (pa.post.raw_text.empty() && !post.raw_text.empty()) pa.post.raw_text = post.raw_text;
                    if (!post.canonical_urls.empty()) {
                        pa.post.canonical_urls.insert(pa.post.canonical_urls.end(),
                                                      post.canonical_urls.begin(), post.canonical_urls.end());
                        std::sort(pa.post.canonical_urls.begin(), pa.post.canonical_urls.end());
                        pa.post.canonical_urls.erase(
                            std::unique(pa.post.canonical_urls.begin(), pa.post.canonical_urls.end()),
                            pa.post.canonical_urls.end());
                    }
                    if (!pa.post.is_forwarded && post.is_forwarded) {
                        pa.post.is_forwarded = true;
                        pa.post.fwd_type = post.fwd_type;
                        pa.post.fwd_chat_id = post.fwd_chat_id;
                        pa.post.fwd_msg_id = post.fwd_msg_id;
                        pa.post.fwd_date = post.fwd_date;
                    }
                }
                if (static_cast<int>(pa.items.size()) < cfg_.max_album_items) {
                    pa.items.push_back({post.msg_id, std::move(file_id), post.file_unique_id, post.media_kind, post.has_image});
                }
                pa.last_update = now_tp;
                if (albums_.size() > 64) {
                    auto oldest = std::min_element(albums_.begin(), albums_.end(),
                        [](const auto& a, const auto& b) { return a.second.first_seen < b.second.first_seen; });
                    if (oldest != albums_.end()) {
                        handle_album(oldest->second);
                        albums_.erase(oldest);
                    }
                }
            } else {
                handle_logical_post(post, file_id, is_edit);
            }
        }
        if (offset_dirty) {
            cache_.set_meta_i64("tg_update_offset", offset);
        }
    }
    return 0;
}

} // namespace bayan
