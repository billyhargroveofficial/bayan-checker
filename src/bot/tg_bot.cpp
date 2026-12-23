#include "tg_bot.hpp"
#include "../pipeline/text_normalizer.hpp"

#include <algorithm>
#include <cstdio>
#include <ctime>
#include <thread>

namespace bayan {

bool TelegramBotRunner::parse_message(const Json& msg, LogicalPost& out, std::string& file_id_out) {
    if (!msg.is_object()) return false;
    const auto& chat = msg.at("chat");
    out.chat_id = chat.at("id").as_int(0);
    bool is_e2e_dm = (cfg_.e2e_dm_user_id != 0 && out.chat_id == cfg_.e2e_dm_user_id);
    if (cfg_.allowed_chat_id != 0 && out.chat_id != cfg_.allowed_chat_id && !is_e2e_dm) return false;

    out.msg_id = msg.at("message_id").as_int(0);
    out.ts = msg.at("date").as_int(static_cast<int64_t>(std::time(nullptr)));
    if (msg.has("from")) {
        if (msg.at("from").at("is_bot").as_bool(false)) return false; // ignore bots
        out.from_id = msg.at("from").at("id").as_int(0);
    }
    if (msg.has("media_group_id")) {
        out.media_group_id = msg.at("media_group_id").as_str();
    }

    // Text or caption
    if (msg.has("text")) out.raw_text = msg.at("text").as_str();
    else if (msg.has("caption")) out.raw_text = msg.at("caption").as_str();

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
        if (er_chat != 0 && er_chat != out.chat_id) {
            out.is_forwarded = true;
            out.fwd_type = "external_reply";
            out.fwd_chat_id = er_chat;
            out.fwd_msg_id = er.at("message_id").as_int(0);
        }
    }

    // Extract URLs from entities / caption_entities / link_preview_options as well as raw text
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

    // Select optimal media size (640..1280px) so both DINOv2 and Tesseract OCR read crisp tweet text!
    if (msg.has("photo") && msg.at("photo").is_array() && !msg.at("photo").arr.empty()) {
        const Json* chosen = &msg.at("photo").arr.back();
        for (const auto& ps : msg.at("photo").arr) {
            int w = static_cast<int>(ps.at("width").as_int(0));
            int h = static_cast<int>(ps.at("height").as_int(0));
            int dim = std::max(w, h);
            if (dim >= 640 && dim <= 1280) { chosen = &ps; break; }
        }
        out.has_image = true;
        file_id_out = chosen->at("file_id").as_str();
        out.file_unique_id = chosen->at("file_unique_id").as_str();
    } else if (msg.has("document") && msg.at("document").is_object()) {
        const auto& doc = msg.at("document");
        std::string mime = doc.at("mime_type").as_str();
        if (mime.rfind("image/", 0) == 0) {
            out.has_image = true;
            out.file_unique_id = doc.at("file_unique_id").as_str();
            int64_t fsz = doc.at("file_size").as_int(0);
            if (fsz > 0 && fsz <= 2 * 1024 * 1024) {
                file_id_out = doc.at("file_id").as_str();
            } else if (doc.has("thumbnail") && doc.at("thumbnail").is_object()) {
                file_id_out = doc.at("thumbnail").at("file_id").as_str();
            }
        }
    } else if (msg.has("video") && msg.at("video").is_object()) {
        const auto& v = msg.at("video");
        out.file_unique_id = v.at("file_unique_id").as_str();
        if (v.has("cover") && v.at("cover").is_array() && !v.at("cover").arr.empty()) {
            out.has_image = true;
            file_id_out = v.at("cover").arr.front().at("file_id").as_str();
        } else if (v.has("thumbnail") && v.at("thumbnail").is_object()) {
            out.has_image = true;
            file_id_out = v.at("thumbnail").at("file_id").as_str();
        }
    } else if (msg.has("animation") && msg.at("animation").is_object()) {
        const auto& a = msg.at("animation");
        out.file_unique_id = a.at("file_unique_id").as_str();
        if (a.has("thumbnail") && a.at("thumbnail").is_object()) {
            out.has_image = true;
            file_id_out = a.at("thumbnail").at("file_id").as_str();
        }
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

bool TelegramBotRunner::rate_limit_allow() {
    auto now = std::chrono::steady_clock::now();
    while (!sent_times_.empty() &&
           std::chrono::duration_cast<std::chrono::seconds>(now - sent_times_.front()).count() >= 60) {
        sent_times_.pop_front();
    }
    if (sent_times_.size() >= 15) return false; // safely below TG 20 msg/min group limit
    sent_times_.push_back(now);
    return true;
}

void TelegramBotRunner::send_bayan_reply(const LogicalPost& post, const BayanResult& res) {
    if (res.cls == BayanClass::Norm) return;
    std::string text = bayan_emoji(res.cls);
    if (cfg_.show_origin_link && res.best_match_msg_id > 0 && post.chat_id < -1000000000000LL) {
        int64_t internal_id = -(post.chat_id + 1000000000000LL);
        text += " https://t.me/c/" + std::to_string(internal_id) + "/" + std::to_string(res.best_match_msg_id);
    }

    if (cfg_.shadow_mode) {
        std::fprintf(stdout,
            "[SHADOW] chat=%lld msg=%lld cls=%d(%s) p_bayan=%.3f match=#%lld dt=%.0fs cosT=%.3f cosV=%.3f %.1fms -> WOULD REPLY: %s\n",
            static_cast<long long>(post.chat_id), static_cast<long long>(post.msg_id),
            static_cast<int>(res.cls), bayan_label_ru(res.cls), res.p_bayan,
            static_cast<long long>(res.best_match_msg_id), res.best_match_dt_sec,
            res.best_cos_t, res.best_cos_v, res.latency_total_ms, text.c_str());
        std::fflush(stdout);
        return;
    }

    if (!rate_limit_allow()) {
        std::fprintf(stderr, "[RateLimit] Skipping reply to msg=%lld (15/min cap)\n", static_cast<long long>(post.msg_id));
        return;
    }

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

    std::string url = "https://api.telegram.org/bot" + cfg_.token + "/sendMessage";
    auto r = http_.post_json(url, payload.dump(), 15);
    if (r.status == 429) {
        Json jr;
        if (Json::parse(r.body, jr)) {
            int retry = static_cast<int>(jr.at("parameters").at("retry_after").as_int(5));
            std::fprintf(stderr, "[TG 429] retry_after=%ds\n", retry);
        }
    } else if (r.status != 200) {
        std::fprintf(stderr, "[TG sendMessage err] status=%ld err=%s body=%s\n", r.status, r.error.c_str(), r.body.c_str());
    } else {
        std::fprintf(stdout,
            "[SENT] chat=%lld msg=%lld -> %s (p=%.3f match=#%lld dt=%.0fs %.1fms)\n",
            static_cast<long long>(post.chat_id), static_cast<long long>(post.msg_id),
            text.c_str(), res.p_bayan, static_cast<long long>(res.best_match_msg_id),
            res.best_match_dt_sec, res.latency_total_ms);
        std::fflush(stdout);
    }
}

void TelegramBotRunner::enrich_x_links(LogicalPost& post) {
    if (post.canonical_urls.empty()) return;
    for (const auto& u : post.canonical_urls) {
        // Match canonical "x.com/<user>/status/<id>" or "twitter.com/<user>/status/<id>"
        std::string rest;
        if (u.rfind("x.com/", 0) == 0) rest = u.substr(6);
        else if (u.rfind("twitter.com/", 0) == 0) rest = u.substr(12);
        else continue;

        size_t p1 = rest.find("/status/");
        if (p1 == std::string::npos || p1 == 0) continue;
        std::string user = rest.substr(0, p1);
        std::string id_part = rest.substr(p1 + 8);
        size_t id_end = 0;
        while (id_end < id_part.size() && std::isdigit(static_cast<unsigned char>(id_part[id_end]))) ++id_end;
        if (id_end < 6) continue;
        std::string status_id = id_part.substr(0, id_end);

        std::string api_url = "https://api.fxtwitter.com/" + user + "/status/" + status_id;
        std::vector<uint8_t> raw;
        auto r = http_.get_bytes(api_url, raw, 256 * 1024, 6);
        if (r.status != 200 || raw.empty()) continue;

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

        bool fetched_img = false;
        if (!post.has_image && tw.has("media") && tw.at("media").is_object()) {
            const auto& med = tw.at("media");
            std::string img_url;
            if (med.has("photos") && med.at("photos").is_array() && !med.at("photos").arr.empty()) {
                img_url = med.at("photos").arr.front().at("url").as_str();
            } else if (med.has("videos") && med.at("videos").is_array() && !med.at("videos").arr.empty()) {
                img_url = med.at("videos").arr.front().at("thumbnail_url").as_str();
            }
            if (!img_url.empty()) {
                size_t orig_pos = img_url.find("name=orig");
                if (orig_pos != std::string::npos) img_url.replace(orig_pos, 9, "name=medium");
                std::vector<uint8_t> ib;
                auto ir = http_.get_bytes(img_url, ib, 3 * 1024 * 1024, 8);
                if (ir.status == 200 && !ib.empty()) {
                    post.image_bytes = std::move(ib);
                    post.has_image = true;
                    fetched_img = true;
                }
            }
        }

        std::fprintf(stdout, "[X-Enrich] @%s/status/%s text=%zuB img=%d\n",
                     user.c_str(), status_id.c_str(), tw_text.size(), fetched_img ? 1 : 0);
        std::fflush(stdout);
        break; // Enrich first X link per message
    }
}

void TelegramBotRunner::handle_logical_post(LogicalPost& post, const std::string& file_id) {
    bool is_e2e_dm = (cfg_.e2e_dm_user_id != 0 && post.chat_id == cfg_.e2e_dm_user_id);
    // Standard reaction scope: forwards/reposts, any image/screenshot, or external links
    bool has_external_url = !post.canonical_urls.empty();
    if (has_external_url && post.chat_id < -1000000000000LL) {
        // Ignore self-links quoting messages inside the same chat (t.me/c/<this_chat>/...)
        std::string self_prefix = "t.me/c/" + std::to_string(-(post.chat_id + 1000000000000LL)) + "/";
        bool any_non_self = false;
        for (const auto& u : post.canonical_urls) {
            if (u.find(self_prefix) == std::string::npos) { any_non_self = true; break; }
        }
        has_external_url = any_non_self;
    }
    bool should_react = is_e2e_dm || (!cfg_.only_forwards) || post.is_forwarded || post.has_image || has_external_url;

    // For non-forwarded chatter in groups without media/links and < 50 chars, skip completely
    if (!should_react && !post.has_image && post.canonical_urls.empty() && post.raw_text.size() < 50) {
        return;
    }

    // Stage-0a: Skip Telegram HTTPS file download if exact file_unique_id is already cached!
    if (post.has_image && !file_id.empty()) {
        if (post.file_unique_id.empty() || !cache_.has_vis_for_file_unique_id(post.file_unique_id)) {
            download_tg_file(file_id, post.image_bytes);
        }
    }

    // Automatically fetch tweet text + attached photo for x.com / twitter.com links
    // so later screenshots or Russian TG reposts of the same tweet are caught!
    if (has_external_url) {
        enrich_x_links(post);
    }

    double grace = is_e2e_dm ? 0.0 : cfg_.same_sender_grace_sec;
    auto res = clf_.classify(post, true, cfg_.tau_override, grace);
    cache_.prune(post.ts);

    // Also catch blatant copy-pasted news snippets (>= 100 bytes without forward header)
    // using a strict high-precision bar (p_bayan >= 0.90 && cos_t >= 0.92).
    bool copypaste_bayan = (!should_react && post.raw_text.size() >= 100 &&
                            res.cls != BayanClass::Norm && res.p_bayan >= 0.90f && res.best_cos_t >= 0.92f);

    if ((should_react || copypaste_bayan) && res.cls != BayanClass::Norm) {
        send_bayan_reply(post, res);
    } else if (post.is_forwarded || post.has_image || has_external_url || is_e2e_dm) {
        std::fprintf(stdout,
            "[CHECK] chat=%lld msg=%lld fwd=%d img=%d url=%d cls=0(норм) p_bayan=%.3f cosT=%.3f cosV=%.3f reason=%s %.1fms\n",
            static_cast<long long>(post.chat_id), static_cast<long long>(post.msg_id),
            post.is_forwarded ? 1 : 0, post.has_image ? 1 : 0, has_external_url ? 1 : 0,
            res.p_bayan, res.best_cos_t, res.best_cos_v,
            res.reason.c_str(), res.latency_total_ms);
        std::fflush(stdout);
    }
}

int TelegramBotRunner::run(std::atomic<bool>& stop_flag) {
    if (!http_.init()) {
        std::fprintf(stderr, "[Bot] Fatal: failed to dlopen libcurl\n");
        return 1;
    }
    int64_t offset = cache_.get_meta_i64("tg_update_offset", 0);
    std::fprintf(stdout, "[Bot] Started long-polling (shadow=%s, only_forwards=%s, chat=%lld, offset=%lld)\n",
                 cfg_.shadow_mode ? "ON" : "OFF",
                 cfg_.only_forwards ? "ON" : "OFF",
                 static_cast<long long>(cfg_.allowed_chat_id),
                 static_cast<long long>(offset));
    std::fflush(stdout);

    std::string poll_url = "https://api.telegram.org/bot" + cfg_.token + "/getUpdates";
    while (!stop_flag.load()) {
        // Flush any albums that have settled for >= 900 ms
        auto now = std::chrono::steady_clock::now();
        for (auto it = albums_.begin(); it != albums_.end(); ) {
            auto age_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - it->second.last_update).count();
            if (age_ms >= 900) {
                handle_logical_post(it->second.post, it->second.best_file_id);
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

        for (const auto& upd : root.at("result").arr) {
            int64_t uid = upd.at("update_id").as_int(0);
            if (uid >= offset) {
                offset = uid + 1;
                cache_.set_meta_i64("tg_update_offset", offset);
            }
            if (!upd.has("message")) continue;
            LogicalPost post;
            std::string file_id;
            if (!parse_message(upd.at("message"), post, file_id)) continue;

            if (!post.media_group_id.empty()) {
                auto& pa = albums_[post.media_group_id];
                if (pa.post.msg_id == 0) {
                    pa.post = std::move(post);
                    pa.best_file_id = std::move(file_id);
                } else {
                    pa.post.msg_id = std::min(pa.post.msg_id, post.msg_id);
                    if (pa.post.raw_text.empty() && !post.raw_text.empty()) pa.post.raw_text = post.raw_text;
                    if (!pa.post.is_forwarded && post.is_forwarded) {
                        pa.post.is_forwarded = true;
                        pa.post.fwd_chat_id = post.fwd_chat_id;
                        pa.post.fwd_msg_id = post.fwd_msg_id;
                    }
                    if (pa.best_file_id.empty() && !file_id.empty()) {
                        pa.best_file_id = file_id;
                        pa.post.has_image = true;
                        pa.post.file_unique_id = post.file_unique_id;
                    }
                }
                pa.last_update = std::chrono::steady_clock::now();
            } else {
                handle_logical_post(post, file_id);
            }
        }
    }
    return 0;
}

} // namespace bayan
