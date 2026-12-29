#pragma once

#include "../common/json_min.hpp"
#include "../pipeline/classifier.hpp"
#include "http_client.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace bayan {

struct BotConfig {
    std::string token;
    std::vector<int64_t> allowed_chat_ids; // empty = allow any group/supergroup (NEVER random private DMs!)
    int64_t e2e_dm_user_id = 0;  // Optional: allow private DM E2E testing (set via BAYAN_E2E_DM_USER_ID)
    bool shadow_mode = false;    // log verdicts without sending replies
    bool only_forwards = true;   // trigger replies only on reposts/forwards/images/links
    bool show_origin_link = false;
    bool send_proof_reply = true; // send follow-up "Proof" replying to the matched original message
    std::array<std::string, 3> tier_sticker_ids{}; // [0]=Bayan, [1]=SuperBayan, [2]=GigaBayan
    float tau_override = -1.0f;
    double same_sender_grace_sec = 20.0;
    int max_album_items = 10;
    int64_t stale_reply_max_age_sec = 600;
};

class TelegramBotRunner {
public:
    TelegramBotRunner(BayanClassifier& clf, CacheStore& cache, BotConfig cfg)
        : clf_(clf), cache_(cache), cfg_(std::move(cfg)) {}

    int run(std::atomic<bool>& stop_flag);

private:
    struct MediaAttachment {
        int64_t msg_id = 0;
        std::string file_id;
        std::string file_unique_id;
        MediaKind media_kind = MediaKind::None;
        bool has_image = false;
    };

    struct PendingAlbum {
        LogicalPost post;
        std::vector<MediaAttachment> items;
        std::chrono::steady_clock::time_point first_seen;
        std::chrono::steady_clock::time_point last_update;
    };

    bool is_chat_allowed(int64_t chat_id) const;
    bool parse_message(const Json& msg, LogicalPost& out, std::string& file_id_out, bool is_edit = false);
    bool download_tg_file(const std::string& file_id, std::vector<uint8_t>& out_bytes);
    void enrich_x_links(LogicalPost& post, std::vector<std::vector<uint8_t>>& extra_images);
    void handle_logical_post(LogicalPost& post, const std::string& file_id, bool is_edit = false);
    void handle_album(PendingAlbum& pa);
    void send_bayan_reply(const LogicalPost& post, const BayanResult& res);
    bool rate_limit_allow(int64_t chat_id);
    bool already_replied(int64_t chat_id, int64_t msg_id) const;
    void mark_replied(int64_t chat_id, int64_t msg_id);

    BayanClassifier& clf_;
    CacheStore& cache_;
    BotConfig cfg_;
    HttpClient http_;
    std::map<std::string, PendingAlbum> albums_;
    std::unordered_map<int64_t, std::deque<std::chrono::steady_clock::time_point>> sent_times_by_chat_;
    std::chrono::steady_clock::time_point flood_wait_until_{};
    std::deque<uint64_t> replied_fifo_;
    std::unordered_set<uint64_t> replied_set_;
};

} // namespace bayan
