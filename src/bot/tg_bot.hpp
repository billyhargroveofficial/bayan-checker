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

namespace bayan {

struct BotConfig {
    std::string token;
    int64_t allowed_chat_id = 0; // 0 = allow any group/supergroup
    int64_t e2e_dm_user_id = 0;  // Optional: allow private DM E2E testing (set via BAYAN_E2E_DM_USER_ID)
    bool shadow_mode = false;    // log verdicts without sending replies
    bool only_forwards = true;   // trigger replies only on reposts/forwards from other chats/channels
    bool show_origin_link = false;
    float tau_override = -1.0f;
    double same_sender_grace_sec = 60.0;
};

class TelegramBotRunner {
public:
    TelegramBotRunner(BayanClassifier& clf, CacheStore& cache, BotConfig cfg)
        : clf_(clf), cache_(cache), cfg_(std::move(cfg)) {}

    int run(std::atomic<bool>& stop_flag);

private:
    struct PendingAlbum {
        LogicalPost post;
        std::string best_file_id;
        int best_file_pixels = 0;
        std::chrono::steady_clock::time_point last_update;
    };

    bool parse_message(const Json& msg, LogicalPost& out, std::string& file_id_out);
    bool download_tg_file(const std::string& file_id, std::vector<uint8_t>& out_bytes);
    void enrich_x_links(LogicalPost& post, std::vector<std::vector<uint8_t>>& extra_images);
    void handle_logical_post(LogicalPost& post, const std::string& file_id);
    void send_bayan_reply(const LogicalPost& post, const BayanResult& res);
    bool rate_limit_allow();

    BayanClassifier& clf_;
    CacheStore& cache_;
    BotConfig cfg_;
    HttpClient http_;
    std::map<std::string, PendingAlbum> albums_;
    std::deque<std::chrono::steady_clock::time_point> sent_times_;
};

} // namespace bayan
