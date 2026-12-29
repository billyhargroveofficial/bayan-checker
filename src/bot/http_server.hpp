#pragma once

#include "../common/json_min.hpp"
#include "../pipeline/classifier.hpp"
#include "../pipeline/image_ops.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <unistd.h>

namespace bayan {

// Lightweight zero-dep POSIX HTTP/1.1 server for local /v1/classify & /v1/healthz
class HttpServer {
public:
    HttpServer(BayanClassifier& clf, CacheStore& cache, BayanEngine& engine)
        : clf_(clf), cache_(cache), engine_(engine) {}

    int serve(const std::string& host, int port, std::atomic<bool>& stop_flag) {
        int srv = ::socket(AF_INET, SOCK_STREAM, 0);
        if (srv < 0) return 1;
        int opt = 1;
        ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        ::inet_pton(AF_INET, host.c_str(), &addr.sin_addr);

        if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0 || ::listen(srv, 16) < 0) {
            ::close(srv);
            return 1;
        }
        std::fprintf(stdout, "[HTTP] Listening on http://%s:%d (POST /v1/classify, GET /v1/healthz)\n", host.c_str(), port);
        std::fflush(stdout);

        while (!stop_flag.load()) {
            fd_set fds;
            FD_ZERO(&fds);
            FD_SET(srv, &fds);
            timeval tv{1, 0};
            if (::select(srv + 1, &fds, nullptr, nullptr, &tv) <= 0) continue;

            int cli = ::accept(srv, nullptr, nullptr);
            if (cli < 0) continue;
            handle_client(cli);
            ::close(cli);
        }
        ::close(srv);
        return 0;
    }

private:
    void handle_client(int fd) {
        std::string req;
        char buf[4096];
        size_t content_len = 0;
        size_t hdr_end = std::string::npos;

        while (req.size() < 4 * 1024 * 1024) {
            ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            req.append(buf, static_cast<size_t>(n));
            if (hdr_end == std::string::npos) {
                hdr_end = req.find("\r\n\r\n");
                if (hdr_end != std::string::npos) {
                    auto cl_pos = req.find("Content-Length:");
                    if (cl_pos == std::string::npos) cl_pos = req.find("content-length:");
                    if (cl_pos != std::string::npos && cl_pos < hdr_end) {
                        content_len = static_cast<size_t>(std::strtoull(req.c_str() + cl_pos + 15, nullptr, 10));
                    }
                }
            }
            if (hdr_end != std::string::npos && req.size() >= hdr_end + 4 + content_len) break;
        }
        if (hdr_end == std::string::npos) return;

        std::string first_line = req.substr(0, req.find("\r\n"));
        std::string body = req.substr(hdr_end + 4, content_len);
        std::string resp_body;
        int code = 200;

        if (first_line.rfind("GET /v1/healthz", 0) == 0) {
            Json j = Json::make_obj();
            j.obj["ok"] = Json::make_bool(true);
            j.obj["ram_cache_posts"] = Json::make_int(static_cast<int64_t>(cache_.ram_size()));
            j.obj["threads"] = Json::make_int(engine_.num_threads());
            resp_body = j.dump();
        } else if (first_line.rfind("POST /v1/classify", 0) == 0) {
            Json in;
            if (!Json::parse(body, in)) {
                code = 400;
                resp_body = "{\"error\":\"invalid_json\"}";
            } else {
                LogicalPost p;
                p.chat_id = in.at("chat_id").as_int(0);
                p.msg_id = in.at("msg_id").as_int(0);
                p.ts = in.at("ts").as_int(static_cast<int64_t>(std::time(nullptr)));
                p.from_id = in.at("from_id").as_int(0);
                p.is_forwarded = in.at("is_forwarded").as_bool(true);
                p.fwd_chat_id = in.at("fwd_chat_id").as_int(0);
                p.fwd_msg_id = in.at("fwd_msg_id").as_int(0);
                p.raw_text = in.at("text").as_str();
                p.is_reply_in_chat = in.at("is_reply_in_chat").as_bool(false);
                if (in.has("media_kind")) {
                    p.media_kind = static_cast<MediaKind>(in.at("media_kind").as_int(0));
                }
                bool ingest = in.at("ingest").as_bool(true);

                // Optional local image path for local callers
                std::string img_path = in.at("image_path").as_str();
                if (!img_path.empty()) {
                    if (FILE* f = std::fopen(img_path.c_str(), "rb")) {
                        std::fseek(f, 0, SEEK_END);
                        long sz = std::ftell(f);
                        std::fseek(f, 0, SEEK_SET);
                        if (sz > 0 && sz < 8 * 1024 * 1024) {
                            p.image_bytes.resize(static_cast<size_t>(sz));
                            std::fread(p.image_bytes.data(), 1, p.image_bytes.size(), f);
                            p.has_image = true;
                            if (p.media_kind == MediaKind::None) p.media_kind = MediaKind::Photo;
                        }
                        std::fclose(f);
                    }
                }

                auto r = clf_.classify(p, ingest);
                Json out = Json::make_obj();
                out.obj["class"] = Json::make_int(static_cast<int>(r.cls));
                out.obj["label"] = Json::make_str(bayan_label_ru(r.cls));
                out.obj["emoji"] = Json::make_str(bayan_emoji(r.cls));
                out.obj["p_bayan"] = Json::make_double(r.p_bayan);
                out.obj["p_is_news"] = Json::make_double(r.p_is_news);
                out.obj["cand_p_is_news"] = Json::make_double(r.cand_p_is_news);
                out.obj["news_aux"] = Json::make_str(news_aux_name(r.news_aux_cls));
                out.obj["ingested"] = Json::make_bool(r.ingested);
                Json pr = Json::make_arr();
                for (float v : r.probs) pr.arr.push_back(Json::make_double(v));
                out.obj["probs"] = std::move(pr);
                out.obj["best_match_msg_id"] = Json::make_int(r.best_match_msg_id);
                out.obj["best_match_dt_sec"] = Json::make_double(r.best_match_dt_sec);
                out.obj["cos_t"] = Json::make_double(r.best_cos_t);
                out.obj["cos_v"] = Json::make_double(r.best_cos_v);
                out.obj["reason"] = Json::make_str(r.reason);
                out.obj["latency_news_ms"] = Json::make_double(r.latency_news_ms);
                out.obj["latency_ms"] = Json::make_double(r.latency_total_ms);
                resp_body = out.dump();
            }
        } else {
            code = 404;
            resp_body = "{\"error\":\"not_found\"}";
        }

        std::string hdr = "HTTP/1.1 " + std::to_string(code) + (code == 200 ? " OK" : " Error") +
                          "\r\nContent-Type: application/json\r\nContent-Length: " +
                          std::to_string(resp_body.size()) + "\r\nConnection: close\r\n\r\n";
        std::string full = hdr + resp_body;
        ::send(fd, full.data(), full.size(), 0);
    }

    BayanClassifier& clf_;
    CacheStore& cache_;
    BayanEngine& engine_;
};

} // namespace bayan
