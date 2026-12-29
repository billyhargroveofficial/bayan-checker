#include "bot/http_server.hpp"
#include "bot/tg_bot.hpp"
#include "common/json_min.hpp"
#include "common/types.hpp"
#include "engine/bayan_engine.hpp"
#include "pipeline/cache_store.hpp"
#include "pipeline/classifier.hpp"
#include "pipeline/image_ops.hpp"
#include "pipeline/text_normalizer.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <sys/resource.h>
#include <vector>

using namespace bayan;

namespace {

std::atomic<bool> g_stop{false};
void on_signal(int) { g_stop.store(true); }

double peak_rss_mb() {
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
#if defined(__APPLE__)
    return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
#else
    return static_cast<double>(ru.ru_maxrss) / 1024.0;
#endif
}

int64_t parse_iso_or_int_ts(const Json& v) {
    if (v.is_int()) return v.i;
    if (!v.is_string()) return 0;
    const std::string& s = v.s;
    if (s.size() < 19) return 0;
    std::tm tm{};
    tm.tm_year = std::atoi(s.substr(0, 4).c_str()) - 1900;
    tm.tm_mon = std::atoi(s.substr(5, 2).c_str()) - 1;
    tm.tm_mday = std::atoi(s.substr(8, 2).c_str());
    tm.tm_hour = std::atoi(s.substr(11, 2).c_str());
    tm.tm_min = std::atoi(s.substr(14, 2).c_str());
    tm.tm_sec = std::atoi(s.substr(17, 2).c_str());
    int64_t t = static_cast<int64_t>(timegm(&tm));
    // Handle +HH:MM or +HHMM timezone offset
    if (s.size() >= 24 && (s[19] == '+' || s[19] == '-')) {
        int sign = (s[19] == '+') ? 1 : -1;
        int oh = std::atoi(s.substr(20, 2).c_str());
        int om = (s[22] == ':') ? std::atoi(s.substr(23, 2).c_str()) : std::atoi(s.substr(22, 2).c_str());
        t -= sign * (oh * 3600 + om * 60);
    }
    return t;
}

std::string read_entire_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// ---------------------------------------------------------------------------
// Gate 1 & Gate 2: Tokenizer Parity (500/500) + Numerical Parity vs PyTorch
// ---------------------------------------------------------------------------
int run_parity(BayanEngine& engine, const std::string& tok_json_path, const std::string& golden_json_path) {
    int failures = 0;

    if (!tok_json_path.empty()) {
        std::string raw = read_entire_file(tok_json_path);
        Json arr;
        if (!Json::parse(raw, arr) || !arr.is_array()) {
            std::fprintf(stderr, "[Gate 1] Cannot read %s\n", tok_json_path.c_str());
            return 1;
        }
        int matched = 0, total = 0;
        for (const auto& item : arr.arr) {
            ++total;
            auto got = engine.tokenizer().encode_with_specials(item.at("text").as_str(), 256, true);
            const auto& exp_arr = item.at("ids").arr;
            bool ok = (got.size() == exp_arr.size());
            if (ok) {
                for (size_t i = 0; i < got.size(); ++i) {
                    if (got[i] != exp_arr[i].as_int()) { ok = false; break; }
                }
            }
            if (ok) {
                ++matched;
            } else if (total - matched <= 5) {
                std::fprintf(stderr, "  [Tok mismatch #%d] len got=%zu exp=%zu text=%s\n",
                             total, got.size(), exp_arr.size(), item.at("text").as_str().substr(0, 60).c_str());
            }
        }
        std::fprintf(stdout, "[Gate 1: Tokenizer Parity] %d / %d exact matches (%.2f%%)\n",
                     matched, total, total ? 100.0 * matched / total : 0.0);
        if (matched < total * 0.99) ++failures;
    }

    if (!golden_json_path.empty()) {
        std::string raw = read_entire_file(golden_json_path);
        Json root;
        if (!Json::parse(raw, root) || !root.is_object()) {
            std::fprintf(stderr, "[Gate 2] Cannot read %s\n", golden_json_path.c_str());
            return 1;
        }

        // 2a. Text Encoder numerical parity (using exact token IDs)
        float max_t_diff = 0.0f;
        float min_t_cos = 1.0f;
        for (const auto& item : root.at("texts").arr) {
            std::vector<int32_t> ids;
            for (const auto& v : item.at("ids").arr) ids.push_back(static_cast<int32_t>(v.as_int()));
            float emb[EMB_DIM];
            engine.encode_text_ids(ids, emb);
            float ref[EMB_DIM];
            for (int i = 0; i < EMB_DIM; ++i) ref[i] = static_cast<float>(item.at("emb").arr[i].as_double());
            for (int i = 0; i < EMB_DIM; ++i) max_t_diff = std::max(max_t_diff, std::fabs(emb[i] - ref[i]));
            float cos = dot_f32_f32(emb, ref, EMB_DIM);
            min_t_cos = std::min(min_t_cos, cos);
        }
        std::fprintf(stdout, "[Gate 2a: Text Encoder Parity]   max_abs_diff=%.5f | min_cos_vs_PyTorch=%.6f\n",
                     max_t_diff, min_t_cos);

        // 2b. Vision Encoder numerical parity (real Parilka photos)
        float max_v_diff = 0.0f;
        float min_v_cos = 1.0f;
        int vis_checked = 0;
        for (const auto& item : root.at("vision").arr) {
            DecodedImage img;
            if (!decode_image_file(item.at("path").as_str(), img)) continue;
            std::vector<float> chw(3 * 224 * 224);
            preprocess_image_224_chw(img, chw.data());
            float emb[EMB_DIM];
            engine.encode_image_chw(chw.data(), emb);
            float ref[EMB_DIM];
            for (int i = 0; i < EMB_DIM; ++i) ref[i] = static_cast<float>(item.at("emb").arr[i].as_double());
            for (int i = 0; i < EMB_DIM; ++i) max_v_diff = std::max(max_v_diff, std::fabs(emb[i] - ref[i]));
            float cos = dot_f32_f32(emb, ref, EMB_DIM);
            min_v_cos = std::min(min_v_cos, cos);
            ++vis_checked;
        }
        std::fprintf(stdout, "[Gate 2b: Vision Encoder Parity] checked=%d | max_abs_diff=%.5f | min_cos_vs_PyTorch=%.6f\n",
                     vis_checked, max_v_diff, min_v_cos);

        // 2c. Fusion Head exact FP32 parity
        float max_h_diff = 0.0f;
        int argmax_ok = 0, head_tot = 0;
        for (const auto& item : root.at("head").arr) {
            ++head_tot;
            float e_t_q[EMB_DIM], e_v_q[EMB_DIM];
            float e_t_k[TOP_K][EMB_DIM], e_v_k[TOP_K][EMB_DIM];
            for (int i = 0; i < EMB_DIM; ++i) {
                e_t_q[i] = static_cast<float>(item.at("e_t_q").arr[i].as_double());
                e_v_q[i] = static_cast<float>(item.at("e_v_q").arr[i].as_double());
            }
            FusionHead::Input hin;
            hin.e_t_q = e_t_q;
            hin.e_v_q = e_v_q;
            hin.has_t_q = static_cast<float>(item.at("has_t_q").as_double());
            hin.has_v_q = static_cast<float>(item.at("has_v_q").as_double());
            for (int k = 0; k < TOP_K; ++k) {
                for (int i = 0; i < EMB_DIM; ++i) {
                    e_t_k[k][i] = static_cast<float>(item.at("e_t_k").arr[k].arr[i].as_double());
                    e_v_k[k][i] = static_cast<float>(item.at("e_v_k").arr[k].arr[i].as_double());
                }
                hin.e_t_k[k] = e_t_k[k];
                hin.e_v_k[k] = e_v_k[k];
                hin.has_t_k[k] = static_cast<float>(item.at("has_t_k").arr[k].as_double());
                hin.has_v_k[k] = static_cast<float>(item.at("has_v_k").arr[k].as_double());
                hin.valid_mask[k] = static_cast<float>(item.at("valid_mask").arr[k].as_double());
                for (int j = 0; j < PAIR_FEAT_DIM; ++j) {
                    hin.pair_feats[k][j] = static_cast<float>(item.at("pair_feats").arr[k].arr[j].as_double());
                }
            }
            for (int j = 0; j < GLOBAL_FEAT_DIM; ++j) {
                hin.global_feats[j] = static_cast<float>(item.at("global_feats").arr[j].as_double());
            }
            std::array<float, NUM_CLASSES> logits{}, probs{};
            engine.predict_head(hin, logits, probs);
            int c_got = 0, c_ref = 0;
            for (int c = 0; c < NUM_CLASSES; ++c) {
                float rp = static_cast<float>(item.at("probs").arr[c].as_double());
                max_h_diff = std::max(max_h_diff, std::fabs(probs[c] - rp));
                if (probs[c] > probs[c_got]) c_got = c;
                if (rp > static_cast<float>(item.at("probs").arr[c_ref].as_double())) c_ref = c;
            }
            if (c_got == c_ref) ++argmax_ok;
        }
        std::fprintf(stdout, "[Gate 2c: FusionHead Parity]     argmax=%d/%d | max_prob_diff=%.7f\n",
                     argmax_ok, head_tot, max_h_diff);

        // 2d. NewsGateHead exact FP32 parity (v3)
        float max_n_diff = 0.0f;
        int news_checked = 0;
        if (root.has("news_gate") && root.at("news_gate").is_array() && engine.has_news_gate()) {
            for (const auto& item : root.at("news_gate").arr) {
                ++news_checked;
                float et[EMB_DIM], eo[EMB_DIM], ev[EMB_DIM];
                for (int i = 0; i < EMB_DIM; ++i) {
                    et[i] = static_cast<float>(item.at("e_t").arr[i].as_double());
                    eo[i] = static_cast<float>(item.at("e_ocr").arr[i].as_double());
                    ev[i] = static_cast<float>(item.at("e_v").arr[i].as_double());
                }
                NewsGateHead::Input nin;
                nin.e_t = et; nin.e_ocr = eo; nin.e_v = ev;
                nin.has_t   = static_cast<float>(item.at("has_t").as_double());
                nin.has_ocr = static_cast<float>(item.at("has_ocr").as_double());
                nin.has_v   = static_cast<float>(item.at("has_v").as_double());
                for (int j = 0; j < NEWS_META_DIM; ++j) {
                    nin.meta[j] = static_cast<float>(item.at("meta").arr[j].as_double());
                }
                NewsGateHead::Output nout;
                engine.predict_news(nin, nout);
                float rp = static_cast<float>(item.at("p_news").as_double());
                max_n_diff = std::max(max_n_diff, std::fabs(nout.p_news - rp));
                for (int c = 0; c < NEWS_AUX_CLASSES; ++c) {
                    float ap = static_cast<float>(item.at("aux_probs").arr[c].as_double());
                    max_n_diff = std::max(max_n_diff, std::fabs(nout.aux_probs[c] - ap));
                }
            }
            std::fprintf(stdout, "[Gate 2d: NewsGateHead Parity]   checked=%d | max_prob_diff=%.7f\n",
                         news_checked, max_n_diff);
        }

        if (min_t_cos < 0.995f || (vis_checked > 0 && min_v_cos < 0.985f) ||
            max_h_diff > 1e-4f || (news_checked > 0 && max_n_diff > 1e-4f)) ++failures;
    }

    std::fprintf(stdout, "[Parity] Peak RSS = %.2f MiB | Status = %s\n",
                 peak_rss_mb(), failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}

// ---------------------------------------------------------------------------
// Gate 3: Hardware Benchmark (NEON asimddp vs scalar, text L=64/128/256, vision 224x224)
// ---------------------------------------------------------------------------
int run_bench(BayanEngine& engine, int iters, bool also_scalar) {
    using Clock = std::chrono::steady_clock;

    auto bench_fn = [&](const char* label, auto&& fn, int n) {
        fn(); // warmup
        std::vector<double> ms;
        ms.reserve(n);
        for (int i = 0; i < n; ++i) {
            auto t0 = Clock::now();
            fn();
            ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
        std::sort(ms.begin(), ms.end());
        double p50 = ms[ms.size() / 2];
        double p95 = ms[std::min(ms.size() - 1, (ms.size() * 95) / 100)];
        std::fprintf(stdout, "  %-34s | p50 = %7.2f ms | p95 = %7.2f ms\n", label, p50, p95);
        return p50;
    };

    std::string txt64 = "Шаурма за 500 рублей может стать нормой уже к весне, предупреждают предприниматели. Цены на куриное филе и овощи растут.";
    std::string txt128 = txt64 + " " + txt64 + " Поставщики куриного филе готовятся к очередному повышению цен на 20%.";
    std::string txt256 = txt128 + " " + txt128 + " " + txt64;
    float emb[EMB_DIM];
    std::vector<float> fake_img(3 * 224 * 224, 0.25f);

    std::fprintf(stdout, "=== BAYAN-CHECKER C++20 BENCHMARK (threads=%d, model=%.2f MiB) ===\n",
                 engine.num_threads(), engine.file().file_size() / (1024.0 * 1024.0));
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    std::fprintf(stdout, "Kernel ISA: ARM64 NEON + asimddp (SDOT vdotq_s32) + fp16\n");
#elif defined(__aarch64__)
    std::fprintf(stdout, "Kernel ISA: ARM64 NEON (no dotprod)\n");
#else
    std::fprintf(stdout, "Kernel ISA: Generic C++20 scalar\n");
#endif

    engine.set_force_scalar(false);
    double t128_neon = bench_fn("Text USER2-small (L~64, NEON)", [&]() { engine.encode_text(txt64, emb, 64); }, iters);
    double t128_med = bench_fn("Text USER2-small (L~128, NEON)", [&]() { engine.encode_text(txt128, emb, 128); }, iters);
    bench_fn("Text USER2-small (L~256, NEON)", [&]() { engine.encode_text(txt256, emb, 256); }, std::max(3, iters / 2));
    double v224_neon = bench_fn("Vision DINOv2-small (224x224, NEON)", [&]() { engine.encode_image_chw(fake_img.data(), emb); }, std::max(3, iters / 2));

    if (also_scalar) {
        engine.set_force_scalar(true);
        double t128_sc = bench_fn("Text USER2-small (L~128, SCALAR)", [&]() { engine.encode_text(txt128, emb, 128); }, std::max(2, iters / 3));
        double v224_sc = bench_fn("Vision DINOv2-small (224, SCALAR)", [&]() { engine.encode_image_chw(fake_img.data(), emb); }, 2);
        std::fprintf(stdout, "  NEON SDOT Speedup: Text=%.2fx | Vision=%.2fx\n", t128_sc / t128_med, v224_sc / v224_neon);
        engine.set_force_scalar(false);
    }

    // Also benchmark 7-day ring-buffer scan (2,000 cached posts) + FusionHead
    CacheStore tmp_cache;
    for (int i = 0; i < 2000; ++i) {
        CachedEntry ce;
        ce.chat_id = -1000000000001LL;
        ce.msg_id = 1000 + i;
        ce.ts = 1798000000LL - (2000 - i) * 200;
        ce.from_id = 100 + (i % 20);
        ce.has_text = 1;
        ce.text_len = 150;
        for (int d = 0; d < EMB_DIM; ++d) ce.text_emb[d] = emb[d] * 0.5f;
        tmp_cache.insert(ce, false);
    }
    LogicalPost qp;
    qp.chat_id = -1000000000001LL;
    qp.msg_id = 999999;
    qp.ts = 1798000500LL;
    qp.from_id = 42;
    qp.raw_text = txt128;
    qp.clean_text = clean_neural_text(txt128);
    qp.canon_text = canonical_text(txt128);
    CacheStore::SearchStats st;
    bench_fn("7d RingBuffer Scan (2,000 posts)", [&]() {
        auto c = tmp_cache.search_7d(qp, emb, true, nullptr, false, nullptr, false, st);
        (void)c;
    }, 30);

    if (engine.has_news_gate()) {
        NewsGateHead::Input nin;
        nin.e_t = emb; nin.e_ocr = emb; nin.e_v = emb;
        nin.has_t = 1.0f; nin.has_ocr = 1.0f; nin.has_v = 1.0f;
        nin.meta[21] = 1.0f; nin.meta[22] = 1.0f; nin.meta[23] = 1.0f;
        NewsGateHead::Output nout;
        bench_fn("NewsGateHead v3 (FP32, 3-mod)", [&]() { engine.predict_news(nin, nout); }, 200);
    }

    (void)t128_neon;
    std::fprintf(stdout, "Peak RSS: %.2f MiB\n", peak_rss_mb());
    return 0;
}

// ---------------------------------------------------------------------------
// Gate 4: Shadow Replay on Real Parilka JSONL (last N days)
// ---------------------------------------------------------------------------
int run_replay(BayanClassifier& clf, CacheStore& cache, const std::string& jsonl_path, int days) {
    std::ifstream f(jsonl_path);
    if (!f) {
        std::fprintf(stderr, "[Replay] Cannot open %s\n", jsonl_path.c_str());
        return 1;
    }

    struct RawMsg {
        int64_t id = 0, ts = 0, from_id = 0;
        std::string kind, text;
    };
    std::vector<RawMsg> msgs;
    std::string line;
    int64_t max_ts = 0;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        Json j;
        if (!Json::parse(line, j)) continue;
        RawMsg rm;
        rm.id = j.has("id") ? j.at("id").as_int(0) : j.at("msg_id").as_int(0);
        rm.ts = parse_iso_or_int_ts(j.at("date"));
        rm.from_id = j.has("from_id") ? j.at("from_id").as_int(0) : j.at("user_id").as_int(0);
        rm.kind = j.at("kind").as_str();
        rm.text = j.at("text").as_str();
        if (rm.ts > max_ts) max_ts = rm.ts;
        if (rm.id > 0 && rm.ts > 0 && !rm.text.empty()) msgs.push_back(std::move(rm));
    }

    int64_t start_ts = max_ts - static_cast<int64_t>(days + 7) * 86400;
    int64_t eval_ts = max_ts - static_cast<int64_t>(days) * 86400;

    int counts[4] = {0, 0, 0, 0};
    int eval_posts = 0;
    double tot_ms = 0.0;
    int shown = 0;

    std::fprintf(stdout, "=== SHADOW REPLAY ON PARILKA (%d warmup days + %d eval days) ===\n", 7, days);
    for (const auto& m : msgs) {
        if (m.ts < start_ts) continue;
        if (m.from_id <= 0) continue;
        auto urls = extract_canonical_urls(m.text);
        std::string cl = clean_neural_text(m.text);
        bool repost_like = !urls.empty() || cl.size() >= 75 ||
                           m.text.find("Подписаться") != std::string::npos ||
                           m.text.find("\xF0\x9F\x91\x89") != std::string::npos;
        if (!repost_like) continue;

        LogicalPost p;
        p.chat_id = -1000000000001LL;
        p.msg_id = m.id;
        p.ts = m.ts;
        p.from_id = m.from_id;
        p.is_forwarded = true;
        p.raw_text = m.text;
        p.canonical_urls = urls;

        auto r = clf.classify(p, true);
        cache.prune(p.ts);

        if (m.ts >= eval_ts) {
            ++eval_posts;
            counts[static_cast<int>(r.cls)]++;
            tot_ms += r.latency_total_ms;
            if (r.cls != BayanClass::Norm && shown < 15) {
                ++shown;
                std::fprintf(stdout, "  [%s] #%lld (match=#%lld dt=%.1fh cosT=%.3f p=%.3f) | %s\n",
                             bayan_emoji(r.cls), static_cast<long long>(m.id),
                             static_cast<long long>(r.best_match_msg_id),
                             r.best_match_dt_sec / 3600.0, r.best_cos_t, r.p_bayan,
                             cl.substr(0, 90).c_str());
            }
        }
    }

    int triggered = counts[1] + counts[2] + counts[3];
    std::fprintf(stdout,
                 "Replay Summary (%d days): evaluated=%d reposts | норм=%d | 🪗=%d | 🪗🪗=%d | 🪗🪗🪗=%d | trigger_rate=%.2f%% (%.1f/day) | avg=%.2f ms | RSS=%.1f MiB\n",
                 days, eval_posts, counts[0], counts[1], counts[2], counts[3],
                 eval_posts ? 100.0 * triggered / eval_posts : 0.0,
                 static_cast<double>(triggered) / std::max(1, days),
                 eval_posts ? tot_ms / eval_posts : 0.0, peak_rss_mb());
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    std::string mode = "bench";
    std::string model_path = "./parilka_bayan_q8_0.byan";
    std::string db_path = "/tmp/bayan_cache.db";
    std::string tok_json, golden_json, replay_jsonl;
    std::vector<std::string> seed_jsonls;
    std::string bot_token = std::getenv("BAYAN_BOT_TOKEN") ? std::getenv("BAYAN_BOT_TOKEN") : "";
    std::array<std::string, 3> tier_stickers = {
        std::getenv("BAYAN_STICKER_1") ? std::getenv("BAYAN_STICKER_1") : "",
        std::getenv("BAYAN_STICKER_2") ? std::getenv("BAYAN_STICKER_2") : "",
        std::getenv("BAYAN_STICKER_3") ? std::getenv("BAYAN_STICKER_3") : "",
    };
    std::string http_host = "127.0.0.1";
    int http_port = 18790;
    int threads = 4;
    int bench_iters = 10;
    int replay_days = 7;
    std::vector<int64_t> allowed_chat_ids;
    int64_t e2e_dm_user_id = std::getenv("BAYAN_E2E_DM_USER_ID") ? std::atoll(std::getenv("BAYAN_E2E_DM_USER_ID")) : 0;
    bool shadow = false;
    bool only_forwards = true;
    bool show_link = false;
    bool also_scalar = false;
    bool pin_gold = true;

    auto add_chat_ids = [&](const std::string& raw) {
        size_t pos = 0;
        while (pos <= raw.size()) {
            size_t comma = raw.find(',', pos);
            std::string seg = (comma == std::string::npos) ? raw.substr(pos) : raw.substr(pos, comma - pos);
            while (!seg.empty() && (seg.front() == ' ' || seg.front() == '\t')) seg.erase(seg.begin());
            while (!seg.empty() && (seg.back() == ' ' || seg.back() == '\t')) seg.pop_back();
            if (!seg.empty()) {
                int64_t id = std::stoll(seg);
                if (id != 0 && std::find(allowed_chat_ids.begin(), allowed_chat_ids.end(), id) == allowed_chat_ids.end()) {
                    allowed_chat_ids.push_back(id);
                }
            }
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    };

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--mode") mode = next();
        else if (a == "--model") model_path = next();
        else if (a == "--db") db_path = next();
        else if (a == "--threads") threads = std::atoi(next().c_str());
        else if (a == "--no-pin") pin_gold = false;
        else if (a == "--iters") bench_iters = std::atoi(next().c_str());
        else if (a == "--scalar-compare") also_scalar = true;
        else if (a == "--tok-json") tok_json = next();
        else if (a == "--golden-json") golden_json = next();
        else if (a == "--replay-jsonl") replay_jsonl = next();
        else if (a == "--seed-jsonl") seed_jsonls.push_back(next());
        else if (a == "--days") replay_days = std::atoi(next().c_str());
        else if (a == "--token") bot_token = next();
        else if (a == "--sticker-1") tier_stickers[0] = next();
        else if (a == "--sticker-2") tier_stickers[1] = next();
        else if (a == "--sticker-3") tier_stickers[2] = next();
        else if (a == "--chat-id" || a == "--chat-ids") add_chat_ids(next());
        else if (a == "--shadow") shadow = true;
        else if (a == "--all-posts") only_forwards = false;
        else if (a == "--show-origin-link") show_link = true;
        else if (a == "--host") http_host = next();
        else if (a == "--port") http_port = std::atoi(next().c_str());
    }

    auto t0 = std::chrono::steady_clock::now();
    BayanEngine engine;
    if (!engine.load(model_path, threads, pin_gold)) {
        std::fprintf(stderr, "Failed to load model: %s\n", model_path.c_str());
        return 1;
    }
    double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stdout, "[Engine] Loaded %s (%.2f MiB) in %.1f ms | threads=%d\n",
                 model_path.c_str(), engine.file().file_size() / (1024.0 * 1024.0), load_ms, threads);

    if (mode == "parity") {
        return run_parity(engine, tok_json, golden_json);
    }
    if (mode == "bench") {
        return run_bench(engine, bench_iters, also_scalar);
    }

    CacheStore cache;
    if (mode == "replay") {
        // In-memory SQLite for replay
        cache.open(":memory:");
        BayanClassifier clf(engine, cache);
        return run_replay(clf, cache, replay_jsonl, replay_days);
    }

    if (!cache.open(db_path)) {
        std::fprintf(stderr, "Failed to open SQLite cache: %s\n", db_path.c_str());
        return 1;
    }
    size_t loaded_7d = cache.warmup_from_db(static_cast<int64_t>(std::time(nullptr)));
    std::fprintf(stdout, "[Cache] Warmed up %zu posts from last 7 days (%s)\n", loaded_7d, db_path.c_str());

    if (engine.has_news_gate() && loaded_7d > 0) {
        auto tr0 = std::chrono::steady_clock::now();
        size_t rescored = cache.rescore_legacy_news_gate(
            [&](const CachedEntry& e, float& out_p_news, uint8_t& out_aux) {
                LogicalPost p;
                p.raw_text = e.canon_prefix;
                p.clean_text = e.canon_prefix;
                p.canon_text = e.canon_prefix;
                p.ocr_body_canon = e.ocr_body_prefix;
                p.ocr_tier = static_cast<OcrQualityTier>(e.ocr_tier);
                p.ocr_mean_conf = e.ocr_mean_conf;
                p.canonical_urls = e.canonical_urls;
                p.cap_kind = static_cast<CaptionKind>(e.cap_kind);
                p.has_image = (e.has_vis != 0);
                p.media_kind = (e.media_kind != 0)
                    ? static_cast<MediaKind>(e.media_kind)
                    : (e.has_vis ? MediaKind::Photo : MediaKind::None);
                p.is_forwarded = (e.is_forwarded != 0 || e.fwd_chat_id != 0);
                p.fwd_chat_id = e.fwd_chat_id;
                p.is_reply_in_chat = (e.is_reply != 0);
                p.aspect_q8 = e.aspect_q8;

                NewsGateHead::Input nin;
                nin.e_t = e.has_text ? e.text_emb.data() : nullptr;
                nin.e_ocr = e.has_ocr ? e.ocr_emb.data() : nullptr;
                nin.e_v = e.has_vis ? e.vis_emb.data() : nullptr;
                nin.has_t = e.has_text ? 1.0f : 0.0f;
                nin.has_ocr = e.has_ocr ? 1.0f : 0.0f;
                nin.has_v = e.has_vis ? 1.0f : 0.0f;
                extract_news_meta_features(p, e.has_text != 0, e.has_vis != 0, e.has_ocr != 0, nin.meta);
                NewsGateHead::Output nout;
                engine.predict_news(nin, nout);
                out_p_news = nout.p_news;
                out_aux = static_cast<uint8_t>(nout.aux_cls);
            });
        if (rescored > 0) {
            double rms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
            std::fprintf(stdout, "[Cache] Backfilled v3 NewsGate on %zu legacy rows in %.1f ms\n", rescored, rms);
        }
    }

    BayanClassifier clf(engine, cache);

    // Optional one-time 7-day seed per chat from JSONL log if that chat's DB cache is empty
    // Accepts either "<chat_id>:<path>" (per-chat) or plain "<path>" (uses first allowed_chat_id)
    for (const auto& spec : seed_jsonls) {
        int64_t seed_cid = allowed_chat_ids.empty() ? 0 : allowed_chat_ids.front();
        std::string seed_path = spec;
        size_t colon = spec.find(':');
        if (colon != std::string::npos && colon > 0 && (spec[0] == '-' || (spec[0] >= '0' && spec[0] <= '9'))) {
            seed_cid = std::stoll(spec.substr(0, colon));
            seed_path = spec.substr(colon + 1);
        }
        if (seed_path.empty() || cache.chat_ram_size(seed_cid) > 0) continue;
        std::ifstream sf(seed_path);
        if (sf) {
            int64_t now_ts = static_cast<int64_t>(std::time(nullptr));
            int64_t cutoff = now_ts - SEVEN_DAYS_SEC;
            std::string line;
            size_t seeded = 0;
            auto ts0 = std::chrono::steady_clock::now();
            while (std::getline(sf, line)) {
                if (line.empty()) continue;
                Json j;
                if (!Json::parse(line, j)) continue;
                int64_t ts = parse_iso_or_int_ts(j.at("date"));
                if (ts < cutoff) continue;
                int64_t fid = j.has("from_id") ? j.at("from_id").as_int(0) : j.at("user_id").as_int(0);
                if (fid <= 0) continue;
                std::string txt = j.at("text").as_str();
                if (txt.empty()) continue;
                auto urls = extract_canonical_urls(txt);
                std::string cl = clean_neural_text(txt);
                if (urls.empty() && cl.size() < 55) continue;

                LogicalPost p;
                p.chat_id = seed_cid;
                p.msg_id = j.has("id") ? j.at("id").as_int(0) : j.at("msg_id").as_int(0);
                p.ts = ts;
                p.from_id = fid;
                p.raw_text = std::move(txt);
                p.canonical_urls = std::move(urls);
                clf.classify(p, true);
                ++seeded;
            }
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count();
            std::fprintf(stdout, "[Seed] Indexed %zu posts for chat=%lld from last 7d of %s in %.1fs\n",
                         seeded, static_cast<long long>(seed_cid), seed_path.c_str(), sec);
            std::fflush(stdout);
        }
    }
    if (mode == "serve-http") {
        HttpServer srv(clf, cache, engine);
        return srv.serve(http_host, http_port, g_stop);
    }
    if (mode == "bot") {
        if (bot_token.empty()) {
            std::fprintf(stderr, "Error: provide --token or BAYAN_BOT_TOKEN env var for --mode bot\n");
            return 1;
        }
        BotConfig cfg;
        cfg.token = bot_token;
        cfg.allowed_chat_ids = allowed_chat_ids;
        cfg.e2e_dm_user_id = e2e_dm_user_id;
        cfg.shadow_mode = shadow;
        cfg.only_forwards = only_forwards;
        cfg.show_origin_link = show_link;
        cfg.tier_sticker_ids = tier_stickers;
        TelegramBotRunner bot(clf, cache, std::move(cfg));
        return bot.run(g_stop);
    }

    std::fprintf(stderr, "Unknown --mode %s (expected: bot | serve-http | bench | parity | replay)\n", mode.c_str());
    return 1;
}
