#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_PSD
#define STBI_NO_TGA
#define STBI_NO_HDR
#define STBI_NO_PIC
#define STBI_NO_PNM
#include "../../third_party/stb_image.h"

#include "image_ops.hpp"
#include "text_normalizer.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__linux__)
#include <sched.h>
#endif

namespace bayan {

// Hardened PNG/JPEG decompression bomb guard for 5.3 GB RAM / 640 MB cgroup devices (nabu)
static constexpr int MAX_IMAGE_DIM = 4096;
static constexpr size_t MAX_IMAGE_PIXELS = 8000000; // 8 MP max (~24 MB RGB buffer)

bool decode_image_memory(const uint8_t* data, size_t size, DecodedImage& out) {
    if (!data || size == 0 || size > 12 * 1024 * 1024) return false;
    int w = 0, h = 0, ch = 0;
    if (!stbi_info_from_memory(data, static_cast<int>(size), &w, &h, &ch)) return false;
    if (w <= 0 || h <= 0 || w > MAX_IMAGE_DIM || h > MAX_IMAGE_DIM ||
        static_cast<size_t>(w) * static_cast<size_t>(h) > MAX_IMAGE_PIXELS) {
        return false;
    }
    unsigned char* rgb = stbi_load_from_memory(data, static_cast<int>(size), &w, &h, &ch, 3);
    if (!rgb) return false;
    out.width = w;
    out.height = h;
    out.rgb.assign(rgb, rgb + static_cast<size_t>(w) * h * 3);
    stbi_image_free(rgb);
    return true;
}

bool decode_image_file(const std::string& path, DecodedImage& out) {
    int w = 0, h = 0, ch = 0;
    if (!stbi_info(path.c_str(), &w, &h, &ch)) return false;
    if (w <= 0 || h <= 0 || w > MAX_IMAGE_DIM || h > MAX_IMAGE_DIM ||
        static_cast<size_t>(w) * static_cast<size_t>(h) > MAX_IMAGE_PIXELS) {
        return false;
    }
    unsigned char* rgb = stbi_load(path.c_str(), &w, &h, &ch, 3);
    if (!rgb) return false;
    out.width = w;
    out.height = h;
    out.rgb.assign(rgb, rgb + static_cast<size_t>(w) * h * 3);
    stbi_image_free(rgb);
    return true;
}

// ---------------------------------------------------------------------------
// Zero-Temp-File Local OCR (Tesseract 5 NEON eng+rus) via stdin raw P5 PGM + TSV Confidence
//  - Completely eliminates Leptonica 1.87.0 /tmp/ path bug & disk/tmpfs writes
//  - 3x faster on dense tables (~0.52s Mac / ~0.85s nabu) via 1152px grayscale + smart dark-mode invert
//  - Word-level LSTM confidence TSV -> 3-tier OcrQualityTier (blocks mirrored/rotated OCR-poisoning!)
// ---------------------------------------------------------------------------
static std::string find_tesseract_bin(std::string& out_lib_dir, std::string& out_tessdata) {
    if (const char* env_bin = std::getenv("BAYAN_TESSERACT_BIN"); env_bin && *env_bin) {
        if (::access(env_bin, X_OK) == 0) return env_bin;
    }
    const char* nabu_bin = "/home/user/bayan-checker/ocr/bin/tesseract";
    if (::access(nabu_bin, X_OK) == 0) {
        out_lib_dir = "/home/user/bayan-checker/ocr/lib";
        out_tessdata = "/home/user/bayan-checker/ocr/share/tessdata";
        return nabu_bin;
    }
    const char* sys_bins[] = {"/opt/homebrew/bin/tesseract", "/usr/local/bin/tesseract", "/usr/bin/tesseract"};
    for (const char* b : sys_bins) {
        if (::access(b, X_OK) == 0) return b;
    }
    return {};
}

static std::vector<uint8_t> build_ocr_pgm_buffer(const DecodedImage& img, int max_side = 1152) {
    if (img.width < 120 && img.height < 120) return {};
    if (img.width <= 0 || img.height <= 0 || img.rgb.empty()) return {};

    const int W = img.width, H = img.height;
    const double scale = (std::max(W, H) > max_side)
        ? (static_cast<double>(max_side) / static_cast<double>(std::max(W, H))) : 1.0;
    const int nw = std::max(1, static_cast<int>(std::llround(W * scale)));
    const int nh = std::max(1, static_cast<int>(std::llround(H * scale)));

    std::vector<uint8_t> gray(static_cast<size_t>(nw) * nh);
    uint64_t sum = 0;
    uint32_t hist[256] = {};
    for (int y = 0; y < nh; ++y) {
        const float fy = (y + 0.5f) * static_cast<float>(H) / nh - 0.5f;
        const int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, H - 1);
        const int y1 = std::min(y0 + 1, H - 1);
        const float wy = std::clamp(fy - y0, 0.0f, 1.0f);
        for (int x = 0; x < nw; ++x) {
            const float fx = (x + 0.5f) * static_cast<float>(W) / nw - 0.5f;
            const int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, W - 1);
            const int x1 = std::min(x0 + 1, W - 1);
            const float wx = std::clamp(fx - x0, 0.0f, 1.0f);
            auto lum = [&](int ix, int iy) -> float {
                const uint8_t* p = img.rgb.data() + (static_cast<size_t>(iy) * W + ix) * 3;
                return 0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2];
            };
            float v = (lum(x0, y0) * (1.f - wx) + lum(x1, y0) * wx) * (1.f - wy) +
                      (lum(x0, y1) * (1.f - wx) + lum(x1, y1) * wx) * wy;
            uint8_t u = static_cast<uint8_t>(std::clamp(static_cast<int>(v + 0.5f), 0, 255));
            gray[static_cast<size_t>(y) * nw + x] = u;
            sum += u;
            hist[u]++;
        }
    }

    const size_t npix = gray.size();
    auto pct = [&](double q) -> int {
        size_t target = static_cast<size_t>(npix * q), acc = 0;
        for (int i = 0; i < 256; ++i) {
            acc += hist[i];
            if (acc >= target) return i;
        }
        return 255;
    };
    const int p2 = pct(0.02), p90 = pct(0.90), p98 = pct(0.98);
    if (p98 - p2 < 25) return {}; // blank / flat low-contrast image

    // Smart dark-mode auto-invert: ONLY globally dark UI (never mixed light+dark screenshots!)
    const double mean_luma = static_cast<double>(sum) / static_cast<double>(npix);
    if (mean_luma < 85.0 && p90 < 160) {
        for (uint8_t& px : gray) px = static_cast<uint8_t>(255 - px);
    }

    std::string hdr = "P5\n" + std::to_string(nw) + " " + std::to_string(nh) + "\n255\n";
    std::vector<uint8_t> pgm;
    pgm.reserve(hdr.size() + gray.size());
    pgm.insert(pgm.end(), hdr.begin(), hdr.end());
    pgm.insert(pgm.end(), gray.begin(), gray.end());
    return pgm;
}

static OcrResult parse_tesseract_tsv(std::string_view tsv, size_t max_bytes = 1200) {
    OcrResult out;
    std::vector<float> confs;
    double wconf_num = 0.0, wconf_den = 0.0;
    int total_tokens = 0, garbage_tokens = 0;
    std::string kept;
    kept.reserve(std::min<size_t>(max_bytes, 1024));

    size_t pos = 0;
    bool first_line = true;
    while (pos < tsv.size()) {
        size_t nl = tsv.find('\n', pos);
        std::string_view line = (nl == std::string_view::npos) ? tsv.substr(pos) : tsv.substr(pos, nl - pos);
        pos = (nl == std::string_view::npos) ? tsv.size() : nl + 1;
        if (first_line) { first_line = false; continue; }
        if (line.size() < 4 || line[0] != '5' || line[1] != '\t') continue; // level 5 = word

        int col = 0;
        std::string_view sv_conf, sv_txt;
        size_t cpos = 0;
        while (cpos <= line.size()) {
            size_t tab = line.find('\t', cpos);
            std::string_view cell = (tab == std::string_view::npos) ? line.substr(cpos) : line.substr(cpos, tab - cpos);
            if (col == 10) sv_conf = cell;
            else if (col == 11) { sv_txt = cell; break; }
            if (tab == std::string_view::npos) break;
            cpos = tab + 1;
            ++col;
        }
        while (!sv_txt.empty() && (sv_txt.back() == '\r' || sv_txt.back() == ' ')) sv_txt.remove_suffix(1);
        while (!sv_txt.empty() && sv_txt.front() == ' ') sv_txt.remove_prefix(1);
        if (sv_txt.empty() || sv_conf.empty()) continue;

        float conf = std::strtof(std::string(sv_conf).c_str(), nullptr);
        if (conf < 0.0f) continue;

        int lat = 0, cyr = 0, dig = 0, tot_cp = 0;
        for (size_t i = 0; i < sv_txt.size(); ) {
            unsigned char c = static_cast<unsigned char>(sv_txt[i]);
            if (c < 0x80) {
                if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) ++lat;
                else if (c >= '0' && c <= '9') ++dig;
                ++tot_cp;
                ++i;
            } else if ((c == 0xD0 || c == 0xD1) && i + 1 < sv_txt.size()) {
                ++cyr;
                ++tot_cp;
                i += 2;
            } else {
                size_t adv = ((c & 0xE0) == 0xC0) ? 2 : (((c & 0xF0) == 0xE0) ? 3 : 4);
                i += std::min(adv, sv_txt.size() - i);
                ++tot_cp;
            }
        }
        if (tot_cp == 0) continue;

        const int alpha = lat + cyr;
        const int alnum = alpha + dig;
        const bool is_mixed = (lat > 0 && cyr > 0);
        ++total_tokens;
        confs.push_back(conf);
        wconf_num += static_cast<double>(conf) * tot_cp;
        wconf_den += static_cast<double>(tot_cp);

        if (alpha >= 3 && alpha * 10 >= tot_cp * 7 && !is_mixed && conf >= 65.0f) {
            ++out.clean_words;
            out.clean_alpha += static_cast<uint16_t>(alpha);
        }
        if (conf < 50.0f || is_mixed || alnum == 0 || (tot_cp >= 2 && alnum * 2 < tot_cp)) {
            ++garbage_tokens;
        }
        if (conf >= 50.0f && !is_mixed && kept.size() + sv_txt.size() + 1 <= max_bytes) {
            if (!kept.empty()) kept.push_back(' ');
            kept.append(sv_txt.data(), sv_txt.size());
        }
    }

    out.total_tokens = static_cast<uint16_t>(std::min(total_tokens, 65535));
    if (total_tokens == 0 || confs.empty()) return out;
    std::nth_element(confs.begin(), confs.begin() + confs.size() / 2, confs.end());
    out.med_conf = confs[confs.size() / 2];
    out.w_mean_conf = static_cast<float>(wconf_num / std::max(1.0, wconf_den));
    out.garbage_ratio = static_cast<float>(garbage_tokens) / static_cast<float>(total_tokens);
    out.raw_clean_text = std::move(kept);
    out.body_canon = strip_ui_chrome_and_canonicalize(out.raw_clean_text);

    if (out.clean_words < 5 || out.clean_alpha < 28 || out.w_mean_conf < 60.0f ||
        out.garbage_ratio > 0.48f || out.body_canon.size() < 25) {
        out.tier = OcrQualityTier::None;
        out.raw_clean_text.clear();
        out.body_canon.clear();
    } else if (out.w_mean_conf >= 75.0f && out.med_conf >= 82.0f && out.garbage_ratio <= 0.30f &&
               out.clean_words >= 12 && out.clean_alpha >= 65 && out.body_canon.size() >= 60) {
        out.tier = OcrQualityTier::CleanVetoGrade;
    } else {
        out.tier = OcrQualityTier::Usable;
    }
    return out;
}

OcrResult extract_image_ocr_tsv(const DecodedImage& img, size_t max_bytes, int timeout_ms) {
    OcrResult empty;
    if (const char* dis = std::getenv("BAYAN_DISABLE_OCR"); dis && dis[0] == '1') return empty;

    std::string lib_dir, tessdata;
    std::string bin = find_tesseract_bin(lib_dir, tessdata);
    if (bin.empty()) return empty;

    auto pgm = build_ocr_pgm_buffer(img, 1152);
    if (pgm.empty()) return empty;

    // Pre-build child envp BEFORE fork() (zero heap allocations / setenv() in post-fork child!)
    std::vector<std::string> env_store;
    env_store.push_back("OMP_THREAD_LIMIT=2");
    if (const char* p = std::getenv("PATH"); p && *p) env_store.push_back(std::string("PATH=") + p);
    if (!lib_dir.empty()) {
        env_store.push_back("LD_LIBRARY_PATH=" + lib_dir);
    } else if (const char* ld = std::getenv("LD_LIBRARY_PATH"); ld && *ld) {
        env_store.push_back(std::string("LD_LIBRARY_PATH=") + ld);
    }
    if (const char* td = std::getenv("TESSDATA_PREFIX"); td && *td) {
        env_store.push_back(std::string("TESSDATA_PREFIX=") + td);
    } else if (!tessdata.empty()) {
        env_store.push_back("TESSDATA_PREFIX=" + tessdata);
    }
    std::vector<char*> envp;
    envp.reserve(env_store.size() + 1);
    for (auto& s : env_store) envp.push_back(s.data());
    envp.push_back(nullptr);

    // Ensure SIGPIPE won't terminate parent if tesseract closes stdin early
    ::signal(SIGPIPE, SIG_IGN);

    int in_pipe[2] = {-1, -1};
    int out_pipe[2] = {-1, -1};
    if (::pipe(in_pipe) != 0) return empty;
    if (::pipe(out_pipe) != 0) {
        ::close(in_pipe[0]); ::close(in_pipe[1]);
        return empty;
    }

    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(in_pipe[0]); ::close(in_pipe[1]);
        ::close(out_pipe[0]); ::close(out_pipe[1]);
        return empty;
    }

    if (pid == 0) {
#if defined(__linux__)
        // Unpin OCR child to all Gold/Prime cores (cpu4..7) + cap child virtual memory
        cpu_set_t set;
        CPU_ZERO(&set);
        for (int c = 4; c < 8; ++c) CPU_SET(c, &set);
        ::sched_setaffinity(0, sizeof(cpu_set_t), &set);
        struct rlimit rl{384ULL * 1024 * 1024, 384ULL * 1024 * 1024};
        ::setrlimit(RLIMIT_AS, &rl);
#endif
        ::dup2(in_pipe[0], STDIN_FILENO);
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::close(in_pipe[0]); ::close(in_pipe[1]);
        ::close(out_pipe[0]); ::close(out_pipe[1]);
        int devnull = ::open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            ::dup2(devnull, STDERR_FILENO);
            ::close(devnull);
        }
        const char* argv[] = {
            bin.c_str(), "stdin", "stdout",
            "-l", "eng+rus", "--psm", "6",
            "-c", "tessedit_create_tsv=1",
            "-c", "tessedit_create_txt=0",
            nullptr
        };
        ::execve(bin.c_str(), const_cast<char* const*>(argv), envp.data());
        ::_exit(127);
    }

    ::close(in_pipe[0]);
    ::close(out_pipe[1]);

    auto set_nonblock = [](int fd) {
        int fl = ::fcntl(fd, F_GETFL, 0);
        if (fl >= 0) ::fcntl(fd, F_SETFL, fl | O_NONBLOCK);
    };
    set_nonblock(in_pipe[1]);
    set_nonblock(out_pipe[0]);

    size_t write_off = 0;
    int in_fd = in_pipe[1];
    int out_fd = out_pipe[0];
    std::string raw_tsv;
    raw_tsv.reserve(16384);

    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::clamp(timeout_ms, 300, 5000));
    bool timed_out = false;

    while (in_fd >= 0 || out_fd >= 0) {
        auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            timed_out = true;
            break;
        }
        int rem_ms = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
        struct pollfd pfds[2];
        nfds_t nfds = 0;
        int idx_in = -1, idx_out = -1;
        if (in_fd >= 0) {
            idx_in = static_cast<int>(nfds);
            pfds[nfds++] = {in_fd, POLLOUT, 0};
        }
        if (out_fd >= 0) {
            idx_out = static_cast<int>(nfds);
            pfds[nfds++] = {out_fd, POLLIN, 0};
        }
        int pr = ::poll(pfds, nfds, std::max(1, rem_ms));
        if (pr < 0) {
            if (errno == EINTR) continue;
            timed_out = true;
            break;
        }
        if (pr == 0) {
            timed_out = true;
            break;
        }
        if (idx_in >= 0 && (pfds[idx_in].revents & (POLLOUT | POLLERR | POLLHUP))) {
            while (write_off < pgm.size()) {
                ssize_t w = ::write(in_fd, pgm.data() + write_off, pgm.size() - write_off);
                if (w > 0) {
                    write_off += static_cast<size_t>(w);
                } else if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                    break;
                } else {
                    // Broken pipe or error -> close stdin side
                    write_off = pgm.size();
                    break;
                }
            }
            if (write_off >= pgm.size()) {
                ::close(in_fd);
                in_fd = -1;
            }
        }
        if (idx_out >= 0 && (pfds[idx_out].revents & (POLLIN | POLLHUP | POLLERR))) {
            char buf[4096];
            while (true) {
                ssize_t r = ::read(out_fd, buf, sizeof(buf));
                if (r > 0) {
                    if (raw_tsv.size() < 262144) {
                        raw_tsv.append(buf, static_cast<size_t>(r));
                    }
                } else if (r == 0) {
                    ::close(out_fd);
                    out_fd = -1;
                    break;
                } else if (errno == EAGAIN || errno == EWOULDBLOCK) {
                    break;
                } else {
                    ::close(out_fd);
                    out_fd = -1;
                    break;
                }
            }
        }
    }

    if (in_fd >= 0) ::close(in_fd);
    if (out_fd >= 0) ::close(out_fd);
    if (timed_out) ::kill(pid, SIGKILL);
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}

    if (timed_out || raw_tsv.empty()) return empty;
    return parse_tesseract_tsv(raw_tsv, max_bytes);
}

} // namespace bayan
