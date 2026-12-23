#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_PSD
#define STBI_NO_TGA
#define STBI_NO_HDR
#define STBI_NO_PIC
#define STBI_NO_PNM
#include "../../third_party/stb_image.h"

#include "image_ops.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__linux__)
#include <sched.h>
#endif

namespace bayan {

static constexpr int MAX_IMAGE_DIM = 8192;
static constexpr size_t MAX_IMAGE_PIXELS = 25000000; // 25 MP decompression bomb guard

bool decode_image_memory(const uint8_t* data, size_t size, DecodedImage& out) {
    if (!data || size == 0 || size > 16 * 1024 * 1024) return false;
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
// Fast Local OCR (Tesseract 5 NEON eng+rus) for text-heavy screenshots
// (e.g. English X/Twitter screenshots matched cross-lingually vs Russian TG reposts!)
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

static std::string filter_ocr_noise(const std::string& raw, size_t max_bytes) {
    std::string cleaned;
    cleaned.reserve(std::min(raw.size(), max_bytes));

    int total_letters = 0;
    int good_words = 0;

    size_t i = 0;
    const size_t n = raw.size();
    bool prev_space = true;
    int word_letters = 0;
    int word_total = 0;

    auto flush_word = [&]() {
        if (word_letters >= 3 && word_letters * 10 >= word_total * 6) {
            ++good_words;
        }
        word_letters = 0;
        word_total = 0;
    };

    while (i < n && cleaned.size() + 4 <= max_bytes) {
        unsigned char c = static_cast<unsigned char>(raw[i]);
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f') {
            flush_word();
            if (!prev_space && !cleaned.empty()) {
                cleaned.push_back(' ');
                prev_space = true;
            }
            ++i;
            continue;
        }
        if (c < 0x80) {
            bool is_alpha = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
            bool is_keep = is_alpha || (c >= '0' && c <= '9') ||
                           c == '.' || c == ',' || c == ':' || c == '/' || c == '-' ||
                           c == '_' || c == '@' || c == '#' || c == '?' || c == '!' ||
                           c == '\'' || c == '"' || c == '%' || c == '+' || c == '(' || c == ')';
            if (is_keep) {
                cleaned.push_back(static_cast<char>(c));
                prev_space = false;
                ++word_total;
                if (is_alpha) { ++word_letters; ++total_letters; }
            }
            ++i;
        } else if ((c == 0xD0 || c == 0xD1) && i + 1 < n) {
            // UTF-8 Cyrillic letter
            cleaned.push_back(raw[i]);
            cleaned.push_back(raw[i + 1]);
            prev_space = false;
            ++word_total;
            ++word_letters;
            ++total_letters;
            i += 2;
        } else {
            // Skip other multibyte noise/glyphs
            size_t adv = 1;
            if ((c & 0xE0) == 0xC0) adv = 2;
            else if ((c & 0xF0) == 0xE0) adv = 3;
            else if ((c & 0xF8) == 0xF0) adv = 4;
            i += std::min(adv, n - i);
        }
    }
    flush_word();
    while (!cleaned.empty() && cleaned.back() == ' ') cleaned.pop_back();

    // Require genuine readable text (filters out random noise on non-text photos/memes)
    if (total_letters < 35 || good_words < 5) return {};
    return cleaned;
}

std::string extract_image_ocr_text(const uint8_t* data, size_t size, size_t max_bytes) {
    if (!data || size < 64 || size > 6 * 1024 * 1024) return {};
    if (const char* dis = std::getenv("BAYAN_DISABLE_OCR"); dis && dis[0] == '1') return {};

    std::string lib_dir, tessdata;
    std::string bin = find_tesseract_bin(lib_dir, tessdata);
    if (bin.empty()) return {};

    static std::atomic<uint64_t> seq{0};
    std::string tmp_path = "/tmp/bayan_ocr_" + std::to_string(::getpid()) + "_" +
                           std::to_string(seq.fetch_add(1, std::memory_order_relaxed)) + ".img";
    {
        int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (fd < 0) return {};
        size_t written = 0;
        while (written < size) {
            ssize_t w = ::write(fd, data + written, size - written);
            if (w <= 0) { ::close(fd); ::unlink(tmp_path.c_str()); return {}; }
            written += static_cast<size_t>(w);
        }
        ::close(fd);
    }

    int out_pipe[2] = {-1, -1};
    if (::pipe(out_pipe) != 0) {
        ::unlink(tmp_path.c_str());
        return {};
    }

    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        ::unlink(tmp_path.c_str());
        return {};
    }

    if (pid == 0) {
#if defined(__linux__)
        // Parent main thread is pinned to cpu7; unpin OCR child to all Gold/Prime cores (cpu4..7)
        // so Tesseract OpenMP threads run in parallel instead of fighting on 1 core!
        cpu_set_t set;
        CPU_ZERO(&set);
        for (int c = 4; c < 8; ++c) CPU_SET(c, &set);
        ::sched_setaffinity(0, sizeof(cpu_set_t), &set);
#endif
        ::close(out_pipe[0]);
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::close(out_pipe[1]);
        int devnull = ::open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            ::dup2(devnull, STDERR_FILENO);
            ::close(devnull);
        }
        ::setenv("OMP_THREAD_LIMIT", "4", 1);
        if (!lib_dir.empty()) ::setenv("LD_LIBRARY_PATH", lib_dir.c_str(), 1);
        if (!tessdata.empty()) ::setenv("TESSDATA_PREFIX", tessdata.c_str(), 1);

        const char* argv[] = {
            bin.c_str(), tmp_path.c_str(), "stdout",
            "-l", "eng+rus", "--psm", "6", nullptr
        };
        ::execv(bin.c_str(), const_cast<char* const*>(argv));
        ::_exit(127);
    }

    ::close(out_pipe[1]);
    int flags = ::fcntl(out_pipe[0], F_GETFL, 0);
    if (flags >= 0) ::fcntl(out_pipe[0], F_SETFL, flags | O_NONBLOCK);

    std::string raw_out;
    raw_out.reserve(4096);
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(6000);
    bool timed_out = false;

    while (true) {
        auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            timed_out = true;
            break;
        }
        int rem_ms = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
        struct pollfd pfd{};
        pfd.fd = out_pipe[0];
        pfd.events = POLLIN;
        int pr = ::poll(&pfd, 1, std::max(1, rem_ms));
        if (pr <= 0) {
            if (pr == 0) timed_out = true;
            break;
        }
        char buf[1024];
        ssize_t r = ::read(out_pipe[0], buf, sizeof(buf));
        if (r > 0) {
            if (raw_out.size() < 8192) raw_out.append(buf, static_cast<size_t>(r));
        } else if (r == 0) {
            break;
        }
    }

    ::close(out_pipe[0]);
    if (timed_out) ::kill(pid, SIGKILL);
    int status = 0;
    ::waitpid(pid, &status, 0);
    ::unlink(tmp_path.c_str());

    if (timed_out || raw_out.empty()) return {};
    return filter_ocr_noise(raw_out, max_bytes);
}

} // namespace bayan
