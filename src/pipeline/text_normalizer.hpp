#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <regex>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace bayan {

inline uint64_t fnv1a_64(std::string_view s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

inline std::string hash16_hex(std::string_view s) {
    if (s.size() < 20) return {};
    uint64_t h1 = fnv1a_64(s);
    uint64_t h2 = fnv1a_64(std::string("bayan:") + std::string(s));
    char buf[33];
    std::snprintf(buf, sizeof(buf), "%016llx%016llx",
                  static_cast<unsigned long long>(h1),
                  static_cast<unsigned long long>(h2));
    return std::string(buf, 16);
}

inline std::string strip_invisible_utf8(std::string_view in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); ) {
        unsigned char c = static_cast<unsigned char>(in[i]);
        // U+200B (E2 80 8B), U+FEFF (EF BB BF), U+00AD (C2 AD)
        if (i + 2 < in.size() && c == 0xE2 && static_cast<unsigned char>(in[i + 1]) == 0x80 &&
            static_cast<unsigned char>(in[i + 2]) == 0x8B) {
            i += 3; continue;
        }
        if (i + 2 < in.size() && c == 0xEF && static_cast<unsigned char>(in[i + 1]) == 0xBB &&
            static_cast<unsigned char>(in[i + 2]) == 0xBF) {
            i += 3; continue;
        }
        if (i + 1 < in.size() && c == 0xC2 && static_cast<unsigned char>(in[i + 1]) == 0xAD) {
            i += 2; continue;
        }
        out.push_back(static_cast<char>(c));
        ++i;
    }
    return out;
}

inline std::string utf8_lower_ru(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) {
            out.push_back(static_cast<char>(std::tolower(c)));
            ++i;
        } else if (c == 0xD0 && i + 1 < s.size()) {
            unsigned char c2 = static_cast<unsigned char>(s[i + 1]);
            if (c2 == 0x81) { // Ё -> е
                out.push_back(static_cast<char>(0xD0));
                out.push_back(static_cast<char>(0xB5));
            } else if (c2 >= 0x90 && c2 <= 0x9F) { // А..П -> а..п
                out.push_back(static_cast<char>(0xD0));
                out.push_back(static_cast<char>(c2 + 0x20));
            } else if (c2 >= 0xA0 && c2 <= 0xAF) { // Р..Я -> р..я
                out.push_back(static_cast<char>(0xD1));
                out.push_back(static_cast<char>(c2 - 0x20));
            } else {
                out.push_back(static_cast<char>(c));
                out.push_back(static_cast<char>(c2));
            }
            i += 2;
        } else if (c == 0xD1 && i + 1 < s.size()) {
            unsigned char c2 = static_cast<unsigned char>(s[i + 1]);
            if (c2 == 0x91) { // ё -> е
                out.push_back(static_cast<char>(0xD0));
                out.push_back(static_cast<char>(0xB5));
            } else {
                out.push_back(static_cast<char>(c));
                out.push_back(static_cast<char>(c2));
            }
            i += 2;
        } else {
            out.push_back(static_cast<char>(c));
            ++i;
        }
    }
    return out;
}

inline std::string trim_ws(std::string_view sv) {
    size_t a = 0, b = sv.size();
    while (a < b && std::isspace(static_cast<unsigned char>(sv[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(sv[b - 1]))) --b;
    return std::string(sv.substr(a, b - a));
}

inline bool is_tg_footer_line(const std::string& line) {
    std::string lo = utf8_lower_ru(line);
    if (lo.find("подписаться") != std::string::npos ||
        lo.find("подпишись") != std::string::npos ||
        lo.find("erid:") != std::string::npos ||
        line.rfind("\xF0\x9F\x91\x89", 0) == 0) { // 👉
        return true;
    }
    if (!lo.empty() && lo[0] == '@' && lo.find(' ') == std::string::npos) {
        return true;
    }
    return false;
}

inline std::string clean_neural_text(std::string_view raw) {
    if (raw.empty()) return {};
    std::string s = strip_invisible_utf8(raw);
    std::vector<std::string> lines;
    size_t pos = 0;
    while (pos <= s.size()) {
        size_t nl = s.find('\n', pos);
        std::string ln = trim_ws(nl == std::string::npos ? std::string_view(s).substr(pos)
                                                         : std::string_view(s).substr(pos, nl - pos));
        if (!ln.empty()) lines.push_back(std::move(ln));
        if (nl == std::string::npos) break;
        pos = nl + 1;
    }
    while (lines.size() > 1 && is_tg_footer_line(lines.back())) {
        lines.pop_back();
    }
    std::string joined;
    for (size_t i = 0; i < lines.size(); ++i) {
        if (i) joined.push_back(' ');
        joined += lines[i];
    }
    // Collapse consecutive ASCII spaces/tabs
    std::string out;
    out.reserve(joined.size());
    bool prev_sp = false;
    for (unsigned char c : joined) {
        if (std::isspace(c)) {
            if (!prev_sp) { out.push_back(' '); prev_sp = true; }
        } else {
            out.push_back(static_cast<char>(c));
            prev_sp = false;
        }
    }
    return trim_ws(out);
}

inline std::vector<std::string> extract_canonical_urls(const std::string& raw) {
    static const std::regex url_re(R"(https?://[^\s<>\"'\)\]]+)", std::regex::icase);
    static const std::regex yt_re(R"((?:youtu\.be/|youtube\.com/(?:watch\?v=|shorts/|embed/))([A-Za-z0-9_-]{11}))", std::regex::icase);
    static const std::regex x_re(R"((?:x\.com|twitter\.com)/[^/\s]+/status/(\d+))", std::regex::icase);
    static const std::regex tg_re(R"(t\.me/(?:c/)?([A-Za-z0-9_]+)/(\d+))", std::regex::icase);

    std::vector<std::string> urls;
    auto it = std::sregex_iterator(raw.begin(), raw.end(), url_re);
    auto end = std::sregex_iterator();
    for (; it != end; ++it) {
        std::string u = it->str();
        while (!u.empty() && std::string(".,;:!?)\"'").find(u.back()) != std::string::npos) u.pop_back();
        std::smatch m;
        if (std::regex_search(u, m, yt_re)) {
            urls.push_back("yt:" + m[1].str());
            continue;
        }
        if (std::regex_search(u, m, x_re)) {
            urls.push_back("x:" + m[1].str());
            continue;
        }
        if (std::regex_search(u, m, tg_re)) {
            urls.push_back("tg:" + utf8_lower_ru(m[1].str()) + "/" + m[2].str());
            continue;
        }
        size_t q = u.find_first_of("?#");
        if (q != std::string::npos) u.resize(q);
        while (!u.empty() && u.back() == '/') u.pop_back();
        std::string lo = utf8_lower_ru(u);
        if (lo.rfind("https://", 0) == 0) lo.erase(0, 8);
        else if (lo.rfind("http://", 0) == 0) lo.erase(0, 7);
        if (lo.rfind("www.", 0) == 0) lo.erase(0, 4);
        if (lo.size() >= 12 && lo.find('/') != std::string::npos) {
            urls.push_back("url:" + lo);
        }
    }
    std::sort(urls.begin(), urls.end());
    urls.erase(std::unique(urls.begin(), urls.end()), urls.end());
    return urls;
}

inline std::string canonical_text(std::string_view raw) {
    static const std::regex url_re(R"(https?://[^\s<>\"'\)\]]+)", std::regex::icase);
    std::string cl = clean_neural_text(raw);
    cl = std::regex_replace(cl, url_re, " ");
    std::string lo = utf8_lower_ru(cl);
    std::string out;
    out.reserve(lo.size());
    bool prev_sp = false;
    for (size_t i = 0; i < lo.size(); ) {
        unsigned char c = static_cast<unsigned char>(lo[i]);
        if (c < 0x80) {
            if (std::isalnum(c)) {
                out.push_back(static_cast<char>(c));
                prev_sp = false;
            } else if (!prev_sp) {
                out.push_back(' ');
                prev_sp = true;
            }
            ++i;
        } else if ((c == 0xD0 || c == 0xD1) && i + 1 < lo.size()) {
            // Cyrillic letter
            out.push_back(static_cast<char>(c));
            out.push_back(static_cast<char>(lo[i + 1]));
            prev_sp = false;
            i += 2;
        } else {
            // Skip punctuation / emoji multi-byte sequences
            int step = ((c & 0xE0) == 0xC0) ? 2 : (((c & 0xF0) == 0xE0) ? 3 : 4);
            i += std::min(static_cast<size_t>(step), lo.size() - i);
            if (!prev_sp) { out.push_back(' '); prev_sp = true; }
        }
    }
    return trim_ws(out);
}

inline float trigram_jaccard(std::string_view a, std::string_view b) {
    // Operate on UTF-8 codepoint hashes for fast Russian trigram Jaccard
    auto to_cps = [](std::string_view s) {
        std::vector<uint32_t> cps;
        cps.reserve(std::min<size_t>(s.size(), 300));
        for (size_t i = 0; i < s.size() && cps.size() < 260; ) {
            unsigned char c = static_cast<unsigned char>(s[i]);
            if (c < 0x80) { cps.push_back(c); ++i; }
            else if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
                cps.push_back(((c & 0x1F) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3F));
                i += 2;
            } else if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
                cps.push_back(((c & 0x0F) << 12) | ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 6) |
                              (static_cast<unsigned char>(s[i + 2]) & 0x3F));
                i += 3;
            } else {
                ++i;
            }
        }
        return cps;
    };
    auto ca = to_cps(a);
    auto cb = to_cps(b);
    if (ca.size() < 3 || cb.size() < 3) return 0.0f;
    std::unordered_set<uint64_t> sa;
    sa.reserve(ca.size());
    for (size_t i = 0; i + 2 < ca.size(); ++i) {
        sa.insert((static_cast<uint64_t>(ca[i]) << 40) | (static_cast<uint64_t>(ca[i + 1]) << 20) | ca[i + 2]);
    }
    std::unordered_set<uint64_t> sb;
    sb.reserve(cb.size());
    size_t inter = 0;
    for (size_t i = 0; i + 2 < cb.size(); ++i) {
        uint64_t h = (static_cast<uint64_t>(cb[i]) << 40) | (static_cast<uint64_t>(cb[i + 1]) << 20) | cb[i + 2];
        if (sb.insert(h).second && sa.count(h)) ++inter;
    }
    size_t uni = sa.size() + sb.size() - inter;
    return uni > 0 ? static_cast<float>(inter) / static_cast<float>(uni) : 0.0f;
}

} // namespace bayan
