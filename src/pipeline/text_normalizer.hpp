#pragma once

#include "../common/types.hpp"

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

namespace detail {

inline uint32_t decode_utf8(std::string_view s, size_t& pos) {
    unsigned char c0 = static_cast<unsigned char>(s[pos]);
    if (c0 < 0x80) { ++pos; return c0; }
    if ((c0 & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        unsigned char c1 = static_cast<unsigned char>(s[pos + 1]);
        if ((c1 & 0xC0) == 0x80) {
            pos += 2;
            return ((c0 & 0x1F) << 6) | (c1 & 0x3F);
        }
    } else if ((c0 & 0xF0) == 0xE0 && pos + 2 < s.size()) {
        unsigned char c1 = static_cast<unsigned char>(s[pos + 1]);
        unsigned char c2 = static_cast<unsigned char>(s[pos + 2]);
        if ((c1 & 0xC0) == 0x80 && (c2 & 0xC0) == 0x80) {
            pos += 3;
            return ((c0 & 0x0F) << 12) | ((c1 & 0x3F) << 6) | (c2 & 0x3F);
        }
    } else if ((c0 & 0xF8) == 0xF0 && pos + 3 < s.size()) {
        unsigned char c1 = static_cast<unsigned char>(s[pos + 1]);
        unsigned char c2 = static_cast<unsigned char>(s[pos + 2]);
        unsigned char c3 = static_cast<unsigned char>(s[pos + 3]);
        if ((c1 & 0xC0) == 0x80 && (c2 & 0xC0) == 0x80 && (c3 & 0xC0) == 0x80) {
            pos += 4;
            return ((c0 & 0x07) << 18) | ((c1 & 0x3F) << 12) | ((c2 & 0x3F) << 6) | (c3 & 0x3F);
        }
    }
    ++pos;
    return 0xFFFD;
}

inline void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

inline bool is_invisible_or_combining_cp(uint32_t cp) {
    if (cp == 0x00AD || cp == 0x034F || cp == 0x061C || cp == 0x115F || cp == 0x1160 ||
        cp == 0x17B4 || cp == 0x17B5 || cp == 0x180E || cp == 0x20E3 || cp == 0xFEFF) {
        return true;
    }
    if ((cp >= 0x200B && cp <= 0x200F) ||
        (cp >= 0x202A && cp <= 0x202E) ||
        (cp >= 0x2060 && cp <= 0x206F)) {
        return true;
    }
    if ((cp >= 0xFE00 && cp <= 0xFE0F) ||
        (cp >= 0xFFF9 && cp <= 0xFFFB) ||
        (cp >= 0xE0000 && cp <= 0xE007F) ||
        (cp >= 0xE0100 && cp <= 0xE01EF)) {
        return true;
    }
    if ((cp >= 0x0300 && cp <= 0x036F) ||
        (cp >= 0x1AB0 && cp <= 0x1AFF) ||
        (cp >= 0x1DC0 && cp <= 0x1DFF) ||
        (cp >= 0x20D0 && cp <= 0x20FF) ||
        (cp >= 0xFE20 && cp <= 0xFE2F)) {
        return true;
    }
    return false;
}

inline bool is_unicode_space_cp(uint32_t cp) {
    return cp == 0x00A0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) ||
           cp == 0x202F || cp == 0x205F || cp == 0x3000 || cp == 0x0085;
}

inline uint32_t fold_styled_ascii(uint32_t cp) {
    if (cp >= 0xFF01 && cp <= 0xFF5E) return cp - 0xFEE0;
    static constexpr uint32_t kUpperStarts[] = {
        0x1D400, 0x1D434, 0x1D468, 0x1D49C, 0x1D4D0, 0x1D504,
        0x1D538, 0x1D56C, 0x1D5A0, 0x1D5D4, 0x1D608, 0x1D63C, 0x1D670
    };
    static constexpr uint32_t kLowerStarts[] = {
        0x1D41A, 0x1D44E, 0x1D482, 0x1D4B6, 0x1D4EA, 0x1D51E,
        0x1D552, 0x1D586, 0x1D5BA, 0x1D5EE, 0x1D622, 0x1D656, 0x1D68A
    };
    static constexpr uint32_t kDigitStarts[] = {
        0x1D7CE, 0x1D7D8, 0x1D7E2, 0x1D7EC, 0x1D7F6
    };
    if (cp >= 0x1D400 && cp <= 0x1D7FF) {
        for (uint32_t st : kUpperStarts) {
            if (cp >= st && cp < st + 26) return 'A' + (cp - st);
        }
        for (uint32_t st : kLowerStarts) {
            if (cp >= st && cp < st + 26) return 'a' + (cp - st);
        }
        for (uint32_t st : kDigitStarts) {
            if (cp >= st && cp < st + 10) return '0' + (cp - st);
        }
    }
    if (cp >= 0x24B6 && cp <= 0x24CF) return 'A' + (cp - 0x24B6);
    if (cp >= 0x24D0 && cp <= 0x24E9) return 'a' + (cp - 0x24D0);
    return cp;
}

inline bool is_emoji_noise_cp(uint32_t cp) {
    if (cp >= 0x1F000 && cp <= 0x1FAFF) return true;
    if (cp >= 0x2600 && cp <= 0x27BF) return true;
    if (cp >= 0x2300 && cp <= 0x23FF) return true;
    if (cp >= 0x2B00 && cp <= 0x2BFF) return true;
    if (cp == 0x203C || cp == 0x2049 || cp == 0x2139 ||
        (cp >= 0x2194 && cp <= 0x21AA) || cp == 0x2934 || cp == 0x2935 ||
        cp == 0x3030 || cp == 0x303D || cp == 0x3297 || cp == 0x3299) {
        return true;
    }
    return false;
}

inline bool is_cyrillic_letter(uint32_t cp) {
    return (cp >= 0x0410 && cp <= 0x044F) || cp == 0x0401 || cp == 0x0451 ||
           cp == 0x0404 || cp == 0x0454 || cp == 0x0406 || cp == 0x0456 ||
           cp == 0x0407 || cp == 0x0457 || cp == 0x0490 || cp == 0x0491;
}

inline bool is_latin_letter(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
}

inline bool is_greek_homoglyph(uint32_t cp) {
    switch (cp) {
        case 0x0391: case 0x0392: case 0x0395: case 0x0397: case 0x039A:
        case 0x039C: case 0x039F: case 0x03A1: case 0x03A4: case 0x03A7:
        case 0x03B1: case 0x03B5: case 0x03BA: case 0x03BF: case 0x03C1:
        case 0x03C7:
            return true;
        default: return false;
    }
}

inline uint32_t homoglyph_to_cyrillic(uint32_t cp) {
    switch (cp) {
        case 'a': return 0x0430; case 'c': return 0x0441; case 'e': return 0x0435;
        case 'k': return 0x043A; case 'm': return 0x043C; case 'o': return 0x043E;
        case 'p': return 0x0440; case 't': return 0x0442; case 'x': return 0x0445;
        case 'y': return 0x0443;
        case 'A': return 0x0410; case 'B': return 0x0412; case 'C': return 0x0421;
        case 'E': return 0x0415; case 'H': return 0x041D; case 'K': return 0x041A;
        case 'M': return 0x041C; case 'O': return 0x041E; case 'P': return 0x0420;
        case 'T': return 0x0422; case 'X': return 0x0425; case 'Y': return 0x0423;
        case 0x0391: return 0x0410; case 0x0392: return 0x0412; case 0x0395: return 0x0415;
        case 0x0397: return 0x041D; case 0x039A: return 0x041A; case 0x039C: return 0x041C;
        case 0x039F: return 0x041E; case 0x03A1: return 0x0420; case 0x03A4: return 0x0422;
        case 0x03A7: return 0x0425; case 0x03B1: return 0x0430; case 0x03B5: return 0x0435;
        case 0x03BA: return 0x043A; case 0x03BF: return 0x043E; case 0x03C1: return 0x0440;
        case 0x03C7: return 0x0445;
        default: return 0;
    }
}

inline bool is_common_one_letter_word(uint32_t cp) {
    switch (cp) {
        case 'a': case 'A': case 'i': case 'I':
        case 0x0410: case 0x0430: case 0x0412: case 0x0432:
        case 0x0418: case 0x0438: case 0x041A: case 0x043A:
        case 0x041E: case 0x043E: case 0x0421: case 0x0441:
        case 0x0423: case 0x0443: case 0x042F: case 0x044F:
            return true;
        default: return false;
    }
}

inline bool is_single_char_ru_prep_latin(uint32_t cp) {
    return cp == 'a' || cp == 'c' || cp == 'o' || cp == 'k' || cp == 'y' ||
           cp == 'A' || cp == 'C' || cp == 'O' || cp == 'K' || cp == 'Y';
}

inline bool is_word_cp(uint32_t cp) {
    return is_cyrillic_letter(cp) || is_latin_letter(cp) || is_greek_homoglyph(cp) ||
           (cp >= '0' && cp <= '9');
}

inline bool is_letter_cp(uint32_t cp) {
    return is_cyrillic_letter(cp) || is_latin_letter(cp) || is_greek_homoglyph(cp);
}

inline bool is_url_or_mention_start(std::string_view s, size_t pos) {
    auto rem = s.substr(pos);
    if (rem.size() >= 7 && (rem.rfind("http://", 0) == 0 || rem.rfind("HTTP://", 0) == 0)) return true;
    if (rem.size() >= 8 && (rem.rfind("https://", 0) == 0 || rem.rfind("HTTPS://", 0) == 0)) return true;
    if (rem.size() >= 4 && (rem.rfind("www.", 0) == 0 || rem.rfind("WWW.", 0) == 0)) return true;
    if (rem.size() >= 5 && (rem.rfind("t.me/", 0) == 0 || rem.rfind("T.ME/", 0) == 0)) return true;
    if (rem.size() >= 2 && rem[0] == '@' && std::isalnum(static_cast<unsigned char>(rem[1]))) return true;
    return false;
}

inline std::string dehomoglyph_and_deleet_cyrillic(std::string_view in) {
    struct Tok {
        std::vector<uint32_t> cps;
        bool is_word = false;
        bool is_opaque = false;
        int cyr = 0;
        int lat = 0;
        int hom = 0;
        int digits = 0;
        bool all_upper_lat = false;
        bool converted_to_cyr = false;
    };

    std::vector<Tok> toks;
    size_t pos = 0;
    while (pos < in.size()) {
        if (is_url_or_mention_start(in, pos)) {
            size_t end = pos;
            while (end < in.size() && !std::isspace(static_cast<unsigned char>(in[end])) &&
                   in[end] != '<' && in[end] != '>' && in[end] != '"' && in[end] != '\'' &&
                   in[end] != ')' && in[end] != ']') {
                ++end;
            }
            Tok t;
            t.is_opaque = true;
            size_t p = pos;
            while (p < end) t.cps.push_back(decode_utf8(in, p));
            toks.push_back(std::move(t));
            pos = end;
            continue;
        }
        uint32_t cp = decode_utf8(in, pos);
        if (is_word_cp(cp)) {
            Tok t;
            t.is_word = true;
            t.cps.push_back(cp);
            while (pos < in.size()) {
                size_t prev = pos;
                uint32_t nxt = decode_utf8(in, pos);
                if (is_word_cp(nxt)) {
                    t.cps.push_back(nxt);
                } else {
                    pos = prev;
                    break;
                }
            }
            int up_lat = 0;
            for (uint32_t c : t.cps) {
                if (is_cyrillic_letter(c)) ++t.cyr;
                else if (is_latin_letter(c) || is_greek_homoglyph(c)) {
                    ++t.lat;
                    if (homoglyph_to_cyrillic(c) != 0) ++t.hom;
                    if (c >= 'A' && c <= 'Z') ++up_lat;
                } else if (c >= '0' && c <= '9') {
                    ++t.digits;
                }
            }
            t.all_upper_lat = (t.lat > 0 && up_lat == t.lat && t.cyr == 0);
            toks.push_back(std::move(t));
        } else {
            if (toks.empty() || toks.back().is_word || toks.back().is_opaque) {
                toks.push_back(Tok{});
            }
            toks.back().cps.push_back(cp);
        }
    }

    int mixed_repairs = 0;
    for (auto& t : toks) {
        if (!t.is_word || t.is_opaque) continue;
        if (t.cyr > 0 && t.lat > 0 && t.hom == t.lat) {
            for (uint32_t& c : t.cps) {
                if (uint32_t rep = homoglyph_to_cyrillic(c)) c = rep;
            }
            t.cyr += t.lat;
            t.lat = 0;
            t.hom = 0;
            t.converted_to_cyr = true;
            ++mixed_repairs;
        }
    }

    auto neighbor_is_cyr = [&](size_t idx, int dir) -> bool {
        for (int i = static_cast<int>(idx) + dir; i >= 0 && i < static_cast<int>(toks.size()); i += dir) {
            if (toks[i].is_opaque) return false;
            if (toks[i].is_word) return toks[i].cyr > 0 && toks[i].lat == 0;
        }
        return false;
    };

    for (size_t i = 0; i < toks.size(); ++i) {
        auto& t = toks[i];
        if (!t.is_word || t.is_opaque || t.cyr > 0 || t.lat == 0 || t.digits > 0 || t.hom != t.lat) continue;
        bool left_cyr = neighbor_is_cyr(i, -1);
        bool right_cyr = neighbor_is_cyr(i, +1);
        if (!left_cyr && !right_cyr) continue;

        bool do_repair = false;
        if (t.cps.size() == 1 && is_single_char_ru_prep_latin(t.cps[0]) && (left_cyr && right_cyr)) {
            do_repair = true;
        } else if (mixed_repairs >= 2 && !(t.all_upper_lat && t.cps.size() >= 2)) {
            do_repair = true;
        }
        if (do_repair) {
            for (uint32_t& c : t.cps) {
                if (uint32_t rep = homoglyph_to_cyrillic(c)) c = rep;
            }
            t.cyr += t.lat;
            t.lat = 0;
            t.hom = 0;
            t.converted_to_cyr = true;
        }
    }

    for (auto& t : toks) {
        if (!t.is_word || t.is_opaque || t.cyr < 2 || t.lat > 0 || t.digits == 0) continue;
        size_t n = t.cps.size();
        for (size_t k = 0; k < n; ++k) {
            uint32_t c = t.cps[k];
            if (c < '0' || c > '9') continue;
            bool prev_dig = (k > 0 && t.cps[k - 1] >= '0' && t.cps[k - 1] <= '9');
            bool next_dig = (k + 1 < n && t.cps[k + 1] >= '0' && t.cps[k + 1] <= '9');
            if (prev_dig || next_dig) continue;
            bool prev_cyr = (k > 0 && is_cyrillic_letter(t.cps[k - 1]));
            bool next_cyr = (k + 1 < n && is_cyrillic_letter(t.cps[k + 1]));
            bool next_lower_cyr = (k + 1 < n && ((t.cps[k + 1] >= 0x0430 && t.cps[k + 1] <= 0x044F) || t.cps[k + 1] == 0x0451));
            if (!prev_cyr && !(k == 0 && next_lower_cyr && n >= 3)) continue;
            if (!prev_cyr && !next_cyr) continue;
            if (c == '0') t.cps[k] = 0x043E;
            else if (c == '4') t.cps[k] = 0x0447;
            else if (c == '3') t.cps[k] = 0x0437;
        }
    }

    std::string out;
    out.reserve(in.size() + 32);
    for (const auto& t : toks) {
        for (uint32_t c : t.cps) append_utf8(out, c);
    }
    return out;
}

inline std::string collapse_spaced_letters(std::string_view line) {
    struct Piece {
        std::string text;
        uint32_t single_letter = 0;
        int spaces_before = 0;
    };

    std::vector<Piece> pieces;
    size_t pos = 0;
    int pending_spaces = 0;
    while (pos < line.size()) {
        if (line[pos] == ' ' || line[pos] == '\t') {
            ++pending_spaces;
            ++pos;
            continue;
        }
        size_t start = pos;
        std::vector<std::pair<size_t, uint32_t>> cps;
        while (pos < line.size() && line[pos] != ' ' && line[pos] != '\t') {
            size_t off = pos - start;
            uint32_t cp = decode_utf8(line, pos);
            cps.emplace_back(off, cp);
        }
        size_t total_bytes = pos - start;
        size_t letter_idx = 0;
        int letter_cnt = 0;
        bool has_digit = false;
        for (size_t k = 0; k < cps.size(); ++k) {
            if (is_letter_cp(cps[k].second)) {
                letter_idx = k;
                ++letter_cnt;
            } else if (cps[k].second >= '0' && cps[k].second <= '9') {
                has_digit = true;
            }
        }
        if (letter_cnt == 1 && !has_digit && cps.size() > 1) {
            size_t l_start = cps[letter_idx].first;
            size_t l_end = (letter_idx + 1 < cps.size()) ? cps[letter_idx + 1].first : total_bytes;
            if (l_start > 0) {
                pieces.push_back(Piece{std::string(line.substr(start, l_start)), 0, pending_spaces});
                pending_spaces = 0;
            }
            pieces.push_back(Piece{std::string(line.substr(start + l_start, l_end - l_start)),
                                   cps[letter_idx].second, pending_spaces});
            pending_spaces = 0;
            if (l_end < total_bytes) {
                pieces.push_back(Piece{std::string(line.substr(start + l_end, total_bytes - l_end)), 0, 0});
            }
        } else {
            Piece pc;
            pc.text.assign(line.substr(start, total_bytes));
            pc.single_letter = (cps.size() == 1 && is_letter_cp(cps[0].second)) ? cps[0].second : 0;
            pc.spaces_before = pending_spaces;
            pieces.push_back(std::move(pc));
            pending_spaces = 0;
        }
    }

    std::string out;
    out.reserve(line.size());
    size_t i = 0;
    while (i < pieces.size()) {
        if (pieces[i].single_letter != 0) {
            size_t j = i + 1;
            while (j < pieces.size() && pieces[j].single_letter != 0 && pieces[j].spaces_before == 1) {
                ++j;
            }
            size_t run_len = j - i;
            bool all_one_letter_words = true;
            for (size_t k = i; k < j; ++k) {
                if (!is_common_one_letter_word(pieces[k].single_letter)) {
                    all_one_letter_words = false;
                    break;
                }
            }
            if (run_len >= 3 && !all_one_letter_words) {
                if (i > 0 && pieces[i].spaces_before > 0) out.push_back(' ');
                for (size_t k = i; k < j; ++k) out += pieces[k].text;
                i = j;
                continue;
            }
        }
        if (i > 0 && pieces[i].spaces_before > 0) out.push_back(' ');
        out += pieces[i].text;
        ++i;
    }
    return out;
}

inline bool is_tracking_query_param(std::string_view key_lower) {
    if (key_lower.rfind("utm_", 0) == 0) return true;
    static const std::unordered_set<std::string_view> kTrack = {
        "si", "s", "t", "fbclid", "gclid", "yclid", "ysclid", "ref", "ref_src", "ref_url",
        "feature", "app", "single", "share", "igshid", "igsh", "mibextid", "source", "src",
        "from", "erid", "mc_cid", "mc_eid", "_hsenc", "spm", "ved", "usg", "pp", "list",
        "index", "context", "rec", "comment", "thread"
    };
    return kTrack.count(key_lower) > 0;
}

} // namespace detail

inline std::string utf8_truncate_codepoints(std::string_view s, size_t max_cps) {
    size_t pos = 0, cps = 0;
    while (pos < s.size() && cps < max_cps) {
        size_t prev = pos;
        (void)detail::decode_utf8(s, pos);
        if (pos == prev) break;
        ++cps;
    }
    return std::string(s.substr(0, pos));
}

inline std::string strip_invisible_utf8(std::string_view in) {
    std::vector<uint32_t> cps;
    cps.reserve(in.size());
    size_t pos = 0;
    while (pos < in.size()) {
        uint32_t cp = detail::decode_utf8(in, pos);
        if (!cps.empty()) {
            uint32_t prev = cps.back();
            if (cp == 0x0306 && prev == 0x0418) { cps.back() = 0x0419; continue; }
            if (cp == 0x0306 && prev == 0x0438) { cps.back() = 0x0439; continue; }
            if (cp == 0x0308 && prev == 0x0415) { cps.back() = 0x0401; continue; }
            if (cp == 0x0308 && prev == 0x0435) { cps.back() = 0x0451; continue; }
        }
        if (detail::is_invisible_or_combining_cp(cp)) continue;
        if (cp == 0x2028 || cp == 0x2029) { cps.push_back('\n'); continue; }
        if (detail::is_unicode_space_cp(cp)) { cps.push_back(' '); continue; }
        cps.push_back(detail::fold_styled_ascii(cp));
    }
    std::string out;
    out.reserve(in.size());
    for (uint32_t cp : cps) detail::append_utf8(out, cp);
    return out;
}

inline std::string strip_emoji_noise_utf8(std::string_view in) {
    std::string out;
    out.reserve(in.size());
    size_t pos = 0;
    while (pos < in.size()) {
        uint32_t cp = detail::decode_utf8(in, pos);
        if (detail::is_emoji_noise_cp(cp)) {
            out.push_back(' ');
        } else {
            detail::append_utf8(out, cp);
        }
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
            if (c2 == 0x81) {
                out.push_back(static_cast<char>(0xD0));
                out.push_back(static_cast<char>(0xB5));
            } else if (c2 >= 0x90 && c2 <= 0x9F) {
                out.push_back(static_cast<char>(0xD0));
                out.push_back(static_cast<char>(c2 + 0x20));
            } else if (c2 >= 0xA0 && c2 <= 0xAF) {
                out.push_back(static_cast<char>(0xD1));
                out.push_back(static_cast<char>(c2 - 0x20));
            } else {
                out.push_back(static_cast<char>(c));
                out.push_back(static_cast<char>(c2));
            }
            i += 2;
        } else if (c == 0xD1 && i + 1 < s.size()) {
            unsigned char c2 = static_cast<unsigned char>(s[i + 1]);
            if (c2 == 0x91) {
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
        line.rfind("\xF0\x9F\x91\x89", 0) == 0) {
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
        std::string no_em = strip_emoji_noise_utf8(lines[i]);
        std::string unspaced = detail::collapse_spaced_letters(no_em);
        std::string trimmed = trim_ws(unspaced);
        if (trimmed.empty()) continue;
        if (!joined.empty()) joined.push_back(' ');
        joined += trimmed;
    }

    joined = detail::dehomoglyph_and_deleet_cyrillic(joined);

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
    static const std::regex url_re(
        R"((?:https?://|(?:^|[\s(\[<])(?:t\.me|youtu\.be|(?:www\.|m\.|mobile\.)?(?:x\.com|twitter\.com|fxtwitter\.com|vxtwitter\.com|fixupx\.com|fixvx\.com|xcancel\.com|youtube\.com))/)[^\s<>\"'\)\]]+)",
        std::regex::icase);
    static const std::regex yt_short_re(
        R"((?:^|://(?:[a-z0-9-]+\.)?)youtu\.be/([A-Za-z0-9_-]{11}))",
        std::regex::icase);
    static const std::regex yt_path_re(
        R"((?:^|://(?:[a-z0-9-]+\.)?)(?:youtube\.com|youtube-nocookie\.com)/(?:shorts|embed|live|v)/([A-Za-z0-9_-]{11}))",
        std::regex::icase);
    static const std::regex yt_watch_re(
        R"((?:^|://(?:[a-z0-9-]+\.)?)(?:youtube\.com|youtube-nocookie\.com)/watch\?(?:[^#\s]*&)?v=([A-Za-z0-9_-]{11}))",
        std::regex::icase);
    static const std::regex x_re(
        R"((?:^|://(?:[a-z0-9-]+\.)?)(?:x\.com|twitter\.com|fxtwitter\.com|vxtwitter\.com|fixupx\.com|fixvx\.com|xcancel\.com|twittpr\.com|nitter\.[a-z0-9.-]+)/(?:i/web|[^/\s]+)/status(?:es)?/(\d+))",
        std::regex::icase);
    static const std::regex tg_re(
        R"((?:^|://(?:[a-z0-9-]+\.)?)(?:t\.me|telegram\.me|telegram\.dog)/(?:c/|s/)?([A-Za-z0-9_]+)/(\d+))",
        std::regex::icase);
    static const std::regex tg_any_re(
        R"((?:^|://(?:[a-z0-9-]+\.)?)(?:t\.me|telegram\.me|telegram\.dog)(?:/|$))",
        std::regex::icase);
    static const std::regex x_any_re(
        R"((?:^|://(?:[a-z0-9-]+\.)?)(?:x\.com|twitter\.com|fxtwitter\.com|vxtwitter\.com|fixupx\.com|fixvx\.com|xcancel\.com|twittpr\.com|nitter\.[a-z0-9.-]+)(?:/|$))",
        std::regex::icase);
    static const std::regex ig_post_re(
        R"((?:^|://(?:[a-z0-9-]+\.)?)instagram\.com/(?:p|reel|reels|tv)/([A-Za-z0-9_-]{5,}))",
        std::regex::icase);
    static const std::regex ig_any_re(
        R"((?:^|://(?:[a-z0-9-]+\.)?)instagram\.com(?:/|$))",
        std::regex::icase);
    static const std::regex yt_chan_re(
        R"((?:^|://(?:[a-z0-9-]+\.)?)(?:youtube\.com|youtube-nocookie\.com)/(?:@|channel/|c/|user/))",
        std::regex::icase);

    std::string cleaned = strip_invisible_utf8(raw);

    std::vector<std::string> urls;
    auto it = std::sregex_iterator(cleaned.begin(), cleaned.end(), url_re);
    auto end = std::sregex_iterator();
    for (; it != end; ++it) {
        std::string u = it->str();
        while (!u.empty() && (std::isspace(static_cast<unsigned char>(u.front())) ||
                              u.front() == '(' || u.front() == '[' || u.front() == '<')) {
            u.erase(0, 1);
        }
        while (!u.empty() && std::string(".,;:!?)\"'").find(u.back()) != std::string::npos) u.pop_back();
        if (u.empty()) continue;

        std::smatch m;
        if (std::regex_search(u, m, yt_short_re) ||
            std::regex_search(u, m, yt_path_re) ||
            std::regex_search(u, m, yt_watch_re)) {
            urls.push_back("yt:" + m[1].str());
            continue;
        }
        if (std::regex_search(u, m, yt_chan_re)) {
            continue; // skip channel profile/subscribe links
        }
        if (std::regex_search(u, m, x_re)) {
            urls.push_back("x:" + m[1].str());
            continue;
        }
        if (std::regex_search(u, m, x_any_re)) {
            continue; // skip bare X/Twitter profile/home links without status ID
        }
        if (std::regex_search(u, m, tg_re)) {
            urls.push_back("tg:" + utf8_lower_ru(m[1].str()) + "/" + m[2].str());
            continue;
        }
        if (std::regex_search(u, m, tg_any_re)) {
            // Skip channel subscribe/invite/bot links (t.me/+hash, t.me/joinchat/..., t.me/channelname)
            // which appear in footers of unrelated posts from the same Telegram channel!
            continue;
        }
        if (std::regex_search(u, m, ig_post_re)) {
            urls.push_back("ig:" + utf8_lower_ru(m[1].str()));
            continue;
        }
        if (std::regex_search(u, m, ig_any_re)) {
            continue; // skip bare Instagram profile links
        }

        size_t hash_pos = u.find('#');
        if (hash_pos != std::string::npos) u.resize(hash_pos);
        std::string base = u;
        std::string query;
        size_t q = u.find('?');
        if (q != std::string::npos) {
            base = u.substr(0, q);
            query = u.substr(q + 1);
        }
        while (!base.empty() && base.back() == '/') base.pop_back();
        std::string lo = utf8_lower_ru(base);
        if (lo.rfind("https://", 0) == 0) lo.erase(0, 8);
        else if (lo.rfind("http://", 0) == 0) lo.erase(0, 7);
        for (std::string_view pref : {"www.", "mobile.", "m.", "amp."}) {
            if (lo.rfind(pref, 0) == 0) {
                lo.erase(0, pref.size());
                break;
            }
        }
        // Never emit generic parameterless endpoints (prevents unrelated YouTube watch/shorts collisions)
        if (lo == "youtube.com/watch" || lo == "youtube-nocookie.com/watch") {
            continue;
        }
        if (!query.empty()) {
            std::vector<std::string> kept;
            size_t qp = 0;
            while (qp <= query.size()) {
                size_t amp = query.find('&', qp);
                std::string kv = (amp == std::string::npos) ? query.substr(qp) : query.substr(qp, amp - qp);
                if (!kv.empty()) {
                    size_t eq = kv.find('=');
                    std::string k = utf8_lower_ru(eq == std::string::npos ? kv : kv.substr(0, eq));
                    if (!k.empty() && !detail::is_tracking_query_param(k)) {
                        kept.push_back(utf8_lower_ru(kv));
                    }
                }
                if (amp == std::string::npos) break;
                qp = amp + 1;
            }
            if (!kept.empty()) {
                std::sort(kept.begin(), kept.end());
                lo.push_back('?');
                for (size_t i = 0; i < kept.size(); ++i) {
                    if (i) lo.push_back('&');
                    lo += kept[i];
                }
            }
        }
        if (lo.size() >= 12 && lo.find('/') != std::string::npos) {
            urls.push_back("url:" + lo);
        }
    }
    std::sort(urls.begin(), urls.end());
    urls.erase(std::unique(urls.begin(), urls.end()), urls.end());
    return urls;
}

inline std::string canonical_text(std::string_view raw) {
    static const std::regex url_re(
        R"((?:https?://|(?:^|[\s(\[<])(?:t\.me|youtu\.be|(?:www\.|m\.|mobile\.)?(?:x\.com|twitter\.com|fxtwitter\.com|vxtwitter\.com|fixupx\.com|fixvx\.com|xcancel\.com|youtube\.com))/)[^\s<>\"'\)\]]+)",
        std::regex::icase);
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
            out.push_back(static_cast<char>(c));
            out.push_back(static_cast<char>(lo[i + 1]));
            prev_sp = false;
            i += 2;
        } else {
            int step = ((c & 0xE0) == 0xC0) ? 2 : (((c & 0xF0) == 0xE0) ? 3 : 4);
            i += std::min(static_cast<size_t>(step), lo.size() - i);
            if (!prev_sp) { out.push_back(' '); prev_sp = true; }
        }
    }
    return trim_ws(out);
}

inline std::string strip_ui_chrome_and_canonicalize(std::string_view raw) {
    if (raw.empty()) return {};
    static const std::regex handle_re(R"(@[A-Za-z0-9_]+)");
    static const std::regex time_re(R"(\b\d{1,2}:\d{2}\s*(?:AM|PM)\b)", std::regex::icase);
    static const std::regex date_re(
        R"(\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s*\d{1,2},?\s*20\d{2}\b)",
        std::regex::icase);
    static const std::regex views_re(R"(\b\d+(?:\.\d+)?[KMB]?\s*Views?\b)", std::regex::icase);
    std::string s(raw);
    s = std::regex_replace(s, handle_re, " ");
    s = std::regex_replace(s, time_re, " ");
    s = std::regex_replace(s, date_re, " ");
    s = std::regex_replace(s, views_re, " ");
    return canonical_text(s);
}

namespace detail {
inline std::vector<uint32_t> extract_cp_vec(std::string_view s, size_t max_cps = 400) {
    std::vector<uint32_t> cps;
    cps.reserve(std::min<size_t>(s.size(), max_cps));
    size_t pos = 0;
    while (pos < s.size() && cps.size() < max_cps) {
        cps.push_back(decode_utf8(s, pos));
    }
    return cps;
}
} // namespace detail

inline float trigram_jaccard(std::string_view a, std::string_view b) {
    auto ca = detail::extract_cp_vec(a, 260);
    auto cb = detail::extract_cp_vec(b, 260);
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

// Asymmetric trigram containment: |A ∩ B| / min(|A|, |B|) — protects hard crops while crushing diff tweets
inline float trigram_containment(std::string_view a, std::string_view b) {
    auto ca = detail::extract_cp_vec(a, 400);
    auto cb = detail::extract_cp_vec(b, 400);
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
    size_t denom = std::min(sa.size(), sb.size());
    return denom > 0 ? static_cast<float>(inter) / static_cast<float>(denom) : 0.0f;
}

struct WordOverlap {
    float jaccard = 0.0f;
    float containment = 0.0f;
    int inter = 0;
};

// Content-word overlap (words >= 4 UTF-8 codepoints containing >= 1 letter)
inline WordOverlap content_word_overlap(std::string_view a, std::string_view b) {
    auto extract_words = [](std::string_view s) {
        std::unordered_set<uint64_t> ws;
        size_t pos = 0;
        while (pos < s.size()) {
            while (pos < s.size() && s[pos] == ' ') ++pos;
            size_t st = pos;
            int cps = 0;
            bool has_letter = false;
            while (pos < s.size() && s[pos] != ' ') {
                uint32_t cp = detail::decode_utf8(s, pos);
                ++cps;
                if (detail::is_letter_cp(cp)) has_letter = true;
            }
            if (cps >= 4 && has_letter) {
                ws.insert(fnv1a_64(s.substr(st, pos - st)));
            }
        }
        return ws;
    };
    auto wa = extract_words(a);
    auto wb = extract_words(b);
    WordOverlap out;
    if (wa.empty() || wb.empty()) return out;
    int inter = 0;
    for (uint64_t h : wa) {
        if (wb.count(h)) ++inter;
    }
    out.inter = inter;
    size_t uni = wa.size() + wb.size() - static_cast<size_t>(inter);
    size_t mn = std::min(wa.size(), wb.size());
    out.jaccard = uni > 0 ? static_cast<float>(inter) / static_cast<float>(uni) : 0.0f;
    out.containment = mn > 0 ? static_cast<float>(inter) / static_cast<float>(mn) : 0.0f;
    return out;
}

inline CaptionKind classify_caption(std::string_view cap_canon, bool has_urls) {
    if (cap_canon.size() < 12 && !has_urls) return CaptionKind::Empty;
    if (has_urls) return CaptionKind::Editorial;
    int words = 0;
    size_t i = 0;
    while (i < cap_canon.size()) {
        while (i < cap_canon.size() && cap_canon[i] == ' ') ++i;
        size_t st = i;
        while (i < cap_canon.size() && cap_canon[i] != ' ') ++i;
        if (i - st >= 2) ++words;
    }
    if (cap_canon.size() < 80 || words < 6) return CaptionKind::Stub;
    return CaptionKind::Editorial;
}

inline float text_script_lat_frac(std::string_view s, int& out_alpha) {
    int lat = 0, cyr = 0;
    for (size_t i = 0; i < s.size(); ) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) {
            if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) ++lat;
            ++i;
        } else if ((c == 0xD0 || c == 0xD1) && i + 1 < s.size()) {
            ++cyr;
            i += 2;
        } else {
            size_t adv = ((c & 0xE0) == 0xC0) ? 2 : (((c & 0xF0) == 0xE0) ? 3 : 4);
            i += std::min(adv, s.size() - i);
        }
    }
    out_alpha = lat + cyr;
    return out_alpha > 0 ? static_cast<float>(lat) / static_cast<float>(out_alpha) : 0.5f;
}

} // namespace bayan
