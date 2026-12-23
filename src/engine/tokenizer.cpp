#include "tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <limits>

namespace bayan {

namespace {

inline uint32_t read_u32(const uint8_t*& p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    p += 4;
    return v;
}

inline uint16_t read_u16(const uint8_t*& p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    p += 2;
    return v;
}

inline void append_utf8_cp(std::string& out, uint32_t cp) {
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

// Decode one UTF-8 codepoint starting at s[pos], advancing pos
inline uint32_t decode_utf8(std::string_view s, size_t& pos) {
    unsigned char c0 = static_cast<unsigned char>(s[pos]);
    if (c0 < 0x80) { ++pos; return c0; }
    if ((c0 & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        uint32_t cp = ((c0 & 0x1F) << 6) | (static_cast<unsigned char>(s[pos + 1]) & 0x3F);
        pos += 2;
        return cp;
    }
    if ((c0 & 0xF0) == 0xE0 && pos + 2 < s.size()) {
        uint32_t cp = ((c0 & 0x0F) << 12) |
                      ((static_cast<unsigned char>(s[pos + 1]) & 0x3F) << 6) |
                      (static_cast<unsigned char>(s[pos + 2]) & 0x3F);
        pos += 3;
        return cp;
    }
    if ((c0 & 0xF8) == 0xF0 && pos + 3 < s.size()) {
        uint32_t cp = ((c0 & 0x07) << 18) |
                      ((static_cast<unsigned char>(s[pos + 1]) & 0x3F) << 12) |
                      ((static_cast<unsigned char>(s[pos + 2]) & 0x3F) << 6) |
                      (static_cast<unsigned char>(s[pos + 3]) & 0x3F);
        pos += 4;
        return cp;
    }
    ++pos;
    return 0xFFFD;
}

// Light NFC normalization for common Cyrillic/Latin NFD combining sequences (и+U+0306 -> й, е+U+0308 -> ё, etc.)
std::string normalize_nfc_basic(std::string_view in) {
    // Fast path: if no combining mark range (0xCC / 0xCD in UTF-8) exists, return as-is
    bool has_comb = false;
    for (unsigned char c : in) {
        if (c == 0xCC || c == 0xCD) { has_comb = true; break; }
    }
    if (!has_comb) return std::string(in);

    std::vector<uint32_t> cps;
    cps.reserve(in.size());
    size_t pos = 0;
    while (pos < in.size()) {
        uint32_t cp = decode_utf8(in, pos);
        if (!cps.empty()) {
            uint32_t prev = cps.back();
            // Cyrillic Й/й (0x0418/0x0438 + 0x0306) and Ё/ё (0x0415/0x0435 + 0x0308)
            if (cp == 0x0306 && prev == 0x0418) { cps.back() = 0x0419; continue; }
            if (cp == 0x0306 && prev == 0x0438) { cps.back() = 0x0439; continue; }
            if (cp == 0x0308 && prev == 0x0415) { cps.back() = 0x0401; continue; }
            if (cp == 0x0308 && prev == 0x0435) { cps.back() = 0x0451; continue; }
            // Common Latin accents
            if (cp == 0x0301 && prev == 'e') { cps.back() = 0x00E9; continue; }
            if (cp == 0x0301 && prev == 'a') { cps.back() = 0x00E1; continue; }
            if (cp == 0x0308 && prev == 'o') { cps.back() = 0x00F6; continue; }
            if (cp == 0x0308 && prev == 'u') { cps.back() = 0x00FC; continue; }
        }
        cps.push_back(cp);
    }
    std::string out;
    out.reserve(in.size());
    for (uint32_t cp : cps) append_utf8_cp(out, cp);
    return out;
}

// Unicode category helpers for GPT-2 regex: \p{L}, \p{N}, \s
inline bool is_unicode_ws(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' ||
           cp == 0x00A0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) ||
           cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000 || cp == 0x0085;
}

inline bool is_unicode_number(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return true;
    if (cp == 0x00B2 || cp == 0x00B3 || cp == 0x00B9 || (cp >= 0x00BC && cp <= 0x00BE)) return true;
    if (cp >= 0x2150 && cp <= 0x218B) return true;
    if (cp >= 0xFF10 && cp <= 0xFF19) return true;
    return false;
}

inline bool is_unicode_letter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    // Latin-1 Supplement & Latin Extended
    if ((cp >= 0x00C0 && cp <= 0x00D6) || (cp >= 0x00D8 && cp <= 0x00F6) || (cp >= 0x00F8 && cp <= 0x02AF)) return true;
    // Greek & Coptic
    if (cp >= 0x0370 && cp <= 0x03FF) return true;
    // Cyrillic & Cyrillic Supplement
    if (cp >= 0x0400 && cp <= 0x052F) return true;
    // Armenian, Hebrew, Arabic
    if (cp >= 0x0530 && cp <= 0x06FF) return true;
    // CJK Unified Ideographs, Hiragana, Katakana, Hangul
    if ((cp >= 0x3040 && cp <= 0x30FF) || (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0xAC00 && cp <= 0xD7AF)) return true;
    // Fullwidth Latin
    if ((cp >= 0xFF21 && cp <= 0xFF3A) || (cp >= 0xFF41 && cp <= 0xFF5A)) return true;
    return false;
}

} // namespace

void ByteLevelBpeTokenizer::init_byte_encoder() {
    bool bs[256] = {false};
    for (int b = 33; b <= 126; ++b) bs[b] = true;
    for (int b = 161; b <= 172; ++b) bs[b] = true;
    for (int b = 174; b <= 255; ++b) bs[b] = true;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = bs[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + n++);
        std::string s;
        append_utf8_cp(s, cp);
        byte_to_utf8_[b] = s;
    }
}

bool ByteLevelBpeTokenizer::load_from_memory(const uint8_t* data, size_t size) {
    if (!data || size < 28) return false;
    init_byte_encoder();
    const uint8_t* p = data;
    const uint8_t* end = data + size;

    vocab_size_ = read_u32(p);
    uint32_t num_merges = read_u32(p);
    uint32_t num_added = read_u32(p);
    cls_id_ = static_cast<int32_t>(read_u32(p));
    sep_id_ = static_cast<int32_t>(read_u32(p));
    pad_id_ = static_cast<int32_t>(read_u32(p));
    unk_id_ = static_cast<int32_t>(read_u32(p));

    id_to_token_.clear();
    id_to_token_.resize(vocab_size_);
    token_to_id_.clear();
    token_to_id_.reserve(vocab_size_ * 2);

    for (uint32_t i = 0; i < vocab_size_; ++i) {
        if (p + 2 > end) return false;
        uint16_t len = read_u16(p);
        if (p + len > end) return false;
        id_to_token_[i].assign(reinterpret_cast<const char*>(p), len);
        if (len > 0) token_to_id_[id_to_token_[i]] = static_cast<int32_t>(i);
        p += len;
    }

    merges_.clear();
    merges_.reserve(num_merges * 2);
    for (uint32_t r = 0; r < num_merges; ++r) {
        if (p + 12 > end) return false;
        uint32_t a = read_u32(p);
        uint32_t b = read_u32(p);
        uint32_t m = read_u32(p);
        uint64_t key = (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
        merges_[key] = {r, static_cast<int32_t>(m)};
    }

    added_tokens_.clear();
    added_tokens_.reserve(num_added);
    for (uint32_t i = 0; i < num_added; ++i) {
        if (p + 7 > end) return false;
        uint32_t id = read_u32(p);
        uint8_t spec = *p++;
        uint16_t len = read_u16(p);
        if (p + len > end) return false;
        AddedToken at;
        at.id = static_cast<int32_t>(id);
        at.special = (spec != 0);
        at.content.assign(reinterpret_cast<const char*>(p), len);
        p += len;
        if (!at.content.empty()) added_tokens_.push_back(std::move(at));
    }

    // Sort added tokens longest-first so "    " matches before "  "
    std::sort(added_tokens_.begin(), added_tokens_.end(), [](const AddedToken& a, const AddedToken& b) {
        if (a.content.size() != b.content.size()) return a.content.size() > b.content.size();
        return a.id < b.id;
    });

    for (int b = 0; b < 256; ++b) {
        auto it = token_to_id_.find(byte_to_utf8_[b]);
        byte_to_id_[b] = (it != token_to_id_.end()) ? it->second : unk_id_;
    }
    return true;
}

void ByteLevelBpeTokenizer::encode_piece_bpe(std::string_view piece, std::vector<int32_t>& out) const {
    if (piece.empty()) return;
    // Fast single-token check in byte-level alphabet
    std::vector<int32_t> syms;
    syms.reserve(piece.size());
    for (unsigned char b : piece) {
        syms.push_back(byte_to_id_[b]);
    }

    while (syms.size() >= 2) {
        uint32_t best_rank = std::numeric_limits<uint32_t>::max();
        int32_t best_merged = -1;
        size_t best_pos = 0;

        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(syms[i])) << 32) |
                           static_cast<uint64_t>(static_cast<uint32_t>(syms[i + 1]));
            auto it = merges_.find(key);
            if (it != merges_.end() && it->second.first < best_rank) {
                best_rank = it->second.first;
                best_merged = it->second.second;
                best_pos = i;
            }
        }
        if (best_merged < 0) break;

        // Merge all non-overlapping occurrences of the winning pair
        int32_t pa = syms[best_pos];
        int32_t pb = syms[best_pos + 1];
        size_t w = 0;
        for (size_t i = 0; i < syms.size(); ) {
            if (i + 1 < syms.size() && syms[i] == pa && syms[i + 1] == pb) {
                syms[w++] = best_merged;
                i += 2;
            } else {
                syms[w++] = syms[i++];
            }
        }
        syms.resize(w);
    }

    for (int32_t id : syms) out.push_back(id);
}

// Exact GPT-2 pre-tokenizer regex:
// 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
void ByteLevelBpeTokenizer::pretokenize_and_encode(std::string_view s, std::vector<int32_t>& out) const {
    // Decode codepoints with byte offsets
    struct CP { uint32_t cp; size_t off; size_t end; };
    std::vector<CP> cps;
    cps.reserve(s.size());
    size_t pos = 0;
    while (pos < s.size()) {
        size_t st = pos;
        uint32_t cp = decode_utf8(s, pos);
        cps.push_back({cp, st, pos});
    }

    size_t i = 0;
    const size_t n = cps.size();
    while (i < n) {
        size_t start_i = i;
        uint32_t c0 = cps[i].cp;

        // 1. Contractions: 's|'t|'re|'ve|'m|'ll|'d
        if (c0 == '\'' && i + 1 < n) {
            uint32_t c1 = cps[i + 1].cp;
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                encode_piece_bpe(s.substr(cps[start_i].off, cps[i + 1].end - cps[start_i].off), out);
                i += 2;
                continue;
            }
            if (i + 2 < n) {
                uint32_t c2 = cps[i + 2].cp;
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    encode_piece_bpe(s.substr(cps[start_i].off, cps[i + 2].end - cps[start_i].off), out);
                    i += 3;
                    continue;
                }
            }
        }

        // Helper: check optional leading ASCII space ' '
        bool lead_space = (c0 == ' ');
        size_t j = lead_space ? i + 1 : i;

        // 2.  ?\p{L}+
        if (j < n && is_unicode_letter(cps[j].cp)) {
            ++j;
            while (j < n && is_unicode_letter(cps[j].cp)) ++j;
            encode_piece_bpe(s.substr(cps[start_i].off, cps[j - 1].end - cps[start_i].off), out);
            i = j;
            continue;
        }

        // 3.  ?\p{N}+
        if (j < n && is_unicode_number(cps[j].cp)) {
            ++j;
            while (j < n && is_unicode_number(cps[j].cp)) ++j;
            encode_piece_bpe(s.substr(cps[start_i].off, cps[j - 1].end - cps[start_i].off), out);
            i = j;
            continue;
        }

        // 4.  ?[^\s\p{L}\p{N}]+
        if (j < n && !is_unicode_ws(cps[j].cp) && !is_unicode_letter(cps[j].cp) && !is_unicode_number(cps[j].cp)) {
            ++j;
            while (j < n && !is_unicode_ws(cps[j].cp) && !is_unicode_letter(cps[j].cp) && !is_unicode_number(cps[j].cp)) ++j;
            encode_piece_bpe(s.substr(cps[start_i].off, cps[j - 1].end - cps[start_i].off), out);
            i = j;
            continue;
        }

        // 5. \s+(?!\S) | \s+
        if (is_unicode_ws(c0)) {
            size_t k = i;
            while (k < n && is_unicode_ws(cps[k].cp)) ++k;
            // If followed by non-whitespace and run length > 1, leave last whitespace for next token!
            if (k < n && (k - i) > 1) {
                --k;
            }
            encode_piece_bpe(s.substr(cps[start_i].off, cps[k - 1].end - cps[start_i].off), out);
            i = k;
            continue;
        }

        // Fallback single codepoint
        encode_piece_bpe(s.substr(cps[i].off, cps[i].end - cps[i].off), out);
        ++i;
    }
}

std::vector<int32_t> ByteLevelBpeTokenizer::encode_raw(std::string_view text) const {
    std::string norm = normalize_nfc_basic(text);
    std::string_view sv(norm);
    std::vector<int32_t> out;
    out.reserve(sv.size() / 2 + 8);

    // Split on added_tokens (exact match, longest first at earliest occurrence)
    size_t pos = 0;
    while (pos < sv.size()) {
        size_t best_pos = std::string_view::npos;
        size_t best_idx = 0;
        for (size_t ai = 0; ai < added_tokens_.size(); ++ai) {
            const auto& at = added_tokens_[ai];
            size_t f = sv.find(at.content, pos);
            if (f != std::string_view::npos) {
                if (best_pos == std::string_view::npos || f < best_pos ||
                    (f == best_pos && at.content.size() > added_tokens_[best_idx].content.size())) {
                    best_pos = f;
                    best_idx = ai;
                }
            }
        }
        if (best_pos == std::string_view::npos) {
            pretokenize_and_encode(sv.substr(pos), out);
            break;
        }
        if (best_pos > pos) {
            pretokenize_and_encode(sv.substr(pos, best_pos - pos), out);
        }
        out.push_back(added_tokens_[best_idx].id);
        pos = best_pos + added_tokens_[best_idx].content.size();
    }
    return out;
}

std::vector<int32_t> ByteLevelBpeTokenizer::encode_with_specials(std::string_view text, int max_len, bool head_tail) const {
    auto body = encode_raw(text);
    int max_body = std::max(0, max_len - 2);
    if (static_cast<int>(body.size()) > max_body) {
        if (head_tail && max_body >= 64) {
            int head_n = max_body - 62;
            int tail_n = 62;
            std::vector<int32_t> clipped;
            clipped.reserve(static_cast<size_t>(max_body));
            clipped.insert(clipped.end(), body.begin(), body.begin() + head_n);
            clipped.insert(clipped.end(), body.end() - tail_n, body.end());
            body.swap(clipped);
        } else {
            body.resize(static_cast<size_t>(max_body));
        }
    }
    std::vector<int32_t> ids;
    ids.reserve(body.size() + 2);
    ids.push_back(cls_id_);
    ids.insert(ids.end(), body.begin(), body.end());
    ids.push_back(sep_id_);
    return ids;
}

} // namespace bayan
