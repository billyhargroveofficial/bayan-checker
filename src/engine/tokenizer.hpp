#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace bayan {

// Exact Hugging Face ByteLevel BPE Tokenizer for deepvk/USER2-small (50,368 vocab).
// Supports:
//  - NFC normalization (essential for Cyrillic й/ё combining sequences)
//  - Exact added_tokens splitting (multi-space runs + special tokens)
//  - GPT-2 ByteLevel regex pre-tokenization (Unicode Letter/Number/Punct/Whitespace)
//  - Rank-ordered BPE merges
//  - Head(192) + Tail(62) truncation (max 256 tokens incl. [CLS] and [SEP])
class ByteLevelBpeTokenizer {
public:
    bool load_from_memory(const uint8_t* data, size_t size);

    std::vector<int32_t> encode_raw(std::string_view text) const;
    std::vector<int32_t> encode_with_specials(std::string_view text, int max_len = 256, bool head_tail = true) const;

    int32_t cls_id() const { return cls_id_; }
    int32_t sep_id() const { return sep_id_; }
    int32_t pad_id() const { return pad_id_; }
    int32_t unk_id() const { return unk_id_; }
    uint32_t vocab_size() const { return vocab_size_; }

private:
    struct AddedToken {
        int32_t id = 0;
        bool special = false;
        std::string content;
    };

    void init_byte_encoder();
    void encode_piece_bpe(std::string_view piece, std::vector<int32_t>& out) const;
    void pretokenize_and_encode(std::string_view segment, std::vector<int32_t>& out) const;

    uint32_t vocab_size_ = 0;
    int32_t cls_id_ = 50281;
    int32_t sep_id_ = 50282;
    int32_t pad_id_ = 50283;
    int32_t unk_id_ = 50280;

    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    // Key: (uint64_t(id_a) << 32) | uint64_t(id_b) -> (rank, merged_id)
    std::unordered_map<uint64_t, std::pair<uint32_t, int32_t>> merges_;
    std::vector<AddedToken> added_tokens_; // Sorted longest-first for greedy matching
    std::string byte_to_utf8_[256];
    int32_t byte_to_id_[256]{};
};

} // namespace bayan
