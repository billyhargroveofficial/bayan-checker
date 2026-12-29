#pragma once

#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace bayan {

constexpr uint32_t DTYPE_FP32 = 0;
constexpr uint32_t DTYPE_FP16 = 1;
constexpr uint32_t DTYPE_Q8_0 = 2;

constexpr uint32_t BYAN_FLAG_NEWS_GATE_V1    = 1u << 0;
constexpr uint32_t BYAN_FLAG_NEWS_TEMP_BAKED = 1u << 3;

#pragma pack(push, 1)
struct ByanHeader {
    char magic[8];
    uint32_t version;
    uint32_t num_tensors;
    uint64_t tok_offset;
    uint64_t tok_size;
    uint64_t dir_offset;
    uint64_t data_offset;
    float tau_bayan;
    uint32_t text_vocab_size;
    uint32_t text_d;
    uint32_t text_layers;
    uint32_t text_heads;
    uint32_t text_inter;
    uint32_t text_local_win;
    float text_global_theta;
    float text_local_theta;
    float text_norm_eps;
    uint32_t vis_d;
    uint32_t vis_layers;
    uint32_t vis_heads;
    uint32_t vis_ff;
    uint32_t vis_patches;
    float vis_norm_eps;
    // Bytes 112..127 (previously zeroed reserved[16] — 100% v1/v2 backward-compatible!)
    float tau_news;          // 112..115
    float tau_news_floor;    // 116..119
    uint32_t feature_flags;  // 120..123
    uint8_t news_head_ver;   // 124
    uint8_t news_meta_dim;   // 125
    uint8_t news_aux_classes;// 126
    uint8_t reserved_pad;    // 127
};

struct ByanTensorDesc {
    char name[32];
    uint32_t dtype;
    uint32_t ndim;
    uint32_t d0;
    uint32_t d1;
    uint64_t offset;
    uint64_t nbytes;
};
#pragma pack(pop)

static_assert(sizeof(ByanHeader) == 128, "ByanHeader must be 128 bytes");
static_assert(sizeof(ByanTensorDesc) == 64, "ByanTensorDesc must be 64 bytes");

struct TensorView {
    uint32_t dtype = DTYPE_FP32;
    uint32_t ndim = 0;
    uint32_t d0 = 0;
    uint32_t d1 = 0;
    const uint8_t* data = nullptr;
    uint64_t nbytes = 0;

    const float* f32() const { return reinterpret_cast<const float*>(data); }
    const uint16_t* f16() const { return reinterpret_cast<const uint16_t*>(data); }

    // For DTYPE_Q8_0: scales_f16 [d0, d1/32] aligned to 64B, followed by int8_t quants [d0, d1]
    const uint16_t* q8_scales() const { return reinterpret_cast<const uint16_t*>(data); }
    const int8_t* q8_quants() const {
        size_t s_bytes = static_cast<size_t>(d0) * (d1 / 32) * sizeof(uint16_t);
        size_t aligned = (s_bytes + 63) & ~size_t(63);
        return reinterpret_cast<const int8_t*>(data + aligned);
    }
};

class ByanFile {
public:
    ByanFile() = default;
    ~ByanFile() { close_file(); }
    ByanFile(const ByanFile&) = delete;
    ByanFile& operator=(const ByanFile&) = delete;

    bool open(const std::string& path) {
        close_file();
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) return false;
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(ByanHeader))) {
            close_file();
            return false;
        }
        size_ = static_cast<size_t>(st.st_size);
        void* p = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (p == MAP_FAILED) {
            close_file();
            return false;
        }
        base_ = static_cast<const uint8_t*>(p);
        std::memcpy(&hdr_, base_, sizeof(ByanHeader));
        if (std::memcmp(hdr_.magic, "BYAN0001", 8) != 0 || hdr_.version != 1) {
            close_file();
            return false;
        }
        const auto* dirs = reinterpret_cast<const ByanTensorDesc*>(base_ + hdr_.dir_offset);
        for (uint32_t i = 0; i < hdr_.num_tensors; ++i) {
            const auto& td = dirs[i];
            size_t nlen = ::strnlen(td.name, sizeof(td.name));
            std::string nm(td.name, nlen);
            TensorView tv;
            tv.dtype = td.dtype;
            tv.ndim = td.ndim;
            tv.d0 = td.d0;
            tv.d1 = td.d1;
            tv.data = base_ + td.offset;
            tv.nbytes = td.nbytes;
            tensors_.emplace(std::move(nm), tv);
        }

        // Selective madvise: keep t.tok_emb (~37 MiB) strictly demand-paged (MADV_RANDOM),
        // while warming only non-tok_emb tensors (or letting pre-packing drop raw Q8 pages).
        auto it_tok = tensors_.find("t.tok_emb");
        if (it_tok != tensors_.end()) {
            advise_inner_pages(it_tok->second.data, it_tok->second.nbytes, MADV_RANDOM);
        }
        return true;
    }

    // Drop clean file-backed pages for a tensor after pre-packing into PackedQ8Weight,
    // keeping total RSS within the 48 MiB budget on nabu (still safe for scalar fallback via page fault).
    void advise_dontneed(const TensorView& tv) const {
        if (!base_ || !tv.data || tv.nbytes == 0) return;
        advise_inner_pages(tv.data, tv.nbytes, MADV_DONTNEED);
    }

    void close_file() {
        if (base_) {
            ::munmap(const_cast<uint8_t*>(base_), size_);
            base_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        size_ = 0;
        tensors_.clear();
    }

    const ByanHeader& header() const { return hdr_; }
    size_t file_size() const { return size_; }
    const uint8_t* tok_data() const { return base_ + hdr_.tok_offset; }
    size_t tok_size() const { return static_cast<size_t>(hdr_.tok_size); }

    const TensorView& get(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) {
            throw std::runtime_error("Missing tensor in .byan: " + name);
        }
        return it->second;
    }

    bool has(const std::string& name) const { return tensors_.find(name) != tensors_.end(); }

private:
    static void advise_inner_pages(const uint8_t* ptr, uint64_t nbytes, int advice) {
        long ps = ::sysconf(_SC_PAGESIZE);
        if (ps <= 0) ps = 4096;
        uintptr_t page = static_cast<uintptr_t>(ps);
        uintptr_t start = reinterpret_cast<uintptr_t>(ptr);
        uintptr_t end = start + static_cast<uintptr_t>(nbytes);
        uintptr_t aligned_start = (start + page - 1) & ~(page - 1);
        uintptr_t aligned_end = end & ~(page - 1);
        if (aligned_end > aligned_start) {
            ::madvise(reinterpret_cast<void*>(aligned_start), aligned_end - aligned_start, advice);
        }
    }

    int fd_ = -1;
    const uint8_t* base_ = nullptr;
    size_t size_ = 0;
    ByanHeader hdr_{};
    std::unordered_map<std::string, TensorView> tensors_;
};

} // namespace bayan
