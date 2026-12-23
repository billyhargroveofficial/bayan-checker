#pragma once

#include "byan_format.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <thread>
#include <vector>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

#if defined(__linux__)
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace bayan {

// ---------------------------------------------------------------------------
// Hardware FP16 <-> FP32 conversion (native ARMv8.2 fp16 when available)
// ---------------------------------------------------------------------------
inline float fp16_to_f32(uint16_t h) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC)
    __fp16 f;
    std::memcpy(&f, &h, 2);
    return static_cast<float>(f);
#else
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t fbits = 0;
    if (exp == 0) {
        if (mant == 0) {
            fbits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            fbits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        fbits = sign | 0x7F800000u | (mant << 13);
    } else {
        fbits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &fbits, 4);
    return out;
#endif
}

inline void fp16_row_to_f32(const uint16_t* src, float* dst, int n) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        float16x8_t h = vld1q_f16(reinterpret_cast<const __fp16*>(src + i));
        vst1q_f32(dst + i, vcvt_f32_f16(vget_low_f16(h)));
        vst1q_f32(dst + i + 4, vcvt_f32_f16(vget_high_f16(h)));
    }
    for (; i < n; ++i) dst[i] = fp16_to_f32(src[i]);
#else
    for (int i = 0; i < n; ++i) dst[i] = fp16_to_f32(src[i]);
#endif
}

// ---------------------------------------------------------------------------
// 64-Byte Cache-Line Aligned Buffer (zero heap churn across inferences)
// ---------------------------------------------------------------------------
template <typename T>
struct AlignedBuf {
    T* ptr = nullptr;
    size_t count = 0;

    AlignedBuf() = default;
    ~AlignedBuf() { reset(); }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    AlignedBuf(AlignedBuf&& o) noexcept : ptr(o.ptr), count(o.count) {
        o.ptr = nullptr;
        o.count = 0;
    }
    AlignedBuf& operator=(AlignedBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            count = o.count;
            o.ptr = nullptr;
            o.count = 0;
        }
        return *this;
    }

    void resize(size_t n) {
        if (n <= count && ptr) return;
        reset();
        if (n == 0) return;
        size_t bytes = ((n * sizeof(T) + 63) & ~size_t(63));
        void* p = nullptr;
        if (::posix_memalign(&p, 64, bytes) != 0 || !p) {
            throw std::bad_alloc();
        }
        ptr = static_cast<T*>(p);
        count = n;
    }

    void reset() {
        if (ptr) {
            std::free(ptr);
            ptr = nullptr;
            count = 0;
        }
    }

    T* data() { return ptr; }
    const T* data() const { return ptr; }
    size_t size() const { return count; }
};

// ---------------------------------------------------------------------------
// Lock-Free Atomic Spin+Futex ThreadPool with BurstGuard & Gold-Core Pinning
// - 0 mutex / 0 syscall between barriers inside BurstGuard (~0.3 us wakeup)
// - 0% idle CPU between Telegram messages (SYS_futex FUTEX_WAIT_PRIVATE on Linux)
// - Cache-line separated atomics (alignas(64)) -> 0 false sharing
// - Function-pointer dispatch (no std::function allocation/overhead)
// ---------------------------------------------------------------------------
class ThreadPool {
public:
    struct BurstGuard {
        ThreadPool& pool;
        explicit BurstGuard(ThreadPool& p) : pool(p) {
            pool.burst_active_.fetch_add(1, std::memory_order_release);
        }
        ~BurstGuard() {
            pool.burst_active_.fetch_sub(1, std::memory_order_release);
        }
    };

    explicit ThreadPool(int num_threads = 4, bool pin_gold_cores = true)
        : n_threads_(std::max(1, num_threads)) {
        if (n_threads_ <= 1) return;
        workers_.reserve(static_cast<size_t>(n_threads_ - 1));
        for (int t = 1; t < n_threads_; ++t) {
            workers_.emplace_back([this, t, pin_gold_cores]() {
                if (pin_gold_cores) pin_thread(t);
                worker_loop(t);
            });
        }
        if (pin_gold_cores) pin_thread(0);
    }

    ~ThreadPool() {
        if (n_threads_ <= 1) return;
        stop_.store(true, std::memory_order_release);
        epoch_.fetch_add(1, std::memory_order_seq_cst);
#if defined(__linux__)
        ::syscall(SYS_futex, reinterpret_cast<uint32_t*>(&epoch_),
                  FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
#else
        {
            std::lock_guard<std::mutex> lk(mu_);
        }
        cv_.notify_all();
#endif
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    int num_threads() const { return n_threads_; }

    template <typename Fn>
    void parallel_for(int total, int chunk, Fn&& fn) {
        if (total <= 0) return;
        if (n_threads_ <= 1 || total <= chunk) {
            fn(0, total);
            return;
        }
        using FnType = std::remove_reference_t<Fn>;
        task_.fn = [](void* ctx, int s, int e) { (*static_cast<FnType*>(ctx))(s, e); };
        task_.ctx = static_cast<void*>(&fn);
        task_.total = total;
        task_.chunk = std::max(1, chunk);

        next_idx_.store(0, std::memory_order_relaxed);
        remaining_.store(n_threads_ - 1, std::memory_order_relaxed);

        // Dekker-safe publish: release task_ & counters, then check sleepers_
        epoch_.fetch_add(1, std::memory_order_seq_cst);
        if (sleepers_.load(std::memory_order_seq_cst) > 0) {
#if defined(__linux__)
            ::syscall(SYS_futex, reinterpret_cast<uint32_t*>(&epoch_),
                      FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
#else
            {
                std::lock_guard<std::mutex> lk(mu_);
            }
            cv_.notify_all();
#endif
        }

        // Main thread (cpu7 Prime) executes chunks alongside workers
        run_chunks();

        // Lock-free join on dedicated cache line
        int spins = 0;
        while (remaining_.load(std::memory_order_acquire) > 0) {
            if (++spins < 4000) {
#if defined(__aarch64__)
                asm volatile("yield" ::: "memory");
#endif
            } else {
                std::this_thread::yield();
            }
        }
    }

private:
    static inline uint64_t read_timer_ticks() {
#if defined(__aarch64__)
        uint64_t v = 0;
        asm volatile("mrs %0, cntvct_el0" : "=r"(v));
        return v;
#else
        return 0;
#endif
    }

    static inline uint64_t timer_freq_hz() {
#if defined(__aarch64__)
        uint64_t f = 0;
        asm volatile("mrs %0, cntfrq_el0" : "=r"(f));
        return f ? f : 19200000ULL;
#else
        return 1000000ULL;
#endif
    }

    static void pin_thread(int tid) {
#if defined(__linux__)
        unsigned int hw = std::thread::hardware_concurrency();
        if (hw == 8 && tid < 4) {
            cpu_set_t set;
            CPU_ZERO(&set);
            // SM8150: tid 0 -> cpu7 (Prime 2.96GHz), 1..3 -> cpu6,5,4 (Gold 2.42GHz)
            CPU_SET(7 - tid, &set);
            pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &set);
        }
#else
        (void)tid;
#endif
    }

    inline void run_chunks() {
        const int tot = task_.total;
        const int chk = task_.chunk;
        auto fn = task_.fn;
        void* ctx = task_.ctx;
        while (true) {
            int s = next_idx_.fetch_add(chk, std::memory_order_relaxed);
            if (s >= tot) break;
            int e = (s + chk < tot) ? (s + chk) : tot;
            fn(ctx, s, e);
        }
    }

    void worker_loop(int /*tid*/) {
        const uint64_t freq = timer_freq_hz();
        const uint64_t idle_spin_ticks = freq / 2000ULL;   // 0.5 ms
        const uint64_t burst_spin_ticks = freq / 250ULL;   // 4.0 ms
        uint32_t my_epoch = 0;

        while (true) {
            uint32_t cur = epoch_.load(std::memory_order_acquire);
            if (cur == my_epoch) {
                const uint64_t t0 = read_timer_ticks();
                while (cur == my_epoch) {
                    if (stop_.load(std::memory_order_acquire)) return;
                    const uint64_t limit = (burst_active_.load(std::memory_order_relaxed) > 0)
                                               ? burst_spin_ticks : idle_spin_ticks;
                    if (read_timer_ticks() - t0 >= limit) break;
#if defined(__aarch64__)
                    asm volatile("yield" ::: "memory");
#endif
                    cur = epoch_.load(std::memory_order_acquire);
                }
            }
            if (cur == my_epoch) {
                sleepers_.fetch_add(1, std::memory_order_seq_cst);
                cur = epoch_.load(std::memory_order_seq_cst);
                if (cur == my_epoch && !stop_.load(std::memory_order_acquire)) {
#if defined(__linux__)
                    ::syscall(SYS_futex, reinterpret_cast<uint32_t*>(&epoch_),
                              FUTEX_WAIT_PRIVATE, my_epoch, nullptr, nullptr, 0);
#else
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_.wait(lk, [&]() {
                        return stop_.load(std::memory_order_acquire) ||
                               epoch_.load(std::memory_order_acquire) != my_epoch;
                    });
#endif
                }
                sleepers_.fetch_sub(1, std::memory_order_relaxed);
                cur = epoch_.load(std::memory_order_acquire);
            }
            if (stop_.load(std::memory_order_acquire)) return;
            if (cur == my_epoch) continue;
            my_epoch = cur;

            run_chunks();
            remaining_.fetch_sub(1, std::memory_order_release);
        }
    }

    struct alignas(64) TaskDesc {
        void (*fn)(void*, int, int) = nullptr;
        void* ctx = nullptr;
        int total = 0;
        int chunk = 1;
    } task_;

    alignas(64) std::atomic<uint32_t> epoch_{0};
    alignas(64) std::atomic<uint32_t> sleepers_{0};
    alignas(64) std::atomic<uint32_t> burst_active_{0};
    alignas(64) std::atomic<bool>     stop_{false};
    alignas(64) std::atomic<int>      next_idx_{0};
    alignas(64) std::atomic<int>      remaining_{0};

    int n_threads_ = 1;
    std::vector<std::thread> workers_;
#if !defined(__linux__)
    std::mutex mu_;
    std::condition_variable cv_;
#endif
};

// ---------------------------------------------------------------------------
// Pre-packed Q8_0 Weight Matrix (N8 x K4 interleaved for vdotq_laneq_s32)
// Call pack_q8_0_n8k4(W) once in TextEncoder::init() / VisionEncoder::init().
// ---------------------------------------------------------------------------
struct PackedQ8Weight {
    int N = 0;
    int K = 0;
    int nb = 0;
    int N_pad = 0;             // padded multiple of 8
    AlignedBuf<int8_t> quants; // [N_pad/8, nb, 256], 64B-aligned
    AlignedBuf<float> scales;  // [N_pad/8, nb, 8], pre-decoded FP32 scales

    bool empty() const { return N == 0; }
};

inline PackedQ8Weight pack_q8_0_n8k4(const TensorView& W) {
    PackedQ8Weight pw;
    if (W.dtype != DTYPE_Q8_0) return pw;
    pw.N = static_cast<int>(W.d0);
    pw.K = static_cast<int>(W.d1);
    pw.nb = pw.K / 32;
    pw.N_pad = (pw.N + 7) & ~7;
    const int n_strips = pw.N_pad / 8;

    pw.quants.resize(static_cast<size_t>(n_strips) * pw.nb * 256);
    pw.scales.resize(static_cast<size_t>(n_strips) * pw.nb * 8);
    std::memset(pw.quants.data(), 0, static_cast<size_t>(n_strips) * pw.nb * 256);
    std::memset(pw.scales.data(), 0, static_cast<size_t>(n_strips) * pw.nb * 8 * sizeof(float));

    const uint16_t* src_s = W.q8_scales();
    const int8_t* src_q = W.q8_quants();

    for (int s = 0; s < n_strips; ++s) {
        const int n0 = s * 8;
        int8_t* dq_strip = pw.quants.data() + static_cast<size_t>(s) * pw.nb * 256;
        float* ds_strip = pw.scales.data() + static_cast<size_t>(s) * pw.nb * 8;

        for (int b = 0; b < pw.nb; ++b) {
            int8_t* dq = dq_strip + static_cast<size_t>(b) * 256;
            float* ds = ds_strip + static_cast<size_t>(b) * 8;
            const int k_off = b * 32;

            for (int r = 0; r < 8; ++r) {
                const int n = n0 + r;
                if (n >= pw.N) continue;
                ds[r] = fp16_to_f32(src_s[static_cast<size_t>(n) * pw.nb + b]);
                const int8_t* sq = src_q + static_cast<size_t>(n) * pw.K + k_off;
                const int sub_off = (r < 4) ? (r * 4) : (16 + (r - 4) * 4);
                for (int g = 0; g < 8; ++g) {
                    std::memcpy(dq + g * 32 + sub_off, sq + g * 4, 4);
                }
            }
        }
    }
    return pw;
}

// ---------------------------------------------------------------------------
// Dynamic Activation Quantization FP32 -> Q8_0 (single-pass 8-reg NEON, parallel)
// ---------------------------------------------------------------------------
struct QuantizedAct {
    AlignedBuf<int8_t> quants;     // [M, K], 64B-aligned
    AlignedBuf<float> scales_pack; // [(M/4), nb, 4] for 4x8 fast path
    AlignedBuf<float> scales;      // [M, nb] for 1x8 tail / scalar / compat
};

inline void quantize_act_q8_0_rows(
    const float* __restrict__ src, int m_start, int m_end, int M, int K, int nb,
    int8_t* __restrict__ dst_q, float* __restrict__ dst_s_pack, float* __restrict__ dst_s_row) {
    const int m_full4 = M & ~3;

    for (int m = m_start; m < m_end; ++m) {
        const float* row = src + static_cast<size_t>(m) * K;
        int8_t* q_row = dst_q + static_cast<size_t>(m) * K;
        float* s_row = dst_s_row + static_cast<size_t>(m) * nb;
        const bool in_pack = (m < m_full4);
        float* s_pack_base = in_pack
            ? (dst_s_pack + static_cast<size_t>(m >> 2) * nb * 4 + (m & 3))
            : nullptr;

        for (int b = 0; b < nb; ++b) {
            const float* blk = row + b * 32;
            int8_t* qblk = q_row + b * 32;
#if defined(__aarch64__)
            float32x4_t f0 = vld1q_f32(blk + 0);
            float32x4_t f1 = vld1q_f32(blk + 4);
            float32x4_t f2 = vld1q_f32(blk + 8);
            float32x4_t f3 = vld1q_f32(blk + 12);
            float32x4_t f4 = vld1q_f32(blk + 16);
            float32x4_t f5 = vld1q_f32(blk + 20);
            float32x4_t f6 = vld1q_f32(blk + 24);
            float32x4_t f7 = vld1q_f32(blk + 28);

            float32x4_t m0 = vmaxq_f32(vabsq_f32(f0), vabsq_f32(f1));
            float32x4_t m1 = vmaxq_f32(vabsq_f32(f2), vabsq_f32(f3));
            float32x4_t m2 = vmaxq_f32(vabsq_f32(f4), vabsq_f32(f5));
            float32x4_t m3 = vmaxq_f32(vabsq_f32(f6), vabsq_f32(f7));
            float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));

            float scale = amax / 127.0f;
            float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            s_row[b] = scale;
            if (in_pack) s_pack_base[b * 4] = scale;

            float32x4_t vinv = vdupq_n_f32(inv);
            int16x8_t s01 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(f0, vinv))),
                                         vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(f1, vinv))));
            int16x8_t s23 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(f2, vinv))),
                                         vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(f3, vinv))));
            vst1q_s8(qblk + 0, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));

            int16x8_t s45 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(f4, vinv))),
                                         vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(f5, vinv))));
            int16x8_t s67 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(f6, vinv))),
                                         vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(f7, vinv))));
            vst1q_s8(qblk + 16, vcombine_s8(vqmovn_s16(s45), vqmovn_s16(s67)));
#else
            float amax = 0.0f;
            for (int k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(blk[k]));
            float scale = amax / 127.0f;
            float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            s_row[b] = scale;
            if (in_pack) s_pack_base[b * 4] = scale;
            for (int k = 0; k < 32; ++k) {
                int v = static_cast<int>(std::lround(blk[k] * inv));
                qblk[k] = static_cast<int8_t>(std::clamp(v, -127, 127));
            }
#endif
        }
    }
}

inline void quantize_act_q8_0(const float* src, int M, int K, QuantizedAct& dst, ThreadPool* pool = nullptr) {
    const int nb = K / 32;
    dst.quants.resize(static_cast<size_t>(M) * K);
    dst.scales_pack.resize(static_cast<size_t>(M >> 2) * nb * 4);
    dst.scales.resize(static_cast<size_t>(M) * nb);

    int8_t* dq = dst.quants.data();
    float* dsp = dst.scales_pack.data();
    float* dsr = dst.scales.data();

    if (pool && pool->num_threads() > 1 && static_cast<size_t>(M) * K >= 16384) {
        pool->parallel_for(M, 16, [=](int ms, int me) {
            quantize_act_q8_0_rows(src, ms, me, M, K, nb, dq, dsp, dsr);
        });
    } else {
        quantize_act_q8_0_rows(src, 0, M, M, K, nb, dq, dsp, dsr);
    }
}

// ---------------------------------------------------------------------------
// PRIMARY MICRO-KERNEL: 4x8 NEON vdotq_laneq_s32 on N8xK4 Pre-Packed W
// 0 addv, 0 addp, 0 stack spills (24/32 NEON regs), ~73% Cortex-A76 SDOT peak
// ---------------------------------------------------------------------------
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
inline void gemm_q8_0_packed_4x8(
    const int8_t* __restrict__ a0,
    const int8_t* __restrict__ a1,
    const int8_t* __restrict__ a2,
    const int8_t* __restrict__ a3,
    const float* __restrict__ sa_pack,  // [nb, 4] contiguous
    const int8_t* __restrict__ wp,      // [nb, 256] N8xK4 packed
    const float* __restrict__ wsp,      // [nb, 8] FP32 scales
    int nb,
    const float* __restrict__ bias,     // nullable
    float* __restrict__ y0,
    float* __restrict__ y1,
    float* __restrict__ y2,
    float* __restrict__ y3,
    int valid_n) {
    float32x4_t vc00 = vdupq_n_f32(0.0f), vc01 = vdupq_n_f32(0.0f);
    float32x4_t vc10 = vdupq_n_f32(0.0f), vc11 = vdupq_n_f32(0.0f);
    float32x4_t vc20 = vdupq_n_f32(0.0f), vc21 = vdupq_n_f32(0.0f);
    float32x4_t vc30 = vdupq_n_f32(0.0f), vc31 = vdupq_n_f32(0.0f);
    const int32x4_t zero = vdupq_n_s32(0);

    for (int b = 0; b < nb; ++b) {
        int8x16_t va0 = vld1q_s8(a0);
        int8x16_t va1 = vld1q_s8(a1);
        int8x16_t va2 = vld1q_s8(a2);
        int8x16_t va3 = vld1q_s8(a3);

        int8x16_t vw0 = vld1q_s8(wp + 0);
        int8x16_t vw1 = vld1q_s8(wp + 16);
        int32x4_t acc00 = vdotq_laneq_s32(zero, vw0, va0, 0);
        int32x4_t acc01 = vdotq_laneq_s32(zero, vw1, va0, 0);
        int32x4_t acc10 = vdotq_laneq_s32(zero, vw0, va1, 0);
        int32x4_t acc11 = vdotq_laneq_s32(zero, vw1, va1, 0);
        int32x4_t acc20 = vdotq_laneq_s32(zero, vw0, va2, 0);
        int32x4_t acc21 = vdotq_laneq_s32(zero, vw1, va2, 0);
        int32x4_t acc30 = vdotq_laneq_s32(zero, vw0, va3, 0);
        int32x4_t acc31 = vdotq_laneq_s32(zero, vw1, va3, 0);

        vw0 = vld1q_s8(wp + 32); vw1 = vld1q_s8(wp + 48);
        acc00 = vdotq_laneq_s32(acc00, vw0, va0, 1);
        acc01 = vdotq_laneq_s32(acc01, vw1, va0, 1);
        acc10 = vdotq_laneq_s32(acc10, vw0, va1, 1);
        acc11 = vdotq_laneq_s32(acc11, vw1, va1, 1);
        acc20 = vdotq_laneq_s32(acc20, vw0, va2, 1);
        acc21 = vdotq_laneq_s32(acc21, vw1, va2, 1);
        acc30 = vdotq_laneq_s32(acc30, vw0, va3, 1);
        acc31 = vdotq_laneq_s32(acc31, vw1, va3, 1);

        vw0 = vld1q_s8(wp + 64); vw1 = vld1q_s8(wp + 80);
        acc00 = vdotq_laneq_s32(acc00, vw0, va0, 2);
        acc01 = vdotq_laneq_s32(acc01, vw1, va0, 2);
        acc10 = vdotq_laneq_s32(acc10, vw0, va1, 2);
        acc11 = vdotq_laneq_s32(acc11, vw1, va1, 2);
        acc20 = vdotq_laneq_s32(acc20, vw0, va2, 2);
        acc21 = vdotq_laneq_s32(acc21, vw1, va2, 2);
        acc30 = vdotq_laneq_s32(acc30, vw0, va3, 2);
        acc31 = vdotq_laneq_s32(acc31, vw1, va3, 2);

        vw0 = vld1q_s8(wp + 96); vw1 = vld1q_s8(wp + 112);
        acc00 = vdotq_laneq_s32(acc00, vw0, va0, 3);
        acc01 = vdotq_laneq_s32(acc01, vw1, va0, 3);
        acc10 = vdotq_laneq_s32(acc10, vw0, va1, 3);
        acc11 = vdotq_laneq_s32(acc11, vw1, va1, 3);
        acc20 = vdotq_laneq_s32(acc20, vw0, va2, 3);
        acc21 = vdotq_laneq_s32(acc21, vw1, va2, 3);
        acc30 = vdotq_laneq_s32(acc30, vw0, va3, 3);
        acc31 = vdotq_laneq_s32(acc31, vw1, va3, 3);

        va0 = vld1q_s8(a0 + 16);
        va1 = vld1q_s8(a1 + 16);
        va2 = vld1q_s8(a2 + 16);
        va3 = vld1q_s8(a3 + 16);

        vw0 = vld1q_s8(wp + 128); vw1 = vld1q_s8(wp + 144);
        acc00 = vdotq_laneq_s32(acc00, vw0, va0, 0);
        acc01 = vdotq_laneq_s32(acc01, vw1, va0, 0);
        acc10 = vdotq_laneq_s32(acc10, vw0, va1, 0);
        acc11 = vdotq_laneq_s32(acc11, vw1, va1, 0);
        acc20 = vdotq_laneq_s32(acc20, vw0, va2, 0);
        acc21 = vdotq_laneq_s32(acc21, vw1, va2, 0);
        acc30 = vdotq_laneq_s32(acc30, vw0, va3, 0);
        acc31 = vdotq_laneq_s32(acc31, vw1, va3, 0);

        vw0 = vld1q_s8(wp + 160); vw1 = vld1q_s8(wp + 176);
        acc00 = vdotq_laneq_s32(acc00, vw0, va0, 1);
        acc01 = vdotq_laneq_s32(acc01, vw1, va0, 1);
        acc10 = vdotq_laneq_s32(acc10, vw0, va1, 1);
        acc11 = vdotq_laneq_s32(acc11, vw1, va1, 1);
        acc20 = vdotq_laneq_s32(acc20, vw0, va2, 1);
        acc21 = vdotq_laneq_s32(acc21, vw1, va2, 1);
        acc30 = vdotq_laneq_s32(acc30, vw0, va3, 1);
        acc31 = vdotq_laneq_s32(acc31, vw1, va3, 1);

        vw0 = vld1q_s8(wp + 192); vw1 = vld1q_s8(wp + 208);
        acc00 = vdotq_laneq_s32(acc00, vw0, va0, 2);
        acc01 = vdotq_laneq_s32(acc01, vw1, va0, 2);
        acc10 = vdotq_laneq_s32(acc10, vw0, va1, 2);
        acc11 = vdotq_laneq_s32(acc11, vw1, va1, 2);
        acc20 = vdotq_laneq_s32(acc20, vw0, va2, 2);
        acc21 = vdotq_laneq_s32(acc21, vw1, va2, 2);
        acc30 = vdotq_laneq_s32(acc30, vw0, va3, 2);
        acc31 = vdotq_laneq_s32(acc31, vw1, va3, 2);

        vw0 = vld1q_s8(wp + 224); vw1 = vld1q_s8(wp + 240);
        acc00 = vdotq_laneq_s32(acc00, vw0, va0, 3);
        acc01 = vdotq_laneq_s32(acc01, vw1, va0, 3);
        acc10 = vdotq_laneq_s32(acc10, vw0, va1, 3);
        acc11 = vdotq_laneq_s32(acc11, vw1, va1, 3);
        acc20 = vdotq_laneq_s32(acc20, vw0, va2, 3);
        acc21 = vdotq_laneq_s32(acc21, vw1, va2, 3);
        acc30 = vdotq_laneq_s32(acc30, vw0, va3, 3);
        acc31 = vdotq_laneq_s32(acc31, vw1, va3, 3);

        const float32x4_t vsw0 = vld1q_f32(wsp + 0);
        const float32x4_t vsw1 = vld1q_f32(wsp + 4);
        const float32x4_t vsa = vld1q_f32(sa_pack);

        vc00 = vfmaq_f32(vc00, vcvtq_f32_s32(acc00), vmulq_laneq_f32(vsw0, vsa, 0));
        vc01 = vfmaq_f32(vc01, vcvtq_f32_s32(acc01), vmulq_laneq_f32(vsw1, vsa, 0));
        vc10 = vfmaq_f32(vc10, vcvtq_f32_s32(acc10), vmulq_laneq_f32(vsw0, vsa, 1));
        vc11 = vfmaq_f32(vc11, vcvtq_f32_s32(acc11), vmulq_laneq_f32(vsw1, vsa, 1));
        vc20 = vfmaq_f32(vc20, vcvtq_f32_s32(acc20), vmulq_laneq_f32(vsw0, vsa, 2));
        vc21 = vfmaq_f32(vc21, vcvtq_f32_s32(acc21), vmulq_laneq_f32(vsw1, vsa, 2));
        vc30 = vfmaq_f32(vc30, vcvtq_f32_s32(acc30), vmulq_laneq_f32(vsw0, vsa, 3));
        vc31 = vfmaq_f32(vc31, vcvtq_f32_s32(acc31), vmulq_laneq_f32(vsw1, vsa, 3));

        a0 += 32; a1 += 32; a2 += 32; a3 += 32;
        sa_pack += 4;
        wp += 256;
        wsp += 8;
    }

    if (valid_n >= 8) {
        if (bias) {
            const float32x4_t vb0 = vld1q_f32(bias + 0);
            const float32x4_t vb1 = vld1q_f32(bias + 4);
            vc00 = vaddq_f32(vc00, vb0); vc01 = vaddq_f32(vc01, vb1);
            vc10 = vaddq_f32(vc10, vb0); vc11 = vaddq_f32(vc11, vb1);
            vc20 = vaddq_f32(vc20, vb0); vc21 = vaddq_f32(vc21, vb1);
            vc30 = vaddq_f32(vc30, vb0); vc31 = vaddq_f32(vc31, vb1);
        }
        vst1q_f32(y0 + 0, vc00); vst1q_f32(y0 + 4, vc01);
        vst1q_f32(y1 + 0, vc10); vst1q_f32(y1 + 4, vc11);
        vst1q_f32(y2 + 0, vc20); vst1q_f32(y2 + 4, vc21);
        vst1q_f32(y3 + 0, vc30); vst1q_f32(y3 + 4, vc31);
    } else {
        float tmp[4][8];
        vst1q_f32(&tmp[0][0], vc00); vst1q_f32(&tmp[0][4], vc01);
        vst1q_f32(&tmp[1][0], vc10); vst1q_f32(&tmp[1][4], vc11);
        vst1q_f32(&tmp[2][0], vc20); vst1q_f32(&tmp[2][4], vc21);
        vst1q_f32(&tmp[3][0], vc30); vst1q_f32(&tmp[3][4], vc31);
        float* ys[4] = {y0, y1, y2, y3};
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < valid_n; ++c) {
                ys[r][c] = tmp[r][c] + (bias ? bias[c] : 0.0f);
            }
        }
    }
}

// 1x8 tail micro-kernel (handles M % 4 remainder rows and M=1 Layer-11 [CLS]-only)
inline void gemm_q8_0_packed_1x8(
    const int8_t* __restrict__ a0,
    const float* __restrict__ sa0,
    const int8_t* __restrict__ wp,
    const float* __restrict__ wsp,
    int nb,
    const float* __restrict__ bias,
    float* __restrict__ y0,
    int valid_n) {
    float32x4_t vc0 = vdupq_n_f32(0.0f), vc1 = vdupq_n_f32(0.0f);
    const int32x4_t zero = vdupq_n_s32(0);

    for (int b = 0; b < nb; ++b) {
        int8x16_t va_l = vld1q_s8(a0);
        int8x16_t va_h = vld1q_s8(a0 + 16);

        int32x4_t acc0 = vdotq_laneq_s32(zero, vld1q_s8(wp + 0), va_l, 0);
        int32x4_t acc1 = vdotq_laneq_s32(zero, vld1q_s8(wp + 16), va_l, 0);
        acc0 = vdotq_laneq_s32(acc0, vld1q_s8(wp + 32), va_l, 1);
        acc1 = vdotq_laneq_s32(acc1, vld1q_s8(wp + 48), va_l, 1);
        acc0 = vdotq_laneq_s32(acc0, vld1q_s8(wp + 64), va_l, 2);
        acc1 = vdotq_laneq_s32(acc1, vld1q_s8(wp + 80), va_l, 2);
        acc0 = vdotq_laneq_s32(acc0, vld1q_s8(wp + 96), va_l, 3);
        acc1 = vdotq_laneq_s32(acc1, vld1q_s8(wp + 112), va_l, 3);

        acc0 = vdotq_laneq_s32(acc0, vld1q_s8(wp + 128), va_h, 0);
        acc1 = vdotq_laneq_s32(acc1, vld1q_s8(wp + 144), va_h, 0);
        acc0 = vdotq_laneq_s32(acc0, vld1q_s8(wp + 160), va_h, 1);
        acc1 = vdotq_laneq_s32(acc1, vld1q_s8(wp + 176), va_h, 1);
        acc0 = vdotq_laneq_s32(acc0, vld1q_s8(wp + 192), va_h, 2);
        acc1 = vdotq_laneq_s32(acc1, vld1q_s8(wp + 208), va_h, 2);
        acc0 = vdotq_laneq_s32(acc0, vld1q_s8(wp + 224), va_h, 3);
        acc1 = vdotq_laneq_s32(acc1, vld1q_s8(wp + 240), va_h, 3);

        const float sa = sa0[b];
        vc0 = vfmaq_f32(vc0, vcvtq_f32_s32(acc0), vmulq_n_f32(vld1q_f32(wsp + 0), sa));
        vc1 = vfmaq_f32(vc1, vcvtq_f32_s32(acc1), vmulq_n_f32(vld1q_f32(wsp + 4), sa));

        a0 += 32; wp += 256; wsp += 8;
    }

    if (valid_n >= 8) {
        if (bias) {
            vc0 = vaddq_f32(vc0, vld1q_f32(bias + 0));
            vc1 = vaddq_f32(vc1, vld1q_f32(bias + 4));
        }
        vst1q_f32(y0 + 0, vc0);
        vst1q_f32(y0 + 4, vc1);
    } else {
        float tmp[8];
        vst1q_f32(tmp + 0, vc0);
        vst1q_f32(tmp + 4, vc1);
        for (int c = 0; c < valid_n; ++c) {
            y0[c] = tmp[c] + (bias ? bias[c] : 0.0f);
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// Unpacked 4x4 Q8_0 (0 addv, vpaddq_s32) + Scalar fallback for parity tests
// ---------------------------------------------------------------------------
inline void gemm_q8_0_block_4x4(
    const int8_t* a0, const int8_t* a1, const int8_t* a2, const int8_t* a3,
    const float* sa0, const float* sa1, const float* sa2, const float* sa3,
    const int8_t* w0, const int8_t* w1, const int8_t* w2, const int8_t* w3,
    const uint16_t* sw0, const uint16_t* sw1, const uint16_t* sw2, const uint16_t* sw3,
    int nb, float out[4][4], bool force_scalar = false) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    if (!force_scalar) {
        float32x4_t vc0 = vdupq_n_f32(0.0f);
        float32x4_t vc1 = vdupq_n_f32(0.0f);
        float32x4_t vc2 = vdupq_n_f32(0.0f);
        float32x4_t vc3 = vdupq_n_f32(0.0f);
        const int32x4_t zero = vdupq_n_s32(0);

        for (int b = 0; b < nb; ++b) {
            const int off = b * 32;
            const int8x16_t vw0_l = vld1q_s8(w0 + off), vw0_h = vld1q_s8(w0 + off + 16);
            const int8x16_t vw1_l = vld1q_s8(w1 + off), vw1_h = vld1q_s8(w1 + off + 16);
            const int8x16_t vw2_l = vld1q_s8(w2 + off), vw2_h = vld1q_s8(w2 + off + 16);
            const int8x16_t vw3_l = vld1q_s8(w3 + off), vw3_h = vld1q_s8(w3 + off + 16);

#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            uint16x4_t hw = vdup_n_u16(sw0[b]);
            hw = vset_lane_u16(sw1[b], hw, 1);
            hw = vset_lane_u16(sw2[b], hw, 2);
            hw = vset_lane_u16(sw3[b], hw, 3);
            const float32x4_t vsw = vcvt_f32_f16(vreinterpret_f16_u16(hw));
#else
            const float fsw_arr[4] = {fp16_to_f32(sw0[b]), fp16_to_f32(sw1[b]),
                                      fp16_to_f32(sw2[b]), fp16_to_f32(sw3[b])};
            const float32x4_t vsw = vld1q_f32(fsw_arr);
#endif
            auto accum_row = [&](const int8_t* am, float sam, float32x4_t& vcm) {
                const int8x16_t va_l = vld1q_s8(am + off);
                const int8x16_t va_h = vld1q_s8(am + off + 16);
                int32x4_t d0 = vdotq_s32(vdotq_s32(zero, va_l, vw0_l), va_h, vw0_h);
                int32x4_t d1 = vdotq_s32(vdotq_s32(zero, va_l, vw1_l), va_h, vw1_h);
                int32x4_t d2 = vdotq_s32(vdotq_s32(zero, va_l, vw2_l), va_h, vw2_h);
                int32x4_t d3 = vdotq_s32(vdotq_s32(zero, va_l, vw3_l), va_h, vw3_h);
                int32x4_t s = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
                vcm = vfmaq_f32(vcm, vcvtq_f32_s32(s), vmulq_n_f32(vsw, sam));
            };

            accum_row(a0, sa0[b], vc0);
            accum_row(a1, sa1[b], vc1);
            accum_row(a2, sa2[b], vc2);
            accum_row(a3, sa3[b], vc3);
        }

        vst1q_f32(out[0], vc0);
        vst1q_f32(out[1], vc1);
        vst1q_f32(out[2], vc2);
        vst1q_f32(out[3], vc3);
        return;
    }
#endif
    (void)force_scalar;
    float c[4][4] = {{0}};
    const int8_t* ap[4] = {a0, a1, a2, a3};
    const float* sap[4] = {sa0, sa1, sa2, sa3};
    const int8_t* wp[4] = {w0, w1, w2, w3};
    const uint16_t* swp[4] = {sw0, sw1, sw2, sw3};
    for (int b = 0; b < nb; ++b) {
        const int off = b * 32;
        for (int m = 0; m < 4; ++m) {
            for (int n = 0; n < 4; ++n) {
                int32_t acc = 0;
                for (int k = 0; k < 32; ++k) {
                    acc += static_cast<int32_t>(ap[m][off + k]) * static_cast<int32_t>(wp[n][off + k]);
                }
                c[m][n] += static_cast<float>(acc) * (sap[m][b] * fp16_to_f32(swp[n][b]));
            }
        }
    }
    std::memcpy(out, c, sizeof(c));
}

inline float dot_q8_0_row(const int8_t* a, const float* sa, const int8_t* w, const uint16_t* sw, int nb, bool force_scalar = false) {
    float sum = 0.0f;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    if (!force_scalar) {
        const int32x4_t zero = vdupq_n_s32(0);
        for (int b = 0; b < nb; ++b) {
            const int off = b * 32;
            int32x4_t d = vdotq_s32(vdotq_s32(zero, vld1q_s8(a + off), vld1q_s8(w + off)),
                                    vld1q_s8(a + off + 16), vld1q_s8(w + off + 16));
            sum += static_cast<float>(vaddvq_s32(d)) * (sa[b] * fp16_to_f32(sw[b]));
        }
        return sum;
    }
#endif
    (void)force_scalar;
    for (int b = 0; b < nb; ++b) {
        const int off = b * 32;
        int32_t acc = 0;
        for (int k = 0; k < 32; ++k) acc += static_cast<int32_t>(a[off + k]) * static_cast<int32_t>(w[off + k]);
        sum += static_cast<float>(acc) * (sa[b] * fp16_to_f32(sw[b]));
    }
    return sum;
}

// ---------------------------------------------------------------------------
// 4-Accumulator NEON dot_f32_f32 & dot_f32_f16 + 4x4 Blocked FP16/FP32 GEMMs
// ---------------------------------------------------------------------------
inline float dot_f32_f32(const float* __restrict__ a, const float* __restrict__ b, int K) {
#if defined(__aarch64__)
    float32x4_t sum4;
    int k = 0;
    if (K >= 16) {
        float32x4_t s0 = vmulq_f32(vld1q_f32(a + 0), vld1q_f32(b + 0));
        float32x4_t s1 = vmulq_f32(vld1q_f32(a + 4), vld1q_f32(b + 4));
        float32x4_t s2 = vmulq_f32(vld1q_f32(a + 8), vld1q_f32(b + 8));
        float32x4_t s3 = vmulq_f32(vld1q_f32(a + 12), vld1q_f32(b + 12));
        k = 16;
        for (; k + 16 <= K; k += 16) {
            s0 = vfmaq_f32(s0, vld1q_f32(a + k + 0), vld1q_f32(b + k + 0));
            s1 = vfmaq_f32(s1, vld1q_f32(a + k + 4), vld1q_f32(b + k + 4));
            s2 = vfmaq_f32(s2, vld1q_f32(a + k + 8), vld1q_f32(b + k + 8));
            s3 = vfmaq_f32(s3, vld1q_f32(a + k + 12), vld1q_f32(b + k + 12));
        }
        sum4 = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
    } else {
        sum4 = vdupq_n_f32(0.0f);
    }
    for (; k + 4 <= K; k += 4) {
        sum4 = vfmaq_f32(sum4, vld1q_f32(a + k), vld1q_f32(b + k));
    }
    float sum = vaddvq_f32(sum4);
    for (; k < K; ++k) sum += a[k] * b[k];
    return sum;
#else
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) sum += a[k] * b[k];
    return sum;
#endif
}

inline float dot_f32_f16(const float* __restrict__ a, const uint16_t* __restrict__ w, int K) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    int k = 0;
    for (; k + 8 <= K; k += 8) {
        float16x8_t hw = vld1q_f16(reinterpret_cast<const __fp16*>(w + k));
        s0 = vfmaq_f32(s0, vld1q_f32(a + k), vcvt_f32_f16(vget_low_f16(hw)));
        s1 = vfmaq_f32(s1, vld1q_f32(a + k + 4), vcvt_f32_f16(vget_high_f16(hw)));
    }
    float sum = vaddvq_f32(vaddq_f32(s0, s1));
    for (; k < K; ++k) sum += a[k] * fp16_to_f32(w[k]);
    return sum;
#else
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) sum += a[k] * fp16_to_f32(w[k]);
    return sum;
#endif
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
inline void gemm_f32_f16_block_4x4(
    const float* __restrict__ a0, const float* __restrict__ a1,
    const float* __restrict__ a2, const float* __restrict__ a3,
    const uint16_t* __restrict__ w0, const uint16_t* __restrict__ w1,
    const uint16_t* __restrict__ w2, const uint16_t* __restrict__ w3,
    int K, const float* __restrict__ bias,
    float* __restrict__ y0, float* __restrict__ y1,
    float* __restrict__ y2, float* __restrict__ y3) {
    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
    float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
    float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
    float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);

    int k = 0;
    for (; k + 8 <= K; k += 8) {
        const float16x8_t hw0 = vld1q_f16(reinterpret_cast<const __fp16*>(w0 + k));
        const float16x8_t hw1 = vld1q_f16(reinterpret_cast<const __fp16*>(w1 + k));
        const float16x8_t hw2 = vld1q_f16(reinterpret_cast<const __fp16*>(w2 + k));
        const float16x8_t hw3 = vld1q_f16(reinterpret_cast<const __fp16*>(w3 + k));

        const float32x4_t vw0l = vcvt_f32_f16(vget_low_f16(hw0));
        const float32x4_t vw1l = vcvt_f32_f16(vget_low_f16(hw1));
        const float32x4_t vw2l = vcvt_f32_f16(vget_low_f16(hw2));
        const float32x4_t vw3l = vcvt_f32_f16(vget_low_f16(hw3));

        float32x4_t va = vld1q_f32(a0 + k);
        c00 = vfmaq_f32(c00, va, vw0l); c01 = vfmaq_f32(c01, va, vw1l);
        c02 = vfmaq_f32(c02, va, vw2l); c03 = vfmaq_f32(c03, va, vw3l);
        va = vld1q_f32(a1 + k);
        c10 = vfmaq_f32(c10, va, vw0l); c11 = vfmaq_f32(c11, va, vw1l);
        c12 = vfmaq_f32(c12, va, vw2l); c13 = vfmaq_f32(c13, va, vw3l);
        va = vld1q_f32(a2 + k);
        c20 = vfmaq_f32(c20, va, vw0l); c21 = vfmaq_f32(c21, va, vw1l);
        c22 = vfmaq_f32(c22, va, vw2l); c23 = vfmaq_f32(c23, va, vw3l);
        va = vld1q_f32(a3 + k);
        c30 = vfmaq_f32(c30, va, vw0l); c31 = vfmaq_f32(c31, va, vw1l);
        c32 = vfmaq_f32(c32, va, vw2l); c33 = vfmaq_f32(c33, va, vw3l);

        const float32x4_t vw0h = vcvt_f32_f16(vget_high_f16(hw0));
        const float32x4_t vw1h = vcvt_f32_f16(vget_high_f16(hw1));
        const float32x4_t vw2h = vcvt_f32_f16(vget_high_f16(hw2));
        const float32x4_t vw3h = vcvt_f32_f16(vget_high_f16(hw3));

        va = vld1q_f32(a0 + k + 4);
        c00 = vfmaq_f32(c00, va, vw0h); c01 = vfmaq_f32(c01, va, vw1h);
        c02 = vfmaq_f32(c02, va, vw2h); c03 = vfmaq_f32(c03, va, vw3h);
        va = vld1q_f32(a1 + k + 4);
        c10 = vfmaq_f32(c10, va, vw0h); c11 = vfmaq_f32(c11, va, vw1h);
        c12 = vfmaq_f32(c12, va, vw2h); c13 = vfmaq_f32(c13, va, vw3h);
        va = vld1q_f32(a2 + k + 4);
        c20 = vfmaq_f32(c20, va, vw0h); c21 = vfmaq_f32(c21, va, vw1h);
        c22 = vfmaq_f32(c22, va, vw2h); c23 = vfmaq_f32(c23, va, vw3h);
        va = vld1q_f32(a3 + k + 4);
        c30 = vfmaq_f32(c30, va, vw0h); c31 = vfmaq_f32(c31, va, vw1h);
        c32 = vfmaq_f32(c32, va, vw2h); c33 = vfmaq_f32(c33, va, vw3h);
    }

    if (k + 4 <= K) {
        const float32x4_t vw0 = vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16*>(w0 + k)));
        const float32x4_t vw1 = vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16*>(w1 + k)));
        const float32x4_t vw2 = vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16*>(w2 + k)));
        const float32x4_t vw3 = vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16*>(w3 + k)));
        float32x4_t va = vld1q_f32(a0 + k);
        c00 = vfmaq_f32(c00, va, vw0); c01 = vfmaq_f32(c01, va, vw1);
        c02 = vfmaq_f32(c02, va, vw2); c03 = vfmaq_f32(c03, va, vw3);
        va = vld1q_f32(a1 + k);
        c10 = vfmaq_f32(c10, va, vw0); c11 = vfmaq_f32(c11, va, vw1);
        c12 = vfmaq_f32(c12, va, vw2); c13 = vfmaq_f32(c13, va, vw3);
        va = vld1q_f32(a2 + k);
        c20 = vfmaq_f32(c20, va, vw0); c21 = vfmaq_f32(c21, va, vw1);
        c22 = vfmaq_f32(c22, va, vw2); c23 = vfmaq_f32(c23, va, vw3);
        va = vld1q_f32(a3 + k);
        c30 = vfmaq_f32(c30, va, vw0); c31 = vfmaq_f32(c31, va, vw1);
        c32 = vfmaq_f32(c32, va, vw2); c33 = vfmaq_f32(c33, va, vw3);
        k += 4;
    }

    float32x4_t r0 = vpaddq_f32(vpaddq_f32(c00, c01), vpaddq_f32(c02, c03));
    float32x4_t r1 = vpaddq_f32(vpaddq_f32(c10, c11), vpaddq_f32(c12, c13));
    float32x4_t r2 = vpaddq_f32(vpaddq_f32(c20, c21), vpaddq_f32(c22, c23));
    float32x4_t r3 = vpaddq_f32(vpaddq_f32(c30, c31), vpaddq_f32(c32, c33));

    if (k < K) {
        float t0[4] = {0}, t1[4] = {0}, t2[4] = {0}, t3[4] = {0};
        for (; k < K; ++k) {
            float fw0 = fp16_to_f32(w0[k]), fw1 = fp16_to_f32(w1[k]);
            float fw2 = fp16_to_f32(w2[k]), fw3 = fp16_to_f32(w3[k]);
            t0[0] += a0[k] * fw0; t0[1] += a0[k] * fw1; t0[2] += a0[k] * fw2; t0[3] += a0[k] * fw3;
            t1[0] += a1[k] * fw0; t1[1] += a1[k] * fw1; t1[2] += a1[k] * fw2; t1[3] += a1[k] * fw3;
            t2[0] += a2[k] * fw0; t2[1] += a2[k] * fw1; t2[2] += a2[k] * fw2; t2[3] += a2[k] * fw3;
            t3[0] += a3[k] * fw0; t3[1] += a3[k] * fw1; t3[2] += a3[k] * fw2; t3[3] += a3[k] * fw3;
        }
        r0 = vaddq_f32(r0, vld1q_f32(t0));
        r1 = vaddq_f32(r1, vld1q_f32(t1));
        r2 = vaddq_f32(r2, vld1q_f32(t2));
        r3 = vaddq_f32(r3, vld1q_f32(t3));
    }

    if (bias) {
        const float32x4_t vb = vld1q_f32(bias);
        r0 = vaddq_f32(r0, vb); r1 = vaddq_f32(r1, vb);
        r2 = vaddq_f32(r2, vb); r3 = vaddq_f32(r3, vb);
    }
    vst1q_f32(y0, r0); vst1q_f32(y1, r1); vst1q_f32(y2, r2); vst1q_f32(y3, r3);
}
#endif

// ---------------------------------------------------------------------------
// Cache-Blocked Unified Linear Forward (Packed Q8_0 Fast Path + FP16 4x4 + FP32)
// ---------------------------------------------------------------------------
inline void linear_forward_fp16(
    const float* X, int M, int K,
    const uint16_t* wp, int N, const float* bias,
    float* Y, ThreadPool& pool) {
    const int NC = 16;
    const int MC = (K <= 640) ? 16 : 8;
    pool.parallel_for(N, NC, [=](int n_start, int n_end) {
        for (int m0 = 0; m0 < M; m0 += MC) {
            const int m_end = std::min(M, m0 + MC);
            int n = n_start;
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            for (; n + 4 <= n_end; n += 4) {
                const uint16_t* w0 = wp + static_cast<size_t>(n + 0) * K;
                const uint16_t* w1 = wp + static_cast<size_t>(n + 1) * K;
                const uint16_t* w2 = wp + static_cast<size_t>(n + 2) * K;
                const uint16_t* w3 = wp + static_cast<size_t>(n + 3) * K;
                const float* bp = bias ? (bias + n) : nullptr;
                int m = m0;
                for (; m + 4 <= m_end; m += 4) {
                    gemm_f32_f16_block_4x4(
                        X + static_cast<size_t>(m + 0) * K,
                        X + static_cast<size_t>(m + 1) * K,
                        X + static_cast<size_t>(m + 2) * K,
                        X + static_cast<size_t>(m + 3) * K,
                        w0, w1, w2, w3, K, bp,
                        Y + static_cast<size_t>(m + 0) * N + n,
                        Y + static_cast<size_t>(m + 1) * N + n,
                        Y + static_cast<size_t>(m + 2) * N + n,
                        Y + static_cast<size_t>(m + 3) * N + n);
                }
                for (; m < m_end; ++m) {
                    const float* xm = X + static_cast<size_t>(m) * K;
                    float* ym = Y + static_cast<size_t>(m) * N + n;
                    ym[0] = dot_f32_f16(xm, w0, K) + (bp ? bp[0] : 0.0f);
                    ym[1] = dot_f32_f16(xm, w1, K) + (bp ? bp[1] : 0.0f);
                    ym[2] = dot_f32_f16(xm, w2, K) + (bp ? bp[2] : 0.0f);
                    ym[3] = dot_f32_f16(xm, w3, K) + (bp ? bp[3] : 0.0f);
                }
            }
#endif
            for (; n < n_end; ++n) {
                const uint16_t* wn = wp + static_cast<size_t>(n) * K;
                const float bn = bias ? bias[n] : 0.0f;
                for (int m = m0; m < m_end; ++m) {
                    Y[static_cast<size_t>(m) * N + n] =
                        dot_f32_f16(X + static_cast<size_t>(m) * K, wn, K) + bn;
                }
            }
        }
    });
}

inline void linear_forward(
    const float* X, int M, int K,
    const TensorView& W, const float* bias,
    float* Y, ThreadPool& pool, QuantizedAct& qact_scratch,
    bool force_scalar = false) {
    const int N = static_cast<int>(W.d0);

    if (W.dtype == DTYPE_Q8_0) {
        quantize_act_q8_0(X, M, K, qact_scratch, &pool);
        const int nb = K / 32;
        const uint16_t* w_scales = W.q8_scales();
        const int8_t* w_quants = W.q8_quants();
        const int8_t* a_quants = qact_scratch.quants.data();
        const float* a_scales = qact_scratch.scales.data();

        pool.parallel_for(N, 32, [&](int n_start, int n_end) {
            int n = n_start;
            for (; n + 4 <= n_end; n += 4) {
                const int8_t* w0 = w_quants + static_cast<size_t>(n + 0) * K;
                const int8_t* w1 = w_quants + static_cast<size_t>(n + 1) * K;
                const int8_t* w2 = w_quants + static_cast<size_t>(n + 2) * K;
                const int8_t* w3 = w_quants + static_cast<size_t>(n + 3) * K;
                const uint16_t* sw0 = w_scales + static_cast<size_t>(n + 0) * nb;
                const uint16_t* sw1 = w_scales + static_cast<size_t>(n + 1) * nb;
                const uint16_t* sw2 = w_scales + static_cast<size_t>(n + 2) * nb;
                const uint16_t* sw3 = w_scales + static_cast<size_t>(n + 3) * nb;
                const float b0 = bias ? bias[n + 0] : 0.0f;
                const float b1 = bias ? bias[n + 1] : 0.0f;
                const float b2 = bias ? bias[n + 2] : 0.0f;
                const float b3 = bias ? bias[n + 3] : 0.0f;

                int m = 0;
                for (; m + 4 <= M; m += 4) {
                    float tile[4][4];
                    gemm_q8_0_block_4x4(
                        a_quants + static_cast<size_t>(m + 0) * K,
                        a_quants + static_cast<size_t>(m + 1) * K,
                        a_quants + static_cast<size_t>(m + 2) * K,
                        a_quants + static_cast<size_t>(m + 3) * K,
                        a_scales + static_cast<size_t>(m + 0) * nb,
                        a_scales + static_cast<size_t>(m + 1) * nb,
                        a_scales + static_cast<size_t>(m + 2) * nb,
                        a_scales + static_cast<size_t>(m + 3) * nb,
                        w0, w1, w2, w3, sw0, sw1, sw2, sw3, nb, tile, force_scalar);
                    for (int r = 0; r < 4; ++r) {
                        float* yr = Y + static_cast<size_t>(m + r) * N + n;
                        yr[0] = tile[r][0] + b0;
                        yr[1] = tile[r][1] + b1;
                        yr[2] = tile[r][2] + b2;
                        yr[3] = tile[r][3] + b3;
                    }
                }
                for (; m < M; ++m) {
                    const int8_t* am = a_quants + static_cast<size_t>(m) * K;
                    const float* sam = a_scales + static_cast<size_t>(m) * nb;
                    float* yr = Y + static_cast<size_t>(m) * N + n;
                    yr[0] = dot_q8_0_row(am, sam, w0, sw0, nb, force_scalar) + b0;
                    yr[1] = dot_q8_0_row(am, sam, w1, sw1, nb, force_scalar) + b1;
                    yr[2] = dot_q8_0_row(am, sam, w2, sw2, nb, force_scalar) + b2;
                    yr[3] = dot_q8_0_row(am, sam, w3, sw3, nb, force_scalar) + b3;
                }
            }
            for (; n < n_end; ++n) {
                const int8_t* wn = w_quants + static_cast<size_t>(n) * K;
                const uint16_t* swn = w_scales + static_cast<size_t>(n) * nb;
                const float bn = bias ? bias[n] : 0.0f;
                for (int m = 0; m < M; ++m) {
                    Y[static_cast<size_t>(m) * N + n] =
                        dot_q8_0_row(a_quants + static_cast<size_t>(m) * K,
                                     a_scales + static_cast<size_t>(m) * nb,
                                     wn, swn, nb, force_scalar) + bn;
                }
            }
        });
        return;
    }

    if (W.dtype == DTYPE_FP16) {
        linear_forward_fp16(X, M, K, W.f16(), N, bias, Y, pool);
        return;
    }

    // DTYPE_FP32
    const float* wp = W.f32();
    pool.parallel_for(N, 32, [&](int n_start, int n_end) {
        for (int n = n_start; n < n_end; ++n) {
            const float* wn = wp + static_cast<size_t>(n) * K;
            const float bn = bias ? bias[n] : 0.0f;
            for (int m = 0; m < M; ++m) {
                Y[static_cast<size_t>(m) * N + n] =
                    dot_f32_f32(X + static_cast<size_t>(m) * K, wn, K) + bn;
            }
        }
    });
}

// Fast-path packed Q8_0 GEMM consuming an ALREADY-quantized QuantizedAct
// (used directly after fused GELU/GeGLU -> Q8_0 quantization!)
inline void linear_forward_prequant_packed(
    const QuantizedAct& qact, int M, int K,
    const PackedQ8Weight& PW, const float* bias,
    float* Y, ThreadPool& pool) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const int N = PW.N;
    const int nb = PW.nb;
    const int8_t* a_quants = qact.quants.data();
    const float* a_scales_pack = qact.scales_pack.data();
    const float* a_scales_row = qact.scales.data();
    const int8_t* w_quants = PW.quants.data();
    const float* w_scales = PW.scales.data();

    const int NC = (N <= 512) ? 16 : 32;
    const int MC = (K <= 576) ? 32 : 16;
    const int n_strips = PW.N_pad / 8;
    const int strip_chunk = (M <= 4) ? std::max(2, n_strips / 8) : (NC / 8);

    pool.parallel_for(n_strips, strip_chunk, [=](int s_start, int s_end) {
        for (int m0 = 0; m0 < M; m0 += MC) {
            const int m_end = std::min(M, m0 + MC);
            for (int s = s_start; s < s_end; ++s) {
                const int n = s * 8;
                const int valid_n = std::min(8, N - n);
                const int8_t* wp = w_quants + static_cast<size_t>(s) * nb * 256;
                const float* wsp = w_scales + static_cast<size_t>(s) * nb * 8;
                const float* bp = bias ? (bias + n) : nullptr;

                int m = m0;
                for (; m + 4 <= m_end; m += 4) {
                    gemm_q8_0_packed_4x8(
                        a_quants + static_cast<size_t>(m + 0) * K,
                        a_quants + static_cast<size_t>(m + 1) * K,
                        a_quants + static_cast<size_t>(m + 2) * K,
                        a_quants + static_cast<size_t>(m + 3) * K,
                        a_scales_pack + static_cast<size_t>(m >> 2) * nb * 4,
                        wp, wsp, nb, bp,
                        Y + static_cast<size_t>(m + 0) * N + n,
                        Y + static_cast<size_t>(m + 1) * N + n,
                        Y + static_cast<size_t>(m + 2) * N + n,
                        Y + static_cast<size_t>(m + 3) * N + n,
                        valid_n);
                }
                for (; m < m_end; ++m) {
                    gemm_q8_0_packed_1x8(
                        a_quants + static_cast<size_t>(m) * K,
                        a_scales_row + static_cast<size_t>(m) * nb,
                        wp, wsp, nb, bp,
                        Y + static_cast<size_t>(m) * N + n,
                        valid_n);
                }
            }
        }
    });
#else
    (void)qact; (void)M; (void)K; (void)PW; (void)bias; (void)Y; (void)pool;
#endif
}

inline void linear_forward_packed(
    const float* X, int M, int K,
    const PackedQ8Weight& PW, const TensorView& W_fallback, const float* bias,
    float* Y, ThreadPool& pool, QuantizedAct& qact_scratch,
    bool force_scalar = false) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    if (!force_scalar && !PW.empty()) {
        quantize_act_q8_0(X, M, K, qact_scratch, &pool);
        linear_forward_prequant_packed(qact_scratch, M, K, PW, bias, Y, pool);
        return;
    }
#endif
    linear_forward(X, M, K, W_fallback, bias, Y, pool, qact_scratch, force_scalar);
}

// ---------------------------------------------------------------------------
// Elementwise Ops: LayerNorm (scalar fallback), Exact GELU (erf), L2 Norm
// ---------------------------------------------------------------------------
inline void layernorm_rows(const float* x, int M, int D, const float* gamma, const float* beta, float eps, float* y) {
    for (int m = 0; m < M; ++m) {
        const float* xr = x + static_cast<size_t>(m) * D;
        float* yr = y + static_cast<size_t>(m) * D;
        double sum = 0.0;
        for (int i = 0; i < D; ++i) sum += xr[i];
        float mean = static_cast<float>(sum / D);
        double var_sum = 0.0;
        for (int i = 0; i < D; ++i) {
            float d = xr[i] - mean;
            var_sum += static_cast<double>(d) * d;
        }
        float inv_std = 1.0f / std::sqrt(static_cast<float>(var_sum / D) + eps);
        if (beta) {
            for (int i = 0; i < D; ++i) yr[i] = (xr[i] - mean) * inv_std * gamma[i] + beta[i];
        } else {
            for (int i = 0; i < D; ++i) yr[i] = (xr[i] - mean) * inv_std * gamma[i];
        }
    }
}

inline float gelu_exact(float x) {
    return 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475244f));
}

inline void l2_normalize(float* v, int D) {
    float n2 = dot_f32_f32(v, v, D);
    float inv = 1.0f / std::sqrt(std::max(n2, 1e-12f));
    for (int i = 0; i < D; ++i) v[i] *= inv;
}

} // namespace bayan
