// sypr_pool/tensor_pool.hpp
// Lock-free, per-thread, leak-free, header-only C++17 Tensor memory pool.
// Designed for real-time audio pipelines with cross-thread enqueue/future allocation
// and cross-frame async tensor lifetimes.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <new>
#include <utility>

#if defined(_WIN32)
#include <malloc.h>
#endif

#if defined(_MSC_VER)
#include <intrin.h>
#endif

// --- Configurable Compile-Time Parameters -----------------------------------

#ifndef SYPR_POOL_ALIGNMENT
#define SYPR_POOL_ALIGNMENT 64
#endif

#ifndef SYPR_POOL_MAX_MSB
// Default 23 -> max pooled payload size is 2^(23 + 1) = 16 MiB.
// Allocations larger than this go directly to OS and bypass the thread cache.
#define SYPR_POOL_MAX_MSB 23
#endif

#ifndef SYPR_POOL_MAX_CACHED_BYTES_PER_THREAD
#define SYPR_POOL_MAX_CACHED_BYTES_PER_THREAD (64ULL * 1024ULL * 1024ULL)
#endif

#ifndef SYPR_POOL_MAX_BLOCKS_PER_BUCKET
#define SYPR_POOL_MAX_BLOCKS_PER_BUCKET 64U
#endif

namespace sypr {

static_assert(SYPR_POOL_ALIGNMENT >= 64,
              "SYPR_POOL_ALIGNMENT must be at least 64 bytes");
static_assert((SYPR_POOL_ALIGNMENT & (SYPR_POOL_ALIGNMENT - 1)) == 0,
              "SYPR_POOL_ALIGNMENT must be a power of 2");
static_assert(SYPR_POOL_MAX_MSB >= 8 && SYPR_POOL_MAX_MSB <= 30,
              "SYPR_POOL_MAX_MSB must be in [8, 30]");

struct ThreadShard;

// Fixed-size header placed immediately before each Tensor payload.
// Guaranteed aligned to SYPR_POOL_ALIGNMENT, so data() is also aligned to SYPR_POOL_ALIGNMENT.
struct alignas(SYPR_POOL_ALIGNMENT) BlockHeader {
    ThreadShard* owner;
    BlockHeader* next;
    std::atomic<uint32_t> ref_count;
    uint16_t bucket;
    uint16_t reserved;
    size_t capacity;

    void* data() noexcept {
        return static_cast<void*>(reinterpret_cast<uint8_t*>(this) + sizeof(BlockHeader));
    }

    const void* data() const noexcept {
        return static_cast<const void*>(reinterpret_cast<const uint8_t*>(this) + sizeof(BlockHeader));
    }

    static BlockHeader* from_data(void* p) noexcept {
        return p ? reinterpret_cast<BlockHeader*>(static_cast<uint8_t*>(p) - sizeof(BlockHeader))
                 : nullptr;
    }
};

static_assert(sizeof(BlockHeader) % SYPR_POOL_ALIGNMENT == 0,
              "BlockHeader size must be a multiple of SYPR_POOL_ALIGNMENT");

struct ThreadPoolStats {
    uint64_t local_hits{0};
    uint64_t remote_reclaims{0};
    uint64_t os_allocs{0};
    uint64_t os_frees{0};
    size_t cached_bytes{0};
    size_t cached_blocks{0};
    uint64_t total_created{0};
};

namespace detail {

inline constexpr size_t kAlignment = SYPR_POOL_ALIGNMENT;
inline constexpr size_t kMinBytes = 256;
inline constexpr unsigned kMinShift = 8; // 2^8 = 256
inline constexpr unsigned kMaxMsb = SYPR_POOL_MAX_MSB;
inline constexpr size_t kMaxPooledBytes = size_t{1} << (kMaxMsb + 1);
inline constexpr size_t kNumBuckets = 1 + ((kMaxMsb - kMinShift + 1) << 2);
inline constexpr uint16_t kOversizedBucket = 0xFFFFU;
inline constexpr size_t kMaxCachedBytesPerThread = SYPR_POOL_MAX_CACHED_BYTES_PER_THREAD;
inline constexpr uint32_t kMaxBlocksPerBucket = SYPR_POOL_MAX_BLOCKS_PER_BUCKET;

#ifdef SYPR_POOL_DEBUG_COUNTERS
inline std::atomic<int64_t>& debug_live_os_blocks() noexcept {
    static std::atomic<int64_t> counter{0};
    return counter;
}

inline std::atomic<int64_t>& debug_live_shards() noexcept {
    static std::atomic<int64_t> counter{0};
    return counter;
}
#endif

inline unsigned bit_msb(uint64_t x) noexcept {
#if defined(_MSC_VER) && defined(_WIN64)
    unsigned long idx = 0;
    _BitScanReverse64(&idx, x);
    return static_cast<unsigned>(idx);
#elif defined(_MSC_VER)
    unsigned long idx = 0;
    uint32_t hi = static_cast<uint32_t>(x >> 32);
    if (hi != 0) {
        _BitScanReverse(&idx, hi);
        return static_cast<unsigned>(idx + 32U);
    }
    _BitScanReverse(&idx, static_cast<uint32_t>(x));
    return static_cast<unsigned>(idx);
#else
    return static_cast<unsigned>(63U - static_cast<unsigned>(__builtin_clzll(x)));
#endif
}

inline uint16_t size_to_bucket(size_t n) noexcept {
    if (n <= kMinBytes) return 0;
    if (n > kMaxPooledBytes) return kOversizedBucket;
    const uint64_t x = static_cast<uint64_t>(n - 1);
    const unsigned msb = bit_msb(x);
    const unsigned sub = static_cast<unsigned>((x >> (msb - 2)) & 3ULL);
    return static_cast<uint16_t>(1U + ((msb - kMinShift) << 2U) + sub);
}

inline size_t bucket_to_size(uint16_t b) noexcept {
    if (b == 0) return kMinBytes;
    const unsigned idx = static_cast<unsigned>(b - 1U);
    const unsigned msb = kMinShift + (idx >> 2U);
    const unsigned sub = idx & 3U;
    return (size_t{5} + sub) << (msb - 2U);
}

inline BlockHeader* alloc_os(size_t payload_bytes) {
    if (payload_bytes > std::numeric_limits<size_t>::max() - sizeof(BlockHeader)) {
#if defined(__cpp_exceptions)
        throw std::bad_alloc();
#else
        return nullptr;
#endif
    }
    const size_t total = sizeof(BlockHeader) + payload_bytes;
    void* mem = nullptr;
#if defined(_WIN32)
    mem = _aligned_malloc(total, kAlignment);
#else
    if (::posix_memalign(&mem, kAlignment, total) != 0) {
        mem = nullptr;
    }
#endif
    if (!mem) {
#if defined(__cpp_exceptions)
        throw std::bad_alloc();
#else
        return nullptr;
#endif
    }
#ifdef SYPR_POOL_DEBUG_COUNTERS
    debug_live_os_blocks().fetch_add(1, std::memory_order_relaxed);
#endif
    return ::new (mem) BlockHeader{};
}

inline void free_os(BlockHeader* hdr) noexcept {
    if (!hdr) return;
#ifdef SYPR_POOL_DEBUG_COUNTERS
    debug_live_os_blocks().fetch_sub(1, std::memory_order_relaxed);
#endif
    hdr->~BlockHeader();
#if defined(_WIN32)
    _aligned_free(hdr);
#else
    std::free(hdr);
#endif
}

inline BlockHeader* orphan_sentinel() noexcept {
    return reinterpret_cast<BlockHeader*>(uintptr_t{1});
}

} // namespace detail

struct ThreadShard {
    // Dedicated cache line for cross-thread MPSC push & orphan lifetime tracking.
    alignas(64) std::atomic<BlockHeader*> remote_head{nullptr};
    std::atomic<int64_t> orphan_live{0};

    // Thread-local fields: accessed exclusively by the owning thread (no atomics/locks).
    alignas(64) BlockHeader* local_free[detail::kNumBuckets]{};
    uint32_t local_count[detail::kNumBuckets]{};
    size_t cached_bytes{0};
    size_t cached_blocks{0};
    uint64_t total_created{0};
    ThreadPoolStats stats{};

    void push_local_or_free(BlockHeader* hdr) noexcept {
        const uint16_t b = hdr->bucket;
        if (local_count[b] < detail::kMaxBlocksPerBucket &&
            cached_bytes + hdr->capacity <= detail::kMaxCachedBytesPerThread) {
            hdr->next = local_free[b];
            local_free[b] = hdr;
            ++local_count[b];
            ++cached_blocks;
            cached_bytes += hdr->capacity;
        } else {
            detail::free_os(hdr);
            --total_created;
            ++stats.os_frees;
        }
    }

    void drain_remote() noexcept {
        BlockHeader* list = remote_head.exchange(nullptr, std::memory_order_acquire);
        while (list) {
            BlockHeader* next = list->next;
            ++stats.remote_reclaims;
            push_local_or_free(list);
            list = next;
        }
    }

    BlockHeader* allocate(size_t bytes) {
        if (bytes == 0) return nullptr;

        const uint16_t b = detail::size_to_bucket(bytes);
        if (b == detail::kOversizedBucket) {
            BlockHeader* hdr = detail::alloc_os(bytes);
            if (!hdr) return nullptr;
            hdr->owner = nullptr;
            hdr->next = nullptr;
            hdr->ref_count.store(1, std::memory_order_relaxed);
            hdr->bucket = detail::kOversizedBucket;
            hdr->reserved = 0;
            hdr->capacity = bytes;
            ++stats.os_allocs;
            return hdr;
        }

        if (!local_free[b]) {
            drain_remote();
        }

        BlockHeader* hdr = local_free[b];
        if (hdr) {
            local_free[b] = hdr->next;
            --local_count[b];
            --cached_blocks;
            cached_bytes -= hdr->capacity;
            ++stats.local_hits;
        } else {
            const size_t cap = detail::bucket_to_size(b);
            hdr = detail::alloc_os(cap);
            if (!hdr) return nullptr;
            hdr->owner = this;
            hdr->bucket = b;
            hdr->reserved = 0;
            hdr->capacity = cap;
            ++total_created;
            ++stats.os_allocs;
        }

        hdr->next = nullptr;
        hdr->ref_count.store(1, std::memory_order_relaxed);
        return hdr;
    }

    void trim() noexcept {
        drain_remote();
        for (size_t b = 0; b < detail::kNumBuckets; ++b) {
            BlockHeader* p = local_free[b];
            local_free[b] = nullptr;
            local_count[b] = 0;
            while (p) {
                BlockHeader* next = p->next;
                detail::free_os(p);
                --total_created;
                ++stats.os_frees;
                p = next;
            }
        }
        cached_bytes = 0;
        cached_blocks = 0;
    }

    ThreadPoolStats snapshot_stats() const noexcept {
        ThreadPoolStats s = stats;
        s.cached_bytes = cached_bytes;
        s.cached_blocks = cached_blocks;
        s.total_created = total_created;
        return s;
    }
};

namespace detail {

inline ThreadShard* create_shard() {
#if defined(__cpp_exceptions)
    ThreadShard* s = new ThreadShard();
#else
    ThreadShard* s = new (std::nothrow) ThreadShard();
    if (!s) return nullptr;
#endif
#ifdef SYPR_POOL_DEBUG_COUNTERS
    debug_live_shards().fetch_add(1, std::memory_order_relaxed);
#endif
    return s;
}

inline void destroy_shard(ThreadShard* s) noexcept {
    if (!s) return;
#ifdef SYPR_POOL_DEBUG_COUNTERS
    debug_live_shards().fetch_sub(1, std::memory_order_relaxed);
#endif
    delete s;
}

} // namespace detail

class TensorPool {
public:
    static BlockHeader* allocate(size_t bytes) {
        if (bytes == 0) return nullptr;
        ThreadShard* shard = get_or_create_shard();
        return shard ? shard->allocate(bytes) : nullptr;
    }

    static void retain(BlockHeader* hdr) noexcept {
        if (hdr) {
            hdr->ref_count.fetch_add(1, std::memory_order_relaxed);
        }
    }

    static void release(BlockHeader* hdr) noexcept {
        if (!hdr) return;
        // Single-owner fast check avoids atomic RMW; acquire pairs with prior release on fetch_sub.
        if (hdr->ref_count.load(std::memory_order_acquire) == 1 ||
            hdr->ref_count.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            deallocate(hdr);
        }
    }

    static void deallocate(BlockHeader* hdr) noexcept {
        if (!hdr) return;
        if (hdr->bucket == detail::kOversizedBucket) {
            detail::free_os(hdr);
            return;
        }

        // Fast path: check raw pointer directly without triggering lazy TLS creation.
        if (hdr->owner == tls_shard_) {
            tls_shard_->push_local_or_free(hdr);
            return;
        }

        // Remote path: lock-free MPSC push to owner's remote_head, or orphan direct free.
        ThreadShard* owner = hdr->owner;
        BlockHeader* const sentinel = detail::orphan_sentinel();
        BlockHeader* head = owner->remote_head.load(std::memory_order_acquire);
        for (;;) {
            if (head == sentinel) {
                detail::free_os(hdr);
                if (owner->orphan_live.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    detail::destroy_shard(owner);
                }
                return;
            }
            hdr->next = head;
            if (owner->remote_head.compare_exchange_weak(
                    head, hdr, std::memory_order_release, std::memory_order_acquire)) {
                return;
            }
        }
    }

    static void trim_current_thread() noexcept {
        if (tls_shard_) {
            tls_shard_->trim();
        }
    }

    static ThreadPoolStats current_thread_stats() noexcept {
        return tls_shard_ ? tls_shard_->snapshot_stats() : ThreadPoolStats{};
    }

private:
    struct TlsGuard {
        ~TlsGuard() {
            ThreadShard* s = tls_shard_;
            if (!s) return;
            // Clear tls_shard_ first so any subsequent thread_local destructors take remote path.
            tls_shard_ = nullptr;

            BlockHeader* remote =
                s->remote_head.exchange(detail::orphan_sentinel(), std::memory_order_acq_rel);

            uint64_t freed = 0;
            for (size_t b = 0; b < detail::kNumBuckets; ++b) {
                BlockHeader* p = s->local_free[b];
                while (p) {
                    BlockHeader* next = p->next;
                    detail::free_os(p);
                    ++freed;
                    p = next;
                }
            }
            while (remote) {
                BlockHeader* next = remote->next;
                detail::free_os(remote);
                ++freed;
                remote = next;
            }

            const int64_t rem = static_cast<int64_t>(s->total_created - freed);
            if (s->orphan_live.fetch_add(rem, std::memory_order_acq_rel) + rem == 0) {
                detail::destroy_shard(s);
            }
        }
    };

    static ThreadShard* get_or_create_shard() {
        if (!tls_shard_) {
            ThreadShard* s = detail::create_shard();
            if (!s) return nullptr;
            tls_shard_ = s;
            thread_local TlsGuard guard;
            (void)guard;
        }
        return tls_shard_;
    }

    inline static thread_local ThreadShard* tls_shard_ = nullptr;
};

// Lightweight 8-byte RAII handle with intrusive atomic reference counting.
// Shallow copy retains ownership; move transfers ownership with zero atomics.
class TensorBuffer {
public:
    TensorBuffer() noexcept = default;

    static TensorBuffer allocate(size_t bytes) {
        return TensorBuffer(TensorPool::allocate(bytes));
    }

    TensorBuffer(const TensorBuffer& other) noexcept : hdr_(other.hdr_) {
        TensorPool::retain(hdr_);
    }

    TensorBuffer& operator=(const TensorBuffer& other) noexcept {
        if (this != &other) {
            TensorPool::retain(other.hdr_);
            TensorPool::release(hdr_);
            hdr_ = other.hdr_;
        }
        return *this;
    }

    TensorBuffer(TensorBuffer&& other) noexcept
        : hdr_(std::exchange(other.hdr_, nullptr)) {}

    TensorBuffer& operator=(TensorBuffer&& other) noexcept {
        if (this != &other) {
            TensorPool::release(hdr_);
            hdr_ = std::exchange(other.hdr_, nullptr);
        }
        return *this;
    }

    ~TensorBuffer() { reset(); }

    void reset() noexcept {
        if (hdr_) {
            TensorPool::release(hdr_);
            hdr_ = nullptr;
        }
    }

    void* data() noexcept { return hdr_ ? hdr_->data() : nullptr; }
    const void* data() const noexcept { return hdr_ ? hdr_->data() : nullptr; }

    template <typename T>
    T* data_as() noexcept {
        return static_cast<T*>(data());
    }

    template <typename T>
    const T* data_as() const noexcept {
        return static_cast<const T*>(data());
    }

    size_t capacity() const noexcept { return hdr_ ? hdr_->capacity : 0; }

    uint32_t use_count() const noexcept {
        return hdr_ ? hdr_->ref_count.load(std::memory_order_acquire) : 0;
    }

    bool unique() const noexcept { return use_count() == 1; }

    explicit operator bool() const noexcept { return hdr_ != nullptr; }

    BlockHeader* raw_header() const noexcept { return hdr_; }

private:
    explicit TensorBuffer(BlockHeader* hdr) noexcept : hdr_(hdr) {}

    BlockHeader* hdr_{nullptr};
};

} // namespace sypr
