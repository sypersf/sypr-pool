#include "sypr_pool/tensor_pool.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <future>
#include <mutex>
#include <thread>
#include <vector>

namespace {

void fill_pattern(void* ptr, size_t bytes, uint64_t tag) {
    auto* p = static_cast<uint8_t*>(ptr);
    if (bytes >= sizeof(tag)) {
        std::memcpy(p, &tag, sizeof(tag));
    }
    if (bytes > sizeof(tag)) {
        std::memset(p + sizeof(tag), static_cast<int>(tag & 0xFFU), bytes - sizeof(tag));
    }
}

void verify_pattern(const void* ptr, size_t bytes, uint64_t tag) {
    const auto* p = static_cast<const uint8_t*>(ptr);
    if (bytes >= sizeof(tag)) {
        uint64_t actual = 0;
        std::memcpy(&actual, p, sizeof(actual));
        assert(actual == tag);
    }
    const uint8_t expected = static_cast<uint8_t>(tag & 0xFFU);
    if (bytes > sizeof(tag)) {
        assert(p[sizeof(tag)] == expected);
        assert(p[bytes - 1] == expected);
    }
}

void atexit_leak_check() {
    const int64_t live_blocks = sypr::detail::debug_live_os_blocks().load(std::memory_order_acquire);
    const int64_t live_shards = sypr::detail::debug_live_shards().load(std::memory_order_acquire);
    if (live_blocks != 0 || live_shards != 0) {
        std::fprintf(stderr,
                     "[FAIL] Leak detected at exit: live_os_blocks=%lld, live_shards=%lld\n",
                     static_cast<long long>(live_blocks),
                     static_cast<long long>(live_shards));
        std::_Exit(1);
    }
    std::printf("[PASS] atexit leak check: live_os_blocks=0, live_shards=0\n");
}

void test_bucket_math_and_alignment() {
    assert(sypr::TensorBuffer::allocate(0).raw_header() == nullptr);

    size_t prev_cap = 0;
    for (uint16_t b = 0; b < sypr::detail::kNumBuckets; ++b) {
        const size_t cap = sypr::detail::bucket_to_size(b);
        assert(cap > prev_cap);
        assert(sypr::detail::size_to_bucket(cap) == b);
        if (cap > sypr::detail::kMinBytes) {
            assert(sypr::detail::size_to_bucket(prev_cap + 1) == b);
        }
        prev_cap = cap;
    }

    const std::vector<size_t> sizes = {
        1, 64, 256, 257, 320, 321, 512, 1024, 4096, 65535, 65536, 1048576,
        sypr::detail::kMaxPooledBytes, sypr::detail::kMaxPooledBytes + 128
    };
    for (size_t sz : sizes) {
        auto buf = sypr::TensorBuffer::allocate(sz);
        assert(buf);
        assert(buf.capacity() >= sz);
        assert(buf.unique());
        assert(buf.use_count() == 1);
        const auto addr = reinterpret_cast<uintptr_t>(buf.data());
        assert((addr % SYPR_POOL_ALIGNMENT) == 0);

        if (sz > sypr::detail::kMinBytes && sz <= sypr::detail::kMaxPooledBytes) {
            // 4 sub-bins per power of 2 guarantees internal waste <= 25% of allocated capacity.
            assert((buf.capacity() - sz) * 4 <= buf.capacity());
        }
    }
    sypr::TensorPool::trim_current_thread();
    std::printf("[PASS] test_bucket_math_and_alignment\n");
}

void test_same_thread_lifo_reuse() {
    sypr::TensorPool::trim_current_thread();
    const auto before = sypr::TensorPool::current_thread_stats();

    void* first_ptr = nullptr;
    {
        auto b = sypr::TensorBuffer::allocate(2048);
        first_ptr = b.data();
    }
    for (int i = 0; i < 100; ++i) {
        auto b = sypr::TensorBuffer::allocate(2048);
        assert(b.data() == first_ptr);
    }

    const auto after = sypr::TensorPool::current_thread_stats();
    assert(after.os_allocs - before.os_allocs == 1);
    assert(after.local_hits - before.local_hits == 100);
    sypr::TensorPool::trim_current_thread();
    std::printf("[PASS] test_same_thread_lifo_reuse\n");
}

void test_cross_thread_steady_state() {
    std::mutex mtx;
    std::condition_variable cv;
    std::deque<std::pair<sypr::TensorBuffer, uint64_t>> queue;
    bool done = false;

    std::thread consumer([&] {
        for (;;) {
            std::pair<sypr::TensorBuffer, uint64_t> item;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv.wait(lk, [&] { return !queue.empty() || done; });
                if (queue.empty() && done) break;
                item = std::move(queue.front());
                queue.pop_front();
            }
            verify_pattern(item.first.data(), item.first.capacity(), item.second);
            // Consumer never allocates; releases item.first back to producer's remote_head.
        }
    });

    std::promise<void> producer_ok;
    std::thread producer([&] {
        // Warmup pipeline with 4 simultaneously in-flight buffers so the pool primes 4 OS blocks.
        {
            std::lock_guard<std::mutex> lk(mtx);
            for (int f = 0; f < 4; ++f) {
                auto buf = sypr::TensorBuffer::allocate(4096);
                fill_pattern(buf.data(), buf.capacity(), static_cast<uint64_t>(f + 1));
                queue.emplace_back(std::move(buf), static_cast<uint64_t>(f + 1));
            }
        }
        cv.notify_one();

        // Wait until consumer catches up and returns all 4 buffers before steady-state measurement.
        for (;;) {
            {
                std::lock_guard<std::mutex> lk(mtx);
                if (queue.empty()) break;
            }
            std::this_thread::yield();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));

        const auto warmup = sypr::TensorPool::current_thread_stats();
        for (int f = 4; f < 504; ++f) {
            // Keep at most 2 items queued (+1 possibly in consumer = <=3 < 4 primed blocks).
            for (;;) {
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    if (queue.size() < 2) {
                        auto buf = sypr::TensorBuffer::allocate(4096);
                        fill_pattern(buf.data(), buf.capacity(), static_cast<uint64_t>(f + 1));
                        queue.emplace_back(std::move(buf), static_cast<uint64_t>(f + 1));
                        break;
                    }
                }
                cv.notify_one();
                std::this_thread::yield();
            }
            cv.notify_one();
        }

        // Wait for drain before checking stats.
        for (;;) {
            {
                std::lock_guard<std::mutex> lk(mtx);
                if (queue.empty()) break;
            }
            std::this_thread::yield();
        }
        // Trigger one final allocation/free to drain any remaining remote block.
        {
            auto drain_trigger = sypr::TensorBuffer::allocate(4096);
        }
        sypr::TensorPool::trim_current_thread();
        const auto after = sypr::TensorPool::current_thread_stats();
        // Because queue depth <= 2 and warmup primed 4 blocks, steady-state os_allocs delta == 0.
        assert(after.os_allocs == warmup.os_allocs);
        assert(after.remote_reclaims >= 500);
        producer_ok.set_value();
    });

    producer.join();
    producer_ok.get_future().get();
    {
        std::lock_guard<std::mutex> lk(mtx);
        done = true;
    }
    cv.notify_all();
    consumer.join();
    std::printf("[PASS] test_cross_thread_steady_state\n");
}

void test_cross_frame_async_and_views() {
    struct AsyncFrameJob {
        sypr::TensorBuffer view;
        uint64_t tag;
        std::future<uint64_t> fut;
    };

    std::thread main_sim([&] {
        std::deque<AsyncFrameJob> inflight;
        uint64_t warmup_os_allocs = 0;

        for (int frame = 0; frame < 60; ++frame) {
            auto frame_buf = sypr::TensorBuffer::allocate(8192);
            const uint64_t tag = static_cast<uint64_t>(frame + 1000);
            fill_pattern(frame_buf.data(), frame_buf.capacity(), tag);

            // Shallow copy (acts like a view) passed to an async worker that outlives the frame.
            sypr::TensorBuffer async_view = frame_buf;
            assert(frame_buf.use_count() == 2);

            // Move-construct another view (zero atomics, ref_count stays 2).
            sypr::TensorBuffer moved_view = std::move(async_view);
            assert(!async_view);
            assert(moved_view.use_count() == 2);

            auto fut = std::async(std::launch::async, [v = std::move(moved_view), tag]() mutable {
                verify_pattern(v.data(), v.capacity(), tag);
                std::this_thread::sleep_for(std::chrono::microseconds(200));
                return tag;
            });
            inflight.push_back(AsyncFrameJob{frame_buf, tag, std::move(fut)});
            // frame_buf goes out of scope here, while worker still holds its copy.

            // Hold async results for 3 frames to force cross-frame survival.
            if (inflight.size() > 3) {
                assert(inflight.front().fut.get() == inflight.front().tag);
                inflight.pop_front();
            }

            if (frame == 5) {
                warmup_os_allocs = sypr::TensorPool::current_thread_stats().os_allocs;
            }
        }

        while (!inflight.empty()) {
            assert(inflight.front().fut.get() == inflight.front().tag);
            inflight.pop_front();
        }
        const auto end_stats = sypr::TensorPool::current_thread_stats();
        assert(end_stats.os_allocs == warmup_os_allocs);
    });
    main_sim.join();
    std::printf("[PASS] test_cross_frame_async_and_views\n");
}

void test_orphan_thread_exit() {
    const int64_t blocks_before =
        sypr::detail::debug_live_os_blocks().load(std::memory_order_acquire);
    const int64_t shards_before =
        sypr::detail::debug_live_shards().load(std::memory_order_acquire);

    // Case 1: Producers exit completely BEFORE consumer touches/frees their blocks.
    {
        std::vector<std::pair<sypr::TensorBuffer, uint64_t>> orphan_buffers;
        for (int i = 0; i < 16; ++i) {
            std::promise<std::pair<sypr::TensorBuffer, uint64_t>> prom;
            auto fut = prom.get_future();
            std::thread producer([i, &prom] {
                auto b1 = sypr::TensorBuffer::allocate(1024);
                auto b2 = sypr::TensorBuffer::allocate(4096); // Freed locally on exit
                const uint64_t tag = static_cast<uint64_t>(0xA000 + i);
                fill_pattern(b1.data(), b1.capacity(), tag);
                (void)b2;
                prom.set_value({std::move(b1), tag});
            });
            producer.join(); // Thread is dead and TlsGuard has run.
            orphan_buffers.push_back(fut.get());
        }

        for (auto& item : orphan_buffers) {
            verify_pattern(item.first.data(), item.first.capacity(), item.second);
            item.first.reset();
        }
    }

    // Case 2: Concurrent race between producer thread exit and consumer freeing blocks.
    for (int round = 0; round < 32; ++round) {
        std::vector<sypr::TensorBuffer> items(8);
        std::vector<std::thread> producers;
        for (int i = 0; i < 8; ++i) {
            std::promise<sypr::TensorBuffer> p;
            auto f = p.get_future();
            producers.emplace_back([&p] {
                auto b = sypr::TensorBuffer::allocate(2048);
                fill_pattern(b.data(), b.capacity(), 0xBEEFULL);
                p.set_value(std::move(b));
            });
            items[static_cast<size_t>(i)] = f.get();
        }
        std::thread consumer([&items] {
            for (auto& b : items) {
                verify_pattern(b.data(), b.capacity(), 0xBEEFULL);
                b.reset();
            }
        });
        for (auto& t : producers) t.join();
        consumer.join();
    }

    const int64_t blocks_after =
        sypr::detail::debug_live_os_blocks().load(std::memory_order_acquire);
    const int64_t shards_after =
        sypr::detail::debug_live_shards().load(std::memory_order_acquire);
    assert(blocks_after == blocks_before);
    assert(shards_after == shards_before);
    std::printf("[PASS] test_orphan_thread_exit\n");
}

void test_cache_caps_and_trim() {
    sypr::TensorPool::trim_current_thread();
    const uint32_t total = SYPR_POOL_MAX_BLOCKS_PER_BUCKET + 16U;
    std::vector<sypr::TensorBuffer> held;
    held.reserve(total);
    for (uint32_t i = 0; i < total; ++i) {
        held.push_back(sypr::TensorBuffer::allocate(1024));
    }
    held.clear();

    const auto stats = sypr::TensorPool::current_thread_stats();
    assert(stats.cached_blocks == SYPR_POOL_MAX_BLOCKS_PER_BUCKET);
    assert(stats.os_frees >= 16);

    sypr::TensorPool::trim_current_thread();
    const auto trimmed = sypr::TensorPool::current_thread_stats();
    assert(trimmed.cached_blocks == 0);
    assert(trimmed.cached_bytes == 0);
    std::printf("[PASS] test_cache_caps_and_trim\n");
}

void test_static_tensor_lifetime() {
    // This static TensorBuffer is destroyed during process teardown, AFTER main's TlsGuard.
    // The registered atexit_leak_check() verifies that orphan reclamation cleans it up.
    static sypr::TensorBuffer process_static_buf = sypr::TensorBuffer::allocate(512);
    assert(process_static_buf);
    fill_pattern(process_static_buf.data(), process_static_buf.capacity(), 0xCAFEBABEULL);
    std::printf("[PASS] test_static_tensor_lifetime (teardown checked at exit)\n");
}

void test_mt_stress() {
    constexpr int kWorkers = 8;
    constexpr int kIters = 1500;
    std::mutex mtx;
    std::vector<std::pair<sypr::TensorBuffer, uint64_t>> shared_bag;

    std::vector<std::thread> workers;
    workers.reserve(kWorkers);
    for (int tid = 0; tid < kWorkers; ++tid) {
        workers.emplace_back([tid, &mtx, &shared_bag] {
            for (int iter = 0; iter < kIters; ++iter) {
                const size_t sz = 256ULL + static_cast<size_t>((iter * 137 + tid * 31) % 65536);
                auto buf = sypr::TensorBuffer::allocate(sz);
                const uint64_t tag = (static_cast<uint64_t>(tid) << 32) | static_cast<uint64_t>(iter);
                fill_pattern(buf.data(), sz, tag);

                sypr::TensorBuffer swapped;
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    if (!shared_bag.empty()) {
                        swapped = std::move(shared_bag.back().first);
                        const uint64_t prev_tag = shared_bag.back().second;
                        shared_bag.pop_back();
                        verify_pattern(swapped.data(), sizeof(uint64_t), prev_tag);
                    }
                    shared_bag.emplace_back(buf, tag);
                }

                // Verify our original view remains valid after passing shallow copy to another thread.
                verify_pattern(buf.data(), sz, tag);
                if ((iter % 250) == 0) {
                    sypr::TensorPool::trim_current_thread();
                }
            }
        });
    }
    for (auto& w : workers) w.join();
    shared_bag.clear();
    std::printf("[PASS] test_mt_stress\n");
}

} // namespace

int main() {
    std::atexit(atexit_leak_check);

    test_bucket_math_and_alignment();
    test_same_thread_lifo_reuse();
    test_cross_thread_steady_state();
    test_cross_frame_async_and_views();
    test_orphan_thread_exit();
    test_cache_caps_and_trim();
    test_mt_stress();
    test_static_tensor_lifetime();
    return 0;
}
