// Minimal runnable reference matching the audio alg + enqueue/future thread pool +
// shallow-copy Tensor + cross-frame async model architecture.
#include "sypr_pool/tensor_pool.hpp"

#include <cassert>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <future>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace demo {

// Minimal enqueue/future thread pool representing the user's alg internal thread pool.
class ThreadPool {
public:
    explicit ThreadPool(size_t num_threads) {
        workers_.reserve(num_threads);
        for (size_t i = 0; i < num_threads; ++i) {
            workers_.emplace_back([this] { worker_loop(); });
        }
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    template <typename F>
    auto enqueue(F&& fn) -> std::future<std::invoke_result_t<F>> {
        using R = std::invoke_result_t<F>;
        auto task = std::make_shared<std::packaged_task<R()>>(std::forward<F>(fn));
        auto fut = task->get_future();
        {
            std::lock_guard<std::mutex> lk(mtx_);
            tasks_.emplace_back([task] { (*task)(); });
        }
        cv_.notify_one();
        return fut;
    }

private:
    void worker_loop() {
        for (;;) {
            std::function<void()> job;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_.wait(lk, [this] { return stop_ || !tasks_.empty(); });
                if (stop_ && tasks_.empty()) return;
                job = std::move(tasks_.front());
                tasks_.pop_front();
            }
            job();
        }
    }

    std::mutex mtx_;
    std::condition_variable cv_;
    std::deque<std::function<void()>> tasks_;
    std::vector<std::thread> workers_;
    bool stop_{false};
};

// Drop-in reference Tensor: replaces raw pointer + is_view/owner flags with
// sypr::TensorBuffer storage_ + void* data_ offset view.
class Tensor {
public:
    Tensor() noexcept = default;

    static Tensor allocate(size_t bytes) {
        Tensor t;
        t.storage_ = sypr::TensorBuffer::allocate(bytes);
        t.data_ = t.storage_.data();
        t.bytes_ = t.data_ ? bytes : 0;
        return t;
    }

    // Wrap external non-owned memory (e.g., audio hardware ring buffer).
    static Tensor from_external(void* external_ptr, size_t bytes) noexcept {
        Tensor t;
        t.data_ = external_ptr;
        t.bytes_ = bytes;
        return t;
    }

    // Shallow copy (replaces operator= with view flag, zero dangling risk).
    Tensor(const Tensor&) noexcept = default;
    Tensor& operator=(const Tensor&) noexcept = default;
    Tensor(Tensor&& o) noexcept
        : storage_(std::move(o.storage_)),
          data_(std::exchange(o.data_, nullptr)),
          bytes_(std::exchange(o.bytes_, 0)) {}
    Tensor& operator=(Tensor&& o) noexcept {
        if (this != &o) {
            storage_ = std::move(o.storage_);
            data_ = std::exchange(o.data_, nullptr);
            bytes_ = std::exchange(o.bytes_, 0);
        }
        return *this;
    }
    ~Tensor() = default;

    // Offset sub-slice sharing the same refcounted backing block.
    Tensor slice(size_t offset_bytes, size_t sub_bytes) const noexcept {
        assert(offset_bytes + sub_bytes <= bytes_);
        Tensor sub;
        sub.storage_ = storage_;
        sub.data_ = static_cast<uint8_t*>(data_) + offset_bytes;
        sub.bytes_ = sub_bytes;
        return sub;
    }

    // Copy-on-Write helper before mutating a potentially shared Tensor in-place.
    void ensure_unique() {
        if (!storage_ || !storage_.unique()) {
            Tensor fresh = allocate(bytes_);
            if (bytes_ > 0 && data_) {
                std::memcpy(fresh.data_, data_, bytes_);
            }
            *this = std::move(fresh);
        }
    }

    float* floats() noexcept { return static_cast<float*>(data_); }
    const float* floats() const noexcept { return static_cast<const float*>(data_); }
    size_t bytes() const noexcept { return bytes_; }

private:
    sypr::TensorBuffer storage_;
    void* data_{nullptr};
    size_t bytes_{0};
};

class AudioAlg {
public:
    AudioAlg() : pool_(3) {}

    ~AudioAlg() {
        // Drain pending async work before shutting down thread pool.
        for (auto& fut : async_history_) {
            if (fut.valid()) (void)fut.get();
        }
    }

    void warmup(int frames = 4) {
        std::vector<float> dummy(512, 0.25f);
        for (int i = 0; i < frames; ++i) {
            Tensor in = Tensor::from_external(dummy.data(), dummy.size() * sizeof(float));
            (void)process(in, i);
        }
        // Wait for warmup async tasks so steady-state counters start clean.
        for (auto& fut : async_history_) {
            if (fut.valid()) (void)fut.get();
        }
        async_history_.clear();
    }

    Tensor process(const Tensor& input_pcm, int frame_idx) {
        // 1. Two parallel AI models allocated on worker threads.
        auto branch_a = pool_.enqueue([input_pcm] {
            Tensor out = Tensor::allocate(input_pcm.bytes());
            const float* src = input_pcm.floats();
            float* dst = out.floats();
            const size_t n = input_pcm.bytes() / sizeof(float);
            for (size_t i = 0; i < n; ++i) dst[i] = src[i] * 0.5f;
            return out;
        });

        auto branch_b = pool_.enqueue([input_pcm] {
            Tensor out = Tensor::allocate(input_pcm.bytes());
            const float* src = input_pcm.floats();
            float* dst = out.floats();
            const size_t n = input_pcm.bytes() / sizeof(float);
            for (size_t i = 0; i < n; ++i) dst[i] = src[i] * 1.5f;
            return out;
        });

        Tensor a = branch_a.get();
        Tensor b = branch_b.get();

        // 2. Serial downstream model consumes a & b on another worker and returns merged tensor.
        auto merged_fut = pool_.enqueue([a = std::move(a), b = std::move(b)] {
            Tensor out = Tensor::allocate(a.bytes());
            const size_t n = a.bytes() / sizeof(float);
            for (size_t i = 0; i < n; ++i) {
                out.floats()[i] = a.floats()[i] + b.floats()[i];
            }
            return out;
        });
        Tensor merged = merged_fut.get();

        // 3. Cross-frame async model holds a shallow view of `merged` across frames.
        Tensor async_view = merged.slice(0, merged.bytes() / 2);
        async_history_.push_back(pool_.enqueue([async_view, frame_idx] {
            float acc = 0.0f;
            const size_t n = async_view.bytes() / sizeof(float);
            for (size_t i = 0; i < n; ++i) acc += async_view.floats()[i];
            return acc + static_cast<float>(frame_idx) * 0.0f;
        }));
        if (async_history_.size() > 2) {
            (void)async_history_.front().get();
            async_history_.pop_front();
        }

        // Shallow copy return; caller and async task safely share ownership until both release.
        return merged;
    }

    uint64_t sum_worker_os_allocs() {
        std::mutex m;
        std::condition_variable cv;
        size_t arrived = 0;
        std::vector<std::future<uint64_t>> futs;
        for (size_t i = 0; i < 3; ++i) {
            futs.push_back(pool_.enqueue([&] {
                {
                    std::unique_lock<std::mutex> lk(m);
                    if (++arrived == 3) {
                        cv.notify_all();
                    } else {
                        cv.wait(lk, [&] { return arrived == 3; });
                    }
                }
                return sypr::TensorPool::current_thread_stats().os_allocs;
            }));
        }
        uint64_t sum = 0;
        for (auto& f : futs) sum += f.get();
        return sum;
    }

private:
    ThreadPool pool_;
    std::deque<std::future<float>> async_history_;
};

} // namespace demo

int main() {
    demo::AudioAlg alg;
    alg.warmup(16);
    const uint64_t allocs_after_warmup = alg.sum_worker_os_allocs();

    std::vector<float> pcm(512, 1.0f);
    for (int frame = 0; frame < 50; ++frame) {
        demo::Tensor in = demo::Tensor::from_external(pcm.data(), pcm.size() * sizeof(float));
        demo::Tensor out = alg.process(in, frame);
        assert(out.floats()[0] == 2.0f);
    }

    const uint64_t allocs_after_run = alg.sum_worker_os_allocs();
    std::printf("Worker OS allocs after warmup: %llu\n",
                static_cast<unsigned long long>(allocs_after_warmup));
    std::printf("Worker OS allocs after 50 frames: %llu\n",
                static_cast<unsigned long long>(allocs_after_run));
    return 0;
}
