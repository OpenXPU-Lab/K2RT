/* SPDX-License-Identifier: Apache-2.0 */
#pragma once
#include "hc-shared46.h"
#include <chrono>
#include <condition_variable>
#include <thread>
#include <utility>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <future>

namespace k2rt46_shared_async {
using Clock = std::chrono::steady_clock;
using Row = std::array<float, 2048>;
using k2rt_main41::require;
inline bool enabled() {
    const auto * value = std::getenv("K2RT46_SHARED_ASYNC");
    return value && std::strcmp(value, "1") == 0;
}
inline long long ns(Clock::time_point value) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(value.time_since_epoch()).count();
}
struct Job {
    unsigned layer{};
    uint64_t ticket{};
    Row x{}, y{};
    Clock::time_point cpu_begin{}, abi_begin{}, abi_end{};
    bool submitted{};
};
// One helper per graph, started only when an eligible node actually executes.
class Worker {
    std::mutex mutex_;
    std::condition_variable wake_;
    std::packaged_task<void()> next_;
    std::thread thread_;
    bool stopping_ = false;

    void run() {
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            wake_.wait(lock, [&] { return stopping_ || next_.valid(); });
            if (stopping_) return;
            auto work = std::move(next_);
            lock.unlock();
            work();
            lock.lock();
        }
    }

public:
    template<class F>
    std::future<void> submit(F && function) {
        std::packaged_task<void()> work(std::forward<F>(function));
        auto future = work.get_future();
        const std::lock_guard<std::mutex> lock(mutex_);
        require(!stopping_ && !next_.valid(), "shared helper has pending work");
        if (!thread_.joinable()) thread_ = std::thread([this] { run(); });
        next_ = std::move(work);
        wake_.notify_one();
        return future;
    }

    ~Worker() {
        if (!thread_.joinable()) return;
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        wake_.notify_one();
        thread_.join();
    }
};

struct GraphScope;
inline thread_local GraphScope * active = nullptr;
inline std::mutex lease;
inline uint64_t sequence = 0;
struct GraphScope {
    std::unique_lock<std::mutex> lock{lease, std::defer_lock};
    std::future<void> pending;
    Job job;
    Clock::time_point deadline{};
    Worker worker;

    explicit GraphScope(ggml_backend_sched_t sched) {
        if (!enabled()) return;
        for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
            auto backend = ggml_backend_sched_get_backend(sched, i);
            GGML_ASSERT(ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_CPU);
        }
        GGML_ASSERT(!active && lock.try_lock());
        active = this;
    }
    void wait() {
        if (pending.wait_until(deadline) != std::future_status::ready) {
            GGML_ABORT("MAIN46 shared async deadline; owner state unknown");
        }
        pending.get();
        require(job.abi_end <= deadline, "shared ABI returned beyond its deadline");
    }
    ~GraphScope() {
        if (!lock.owns_lock()) return;
        active = nullptr;
        if (pending.valid()) {
            try {
                wait();
            } catch (const std::exception & e) {
                const int status = k2rt_main41::runtime().finish();
                GGML_ABORT("MAIN46 abandoned shared async: %s close_status=%d", e.what(), status);
            }
            GGML_ABORT("K46 ASYNC_SHARED_ABANDON ticket=%llu",
                    static_cast<unsigned long long>(job.ticket));
        }
    }
};
inline void launch(ggml_tensor * dst, int ith, int nth, void * opaque) {
    if (ith) return;
    try {
        require(active && nth > 0 && !active->pending.valid(), "invalid shared async launch");
        auto & job = active->job;
        job.layer = *static_cast<const unsigned *>(opaque);
        require(sequence != UINT64_MAX, "shared async ticket exhausted");
        job.ticket = ++sequence;
        ggml_backend_tensor_get(dst->src[0], job.x.data(), 0, sizeof(Row));
        for (float x : job.x) require(std::isfinite(x), "non-finite shared input");
        ggml_backend_tensor_set(dst, job.x.data(), 0, sizeof(Row));
        ggml_backend_tensor_set(dst, &job.ticket, sizeof(Row), sizeof(job.ticket));
        active->deadline = Clock::now() + std::chrono::seconds(30);
        active->pending = active->worker.submit([&job] {
            job.abi_begin = Clock::now();
            job.submitted = k2rt_main41::runtime().hc_shared_try(job.layer, job.x.data(), job.y.data());
            job.abi_end = Clock::now();
        });
        job.cpu_begin = Clock::now();
    } catch (const std::exception & e) {
        GGML_ABORT("MAIN46 shared async launch: %s", e.what());
    }
}
inline void join(ggml_tensor * dst, int ith, int nth, void * opaque) {
    if (ith) return;
    const auto cpu_end = Clock::now();
    bool joined = false;
    try {
        require(active && nth > 0 && active->pending.valid(), "missing shared async job");
        auto & job = active->job;
        uint64_t ticket{};
        ggml_backend_tensor_get(dst->src[0], &ticket, sizeof(Row), sizeof(ticket));
        require(job.ticket == ticket && job.layer == *static_cast<const unsigned *>(opaque), "shared async ticket mismatch");
        try {
            active->wait();
        } catch (...) {
            joined = true;
            throw;
        }
        joined = true;
        if (!job.submitted) k2rt_main41::runtime().hc_shared(job.layer, 2, job.x.data(), job.y.data());
        for (float y : job.y) require(std::isfinite(y), "non-finite shared output");
        ggml_backend_tensor_set(dst, job.y.data(), 0, sizeof(Row));
        std::fprintf(stderr,
                "K46 ASYNC_SHARED layer=%u ticket=%llu submitted=%d cpu_begin=%lld cpu_end=%lld abi_begin=%lld abi_end=%lld\n",
                job.layer, static_cast<unsigned long long>(ticket), job.submitted,
                ns(job.cpu_begin), ns(cpu_end), ns(job.abi_begin), ns(job.abi_end));
    } catch (const std::exception & e) {
        const int status = joined ? k2rt_main41::runtime().finish() : -1;
        GGML_ABORT("MAIN46 shared async join: %s close_status=%d", e.what(), status);
    }
}
inline unsigned * layer_index(unsigned layer) {
    static auto layers = [] {
        std::array<unsigned, 40> result{};
        for (unsigned i = 0; i < result.size(); ++i) result[i] = i;
        return result;
    }();
    GGML_ASSERT(layer < layers.size());
    return &layers[layer];
}
inline ggml_tensor * launch_node(ggml_context * ctx, ggml_tensor * x, unsigned layer) {
    ggml_tensor * args[] = {x};
    return ggml_custom_4d(ctx, GGML_TYPE_F32, 2050, 1, 1, 1, args, 1, launch, 1, layer_index(layer));
}
inline ggml_tensor * join_node(ggml_context * ctx, ggml_tensor * ticket, ggml_tensor * moe, unsigned layer) {
    ggml_tensor * args[] = {ticket, moe};
    return ggml_custom_4d(ctx, GGML_TYPE_F32, 2048, 1, 1, 1, args, 2, join, 1, layer_index(layer));
}
}
