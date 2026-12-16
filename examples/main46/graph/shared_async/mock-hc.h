/* SPDX-License-Identifier: Apache-2.0 */
#pragma once
#include "ggml.h"
#include "ggml-backend.h"
#include <array>
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace k2rt_main41 {
inline void require(bool condition, const char * reason) {
    if (!condition) throw std::runtime_error(reason);
}
struct Runtime {
    std::atomic<unsigned> phase{0};
    bool decline{};
    unsigned fallback{};
    std::thread::id helper;
    unsigned hits{};
    bool hc_shared_try(unsigned, const float * x, float * y) {
        if (decline) return false;
        const auto id = std::this_thread::get_id();
        if (hits++ == 0) helper = id;
        require(id == helper, "shared helper changed within the graph");
        phase = 1;
        const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (phase != 2 && std::chrono::steady_clock::now() < end) std::this_thread::yield();
        require(phase == 2, "CPU routed node did not overlap ABI");
        for (unsigned i = 0; i < 2048; ++i) y[i] = x[i] * 2;
        return true;
    }
    void hc_shared(unsigned, unsigned, const float * x, float * y) {
        ++fallback;
        for (unsigned i = 0; i < 2048; ++i) y[i] = x[i] * 2;
    }
    int finish() { return 0; }
};
inline Runtime & runtime() {
    static Runtime r;
    return r;
}
}
