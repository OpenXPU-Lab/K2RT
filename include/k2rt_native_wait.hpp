#pragma once
#include "k2rt_native_arena.h"
#include <algorithm>
#include <chrono>
#include <thread>

namespace k2rt {
// BUSY with an empty output permits another open. A published handle must
// always return to its caller for cleanup, including partial failure.
inline k2rt_status native_arena_open_until(
        uint64_t bytes, k2rt_native_arena** out, std::chrono::steady_clock::time_point deadline,
        unsigned& attempts) {
    using clock = std::chrono::steady_clock;
    attempts = 0;
    if (!out || *out) return K2RT_INVALID;
    do {
        ++attempts;
        k2rt_status rc = k2rt_native_arena_open_kl1(bytes, out);
        if (rc != K2RT_BUSY || *out) return rc;
        auto now = clock::now();
        if (now >= deadline) break;
        std::this_thread::sleep_until(std::min(deadline, now + std::chrono::milliseconds(2)));
    } while (clock::now() < deadline);
    return K2RT_BUSY;
}
}
