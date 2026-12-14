// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

namespace k2rt_bridge38 {

enum class Mode { off, observe, route };
enum class Projection { reject, stream_m1, community_gemm };

inline Mode mode() {
    static const Mode result = [] {
        const char * value = std::getenv("K2RT_BRIDGE38");
        if (!value || std::strcmp(value, "0") == 0) return Mode::off;
        if (std::strcmp(value, "observe") == 0) return Mode::observe;
        if (std::strcmp(value, "route") == 0) return Mode::route;
        std::fputs("K2RT38_REJECT invalid_mode\n", stderr);
        std::abort();
    }();
    return result;
}

inline Projection select(std::int64_t m, std::int64_t k, std::int64_t n) {
    const bool known = (k == 2048 && (n == 256 || n == 2048 || n == 5632)) ||
                       (k == 5632 && n == 2048) ||
                       (k == 4096 && (n == 4096 || n == 11008)) ||
                       (k == 11008 && n == 4096);
    if (!known || m < 1 || m > 512) return Projection::reject;
    return m == 1 ? Projection::stream_m1 : Projection::community_gemm;
}

inline bool pair_shape(std::int64_t k, std::int64_t n) {
    return (k == 2048 && n == 5632) || (k == 4096 && n == 11008);
}

inline const char * phase() {
    const char * value = std::getenv("K200_PROFILE_PHASE");
    for (const char * allowed : {"model", "context", "clear", "warmup.pp", "warmup.tg", "pp", "tg", "cleanup", "state_check"}) {
        if (value && std::strcmp(value, allowed) == 0) return allowed;
    }
    return "other";
}

[[noreturn]] inline void reject(const char * reason, const char * name, int pd,
                               std::int64_t m = 0, std::int64_t k = 0, std::int64_t n = 0) {
    std::fprintf(stderr, "K2RT38_REJECT reason=%s name=%s pd=%d m=%lld k=%lld n=%lld\n", reason,
                 name, pd, (long long) m, (long long) k, (long long) n);
    std::fflush(stderr);
    std::abort();
}

} // namespace k2rt_bridge38
