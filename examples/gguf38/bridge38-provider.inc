// SPDX-License-Identifier: Apache-2.0
// Included in the owner TU, before its namespace kunlun declaration.
#include "bridge38-policy.h"
#include <map>
#include <string>
#include <tuple>

namespace {

using Bridge38Key = std::tuple<std::string, std::string, int, int, int, int>;
struct Bridge38DispatchCounts {
    std::map<Bridge38Key, std::uint64_t> counts;
    ~Bridge38DispatchCounts() {
        for (const auto & item : counts) {
            const auto & key = item.first;
            std::fprintf(stderr, "K2RT38_DISPATCH phase=%s path=%s pd=%d m=%d k=%d n=%d count=%llu\n",
                         std::get<0>(key).c_str(), std::get<1>(key).c_str(), std::get<2>(key),
                         std::get<3>(key), std::get<4>(key), std::get<5>(key), (unsigned long long) item.second);
        }
    }
};

void bridge38_finished(const char * path, int pd, int m, int k, int n, unsigned completed = 1) {
    if (k2rt_bridge38::mode() == k2rt_bridge38::Mode::off) return;
    // The owner runtime mutex serializes every caller.
    static Bridge38DispatchCounts log;
    log.counts[{k2rt_bridge38::phase(), path, pd, m, k, n}] += completed;
}

} // namespace
