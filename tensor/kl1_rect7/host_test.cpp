#include "reference.hpp"
#include "../kl1_stacked/host.h"
#include <cstdio>

thread_local HostGeometry host_geometry{};
thread_local StackedAudit stacked_audit{};
extern "C" void rect_host_worker(const float *, const float *, const float *, float *,
                                  unsigned, unsigned, unsigned);

int main() {
    using namespace rect_reference;
    const Shape cases[]{{16, 1, 1}, {256, 1, 1}, {2048, 1, 1}, {6144, 1, 1}, {32640, 1, 1},
                        {1024, 1, 3}, {2048, 1, 3}, {1024, 13, 1}, {2048, 28, 1},
                        {6144, 28, 1}, {2048, 32, 1}};
    for (const auto s : cases) {
        const Fixture f(s);
        Data result(f.expected.count);
        std::fill_n(result.get(), result.count, std::numeric_limits<float>::quiet_NaN());
        stacked_audit = {{{{f.p.get(), f.p.bytes()}, {f.am.get(), f.am.bytes()}, {f.wm.get(), f.wm.bytes()}}},
                         {result.get(), result.bytes()}, 0, 0, 0, 0};
        for (unsigned cluster = 0; cluster < rect::clusters; ++cluster) {
            for (unsigned core = 0; core < rect::cores; ++core) {
                host_geometry.cluster = cluster;
                host_geometry.core = core;
                rect_host_worker(f.p.get(), f.am.get(), f.wm.get(), result.get(), s.n, s.rows, s.folds);
            }
        }
        assert(std::memcmp(result.get(), f.expected.get(), result.bytes()) == 0);
        assert(stacked_audit.store_bytes == result.bytes());
        assert(stacked_audit.loads > stacked_audit.stores);
        const auto access_count = stacked_audit.loads + stacked_audit.stores;
        host_geometry = {};
        rect_host_worker(f.p.get(), f.am.get(), f.wm.get(), result.get(), s.n, s.rows, 2);
        rect_host_worker(f.p.get(), f.am.get(), f.wm.get(), result.get(), s.n + 1, s.rows, s.folds);
        rect_host_worker(f.p.get(), f.am.get(), f.wm.get(), result.get(), s.n, 0, s.folds);
        assert(access_count == stacked_audit.loads + stacked_audit.stores);
        std::printf("rect_host_pass n=%u rows=%u folds=%u exact=%zu loads=%zu stores=%zu\n",
                    s.n, s.rows, s.folds, result.count, stacked_audit.loads, stacked_audit.stores);
    }
}
