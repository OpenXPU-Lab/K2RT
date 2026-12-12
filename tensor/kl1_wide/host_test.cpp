#include "reference.hpp"
#include "../kl1_stacked/host.h"
#include <cstdio>

thread_local HostGeometry host_geometry;
thread_local StackedAudit stacked_audit;
extern "C" void wide_host_worker(const float *, const float *, const float *, float *, unsigned, unsigned, unsigned);

int main() {
    using namespace wide_reference;
    for (unsigned terms : {6u, 9u}) {
        for (const auto shape : {Shape{256, 1, terms}, Shape{256, 28, terms}, Shape{1024, 13, terms},
                                 Shape{2048, 28, terms}, Shape{6144, 28, terms}, Shape{2048, 32, terms},
                                 Shape{43680, 1, terms}, Shape{272, 3, terms}}) {
            const Fixture f(shape);
            Data output(f.expected.count + 32);
            constexpr float guard = -6791201.f;
            std::fill_n(output.get(), output.count, guard);
            float *y = output.get() + 16;
            stacked_audit = {{{{f.p.get(), f.p.bytes()}, {f.am.get(), f.am.bytes()}, {f.wm.get(), f.wm.bytes()}}},
                             {y, f.expected.bytes()}, 0, 0, 0, 0};
            for (unsigned worker = 0; worker < 64; ++worker) {
                host_geometry.cluster = worker / 16;
                host_geometry.core = worker % 16;
                wide_host_worker(f.p.get(), f.am.get(), f.wm.get(), y, shape.n, shape.m, shape.terms);
            }
            assert(std::memcmp(y, f.expected.get(), f.expected.bytes()) == 0);
            assert(stacked_audit.store_bytes == f.expected.bytes());
            for (unsigned i = 0; i < 16; ++i)
                assert(output[i] == guard && output[16 + f.expected.count + i] == guard);
            const auto stores = stacked_audit.stores;
            wide_host_worker(f.p.get(), f.am.get(), f.wm.get(), y, shape.n, 33, terms);
            wide_host_worker(f.p.get(), f.am.get(), f.wm.get(), y, shape.n, shape.m, 8);
            assert(stacked_audit.stores == stores);
            std::printf("N=%u M=%u terms=%u exact_words=%zu raw_read_bytes=%zu read_calls=%zu stores=%zu\n",
                        shape.n, shape.m, terms, f.expected.count, stacked_audit.load_bytes,
                        stacked_audit.loads, stacked_audit.stores);
        }
    }
}
