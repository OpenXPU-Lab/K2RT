#include "reference.hpp"
#include "host.h"

#include <cmath>
#include <cstdio>

thread_local HostGeometry host_geometry;
thread_local StackedAudit stacked_audit;
extern "C" void stacked_host_worker(const float *, const float *, const float *, float *, unsigned, unsigned, unsigned);

int main() {
    using namespace stacked_reference;
    for (unsigned terms : {6u, 9u}) {
        for (const auto &shape : {Shape{256, 1, terms}, Shape{2048, 1, terms}, Shape{6144, 1, terms},
                                  Shape{1024, 3, terms}, Shape{2048, 3, terms}, Shape{14560, 3, terms},
                                  Shape{43680, 1, terms}}) {
            Fixture f(shape);
            Data output(shape.n + 32);
            std::fill_n(output.get(), output.count, -6791201.f);
            float *y = output.get() + 16;
            stacked_audit = {{{{f.p.get(), f.p.bytes()}, {f.am.get(), f.am.bytes()}, {f.wm.get(), f.wm.bytes()}}},
                             {y, shape.n * sizeof(float)}, 0, 0, 0, 0};
            for (unsigned worker = 0; worker < 64; ++worker) {
                host_geometry.cluster = worker / 16;
                host_geometry.core = worker % 16;
                stacked_host_worker(f.p.get(), f.am.get(), f.wm.get(), y, shape.n, shape.folds, shape.terms);
            }
            assert(std::memcmp(y, f.expected.get(), f.expected.bytes()) == 0);
            assert(stacked_audit.store_bytes == f.expected.bytes());
            for (unsigned i = 0; i < 16; ++i)
                assert(output[i] == -6791201.f && output[16 + shape.n + i] == -6791201.f);
            const auto bytes_before = stacked_audit.store_bytes;
            stacked_host_worker(f.p.get(), f.am.get(), f.wm.get(), y, shape.n, 2, terms);
            stacked_host_worker(f.p.get(), f.am.get(), f.wm.get(), y, shape.n, shape.folds, 8);
            assert(stacked_audit.store_bytes == bytes_before);
            std::printf("N=%u F=%u terms=%u exact_words=%zu raw_read_bytes=%zu read_calls=%zu stores=%zu\n",
                        shape.n, shape.folds, terms, f.expected.count, stacked_audit.load_bytes,
                        stacked_audit.loads, stacked_audit.stores);
        }
    }
}
