#include "reference.hpp"
#include "../kl1_stacked/host.h"
#include <cstdio>

thread_local HostGeometry host_geometry;
thread_local StackedAudit stacked_audit;
extern "C" void merge_worker(const float *, const float *, const float *, const float *, const float *,
                             float *, float *, float *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned);

int main() {
    using namespace merge_reference;
    constexpr float guard = -6791201.f;
    for (auto widths : {std::array<unsigned, 3>{2048, 256, 256}, {32, 96, 160}, {1056, 448, 64}}) {
        for (unsigned rows : {1u, 13u, 28u, 32u}) {
            for (auto mode : {std::array<unsigned, 2>{2, 6}, {3, 6}, {3, 9}}) {
                Fixture f(Shape{rows, mode[0], mode[1], widths});
                Data y(f.output.count + 32);
                float *output = y.get() + 16;
                const size_t scale_slot = mode[0] * scale_words;
                std::fill_n(y.get(), y.count, guard);
                stacked_audit = {{{{f.raw.get(), f.raw.bytes()}, {f.as.get(), f.as.bytes()}, {f.ws.get(), f.ws.bytes()}}},
                                  {output, f.output.bytes()}, 0, 0, 0, 0};
                for (unsigned worker = 0; worker < 64; ++worker) {
                    host_geometry.cluster = worker / 16;
                    host_geometry.core = worker % 16;
                    merge_worker(f.raw.get(), f.as.get(), f.ws.get(), f.ws.get() + scale_slot,
                                 f.ws.get() + 2 * scale_slot, output, output + f.shape.output_offset(1),
                                 output + f.shape.output_offset(2), rows, mode[0], mode[1],
                                 widths[0], widths[1], widths[2]);
                }
                assert(std::memcmp(f.output.get(), output, f.output.bytes()) == 0);
                assert(stacked_audit.store_bytes == f.output.bytes());
                for (unsigned i = 0; i < 16; ++i)
                    assert(y[i] == guard && y[16 + f.output.count + i] == guard);
                const auto bytes = stacked_audit.store_bytes;
                for (auto invalid : {Shape{0, 3, 9, widths}, {33, 3, 9, widths}, {rows, 2, 9, widths},
                                     {rows, 3, 8, widths}, {rows, 3, 9, {32, 129, 64}},
                                     {rows, 3, 9, {32, 0, 64}}, {rows, 3, 9, {32768, 32768, 32}}})
                    merge_worker(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                 invalid.rows, invalid.planes, invalid.terms,
                                 invalid.widths[0], invalid.widths[1], invalid.widths[2]);
                assert(stacked_audit.store_bytes == bytes);
                std::printf("N=%u,%u,%u rows=%u weight_planes=%u terms=%u exact_words=%zu\n",
                            widths[0], widths[1], widths[2], rows, mode[0], mode[1], f.output.count);
            }
        }
    }
    std::puts("K2RT_MERGE7_HOST_BITS_PASS");
}
