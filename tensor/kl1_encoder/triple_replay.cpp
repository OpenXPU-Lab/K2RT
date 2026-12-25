#include "contract.h"
#include "host.h"

using namespace k2rt_matrix;
HostGeometry geometry;
HostTraffic traffic;
std::vector<HostRegion> readable, writable;

extern "C" {
void triple_scan(const float *, unsigned *, unsigned);
void triple_encode(const float *, const unsigned *, unsigned char *, unsigned char *, unsigned char *, void *,
                   unsigned, unsigned, unsigned);
void triple_sum(const float *, const float *, const float *, const float *, const float *, const float *, float *, unsigned);
}

template <class T> T *view(void *arena, std::size_t size, std::size_t offset, std::size_t bytes) {
    assert(offset % 64 == 0 && bytes % 64 == 0 && offset <= size && bytes <= size - offset);
    return reinterpret_cast<T *>(static_cast<unsigned char *>(arena) + offset);
}

template <class F> void execute(F call) {
    for (unsigned worker = workers; worker > 0; --worker) {
        geometry = {(worker - 1) / cores, (worker - 1) % cores, clusters, cores};
        call();
    }
}

extern "C" void replay_scan(void *arena, std::size_t size, std::size_t input, std::size_t stats, std::size_t elements) {
    const float *x = view<float>(arena, size, input, elements * sizeof(float));
    unsigned *partials = view<unsigned>(arena, size, stats, partial_bytes);
    readable = {{x, elements * sizeof(float)}};
    writable = {{partials, partial_bytes}};
    execute([&] { triple_scan(x, partials, elements); });
}

extern "C" void replay_triple(void *arena, std::size_t size, std::size_t input, std::size_t stats, std::size_t a,
                              std::size_t b, std::size_t c, std::size_t info, std::size_t k, std::size_t m,
                              std::size_t physical) {
    const std::size_t input_bytes = m * k * 4, plane_bytes = physical * k;
    const float *x = view<float>(arena, size, input, input_bytes);
    const unsigned *partials = view<unsigned>(arena, size, stats, partial_bytes);
    auto *h = view<unsigned char>(arena, size, a, plane_bytes);
    auto *l = view<unsigned char>(arena, size, b, plane_bytes);
    auto *t = view<unsigned char>(arena, size, c, plane_bytes);
    auto *meta = view<unsigned char>(arena, size, info, 256);
    readable = {{x, input_bytes}, {partials, partial_bytes}};
    writable = {{h, plane_bytes}, {l, plane_bytes}, {t, plane_bytes}, {meta, 256}};
    execute([&] { triple_encode(x, partials, h, l, t, meta, k, m, physical); });
}

extern "C" void replay_six(void *arena, std::size_t size, std::size_t a, std::size_t b, std::size_t c,
                           std::size_t d, std::size_t e, std::size_t f, std::size_t output, std::size_t elements) {
    const std::size_t bytes = elements * sizeof(float);
    const float *parts[]{view<float>(arena, size, a, bytes), view<float>(arena, size, b, bytes),
                         view<float>(arena, size, c, bytes), view<float>(arena, size, d, bytes),
                         view<float>(arena, size, e, bytes), view<float>(arena, size, f, bytes)};
    float *out = view<float>(arena, size, output, bytes);
    readable.clear();
    for (const auto *part : parts) readable.push_back({part, bytes});
    writable = {{out, bytes}};
    execute([&] { triple_sum(parts[0], parts[1], parts[2], parts[3], parts[4], parts[5], out, elements); });
}
