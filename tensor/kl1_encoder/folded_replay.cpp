#include "contract.h"
#include "host.h"

using namespace k2rt_matrix;
HostGeometry geometry;
HostTraffic traffic;
std::vector<HostRegion> readable, writable;

extern "C" void matrix_folded(const float *, const float *, const float *, const float *, const float *, const float *,
                              float *, unsigned);

static float *view(void *arena, std::size_t size, std::size_t offset, std::size_t bytes) {
    assert(offset % 64 == 0 && bytes % 64 == 0 && offset <= size && bytes <= size - offset);
    return reinterpret_cast<float *>(static_cast<unsigned char *>(arena) + offset);
}

extern "C" void replay_folded(void *arena, std::size_t size, std::size_t a, std::size_t b, std::size_t c,
                              std::size_t d, std::size_t e, std::size_t f, std::size_t output, std::size_t word) {
    const unsigned n = (word & 65535) * 32, m = (word >> 16) & 255, fold = word >> 24;
    const unsigned physical_n = n * fold;
    const std::size_t input_bytes = 32 * physical_n * sizeof(float), out_bytes = m * n * sizeof(float);
    const float *p[]{view(arena, size, a, input_bytes), view(arena, size, b, input_bytes),
                     view(arena, size, c, input_bytes), view(arena, size, d, input_bytes),
                     view(arena, size, e, input_bytes), view(arena, size, f, input_bytes)};
    auto *y = view(arena, size, output, out_bytes);
    readable.clear();
    for (const float *part : p) {
        for (unsigned row = 0; row < m * fold; ++row)
            readable.push_back({part + row * physical_n, physical_n * sizeof(float)});
    }
    writable.clear();
    for (unsigned row = 0; row < m; ++row) writable.push_back({y + row * n, n * sizeof(float)});
    traffic = {};
    for (unsigned worker = workers; worker > 0; --worker) {
        geometry = {(worker - 1) / cores, (worker - 1) % cores, clusters, cores};
        matrix_folded(p[0], p[1], p[2], p[3], p[4], p[5], y, word);
    }
    const unsigned tile = m * n <= 8192 ? 32 : 128;
    const unsigned writes = m * ((n + tile - 1) / tile);
    assert(traffic.reads == writes * fold * 6 && traffic.writes == writes);
    assert(traffic.read_bytes == out_bytes * fold * fold * 6 && traffic.write_bytes == out_bytes);

    readable.clear();
    writable.clear();
    const unsigned invalid[] = {0, (2U << 24) | 64, (1U << 24) | (1U << 16) | 64,
                                (9U << 24) | (1U << 16) | 64, (3U << 24) | (11U << 16) | 64,
                                (8U << 24) | (1U << 16) | 513};
    for (const unsigned bad : invalid)
        matrix_folded(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, bad);
    geometry = {0, 0, clusters, cores - 1};
    matrix_folded(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, word);
}
