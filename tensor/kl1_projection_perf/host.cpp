#include "host_simd.h"

extern "C" {
void perf_decode_worker(const unsigned char *, const float *, float *, unsigned, unsigned, unsigned, unsigned);
void perf_prefill_worker(const unsigned char *, const float *, float *, unsigned, unsigned, unsigned, unsigned);
}

extern "C" void host_perf_projection(const unsigned char *w, const float *x, float *y,
                                     unsigned n, unsigned k, unsigned t, unsigned pitch, std::size_t *counts) {
    const auto kernel = t == 1 ? perf_decode_worker : perf_prefill_worker;
#if K2RT_PERF_BFCODE
    constexpr unsigned weight_block_bytes = 66;
#else
    constexpr unsigned weight_block_bytes = 34;
#endif
    host_geometry = {0, 0, {w, std::size_t(n) * k / 32 * weight_block_bytes}, {x, std::size_t(t) * k * 4},
                     {y, (std::size_t(t - 1) * pitch + n) * 4}, 0, 0};
    for (unsigned worker = 0; worker < 64; ++worker) {
        host_geometry.cluster = worker / 16;
        host_geometry.core = worker % 16;
        kernel(w, x, y, n, k, t, pitch);
    }
    counts[0] = host_geometry.reads;
    counts[1] = host_geometry.writes;
}
