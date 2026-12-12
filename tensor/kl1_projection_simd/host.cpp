#include "host.h"

thread_local HostGeometry host_geometry;
using Projection = void (*)(const unsigned char *, const float *, float *, unsigned, unsigned, unsigned);
extern "C" {
void simd_decode_worker(const unsigned char *, const float *, float *, unsigned, unsigned, unsigned);
void simd_prefill_worker(const unsigned char *, const float *, float *, unsigned, unsigned, unsigned);
void simd_prefill_packed_worker(const unsigned char *, const float *, float *, unsigned, unsigned, unsigned);
}

extern "C" void host_simd_projection(unsigned variant, const unsigned char *w, const float *x, float *y,
                                      unsigned n, unsigned k, unsigned t, std::size_t *counts) {
    const Projection kernels[]{simd_decode_worker, simd_prefill_worker, simd_prefill_packed_worker};
    assert(variant < sizeof(kernels) / sizeof(kernels[0]));
    const auto physical_t = variant == 2 ? (t + 7) / 8 * 8 : t;
    host_geometry = {0, 0, {w, std::size_t(n) * k / 32 * 34}, {x, std::size_t(physical_t) * k * 4},
                     {y, std::size_t(t) * n * 4}, 0, 0};
    for (unsigned worker = 0; worker < 64; ++worker) {
        host_geometry.cluster = worker / 16;
        host_geometry.core = worker % 16;
        kernels[variant](w, x, y, n, k, t);
    }
    counts[0] = host_geometry.reads;
    counts[1] = host_geometry.writes;
}
