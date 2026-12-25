#include "../kl1_projection_simd/host.h"

thread_local HostGeometry host_geometry;
extern "C" {
void simd_v2_decode_worker(const unsigned char *, const float *, float *, unsigned, unsigned, unsigned, unsigned);
void simd_v2_prefill_worker(const unsigned char *, const float *, float *, unsigned, unsigned, unsigned, unsigned);
}

extern "C" void host_simd_v2_projection(const unsigned char *w, const float *x, float *y,
                                         unsigned n, unsigned k, unsigned t, unsigned pitch) {
    auto kernel = t == 1 ? simd_v2_decode_worker : simd_v2_prefill_worker;
    host_geometry = {0, 0, {w, std::size_t(n) * k / 32 * 34}, {x, std::size_t(t) * k * 4},
                     {y, (std::size_t(t - 1) * pitch + n) * 4}, 0, 0};
    for (unsigned worker = 0; worker < 64; ++worker) {
        host_geometry.cluster = worker / 16;
        host_geometry.core = worker % 16;
        kernel(w, x, y, n, k, t, pitch);
    }
    assert(host_geometry.writes == std::size_t(t) * n / 32);
}
