#include "fixture.h"
#include "../kl1_projection_simd/host.h"

#include <algorithm>
#include <cstdio>
#include <string>

thread_local HostGeometry host_geometry;

using Kernel = void (*)(const unsigned char *, const float *, float *, unsigned, unsigned, unsigned, unsigned);
#define ENTRY(name) extern "C" void name(const unsigned char *, const float *, float *, unsigned, unsigned, unsigned, unsigned)
ENTRY(k2rt_v04_q8_simd_v2_decode);
ENTRY(k2rt_ctl_decode_workers16);
ENTRY(k2rt_ctl_decode_workers32);
ENTRY(k2rt_ctl_decode_reuse);
ENTRY(k2rt_ctl_decode_decoded);
ENTRY(k2rt_ctl_decode_dup);
ENTRY(k2rt_v04_q8_simd_v2_prefill);
ENTRY(k2rt_ctl_prefill_workers16);
ENTRY(k2rt_ctl_prefill_workers32);
ENTRY(k2rt_ctl_prefill_reuse);
ENTRY(k2rt_ctl_prefill_decoded);
ENTRY(k2rt_ctl_prefill_dup);
#undef ENTRY

namespace {
using namespace controls;

struct Check {
    const char *label;
    Kernel decode, prefill;
    unsigned workers;
    bool compact;
};

constexpr Check checks[] = {
    {"full", k2rt_v04_q8_simd_v2_decode, k2rt_v04_q8_simd_v2_prefill, 64, false},
    {"workers16", k2rt_ctl_decode_workers16, k2rt_ctl_prefill_workers16, 16, false},
    {"workers32", k2rt_ctl_decode_workers32, k2rt_ctl_prefill_workers32, 32, false},
    {"reuse", k2rt_ctl_decode_reuse, k2rt_ctl_prefill_reuse, 64, true},
    {"decoded", k2rt_ctl_decode_decoded, k2rt_ctl_prefill_decoded, 64, true},
    {"dup", k2rt_ctl_decode_dup, k2rt_ctl_prefill_dup, 64, false},
};

void replay(const Fixture &fixture, const Check &arm) {
    const auto shape = fixture.shape;
    const auto &w = fixture.encoding(arm.label), &x = fixture.x;
    std::vector<uint8_t> y(fixture.expected.size(), poison);
    host_geometry = {0, 0, {w.data() + guard, w.size() - 2 * guard}, {x.data() + guard, x.size() - 2 * guard},
                     {y.data() + guard, y.size() - 2 * guard}, 0, 0};
    const auto fn = shape.t == 1 ? arm.decode : arm.prefill;
    for (unsigned id = 0; id < 64; ++id) {
        host_geometry.cluster = id / 16;
        host_geometry.core = id % 16;
        fn(w.data() + guard, reinterpret_cast<const float *>(x.data() + guard),
           reinterpret_cast<float *>(y.data() + guard), shape.n, shape.k, shape.t, shape.pitch());
    }
    const auto group_count = shape.group_count(), tiles = shape.tile_count();
    const auto weight_reads = group_count * (arm.compact ? 1 : tiles);
    const auto x_reads = shape.t != 1 ? group_count * tiles * 4 * shape.t : shape.k > 2048 ? group_count * tiles :
                                        std::min<size_t>(group_count, arm.workers);
    require(host_geometry.reads == weight_reads + x_reads && host_geometry.writes == group_count * shape.t,
            "logical read or write count changed");
    require(y == fixture.expected, "full ordered output or guard mismatch");
    std::printf("n=%u k=%u t=%u repeated=%d arm=%s gm_reads=%zu gm_writes=%zu verified_words=%u\n", shape.n, shape.k,
                shape.t, fixture.repeated, arm.label, host_geometry.reads, host_geometry.writes, shape.n * shape.t);
}
}  // namespace

int main() {
    for (const Shape shape : {Shape{1024, 256, 1}, Shape{1024, 256, 8}, Shape{256, 2048, 1}, Shape{256, 2048, 28},
                              Shape{256, 6144, 1}, Shape{256, 6144, 16}}) {
        for (const bool repeated : {false, true}) {
            const Fixture fixture(shape, repeated);
            for (const auto &arm : checks) if (!arm.compact || repeated) replay(fixture, arm);
        }
    }
    std::puts("K2RT PROJECTION CONTROLS HOST REPLAY PASS");
}
