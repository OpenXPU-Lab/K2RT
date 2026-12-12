#include "device_plan.hpp"
#include "device_mock.h"

#include <algorithm>
#include <cstdio>
#include <random>

thread_local HostGeometry host_geometry;
thread_local CrtBuffers crt_buffers;
extern "C" void crt_merge_generic_worker(const float *, const float *, const float *, const float *,
                                         const float *, int *, const k2rt_crt_device::Plan *, unsigned);

int main() {
    namespace crt = k2rt::kl1_crt;
    constexpr unsigned guard = 16;
    constexpr int poison = -7999;
    std::mt19937 random(762398);
    for (unsigned k : {128u, 2048u, 6144u, 8192u}) {
        const crt::Plan plan(k);
        auto wire = crt::device_plan(plan, k);
        const int bound = static_cast<int>(wire.dot_bound);
        for (const unsigned elements : {16u, 272u, 16384u, 16400u, 65536u}) {
            std::array<std::vector<float>, k2rt_crt_device::max_factors> values;
            for (auto &v : values) v.resize(elements);
            std::vector<int> expected(elements);
            for (unsigned i = 0; i < elements; ++i) {
                const int integer = i < 2 ? (i ? bound : -bound) : int(random() % (2 * bound + 1)) - bound;
                expected[i] = integer;
                for (unsigned m = 0; m < wire.count; ++m) {
                    const int prime = plan.factors[m].modulus;
                    const int limit = static_cast<int>(wire.factors[m].dot_bound);
                    const int mod = crt::positive_mod(integer, prime);
                    int residue = limit - crt::positive_mod(limit - mod, prime);
                    if (i % 2) residue = -limit + crt::positive_mod(mod + limit, prime);
                    values[m][i] = float(residue);
                }
            }
            const unsigned last = wire.count - 1;
            values[last][0] += 0.25f;
            values[last][1] -= 0.25f;
            values[0][2] = std::numeric_limits<float>::quiet_NaN();
            values[0][3] = std::numeric_limits<float>::infinity();
            values[0][4] = 120.5f;
            values[last][5] = float(wire.factors[last].dot_bound + 1);
            for (unsigned i = 2; i < 6; ++i) expected[i] = k2rt_crt_device::invalid;

            std::vector<int> result(elements + 2 * guard, poison);
            int *out = result.data() + guard;
            crt_buffers = {};
            for (unsigned p = 0; p < wire.count; ++p)
                crt_buffers.input[p] = {values[p].data(), elements * sizeof(float)};
            crt_buffers.input[5] = {&wire, sizeof(wire)};
            crt_buffers.output = {out, elements * sizeof(int)};
            for (unsigned worker = 0; worker < 64; ++worker) {
                host_geometry.cluster = worker / 16;
                host_geometry.core = worker % 16;
                crt_merge_generic_worker(values[0].data(), values[1].data(), values[2].data(),
                                         values[3].data(), values[4].data(), out, &wire, elements);
            }
            for (unsigned i = 0; i < elements; ++i) assert(out[i] == expected[i]);
            for (unsigned i = 0; i < guard; ++i)
                assert(result[i] == poison && result[guard + elements + i] == poison);
            const unsigned chunks = (elements + 255) / 256;
            assert(crt_buffers.stores == chunks && crt_buffers.reads == chunks * wire.count + std::min(64u, chunks));
            std::printf("CRT generic source replay k=%u factors=%u elements=%u verified=%u\n",
                        k, wire.count, elements, elements);
        }
    }
}
