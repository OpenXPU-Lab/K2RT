#include "integer_crt.hpp"
#include "../perf_residual/sum_host.h"

#include <array>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

thread_local HostGeometry host_geometry;
thread_local SumBuffers sum_buffers;
extern "C" void crt_merge_worker(const float *, const float *, const float *, const float *, int *, unsigned);

int main() {
    namespace crt = k2rt::kl1_crt;
    constexpr unsigned k = 2048, guard = 16;
    constexpr int bound = k * 128 * 128, poison = -7999;
    const crt::Plan plan(k);
    assert(plan.factors.size() == 4 && plan.product == 72865351);
    std::mt19937 random(987231);
    for (const unsigned elements : {16u, 272u, 256u * 64u, 256u * 64u + 16u, 65536u}) {
        std::array<std::vector<float>, 4> input;
        for (auto &values : input) values.resize(elements);
        std::vector<int> expected(elements);
        for (unsigned element = 0; element < elements; ++element) {
            const int integer = element < 2 ? (element ? bound : -bound) : int(random() % (2 * bound + 1)) - bound;
            expected[element] = integer;
            for (size_t i = 0; i < input.size(); ++i) {
                const int prime = plan.factors[i].modulus;
                const int limit = int(k) * (prime / 2) * (prime / 2);
                const int modulus = crt::positive_mod(integer, prime);
                // Choose input nearest the positive or negative per-modulo dot bound.
                int residue = limit - crt::positive_mod(limit - modulus, prime);
                if (element % 2) residue = -limit + crt::positive_mod(modulus + limit, prime);
                input[i][element] = float(residue);
            }
        }
        // Fractional perturbations below 0.5 must decode back to the same integer.
        input[3][0] += 0.25f;
        input[3][1] -= 0.25f;
        // Each bad word must produce the out-of-range INT32 sentinel.
        constexpr int invalid = std::numeric_limits<int>::min();
        input[0][2] = std::numeric_limits<float>::quiet_NaN();
        input[1][3] = std::numeric_limits<float>::infinity();
        input[2][4] = 120.5f;
        input[3][5] = float(int(k) * 6 * 6 + 1);
        for (unsigned i = 2; i < 6; ++i) expected[i] = invalid;

        std::vector<int> output(elements + 2 * guard, poison);
        int *y = output.data() + guard;
        const size_t bytes = elements * sizeof(float);
        sum_buffers = {{input[0].data(), bytes}, {input[1].data(), bytes},
                       {input[2].data(), bytes}, {input[3].data(), bytes}, {y, bytes}, 0, 0};
        for (unsigned worker = 0; worker < 64; ++worker) {
            host_geometry.cluster = worker / 16;
            host_geometry.core = worker % 16;
            crt_merge_worker(input[0].data(), input[1].data(), input[2].data(), input[3].data(), y, elements);
        }
        for (unsigned i = 0; i < elements; ++i) assert(y[i] == expected[i]);
        for (unsigned i = 0; i < guard; ++i)
            assert(output[i] == poison && output[guard + elements + i] == poison);
        const auto chunks = (elements + 255) / 256;
        assert(sum_buffers.loads == 4 * chunks && sum_buffers.stores == chunks);
        std::printf("CRT device source replay elements=%u verified=%u loads=%zu stores=%zu\n",
                    elements, elements, sum_buffers.loads, sum_buffers.stores);
    }
}
