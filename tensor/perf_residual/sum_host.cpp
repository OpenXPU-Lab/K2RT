#include "sum_host.h"

#include <array>
#include <cstdio>
#include <random>
#include <vector>

thread_local HostGeometry host_geometry;
thread_local SumBuffers sum_buffers;
extern "C" void residual_sum_worker(const float *, const float *, const float *, const float *,
                                    float *, unsigned, unsigned);

int main() {
    std::mt19937 random(321);
    constexpr unsigned guard = 16;
    for (unsigned size : {16u, 272u, 2048u, 16384u, 57344u, 57360u}) {
        std::array<std::vector<float>, 4> operands;
        for (auto &input : operands) {
            input.resize(size);
            for (auto &element : input)
                element = float(int(random() % 4097) - 2048) / float((random() % 79) + 1);
        }
        for (unsigned terms : {3u, 4u}) {
            std::vector<float> output(size + guard * 2, -9999.0f);
            float *y = output.data() + guard;
            const std::size_t bytes = size * sizeof(float);
            sum_buffers = {{operands[0].data(), bytes}, {operands[1].data(), bytes},
                           {operands[2].data(), bytes}, {operands[3].data(), bytes}, {y, bytes}, 0, 0};
            for (unsigned worker = 0; worker < 64; ++worker) {
                host_geometry.cluster = worker / 16;
                host_geometry.core = worker % 16;
                residual_sum_worker(operands[0].data(), operands[1].data(), operands[2].data(),
                                    operands[3].data(), y, size, terms);
            }
            for (unsigned i = 0; i < size; ++i) {
                float sum = operands[0][i];
                for (unsigned term = 1; term < terms; ++term) sum += operands[term][i];
                assert(std::memcmp(&sum, &y[i], sizeof(float)) == 0);
            }
            for (unsigned i = 0; i < guard; ++i) {
                assert(output[i] == -9999.0f);
                assert(output[guard + size + i] == -9999.0f);
            }
            const auto chunks = (size + 255) / 256;
            assert(sum_buffers.stores == chunks && sum_buffers.loads == chunks * terms);
            std::printf("elements=%u terms=%u loads=%zu stores=%zu\n", size, terms, sum_buffers.loads, sum_buffers.stores);
        }
    }
}
