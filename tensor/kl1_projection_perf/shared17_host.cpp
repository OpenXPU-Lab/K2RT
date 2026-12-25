// SPDX-License-Identifier: Apache-2.0
#include "host_simd.h"

#include <algorithm>
#include <cstdlib>
#include <memory>

thread_local HostGeometry host_geometry;

using Original = void (*)(const unsigned char *, const float *, float *, unsigned, unsigned, unsigned, unsigned);
using Shared = void (*)(const unsigned char *, const unsigned char *, const float *, float *, unsigned, unsigned,
                        unsigned, unsigned);
extern "C" {
void original_decode(const unsigned char *, const float *, float *, unsigned, unsigned, unsigned, unsigned);
void original_prefill(const unsigned char *, const float *, float *, unsigned, unsigned, unsigned, unsigned);
void shared_decode(const unsigned char *, const unsigned char *, const float *, float *, unsigned, unsigned,
                   unsigned, unsigned);
void shared_prefill(const unsigned char *, const unsigned char *, const float *, float *, unsigned, unsigned,
                    unsigned, unsigned);
}

template<typename T>
static std::unique_ptr<T, decltype(&std::free)> buffer(std::size_t count) {
    const std::size_t bytes = (count * sizeof(T) + 63) & ~std::size_t(63);
    auto *allocation = static_cast<T *>(std::aligned_alloc(64, bytes));
    assert(allocation);
    return {allocation, &std::free};
}

static void compare(unsigned n, unsigned k, unsigned tokens, unsigned pitch, bool tiny) {
    const std::size_t weight_count = std::size_t(n) * k;
    const std::size_t scale_count = weight_count / 16;
    const std::size_t source_count = std::size_t(tokens) * k;
    const std::size_t output_count = std::size_t(tokens - 1) * pitch + n;
    auto original = buffer<unsigned char>(weight_count + scale_count);
    auto shared = buffer<unsigned char>(weight_count + scale_count);
    auto source = buffer<float>(source_count);
    auto baseline = buffer<float>(output_count);
    auto candidate = buffer<float>(output_count);
    auto *scales = shared.get() + weight_count;
    auto *original_bytes = original.get();
    for (std::size_t index = 0; index < weight_count / 1024; ++index) {
        unsigned char *q = shared.get() + 1024 * index;
        unsigned char *s = scales + 64 * index;
        for (std::size_t i = 0; i < 1024; ++i) q[i] = static_cast<unsigned char>(i * 29U ^ index * 37U);
        for (unsigned i = 0; i < 32; ++i) {
            const unsigned short pattern = static_cast<unsigned short>((i & 1U ? 0x8000U : 0U) + 0x2000U +
                                                                        (i * 37U + index * 19U) % 0x800);
            s[2*i] = static_cast<unsigned char>(pattern);
            s[2*i+1] = static_cast<unsigned char>(pattern >> 8);
        }
        std::memcpy(original_bytes + 1088 * index, s, 64);
        std::memcpy(original_bytes + 1088 * index + 64, q, 1024);
    }
    for (std::size_t i = 0; i < source_count; ++i)
        source.get()[i] = static_cast<float>(static_cast<int>((i * 313U) % 1103U) - 551) / 512.f;
    if (tiny) source.get()[2*k/3] = 0x1p-100f;
    const Original old_kernel = tokens == 1 ? original_decode : original_prefill;
    const Shared new_kernel = tokens == 1 ? shared_decode : shared_prefill;
    std::memset(baseline.get(), 0xa5, output_count*4);
    std::memset(candidate.get(), 0xa5, output_count*4);

    const auto geometry = [&](const void *weight, float *output) {
        return HostGeometry{0, 0, {weight, weight_count + scale_count}, {source.get(), source_count*4},
                            {output, output_count*4}, 0, 0};
    };
    host_geometry = geometry(original.get(), baseline.get());
    for (unsigned worker = 0; worker < 64; ++worker) {
        host_geometry.cluster = worker / 16;
        host_geometry.core = worker % 16;
        old_kernel(original.get(), source.get(), baseline.get(), n, k, tokens, pitch);
    }
    const std::size_t baseline_reads = host_geometry.reads;
    assert(host_geometry.writes == std::size_t(n / 32) * tokens);
    host_geometry = geometry(shared.get(), candidate.get());
    for (unsigned worker = 0; worker < 64; ++worker) {
        host_geometry.cluster = worker / 16;
        host_geometry.core = worker % 16;
        new_kernel(shared.get(), scales, source.get(), candidate.get(), n, k, tokens, pitch);
    }
    assert(host_geometry.writes == std::size_t(n / 32) * tokens);
    assert(host_geometry.reads == baseline_reads + std::size_t(n / 32) * (k / 128));
    assert(std::memcmp(baseline.get(), candidate.get(), output_count * 4) == 0);
}

int main() {
    compare(256, 2048, 1, 512, false);
    compare(128, 6144, 1, 130560, true);
    compare(256, 2048, 3, 384, true);
    compare(128, 6144, 28, 2048, false);
}
