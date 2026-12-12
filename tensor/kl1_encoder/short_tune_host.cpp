#include "contract.h"
#include "host.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>

using namespace k2rt_matrix;
HostGeometry geometry;
HostTraffic traffic;
std::vector<HostRegion> readable, writable;

template <class T> struct Guarded {
    std::vector<T> buffer;
    T *data;
    T sentinel;
    unsigned count;

    Guarded(unsigned length, T value) : buffer(length + 192 / sizeof(T), value), sentinel(value), count(length) {
        data = buffer.data() + (128 - reinterpret_cast<std::uintptr_t>(buffer.data()) % 64) / sizeof(T);
    }
    HostRegion span() const { return {data, count * sizeof(T)}; }
    void verify() const {
        for (const T *p = buffer.data(); p < data; ++p) assert(*p == sentinel);
        for (const T *p = data + count; p < buffer.data() + buffer.size(); ++p) assert(*p == sentinel);
    }
};

static bool same(float a, float b) { return std::memcmp(&a, &b, sizeof(a)) == 0; }

extern "C" void matrix_short_radix(const float *, unsigned char *, unsigned char *, ActivationMetadata *,
                                   unsigned, unsigned, unsigned);
extern "C" void matrix_scan(const float *, unsigned *, unsigned);
extern "C" void matrix_encode_lean(const float *, const unsigned *, unsigned char *, unsigned char *, ActivationMetadata *,
                                   unsigned, unsigned, unsigned, unsigned, unsigned);
extern "C" void matrix_encode_radix(const float *, const unsigned *, unsigned char *, unsigned char *, ActivationMetadata *,
                                    unsigned, unsigned, unsigned, unsigned, unsigned);

template <class F> static void reverse_workers(F operation) {
    for (unsigned worker = workers; worker > 0; --worker) {
        geometry = {(worker - 1) / cores, (worker - 1) % cores, clusters, cores};
        operation();
    }
}

static void radix_fixture(unsigned k, unsigned physical, unsigned fixture) {
    const unsigned padded = k * physical;
    Guarded<float> x(k, -987.0f);
    Guarded<unsigned char> high(padded, 0xa5), low(padded, 0x5a);
    ActivationMetadata metadata{};
    std::mt19937 rng(283713);
    for (unsigned i = 0; i < k; ++i) x.data[i] = float(int(rng() % 32513) - 16256) / 1392.0f;
    if (fixture == 1) std::fill_n(x.data, k, -0.0f);
    if (fixture == 2) {
        // Hmax = 127 and inverse = 256 exactly. Include both rounding tie directions.
        for (unsigned i = 0; i < k; ++i) x.data[i] = float(int(i * 31 % 65025) - 32512 + 0.5) / 256.0f;
        x.data[0] = -127.0f;
        x.data[k - 1] = 127.0f;
    }
    if (fixture == 3) x.data[k - 1] = std::numeric_limits<float>::infinity();
    if (fixture == 4) for (unsigned i = 0; i < k; ++i) x.data[i] *= std::ldexp(1.0f, -121);
    if (fixture == 5) x.data[k - 1] = -std::ldexp(1.0f, 126);
    readable = {x.span()};
    writable = {high.span(), low.span(), {&metadata, sizeof(metadata)}};
    traffic = {};
    reverse_workers([&] {
        matrix_short_radix(x.data, high.data, low.data, &metadata, k, physical, 2);
    });
    float maximum = 0.0f;
    for (unsigned i = 0; i < k; ++i) maximum = std::max(maximum, std::fabs(x.data[i]));
    const bool invalid = !std::isfinite(maximum) || maximum > std::ldexp(1.0f, 126);
    const bool zero = maximum == 0.0f;
    const float h = invalid || zero ? 1.0f : std::max(maximum, std::ldexp(1.0f, -111));
    const float l = invalid || zero ? 1.0f : std::ldexp(h, -8);
    assert(metadata.status == unsigned(invalid));
    for (unsigned i = 0; i < line_words; ++i) {
        assert(same(metadata.maximum_high[i], h));
        assert(same(metadata.maximum_low[i], l));
    }
    assert(std::all_of(std::begin(metadata.reserved), std::end(metadata.reserved), [](unsigned v) { return v == 0; }));
    const float inverse = 32512.0f / h;
    double max_step_error = 0.0;
    for (unsigned i = 0; i < padded; ++i) {
        const bool active = i < k && !invalid;
        const int composite = active ? static_cast<int>(std::nearbyint(x.data[i] * inverse)) : 0;
        const int upper = static_cast<int>(std::floor((double(composite) + 128.0) / 256.0));
        const int lower = std::max(-127, composite - upper * 256);
        assert(high.data[i] == static_cast<unsigned char>(upper));
        assert(low.data[i] == static_cast<unsigned char>(lower));
        if (active && !zero) {
            const double exact_in_steps = double(x.data[i]) / (double(h) / 32512.0);
            max_step_error = std::max(max_step_error, std::abs(exact_in_steps - (upper * 256 + lower)));
        }
    }
    assert(max_step_error <= 1.503);
    assert(traffic.read_bytes == std::size_t((k + tile - 1) / tile) * k * 4);
    assert(traffic.write_bytes == 2 * padded + metadata_bytes);
    x.verify();
    high.verify();
    low.verify();
    std::printf("radix k=%u physical=%u fixture=%u loads=%zu stores=%zu max_step_error=%.7g\n",
                k, physical, fixture, traffic.reads, traffic.writes, max_step_error);
}

static void encode_fixture(unsigned m, unsigned k, unsigned physical, unsigned prezero, bool radix) {
    const unsigned logical = m * k, padded = physical * k;
    Guarded<float> x(logical, -1000.0f);
    Guarded<unsigned char> hi(padded, 0x55), lo(padded, 0xcd);
    Guarded<unsigned> partials(partial_bytes / 4, 0x9f9f9f9fU);
    ActivationMetadata metadata{};
    std::mt19937 rng(4045);
    for (unsigned i = 0; i < logical; ++i) x.data[i] = float(int(rng() % 67303) - 33651) / 9231.0f;
    if (prezero) {
        std::fill(hi.data + logical, hi.data + padded, 0);
        std::fill(lo.data + logical, lo.data + padded, 0);
    }
    readable = {x.span()};
    writable = {partials.span()};
    reverse_workers([&] { matrix_scan(x.data, partials.data, logical); });
    readable = {x.span(), partials.span()};
    writable = {{hi.data, prezero ? logical : padded}, {lo.data, prezero ? logical : padded}, {&metadata, sizeof(metadata)}};
    traffic = {};
    reverse_workers([&] {
        const auto encoder = radix ? matrix_encode_radix : matrix_encode_lean;
        encoder(x.data, partials.data, hi.data, lo.data, &metadata, k, m, physical, 2, prezero);
    });
    float high_max = 0.0f;
    for (unsigned i = 0; i < logical; ++i) high_max = std::max(high_max, std::fabs(x.data[i]));
    const float low_max = radix ? std::ldexp(high_max, -8) : high_max * (127.0f / 32000.0f);
    const float step_high = high_max / 127.0f, step_low = low_max / 127.0f;
    const float inv_high = 1.0f / step_high, inv_low = radix ? 32512.0f / high_max : 1.0f / step_low;
    for (unsigned lane = 0; lane < 16; ++lane) {
        assert(same(high_max, metadata.maximum_high[lane]));
        assert(same(low_max, metadata.maximum_low[lane]));
    }
    assert(metadata.status == 0);
    for (unsigned i = 0; i < logical; ++i) {
        int h, l;
        if (radix) {
            const int rounded = static_cast<int>(std::nearbyint(x.data[i] * inv_low));
            h = static_cast<int>(std::floor((rounded + 128.0) / 256.0));
            l = std::max(-127, rounded - h * 256);
        } else {
            h = std::clamp(int(std::lround(x.data[i] * inv_high)), -127, 127);
            const float residual = x.data[i] - float(h) * step_high;
            l = std::clamp(int(std::lround(residual * inv_low)), -127, 127);
        }
        assert(static_cast<unsigned char>(h) == hi.data[i] && static_cast<unsigned char>(l) == lo.data[i]);
    }
    for (unsigned i = logical; i < padded; ++i) assert(hi.data[i] == 0 && lo.data[i] == 0);
    const unsigned chunk = m <= 2 ? 128u : 256u;
    const unsigned active = std::min(workers, (logical + chunk - 1) / chunk);
    const unsigned stats = std::min(workers, (logical + tile - 1) / tile);
    assert(traffic.read_bytes == 4 * logical + 64 * active * stats);
    assert(traffic.write_bytes == 2 * (prezero ? logical : padded) + metadata_bytes);
    x.verify();
    hi.verify();
    lo.verify();
    partials.verify();
    std::printf("encode m=%u k=%u physical=%u prezero=%u radix=%u read=%zu write=%zu\n",
                m, k, physical, prezero, unsigned(radix), traffic.read_bytes, traffic.write_bytes);
}

int main() {
    for (unsigned k : {64u, 192u, 256u, 320u, 1024u, 2048u})
        for (unsigned fixture = 0; fixture < 6; ++fixture)
            radix_fixture(k, k == 64 ? 1u : 32u, fixture);
    for (unsigned prezero : {0u, 1u}) {
        for (bool radix : {false, true}) {
            encode_fixture(1, 2048, 32, prezero, radix);
            encode_fixture(1, 6144, 32, prezero, radix);
            encode_fixture(1, 8192, 32, prezero, radix);
            encode_fixture(2, 320, 32, prezero, radix);
            encode_fixture(28, 8192, 32, prezero, radix);
            encode_fixture(32, 16384, 32, prezero, radix);
        }
    }
    std::puts("K2RT_MATRIX_TUNE_HOST_PASS short_radix_cases=36 generic_cases=24 exact_short_replay=true");
}
