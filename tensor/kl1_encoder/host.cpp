#include "contract.h"
#include "host.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

using namespace k2rt_matrix;
HostGeometry geometry;
HostTraffic traffic;
std::vector<HostRegion> readable, writable;

extern "C" {
void matrix_scan(const float *, unsigned *, unsigned);
void matrix_encode(const float *, const unsigned *, unsigned char *, unsigned char *, ActivationMetadata *,
                   unsigned, unsigned, unsigned, unsigned);
void matrix_short(const float *, unsigned char *, unsigned char *, ActivationMetadata *, unsigned, unsigned, unsigned);
void matrix_sum(const float *, const float *, const float *, const float *, float *,
                unsigned, unsigned, unsigned, unsigned, unsigned);
}

template <class T> struct Guarded {
    std::vector<T> storage;
    const T guard;
    const std::size_t count;
    T *const data;

    Guarded(std::size_t length, T sentinel)
        : storage(length + 3 * 64 / sizeof(T), sentinel), guard(sentinel), count(length),
          data(storage.data() + (128 - reinterpret_cast<std::uintptr_t>(storage.data()) % 64) / sizeof(T)) {}

    HostRegion span() const { return {data, count * sizeof(T)}; }

    void verify() const {
        assert(std::all_of(storage.data(), static_cast<const T *>(data), [&](T value) { return value == guard; }));
        assert(std::all_of(static_cast<const T *>(data + count), storage.data() + storage.size(),
                           [&](T value) { return value == guard; }));
    }
};

template <class F> static HostTraffic run(std::initializer_list<HostRegion> reads,
                                          std::initializer_list<HostRegion> writes, F operation) {
    readable = reads;
    writable = writes;
    traffic = {};
    // Reverse order proves there is no dependence on other workers of the same dispatch.
    for (unsigned worker = workers; worker > 0; --worker) {
        geometry = {(worker - 1) / cores, (worker - 1) % cores, clusters, cores};
        operation();
    }
    readable.clear();
    writable.clear();
    return traffic;
}

static bool same(float a, float b) { return std::memcmp(&a, &b, sizeof(a)) == 0; }

static void activation(unsigned m, unsigned k, unsigned physical_m, unsigned levels, unsigned fixture, bool short_route) {
    const unsigned length = m * k, padded = physical_m * k;
    Guarded<float> input(length, -999.0f);
    Guarded<unsigned char> high(padded, 0xa5), low(padded, 0x5a);
    Guarded<unsigned> partials(workers * line_words, 0xccccccccU);
    ActivationMetadata metadata{};
    metadata.status = 99;
    std::mt19937 generator(82059);
    for (unsigned i = 0; i < length; ++i)
        input.data[i] = float(int(generator() % 20481) - 10240) / 1379.0f;
    if (fixture == 1) std::fill_n(input.data, length, -0.0f);
    if (fixture == 2) input.data[length - 1] = std::numeric_limits<float>::quiet_NaN();
    if (fixture == 3) for (unsigned i = 0; i < length; ++i) input.data[i] *= std::ldexp(1.0f, -120);
    if (fixture == 4) input.data[length - 1] = std::ldexp(1.0f, 126);
    if (fixture == 5) input.data[length - 1] = -std::ldexp(1.0f, 127);
    if (fixture == 6) input.data[length / 2] = -std::numeric_limits<float>::infinity();
    if (fixture == 7) std::fill_n(input.data, length, 4.0f);
    auto *const low_argument = levels == 2 ? low.data : nullptr;
    const HostRegion metadata_span{&metadata, sizeof(metadata)};
    std::size_t read_bytes = 0;
    HostTraffic emitted{};
    if (short_route) {
        assert(m == 1);
        emitted = run({input.span()}, {high.span(), low.span(), metadata_span}, [&] {
            matrix_short(input.data, high.data, low_argument, &metadata, k, physical_m, levels);
        });
        read_bytes = std::size_t((k + tile - 1) / tile) * k * sizeof(float);
    } else {
        const auto scan = run({input.span()}, {partials.span()}, [&] { matrix_scan(input.data, partials.data, length); });
        assert(scan.read_bytes == length * sizeof(float) && scan.write_bytes == partial_bytes);
        emitted = run({input.span(), partials.span()}, {high.span(), low.span(), metadata_span}, [&] {
            matrix_encode(input.data, partials.data, high.data, low_argument, &metadata, k, m, physical_m, levels);
        });
        read_bytes = workers * partial_bytes + (fixture == 2 || fixture == 5 || fixture == 6 ? 0 : length * sizeof(float));
    }
    assert(emitted.read_bytes == read_bytes && emitted.write_bytes == levels * padded + metadata_bytes);

    float observed_maximum = 0.0f;
    const float max_range = std::ldexp(1.0f, 126);
    for (unsigned i = 0; i < length; ++i) {
        const float absolute = std::fabs(input.data[i]);
        if (!std::isfinite(absolute) || absolute > max_range) {
            observed_maximum = std::numeric_limits<float>::infinity();
            break;
        }
        observed_maximum = std::max(observed_maximum, absolute);
    }
    const bool invalid = !std::isfinite(observed_maximum);
    const bool zero = observed_maximum == 0.0f;
    const float high_max = zero || invalid ? 1.0f : std::max(observed_maximum, std::ldexp(1.0f, -111));
    const float low_max = zero || invalid || levels == 1 ? 1.0f : high_max * (127.0f / 32000.0f);
    // The positive lower bound keeps the FP32 division normal even for subnormal inputs.
    const float high_step = high_max / 127.0f, low_step = low_max / 127.0f;
    const float high_reciprocal = 1.0f / high_step, low_reciprocal = 1.0f / low_step;
    assert(std::isnormal(high_step) && std::isnormal(low_step));
    assert(metadata.status == static_cast<unsigned>(invalid));
    for (unsigned lane = 0; lane < line_words; ++lane) {
        assert(same(metadata.maximum_high[lane], high_max));
        assert(same(metadata.maximum_low[lane], low_max));
    }
    assert(std::all_of(std::begin(metadata.reserved), std::end(metadata.reserved), [](unsigned value) { return value == 0; }));

    const auto rounded = [](float ratio) { return std::clamp(std::lround(ratio), -127l, 127l); };
    for (unsigned i = 0; i < padded; ++i) {
        const bool active = i < length && !invalid;
        const auto high_code = active ? rounded(input.data[i] * high_reciprocal) : 0l;
        const float decoded_high = float(high_code) * high_step;
        const float residual = active ? input.data[i] - decoded_high : 0.0f;
        const auto low_code = active ? rounded(residual * low_reciprocal) : 0l;
        assert(high.data[i] == static_cast<unsigned char>(high_code));
        assert(low.data[i] == (levels == 2 ? static_cast<unsigned char>(low_code) : low.guard));
        if (active && levels == 2) {
            const double error = double(residual) - double(low_code) * low_step;
            assert(std::abs(error) <= 0.5001 * low_step);
        }
    }
    for (const auto *view : {&high, &low}) view->verify();
    input.verify();
    partials.verify();
    std::printf("activation m=%u k=%u physical=%u levels=%u fixture=%u short=%u read=%zu written=%zu\n",
                m, k, physical_m, levels, fixture, unsigned(short_route), emitted.read_bytes, emitted.write_bytes);
}

static void sum(unsigned m, unsigned n, unsigned in_stride, unsigned out_stride, unsigned terms) {
    const std::size_t source_size = std::size_t(m - 1) * in_stride + n;
    const std::size_t output_size = std::size_t(m - 1) * out_stride + n;
    const Guarded<float> a(source_size, -1.5f), b(source_size, -2.5f),
        c(source_size, 9.0f), d(source_size, -5.0f), y(output_size, -999.0f);
    std::mt19937 generator(90172);
    for (const auto *view : {&a, &b, &c, &d})
        for (unsigned row = 0; row < m; ++row)
            for (unsigned j = 0; j < n; ++j)
                view->data[row * in_stride + j] = float(int(generator() % 64001) - 32000) / float(generator() % 179 + 1);
    a.data[0] = 1.0e20f;
    b.data[0] = -1.0e20f;
    c.data[0] = 1.0f;
    d.data[0] = -0.5f;
    if (n > 1) a.data[1] = -0.0f;
    const auto moved = run({a.span(), b.span(), c.span(), d.span()}, {y.span()}, [&] {
        matrix_sum(a.data, terms > 1 ? b.data : nullptr, terms > 1 ? c.data : nullptr, terms == 4 ? d.data : nullptr,
                   y.data, m, n, in_stride, out_stride, terms);
    });
    const unsigned tiles = m * ((n + tile - 1) / tile);
    assert(moved.reads == tiles * terms && moved.writes == tiles);
    assert(moved.read_bytes == std::size_t(m) * n * sizeof(float) * terms);
    assert(moved.write_bytes == std::size_t(m) * n * sizeof(float));
    for (unsigned row = 0; row < m; ++row) {
        for (unsigned j = 0; j < n; ++j) {
            const unsigned source = row * in_stride + j;
            float expected = a.data[source];
            if (terms >= 3) expected = (expected + b.data[source]) + c.data[source];
            if (terms == 4) expected += d.data[source];
            assert(same(expected, y.data[row * out_stride + j]));
        }
        if (row + 1 < m)
            for (unsigned j = n; j < out_stride; ++j) assert(same(y.data[row * out_stride + j], y.guard));
    }
    for (const auto *view : {&a, &b, &c, &d, &y}) view->verify();
    std::printf("sum m=%u n=%u from=%u to=%u terms=%u loads=%zu stores=%zu\n",
                m, n, in_stride, out_stride, terms, moved.reads, moved.writes);
}

int main() {
    for (unsigned levels : {1u, 2u}) {
        for (unsigned fixture = 0; fixture < 8; ++fixture) {
            activation(1, 2048, 32, levels, fixture, false);
            activation(1, 2048, 32, levels, fixture, true);
        }
        activation(1, 64, 1, levels, 0, true);
        activation(1, 2112, 32, levels, 0, false);
        activation(3, 64, 4, levels, 0, false);
        activation(5, 6144, 32, levels, 0, false);
        activation(28, 2048, 32, levels, 0, false);
        activation(28, 8192, 32, levels, 0, false);
        activation(32, 16384, 32, levels, 0, false);
    }
    for (unsigned terms : {1u, 3u, 4u}) {
        sum(1, 16, 16, 16, terms);
        sum(3, 256, 256, 256, terms);
        sum(5, 272, 288, 320, terms);
        sum(28, 2048, 2048, 2048, terms);
        sum(28, 8192, 8192, 8256, terms);
        sum(32, 16384, 16400, 16512, terms);
        sum(1, 130560, 131072, 131072, terms);
    }
    const auto invalid = run({}, {}, [] {
        matrix_scan(nullptr, nullptr, 63);
        matrix_encode(nullptr, nullptr, nullptr, nullptr, nullptr, 16448, 28, 32, 2);
        matrix_encode(nullptr, nullptr, nullptr, nullptr, nullptr, 2048, 33, 32, 2);
        matrix_encode(nullptr, nullptr, nullptr, nullptr, nullptr, 2048, 1, 32, 3);
        matrix_short(nullptr, nullptr, nullptr, nullptr, 2112, 32, 2);
        matrix_sum(nullptr, nullptr, nullptr, nullptr, nullptr, 1, 16, 16, 16, 2);
        matrix_sum(nullptr, nullptr, nullptr, nullptr, nullptr, 1, 16, 16, 17, 4);
        matrix_sum(nullptr, nullptr, nullptr, nullptr, nullptr, 1, 131088, 131088, 131088, 4);
    });
    assert(!invalid.reads && !invalid.writes);
    geometry = {0, 0, clusters, cores - 1};
    matrix_scan(nullptr, nullptr, 256);
    matrix_encode(nullptr, nullptr, nullptr, nullptr, nullptr, 2048, 1, 32, 2);
    matrix_short(nullptr, nullptr, nullptr, nullptr, 2048, 32, 2);
    matrix_sum(nullptr, nullptr, nullptr, nullptr, nullptr, 1, 16, 16, 16, 4);
    assert(!traffic.reads && !traffic.writes);
    std::puts("K2RT_MATRIX_HOST_PASS activation_cases=46 reconstruction_cases=21 invalid_cases=12");
}
