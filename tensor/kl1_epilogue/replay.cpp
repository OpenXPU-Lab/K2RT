#include "../kl1_encoder/host.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <random>
#include <string>

HostGeometry geometry;
HostTraffic traffic;
std::vector<HostRegion> readable, writable;

extern "C" {
void legacy_scalar(const float *, const float *, float *, unsigned);
void ep_scalar(const float *, const float *, float *, unsigned);
void ep_vector(const float *, const float *, float *, unsigned);
void k2rt_v03_ops_dma_spans(const void *, std::size_t, const void *, std::size_t, const void *, std::size_t,
                          const void *, std::size_t);
}

constexpr unsigned width = 6144;
constexpr float sentinel = 9173.0f;

struct Buffer {
    std::vector<float> storage;
    float *data;
    unsigned size;
    explicit Buffer(unsigned elements) : storage(elements + 48, sentinel), size(elements) {
        data = storage.data() + (128 - reinterpret_cast<std::uintptr_t>(storage.data()) % 64) / 4;
    }
    HostRegion span() const { return {data, size * sizeof(float)}; }
    void verify() const {
        for (const float *p = storage.data(); p < data; ++p) assert(*p == sentinel);
        for (const float *p = data + size; p < storage.data() + storage.size(); ++p) assert(*p == sentinel);
    }
};

static void read(Buffer &buffer, const std::string &file) {
    std::ifstream stream(file, std::ios::binary);
    stream.read(reinterpret_cast<char *>(buffer.data), buffer.span().bytes);
    assert(stream.gcount() == std::streamsize(buffer.span().bytes));
    assert(stream.peek() == std::char_traits<char>::eof());
}

static std::uint32_t bit(float value) {
    std::uint32_t word;
    std::memcpy(&word, &value, 4);
    return word;
}

static void replay(const std::string &tag, unsigned elements, const std::string &root = {}) {
    const unsigned rows = (elements + width - 1) / width;
    const unsigned padded = rows * width;
    Buffer a(padded), b(padded), original(padded), scalar(elements), vector(elements);
    if (!root.empty()) {
        read(a, root + "/" + tag + "-gate.f32");
        read(b, root + "/" + tag + "-up.f32");
    } else {
        std::mt19937 rng(603717);
        for (unsigned i = 0; i < elements; ++i) {
            a.data[i] = float(int(rng() % 640001) - 320000) / 6471.0f;
            b.data[i] = float(int(rng() % 3915) - 1900) / 619.0f;
        }
        constexpr float inf = std::numeric_limits<float>::infinity();
        const float exceptions[]{0.0f, -0.0f, -1000, -88, -87, -86.99f, -64, -63.99f, 64, 86.99f, 87, 88,
                                 std::numeric_limits<float>::denorm_min(), -std::numeric_limits<float>::min(),
                                 inf, -inf, std::numeric_limits<float>::quiet_NaN()};
        for (unsigned i = 0; i < elements && i < sizeof(exceptions) / sizeof(exceptions[0]); ++i) a.data[i] = exceptions[i];
        if (elements > 18) b.data[18] = inf;
    }
    k2rt_v03_ops_dma_spans(a.data, a.span().bytes, b.data, b.span().bytes, nullptr, 0, original.data, original.span().bytes);
    legacy_scalar(a.data, b.data, original.data, rows);
    readable = {{a.data, elements * sizeof(float)}, {b.data, elements * sizeof(float)}};
    const auto compare = [&](const char *name, Buffer &out, auto kernel) {
        writable = {out.span()};
        traffic = {};
        for (unsigned worker = 64; worker > 0; --worker) {
            geometry = {(worker - 1) / 16, (worker - 1) % 16, 4, 16};
            kernel(a.data, b.data, out.data, elements);
        }
        for (unsigned i = 0; i < elements; ++i) {
            if (bit(original.data[i]) != bit(out.data[i])) {
                std::fprintf(stderr, "%s %s mismatch %u: gate=%08x up=%08x got=%08x reference=%08x\n", tag.c_str(),
                             name, i, bit(a.data[i]), bit(b.data[i]), bit(out.data[i]), bit(original.data[i]));
                assert(false && "bitwise mismatch");
            }
        }
        const unsigned tile = elements <= 16384 ? 64 : 128;
        assert(traffic.writes == (elements + tile - 1) / tile && traffic.reads == 2 * traffic.writes);
        assert(traffic.read_bytes == 8 * elements && traffic.write_bytes == 4 * elements);
        out.verify();
        std::printf("%s %s elements=%u mismatched=0 loads=%zu stores=%zu\n", tag.c_str(), name, elements, traffic.reads, traffic.writes);
    };
    compare("scalar", scalar, ep_scalar);
    compare("vector", vector, ep_vector);
    a.verify();
    b.verify();
    original.verify();
}

int main(int argc, char **argv) {
    assert(argc == 2);
    replay("decode", width, argv[1]);
    replay("prefill", 28 * width, argv[1]);
    for (unsigned n : {16u, 272u, 6144u, 12304u, 16384u, 16400u, 57360u, 172032u})
        replay("generic", n);
    readable.clear();
    writable.clear();
    for (unsigned dim : {0u, 17u, (1u << 22) + 16u}) {
        ep_scalar(nullptr, nullptr, nullptr, dim);
        ep_vector(nullptr, nullptr, nullptr, dim);
    }
    geometry = {0, 0, 4, 15};
    ep_scalar(nullptr, nullptr, nullptr, 16);
    ep_vector(nullptr, nullptr, nullptr, 16);
    std::puts("K2RT_SILU_HOST_EXACT_PASS real_cases=2 generic_cases=8 variants=2 rejected_calls=8");
}
