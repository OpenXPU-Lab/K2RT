#include "../kl1_encoder/host.h"

#include <cstdio>
#include <fstream>
#include <limits>
#include <random>
#include <string>

HostGeometry geometry;
HostTraffic traffic;
std::vector<HostRegion> readable, writable;

extern "C" {
void old_rms(const float *, const float *, float *, unsigned);
void rms_scalar(const float *, const float *, float *, unsigned, unsigned);
void rms_vector(const float *, const float *, float *, unsigned, unsigned);
void k2rt_v03_ops_dma_spans(const void *, std::size_t, const void *, std::size_t, const void *, std::size_t,
                          const void *, std::size_t);
}

constexpr float sentinel = -9182.0f;

struct Buffer {
    std::vector<float> storage;
    float *const data;
    unsigned count;
    explicit Buffer(unsigned elements) : storage(elements + 48, sentinel),
        data(storage.data() + (128 - reinterpret_cast<std::uintptr_t>(storage.data()) % 64) / 4), count(elements) {}
    void verify() const {
        for (const float *p = storage.data(); p < data; ++p) assert(*p == sentinel);
        for (const float *p = data + count; p < storage.data() + storage.size(); ++p) assert(*p == sentinel);
    }
};

static void read(Buffer &buffer, const std::string &file) {
    std::ifstream stream(file, std::ios::binary);
    const auto size = std::streamsize(buffer.count * 4);
    stream.read(reinterpret_cast<char *>(buffer.data), size);
    assert(stream.gcount() == size && stream.peek() == std::char_traits<char>::eof());
}

static std::uint32_t bits(float value) {
    std::uint32_t word;
    std::memcpy(&word, &value, sizeof(word));
    return word;
}

static void independent(const Buffer &x, const Buffer &weight, Buffer &y, unsigned rows, unsigned columns) {
    for (unsigned row = 0; row < rows; ++row) {
        const float *source = x.data + row * columns;
        float chains[4]{};
        for (unsigned chain = 0; chain < 4; ++chain) {
            for (unsigned col = chain; col < columns; col += 4) {
                const float square = source[col] * source[col];
                chains[chain] += square;
            }
        }
        const float left = chains[0] + chains[1], right = chains[2] + chains[3];
        const float mean = (left + right) * (1.0f / float(columns));
        const float offset = mean + 1e-6f;
        const std::uint32_t seed = 0x5f3759dfU - (bits(offset) >> 1);
        float estimate;
        std::memcpy(&estimate, &seed, 4);
        for (unsigned iteration = 0; iteration < 4; ++iteration) {
            const float a = 0.5f * estimate, b = offset * estimate;
            const float square = a * b;
            estimate = estimate * (1.5f - square);
        }
        for (unsigned col = 0; col < columns; ++col)
            y.data[row * columns + col] = (source[col] * estimate) * weight.data[col];
    }
}

static void fixture(const std::string &label, unsigned rows, unsigned cols, const std::string &root = {}) {
    Buffer x(rows * cols), gamma(cols), golden(rows * cols), out(rows * cols);
    if (!root.empty()) {
        read(x, root + "/" + label + ".f32");
        read(gamma, root + "/gamma.f32");
    } else {
        std::mt19937 rng(41058);
        for (unsigned i = 0; i < x.count; ++i) x.data[i] = float(int(rng() % 18730) - 9365) / 2317.0f;
        for (unsigned i = 0; i < gamma.count; ++i) gamma.data[i] = float(int(rng() % 5371) - 2685) / 1988.0f;
        if (label == "edge") {
            const float small = std::numeric_limits<float>::denorm_min();
            const float inf = std::numeric_limits<float>::infinity();
            x.data[0] = -0.0f;
            x.data[1] = small;
            gamma.data[2] = -0.0f;
            gamma.data[3] = -small;
            gamma.data[4] = inf;
            gamma.data[5] = std::numeric_limits<float>::quiet_NaN();
        } else if (label == "zero") {
            for (unsigned i = 0; i < x.count; ++i) x.data[i] = i % 2 ? -0.0f : 0.0f;
        }
    }
    independent(x, gamma, golden, rows, cols);
    if (cols == 2048 && rows <= 28) {
        k2rt_v03_ops_dma_spans(x.data, x.count * 4, gamma.data, gamma.count * 4, nullptr, 0, out.data, out.count * 4);
        old_rms(x.data, gamma.data, out.data, rows);
        assert(std::memcmp(golden.data, out.data, out.count * 4) == 0);
    }
    readable = {{gamma.data, cols * sizeof(float)}};
    writable.clear();
    for (unsigned row = 0; row < rows; ++row) {
        readable.push_back({x.data + row * cols, cols * sizeof(float)});
        writable.push_back({out.data + row * cols, cols * sizeof(float)});
    }
    const auto run = [&](const char *variant, auto kernel) {
        for (unsigned i = 0; i < out.count; ++i) out.data[i] = sentinel;
        traffic = {};
        for (unsigned i = 64; i > 0; --i) {
            geometry = {(i - 1) / 16, (i - 1) % 16, 4, 16};
            kernel(x.data, gamma.data, out.data, rows, cols);
        }
        for (unsigned i = 0; i < out.count; ++i) {
            if (bits(golden.data[i]) != bits(out.data[i])) {
                std::fprintf(stderr, "%s %s i=%u got=%08x wanted=%08x\n", label.c_str(), variant, i, bits(out.data[i]),
                             bits(golden.data[i]));
                assert(false && "numeric mismatch");
            }
        }
        const unsigned out_tiles = (cols + 1023) / 1024;
        const unsigned reads = (cols + 2047) / 2048 + (cols > 2048 ? out_tiles * 2 : out_tiles);
        assert(traffic.reads == rows * reads && traffic.writes == rows * out_tiles);
        assert(traffic.read_bytes == (cols > 2048 ? 12 : 8) * rows * cols && traffic.write_bytes == 4 * rows * cols);
        std::printf("%s %s m=%u k=%u mismatched=0 reads=%zu writes=%zu\n", label.c_str(), variant, rows, cols,
                    traffic.reads, traffic.writes);
    };
    run("scalar", rms_scalar);
    run("vector", rms_vector);
    x.verify();
    gamma.verify();
    out.verify();
    golden.verify();
}

int main(int argc, char **argv) {
    assert(argc == 2);
    fixture("decode", 1, 2048, argv[1]);
    fixture("prefill", 28, 2048, argv[1]);
    fixture("edge", 1, 2048);
    fixture("wide-decode", 1, 6144);
    fixture("wide-prefill", 7, 6144);
    fixture("tiny", 1, 16);
    fixture("tail", 2, 272);
    fixture("stream-tail", 3, 2064);
    fixture("many", 65, 16);
    fixture("limit", 3, 16384);
    fixture("zero", 2, 2048);
    readable.clear();
    writable.clear();
    for (auto kernel : {rms_scalar, rms_vector}) {
        kernel(nullptr, nullptr, nullptr, 0, 16);
        kernel(nullptr, nullptr, nullptr, 1, 17);
        kernel(nullptr, nullptr, nullptr, 129, 16);
        kernel(nullptr, nullptr, nullptr, 1, 16400);
        geometry = {0, 0, 3, 16};
        kernel(nullptr, nullptr, nullptr, 1, 16);
        geometry = {0, 0, 4, 16};
    }
    std::puts("K2RT_RMS_HOST_EXACT_PASS cases=11 variants=2 rejected=10");
}
