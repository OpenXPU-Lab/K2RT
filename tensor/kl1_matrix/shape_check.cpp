#include "matrix_c.h"
#include <xpu/xdnn.h>
#include <xpu/runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace xdnn = baidu::xpu::api;
constexpr unsigned physical_m = 32, max_n = 130560, max_k = 8192;
constexpr size_t guard_bytes = 4096, scale_bytes = 64, budget = size_t(768) << 20;
constexpr uint8_t poison = 0xa5;
const char *stage = "arguments";

void require(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

void sdk(int rc) {
    if (rc) throw std::runtime_error("status " + std::to_string(rc));
}

uint64_t timestamp() {
    const auto time = std::chrono::steady_clock::now().time_since_epoch();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(time).count();
}

uint32_t mix(uint32_t value) {
    value ^= value >> 16;
    value *= 0x7feb352du;
    value ^= value >> 15;
    value *= 0x846ca68bu;
    return value ^ (value >> 16);
}

struct Shape {
    unsigned n, k, logical_m;
    bool loss;
    size_t x_bytes() const { return size_t(physical_m) * k; }
    size_t w_bytes() const { return size_t(n) * k; }
    size_t y_bytes() const { return size_t(physical_m) * n * sizeof(float); }
};

int8_t code(unsigned plane, unsigned row, unsigned col, bool weight, Shape s) {
    if (!weight && row >= s.logical_m) return 0;
    if (s.loss) return col == s.k - 1 ? (weight && row == 1 ? 2 : 1) : 127;
    if (row == 0 && col < 2) return col ? -127 : 127;
    const uint32_t seed = (weight ? 0x93abfe11u : 0x5f7b37d9u) + plane * 0xc2b2ae35u;
    return static_cast<int8_t>(int(mix(seed + row * 0x9e3779b9u + col) % 255) - 127);
}

struct Region {
    size_t bytes = 0;
    void *allocation = nullptr;

    size_t total() const { return bytes + 2 * guard_bytes; }
    uintptr_t base() const { return reinterpret_cast<uintptr_t>(allocation); }
    void *data() const { return reinterpret_cast<void *>(base() + guard_bytes); }
    void allocate() {
        sdk(xpu_malloc(&allocation, total(), XPU_MEM_MAIN));
        const auto address = base();
        require(address && address % 64 == 0 && address <= UINTPTR_MAX - total() &&
                (address >> 32) == ((address + total() - 1) >> 32), "allocation aperture");
    }
    void initialize_guards() const {
        std::array<uint8_t, guard_bytes> guard;
        guard.fill(poison);
        sdk(xpu_memcpy(allocation, guard.data(), guard.size(), XPU_HOST_TO_DEVICE));
        sdk(xpu_memcpy(reinterpret_cast<void *>(base() + guard_bytes + bytes),
                       guard.data(), guard.size(), XPU_HOST_TO_DEVICE));
        sdk(xpu_wait(nullptr));
    }
    void upload(const void *source, size_t count, size_t offset = 0) const {
        require(offset <= bytes && count <= bytes - offset, "upload span");
        sdk(xpu_memcpy(reinterpret_cast<void *>(base() + guard_bytes + offset), source,
                       count, XPU_HOST_TO_DEVICE));
        sdk(xpu_wait(nullptr));
    }
    void download(void *target, size_t count, size_t offset = 0) const {
        require(offset <= bytes && count <= bytes - offset, "download span");
        sdk(xpu_memcpy(target, reinterpret_cast<void *>(base() + guard_bytes + offset),
                       count, XPU_DEVICE_TO_HOST));
        sdk(xpu_wait(nullptr));
    }
    void check_guards() const {
        std::array<uint8_t, guard_bytes> a{}, b{};
        sdk(xpu_memcpy(a.data(), allocation, a.size(), XPU_DEVICE_TO_HOST));
        sdk(xpu_memcpy(b.data(), reinterpret_cast<void *>(base() + guard_bytes + bytes),
                       b.size(), XPU_DEVICE_TO_HOST));
        sdk(xpu_wait(nullptr));
        require(std::all_of(a.begin(), a.end(), [](uint8_t value) { return value == poison; }) &&
                std::all_of(b.begin(), b.end(), [](uint8_t value) { return value == poison; }), "guard changed");
    }
    void close() { sdk(xpu_free(allocation)); allocation = nullptr; }
};

using Scale = std::array<float, scale_bytes / sizeof(float)>;

void upload_scale(const Region &region, float value) {
    Scale scale;
    scale.fill(value);
    region.upload(scale.data(), sizeof(scale));
}

void check_scale(const Region &region, float value, bool input) {
    Scale scale{};
    region.download(scale.data(), sizeof(scale));
    for (size_t i = 0; i < scale.size(); ++i)
        require(!input && i < 4 ? std::isfinite(scale[i]) : scale[i] == value, "scale slot changed");
}

void upload_weights(Shape s, unsigned plane, const Region &target) {
    const unsigned batch_rows = std::min(s.n, (2u << 20) / s.k);
    std::vector<int8_t> chunk(size_t(batch_rows) * s.k);
    for (unsigned first = 0; first < s.n; first += batch_rows) {
        const unsigned rows = std::min(batch_rows, s.n - first);
        for (unsigned row = 0; row < rows; ++row)
            for (unsigned col = 0; col < s.k; ++col)
                chunk[size_t(row) * s.k + col] = code(plane, first + row, col, true, s);
        target.upload(chunk.data(), size_t(rows) * s.k, size_t(first) * s.k);
    }
}

struct Samples {
    std::vector<unsigned> columns;
    std::array<std::vector<float>, 4> expected;

    Samples(Shape s, const std::array<std::vector<int8_t>, 2> &x,
            const std::array<float, 2> &amax, const std::array<float, 2> &wmax, unsigned terms) {
        const unsigned sample = std::min(s.n, s.k == 128 ? s.n : 256u);
        for (unsigned i = 0; i < sample; ++i)
            columns.push_back(unsigned(uint64_t(i) * (s.n - 1) / (sample - 1)));
        if (s.loss) columns = {0, 1};
        std::vector<int8_t> w(s.k);
        for (unsigned term = 0; term < terms; ++term) {
            const unsigned a = term / 2, b = term % 2;
            const double scale = (double(amax[a]) / 127.0) * (double(wmax[b]) / 127.0);
            auto &out = expected[term];
            out.reserve(size_t(s.logical_m) * columns.size());
            for (unsigned row : columns) {
                for (unsigned i = 0; i < s.k; ++i) w[i] = code(b, row, i, true, s);
                for (unsigned t = 0; t < s.logical_m; ++t) {
                    const int8_t *activation = x[a].data() + size_t(t) * s.k;
                    int32_t dot = 0;
                    for (unsigned i = 0; i < s.k; ++i) dot += int(activation[i]) * int(w[i]);
                    out.push_back(static_cast<float>(dot * scale));
                }
            }
        }
    }
};

void verify_term(Shape s, const Samples &samples, unsigned term, const std::vector<float> &actual) {
    for (size_t i = 0; i < size_t(s.logical_m) * s.n; ++i)
        require(std::isfinite(actual[i]), "nonfinite logical output");
    for (size_t i = size_t(s.logical_m) * s.n; i < actual.size(); ++i)
        require(actual[i] == 0.0f, "nonzero padded row");
    const auto &expected = samples.expected[term];
    double diff_sq = 0, reference_sq = 0, max_diff = 0;
    size_t index = 0;
    for (const auto column : samples.columns) {
        for (unsigned t = 0; t < s.logical_m; ++t) {
            const float value = actual[size_t(t) * s.n + column], ref = expected[index++];
            const double diff = std::abs(double(value) - ref);
            require(diff <= 1e-4 + 5e-6 * std::abs(double(ref)), "FP32 term differs from INT32 dot");
            diff_sq += diff * diff;
            reference_sq += double(ref) * ref;
            max_diff = std::max(max_diff, diff);
        }
    }
    const double l2 = reference_sq ? std::sqrt(diff_sq / reference_sq) : std::sqrt(diff_sq);
    require(l2 <= 5e-6, "FP32 term L2 threshold");
    std::printf("{\"event\":\"matrix_term\",\"term\":%u,\"checked\":%zu,\"l2\":%.9g,\"max_abs\":%.9g}\n",
                term, expected.size(), l2, max_diff);
    if (s.loss) {
        constexpr int32_t integer_a = 2047 * (127 * 127) + 1;
        constexpr int32_t integer_b = integer_a + 1;
        require(float(integer_a) == float(integer_b), "host FP32 rounding contract");
        std::printf("{\"event\":\"matrix_integer_loss\",\"integer\":[%d,%d],\"float_reference\":%.0f,"
                    "\"float_vendor\":[%.9g,%.9g],\"vendor_collision\":%s}\n",
                    integer_a, integer_b, double(float(integer_a)), double(actual[0]), double(actual[1]),
                    actual[0] == actual[1] ? "true" : "false");
    }
}

void run(unsigned pd, Shape s, unsigned rounds) {
    const unsigned terms = s.loss ? 1 : 4, planes = s.loss ? 1 : 2;
    const std::array<float, 2> amax{s.loss ? 127.0f : 2.75f, 0.043125f};
    const std::array<float, 2> wmax{s.loss ? 127.0f : 5.125f, 0.09375f};
    std::array<std::vector<int8_t>, 2> activation;
    for (unsigned plane = 0; plane < planes; ++plane) {
        auto &values = activation[plane];
        values.resize(s.x_bytes());
        for (unsigned t = 0; t < physical_m; ++t)
            for (unsigned col = 0; col < s.k; ++col)
                values[size_t(t) * s.k + col] = code(plane, t, col, false, s);
    }
    stage = "independent oracle";
    const Samples samples(s, activation, amax, wmax, terms);

    stage = "device identity";
    int available = 0, current = -1;
    uint64_t pci = 0, model = 0;
    sdk(xpu_device_count(&available));
    sdk(xpu_set_device(pd));
    sdk(xpu_current_device(&current));
    sdk(xpu_device_get_attr(&pci, XPUATTR_PCI_ADDRESS, pd));
    sdk(xpu_device_get_attr(&model, XPUATTR_MODEL, pd));
    require(available == 2 && current == int(pd) && pci == 0x100 && model == 0, "K200 identity");

    stage = "allocation admission";
    std::array<Region, 16> regions{};
    for (unsigned p = 0; p < planes; ++p) {
        regions[p].bytes = s.x_bytes();
        regions[2 + p].bytes = scale_bytes;
        regions[4 + p].bytes = s.w_bytes();
        regions[6 + p].bytes = scale_bytes;
    }
    for (unsigned i = 0; i < terms; ++i) {
        regions[8 + i].bytes = s.y_bytes();
        regions[12 + i].bytes = scale_bytes;
    }
    size_t allocated = 0;
    for (const auto &region : regions) if (region.bytes) allocated += region.total();
    constexpr size_t context_allowance = size_t(64) << 20;
    require(allocated <= budget - context_allowance, "component residency budget");

    stage = "context and allocation";
    XPUStream stream = nullptr;
    void *context = nullptr;
    sdk(xpu_stream_create(&stream));
    sdk(kl1m_open(stream, &context));
    std::array<void *, 16> views{};
    for (size_t i = 0; i < regions.size(); ++i) {
        auto &region = regions[i];
        if (!region.bytes) continue;
        region.allocate();
        for (size_t j = 0; j < i; ++j) {
            const auto &prior = regions[j];
            if (prior.bytes)
                require(region.base() + region.total() <= prior.base() ||
                        prior.base() + prior.total() <= region.base(), "overlapping allocation");
        }
        views[i] = region.data();
    }

    stage = "cold upload";
    const auto upload_start = timestamp();
    for (const auto &region : regions) if (region.bytes) region.initialize_guards();
    for (unsigned p = 0; p < planes; ++p) {
        regions[p].upload(activation[p].data(), activation[p].size());
        upload_scale(regions[2 + p], amax[p]);
        upload_weights(s, p, regions[4 + p]);
        upload_scale(regions[6 + p], wmax[p]);
    }
    std::vector<float> y(s.y_bytes() / sizeof(float));
    const std::vector<uint8_t> output_poison(s.y_bytes(), poison);
    for (unsigned i = 0; i < terms; ++i) {
        regions[8 + i].upload(output_poison.data(), output_poison.size());
        upload_scale(regions[12 + i], 0.0f);
    }
    std::printf("{\"event\":\"matrix_config\",\"pd\":%u,\"physical_m\":%u,\"logical_m\":%u,\"n\":%u,"
                "\"k\":%u,\"terms\":%u,\"device_region_bytes\":%zu,\"context_allowance_bytes\":%zu,"
                "\"upload_ns\":%llu,\"sampled_columns\":%zu}\n",
                pd, physical_m, s.logical_m, s.n, s.k, terms, allocated, context_allowance,
                (unsigned long long)(timestamp() - upload_start), samples.columns.size());

    for (unsigned round = 0; round < rounds; ++round) {
        if (round) {
            stage = "round output sentinel";
            for (unsigned i = 0; i < terms; ++i) {
                regions[8 + i].upload(output_poison.data(), 64);
                regions[8 + i].upload(output_poison.data(), 64, size_t(s.logical_m) * s.n * sizeof(float));
            }
        }
        stage = "product submission";
        const auto start = timestamp();
        const int submit = kl1m_run(context, stream, physical_m, s.n, s.k, terms, views.data());
        const auto submitted = timestamp();
        if (submit) std::fprintf(stderr, "submission status=%d\n", submit);
        sdk(xpu_wait(stream));
        sdk(submit);
        const auto complete = timestamp();
        stage = "product readback and verification";
        for (unsigned i = 0; i < terms; ++i) {
            regions[8 + i].download(y.data(), s.y_bytes());
            verify_term(s, samples, i, y);
            check_scale(regions[12 + i], 0.0f, false);
        }
        for (const auto &region : regions) if (region.bytes) region.check_guards();
        for (unsigned p = 0; p < planes; ++p) {
            check_scale(regions[2 + p], amax[p], true);
            check_scale(regions[6 + p], wmax[p], true);
            std::vector<int8_t> actual(s.x_bytes());
            regions[p].download(actual.data(), actual.size());
            require(actual == activation[p], "activation input changed");
            actual.resize(s.k);
            for (unsigned row : {0u, s.n / 2, s.n - 1}) {
                regions[4 + p].download(actual.data(), actual.size(), size_t(row) * s.k);
                for (unsigned col = 0; col < s.k; ++col)
                    require(actual[col] == code(p, row, col, true, s), "weight input changed");
            }
        }
        std::printf("{\"event\":\"matrix_round\",\"round\":%u,\"start_ns\":%llu,\"submitted_ns\":%llu,"
                    "\"complete_ns\":%llu,\"verified_ns\":%llu}\n", round, (unsigned long long)start,
                    (unsigned long long)submitted, (unsigned long long)complete, (unsigned long long)timestamp());
    }

    stage = "explicit close";
    sdk(kl1m_destroy(context));
    for (auto it = regions.rbegin(); it != regions.rend(); ++it) if (it->bytes) it->close();
    sdk(xpu_stream_destroy(stream));
    std::printf("{\"event\":\"matrix_shape_pass\",\"sdk_fc_submissions\":%u}\n", rounds * terms);
}

void check_library(const void *symbol, const char *path) {
    Dl_info info{};
    require(symbol && dladdr(symbol, &info) && info.dli_fname &&
            std::filesystem::canonical(info.dli_fname) == std::filesystem::canonical(path), "loaded SDK identity");
}

unsigned argument(const char *value, unsigned maximum) {
    size_t digits = 0;
    const auto number = std::stoul(value, &digits);
    require(digits == std::strlen(value) && number <= maximum, "numeric argument range");
    return static_cast<unsigned>(number);
}
}

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    try {
        require(argc == 9, "expected MODE PD N K LOGICAL_M ROUNDS XRE XDNN");
        const std::string mode(argv[1]);
        require(mode == "shape" || mode == "loss", "component mode");
        const auto pd = argument(argv[2], 1), rounds = argument(argv[6], 3);
        const Shape shape{argument(argv[3], max_n), argument(argv[4], max_k),
                          argument(argv[5], physical_m), mode == "loss"};
        require(shape.n && shape.k && shape.n % 32 == 0 && shape.k % 32 == 0 && rounds &&
                (shape.logical_m == 1 || shape.logical_m == 13 || shape.logical_m == 28), "component shape");
        if (shape.loss)
            require(shape.n == 256 && shape.k == 2048 && shape.logical_m == 1 && rounds == 1, "loss fixture");
        stage = "SDK library identity";
        check_library(dlsym(RTLD_DEFAULT, "xpu_wait"), argv[7]);
        check_library(reinterpret_cast<const void *>(&xdnn::create_context), argv[8]);
        run(pd, shape, rounds);
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "matrix component stage=%s error=%s\n", stage, error.what());
        return 1;
    }
}
