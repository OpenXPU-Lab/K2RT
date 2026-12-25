#include "integer_crt.hpp"
#include "../kl1_matrix/matrix_c.h"
#include <xpu/xdnn.h>
#include <xpu/runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

namespace {
namespace crt = k2rt::kl1_crt;
namespace xdnn = baidu::xpu::api;
constexpr unsigned physical_m = 32;
constexpr size_t guard_bytes = 64;
constexpr size_t memory_limit = size_t(96) << 20;
constexpr uint8_t poison = 0xa5;
const char *stage = "arguments";

void require(bool result, const char *reason) {
    if (!result) throw std::runtime_error(reason);
}

void sdk(int rc) {
    if (rc) throw std::runtime_error("SDK status " + std::to_string(rc));
}

uint64_t now() {
    const auto time = std::chrono::steady_clock::now().time_since_epoch();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(time).count();
}

struct Shape {
    unsigned n, k, m;
    size_t x_size() const { return size_t(physical_m) * k; }
    size_t w_size() const { return size_t(n) * k; }
    size_t y_size() const { return size_t(physical_m) * n; }
};

struct Region {
    size_t bytes;
    void *base = nullptr;
    void *data() const { return reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(base) + guard_bytes); }
    uintptr_t end() const { return reinterpret_cast<uintptr_t>(base) + bytes + 2 * guard_bytes; }
    void *suffix() const { return reinterpret_cast<void *>(end() - guard_bytes); }

    void allocate() {
        sdk(xpu_malloc(&base, bytes + 2 * guard_bytes, XPU_MEM_MAIN));
        const auto address = reinterpret_cast<uintptr_t>(base);
        require(address && address % 64 == 0 && address <= UINTPTR_MAX - bytes - 2 * guard_bytes &&
                (address >> 32) == ((end() - 1) >> 32), "allocation aperture");
    }
    void guard() const {
        std::array<uint8_t, guard_bytes> values;
        values.fill(poison);
        sdk(xpu_memcpy(base, values.data(), values.size(), XPU_HOST_TO_DEVICE));
        sdk(xpu_memcpy(suffix(), values.data(), values.size(), XPU_HOST_TO_DEVICE));
        sdk(xpu_wait(nullptr));
    }
    void verify() const {
        std::array<uint8_t, guard_bytes> leading{}, trailing{};
        sdk(xpu_memcpy(leading.data(), base, leading.size(), XPU_DEVICE_TO_HOST));
        sdk(xpu_memcpy(trailing.data(), suffix(), trailing.size(), XPU_DEVICE_TO_HOST));
        sdk(xpu_wait(nullptr));
        for (size_t i = 0; i < guard_bytes; ++i)
            require(leading[i] == poison && trailing[i] == poison, "guard changed");
    }
    void upload(const void *data_in) const { sdk(xpu_memcpy(data(), data_in, bytes, XPU_HOST_TO_DEVICE)); }
    void read(void *data_out) const { sdk(xpu_memcpy(data_out, data(), bytes, XPU_DEVICE_TO_HOST)); }
};

uint32_t mix(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

struct Operands {
    std::vector<int8_t> x, w;
};

Operands synthetic(Shape s, bool unit) {
    Operands a{std::vector<int8_t>(s.x_size()), std::vector<int8_t>(s.w_size())};
    const int limit = unit ? crt::code_limit(s.k) : 127;
    const unsigned span = unsigned(2 * limit + 1);
    for (size_t i = 0; i < size_t(s.m) * s.k; ++i)
        a.x[i] = static_cast<int8_t>(int(mix(uint32_t(i) + 0xd39b6851u) % span) - limit);
    for (size_t i = 0; i < a.w.size(); ++i)
        a.w[i] = static_cast<int8_t>(int(mix(uint32_t(i) + 0x15d42638u) % span) - limit);
    // Adjacent signed values close to the dynamic-range boundary, as well
    // as broad signed variation throughout the rest of the matrix.
    std::fill_n(a.x.begin(), s.k, limit);
    a.x[s.k - 1] = 1;
    for (unsigned row = 0; row < 4; ++row) {
        const int sign = row < 2 ? 1 : -1;
        std::fill_n(a.w.begin() + size_t(row) * s.k, s.k, sign * limit);
        a.w[size_t(row + 1) * s.k - 1] = static_cast<int8_t>(sign * (row % 2 + 1));
    }
    if (!unit) {
        a.x[s.k - 2] = -128;
        a.w[4 * s.k] = -128;
    }
    return a;
}

template<class T>
std::vector<T> read_exact(const char *path, size_t elements) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    require(in && size_t(in.tellg()) == elements * sizeof(T), "real input extent");
    std::vector<T> values(elements);
    in.seekg(0);
    require(bool(in.read(reinterpret_cast<char *>(values.data()), elements * sizeof(T))), "real input read");
    return values;
}

Operands real_projection(Shape s, const char *qw, const char *fp) {
    Operands a{std::vector<int8_t>(s.x_size()), std::vector<int8_t>(s.w_size())};
    const auto weight = read_exact<uint8_t>(qw, a.w.size() / 32 * 34);
    const auto activation = read_exact<float>(fp, size_t(s.m) * s.k);
    for (size_t block = 0; block < a.w.size() / 32; ++block) {
        const auto *q = weight.data() + 34 * block;
        require((q[1] & 0x7c) != 0x7c, "real nonfinite Q8_0 scale");
        for (size_t col = 0; col < 32; ++col) {
            const int source = q[2 + col];
            a.w[32 * block + col] = static_cast<int8_t>(source < 128 ? source : source - 256);
        }
    }
    float max = 0.0f;
    for (const float value : activation) {
        require(std::isfinite(value), "real nonfinite activation");
        max = std::max(max, std::abs(value));
    }
    const double step = (max ? double(max) : 1.0) / 127.0;
    for (size_t i = 0; i < activation.size(); ++i)
        a.x[i] = static_cast<int8_t>(std::lround(double(activation[i]) / step));
    std::printf("{\"event\":\"crt_real_integer_source\",\"activation_max\":%.9g,\"weight\":\"Q8_0_raw_codes\"}\n", max);
    return a;
}

void encode(const Operands &a, int modulus, Operands &residue) {
    const auto table = crt::code_table(modulus);
    for (size_t i = 0; i < a.x.size(); ++i) residue.x[i] = table[uint8_t(a.x[i])];
    for (size_t i = 0; i < a.w.size(); ++i) residue.w[i] = table[uint8_t(a.w[i])];
}

int32_t dot(const int8_t *x, const int8_t *w, unsigned k) {
    int32_t total = 0;
    for (unsigned i = 0; i < k; ++i) total += int32_t(x[i]) * w[i];
    return total;
}

struct ModResult {
    std::vector<float> raw;
    std::vector<int32_t> integer;
};

int32_t integer_from_float(float value) {
    require(std::isfinite(value) && std::abs(value) <= crt::fp32_integer_limit, "unit-scale output range");
    return static_cast<int32_t>(std::lround(value));
}

void verify_mod(Shape s, const Operands &input, const ModResult &result, int modulus) {
    double max_error = 0;
    int32_t max_dot = 0;
    size_t nonexact_float_words = 0;
    for (unsigned t = 0; t < physical_m; ++t) {
        for (unsigned row = 0; row < s.n; ++row) {
            const size_t offset = size_t(t) * s.n + row;
            const int32_t expected = t >= s.m ? 0 : dot(input.x.data() + size_t(t) * s.k,
                                                        input.w.data() + size_t(row) * s.k, s.k);
            const double error = std::abs(double(result.raw[offset]) - expected);
            if (error >= 0.5 || result.integer[offset] != expected) {
                std::fprintf(stderr, "unit recovery modulus=%d t=%u row=%u oracle=%d sdk=%.9g integer=%d\n",
                             modulus, t, row, expected, double(result.raw[offset]), result.integer[offset]);
                throw std::runtime_error("unit-scale nearest integer differs from independent dot");
            }
            nonexact_float_words += error != 0;
            max_error = std::max(max_error, error);
            max_dot = std::max(max_dot, std::abs(expected));
        }
    }
    std::printf("{\"event\":\"crt_integer_words\",\"modulus\":%d,\"words\":%zu,\"max_dot_abs\":%d,"
                "\"max_fp32_abs_error\":%.9g,\"fp32_nonexact_words\":%zu}\n",
                modulus, s.y_size(), max_dot, max_error, nonexact_float_words);
}

void check_library(const void *address, const char *expected) {
    Dl_info identified{};
    require(address && dladdr(address, &identified) && identified.dli_fname &&
            std::filesystem::canonical(identified.dli_fname) == std::filesystem::canonical(expected), "loaded SDK identity");
}

void select_device(unsigned pd) {
    int devices = 0, current = -1;
    uint64_t pci = 0, model = 0;
    sdk(xpu_device_count(&devices));
    sdk(xpu_set_device(pd));
    sdk(xpu_current_device(&current));
    sdk(xpu_device_get_attr(&pci, XPUATTR_PCI_ADDRESS, pd));
    sdk(xpu_device_get_attr(&model, XPUATTR_MODEL, pd));
    require(devices == 2 && current == int(pd) && pci == 0x100 && model == 0, "K200 identity");
}

void run(unsigned pd, Shape s, bool unit, const Operands &original, unsigned rounds) {
    const crt::Plan plan(s.k);
    const size_t calls = unit ? 1 : plan.factors.size();
    std::array<Region, 6> regions{{{s.x_size()}, {s.w_size()}, {s.y_size() * sizeof(float)}, {64}, {64}, {64}}};
    size_t reserved = 0;
    for (const auto &region : regions) reserved += region.bytes + 2 * guard_bytes;
    require(reserved <= memory_limit - (size_t(64) << 20), "component residency budget");
    stage = "explicit context and allocations";
    select_device(pd);
    XPUStream stream = nullptr;
    void *context = nullptr;
    sdk(xpu_stream_create(&stream));
    sdk(kl1m_open(stream, &context));
    for (auto &region : regions) region.allocate();
    for (size_t i = 0; i < regions.size(); ++i)
        for (size_t j = 0; j < i; ++j)
            require(regions[i].end() <= reinterpret_cast<uintptr_t>(regions[j].base) ||
                    regions[j].end() <= reinterpret_cast<uintptr_t>(regions[i].base), "overlapping device allocation");
    for (const auto &region : regions) region.guard();
    std::array<float, 16> one{}, output_scale{};
    one.fill(127.0f);
    regions[3].upload(one.data());
    regions[4].upload(one.data());
    regions[5].upload(output_scale.data());
    sdk(xpu_wait(nullptr));
    std::array<void *, 16> args{};
    args[0] = regions[0].data();
    args[4] = regions[1].data();
    args[8] = regions[2].data();
    args[2] = regions[3].data();
    args[6] = regions[4].data();
    args[12] = regions[5].data();

    Operands residue{std::vector<int8_t>(s.x_size()), std::vector<int8_t>(s.w_size())};
    std::vector<ModResult> result(calls);
    for (auto &mod : result) {
        mod.raw.resize(s.y_size());
        mod.integer.resize(s.y_size());
    }
    std::vector<uint32_t> combined(s.y_size());
    std::vector<int32_t> reconstructed(s.y_size());
    std::printf("{\"event\":\"crt_shape\",\"pd\":%u,\"physical_m\":%u,\"logical_m\":%u,\"n\":%u,"
                "\"k\":%u,\"code_limit\":%d,\"modulus_product\":%u,\"allocated_bytes\":%zu,\"fc_per_round\":%zu}\n",
                pd, physical_m, s.m, s.n, s.k, crt::code_limit(s.k), unit ? 0 : plan.product, reserved, calls);
    for (unsigned round = 0; round < rounds; ++round) {
        std::fill(combined.begin(), combined.end(), 0);
        uint64_t pack_ns = 0, upload_ns = 0, api_ns = 0, wait_ns = 0, download_ns = 0, cpu_ns = 0;
        const auto start = now();
        for (size_t i = 0; i < calls; ++i) {
            stage = "modular encoding";
            const auto t0 = now();
            const auto &factor = plan.factors[i];
            if (!unit) encode(original, factor.modulus, residue);
            const Operands &input = unit ? original : residue;
            const auto t1 = now();
            stage = "device upload";
            regions[0].upload(input.x.data());
            regions[1].upload(input.w.data());
            sdk(xpu_wait(nullptr));
            const auto t2 = now();
            stage = "unit-scale FC";
            const int submit = kl1m_run(context, stream, physical_m, s.n, s.k, 1, args.data());
            if (submit) std::fprintf(stderr, "submission status=%d\n", submit);
            const auto t3 = now();
            sdk(xpu_wait(stream));
            sdk(submit);
            const auto t4 = now();
            stage = "result read";
            auto &observed = result[i];
            regions[2].read(observed.raw.data());
            sdk(xpu_wait(nullptr));
            const auto t5 = now();
            stage = "integer conversion and CRT";
            for (size_t j = 0; j < observed.integer.size(); ++j) {
                const int32_t value = integer_from_float(observed.raw[j]);
                observed.integer[j] = value;
                if (!unit) combined[j] = factor.extend(combined[j], value);
            }
            const auto t6 = now();
            pack_ns += t1 - t0;
            upload_ns += t2 - t1;
            api_ns += t3 - t2;
            wait_ns += t4 - t3;
            download_ns += t5 - t4;
            cpu_ns += t6 - t5;
        }
        const auto sign_begin = now();
        if (!unit) for (size_t i = 0; i < combined.size(); ++i) reconstructed[i] = plan.signed_value(combined[i]);
        const auto end = now();
        cpu_ns += end - sign_begin;

        stage = "independent integer verification";
        for (size_t i = 0; i < calls; ++i) {
            const auto &factor = plan.factors[i];
            if (!unit) encode(original, factor.modulus, residue);
            verify_mod(s, unit ? original : residue, result[i], unit ? 0 : factor.modulus);
        }
        if (!unit) {
            for (unsigned t = 0; t < physical_m; ++t) {
                for (unsigned row = 0; row < s.n; ++row) {
                    const int32_t expected = t >= s.m ? 0 : dot(original.x.data() + size_t(t) * s.k,
                                                               original.w.data() + size_t(row) * s.k, s.k);
                    require(reconstructed[size_t(t) * s.n + row] == expected, "CRT differs from original integer dot");
                }
            }
        }
        for (const auto &region : regions) region.verify();
        std::array<float, 16> amax{}, wmax{};
        regions[3].read(amax.data());
        regions[4].read(wmax.data());
        regions[5].read(output_scale.data());
        sdk(xpu_wait(nullptr));
        require(amax == one && wmax == one, "input scale changed");
        for (size_t i = 0; i < output_scale.size(); ++i)
            require(i < 4 ? std::isfinite(output_scale[i]) : output_scale[i] == 0, "output scale range");
        std::printf("{\"event\":\"crt_round\",\"round\":%u,\"host_result_ns\":%llu,\"pack_ns\":%llu,"
                    "\"upload_ns\":%llu,\"submit_ns\":%llu,\"wait_ns\":%llu,\"download_ns\":%llu,"
                    "\"cpu_convert_and_crt_ns\":%llu,\"verified_ns\":%llu,\"h2d_bytes\":%zu,\"d2h_bytes\":%zu,"
                    "\"full_crt_words\":%zu}\n", round, (unsigned long long)(end - start), (unsigned long long)pack_ns,
                    (unsigned long long)upload_ns, (unsigned long long)api_ns, (unsigned long long)wait_ns,
                    (unsigned long long)download_ns, (unsigned long long)cpu_ns, (unsigned long long)(now() - end),
                    calls * (s.x_size() + s.w_size()), calls * s.y_size() * sizeof(float), unit ? 0 : s.y_size());
    }

    stage = "explicit close";
    sdk(kl1m_destroy(context));
    for (auto it = regions.rbegin(); it != regions.rend(); ++it) sdk(xpu_free(it->base));
    sdk(xpu_stream_destroy(stream));
    std::printf("{\"event\":\"crt_pass\",\"sdk_fc_submissions\":%zu}\n", rounds * calls);
}

unsigned number(const char *text, unsigned maximum) {
    size_t consumed = 0;
    const auto value = std::stoul(text, &consumed);
    require(consumed == std::char_traits<char>::length(text) && value <= maximum, "argument range");
    return static_cast<unsigned>(value);
}
}

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    try {
        require(argc == 9 || argc == 11, "expected MODE PD N K M ROUNDS XRE XDNN [W_Q8 X_F32]");
        const std::string mode(argv[1]);
        const bool real = mode == "real", unit = mode == "unit";
        require((real && argc == 11) || ((unit || mode == "crt") && argc == 9), "experiment mode and inputs");
        const unsigned pd = number(argv[2], 1), rounds = number(argv[6], 3);
        const Shape s{number(argv[3], 2048), number(argv[4], 8192), number(argv[5], 28)};
        require(s.n >= 128 && s.k >= 128 && s.n % 32 == 0 && s.k % 128 == 0 && rounds &&
                (s.m == 1 || s.m == 13 || s.m == 28), "experiment shape");
        if (real) require(s.n == 2048 && s.k == 2048 && (s.m == 1 || s.m == 28), "real fixture shape");
        stage = "SDK library identity";
        check_library(dlsym(RTLD_DEFAULT, "xpu_wait"), argv[7]);
        check_library(reinterpret_cast<const void *>(&xdnn::create_context), argv[8]);
        stage = "integer input preparation";
        const auto start = now();
        const auto inputs = real ? real_projection(s, argv[9], argv[10]) : synthetic(s, unit);
        std::printf("{\"event\":\"crt_source\",\"mode\":\"%s\",\"prepare_ns\":%llu}\n",
                    mode.c_str(), (unsigned long long)(now() - start));
        run(pd, s, unit, inputs, rounds);
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "integer CRT stage=%s error=%s\n", stage, error.what());
        return 1;
    }
}
