#include "math.hpp"

#ifndef KL1_MATH_HOST_ONLY
#include "../kl1_matrix/matrix_c.h"
#include "../../include/k2rt.h"
#include <dlfcn.h>
#include <filesystem>
#include <xpu/runtime.h>
#include <xpu/xdnn.h>
#endif

#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>

namespace {
using namespace kl1math;
using Clock = std::chrono::steady_clock;

const char *phase = "arguments";

uint64_t now() {
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count());
}

uint32_t mix(uint32_t value) {
    value ^= value >> 16;
    value *= 0x7feb352du;
    value ^= value >> 15;
    value *= 0x846ca68bu;
    return value ^ (value >> 16);
}

Floats fixture(size_t count, uint32_t seed) {
    Floats values(count);
    for (size_t i = 0; i < values.size(); ++i)
        values[i] = float(int(mix(seed + uint32_t(i)) % 32749u) - 16374) / 16384.0f;
    return values;
}

struct Workload {
    unsigned n = 128, k = 128;
    std::vector<Request> requests;
    Floats weight, bias;

    explicit Workload(const std::string &name, unsigned seed) {
        std::vector<unsigned> counts;
        Request image;
        if (name == "short") counts = {1};
        else if (name == "group") counts = {1, 7, 13, 4};
        else if (name == "matrix") { n = 1024; k = 2048; counts = {35, 5, 12}; }
        else if (name == "wide") { n = 2048; k = 2048; counts = {1, 13, 28}; }
        else if (name == "conv" || name == "patch") {
            image.op = Operation::image;
            if (name == "conv") {
                image.channels = 32; image.height = 7; image.width = 9;
                image.kernel = 3; image.stride = 1; image.pad = 1;
                n = 65;
            } else {
                image.channels = 16; image.height = 10; image.width = 14;
                image.kernel = 4; image.stride = 4; image.pad = 0;
                n = 128;
            }
            k = image.channels * image.kernel * image.kernel;
            counts.assign(3, image.output_side(image.height) * image.output_side(image.width));
        } else throw std::runtime_error("unknown workload");
        for (unsigned i = 0; i < counts.size(); ++i) {
            Request r = image;
            r.rows = counts[i];
            const size_t elements = r.op == Operation::matrix ? size_t(r.rows) * k : size_t(r.channels) * r.height * r.width;
            r.input = fixture(elements, 0xc1157f13u + seed * 7919u + i * 0x9e3779b9u);
            requests.push_back(std::move(r));
        }
        weight = fixture(size_t(n) * k, 0xa14f83cdu + seed * 101u);
        bias = fixture(n, 0x5b93e631u + seed * 17u);
        for (auto &value : bias) value *= 0.0625f;
    }
};

float direct(const Request &r, unsigned row, unsigned i, bool flip_kernel) {
    if (r.op == Operation::matrix) return r.input[size_t(row) * (r.input.size() / r.rows) + i];
    const unsigned output_width = (r.width + 2 * r.pad - r.kernel) / r.stride + 1;
    const unsigned area = r.kernel * r.kernel, column = i % r.kernel, line = i / r.kernel % r.kernel;
    const int iy = int(row / output_width * r.stride + (flip_kernel ? r.kernel - 1 - line : line)) - int(r.pad);
    const int ix = int(row % output_width * r.stride + (flip_kernel ? r.kernel - 1 - column : column)) - int(r.pad);
    if (iy < 0 || ix < 0 || unsigned(iy) >= r.height || unsigned(ix) >= r.width) return 0;
    return r.input[(size_t(i / area) * r.height + unsigned(iy)) * r.width + unsigned(ix)];
}

Floats scalar_float(const Workload &work, bool flip_kernel = false) {
    Floats out;
    for (const auto &request : work.requests) {
        for (unsigned row = 0; row < request.rows; ++row) {
            Floats source(work.k);
            for (unsigned i = 0; i < work.k; ++i) source[i] = direct(request, row, i, flip_kernel);
            for (unsigned o = 0; o < work.n; ++o) {
                float sum = 0;
                const float *weight = work.weight.data() + size_t(o) * work.k;
                for (unsigned i = 0; i < work.k; ++i) sum += source[i] * weight[i];
                out.push_back(sum + work.bias[o]);
            }
        }
    }
    return out;
}

struct Reference {
    Floats fp64_rounded;
    Floats int8_rounded;
    std::vector<int32_t> dots;

    Reference(const Workload &work, const Prepared &prepared) {
        double amax = 0, wmax = 0;
        for (const auto &request : work.requests)
            for (const float f : request.input) amax = std::max(amax, std::abs(double(f)));
        for (const float f : work.weight) wmax = std::max(wmax, std::abs(double(f)));
        require(prepared.factor == amax * wmax / 16129.0, "quantization factor differs");
        const auto code = [](float v, double peak) {
            return peak ? int(std::copysign(std::floor(std::abs(double(v)) * 127.0 / peak + 0.5), v)) : 0;
        };
        std::vector<int> codes(work.weight.size());
        for (unsigned o = 0; o < prepared.pn; ++o) {
            for (unsigned i = 0; i < prepared.pk; ++i) {
                int q = 0;
                if (o < work.n && i < work.k) {
                    const size_t index = size_t(o) * work.k + i;
                    q = codes[index] = code(work.weight[index], wmax);
                }
                require(prepared.w[size_t(o) * prepared.pk + i] == q, "weight packing differs");
            }
        }
        size_t at = 0;
        for (const auto &request : work.requests) {
            Floats source(work.k);
            std::vector<int> xq(work.k);
            for (unsigned row = 0; row < request.rows; ++row, ++at) {
                for (unsigned i = 0; i < prepared.pk; ++i) {
                    int q = 0;
                    if (i < work.k) {
                        source[i] = direct(request, row, i, false);
                        q = xq[i] = code(source[i], amax);
                    }
                    require(prepared.x[at * prepared.pk + i] == q, "activation lowering differs");
                }
                for (unsigned o = 0; o < work.n; ++o) {
                    int32_t dot = 0;
                    double value = 0;
                    for (unsigned i = work.k; i-- > 0;) {
                        const size_t index = size_t(o) * work.k + i;
                        dot += xq[i] * codes[index];
                        value += double(source[i]) * work.weight[index];
                    }
                    dots.push_back(dot);
                    fp64_rounded.push_back(float(value + work.bias[o]));
                    int8_rounded.push_back(float(double(dot) * prepared.factor + work.bias[o]));
                }
            }
        }
    }
};

struct Error { double relative_l2, max_abs; };

Error error(const Floats &actual, const Floats &expected) {
    require(actual.size() == expected.size() && !expected.empty(), "output length");
    double square = 0, magnitude = 0, max_abs = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        require(std::isfinite(actual[i]) && std::isfinite(expected[i]), "nonfinite output");
        const double residual = std::abs(double(actual[i]) - double(expected[i]));
        square += residual * residual;
        magnitude += double(expected[i]) * double(expected[i]);
        max_abs = std::max(max_abs, residual);
    }
    return {std::sqrt(magnitude ? square / magnitude : square), max_abs};
}

void verify_precision(const Floats &actual, const Floats &expected) {
    const Error diff = error(actual, expected);
    require(diff.relative_l2 <= 5e-6 && diff.max_abs <= 0.001, "output differs from reference");
}

void verify_block(const Prepared &prepared, const std::vector<int32_t> &dots, Block block, const Floats &physical) {
    for (unsigned row = 0; row < tile_m; ++row) {
        for (unsigned o = 0; o < prepared.pn; ++o) {
            const float output = physical[size_t(row) * prepared.pn + o];
            if (row >= block.rows || o >= prepared.n) require(output == 0, "nonzero padded row or column");
            else {
                const auto dot = dots[(block.first + row) * prepared.n + o];
                require(std::abs(int64_t(dot)) < (int64_t(1) << 24), "fixture outside FP32 integer precision");
                require(std::isfinite(output) && std::abs(double(output) - dot) <= 0.125, "FP32 integer dot differs");
            }
        }
    }
}

template<class Range>
void save(const std::string &name, const Range &values) {
    std::ofstream file(name, std::ios::binary | std::ios::trunc);
    require(bool(file), "create output artifact");
    file.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(typename Range::value_type));
    file.close();
    require(bool(file), "write output artifact");
}

struct Timing { uint64_t gather = 0, h2d = 0, enqueue = 0, submit_wait = 0, d2h = 0, scatter = 0; };

#ifdef KL1_MATH_HOST_ONLY
template<class Scatter>
Floats exercise_cpu(const Prepared &prepared, const std::vector<int32_t> &dots,
                    const std::vector<Request> &requests, Route route, Scatter scatter) {
    Floats physical(size_t(tile_m) * prepared.pn), result(prepared.rows * prepared.n);
    Codes x(size_t(tile_m) * prepared.pk);
    for (const Block &block : schedule(requests, route)) {
        prepared.gather(block, x);
        for (unsigned row = 0; row < tile_m; ++row)
            for (unsigned o = 0; o < prepared.pn; ++o) {
                int dot = 0;
                for (unsigned i = 0; i < prepared.pk; ++i)
                    dot += int(x[size_t(row) * prepared.pk + i]) * prepared.w[size_t(o) * prepared.pk + i];
                physical[size_t(row) * prepared.pn + o] = float(dot);
            }
        verify_block(prepared, dots, block, physical);
        scatter(block, physical, result);
    }
    return result;
}
#endif

[[maybe_unused]] void negative_controls(const Prepared &prepared, const Reference &ref, const Workload &work, const Floats &cpu) {
    Floats broken = ref.int8_rounded;
    broken[0] += 1;
    bool rejected = false;
    try { verify_precision(broken, ref.int8_rounded); }
    catch (const std::runtime_error &) { rejected = true; }
    require(rejected, "corrupt output negative control escaped");
    const Block block{0, 1};
    Floats physical(size_t(tile_m) * prepared.pn);
    for (unsigned o = 0; o < prepared.n; ++o) physical[o] = float(ref.dots[o]);
    physical[prepared.pn] = 1;
    rejected = false;
    try { verify_block(prepared, ref.dots, block, physical); }
    catch (const std::runtime_error &) { rejected = true; }
    require(rejected, "padding poison negative control escaped");
    if (work.requests[0].op == Operation::image)
        require(error(scalar_float(work, true), cpu).relative_l2 > 0.1, "flipped kernel negative control escaped");
    else if (work.requests.size() > 1) {
        broken = ref.int8_rounded;
        std::swap_ranges(broken.begin(), broken.begin() + prepared.n,
                         broken.begin() + size_t(work.requests[0].rows) * prepared.n);
        require(error(broken, ref.int8_rounded).max_abs > 0.1, "swapped request negative control escaped");
    }
}

#ifndef KL1_MATH_HOST_ONLY

constexpr size_t guard = 4096;
constexpr uint8_t poison = 0xa5;

void sdk(int rc) {
    if (rc) throw std::runtime_error("SDK status " + std::to_string(rc));
}

struct Region {
    explicit Region(size_t payload) : initial(payload + 2 * guard, poison) {}
    std::vector<uint8_t> initial;
    void *allocation = nullptr;

    size_t bytes() const { return initial.size() - 2 * guard; }
    uintptr_t address() const { return reinterpret_cast<uintptr_t>(allocation); }
    void *data() const { return reinterpret_cast<void *>(address() + guard); }

    void allocate() {
        const auto length = initial.size();
        sdk(xpu_malloc(&allocation, length, XPU_MEM_MAIN));
        require(address() && address() % 64 == 0 && address() <= UINTPTR_MAX - length &&
                (address() >> 32) == ((address() + length - 1) >> 32), "guarded aperture");
        sdk(xpu_memcpy(allocation, initial.data(), length, XPU_HOST_TO_DEVICE));
        sdk(xpu_wait(nullptr));
    }

    void upload(const void *src, size_t size) const {
        require(size == bytes(), "upload size");
        sdk(xpu_memcpy(data(), src, size, XPU_HOST_TO_DEVICE));
        sdk(xpu_wait(nullptr));
    }

    void download(void *dst, size_t size) const {
        require(size == bytes(), "download size");
        sdk(xpu_memcpy(dst, data(), size, XPU_DEVICE_TO_HOST));
        sdk(xpu_wait(nullptr));
    }

    void check(const void *src, size_t unchanged_bytes) const {
        require(unchanged_bytes <= bytes(), "immutable check length");
        std::vector<uint8_t> actual(initial.size());
        sdk(xpu_memcpy(actual.data(), allocation, actual.size(), XPU_DEVICE_TO_HOST));
        sdk(xpu_wait(nullptr));
        require(std::equal(actual.begin(), actual.begin() + guard, initial.begin()) &&
                std::equal(actual.end() - guard, actual.end(), initial.end() - guard), "allocation guard changed");
        require(!unchanged_bytes || std::memcmp(actual.data() + guard, src, unchanged_bytes) == 0, "immutable view changed");
    }

    int close() {
        if (!allocation) return 0;
        void *old = allocation;
        allocation = nullptr;
        return xpu_free(old);
    }
};

struct Device {
    XPUStream stream = nullptr;
    void *context = nullptr;
    std::array<float, 16> scale{}, empty{};
    std::array<Region, 6> buffer;
    std::array<void *, 16> views{};

    explicit Device(const Prepared &p) : buffer{Region(size_t(tile_m) * p.pk), Region(p.w.size()),
        Region(size_t(tile_m) * p.pn * sizeof(float)), Region(64), Region(64), Region(64)} {}

    void open(unsigned pd, const Prepared &p) {
        phase = "device identity";
        int available = 0, current = -1;
        uint64_t pci = 0, model = 0;
        sdk(xpu_device_count(&available));
        sdk(xpu_set_device(pd));
        sdk(xpu_current_device(&current));
        sdk(xpu_device_get_attr(&pci, XPUATTR_PCI_ADDRESS, pd));
        sdk(xpu_device_get_attr(&model, XPUATTR_MODEL, pd));
        require(available == 2 && current == int(pd) && pci == 0x100 && model == 0, "K200 identity");
        phase = "context and allocation";
        uint64_t bytes = 0;
        for (const auto &r : buffer) bytes += r.initial.size();
        require(bytes <= 8u << 20, "math component allocation bound");
        sdk(xpu_stream_create(&stream));
        sdk(kl1m_open(stream, &context));
        constexpr std::array<unsigned, 6> slots{0, 4, 8, 2, 6, 12};
        for (unsigned i = 0; i < buffer.size(); ++i) {
            auto &r = buffer[i];
            r.allocate();
            views[slots[i]] = r.data();
            for (unsigned j = 0; j < i; ++j) {
                const auto &prior = buffer[j];
                require(r.address() + r.initial.size() <= prior.address() ||
                        prior.address() + prior.initial.size() <= r.address(), "overlapping allocation");
            }
        }
        scale.fill(code_max);
        buffer[1].upload(p.w.data(), p.w.size());
        buffer[3].upload(scale.data(), sizeof(scale));
        buffer[4].upload(scale.data(), sizeof(scale));
        buffer[5].upload(empty.data(), sizeof(empty));
        phase = "negative device views";
        auto alias = views;
        alias[8] = views[0];
        require(kl1m_run(context, stream, tile_m - 1, p.pn, p.pk, 1, views.data()) == K2RT_INVALID &&
                kl1m_run(context, stream, tile_m, p.pn, p.pk, 1, alias.data()) == K2RT_INVALID,
                "boundary or overlapping view negative control escaped");
        for (const auto &r : buffer) r.check(nullptr, 0);
    }

    template<class Scatter>
    Floats run(const Prepared &p, const std::vector<int32_t> &dots, const std::vector<Request> &requests,
               Route route, Timing &timing, Scatter scatter) {
        Floats physical(size_t(tile_m) * p.pn), result(p.rows * p.n);
        Codes activation(size_t(tile_m) * p.pk);
        const std::vector<uint8_t> sentinel(physical.size() * sizeof(float), poison);
        for (const auto &block : schedule(requests, route)) {
            phase = "gather and activation H2D";
            auto start = now();
            p.gather(block, activation);
            const auto gathered = now();
            buffer[0].upload(activation.data(), activation.size());
            timing.gather += gathered - start;
            timing.h2d += now() - gathered;
            buffer[2].upload(sentinel.data(), sentinel.size());
            phase = "XDNN submit and wait";
            start = now();
            const int rc = kl1m_run(context, stream, tile_m, p.pn, p.pk, 1, views.data());
            const auto submitted = now();
            sdk(xpu_wait(stream));
            sdk(rc);
            timing.enqueue += submitted - start;
            timing.submit_wait += now() - start;
            phase = "physical output download and verification";
            start = now();
            buffer[2].download(physical.data(), physical.size() * sizeof(float));
            timing.d2h += now() - start;
            verify_block(p, dots, block, physical);
            start = now();
            scatter(block, physical, result);
            timing.scatter += now() - start;
            buffer[0].check(activation.data(), activation.size());
            buffer[2].check(nullptr, 0);
            std::array<float, 16> actual{};
            buffer[5].download(actual.data(), sizeof(actual));
            for (unsigned i = 0; i < actual.size(); ++i)
                require(i < 4 ? std::isfinite(actual[i]) : actual[i] == 0, "output scale boundary");
            buffer[5].check(nullptr, 0);
        }
        buffer[1].check(p.w.data(), p.w.size());
        buffer[3].check(scale.data(), sizeof(scale));
        buffer[4].check(scale.data(), sizeof(scale));
        return result;
    }

    int close() {
        if (!stream) return 0;
        if (const int rc = xpu_wait(stream)) return rc;
        if (const int rc = xpu_wait(nullptr)) return rc;
        int error = 0;
        if (context) {
            error = kl1m_destroy(context);
            context = nullptr;
        }
        for (auto it = buffer.rbegin(); it != buffer.rend(); ++it) {
            const int rc = it->close();
            if (!error) error = rc;
        }
        const int rc = xpu_stream_destroy(stream);
        stream = nullptr;
        return error ? error : rc;
    }

    ~Device() {
        if (stream) {
            const int rc = close();
            if (rc) std::fprintf(stderr, "math07 cleanup status=%d\n", rc);
        }
    }
};

void check_library(const void *symbol, const char *path) {
    Dl_info info{};
    require(symbol && dladdr(symbol, &info) && info.dli_fname &&
            std::filesystem::canonical(info.dli_fname) == std::filesystem::canonical(path), "loaded SDK identity");
}

#endif

unsigned number(const char *value, unsigned maximum) {
    size_t digits = 0;
    const auto parsed = std::stoul(value, &digits);
    require(digits == std::strlen(value) && parsed <= maximum, "numeric argument range");
    return static_cast<unsigned>(parsed);
}

}  // namespace

#ifdef KL1_MATH_INDEPENDENT
#include "independent_check.hpp"
#else
int main(int argc, char **argv) {
    try {
#ifdef KL1_MATH_HOST_ONLY
        require(argc == 3, "expected WORKLOAD SEED");
#else
        require(argc == 7 || argc == 8, "expected WORKLOAD SEED PD ROUNDS XRE XDNN [ROUTE]");
        const bool replay = argc == 8;
        const std::string selected = replay ? argv[7] : "";
        require(!replay || selected == "packed" || selected == "separate", "unknown replay route");
#endif
        const unsigned seed = number(argv[2], 65535);
        const Workload work(argv[1], seed);
        phase = "host preparation and complete reference";
        const auto start = now();
        const Prepared prepared(work.requests, work.weight, work.bias, work.n, work.k);
        const auto prepared_ns = now() - start;
        const Reference reference(work, prepared);
        const auto fp_start = now();
        const Floats fp32 = scalar_float(work);
        const auto fp32_ns = now() - fp_start;
        verify_precision(fp32, reference.fp64_rounded);
        negative_controls(prepared, reference, work, fp32);
        const auto quantization = error(reference.int8_rounded, reference.fp64_rounded);
        require(quantization.relative_l2 <= 0.025, "fixture INT8 approximation threshold");
        const size_t separate = schedule(work.requests, Route::separate).size();
        const size_t packed = schedule(work.requests, Route::packed).size();
        std::printf("{\"event\":\"math_config\",\"workload\":\"%s\",\"seed\":%u,\"logical_m\":%zu,\"n\":%u,\"k\":%u,"
                    "\"physical_m\":%u,\"physical_n\":%u,\"physical_k\":%u,\"separate_calls\":%zu,\"packed_calls\":%zu,"
                    "\"host_prepare_ns\":%llu,\"host_scalar_fp32_ns\":%llu,\"int8_vs_fp64_l2\":%.9g,\"int8_vs_fp64_max_abs\":%.9g,"
                    "\"logical_muladd_ops\":%llu,\"separate_padded_muladd_ops\":%llu,\"packed_padded_muladd_ops\":%llu}\n",
                    argv[1], seed, prepared.rows, work.n, work.k, tile_m, prepared.pn, prepared.pk, separate, packed,
                    (unsigned long long)prepared_ns, (unsigned long long)fp32_ns, quantization.relative_l2, quantization.max_abs,
                    2ull * prepared.rows * work.n * work.k, 2ull * separate * tile_m * prepared.pn * prepared.pk,
                    2ull * packed * tile_m * prepared.pn * prepared.pk);
        Floats result_separate, result_packed;
        const auto scatter = [&](Block block, const Floats &physical, Floats &result) {
            prepared.scatter(block, physical, work.bias, result);
        };
#ifdef KL1_MATH_HOST_ONLY
        result_separate = exercise_cpu(prepared, reference.dots, work.requests, Route::separate, scatter);
        result_packed = exercise_cpu(prepared, reference.dots, work.requests, Route::packed, scatter);
        const size_t calls = 0;
#else
        const auto pd = number(argv[3], 1), rounds = number(argv[4], 4);
        require(rounds && rounds % 2 == 0, "need two traversal orders");
        phase = "SDK library identity";
        check_library(dlsym(RTLD_DEFAULT, "xpu_wait"), argv[5]);
        check_library(reinterpret_cast<const void *>(&baidu::xpu::api::create_context), argv[6]);
        Device device(prepared);
        const auto cold_start = now();
        device.open(pd, prepared);
        std::printf("{\"event\":\"math_cold\",\"pd\":%u,\"open_upload_audit_ns\":%llu}\n", pd,
                    (unsigned long long)(now() - cold_start));
        for (unsigned round = 0; round < rounds; ++round) {
            for (unsigned slot = 0; slot < (replay ? 1u : 2u); ++slot) {
                const bool packing = replay ? selected == "packed" : ((round + (seed >> 1)) % 2) != slot;
                const Route route = packing ? Route::packed : Route::separate;
                Timing t;
                auto actual = device.run(prepared, reference.dots, work.requests, route, t, scatter);
                verify_precision(actual, reference.int8_rounded);
                auto &prior = packing ? result_packed : result_separate;
                require(prior.empty() || prior == actual, "same route repeat changed output");
                prior = std::move(actual);
                std::printf("{\"event\":\"math_timing\",\"round\":%u,\"slot\":%u,\"route\":\"%s\",\"calls\":%zu,"
                            "\"host_pack_ns\":%llu,\"activation_h2d_ns\":%llu,\"enqueue_ns\":%llu,\"submit_wait_ns\":%llu,"
                            "\"result_d2h_ns\":%llu,\"host_scatter_ns\":%llu,\"pipeline_ns\":%llu}\n",
                            round, slot, packing ? "packed" : "separate", packing ? packed : separate,
                            (unsigned long long)t.gather, (unsigned long long)t.h2d, (unsigned long long)t.enqueue,
                            (unsigned long long)t.submit_wait, (unsigned long long)t.d2h, (unsigned long long)t.scatter,
                            (unsigned long long)(t.gather + t.h2d + t.submit_wait + t.d2h + t.scatter));
            }
        }
        phase = "retire device owner";
        sdk(device.close());
        const size_t calls = rounds * (replay ? (selected == "packed" ? packed : separate) : packed + separate);
        if (replay) {
            phase = "selected-route output artifacts";
            const auto &result = selected == "packed" ? result_packed : result_separate;
            verify_precision(result, reference.int8_rounded);
            save("selected.f32", result);
            save("y.bin", result);
            save("reference-int8.f32", reference.int8_rounded);
            const auto difference = error(result, reference.int8_rounded);
            std::printf("{\"event\":\"math_replay_pass\",\"route\":\"%s\",\"calls\":%zu,\"verified_logical_words\":%zu,"
                        "\"reference_l2\":%.9g,\"reference_max_abs\":%.9g}\n", selected.c_str(), calls, result.size(),
                        difference.relative_l2, difference.max_abs);
            return 0;
        }
#endif
        phase = "cross-route verification and artifacts";
        verify_precision(result_separate, reference.int8_rounded);
        verify_precision(result_packed, reference.int8_rounded);
        require(result_separate == result_packed, "packed and separate outputs changed");
        save("y.bin", result_packed);
        save("separate.f32", result_separate);
        save("packed.f32", result_packed);
        save("reference-int8.f32", reference.int8_rounded);
        save("reference-fp64-rounded.f32", reference.fp64_rounded);
        save("cpu-fp32.f32", fp32);
        const Error device_error = error(result_packed, reference.int8_rounded);
        std::printf("{\"event\":\"math_pass\",\"calls\":%zu,\"verified_logical_words\":%zu,\"reference_l2\":%.9g,"
                    "\"reference_max_abs\":%.9g,\"fallback_route\":\"%s\"}\n", calls, result_packed.size(),
                    device_error.relative_l2, device_error.max_abs,
                    choose(work.requests) == Route::packed ? "packed" : "separate");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "math07 phase=%s error=%s\n", phase, e.what());
        return 1;
    }
}
#endif
