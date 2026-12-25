#include <xpu/runtime.h>
#include <xpu/xdnn.h>
#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {
namespace xdnn = baidu::xpu::api;
constexpr size_t guard = 4096, scale_bytes = 64;
constexpr uint8_t canary = 0xa5, sentinel = 0xff;
const char *phase = "arguments";
using Clock = std::chrono::steady_clock;

void require(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

void sdk(int status) {
    if (status) throw std::runtime_error("SDK status " + std::to_string(status));
}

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

struct Shape {
    unsigned m, n, k;
};

template<class T>
float as_float(T value) { return static_cast<float>(value); }

template<class T>
T input_code(uint32_t value) {
    if constexpr (std::is_same_v<T, float16>) return float16(float(int(value % 127) - 63) / 128.0f);
    else if constexpr (std::is_same_v<T, int16_t>) return static_cast<int16_t>(int(value % 1995) - 997);
    else return static_cast<int8_t>(int(value % 255) - 127);
}

template<class T>
constexpr float unit() { return sizeof(T) == 2 ? 32767.0f : 127.0f; }

template<class A, class W, class Y>
struct Fixture {
    Shape shape;
    std::vector<A> x;
    std::vector<W> w;
    std::vector<float> full, scaled;
    int64_t max_integer_abs = 0;

    Fixture(Shape s, unsigned seed) : shape(s), x(size_t(s.m) * s.k), w(size_t(s.n) * s.k),
                                     full(size_t(s.m) * s.n), scaled(full.size()) {
        for (size_t i = 0; i < x.size(); ++i) x[i] = input_code<A>(mix(seed + uint32_t(i) + 0x507ab121u));
        for (size_t i = 0; i < w.size(); ++i) w[i] = input_code<W>(mix(seed * 17u + uint32_t(i) + 0xa5c39847u));
        if constexpr (std::is_same_v<A, int16_t>) {
            x[0] = 12345; x[1] = -12310;
            w[0] = 1000; w[1] = 999;
        }
        for (unsigned row = 0; row < s.m; ++row) {
            for (unsigned col = 0; col < s.n; ++col) {
                double dot = 0;
                for (unsigned i = s.k; i-- > 0;)
                    dot += double(as_float(x[size_t(row) * s.k + i])) * as_float(w[size_t(col) * s.k + i]);
                if constexpr (!std::is_same_v<A, float16>)
                    max_integer_abs = std::max(max_integer_abs, std::abs(int64_t(dot)));
                const auto at = size_t(row) * s.n + col;
                full[at] = as_float(Y(float(dot)));
                scaled[at] = as_float(Y(float(dot * 0.5)));
            }
        }
        require(max_integer_abs < (int64_t(1) << 31), "normal integer qualification exceeds I32 accumulator range");
    }
};

struct Buffer {
    explicit Buffer(size_t size) : initial(size + 2 * guard, canary) {}
    std::vector<uint8_t> initial;
    void *allocation = nullptr;
    size_t bytes() const { return initial.size() - 2 * guard; }
    uintptr_t start() const { return reinterpret_cast<uintptr_t>(allocation); }
    uintptr_t end() const { return start() + initial.size(); }
    template<class T> T *view() const { return reinterpret_cast<T *>(start() + guard); }

    void allocate() {
        const size_t length = initial.size();
        sdk(xpu_malloc(&allocation, length, XPU_MEM_MAIN));
        require(start() && start() % 64 == 0 && start() <= UINTPTR_MAX - length &&
                (start() >> 32) == ((end() - 1) >> 32), "guarded device aperture");
        sdk(xpu_memcpy(allocation, initial.data(), length, XPU_HOST_TO_DEVICE));
        sdk(xpu_wait(nullptr));
    }

    void reset() const {
        sdk(xpu_memcpy(view<void>(), initial.data() + guard, bytes(), XPU_HOST_TO_DEVICE));
        sdk(xpu_wait(nullptr));
    }

    void set(const void *source, size_t length) {
        require(length == bytes(), "host initialization span");
        std::memcpy(initial.data() + guard, source, length);
    }

    void set_scale(float value) {
        std::array<float, scale_bytes / sizeof(float)> values;
        values.fill(value);
        set(values.data(), sizeof(values));
    }

    void set_sentinel() { std::fill(initial.begin() + guard, initial.end() - guard, sentinel); }

    std::vector<uint8_t> check(size_t mutable_bytes) const {
        std::vector<uint8_t> out(initial.size());
        require(mutable_bytes <= bytes(), "mutation accounting exceeds payload");
        sdk(xpu_memcpy(out.data(), allocation, out.size(), XPU_DEVICE_TO_HOST));
        sdk(xpu_wait(nullptr));
        require(std::equal(out.begin(), out.begin() + guard, initial.begin()) &&
                std::equal(out.begin() + guard + mutable_bytes, out.end(), initial.begin() + guard + mutable_bytes),
                "device guard or immutable input changed");
        return out;
    }

    int close() {
        auto *free = allocation;
        allocation = nullptr;
        return free ? xpu_free(free) : 0;
    }
};

struct Device {
    XPUStream stream = nullptr;
    xdnn::Context *context = nullptr;
    std::array<Buffer, 10> regions;

    Device(size_t x, size_t w, size_t full, size_t half) : regions{
        Buffer(x), Buffer(w), Buffer(full), Buffer(half), Buffer(half), Buffer(full), Buffer(scale_bytes),
        Buffer(scale_bytes), Buffer(scale_bytes), Buffer(scale_bytes)} {}

    void open(unsigned pd) {
        int count = 0, selected = -1;
        uint64_t pci = 0, model = 0;
        sdk(xpu_device_count(&count));
        sdk(xpu_set_device(pd));
        sdk(xpu_current_device(&selected));
        sdk(xpu_device_get_attr(&pci, XPUATTR_PCI_ADDRESS, pd));
        sdk(xpu_device_get_attr(&model, XPUATTR_MODEL, pd));
        require(count == 2 && selected == int(pd) && pci == 0x100 && model == 0, "K200 identity");
        size_t total = 0;
        for (const auto &buf : regions) total += buf.initial.size();
        require(total <= (32u << 20), "component allocation budget");
        sdk(xpu_stream_create(&stream));
        context = xdnn::create_context();
        require(stream && context && context->dev().type() == xdnn::kXPU1 && context->max_ptr_size() == 4, "KL1 context");
        context->set_stream(stream, false);
        sdk(context->set_ncluster(1));
        sdk(context->set_nsdnn(4));
        require(context->get_stream() == stream && context->ncluster() == 1 && context->nsdnn() == 4, "XDNN placement");
        for (size_t i = 0; i < regions.size(); ++i) {
            auto &buf = regions[i];
            buf.allocate();
            for (size_t j = 0; j < i; ++j)
                require(buf.end() <= regions[j].start() || regions[j].end() <= buf.start(), "overlapping guarded buffers");
            buf.check(0);
        }
    }

    int close() {
        if (!stream) return 0;
        if (const int status = xpu_wait(stream)) return status;
        if (const int status = xpu_wait(nullptr)) return status;
        if (context) {
            context->set_stream(nullptr, false);
            xdnn::destroy_context(context);
            context = nullptr;
        }
        int error = 0;
        for (auto it = regions.rbegin(); it != regions.rend(); ++it) {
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
            if (rc) std::fprintf(stderr, "format8 cleanup status=%d\n", rc);
        }
    }
};

template<class Y>
std::vector<float> read_y(const Buffer &src) {
    const auto raw = src.check(src.bytes());
    std::vector<float> output(src.bytes() / sizeof(Y));
    for (size_t i = 0; i < output.size(); ++i) {
        Y value{};
        std::memcpy(&value, raw.data() + guard + i * sizeof(Y), sizeof(Y));
        output[i] = as_float(value);
        require(std::isfinite(output[i]), "nonfinite output or an unwritten sentinel");
    }
    return output;
}

struct Difference { double l2, max_abs; size_t changed; };

Difference compare(const std::vector<float> &observed, const std::vector<float> &ref) {
    require(observed.size() == ref.size() && !ref.empty(), "compare shape");
    double delta_squared = 0, reference_squared = 0, maximum = 0;
    size_t changed = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double diff = std::abs(double(observed[i]) - ref[i]);
        delta_squared += diff * diff;
        reference_squared += double(ref[i]) * ref[i];
        maximum = std::max(maximum, diff);
        changed += std::memcmp(&observed[i], &ref[i], sizeof(float)) != 0;
    }
    require(reference_squared && std::isfinite(delta_squared), "invalid reference energy");
    return {std::sqrt(delta_squared / reference_squared), maximum, changed};
}

void save(const char *file, const std::vector<float> &data) {
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char *>(data.data()), data.size() * sizeof(float));
    out.close();
    require(out.good(), "save complete output");
}

struct Timing { uint64_t enqueue, wait; };

template<class A, class W, class Y, class T>
void run(const char *mode, Shape shape, unsigned pd, unsigned rounds, unsigned seed) {
    static_assert(sizeof(float16) == 2 && sizeof(float) == 4);
    phase = "independent reference";
    const Fixture<A, W, Y> f(shape, seed);
    constexpr bool half = std::is_same_v<A, float16>;
    constexpr double tolerance = half ? 0.012 : 0.000015;
    const auto negative = compare(f.scaled, f.full);
    require(negative.l2 > 0.45 && negative.l2 < 0.55, "scale reference negative control did not separate");
    const auto [m, n, k] = shape;
    const unsigned block = n / 2;
    Device device(f.x.size() * sizeof(A), f.w.size() * sizeof(W), f.full.size() * sizeof(Y), size_t(m) * block * sizeof(Y));
    auto &b = device.regions;
    b[0].set(f.x.data(), b[0].bytes());
    b[1].set(f.w.data(), b[1].bytes());
    for (size_t i = 2; i <= 5; ++i) b[i].set_sentinel();
    b[6].set_scale(unit<A>());
    b[7].set_scale(unit<W>());
    b[8].set_scale(unit<W>() * 0.5f);
    b[9].set_scale(0);
    phase = "cold identified KL1 owner";
    const auto opened = now();
    device.open(pd);
    std::printf("{\"event\":\"format_config\",\"mode\":\"%s\",\"pd\":%u,\"m\":%u,\"n\":%u,\"k\":%u,\"seed\":%u,"
                "\"open_ns\":%llu,\"max_exact_integer_abs\":%lld}\n", mode, pd, m, n, k, seed,
                (unsigned long long)(now() - opened), (long long)f.max_integer_abs);
    const auto linear = xdnn::Activation_t(xdnn::Activation_t::LINEAR);
    unsigned submitted = 0;
    auto launch = [&](Buffer &out, unsigned first, unsigned channels, bool scaled) {
        phase = "output and scale sentinels";
        out.reset();
        b[9].reset();
        const float *xmax = half ? nullptr : b[6].view<float>();
        const float *wmax = b[scaled ? 8 : 7].view<float>();
        const auto *w = b[1].view<W>() + size_t(first) * k;
        const auto start = now();
        phase = "original XDNN FC submit";
        const int rc = xdnn::fc_fusion<A, W, Y, T>(device.context, b[0].view<A>(), w, out.view<Y>(), m, channels, k,
            false, true, xmax, wmax, b[9].view<float>(), k, k, channels, 1.f, 0.f, nullptr, linear);
        const auto enqueue_end = now();
        phase = "original XDNN FC wait";
        sdk(xpu_wait(device.stream));
        const auto end = now();
        if (rc) {
            std::printf("{\"event\":\"format_rejected\",\"status\":%d,\"earlier_success\":%u,\"first\":%u,\"n\":%u}\n",
                        rc, submitted, first, channels);
            sdk(rc);
        }
        ++submitted;
        b[9].check(4 * sizeof(float));
        return Timing{enqueue_end - start, end - start};
    };
    std::vector<float> full, divided, scaled;
    for (unsigned round = 0; round < rounds; ++round) {
        Timing timing[3]{};
        const bool divided_first = ((seed + round) % 2) != 0;
        for (unsigned slot = 0; slot < 2; ++slot) {
            const bool split = divided_first != bool(slot);
            if (split) {
                const auto a = launch(b[3], 0, block, false);
                const auto c = launch(b[4], block, block, false);
                timing[1] = {a.enqueue + c.enqueue, a.wait + c.wait};
            } else timing[0] = launch(b[2], 0, n, false);
        }
        timing[2] = launch(b[5], 0, n, true);
        phase = "guarded full output and scales";
        full = read_y<Y>(b[2]);
        auto left = read_y<Y>(b[3]);
        auto right = read_y<Y>(b[4]);
        scaled = read_y<Y>(b[5]);
        divided.resize(full.size());
        for (unsigned row = 0; row < m; ++row) {
            std::copy_n(left.begin() + size_t(row) * block, block, divided.begin() + size_t(row) * n);
            std::copy_n(right.begin() + size_t(row) * block, block, divided.begin() + size_t(row) * n + block);
        }
        for (size_t i : {0u, 1u, 6u, 7u, 8u}) b[i].check(0);
        const auto full_error = compare(full, f.full), split_error = compare(divided, f.full), scaled_error = compare(scaled, f.scaled);
        const auto independence = compare(divided, full), wrong_scale = compare(scaled, f.full);
        std::printf("{\"event\":\"format_round\",\"round\":%u,\"first\":\"%s\",\"full_enqueue_ns\":%llu,\"full_submit_wait_ns\":%llu,"
                    "\"split_enqueue_ns\":%llu,\"split_submit_wait_ns\":%llu,\"half_scale_submit_wait_ns\":%llu,"
                    "\"full_l2\":%.9g,\"split_l2\":%.9g,\"half_scale_l2\":%.9g,\"wrong_scale_l2\":%.9g,"
                    "\"split_vs_full_l2\":%.9g,\"split_vs_full_changed\":%zu,\"max_abs\":%.9g,\"full_changed\":%zu}\n",
                    round, divided_first ? "split" : "full", (unsigned long long)timing[0].enqueue, (unsigned long long)timing[0].wait,
                    (unsigned long long)timing[1].enqueue, (unsigned long long)timing[1].wait, (unsigned long long)timing[2].wait,
                    full_error.l2, split_error.l2, scaled_error.l2, wrong_scale.l2, independence.l2, independence.changed,
                    std::max({full_error.max_abs, split_error.max_abs, scaled_error.max_abs}), full_error.changed);
        save("full.f32", full);
        save("split.f32", divided);
        save("half-scale.f32", scaled);
        save("reference.f32", f.full);
        save("reference-half-scale.f32", f.scaled);
        require(std::max({full_error.l2, split_error.l2, scaled_error.l2}) <= tolerance && independence.l2 <= 2 * tolerance,
                "projection or column partition numerical gate");
        require(wrong_scale.l2 >= 0.45, "wrong-scale negative control did not reject");
    }
    phase = "retire guarded owner";
    sdk(device.close());
    save("y.bin", full);
    std::printf("{\"event\":\"format_pass\",\"calls\":%u,\"verified_words\":%zu}\n", submitted, f.full.size() * 3u * rounds);
}

unsigned number(const char *text, unsigned cap) {
    size_t bytes = 0;
    const auto value = std::stoul(text, &bytes);
    require(bytes == std::strlen(text) && value <= cap, "argument range");
    return static_cast<unsigned>(value);
}

void check_library(const void *symbol, const char *path) {
    Dl_info info{};
    require(symbol && dladdr(symbol, &info) && info.dli_fname &&
            std::filesystem::canonical(info.dli_fname) == std::filesystem::canonical(path), "loaded SDK identity");
}

}  // namespace

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    try {
        require(argc == 10, "expected FORMAT PD M N K ROUNDS SEED XRE XDNN");
        const std::string mode(argv[1]);
        const auto pd = number(argv[2], 1), rounds = number(argv[6], 4), seed = number(argv[7], 65535);
        const Shape s{number(argv[3], 32), number(argv[4], 2048), number(argv[5], 4096)};
        require(s.m && s.n >= 64 && s.n % 64 == 0 && s.k >= 128 && s.k % 64 == 0 && rounds, "format shape");
        phase = "loaded library identity";
        check_library(dlsym(RTLD_DEFAULT, "xpu_wait"), argv[8]);
        check_library(reinterpret_cast<const void *>(&xdnn::create_context), argv[9]);
        if (mode == "a8") run<int8_t, int8_t, float, int8_t>(argv[1], s, pd, rounds, seed);
        else if (mode == "i16") run<int16_t, int16_t, float, int16_t>(argv[1], s, pd, rounds, seed);
        else if (mode == "w8a16") run<float16, int8_t, float16, int8_t>(argv[1], s, pd, rounds, seed);
        else throw std::runtime_error("unknown format enables no call");
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "format8 phase=%s error=%s\n", phase, error.what());
        return 1;
    }
}
