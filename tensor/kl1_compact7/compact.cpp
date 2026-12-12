#include <xpu/runtime.h>
#include <xpu/xdnn.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace api = baidu::xpu::api;
namespace {
constexpr size_t guard = 64;
constexpr uint8_t canary = 0xb7;
constexpr double source_limit = 0.01;

void require(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

void sdk(int result, const char *message) {
    if (result != 0) throw std::runtime_error(std::string(message) + ": " + std::to_string(result));
}

uint64_t now() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

float decode_half(uint16_t bits) {
    const int exponent = (bits >> 10) & 31;
    const int fraction = bits & 1023;
    require(exponent != 31, "nonfinite Q8_0 scale");
    const float magnitude = std::ldexp(float((exponent ? 1024 : 0) + fraction), exponent ? exponent - 25 : -24);
    return bits & 0x8000 ? -magnitude : magnitude;
}

uint32_t random_word(uint32_t &state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

int8_t quantize(double value, double step) {
    const auto code = std::lround(value / step);
    require(code >= -127 && code <= 127, "int8 quantization range");
    return static_cast<int8_t>(code);
}

struct Error {
    double squared = 0, norm = 0, max_abs = 0;
    void add(double actual, double expected) {
        require(std::isfinite(actual) && std::isfinite(expected), "nonfinite comparison");
        const double diff = actual - expected;
        squared += diff * diff;
        norm += expected * expected;
        max_abs = std::max(max_abs, std::abs(diff));
    }
    double l2() const { return std::sqrt(squared / norm); }
};

struct Fixture {
    int n, k, m, physical;
    std::vector<float> original_a, original_w, channel_max;
    std::vector<int8_t> a, channel, high, residual;
    std::vector<double> source_ref, channel_ref, dual_ref, swapped_ref, mixed_ref, half_ref;
    float amax = 0, wmax = 0, rmax = 0;

    Fixture(int rows, int cols, int logical, int issued, const char *path)
        : n(rows), k(cols), m(logical), physical(issued), original_a(size_t(m) * k), original_w(size_t(n) * k),
          channel_max(n), a(size_t(physical) * k), channel(original_w.size()), high(original_w.size()),
          residual(original_w.size()), source_ref(size_t(m) * n), channel_ref(source_ref.size()),
          dual_ref(source_ref.size()), swapped_ref(source_ref.size()), mixed_ref(source_ref.size()),
          half_ref(source_ref.size()) {
        std::ifstream file(path, std::ios::binary);
        require(bool(file), "open original weights");
        std::vector<uint8_t> raw(size_t(n) * k / 32 * 34);
        require(bool(file.read(reinterpret_cast<char *>(raw.data()), raw.size())) && file.peek() == EOF,
                "Q8_0 file length");
        for (size_t base = 0; base < original_w.size(); base += 32) {
            const auto *block = raw.data() + base / 32 * 34;
            const auto d = decode_half(uint16_t(block[0] | (unsigned(block[1]) << 8)));
            for (int i = 0; i < 32; ++i) {
                const int code = block[2 + i] < 128 ? block[2 + i] : int(block[2 + i]) - 256;
                const float value = d * code;
                original_w[base + i] = value;
                auto &peak = channel_max[(base + i) / k];
                peak = std::max(peak, std::abs(value));
            }
        }
        wmax = *std::max_element(channel_max.begin(), channel_max.end());
        uint32_t state = 0xa11c64f3;
        for (auto &value : original_a) {
            // A centered, deterministic distribution with heavier shoulders than uniform noise.
            int sample = 0;
            for (int i = 0; i < 6; ++i) sample += int(random_word(state) & 1023) - 512;
            value = std::ldexp(float(sample), -10);
            amax = std::max(amax, std::abs(value));
        }
        require(wmax > 0 && amax > 0, "zero fixture");
        const double as = double(amax) / 127, ws = double(wmax) / 127;
        for (size_t i = 0; i < original_a.size(); ++i) a[i] = quantize(original_a[i], as);
        double peak_residual = 0;
        for (size_t i = 0; i < original_w.size(); ++i) {
            const double local = double(channel_max[i / k]) / 127;
            channel[i] = local > 0 ? quantize(original_w[i], local) : 0;
            high[i] = quantize(original_w[i], ws);
            peak_residual = std::max(peak_residual, std::abs(double(original_w[i]) - high[i] * ws));
        }
        rmax = float(peak_residual);
        if (double(rmax) < peak_residual) rmax = std::nextafter(rmax, std::numeric_limits<float>::infinity());
        if (rmax == 0) rmax = 1;
        const double rs = double(rmax) / 127;
        for (size_t i = 0; i < original_w.size(); ++i)
            residual[i] = quantize(double(original_w[i]) - high[i] * ws, rs);
        for (int row = 0; row < m; ++row) {
            for (int col = 0; col < n; ++col) {
                int64_t dot_channel = 0, dot_hi = 0, dot_lo = 0;
                double dot_source = 0, dot_mixed = 0, dot_half = 0;
                for (int i = 0; i < k; ++i) {
                    const auto ai = size_t(row) * k + i, wi = size_t(col) * k + i;
                    dot_source += double(original_a[ai]) * double(original_w[wi]);
                    const double half_a = float(float16(original_a[ai]));
                    dot_mixed += half_a * int(channel[wi]);
                    dot_half += half_a * float(float16(original_w[wi]));
                    dot_channel += int(a[ai]) * int(channel[wi]);
                    dot_hi += int(a[ai]) * int(high[wi]);
                    dot_lo += int(a[ai]) * int(residual[wi]);
                }
                const auto index = size_t(row) * n + col;
                source_ref[index] = dot_source;
                channel_ref[index] = double(dot_channel) * as * (double(channel_max[col]) / 127);
                swapped_ref[index] = double(dot_channel) * as * (double(channel_max[(col + n / 2) % n]) / 127);
                dual_ref[index] = double(dot_hi) * as * ws + double(dot_lo) * as * rs;
                mixed_ref[index] = dot_mixed * (double(channel_max[col]) / 127);
                half_ref[index] = float(float16(float(dot_half)));
            }
        }
    }
};

Error compare(const std::vector<double> &a, const std::vector<double> &b) {
    Error error;
    for (size_t i = 0; i < a.size(); ++i) error.add(a[i], b[i]);
    return error;
}

struct Device {
    XPUStream stream = nullptr;
    api::Context *ctx = nullptr;
    void open(int pd) {
        int count = 0, actual = -1;
        uint64_t pci = 0, model = 0;
        sdk(xpu_device_count(&count), "device count");
        sdk(xpu_set_device(pd), "device select");
        sdk(xpu_current_device(&actual), "current device");
        sdk(xpu_device_get_attr(&pci, XPUATTR_PCI_ADDRESS, pd), "device PCI");
        sdk(xpu_device_get_attr(&model, XPUATTR_MODEL, pd), "device model");
        require(count == 2 && actual == pd && pci == 0x100 && model == 0, "K200 identity");
        sdk(xpu_stream_create(&stream), "stream create");
        ctx = api::create_context();
        require(stream && ctx, "stream and context");
        ctx->set_stream(stream, false);
        sdk(ctx->set_ncluster(1), "XDNN cluster");
        sdk(ctx->set_nsdnn(4), "XDNN SDNN");
        require(ctx->get_stream() == stream && ctx->dev().type() == api::kXPU1 && ctx->max_ptr_size() == 4 &&
                ctx->ncluster() == 1 && ctx->nsdnn() == 4, "XDNN KL1 placement");
    }
    void close() {
        if (ctx) {
            ctx->set_stream(nullptr, false);
            api::destroy_context(ctx);
            ctx = nullptr;
        }
        if (stream) {
            const auto owned = stream;
            stream = nullptr;
            sdk(xpu_stream_destroy(owned), "stream destroy");
        }
    }
    ~Device() { try { close(); } catch (...) {} }
};

struct Buffer {
    void *base = nullptr;
    size_t bytes = 0;
    Buffer() = default;
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    template <typename T> T *ptr() const {
        return reinterpret_cast<T *>(static_cast<uint8_t *>(base) + guard);
    }
    void open(size_t size, const void *initial = nullptr) {
        bytes = size;
        sdk(xpu_malloc(&base, bytes + 2 * guard, XPU_MEM_MAIN), "allocate");
        const auto start = reinterpret_cast<uintptr_t>(base);
        require(start % guard == 0 && (start >> 32) == ((start + bytes + 2 * guard - 1) >> 32), "allocation range");
        std::vector<uint8_t> host(bytes + 2 * guard, canary);
        if (initial) std::memcpy(host.data() + guard, initial, bytes);
        sdk(xpu_memcpy(base, host.data(), host.size(), XPU_HOST_TO_DEVICE), "upload");
    }
    void check_guards() const {
        if (!base) return;
        std::array<uint8_t, guard> host{};
        for (const auto *address : {static_cast<uint8_t *>(base), ptr<uint8_t>() + bytes}) {
            sdk(xpu_memcpy(host.data(), address, guard, XPU_DEVICE_TO_HOST), "read canary");
            require(std::all_of(host.begin(), host.end(), [](uint8_t x) { return x == canary; }), "device canary");
        }
    }
    void close() {
        if (!base) return;
        const auto owned = base;
        base = nullptr;
        sdk(xpu_free(owned), "free");
    }
    ~Buffer() { try { close(); } catch (...) {} }
};

void run(const Fixture &f, const std::string &mode, int pd, int rounds) {
    const bool dual = mode == "dual", negative = mode == "negative";
    const bool mixed = mode == "mixed16" || mode == "mixed32", half = mode == "half", pc = mode == "pc";
    const size_t outputs = size_t(f.physical) * f.n;
    const size_t output_bytes = outputs * sizeof(float);
    Device d;
    d.open(pd);
    Buffer a, w, rw, amax, wmax, rmax, ymax, y1, y2, output, scales;
    const std::array<float, 4> as{f.amax, f.amax, f.amax, f.amax};
    const float peak = dual ? f.wmax : 1;
    const std::array<float, 4> ws{peak, peak, peak, peak}, rs{f.rmax, f.rmax, f.rmax, f.rmax}, zero{};
    if (mixed || half) {
        std::vector<float16> rounded(f.a.size(), float16(0.0f));
        std::transform(f.original_a.begin(), f.original_a.end(), rounded.begin(), [](float v) { return float16(v); });
        a.open(rounded.size() * sizeof(float16), rounded.data());
    } else {
        a.open(f.a.size(), f.a.data());
    }
    if (half) {
        std::vector<float16> rounded(f.original_w.begin(), f.original_w.end());
        w.open(rounded.size() * sizeof(float16), rounded.data());
    } else {
        w.open(f.channel.size(), dual ? f.high.data() : f.channel.data());
    }
    amax.open(sizeof(as), as.data());
    wmax.open(sizeof(ws), ws.data());
    ymax.open(sizeof(zero), zero.data());
    y1.open(output_bytes);
    output.open(half ? outputs * sizeof(float16) : output_bytes);
    if (dual) {
        rw.open(f.residual.size(), f.residual.data());
        rmax.open(sizeof(rs), rs.data());
        y2.open(output_bytes);
    } else if (!half) {
        auto factors = f.channel_max;
        if (negative) std::rotate(factors.begin(), factors.begin() + f.n / 2, factors.end());
        scales.open(factors.size() * sizeof(float), factors.data());
    }
    const api::Activation_t linear(api::Activation_t::LINEAR);
    const std::vector<int> shape{f.physical, f.n}, factor_shape{f.n};
    auto fc = [&](const Buffer &weight, const Buffer &weight_max, const Buffer &y) {
        sdk(api::fc_fusion<int8_t, int8_t, float, int8_t>(
                d.ctx, a.ptr<int8_t>(), weight.ptr<int8_t>(), y.ptr<float>(), f.physical, f.n, f.k,
                false, true, amax.ptr<float>(), weight_max.ptr<float>(), ymax.ptr<float>(), f.k, f.k, f.n,
                1, 0, nullptr, linear), "XDNN FC");
    };
    for (int round = 0; round < rounds; ++round) {
        const auto start = now();
        if (half) {
            sdk(api::fc_fusion<float16, float16, float16, float>(
                    d.ctx, a.ptr<float16>(), w.ptr<float16>(), output.ptr<float16>(), f.physical, f.n, f.k,
                    false, true, nullptr, nullptr, ymax.ptr<float>(), f.k, f.k, f.n, 1, 0, nullptr, linear),
                "XDNN FP16 FC");
        } else if (pc) {
            sdk(api::fc_fusion_pc<int8_t, int8_t, float, int8_t>(
                    d.ctx, a.ptr<int8_t>(), w.ptr<int8_t>(), output.ptr<float>(), f.physical, f.n, f.k,
                    false, true, amax.ptr<float>(), wmax.ptr<float>(), ymax.ptr<float>(), f.k, f.k, f.n,
                    1, 0, nullptr, scales.ptr<float>(), linear), "XDNN per-channel FC");
        } else if (mixed) {
            auto mixed_fc = [&](auto gemm) {
                return api::fc_fusion<float16, int8_t, float, decltype(gemm)>(
                    d.ctx, a.ptr<float16>(), w.ptr<int8_t>(), y1.ptr<float>(), f.physical, f.n, f.k,
                    false, true, nullptr, wmax.ptr<float>(), ymax.ptr<float>(), f.k, f.k, f.n,
                    1, 0, nullptr, linear);
            };
            sdk(mode == "mixed16" ? mixed_fc(float16(0.0f)) : mixed_fc(0.0f), "XDNN mixed FC");
        } else {
            fc(w, wmax, y1);
        }
        if (dual) {
            fc(rw, rmax, y2);
            sdk(api::broadcast_add<float>(d.ctx, y1.ptr<float>(), y2.ptr<float>(), output.ptr<float>(), shape, shape),
                "XDNN output add");
        } else if (!half && !pc) {
            sdk(api::broadcast_mul<float>(d.ctx, y1.ptr<float>(), scales.ptr<float>(), output.ptr<float>(), shape, factor_shape),
                "XDNN output channel multiply");
        }
        const auto submitted = now();
        sdk(xpu_wait(d.stream), "wait");
        const auto end = now();
        std::printf("{\"event\":\"compact_sample\",\"round\":%d,\"submit_ns\":%llu,\"submit_wait_ns\":%llu}\n",
                    round, static_cast<unsigned long long>(submitted - start), static_cast<unsigned long long>(end - start));
    }
    std::vector<float> host(outputs);
    if (half) {
        std::vector<float16> values(outputs);
        sdk(xpu_memcpy(values.data(), output.ptr<float16>(), outputs * sizeof(float16), XPU_DEVICE_TO_HOST), "FP16 download");
        std::transform(values.begin(), values.end(), host.begin(), [](float16 v) { return float(v); });
    } else {
        sdk(xpu_memcpy(host.data(), output.ptr<float>(), output_bytes, XPU_DEVICE_TO_HOST), "output download");
    }
    const auto &reference = half ? f.half_ref : mixed ? f.mixed_ref :
                            dual ? f.dual_ref : negative ? f.swapped_ref : f.channel_ref;
    Error integer_error, source_error, channel_error;
    for (size_t i = 0; i < outputs; ++i) {
        if (i >= reference.size()) {
            require(host[i] == 0, "nonzero physical padding");
            continue;
        }
        integer_error.add(host[i], reference[i]);
        source_error.add(host[i], f.source_ref[i]);
        channel_error.add(host[i], f.channel_ref[i]);
        const double abs_limit = (half || mixed) ? 2e-3 : 2e-5;
        const double rel_limit = (half || mixed) ? 1e-3 : 7e-6;
        require(std::abs(host[i] - reference[i]) <= abs_limit + rel_limit * std::abs(reference[i]), "format oracle element");
    }
    require(integer_error.l2() <= ((half || mixed) ? 0.001 : 8e-6), "format oracle L2");
    if (negative) require(channel_error.l2() > 0.03, "wrong-channel control did not separate");
    std::ofstream raw("output.f32", std::ios::binary);
    raw.write(reinterpret_cast<const char *>(host.data()), f.source_ref.size() * sizeof(float));
    raw.close();
    require(bool(raw), "output file");
    for (auto *r : {&a, &w, &rw, &amax, &wmax, &rmax, &ymax, &y1, &y2, &output, &scales}) {
        r->check_guards();
        r->close();
    }
    d.close();
    const size_t weight_bytes = half ? 2 * f.channel.size() :
        f.channel.size() + (dual ? f.residual.size() + 2 * guard : f.n * sizeof(float) + guard);
    std::printf("{\"event\":\"compact_pass\",\"mode\":\"%s\",\"pd\":%d,\"n\":%d,\"k\":%d,\"m\":%d,"
                "\"physical_m\":%d,\"ncluster\":1,\"nsdnn\":4,\"rounds\":%d,\"resident_weight_bytes\":%zu,"
                "\"relative_l2_format\":%.9g,\"max_abs_format\":%.9g,\"relative_l2_source\":%.9g,"
                "\"relative_l2_correct_channel\":%.9g,\"source_gate\":%s}\n",
                mode.c_str(), pd, f.n, f.k, f.m, f.physical, rounds, weight_bytes, integer_error.l2(),
                integer_error.max_abs, source_error.l2(), channel_error.l2(), source_error.l2() <= source_limit ? "true" : "false");
}
}  // namespace

int main(int argc, char **argv) try {
    require(argc == 6 || argc == 9, "usage: compact MODE N K M FIXTURE [PD PHYSICAL_M ROUNDS]");
    const std::string mode = argv[1];
    const int n = std::stoi(argv[2]), k = std::stoi(argv[3]), m = std::stoi(argv[4]);
    require((n == 128 && k == 128) || ((n == 2048 || n == 6144) && k == 2048), "fixture shape");
    require(m == 1 || m == 4, "logical M");
    if (argc == 6) {
        require(mode == "host", "host mode");
        const Fixture fixture(n, k, m, 32, argv[5]);
        const Error channel = compare(fixture.channel_ref, fixture.source_ref);
        const Error dual = compare(fixture.dual_ref, fixture.source_ref);
        const Error negative = compare(fixture.swapped_ref, fixture.channel_ref);
        const Error mixed = compare(fixture.mixed_ref, fixture.source_ref);
        const Error half = compare(fixture.half_ref, fixture.source_ref);
        require(negative.l2() > 0.03, "host wrong-scale control");
        std::printf("{\"event\":\"compact_host_pass\",\"n\":%d,\"k\":%d,\"m\":%d,"
                    "\"channel_rel_l2\":%.9g,\"dual_rel_l2\":%.9g,\"wrong_scale_rel_l2\":%.9g,"
                    "\"mixed_rel_l2\":%.9g,\"half_rel_l2\":%.9g}\n",
                    n, k, m, channel.l2(), dual.l2(), negative.l2(), mixed.l2(), half.l2());
        return 0;
    }
    const int pd = std::stoi(argv[6]), physical = std::stoi(argv[7]), rounds = std::stoi(argv[8]);
    require(mode == "channel" || mode == "dual" || mode == "negative" || mode == "pc" ||
            mode == "half" || mode == "mixed16" || mode == "mixed32", "unknown mode");
    require((physical == m || physical == 32) && (pd == 0 || pd == 1) && rounds >= 1 && rounds <= 7, "device arguments");
    const Fixture fixture(n, k, m, physical, argv[5]);
    run(fixture, mode, pd, rounds);
    return 0;
} catch (const std::exception &error) {
    std::fprintf(stderr, "compact: %s\n", error.what());
    return 2;
}
