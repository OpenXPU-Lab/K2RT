#include "../perf_controls/fixture.h"

#include <algorithm>
#include <cstdio>
#include <string>
#ifndef K2RT_VENDOR_REFERENCE
#include "../xdnn/int8_fc.h"
#include <dlfcn.h>
#include <filesystem>
#include <time.h>
#include <xpu/runtime.h>
#endif

namespace {
using namespace controls;
constexpr unsigned physical_m = 32;
#ifndef K2RT_VENDOR_REFERENCE
const char *stage = "parse";

void sdk(int rc) {
    if (rc) throw std::runtime_error("SDK status " + std::to_string(rc));
}

uint64_t now() {
    timespec t{};
    require(clock_gettime(CLOCK_MONOTONIC, &t) == 0, "monotonic clock");
    return uint64_t(t.tv_sec) * 1000000000u + t.tv_nsec;
}
#endif

struct Region {
    std::vector<uint8_t> initial;
    void *base = nullptr;

    explicit Region(size_t bytes) : initial(bytes + guard * 2, poison) {}

    uint8_t *contents() { return initial.data() + guard; }

    void fill_scale(float x) {
        for (unsigned i = 0; i < 4; ++i) std::memcpy(contents() + 4 * i, &x, 4);
    }

#ifndef K2RT_VENDOR_REFERENCE
    template<class T> T *view() const { return reinterpret_cast<T *>(uintptr_t(base) + guard); }

    void allocate() {
        sdk(xpu_malloc(&base, initial.size(), XPU_MEM_MAIN));
        const auto addr = uintptr_t(base);
        const auto bytes = initial.size();
        require(addr && addr % 64 == 0 && addr <= UINT64_MAX - bytes &&
                (addr >> 32) == ((addr + bytes - 1) >> 32), "guarded allocation aperture");
        sdk(xpu_memcpy(base, initial.data(), bytes, XPU_HOST_TO_DEVICE));
        sdk(xpu_wait(nullptr));
    }

    std::vector<uint8_t> read(bool immutable) const {
        std::vector<uint8_t> actual(initial.size());
        sdk(xpu_memcpy(actual.data(), base, actual.size(), XPU_DEVICE_TO_HOST));
        sdk(xpu_wait(nullptr));
        require(std::equal(actual.begin(), actual.begin() + guard, initial.begin()) &&
                std::equal(actual.end() - guard, actual.end(), initial.end() - guard), "allocation guards changed");
        if (immutable) require(actual == initial, "immutable view changed");
        return actual;
    }

    void close() const { sdk(xpu_free(base)); }
#endif
};

float load(const uint8_t *ptr) {
    float out;
    std::memcpy(&out, ptr, 4);
    return out;
}

int signed_byte(uint8_t value) { return value < 128 ? int(value) : int(value) - 256; }

struct Error {
    double squared = 0.0, ref = 0.0, max_abs = 0.0;

    void add(double got, double target) {
        const double delta = std::abs(got - target);
        max_abs = std::max(delta, max_abs);
        squared += delta * delta;
        ref += target * target;
    }

    double relative_l2() const { return std::sqrt(squared / ref); }
};

struct Workload {
    const Shape shape;
    const Fixture original;
    Region weights, activations, wmax{16}, xmax{16};
    std::vector<uint8_t> integer_reference;
    float xlimit = 0.0f, wlimit = 0.0f;
    Error rounding;

    explicit Workload(Shape s) : shape(s), original(s, false), weights(size_t(s.n) * s.k),
                                 activations(size_t(physical_m) * s.k), integer_reference(size_t(physical_m) * s.n * 4) {
        std::vector<float> w(size_t(s.n) * s.k);
        for (unsigned row = 0; row < s.n; ++row) {
            for (unsigned tile = 0; tile < s.tile_count(); ++tile) {
                for (unsigned block = 0; block < 4; ++block) {
                    const auto off = ((size_t(row / 32) * s.tile_count() + tile) * 32 * 4 + (row % 32 * 4 + block)) * 34;
                    const auto *packed = original.panel.data() + guard + off;
                    const float scale = half_to_float(uint16_t(packed[0] | (unsigned(packed[1]) << 8)));
                    for (unsigned col = 0; col < 32; ++col) {
                        const float value = scale * signed_byte(packed[2 + col]);
                        w[size_t(row) * s.k + tile * 128 + block * 32 + col] = value;
                        wlimit = std::max(wlimit, std::abs(value));
                    }
                }
            }
        }
        for (size_t i = 0; i < size_t(s.t) * s.k; ++i) {
            xlimit = std::max(xlimit, std::abs(load(original.x.data() + guard + 4 * i)));
        }
        require(xlimit > 0 && wlimit > 0, "nonzero independent reference");
        const double xs = double(xlimit) / 127.0, ws = double(wlimit) / 127.0;
        auto quantize = [](float x, double scale) {
            const long q = std::lround(double(x) / scale);
            require(q >= -127 && q <= 127, "quantization range");
            return uint8_t(q);
        };
        for (size_t i = 0; i < w.size(); ++i) weights.contents()[i] = quantize(w[i], ws);
        std::fill_n(activations.contents(), size_t(physical_m) * s.k, 0);
        for (size_t i = 0; i < size_t(s.t) * s.k; ++i) activations.contents()[i] = quantize(load(original.x.data() + guard + 4 * i), xs);
        xmax.fill_scale(xlimit);
        wmax.fill_scale(wlimit);
        for (unsigned token = 0; token < s.t; ++token) {
            for (unsigned row = 0; row < s.n; ++row) {
                const auto *a = activations.contents() + size_t(token) * s.k;
                const auto *b = weights.contents() + size_t(row) * s.k;
                int sum = 0;
                for (unsigned k = 0; k < s.k; ++k) sum += signed_byte(a[k]) * signed_byte(b[k]);
                const auto f = float(double(sum) * (xs * ws));
                std::memcpy(integer_reference.data() + (size_t(token) * s.n + row) * 4, &f, 4);
                rounding.add(f, load(original.expected.data() + guard + (size_t(token) * s.pitch() + row) * 4));
            }
        }
    }

    Error verify_output(const std::vector<uint8_t> &out) const {
        Error error;
        for (size_t i = 0; i < size_t(physical_m) * shape.n; ++i) {
            const float actual = load(out.data() + guard + 4 * i);
            const float ref = load(integer_reference.data() + 4 * i);
            require(std::isfinite(actual), "non-finite XDNN FC output");
            if (i >= size_t(shape.t) * shape.n) require(actual == 0.0f, "padded rows were not zero");
            else {
                require(std::abs(actual - ref) <= 1.0e-4 + 5.0e-6 * std::abs(double(ref)), "XDNN FC vs integer accumulation");
                error.add(actual, ref);
            }
        }
        require(error.relative_l2() <= 5.0e-6, "device output L2 vs integer accumulation");
        return error;
    }
};

#ifndef K2RT_VENDOR_REFERENCE
struct Sample { uint64_t start, submitted, complete; };

void run(int pd, Shape shape, unsigned rounds) {
    stage = "CPU fixture";
    Workload w(shape);
    stage = "K200 identity";
    int devices = 0, current = -1;
    uint64_t pci = 0, model = 0;
    sdk(xpu_device_count(&devices));
    sdk(xpu_set_device(pd));
    sdk(xpu_current_device(&current));
    sdk(xpu_device_get_attr(&pci, XPUATTR_PCI_ADDRESS, pd));
    sdk(xpu_device_get_attr(&model, XPUATTR_MODEL, pd));
    require(devices == 2 && current == pd && pci == 0x100 && model == 0, "K200 identity");
    XPUStream stream = nullptr;
    sdk(xpu_stream_create(&stream));
    require(stream, "explicit stream");
    namespace xdnn = baidu::xpu::api;
    auto *ctx = xdnn::create_context();
    require(ctx, "XDNN context");
    ctx->set_stream(stream, false);
    sdk(ctx->set_ncluster(1));
    sdk(ctx->set_nsdnn(4));
    require(ctx->get_stream() == stream && ctx->dev().type() == xdnn::kXPU1 && ctx->max_ptr_size() == 4 &&
            ctx->ncluster() == 1 && ctx->nsdnn() == 4, "XDNN placement");
    std::printf("{\"event\":\"config\",\"pd\":%d,\"physical_m\":%u,\"logical_t\":%u,\"n\":%u,\"k\":%u,"
                "\"padded_rows\":%u,\"ncluster\":1,\"nsdnn\":4,\"activation_max\":%.9g,\"weight_max\":%.9g,"
                "\"logical_operations\":%llu,\"issued_shape_operations\":%llu,\"quantized_vs_q8_l2\":%.9g,\"quantized_vs_q8_max_abs\":%.9g}\n",
                pd, physical_m, shape.t, shape.n, shape.k, physical_m - shape.t, w.xlimit, w.wlimit,
                2ull * shape.t * shape.n * shape.k, 2ull * physical_m * shape.n * shape.k,
                w.rounding.relative_l2(), w.rounding.max_abs);
    stage = "allocate and upload";
    std::vector<Region> outputs, scales;
    for (unsigned i = 0; i < rounds; ++i) { outputs.emplace_back(w.integer_reference.size()); scales.emplace_back(16); }
    for (auto &s : scales) s.fill_scale(0.0f);
    std::vector<Region *> regions{&w.activations, &w.weights, &w.xmax, &w.wmax};
    for (unsigned i = 0; i < rounds; ++i) { regions.push_back(&outputs[i]); regions.push_back(&scales[i]); }
    for (auto *r : regions) r->allocate();
    for (size_t i = 0; i < regions.size(); ++i) {
        for (size_t j = i + 1; j < regions.size(); ++j) {
            const auto &a = *regions[i], &b = *regions[j];
            require(uintptr_t(a.base) + a.initial.size() <= uintptr_t(b.base) ||
                    uintptr_t(b.base) + b.initial.size() <= uintptr_t(a.base), "allocation overlap");
        }
        regions[i]->read(true);
    }
    std::vector<Sample> samples(rounds);
    for (unsigned i = 0; i < rounds; ++i) {
        stage = "submit vendor FC";
        auto &sample = samples[i];
        sample.start = now();
        sdk(k2rt_xdnn_fc_i8(ctx, physical_m, shape.n, shape.k, w.activations.view<int8_t>(), w.weights.view<int8_t>(),
                           outputs[i].view<float>(), w.xmax.view<float>(), w.wmax.view<float>(), scales[i].view<float>()));
        sample.submitted = now();
        stage = "explicit wait";
        sdk(xpu_wait(stream));
        sample.complete = now();
    }
    stage = "verify all outputs";
    write("expected-int8.f32", w.integer_reference.data(), w.integer_reference.size());
    write("expected-q8.f32", w.original.expected.data(), w.original.expected.size());
    for (unsigned i = 0; i < rounds; ++i) {
        const auto out = outputs[i].read(false);
        write("vendor-" + std::to_string(i) + ".f32", out.data(), out.size());
        const auto error = w.verify_output(out);
        const auto ymax = scales[i].read(false);
        for (unsigned j = 0; j < 4; ++j) require(std::isfinite(load(ymax.data() + guard + j * 4)), "non-finite output scale");
        const auto &s = samples[i];
        std::printf("{\"event\":\"sample\",\"round\":%u,\"start_ns\":%llu,\"submitted_ns\":%llu,\"end_ns\":%llu,"
                    "\"relative_l2_vs_int8\":%.9g,\"max_abs_vs_int8\":%.9g}\n", i, (unsigned long long)s.start,
                    (unsigned long long)s.submitted, (unsigned long long)s.complete, error.relative_l2(), error.max_abs);
    }
    stage = "retire";
    for (auto *r : {&w.activations, &w.weights, &w.xmax, &w.wmax}) r->read(true);
    for (auto it = regions.rbegin(); it != regions.rend(); ++it) (*it)->close();
    xdnn::destroy_context(ctx);
    sdk(xpu_stream_destroy(stream));
    std::printf("{\"event\":\"vendor_pass\",\"launches\":%u,\"verified_words\":%zu}\n", rounds, size_t(rounds) * physical_m * shape.n);
}
#endif
}  // namespace

#ifdef K2RT_VENDOR_REFERENCE
int main() {
    for (const Shape shape : {Shape{128, 128, 28}, Shape{2048, 2048, 1}, Shape{2048, 2048, 28},
                              Shape{6144, 2048, 1}, Shape{6144, 2048, 28}}) {
        Workload w(shape);
        auto candidate = std::vector<uint8_t>(guard * 2 + w.integer_reference.size(), poison);
        std::copy(w.integer_reference.begin(), w.integer_reference.end(), candidate.begin() + guard);
        require(w.verify_output(candidate).relative_l2() == 0.0, "exact integer reference replay");
        require(w.rounding.relative_l2() > 0.0 && w.rounding.relative_l2() < 0.05, "quantized input precision difference");
        std::printf("N=%u K=%u T=%u physical_m=%u quantized_vs_q8_l2=%.9g quantized_vs_q8_max_abs=%.9g\n",
                    shape.n, shape.k, shape.t, physical_m, w.rounding.relative_l2(), w.rounding.max_abs);
    }
}
#else
int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    try {
        require(argc == 8, "expected PD N K T ROUNDS XRE XDNN");
        const std::string pd = argv[1];
        const Shape shape{unsigned(std::stoul(argv[2])), unsigned(std::stoul(argv[3])), unsigned(std::stoul(argv[4]))};
        const unsigned rounds = std::stoul(argv[5]);
        require(pd == "0" || pd == "1", "physical dispatch domain");
        require(shape.t == 1 || shape.t == 28, "logical rows");
        require((shape.n == 128 && shape.k == 128 && shape.t == 28 && rounds == 1) ||
                ((shape.n == 2048 || shape.n == 6144) && shape.k == 2048 && (rounds == 1 || rounds == 9)), "shape and rounds");
        const void *symbols[]{dlsym(RTLD_DEFAULT, "xpu_wait"), reinterpret_cast<const void *>(&baidu::xpu::api::create_context)};
        for (unsigned i = 0; i < 2; ++i) {
            Dl_info info{};
            require(symbols[i] && dladdr(symbols[i], &info) && info.dli_fname &&
                    std::filesystem::canonical(info.dli_fname) == std::filesystem::canonical(argv[6 + i]), "loaded SDK identity");
        }
        run(pd == "0" ? 0 : 1, shape, rounds);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "vendor05 stage=%s error=%s\n", stage, e.what());
        return 1;
    }
}
#endif
