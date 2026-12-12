#include "../perf_controls/fixture.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <limits>
#ifndef K2RT_RESIDUAL_REFERENCE
#include "../xdnn/int8_fc.h"
#include <dlfcn.h>
#include <filesystem>
#include <xpu/runtime.h>
#endif

namespace {
using namespace controls;
constexpr unsigned physical_m = 32;
constexpr std::array<std::array<unsigned, 2>, 4> terms{{{0, 0}, {0, 1}, {1, 0}, {1, 1}}};
const char *stage_name = "parse";

uint64_t now() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now().time_since_epoch()).count();
}

struct Error {
    double squared = 0, reference_squared = 0, max_abs = 0;
    void add(float value, float reference) {
        require(std::isfinite(value) && std::isfinite(reference), "nonfinite comparison");
        const double d = double(value) - reference;
        squared += d * d;
        reference_squared += double(reference) * reference;
        max_abs = std::max(max_abs, std::abs(d));
    }
    double l2() const {
        return reference_squared == 0 ? (squared == 0 ? 0.0 : 1.0) : std::sqrt(squared / reference_squared);
    }
};

int i8(uint8_t byte) { return byte < 128 ? int(byte) : int(byte) - 256; }

template<class T> std::vector<T> read_raw(const char *path, size_t count) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    require(file && static_cast<uint64_t>(file.tellg()) == count * sizeof(T), "input byte span");
    std::vector<T> data(count);
    file.seekg(0);
    require(bool(file.read(reinterpret_cast<char *>(data.data()), count * sizeof(T))), "input read");
    return data;
}

struct Input { std::vector<float> w, x, y; };

Input original(Shape s, const char *wfile, const char *xfile) {
    Input out{std::vector<float>(size_t(s.n) * s.k), std::vector<float>(size_t(s.t) * s.k),
              std::vector<float>(size_t(s.t) * s.n)};
    const unsigned blocks = s.k / block_cols;
    auto decode = [&](unsigned row, unsigned block, const uint8_t *data) {
        const unsigned bits = data[0] | unsigned(data[1]) << 8;
        require((bits & 0x7c00u) != 0x7c00u, "nonfinite source Q8 scale");
        const float scale = half_to_float(uint16_t(bits));
        for (unsigned col = 0; col < block_cols; ++col)
            out.w[size_t(row) * s.k + block * block_cols + col] = scale * i8(data[2 + col]);
    };
    if (wfile) {
        const auto raw = read_raw<uint8_t>(wfile, size_t(s.n) * blocks * qbytes);
        out.x = read_raw<float>(xfile, size_t(s.t) * s.k);
        for (unsigned row = 0; row < s.n; ++row)
            for (unsigned block = 0; block < blocks; ++block)
                decode(row, block, raw.data() + (size_t(row) * blocks + block) * qbytes);
        for (unsigned token = 0; token < s.t; ++token) {
            for (unsigned row = 0; row < s.n; ++row) {
                float sum = 0.0f;
                for (unsigned col = 0; col < s.k; ++col)
                    sum += out.w[size_t(row) * s.k + col] * out.x[size_t(token) * s.k + col];
                out.y[size_t(token) * s.n + row] = sum;
            }
        }
    } else {
        const Fixture fixture(s, false);
        for (unsigned row = 0; row < s.n; ++row) {
            for (unsigned block = 0; block < blocks; ++block) {
                const auto tile = (size_t(row / group_rows) * s.tile_count() + block / 4);
                const auto offset = (tile * group_rows * 4 + (row % group_rows) * 4 + block % 4) * qbytes;
                decode(row, block, fixture.panel.data() + guard + offset);
            }
        }
        std::memcpy(out.x.data(), fixture.x.data() + guard, out.x.size() * sizeof(float));
        for (unsigned token = 0; token < s.t; ++token)
            std::memcpy(out.y.data() + size_t(token) * s.n,
                        fixture.expected.data() + guard + size_t(token) * s.pitch() * sizeof(float),
                        s.n * sizeof(float));
    }
    return out;
}

struct Codes {
    std::array<std::vector<int8_t>, 2> q;
    std::array<float, 2> max{};
};

Codes split(const std::vector<float> &source, size_t padded) {
    require(source.size() <= padded, "padded code size");
    Codes codes;
    for (auto &q : codes.q) q.resize(padded, 0);
    auto quant = [](double value, double scale) {
        const long q = std::lround(value / scale);
        require(q >= -127 && q <= 127, "signed quantization range");
        return int8_t(q);
    };
    for (float value : source) {
        require(std::isfinite(value), "nonfinite input");
        codes.max[0] = std::max(codes.max[0], std::abs(value));
    }
    if (codes.max[0] == 0.0f) codes.max[0] = 1.0f;
    const double high_scale = double(codes.max[0]) / 127.0;
    double max_residual = 0.0;
    std::vector<double> residual(source.size());
    for (size_t i = 0; i < source.size(); ++i) {
        codes.q[0][i] = quant(source[i], high_scale);
        residual[i] = double(source[i]) - codes.q[0][i] * high_scale;
        max_residual = std::max(max_residual, std::abs(residual[i]));
    }
    float rounded_max = float(max_residual);
    if (double(rounded_max) < max_residual)
        rounded_max = std::nextafter(rounded_max, std::numeric_limits<float>::infinity());
    codes.max[1] = rounded_max == 0.0f ? 1.0f : rounded_max;
    for (size_t i = 0; i < source.size(); ++i) codes.q[1][i] = quant(residual[i], double(codes.max[1]) / 127.0);
    return codes;
}

using Outputs = std::array<std::vector<float>, 4>;

Outputs integer_oracles(Shape shape, const Codes &x, const Codes &w) {
    Outputs result;
    for (auto &values : result) values.resize(size_t(physical_m) * shape.n, 0);
    std::array<double, 4> scales{};
    for (unsigned p = 0; p < terms.size(); ++p)
        scales[p] = (double(x.max[terms[p][0]]) / 127.0) * (double(w.max[terms[p][1]]) / 127.0);
    for (unsigned token = 0; token < shape.t; ++token) {
        for (unsigned row = 0; row < shape.n; ++row) {
            std::array<int32_t, 4> sums{};
            const auto *x0 = x.q[0].data() + size_t(token) * shape.k;
            const auto *x1 = x.q[1].data() + size_t(token) * shape.k;
            const auto *w0 = w.q[0].data() + size_t(row) * shape.k;
            const auto *w1 = w.q[1].data() + size_t(row) * shape.k;
            for (unsigned i = 0; i < shape.k; ++i) {
                sums[0] += x0[i] * w0[i]; sums[1] += x0[i] * w1[i];
                sums[2] += x1[i] * w0[i]; sums[3] += x1[i] * w1[i];
            }
            for (unsigned p = 0; p < terms.size(); ++p)
                result[p][size_t(token) * shape.n + row] = float(sums[p] * scales[p]);
        }
    }
    return result;
}

void merge(const Outputs &parts, unsigned count, std::vector<float> &out) {
    for (size_t i = 0; i < out.size(); ++i) {
        double sum = parts[0][i];
        for (unsigned p = 1; p < count; ++p) sum += parts[p][i];
        out[i] = float(sum);
    }
}

Error compare(const std::vector<float> &a, const std::vector<float> &b) {
    require(a.size() == b.size(), "output reference length");
    Error e;
    for (size_t i = 0; i < a.size(); ++i) e.add(a[i], b[i]);
    return e;
}

struct Work {
    Input input;
    Codes w, x;
    Outputs expected;
    uint64_t weight_prep, activation_prep;
    std::array<Error, 5> approximate{};
    Work(Shape s, const char *wfile = nullptr, const char *xfile = nullptr) : input(original(s, wfile, xfile)) {
        auto start = now();
        w = split(input.w, input.w.size());
        weight_prep = now() - start;
        start = now();
        x = split(input.x, size_t(physical_m) * s.k);
        activation_prep = now() - start;
        expected = integer_oracles(s, x, w);
        std::vector<float> combined(input.y.size());
        for (unsigned count : {1u, 3u, 4u}) {
            merge(expected, count, combined);
            approximate[count] = compare(combined, input.y);
            std::printf("{\"event\":\"reference\",\"logical_t\":%u,\"terms\":%u,"
                        "\"relative_l2_vs_q8_f32\":%.10g,\"max_abs_vs_q8_f32\":%.10g}\n",
                        s.t, count, approximate[count].l2(), approximate[count].max_abs);
        }
    }
};

#ifndef K2RT_RESIDUAL_REFERENCE
void sdk(int rc) {
    if (rc) throw std::runtime_error("SDK status " + std::to_string(rc));
}

struct Region {
    std::vector<uint8_t> initial;
    void *base = nullptr;
    explicit Region(size_t bytes) : initial(2 * guard + bytes, poison) {}
    Region(const void *source, size_t bytes) : Region(bytes) { std::memcpy(initial.data() + guard, source, bytes); }
    explicit Region(float maximum) : Region(size_t(16)) {
        for (unsigned i = 0; i < 4; ++i) std::memcpy(initial.data() + guard + i * 4, &maximum, 4);
    }
    template<class T> T *data() const { return reinterpret_cast<T *>(uintptr_t(base) + guard); }
    void allocate() {
        sdk(xpu_malloc(&base, initial.size(), XPU_MEM_MAIN));
        const auto address = uintptr_t(base), bytes = initial.size();
        require(address && address % 64 == 0 && address <= UINT64_MAX - bytes &&
                (address >> 32) == ((address + bytes - 1) >> 32), "guarded allocation aperture");
    }
    void upload() const { sdk(xpu_memcpy(base, initial.data(), initial.size(), XPU_HOST_TO_DEVICE)); }
    void download(std::vector<uint8_t> &target) const {
        target.resize(initial.size());
        sdk(xpu_memcpy(target.data(), base, target.size(), XPU_DEVICE_TO_HOST));
    }
    void check(const std::vector<uint8_t> &target, bool immutable) const {
        require(target.size() == initial.size() &&
                std::equal(target.begin(), target.begin() + guard, initial.begin()) &&
                std::equal(target.end() - guard, target.end(), initial.end() - guard), "guard changed");
        if (immutable) require(target == initial, "resident input modified");
    }
    void close() const { sdk(xpu_free(base)); }
};

void run(unsigned pd, Shape s, unsigned rounds, const char *wfile, const char *xfile) {
    stage_name = "reference";
    Work work(s, wfile, xfile);
    stage_name = "identity";
    int devices = 0, current = -1;
    uint64_t pci = 0, model = 0;
    sdk(xpu_device_count(&devices));
    sdk(xpu_set_device(pd));
    sdk(xpu_current_device(&current));
    sdk(xpu_device_get_attr(&pci, XPUATTR_PCI_ADDRESS, pd));
    sdk(xpu_device_get_attr(&model, XPUATTR_MODEL, pd));
    require(devices == 2 && current == int(pd) && pci == 0x100 && model == 0, "K200 identity");
    XPUStream stream = nullptr;
    sdk(xpu_stream_create(&stream));
    require(stream != nullptr, "explicit stream missing");
    namespace api = baidu::xpu::api;
    auto *ctx = api::create_context();
    require(ctx != nullptr, "XDNN context missing");
    ctx->set_stream(stream, false);
    sdk(ctx->set_ncluster(1));
    sdk(ctx->set_nsdnn(4));
    require(ctx->get_stream() == stream && ctx->dev().type() == api::kXPU1 && ctx->max_ptr_size() == 4 &&
            ctx->ncluster() == 1 && ctx->nsdnn() == 4, "XDNN placement");
    stage_name = "allocate";
    std::array<Region, 2> w{Region(work.w.q[0].data(), work.w.q[0].size()), Region(work.w.q[1].data(), work.w.q[1].size())},
        x{Region(work.x.q[0].data(), work.x.q[0].size()), Region(work.x.q[1].data(), work.x.q[1].size())},
        wmax{Region(work.w.max[0]), Region(work.w.max[1])}, xmax{Region(work.x.max[0]), Region(work.x.max[1])};
    const size_t ybytes = size_t(physical_m) * s.n * sizeof(float);
    std::array<Region, 4> y{Region(ybytes), Region(ybytes), Region(ybytes), Region(ybytes)},
        ymax{Region(0.0f), Region(0.0f), Region(0.0f), Region(0.0f)};
    std::vector<Region *> regions, inputs;
    for (auto *set : {&w, &x, &wmax, &xmax}) for (auto &r : *set) inputs.push_back(&r);
    regions = inputs;
    for (auto *set : {&y, &ymax}) for (auto &r : *set) regions.push_back(&r);
    for (auto *r : regions) r->allocate();
    for (size_t i = 0; i < regions.size(); ++i) {
        for (size_t j = i + 1; j < regions.size(); ++j) {
            const auto a = uintptr_t(regions[i]->base), b = uintptr_t(regions[j]->base);
            require(a + regions[i]->initial.size() <= b || b + regions[j]->initial.size() <= a,
                    "resident allocations overlap");
        }
    }
    stage_name = "upload";
    const auto upload_start = now();
    size_t resident_bytes = 0;
    for (auto *r : regions) { r->upload(); resident_bytes += r->initial.size(); }
    sdk(xpu_wait(nullptr));
    const auto uploaded = now();
    std::array<std::vector<uint8_t>, 4> raw, scales;
    std::vector<uint8_t> check;
    for (auto *r : regions) { r->download(check); sdk(xpu_wait(nullptr)); r->check(check, true); }
    std::printf("{\"event\":\"config\",\"pd\":%u,\"n\":%u,\"k\":%u,\"logical_t\":%u,\"physical_m\":%u,"
                "\"fixture\":\"%s\",\"ncluster\":1,\"nsdnn\":4,\"resident_upload_bytes\":%zu,\"resident_upload_ns\":%llu,"
                "\"weight_quantize_ns\":%llu,\"activation_quantize_ns\":%llu,\"weight_max\":[%.10g,%.10g],"
                "\"activation_max\":[%.10g,%.10g]}\n",
                pd, s.n, s.k, s.t, physical_m, wfile ? "raw_input_files" : "perf_controls_deterministic",
                resident_bytes, (unsigned long long)(uploaded - upload_start), (unsigned long long)work.weight_prep,
                (unsigned long long)work.activation_prep, work.w.max[0], work.w.max[1], work.x.max[0], work.x.max[1]);
    stage_name = "trial";
    Outputs actual;
    for (auto &part : actual) part.resize(size_t(physical_m) * s.n);
    for (auto &region : raw) region.resize(ybytes + 2 * guard);
    std::vector<float> merged(work.input.y.size());
    std::array<unsigned, 3> order{1, 3, 4};
    unsigned launches = 0;
    for (unsigned round = 0; round < rounds; ++round) {
        for (unsigned count : order) {
            const auto start = now();
            for (unsigned i = 0; i < count; ++i) {
                const auto a = terms[i][0], b = terms[i][1];
                sdk(k2rt_xdnn_fc_i8(ctx, physical_m, s.n, s.k, x[a].data<int8_t>(), w[b].data<int8_t>(),
                                   y[i].data<float>(), xmax[a].data<float>(), wmax[b].data<float>(), ymax[i].data<float>()));
                ++launches;
            }
            const auto submitted = now();
            sdk(xpu_wait(stream));
            const auto completed = now();
            for (unsigned i = 0; i < count; ++i) y[i].download(raw[i]);
            sdk(xpu_wait(nullptr));
            for (unsigned i = 0; i < count; ++i)
                std::memcpy(actual[i].data(), raw[i].data() + guard, ybytes);
            const auto readback = now();
            merge(actual, count, merged);
            const auto reconstructed = now();
            double worst_term_l2 = 0.0;
            for (unsigned i = 0; i < count; ++i) {
                y[i].check(raw[i], false);
                ymax[i].download(scales[i]);
                sdk(xpu_wait(nullptr));
                ymax[i].check(scales[i], false);
                for (unsigned j = 0; j < 4; ++j) {
                    float value;
                    std::memcpy(&value, scales[i].data() + guard + j * sizeof(float), sizeof(float));
                    require(std::isfinite(value), "nonfinite output scale");
                }
                for (size_t j = 0; j < actual[i].size(); ++j) {
                    const float got = actual[i][j], expected = work.expected[i][j];
                    require(std::isfinite(got) && std::abs(double(got) - expected) <= 1.0e-4 + 5.0e-6 * std::abs(double(expected)),
                            "term differs from independent INT32 dot");
                    if (j >= merged.size()) require(got == 0.0f, "nonzero padded row");
                }
                worst_term_l2 = std::max(worst_term_l2, compare(actual[i], work.expected[i]).l2());
            }
            require(worst_term_l2 <= 5.0e-6, "term INT32 L2 gate");
            const auto mismatch = compare(merged, work.input.y);
            std::printf("{\"event\":\"sample\",\"round\":%u,\"terms\":%u,\"start_ns\":%llu,\"submitted_ns\":%llu,"
                        "\"complete_ns\":%llu,\"readback_ns\":%llu,\"reconstructed_ns\":%llu,\"output_read_bytes\":%zu,"
                        "\"term_max_l2_vs_int32\":%.10g,\"relative_l2_vs_q8_f32\":%.10g,\"max_abs_vs_q8_f32\":%.10g}\n",
                        round, count, (unsigned long long)start, (unsigned long long)submitted,
                        (unsigned long long)completed, (unsigned long long)readback, (unsigned long long)reconstructed,
                        count * (ybytes + 2 * guard), worst_term_l2, mismatch.l2(), mismatch.max_abs);
        }
        std::reverse(order.begin(), order.end());
    }
    stage_name = "retire";
    for (auto *r : inputs) { r->download(check); sdk(xpu_wait(nullptr)); r->check(check, true); }
    for (auto it = regions.rbegin(); it != regions.rend(); ++it) (*it)->close();
    api::destroy_context(ctx);
    sdk(xpu_stream_destroy(stream));
    std::printf("{\"event\":\"residual_pass\",\"launches\":%u,\"term_verified_words\":%zu,"
                "\"logical_ops_per_product\":%llu,\"submitted_shape_ops_per_product\":%llu}\n",
                launches, size_t(launches) * physical_m * s.n, 2ull * s.t * s.n * s.k, 2ull * physical_m * s.n * s.k);
}
#endif
}

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    try {
#ifdef K2RT_RESIDUAL_REFERENCE
        require(argc == 1, "host check takes no arguments");
        (void)argv;
        for (unsigned t : {1u, 28u}) {
            Work work(Shape{2048, 2048, t});
            require(work.approximate[1].l2() > 0.0 && work.approximate[3].l2() < work.approximate[1].l2() &&
                    work.approximate[4].l2() < work.approximate[1].l2(), "synthetic residual comparison");
        }
#else
        require(argc == 8 || argc == 10, "expected PD N K T ROUNDS XRE XDNN [W_Q8 X_F32]");
        const unsigned pd = std::stoul(argv[1]), rounds = std::stoul(argv[5]);
        const Shape s{unsigned(std::stoul(argv[2])), unsigned(std::stoul(argv[3])), unsigned(std::stoul(argv[4]))};
        require(pd <= 1 && s.n == 2048 && s.k == 2048 && (s.t == 1 || s.t == 28) && (rounds == 1 || rounds == 5),
                "approved device component shape and rounds");
        const void *symbols[]{dlsym(RTLD_DEFAULT, "xpu_wait"), reinterpret_cast<const void *>(&baidu::xpu::api::create_context)};
        for (unsigned i = 0; i < 2; ++i) {
            Dl_info info{};
            require(symbols[i] && dladdr(symbols[i], &info) && info.dli_fname &&
                    std::filesystem::canonical(info.dli_fname) == std::filesystem::canonical(argv[6 + i]), "loaded SDK identity");
        }
        run(pd, s, rounds, argc == 10 ? argv[8] : nullptr, argc == 10 ? argv[9] : nullptr);
#endif
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "residual05 stage=%s error=%s\n", stage_name, e.what());
        return 1;
    }
}
