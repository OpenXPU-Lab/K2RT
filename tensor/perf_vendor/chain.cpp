#include "../perf_controls/fixture.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <string>
#ifndef K2RT_CHAIN_REFERENCE
#include "../xdnn/int8_fc.h"
#include <dlfcn.h>
#include <filesystem>
#include <time.h>
#include <xpu/runtime.h>
#endif

namespace {
using namespace controls;
constexpr unsigned m = 32;
constexpr int step = 64;
constexpr float intermediate_max = 127 * step;

int signed_byte(uint8_t q) { return q < 128 ? int(q) : int(q) - 256; }

int dot(const uint8_t *x, const uint8_t *w, unsigned k) {
    int sum = 0;
    for (unsigned i = 0; i < k; ++i) sum += signed_byte(x[i]) * signed_byte(w[i]);
    return sum;
}

struct Data {
    const unsigned t, k, n;
    const bool chain;
    std::vector<uint8_t> x, w1, w2, q;
    std::vector<float> mid, y, no_rounding;
    double relative_l2 = 0, max_abs = 0;

    Data(unsigned t_, unsigned k_, unsigned n_, bool chained)
        : t(t_), k(k_), n(n_), chain(chained), x(size_t(m) * k), w1(size_t(k) * k), w2(size_t(n) * k),
          q(size_t(m) * k), mid(size_t(m) * k), y(size_t(m) * n), no_rounding(size_t(m) * n) {
        for (unsigned row = 0; row < t; ++row) {
            x[size_t(row) * k] = 1;
            for (unsigned col = 1; col < k; ++col) {
                x[size_t(row) * k + col] = uint8_t(2 * (int(mix(row * k + col + 0x275d9u) % 11) - 5));
            }
        }
        for (size_t i = 0; i < w1.size(); ++i) w1[i] = uint8_t(int(mix(uint32_t(i) + 0xb587aeu) % 15) - 7);
        for (size_t i = 0; i < w2.size(); ++i) w2[i] = uint8_t(int(mix(uint32_t(i) + 0x8b301u) % 15) - 7);
        for (unsigned row = 0; row < k; ++row) w1[size_t(row) * k] = row % 2 ? uint8_t(-1) : uint8_t(1);
        double exact_norm = 0, err_norm = 0;
        for (unsigned row = 0; row < t; ++row) {
            for (unsigned col = 0; col < k; ++col) {
                const int v = dot(x.data() + row * k, w1.data() + size_t(col) * k, k);
                require(std::abs(v) < int(intermediate_max) && (std::abs(v) % 2 == 1), "calibrated output range or half-tie");
                mid[size_t(row) * k + col] = float(v);
                const int magnitude = (std::abs(v) + step / 2) / step;
                q[size_t(row) * k + col] = uint8_t(v < 0 ? -magnitude : magnitude);
            }
            for (unsigned col = 0; col < n; ++col) {
                const auto *w = w2.data() + size_t(col) * k;
                const int got = chain ? step * dot(q.data() + row * k, w, k) : dot(x.data() + row * k, w, k);
                int64_t original = 0;
                for (unsigned c = 0; c < k; ++c) original += int(mid[size_t(row) * k + c]) * signed_byte(w[c]);
                if (!chain) original = got;
                y[size_t(row) * n + col] = float(got);
                no_rounding[size_t(row) * n + col] = float(original);
                const double err = double(got) - double(original);
                max_abs = std::max(max_abs, std::abs(err));
                err_norm += err * err;
                exact_norm += double(original) * double(original);
            }
        }
        require(exact_norm > 0.0, "generated zero reference");
        relative_l2 = std::sqrt(err_norm / exact_norm);
    }
};

#ifndef K2RT_CHAIN_REFERENCE
namespace xdnn = baidu::xpu::api;
const char *stage = "setup";

void sdk(int rc) { if (rc) throw std::runtime_error("SDK error " + std::to_string(rc)); }

uint64_t clock_ns() {
    timespec t{};
    require(clock_gettime(CLOCK_MONOTONIC, &t) == 0, "clock failure");
    return uint64_t(t.tv_sec) * 1000000000u + t.tv_nsec;
}

struct Buffer {
    explicit Buffer(size_t length) : bytes(2 * guard + length, poison) {}
    std::vector<uint8_t> bytes;
    void *base = nullptr;

    template<class T> T *device() const { return reinterpret_cast<T *>(uintptr_t(base) + guard); }

    void data(const uint8_t *src, size_t n) {
        require(n == bytes.size() - 2 * guard, "payload length");
        std::memcpy(bytes.data() + guard, src, n);
    }

    void allocate(const std::vector<Buffer *> &others) {
        sdk(xpu_malloc(&base, bytes.size(), XPU_MEM_MAIN));
        const auto addr = uintptr_t(base), length = bytes.size();
        require(addr && addr % 64 == 0 && addr <= UINT64_MAX - length && addr >> 32 == (addr + length - 1) >> 32,
                "4 GiB aligned region");
        for (auto b : others) {
            const auto p = uintptr_t(b->base);
            require(p + b->bytes.size() <= addr || addr + length <= p, "device allocation overlap");
        }
        sdk(xpu_memcpy(base, bytes.data(), length, XPU_HOST_TO_DEVICE));
        sdk(xpu_wait(nullptr));
        read(true);
    }

    std::vector<uint8_t> read(bool immutable = false) const {
        std::vector<uint8_t> actual(bytes.size());
        sdk(xpu_memcpy(actual.data(), base, bytes.size(), XPU_DEVICE_TO_HOST));
        sdk(xpu_wait(nullptr));
        require(std::equal(actual.begin(), actual.begin() + guard, bytes.begin()) &&
                std::equal(actual.end() - guard, actual.end(), bytes.end() - guard), "device guard mismatch");
        if (immutable) require(actual == bytes, "immutable device view mismatch");
        return actual;
    }
};

struct Outputs {
    Buffer mid, quant, y, midmax{16}, ymax{16};
    Outputs(unsigned k, unsigned n) : mid(size_t(m) * k * 4), quant(size_t(m) * k), y(size_t(m) * n * 4) {}
};

void scales(Buffer &buffer, float value) {
    const std::array<float, 4> all{value, value, value, value};
    buffer.data(reinterpret_cast<const uint8_t *>(all.data()), 16);
}

double compare(const std::vector<uint8_t> &actual, const std::vector<float> &reference) {
    double norm = 0.0, delta = 0.0;
    for (size_t i = 0; i < reference.size(); ++i) {
        float value;
        std::memcpy(&value, actual.data() + guard + 4 * i, 4);
        const double r = reference[i], err = double(value) - r;
        require(std::isfinite(value) && std::abs(err) <= 0.002 + 5e-6 * std::abs(r), "ordered FC output mismatch");
        if (r == 0.0) require(value == 0.0f, "zero reference output mismatch");
        norm += r * r;
        delta += err * err;
    }
    const double error = std::sqrt(delta / norm);
    require(error <= 5e-6, "FC reference L2 mismatch");
    return error;
}

void run(int pd, const Data &d, unsigned rounds) {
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
    auto *ctx = xdnn::create_context();
    require(ctx, "XDNN context");
    ctx->set_stream(stream, false);
    sdk(ctx->set_ncluster(1));
    sdk(ctx->set_nsdnn(4));
    require(ctx->get_stream() == stream && ctx->dev().type() == xdnn::kXPU1 && ctx->max_ptr_size() == 4 &&
            ctx->ncluster() == 1 && ctx->nsdnn() == 4, "XDNN context placement");
    std::printf("{\"event\":\"config\",\"chain\":%s,\"pd\":%d,\"t\":%u,\"m\":%u,\"k\":%u,\"n\":%u,"
                "\"intermediate_scale\":%d,\"intermediate_l2_cost\":%.9g,\"intermediate_max_abs_cost\":%.9g}\n",
                d.chain ? "true" : "false", pd, d.t, m, d.k, d.n, d.chain ? step : 0, d.relative_l2, d.max_abs);
    stage = "resident views";
    Buffer x(d.x.size()), w1(d.w1.size()), w2(d.w2.size()), fullscale(16), qscale(16);
    x.data(d.x.data(), d.x.size()); w1.data(d.w1.data(), d.w1.size()); w2.data(d.w2.data(), d.w2.size());
    scales(fullscale, 127.0f); scales(qscale, intermediate_max);
    std::vector<Outputs> outputs;
    const unsigned samples = rounds ? 2 * (rounds + 1) : 1;
    for (unsigned i = 0; i < samples; ++i) outputs.emplace_back(d.k, d.n);
    std::vector<Buffer *> existing;
    auto init = [&](Buffer &buffer) { buffer.allocate(existing); existing.push_back(&buffer); };
    for (auto b : {&x,&w1,&w2,&fullscale,&qscale}) init(*b);
    for (auto &o : outputs) {
        scales(o.midmax, 0.0f); scales(o.ymax, 0.0f);
        for (auto b : {&o.mid,&o.y,&o.midmax,&o.ymax}) init(*b);
        if (d.chain) init(o.quant);
    }
    struct Timing { unsigned round; bool tail; uint64_t start, submit, end; };
    std::vector<Timing> clocks;
    for (unsigned i = 0; i < samples; ++i) {
        const unsigned round = i / 2;
        const bool tail = !rounds || ((i % 2) != (round % 2));
        const auto &o = outputs[i];
        stage = "first FC";
        const auto start = clock_ns();
        sdk(k2rt_xdnn_fc_i8(ctx,m,d.k,d.k,x.device<int8_t>(),w1.device<int8_t>(),o.mid.device<float>(),
                           fullscale.device<float>(),fullscale.device<float>(),o.midmax.device<float>()));
        if (!tail) sdk(xpu_wait(stream));
        if (d.chain) {
            stage = "resident SDK float-to-int8 quantization";
            sdk(xdnn::quantization<float,int8_t>(ctx,o.mid.device<float>(),o.quant.device<int8_t>(),size_t(m)*d.k,
                                               qscale.device<float>()));
            if (!tail) sdk(xpu_wait(stream));
        }
        stage = "second FC";
        sdk(k2rt_xdnn_fc_i8(ctx,m,d.n,d.k,(d.chain ? o.quant : x).device<int8_t>(),w2.device<int8_t>(),o.y.device<float>(),
                           (d.chain ? qscale : fullscale).device<float>(),fullscale.device<float>(),o.ymax.device<float>()));
        const auto submitted = clock_ns();
        stage = "finish stream";
        sdk(xpu_wait(stream));
        clocks.push_back({round,tail,start,submitted,clock_ns()});
    }
    stage = "output and read-only checks";
    write("expected-mid.f32", reinterpret_cast<const uint8_t *>(d.mid.data()), d.mid.size()*4);
    write("expected-output.f32", reinterpret_cast<const uint8_t *>(d.y.data()), d.y.size()*4);
    write("expected-no-round.f32", reinterpret_cast<const uint8_t *>(d.no_rounding.data()), d.no_rounding.size()*4);
    for (unsigned i = 0; i < samples; ++i) {
        const auto &o = outputs[i];
        const auto mid = o.mid.read(), y = o.y.read();
        const auto mid_error = compare(mid,d.mid), y_error = compare(y,d.y);
        if (d.chain) {
            const auto q = o.quant.read();
            require(std::equal(d.q.begin(),d.q.end(),q.begin()+guard), "requantized bytes differ from CPU reference");
        }
        o.midmax.read(); o.ymax.read();
        write("mid-"+std::to_string(i)+".f32",mid.data(),mid.size());
        write("output-"+std::to_string(i)+".f32",y.data(),y.size());
        const auto &t = clocks[i];
        std::printf("{\"event\":\"chain_sample\",\"round\":%u,\"mode\":\"%s\",\"start_ns\":%llu,\"last_submitted_ns\":%llu,"
                    "\"wait_complete_ns\":%llu,\"mid_rel_l2\":%.9g,\"out_rel_l2\":%.9g}\n", t.round,t.tail ? "tail" : "each",
                    (unsigned long long)t.start,(unsigned long long)t.submit,(unsigned long long)t.end,mid_error,y_error);
    }
    for (auto b : {&x,&w1,&w2,&fullscale,&qscale}) b->read(true);
    stage = "resource release";
    for (auto b : existing) sdk(xpu_free(b->base));
    xdnn::destroy_context(ctx);
    sdk(xpu_stream_destroy(stream));
    std::printf("{\"event\":\"chain_pass\",\"batches\":%u,\"api_calls\":%u,\"explicit_waits\":%u,"
                "\"intermediate_copy_B\":0}\n", samples, samples*(d.chain ? 3 : 2),
                rounds ? (rounds+1)*(d.chain ? 4 : 3) : 1);
}
#endif
}  // namespace

#ifdef K2RT_CHAIN_REFERENCE
int main() {
    for (unsigned t : {1u,28u}) {
        const Data test(t,2048,6144,true);
        std::printf("T=%u requantization L2=%.9g max_abs=%.9g\n",t,test.relative_l2,test.max_abs);
    }
}
#else
int main(int argc, char **argv) {
    std::setvbuf(stdout,nullptr,_IOLBF,0);
    try {
        require(argc == 9, "chain|fanout PD T K N ROUNDS XRE XDNN");
        const std::string mode = argv[1], pd = argv[2];
        require((mode == "chain" || mode == "fanout") && (pd == "0" || pd == "1"), "mode and physical domain");
        const unsigned t=std::stoul(argv[3]), k=std::stoul(argv[4]), n=std::stoul(argv[5]), rounds=std::stoul(argv[6]);
        require((t == 4 && k == 128 && n == 128 && rounds == 0) ||
                ((t == 1 || t == 28) && k == 2048 && n == 6144 && rounds == 6), "shape and rounds");
        const void *symbols[]{dlsym(RTLD_DEFAULT,"xpu_wait"),reinterpret_cast<const void *>(&xdnn::create_context)};
        for (unsigned i=0;i<2;++i) {
            Dl_info info{};
            require(symbols[i] && dladdr(symbols[i],&info) && info.dli_fname &&
                    std::filesystem::canonical(info.dli_fname) == std::filesystem::canonical(argv[7+i]), "loaded SDK identity");
        }
        const Data d(t,k,n,mode == "chain");
        run(pd == "0" ? 0 : 1,d,rounds);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr,"vendor-chain stage=%s error=%s\n",stage,e.what());
        return 1;
    }
}
#endif
