#include "reference.hpp"
#include <xpu/runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <vector>

namespace {
using namespace score_reference;
constexpr size_t guard_bytes = 4096, memory_budget = size_t(192) << 20;
constexpr uint8_t poison = 0xa5;
const char *stage = "parameters";

void require(bool condition, const char *failure) {
    if (!condition) throw std::runtime_error(failure);
}

void sdk(int rc) {
    if (rc) throw std::runtime_error("SDK status " + std::to_string(rc));
}

uint64_t now() {
    const auto time = std::chrono::steady_clock::now().time_since_epoch();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(time).count();
}

struct Region {
    size_t bytes;
    void *base = nullptr;

    size_t total() const { return bytes + 2 * guard_bytes; }
    uintptr_t address() const { return reinterpret_cast<uintptr_t>(base); }
    void *data() const { return reinterpret_cast<void *>(address() + guard_bytes); }
    void *tail() const { return reinterpret_cast<void *>(address() + guard_bytes + bytes); }

    void allocate() {
        sdk(xpu_malloc(&base, total(), XPU_MEM_MAIN));
        const auto v = address();
        require(v && !(v % 64) && v <= UINTPTR_MAX - total() && (v >> 32) == ((v + total() - 1) >> 32),
                "guarded aperture");
    }
    void initialize() const {
        std::array<uint8_t, guard_bytes> guard;
        guard.fill(poison);
        sdk(xpu_memcpy(base, guard.data(), guard.size(), XPU_HOST_TO_DEVICE));
        sdk(xpu_memcpy(tail(), guard.data(), guard.size(), XPU_HOST_TO_DEVICE));
        sdk(xpu_wait(nullptr));
    }
    void verify() const {
        std::array<uint8_t, guard_bytes> before{}, after{};
        sdk(xpu_memcpy(before.data(), base, before.size(), XPU_DEVICE_TO_HOST));
        sdk(xpu_memcpy(after.data(), tail(), after.size(), XPU_DEVICE_TO_HOST));
        sdk(xpu_wait(nullptr));
        for (size_t i = 0; i < before.size(); ++i)
            require(before[i] == poison && after[i] == poison, "attention guard altered");
    }
    void upload(const void *source) const { sdk(xpu_memcpy(data(), source, bytes, XPU_HOST_TO_DEVICE)); }
    void read(void *target) const { sdk(xpu_memcpy(target, data(), bytes, XPU_DEVICE_TO_HOST)); }
};

struct Image {
    std::vector<uint8_t> host;
    Region code;
    XPUFunc function = nullptr;
    const bool stock;
    const Op op;

    Image(const std::string &path, size_t length, bool original, Op kind)
        : host((length + 63) & ~size_t(63)), code{host.size()}, stock(original), op(kind) {
        require(length && length <= 8192 && length % 4 == 0, "kernel payload size");
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        require(file && size_t(file.tellg()) == length, "kernel payload extent");
        file.seekg(0);
        require(bool(file.read(reinterpret_cast<char *>(host.data()), length)), "kernel payload read");
    }
    const char *symbol() const {
        if (stock) return op == Op::qk ? "k2rt_v03_attention_scores" : "k2rt_v03_attention_values";
        return op == Op::qk ? "k2rt_score_qk" : "k2rt_score_pv";
    }
    void verify_code() const {
        std::vector<uint8_t> actual(host.size());
        code.read(actual.data());
        sdk(xpu_wait(nullptr));
        require(actual == host, "attention code allocation differs");
    }
    void register_code() {
        code.upload(host.data());
        sdk(xpu_wait(nullptr));
        verify_code();
        sdk(xpu_create_cl_func(&function, reinterpret_cast<uintptr_t>(code.data()), code.bytes, 0,
                               stock ? 8 : (op == Op::qk ? 12 : 11), 0, symbol(), true));
        require(function, "admitted attention function");
    }
    void issue(XPUStream stream, const Region &a, const Region &b, const Region &y, Geometry g) const {
        sdk(xpu_launch_config(4, 16, stream));
        unsigned offset = 0;
        for (const auto *r : {&a, &b, &y}) {
            const uint64_t pointer = reinterpret_cast<uintptr_t>(r->data());
            sdk(xpu_launch_argument_set(&pointer, sizeof(pointer), offset));
            offset += sizeof(pointer);
        }
        const std::array<unsigned, 6> scalars{g.tokens, g.past, g.heads, g.kv_heads, g.dim, g.scale_bits()};
        const size_t count = stock ? 2 : op == Op::qk ? 6 : 5;
        for (size_t i = 0; i < count; ++i) {
            sdk(xpu_launch_argument_set(&scalars[i], sizeof(scalars[i]), offset));
            offset += sizeof(scalars[i]);
        }
        sdk(xpu_launch_async(function));
    }
};

void compare(const float *actual, const Floats &reference) {
    if (std::memcmp(actual, reference.get(), reference.bytes()) == 0) return;
    for (size_t i = 0; i < reference.count; ++i) {
        if (std::memcmp(actual + i, reference.get() + i, sizeof(float)) != 0) {
            std::fprintf(stderr, "first differing word index=%zu actual=%.9g reference=%.9g\n", i,
                         double(actual[i]), double(reference[i]));
            break;
        }
    }
    throw std::runtime_error("attention output differs from ordered FP32 reference");
}

void run(unsigned pd, Op op, Geometry g, unsigned rounds, Image &candidate, Image *stock) {
    stage = "independent reference";
    const Fixture fixture(op, g);
    Region a{fixture.lhs.bytes()}, b{fixture.rhs.bytes()}, y{fixture.expected.bytes()};
    std::vector<Region *> regions{&a, &b, &y, &candidate.code};
    if (stock) regions.push_back(&stock->code);

    stage = "identity and placement";
    int available = 0, current = -1;
    uint64_t pci = 0, model = 0;
    sdk(xpu_device_count(&available));
    sdk(xpu_set_device(pd));
    sdk(xpu_current_device(&current));
    sdk(xpu_device_get_attr(&pci, XPUATTR_PCI_ADDRESS, pd));
    sdk(xpu_device_get_attr(&model, XPUATTR_MODEL, pd));
    require(available == 2 && current == int(pd) && pci == 0x100 && model == 0, "K200 identity");
    XPUStream stream = nullptr;
    sdk(xpu_stream_create(&stream));
    require(stream, "explicit stream missing");

    stage = "allocation";
    size_t footprint = 0;
    for (const auto *region : regions) footprint += region->total();
    require(footprint <= memory_budget, "attention region budget");
    for (size_t i = 0; i < regions.size(); ++i) {
        auto *r = regions[i];
        r->allocate();
        for (size_t j = 0; j < i; ++j) {
            const auto *earlier = regions[j];
            require(r->address() + r->total() <= earlier->address() ||
                    earlier->address() + earlier->total() <= r->address(), "overlapping device buffers");
        }
    }
    for (const auto *r : regions) r->initialize();

    stage = "cold resident upload";
    a.upload(fixture.lhs.get());
    b.upload(fixture.rhs.get());
    sdk(xpu_wait(nullptr));
    candidate.register_code();
    if (stock) stock->register_code();
    Floats actual(fixture.expected.count);
    std::array<uint8_t, 64> sentinel;
    sentinel.fill(poison);
    std::printf("{\"event\":\"score_config\",\"op\":\"%s\",\"pd\":%u,\"tokens\":%u,\"past\":%u,"
                "\"query_heads\":%u,\"kv_heads\":%u,\"head_dim\":%u,\"resident_bytes\":%zu}\n",
                op == Op::qk ? "qk" : "pv", pd, g.tokens, g.past, g.heads, g.kv_heads, g.dim, footprint);

    for (unsigned round = 0; round < rounds; ++round) {
        std::array<Image *, 2> order{stock, &candidate};
        if (round % 2) std::reverse(order.begin(), order.end());
        for (const auto *image : order) {
            if (!image) continue;
            stage = "prepare output sentinel";
            sdk(xpu_memcpy(y.data(), sentinel.data(), sentinel.size(), XPU_HOST_TO_DEVICE));
            sdk(xpu_wait(nullptr));
            stage = "same-stream dispatch and completion";
            const auto begin = now();
            image->issue(stream, a, b, y, g);
            const auto submitted = now();
            sdk(xpu_wait(stream));
            const auto completed = now();
            stage = "exact compare";
            y.read(actual.get());
            sdk(xpu_wait(nullptr));
            compare(actual.get(), fixture.expected);
            for (const auto *region : regions) region->verify();
            std::printf("{\"event\":\"score_measure\",\"round\":%u,\"arm\":\"%s\",\"words\":%zu,"
                        "\"start_ns\":%llu,\"submitted_ns\":%llu,\"complete_ns\":%llu}\n",
                        round, image->stock ? "original" : "candidate", actual.count,
                        (unsigned long long)begin, (unsigned long long)submitted, (unsigned long long)completed);
        }
    }
    stage = "immutability and explicit close";
    Floats check_a(fixture.lhs.count), check_b(fixture.rhs.count);
    a.read(check_a.get()); b.read(check_b.get());
    sdk(xpu_wait(nullptr));
    compare(check_a.get(), fixture.lhs); compare(check_b.get(), fixture.rhs);
    candidate.verify_code();
    if (stock) stock->verify_code();
    for (auto it = regions.rbegin(); it != regions.rend(); ++it) sdk(xpu_free((*it)->base));
    sdk(xpu_stream_destroy(stream));
    std::printf("{\"event\":\"score_pass\",\"raw_launches\":%u}\n", rounds * (stock ? 2 : 1));
}

unsigned number(const char *text, unsigned maximum) {
    size_t chars = 0;
    const auto value = std::stoul(text, &chars);
    require(chars == std::char_traits<char>::length(text) && value <= maximum, "numeric argument range");
    return static_cast<unsigned>(value);
}
}

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    try {
        require(argc == 12 || argc == 14, "expected OP PD T P H G D ROUNDS XRE BIN SIZE [STOCK_BIN SIZE]");
        const std::string mode(argv[1]);
        require(mode == "qk" || mode == "pv", "attention operation");
        const Op op = mode == "qk" ? Op::qk : Op::pv;
        const auto pd = number(argv[2], 1), rounds = number(argv[8], 5);
        const Geometry g{number(argv[3], 32), number(argv[4], 131072), number(argv[5], 64),
                         number(argv[6], 64), number(argv[7], 256)};
        require(rounds && g.tokens && g.columns() <= 131072 && g.heads && g.kv_heads &&
                g.heads % g.kv_heads == 0 && g.dim && g.dim % 16 == 0 &&
                (g.q_size() + g.k_size() + g.p_size()) * sizeof(float) <= memory_budget, "attention shape");
        require(argc == 12 || g.production_layout(), "original image geometry");
        stage = "SDK library identity";
        Dl_info info{};
        const auto *symbol = dlsym(RTLD_DEFAULT, "xpu_wait");
        require(symbol && dladdr(symbol, &info) && info.dli_fname &&
                std::filesystem::canonical(info.dli_fname) == std::filesystem::canonical(argv[9]), "loaded XRE identity");
        Image candidate(argv[10], number(argv[11], 8192), false, op);
        std::unique_ptr<Image> stock;
        if (argc == 14) stock = std::make_unique<Image>(argv[12], number(argv[13], 8192), true, op);
        run(pd, op, g, rounds, candidate, stock.get());
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "attention component stage=%s error=%s\n", stage, error.what());
        return 1;
    }
}
