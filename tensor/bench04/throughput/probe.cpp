#include "int8_fc.h"
#include <xpu/runtime.h>
#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <time.h>
#include <vector>

extern "C" unsigned char *SHA256(const unsigned char *, size_t, unsigned char *);
namespace {
namespace xdnn = baidu::xpu::api;
constexpr size_t guard = 256;
constexpr unsigned slots = 2;
constexpr uint8_t poison = 0xA5;
const char *stage = "parse";
uint64_t h2d = 0, d2h = 0;

void check(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

void sdk(int rc) {
    if (rc) throw std::runtime_error("SDK " + std::to_string(rc));
}

uint64_t now() {
    timespec t{};
    check(clock_gettime(CLOCK_MONOTONIC, &t) == 0, "monotonic clock");
    return uint64_t(t.tv_sec) * 1000000000 + t.tv_nsec;
}

struct Shape {
    int m, n, k;
    bool shard;
};

Shape shape(const std::string &profile) {
    if (profile == "small") return {32, 128, 128, false};
    if (profile == "vendor") return {1024, 4096, 4096, false};
    if (profile == "baseline") return {4096, 4096, 4096, false};
    if (profile == "shard") return {4096, 2048, 4096, true};
    if (profile == "large") return {8192, 4096, 4096, false};
    if (profile == "large-shard") return {8192, 2048, 4096, true};
    throw std::runtime_error("unknown profile");
}

int activation(int row, int col) { return ((row % 29 + 3) * (col % 64 + 5) + col % 13) % 25 - 12; }
int weight(int row, int col) { return ((row % 31 + 7) * (col % 64 + 11) + col % 17) % 23 - 11; }

std::string hash(const uint8_t *data, size_t size) {
    std::array<uint8_t, 32> bytes{};
    check(SHA256(data, size, bytes.data()) == bytes.data(), "SHA256");
    std::string result;
    for (unsigned b : bytes) {
        const char alphabet[] = "0123456789abcdef";
        result += alphabet[b >> 4];
        result += alphabet[b & 15];
    }
    return result;
}

struct Region {
    std::vector<uint8_t> host;
    void *base = nullptr;

    explicit Region(size_t size) : host(size + 2 * guard, poison) {}
    uint8_t *data() { return host.data() + guard; }
    size_t size() const { return host.size() - 2 * guard; }
    template<typename T> T *ptr() const { return reinterpret_cast<T *>(uintptr_t(base) + guard); }

    void open() {
        sdk(xpu_malloc(&base, host.size(), XPU_MEM_MAIN));
        const uint64_t address = uintptr_t(base);
        check(address && address % 64 == 0 && address <= UINT64_MAX - host.size() &&
              (address >> 32) == ((address + host.size() - 1) >> 32), "guarded address range");
    }

    void upload() const {
        sdk(xpu_memcpy(base, host.data(), host.size(), XPU_HOST_TO_DEVICE));
        h2d += host.size();
    }

    void read(bool immutable) {
        std::vector<uint8_t> actual(host.size());
        sdk(xpu_memcpy(actual.data(), base, actual.size(), XPU_DEVICE_TO_HOST));
        d2h += actual.size();
        sdk(xpu_wait(nullptr));
        check(std::equal(actual.begin(), actual.begin() + guard, host.begin()) &&
              std::equal(actual.end() - guard, actual.end(), host.end() - guard), "guard mismatch");
        if (immutable) check(actual == host, "immutable input changed");
        else host.swap(actual);
    }

    void close() { sdk(xpu_free(base)); base = nullptr; }
};

void fill_scales(Region &region, float value) {
    for (size_t b = 0; b < region.size(); b += 4) std::memcpy(region.data() + b, &value, 4);
}

struct Item {
    Region x, y, xmax{16}, ymax{16};
    int bias = 0;

    explicit Item(Shape s) : x(size_t(s.m) * s.k), y(size_t(s.m) * s.n * 4) {
        fill_scales(xmax, 127.0f);
    }

    void prepare(Shape s, int marker) {
        bias = marker;
        for (int i = 0; i < s.m; ++i)
            for (int j = 0; j < s.k; ++j)
                x.data()[size_t(i) * s.k + j] = static_cast<uint8_t>(activation(i,j) + (j == 0 ? bias : 0));
        std::fill_n(y.data(), y.size(), poison);
        fill_scales(ymax, 0.0f);
        x.upload();
        xmax.upload();
        y.upload();
        ymax.upload();
    }

    void verify(Shape s, int n0, const int (&base)[29][31]) {
        x.read(true);
        xmax.read(true);
        y.read(false);
        ymax.read(false);
        for (int i = 0; i < s.m; ++i)
            for (int j = 0; j < s.n; ++j) {
                float actual = 0;
                std::memcpy(&actual, y.data() + (size_t(i) * s.n + j) * 4, 4);
                check(actual == float(base[i % 29][(n0 + j) % 31] + bias * weight(n0 + j, 0)), "exact FP32 output mismatch");
            }
    }
};

struct Timing { uint64_t begin, submit, wait; };

int run(int argc, char **argv) {
    check(argc == 7, "usage: probe run|audit|barrier PD PROFILE NCLUSTER each|tail BATCHES");
    const std::string mode = argv[1], rank = argv[2], profile = argv[3], cfg = argv[4], sync = argv[5], count = argv[6];
    check(mode == "run" || mode == "audit" || mode == "barrier", "mode");
    check(rank == "0" || rank == "1", "PD");
    check(cfg == "1" || cfg == "4", "ncluster");
    check(sync == "each" || sync == "tail", "sync");
    check(count == "1" || count == "7", "batch count");
    const int pd = rank[0] - '0', ncluster = cfg[0] - '0';
    const unsigned rounds = mode == "audit" ? 0 : count[0] - '0';
    const auto s = shape(profile);
    const int n0 = s.shard ? pd * s.n : 0;
    stage = "identity";
    int devices = 0, current = -1;
    uint64_t pci = 0, model = 0;
    sdk(xpu_device_count(&devices));
    sdk(xpu_set_device(pd));
    sdk(xpu_current_device(&current));
    sdk(xpu_device_get_attr(&pci, XPUATTR_PCI_ADDRESS, pd));
    sdk(xpu_device_get_attr(&model, XPUATTR_MODEL, pd));
    check(devices == 2 && current == pd && pci == 0x100 && model == 0, "K200 identity");
    XPUStream stream = nullptr;
    sdk(xpu_stream_create(&stream));
    check(stream, "explicit stream");
    auto *ctx = xdnn::create_context();
    check(ctx, "XDNN context");
    ctx->set_stream(stream, false);
    sdk(ctx->set_ncluster(ncluster));
    sdk(ctx->set_nsdnn(4));
    check(ctx->get_stream() == stream && ctx->dev().type() == xdnn::kXPU1 && ctx->max_ptr_size() == 4 &&
          ctx->ncluster() == ncluster && ctx->nsdnn() == 4, "XDNN configuration");
    std::printf("CONFIG %d %d %d %d %d %d %s %u %u\n", pd, s.m, s.n, s.k, n0, ncluster, sync.c_str(), slots, rounds);
    Region w(size_t(s.n) * s.k), wmax(16);
    std::array<Item, slots> items{Item(s), Item(s)};
    std::vector<Region *> regions{&w, &wmax};
    for (auto &i : items) for (auto *r : {&i.x, &i.xmax, &i.y, &i.ymax}) regions.push_back(r);
    stage = "allocation";
    for (auto *r : regions) {
        r->open();
        std::printf("ALLOC %" PRIu64 " %zu\n", uint64_t(uintptr_t(r->base)), r->host.size());
    }
    for (size_t i = 0; i < regions.size(); ++i)
        for (size_t j = i + 1; j < regions.size(); ++j) {
            const auto a = uintptr_t(regions[i]->base), b = uintptr_t(regions[j]->base);
            check(a + regions[i]->host.size() <= b || b + regions[j]->host.size() <= a, "overlap");
        }
    stage = "weights";
    for (int i = 0; i < s.n; ++i)
        for (int j = 0; j < s.k; ++j) w.data()[size_t(i) * s.k + j] = static_cast<uint8_t>(weight(n0 + i, j));
    fill_scales(wmax, 127.0f);
    w.upload();
    wmax.upload();
    sdk(xpu_wait(nullptr));
    int base[29][31]{};
    for (int i = 0; i < 29; ++i)
        for (int j = 0; j < 31; ++j)
            for (int k = 0; k < s.k; ++k) base[i][j] += activation(i,k) * weight(j,k);
    if (!rounds) {
        stage = "audit";
        for (unsigned slot = 0; slot < slots; ++slot) {
            auto &item = items[slot];
            item.prepare(s, int(slot) + 1);
            sdk(xpu_wait(nullptr));
            for (auto *r : {&item.x, &item.xmax, &item.y, &item.ymax}) r->read(true);
        }
    }
    unsigned calls = 0, waits = 0;
    const uint64_t operations = uint64_t(2) * s.m * s.n * s.k;
    for (unsigned batch = 0; batch < rounds; ++batch) {
        const auto begin = now();
        stage = "prepare";
        for (unsigned slot = 0; slot < slots; ++slot) items[slot].prepare(s, int(batch * slots + slot) + 1);
        sdk(xpu_wait(nullptr));
        const auto ready = now();
        if (mode == "barrier") {
            std::printf("READY %u\n", batch);
            check(std::getchar() == 'G', "barrier release");
        }
        std::array<Timing, slots> samples{};
        for (unsigned slot = 0; slot < slots; ++slot) {
            const auto &item = items[slot];
            auto &sample = samples[slot];
            stage = "submit";
            sample.begin = now();
            sdk(k2rt_xdnn_fc_i8(ctx, s.m, s.n, s.k, item.x.ptr<int8_t>(), w.ptr<int8_t>(), item.y.ptr<float>(),
                               item.xmax.ptr<float>(), wmax.ptr<float>(), item.ymax.ptr<float>()));
            sample.submit = now();
            ++calls;
            if (sync == "each" || slot + 1 == slots) {
                stage = "stream wait";
                sdk(xpu_wait(stream));
                ++waits;
                sample.wait = now();
            }
        }
        const auto end = samples.back().wait;
        if (mode == "barrier") std::printf("DONE %u\n", batch);
        stage = "full output and guards";
        for (unsigned i = 0; i < slots; ++i) {
            auto &item = items[i];
            item.verify(s, n0, base);
            const auto &sample = samples[i];
            std::printf("ITEM %u %u %" PRIu64 " %" PRIu64 " %" PRIu64 " %s %s\n",
                        batch, i, sample.begin, sample.submit, sample.wait,
                        hash(item.x.data(), item.x.size()).c_str(), hash(item.y.data(), item.y.size()).c_str());
        }
        std::printf("BATCH %u %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 "\n",
                    batch, begin, ready, samples.front().begin, end, now(), slots * operations);
    }
    stage = "verify and close";
    w.read(true);
    wmax.read(true);
    for (auto it = regions.rbegin(); it != regions.rend(); ++it) (*it)->close();
    xdnn::destroy_context(ctx);
    sdk(xpu_stream_destroy(stream));
    std::printf("PASS pd=%d launches=%u waits=%u h2d_B=%" PRIu64 " d2h_B=%" PRIu64 " W_sha256=%s\n",
                pd, calls, waits, h2d, d2h, hash(w.data(), w.size()).c_str());
    return 0;
}
}

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    try { return run(argc, argv); }
    catch (const std::exception &e) { std::fprintf(stderr, "throughput stage=%s %s\n", stage, e.what()); }
    return 1;
}
