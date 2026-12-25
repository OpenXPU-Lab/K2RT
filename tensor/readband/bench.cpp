// Fixed-shape, local-PD read benchmark. Only public XRE and XDNN calls.
#include <xpu/runtime.h>
#include <xpu/xdnn.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <string>
#include <vector>

namespace api = baidu::xpu::api;
constexpr int cols = 4096, guard = 64;  // float words, 256 B on either side
constexpr float sentinel = -12345.0f;
static_assert(sizeof(float) == 4, "float32 required");

static void check(bool pass, const char *where, int rc = -1) {
    if (!pass) {
        std::fprintf(stderr, "%s rc=%d\n", where, rc);
        std::fflush(nullptr);
        std::_Exit(3);  // No further commands after an uncertain completion.
    }
}
static void sdk(int rc, const char *where) { check(rc == 0, where, rc); }
static long long now() {
    timespec t{};
    check(clock_gettime(CLOCK_MONOTONIC, &t) == 0, "clock");
    return t.tv_sec * 1000000000LL + t.tv_nsec;
}

struct Region {
    std::vector<float> host;
    float *base = nullptr;
    explicit Region(size_t words) : host(words, sentinel) {}
    size_t bytes() const { return host.size() * sizeof(float); }
    void upload() {
        void *p = nullptr;
        sdk(xpu_malloc(&p, bytes(), XPU_MEM_MAIN), "allocate");
        check(p && reinterpret_cast<uintptr_t>(p) % 64 == 0, "alignment");
        base = static_cast<float *>(p);
        sdk(xpu_memcpy(base, host.data(), bytes(), XPU_HOST_TO_DEVICE), "upload");
    }
    void compare() const {
        std::vector<float> readback(host.size());
        sdk(xpu_memcpy(readback.data(), base, bytes(), XPU_DEVICE_TO_HOST), "readback");
        sdk(xpu_wait(nullptr), "readback wait");
        check(readback == host, "payload or guard mismatch");
    }
    void close() { sdk(xpu_free(base), "free"); base = nullptr; }
};

static uint32_t sample(uint32_t i) {
    uint32_t x = i + 0x9e3779b9u;
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return 1 + ((x ^ (x >> 16)) & 127u);
}
struct Timing { long long start, submit, end; };

int main(int argc, char **argv) {
    if (argc != 4 && argc != 6) return 2;
    const std::string mode = argv[1], which = argv[2], profile = argv[3];
    if ((mode != "audit" && mode != "run" && mode != "barrier") ||
        (which != "0" && which != "1")) return 2;
    const int rows = profile == "small" ? 32 : profile == "medium" ? 1024 :
                     profile == "large" ? 4096 : 0;
    if (!rows) return 2;
    // A/B isolates one public XDNN setting. Retain the original 1/4 as A.
    int ncluster = 1, nsdnn = 4;
    if (argc == 6) {
        const std::string clusters = argv[4], sdnn = argv[5];
        if ((clusters != "1" && clusters != "4") ||
            (sdnn != "1" && sdnn != "4") || (clusters == "4" && sdnn == "1")) return 2;
        ncluster = clusters == "4" ? 4 : 1;
        nsdnn = sdnn == "1" ? 1 : 4;
    }
    const int rounds = mode == "audit" ? 0 : profile == "small" ? 1 : 6;
    const int slots = std::max(1, rounds), stride = rows + 2 * guard;
    const int pd = which == "0" ? 0 : 1;
    Region x(rows * cols + 2 * guard), y(slots * stride);
    std::vector<float> sums(rows, 0);
    for (int row = 0; row < rows; ++row) {
        uint32_t total = 0;
        for (int col = 0; col < cols; ++col) {
            const int i = row * cols + col;
            const uint32_t v = sample(i);
            total += v;
            x.host[guard + i] = float(v);
        }
        sums[row] = float(total); // 4096 * 128 < 2^24. All partial sums exact.
    }
    sdk(xpu_set_device(pd), "select");
    int device = -1;
    uint64_t pci = 0, model = 0;
    sdk(xpu_current_device(&device), "current");
    sdk(xpu_device_get_attr(&pci, XPUATTR_PCI_ADDRESS, pd), "pci");
    sdk(xpu_device_get_attr(&model, XPUATTR_MODEL, pd), "model");
    check(device == pd && pci == 0x100 && model == 0, "identity");
    auto *ctx = api::create_context();
    check(ctx != nullptr, "context");
    ctx->set_stream(nullptr);
    sdk(ctx->set_ncluster(ncluster), "ncluster");
    sdk(ctx->set_nsdnn(nsdnn), "nsdnn");
    if (argc == 6) {
        std::fprintf(stderr,"XDNN_ROW_SUM rows=%d cols=%d ncluster=%d nsdnn=%d\n",
                     rows,cols,ncluster,nsdnn);
    }
    const std::vector<int64_t> shape{rows, cols}, axes{1};
    x.upload();
    y.upload();
    sdk(xpu_wait(nullptr), "upload wait");
    if (mode == "barrier") {
        std::puts("READY");
        std::fflush(stdout);
        check(std::getchar() == 'G', "start signal");
    }
    Timing times[6]{};
    for (int i = 0; i < rounds; ++i) {
        auto &t = times[i];
        t.start = now();
        sdk(api::reduce_sum<float>(ctx, x.base + guard, y.base + i * stride + guard,
                                   shape, axes), "reduce_sum");
        t.submit = now();
        sdk(xpu_wait(nullptr), "reduce wait");
        t.end = now();
    }
    if (mode == "barrier") {
        std::puts("DONE");
        std::fflush(stdout);
    }
    x.compare();
    // Retain the actual device result, and check each disjoint round separately.
    std::vector<float> actual(y.host.size());
    sdk(xpu_memcpy(actual.data(), y.base, y.bytes(), XPU_DEVICE_TO_HOST), "result");
    sdk(xpu_wait(nullptr), "result wait");
    for (int i = 0; i < rounds; ++i)
        std::copy(sums.begin(), sums.end(), y.host.begin() + i * stride + guard);
    check(actual == y.host, "output or guard mismatch");
    y.close();
    x.close();
    api::destroy_context(ctx);
    if (rounds) {
        std::ofstream out("y.bin", std::ios::binary);
        for (int i = 0; i < rounds; ++i)
            out.write(reinterpret_cast<const char *>(actual.data() + i * stride + guard),
                      rows * sizeof(float));
        out.close();
        check(out.good(), "write y.bin");
    }
    std::puts("pd,rows,cols,round,start_ns,submit_ns,through_wait_ns");
    for (int i = 0; i < rounds; ++i) {
        const auto &t = times[i];
        std::printf("%d,%d,%d,%d,%lld,%lld,%lld\n", pd, rows, cols, i,
                    t.start, t.submit - t.start, t.end - t.start);
    }
    std::printf("PASS pd=%d rounds=%d allocations=2 frees=2 guards=%d\n",
                pd, rounds, 2 + 2 * slots);
}
