#include "int8_fc.h"
#include <xpu/runtime.h>

#include <array>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <sys/file.h>
#include <sys/stat.h>
#include <time.h>
#include <vector>

namespace {
namespace xdnn = baidu::xpu::api;
constexpr size_t guards = 256;
constexpr unsigned max_rounds = 4;
struct Shape { int m, n, k; };

[[noreturn]] void fail(const char *stage, int status = -1) {
    std::fprintf(stderr, "queue8 move failure stage=%s status=%d\n", stage, status);
    std::fflush(nullptr);
    std::_Exit(1);
}

void require(bool ok, const char *stage) { if (!ok) fail(stage); }
void sdk(int status, const char *stage) { if (status) fail(stage, status); }

unsigned number(const char *value) {
    unsigned out = 0;
    const char *end = value + std::strlen(value);
    auto result = std::from_chars(value, end, out);
    require(result.ec == std::errc{} && result.ptr == end, "unsigned argument");
    return out;
}

void locks(int first, int second) {
    require(first >= 3 && second >= 3 && first != second, "shared lock descriptors");
    const std::array<int, 2> fd{first, second};
    const char *dir[] = {std::getenv("K2RT_HARDWARE_LOCK_1"), std::getenv("K2RT_HARDWARE_LOCK_2")};
    for (unsigned i = 0; i < fd.size(); ++i) {
        std::array<char, 4096> path{};
        struct stat expected{}, actual{};
        const int size = dir[0] && dir[1] && *dir[0] == '/' && *dir[1] == '/' && std::strcmp(dir[0], dir[1]) ? std::snprintf(path.data(), path.size(), "%s", dir[i]) : -1;
        require(size > 0 && size_t(size) < path.size() && !stat(path.data(), &expected) && !fstat(fd[i], &actual) &&
                S_ISREG(actual.st_mode) && actual.st_dev == expected.st_dev && actual.st_ino == expected.st_ino &&
                !flock(fd[i], LOCK_EX | LOCK_NB), "shared lock identity");
    }
}

uint64_t timestamp() {
    struct timespec value{};
    require(!clock_gettime(CLOCK_MONOTONIC, &value), "monotonic clock");
    return uint64_t(value.tv_sec) * 1000000000 + uint64_t(value.tv_nsec);
}

unsigned long long printable(uint64_t value) { return static_cast<unsigned long long>(value); }

struct Buffer {
    std::vector<unsigned char> initial;
    uintptr_t addr = 0;
    explicit Buffer(size_t bytes) : initial(bytes + 2*guards, 0xa5) {}
    size_t bytes() const { return initial.size() - 2*guards; }
    unsigned char *payload() { return initial.data() + guards; }
    void *base() const { return reinterpret_cast<void *>(addr); }
    template<typename T> T *view() const { return reinterpret_cast<T *>(addr + guards); }

    void open() {
        void *pointer = nullptr;
        sdk(xpu_malloc(&pointer, initial.size(), XPU_MEM_MAIN), "xpu_malloc");
        addr = reinterpret_cast<uintptr_t>(pointer);
        require(addr && !(addr % 64) && addr <= UINTPTR_MAX - initial.size() &&
                (addr >> 32) == ((addr + initial.size() - 1) >> 32), "device region aperture");
    }

    std::vector<unsigned char> read(bool immutable) const {
        std::vector<unsigned char> actual(initial.size());
        sdk(xpu_memcpy(actual.data(), base(), actual.size(), XPU_DEVICE_TO_HOST), "guarded D2H");
        sdk(xpu_wait(nullptr), "default wait after guarded D2H");
        require(!std::memcmp(actual.data(), initial.data(), guards) &&
                !std::memcmp(actual.data() + guards + bytes(), initial.data() + guards + bytes(), guards), "guard bytes");
        if (immutable) require(actual == initial, "immutable device buffer");
        return actual;
    }
};

int activation(int row, int k) { return ((row % 29 + 3)*(k % 64 + 5) + k % 13) % 25 - 12; }
int weight(int row, int k) { return ((row % 31 + 7)*(k % 64 + 11) + k % 17) % 23 - 11; }

void scale(Buffer &buffer, float value) {
    for (unsigned i = 0; i < 4; ++i) std::memcpy(buffer.payload() + i*sizeof(value), &value, sizeof(value));
}

void save(const char *path, const void *source, size_t bytes) {
    std::FILE *file = std::fopen(path, "wb");
    require(file && std::fwrite(source, bytes, 1, file) == 1 && !std::fclose(file), "binary readback artifact");
}

enum class Mode { audit, compute, copy, compute_first, copy_first, between };

Mode parse(std::string_view name) {
    if (name == "audit") return Mode::audit;
    if (name == "compute") return Mode::compute;
    if (name == "copy") return Mode::copy;
    if (name == "compute-first") return Mode::compute_first;
    if (name == "copy-first") return Mode::copy_first;
    if (name == "submit-copy-wait") return Mode::between;
    fail("unknown movement schedule");
}

struct Times {
    uint64_t begin = 0, end = 0, submit_begin = 0, submit_end = 0, wait_begin = 0, wait_end = 0;
    uint64_t up_begin = 0, up_return = 0, up_end = 0, down_begin = 0, down_return = 0, down_end = 0;
};

void run(unsigned pd, Mode mode, std::string_view mode_name, Shape shape, unsigned rounds, size_t bytes) {
    const bool compute = mode != Mode::audit && mode != Mode::copy;
    const bool copy = mode != Mode::audit && mode != Mode::compute;
    const size_t elements = size_t(shape.m)*shape.n;
    Buffer a(size_t(shape.m)*shape.k), w(size_t(shape.n)*shape.k), am(16), wm(16), transport(bytes);
    std::vector<Buffer> out, out_max;
    std::vector<unsigned char> sent(bytes*rounds), received(bytes*rounds);
    for (unsigned r = 0; r < rounds; ++r) {
        out.emplace_back(elements*sizeof(float));
        out_max.emplace_back(16);
        scale(out_max.back(), 0.0f);
        for (size_t i = 0; i < bytes; ++i) sent[r*bytes + i] = (i ^ (i >> 8) ^ (r*73)) & 255;
    }
    for (int i = 0; i < shape.m; ++i) for (int k = 0; k < shape.k; ++k)
        a.payload()[i*shape.k + k] = static_cast<unsigned char>(activation(i, k));
    for (int i = 0; i < shape.n; ++i) for (int k = 0; k < shape.k; ++k)
        w.payload()[i*shape.k + k] = static_cast<unsigned char>(weight(i, k));
    scale(am, 127.0f);
    scale(wm, 127.0f);

    int count = 0, selected = -1;
    uint64_t pci = 0, model = 0;
    sdk(xpu_device_count(&count), "xpu_device_count");
    sdk(xpu_set_device(pd), "xpu_set_device");
    sdk(xpu_current_device(&selected), "xpu_current_device");
    sdk(xpu_device_get_attr(&pci, XPUATTR_PCI_ADDRESS, pd), "xpu_device_get_attr PCI");
    sdk(xpu_device_get_attr(&model, XPUATTR_MODEL, pd), "xpu_device_get_attr model");
    require(count == 2 && selected == int(pd) && pci == 0x100 && model == 0, "two-PD KL1 identity");
    XPUStream stream = nullptr;
    sdk(xpu_stream_create(&stream), "xpu_stream_create");
    require(stream, "explicit stream");
    auto *ctx = xdnn::create_context();
    require(ctx, "XDNN context");
    ctx->set_stream(stream, false);
    sdk(ctx->set_ncluster(1), "XDNN cluster count");
    sdk(ctx->set_nsdnn(4), "XDNN SDNN count");
    require(ctx->get_stream() == stream && ctx->dev().type() == xdnn::kXPU1 && ctx->max_ptr_size() == 4 &&
            ctx->ncluster() == 1 && ctx->nsdnn() == 4, "XDNN context placement");

    std::vector<Buffer *> regions{&a, &w, &am, &wm, &transport};
    for (unsigned r = 0; r < rounds; ++r) {
        regions.push_back(&out[r]);
        regions.push_back(&out_max[r]);
    }
    size_t setup_bytes = 0;
    for (size_t i = 0; i < regions.size(); ++i) {
        auto *region = regions[i];
        region->open();
        for (size_t j = 0; j < i; ++j) {
            auto *old = regions[j];
            require(region->addr + region->initial.size() <= old->addr ||
                    old->addr + old->initial.size() <= region->addr, "device region separation");
        }
        sdk(xpu_memcpy(region->base(), region->initial.data(), region->initial.size(), XPU_HOST_TO_DEVICE), "guarded H2D");
        setup_bytes += region->initial.size();
    }
    sdk(xpu_wait(nullptr), "default wait after setup");

    std::array<Times, max_rounds> samples{};
    for (unsigned r = 0; r < (mode == Mode::audit ? 0 : rounds); ++r) {
        auto &record = samples[r];
        auto move = [&] {
            record.up_begin = timestamp();
            sdk(xpu_memcpy(transport.view<void>(), sent.data() + r*bytes, bytes, XPU_HOST_TO_DEVICE), "timed H2D");
            record.up_return = timestamp();
            sdk(xpu_wait(nullptr), "default wait after timed H2D");
            record.up_end = timestamp();
            record.down_begin = timestamp();
            sdk(xpu_memcpy(received.data() + r*bytes, transport.view<void>(), bytes, XPU_DEVICE_TO_HOST), "timed D2H");
            record.down_return = timestamp();
            sdk(xpu_wait(nullptr), "default wait after timed D2H");
            record.down_end = timestamp();
        };
        record.begin = timestamp();
        if (mode == Mode::copy_first || mode == Mode::copy) move();
        if (compute) {
            record.submit_begin = timestamp();
            sdk(k2rt_xdnn_fc_i8(ctx, shape.m, shape.n, shape.k, a.view<int8_t>(), w.view<int8_t>(),
                              out[r].view<float>(), am.view<float>(), wm.view<float>(), out_max[r].view<float>()), "XDNN FC");
            record.submit_end = timestamp();
            if (mode == Mode::between) move();
            record.wait_begin = timestamp();
            sdk(xpu_wait(stream), "explicit wait after compute");
            record.wait_end = timestamp();
        }
        if (mode == Mode::compute_first) move();
        record.end = timestamp();
    }

    a.read(true);
    w.read(true);
    am.read(true);
    wm.read(true);
    auto tail = transport.read(!copy);
    if (copy) {
        require(sent == received && !std::memcmp(tail.data() + guards, sent.data() + (rounds - 1)*bytes, bytes),
                "all transport words");
        require(!mkdir("copy", 0700), "transport artifact directory");
        save("copy/y.bin", received.data(), received.size());
    }

    int reference[29][31]{};
    for (int i = 0; i < 29; ++i) for (int j = 0; j < 31; ++j) for (int k = 0; k < shape.k; ++k)
        reference[i][j] += activation(i, k)*weight(j, k);
    for (unsigned r = 0; r < rounds; ++r) {
        auto result = out[r].read(!compute);
        out_max[r].read(!compute);
        if (compute) {
            for (int i = 0; i < shape.m; ++i) for (int j = 0; j < shape.n; ++j) {
                float value = 0.0f;
                std::memcpy(&value, result.data() + guards + sizeof(float)*(i*shape.n + j), sizeof(value));
                require(value == float(reference[i % 29][j % 31]), "full FC oracle");
            }
            if (!r) save("y.bin", result.data() + guards, out[r].bytes());
        }
    }
    xdnn::destroy_context(ctx);
    sdk(xpu_stream_destroy(stream), "xpu_stream_destroy");
    for (auto it = regions.rbegin(); it != regions.rend(); ++it) sdk(xpu_free((*it)->base()), "xpu_free");

    for (unsigned r = 0; r < (mode == Mode::audit ? 0 : rounds); ++r) {
        const auto &t = samples[r];
        std::printf("{\"event\":\"movement_sample\",\"round\":%u,\"begin\":%llu,\"end\":%llu,"
                    "\"submit\":[%llu,%llu],\"wait\":[%llu,%llu],\"h2d\":[%llu,%llu,%llu],\"d2h\":[%llu,%llu,%llu]}\n",
                    r, printable(t.begin), printable(t.end), printable(t.submit_begin), printable(t.submit_end),
                    printable(t.wait_begin), printable(t.wait_end), printable(t.up_begin), printable(t.up_return),
                    printable(t.up_end), printable(t.down_begin), printable(t.down_return), printable(t.down_end));
    }
    std::printf("{\"event\":\"movement_pass\",\"pd\":%u,\"mode\":\"%.*s\",\"rounds\":%u,\"m\":%d,\"n\":%d,\"k\":%d,"
                "\"fc_calls\":%u,\"timed_h2d_bytes\":%zu,\"timed_d2h_bytes\":%zu,\"untimed_bytes_each_way\":%zu,"
                "\"fc_words_checked\":%zu,\"copy_bytes_checked\":%zu,\"regions\":%zu}\n",
                pd, int(mode_name.size()), mode_name.data(), rounds, shape.m, shape.n, shape.k, compute ? rounds : 0,
                copy ? rounds*bytes : 0, copy ? rounds*bytes : 0, setup_bytes,
                compute ? rounds*elements : 0, copy ? rounds*bytes : 0, regions.size());
}
}  // namespace

int main(int argc, char **argv) {
    if (argc != 8) fail("usage: movement PD MODE medium|large ROUNDS COPY_MIB LOCK1 LOCK2");
    const unsigned pd = number(argv[1]), rounds = number(argv[4]), mib = number(argv[5]);
    const auto mode = parse(argv[2]);
    const std::string_view profile = argv[3];
    require(pd <= 1 && rounds >= 1 && rounds <= max_rounds && mib >= 1 && mib <= 4 &&
            (profile == "medium" || profile == "large"), "admitted PD, shape, rounds and copy size");
    locks(number(argv[6]), number(argv[7]));
    run(pd, mode, argv[2], profile == "medium" ? Shape{128, 1024, 1024} : Shape{1024, 4096, 4096}, rounds, size_t(mib) << 20);
}
