#include <xpu/runtime.h>

#include <array>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <time.h>
#include <vector>

namespace {
constexpr size_t guard_bytes = 256;
constexpr size_t max_image = 1 << 20;
constexpr unsigned max_m = 32, max_n = 4096, max_groups = 128, max_loops = 512;
constexpr char symbol[] = "k2rt_block8";
static_assert(sizeof(void *) == 8 && sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

[[noreturn]] void fail(const char *stage, int rc = -1) {
    std::fprintf(stderr, "mac8 failure stage=%s status=%d\n", stage, rc);
    std::fflush(nullptr);
    // An SDK error may leave a command outstanding. The outer window checks
    // session retirement, so no SDK allocation is freed after an error.
    std::_Exit(1);
}

void require(bool condition, const char *stage) { if (!condition) fail(stage); }
void sdk(int rc, const char *stage) { if (rc) fail(stage, rc); }

unsigned number(const char *value) {
    unsigned out = 0;
    const char *end = value + std::strlen(value);
    auto result = std::from_chars(value, end, out);
    require(result.ec == std::errc{} && result.ptr == end, "unsigned argument");
    return out;
}

struct Shape {
    uint32_t m, n, groups, mode, scaled;
    size_t x_bytes() const { return size_t(groups)*32*(mode == 19 ? 16 : 32); }
    size_t w_bytes() const { return size_t(n/32)*groups*(mode == 16 ? 32 : 16)*32; }
    size_t scale_bytes() const { return size_t(n/32)*groups*32*2; }
    size_t y_bytes() const { return size_t(m)*n*4; }
};

std::vector<unsigned char> read(const char *name, size_t expected = 0) {
    std::FILE *file = std::fopen(name, "rb");
    require(file && !std::fseek(file, 0, SEEK_END), "read input file size");
    const long length = std::ftell(file);
    require(length > 0 && (expected ? size_t(length) == expected : size_t(length) <= max_image) &&
            !std::fseek(file, 0, SEEK_SET), "input file extent");
    std::vector<unsigned char> result(static_cast<size_t>(length));
    require(std::fread(result.data(), result.size(), 1, file) == 1 && std::fgetc(file) == EOF &&
            !std::ferror(file) && !std::fclose(file), "input file read");
    return result;
}

void preserve(const unsigned char *data, size_t bytes) {
    auto *file = std::fopen("y.tmp", "wb");
    require(file && std::fwrite(data, bytes, 1, file) == 1 && !std::fclose(file) && !std::rename("y.tmp", "y.bin"),
            "write y.bin");
}

uint64_t now() {
    timespec clock{};
    require(!clock_gettime(CLOCK_MONOTONIC, &clock), "monotonic clock");
    return uint64_t(clock.tv_sec)*1000000000 + uint64_t(clock.tv_nsec);
}

unsigned long long print_ns(uint64_t v) { return static_cast<unsigned long long>(v); }

struct Direction { size_t bytes = 0; unsigned calls = 0; uint64_t elapsed = 0; };
struct Transfer {
    Direction h2d, d2h;
    void move(void *to, const void *from, size_t bytes, XPUMemcpyKind kind) {
        const bool upload = kind == XPU_HOST_TO_DEVICE;
        const auto begin = now();
        sdk(xpu_memcpy(to, from, bytes, kind), upload ? "xpu_memcpy H2D" : "xpu_memcpy D2H");
        sdk(xpu_wait(nullptr), "default wait after copy");
        auto &progress = upload ? h2d : d2h;
        progress.bytes += bytes;
        ++progress.calls;
        progress.elapsed += now() - begin;
    }
};

struct Region {
    std::vector<unsigned char> initial;
    uintptr_t base = 0;
    Region(size_t bytes, unsigned key) : initial(bytes + 2*guard_bytes) {
        for (size_t i = 0; i < initial.size(); ++i) initial[i] = (key*53 + i*131 + (i >> 8)) & 255;
    }

    uintptr_t address() const { return base + guard_bytes; }
    void *pointer() const { return reinterpret_cast<void *>(base); }
    unsigned char *data() { return initial.data() + guard_bytes; }
    size_t bytes() const { return initial.size() - 2*guard_bytes; }
    void allocate() {
        void *out = nullptr;
        sdk(xpu_malloc(&out, initial.size(), XPU_MEM_MAIN), "xpu_malloc");
        base = reinterpret_cast<uintptr_t>(out);
        require(base && !(base % 64) && base <= UINTPTR_MAX - initial.size() &&
                (base >> 32) == ((base + initial.size() - 1) >> 32), "device allocation aperture");
    }
    void upload(Transfer &copy) const { copy.move(pointer(), initial.data(), initial.size(), XPU_HOST_TO_DEVICE); }
    std::vector<unsigned char> download(Transfer &copy) const {
        std::vector<unsigned char> actual(initial.size());
        copy.move(actual.data(), pointer(), actual.size(), XPU_DEVICE_TO_HOST);
        return actual;
    }
    void check(const std::vector<unsigned char> &actual, size_t mutable_bytes) const {
        require(actual.size() == initial.size() &&
                !std::memcmp(actual.data(), initial.data(), guard_bytes) &&
                !std::memcmp(actual.data() + guard_bytes + mutable_bytes,
                             initial.data() + guard_bytes + mutable_bytes,
                             initial.size() - guard_bytes - mutable_bytes), "guard or immutable region mismatch");
    }
};

class Owner {
    XPUStream stream_ = nullptr;
    XPUFunc function_ = nullptr;
    unsigned pd_;
public:
    Owner(const Owner &) = delete;
    Owner &operator=(const Owner &) = delete;
    explicit Owner(unsigned pd) : pd_(pd) {
        int count = 0, selected = -1;
        uint64_t pci = 0, model = 0;
        sdk(xpu_device_count(&count), "xpu_device_count");
        sdk(xpu_set_device(pd_), "xpu_set_device");
        sdk(xpu_current_device(&selected), "xpu_current_device");
        sdk(xpu_device_get_attr(&pci, XPUATTR_PCI_ADDRESS, pd_), "xpu_device_get_attr PCI");
        sdk(xpu_device_get_attr(&model, XPUATTR_MODEL, pd_), "xpu_device_get_attr model");
        require(count == 2 && selected == int(pd_) && pci == 0x100 && model == 0, "two-PD KL1 identity");
        sdk(xpu_stream_create(&stream_), "xpu_stream_create");
        require(stream_, "explicit stream handle");
    }
    void bind(const Region &code) {
        constexpr uint32_t words = 4*2 + 5;
        sdk(xpu_create_sd_func(&function_, code.address(), code.bytes(), 0, words, 0, symbol, true), "xpu_create_sd_func");
        require(function_, "SD function handle");
    }
    void submit(const std::array<uint64_t, 4> &data, const Shape &shape) const {
        sdk(xpu_launch_config(4, 8, stream_), "xpu_launch_config 4x8");
        unsigned offset = 0;
        for (const auto &word : data) {
            sdk(xpu_launch_argument_set(&word, sizeof(word), offset), "xpu_launch_argument_set address");
            offset += sizeof(word);
        }
        for (uint32_t word : {shape.m, shape.n, shape.groups, shape.mode, shape.scaled}) {
            sdk(xpu_launch_argument_set(&word, sizeof(word), offset), "xpu_launch_argument_set scalar");
            offset += sizeof(word);
        }
        sdk(xpu_launch_async(function_), "xpu_launch_async");
    }
    void wait() const { sdk(xpu_wait(stream_), "xpu_wait explicit stream"); }
    void close() const { sdk(xpu_stream_destroy(stream_), "xpu_stream_destroy"); }
};

struct Sample { const char *arm; unsigned launches; uint64_t submit, wait, total; };

Sample execute(const Owner &owner, const std::array<uint64_t, 4> &pointers, Shape shape, unsigned count, const char *arm) {
    const auto start = now();
    for (unsigned i = 0; i < count; ++i) owner.submit(pointers, shape);
    const auto submitted = now();
    owner.wait();
    const auto ended = now();
    return {arm, count, submitted - start, ended - submitted, ended - start};
}

void report(Sample sample) {
    std::printf("{\"event\":\"mac8_timing\",\"arm\":\"%s\",\"launches\":%u,\"submit_ns\":%llu,"
                "\"wait_ns\":%llu,\"completion_ns\":%llu,\"ns_per_launch\":%.3f}\n",
                sample.arm, sample.launches, print_ns(sample.submit), print_ns(sample.wait), print_ns(sample.total),
                double(sample.total)/sample.launches);
}

void verify_output(const Region &y, Transfer &copy, const std::vector<unsigned char> &ref) {
    const auto actual = y.download(copy);
    preserve(actual.data() + guard_bytes, ref.size());
    y.check(actual, ref.size());
    const auto *payload = actual.data() + guard_bytes;
    if (std::memcmp(payload, ref.data(), ref.size())) {
        for (size_t i = 0; i < ref.size(); i += 4) if (std::memcmp(payload + i, ref.data() + i, 4)) {
            uint32_t obtained = 0, expected = 0;
            std::memcpy(&obtained, payload + i, 4);
            std::memcpy(&expected, ref.data() + i, 4);
            std::fprintf(stderr, "mac8 output word=%zu actual=0x%08x expected=0x%08x\n", i/4, obtained, expected);
            break;
        }
        fail("FP32 word comparison");
    }
}

void run(unsigned pd, char *const *files, Shape shape, unsigned loops) {
    const auto image = read(files[0]);
    const auto x_bytes = read(files[1], shape.x_bytes());
    const auto w_bytes = read(files[2], shape.w_bytes());
    const auto s_bytes = read(files[3], shape.scale_bytes());
    const auto ref = read(files[4], shape.y_bytes());
    Region code((image.size() + 63) & ~size_t{63}, 1), x(x_bytes.size(), 2), w(w_bytes.size(), 3),
           s(s_bytes.size(), 4), y(size_t(max_m)*shape.n*4, 5);
    std::memset(code.data(), 0, code.bytes());
    std::memcpy(code.data(), image.data(), image.size());
    std::memcpy(x.data(), x_bytes.data(), x_bytes.size());
    std::memcpy(w.data(), w_bytes.data(), w_bytes.size());
    std::memcpy(s.data(), s_bytes.data(), s_bytes.size());
    for (size_t i = 0; i < ref.size(); ++i) y.data()[i] = ref[i] ^ 0xff;

    Owner owner(pd);
    std::array<Region *, 5> regions{&code, &x, &w, &s, &y};
    Transfer copies;
    for (size_t i = 0; i < regions.size(); ++i) {
        auto &region = *regions[i];
        region.allocate();
        for (size_t j = 0; j < i; ++j) {
            const auto &prior = *regions[j];
            require(region.base + region.initial.size() <= prior.base || prior.base + prior.initial.size() <= region.base,
                    "device allocation overlap");
        }
        region.upload(copies);
    }
    code.check(code.download(copies), 0);
    owner.bind(code);
    const std::array<uint64_t, 4> pointers{x.address(), w.address(), s.address(), y.address()};
    const auto single = execute(owner, pointers, shape, 1, "validation");
    verify_output(y, copies, ref);
    report(single);
    if (loops > 1) {
        for (size_t i = 0; i < ref.size(); ++i) y.data()[i] = ref[i] ^ 0x5a;
        y.upload(copies);
        const auto batch = execute(owner, pointers, shape, loops, "batch");
        verify_output(y, copies, ref);
        report(batch);
    }
    for (auto *region : {&code, &x, &w, &s}) region->check(region->download(copies), 0);
    owner.close();
    for (auto it = regions.rbegin(); it != regions.rend(); ++it) sdk(xpu_free((*it)->pointer()), "xpu_free");

    const unsigned measured = loops > 1 ? loops : 0;
    std::printf("{\"event\":\"mac8_pass\",\"pd\":%u,\"m\":%u,\"n\":%u,\"groups\":%u,\"mode\":%u,\"scaled\":%u,"
                "\"loops\":%u,\"launches\":%u,\"explicit_waits\":%u,\"allocations\":5,\"releases\":5,"
                "\"raw_image_bytes\":%zu,\"padded_image_bytes\":%zu,\"x_bytes\":%zu,\"w_bytes\":%zu,"
                "\"scale_bytes\":%zu,\"y_bytes\":%zu,\"output_buffer_bytes\":%zu,\"h2d_bytes\":%zu,\"d2h_bytes\":%zu,"
                "\"h2d_calls\":%u,\"d2h_calls\":%u,\"h2d_with_wait_ns\":%llu,\"d2h_with_wait_ns\":%llu}\n",
                pd, shape.m, shape.n, shape.groups, shape.mode, shape.scaled, loops, 1 + measured, measured ? 2 : 1,
                image.size(), code.bytes(), x.bytes(), w.bytes(), s.bytes(), ref.size(), y.bytes(), copies.h2d.bytes,
                copies.d2h.bytes, copies.h2d.calls, copies.d2h.calls, print_ns(copies.h2d.elapsed), print_ns(copies.d2h.elapsed));
}
}  // namespace

int main(int argc, char **argv) {
    if (argc != 13) fail("usage: mac8 PD IMAGE X W SCALE REF M N GROUPS MODE SCALED LOOPS");
    const unsigned pd = number(argv[1]), loops = number(argv[12]);
    const Shape shape{number(argv[7]), number(argv[8]), number(argv[9]), number(argv[10]), number(argv[11])};
    require(pd <= 1 && shape.m >= 1 && shape.m <= max_m && shape.n >= 128 && shape.n <= max_n && !(shape.n % 128) &&
            shape.groups >= 1 && shape.groups <= max_groups && (shape.mode == 16 || shape.mode == 18 || shape.mode == 19) &&
            shape.scaled >= 1 && shape.scaled <= 2 && shape.groups*shape.m <= 64 &&
            (shape.mode!=16 || shape.groups<=32) && loops >= 1 && loops <= max_loops, "admitted MAC dimensions and mode");
    run(pd, argv + 2, shape, loops);
}
