#include "reference.hpp"
#include <xpu/runtime.h>
#include <dlfcn.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace stacked_reference;
constexpr size_t guard_bytes = 4096, memory_budget = size_t(24) << 20;
constexpr uint8_t poison = 0xa5;
const char *stage = "arguments";

void require(bool condition, const char *reason) {
    if (!condition) throw std::runtime_error(reason);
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
                "guarded device aperture");
    }
    void initialize_guards() const {
        std::array<uint8_t, guard_bytes> guard;
        guard.fill(poison);
        sdk(xpu_memcpy(base, guard.data(), guard.size(), XPU_HOST_TO_DEVICE));
        sdk(xpu_memcpy(tail(), guard.data(), guard.size(), XPU_HOST_TO_DEVICE));
        sdk(xpu_wait(nullptr));
    }
    void upload(const void *source) const { sdk(xpu_memcpy(data(), source, bytes, XPU_HOST_TO_DEVICE)); }
    void read(void *target) const { sdk(xpu_memcpy(target, data(), bytes, XPU_DEVICE_TO_HOST)); }
    void check_immutable(const void *expected) const {
        std::vector<uint8_t> actual(bytes);
        read(actual.data());
        sdk(xpu_wait(nullptr));
        require(std::memcmp(actual.data(), expected, bytes) == 0, "immutable device input changed");
    }
    void check_guards() const {
        std::array<uint8_t, guard_bytes> before{}, after{};
        sdk(xpu_memcpy(before.data(), base, before.size(), XPU_DEVICE_TO_HOST));
        sdk(xpu_memcpy(after.data(), tail(), after.size(), XPU_DEVICE_TO_HOST));
        sdk(xpu_wait(nullptr));
        for (size_t i = 0; i < before.size(); ++i)
            require(before[i] == poison && after[i] == poison, "device guard changed");
    }
};

void issue(XPUStream stream, XPUFunc function, const std::array<Region *, 4> &arguments, Shape shape) {
    sdk(xpu_launch_config(4, 16, stream));
    unsigned offset = 0;
    for (const auto *region : arguments) {
        const uint64_t address = reinterpret_cast<uintptr_t>(region->data());
        sdk(xpu_launch_argument_set(&address, sizeof(address), offset));
        offset += sizeof(address);
    }
    const std::array<uint32_t, 3> values{shape.n, shape.folds, shape.terms};
    for (const auto &value : values) {
        sdk(xpu_launch_argument_set(&value, sizeof(value), offset));
        offset += sizeof(value);
    }
    sdk(xpu_launch_async(function));
}

std::vector<uint8_t> image(const char *path, size_t length) {
    require(length && length <= 8192 && length % 4 == 0, "image length range");
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    require(file && size_t(file.tellg()) == length, "image length");
    std::vector<uint8_t> bytes((length + 63) & ~size_t(63));
    file.seekg(0);
    require(bool(file.read(reinterpret_cast<char *>(bytes.data()), length)), "image file read");
    return bytes;
}

void run(unsigned pd, Shape shape, unsigned rounds, const std::vector<uint8_t> &binary) {
    stage = "independent raw integer fixture";
    const Fixture f(shape);
    Region code{binary.size()}, p{f.p.bytes()}, a{f.am.bytes()}, w{f.wm.bytes()}, y{f.expected.bytes()};
    std::array<Region *, 5> regions{&code, &p, &a, &w, &y};
    size_t live_bytes = 0;
    for (const auto *region : regions) live_bytes += region->total();
    require(live_bytes <= memory_budget, "resident device budget");

    stage = "XRE physical device and explicit stream";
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
    require(stream, "missing explicit stream");

    stage = "device allocation and admitted loader";
    for (size_t i = 0; i < regions.size(); ++i) {
        auto *region = regions[i];
        region->allocate();
        for (size_t j = 0; j < i; ++j) {
            const auto *prior = regions[j];
            require(region->address() + region->total() <= prior->address() ||
                    prior->address() + prior->total() <= region->address(), "overlapping device buffers");
        }
    }
    for (const auto *region : regions) region->initialize_guards();
    code.upload(binary.data());
    p.upload(f.p.get()); a.upload(f.am.get()); w.upload(f.wm.get());
    sdk(xpu_wait(nullptr));
    code.check_immutable(binary.data());
    XPUFunc function = nullptr;
    sdk(xpu_create_cl_func(&function, reinterpret_cast<uintptr_t>(code.data()), code.bytes, 0,
                           k2rt_stacked::abi_words, 0, "k2rt_stacked_sum", true));
    require(function, "admitted stacked function");

    Data actual(shape.n);
    std::array<uint8_t, 64> sentinel;
    sentinel.fill(poison);
    const size_t ignored = f.p.count - size_t(shape.n) * shape.folds * shape.terms;
    std::printf("{\"event\":\"stacked_config\",\"pd\":%u,\"n\":%u,\"folds\":%u,\"terms\":%u,"
                "\"physical_width\":%u,\"resident_bytes\":%zu,\"ignored_nan_words\":%zu}\n",
                pd, shape.n, shape.folds, shape.terms, shape.width(), live_bytes, ignored);
    for (unsigned r = 0; r < rounds; ++r) {
        stage = "output sentinel";
        sdk(xpu_memcpy(y.data(), sentinel.data(), sentinel.size(), XPU_HOST_TO_DEVICE));
        sdk(xpu_wait(nullptr));
        stage = "resident program timing";
        const auto start = now();
        issue(stream, function, {&p, &a, &w, &y}, shape);
        const auto submitted = now();
        sdk(xpu_wait(stream));
        const auto complete = now();
        stage = "raw FP32 diagonal and ordered sum comparison";
        y.read(actual.get());
        sdk(xpu_wait(nullptr));
        if (std::memcmp(actual.get(), f.expected.get(), actual.bytes()) != 0) {
            for (size_t i = 0; i < actual.count; ++i) {
                if (std::memcmp(actual.get() + i, f.expected.get() + i, sizeof(float)) == 0) continue;
                std::fprintf(stderr, "first column=%zu actual=%.9g expected=%.9g\n", i,
                             double(actual[i]), double(f.expected[i]));
                break;
            }
            throw std::runtime_error("stacked output differs from independent FP32 sum");
        }
        for (const auto *region : regions) region->check_guards();
        std::printf("{\"event\":\"stacked_round\",\"round\":%u,\"exact_words\":%zu,"
                    "\"start_ns\":%llu,\"submitted_ns\":%llu,\"complete_ns\":%llu}\n", r, actual.count,
                    (unsigned long long)start, (unsigned long long)submitted, (unsigned long long)complete);
    }
    stage = "immutability and close";
    code.check_immutable(binary.data()); p.check_immutable(f.p.get());
    a.check_immutable(f.am.get()); w.check_immutable(f.wm.get());
    for (auto it = regions.rbegin(); it != regions.rend(); ++it) sdk(xpu_free((*it)->base));
    sdk(xpu_stream_destroy(stream));
    std::printf("{\"event\":\"stacked_pass\",\"submissions\":%u}\n", rounds);
}

unsigned number(const char *text, unsigned max) {
    size_t chars = 0;
    const auto value = std::stoul(text, &chars);
    require(chars == std::char_traits<char>::length(text) && value <= max, "numeric argument range");
    return static_cast<unsigned>(value);
}
}

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    try {
        require(argc == 9, "expected PD N F TERMS ROUNDS XRE BIN SIZE");
        const unsigned pd = number(argv[1], 1), rounds = number(argv[5], 5);
        const Shape shape{number(argv[2], 131072), number(argv[3], 3), number(argv[4], 9)};
        require(rounds && k2rt_stacked::valid(shape.n, shape.folds, shape.terms), "stacked shape and modes");
        Dl_info info{};
        const void *symbol = dlsym(RTLD_DEFAULT, "xpu_wait");
        require(symbol && dladdr(symbol, &info) && info.dli_fname &&
                std::filesystem::canonical(info.dli_fname) == std::filesystem::canonical(argv[6]), "actual XRE identity");
        const auto binary = image(argv[7], number(argv[8], 8192));
        run(pd, shape, rounds, binary);
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "stacked stage=%s error=%s\n", stage, error.what());
        return 1;
    }
}
