#include <xpu/runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr size_t guard = 64, image_bytes = 1532, image_padded = 1536;
constexpr size_t witness_bytes = 4 * 16 * 64;
constexpr uint8_t mark = 0xc7;
const char *phase = "arguments";

void need(bool ok, const char *reason) {
    if (!ok) throw std::runtime_error(reason);
}

void sdk(int result) {
    if (result) throw std::runtime_error("XRE status " + std::to_string(result));
}

uint64_t clock_now() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

unsigned number(const char *value) {
    size_t used = 0;
    const auto n = std::stoul(value, &used);
    need(n <= 8192 && used == std::string(value).size(), "numeric range");
    return static_cast<unsigned>(n);
}

std::vector<uint8_t> load(const char *path, size_t size) {
    std::ifstream in(path, std::ios::binary);
    std::vector<uint8_t> data(size);
    need(bool(in.read(reinterpret_cast<char *>(data.data()), size)) && in.peek() == EOF, "input extent");
    return data;
}

struct Region {
    explicit Region(std::vector<uint8_t> contents) : initial(contents.size() + 2 * guard, mark) {
        std::copy(contents.begin(), contents.end(), initial.begin() + guard);
    }
    std::vector<uint8_t> initial;
    void *raw = nullptr;
    size_t bytes() const { return initial.size() - 2 * guard; }
    uint64_t base() const { return reinterpret_cast<uintptr_t>(raw); }
    uint64_t ptr() const { return base() + guard; }
    void allocate() {
        sdk(xpu_malloc(&raw, initial.size(), XPU_MEM_MAIN));
        need(base() && base() % guard == 0 && base() <= UINT64_MAX - initial.size() &&
             (base() >> 32) == ((base() + initial.size() - 1) >> 32), "device aperture");
    }
    void upload() const { sdk(xpu_memcpy(raw, initial.data(), initial.size(), XPU_HOST_TO_DEVICE)); }
    std::vector<uint8_t> verify(bool immutable) const {
        std::vector<uint8_t> found(initial.size());
        sdk(xpu_memcpy(found.data(), raw, found.size(), XPU_DEVICE_TO_HOST));
        sdk(xpu_wait(nullptr));
        need(std::equal(found.begin(), found.begin() + guard, initial.begin()) &&
             std::equal(found.end() - guard, found.end(), initial.end() - guard), "device canary");
        if (immutable) need(found == initial, "immutable input or code changed");
        return {found.begin() + guard, found.end() - guard};
    }
};

void run(unsigned pd, unsigned rows, unsigned columns, const char *xre, const char *code, const char *input) {
    phase = "pinned XRE and inputs";
    Dl_info loaded{};
    const void *identity = dlsym(RTLD_DEFAULT, "xpu_wait");
    need(identity && dladdr(identity, &loaded) && loaded.dli_fname &&
         std::filesystem::canonical(loaded.dli_fname) == std::filesystem::canonical(xre), "mapped XRE path");
    auto binary = load(code, image_bytes);
    need(std::equal(binary.begin(), binary.begin() + 4, std::array<uint8_t, 4>{4, 0, 0, 0xf0}.begin()),
         "KL1 entry");
    binary.resize(image_padded, 0);
    Region image(binary), x(load(input, rows * columns * sizeof(unsigned)));
    Region y(std::vector<uint8_t>(witness_bytes, mark));
    const std::array<Region *, 3> regions{&image, &x, &y};

    phase = "device and explicit stream";
    int count = 0, current = -1;
    uint64_t model = 0, pci = 0;
    sdk(xpu_device_count(&count));
    sdk(xpu_set_device(pd));
    sdk(xpu_current_device(&current));
    sdk(xpu_device_get_attr(&model, XPUATTR_MODEL, pd));
    sdk(xpu_device_get_attr(&pci, XPUATTR_PCI_ADDRESS, pd));
    need(count == 2 && current == int(pd) && model == 0 && pci == 0x100, "K200 device identity");
    XPUStream stream = nullptr;
    sdk(xpu_stream_create(&stream));
    need(stream, "explicit stream");
    for (size_t i = 0; i < regions.size(); ++i) {
        auto *region = regions[i];
        region->allocate();
        for (size_t j = 0; j < i; ++j) {
            auto *prior = regions[j];
            need(region->base() + region->initial.size() <= prior->base() ||
                 prior->base() + prior->initial.size() <= region->base(), "device allocation overlap");
        }
        region->upload();
    }
    sdk(xpu_wait(nullptr));
    image.verify(true);

    phase = "admitted CL image";
    XPUFunc function = nullptr;
    sdk(xpu_create_cl_func(&function, image.ptr(), image.bytes(), 0, 6, 0, "k2rt_isa8_absmax_broadcast", true));
    need(function, "function registration");
    const uint64_t a = x.ptr(), b = y.ptr();
    phase = "launch and completion";
    const uint64_t start = clock_now();
    sdk(xpu_launch_config(4, 16, stream));
    sdk(xpu_launch_argument_set(&a, 8, 0));
    sdk(xpu_launch_argument_set(&b, 8, 8));
    sdk(xpu_launch_argument_set(&rows, 4, 16));
    sdk(xpu_launch_argument_set(&columns, 4, 20));
    sdk(xpu_launch_async(function));
    const uint64_t submitted = clock_now();
    sdk(xpu_wait(stream));
    const uint64_t complete = clock_now();

    phase = "readback and retirement";
    const auto actual = y.verify(false);
    x.verify(true);
    image.verify(true);
    std::ofstream out("y.bin", std::ios::binary);
    out.write(reinterpret_cast<const char *>(actual.data()), actual.size());
    out.close();
    need(bool(out), "witness archive");
    for (auto it = regions.rbegin(); it != regions.rend(); ++it) sdk(xpu_free((*it)->raw));
    sdk(xpu_stream_destroy(stream));
    std::printf("{\"event\":\"isa8_typed_pass\",\"pd\":%u,\"rows\":%u,\"k\":%u,"
                "\"submit_ns\":%llu,\"submit_wait_ns\":%llu,\"witness_bytes\":%zu}\n", pd, rows, columns,
                static_cast<unsigned long long>(submitted - start),
                static_cast<unsigned long long>(complete - start), actual.size());
}
}

int main(int argc, char **argv) try {
    need(argc == 7, "expected PD ROWS K XRE BIN INPUT");
    const unsigned pd = number(argv[1]), rows = number(argv[2]), columns = number(argv[3]);
    need(pd < 2 && rows && rows <= 4 && columns && columns % 64 == 0, "invalid typed geometry");
    run(pd, rows, columns, argv[4], argv[5], argv[6]);
    return 0;
} catch (const std::exception &error) {
    std::fprintf(stderr, "isa8 typed stage=%s error=%s\n", phase, error.what());
    return 1;
}
