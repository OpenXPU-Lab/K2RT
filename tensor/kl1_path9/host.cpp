#include <xpu/runtime.h>

#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
constexpr size_t guard_bytes = 128;
constexpr unsigned parameters = 12;

[[noreturn]] void fail(const char *stage, int rc = 1) {
    std::fprintf(stderr, "raw9 failure stage=%s status=%d\n", stage, rc);
    std::fflush(nullptr);
    // The window owns retirement if the wait or submission status is uncertain.
    std::_Exit(1);
}

void need(bool ok, const char *stage) { if (!ok) fail(stage); }
void api(int rc, const char *stage) { if (rc) fail(stage, rc); }

unsigned number(const char *text) {
    unsigned value = 0;
    const char *end = text + std::strlen(text);
    const auto result = std::from_chars(text, end, value);
    need(result.ec == std::errc() && result.ptr == end, "unsigned geometry");
    return value;
}

struct Shape {
    unsigned clusters, m, k, slots, repeats, mode, reload, launches;
    unsigned columns() const { return mode == 0 ? 16 : 32; }
    size_t a_bytes() const { return size_t{32} * k * (mode == 0 ? 2 : 1) / (mode == 19 ? 2 : 1); }
    size_t w_tile_bytes() const { return size_t(columns()) * k * (mode == 0 ? 2 : 1) / (mode >= 18 ? 2 : 1); }
    size_t w_bytes() const { return w_tile_bytes() * clusters * slots; }
    size_t y_bytes() const { return size_t(m) * columns() * slots * clusters * sizeof(float); }
    void check() const {
        need((clusters == 1 || clusters == 4) && m >= 1 && m <= 32 && k >= 32 && k <= 1024 && k % 32 == 0 &&
             slots >= 1 && slots <= 8 && repeats >= 1 && repeats <= 4096 && (mode == 0 || mode == 16 || mode == 18 || mode == 19) &&
             reload <= 3 && launches >= 1 && launches <= 32 && slots * w_tile_bytes() <= 65536 &&
             size_t(slots) * m * columns() * sizeof(float) <= 32768, "invalid raw9 geometry");
    }
};

std::vector<uint8_t> load(const char *file, size_t expected) {
    auto *in = std::fopen(file, "rb");
    need(in && !std::fseek(in, 0, SEEK_END), "input open");
    const auto count = std::ftell(in);
    need(count > 0 && (expected ? size_t(count) == expected : count <= 16384) &&
         !std::fseek(in, 0, SEEK_SET), "input extent");
    std::vector<uint8_t> result(static_cast<size_t>(count));
    need(std::fread(result.data(), result.size(), 1, in) == 1 && std::fgetc(in) == EOF &&
         !std::ferror(in) && !std::fclose(in), "input read");
    return result;
}

struct Region {
    explicit Region(const std::vector<uint8_t> &contents, unsigned key)
        : original(contents.size() + 2 * guard_bytes) {
        for (size_t i = 0; i < original.size(); ++i) original[i] = (key * 71 + i * 149 + (i >> 8)) & 255;
        std::memcpy(payload(), contents.data(), contents.size());
    }
    std::vector<uint8_t> original;
    void *device = nullptr;
    uintptr_t base() const { return reinterpret_cast<uintptr_t>(device); }
    uint64_t address() const { return base() + guard_bytes; }
    uint8_t *payload() { return original.data() + guard_bytes; }
    size_t bytes() const { return original.size() - guard_bytes * 2; }
    void allocate() {
        api(xpu_malloc(&device, original.size(), XPU_MEM_MAIN), "allocation");
        need(base() && base() % 64 == 0 && base() <= UINTPTR_MAX - original.size() &&
             base() >> 32 == (base() + original.size() - 1) >> 32, "device aperture");
    }
    void upload() const {
        api(xpu_memcpy(device, original.data(), original.size(), XPU_HOST_TO_DEVICE), "upload");
        api(xpu_wait(nullptr), "upload wait");
    }
    std::vector<uint8_t> readback(bool immutable) const {
        std::vector<uint8_t> got(original.size());
        api(xpu_memcpy(got.data(), device, got.size(), XPU_DEVICE_TO_HOST), "readback");
        api(xpu_wait(nullptr), "readback wait");
        need(!std::memcmp(got.data(), original.data(), guard_bytes) &&
             !std::memcmp(got.data() + guard_bytes + bytes(), original.data() + guard_bytes + bytes(), guard_bytes),
             "device guards");
        if (immutable) need(got == original, "immutable input or image");
        return {got.begin() + guard_bytes, got.end() - guard_bytes};
    }
};

uint64_t now() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

void bind(unsigned pd, XPUStream &stream) {
    int count = 0, current = -1;
    uint64_t pci = 0, chip = 0;
    api(xpu_device_count(&count), "device count");
    api(xpu_set_device(pd), "select PD");
    api(xpu_current_device(&current), "current PD");
    api(xpu_device_get_attr(&pci, XPUATTR_PCI_ADDRESS, pd), "PCI");
    api(xpu_device_get_attr(&chip, XPUATTR_MODEL, pd), "chip model");
    need(count == 2 && current == static_cast<int>(pd) && pci == 0x100 && chip == 0, "K200 identity");
    api(xpu_stream_create(&stream), "stream create");
    need(stream, "explicit stream");
}

void submit(XPUFunc function, XPUStream stream, const std::array<uint64_t, 3> &buffers, Shape shape) {
    api(xpu_launch_config(shape.clusters, 1, stream), "SDNN launch geometry");
    size_t offset = 0;
    for (const auto &pointer : buffers) {
        api(xpu_launch_argument_set(&pointer, sizeof(pointer), offset), "pointer argument");
        offset += sizeof(pointer);
    }
    for (const uint32_t scalar : {shape.m, shape.k, shape.slots, shape.repeats, shape.mode, shape.reload}) {
        api(xpu_launch_argument_set(&scalar, sizeof(scalar), offset), "scalar argument");
        offset += sizeof(scalar);
    }
    api(xpu_launch_async(function), "submit");
}

void run_arm(const char *arm, unsigned iterations, XPUFunc function, XPUStream stream,
             const std::array<uint64_t, 3> &buffers, Shape shape, Region &y, const std::vector<uint8_t> &gold) {
    const auto before = now();
    for (unsigned i = 0; i < iterations; ++i) submit(function, stream, buffers, shape);
    const auto submitted = now();
    api(xpu_wait(stream), "explicit stream wait");
    const auto complete = now();
    const auto actual = y.readback(false);
    auto *out = std::fopen("y.bin", "wb");
    need(out && std::fwrite(actual.data(), actual.size(), 1, out) == 1 && !std::fclose(out), "result artifact");
    need(actual == gold, "all FP32 words");
    const auto commands = static_cast<unsigned long long>(iterations) * shape.clusters * shape.slots * shape.repeats;
    const auto macs = commands * shape.m * shape.columns() * shape.k;
    const auto ingress = static_cast<unsigned long long>(iterations) * shape.clusters *
        (shape.a_bytes()*(shape.reload==3?shape.repeats:1)+shape.slots*shape.w_tile_bytes()*(shape.reload>=2?shape.repeats:1));
    std::printf("{\"event\":\"raw9_arm\",\"arm\":\"%s\",\"iterations\":%u,\"commands\":%llu,\"macs\":%llu,"
                "\"gm_ingress_bytes\":%llu,\"gm_egress_bytes\":%zu,\"submit_ns\":%llu,\"wait_ns\":%llu,\"wall_ns\":%llu}\n",
                arm, iterations, commands, macs, ingress, iterations * shape.y_bytes(),
                static_cast<unsigned long long>(submitted - before), static_cast<unsigned long long>(complete - submitted),
                static_cast<unsigned long long>(complete - before));
}
}

int main(int argc, char **argv) {
    need(argc == 14, "argument count");
    const unsigned pd = number(argv[1]);
    need(pd < 2, "invalid raw9 geometry");
    const Shape shape{number(argv[6]), number(argv[7]), number(argv[8]), number(argv[9]),
                      number(argv[10]), number(argv[11]), number(argv[12]), number(argv[13])};
    shape.check();
    auto code = load(argv[2], 0);
    need(code.size() % sizeof(uint32_t) == 0 && code.size() <= 16384, "image extent");
    const size_t raw_code_bytes = code.size();
    code.resize((code.size() + 63) & ~size_t{63}, 0);
    const auto gold = load(argv[5], shape.y_bytes());
    Region program(code, 1), x(load(argv[3], shape.a_bytes()), 2), w(load(argv[4], shape.w_bytes()), 3), y(gold, 4);
    for (size_t i = 0; i < gold.size(); ++i) y.payload()[i] ^= 0xff;
    const std::array<Region *, 4> regions{&program, &x, &w, &y};
    XPUStream stream = nullptr;
    bind(pd, stream);
    for (size_t i = 0; i < regions.size(); ++i) {
        auto &region = *regions[i];
        region.allocate();
        for (size_t j = 0; j < i; ++j) {
            const auto &prior = *regions[j];
            need(region.base() + region.original.size() <= prior.base() || prior.base() + prior.original.size() <= region.base(),
                 "distinct device ranges");
        }
        region.upload();
    }
    program.readback(true);
    XPUFunc function = nullptr;
    api(xpu_create_sd_func(&function, program.address(), program.bytes(), 0, parameters, 0, "k2rt_raw9", true), "register SDNN");
    need(function, "registered SDNN");
    const std::array<uint64_t, 3> pointers{x.address(), w.address(), y.address()};
    run_arm("validation", 1, function, stream, pointers, shape, y, gold);
    if (shape.launches > 1) {
        for (size_t i = 0; i < gold.size(); ++i) y.payload()[i] = gold[i] ^ 0x55;
        y.upload();
        run_arm("many", shape.launches, function, stream, pointers, shape, y, gold);
    }
    for (auto *immutable : {&program, &x, &w}) immutable->readback(true);
    api(xpu_stream_destroy(stream), "stream destroy");
    for (auto it = regions.rbegin(); it != regions.rend(); ++it) api(xpu_free((*it)->device), "free");
    const unsigned launches = shape.launches == 1 ? 1 : 1 + shape.launches;
    std::printf("{\"event\":\"raw9_pass\",\"pd\":%u,\"mode\":%u,\"reload\":%u,\"clusters\":%u,\"m\":%u,\"k\":%u,"
                "\"slots\":%u,\"repeats\":%u,\"launches\":%u,\"image_bytes\":%zu,\"image_padded\":%zu,\"y_bytes\":%zu}\n",
                pd, shape.mode, shape.reload, shape.clusters, shape.m, shape.k, shape.slots, shape.repeats,
                launches, raw_code_bytes, code.size(), gold.size());
}
