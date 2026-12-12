#include "reference.hpp"
#include <xpu/runtime.h>

#include <charconv>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace merge_reference;
constexpr size_t guard_bytes = 64;
constexpr uint8_t poison = 0xa5;

void require(bool ok, const char *reason) {
    if (!ok) throw std::runtime_error(reason);
}

void sdk(int status) {
    if (status) throw std::runtime_error("XRE status " + std::to_string(status));
}

void upload(void *to, const void *from, size_t bytes) {
    sdk(xpu_memcpy(to, from, bytes, XPU_HOST_TO_DEVICE));
    sdk(xpu_wait(nullptr));
}

void download(void *to, const void *from, size_t bytes) {
    sdk(xpu_memcpy(to, from, bytes, XPU_DEVICE_TO_HOST));
    sdk(xpu_wait(nullptr));
}

struct Region {
    size_t bytes;
    void *base = nullptr;

    uintptr_t address() const { return reinterpret_cast<uintptr_t>(base); }
    size_t total() const { return bytes + 2 * guard_bytes; }
    void *at(size_t offset = 0) const {
        return reinterpret_cast<void *>(address() + guard_bytes + offset);
    }
    void allocate() {
        sdk(xpu_malloc(&base, total(), XPU_MEM_MAIN));
        const auto first = address();
        require(first && first % 64 == 0 && first <= UINTPTR_MAX - total() &&
                (first >> 32) == ((first + total() - 1) >> 32), "device region aperture");
        std::array<uint8_t, guard_bytes> guard;
        guard.fill(poison);
        upload(base, guard.data(), guard.size());
        upload(at(bytes), guard.data(), guard.size());
    }
    void guard() const {
        std::array<uint8_t, guard_bytes> before{}, after{};
        download(before.data(), base, before.size());
        download(after.data(), at(bytes), after.size());
        for (size_t i = 0; i < before.size(); ++i)
            require(before[i] == poison && after[i] == poison, "modified device guard");
    }
    void equal(const void *expected) const {
        std::vector<uint8_t> actual(bytes);
        download(actual.data(), at(), bytes);
        require(std::memcmp(actual.data(), expected, bytes) == 0, "component readback differs");
    }
};

unsigned number(const char *raw) {
    const auto last = raw + std::strlen(raw);
    unsigned value = 0;
    const auto result = std::from_chars(raw, last, value);
    require(result.ptr == last && result.ec == std::errc{}, "unsigned argument");
    return value;
}

std::vector<uint8_t> image(const char *path, size_t length) {
    require(length && length <= 8192 && length % 4 == 0, "admitted image length");
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    require(file && size_t(file.tellg()) == length, "image file size");
    std::vector<uint8_t> binary((length + 63) & ~size_t(63));
    file.seekg(0);
    require(bool(file.read(reinterpret_cast<char *>(binary.data()), length)), "image file read");
    return binary;
}

void run(unsigned pd, Shape shape, const std::vector<uint8_t> &binary) {
    Fixture f(shape);
    Region code{binary.size()}, p{f.raw.bytes()}, as{f.as.bytes()}, ws{f.ws.bytes()}, out{f.output.bytes()};
    std::array<Region *, 5> regions{&code, &p, &as, &ws, &out};
    int devices = 0, current = -1;
    uint64_t pci = 0, model = 0;
    sdk(xpu_device_count(&devices));
    sdk(xpu_set_device(pd));
    sdk(xpu_current_device(&current));
    sdk(xpu_device_get_attr(&pci, XPUATTR_PCI_ADDRESS, pd));
    sdk(xpu_device_get_attr(&model, XPUATTR_MODEL, pd));
    require(devices == 2 && current == int(pd) && pci == 0x100 && model == 0, "KL1 identity");
    XPUStream stream = nullptr;
    sdk(xpu_stream_create(&stream));
    require(stream, "explicit stream");
    for (size_t i = 0; i < regions.size(); ++i) {
        auto *r = regions[i];
        r->allocate();
        for (size_t j = 0; j < i; ++j) {
            const auto *prior = regions[j];
            require(r->address() + r->total() <= prior->address() ||
                    prior->address() + prior->total() <= r->address(), "overlapping device buffers");
        }
    }
    upload(code.at(), binary.data(), code.bytes);
    code.equal(binary.data());
    upload(p.at(), f.raw.get(), p.bytes);
    upload(as.at(), f.as.get(), as.bytes);
    upload(ws.at(), f.ws.get(), ws.bytes);
    const std::vector<uint8_t> sentinel(out.bytes, poison);
    upload(out.at(), sentinel.data(), out.bytes);

    XPUFunc function = nullptr;
    sdk(xpu_create_cl_func(&function, reinterpret_cast<uintptr_t>(code.at()), code.bytes, 0,
                           abi_words, 0, "k2rt_merge_sum", true));
    require(function, "merge function registration");
    sdk(xpu_launch_config(4, 16, stream));
    const size_t scale = shape.planes * scale_words * sizeof(float);
    const std::array<void *, 8> views{p.at(), as.at(), ws.at(), ws.at(scale), ws.at(2 * scale),
                                    out.at(), out.at(4 * shape.output_offset(1)), out.at(4 * shape.output_offset(2))};
    unsigned offset = 0;
    for (const auto *view : views) {
        const uint64_t value = reinterpret_cast<uintptr_t>(view);
        sdk(xpu_launch_argument_set(&value, sizeof(value), offset));
        offset += sizeof(value);
    }
    for (uint32_t value : {shape.rows, shape.planes, shape.terms, shape.widths[0], shape.widths[1], shape.widths[2]}) {
        sdk(xpu_launch_argument_set(&value, sizeof(value), offset));
        offset += sizeof(value);
    }
    sdk(xpu_launch_async(function));
    sdk(xpu_wait(stream));

    out.equal(f.output.get());
    p.equal(f.raw.get());
    as.equal(f.as.get());
    ws.equal(f.ws.get());
    code.equal(binary.data());
    for (const auto *r : regions) r->guard();
    for (const auto *r : {&out, &ws, &as, &p}) sdk(xpu_free(r->base));
    // Leave registered code and its original stream available through process exit.
    std::printf("{\"event\":\"merge_pass\",\"pd\":%u,\"rows\":%u,\"planes\":%u,\"terms\":%u,"
                "\"widths\":[%u,%u,%u],\"exact_words\":%zu}\n", pd, shape.rows, shape.planes, shape.terms,
                shape.widths[0], shape.widths[1], shape.widths[2], f.output.count);
}
}

int main(int argc, char **argv) {
    try {
        require(argc == 10, "merge check expects PD rows planes terms N0 N1 N2 image length");
        const unsigned pd = number(argv[1]);
        const Shape shape{number(argv[2]), number(argv[3]), number(argv[4]),
                          {number(argv[5]), number(argv[6]), number(argv[7])}};
        require(pd <= 1 && shape.valid() &&
                size_t(shape.raw_words() + shape.rows * shape.columns()) * 4 < (31u << 20), "merge shape and modes");
        run(pd, shape, image(argv[8], number(argv[9])));
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
