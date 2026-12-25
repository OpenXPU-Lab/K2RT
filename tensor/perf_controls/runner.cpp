#include "fixture.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <utility>

#include <dlfcn.h>
#include <time.h>
#include <xpu/runtime.h>

namespace {
using namespace controls;
const char *stage = "parse";
constexpr size_t align = 64;
constexpr unsigned words = 10;
static_assert(sizeof(void *) == 8 && sizeof(float) == 4);
static_assert(XPUATTR_PCI_ADDRESS == 0 && XPUATTR_MODEL == 4 && XPU_MEM_MAIN == 0 &&
              XPU_HOST_TO_DEVICE == 1 && XPU_DEVICE_TO_HOST == 0, "reviewed XRE constants");

void sdk(int result) {
    if (result) throw std::runtime_error("XRE status " + std::to_string(result));
}

uint64_t now() {
    timespec t{};
    require(clock_gettime(CLOCK_MONOTONIC, &t) == 0, "clock_gettime");
    return uint64_t(t.tv_sec) * 1000000000u + t.tv_nsec;
}

bool fits(uint64_t addr, size_t bytes) {
    return addr && bytes && addr <= UINT64_MAX - bytes && (addr >> 32) == ((addr + bytes - 1) >> 32);
}

struct Counters {
    size_t h2d = 0, d2h = 0, waits = 0;
};

struct Region {
    uint64_t base = 0, view = 0;
    size_t bytes = 0;

    void allocate(size_t length, const std::string &name) {
        require(length && length % align == 0, "DMA region shape");
        void *memory = nullptr;
        bytes = length + align - 1;
        sdk(xpu_malloc(&memory, bytes, XPU_MEM_MAIN));
        base = reinterpret_cast<uintptr_t>(memory);
        require(fits(base, bytes), "allocation must fit one 4 GiB aperture");
        view = (base + align - 1) & ~(align - 1);
        require(view >= base && view - base <= bytes - length, "aligned device view");
        std::printf("{\"event\":\"allocation\",\"role\":\"%s\",\"base\":%llu,\"bytes\":%zu,\"view\":%llu,\"view_bytes\":%zu}\n",
                    name.c_str(), (unsigned long long)base, bytes, (unsigned long long)view, length);
    }

    void upload(const std::vector<uint8_t> &value, Counters &counts) const {
        check_range(0, value.size());
        sdk(xpu_memcpy(reinterpret_cast<void *>(view), value.data(), value.size(), XPU_HOST_TO_DEVICE));
        sdk(xpu_wait(nullptr));
        counts.h2d += value.size();
        ++counts.waits;
    }

    void download(uint8_t *dst, size_t offset, size_t length, Counters &counts) const {
        check_range(offset, length);
        sdk(xpu_memcpy(dst, reinterpret_cast<void *>(view + offset), length, XPU_DEVICE_TO_HOST));
        sdk(xpu_wait(nullptr));
        counts.d2h += length;
        ++counts.waits;
    }

    void verify(const std::vector<uint8_t> &value, Counters &counts) const {
        std::vector<uint8_t> temp(std::min(value.size(), size_t(1) << 20));
        for (size_t offset = 0; offset < value.size(); offset += temp.size()) {
            const auto length = std::min(value.size() - offset, temp.size());
            download(temp.data(), offset, length, counts);
            require(std::memcmp(temp.data(), value.data() + offset, length) == 0, "immutable device view changed");
        }
    }

    void release() {
        require(base, "release unowned view");
        sdk(xpu_free(reinterpret_cast<void *>(base)));
        base = 0;
    }

private:
    void check_range(size_t offset, size_t length) const {
        require(view >= base && offset <= bytes - (view - base) && length <= bytes - (view - base) - offset,
                "device copy out of allocation");
    }
};

struct Arm {
    std::string kind, symbol;
    Region code;
    XPUFunc function = nullptr;
    std::vector<uint8_t> payload;

    Arm(const std::string &label, const std::string &phase, const std::filesystem::path &dir) : kind(label) {
        const auto basename = kind == "full" ? phase : phase + "_" + kind;
        symbol = kind == "full" ? "k2rt_v04_q8_simd_v2_" + phase : "k2rt_ctl_" + basename;
        std::ifstream in(dir / (basename + ".bin"), std::ios::binary | std::ios::ate);
        require(bool(in) && in.tellg() > 0 && in.tellg() <= 8192, "kernel payload length");
        const size_t length = size_t(in.tellg()), extent = (length + align - 1) & ~(align - 1);
        require(length % 4 == 0, "kernel instruction alignment");
        payload.assign(2 * guard + extent, poison);
        std::fill_n(payload.data() + guard, extent, 0);
        require(bool(in.seekg(0).read(reinterpret_cast<char *>(payload.data() + guard), length)), "kernel payload read");
    }

    void bind(Counters &counts) {
        code.upload(payload, counts);
        code.verify(payload, counts);
        const unsigned extent = payload.size() - 2 * guard;
        sdk(xpu_create_cl_func(&function, code.view + guard, extent, 0, words, 0, symbol.c_str(), true));
        require(function, "null function handle");
        std::printf("{\"event\":\"bind\",\"arm\":\"%s\",\"entry\":\"%s\",\"extent\":%u,\"pc\":0,\"words\":%u}\n",
                    kind.c_str(), symbol.c_str(), extent, words);
    }
};

struct Sample {
    size_t order, arm, round;
    uint64_t start, submitted, end;
};

Sample run(unsigned order, unsigned idx, unsigned round, const Shape &s, XPUStream stream, const Arm &arm,
           const Region &w, const Region &x, const Region &y, size_t stride) {
    const uint64_t ptrs[]{w.view + guard, x.view + guard, y.view + size_t(order) * stride + guard};
    const uint32_t args[]{s.n, s.k, s.t, s.pitch()};
    const auto start = now();
    sdk(xpu_launch_config(4, 16, stream));
    for (unsigned i = 0; i < 3; ++i) sdk(xpu_launch_argument_set(&ptrs[i], 8, i * 8));
    for (unsigned i = 0; i < 4; ++i) sdk(xpu_launch_argument_set(&args[i], 4, 24 + i * 4));
    stage = "submit";
    sdk(xpu_launch_async(arm.function));
    const auto submitted = now();
    stage = "wait";
    sdk(xpu_wait(stream));
    return {order, idx, round, start, submitted, now()};
}

std::vector<unsigned> ordering(size_t arms, unsigned round) {
    std::vector<unsigned> sequence(arms);
    for (unsigned i = 0; i < sequence.size(); ++i) sequence[i] = (i + round / 2) % arms;
    if (round && round % 2 == 0) std::reverse(sequence.begin(), sequence.end());
    return sequence;
}

void emit(const Sample &m, const Arm &arm, const Shape &s, size_t weight) {
    const size_t groups = s.group_count();
    const size_t workers = arm.kind == "workers16" ? 16 : arm.kind == "workers32" ? 32 : 64;
    const size_t activation_reads = s.t == 1 && s.k <= 2048 ? std::min(groups, workers) : groups * s.t;
    const size_t mul_add_pairs = size_t(s.n) * s.k * (s.t == 1 ? 1 : (s.t + 7) / 8 * 8) / 8;
    std::printf("{\"event\":\"sample\",\"arm\":\"%s\",\"round\":%zu,\"order\":%zu,\"warmup\":%s,"
                "\"start_ns\":%llu,\"submitted_ns\":%llu,\"completed_wait_ns\":%llu,\"active_workers\":%zu,"
                "\"gm_weight_read_B\":%zu,\"gm_activation_read_B\":%zu,\"gm_output_write_B\":%zu,"
                "\"simd_mul_add_pairs\":%zu}\n", arm.kind.c_str(), m.round, m.order, m.round ? "false" : "true",
                (unsigned long long)m.start, (unsigned long long)m.submitted, (unsigned long long)m.end,
                std::min(groups, workers), weight, activation_reads * s.k * 4, size_t(s.n) * s.t * 4,
                mul_add_pairs * (arm.kind == "dup" ? 2 : 1));
}

void device(int pd, Shape shape, bool repeated, const std::string &images, unsigned rounds) {
    stage = "fixture";
    const Fixture fixture(shape, repeated);
    const std::string phase = shape.t == 1 ? "decode" : "prefill";
    const std::vector<std::string> kinds = repeated ? std::vector<std::string>{"full", "reuse", "decoded"} :
                                                    std::vector<std::string>{"full", "dup", "workers32", "workers16"};
    std::vector<Arm> arms;
    for (const auto &kind : kinds) arms.emplace_back(kind, phase, images);

    stage = "identity";
    int count = -1, current = -1;
    uint64_t pci = 0, model = 0;
    sdk(xpu_device_count(&count));
    require(count == 2, "expected two PDs");
    sdk(xpu_set_device(pd));
    sdk(xpu_current_device(&current));
    sdk(xpu_device_get_attr(&pci, XPUATTR_PCI_ADDRESS, pd));
    sdk(xpu_device_get_attr(&model, XPUATTR_MODEL, pd));
    require(current == pd && pci == 0x100 && model == 0, "expected K200 at 0000:01:00.0");
    std::printf("{\"event\":\"identity\",\"pd\":%d,\"devices\":%d,\"pci\":256,\"model\":0,"
                "\"n\":%u,\"k\":%u,\"t\":%u,\"pitch\":%u,\"fixture\":\"%s\"}\n", pd, count, shape.n,
                shape.k, shape.t, shape.pitch(), repeated ? "repeated" : "varied");

    stage = "allocate";
    XPUStream stream = nullptr;
    sdk(xpu_stream_create(&stream));
    require(stream, "explicit stream required");
    const auto stride = fixture.expected.size(), launches = arms.size() * (rounds + 1);
    Region full, reuse, decoded, x, y;
    std::vector<Region *> regions;
    auto allocate = [&](Region &r, size_t length, const std::string &name) {
        r.allocate(length, name);
        for (const auto *prior : regions) {
            require(prior->base + prior->bytes <= r.base || r.base + r.bytes <= prior->base, "overlapping allocations");
        }
        regions.push_back(&r);
    };
    allocate(full, fixture.panel.size(), "weights");
    if (repeated) {
        allocate(reuse, fixture.reuse.size(), "reuse_weights");
        allocate(decoded, fixture.decoded.size(), "decoded_weights");
    }
    allocate(x, fixture.x.size(), "activation");
    allocate(y, stride * launches, "all_guarded_outputs");
    for (auto &arm : arms) allocate(arm.code, arm.payload.size(), arm.kind + "_code");

    stage = "upload and verify";
    Counters counts;
    auto prepare = [&](const Region &r, const std::vector<uint8_t> &data) { r.upload(data, counts); r.verify(data, counts); };
    prepare(full, fixture.panel);
    if (repeated) { prepare(reuse, fixture.reuse); prepare(decoded, fixture.decoded); }
    prepare(x, fixture.x);
    prepare(y, std::vector<uint8_t>(stride * launches, poison));
    for (auto &arm : arms) arm.bind(counts);

    std::vector<Sample> samples;
    samples.reserve(launches);
    for (unsigned round = 0; round <= rounds; ++round) {
        for (const auto idx : ordering(arms.size(), round)) {
            const auto &arm = arms[idx];
            const Region &w = arm.kind == "reuse" ? reuse : arm.kind == "decoded" ? decoded : full;
            stage = "configure";
            samples.push_back(run(samples.size(), idx, round, shape, stream, arm, w, x, y, stride));
        }
    }

    stage = "verify complete output and guards";
    std::filesystem::create_directory("outputs");
    write("expected.f32", fixture.expected.data(), stride);
    std::vector<uint8_t> actual(stride);
    for (const auto &sample : samples) {
        const auto &arm = arms[sample.arm];
        emit(sample, arm, shape, fixture.encoding(arm.kind).size() - 2 * guard);
        y.download(actual.data(), sample.order * stride, stride, counts);
        write("outputs/" + std::to_string(sample.order) + "-" + arm.kind + ".f32", actual.data(), stride);
        if (actual != fixture.expected) {
            const size_t byte = std::mismatch(actual.begin(), actual.end(), fixture.expected.begin()).first - actual.begin();
            throw std::runtime_error("output/guard mismatch arm=" + arm.kind + " byte=" + std::to_string(byte));
        }
    }
    stage = "verify inputs and code after execution";
    full.verify(fixture.panel, counts);
    if (repeated) { reuse.verify(fixture.reuse, counts); decoded.verify(fixture.decoded, counts); }
    x.verify(fixture.x, counts);
    for (const auto &arm : arms) arm.code.verify(arm.payload, counts);
    stage = "release data";
    y.release(); x.release();
    if (repeated) { decoded.release(); reuse.release(); }
    full.release();
    sdk(xpu_stream_destroy(stream));
    // Registered code retains its process lifetime, as in the v0.4 component runner.
    std::printf("{\"event\":\"controls_pass\",\"launches\":%zu,\"stream_waits\":%zu,\"copy_waits\":%zu,"
                "\"h2d_B\":%zu,\"d2h_B\":%zu,\"verified_output_words\":%zu}\n", launches, launches,
                counts.waits, counts.h2d, counts.d2h, size_t(shape.n) * shape.t * launches);
}
}  // namespace

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    try {
        require(argc == 10 && std::getenv("K2RT_CONTROLS_WINDOW"), "window wrapper required");
        const std::string mode = argv[2], pd = argv[1];
        require(pd == "0" || pd == "1", "physical dispatch domain");
        require(mode == "repeated" || mode == "varied", "fixture kind");
        const Shape shape{unsigned(std::stoul(argv[3])), unsigned(std::stoul(argv[4])), unsigned(std::stoul(argv[5]))};
        const auto rounds = std::stoul(argv[6]);
        const bool qualify = shape.n == 1024 && shape.k == 256 && (shape.t == 1 || shape.t == 8);
        const bool narrow = shape.n == 256 && shape.k == 2048 && (shape.t == 1 || shape.t == 28);
        const bool square = shape.n == 2048 && shape.k == 2048 && (shape.t == 1 || shape.t == 28);
        const bool wide_k = shape.n == 2048 && shape.k == 6144 && (shape.t == 1 || shape.t == 16);
        require((qualify && rounds == 0) || ((narrow || square || wide_k) && rounds == (mode == "repeated" ? 6 : 8)),
                "shape and round allowlist");
        Dl_info runtime{};
        const void *symbol = dlsym(RTLD_DEFAULT, "xpu_wait");
        require(symbol && dladdr(symbol, &runtime) && runtime.dli_fname, "loaded XRE identity");
        require(std::filesystem::canonical(runtime.dli_fname) == argv[8], "loaded XRE path");
        require(std::filesystem::current_path() == argv[9], "controlled working directory");
        device(pd == "0" ? 0 : 1, shape, mode == "repeated", argv[7], unsigned(rounds));
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "controls05 stage=%s error=%s\n", stage, e.what());
        return 1;
    }
}
