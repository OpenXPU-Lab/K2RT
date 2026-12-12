#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef BENCH04_DEVICE
#include <xpu/runtime.h>
#include <dlfcn.h>
#include <time.h>
#include <unistd.h>
#endif

namespace {
constexpr size_t guard = 4096;
constexpr uint8_t sentinel = 0xA5;
constexpr unsigned cols = 4096;
constexpr uint64_t aperture = UINT64_C(1) << 32;
const char *stage = "parse";

void require(bool result, const char *reason) {
    if (!result) throw std::runtime_error(reason);
}

bool fits(uint64_t address, uint64_t bytes) {
    return address && bytes && address <= UINT64_MAX - bytes &&
           (address >> 32) == ((address + bytes - 1) >> 32);
}

uint32_t mix(uint32_t i) {
    uint32_t x = i + 0x9e3779b9u;
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}

float row_sum(float *input, unsigned row) {
    unsigned sum = 0;
    for (unsigned col = 0; col < cols; ++col) {
        const unsigned value = (mix(row * cols + col) & 127) + 1;
        input[col] = static_cast<float>(value);
        sum += value;
    }
    return static_cast<float>(sum);
}

#ifdef BENCH04_DEVICE
struct Image {
    const char *file;
    const char *entry;
    unsigned bytes, words;
};
constexpr Image cyclic{"hbm-cyclic.bin", "k2rt_v02_hbm_cyclic", 984, 5};
constexpr Image contig{"hbm-contig.bin", "k2rt_v02_hbm_contig", 992, 5};
constexpr Image chain{"hbm-chain.bin", "k2rt_v02_hbm_chain", 876, 5};
constexpr Image gemv1{"gemv-s1.bin", "k2rt_hbm_gemv_s1", 1216, 6};
constexpr Image gemv2{"gemv-s2.bin", "k2rt_hbm_gemv_s2", 1224, 6};
#endif

struct Fixture {
    const unsigned rows;
    const bool gemv;
    std::vector<uint8_t> w, x, expected;

    Fixture(unsigned count, bool vector_case)
        : rows(count), gemv(vector_case),
          w(2 * guard + size_t(rows) * cols * (gemv ? 1 : 4), sentinel),
          x(gemv ? 2 * guard + cols : 0, sentinel),
          expected(2 * guard + size_t(rows) * sizeof(uint32_t), sentinel) {
        if (gemv) {
            for (unsigned c = 0; c < cols; ++c) x[guard + c] = mix(c ^ 0x52dce729u) >> 24;
            for (unsigned r = 0; r < rows; ++r) {
                int64_t sum = 0;
                for (unsigned c = 0; c < cols; ++c) {
                    const auto p = r * cols + c;
                    w[guard + p] = mix(p ^ 0x38495ab5u) >> 24;
                    const int weight = w[guard + p] < 128 ? w[guard + p] : w[guard + p] - 256;
                    const int act = x[guard + c] < 128 ? x[guard + c] : x[guard + c] - 256;
                    sum += weight * act;
                }
                const auto output = static_cast<int32_t>(sum);
                std::memcpy(expected.data() + guard + r * 4, &output, sizeof output);
            }
        } else {
            std::array<float, cols> row{};
            for (unsigned r = 0; r < rows; ++r) {
                const float output = row_sum(row.data(), r);
                std::memcpy(w.data() + guard + size_t(r) * sizeof row, row.data(), sizeof row);
                std::memcpy(expected.data() + guard + r * 4, &output, sizeof output);
            }
        }
    }
};

bool selftest() {
    std::array<float, cols> row{};
    return !fits(0, 1) && !fits(aperture - 4096, 8192) && fits(aperture - 4096, 4096) &&
           !fits(UINT64_MAX, 1) && !fits(aperture, 0) && fits(aperture, 8192) &&
           row_sum(row.data(), 0) == 265556.0f && row[0] == 83.0f;
}

#ifdef BENCH04_DEVICE
static_assert(sizeof(void *) == 8 && sizeof(float) == 4);
static_assert(XPUATTR_PCI_ADDRESS == 0 && XPUATTR_MODEL == 4 && XPU_MEM_MAIN == 0 &&
              XPU_HOST_TO_DEVICE == 1 && XPU_DEVICE_TO_HOST == 0, "expected reviewed XRE constants");
uint64_t h2d = 0, d2h = 0, copy_waits = 0;

void sdk(int ret) {
    if (ret) throw std::runtime_error("XRE status " + std::to_string(ret));
}

uint64_t now() {
    timespec t{};
    require(clock_gettime(CLOCK_MONOTONIC, &t) == 0, "clock_gettime");
    return uint64_t(t.tv_sec) * UINT64_C(1000000000) + t.tv_nsec;
}

struct Region {
    uint64_t base = 0, address = 0;
    size_t owned = 0;

    void allocate(size_t bytes, size_t alignment) {
        require(bytes >= 2 * guard && alignment && !(alignment & (alignment - 1)), "region shape");
        owned = bytes + alignment - 1;
        void *raw = nullptr;
        sdk(xpu_malloc(&raw, owned, XPU_MEM_MAIN));
        base = reinterpret_cast<uintptr_t>(raw);
        require(fits(base, owned), "entire allocation must fit one 4 GiB aperture");
        address = ((base + guard + alignment - 1) & ~(alignment - 1)) - guard;
        require(address >= base && address - base <= owned - bytes &&
                (address + guard) % alignment == 0, "guarded alignment");
        std::printf("{\"event\":\"allocate\",\"base\":%llu,\"bytes\":%zu,\"payload\":%llu,\"payload_bytes\":%zu}\n",
                    (unsigned long long)base, owned, (unsigned long long)(address + guard), bytes - 2 * guard);
    }

    void upload(const std::vector<uint8_t> &contents) const {
        sdk(xpu_memcpy(reinterpret_cast<void *>(address), contents.data(), contents.size(), XPU_HOST_TO_DEVICE));
        h2d += contents.size();
        sdk(xpu_wait(nullptr));
        ++copy_waits;
    }

    std::vector<uint8_t> download(size_t bytes) const {
        std::vector<uint8_t> contents(bytes);
        sdk(xpu_memcpy(contents.data(), reinterpret_cast<void *>(address), bytes, XPU_DEVICE_TO_HOST));
        d2h += bytes;
        sdk(xpu_wait(nullptr));
        ++copy_waits;
        return contents;
    }

    void verify(const std::vector<uint8_t> &expected) const {
        std::vector<uint8_t> buf(std::min(expected.size(), size_t(1) << 20));
        for (size_t pos = 0; pos < expected.size(); pos += buf.size()) {
            const auto bytes = std::min(expected.size() - pos, buf.size());
            sdk(xpu_memcpy(buf.data(), reinterpret_cast<void *>(address + pos), bytes, XPU_DEVICE_TO_HOST));
            d2h += bytes;
            sdk(xpu_wait(nullptr));
            ++copy_waits;
            require(std::memcmp(buf.data(), expected.data() + pos, bytes) == 0, "payload or guard mismatch");
        }
    }

    void release() {
        if (base) sdk(xpu_free(reinterpret_cast<void *>(base)));
        base = 0;
    }
};

void ensure_disjoint(const std::vector<const Region *> &regions) {
    for (size_t i = 0; i < regions.size(); ++i) {
        for (size_t j = i + 1; j < regions.size(); ++j) {
            const auto &a = *regions[i], &b = *regions[j];
            require(a.base + a.owned <= b.base || b.base + b.owned <= a.base, "SDK allocations overlap");
        }
    }
}

struct Bound {
    const Image &image;
    const std::string filename;
    Region code;
    XPUFunc handle = nullptr;
    std::vector<uint8_t> payload;

    Bound(const Image &entry, const std::string &directory)
        : image(entry), filename(directory + "/" + entry.file) {
        const size_t extent = (image.bytes + 63) & ~size_t(63);
        std::ifstream bin(filename, std::ios::binary | std::ios::ate);
        require(bool(bin) && bin.tellg() == std::streamoff(image.bytes), "image length");
        payload.assign(2 * guard + extent, sentinel);
        std::fill_n(payload.data() + guard, extent, uint8_t(0));
        require(bool(bin.seekg(0).read(reinterpret_cast<char *>(payload.data() + guard), image.bytes)), "image read");
    }

    void bind() {
        code.upload(payload);
        code.verify(payload);
        sdk(xpu_create_cl_func(&handle, code.address + guard, unsigned(payload.size() - 2 * guard),
                               0, image.words, 0, image.entry, true));
        require(handle, "registration returned empty handle");
        std::printf("{\"event\":\"bound\",\"entry\":\"%s\",\"bytes\":%u,\"extent\":%zu,\"words\":%u,\"pc\":0,\"clusters\":4,\"cores\":16}\n",
                    image.entry, image.bytes, payload.size() - 2 * guard, image.words);
    }
};

std::array<uint64_t, 3> run(Bound &arm, unsigned rows, bool gemv, XPUStream stream,
                            const Region &w, const Region &x, const Region &y) {
    const uint64_t args[3] = {w.address + guard, (gemv ? x.address : y.address) + guard, y.address + guard};
    const uint32_t shape = rows;
    const auto begin = now();
    sdk(xpu_launch_config(4, 16, stream));
    sdk(xpu_launch_argument_set(&args[0], 8, 0));
    sdk(xpu_launch_argument_set(&args[1], 8, 8));
    if (gemv) sdk(xpu_launch_argument_set(&args[2], 8, 16));
    else sdk(xpu_launch_argument_set(&shape, 4, 16));
    stage = "launch";
    sdk(xpu_launch_async(arm.handle));
    const auto submit = now();
    stage = "wait";
    sdk(xpu_wait(stream));
    return {begin, submit, now()};
}

void device(int pd, unsigned rows, const std::string &mode, const std::string &dir, bool pair,
            bool inverted, bool barrier, bool audit) {
    const bool gemv = mode == "gemv";
    Fixture fixture(rows, gemv);
    Bound a(gemv ? gemv1 : cyclic, dir);
    Bound b(gemv ? gemv2 : mode == "layout" ? contig : chain, dir);
    std::array<Bound *, 2> order{&a, &b};
    if (inverted) std::swap(order[0], order[1]);
    stage = "device identity";
    int count = -1, current = -1;
    uint64_t pci = 0, model = 0;
    sdk(xpu_device_count(&count));
    require(count == 2, "expected exactly two PDs");
    sdk(xpu_set_device(pd));
    sdk(xpu_current_device(&current));
    sdk(xpu_device_get_attr(&pci, XPUATTR_PCI_ADDRESS, pd));
    sdk(xpu_device_get_attr(&model, XPUATTR_MODEL, pd));
    require(current == pd && pci == 0x100 && model == 0, "expected K200 at 0000:01:00.0");
    std::printf("{\"event\":\"identity\",\"pd\":%d,\"devices\":%d,\"pci\":%llu,\"model\":%llu}\n",
                pd, count, (unsigned long long)pci, (unsigned long long)model);
    stage = "allocate";
    XPUStream stream = nullptr;
    sdk(xpu_stream_create(&stream));
    require(stream, "expected explicit stream");
    Region w, x;
    const unsigned arms = audit ? 0 : pair ? 2 : 1;
    const unsigned rounds = pair ? 6 : 1;
    std::vector<Region> outputs(rounds);
    std::vector<const Region *> regions;
    w.allocate(fixture.w.size(), gemv ? 4096 : 8192);
    regions.push_back(&w);
    if (gemv) { x.allocate(fixture.x.size(), 4096); regions.push_back(&x); }
    for (auto &out : outputs) { out.allocate(fixture.expected.size(), 64); regions.push_back(&out); }
    for (unsigned i = 0; i < arms; ++i) {
        auto &img = *order[i];
        img.code.allocate(img.payload.size(), 64);
        regions.push_back(&img.code);
    }
    ensure_disjoint(regions);
    stage = "upload and validate inputs";
    w.upload(fixture.w);
    w.verify(fixture.w);
    if (gemv) { x.upload(fixture.x); x.verify(fixture.x); }
    const std::vector<uint8_t> poison(fixture.expected.size(), sentinel);
    if (audit) {
        stage = "audit output round trip";
        outputs.front().upload(poison);
        outputs.front().verify(poison);
    }
    for (unsigned i = 0; i < arms; ++i) {
        auto &arm = *order[i];
        stage = "bind and verify image";
        arm.bind();
        stage = "output poison";
        for (const auto &out : outputs) out.upload(poison);
        if (barrier) {
            std::puts("READY");
            require(std::getchar() == 'G', "missing common release");
        }
        std::array<std::array<uint64_t, 3>, 6> times{};
        const auto block = now();
        for (unsigned r = 0; r < rounds; ++r) {
            stage = "launch configuration";
            times[r] = run(arm, rows, gemv, stream, w, x, outputs[r]);
        }
        const auto end = now();
        if (barrier) std::puts("DONE");
        for (unsigned r = 0; r < rounds; ++r) {
            const auto &t = times[r];
            std::printf("{\"event\":\"sample\",\"entry\":\"%s\",\"round\":%u,\"start_ns\":%llu,\"submitted_ns\":%llu,\"completed_wait_ns\":%llu,\"gm_read_B\":%zu,\"unique_input_B\":%zu,\"gm_write_B\":%u}\n",
                        arm.image.entry, r, (unsigned long long)t[0], (unsigned long long)t[1],
                        (unsigned long long)t[2], size_t(rows) * cols * (gemv ? 1 : 4) + (gemv ? 16 * cols : 0),
                        size_t(rows) * cols * (gemv ? 1 : 4) + (gemv ? cols : 0), rows * 4);
        }
        stage = "validate full outputs and guards";
        for (unsigned r = 0; r < rounds; ++r) {
            const auto actual = outputs[r].download(fixture.expected.size());
            const auto filename = std::string(arm.image.entry) + "-" + std::to_string(r) + ".bin";
            std::ofstream raw(filename, std::ios::binary | std::ios::out);
            require(bool(raw.write(reinterpret_cast<const char *>(actual.data()), actual.size())), "output evidence write");
            raw.close();
            require(bool(raw) && actual == fixture.expected, "output or guard mismatch");
        }
        stage = "validate immutable ranges and guards";
        w.verify(fixture.w);
        if (gemv) x.verify(fixture.x);
        arm.code.verify(arm.payload);
        std::printf("{\"event\":\"validated\",\"entry\":\"%s\",\"block_begin_ns\":%llu,\"block_end_ns\":%llu,\"rounds\":%u,\"output_words\":%u}\n",
                    arm.image.entry, (unsigned long long)block, (unsigned long long)end, rounds, rows * rounds);
    }
    stage = "cleanup";
    for (auto &out : outputs) out.release();
    x.release();
    w.release();
    sdk(xpu_stream_destroy(stream));
    // No matching retirement primitive exists for XPUFunc in this SDK.
    // Code backing remains owned by this dedicated child until process exit.
    std::printf("{\"event\":\"exit\",\"launches\":%u,\"stream_waits\":%u,\"copy_waits\":%llu,\"h2d_B\":%llu,\"d2h_B\":%llu,\"code_lifetime\":\"process\"}\n",
                arms * rounds, arms * rounds, (unsigned long long)copy_waits, (unsigned long long)h2d, (unsigned long long)d2h);
}
#endif
}  // namespace

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    try {
        require(selftest(), "local extent or reference selftest");
        if (argc == 3 && !std::strcmp(argv[1], "fixture")) {
            const std::string input = argv[2];
            const unsigned rows = input == "64" ? 4096 : input == "256" || input == "gemv" ? 16384 : input == "512" ? 32768 : 0;
            require(rows, "unsupported fixture");
            const Fixture fixture(rows, input == "gemv");
            std::ofstream golden("expected.bin", std::ios::binary | std::ios::out);
            require(bool(golden.write(reinterpret_cast<const char *>(fixture.expected.data()), fixture.expected.size())), "oracle write");
            golden.close();
            require(bool(golden), "oracle close");
            std::printf("{\"event\":\"fixture\",\"rows\":%u,\"payload_B\":%zu,\"output_guard_B\":%zu}\n", rows, fixture.w.size() - 2 * guard, guard);
            return 0;
        }
#ifdef BENCH04_DEVICE
        require(argc == 8 && std::getenv("BENCH04_WINDOW_WRAPPED"), "run through the window wrapper");
        const std::string pd = argv[1], size = argv[2], mode = argv[3], action = argv[4], order = argv[5];
        require(pd == "0" || pd == "1", "invalid PD");
        require(mode == "layout" || mode == "chain" || mode == "gemv" || mode == "qualify", "invalid operation");
        const unsigned rows = size == "64" ? 4096 : size == "256" ? 16384 : size == "512" ? 32768 : 0;
        require(rows && (mode != "gemv" || size == "64"), "invalid shape");
        require(action == "check" || action == "audit" || (action == "pair" && mode != "qualify") ||
                (action == "barrier" && mode == "qualify"), "invalid action");
        require(order == "AB" || (order == "BA" && mode != "qualify"), "invalid order");
        Dl_info runtime{};
        const void *wait_symbol = dlsym(RTLD_DEFAULT, "xpu_wait");
        require(wait_symbol && dladdr(wait_symbol, &runtime) && runtime.dli_fname, "loaded XRE identity");
        std::array<char, 4096> loaded{};
        require(realpath(runtime.dli_fname, loaded.data()) && std::string(loaded.data()) == argv[7], "unexpected loaded XRE");
        device(pd == "0" ? 0 : 1, mode == "gemv" ? 16384 : rows, mode, argv[6], action == "pair",
               order == "BA", action == "barrier", action == "audit");
        return 0;
#else
        require(false, "offline entry is fixture SIZE|gemv");
#endif
    } catch (const std::exception &error) {
        std::fprintf(stderr, "bench04 stage=%s error=%s\n", stage, error.what());
        return 1;
    }
    return 1;
}
