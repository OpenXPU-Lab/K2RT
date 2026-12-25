#include <xpu/runtime.h>

#include <array>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <sys/file.h>
#include <sys/stat.h>
#include <time.h>
#include <utility>
#include <vector>

extern "C" unsigned char *SHA256(const unsigned char *, size_t, unsigned char *);

namespace {
constexpr unsigned guard = 256;
constexpr std::array<std::string_view, 6> names{"copy", "fdep", "fpar", "xdep", "xpar", "mix"};
constexpr std::array<const char *, 6> symbols{"k2rt_vec9_copy", "k2rt_vec9_fdep", "k2rt_vec9_fpar",
                                              "k2rt_vec9_xdep", "k2rt_vec9_xpar", "k2rt_vec9_mix"};
constexpr unsigned limit_rounds = 32768, limit_work = 1048576;
static_assert(sizeof(uintptr_t) == 8 && sizeof(float) == sizeof(uint32_t));

[[noreturn]] void fail(const char *stage, int status = -1) {
    std::fprintf(stderr, "vector9 failure stage=%s status=%d\n", stage, status);
    std::fflush(nullptr);
    std::_Exit(1);
}

void require(bool condition, const char *stage) { if (!condition) fail(stage); }
void sdk(int status, const char *stage) { if (status) fail(stage, status); }

unsigned number(const char *text) {
    unsigned value = 0;
    const auto *end = text + std::strlen(text);
    auto result = std::from_chars(text, end, value);
    require(result.ec == std::errc{} && result.ptr == end, "unsigned argument");
    return value;
}

size_t mode(std::string_view name) {
    for (size_t i = 0; i < names.size(); ++i) if (names[i] == name) return i;
    fail("known vector9 mode");
}

uint64_t now() {
    timespec t{};
    require(!clock_gettime(CLOCK_MONOTONIC, &t), "monotonic clock");
    return uint64_t(t.tv_sec)*1000000000 + uint64_t(t.tv_nsec);
}

unsigned long long show(uint64_t value) { return static_cast<unsigned long long>(value); }

void verify_locks(unsigned first, unsigned second) {
    require(first >= 3 && second >= 3 && first != second && first < 65536 && second < 65536,
            "inherited locks");
    const char *paths[] = {std::getenv("K2RT_HARDWARE_LOCK_1"), std::getenv("K2RT_HARDWARE_LOCK_2")};
    const unsigned fds[] = {first, second};
    for (unsigned i = 0; i < 2; ++i) {
        std::array<char, 4096> file{};
        int len = paths[0] && paths[1] && *paths[0] == '/' && *paths[1] == '/' && std::strcmp(paths[0], paths[1]) ? std::snprintf(file.data(), file.size(), "%s", paths[i]) : -1;
        struct stat shared{}, held{};
        require(len > 0 && size_t(len) < file.size() && !stat(file.data(), &shared) && !fstat(fds[i], &held) &&
                S_ISREG(held.st_mode) && held.st_ino == shared.st_ino && held.st_dev == shared.st_dev &&
                !flock(fds[i], LOCK_EX | LOCK_NB), "shared lock file identity");
    }
}

struct Geometry {
    size_t mode;
    unsigned clusters, cores, tiles, rounds, loops, seed;
    unsigned workers() const { return clusters*cores; }
    bool copy() const { return mode == 0; }
    bool logical() const { return mode == 3 || mode == 4; }
    bool dependent() const { return mode == 1 || mode == 3; }
    size_t words() const { return copy() ? 1024 : 64; }
    size_t bytes() const { return words()*tiles*4; }
    void check() const {
        const unsigned limit = copy() ? 16384 : mode == 5 ? 131072 : 8192;
        require(clusters >= 1 && clusters <= 4 && cores >= 1 && cores <= 16 && tiles >= workers() && tiles <= limit &&
                rounds && rounds <= limit_rounds && loops <= 8 && seed && seed <= 65535, "admitted topology and workload");
        if (copy() || mode == 5) require(rounds == 1, "streaming round count");
        else require(uint64_t(tiles)*rounds <= limit_work, "resident compute budget");
        if (logical()) require(rounds & 1, "odd XOR rounds distinguish the final state");
    }
};

std::array<char, 65> image_hash(const unsigned char *data, size_t size) {
    std::array<unsigned char, 32> hash{};
    std::array<char, 65> hex{};
    require(SHA256(data, size, hash.data()), "image hash calculation");
    for (unsigned i = 0; i < hash.size(); ++i) std::snprintf(hex.data() + 2*i, 3, "%02x", hash[i]);
    return hex;
}

std::vector<unsigned char> image(const char *path, std::string_view want) {
    std::FILE *file = std::fopen(path, "rb");
    require(file && !std::fseek(file, 0, SEEK_END), "read image size");
    const long len = std::ftell(file);
    require(len > 0 && len <= 65536 && !(len % 4) && !std::fseek(file, 0, SEEK_SET), "admitted KERNEL extent");
    std::vector<unsigned char> bytes(static_cast<size_t>(len));
    require(std::fread(bytes.data(), bytes.size(), 1, file) == 1 && std::fgetc(file) == EOF &&
            !std::ferror(file) && !std::fclose(file), "read admitted image");
    constexpr std::array<std::pair<size_t, std::string_view>, 2> retired{{
        {1532, "51c017b427c044081f0b71d0494a314190a533177893aaa9296bac4ac412d608"},
        {1560, "f81c091c80e0c5710beaf2c07a1932340fc63cd3665419cb6f41f0a0aebe5531"}
    }};
    for (const auto &[extent, digest] : retired) {
        require(bytes.size() < extent || digest != image_hash(bytes.data(), extent).data(), "retired DMA pipeline image");
    }
    require(want == image_hash(bytes.data(), bytes.size()).data(), "admitted image SHA-256");
    return bytes;
}

struct Transfer {
    uint64_t h2d = 0, d2h = 0, h2d_ns = 0, d2h_ns = 0;
    void move(void *to, const void *from, size_t bytes, XPUMemcpyKind kind) {
        const uint64_t start = now();
        sdk(xpu_memcpy(to, from, bytes, kind), "xpu_memcpy");
        sdk(xpu_wait(nullptr), "xpu_wait after transfer");
        const uint64_t elapsed = now() - start;
        if (kind == XPU_HOST_TO_DEVICE) { h2d += bytes; h2d_ns += elapsed; }
        else { d2h += bytes; d2h_ns += elapsed; }
    }
};

struct Region {
    std::vector<unsigned char> bytes;
    uintptr_t address = 0;
    explicit Region(size_t payload, unsigned key) : bytes(payload + 2*guard) {
        for (size_t i = 0; i < guard; ++i) {
            bytes[i] = (i*17 + key*17) & 255;
            bytes[guard + payload + i] = (i*29 + key*53) & 255;
        }
    }
    size_t payload() const { return bytes.size() - 2*guard; }
    uint64_t view() const { return address + guard; }
    void *base() const { return reinterpret_cast<void *>(address); }
    unsigned char *data() { return bytes.data() + guard; }
    void open() {
        void *allocation = nullptr;
        sdk(xpu_malloc(&allocation, bytes.size(), XPU_MEM_MAIN), "xpu_malloc");
        address = reinterpret_cast<uintptr_t>(allocation);
        require(address && !(address % 64) && address <= UINTPTR_MAX - bytes.size() &&
                (address >> 32) == ((address + bytes.size() - 1) >> 32), "device region aperture");
    }
    void upload(Transfer &transfer) const { transfer.move(base(), bytes.data(), bytes.size(), XPU_HOST_TO_DEVICE); }
    std::vector<unsigned char> download(Transfer &transfer) const {
        std::vector<unsigned char> actual(bytes.size());
        transfer.move(actual.data(), base(), actual.size(), XPU_DEVICE_TO_HOST);
        return actual;
    }
    void check_guards(const std::vector<unsigned char> &actual) const {
        require(!std::memcmp(actual.data(), bytes.data(), guard) &&
                !std::memcmp(actual.data() + guard + payload(), bytes.data() + guard + payload(), guard), "output guard bytes");
    }
};

uint32_t fp_bits(uint32_t value) {
    const auto f = static_cast<float>(value);
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    return bits;
}

uint32_t mask(uint32_t i, unsigned seed) {
    return 0x9e3779b9u * (i + 1) ^ 0x85ebca6bu * seed;
}

uint32_t float_input(uint32_t i, unsigned seed) { return (i ^ seed) + 1; }
uint32_t float_step(uint32_t i, unsigned seed) { return ((i*5 + seed) & 15) + 1; }

uint32_t expected(Geometry g, uint32_t i) {
    if (g.copy()) return mask(i, g.seed);
    uint32_t value = g.logical() ? mask(i, g.seed) : float_input(i, g.seed);
    if (g.dependent() && i % 64 >= 8) return g.logical() ? value : fp_bits(value);
    const unsigned steps = g.dependent() ? 8 : 1;
    const uint32_t step_index = i;
    for (unsigned j = 0; j < steps; ++j) {
        const uint32_t k = step_index + 8*j;
        if (g.logical()) value ^= mask(k, g.seed ^ 0x79b9u);
        else value += g.rounds * float_step(k, g.seed);
    }
    return g.logical() ? value : fp_bits(value);
}

void payloads(Geometry g, Region &a, Region &b, Region &output) {
    for (uint32_t i = 0; i < g.bytes()/4; ++i) {
        const uint32_t word = g.logical() || g.copy() ? mask(i, g.seed) : fp_bits(float_input(i, g.seed));
        const uint32_t poison = expected(g, i) ^ 0xa5a5a5a5u;
        std::memcpy(a.data() + i*4, &word, 4);
        std::memcpy(output.data() + i*4, &poison, 4);
        if (!g.copy()) {
            const uint32_t scale = g.logical() ? mask(i, g.seed ^ 0x79b9u) : fp_bits(float_step(i, g.seed));
            std::memcpy(b.data() + i*4, &scale, 4);
        }
    }
}

void readback(Geometry g, const Region &output, Transfer &transfer) {
    const auto actual = output.download(transfer);
    std::FILE *file = std::fopen("y.tmp", "wb");
    require(file && std::fwrite(actual.data() + guard, g.bytes(), 1, file) == 1 && !std::fclose(file) &&
            !std::rename("y.tmp", "y.bin"), "preserve full output");
    output.check_guards(actual);
    if (!g.loops) {
        require(actual == output.bytes, "zero-launch poison check");
        return;
    }
    for (uint32_t i = 0; i < g.bytes()/4; ++i) {
        uint32_t got = 0;
        std::memcpy(&got, actual.data() + guard + i*4, 4);
        const uint32_t want = expected(g, i);
        if (got != want) {
            std::fprintf(stderr, "vector9 word=%u got=0x%08x want=0x%08x\n", i, got, want);
            fail("full output differs");
        }
    }
}

void timed(Geometry g, XPUStream stream, XPUFunc fn, const std::array<uint64_t, 3> &args, unsigned launches, const char *label) {
#ifdef VECTOR9_COFLOW
    const uint64_t target = launches > 1 ? coflow_release() : 0;
#endif
    const auto begin = now();
    for (unsigned i = 0; i < launches; ++i) {
        sdk(xpu_launch_config(4, 16, stream), "fixed CL launch grid");
        size_t offset = 0;
        for (uint64_t value : args) {
            sdk(xpu_launch_argument_set(&value, sizeof(value), offset), "launch buffer argument");
            offset += sizeof(value);
        }
        for (uint32_t value : {g.tiles, g.rounds, g.clusters, g.cores}) {
            sdk(xpu_launch_argument_set(&value, sizeof(value), offset), "launch scalar argument");
            offset += sizeof(value);
        }
        sdk(xpu_launch_async(fn), "xpu_launch_async");
    }
    const auto issued = now();
    sdk(xpu_wait(stream), "explicit tail wait");
    const auto completed = now();
#ifdef VECTOR9_COFLOW
    if (target) coflow_report(target, begin, issued, completed);
#endif
    std::printf("{\"event\":\"vector_sample\",\"label\":\"%s\",\"launches\":%u,\"submit_ns\":%llu,"
                "\"wait_ns\":%llu,\"completion_ns\":%llu}\n", label, launches, show(issued-begin),
                show(completed-issued), show(completed-begin));
}

void run(unsigned pd, Geometry g, const std::vector<unsigned char> &raw) {
    int count = 0, chosen = -1;
    uint64_t pci = 0, model = 0;
    sdk(xpu_device_count(&count), "xpu_device_count");
    sdk(xpu_set_device(pd), "xpu_set_device");
    sdk(xpu_current_device(&chosen), "xpu_current_device");
    sdk(xpu_device_get_attr(&pci, XPUATTR_PCI_ADDRESS, pd), "physical PCI identity");
    sdk(xpu_device_get_attr(&model, XPUATTR_MODEL, pd), "physical model identity");
    require(count == 2 && chosen == int(pd) && pci == 0x100 && model == 0, "physical KL1 identity");
    XPUStream stream = nullptr;
    sdk(xpu_stream_create(&stream), "xpu_stream_create");
    require(stream, "explicit stream");
    Region code((raw.size() + 63) & ~size_t(63), 1), a(g.bytes(), 2), b(g.copy() ? 64 : g.bytes(), 3), y(g.bytes(), 4);
    std::memcpy(code.data(), raw.data(), raw.size());
    payloads(g, a, b, y);
    std::array<Region *, 4> regions{&code, &a, &b, &y};
    Transfer transfer;
    for (size_t i = 0; i < regions.size(); ++i) {
        auto *current = regions[i];
        current->open();
        for (size_t j = 0; j < i; ++j) {
            auto *prior = regions[j];
            require(current->address + current->bytes.size() <= prior->address ||
                    prior->address + prior->bytes.size() <= current->address, "device regions overlap");
        }
        current->upload(transfer);
    }
    require(code.download(transfer) == code.bytes, "code readback differs");
    if (g.loops) {
        XPUFunc fn = nullptr;
        sdk(xpu_create_cl_func(&fn, code.view(), code.payload(), 0, 10, 0, symbols[g.mode], true), "xpu_create_cl_func");
        require(fn, "CL function registration");
        const std::array<uint64_t, 3> arguments{a.view(), b.view(), y.view()};
        timed(g, stream, fn, arguments, 1, "check");
        readback(g, y, transfer);
        if (g.loops > 1) {
            y.upload(transfer);
            timed(g, stream, fn, arguments, g.loops, "batch");
            readback(g, y, transfer);
        }
    } else readback(g, y, transfer);
    for (auto *region : {&a, &b, &code}) require(region->download(transfer) == region->bytes, "read-only payload and guard unchanged");
    sdk(xpu_stream_destroy(stream), "xpu_stream_destroy");
    for (auto it = regions.rbegin(); it != regions.rend(); ++it) sdk(xpu_free((*it)->base()), "xpu_free");
    const auto name = names[g.mode];
    const auto launches = g.loops > 1 ? 1 + g.loops : g.loops;
    const uint64_t vectors = g.copy() ? 0 : uint64_t(8)*g.rounds*g.tiles;
    std::printf("{\"event\":\"vector_pass\",\"pd\":%u,\"mode\":\"%.*s\",\"grid\":[4,16],\"active\":[%u,%u],"
                "\"tiles\":%u,\"rounds\":%u,\"launches\":%u,\"waits\":%u,\"output_bytes\":%zu,"
                "\"vectors_per_launch\":%llu,\"lanes_per_vector\":8,\"gm_read_bytes_per_launch\":%zu,"
                "\"gm_write_bytes_per_launch\":%zu,\"local_operand_bytes_per_launch\":%llu,"
                "\"h2d_bytes\":%llu,\"d2h_bytes\":%llu,\"h2d_ns\":%llu,\"d2h_ns\":%llu}\n",
                pd, int(name.size()), name.data(), g.clusters, g.cores, g.tiles, g.rounds, launches,
                g.loops > 1 ? 2 : g.loops, g.bytes(), show(vectors), g.bytes() * (g.copy() ? 1 : 2), g.bytes(),
                show(vectors * 3 * 32), show(transfer.h2d), show(transfer.d2h), show(transfer.h2d_ns), show(transfer.d2h_ns));
}
}  // namespace

int main(int argc, char **argv) {
    require(argc == 13, "arguments: PD MODE CLUSTERS CORES TILES ROUNDS LOOPS SEED IMAGE SHA LOCK1 LOCK2");
    const auto pd = number(argv[1]);
    require(pd <= 1, "admitted PD");
    const Geometry g{mode(argv[2]), number(argv[3]), number(argv[4]), number(argv[5]), number(argv[6]), number(argv[7]), number(argv[8])};
    g.check();
    const auto raw = image(argv[9], argv[10]);
    verify_locks(number(argv[11]), number(argv[12]));
    run(pd, g, raw);
    return 0;
}
