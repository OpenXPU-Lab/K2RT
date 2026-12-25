#include <xpu/runtime.h>
#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <time.h>
#include <vector>

extern "C" unsigned char *SHA256(const unsigned char *, size_t, unsigned char *);
namespace {
constexpr size_t guard = 4096, dma_packet = 2u << 20, cl_packet = 8192, output_B = 32 * 64;
constexpr uint8_t poison = 0xA5;
constexpr size_t raw_B = 1196, code_B = ((raw_B + 255) & ~size_t(255)) + 256;
static_assert(code_B == 1536 && sizeof(float) == 4 && sizeof(void *) == 8);
constexpr char entry[] = "_Z7hbmreadPKjPjiii";
constexpr char raw_pin[] = "c01e376f67b973f25db58867ae285c3848f43bce6a5de89bd06f5b9dc1289d6b";
const char *stage = "parse";
uint64_t h2d = 0, d2h = 0;

void require(bool ok, const char *why) { if (!ok) throw std::runtime_error(why); }
void sdk(int rc) { if (rc) throw std::runtime_error("XRE " + std::to_string(rc)); }
uint64_t now() {
    timespec t{};
    require(clock_gettime(CLOCK_MONOTONIC, &t) == 0, "CLOCK_MONOTONIC");
    return uint64_t(t.tv_sec) * 1000000000 + t.tv_nsec;
}
std::string hash(const uint8_t *data, size_t size) {
    std::array<uint8_t, 32> bytes{};
    require(SHA256(data, size, bytes.data()) == bytes.data(), "SHA256");
    constexpr char hex[] = "0123456789abcdef";
    std::string result;
    for (unsigned b : bytes) { result += hex[b >> 4]; result += hex[b & 15]; }
    return result;
}
uint32_t word(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, 4);
    return bits;
}
uint32_t input_value(size_t index) {
    const uint32_t p = index / (dma_packet / 4), i = index % (dma_packet / 4);
    const uint32_t x = p * 2654435761u + i * 2246822519u;
    return word(i + 1 == dma_packet / 4 ? 1.0f + static_cast<float>(p) : (x % 4096u) / 8192.0f);
}
std::vector<uint8_t> load_code(const char *path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    require(bool(f) && f.tellg() == std::streamoff(raw_B), "repaired historical image length");
    std::vector<uint8_t> out(2 * guard + code_B, poison);
    std::fill_n(out.data() + guard, code_B, uint8_t(0));
    require(bool(f.seekg(0).read(reinterpret_cast<char *>(out.data() + guard), raw_B)), "image read");
    require(hash(out.data() + guard, raw_B) == raw_pin, "repaired historical image SHA-256");
    return out;
}

struct Region {
    uint64_t base = 0, address = 0, length = 0;
    void allocate(size_t bytes, size_t align) {
        require(bytes > 2 * guard && align && !(align & (align - 1)), "region extent");
        length = bytes + align - 1;
        void *ptr = nullptr;
        sdk(xpu_malloc(&ptr, length, XPU_MEM_MAIN));
        base = reinterpret_cast<uintptr_t>(ptr);
        require(base && base <= UINT64_MAX - length && (base >> 32) == ((base + length - 1) >> 32),
                "entire guarded allocation must fit one 4 GiB aperture");
        address = (base + guard + align - 1) & ~(align - 1);
        require(address >= base + guard && address + bytes - guard <= base + length && address % align == 0,
                "guarded payload extent");
        std::printf("RANGE %" PRIu64 " %" PRIu64 " %" PRIu64 " %zu\n", base, length, address, bytes - 2 * guard);
    }
    void upload(const std::vector<uint8_t> &data) const {
        sdk(xpu_memcpy(reinterpret_cast<void *>(address - guard), data.data(), data.size(), XPU_HOST_TO_DEVICE));
        h2d += data.size();
        sdk(xpu_wait(nullptr));
    }
    void verify(const std::vector<uint8_t> &data, std::ofstream *capture = nullptr) const {
        std::vector<uint8_t> actual(std::min(size_t(1) << 20, data.size()));
        for (size_t pos = 0; pos < data.size(); pos += actual.size()) {
            const size_t bytes = std::min(data.size() - pos, actual.size());
            sdk(xpu_memcpy(actual.data(), reinterpret_cast<const void *>(address - guard + pos), bytes, XPU_DEVICE_TO_HOST));
            d2h += bytes;
            sdk(xpu_wait(nullptr));
            if (capture) {
                capture->write(reinterpret_cast<const char *>(actual.data()), bytes);
                capture->flush();
                require(bool(*capture), "raw result evidence write");
            }
            require(std::memcmp(actual.data(), data.data() + pos, bytes) == 0, "entire payload or either guard differs");
        }
    }
    void close() { sdk(xpu_free(reinterpret_cast<void *>(base))); }
};

std::vector<uint8_t> expected_summary(size_t bytes, bool dma) {
    std::vector<uint8_t> result(2 * guard + output_B, poison);
    const auto span = bytes / (dma ? 8 : 32);
    for (unsigned core = 0; core < 32; ++core) {
        const bool active = !dma || core % 8 < 2;
        std::array<uint32_t, 16> expected{};
        expected[3] = core;
        expected[4] = dma ? 2 : 0;
        if (active) {
            const unsigned worker = dma ? core / 8 * 2 + core % 8 : core;
            expected[5] = worker;
            const auto start = worker * span;
            if (dma) {
                expected[1] = word(static_cast<float>((start + span) / dma_packet));
                expected[2] = span / dma_packet;
                expected[6] = 1;
            } else {
                const auto requests = span / cl_packet;
                for (size_t request = 0; request < requests; ++request) {
                    const size_t index = (start + request * cl_packet) / 4 + ((request * 73) & 2047);
                    expected[0] = expected[0] * 33u + input_value(index);
                }
                expected[2] = requests;
            }
        }
        std::memcpy(result.data() + guard + core * 64, expected.data(), 64);
    }
    return result;
}

int run(int argc, char **argv) {
    require(argc == 7, "dmain04 audit|run|barrier PD 16|64|256|512 dma8|cl32 1|6 IMAGE");
    const std::string action = argv[1], rank = argv[2], size = argv[3], mode = argv[4], repeats = argv[5];
    require(action == "audit" || action == "run" || action == "barrier", "action");
    require(rank == "0" || rank == "1", "PD");
    require(size == "16" || size == "64" || size == "256" || size == "512", "fixed MiB sizes");
    require(mode == "dma8" || mode == "cl32", "fixed entry modes");
    require(repeats == "1" || repeats == "6", "fixed repeat counts");
    const int32_t bytes = std::stoi(size) * (1 << 20);
    const bool dma = mode == "dma8";
    const int pd = rank[0] - '0';
    const int32_t mode_arg = dma ? 2 : 0, workers = dma ? 8 : 32;
    const unsigned rounds = action == "audit" ? 0 : repeats[0] - '0';
    require(size_t(bytes) % (workers * (dma ? dma_packet : cl_packet)) == 0, "no input tails");
    stage = "image check";
    const auto code = load_code(argv[6]);
    std::printf("IMAGE %s %zu %zu %s %s\n", entry, raw_B, code_B, raw_pin, hash(code.data() + guard, code_B).c_str());
    stage = "host fixture";
    std::vector<uint8_t> payload(2 * guard + size_t(bytes), poison);
    for (size_t i = 0; i < size_t(bytes) / 4; ++i) {
        const auto value = input_value(i);
        std::memcpy(payload.data() + guard + i * 4, &value, 4);
    }
    const auto expected = expected_summary(bytes, dma);
    const std::vector<uint8_t> poisoned(expected.size(), poison);
    std::printf("CONFIG %d %d %s %u %s %s\n", pd, bytes, mode.c_str(), rounds,
                hash(payload.data() + guard, bytes).c_str(), hash(expected.data() + guard, output_B).c_str());
    stage = "device identity";
    int count = 0, current = -1;
    uint64_t pci = 0, model = 0;
    sdk(xpu_device_count(&count));
    sdk(xpu_set_device(pd));
    sdk(xpu_current_device(&current));
    sdk(xpu_device_get_attr(&pci, XPUATTR_PCI_ADDRESS, pd));
    sdk(xpu_device_get_attr(&model, XPUATTR_MODEL, pd));
    require(count == 2 && current == pd && pci == 0x100 && model == 0, "identical K200 endpoint");
    Region input, output, instruction;
    stage = "allocate";
    input.allocate(payload.size(), 8192);
    output.allocate(poisoned.size(), 64);
    if (rounds) instruction.allocate(code.size(), 256);
    const std::array<const Region *, 3> ranges{&input, &output, &instruction};
    for (unsigned i = 0; i < ranges.size(); ++i)
        for (unsigned j = i + 1; j < ranges.size(); ++j)
            require(!ranges[j]->base || ranges[i]->base + ranges[i]->length <= ranges[j]->base ||
                    ranges[j]->base + ranges[j]->length <= ranges[i]->base, "same PD lease overlap");
    stage = "input and poison readback";
    input.upload(payload);
    input.verify(payload);
    output.upload(poisoned);
    output.verify(poisoned);
    XPUStream stream = nullptr;
    XPUFunc handle = nullptr;
    if (rounds) {
        stage = "repaired image upload, readback and registration";
        instruction.upload(code);
        instruction.verify(code);
        sdk(xpu_stream_create(&stream));
        require(stream, "explicit stream");
        sdk(xpu_create_sd_func(&handle, instruction.address, code_B, 0, 0, 0, entry, true));
        require(handle, "registered SD function");
    }
    for (unsigned round = 0; round < rounds; ++round) {
        stage = "poison round output";
        output.upload(poisoned);
        if (action == "barrier") {
            std::printf("READY %u\n", round);
            require(std::getchar() == 'G', "barrier release");
        }
        stage = "launch";
        const auto begin = now();
        sdk(xpu_launch_config(4, 16, stream));
        sdk(xpu_launch_argument_set(&input.address, 8, 0));
        sdk(xpu_launch_argument_set(&output.address, 8, 8));
        sdk(xpu_launch_argument_set(&bytes, 4, 16));
        sdk(xpu_launch_argument_set(&mode_arg, 4, 20));
        sdk(xpu_launch_argument_set(&workers, 4, 24));
        sdk(xpu_launch_async(handle));
        const auto submitted = now();
        stage = "wait";
        sdk(xpu_wait(stream));
        const auto complete = now();
        if (action == "barrier") std::printf("DONE %u\n", round);
        stage = "all 512 output words and guards";
        const auto directory = "round-" + std::to_string(round);
        require(std::filesystem::create_directory(directory), "new result directory");
        std::ofstream raw(directory + "/y.bin", std::ios::binary);
        require(bool(raw), "raw result evidence open");
        output.verify(expected, &raw);
        std::printf("SAMPLE %u %" PRIu64 " %" PRIu64 " %" PRIu64 " %d %zu %zu\n", round, begin, submitted,
                    complete, bytes, size_t(bytes) / (dma ? dma_packet : cl_packet), output_B);
    }
    stage = "integrity and disposal";
    input.verify(payload);
    if (rounds) instruction.verify(code);
    output.close();
    input.close();
    if (rounds) sdk(xpu_stream_destroy(stream));
    // The registered instruction backing has process lifetime.
    std::printf("PASS pd=%d launches=%u h2d_B=%" PRIu64 " d2h_B=%" PRIu64 "\n", pd, rounds, h2d, d2h);
    return 0;
}
}

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    try { return run(argc, argv); }
    catch (const std::exception &e) { std::fprintf(stderr, "dmain04 stage=%s %s\n", stage, e.what()); }
    return 1;
}
