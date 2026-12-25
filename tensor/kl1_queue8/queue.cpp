#include "image.hpp"
#include "ordered_streams.hpp"

#include <xpu/runtime.h>

#include <array>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <sys/file.h>
#include <sys/stat.h>
#include <time.h>
#include <vector>

namespace {
constexpr size_t tile_words = 128, region_words = 3 * tile_words, roles = 5;
constexpr unsigned max_pairs = 16, active = 117;
constexpr char entry[] = "k2rt_u32_tile";
static_assert(sizeof(void *) == 8 && sizeof(admitted_image) == 308);

enum class Mode { audit, chain_each, chain_tail, dual_join, missing_edge,
                  single_each, single_tail, dual_tail, ticket_tail, ticket_join, ticket_refuse };
struct ModeName { std::string_view name; Mode mode; };
constexpr ModeName modes[] = {{"audit", Mode::audit}, {"chain-each", Mode::chain_each},
    {"chain-tail", Mode::chain_tail}, {"dual-join", Mode::dual_join},
    {"missing-edge", Mode::missing_edge}, {"single-each", Mode::single_each},
    {"single-tail", Mode::single_tail}, {"dual-tail", Mode::dual_tail}, {"ticket-tail", Mode::ticket_tail},
    {"ticket-join", Mode::ticket_join}, {"ticket-refuse", Mode::ticket_refuse}};

[[noreturn]] void fail(const char *stage, int status = -1) {
    std::fprintf(stderr, "queue8 failure stage=%s status=%d\n", stage, status);
    std::fflush(nullptr);
    // Retire the whole session on an ambiguous submission or copy. There are
    // no retries or SDK destroy/free calls after a failed SDK operation.
    std::_Exit(1);
}

void require(bool condition, const char *stage) {
    if (!condition) fail(stage);
}

void sdk(int status, const char *stage) {
    if (status) fail(stage, status);
}

unsigned number(const char *value) {
    unsigned out = 0;
    const auto end = value + std::strlen(value);
    const auto result = std::from_chars(value, end, out);
    require(result.ec == std::errc{} && result.ptr == end, "unsigned argument");
    return out;
}

Mode mode_for(std::string_view value) {
    for (auto pair : modes) if (pair.name == value) return pair.mode;
    fail("unknown scheduling mode");
}

void check_locks(int first, int second) {
    require(first >= 3 && second >= 3 && first != second, "shared lock descriptors");
    std::array<char, 4096> path{};
    const char *dirs[] = {std::getenv("K2RT_HARDWARE_LOCK_1"), std::getenv("K2RT_HARDWARE_LOCK_2")};
    const int locks[] = {first, second};
    for (unsigned i = 0; i < 2; ++i) {
        int len = dirs[0] && dirs[1] && *dirs[0] == '/' && *dirs[1] == '/' && std::strcmp(dirs[0], dirs[1]) ? std::snprintf(path.data(), path.size(), "%s", dirs[i]) : -1;
        struct stat source{}, inherited{};
        require(len > 0 && size_t(len) < path.size() && !stat(path.data(), &source) &&
                !fstat(locks[i], &inherited) && S_ISREG(inherited.st_mode) &&
                inherited.st_dev == source.st_dev && inherited.st_ino == source.st_ino &&
                !flock(locks[i], LOCK_EX | LOCK_NB), "shared lock identity");
    }
}

uint64_t now() {
    struct timespec value{};
    require(!clock_gettime(CLOCK_MONOTONIC, &value), "monotonic clock");
    return uint64_t(value.tv_sec) * 1000000000 + uint64_t(value.tv_nsec);
}

void check_image(const char *path) {
    std::array<unsigned char, sizeof(admitted_image)> file_image{};
    std::FILE *file = std::fopen(path, "rb");
    require(file && std::fread(file_image.data(), file_image.size(), 1, file) == 1 &&
            std::fgetc(file) == EOF && !std::ferror(file) && !std::fclose(file) &&
            !std::memcmp(file_image.data(), admitted_image, file_image.size()), "admitted ADD image");
}

struct Region {
    size_t bytes;
    void *base = nullptr;
    uintptr_t address() const { return reinterpret_cast<uintptr_t>(base); }
    void allocate() {
        sdk(xpu_malloc(&base, bytes, XPU_MEM_MAIN), "xpu_malloc");
        const auto start = address();
        require(start && !(start % 64) && start <= UINTPTR_MAX - bytes &&
                (start >> 32) == ((start + bytes - 1) >> 32), "device allocation aperture");
    }
    bool apart(const Region &other) const {
        return address() + bytes <= other.address() || other.address() + other.bytes <= address();
    }
};

struct Fixture {
    std::vector<uint32_t> initial, expected;
    explicit Fixture(unsigned pairs, Mode mode) : initial(pairs * roles * region_words) {
        for (size_t i = 0; i < initial.size(); ++i)
            initial[i] = 0xdb000000u ^ (uint32_t(i) * 0x9e3779b1u);
        for (unsigned pair = 0; pair < pairs; ++pair) {
            auto *a = view(initial, pair, 0), *b = view(initial, pair, 1);
            auto *y = view(initial, pair, 2), *c = view(initial, pair, 3);
            for (unsigned i = 0; i < active; ++i) {
                a[i] = 17 + 37 * i + 911 * pair;
                b[i] = 39 + 83 * i + 127 * pair;
                y[i] = 0xa1000000u + 31 * i + 937 * pair;
                c[i] = 101 + 121 * i + 617 * pair;
            }
        }
        expected = initial;
        if (mode == Mode::audit) return;
        for (unsigned pair = 0; pair < pairs; ++pair) {
            const auto *a = view(initial, pair, 0), *b = view(initial, pair, 1);
            const auto *old_y = view(initial, pair, 2), *c = view(initial, pair, 3);
            auto *y = view(expected, pair, 2), *d = view(expected, pair, 4);
            for (unsigned i = 0; i < active; ++i) {
                y[i] = a[i] + b[i];
                require(y[i] != old_y[i], "stale-value oracle");
                const bool independent = mode == Mode::single_each || mode == Mode::single_tail || mode == Mode::dual_tail;
                d[i] = (independent ? b[i] : mode == Mode::missing_edge ? old_y[i] : y[i]) + c[i];
            }
        }
    }
    static size_t offset(unsigned pair, unsigned role) {
        return (pair * roles + role) * region_words + tile_words;
    }
    static uint32_t *view(std::vector<uint32_t> &storage, unsigned pair, unsigned role) {
        return storage.data() + offset(pair, role);
    }
};

struct Execution {
    XPUFunc function = nullptr;
    std::array<XPUStream, 2> streams{};
    unsigned launches = 0, waits = 0;
    uint64_t submit_ns = 0, wait_ns = 0;
    void add(const Region &work, unsigned pair, unsigned a, unsigned b, unsigned y, unsigned lane) {
        const uint64_t begin = now();
        sdk(xpu_launch_config(4, 16, streams[lane]), "xpu_launch_config");
        unsigned byte = 0;
        for (unsigned role : {a, b, y}) {
            const uint64_t ptr = work.address() + sizeof(uint32_t) * Fixture::offset(pair, role);
            sdk(xpu_launch_argument_set(&ptr, sizeof(ptr), byte), "xpu_launch_argument_set address");
            byte += sizeof(ptr);
        }
        const uint32_t words = active;
        sdk(xpu_launch_argument_set(&words, sizeof(words), byte), "xpu_launch_argument_set size");
        sdk(xpu_launch_async(function), "xpu_launch_async");
        ++launches;
        submit_ns += now() - begin;
    }
    int wait_status(unsigned lane) {
        const auto begin = now();
        const int rc = xpu_wait(streams[lane]);
        if (!rc) ++waits;
        wait_ns += now() - begin;
        return rc;
    }
    void wait(unsigned lane) {
        sdk(wait_status(lane), "xpu_wait explicit stream");
    }
};

unsigned ticket_schedule(Execution &execution, const Region &work, Mode mode, unsigned pairs) {
    using namespace kl1_queue8;
    OrderedStreams<2> ordered;
    const unsigned consumer = mode == Mode::ticket_tail ? 0 : 1;
    unsigned rejected = 0;
    auto wait = [&](unsigned lane) { return execution.wait_status(lane); };
    auto check = [&](Result result) {
        if (!result) fail("ordered stream contract", result.sdk_status);
    };
    for (unsigned pair = 0; pair < pairs; ++pair) {
        const auto produce = [&](unsigned lane) { execution.add(work, pair, 0, 1, 2, lane); return 0; };
        const auto consume = [&](unsigned lane) { execution.add(work, pair, 2, 3, 4, lane); return 0; };
        Ticket producer, destination;
        check(ordered.submit(0, {}, CrossStream::require_completion, produce, wait, producer));
        if (mode == Mode::ticket_refuse) {
            const auto before = execution.launches;
            const auto reject = ordered.submit(consumer, {producer}, CrossStream::require_completion, consume, wait, destination);
            require(reject.status == StreamStatus::requires_join && execution.launches == before,
                    "unsynchronized ticket rejection");
            ++rejected;
        }
        const auto cross = consumer == 0 ? CrossStream::require_completion : CrossStream::host_join;
        check(ordered.submit(consumer, {producer}, cross, consume, wait, destination));
    }
    check(ordered.drain(wait));
    return rejected;
}

void copy(void *to, const void *from, size_t bytes, XPUMemcpyKind kind) {
    sdk(xpu_memcpy(to, from, bytes, kind), "xpu_memcpy");
    sdk(xpu_wait(nullptr), "xpu_wait after xpu_memcpy");
}

void write_readback(const std::vector<uint32_t> &actual) {
    auto *out = std::fopen("y.bin", "wb");
    require(out && std::fwrite(actual.data(), sizeof(uint32_t), actual.size(), out) == actual.size() &&
            !std::fclose(out), "write full guarded readback");
}

void run(unsigned pd, Mode mode, std::string_view mode_name, unsigned pairs) {
    Fixture fixture(pairs, mode);
    std::vector<uint32_t> actual(fixture.initial.size());
    int count = 0, current = -1;
    uint64_t pci = 0, model = 0;
    sdk(xpu_device_count(&count), "xpu_device_count");
    sdk(xpu_set_device(pd), "xpu_set_device");
    sdk(xpu_current_device(&current), "xpu_current_device");
    sdk(xpu_device_get_attr(&pci, XPUATTR_PCI_ADDRESS, pd), "xpu_device_get_attr PCI");
    sdk(xpu_device_get_attr(&model, XPUATTR_MODEL, pd), "xpu_device_get_attr model");
    require(count == 2 && current == int(pd) && pci == 0x100 && model == 0, "two-PD KL1 identity");

    const bool tickets = mode == Mode::ticket_tail || mode == Mode::ticket_join || mode == Mode::ticket_refuse;
    const bool two = mode == Mode::dual_join || mode == Mode::missing_edge || mode == Mode::dual_tail ||
                     mode == Mode::ticket_join || mode == Mode::ticket_refuse;
    Execution execution;
    for (unsigned i = 0; i < (two ? 2u : 1u); ++i) {
        sdk(xpu_stream_create(&execution.streams[i]), "xpu_stream_create");
        require(execution.streams[i] && (!i || execution.streams[0] != execution.streams[i]), "explicit stream identity");
    }
    std::array<unsigned char, 320> code_bytes{}, code_readback{};
    std::memcpy(code_bytes.data(), admitted_image, sizeof(admitted_image));
    Region code{code_bytes.size()}, work{fixture.initial.size() * sizeof(uint32_t)};
    code.allocate();
    work.allocate();
    require(code.apart(work), "arena separation");
    copy(code.base, code_bytes.data(), code.bytes, XPU_HOST_TO_DEVICE);
    copy(work.base, fixture.initial.data(), work.bytes, XPU_HOST_TO_DEVICE);
    sdk(xpu_create_cl_func(&execution.function, code.address(), sizeof(admitted_image), 0, 7, 0, entry, true),
        "xpu_create_cl_func");
    require(execution.function, "function handle");

    const auto begin = now();
    const unsigned rejected = tickets ? ticket_schedule(execution, work, mode, pairs) : 0;
    for (unsigned pair = 0; pair < (mode == Mode::audit || tickets ? 0 : pairs); ++pair) {
        if (mode == Mode::missing_edge) {
            // Deliberately omit the producer-completion edge. Complete the
            // consumer first to obtain stale data without racing the buffers.
            execution.add(work, pair, 2, 3, 4, 1);
            execution.wait(1);
            execution.add(work, pair, 0, 1, 2, 0);
            execution.wait(0);
            continue;
        }
        execution.add(work, pair, 0, 1, 2, 0);
        if (mode == Mode::chain_each || mode == Mode::dual_join || mode == Mode::single_each) execution.wait(0);
        const bool independent = mode == Mode::single_each || mode == Mode::single_tail || mode == Mode::dual_tail;
        execution.add(work, pair, independent ? 1 : 2, 3, 4, two ? 1 : 0);
        if (mode == Mode::chain_each || mode == Mode::single_each) execution.wait(0);
    }
    if (mode == Mode::chain_tail || mode == Mode::single_tail || mode == Mode::dual_tail) execution.wait(0);
    if (mode == Mode::dual_join || mode == Mode::dual_tail) execution.wait(1);
    const auto elapsed = now() - begin;

    copy(actual.data(), work.base, work.bytes, XPU_DEVICE_TO_HOST);
    copy(code_readback.data(), code.base, code.bytes, XPU_DEVICE_TO_HOST);
    write_readback(actual);
    require(code_bytes == code_readback, "code bytes modified");
    require(actual == fixture.expected, "guarded data readback mismatch");
    for (auto stream : execution.streams) if (stream) sdk(xpu_stream_destroy(stream), "xpu_stream_destroy");
    sdk(xpu_free(work.base), "xpu_free work");
    sdk(xpu_free(code.base), "xpu_free code");

    std::printf("{\"event\":\"queue_pass\",\"pd\":%u,\"mode\":\"%.*s\",\"pairs\":%u,"
                "\"streams\":%u,\"launches\":%u,\"explicit_waits\":%u,\"untimed_copy_waits\":4,"
                "\"submit_ns\":%llu,\"wait_ns\":%llu,\"completion_ns\":%llu,"
                "\"guarded_words\":%zu,\"h2d_bytes\":%zu,\"d2h_bytes\":%zu,\"stale_words\":%u,\"rejected_dependencies\":%u}\n",
                pd, int(mode_name.size()), mode_name.data(), pairs, two ? 2 : 1, execution.launches,
                execution.waits, static_cast<unsigned long long>(execution.submit_ns),
                static_cast<unsigned long long>(execution.wait_ns), static_cast<unsigned long long>(elapsed),
                actual.size(), code.bytes + work.bytes, code.bytes + work.bytes,
                mode == Mode::missing_edge ? pairs * active : 0, rejected);
}
}  // namespace

int main(int argc, char **argv) {
    if (argc != 7) fail("usage: queue8 PD MODE PAIRS IMAGE LOCK1 LOCK2");
    const unsigned pd = number(argv[1]), pairs = number(argv[3]);
    const Mode mode = mode_for(argv[2]);
    require(pd <= 1 && pairs >= 1 && pairs <= max_pairs, "admitted PD and pair count");
    check_image(argv[4]);
    check_locks(number(argv[5]), number(argv[6]));
    run(pd, mode, argv[2], pairs);
}
