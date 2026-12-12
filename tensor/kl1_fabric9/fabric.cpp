#include <xpu/runtime.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cinttypes>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string_view>
#include <sys/file.h>
#include <sys/stat.h>
#include <thread>
#include <time.h>
#include <unistd.h>
#include <vector>

#ifndef KL1_PARAMETER_ROOT
#define KL1_PARAMETER_ROOT "/sys/module/kunlun/parameters/"
#endif

namespace {
constexpr size_t page = 4096, max_payload = 32u << 20, budget = 64u << 20, host_chunk = 4u << 20;
constexpr unsigned max_channels = 4, max_rounds = 5;
constexpr auto absolute_slack_ns = 30000000000ULL;

enum class Route { direct, edma, host };
struct Shape {
    Route route;
    std::string_view route_name, flow;
    size_t bytes;
    unsigned channels, rounds;
    uint64_t generation;
    bool sync;
    unsigned calls() const { return channels*(flow == "duplex" ? 2 : 1); }
    int direct() const { return route == Route::direct; }
};

[[noreturn]] void refuse(const char *stage) {
    std::fprintf(stderr, "fabric9 refused before XRE: %s\n", stage);
    std::exit(2);
}

[[noreturn]] void hold(const char *stage, int sdk = 0) {
    std::printf("{\"event\":\"hold\",\"owner\":%ld,\"stage\":\"%s\",\"sdk\":%d}\n",
                static_cast<long>(getpid()), stage, sdk);
    // The supervisor retains this process and both allocations when completion is unknown.
    for (;;) pause();
}

void check(bool ok, const char *stage) { if (!ok) hold(stage); }
void api(int status, const char *stage) { if (status) hold(stage, status); }

uint64_t number(std::string_view s) {
    uint64_t value = 0;
    const auto parsed = std::from_chars(s.data(), s.data()+s.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != s.data()+s.size()) refuse("unsigned decimal arguments");
    return value;
}

uint64_t stamp() {
    timespec t{};
    if (clock_gettime(CLOCK_MONOTONIC, &t)) hold("CLOCK_MONOTONIC", errno);
    return uint64_t(t.tv_sec)*1000000000 + t.tv_nsec;
}

void sleep_until(uint64_t goal) {
    const timespec target{static_cast<time_t>(goal/1000000000), static_cast<long>(goal%1000000000)};
    int rc;
    do rc = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &target, nullptr); while (rc == EINTR);
    api(rc, "absolute start clock");
}

bool parameter(const char *name, int value) {
    std::FILE *f = std::fopen(name, "rb");
    if (!f) return false;
    const bool ok = std::fgetc(f) == '0'+value && std::fgetc(f) == '\n' && std::fgetc(f) == EOF && !std::ferror(f);
    return !std::fclose(f) && ok;
}

bool route_is(const Shape &g) {
    return parameter(KL1_PARAMETER_ROOT "kl1_p2p_direct", g.direct()) &&
           parameter(KL1_PARAMETER_ROOT "kl1_p2p_stub", 0);
}

void verify_locks(uint64_t left, uint64_t right) {
    if (left < 3 || right < 3 || left >= 65536 || right >= 65536 || left == right)
        refuse("two inherited shared locks");
    const std::array<int, 2> fds{int(left), int(right)};
    const std::array<const char *, 2> folders{std::getenv("K2RT_HARDWARE_LOCK_1"), std::getenv("K2RT_HARDWARE_LOCK_2")};
    for (unsigned n = 0; n < fds.size(); ++n) {
        std::array<char, 4096> path{};
        const int count = folders[0] && folders[1] && *folders[0] == '/' && *folders[1] == '/' && std::strcmp(folders[0], folders[1]) ? std::snprintf(path.data(), path.size(), "%s", folders[n]) : -1;
        struct stat wanted{}, held{};
        if (count <= 0 || size_t(count) >= path.size() || stat(path.data(), &wanted) || fstat(fds[n], &held) ||
            !S_ISREG(held.st_mode) || held.st_ino != wanted.st_ino || held.st_dev != wanted.st_dev ||
            flock(fds[n], LOCK_EX | LOCK_NB)) refuse("inherited lock identity");
    }
}

void select_pd(int pd) {
    int got = -1;
    api(xpu_set_device(pd), "select PD");
    api(xpu_current_device(&got), "current PD");
    check(got == pd, "PD scope changed");
}

void identify() {
    int count = 0;
    api(xpu_device_count(&count), "XRE device count");
    check(count == 2, "two PDs required");
    for (int pd = 0; pd < 2; ++pd) {
        uint64_t pci = 0, model = 0;
        api(xpu_device_get_attr(&pci, XPUATTR_PCI_ADDRESS, pd), "physical PCI identity");
        api(xpu_device_get_attr(&model, XPUATTR_MODEL, pd), "physical model identity");
        check(pci == 0x100 && model == 0, "same reviewed K200 card");
    }
}

struct Region {
    Region(int device, size_t payload) : pd(device), initial(payload+2*page), observed(payload+2*page) {}
    int pd;
    void *allocated = nullptr;
    std::vector<unsigned char> initial, observed;
    uintptr_t base() const { return reinterpret_cast<uintptr_t>(allocated); }
    void *payload() const { return reinterpret_cast<void *>(base()+page); }
    uintptr_t end() const { return base()+initial.size(); }
    void open() {
        select_pd(pd);
        api(xpu_malloc(&allocated, initial.size(), XPU_MEM_MAIN), "owned HBM allocation");
        check(base() && base()%page == 0 && base() <= UINTPTR_MAX-initial.size() &&
              (base() >> 32) == ((end()-1) >> 32), "owned HBM extent");
    }
    void stage(bool upload) {
        select_pd(pd);
        if (upload) api(xpu_memcpy(allocated, initial.data(), initial.size(), XPU_HOST_TO_DEVICE), "initial payload and guard upload");
        else api(xpu_memcpy(observed.data(), allocated, initial.size(), XPU_DEVICE_TO_HOST), "payload and guard readback");
        api(xpu_wait(nullptr), upload ? "upload completion" : "readback completion");
    }
    void close() {
        select_pd(pd);
        api(xpu_free(allocated), "owned HBM release");
        allocated = nullptr;
    }
};

struct Lane {
    Lane(const Shape &g, int source_pd, unsigned ordinal)
        : source(source_pd, g.bytes), destination(1-source_pd, g.bytes), channel(ordinal),
          staging(g.route == Route::host ? std::min(g.bytes, host_chunk) : 0) {}
    Region source, destination;
    unsigned channel;
    std::vector<unsigned char> staging;
    uint64_t begin = 0, end = 0, d2h = 0, h2d = 0;
};

void initialize(Lane &lane, const Shape &g, unsigned round) {
    const uint32_t salt = uint32_t(g.generation) ^ uint32_t(g.generation >> 32) ^ uint32_t(g.bytes) ^
                          (0x9e3779b9u*(round+1)) ^ (0x85ebca6bu*(lane.channel+1)) ^ uint32_t(lane.source.pd);
    uint32_t state = 0x314155f3u ^ salt;
    for (size_t i = 0; i < lane.source.initial.size(); ++i) {
        state = state*1664525u + 1013904223u;
        const auto byte = static_cast<unsigned char>(state >> 24);
        lane.source.initial[i] = byte;
        lane.destination.initial[i] = static_cast<unsigned char>(~byte);
    }
    for (Region *region : {&lane.source, &lane.destination}) {
        region->stage(true);
        region->stage(false);
        check(region->initial == region->observed, "complete initial payload and guards");
    }
}

void host_copy(Lane &lane, size_t bytes) {
    lane.d2h = lane.h2d = 0;
    for (size_t offset = 0; offset < bytes; offset += host_chunk) {
        const auto size = std::min(host_chunk, bytes-offset);
        auto *source = static_cast<unsigned char *>(lane.source.payload())+offset;
        auto *destination = static_cast<unsigned char *>(lane.destination.payload())+offset;
        select_pd(lane.source.pd);
        const auto d2h = stamp();
        api(xpu_memcpy(lane.staging.data(), source, size, XPU_DEVICE_TO_HOST), "host relay D2H");
        api(xpu_wait(nullptr), "host relay D2H wait");
        lane.d2h += stamp()-d2h;
        select_pd(lane.destination.pd);
        const auto h2d = stamp();
        api(xpu_memcpy(destination, lane.staging.data(), size, XPU_HOST_TO_DEVICE), "host relay H2D");
        api(xpu_wait(nullptr), "host relay H2D wait");
        lane.h2d += stamp()-h2d;
    }
}

uint64_t await_go(uint64_t generation) {
    const auto ready = stamp();
    std::printf("{\"event\":\"fabric_ready\",\"owner\":%ld,\"generation\":%" PRIu64
                ",\"ready_monotonic_ns\":%" PRIu64 "}\n", static_cast<long>(getpid()), generation, ready);
    std::array<char, 64> buffer{};
    check(std::fgets(buffer.data(), buffer.size(), stdin), "missing go");
    const std::string_view text(buffer.data());
    if (text == "go\n") return 0;
    uint64_t target = 0;
    check(text.size() > 4 && text.substr(0, 3) == "go " && text.back() == '\n', "invalid go token");
    const auto parsed = std::from_chars(text.data()+3, text.data()+text.size()-1, target);
    const auto observed = stamp();
    check(parsed.ec == std::errc{} && parsed.ptr == text.data()+text.size()-1 &&
          observed < target && target-observed < absolute_slack_ns, "inadmissible go timestamp");
    return target;
}

void await_release(unsigned round) {
    std::array<char, 32> received{}, expected{};
    std::snprintf(expected.data(), expected.size(), "release %u\n", round);
    check(std::fgets(received.data(), received.size(), stdin) && !std::strcmp(received.data(), expected.data()),
          "driver completion evidence missing or wrong round");
}

void transfer(Lane &lane, const Shape &g, unsigned round) {
    int actual = -1;
    api(xpu_current_device(&actual), "thread source PD prior to transfer");
    check(actual == lane.source.pd, "thread device scope is not isolated");
    lane.begin = stamp();
    int status = 0;
    if (g.route == Route::host) host_copy(lane, g.bytes);
    else status = xpu_memcpy_peer(lane.destination.pd, lane.destination.payload(), lane.source.pd, lane.source.payload(), g.bytes);
    lane.end = stamp();
    std::printf("{\"event\":\"peer_return\",\"owner\":%ld,\"generation\":%" PRIu64 ",\"round\":%u,\"channel\":%u,"
                "\"source_pd\":%d,\"destination_pd\":%d,\"source_ordinal\":%d,\"destination_ordinal\":%d,"
                "\"source_addr\":\"0x%" PRIxPTR "\",\"destination_addr\":\"0x%" PRIxPTR "\",\"bytes\":%zu,\"sdk\":%d,"
                "\"start_monotonic_ns\":%" PRIu64 ",\"api_return_monotonic_ns\":%" PRIu64 ",\"peer_api_ns\":%" PRIu64 ","
                "\"host_d2h_wait_ns\":%" PRIu64 ",\"host_h2d_wait_ns\":%" PRIu64 ",\"route\":\"%s\"}\n",
                static_cast<long>(getpid()), g.generation, round, lane.channel, lane.source.pd, lane.destination.pd,
                lane.source.pd, lane.destination.pd, lane.source.base()+page, lane.destination.base()+page, g.bytes, status,
                lane.begin, lane.end, lane.end-lane.begin, lane.d2h, lane.h2d, g.route_name.data());
    api(status, "peer copy completion uncertain");
    check(lane.end > lane.begin, "nonpositive copy interval");
}

void batch(std::vector<Lane> &lanes, const Shape &g, unsigned round) {
    std::mutex mutex;
    std::condition_variable changed;
    unsigned ready = 0;
    bool go = false;
    std::vector<std::thread> workers;
    workers.reserve(lanes.size());
    for (auto &lane : lanes) {
        try {
            workers.emplace_back([&, slot = &lane] {
                select_pd(slot->source.pd);
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    ++ready;
                    changed.notify_all();
                    changed.wait(lock, [&] { return go; });
                }
                transfer(*slot, g, round);
            });
        } catch (...) {
            hold("create bounded transfer worker");
        }
    }
    {
        std::unique_lock<std::mutex> lock(mutex);
        changed.wait(lock, [&] { return ready == lanes.size(); });
    }
    const uint64_t target = round == 0 && g.sync ? await_go(g.generation) : 0;
    check(route_is(g), "route before submission");
    if (target) sleep_until(target);
    const auto begin = stamp();
    std::printf("{\"event\":\"fabric_batch_start\",\"owner\":%ld,\"generation\":%" PRIu64 ",\"round\":%u,"
                "\"route\":\"%s\",\"flow\":\"%s\",\"channels\":%u,\"expected_calls\":%u,\"start_monotonic_ns\":%" PRIu64 "}\n",
                static_cast<long>(getpid()), g.generation, round, g.route_name.data(), g.flow.data(), g.channels, g.calls(), begin);
    {
        std::lock_guard<std::mutex> lock(mutex);
        go = true;
    }
    changed.notify_all();
    for (auto &worker : workers) worker.join();
    auto first = lanes.front().begin;
    auto last = lanes.front().end;
    for (const auto &lane : lanes) {
        first = std::min(first, lane.begin);
        last = std::max(last, lane.end);
    }
    check(route_is(g) && begin <= first && first < last, "batch completion or route identity");
    std::printf("{\"event\":\"fabric_batch_return\",\"owner\":%ld,\"generation\":%" PRIu64 ",\"round\":%u,"
                "\"calls\":%u,\"bytes\":%zu,\"first_call_ns\":%" PRIu64 ",\"last_return_ns\":%" PRIu64 ",\"wall_ns\":%" PRIu64 "}\n",
                static_cast<long>(getpid()), g.generation, round, g.calls(), g.bytes*g.calls(), first, last, last-first);
    if (g.direct()) await_release(round);
    check(route_is(g), "route after release");
    for (int pd = 0; pd < 2; ++pd) {
        select_pd(pd);
        api(xpu_wait(nullptr), "both PD completion fences");
    }
    for (auto &lane : lanes) {
        lane.source.stage(false);
        lane.destination.stage(false);
        const auto &got = lane.destination.observed;
        const auto &initial = lane.destination.initial;
        check(lane.source.initial == lane.source.observed, "unchanged complete source allocation");
        check(!std::memcmp(initial.data(), got.data(), page) && !std::memcmp(initial.data()+page+g.bytes, got.data()+page+g.bytes, page),
              "destination guards unchanged");
        check(!std::memcmp(lane.source.initial.data()+page, got.data()+page, g.bytes), "destination payload bytes");
    }
    std::printf("{\"event\":\"fabric_batch_verified\",\"owner\":%ld,\"generation\":%" PRIu64 ",\"round\":%u,"
                "\"calls\":%u,\"source_all_bytes\":true,\"destination_payload\":true,\"destination_guards\":true,"
                "\"completed_monotonic_ns\":%" PRIu64 "}\n", static_cast<long>(getpid()), g.generation, round, g.calls(), stamp());
}

void run(const Shape &g) {
    identify();
    std::vector<Lane> lanes;
    lanes.reserve(g.calls());
    for (int pd = 0; pd < 2; ++pd) {
        if (g.flow != "duplex" && g.flow.front()-'0' != pd) continue;
        for (unsigned ch = 0; ch < g.channels; ++ch) lanes.emplace_back(g, pd, ch);
    }
    std::vector<Region *> regions;
    regions.reserve(2*lanes.size());
    for (auto &lane : lanes) for (auto *next : {&lane.source, &lane.destination}) {
        next->open();
        for (const auto *prior : regions) check(next->end() <= prior->base() || prior->end() <= next->base(), "disjoint owned HBM ranges");
        regions.push_back(next);
    }
    for (unsigned round = 0; round < g.rounds; ++round) {
        check(route_is(g), "route before initialization");
        for (auto &lane : lanes) initialize(lane, g, round);
        batch(lanes, g, round);
    }
    for (const auto &lane : lanes) {
        char folder[40];
        std::snprintf(folder, sizeof folder, "s%dd%dc%u", lane.source.pd, lane.destination.pd, lane.channel);
        check(std::filesystem::create_directory(folder), "new per-channel output directory");
        const auto dir = std::filesystem::path(folder);
        const auto temp = dir/"y.tmp";
        auto *out = std::fopen(temp.c_str(), "wb");
        check(out && std::fwrite(lane.destination.observed.data()+page, 1, g.bytes, out) == g.bytes && !std::fclose(out) &&
              !std::rename(temp.c_str(), (dir/"y.bin").c_str()), "persist complete final payload");
    }
    for (auto it = regions.rbegin(); it != regions.rend(); ++it) (*it)->close();
    std::printf("{\"event\":\"fabric_pass\",\"owner\":%ld,\"generation\":%" PRIu64 ",\"route\":\"%s\",\"flow\":\"%s\","
                "\"channels\":%u,\"rounds\":%u,\"calls\":%u,\"bytes_per_call\":%zu,\"payload_bytes\":%zu,"
                "\"relay_per_leg_bytes\":%zu,\"guard_bytes_each\":%zu,\"released_regions\":%zu}\n",
                static_cast<long>(getpid()), g.generation, g.route_name.data(), g.flow.data(), g.channels, g.rounds,
                g.rounds*g.calls(), g.bytes, g.bytes*g.rounds*g.calls(), g.route == Route::host ? g.bytes*g.rounds*g.calls() : 0,
                page, regions.size());
}
}  // namespace

int main(int argc, char **argv) {
    if (setvbuf(stdout, nullptr, _IOLBF, 0)) refuse("line-buffered event stream");
    if (argc != 9 && argc != 10) refuse("usage: fabric9 ROUTE FLOW BYTES CHANNELS ROUNDS GENERATION LOCK1 LOCK2 [sync]");
    const std::string_view route(argv[1]), flow(argv[2]);
    const bool sync = argc == 10;
    const auto bytes = number(argv[3]), channels = number(argv[4]), rounds = number(argv[5]), generation = number(argv[6]);
    if ((route != "direct" && route != "edma" && route != "host") || (flow != "01" && flow != "10" && flow != "duplex") ||
        (sync && std::string_view(argv[9]) != "sync") || !bytes || bytes > max_payload || bytes%4 ||
        (route != "host" && bytes%page) || !channels || channels > max_channels || !rounds || rounds > max_rounds || !generation)
        refuse("route, flow, aligned payload, channels, rounds or generation");
    const Shape g{route == "direct" ? Route::direct : route == "edma" ? Route::edma : Route::host,
                  route, flow, size_t(bytes), unsigned(channels), unsigned(rounds), generation, sync};
    if (bytes*g.calls() > budget) refuse("aggregate payload budget");
    if (g.direct() || sync) {
        struct stat input{};
        if (fstat(STDIN_FILENO, &input) || !S_ISFIFO(input.st_mode)) refuse("controller pipe for go or per-round release");
    }
    verify_locks(number(argv[7]), number(argv[8]));
    if (!route_is(g)) refuse("reviewed direct and stub parameter state");
    try { run(g); } catch (...) { hold("owner exception"); }
}
