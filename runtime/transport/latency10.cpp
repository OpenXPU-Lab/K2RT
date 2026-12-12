// SPDX-License-Identifier: Apache-2.0
// Owned HBM only. Reuse the admitted fabric9 identity, lease, and XRE helpers.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wreturn-type"
#define main fabric9_reference_entry
#include "../../tensor/kl1_fabric9/fabric.cpp"
#undef main
#pragma GCC diagnostic pop

#include <string>

namespace {
struct TransferCall {
    uint64_t begin = 0, end = 0;
    size_t offset = 0, bytes = 0;
    int status = 0;
};

struct CopyLane {
    CopyLane(const Shape &shape, int pd, size_t calls) : lane(shape, pd, 0), records(calls) {}
    Lane lane;
    std::vector<TransferCall> records;
};

void issue(CopyLane &slot, const Shape &shape, size_t packet) {
    auto &lane = slot.lane;
    for (size_t chunk = 0; chunk < slot.records.size(); ++chunk) {
        const size_t offset = chunk*packet;
        auto *src = static_cast<unsigned char *>(lane.source.payload()) + offset;
        auto *dst = static_cast<unsigned char *>(lane.destination.payload()) + offset;
        select_pd(lane.source.pd);
        TransferCall call{stamp(), 0, offset, packet, 0};
        if (shape.route == Route::host) {
            api(xpu_memcpy(lane.staging.data(), src, packet, XPU_DEVICE_TO_HOST), "relay D2H submission");
            api(xpu_wait(nullptr), "relay D2H fence");
            select_pd(lane.destination.pd);
            api(xpu_memcpy(dst, lane.staging.data(), packet, XPU_HOST_TO_DEVICE), "relay H2D submission");
            api(xpu_wait(nullptr), "relay H2D fence");
        } else {
            call.status = xpu_memcpy_peer(lane.destination.pd, dst, lane.source.pd, src, packet);
        }
        call.end = stamp();
        slot.records[chunk] = call;
        api(call.status, "peer completion uncertain");
        check(call.end > call.begin, "nonpositive copy interval");
    }
}

void write_bytes(const std::filesystem::path &name, const std::vector<unsigned char> &bytes) {
    std::FILE *file = std::fopen(name.c_str(), "wbx");
    check(file && std::fwrite(bytes.data(), 1, bytes.size(), file) == bytes.size() &&
          !std::fclose(file), "capture complete allocation bytes");
}

void report_calls(const Shape &shape, const CopyLane &slot, unsigned round) {
    const auto &lane = slot.lane;
    for (const auto &c : slot.records) {
        std::printf("{\"event\":\"latency_call\",\"owner\":%ld,\"generation\":%" PRIu64
                    ",\"round\":%u,\"source_pd\":%d,\"destination_pd\":%d,\"offset\":%zu,\"bytes\":%zu,"
                    "\"source_addr\":\"0x%" PRIxPTR "\",\"destination_addr\":\"0x%" PRIxPTR
                    "\",\"start_ns\":%" PRIu64 ",\"end_ns\":%" PRIu64 "}\n",
                    static_cast<long>(getpid()), shape.generation, round, lane.source.pd, lane.destination.pd,
                    c.offset, c.bytes, lane.source.base()+page+c.offset, lane.destination.base()+page+c.offset,
                    c.begin, c.end);
    }
}

void collect(const Shape &shape, CopyLane &slot, unsigned round) {
    auto &lane = slot.lane;
    lane.source.stage(false);
    lane.destination.stage(false);
    const auto path = std::filesystem::path("round-" + std::to_string(round)) /
                      ("pd" + std::to_string(lane.source.pd));
    check(std::filesystem::create_directory(path), "new per-lane capture");
    write_bytes(path/"source-in.bin", lane.source.initial);
    write_bytes(path/"destination-in.bin", lane.destination.initial);
    write_bytes(path/"source-out.bin", lane.source.observed);
    write_bytes(path/"destination-out.bin", lane.destination.observed);
    const auto &initial = lane.destination.initial;
    const auto &observed = lane.destination.observed;
    check(lane.source.initial == lane.source.observed &&
          !std::memcmp(lane.source.initial.data()+page, observed.data()+page, shape.bytes) &&
          !std::memcmp(initial.data(), observed.data(), page) &&
          !std::memcmp(initial.data()+page+shape.bytes, observed.data()+page+shape.bytes, page),
          "complete source, exact payload and guards");
}

void await_capture_review(unsigned round) {
    std::array<char,32> received{}, expected{};
    std::snprintf(expected.data(), expected.size(), "verified %u\n", round);
    check(std::fgets(received.data(), received.size(), stdin) && !std::strcmp(received.data(), expected.data()),
          "independent capture review missing");
}

void latency_run(const Shape &shape, size_t packet) {
    identify();
    std::vector<CopyLane> lanes;
    lanes.reserve(shape.calls());
    for (int pd = 0; pd < 2; ++pd)
        if (shape.flow == "duplex" || shape.flow.front()-'0' == pd)
            lanes.emplace_back(shape, pd, shape.bytes/packet);
    std::vector<Region *> regions;
    for (auto &slot : lanes) for (auto *region : {&slot.lane.source, &slot.lane.destination}) {
        region->open();
        for (const auto *prior : regions)
            check(region->end() <= prior->base() || prior->end() <= region->base(), "disjoint leases");
        regions.push_back(region);
    }

    std::mutex mutex;
    std::condition_variable changed;
    unsigned ready = 0, epoch = 0, finished = 0;
    bool stop = false;
    std::vector<std::thread> workers;
    workers.reserve(lanes.size());
    for (auto &slot : lanes) {
        try {
            workers.emplace_back([&, lane = &slot] {
                select_pd(lane->lane.source.pd);
                std::unique_lock<std::mutex> lock(mutex);
                ++ready;
                changed.notify_all();
                unsigned previous = 0;
                for (;;) {
                    changed.wait(lock, [&] { return stop || epoch != previous; });
                    if (stop) return;
                    previous = epoch;
                    lock.unlock();
                    issue(*lane, shape, packet);
                    lock.lock();
                    ++finished;
                    changed.notify_all();
                }
            });
        } catch (...) { hold("create persistent transfer worker"); }
    }
    {
        std::unique_lock<std::mutex> lock(mutex);
        changed.wait(lock, [&] { return ready == lanes.size(); });
    }
    for (unsigned round = 0; round < shape.rounds; ++round) {
        check(route_is(shape), "route before initialization");
        for (auto &slot : lanes) {
            auto fixture = shape;
            if (slot.lane.source.pd) fixture.generation ^= UINT64_C(0x4dc32db874bc4132);
            initialize(slot.lane, fixture, round);
        }
        check(route_is(shape), "route before issue");
        std::unique_lock<std::mutex> lock(mutex);
        finished = 0;
        const auto dispatch = stamp();
        ++epoch;
        changed.notify_all();
        changed.wait(lock, [&] { return finished == lanes.size(); });
        const auto returned = stamp();
        lock.unlock();
        auto first = returned, last = dispatch;
        for (const auto &slot : lanes) {
            report_calls(shape, slot, round);
            first = std::min(first, slot.records.front().begin);
            last = std::max(last, slot.records.back().end);
        }
        check(route_is(shape) && dispatch <= first && first < last && last <= returned, "batch interval");
        std::printf("{\"event\":\"latency_return\",\"owner\":%ld,\"generation\":%" PRIu64
                    ",\"round\":%u,\"dispatch_ns\":%" PRIu64 ",\"first_ns\":%" PRIu64
                    ",\"last_ns\":%" PRIu64 ",\"joined_ns\":%" PRIu64 "}\n",
                    static_cast<long>(getpid()), shape.generation, round, dispatch, first, last, returned);
        await_release(round);
        check(route_is(shape), "route before readback");
        for (int pd = 0; pd < 2; ++pd) {
            select_pd(pd);
            api(xpu_wait(nullptr), "both PD completion fences");
        }
        check(std::filesystem::create_directory("round-" + std::to_string(round)), "new round capture");
        for (auto &slot : lanes) collect(shape, slot, round);
        std::printf("{\"event\":\"latency_verified\",\"owner\":%ld,\"generation\":%" PRIu64
                    ",\"round\":%u,\"completed_ns\":%" PRIu64 "}\n",
                    static_cast<long>(getpid()), shape.generation, round, stamp());
        await_capture_review(round);
    }
    {
        std::lock_guard<std::mutex> lock(mutex);
        stop = true;
    }
    changed.notify_all();
    for (auto &worker : workers) worker.join();
    for (auto it = regions.rbegin(); it != regions.rend(); ++it) (*it)->close();
    std::printf("{\"event\":\"latency_pass\",\"owner\":%ld,\"generation\":%" PRIu64
                ",\"released_regions\":%zu}\n", static_cast<long>(getpid()), shape.generation, regions.size());
}
}  // namespace

int main(int argc, char **argv) {
    if (setvbuf(stdout, nullptr, _IOLBF, 0) || argc != 10)
        refuse("usage: latency10 ROUTE FLOW TOTAL PACKET ROUNDS GENERATION LOCK1 LOCK2 host-authorized|driver");
    const std::string_view route(argv[1]), flow(argv[2]), authorization(argv[9]);
    const auto total = number(argv[3]), packet = number(argv[4]), rounds = number(argv[5]), gen = number(argv[6]);
    if ((route != "direct" && route != "edma" && route != "host") ||
        (flow != "01" && flow != "10" && flow != "duplex") || !gen || !rounds || rounds > 9 ||
        !total || total > 256*1024 || !packet || total%packet || total/packet > 16 || packet%4 ||
        (route != "host" && packet%page) || (route == "host" ? authorization != "host-authorized" : authorization != "driver"))
        refuse("route authorization or bounded transfer shape");
    Shape shape{route == "direct" ? Route::direct : route == "edma" ? Route::edma : Route::host,
                route, flow, size_t(total), 1, unsigned(rounds), gen, false};
    struct stat input{};
    if (fstat(STDIN_FILENO, &input) || !S_ISFIFO(input.st_mode))
        refuse("completion and capture review require controller pipe");
    verify_locks(number(argv[7]), number(argv[8]));
    if (!route_is(shape)) refuse("verified direct and stub state required");
    try { latency_run(shape, size_t(packet)); } catch (...) { hold("worker exception"); }
}
