#include "raw9_common.inc"

#include <cerrno>
#include <ctime>
#include <unistd.h>

namespace {
unsigned long long monotonic_ns() {
    timespec stamp{};
    need(clock_gettime(CLOCK_MONOTONIC, &stamp) == 0, "CLOCK_MONOTONIC");
    return static_cast<unsigned long long>(stamp.tv_sec) * 1000000000ULL + stamp.tv_nsec;
}

void sleep_until(unsigned long long nanoseconds) {
    const timespec stamp{static_cast<time_t>(nanoseconds / 1000000000ULL),
                         static_cast<long>(nanoseconds % 1000000000ULL)};
    int rc;
    do rc = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &stamp, nullptr); while (rc == EINTR);
    api(rc, "absolute clock sleep");
}

unsigned long long release_time(unsigned pd, const char *path) {
    auto *ready = std::fopen("ready.tmp", "wb");
    need(ready && std::fprintf(ready, "{\"pd\":%u,\"pid\":%ld,\"ready_ns\":%llu}\n",
                               pd, static_cast<long>(getpid()), monotonic_ns()) > 0 &&
         !std::fclose(ready) && !std::rename("ready.tmp", "ready.json"), "publish readiness");
    const auto deadline = monotonic_ns() + 60000000000ULL;
    while (monotonic_ns() < deadline) {
        if (auto *release = std::fopen(path, "rb")) {
            unsigned long long target = 0;
            need(std::fscanf(release, "%llu", &target) == 1 && std::fgetc(release) == '\n' &&
                 std::fgetc(release) == EOF && !std::ferror(release) && !std::fclose(release), "read release");
            const auto observed = monotonic_ns();
            need(target == 0 || (observed < target && target < deadline), "release lookahead");
            return target;
        }
        need(errno == ENOENT, "open release");
        sleep_until(monotonic_ns() + 1000000ULL);
    }
    fail("release timeout");
}

void validate_resident(Region &program, Region &x, Region &w) {
    for (auto *immutable : {&program, &x, &w}) immutable->readback(true);
}

void validate_timed(Region &y, const std::vector<uint8_t> &gold) {
    const auto actual = y.readback(false);
    auto *out = std::fopen("y.timed.bin", "wb");
    need(out && std::fwrite(actual.data(), actual.size(), 1, out) == 1 && !std::fclose(out) &&
         !std::rename("y.timed.bin", "y.bin"), "timed result artifact");
    need(actual == gold, "all timed FP32 words");
}
}

int main(int argc, char **argv) {
    need(argc == 15, "argument count");
    const unsigned pd = number(argv[1]);
    need(pd < 2, "invalid raw9 geometry");
    const Shape shape{number(argv[6]), number(argv[7]), number(argv[8]), number(argv[9]),
                      number(argv[10]), number(argv[11]), number(argv[12]), number(argv[13])};
    shape.check();
    need(shape.reload == 0 && argv[14][0] == '/', "dual resident geometry and absolute barrier");
    auto code = load(argv[2], 0);
    need(code.size() % sizeof(uint32_t) == 0, "image extent");
    const size_t image_bytes = code.size();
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
    need(!std::rename("y.bin", "y.validation.f32"), "validation artifact");
    validate_resident(program, x, w);
    for (size_t i = 0; i < gold.size(); ++i) y.payload()[i] = gold[i] ^ 0x55;
    y.upload();

    const auto target = release_time(pd, argv[14]);
    unsigned long long started = 0, submitted = 0, completed = 0;
    if (target) {
        sleep_until(target);
        started = monotonic_ns();
        for (unsigned i = 0; i < shape.launches; ++i) submit(function, stream, pointers, shape);
        submitted = monotonic_ns();
        api(xpu_wait(stream), "explicit timed stream wait");
        completed = monotonic_ns();
        validate_timed(y, gold);
        validate_resident(program, x, w);
    }
    api(xpu_stream_destroy(stream), "stream destroy");
    for (auto it = regions.rbegin(); it != regions.rend(); ++it) api(xpu_free((*it)->device), "free");
    if (!target) {
        std::fprintf(stderr, "raw9 dual barrier cancelled\n");
        return 1;
    }
    const auto commands = static_cast<unsigned long long>(shape.launches) * shape.clusters * shape.slots * shape.repeats;
    const auto macs = commands * shape.m * shape.columns() * shape.k;
    std::printf("{\"event\":\"raw9_dual_arm\",\"pd\":%u,\"pid\":%ld,\"start_at_ns\":%llu,"
                "\"started_ns\":%llu,\"submitted_ns\":%llu,\"completed_ns\":%llu,\"timed_launches\":%u,"
                "\"commands\":%llu,\"macs\":%llu,\"image_bytes\":%zu,\"y_bytes\":%zu}\n",
                pd, static_cast<long>(getpid()), target, started, submitted, completed, shape.launches,
                commands, macs, image_bytes, gold.size());
    return 0;
}
