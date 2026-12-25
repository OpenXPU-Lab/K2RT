// Optional controller for the existing vector host's checked, timed batch.
#include <cerrno>
#include <cstdint>
#include <unistd.h>

namespace {
uint64_t coflow_release();
void coflow_report(uint64_t target, uint64_t start, uint64_t submitted, uint64_t completed);
}

#define VECTOR9_COFLOW
#define main vector9_host_main
#include "host.cpp"
#undef main

namespace {
const char *release_path = nullptr;
unsigned selected_pd = 0;

void sleep_until(uint64_t ns) {
    const timespec stamp{static_cast<time_t>(ns/1000000000), static_cast<long>(ns%1000000000)};
    int rc;
    do rc = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &stamp, nullptr); while (rc == EINTR);
    sdk(rc, "absolute clock sleep");
}

uint64_t coflow_release() {
    auto *ready = std::fopen("ready.tmp", "wb");
    require(ready && std::fprintf(ready, "{\"pd\":%u,\"pid\":%ld,\"ready_ns\":%llu}\n",
                                  selected_pd, static_cast<long>(getpid()), show(now())) > 0 &&
            !std::fclose(ready) && !std::rename("ready.tmp", "ready.json"), "publish vector readiness");
    const uint64_t deadline = now() + 60000000000ULL;
    while (now() < deadline) {
        if (auto *file = std::fopen(release_path, "rb")) {
            unsigned long long release = 0;
            require(std::fscanf(file, "%llu", &release) == 1 && std::fgetc(file) == '\n' && std::fgetc(file) == EOF &&
                    !std::ferror(file) && !std::fclose(file) && now() < release && release < deadline, "future batch release");
            sleep_until(release);
            return release;
        }
        require(errno == ENOENT, "open batch release");
        sleep_until(now() + 1000000);
    }
    fail("batch release timeout");
}

void coflow_report(uint64_t target, uint64_t start, uint64_t submitted, uint64_t completed) {
    std::printf("{\"event\":\"coflow_vector\",\"pd\":%u,\"pid\":%ld,\"start_at_ns\":%llu,"
                "\"started_ns\":%llu,\"submitted_ns\":%llu,\"completed_ns\":%llu}\n", selected_pd,
                static_cast<long>(getpid()), show(target), show(start), show(submitted), show(completed));
}
}

int main(int argc, char **argv) {
    require(argc == 14 && argv[13][0] == '/' && number(argv[7]) >= 2, "coflow host and absolute batch release");
    selected_pd = number(argv[1]);
    release_path = argv[13];
    return vector9_host_main(argc-1, argv);
}
