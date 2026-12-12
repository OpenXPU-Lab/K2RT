#include "k2rt_native_wait.hpp"
#include "../admission/gate.h"
#include <cassert>
#include <sys/wait.h>

namespace {
constexpr char fake_bdf[] = "0000:02:00.0";
enum Mode { compete, permanent, occupied, other_error } mode = compete;
int marker;
int observed_busy = -1;
auto token = reinterpret_cast<k2rt_native_arena*>(&marker);
}

extern "C" k2rt_status k2rt_native_arena_open_kl1(uint64_t, k2rt_native_arena** out) {
    if (mode == other_error) return K2RT_NOMEM;
    if (mode == occupied) { *out = token; return K2RT_BUSY; }
    if (mode == permanent) return K2RT_BUSY;
    k2rt_admission::Gate gate;
    int rc = gate.acquire(fake_bdf);
    if (rc == K2RT_BUSY && observed_busy >= 0) {
        char byte = 'b';
        assert(write(observed_busy, &byte, 1) == 1);
        close(observed_busy);
        observed_busy = -1;
    }
    if (!rc) *out = token;
    return rc;
}

int main() {
    using namespace std::chrono;
    using clock = steady_clock;
    int signal[2], observed[2];
    assert(pipe(signal) == 0 && pipe(observed) == 0);
    pid_t holder = fork();
    assert(holder >= 0);
    if (!holder) {
        close(signal[0]);
        close(observed[1]);
        k2rt_admission::Gate gate;
        assert(gate.acquire(fake_bdf) == K2RT_OK);
        char byte = 'r';
        assert(write(signal[1], &byte, 1) == 1);
        assert(read(observed[0], &byte, 1) == 1 && byte == 'b');
        assert(gate.release() == K2RT_OK);
        _exit(0);
    }
    close(signal[1]);
    close(observed[0]);
    observed_busy = observed[1];
    char ready;
    assert(read(signal[0], &ready, 1) == 1 && ready == 'r');
    k2rt_native_arena* out = nullptr;
    unsigned attempts;
    assert(k2rt::native_arena_open_until(256, &out, clock::now()+seconds(2), attempts) == K2RT_OK);
    assert(out == token && attempts > 1);
    int child_status;
    assert(waitpid(holder, &child_status, 0) == holder && WIFEXITED(child_status) && !WEXITSTATUS(child_status));
    close(signal[0]);
    assert(k2rt::native_arena_open_until(256, &out, clock::now(), attempts) == K2RT_INVALID && !attempts);
    out = nullptr;
    mode = occupied;
    assert(k2rt::native_arena_open_until(256, &out, clock::now()+seconds(2), attempts) == K2RT_BUSY);
    assert(attempts == 1 && out == token);
    out = nullptr;
    mode = other_error;
    assert(k2rt::native_arena_open_until(256, &out, clock::now()+seconds(2), attempts) == K2RT_NOMEM);
    assert(attempts == 1 && !out);
    mode = permanent;
    assert(k2rt::native_arena_open_until(256, &out, clock::now()+milliseconds(12), attempts) == K2RT_BUSY);
    assert(attempts > 1 && !out);
}
