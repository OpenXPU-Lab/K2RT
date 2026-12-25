// SPDX-License-Identifier: Apache-2.0
// CPU-only test of the graph-side allocator and retained-token ledger.
#include "k2rt_dense_q4.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define GGML_ASSERT assert
struct ggml_backend_buffer_type {};
struct type_context {};
struct k2rt_dense_q4 {
    uint64_t next = 0, live = 0, retired = 0, size = 0;
    unsigned acquire_flags = 0, waits = 0;
    bool fail_retire = false, bad_view = false;
};

#include "k2rt-scratch.inc"

static k2rt_dense_q4_api_v12 mock() {
    k2rt_dense_q4_api_v12 r{};
    r.root_plan = [](uint64_t n, uint64_t * reserved) -> k2rt_status {
        *reserved = ((n + 255) & ~uint64_t(255)) + 512;
        return K2RT_OK;
    };
    r.root_acquire = [](k2rt_dense_q4 * s, uint64_t n, uint32_t flags, k2rt_dense_root_v1 * token) -> k2rt_status {
        assert(!s->live);
        s->size = n;
        s->acquire_flags = flags;
        s->live = ++s->next;
        *token = {7, s->live};
        return K2RT_OK;
    };
    r.root_view = [](k2rt_dense_q4 * s, const k2rt_dense_root_v1 * token, uint64_t off, uint64_t len,
                     k2rt_dense_span_v1 * out) -> k2rt_status {
        assert(token->id == s->live && len == s->size && !off);
        *out = {s->bad_view ? 4097U : 4096U, s->size, 0, 0, 0};
        return K2RT_OK;
    };
    r.root_retire = [](k2rt_dense_q4 * s, k2rt_dense_root_v1 * token) -> k2rt_status {
        assert(token->id == s->live);
        if (s->fail_retire) return K2RT_BACKEND;
        *token = {};
        s->live = 0;
        ++s->retired;
        return K2RT_OK;
    };
    r.root_fence = [](k2rt_dense_q4 * s) -> k2rt_status { ++s->waits; return K2RT_OK; };
    r.root_stats = [](k2rt_dense_q4 * s, k2rt_dense_root_stats_v1 * out) -> k2rt_status {
        *out = {};
        out->live_roots = s->live != 0;
        out->acquisitions = s->next;
        out->retirements = s->retired;
        return K2RT_OK;
    };
    return r;
}

int main() {
    unsetenv("K2RT_KL1_SCRATCH_MIB");
    assert(!K2Scratch::requested_capacity());
    setenv("K2RT_KL1_SCRATCH_MIB","80",1);
    assert(K2Scratch::requested_capacity() == (uint64_t(80) << 20));

    K2Scratch scratch;
    scratch.api = mock();
    k2rt_dense_q4 handle;
    k2rt_dense_root_v1 token{};
    void * address = nullptr;
    assert(scratch.take(&handle,13765632,token,address) && token.id && address == reinterpret_cast<void *>(4096));
    assert(handle.acquire_flags == K2RT_DENSE_ROOT_PRESSURE_FENCE);
    scratch.release(&handle,token);
    const auto ok = scratch.drain(&handle);
    assert(!scratch.error && !token.id && !ok.live_roots && ok.retirements == 1 && handle.waits == 1);

    assert(scratch.take(&handle,13765632,token,address));
    handle.fail_retire = true;
    scratch.release(&handle,token);
    assert(!token.id && scratch.retained[0].id == 2 && scratch.error == K2RT_BACKEND);
    assert(!scratch.take(&handle,13765632,token,address) && handle.next == 2);
    const auto held = scratch.drain(&handle);
    assert(held.live_roots == 1 && handle.waits == 1);
    handle.fail_retire = false;
    const auto closed = scratch.drain(&handle);
    assert(!scratch.retained[0].id && !closed.live_roots && closed.retirements == 2 && handle.waits == 2);
    assert(scratch.error == K2RT_BACKEND);

    scratch.error = 0;
    handle.bad_view = true;
    assert(!scratch.take(&handle,13765632,token,address) && scratch.error == K2RT_FAILED && !token.id);
    assert(handle.next == 3 && handle.retired == 3);
    std::puts("PASS scheduler scratch wrapper, aligned root and sticky retained-token recovery");
}
