#include "k2rt_buffer.h"
#include "k2rt_dispatch.h"
#include "k2rt_pool.h"
#include "k2rt_queue.h"
#include "mock.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

_Static_assert(sizeof(k2rt_api_v1) == 96, "legacy graph ABI");
_Static_assert(sizeof(k2rt_buffer_api_v1) == 96, "legacy buffer ABI");
_Static_assert(sizeof(k2rt_pool_api_v1) == 88, "legacy pool ABI");
_Static_assert(sizeof(k2rt_dispatch_api_v1) == 32, "legacy dispatch ABI");
_Static_assert(sizeof(k2rt_queue_api_v1) == 48, "legacy queue ABI");
_Static_assert(sizeof(k2rt_state_v1) == 80, "legacy state ABI");

#define BIND(table, fn) do {                                      \
    const k2rt_request req = {1, 0, 0, 0, sizeof(table)};           \
    uint32_t written = 0;                                        \
    assert(fn(&req, &table, &written) == K2RT_OK);                 \
    assert(written == sizeof(table) && written == table.bytes);  \
    assert(table.major == 1 && table.minor == 0);                  \
} while (0)

int main(void) {
    k2rt_api_v1 graph;
    k2rt_buffer_api_v1 buffer;
    k2rt_pool_api_v1 pool;
    k2rt_queue_api_v1 queue;
    k2rt_dispatch_api_v1 dispatch;
    BIND(graph, k2rt_q_get_api);
    BIND(buffer, k2rt_buffer_get_api);
    BIND(pool, k2rt_pool_get_api);
    BIND(queue, k2rt_queue_get_api);
    BIND(dispatch, k2rt_dispatch_get_api);

    Mock mock = {0};
    const k2rt_backend_v1 backend = mock_backend(&mock, 0);
    k2rt_context *ctx = NULL;
    assert(buffer.open(&backend, &ctx) == K2RT_OK);
    uint64_t id = 0;
    const uint8_t source[4] = {1, 2, 3, 4};
    uint8_t readback[sizeof(source)] = {0};
    assert(buffer.alloc(ctx, sizeof(source), &id) == K2RT_OK);
    assert(buffer.upload(ctx, id, 0, source, sizeof(source)) == K2RT_OK);
    assert(buffer.download(ctx, id, 0, readback, sizeof(readback)) == K2RT_OK);
    assert(memcmp(source, readback, sizeof(source)) == 0);
    assert(buffer.release(ctx, &id) == K2RT_OK && !id);
    assert(pool.create(ctx, 64) == K2RT_OK);
    k2rt_pool_lease_v1 lease;
    assert(pool.acquire(ctx, sizeof(source), 64, 1, source, &lease) == K2RT_OK);
    assert(pool.download(ctx, &lease, 0, readback, sizeof(readback)) == K2RT_OK);
    assert(memcmp(source, readback, sizeof(source)) == 0);
    assert(pool.release(ctx, &lease) == K2RT_OK);
    k2rt_state_v1 state;
    assert(buffer.close(&ctx, &state) == K2RT_OK && !ctx && state.consumed);
    assert(mock.allocations == 2 && mock.releases == 2 && mock.destroys == 1);
    puts("PASS legacy-header binary negotiated graph/buffer/pool/dispatch/queue and ran buffer/pool lifecycle");
    return 0;
}
