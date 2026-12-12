/* Verify stable pooled view ownership while earlier arena blocks move. */
#include "k2rt_exchange.h"
#include "mock.h"
#include <assert.h>
#include <stdio.h>

static void negotiate(k2rt_status (*get)(const k2rt_request *, void *, uint32_t *),
                      void *api, uint32_t size) {
    const k2rt_request request = {1, 0, 0, 0, size};
    uint32_t written = 0;
    assert(get(&request, api, &written) == K2RT_OK && written == size);
}

static int32_t inspect(void *user, uint64_t address, const k2rt_exchange_info_v1 *info) {
    assert(info->span_offset == 20 && info->span_bytes == 9);
    assert(*mock_bytes(user, address, 1) == 29);
    assert(*mock_bytes(user, address - 8, 1) == 21);
    return -31;
}

int main(void) {
    k2rt_buffer_api_v1 buffer;
    k2rt_pool_api_v1 pool;
    k2rt_exchange_api_v1 exchange;
    negotiate(k2rt_buffer_get_api, &buffer, sizeof(buffer));
    negotiate(k2rt_pool_get_api, &pool, sizeof(pool));
    negotiate(k2rt_exchange_get_api, &exchange, sizeof(exchange));

    Mock mock = {0};
    const k2rt_backend_v1 backend = mock_backend(&mock, 1);
    k2rt_context *owner = NULL;
    assert(buffer.open(&backend, &owner) == K2RT_OK);
    assert(pool.create(owner, 320) == K2RT_OK);

    k2rt_pool_lease_v1 blocks[5] = {0};
    for (size_t i = 0; i < 5; ++i)
        assert(pool.acquire(owner, 64, 64, 0, NULL, &blocks[i]) == K2RT_OK);
    unsigned char source[64];
    for (size_t i = 0; i < sizeof(source); ++i) source[i] = i + 1;
    k2rt_pool_ticket_v1 ticket;
    assert(pool.submit(owner, &blocks[3], source, sizeof(source), &ticket) == K2RT_OK);
    assert(pool.wait(owner, &ticket) == K2RT_OK);

    const k2rt_exchange_layout_v1 layout = {
        .dtype = K2RT_EXCHANGE_U8, .rank = 2, .offset = 28,
        .shape = {3, 7}, .strides = {-4, 0},
    };
    k2rt_exchange_view producer = 0, consumer = 0;
    assert(exchange.borrow_pool(owner, &blocks[3], &layout, &producer) == K2RT_OK);
    assert(pool.release(owner, &blocks[3]) == K2RT_OK);
    for (size_t i = 0; i < 3; ++i)
        assert(pool.release(owner, &blocks[i]) == K2RT_OK);
    assert(pool.acquire(owner, 192, 64, 0, NULL, &blocks[0]) == K2RT_OK);
    assert(exchange.retain(owner, producer, &consumer) == K2RT_OK);
    assert(exchange.release(owner, &producer) == K2RT_OK);
    assert(pool.acquire(owner, 64, 64, 0, NULL, &blocks[1]) == K2RT_NOMEM);
    int32_t observed = 0;
    assert(exchange.with_address(owner, consumer, inspect, &mock, &observed) == K2RT_OK);
    assert(observed == -31 && mock.uploads == 1 && mock.downloads == 0 && mock.launches == 0);
    assert(exchange.release(owner, &consumer) == K2RT_OK);
    assert(pool.acquire(owner, 64, 64, 0, NULL, &blocks[1]) == K2RT_OK);
    assert(pool.release(owner, &blocks[0]) == K2RT_OK);
    assert(pool.release(owner, &blocks[1]) == K2RT_OK);
    assert(pool.release(owner, &blocks[4]) == K2RT_OK);
    k2rt_pool_stats_v1 stats;
    assert(pool.stats(owner, &stats) == K2RT_OK && stats.free_bytes == 320 && stats.largest_free == 320);
    k2rt_state_v1 state;
    assert(buffer.close(&owner, &state) == K2RT_OK && state.consumed && !owner);
    assert(mock.allocations == 1 && mock.releases == 1 && mock.destroys == 1);
    puts("PASS pooled exchange backing survives sorted arena compaction and insertion");
}
