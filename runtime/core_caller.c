/* ABI negotiation, compatibility and unconfigured capabilities. */
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "k2rt_core.h"
#include "k2rt_redistribute.h"
#include "k2rt_buffer.h"
#include "k2rt_pool.h"
#include "k2rt_pool_compute.h"
#include "k2rt_pool_batch.h"
#include "k2rt_tensor_pool.h"
#include "k2rt_exchange.h"
#include "k2rt_card_plan.h"
#include "k2rt_dispatch.h"
#include "k2rt_queue.h"

#define VERIFY(bit, name, type) do { \
    type legacy, current; \
    k2rt_request r = {1,0,0,0,sizeof(type)}; \
    assert(core.capabilities & (bit)); \
    assert(name(&r, &legacy, &n) == K2RT_OK && n == sizeof(type)); \
    assert(core.query(bit, &r, &current, &n) == K2RT_OK && n == sizeof(type)); \
    assert(!memcmp(&current, &legacy, n)); \
    --r.table_capacity; \
    assert(core.query(bit, &r, &current, &n) == K2RT_VERSION && !n); \
    assert(!memcmp(&current, &legacy, sizeof(type))); \
} while (0)

int main(void) {
    k2rt_core_api_v1 core = {0};
    k2rt_request r = {1,0,0,0,sizeof(core)};
    uint32_t n = 99;
    assert(k2rt_core_get_api(NULL, &core, &n) == K2RT_INVALID && !n);
    r.reserved = 1;
    assert(k2rt_core_get_api(&r, &core, &n) == K2RT_INVALID && !n);
    r.reserved = 0;
    --r.table_capacity;
    assert(k2rt_core_get_api(&r, &core, &n) == K2RT_VERSION && !n && !core.query);
    ++r.table_capacity;
    assert(k2rt_core_get_api(&r, &core, &n) == K2RT_OK && n == sizeof(core));
    assert(core.bytes == sizeof(core) && core.major == 1 && !core.minor && !core.reserved);
    assert(core.query(0, &r, &core, &n) == K2RT_INVALID && !n);
    assert(core.query(3, &r, &core, &n) == K2RT_INVALID && !n);
    assert(core.query(1u<<31, &r, &core, &n) == K2RT_UNSUPPORTED && !n);
    assert(core.query(1, &r, &core, NULL) == K2RT_INVALID);
    VERIFY(K2RT_CORE_BUFFER, k2rt_buffer_get_api, k2rt_buffer_api_v1);
    VERIFY(K2RT_CORE_POOL, k2rt_pool_get_api, k2rt_pool_api_v1);
    VERIFY(K2RT_CORE_POOL_COMPUTE, k2rt_pool_compute_get_api, k2rt_pool_compute_api_v1);
    VERIFY(K2RT_CORE_POOL_BATCH, k2rt_pool_batch_get_api, k2rt_pool_batch_api_v1);
    VERIFY(K2RT_CORE_TENSOR_POOL, k2rt_tensor_pool_get_api, k2rt_tensor_pool_api_v1);
    VERIFY(K2RT_CORE_TENSOR_COPY, k2rt_tensor_copy_get_api, k2rt_tensor_copy_api_v1);
    VERIFY(K2RT_CORE_EXCHANGE, k2rt_exchange_get_api, k2rt_exchange_api_v1);
    VERIFY(K2RT_CORE_CARD_PLAN, k2rt_card_plan_get_api, k2rt_card_plan_api_v1);
    VERIFY(K2RT_CORE_Q, k2rt_q_get_api, k2rt_api_v1);
#ifdef WITHOUT_DISPATCH
    assert(!(core.capabilities & (K2RT_CORE_QUEUE | K2RT_CORE_DISPATCH)));
    assert(core.query(K2RT_CORE_QUEUE, &r, &core, &n) == K2RT_UNSUPPORTED && !n);
#else
    VERIFY(K2RT_CORE_DISPATCH, k2rt_dispatch_get_api, k2rt_dispatch_api_v1);
    VERIFY(K2RT_CORE_QUEUE, k2rt_queue_get_api, k2rt_queue_api_v1);
#endif
    puts("core ABI and compatibility tables agree");
    return 0;
}
