#ifndef K2RT_POOL_PROVIDER_H
#define K2RT_POOL_PROVIDER_H
#include "k2rt_pool_compute.h"
/* Trusted backend extension only. Never return addresses to applications.
 * Callback borrows X,W,Y,Xmax,Wmax,Ymax payloads solely for one launch on
 * backend.stream. It may neither retain the array nor free the backing.
 * backend.wait(STREAM) must prove completion even on drain, or fail closed.
 * Provider is copied at open. backend.user outlives all outstanding work. */
struct k2rt_pool_provider_v1 {
    uint32_t major, bytes;
    k2rt_backend_v1 backend;
    int32_t (*submit)(void *user, uint64_t stream, uint32_t m, uint32_t n,
                      uint32_t k, const uint64_t addresses[6]);
};
#endif
