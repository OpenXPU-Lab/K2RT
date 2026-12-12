#ifndef K2RT_POOL_H
#define K2RT_POOL_H
#include "k2rt_buffer.h"
#ifdef __cplusplus
extern "C" {
#endif
/* One retained arena per buffer context. Never serialize handles or compare
 * VAs across owners/processes. Use the opening thread and the original DSO.
 * Buffer close revokes all leases and frees the backing once, only when idle.
 * A failed submit/wait can require buffer.drain before close. */
typedef struct {
    uint64_t owner, generation, id;
    uint32_t pd, reserved;
} k2rt_pool_lease_v1;
typedef struct {
    uint64_t owner, generation, serial, stream;
    uint32_t pd, reserved;
} k2rt_pool_ticket_v1;
typedef struct {
    uint64_t owner, generation, stream, capacity, free_bytes, largest_free;
    uint64_t pinned_bytes, deferred_bytes, peak_bytes;
    uint64_t requests, granted, reused, resident_hits, backing_allocs;
    uint64_t h2d_bytes, d2h_bytes;
    uint32_t pd, failed;
} k2rt_pool_stats_v1;
typedef struct {
    uint32_t major, minor, bytes, reserved;
    k2rt_status (*create)(k2rt_context*, uint64_t capacity);
    /* alignment is a power of two >=64. key==0, src==NULL for scratch.
     * Nonzero keys uniquely version immutable weights per owner. Supply src
     * only on first acquire (synchronous upload). Reopen by key with NULL.
     * One borrower at a time. Release retains the weights until evict/close.
     * requests counts valid acquire attempts including misses and pressure.
     * reused counts grants fully covered by prior physical suballocations. */
    k2rt_status (*acquire)(k2rt_context*, uint64_t bytes, uint64_t alignment,
                           uint64_t key, const void *src, k2rt_pool_lease_v1*);
    k2rt_status (*release)(k2rt_context*, k2rt_pool_lease_v1*);
    k2rt_status (*evict)(k2rt_context*, uint64_t key);
    /* Borrowed diagnostic VA, not an authorization to submit foreign work.
     * Payload is undefined before successful full upload. */
    k2rt_status (*view)(k2rt_context*, const k2rt_pool_lease_v1*, uint64_t offset,
                        uint64_t bytes, uint64_t *addr);
    /* Submit a complete scratch upload using owner staging. Release is legal
     * before wait but space cannot be reused until the SDK proves completion.
     * No stream overlap or external compute fence is implied. */
    k2rt_status (*submit)(k2rt_context*, const k2rt_pool_lease_v1*, const void*,
                          uint64_t bytes, k2rt_pool_ticket_v1*);
    k2rt_status (*wait)(k2rt_context*, const k2rt_pool_ticket_v1*);
    k2rt_status (*download)(k2rt_context*, const k2rt_pool_lease_v1*, uint64_t offset,
                            void *dst, uint64_t bytes);
    /* Host snapshot, available even while failed or pending. Counters count
     * successful copy callbacks. Consult buffer.query for completion/errors. */
    k2rt_status (*stats)(k2rt_context*, k2rt_pool_stats_v1*);
} k2rt_pool_api_v1;
k2rt_status k2rt_pool_get_api(const k2rt_request*, void *destination, uint32_t *written);
#ifdef __cplusplus
}
#endif
#endif
