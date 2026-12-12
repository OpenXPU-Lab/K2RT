#ifndef K2RT_NATIVE_ARENA_H
#define K2RT_NATIVE_ARENA_H
#include "k2rt_pool.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Trusted native clients in the opening process and thread. The external
 * queue is owned by the client. A range passed to a kernel stays pinned
 * until retire() and a successful external completion fence. The provider
 * transfers its private buffer backend to Rust. The external fence and its
 * user state must live through close. Never pass addresses to another PD. */
typedef struct k2rt_native_arena k2rt_native_arena;
typedef struct { uint64_t address, bytes, owner, id; } k2rt_native_range_v1;
typedef struct {
    k2rt_backend_v1 backend;
    int32_t (*complete_external)(void *user);
} k2rt_native_provider_v1;
typedef struct {
    uint64_t granted, reused, physical_allocs, peak_live, capacity;
    uint64_t live, retired, fences, pressure_fences, largest_free;
    int32_t last_sdk, failed;
} k2rt_native_stats_v1;
typedef struct {
    uint32_t major, minor, bytes, reserved;
    k2rt_status (*open)(const k2rt_native_provider_v1*,uint64_t,k2rt_native_arena**);
    k2rt_status (*take)(k2rt_native_arena*,uint64_t,uint64_t,k2rt_native_range_v1*);
    k2rt_status (*retire)(k2rt_native_arena*,k2rt_native_range_v1*);
    k2rt_status (*fence)(k2rt_native_arena*);
    k2rt_status (*stats)(k2rt_native_arena*,k2rt_native_stats_v1*);
    k2rt_status (*close)(k2rt_native_arena**);
} k2rt_native_arena_api_v1;
k2rt_status k2rt_native_arena_get_api(const k2rt_request*,void*,uint32_t*);
/* Selects the already-current, identity-checked K200 PD and registers its
 * XRE default queue as the external queue. The separate buffer backend stream
 * belongs to Rust. No application computation is submitted by this adapter. */
k2rt_status k2rt_native_arena_open_kl1(uint64_t,k2rt_native_arena**);
#ifdef __cplusplus
}
#endif
#endif
