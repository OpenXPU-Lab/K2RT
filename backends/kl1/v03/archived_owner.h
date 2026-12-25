#ifndef K2RT_KL1_V03_ARCHIVED_OWNER_H
#define K2RT_KL1_V03_ARCHIVED_OWNER_H

#include "archived_xre.h"
#include <pthread.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Supplied by the window owner after independent device and stream admission.
 * pd is the plan's logical domain. sdk_device is that domain's XRE ordinal. */
typedef struct {
    uint32_t pd;
    int sdk_device;
    uint64_t generation, pci, model;
    XPUStream stream;
} k2rt_v03_archived_grant;

typedef struct {
    k2rt_v03_archived_grant grant;
    pthread_t thread;
    bool available, copy_uncertain, allocation_uncertain;
#ifdef K2RT_ENABLE_TIER9
    /* Set only for one synchronous Rust allocation on the owning thread. */
    bool allocating_workspace;
#endif
} k2rt_v03_archived_pd;

typedef struct {
    k2rt_v03_archived_pd pd[K2RT_V03_PDS];
    pthread_t thread;
    bool ready;
} k2rt_v03_archived_owner;

/* Use fresh zeroed storage and retain it on this thread through all Rust
 * closes. Initialization and table construction make no XRE calls. */
k2rt_status k2rt_v03_archived_owner_init(k2rt_v03_archived_owner*,
                                      const k2rt_v03_archived_grant*,size_t count,
                                      k2rt_v03_domains*);
/* Ownership of the supplied stream passes to Rust only on successful
 * k2rt_v03_take_domain, following its ordinary duplicate-owner semantics.
 * No stream is created, and the helper never frees the caller's storage. */
k2rt_status k2rt_v03_archived_owner_backend(k2rt_v03_archived_owner*,uint32_t pd,
                                         k2rt_backend_v1*);

#ifdef __cplusplus
}
#endif
#endif
