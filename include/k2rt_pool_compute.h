#ifndef K2RT_POOL_COMPUTE_H
#define K2RT_POOL_COMPUTE_H
#include "k2rt_pool.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Row-major X[m,k] @ W[n,k]^T -> Y[m,n]. Six distinct live leases.
 * X, W are signed bytes. Y and the three 4-word maxima are float32.
 * Each lease length must equal its payload plus guard_bytes on EACH side.
 * Guards are either 0 or 256. W and w_max must be resident. Y and y_max
 * must be scratch. Initialize every lease in full before use, except that
 * unguarded Y may be new. Callers own all leases throughout the call. */
typedef struct {
    uint32_t m, n, k, guard_bytes;
    k2rt_pool_lease_v1 x, w, y, x_max, w_max, y_max;
} k2rt_pool_fc_i8_v1;
typedef struct k2rt_pool_provider_v1 k2rt_pool_provider_v1;
typedef struct {
    uint32_t major, minor, bytes, reserved;
    /* Trusted backend factory only. Provider layout is in provider.h. */
    k2rt_status (*open)(const k2rt_pool_provider_v1*, k2rt_context**);
    /* Success includes the owner's explicit stream wait. A launch or
     * wait error retires the owner. Use buffer.query/drain/close. Never
     * reuse or release a lease while its stream is quarantined. */
    k2rt_status (*fc_i8)(k2rt_context*, const k2rt_pool_fc_i8_v1*);
} k2rt_pool_compute_api_v1;
k2rt_status k2rt_pool_compute_get_api(const k2rt_request*, void*, uint32_t*);
/* Provided by the separately linked KL1 adapter. Use pool.create next,
 * then pool.acquire/submit/wait and fc_i8. pool.view is disabled. */
k2rt_status k2rt_pool_compute_open_kl1(uint32_t pd, k2rt_context **out);
#ifdef __cplusplus
}
#endif
#endif
