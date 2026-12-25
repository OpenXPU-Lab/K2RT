#pragma once
#include "k2rt_pool.h"
#ifdef __cplusplus
extern "C" {
#endif
/* One physical owner for the lifetime of a session. FP16 input and output,
 * contiguous row-major [M,K] and [M,N]. Weights are immutable [N,K] signed
 * int8 rows, paired with FP32 row absmax[N]. The session retains no host
 * weight pointer. Use from the opening process and thread only. */
typedef struct k2rt_w8_session k2rt_w8_session;
typedef struct {
    k2rt_pool_stats_v1 pool;
    uint64_t uploads, weight_bytes, linear, gated, submit_ns, wait_ns, waits;
    uint64_t upload_calls, download_calls, upload_ns, download_ns;
} k2rt_w8_stats_v1;
int k2rt_w8_open_v1(k2rt_w8_session **out, uint32_t ordinal, uint32_t pd, uint64_t arena_bytes);
int k2rt_w8_weight_v1(k2rt_w8_session*, int id, const int8_t*, const float*, int n, int k);
int k2rt_w8_evict_v1(k2rt_w8_session*, int id);
int k2rt_w8_linear_v1(k2rt_w8_session*, int id, const void*, void*, int m, int n, int k);
/* W1[2*inner,K] = concat(gate,up). W2[K,inner]. */
int k2rt_w8_gated_v1(k2rt_w8_session*, int first, int second, const void*, void*, int m, int k, int inner);
int k2rt_w8_stats_get_v1(k2rt_w8_session*, k2rt_w8_stats_v1*);
int k2rt_w8_close_v1(k2rt_w8_session**);
#ifdef __cplusplus
}
#endif
