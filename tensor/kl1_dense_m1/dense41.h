/* SPDX-License-Identifier: Apache-2.0 */
#ifndef K2RT_DENSE41_H
#define K2RT_DENSE41_H
#include "k2rt41_op.h"
#include "provider.h"
#ifdef __cplusplus
extern "C" {
#endif
/* A borrowed binding on the owner's opening thread. No allocation or stream ownership.
 * acquire must resolve every live allocation and offset, verify immutable content/ranges,
 * generation and latest read IDs, reserve fresh writes atomically, and pin until finish.
 * Check all 256-aligned addresses, 36-bit and low-32-bit apertures and physical
 * disjointness in the owner. On false, leave no reservations. The image handle must
 * be bound from the manifest (including ELF, padded SHA, ABI and grid) at load time.
 * finish publishes all writes iff success. On failure invalidate and retain any
 * in-flight resources for owner retirement. These hooks must not throw. */
typedef struct {
    uint32_t size, pd;
    uint64_t owner, generation, kernel;
    k2rt_v04_session *native;
    const char *manifest_sha256;
    void *context;
    int (*acquire)(void *, const k2rt41_request_v1 *);
    void (*finish)(void *, const k2rt41_request_v1 *, int success);
    uint32_t retire;
} k2rt_dense_binding_v1;
/* Two pre-admitted handles on one stream. The nested binding pins the composite
 * manifest. Acquire must also check that Q matches X and W matches metadata.
 * P is writable internal workspace, separate from the published output. */
typedef struct {
    uint32_t size;
    k2rt_dense_binding_v1 fold;
    uint64_t product;
} k2rt_mac17_binding_v1;
int32_t k2rt_q5k_mac17_m1_v1(void *, const k2rt41_request_v1 *, k2rt41_stats_v1 *);
int32_t k2rt_bf16_m1_v1(void *, const k2rt41_request_v1 *, k2rt41_stats_v1 *);
int32_t k2rt_q4k_m1_v1(void *, const k2rt41_request_v1 *, k2rt41_stats_v1 *);
int32_t k2rt_iq4xs_m1_v1(void *, const k2rt41_request_v1 *, k2rt41_stats_v1 *);
int32_t k2rt_gdn_recurrent_m1_v1(void *, const k2rt41_request_v1 *, k2rt41_stats_v1 *);
int32_t k2rt_q6k_head_m1_v1(void *, const k2rt41_request_v1 *, k2rt41_stats_v1 *);
int32_t k2rt_hc_down_m1_v1(void *, const k2rt41_request_v1 *, k2rt41_stats_v1 *);
int32_t k2rt_q8_0_m1_v1(void *, const k2rt41_request_v1 *, k2rt41_stats_v1 *);
int32_t k2rt_q5k_q8k_m1_v1(void *, const k2rt41_request_v1 *, k2rt41_stats_v1 *);
int32_t k2rt_q6k_q8k_128_v1(void *, const k2rt41_request_v1 *, k2rt41_stats_v1 *);
#ifdef __cplusplus
}
#endif
#endif
