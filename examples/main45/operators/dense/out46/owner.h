/* SPDX-License-Identifier: Apache-2.0 */
#ifndef K2RT46_OUT_OWNER_H
#define K2RT46_OUT_OWNER_H
#include "dense41.h"

#ifdef __cplusplus
extern "C" {
#endif

#define K2RT46_OUT_MANIFEST "1e71ba20d7c426832c138cf5238e97c6bb28cfebafe24c5a47ff0828501c439e"
#define K2RT46_OUT_Q4_IMPL "k2rt46_q4k_gdn_out_m1"
#define K2RT46_OUT_Q6_IMPL "k2rt46_q6k_gdn_out_m1"
#define K2RT46_OUT_Q4_NUMERIC "q4_k.q8_k.w13.integer.k256.ordered.v1"
#define K2RT46_OUT_Q6_NUMERIC "q6_k.w8.k16.onchip.q6-quant.f32.m1.v1"

enum { K2RT46_OUT_Q4 = 1, K2RT46_OUT_Q6 = 2 };
enum { K2RT46_OUT_SUBMITTED = 2 };
enum k2rt46_out_q4_views {
    K2RT46_Q4_X, K2RT46_Q4_LOW, K2RT46_Q4_HEADER, K2RT46_Q4_UNIT, K2RT46_Q4_PARAMS,
    K2RT46_Q4_Q, K2RT46_Q4_AUX, K2RT46_Q4_P, K2RT46_Q4_Y, K2RT46_Q4_COUNT
};
enum k2rt46_out_q6_views {
    K2RT46_Q6_X, K2RT46_Q6_W, K2RT46_Q6_SCALE, K2RT46_Q6_Q, K2RT46_Q6_AS, K2RT46_Q6_Y, K2RT46_Q6_COUNT
};

/* front is encode for Q4 or quant for Q6. ordered.kernel is fold for Q4 or
 * onchip for Q6. w13 is the original SDNN handle for Q4 and zero for Q6.
 * acquire validates the manifest handles, paired packed weight planes, finite
 * admitted content, physical memory and live versions, and reserves the writes
 * on one exclusive borrowed stream. finish(1) publishes only Y. The owner keeps
 * all objects immutable until completion. active and before start at zero. */
typedef struct {
    uint32_t size, format;
    k2rt_dense_binding_v1 ordered;
    uint64_t front, w13;
    const k2rt41_request_v1 *active;
    k2rt_v04_report before;
} k2rt46_out_binding_v1;

/* Distinct from k2rt41_operator_v1. After SUBMITTED, the owner waits once on
 * the same PD and passes the status to complete. Only complete returns OK.
 * Neither endpoint waits, copies, binds, allocates, or closes. A failure with
 * an active lease invokes finish(0) and retires the binding. */
int32_t k2rt46_gdn_out_m1_submit_v1(k2rt46_out_binding_v1 *, const k2rt41_request_v1 *, k2rt41_stats_v1 *);
int32_t k2rt46_gdn_out_m1_complete_v1(k2rt46_out_binding_v1 *, const k2rt41_request_v1 *, int32_t wait_status);

#ifdef __cplusplus
}
#endif
#endif
