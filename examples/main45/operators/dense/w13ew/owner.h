/* SPDX-License-Identifier: Apache-2.0 */
#ifndef K2RT44_W13EW_OWNER_H
#define K2RT44_W13EW_OWNER_H
#include "../dense41.h"

#ifdef __cplusplus
extern "C" {
#endif

#define K2RT44_W13EW_MANIFEST "3cd4a104d2d04d8ea494fee1e092d65b24efa14f11a05bfbe876d7735af1a66c"
#define K2RT44_W13EW_IMPL "k2rt44_q4k_w13_ew_m1"
#define K2RT44_W13EW_NUMERIC "q4_k.w13.ew.k256.f32.ordered.m1.v1"

enum k2rt44_w13ew_views {
    K2RT44_W13EW_X, K2RT44_W13EW_LOW, K2RT44_W13EW_META, K2RT44_W13EW_Q,
    K2RT44_W13EW_SUMS, K2RT44_W13EW_GAIN, K2RT44_W13EW_Y, K2RT44_W13EW_VIEW_COUNT
};

/* ordered.kernel is the pinned fused EW SDNN image. encoder is the pinned CL
 * image. Both belong to the existing session and borrowing thread. acquire
 * verifies the bindings, packed input identity, valid range/epochs and all
 * physical HBM addresses. It reserves Q, SUMS, GAIN and Y. On success finish
 * publishes only Y. See ../dense41.h for the owner and retirement contract. */
typedef struct {
    uint32_t size;
    k2rt_dense_binding_v1 ordered;
    uint64_t encoder;
} k2rt44_w13ew_binding_v1;

int32_t k2rt44_q4k_w13_ew_m1_v1(void *, const k2rt41_request_v1 *, k2rt41_stats_v1 *);

#ifdef __cplusplus
}
#endif
#endif
