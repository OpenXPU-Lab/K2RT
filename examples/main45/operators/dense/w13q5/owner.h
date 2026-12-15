/* SPDX-License-Identifier: Apache-2.0 */
#ifndef K2RT45_W13Q5_OWNER_H
#define K2RT45_W13Q5_OWNER_H
#include "dense41.h"

#ifdef __cplusplus
extern "C" {
#endif

#define K2RT45_W13Q5_MANIFEST "c5cc91582f9431491929bb4e00f512c0b26fd779bc29ca071dea0864cd60d7ed"
#define K2RT45_W13Q5_IMPL "k2rt45_q5k_w13_k4_m1"
#define K2RT45_W13Q5_NUMERIC "q5_k.q8_k.w13.k4.k256.f32.ordered.m1.v1"

enum { K2RT45_W13Q5_QKVZ = 1, K2RT45_W13Q5_OUT = 2, K2RT45_W13Q5_SUBMITTED = 2 };
enum k2rt45_w13q5_views {
    K2RT45_W13Q5_X, K2RT45_W13Q5_LOW, K2RT45_W13Q5_HEADER, K2RT45_W13Q5_HIGH,
    K2RT45_W13Q5_UNIT, K2RT45_W13Q5_PARAMS, K2RT45_W13Q5_Q, K2RT45_W13Q5_AUX,
    K2RT45_W13Q5_SUBSET, K2RT45_W13Q5_P, K2RT45_W13Q5_Y, K2RT45_W13Q5_VIEW_COUNT
};

/* fold.kernel names the manifest CL fold for shape. encoder names the matching
 * CL encoder, product names the shared original W13 SDNN. An exclusive lease
 * covers all three validated image handles and the entire borrowed session
 * until completion. acquire checks live identities, finite admitted content,
 * physical ranges and the common origin of the three weight planes. It reserves
 * Q, AUX, SUBSET, P and Y atomically. finish(1) publishes only Y.
 * active and before are zero-initialized private state of the endpoint. */
typedef struct {
    uint32_t size, shape;
    k2rt_dense_binding_v1 fold;
    uint64_t encoder, product;
    const k2rt41_request_v1 *active;
    k2rt_v04_report before;
} k2rt45_w13q5_binding_v1;

/* Asynchronous entry separate from k2rt41_operator_v1. SUBMITTED means the
 * owner must issue one native wait on the same PD and pass its result to
 * complete. Request and binding metadata stay live and immutable meanwhile.
 * Neither function waits, copies, allocates, binds, or closes the session.
 * Only complete may return K2RT41_OK. A failed committed lease retires the
 * binding and calls finish(0); owner retains potentially in-flight resources. */
int32_t k2rt45_q5k_w13_k4_m1_submit_v1(k2rt45_w13q5_binding_v1 *, const k2rt41_request_v1 *, k2rt41_stats_v1 *);
int32_t k2rt45_q5k_w13_k4_m1_complete_v1(k2rt45_w13q5_binding_v1 *, const k2rt41_request_v1 *, int32_t wait_status);

#ifdef __cplusplus
}
#endif
#endif
