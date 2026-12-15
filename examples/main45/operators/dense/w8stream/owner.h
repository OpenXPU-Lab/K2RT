/* SPDX-License-Identifier: Apache-2.0 */
#ifndef K2RT44_W8STREAM_OWNER_H
#define K2RT44_W8STREAM_OWNER_H
#include "../dense41.h"

#ifdef __cplusplus
extern "C" {
#endif

#define K2RT44_W8STREAM_MANIFEST "6ec15179808fc45d7119f9e308cc50d38034be048286a78de3e9efeb4f20f402"
#define K2RT44_W8STREAM_IMPL "k2rt44_q8_0_w8_stream_m1"
#define K2RT44_W8STREAM_NUMERIC "q8_0.w8.k32.f16as.f32.ordered.stream.m1.v1"

enum k2rt44_w8stream_views {
    K2RT44_W8STREAM_X, K2RT44_W8STREAM_W, K2RT44_W8STREAM_D, K2RT44_W8STREAM_Q,
    K2RT44_W8STREAM_AS, K2RT44_W8STREAM_Y, K2RT44_W8STREAM_VIEW_COUNT
};

/* ordered.kernel is the pinned SDNN image; encoder is the pinned CL image.
 * The owning thread lends both handles and the existing native session.
 * acquire checks the two image bindings and the latest input write IDs,
 * admitted finite values, HD weight/scale tail, padding, and physical HBM
 * ownership, alignment and disjointness for every view. It reserves Q, AS,
 * and Y. AS is the private expanded F16 [K/32,32] workspace. On success
 * finish publishes Y only. Q and AS remain private.
 * See ../dense41.h for failure hooks and retirement responsibility. */
typedef struct {
    uint32_t size;
    k2rt_dense_binding_v1 ordered;
    uint64_t encoder;
} k2rt44_w8stream_binding_v1;

int32_t k2rt44_q8_0_w8_stream_m1_v1(void *, const k2rt41_request_v1 *, k2rt41_stats_v1 *);

#ifdef __cplusplus
}
#endif
#endif
