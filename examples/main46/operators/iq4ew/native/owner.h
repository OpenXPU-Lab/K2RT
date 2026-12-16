/* SPDX-License-Identifier: Apache-2.0 */
#ifndef K2RT46_IQ4EW_OWNER_H
#define K2RT46_IQ4EW_OWNER_H
#include "dense41.h"

#define K2RT46_IQ4EW_MANIFEST "a7e3a7cc6704112d9b56b647c8f3c17d8a491fc6ec52a455423313c27fdd4608"
#define K2RT46_IQ4EW_IMPL "k2rt46_iq4xs_w8_ew_m1"
#define K2RT46_IQ4EW_NUMERIC "iq4xs.q8k.w8.k32-partial.k256-left-fold.m1.v1"

#ifdef __cplusplus
extern "C" {
#endif

enum k2rt46_iq4ew_views {
    K2RT46_IQ4EW_X,K2RT46_IQ4EW_W,K2RT46_IQ4EW_M,K2RT46_IQ4EW_Q,
    K2RT46_IQ4EW_GAIN,K2RT46_IQ4EW_Y,K2RT46_IQ4EW_VIEW_COUNT
};

/* The trusted owner acquires all six views on its opening thread, pins the
 * two code images by the composite manifest and admits Q8_K format/finite
 * domain plus the W and two-moment metadata lossless transform. It reserves Q/gain as scratch
 * and Y as unpublished output. A successful finish publishes only Y. */
typedef struct {
    uint32_t size;
    k2rt_dense_binding_v1 ordered;
    uint64_t encoder;
} k2rt46_iq4ew_binding_v1;

int32_t k2rt46_iq4xs_w8_ew_m1_v1(void *,const k2rt41_request_v1 *,k2rt41_stats_v1 *);

#ifdef __cplusplus
}
#endif
#endif
