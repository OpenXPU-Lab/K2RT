/* SPDX-License-Identifier: Apache-2.0 */
#ifndef K2RT45_IQ4_OWNER_H
#define K2RT45_IQ4_OWNER_H
#include "dense41.h"

#define K2RT45_IQ4_MANIFEST "402be0f528b582bbbb0a9dc6ba50fd77ec64e350be68c3d66267e54ef8c4a057"
#define K2RT45_IQ4_IMPL "k2rt45_iq4xs_w8_m1"
#define K2RT45_IQ4_NUMERIC "iq4xs.q8k.w8.k32-partial.k256-left-fold.m1.v1"

#ifdef __cplusplus
extern "C" {
#endif

enum k2rt45_iq4_views {
    K2RT45_IQ4_X,K2RT45_IQ4_W,K2RT45_IQ4_S,K2RT45_IQ4_D,K2RT45_IQ4_Q,
    K2RT45_IQ4_GAIN,K2RT45_IQ4_P,K2RT45_IQ4_Y,K2RT45_IQ4_VIEW_COUNT
};

/* The trusted owner acquires all eight views on its opening thread, pins the
 * three code images by the composite manifest and admits Q8_K format/finite
 * domain plus the W/S/D lossless transform. It reserves Q/gain/P as scratch
 * and Y as unpublished output. A successful finish publishes only Y. */
typedef struct {
    uint32_t size;
    k2rt_dense_binding_v1 ordered;
    uint64_t encoder;
    uint64_t fold;
} k2rt45_iq4_binding_v1;

int32_t k2rt45_iq4xs_w8_m1_v1(void *,const k2rt41_request_v1 *,k2rt41_stats_v1 *);

#ifdef __cplusplus
}
#endif
#endif
