/* SPDX-License-Identifier: Apache-2.0 */
#ifndef K2RT_FFN57_H
#define K2RT_FFN57_H
#include "k2rt_dense_q4.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Synchronous. Same-build owner borrows only. Caller proves graph lifetimes.
 * io in X,Gate,Up,H,Y order. Never hold a borrowed handle across graph exit. */
typedef struct {
    uint32_t width, segmented, reuse_dead, reserved;
    uint64_t generation;
    void * glu;
    k2rt_dense_weight_ref_v1 weights[3];
    k2rt_dense_span_v1 io[5];
    k2rt_dense_root_v1 roots[5];
} k2rt_ffn57_view;
typedef struct {
    uint64_t generation;
    uint32_t hit, submitted, completed, waits, quant, generic, wave, glu;
} k2rt_ffn57_result;
/* Only OK + zero report permits fallback. */
__attribute__((visibility("default")))
k2rt_status k2rt_dense_ffn57_run(k2rt_dense_q4 *,const k2rt_ffn57_view *,k2rt_ffn57_result *);
#ifdef __cplusplus
}
#endif
#endif
