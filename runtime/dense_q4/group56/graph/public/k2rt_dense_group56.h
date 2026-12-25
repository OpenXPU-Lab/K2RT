/* SPDX-License-Identifier: Apache-2.0 */
#ifndef K2RT_DENSE_GROUP56_H
#define K2RT_DENSE_GROUP56_H
#include "k2rt_dense_q4.h"
#ifdef __cplusplus
extern "C" {
#endif

enum { K2RT_GROUP_CAPTURE56=1, K2RT_GROUP_GU56=2, K2RT_GROUP_KV56=3 };
/* Contiguous F32 device tensors. Two outputs are in graph order. Both weight
 * refs and the lease are trusted same-build C++ borrows on the owner thread.
 * CAPTURE creates a snapshot in an empty caller lease. KV consumes that
 * snapshot. GU takes a null lease. No tensor pointer survives the graph. */
typedef struct {
    uint32_t op, rows, columns, reserved;
    uint64_t generation;
    void * lease;
    k2rt_dense_span_v1 x, y[2];
    k2rt_dense_weight_ref_v1 w[2];
} k2rt_dense_group56;

typedef struct {
    uint32_t major, minor, bytes, reserved;
    k2rt_status (*run)(k2rt_dense_q4 *, const k2rt_dense_group56 *);
} k2rt_dense_group56_api;

k2rt_status k2rt_dense_group56_get_api(const k2rt_request *, void *, uint32_t *);
#ifdef __cplusplus
}
#endif
#endif
