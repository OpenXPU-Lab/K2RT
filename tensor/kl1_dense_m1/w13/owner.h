/* SPDX-License-Identifier: Apache-2.0 */
#ifndef K2RT42_W13_OWNER_H
#define K2RT42_W13_OWNER_H
#include "../dense41.h"
#ifdef __cplusplus
extern "C" {
#endif
/* The owner verifies both image identities in images.csv before binding.
 * sum.kernel is the CL reduction. product is the W13 N64 SDNN handle.
 * acquire also verifies the two X planes and parameters belong together.
 * A successful finish publishes Y. P is a private, reusable scratch write. */
typedef struct {
    uint32_t size;
    k2rt_dense_binding_v1 sum;
    uint64_t product;
} k2rt42_w13_binding_v1;
#define K2RT42_W13_MANIFEST "cd6a1c1d83a3d7706bc80c9c9389e8552b5e9184096dc455730010a1cb25b170"
#define K2RT42_W13_NUMERIC "q40.w13.dual-a8.split.scaleZeroPositive.sum1.v1"
#define K2RT42_W13_IMPL "k2rt42_w13_n64_sum_m1"
int32_t k2rt42_w13_m1_v1(void *,const k2rt41_request_v1 *,k2rt41_stats_v1 *);
#ifdef __cplusplus
}
#endif
#endif
