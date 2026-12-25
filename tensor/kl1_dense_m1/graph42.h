/* SPDX-License-Identifier: Apache-2.0 */
#ifndef K2RT_DENSE_GRAPH42_H
#define K2RT_DENSE_GRAPH42_H
#include "k2rt41_op.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Immutable storage shapes, owned by the library. The model loader must
 * verify the source and resident hashes before resolving a slot. */
typedef struct {
    const char *name, *dtype, *layout;
    uint64_t dims[2], strides[2], bytes;
    uint32_t access;
} k2rt42_storage_v1;
typedef struct {
    uint32_t size, k, n;
    const char *implementation, *numeric_contract, *manifest_sha256;
    k2rt41_operator_v1 op;
    k2rt42_storage_v1 storage[3]; /* weight, packed activation, output */
} k2rt42_projection_v1;
/* Exact full graph projections. NULL leaves the node on its existing path.
 * n is logical. HC down stores 272 words for 260 logical results. */
const k2rt42_projection_v1 *k2rt42_find_projection_v1(
    uint32_t k, uint32_t n, const char *dtype, const char *resident_layout);
/* Populate from three owner-resolved HBM views. No allocation, encoding or IO.
 * All view metadata, including shape, is checked before enqueue. */
int32_t k2rt42_run_projection_v1(void *binding,const k2rt42_projection_v1 *,
    const k2rt41_view_v1 *views,uint32_t count,k2rt41_stats_v1 *stats);
#ifdef __cplusplus
}
#endif
#endif
