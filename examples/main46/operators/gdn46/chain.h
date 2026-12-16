/* SPDX-License-Identifier: Apache-2.0 */
#ifndef K2RT46_GDN_CHAIN_H
#define K2RT46_GDN_CHAIN_H
#include "provider.h"
#include "k2rt41_op.h"

#ifdef __cplusplus
extern "C" {
#endif

#define K2RT46_GDN_IMAGES_SHA256 "a0f3be13288d02deb18701f1734614785ebdfb84045d3a89206104e5fda9f2d4"

enum k2rt46_gdn_view_role {
    K2RT46_GDN_X, K2RT46_GDN_QKVZ, K2RT46_GDN_BA, K2RT46_GDN_MID, K2RT46_GDN_Y,
    K2RT46_GDN_LOW, K2RT46_GDN_META, K2RT46_GDN_BAW, K2RT46_GDN_W, K2RT46_GDN_SCALE,
    K2RT46_GDN_Q, K2RT46_GDN_SUMS, K2RT46_GDN_GAIN, K2RT46_GDN_AQ, K2RT46_GDN_ASC,
    K2RT46_GDN_VIEW_COUNT
};

enum k2rt46_gdn_image_role {
    K2RT46_GDN_ENC, K2RT46_GDN_EW, K2RT46_GDN_BETA, K2RT46_GDN_QUANT, K2RT46_GDN_OUT,
    K2RT46_GDN_IMAGE_COUNT
};
enum k2rt46_gdn_segment {
    K2RT46_GDN_FRONT = 1, K2RT46_GDN_BACK = 2,
    K2RT46_GDN_FRONT_COUNT = 3, K2RT46_GDN_BACK_COUNT = 2
};

/* Native id and backing byte capacity are resolved by the borrowing owner. */
typedef struct {
    uint32_t size, role, pd, reserved;
    uint64_t id, offset, bytes, allocation_bytes;
} k2rt46_gdn_view_v1;

typedef struct {
    uint32_t size, pd;
    const char *manifest_sha256;
    uint64_t kernels[K2RT46_GDN_IMAGE_COUNT];
} k2rt46_gdn_binding_v1;

/* Views may arrive in any order. out_capacity counts native records.
 * On success writes the requested segment; on failure leaves out untouched. */
int32_t k2rt46_gdn_build_v1(const k2rt46_gdn_binding_v1 *, const k2rt46_gdn_view_v1 *,
                           uint32_t view_count, uint32_t segment,
                           k2rt_v04_graph_command *out, uint32_t out_capacity);

#ifdef __cplusplus
}
#endif
#endif
