/* SPDX-License-Identifier: Apache-2.0 */
#ifndef K2RT_FLASH_H
#define K2RT_FLASH_H
#include "k2rt_dense_q4.h"

#ifdef __cplusplus
extern "C" {
#endif

enum { K2RT_FLASH_ROW58 = 1, K2RT_FLASH_F16 = 1, K2RT_FLASH_F32 = 2 };
enum { K2RT_FLASH_MANAGED = 1, K2RT_FLASH_BORROWED = 2 };
enum { K2RT_FLASH_Q = 0, K2RT_FLASH_K = 1, K2RT_FLASH_V = 2, K2RT_FLASH_MASK = 3, K2RT_FLASH_Y = 4 };

/* Shape screen only. A successful screen is not a placement or numeric receipt. */
static inline int k2rt_flash_row58_shape_v1(uint32_t d, uint32_t h, uint32_t hk, uint32_t m, uint32_t s) {
    return ((d == 128 && h == 16 && hk == 2) || (d == 64 && h == 32 && hk == 4)) &&
           m && m <= 129 && (s == 256 || s == 512
#if defined(K2RT_LONG59_V2) && K2RT_LONG59_V2 == 1
                  || s == 768 || s == 1024
#endif
                 );
}

typedef struct {
    uint64_t base, bytes, generation;
    uint32_t pd, reserved;
} k2rt_flash_external_v1;

typedef struct {
    uint32_t ne[4], nb[4];
    uint64_t offset, span_bytes; /* extent of this view, including stride gaps */
    uint32_t dtype, storage;
    k2rt_dense_root_v1 root;
    k2rt_flash_external_v1 external;
} k2rt_flash_view_v1;

/* Trusted same-process read-only borrow. The owner validates the actual
 * allocation, generation, PD and extent while the shared runtime mutex is
 * held. The callback must not enqueue, reenter, release or unwind. Nothing
 * is retained after probe/run returns. Borrowing is allowed only for reads. */
typedef k2rt_status (*k2rt_flash_validate_external_v1)(const void *, const k2rt_flash_external_v1 *);

typedef struct {
    uint32_t bytes, contract;
    uint64_t generation;
    const void *common_runtime;
    k2rt_flash_view_v1 views[5];
    float scale;
    uint32_t reserved;
    const void *borrow_owner;
    k2rt_flash_validate_external_v1 validate_external;
} k2rt_flash_desc_v1;

typedef struct {
    uint64_t query_rows, query_slices, key_blocks;
    uint64_t row_kernel_launches_expected; /* ROW58 graph, excludes packing and XDNN casts */
    uint64_t managed_views, borrowed_views;
    uint64_t q_copies_expected, kv_copies_expected, q_cast_calls_expected;
    uint32_t block, query_tile;
} k2rt_flash_plan_v1;

typedef struct {
    k2rt_flash_plan_v1 plan;
    uint64_t common_slices, workspace_hbm, workspace_l3;
} k2rt_flash_result_v1;

typedef struct {
    uint64_t attempted, completed, failed;
    uint64_t query_rows, common_slices, key_blocks;
    uint64_t row_kernel_launches_expected, workspace_hbm, workspace_l3;
    int32_t first_error;
    uint32_t reserved;
} k2rt_flash_stats_v1;

typedef struct {
    uint32_t major, minor, bytes, reserved;
    k2rt_status (*context)(k2rt_dense_q4 *, const void *common_runtime, uint64_t *generation);
    k2rt_status (*probe)(k2rt_dense_q4 *, const k2rt_flash_desc_v1 *, k2rt_flash_plan_v1 *);
    k2rt_status (*run)(k2rt_dense_q4 *, const k2rt_flash_desc_v1 *, k2rt_flash_result_v1 *);
    k2rt_status (*stats)(k2rt_dense_q4 *, const void *common_runtime, uint64_t generation, k2rt_flash_stats_v1 *);
} k2rt_flash_api_v1;

k2rt_status k2rt_flash_get_api(const k2rt_request *, void *, uint32_t *written);

#ifdef __cplusplus
}
#endif
#endif
