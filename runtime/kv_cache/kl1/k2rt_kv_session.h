/* SPDX-License-Identifier: Apache-2.0 */
#ifndef K2RT_KV_SESSION_H
#define K2RT_KV_SESSION_H

#include "k2rt_flash.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Opt-in, one fixed contiguous causal sequence on the Dense owner thread.
 * generation comes from Flash.context. The caller binds one nonzero model
 * epoch to the exact weights, positional encoding and input conventions.
 * All input values must be finite after conversion to binary16.
 * Open can fence retired arena leases under capacity pressure. Close
 * completes pending work, validates guards, then retires the private
 * allocation. The caller can also reclaim it with Dense.root_fence. */
typedef struct {
    uint32_t bytes, layers, capacity, max_rows;
    uint32_t d, heads, kv_heads, write_dtype;
    float scale;
    uint32_t reserved;
    uint64_t generation;
    const void *common_runtime;
    uint64_t model_epoch;
} k2rt_kv_config_v1;

typedef struct {
    uint64_t row_bytes, plane_bytes, layer_bytes;
    uint64_t index_offset, mask_offset, root_bytes, reserved_bytes;
} k2rt_kv_plan_v1;

/* A mutation consumes exactly the current cursor. Never share across threads.
 * An error after allocation may leave a nonzero session for stats and close. */
typedef struct {
    uint64_t generation, session, revision;
    uint32_t committed, pending, next_layer, reserved;
} k2rt_kv_cursor_v1;

typedef struct {
    uint32_t bytes, layer, position, rows;
    uint64_t model_epoch;
    /* Existing managed roots, mutually disjoint. K,V are the new rows only,
     * contiguous [M,HK,D]. Q and Y follow the Flash59 view convention. */
    k2rt_flash_view_v1 q, k_new, v_new, y;
} k2rt_kv_step_v1;

typedef struct {
    uint64_t cold_bytes, k_writes, v_writes, written_bytes;
    uint64_t completed_layers, committed_batches, appended_rows, discarded_batches;
    uint64_t truncations, discarded_rows;
    int32_t first_error;
    uint32_t reserved;
} k2rt_kv_stats_v1;

typedef struct {
    uint32_t major, minor, bytes, reserved;
    k2rt_status (*plan)(const k2rt_kv_config_v1 *, k2rt_kv_plan_v1 *);
    k2rt_status (*open)(k2rt_dense_q4 *, const k2rt_kv_config_v1 *, k2rt_kv_cursor_v1 *);
    k2rt_status (*begin)(k2rt_dense_q4 *, k2rt_kv_cursor_v1 *, uint32_t position, uint32_t rows);
    k2rt_status (*layer)(k2rt_dense_q4 *, k2rt_kv_cursor_v1 *, const k2rt_kv_step_v1 *, k2rt_flash_result_v1 *);
    k2rt_status (*commit)(k2rt_dense_q4 *, k2rt_kv_cursor_v1 *);
    k2rt_status (*cancel)(k2rt_dense_q4 *, k2rt_kv_cursor_v1 *);
    k2rt_status (*truncate)(k2rt_dense_q4 *, k2rt_kv_cursor_v1 *, uint32_t keep);
    k2rt_status (*stats)(k2rt_dense_q4 *, const k2rt_kv_cursor_v1 *, k2rt_kv_stats_v1 *);
    k2rt_status (*close)(k2rt_dense_q4 *, k2rt_kv_cursor_v1 *);
} k2rt_kv_api_v1;

k2rt_status k2rt_kv_get_api(const k2rt_request *, void *, uint32_t *written);

#ifdef __cplusplus
}
#endif
#endif
