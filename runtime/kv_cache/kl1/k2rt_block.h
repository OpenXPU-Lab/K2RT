/* SPDX-License-Identifier: Apache-2.0 */
#ifndef K2RT_BLOCK_H
#define K2RT_BLOCK_H
#include "k2rt_gqa.h"

#ifdef __cplusplus
extern "C" {
#endif

/* A plain dense transformer layer. QKV and the four other projections
 * must be distinct Q4_0 uploads. Each norm is a host F32 vector with
 * norm_width values and may be released once open returns. A residual
 * scale of zero describes the absence of a scale node. */
typedef struct {
    k2rt_gqa_layer_v1 attention;
    k2rt_gqa_weight_v1 o, gate, up, down;
    const float *attn_norm, *ffn_norm;
    uint32_t norm_width, ffn_width;
    float attn_eps, ffn_eps, attn_residual, ffn_residual;
} k2rt_block_layer_v1;

/* All offsets are bytes. h = 4*D*H*max_rows, j = 4*D*HK*max_rows,
 * w = 4*max_ffn_width*max_rows. Scratch belongs to the caller's Dense
 * owner and can be reused by the next layer. Norm vectors follow the
 * KV private mask in the same protected allocation. */
typedef struct {
    k2rt_kv_plan_v1 kv;
    uint64_t norm_bytes, private_bytes, private_reserved;
    uint64_t h, j, w, scratch_bytes, scratch_reserved;
} k2rt_block_plan_v1;

typedef struct {
    k2rt_dense_root_v1 root;
    uint64_t offset;
} k2rt_block_region_v1;

enum { K2RT_BLOCK_ALL_ROWS=0, K2RT_BLOCK_LAST_ROW=1 };
typedef struct {
    uint32_t bytes, layer, position, rows;
    uint32_t selection, reserved;
    uint64_t model_epoch;
    k2rt_block_region_v1 x, scratch, y;
} k2rt_block_request_v1;

typedef struct {
    uint32_t started, norms, projections, residuals;
    uint32_t swiglu, complete, output_rows, reserved;
    k2rt_gqa_progress_v1 attention;
    k2rt_flash_result_v1 flash;
} k2rt_block_progress_v1;

/* plan checks dimensions and scalar contracts only. open validates each
 * loaded weight and copies the norms. Use the original KV cursor API for
 * begin, commit, truncate, cancel, stats and close. LAST_ROW is allowed
 * only after the output projection of the last layer. Never retry a
 * failed call after progress.started becomes nonzero. */
typedef struct {
    uint32_t major, minor, bytes, reserved;
    k2rt_status (*plan)(const k2rt_kv_config_v1 *, const k2rt_block_layer_v1 *,
                        uint32_t count, k2rt_block_plan_v1 *);
    k2rt_status (*open)(k2rt_dense_q4 *, const k2rt_kv_config_v1 *,
                        const k2rt_block_layer_v1 *, uint32_t count, k2rt_kv_cursor_v1 *);
    k2rt_status (*run)(k2rt_dense_q4 *, k2rt_kv_cursor_v1 *, const k2rt_block_request_v1 *,
                       k2rt_block_progress_v1 *);
} k2rt_block_api_v1;

k2rt_status k2rt_block_get_api(const k2rt_request *, void *, uint32_t *written);
#ifdef __cplusplus
}
#endif
#endif
