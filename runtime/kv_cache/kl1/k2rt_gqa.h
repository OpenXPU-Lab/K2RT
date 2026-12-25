/* SPDX-License-Identifier: Apache-2.0 */
#ifndef K2RT_GQA_H
#define K2RT_GQA_H
#include "k2rt_kv_session.h"
#include "k2rt_model_q4.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Exactly one uploaded Dense handle or registered model token. The
 * generation is the post-upload Common generation for that object. */
typedef struct {
    k2rt_model_q4_token token;
    const k2rt_dense_weight *owned;
    uint64_t generation;
} k2rt_gqa_weight_v1;

typedef struct {
    uint32_t n_dims, mode, n_offs;
    float freq_base, freq_scale, attn_factor, ext_factor;
} k2rt_gqa_rotation_v1;

typedef struct {
    k2rt_gqa_weight_v1 weight[3]; /* ordered Q, K, V */
    k2rt_gqa_rotation_v1 rope;
    uint32_t reserved;
} k2rt_gqa_layer_v1;

/* Tight F32 normalized X starts at offset within x. Q, K, V and Y in
 * step are four writable managed views. Q and K are rotated in place.
 * X and all four outputs must be pairwise disjoint. */
typedef struct {
    k2rt_kv_step_v1 step;
    k2rt_dense_root_v1 x;
    uint64_t offset;
} k2rt_gqa_request_v1;

/* Successful API calls within a single layer. These are not physical
 * kernel counts. A nonzero started forbids fallback on any error. */
typedef struct {
    uint32_t started, dense, rope, layer;
} k2rt_gqa_progress_v1;

/* Reuse KV.begin, commit, cancel, truncate, stats, close on this cursor.
 * Plain KV.layer and GQA.project are mutually exclusive per session.
 * Keep the registered packed storage live and unmodified until close.
 * No bias, post-projection norm, NeoX, custom factors or position remap.
 * Upstream certifies model epoch and role order, arithmetic configuration
 * and finiteness through conversion to half. */
typedef struct {
    uint32_t major, minor, bytes, reserved;
    k2rt_status (*loaded)(k2rt_dense_q4 *, const k2rt_dense_weight *, k2rt_gqa_weight_v1 *);
    k2rt_status (*open)(k2rt_dense_q4 *, const k2rt_kv_config_v1 *,
                        const k2rt_gqa_layer_v1 *, uint32_t count, k2rt_kv_cursor_v1 *);
    k2rt_status (*project)(k2rt_dense_q4 *, k2rt_kv_cursor_v1 *, const k2rt_gqa_request_v1 *,
                           k2rt_flash_result_v1 *, k2rt_gqa_progress_v1 *);
} k2rt_gqa_api_v1;

k2rt_status k2rt_gqa_get_api(const k2rt_request *, void *, uint32_t *written);

#ifdef __cplusplus
}
#endif
#endif
