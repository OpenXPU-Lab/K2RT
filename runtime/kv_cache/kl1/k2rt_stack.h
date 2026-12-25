/* SPDX-License-Identifier: Apache-2.0 */
#ifndef K2RT_STACK_H
#define K2RT_STACK_H
#include "k2rt_block.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const float *gamma;
    uint32_t width;
    float eps;
} k2rt_stack_norm_v1;

typedef struct {
    k2rt_block_plan_v1 block;
    uint64_t private_bytes, private_reserved, scratch_bytes, scratch_reserved;
} k2rt_stack_plan_v1;

enum { K2RT_STACK_ALL=0, K2RT_STACK_LAST=1, K2RT_STACK_NONE=2 };
typedef struct {
    uint32_t bytes, position, rows, selection;
    uint64_t model_epoch;
    k2rt_block_region_v1 x, scratch, y;
} k2rt_stack_request_v1;

typedef struct {
    uint32_t started, layers, projections, residuals;
    uint32_t norms, swiglu, final_norm, output_rows;
    uint32_t committed, reserved;
} k2rt_stack_progress_v1;

/* One contiguous causal sequence. plan needs only scalar parameters.
 * open copies all host norm vectors, and pins the exact loaded projections.
 * X and Y are managed, contiguous F32 [rows,2048] after token lookup and
 * final normalization respectively. LAST selects one row in the last block
 * before its FFN. NONE computes full blocks and requires a zero Y region.
 * Run owns begin, block traversal and commit. Success commits the entire
 * input interval. A caller using an external vocabulary head must handle
 * any downstream failure separately. Only consume Y on success.
 * Reuse the KV table for stats, truncate and close. */
typedef struct {
    uint32_t major, minor, bytes, reserved;
    k2rt_status (*plan)(const k2rt_kv_config_v1 *, const k2rt_block_layer_v1 *,
                        uint32_t count, const k2rt_stack_norm_v1 *, k2rt_stack_plan_v1 *);
    k2rt_status (*open)(k2rt_dense_q4 *, const k2rt_kv_config_v1 *,
                        const k2rt_block_layer_v1 *, uint32_t count,
                        const k2rt_stack_norm_v1 *, k2rt_kv_cursor_v1 *);
    k2rt_status (*run)(k2rt_dense_q4 *, k2rt_kv_cursor_v1 *, const k2rt_stack_request_v1 *,
                       k2rt_stack_progress_v1 *);
} k2rt_stack_api_v1;

/* An optional synchronous execution program, negotiated at minor 1.
 * Bits are QKV M1, QKV PP, Gate+Up M1, Gate+Up PP (in order).
 * selected[i] is the number of eligible groups requested at that bit.
 * No bit applies to O or Down. A decline before preparation can use the
 * original individual projections. No retry is permitted after preparation.
 * One program refers to the exact next cursor and the supplied request.
 * Counts describe successful API calls, never physical device commands.
 * Consume output only after a successful run and a committed stack. */
enum {
    K2RT_STACK_QKV_M1=1u, K2RT_STACK_QKV_PP=2u,
    K2RT_STACK_GU_M1=4u, K2RT_STACK_GU_PP=8u
};
typedef struct {
    uint32_t bytes, mask, layers, reserved;
    uint64_t generation, session, revision;
    k2rt_stack_request_v1 request;
    uint32_t selected[4];
} k2rt_stack_program_v1;

typedef struct {
    uint64_t attempts, declined, rejected, started;
    uint64_t prepared, submitted, committed, failed;
} k2rt_stack_lane_v1;

typedef struct {
    k2rt_stack_progress_v1 progress;
    k2rt_stack_lane_v1 lane[4];
    uint32_t failed_stage;
    int32_t first_group_error;
} k2rt_stack_report_v1;

typedef struct {
    k2rt_stack_api_v1 base;
    k2rt_status (*run_program)(k2rt_dense_q4 *, k2rt_kv_cursor_v1 *,
                               const k2rt_stack_program_v1 *, k2rt_stack_report_v1 *);
} k2rt_stack_api_v1_1;

/* Optional 1.2. capture_mask selects the subset of requested groups
 * that must acquire the activation lease from the first projection.
 * The other selected groups prepare it explicitly. An empty subset
 * retains 1.1 behavior. Capture is scoped to this call and never global.
 * captured counts validated first-projection handoffs, even if a later
 * projection fails. Only success with base.progress.committed publishes
 * the complete result. No counter implies that a failed call is retryable. */
typedef struct {
    uint32_t bytes, capture_mask;
    k2rt_stack_program_v1 program;
} k2rt_stack_capture_v1;

typedef struct {
    k2rt_stack_report_v1 base;
    uint64_t captured[4];
} k2rt_stack_capture_report_v1;

typedef struct {
    k2rt_stack_api_v1_1 base;
    k2rt_status (*run_capture)(k2rt_dense_q4 *, k2rt_kv_cursor_v1 *,
                               const k2rt_stack_capture_v1 *, k2rt_stack_capture_report_v1 *);
} k2rt_stack_api_v1_2;

/* Optional 1.3. Synchronous CPU buffers and the same managed device
 * regions as in 1.2. Trusted caller, live dense F32 arrays in row-major
 * order, disjoint from one another and all owner/control allocations.
 * Counts must be exact. NONE requires output=null and output_bytes=0.
 * Storage remains owned by the caller for the duration of this call. */
typedef struct {
    uint32_t bytes, reserved;
    k2rt_stack_capture_v1 execution;
    const float *input;
    uint64_t input_bytes;
    float *output;
    uint64_t output_bytes;
} k2rt_stack_io_v1;

/* A completed transfer includes its wait. An attempt can have effects
 * even on failure. Once upload_attempted is set, never retry the request.
 * A failed download preserves committed=1 and the new cursor. The host
 * output remains untouched. delivered=1 on success also for NONE. */
typedef struct {
    k2rt_stack_capture_report_v1 execution;
    uint64_t uploaded_bytes, downloaded_bytes;
    uint32_t upload_attempted, download_attempted, delivered, reserved;
} k2rt_stack_io_report_v1;

typedef struct {
    k2rt_stack_api_v1_2 base;
    k2rt_status (*run_io)(k2rt_dense_q4 *, k2rt_kv_cursor_v1 *,
                         const k2rt_stack_io_v1 *, k2rt_stack_io_report_v1 *);
} k2rt_stack_api_v1_3;

k2rt_status k2rt_stack_get_api(const k2rt_request *, void *, uint32_t *written);
#ifdef __cplusplus
}
#endif
#endif
