/* SPDX-License-Identifier: Apache-2.0 */
#ifndef K2RT_DENSE_Q4_H
#define K2RT_DENSE_Q4_H
#include "k2rt.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Single-PD synchronous Common Q4. Use on the opening thread inside the
 * caller's authorized device scope. Host pointers are borrowed for a call.
 * A context owns one pool and one Common workspace; the raw device VAs stay
 * private. A backend abort requires process-level containment. */
typedef struct k2rt_dense_q4 k2rt_dense_q4;
typedef struct k2rt_dense_weight k2rt_dense_weight;
enum { K2RT_DENSE_Q4_GUARDS = 1 };

typedef struct {
    uint32_t k, n;
    const char * name; /* NUL-terminated projection name or NULL. */
} k2rt_dense_shape_v1;

typedef struct {
    uint64_t raw_q4_bytes, packed_weight_bytes, input_bytes, output_bytes, min_arena_bytes;
} k2rt_dense_plan_v1;

typedef struct {
    uint32_t pd, flags; /* v1 supports PD0. */
    uint64_t expected_pci; /* domain << 16 | bus << 8 | slot << 3 | function */
    uint64_t expected_model; /* XPUATTR_MODEL. */
    uint64_t arena_bytes, input_capacity, output_capacity;
} k2rt_dense_config_v1;

typedef struct {
    uint64_t submissions, inputs, readbacks, weight_uploads;
    uint64_t arena_bytes, arena_live, arena_peak, arena_backings, arena_fences;
    uint64_t workspace_hbm, workspace_l3;
    uint64_t weight_primary_bytes, weight_internal_representation_count;
    uint64_t paths[8]; /* GEMV, Combined, Wide, Rows64, Rows128, Combo2, Combo4, exact CL. */
    uint32_t weights, staged_rows;
    int32_t failed, last_sdk;
} k2rt_dense_stats_v1;

typedef struct {
    uint32_t major, minor, bytes, reserved;
    k2rt_status (*plan)(const k2rt_dense_shape_v1 *, uint32_t rows, k2rt_dense_plan_v1 *);
    /* On a partial failure *out may be populated and must be passed to close. */
    k2rt_status (*open)(const k2rt_dense_config_v1 *, k2rt_dense_q4 **out);
    k2rt_status (*load)(k2rt_dense_q4 *, const k2rt_dense_shape_v1 *, const void *, uint64_t raw_bytes, k2rt_dense_weight **);
    k2rt_status (*stage)(k2rt_dense_q4 *, k2rt_dense_weight *, uint32_t rows, const float *, uint64_t input_bytes);
    k2rt_status (*run)(k2rt_dense_q4 *);
    k2rt_status (*read)(k2rt_dense_q4 *, float *, uint64_t output_bytes);
    k2rt_status (*stats)(k2rt_dense_q4 *, k2rt_dense_stats_v1 *);
    k2rt_status (*unload)(k2rt_dense_q4 *, k2rt_dense_weight **);
    k2rt_status (*close)(k2rt_dense_q4 **);
} k2rt_dense_q4_api_v1;

/* Trusted same-process borrow from an actual device allocation. base/bytes
 * describe the allocation root, offset selects the contiguous subrange. */
typedef struct {
    uint64_t base, bytes, offset;
    uint32_t pd, reserved;
} k2rt_dense_span_v1;

typedef struct {
    const k2rt_dense_weight * owned;
    const void * common; /* Same-build CommonQ4Weight. Valid for this call. */
    k2rt_dense_span_v1 packed;
    uint64_t generation;
    const void * common_runtime; /* Address of kunlun::runtime_mutex()'s object. */
} k2rt_dense_weight_ref_v1;

typedef struct {
    k2rt_dense_plan_v1 host_plan;
    uint64_t weight_arena_bytes;
} k2rt_dense_device_plan_v1;

typedef struct {
    k2rt_dense_q4_api_v1 base;
    k2rt_status (*plan_device)(const k2rt_dense_shape_v1 *, uint32_t rows, k2rt_dense_device_plan_v1 *);
    /* Use zero input/output capacities. An arena of zero permits execution
     * with borrowed weights. A nonzero arena also permits base.load/unload. */
    k2rt_status (*open_device)(const k2rt_dense_config_v1 *, k2rt_dense_q4 **out);
    /* Choose owned OR common. The output is complete before success returns. */
    k2rt_status (*run_device)(k2rt_dense_q4 *, const k2rt_dense_weight_ref_v1 *, uint32_t rows,
                             const k2rt_dense_span_v1 *x, const k2rt_dense_span_v1 *y);
    /* Returns the context-owned CommonQ4Workspace for this exact Common DSO.
     * Use on the owner thread under the shared runtime mutex. Finish any
     * async work and destroy external leases before closing the context. */
    k2rt_status (*borrow_workspace)(k2rt_dense_q4 *, const void *common_runtime, void **result);
} k2rt_dense_q4_api_v11;

/* A GGML root lease names a Rust arena allocation. Its device address is
 * available only through root_view while the token is live. Copies of the
 * token do not create new leases. The caller uses only the original PD0 queue. */
typedef struct { uint64_t owner, id; } k2rt_dense_root_v1;

enum { K2RT_DENSE_ROOT_PRESSURE_FENCE = 1 };

typedef struct {
    uint64_t live_roots, peak_roots, acquisitions, retirements;
    uint64_t logical_live_bytes, logical_peak_bytes, reserved_live_bytes;
    uint64_t guard_checks, guard_failures, arena_retired_bytes, arena_pressure_fences;
    uint64_t retained_unpublished_bytes;
    int32_t first_error, last_sdk;
} k2rt_dense_root_stats_v1;

typedef struct {
    k2rt_dense_q4_api_v11 base;
    k2rt_status (*root_plan)(uint64_t bytes, uint64_t *reserved_bytes);
    /* Flags = 0 declines on pressure before taking/fencing. A valid exhaustion
     * return is retryable. Other resource failures are sticky. */
    k2rt_status (*root_acquire)(k2rt_dense_q4 *, uint64_t bytes, uint32_t flags, k2rt_dense_root_v1 *out);
    /* Validates offset and length. The returned span describes the logical
     * root and its selected offset. Keep the root live for every use. */
    k2rt_status (*root_view)(k2rt_dense_q4 *, const k2rt_dense_root_v1 *, uint64_t offset, uint64_t length,
                            k2rt_dense_span_v1 *out);
    k2rt_status (*root_check)(k2rt_dense_q4 *, const k2rt_dense_root_v1 *);
    /* A cleared token means GGML's ownership ended even if a guard failure
     * is reported. An uncleared token must remain backed and be drained. */
    k2rt_status (*root_retire)(k2rt_dense_q4 *, k2rt_dense_root_v1 *);
    k2rt_status (*root_fence)(k2rt_dense_q4 *);
    k2rt_status (*root_stats)(k2rt_dense_q4 *, k2rt_dense_root_stats_v1 *);
} k2rt_dense_q4_api_v12;

k2rt_status k2rt_dense_q4_get_api(const k2rt_request *, void *, uint32_t *written);

#ifdef __cplusplus
}
#endif
#endif
