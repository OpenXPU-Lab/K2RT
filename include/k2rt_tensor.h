#ifndef K2RT_TENSOR_H
#define K2RT_TENSOR_H
#include "k2rt.h"
#ifdef __cplusplus
extern "C" {
#endif
/* FP32 matrices. Methods are synchronous on the opening thread in the
 * opening process. All inputs/outputs are valid, aligned and disjoint.
 * IDs are opaque live tokens. No physical address crosses this ABI. */
typedef struct k2rt_tensor_context k2rt_tensor_context;
typedef uint64_t k2rt_tensor;
enum {
    K2RT_TENSOR_AUTO=0, K2RT_TENSOR_PD0=1, K2RT_TENSOR_PD1=2,
    K2RT_TENSOR_ROWS=3, K2RT_TENSOR_REPLICATE=4,
    K2RT_TENSOR_MAX_NODES=64
};
enum {
    K2RT_TENSOR_RELU=1, K2RT_TENSOR_ADD=2, K2RT_TENSOR_MUL=3,
    K2RT_TENSOR_SCALE=4, K2RT_TENSOR_SUM_LAST=5, K2RT_TENSOR_SOFTMAX_LAST=6,
    K2RT_TENSOR_TRANSPOSE=7, K2RT_TENSOR_MM=8, K2RT_TENSOR_LINEAR=9,
    K2RT_TENSOR_PACK=10, K2RT_TENSOR_SILU=11, K2RT_TENSOR_GELU=12,
    K2RT_TENSOR_BIAS=13
};
typedef struct {
    /* Bytes per PD. Multiple of 256. Zero selects 64 MiB. */
    uint64_t arena_bytes[2];
    /* AUTO by default. ROWS forces row sharding of AUTO matrices with
     * >=2 rows. PD0/PD1 reserve a single domain. */
    uint32_t placement, reserved;
} k2rt_tensor_options_v1;
typedef struct {
    uint64_t storage, rows, cols, offset, row_stride, col_stride;
    /* Each participating PD owns a local subrange of logical rows.
     * local_offset is relative to its local lease in elements. */
    uint64_t row0[2], local_rows[2], local_offset[2];
    uint32_t placement, initialized, refs, is_view;
} k2rt_tensor_info_v1;
typedef struct {
    uint32_t pid, pd;
    int32_t status, sdk;
    uint64_t generation, stream, capacity, free_bytes, largest_free, peak_bytes;
    uint64_t granted, reused, h2d_bytes, d2h_bytes, h2d_calls, d2h_calls;
    /* Completed XDNN calls and explicit stream waits. Times include
     * checked submission and wait, not internal device counters. */
    uint64_t launches, waits, h2d_ns, d2h_ns, submit_ns, wait_ns;
    uint64_t last_start_ns, last_end_ns;
} k2rt_tensor_pd_v1;
typedef struct {
    k2rt_tensor_pd_v1 pd[2];
    uint64_t handles, storages, graphs, nodes;
    uint32_t failed, reserved;
} k2rt_tensor_stats_v1;
typedef struct {
    uint32_t op, reserved;
    k2rt_tensor x, w, y;
    float alpha, beta;
} k2rt_tensor_node_v1;
typedef struct {
    uint32_t major, minor, bytes, reserved;
    k2rt_status (*open)(uint32_t ordinal, const k2rt_tensor_options_v1*, k2rt_tensor_context**);
    k2rt_status (*alloc)(k2rt_tensor_context*, uint64_t rows, uint64_t cols, uint32_t placement, k2rt_tensor*);
    /* Retain a new handle. Offset and strides use elements, offset relative
     * to the source's first element. Source must be dense. Read-only views
     * may have holes. Use PACK for a dense device copy. */
    k2rt_status (*view)(k2rt_tensor_context*, k2rt_tensor source, uint64_t offset,
                        uint64_t rows, uint64_t cols, uint64_t row_stride,
                        uint64_t col_stride, k2rt_tensor*);
    k2rt_status (*upload)(k2rt_tensor_context*, k2rt_tensor, const void*, uint64_t bytes);
    /* Explicit dense read. On error discard the whole host destination. */
    k2rt_status (*download)(k2rt_tensor_context*, k2rt_tensor, void*, uint64_t bytes);
    /* Dense inputs, full non-aliased output. w=0 except elementwise ADD/MUL,
     * BIAS [1,K], MM [K,N], LINEAR [N,K]. SCALE uses alpha*x + beta.
     * SUM_LAST yields [M,1]. TRANSPOSE requires one PD. Only PACK accepts
     * an arbitrary nonnegative strided x. */
    k2rt_status (*run)(k2rt_tensor_context*, uint32_t op, k2rt_tensor x, k2rt_tensor w,
                       k2rt_tensor y, float alpha, float beta);
    k2rt_status (*release)(k2rt_tensor_context*, k2rt_tensor*);
    k2rt_status (*info)(k2rt_tensor_context*, k2rt_tensor, k2rt_tensor_info_v1*);
    k2rt_status (*stats)(k2rt_tensor_context*, k2rt_tensor_stats_v1*);
    k2rt_status (*close)(k2rt_tensor_context**);
    /* Inherit the source's row intervals and allocate fresh dense storage. */
    k2rt_status (*like)(k2rt_tensor_context*, k2rt_tensor source, uint64_t cols, k2rt_tensor*);
    /* 1..64 prevalidated nodes. One explicit wait per participating PD.
     * Output handles are usable only on full success. */
    k2rt_status (*graph)(k2rt_tensor_context*, const k2rt_tensor_node_v1*, uint32_t count);
} k2rt_tensor_api_v1;
k2rt_status k2rt_tensor_get_api(const k2rt_request*, void*, uint32_t*);
#ifdef __cplusplus
}
#endif
#endif
