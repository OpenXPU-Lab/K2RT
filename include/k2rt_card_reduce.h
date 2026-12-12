#ifndef K2RT_CARD_REDUCE_H
#define K2RT_CARD_REDUCE_H
#include "k2rt_card_plan.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Synchronous, Linux, one logical K200. Invoke in a clean single-threaded
 * process before using XRE. Worker processes inherit the read-only fill
 * context by fork. Each call supplies a disjoint [4096,4096] row-major tile.
 * Neither callback may throw, reenter, or retain pointers. The optional
 * parent gate may inspect all live workers before allowing device dispatch.
 * Callback failure (nonzero) aborts. No device pointers cross this ABI. */
typedef int (*k2rt_fill_f32_v1)(const void*, uint64_t row0, uint32_t rows,
                                uint32_t cols, float *dst);
typedef struct {
    uint32_t pd, pid, allocations, frees;
    uint64_t page_bytes, total_pages, initial_pages, resident_pages;
    uint64_t filled_ns, first_submit_ns, last_wait_ns, checked_ns;
    uint64_t h2d_bytes, d2h_bytes, launches, guard_bytes_checked;
} k2rt_reduce_owner_v1;
typedef struct {
    uint64_t row0;
    uint8_t before[32], after[32], output[32]; /* payload SHA-256 */
} k2rt_reduce_tile_v1;
typedef struct {
    k2rt_card_info_v1 original, admissible;
    k2rt_card_row_plan_v1 plan;
    uint64_t go_ns;
    k2rt_reduce_owner_v1 owners[2];
    k2rt_reduce_tile_v1 tiles[128]; /* sorted by global row, zero tail */
} k2rt_reduce_receipt_v1;
typedef int (*k2rt_reduce_gate_v1)(void*, const k2rt_reduce_receipt_v1*);
typedef struct {
    uint32_t ordinal, mode, audit_only, reserved;
    uint64_t rows;
    k2rt_fill_f32_v1 fill;
    const void *source;
    k2rt_reduce_gate_v1 gate;
    void *gate_data;
} k2rt_reduce_request_v1;
typedef struct {
    uint32_t major, minor, bytes, reserved;
    /* AUTO or SPLIT_M. 1..128 complete tiles. Sum the last axis using XDNN
     * F32. Caller provides disjoint Y[rows] and receipt. For audit_only=1
     * use NULL,0 instead of Y. Publish both only after clean worker exit. */
    k2rt_status (*reduce)(const k2rt_reduce_request_v1*, float *y,
                          uint64_t y_bytes, k2rt_reduce_receipt_v1*);
} k2rt_card_reduce_api_v1;
k2rt_status k2rt_card_reduce_get_api(const k2rt_request*, void*, uint32_t*);
/* Distinct API table for an admitted two-node graph. This keeps the
 * original reduce API, request and receipt layouts unchanged. The second
 * node consumes the first node's device buffer in the same stream. */
enum {
    K2RT_REDUCE_GRAPH_F32=1, K2RT_REDUCE_GRAPH_SUM=1, K2RT_REDUCE_GRAPH_SCALE=2
};
typedef struct {
    k2rt_reduce_request_v1 input;
    uint32_t columns, dtype, count, axis;
    uint32_t ops[2];
    float scale, bias; /* Y = sum(X,axis) * scale + bias */
} k2rt_reduce_graph_request_v1;
typedef struct {
    uint64_t reduce_wait_ns, scale_submit_ns, scale_wait_ns;
    uint64_t inter_node_h2d_bytes, inter_node_d2h_bytes;
    uint8_t intermediate[32]; /* SHA-256 after both nodes, before close */
} k2rt_reduce_edge_v1;
typedef struct {
    k2rt_reduce_receipt_v1 result; /* tiles[].output hashes the final Y */
    k2rt_reduce_edge_v1 edges[128];
} k2rt_reduce_graph_receipt_v1;
typedef struct {
    uint32_t major, minor, bytes, reserved;
    k2rt_status (*run)(const k2rt_reduce_graph_request_v1*, float *y,
                       uint64_t y_bytes, k2rt_reduce_graph_receipt_v1*);
} k2rt_reduce_graph_api_v1;
k2rt_status k2rt_reduce_graph_get_api(const k2rt_request*, void*, uint32_t*);
#ifdef __cplusplus
}
#endif
#endif
