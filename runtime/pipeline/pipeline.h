#pragma once
#include "k2rt_card_reduce.h"
#ifdef __cplusplus
extern "C" {
#endif
enum {
    K2RT_STAGE_AUTO=0, K2RT_STAGE_LOCAL=1, K2RT_STAGE_PIPE=2,
    K2RT_STAGE_LIMIT=8, K2RT_STAGE_GATHER=1
};
/* Measurements from successful, validated calls only. Same SDK / hardware /
 * host environment, admitted graph and benchmark inputs, in time order.
 * Objective includes post-GO transfers, waits and final IPC gather. */
typedef struct {
    uint32_t mode, tiles, objective, transport;
    uint64_t go_ns, gathered_ns, edge_d2h, edge_h2d;
    uint8_t inputs[32], outputs[32], profile[32]; /* all-zero profile disables training */
} k2rt_stage_sample_v1;
typedef struct {
    uint32_t mode, tiles, audit, calibrated;
    uint64_t generation, go_ns, gathered_ns;
    k2rt_reduce_owner_v1 owners[2]; /* indexed by physical PD */
} k2rt_stage_state_v1;
typedef int (*k2rt_stage_gate_v1)(void*, const k2rt_stage_state_v1*);
typedef struct {
    uint32_t tile, producer, consumer, slot;
    uint64_t submit_ns, reduce_wait_ns, downloaded_ns, forwarded_ns, uploaded_ns;
    uint64_t scale_submit_ns, scale_wait_ns, read_ns, delivered_ns;
    uint64_t edge_d2h, edge_h2d;
    uint8_t before[32], after[32], intermediate[32], output[32];
} k2rt_stage_tile_v1;
typedef struct {
    k2rt_stage_state_v1 state;
    k2rt_stage_tile_v1 items[K2RT_STAGE_LIMIT];
    k2rt_stage_sample_v1 sample; /* zero for audit_only */
} k2rt_stage_receipt_v1;
typedef struct {
    /* graph.input.mode = K2RT_CARD_AUTO. No legacy gate, use gate below.
     * Rank 2 FP32 row-major, fully specified profile in README. */
    k2rt_reduce_graph_request_v1 graph;
    uint32_t mode, transport, sample_count, rank;
    const k2rt_stage_sample_v1 *samples;
    k2rt_stage_gate_v1 gate;
    void *gate_data;
} k2rt_stage_request_v1;
typedef struct {
    uint32_t major, minor, bytes, reserved;
    /* One synchronous call in a clean, single-threaded process. No overlap
     * between output arrays. Both outputs are untouched on failure. */
    k2rt_status (*run)(const k2rt_stage_request_v1*, float*, uint64_t,
                       k2rt_stage_receipt_v1*);
} k2rt_stage_api_v1;
__attribute__((visibility("default")))
k2rt_status k2rt_stage_get_api(const k2rt_request*,void*,uint32_t*);
#ifdef __cplusplus
}
#endif
