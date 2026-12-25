#ifndef K2RT_COLLECTIVE_H
#define K2RT_COLLECTIVE_H
#include "k2rt_redistribute.h"
#ifdef __cplusplus
extern "C" {
#endif
enum {
    K2RT_COLLECTIVE_REDUCE_SCATTER_SUM=1,
    K2RT_COLLECTIVE_ALL_REDUCE_SUM=2,
    K2RT_COLLECTIVE_F32=1,
    K2RT_COLLECTIVE_HOST_STAGING=1
};
typedef struct {
    uint32_t operation, dtype, transport, reserved;
    uint32_t pid[2];
    uint64_t rows, cols, row0[2], local_rows[2];
    /* Phases 0,1 redistribute input contributions, 2 gathers the sum.
     * For a one-row AllReduce, input 0 stays in place and phase 0 is empty.
     * staged[p] excludes the local copy and counts each payload once. */
    k2rt_move_receipt_v1 phase[3];
    uint64_t h2d_bytes[2], d2h_bytes[2], local_bytes[2];
    uint64_t h2d_calls[2], d2h_calls[2], stream_waits[2], sdk_calls[2];
    uint64_t add_submit_ns[2], add_wait_ns[2], add_wall_ns, wall_ns;
    /* Maximum increase in occupied pool bytes across the observed phases
     * relative to entry. Includes final output and padded pool grants. */
    uint64_t extra_pool_bytes[2];
} k2rt_collective_receipt_v1;
typedef struct {
    uint32_t major, minor, bytes, reserved;
    /* Synchronous on the existing tensor owner. Dense, ready [M,K] inputs,
     * one distinct storage per PD, in PD order. Only FP32. Receive a fresh
     * ROWS tensor for ReduceScatter or REPLICATE for AllReduce. Require
     * M>=2 for ReduceScatter. One-row AllReduce reduces on PD0.
     * out must point to zero on entry and be disjoint from receipt. No
     * caller-visible output on error. Close a failed owner without replay. */
    k2rt_status (*reduce)(k2rt_tensor_context*,uint32_t operation,uint32_t dtype,
                          k2rt_tensor pd0,k2rt_tensor pd1,k2rt_tensor *out,
                          k2rt_collective_receipt_v1*);
} k2rt_collective_api_v1;
k2rt_status k2rt_collective_get_api(const k2rt_request*,void*,uint32_t*);
#ifdef __cplusplus
}
#endif
#endif
