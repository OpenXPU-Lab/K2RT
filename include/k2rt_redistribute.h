#ifndef K2RT_REDISTRIBUTE_H
#define K2RT_REDISTRIBUTE_H
#include "k2rt_tensor_pool.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    /* local_d2d[p] is logical payload copied within a PD. staged[p] is
     * payload downloaded from PD p and uploaded to the other PD. */
    uint64_t local_d2d[2],staged[2],stage_chunks[2],host_memcpy_ns;
    uint64_t d2h_ns[2],h2d_ns[2],wall_ns;
} k2rt_move_receipt_v1;
typedef struct {
    uint32_t major,minor,bytes,reserved;
    /* Materialize a new dense tensor with its own storage. Replication of a
     * sharded input is AllGather, replication from one PD is Broadcast.
     * Cross-PD uses explicit bounded host staging. No host arithmetic. */
    k2rt_status (*move)(k2rt_tensor_context*,k2rt_tensor,uint32_t placement,
                        k2rt_tensor *output,k2rt_move_receipt_v1*);
} k2rt_redistribute_api_v1;
k2rt_status k2rt_redistribute_get_api(const k2rt_request*,void*,uint32_t*);
/* Trusted worker entry for contiguous device-local copies. The source is
 * a ready lease. The target is produced in strictly increasing byte order. */
typedef struct {
    uint32_t major,minor,bytes,reserved;
    k2rt_status (*copy)(k2rt_context*,const k2rt_pool_lease_v1*,uint64_t,
                        const k2rt_pool_lease_v1*,uint64_t,uint64_t);
} k2rt_tensor_copy_api_v1;
k2rt_status k2rt_tensor_copy_get_api(const k2rt_request*,void*,uint32_t*);
#ifdef __cplusplus
}
#endif
#endif
