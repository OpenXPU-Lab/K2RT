#ifndef K2RT_TENSOR_POOL_H
#define K2RT_TENSOR_POOL_H
#include "k2rt_pool_batch.h"
#include "k2rt_tensor.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Advanced, PD-local interface. Uses the existing compute owner's leases,
 * stream, drain and disposal. No user-supplied submit callback on run.
 * A graph may consume earlier full writes. All roles and device extents are
 * validated before the first submit. No overlapping input/output per node. */
enum { K2RT_TENSOR_FC_W8A16=32, K2RT_TENSOR_MLP_W8A16=33 };
#ifdef K2RT_WITH_W8_RESIDENT
/* Experimental. 34 promotes two FP16 inputs for full precision summation.
 * 35 writes both the rounded residual and normalized values. The inverse
 * RMS uses the unrounded sum. See tensor/xdnn/w8_resident/graph.hpp. */
enum { K2RT_TENSOR_ADD_F16_F32=34, K2RT_TENSOR_RMS_F32_F16=35 };
#endif
typedef struct {
    uint32_t op, reserved;
    uint64_t shape[8];
    float params[4];
    k2rt_pool_lease_v1 leases[8];
    uint64_t offsets[8]; /* bytes */
} k2rt_tensor_pool_op_v1;
typedef struct k2rt_tensor_provider_v1 k2rt_tensor_provider_v1;
typedef struct {
    uint32_t major, minor, bytes, reserved;
    /* Trusted adapter factory, private provider type. */
    k2rt_status (*open)(const k2rt_tensor_provider_v1*, k2rt_context**);
    /* Count in 1..64. One explicit wait on the owner's stream. On failure,
     * never consume or retry an ambiguously submitted batch. */
    k2rt_status (*run)(k2rt_context*, const k2rt_tensor_pool_op_v1*, uint32_t count,
                       k2rt_batch_metrics_v1*);
    /* Chunked full upload to a writable lease. Start at byte zero.
     * Until the contiguous prefix reaches the lease length it is unreadable. */
    k2rt_status (*upload)(k2rt_context*, const k2rt_pool_lease_v1*, uint64_t offset,
                          const void*, uint64_t bytes);
} k2rt_tensor_pool_api_v1;
k2rt_status k2rt_tensor_pool_get_api(const k2rt_request*,void*,uint32_t*);
#ifdef __cplusplus
}
#endif
#endif
