#ifndef K2RT_POINTWISE_H
#define K2RT_POINTWISE_H
#include "k2rt.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Trusted native callers borrow disjoint contiguous device ranges and an XDNN
 * context on the current PD. Keep the context and all ranges live through a
 * fence on its stream, including after an ambiguous error. No allocation,
 * host transfer, fallback or synchronization is performed here. */
enum { K2RT_PW_F32=1, K2RT_PW_F16=2 };
enum { K2RT_PW_SCALE=1, K2RT_PW_ADD, K2RT_PW_SUB, K2RT_PW_MUL,
       K2RT_PW_DIV, K2RT_PW_FILL, K2RT_PW_CAST };
typedef struct {
    uint64_t device_address,bytes;
    uint32_t dtype,initialized;
} k2rt_pw_slot_v1;
typedef struct {
    uint32_t opcode,dst,x,y;
    float scalar;
    uint32_t reserved;
} k2rt_pw_op_v1;
typedef struct {
    uint32_t accepted,ambiguous;
    int32_t sdk_status;
    uint32_t reserved;
} k2rt_pw_result_v1;
typedef struct {
    uint32_t major,minor,bytes,reserved;
    k2rt_status (*validate)(uint64_t,const k2rt_pw_slot_v1*,uint32_t,const k2rt_pw_op_v1*,uint32_t);
    k2rt_status (*submit)(void *xdnn_context,uint64_t,const k2rt_pw_slot_v1*,uint32_t,
                          const k2rt_pw_op_v1*,uint32_t,k2rt_pw_result_v1*);
} k2rt_pointwise_api_v1;
k2rt_status k2rt_pointwise_get_api(const k2rt_request*,void*,uint32_t*);
#ifdef __cplusplus
}
#endif
#endif
