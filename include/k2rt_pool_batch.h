#ifndef K2RT_POOL_BATCH_H
#define K2RT_POOL_BATCH_H
#include "k2rt_pool_compute.h"
#ifdef __cplusplus
extern "C" {
#endif
enum { K2RT_BATCH_TAIL=0, K2RT_BATCH_EACH=1, K2RT_BATCH_MAX=2 };
typedef struct {
    uint32_t launches, waits;
    uint64_t submit_ns, wait_ns;
} k2rt_batch_metrics_v1;
typedef struct {
    uint32_t major, minor, bytes, reserved;
    /* Same context and lease contract as pool_compute. One or two FCs, same
     * shape and guards, same W/Wmax/Xmax, disjoint X/Y/Ymax. All descriptions
     * validated before launch. TAIL waits once, EACH once per FC. No partial
     * publication on error. Metrics written only after all FCs complete. */
    k2rt_status (*fc_i8)(k2rt_context*,const k2rt_pool_fc_i8_v1*,uint32_t count,
                         uint32_t mode,k2rt_batch_metrics_v1*);
} k2rt_pool_batch_api_v1;
k2rt_status k2rt_pool_batch_get_api(const k2rt_request*,void*,uint32_t*);
#ifdef __cplusplus
}
#endif
#endif
