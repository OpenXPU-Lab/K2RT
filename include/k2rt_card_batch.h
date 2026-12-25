#ifndef K2RT_CARD_BATCH_H
#define K2RT_CARD_BATCH_H
#include "k2rt_card.h"
#include "k2rt_pool_batch.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct k2rt_card_batch k2rt_card_batch;
typedef struct {
    /* Plan extents and transfer estimates are per matrix. Capacity includes
     * workspace for extra items. Owner byte counts and clocks cover one call.
     * Metrics measure SDK submit callbacks and checked explicit stream waits. */
    k2rt_card_receipt_v1 card;
    k2rt_batch_metrics_v1 metrics[2];
    uint32_t count, mode;
} k2rt_card_batch_receipt_v1;
typedef struct {
    uint32_t major, minor, bytes, reserved;
    k2rt_status (*open)(uint32_t ordinal,k2rt_card_batch**);
    k2rt_status (*info)(k2rt_card_batch*,k2rt_card_info_v1*);
    /* Same shape, signed byte, exactness and ownership contract as card_v1.
     * W[n,k] fixed, count 1..2. Null options default to AUTO and DEVICE.
     * Guards 256 enable audit and checked readback. */
    k2rt_status (*load)(k2rt_card_batch*,uint32_t m,uint32_t n,uint32_t k,uint32_t count,
                        const int8_t *w,uint64_t w_bytes,const k2rt_card_options_v1*);
    /* Contiguous X[count,m,k] and Y[count,m,n]. One complete batch at a
     * time. Read the previous result before preparing another batch. */
    k2rt_status (*audit)(k2rt_card_batch*,const int8_t*,uint64_t);
    k2rt_status (*prepare_x)(k2rt_card_batch*,const int8_t*,uint64_t);
    k2rt_status (*execute)(k2rt_card_batch*,uint32_t mode);
    k2rt_status (*read_y)(k2rt_card_batch*,float*,uint64_t);
    k2rt_status (*receipt)(k2rt_card_batch*,k2rt_card_batch_receipt_v1*);
    k2rt_status (*close)(k2rt_card_batch**);
} k2rt_card_batch_api_v1;
k2rt_status k2rt_card_batch_get_api(const k2rt_request*,void*,uint32_t*);
#ifdef __cplusplus
}
#endif
#endif
