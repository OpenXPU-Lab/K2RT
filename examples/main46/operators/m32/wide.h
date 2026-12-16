/* SPDX-License-Identifier: Apache-2.0 */
#ifndef K2RT_WIDE53_H
#define K2RT_WIDE53_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct k2rt_v04_session k2rt_v04_session;
typedef struct { uint64_t id, offset, bytes; } WideView;
typedef struct {
    uint64_t submit_ns, wait_ns;
    uint32_t attempts, launches, waits, retire;
    int32_t status, drain;
} WideResult;
/* Single shared expert IQ3_S projection. All views on the same current owner.
 * M must equal 32. Handles: gather, append32, MAC32, fold32, scatter.
 * Views in order: WSD, X, grouped AR, P, grouped Y, then {Q,AR,dst} per lane.
 * The caller binds width-specific images, validates Q/AR and pins the weights,
 * expert identity and buffers exclusively through completion. No host copies.
 * Do not consume failed output. Retire on retire!=0, do not resubmit. */
int32_t k2rt53_wide_v1(k2rt_v04_session *,uint32_t pd,uint32_t m,uint32_t k,
                       uint32_t n,const uint64_t handles[5],const WideView *views,
                       uint32_t view_count,WideResult *);
#ifdef __cplusplus
}
#endif
#endif
