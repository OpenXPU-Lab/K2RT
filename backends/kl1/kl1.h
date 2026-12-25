#ifndef K2RT_KL1_H
#define K2RT_KL1_H
#include "k2rt.h"

#ifdef __cplusplus
extern "C" {
#endif
/* Open PD1 on the calling thread. Use k2rt_buffer_get_api for the returned handle. */
int32_t k2rt_kl1_open_buffers(k2rt_context **out);
#ifdef K2RT_RANK_BUFFERS
/* Copy-only build. Use one fresh process for each PD (0 or 1). No
 * dispatch, peer access or transfer of device pointers across processes. */
int32_t k2rt_kl1_open_buffers_for_pd(uint32_t pd,k2rt_context **out);
#endif
/* Retry completion of the one retained graph on its original thread. No replay. */
int32_t k2rt_kl1_drain_last(k2rt_state_v1 *state);
/* Fixed graph. Lengths in bytes are 64,4096,64,2048,128. Returns 0 only on
 * complete, audited success. The caller owns valid nonoverlapping arrays. */
int32_t k2rt_kl1_run_one(int hal, const int8_t *x, const int8_t *w1,
                          const uint8_t *shifts, const int8_t *w2, int32_t *y);
#ifdef __cplusplus
}
#endif
#endif
