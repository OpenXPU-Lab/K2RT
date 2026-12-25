#ifndef K2RT_MAC_H
#define K2RT_MAC_H
#include "k2rt_dispatch.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Experimental KL1 SDNN INT16 pipe2, unit scale. Exactly 128x64 @ 64x64.
 * Each input element must be in [-127,127]. Dense row-major host arrays.
 * Caller passes exact byte counts. There is no CPU fallback. A retained
 * operation is drained explicitly on this same thread before another call. */
int32_t k2rt_mac_i16(const int16_t *a, uint64_t a_bytes, const int16_t *b,
                     uint64_t b_bytes, float *c, uint64_t c_bytes, k2rt_state_v1 *state);
int32_t k2rt_mac_drain(k2rt_state_v1 *state);
#ifdef __cplusplus
}
#endif
#endif
