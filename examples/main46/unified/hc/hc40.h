/* SPDX-License-Identifier: Apache-2.0 */
#ifndef K2RT46_HC40_H
#define K2RT46_HC40_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
enum k2rt46_hc_role { K2RT46_HC_ATTENTION=0, K2RT46_HC_FFN=1, K2RT46_SHARED=2 };
/* Use an independently admitted MAIN46 session. The call is synchronous and
 * borrows that session's own fixed domain, resident weights, and scratch.
 * HC: X[8192], out[2064] = mix[2048], injection[4], zero pad[12].
 * Shared: X[2048], out[2048]. The caller retains CPU residual operations.
 * Only a zero return publishes output. The owning session is retired on error.
 */
int k2rt46_hc_shared_host_v1(void *session, uint32_t layer, uint32_t role,
                             const float *x, float *out);
#ifdef __cplusplus
}
#endif
#endif
