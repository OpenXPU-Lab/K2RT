/* SPDX-License-Identifier: Apache-2.0 */
#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* role 0/1: X[rows][8192], output Y[rows][2048] then injection[rows][64].
 * Each injection row contains four FP32 logits and sixty positive zeros.
 * role 2: X[rows][2048], output Y[rows][2048].
 * rows 2..4096. Source and destination must be disjoint and fully sized.
 * One complete result is published only on return zero.
 */
int k2rt46_hc_shared_rows_v1(void *owner,uint32_t layer,uint32_t role,uint32_t rows,
                            const float *x,float *out);
#ifdef __cplusplus
}
#endif
