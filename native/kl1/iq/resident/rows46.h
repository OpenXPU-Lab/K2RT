// SPDX-License-Identifier: Apache-2.0
#ifndef K2RT46_ROWS_H
#define K2RT46_ROWS_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Same session as k2rt41_open_v1. Contiguous host inputs [rows,8] and
 * [rows,2048]. Eight distinct expert IDs per row. The caller keeps the
 * session and input buffers live and immutable through this blocking call.
 * y[rows,2048] is only committed on success. Close the session on error. */
int k2rt46_top8_rows_v1(void *session, uint32_t layer, uint32_t rows,
                        const int32_t *ids, const float *coeff,
                        const float *x, float *y);
#ifdef __cplusplus
}
#endif
#endif
