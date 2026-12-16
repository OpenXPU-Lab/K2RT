/* SPDX-License-Identifier: Apache-2.0 */
#ifndef K2RT46B_NORMAL_H
#define K2RT46B_NORMAL_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Convert the four little-endian FP16 metadata planes in-place, after
 * pack or before unpack. Exclusive, unpublished storage only. Check the
 * layout ID separately. Return -1 without writing on malformed data. */
int k2rt46b_meta_to_normal10(uint32_t k, uint32_t n, void *metadata, size_t bytes);
int k2rt46b_meta_from_normal10(uint32_t k, uint32_t n, void *metadata, size_t bytes);
#ifdef __cplusplus
}
#endif
#endif
