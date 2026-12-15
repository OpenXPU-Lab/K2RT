/* SPDX-License-Identifier: Apache-2.0 */
#ifndef K2RT_DENSE_PACK_H
#define K2RT_DENSE_PACK_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Loading helpers. No allocation. Source and destination must be disjoint.
 * A multiple of 16 rows, even one tile, may be staged at a time.
 * Return zero on success. Rejected inputs leave the destination unchanged. */
int k2rt_q5k_pack_n16(void *to, size_t capacity, const void *raw, size_t bytes);
int k2rt_q8k_pad320(void *to, size_t capacity, const void *raw, size_t bytes);
/* MAC17 research path. Raw K2048 GGUF Q5 rows in multiples of 32.
 * Provide N*2048 W bytes and N*128 metadata bytes. The X helper consumes
 * 2336 raw Q8_K bytes and emits a 65536-byte panel and 2560-byte padded row.
 * The 4 product lanes are separate K16 groups of one logical M1 input. */
int k2rt_q5k_pack_mac17(void *w,size_t wc,void *meta,size_t mc,const void *src,size_t bytes);
int k2rt_q8k_pack_mac17(void *q,size_t qc,void *pad,size_t pc,const void *src,size_t bytes);
#ifdef __cplusplus
}
#endif
#endif
