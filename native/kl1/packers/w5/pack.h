/* SPDX-License-Identifier: Apache-2.0 */
#ifndef K2RT46_W8_PACK_H
#define K2RT46_W8_PACK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Supported (k,n): (2048,12288), (4096,2048).
 * All three buffers are caller-owned, disjoint, and have exactly the declared
 * byte lengths. W is int8 [n/32,k/32,32,32] with values in [0,31].
 * Header is the original [n,k/256,16] byte representation.
 * Returns 0 on success, -1 on rejection without modifying the outputs.
 */
int k2rt46_pack_q5k_w8(uint32_t k, uint32_t n, const void *raw, size_t raw_bytes,
                       void *w, size_t w_bytes, void *header, size_t header_bytes);
int k2rt46_unpack_q5k_w8(uint32_t k, uint32_t n, const void *w, size_t w_bytes,
                         const void *header, size_t header_bytes, void *raw, size_t raw_bytes);

/* Q4_K Out supports (4096,2048). Same contract as Q5, with W codes in [0,15]. */
int k2rt46_pack_q4k_out_w8(uint32_t k, uint32_t n, const void *raw, size_t raw_bytes,
                           void *w, size_t w_bytes, void *header, size_t header_bytes);
int k2rt46_unpack_q4k_out_w8(uint32_t k, uint32_t n, const void *w, size_t w_bytes,
                             const void *header, size_t header_bytes, void *raw, size_t raw_bytes);

#ifdef __cplusplus
}
#endif

#endif
