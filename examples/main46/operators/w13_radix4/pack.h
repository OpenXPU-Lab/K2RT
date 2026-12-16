/* SPDX-License-Identifier: Apache-2.0 */
#ifndef K2RT46B_RADIX4_PACK_H
#define K2RT46B_RADIX4_PACK_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/*
 * Logical (K,N) is (2048,12288) or (4096,2048).
 * All buffer sizes are exact: original Q5_K is 176*N*(K/256), W is K*N,
 * and meta is 36*N*(K/256). Buffers must be disjoint.
 * W order is [N/32][hi,lo][K/32][16 adjacent K pairs][32 lanes].
 * Meta is E3's four little-endian FP16 planes: sc, mn, d, dmin.
 * Returns 0 on success or -1 without modifying the output.
 */
int k2rt46b_pack_q5k_radix4(uint32_t k, uint32_t n, const void *raw, size_t raw_bytes,
                            void *w, size_t w_bytes, void *meta, size_t meta_bytes);
int k2rt46b_unpack_q5k_radix4(uint32_t k, uint32_t n, const void *w, size_t w_bytes,
                              const void *meta, size_t meta_bytes, void *raw, size_t raw_bytes);
#ifdef __cplusplus
}
#endif
#endif
