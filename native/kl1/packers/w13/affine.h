/* SPDX-License-Identifier: Apache-2.0 */
#ifndef K2RT42_AFFINE_PACK_H
#define K2RT42_AFFINE_PACK_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Load any nonempty whole number of N32 tiles. k is 2048 or 4096.
 * bits is 4 for GGUF Q4_K, 5 for Q5_K. Output byte counts per K256 block
 * are 128 low, 16 header and (only for Q5_K) 32 mask. For Q4_K pass NULL,0
 * for masks. Return 0 on success or -1 without writing on rejection.
 * This packing is for unit-scale integer W13 products with a separate
 * affine reduction. It is incompatible with the dual-A8 Q4_0 operator. */
int k2rt42_pack_affine_w13(unsigned bits, unsigned k,
    void *low,size_t low_capacity,void *header,size_t header_capacity,
    void *masks,size_t mask_capacity,const void *raw,size_t raw_bytes);
/* Convert one original GGML Q8_K row (K2048, eight 292-byte blocks).
 * Destination views are q[9216] and aux[320]. No write on rejection. */
int k2rt43_pack_q8k_w13(void *q,size_t q_bytes,void *aux,size_t aux_bytes,
                        const void *raw,size_t raw_bytes);
#ifdef __cplusplus
}
#endif
#endif
