/* SPDX-License-Identifier: Apache-2.0 */
#ifndef IQ46_PACK_H
#define IQ46_PACK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    size_t raw_bytes, packed_bytes, weight_offset, scale_offset, factor_offset;
    size_t weight_bytes, scale_bytes, factor_bytes;
} iq46_iq4_layout;

/* One packed allocation contains W, S and D in that order. Each offset is
 * 256-aligned. Reject incompatible sizes, contents or overlapping spans. */
int iq46_iq4_requirements(uint32_t k,uint32_t n,iq46_iq4_layout *layout);
int iq46_iq4_pack(uint32_t k,uint32_t n,const void *raw,size_t raw_bytes,void *packed,size_t packed_bytes);
int iq46_iq4_restore(uint32_t k,uint32_t n,const void *packed,size_t packed_bytes,void *raw,size_t raw_bytes);

#ifdef __cplusplus
}
#endif
#endif
