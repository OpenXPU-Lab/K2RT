#ifndef K2RT_INT4_H
#define K2RT_INT4_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Row-major nibble stream (low first). Integer affine dequantization.
 * rows x columns; groups restart at each row. scale/zero arrays have one
 * element or rows * ceil(columns/group) elements. Caller owns disjoint buffers.
 * Errors leave dst unchanged. No allocation and no device operations. */
int32_t k2rt_unpack_i4(uint32_t rows, uint32_t columns, uint32_t group,
    int32_t signed_codes, const uint8_t *packed, uint64_t packed_bytes,
    const uint8_t *scales, const int8_t *zeros, uint64_t params,
    int8_t *dst, uint64_t dst_bytes);
#ifdef __cplusplus
}
#endif
#endif
