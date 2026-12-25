/* SPDX-License-Identifier: Apache-2.0 */
#ifndef K2RT44_W13EW_PACK_H
#define K2RT44_W13EW_PACK_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

enum {
    K2RT44_W13EW_K = 2048,
    K2RT44_W13EW_N = 12288,
    K2RT44_W13EW_RAW_BYTES = 14155776,
    K2RT44_W13EW_LOW_BYTES = 12582912,
    K2RT44_W13EW_METADATA_BYTES = 3538944,
};

/* Packed outputs contain W13 low weights and four little-endian binary16
 * planes in scale, minimum, factor and minimum-factor order. The three
 * views must be pairwise disjoint. Returns 0 on success, -1 for invalid
 * buffers, sizes or nonfinite factors, -2 on allocation failure. */
int32_t k2rt44_pack_q4k_w13_ew(const void *raw, size_t raw_bytes,
                               void *low, size_t low_bytes, void *metadata, size_t metadata_bytes);
#ifdef __cplusplus
}
#endif
#endif
