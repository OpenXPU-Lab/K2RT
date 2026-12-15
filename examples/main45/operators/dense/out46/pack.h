/* SPDX-License-Identifier: Apache-2.0 */
#ifndef K2RT44_OUT46_PACK_H
#define K2RT44_OUT46_PACK_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    K2RT44_Q6_OUT_K = 4096,
    K2RT44_Q6_OUT_N = 2048,
    K2RT44_Q6_OUT_RAW_BYTES = 6881280,
    K2RT44_Q6_OUT_W_BYTES = 8388608,
    K2RT44_Q6_OUT_SCALE_BYTES = 2097152,
};

/* K4096 N2048 GGUF Q6_K to the community K16 on-chip format.
 * W is signed int8 [N/32,K/16,16,32].
 * Scale is little-endian FP32 [N/32,K/16,32].
 * Lengths are exact. All three buffers must be live and disjoint.
 * Returns 0 on success, -1 without writing on validation failure. */
int32_t k2rt44_pack_q6k_out_onchip(const void *raw, size_t raw_bytes, void *w, size_t w_bytes,
                                   void *scale, size_t scale_bytes);
#ifdef __cplusplus
}
#endif
#endif
