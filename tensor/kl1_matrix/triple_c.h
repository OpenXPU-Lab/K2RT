#ifndef K2RT_KL1_TRIPLE_C_H
#define K2RT_KL1_TRIPLE_C_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Three row-major n*k byte code planes, followed by three 64 B max slots.
 * The original source contains n*k/32 consecutive 34-byte Q8_0 blocks. */
int kl1m_pack3(const void *raw, size_t raw_bytes, uint32_t n, uint32_t k,
               uint32_t planes, void *out, size_t out_bytes);

/* Borrow a context and stream opened through kl1m_open. The device views are
 * A[0..2], maxA[0..2], W[0..2], maxW[0..2], P[0..5], maxP[0..5]. The six
 * terms are 00, 01, 10, 11, 02 and 20. See kl1m_run for layout and lifetime. */
int kl1m_run6(void *context, void *stream, uint32_t m, uint32_t n, uint32_t k,
              void *const ptrs[24]);

#ifdef __cplusplus
}
#endif
#endif
