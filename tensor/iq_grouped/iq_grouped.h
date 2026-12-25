#ifndef K2RT_IQ_GROUPED_H
#define K2RT_IQ_GROUPED_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Host x86 AVX2+FMA+F16C, little endian. One expert, W[n,k] in original
 * GGUF blocks. Each input is one packed GGML Q8_K row, including valid
 * bsums, with digits in [-127,127]. Rows need not be adjacent. Outputs are
 * disjoint n-float buffers and inputs must remain valid for the whole call.
 * Eligible type IDs: 19 IQ1_S, 29 IQ1_M, 16 IQ2_XXS, 17 IQ2_XS.
 * 0 success, 1 layout/argument, 2 unsupported CPU, 3 numerical input/output.
 * A failed call invalidates all outputs. No device calls or CPU fallback. */
int k2rt_iq_group_v1(uint32_t type, uint32_t m, uint32_t n, uint32_t k,
                     const void *w, uint64_t w_bytes, const void *const *x,
                     uint64_t x_row_bytes, float *const *y, uint64_t y_row_bytes);
#ifdef __cplusplus
}
#endif
#endif
