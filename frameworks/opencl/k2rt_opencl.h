#ifndef K2RT_OPENCL_H
#define K2RT_OPENCL_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Generated specialization. Dense row-major signed bytes, int32 result.
 * Use exactly global={N,M} with zero offsets. Pointers must designate
 * disjoint, accessible buffers. On error discard partial output. */
int32_t k2rt_opencl_mm(int32_t hal, const uint64_t global[2],
    const int8_t *a, uint64_t a_bytes, const int8_t *b, uint64_t b_bytes,
    int32_t *y, uint64_t y_bytes, uint32_t *completed);
#ifdef __cplusplus
}
#endif
#endif
