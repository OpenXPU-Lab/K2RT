#ifndef K2RT_MATMUL_INTEGER_H
#define K2RT_MATMUL_INTEGER_H
#include "k2rt.h"
#ifdef __cplusplus
extern "C" {
#endif
enum { K2RT_U8=2, K2RT_I8=3 }; /* ONNX element types */
/* Dense row-major A[m,k] and B[k,n], scalar zero points, C[m,n] int32.
 * 1<=k<=64. The centered A and B must fit int8. Arrays must not overlap.
 * Sizes are exact byte lengths. A device error may leave partial output.
 * completed counts only successfully returned KL1 graphs. */
int32_t k2rt_matmul_integer(int32_t hal,uint32_t m,uint32_t k,uint32_t n,
    uint32_t a_type,const void *a,uint64_t a_bytes,int32_t az,
    uint32_t b_type,const void *b,uint64_t b_bytes,int32_t bz,
    int32_t *y,uint64_t y_bytes,uint32_t *completed);
#ifdef __cplusplus
}
#endif
#endif
