#ifndef K2RT_REQUANTIZE_H
#define K2RT_REQUANTIZE_H
#include "k2rt.h"
#include <limits.h>
#include <stddef.h>

typedef struct {
    int32_t multiplier;   /* Nonnegative Q31 significand. */
    uint32_t right;       /* Additional division by 2^right, 0..31. */
} k2rt_q31_scale;

/* Dense [positions,channels] or flattened NHWC. Sizes count elements.
 * Input arrays must not overlap dst. Bias is optional. Supply either one
 * scale or one per channel. ReLU/ReLU6 are quantized clamp bounds.
 * No output is written if validation or the checked bias addition fails. */
static inline int32_t k2rt_requantize_i8(
    uint64_t positions,uint64_t channels,const int32_t *acc,uint64_t acc_count,
    const int32_t *bias,uint64_t bias_count,const k2rt_q31_scale *scales,uint64_t scale_count,
    int32_t zero_point,int32_t lo,int32_t hi,int8_t *dst,uint64_t dst_count) {
    if (!positions || !channels || positions>SIZE_MAX/sizeof(*acc)/channels ||
        !acc || !scales || !dst || acc_count!=positions*channels || dst_count!=acc_count ||
        bias_count!=(bias?channels:0) || (scale_count!=1 && scale_count!=channels) ||
        scale_count>SIZE_MAX/sizeof(*scales) || zero_point< -128 || zero_point>127 ||
        lo< -128 || hi>127 || lo>hi) return K2RT_INVALID;
    for (uint64_t j=0;j<scale_count;j++)
        if (scales[j].multiplier<0 || scales[j].right>31) return K2RT_INVALID;
    if (bias) for (uint64_t i=0;i<acc_count;i++) {
        int64_t sum=(int64_t)acc[i]+bias[i%channels];
        if (sum<INT32_MIN || sum>INT32_MAX) return K2RT_INVALID;
    }
    for (uint64_t i=0;i<acc_count;i++) {
        uint64_t j=i%channels;
        k2rt_q31_scale scale=scales[scale_count==1?0:j];
        int64_t product=((int64_t)acc[i]+(bias?bias[j]:0))*scale.multiplier;
        // Round the high product to nearest, ties toward positive infinity.
        int64_t nudge=product>=0 ? INT64_C(1)<<30 : 1-(INT64_C(1)<<30);
        int64_t high=(product+nudge)/(INT64_C(1)<<31);
        // For the second rounding, both positive and negative ties go outwards.
        int64_t half=scale.right ? INT64_C(1)<<(scale.right-1) : 0;
        int64_t mag=((high<0?-high:high)+half)>>scale.right;
        int64_t result=(high<0?-mag:mag)+zero_point;
        dst[i]=(int8_t)(result>hi ? hi : result<lo ? lo : result);
    }
    return K2RT_OK;
}
#endif
