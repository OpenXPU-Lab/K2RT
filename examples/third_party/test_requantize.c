#include "requantize.h"
#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    const k2rt_q31_scale scales[]={{1<<30,0},{1<<30,1},{1<<30,2},{1<<30,0}};
    int32_t dots[]={1,2,-4,1000,-1,-2,4,-1000};
    const int32_t bias[]={0,0,0,2};
    int8_t dst[8]={0};
    // First-round +/- 0.5 ties map to +1 and 0. Second-round ties round outwards.
    const int8_t want[]={4,4,2,100,3,2,4,-100};
    assert(!k2rt_requantize_i8(2,4,dots,8,bias,4,scales,4,3,-100,100,dst,8));
    assert(!memcmp(dst,want,8));
    int32_t edge[]={INT32_MIN,INT32_MAX,-1,1};
    k2rt_q31_scale last={INT32_MAX,31};
    assert(!k2rt_requantize_i8(1,4,edge,4,NULL,0,&last,1,0,-128,127,dst,4));
    assert(dst[0]==-1 && dst[1]==1 && !dst[2] && !dst[3]);
    memset(dst,9,8);
    int32_t overflow[]={0,1,0,0};
    assert(k2rt_requantize_i8(1,4,edge,4,overflow,4,&last,1,0,-128,127,dst,4)==K2RT_INVALID);
    assert(k2rt_requantize_i8(2,4,dots,8,bias,4,scales,3,3,-100,100,dst,8)==K2RT_INVALID);
    assert(k2rt_requantize_i8(2,4,dots,8,bias,4,scales,4,3,-100,100,dst,7)==K2RT_INVALID);
    assert(k2rt_requantize_i8(UINT64_MAX,4,dots,8,bias,4,scales,4,3,-100,100,dst,8)==K2RT_INVALID);
    last.right=32;
    assert(k2rt_requantize_i8(1,4,edge,4,NULL,0,&last,1,0,-128,127,dst,4)==K2RT_INVALID);
    for (unsigned i=0;i<8;i++) assert(dst[i]==9);
    puts("PASS bias, per-channel Q31 scales, signed ties, clamp, overflow and no partial writes");
}
