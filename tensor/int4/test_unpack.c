#include "int4.h"
#include "k2rt.h"
#include <assert.h>
#include <string.h>

int main(void) {
    uint8_t packed[3] = {0x87,0xf1,0x20};
    const uint8_t scales[4] = {2,3,4,5};
    const int8_t zeros[4] = {1,0,-1,2};
    int8_t out[6] = {0};
    assert(k2rt_unpack_i4(2,3,2,1,packed,3,scales,zeros,4,out,6)==0);
    const int8_t expected[] = {12,-18,3,0,4,0};
    assert(!memcmp(out,expected,sizeof(out)));
    const uint8_t unit=1, huge=255;
    const int8_t zero=0;
    packed[2]=0x0f;
    assert(k2rt_unpack_i4(1,5,3,0,packed,3,&unit,&zero,1,out,5)==0);
    const int8_t unsigned_expected[] = {7,8,1,15,15};
    assert(!memcmp(out,unsigned_expected,sizeof(unsigned_expected)));
    int8_t snapshot[6];
    memcpy(snapshot,out,6);
    assert(k2rt_unpack_i4(1,5,3,0,packed,3,&huge,&zero,1,out,5)==K2RT_UNSUPPORTED);
    packed[2]=0x1f;
    assert(k2rt_unpack_i4(1,5,3,0,packed,3,&unit,&zero,1,out,5)==K2RT_INVALID);
    assert(!memcmp(snapshot,out,6));
    const uint8_t bad_scale=0;
    const int8_t minus_one=-1, high=8;
    assert(k2rt_unpack_i4(1,6,3,0,packed,3,&bad_scale,&zero,1,out,6)==K2RT_INVALID);
    assert(k2rt_unpack_i4(1,6,3,0,packed,3,&unit,&minus_one,1,out,6)==K2RT_INVALID);
    assert(k2rt_unpack_i4(1,6,3,1,packed,3,&unit,&high,1,out,6)==K2RT_INVALID);
    assert(k2rt_unpack_i4(1,6,0,1,packed,3,&unit,&zero,1,out,6)==K2RT_INVALID);
    assert(k2rt_unpack_i4(1,6,3,1,packed,3,scales,zeros,3,out,6)==K2RT_INVALID);
    const uint64_t impossible=(uint64_t)UINT32_MAX*UINT32_MAX;
    assert(k2rt_unpack_i4(UINT32_MAX,UINT32_MAX,1,1,packed,(impossible+1)/2,
                          &unit,&zero,1,out,impossible)==K2RT_INVALID);
    assert(!memcmp(snapshot,out,6));
    for (int sign=0;sign<=1;++sign) for (int code=0;code<16;++code)
        for (int zp=sign?-8:0;zp<=(sign?7:15);++zp) for (int scale=1;scale<=255;++scale) {
            uint8_t nibble=(uint8_t)code, factor=(uint8_t)scale;
            int8_t z=(int8_t)zp, dst=99;
            int expected=((sign && code>=8 ? code-16 : code)-zp)*scale;
            int rc=k2rt_unpack_i4(1,1,1,sign,&nibble,1,&factor,&z,1,&dst,1);
            if (expected>=-128 && expected<=127) assert(rc==0 && dst==expected);
            else assert(rc==K2RT_UNSUPPORTED && dst==99);
        }
    return 0;
}
