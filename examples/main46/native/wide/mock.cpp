// SPDX-License-Identifier: Apache-2.0
#include "wide.h"
#include "provider.h"
#include <cassert>
#include <cstdio>
#include <initializer_list>
static uint64_t kernels[]={73,81,89,97,101};
static WideView views[53];
static k2rt_v04_report state;
static unsigned validate,fail,domain,m,k,n,length;
static void command(unsigned i,unsigned pd,uint64_t h,const k2rt_v04_arg *a,size_t count) {
    assert(pd==domain && i<length);
    const unsigned stripes=m/4;
    const unsigned stride=k==2048?320:128;
    auto view=[&](unsigned j,unsigned ix,unsigned off=0,unsigned bytes=0) {
        const auto &v=views[ix];auto &arg=a[j];
        assert(!arg.reserved && arg.kind==K2RT_V04_PTR && arg.value==v.id &&
               arg.offset==v.offset+off && arg.bytes==(bytes?bytes:v.bytes));
    };
    auto u32=[&](unsigned j,unsigned value) {
        auto &arg=a[j];
        assert(!arg.reserved && arg.kind==K2RT_V04_U32 && !arg.offset && !arg.bytes && arg.value==value);
    };
    assert(count>=2);
    u32(count-2,k);
    u32(count-1,i>0 && i<stripes?i:n);
    if(i<stripes) {
        assert(count==12 && h==kernels[i?1:0]);
        for(unsigned j=0;j<4;j++){
            view(j,5+(4*i+j)*3);
            view(4+j,6+(4*i+j)*3);
        }
        view(8,1);view(9,2,i*4*stride,4*stride);
    } else if(i==stripes) {
        assert(count==5 && h==kernels[2]);
        view(0,1);view(1,0,0,k*n/2);view(2,3);
    } else if(i==stripes+1) {
        assert(count==6 && h==kernels[3]);
        view(0,3);view(1,0);view(2,2);view(3,4);
    } else {
        unsigned block=i-stripes-2;
        assert(count==7 && h==kernels[4]);
        view(0,4,block*16*n,16*n);
        for(unsigned j=0;j<4;++j)view(j+1,7+(4*block+j)*3);
    }
}
extern "C" int k2rt_v04_validate_launch(k2rt_v04_session*,unsigned pd,uint64_t h,const k2rt_v04_arg *a,size_t n){
    command(validate++,pd,h,a,n);return fail==validate?-1:0;
}
extern "C" int k2rt_v04_launch(k2rt_v04_session*,unsigned pd,uint64_t h,const k2rt_v04_arg *a,size_t n){
    assert(validate==length); command(state.launch_attempts++,pd,h,a,n);
    if(fail==length+state.launch_attempts)return -1;
    ++state.launches;return 0;
}
extern "C" int k2rt_v04_wait(k2rt_v04_session*,unsigned pd){
    assert(pd==domain && !state.waits && state.launches);++state.waits;return fail==2*length+1?-1:0;
}
extern "C" int k2rt_v04_report_state(k2rt_v04_session*,k2rt_v04_report *r){
    *r=state;
    if(fail==2*length+2)r->pending_mask=1;
    if(fail==2*length+3 && state.waits)r->d2h_bytes++;
    return 0;
}
extern "C" int test46(){
    WideResult r{};
    unsigned positive=0,negative=0;
    for(domain=0;domain<2;++domain) for(auto rows:{8u,16u}) for(auto depth:{512u,2048u}){
        m=rows;k=depth;n=k==512?2048:1024;length=2+m/2;
        const unsigned stride=k==2048?320:128, count=5+3*m;
        const unsigned sizes[]={146*k*n/256,32*k,m*stride,k*n*m/8,4*n*m,4*k+1024,stride,4*n};
        unsigned f=2*length+3;
        for(fail=0;fail<=f+9;++fail){
            state={};state.pd_mask=state.pinned_mask=1u<<domain;
            validate=0;
            uint64_t base=256;
            for(unsigned i=0;i<count;++i){
                views[i]={domain?17:i+1,base,sizes[i<5?i:5+(i-5)%3]};
                base+=(views[i].bytes+255)&~255ULL;
            }
            if(fail==f+1){views[7].id=views[3].id;views[7].offset=views[3].offset;}
            if(fail==f+2)views[6].offset=64;
            if(fail==f+3)views[0].bytes-=256;
            if(fail==f+4)views[2].offset=UINT64_MAX-255;
            if(fail==f+5)views[3].id=0;
            if(fail==f+6)kernels[4]=kernels[2];
            int rc=k2rt46_wide_v1(reinterpret_cast<k2rt_v04_session*>(&state),domain,fail==f+7?4:m,
                    k,fail==f+8?64:n,kernels,views,fail==f+9?count-1:count,&r);
            kernels[4]=101;
            assert((rc==0)==(fail==0));
            assert(r.retire==(fail>0 && fail<=f));
            unsigned target=(fail==0 || fail==f-2 || fail==f)?length:
                            fail>length && fail<=2*length?fail-length-1:0;
            assert(r.launches==target && r.waits==(target!=0) && r.attempts==state.launch_attempts);
            if (fail) ++negative;else ++positive;
        }
    }
    printf("wide Native17 mock: %u successes, %u rejections/drains\n",positive,negative);
    return 0;
}
