// SPDX-License-Identifier: Apache-2.0
#include "shared.h"
#include "provider.h"
#include <cassert>
#include <cstdio>
static const unsigned size46[]={2097152,131072,1048576,65536,8192,8192,65536,4096,4096,2048,16384,1024,8192,8192};
static uint64_t kernels[]={73,81,89};
static Shared46View views[14];
static k2rt_v04_report state;
static unsigned validate,fail,domain;
static void command(unsigned i,unsigned pd,uint64_t h,const k2rt_v04_arg *a,size_t n) {
    const int expected[][7]={{5,6,7,-2048},{8,0,6,-2048,-1024,1,7},{8,5,4,9,-10000},
        {9,10,11,-512},{12,2,10,-512,-2048,3,11},{12,5,4,13,-1}};
    assert(pd==domain && i<6 && h==kernels[i%3] && n==(i%3==0?4u:i%3==1?7u:5u));
    for(unsigned j=0;j<n;++j){
        int ix=expected[i][j]; auto &v=a[j];
        assert(!v.reserved);
        if(ix<0) assert(v.kind==K2RT_V04_U32 && !v.bytes && !v.offset && v.value==unsigned(-ix)%10000);
        else assert(v.kind==K2RT_V04_PTR && v.bytes==size46[ix] && v.value==views[ix].id && v.offset==views[ix].offset);
    }
}
extern "C" int k2rt_v04_validate_launch(k2rt_v04_session*,unsigned pd,uint64_t h,const k2rt_v04_arg *a,size_t n){
    command(validate++,pd,h,a,n);return fail==validate?-1:0;
}
extern "C" int k2rt_v04_launch(k2rt_v04_session*,unsigned pd,uint64_t h,const k2rt_v04_arg *a,size_t n){
    assert(validate==6); command(state.launch_attempts++,pd,h,a,n);
    if(fail==6+state.launch_attempts)return -1;
    ++state.launches;return 0;
}
extern "C" int k2rt_v04_wait(k2rt_v04_session*,unsigned pd){
    assert(pd==domain && !state.waits && state.launches);++state.waits;return fail==13?-1:0;
}
extern "C" int k2rt_v04_report_state(k2rt_v04_session*,k2rt_v04_report *r){
    *r=state;
    if(fail==14)r->pending_mask=1;
    if(fail==15 && state.waits)r->d2h_bytes++;
    return 0;
}
extern "C" int test46(){
    Shared46Result r{};
    for(domain=0;domain<2;++domain){
        for(fail=0;fail<=20;++fail){
            state={};state.pd_mask=state.pinned_mask=1u<<domain;
            validate=0;
            uint64_t base=256;
            for(unsigned i=0;i<14;++i){
                views[i]={domain?17:i+1,base,size46[i]};
                base+=size46[i];
            }
            if(fail==16)views[13]=views[5];
            if(fail==17)views[6].offset=64;
            if(fail==18)views[0].bytes-=256;
            if(fail==19)views[2].offset=UINT64_MAX-255;
            if(fail==20)views[3].id=0;
            int rc=k2rt46_shared_v1(reinterpret_cast<k2rt_v04_session*>(&state),domain,kernels,views,&r);
            assert((rc==0)==(fail==0));
            assert(r.retire==(fail>0 && fail<16));
            unsigned target=(fail==0 || fail==13 || fail==15)?6:fail>=7 && fail<=12?fail-7:0;
            assert(r.launches==target && r.waits==(target!=0) && r.attempts==state.launch_attempts);
        }
    }
    puts("Native17 mock passed, both domains, 2 success and 40 rejection/drain checks");
    return 0;
}
