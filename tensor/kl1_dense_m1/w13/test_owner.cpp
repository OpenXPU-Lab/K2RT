// SPDX-License-Identifier: Apache-2.0
#include "owner.h"
#include <cassert>
#include <cstdio>
static int fail,held,done,cancelled,stage;
static k2rt_v04_report state{};
static unsigned K,N;
static int acquire(void *,const k2rt41_request_v1 *r) {
    if (r->views[0].write_id!=1) return 0;
    assert(!held);
    held=1;
    return 1;
}
static void finish(void *,const k2rt41_request_v1 *,int success) {
    assert(held);
    held=0;
    if (success) ++done; else ++cancelled;
}
extern "C" k2rt_status k2rt_v04_report_state(k2rt_v04_session *,k2rt_v04_report *p) {
    *p=state;
    return 0;
}
extern "C" k2rt_status k2rt_v04_validate_launch(k2rt_v04_session *,uint32_t pd,uint64_t h,
                                                const k2rt_v04_arg *a,size_t count) {
    assert(held && pd==0 && !state.pending_mask);
    const uint64_t mac[]={5,1,3,K,N,1,0,N,2,8,0x3f800000,0x3f800000,0x3f800000,1,2,0,4};
    const uint64_t sum[]={6,5,2,K,N,1,0,N,1};
    assert((h==10 && count==17) || (h==11 && count==9));
    for (size_t i=0;i<count;i++) {
        assert(a[i].value==(h==10?mac:sum)[i]);
        bool ptr=i<3 || i==14 || i==16;
        assert(a[i].kind==unsigned(ptr?K2RT_V04_PTR:K2RT_V04_U32));
        assert(a[i].offset==(ptr?256:0));
    }
    return fail==1 && h==11;
}
extern "C" k2rt_status k2rt_v04_launch(k2rt_v04_session *,uint32_t pd,uint64_t h,
                                      const k2rt_v04_arg *,size_t) {
    assert(held && pd==0 && h==10u+stage && state.pending_mask==unsigned(stage));
    ++state.launch_attempts;
    if (fail==2 && h==11) return 1;
    ++stage;
    ++state.launches;
    state.pending_mask=1;
    return 0;
}
extern "C" k2rt_status k2rt_v04_wait(k2rt_v04_session *,uint32_t pd) {
    assert(held && !pd && stage==2 && state.pending_mask==1);
    ++state.waits;
    state.pending_mask=0;
    if (fail==4) ++state.d2h_bytes;
    return fail==3;
}
static void test(unsigned k,unsigned n) {
    K=k;
    N=n;
    const char *names[]={"w","s","q","params","p","y"};
    const char *types[]={"Q4_0","F16","I8","F32","F32","F32"};
    const char *layouts[]={"k2rt.w13.n32k32.signed-pairs.v1","k2rt.w13.n32k32.scales.v1",
        "k2rt.w13.dual-a8.tail1024.v1","k2rt.w13.dual-a8.params.v1","k2rt.w13.n32k32.scaled.v1","row_major.v1"};
    const uint64_t rows=n/32,cols=k/32;
    const uint64_t dims[][2]={{rows,cols},{rows,cols},{1,4*k+1024},{1,16},{rows,cols},{1,n}};
    const uint64_t strides[][2]={{cols*512,512},{cols*64,64},{4*k+1024,1},{64,4},{cols*128,128},{4*n,4}};
    k2rt41_view_v1 v[6]{};
    for (unsigned i=0;i<6;i++) v[i]={sizeof(v[i]),0,K2RT41_HBM,i<4?1u:2u,4,5,i+1,1,256,
        dims[i][0]*strides[i][0],names[i],types[i],layouts[i],2,256,dims[i],strides[i]};
    k2rt41_request_v1 r{sizeof(r),6,"dense.m1",K2RT42_W13_IMPL,K2RT42_W13_NUMERIC,K2RT42_W13_MANIFEST,v,nullptr,0};
    for (fail=0;fail<=4;++fail) {
        state={};
        state.pd_mask=1;
        held=done=cancelled=stage=0;
        k2rt42_w13_binding_v1 b{sizeof(b),{sizeof(b.sum),0,4,5,11,
            reinterpret_cast<k2rt_v04_session *>(&state),K2RT42_W13_MANIFEST,nullptr,acquire,finish,0},10};
        k2rt41_stats_v1 stats{};
        stats.size=sizeof(stats);
        auto run=[&]() {return k2rt42_w13_m1_v1(&b,&r,&stats);};
        v[0].write_id=2; assert(run()==K2RT41_INVALID); v[0].write_id=1;
        v[4].allocation=6; assert(run()==K2RT41_INVALID); v[4].allocation=5;
        v[2].layout="ggml.block_q8_K.v1"; assert(run()==K2RT41_INVALID); v[2].layout=layouts[2];
        assert(!held && !state.launch_attempts);
        assert(run()==(fail?K2RT41_FAILED:K2RT41_OK));
        assert(!held && b.sum.retire==unsigned(fail!=0) && cancelled==(fail!=0) && done==!fail);
        assert(stats.launches==(fail==1?0u:fail==2?1u:2u));
        assert(stats.waits==unsigned(fail!=1 && fail!=2));
        if (fail) assert(run()==K2RT41_INVALID);
    }
}
int main() {
    test(2048,1024);
    test(512,2048);
    puts("PASS W13 two-command ABI, layout, reservations and failed dispatch retirement");
}
