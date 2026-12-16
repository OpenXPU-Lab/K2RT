/* SPDX-License-Identifier: Apache-2.0 */
#include "owner.h"
#include <cassert>
#include <cstdio>

namespace {
using U=uint64_t;
constexpr unsigned count=K2RT45_IQ4_VIEW_COUNT;
constexpr auto X=K2RT45_IQ4_X,W=K2RT45_IQ4_W,S=K2RT45_IQ4_S,D=K2RT45_IQ4_D,
               Q=K2RT45_IQ4_Q,G=K2RT45_IQ4_GAIN,P=K2RT45_IQ4_P,Y=K2RT45_IQ4_Y;
struct Mock {
    U k,n;
    uint32_t pd;
    unsigned fail;
    unsigned validates=0,acquires=0,finishes=0;
    bool active=false,published=false;
    k2rt_v04_report report{};
    Mock(U k_,U n_,uint32_t pd_,unsigned fail_):k(k_),n(n_),pd(pd_),fail(fail_) {
        report.pd_mask=report.pinned_mask=1U<<pd;
    }
    k2rt_v04_session *session() { return reinterpret_cast<k2rt_v04_session *>(this); }
};
Mock &get(k2rt_v04_session *s) { return *reinterpret_cast<Mock *>(s); }
U size(const Mock &m,unsigned i) {
    const U b=m.k/256, g=m.k/32;
    const U sizes[]={b*320,m.k*m.n,g*m.n,b*m.n*4,g*1024,64,g*m.n*4,m.n*4};
    return sizes[i];
}
void check_args(Mock &m,U kernel,const k2rt_v04_arg *a,size_t n) {
    const U args[3][7]={{X+1,Q+1,G+1,m.k},{P+1,W+1,Q+1,m.k,m.n},
                        {P+1,S+1,D+1,G+1,Y+1,m.k,m.n}};
    constexpr unsigned lengths[]={4,5,7}, pointers[]={3,3,5};
    const unsigned i=kernel-100;
    assert(i<3 && n==lengths[i]);
    for (unsigned j=0; j<n; ++j) {
        const bool ptr=j<pointers[i];
        assert(a[j].value==args[i][j] && a[j].kind==(ptr?K2RT_V04_PTR:K2RT_V04_U32) &&
               a[j].offset==(ptr?256:0) && a[j].bytes==(ptr?size(m,a[j].value-1):0) && !a[j].reserved);
    }
}
int acquire(void *ctx,const k2rt41_request_v1 *) {
    auto &m=*static_cast<Mock *>(ctx);
    assert(!m.active && !m.acquires);
    ++m.acquires;
    if (m.fail==1) return 0;
    m.active=true;
    return 1;
}
void finish(void *ctx,const k2rt41_request_v1 *,int ok) {
    auto &m=*static_cast<Mock *>(ctx);
    assert(m.active && !m.finishes);
    m.active=false;
    m.published=ok;
    ++m.finishes;
}
}

extern "C" k2rt_status k2rt_v04_report_state(k2rt_v04_session *p,k2rt_v04_report *r) {
    *r=get(p).report;
    return 0;
}
extern "C" k2rt_status k2rt_v04_validate_launch(k2rt_v04_session *p,uint32_t pd,U handle,
                                                const k2rt_v04_arg *a,size_t n) {
    auto &m=get(p);
    assert(m.active && pd==m.pd && handle==100+m.validates && !m.report.launch_attempts);
    check_args(m,handle,a,n);
    return m.fail==2+m.validates++;
}
extern "C" k2rt_status k2rt_v04_launch(k2rt_v04_session *p,uint32_t pd,U handle,
                                       const k2rt_v04_arg *a,size_t n) {
    auto &m=get(p);
    assert(m.active && pd==m.pd && handle==100+m.report.launch_attempts && m.validates==3);
    check_args(m,handle,a,n);
    if (m.fail==5+m.report.launch_attempts++) return 1;
    ++m.report.launches;
    m.report.pending_mask=1U<<pd;
    return 0;
}
extern "C" k2rt_status k2rt_v04_wait(k2rt_v04_session *p,uint32_t pd) {
    auto &m=get(p);
    assert(m.active && m.report.launches==3 && m.pd==pd);
    ++m.report.waits;
    if (m.fail==8) return 1;
    if (m.fail==9) ++m.report.copy_bytes;
    m.report.pending_mask=0;
    return 0;
}

int main() {
    for (unsigned shape=0; shape<2; ++shape) for (unsigned pd=0; pd<2; ++pd) for (unsigned fail=0; fail<=11; ++fail) {
        const U k=shape?4096:2048,n=shape?2048:12288,b=k/256,g=k/32,t=n/32;
        Mock m(k,n,pd,fail);
        const U dims[count][4]={{1,b},{t,g,32,32},{t,g,32},{t,b,32},{g,32,32},{b},{t,g,32},{1,n}};
        const U strides[count][4]={{b*320,320},{g*1024,1024,32,1},{g*32,32,1},{b*128,128,4},
                                   {1024,32,1},{4},{g*128,128,4},{n*4,4}};
        const char *names[]={"x","w","s","d","q","gain","p","y"};
        const char *types[]={"Q8_K","I8","I8","F32","I8","F32","F32","F32"};
        const char *layouts[]={"k2rt.q8k.pad320.v1","k2rt.w8.n32k32.i8.v1","iq4xs.n32k32.signed-scale.v1",
                               "iq4xs.n32k256.widened-half.v1","k2rt.w8.k32.broadcast32.v1",
                               "k2rt.q8k.gain-pad64.v1","iq4xs.n32k32.integer-dot.v1","row_major.v1"};
        const uint32_t ranks[]={2,4,3,3,3,1,3,2};
        k2rt41_view_v1 views[count]{};
        for (unsigned i=0; i<count; ++i)
            views[i]={sizeof(views[i]),pd,K2RT41_HBM,i<4?uint32_t(K2RT41_READ):uint32_t(K2RT41_WRITE),
                      41,44,i+1,7,256,size(m,i),names[i],types[i],layouts[i],ranks[i],256,dims[i],strides[i]};
        if (fail==10) views[P].allocation=views[W].allocation;
        if (fail==11) views[D].generation=45;
        const k2rt41_request_v1 req{sizeof(req),count,"dense.m1",K2RT45_IQ4_IMPL,K2RT45_IQ4_NUMERIC,
                                    K2RT45_IQ4_MANIFEST,views,nullptr,0};
        const k2rt_dense_binding_v1 nested{sizeof(nested),pd,41,44,101,m.session(),
                                          K2RT45_IQ4_MANIFEST,&m,acquire,finish,0};
        k2rt45_iq4_binding_v1 binding{sizeof(binding),nested,100,102};
        k2rt41_stats_v1 stats{};
        stats.size=sizeof(stats);
        const int rc=k2rt45_iq4xs_w8_m1_v1(&binding,&req,&stats);
        assert(!m.active);
        if (!fail) {
            assert(rc==K2RT41_OK && stats.launches==3 && stats.waits==1 && m.published && !binding.ordered.retire);
        } else if (fail==1 || fail>=10) {
            assert(rc==K2RT41_INVALID && !m.finishes && !m.published && !binding.ordered.retire);
        } else {
            assert(rc==K2RT41_FAILED && m.finishes==1 && !m.published && binding.ordered.retire);
        }
    }
    std::puts("IQ45 native C ABI mock passed 48 cases");
}
