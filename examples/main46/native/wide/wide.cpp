// SPDX-License-Identifier: Apache-2.0
#include "wide.h"
#include "provider.h"
#include <chrono>

namespace {
using Clock = std::chrono::steady_clock;
using Arg = k2rt_v04_arg;
using Report = k2rt_v04_report;
static_assert(K2RT_V04_ARGS == 17);
struct Cmd { uint64_t handle; unsigned n; Arg args[12]; };
Arg scalar(unsigned x) { return {x,0,0,K2RT_V04_U32,0}; }
bool ready(const Report &r, unsigned pd) {
    return (r.pd_mask & (1u<<pd)) && (r.pinned_mask & (1u<<pd)) && !r.pending_mask &&
           !r.ambiguous_mask && !r.failed && !r.closing && !r.status && !r.sdk &&
           !r.release_status && !r.release_sdk;
}
uint64_t ns(Clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-t).count();
}
}
extern "C" __attribute__((visibility("default")))
int32_t k2rt46_wide_v1(k2rt_v04_session *s, uint32_t pd, uint32_t m, uint32_t k,
                        uint32_t n, const uint64_t *h, const WideView *v, uint32_t count, WideResult *r) {
    if (!r) return -1;
    *r={};
    if (!s || pd>1 || !h || !v || (m!=8 && m!=16) || count!=5+3*m ||
        !((k==2048 && n==1024)||(k==512 && n==2048))) return -1;
    for (unsigned i=0;i<5;++i) {
        if (!h[i]) return -1;
        for (unsigned j=0;j<i;++j) if (h[j]==h[i]) return -1;
    }
    const unsigned stride=k==2048?320:128;
    const unsigned sizes[]={k*n/256*146,k*32,stride*m,k*n/8*m,n*4*m,4*k+1024,stride,n*4};
    Arg a[53];
    for (unsigned i=0;i<count;++i) {
        const auto &w=v[i];
        if (!w.id || w.bytes!=sizes[i<5?i:5+(i-5)%3] || w.offset%256 || w.offset>UINT64_MAX-w.bytes) return -1;
        for (unsigned j=0;j<i;++j)
            if (w.id==v[j].id && w.offset<v[j].offset+v[j].bytes && v[j].offset<w.offset+w.bytes)
                return -1;
        a[i]={w.id,w.offset,w.bytes,K2RT_V04_PTR,0};
    }
    auto slice=[&](unsigned i,unsigned offset,unsigned bytes) {
        return Arg{v[i].id,v[i].offset+offset,bytes,K2RT_V04_PTR,0};
    };
    Cmd chain[10]{};
    unsigned length=0;
    for (unsigned i=0;i<m;i+=4) {
        const auto *b=a+5+3*i;
        chain[length++]={h[i?1:0],12,{b[0],b[3],b[6],b[9],b[1],b[4],b[7],b[10],
                         a[1],slice(2,i*stride,4*stride),scalar(k),scalar(i?i/4:n)}};
    }
    chain[length++]={h[2],5,{a[1],slice(0,0,k*n/2),a[3],scalar(k),scalar(n)}};
    chain[length++]={h[3],6,{a[3],a[0],a[2],a[4],scalar(k),scalar(n)}};
    for (unsigned i=0;i<m;i+=4) {
        const auto *b=a+5+3*i;
        chain[length++]={h[4],7,{slice(4,i*n*4,n*16),b[2],b[5],b[8],b[11],scalar(k),scalar(n)}};
    }
    Report pre{}, post{};
    r->retire=1;
    if ((r->status=k2rt_v04_report_state(s,&pre)) || !ready(pre,pd)) return -2;
    for (unsigned idx=0;idx<length;++idx)
        { const auto &op=chain[idx]; if ((r->status=k2rt_v04_validate_launch(s,pd,op.handle,op.args,op.n))) return -2; }
    auto t=Clock::now();
    for (unsigned idx=0;idx<length;++idx) {
        const auto &op=chain[idx];
        ++r->attempts;
        r->status=k2rt_v04_launch(s,pd,op.handle,op.args,op.n);
        if (r->status) break;
        ++r->launches;
    }
    r->submit_ns=ns(t);
    if (r->launches) {
        t=Clock::now();
        ++r->waits;
        r->drain=k2rt_v04_wait(s,pd);
        r->wait_ns=ns(t);
    }
    if (r->status || r->drain) return -3;
    if ((r->status=k2rt_v04_report_state(s,&post)) || !ready(post,pd) ||
        post.launch_attempts-pre.launch_attempts!=length || post.launches-pre.launches!=length ||
        post.waits-pre.waits!=1 || post.pd_mask!=pre.pd_mask || post.pinned_mask!=pre.pinned_mask ||
        post.h2d_bytes!=pre.h2d_bytes || post.d2h_bytes!=pre.d2h_bytes || post.copy_bytes!=pre.copy_bytes ||
        post.code_h2d_bytes!=pre.code_h2d_bytes || post.code_d2h_bytes!=pre.code_d2h_bytes ||
        post.allocations!=pre.allocations || post.releases!=pre.releases || post.bindings!=pre.bindings)
        return -4;
    r->retire=0;
    return 0;
}
