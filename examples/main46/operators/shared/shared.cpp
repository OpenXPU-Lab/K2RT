// SPDX-License-Identifier: Apache-2.0
#include "shared.h"
#include "provider.h"
#include <chrono>

namespace {
using Clock = std::chrono::steady_clock;
using Arg = k2rt_v04_arg;
using Report = k2rt_v04_report;
static_assert(K2RT_V04_ARGS == 17);
constexpr uint64_t sizes[] = {
    2097152,131072,1048576,65536,8192,8192,65536,4096,4096,2048,16384,1024,8192,8192
};
static_assert(sizeof(sizes)/sizeof(*sizes) == S46_COUNT);
struct Cmd { uint64_t handle; unsigned n; Arg args[7]; };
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
int32_t k2rt46_shared_v1(k2rt_v04_session *s, uint32_t pd, const uint64_t *k,
                         const Shared46View *v, Shared46Result *r) {
    if (!r) return -1;
    *r = {};
    if (!s || pd>1 || !k || !v || !k[0] || !k[1] || !k[2] ||
        k[0]==k[1] || k[0]==k[2] || k[1]==k[2]) return -1;
    Arg a[S46_COUNT];
    for (unsigned i=0; i<S46_COUNT; ++i) {
        const auto &w = v[i];
        if (!w.id || w.bytes!=sizes[i] || w.offset%256 || w.offset>UINT64_MAX-w.bytes) return -1;
        for (unsigned j=0; j<i; ++j)
            if (w.id==v[j].id && w.offset<v[j].offset+v[j].bytes && v[j].offset<w.offset+w.bytes)
                return -1;
        a[i]={w.id,w.offset,w.bytes,K2RT_V04_PTR,0};
    }
    const Cmd chain[] = {
        {k[0],4,{a[S46_X],a[S46_QGU],a[S46_ASGU],scalar(2048)}},
        {k[1],7,{a[S46_GU],a[S46_WGU],a[S46_QGU],scalar(2048),scalar(1024),a[S46_DGU],a[S46_ASGU]}},
        {k[2],5,{a[S46_GU],a[S46_X],a[S46_GATE],a[S46_H],scalar(0)}},
        {k[0],4,{a[S46_H],a[S46_QDOWN],a[S46_ASDOWN],scalar(512)}},
        {k[1],7,{a[S46_DOWN],a[S46_WDOWN],a[S46_QDOWN],scalar(512),scalar(2048),a[S46_DDOWN],a[S46_ASDOWN]}},
        {k[2],5,{a[S46_DOWN],a[S46_X],a[S46_GATE],a[S46_Y],scalar(1)}}
    };
    Report pre{}, post{};
    r->retire=1;
    if ((r->status=k2rt_v04_report_state(s,&pre)) || !ready(pre,pd)) return -2;
    for (const auto &op: chain)
        if ((r->status=k2rt_v04_validate_launch(s,pd,op.handle,op.args,op.n))) return -2;
    auto t=Clock::now();
    for (const auto &op: chain) {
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
        post.launch_attempts-pre.launch_attempts!=6 || post.launches-pre.launches!=6 ||
        post.waits-pre.waits!=1 || post.pd_mask!=pre.pd_mask || post.pinned_mask!=pre.pinned_mask ||
        post.h2d_bytes!=pre.h2d_bytes || post.d2h_bytes!=pre.d2h_bytes || post.copy_bytes!=pre.copy_bytes ||
        post.code_h2d_bytes!=pre.code_h2d_bytes || post.code_d2h_bytes!=pre.code_d2h_bytes ||
        post.allocations!=pre.allocations || post.releases!=pre.releases || post.bindings!=pre.bindings)
        return -4;
    r->retire=0;
    return 0;
}
