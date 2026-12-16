// SPDX-License-Identifier: Apache-2.0
#include "hc.h"
#include "provider.h"
#include <chrono>

namespace {
using Clock = std::chrono::steady_clock;
using Arg = k2rt_v04_arg;
using Report = k2rt_v04_report;
static_assert(K2RT_V04_ARGS == 17);
constexpr uint64_t sizes[] = {
    2359296,147456,2097152,131072,32768,262144,16384,1152,1024,64,8192,512,32768,8192
};
static_assert(sizeof(sizes)/sizeof(*sizes) == HC46_COUNT);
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
int32_t k2rt46_hc_v1(k2rt_v04_session *s, uint32_t pd, const uint64_t *k,
                         const Hc46View *v, Hc46Result *r) {
    if (!r) return -1;
    *r = {};
    if (!s || pd>1 || !k || !v || !k[0] || !k[1] || !k[2] || !k[3] || k[3]==k[0] || k[3]==k[2] ||
        k[0]==k[1] || k[0]==k[2] || k[1]==k[2]) return -1;
    Arg a[HC46_COUNT];
    for (unsigned i=0; i<HC46_COUNT; ++i) {
        const auto &w = v[i];
        if (!w.id || w.bytes!=sizes[i] || w.offset%256 || w.offset>UINT64_MAX-w.bytes) return -1;
        for (unsigned j=0; j<i; ++j)
            if (w.id==v[j].id && w.offset<v[j].offset+v[j].bytes && v[j].offset<w.offset+w.bytes)
                return -1;
        a[i]={w.id,w.offset,w.bytes,K2RT_V04_PTR,0};
    }
    const Cmd chain[] = {
        {k[0],4,{a[HC46_X],a[HC46_QHD],a[HC46_ASHD],scalar(8192)}},
        {k[3],7,{a[HC46_HD],a[HC46_WHD],a[HC46_QHD],scalar(8192),scalar(288),a[HC46_DHD],a[HC46_ASHD]}},
        {k[2],5,{a[HC46_HD],a[HC46_X],a[HC46_INJECT],a[HC46_LO],scalar(0)}},
        {k[0],4,{a[HC46_LO],a[HC46_QHU],a[HC46_ASHU],scalar(256)}},
        {k[1],7,{a[HC46_HU],a[HC46_WHU],a[HC46_QHU],scalar(256),scalar(8192),a[HC46_DHU],a[HC46_ASHU]}},
        {k[2],5,{a[HC46_HU],a[HC46_X],a[HC46_INJECT],a[HC46_Y],scalar(1)}}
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
