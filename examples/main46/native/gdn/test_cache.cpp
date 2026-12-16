// SPDX-License-Identifier: Apache-2.0
#include "gdn_state_cache.h"
#include <cmath>
#include <cstdlib>
namespace plan { constexpr unsigned gdn_pool_slots[2][3]={{21,22,23},{24,25,26}}; }
#include <algorithm>
#include <cfenv>
#include <stdexcept>
#include <string>

#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>

struct k2rt_v04_session {
    struct Plan { std::size_t count; uint32_t pd; };
    std::vector<Plan> plans;
    k2rt_v04_report report{};
    bool inject_status{}, pending_error{};
};
extern "C" {
k2rt_status k2rt_v04_upload(k2rt_v04_session* s, uint32_t pd, uint64_t id, uint64_t off, const void* src, uint64_t n) {
    assert(pd<2 && id && !(off&63) && src && n);
    s->report.h2d_bytes+=n;
    return 0;
}
k2rt_status k2rt_v04_download(k2rt_v04_session* s, uint32_t pd, uint64_t id, uint64_t off, void* dest, uint64_t n) {
    assert(pd<2 && id && !(off&63) && dest && n);
    s->report.d2h_bytes+=n;
    std::memset(dest,n>4096 ? int(s->report.waits&127) : 0,n);
    if (n<=4096 && !s->inject_status) {
        auto* b=static_cast<uint8_t*>(dest);
        for(std::size_t i=0;i<n;i+=64) b[i]=1;
    }
    return 0;
}
k2rt_status k2rt_v04_report_state(k2rt_v04_session* s, k2rt_v04_report* out) {
    *out=s->report;
    return 0;
}
k2rt_status k2rt_v04_graph_prepare(k2rt_v04_session* s, const k2rt_v04_graph_command* c,
                                  size_t n, uint64_t* graph, size_t* failed) {
    assert(n>=9 && n<=14 && !*graph && *failed==SIZE_MAX);
    const auto p=c[0].pd;
    assert(p<2 && c[n-1].kind==K2RT_V04_GRAPH_WAIT && c[n-1].pd==p);
    for(std::size_t i=0;i<n-1;++i) {
        const auto& op=c[i];
        assert(op.kind==K2RT_V04_GRAPH_LAUNCH && op.pd==p && op.id>=40 && op.id<58);
        const auto& im=gdn46::image_specs()[op.id-40];
        assert(im.count==op.arg_count && im.clusters==4);
        for(std::size_t j=0;j<op.arg_count;++j) {
            const auto& arg=op.args[j];
            assert(arg.kind==im.kinds[j] && !arg.reserved);
            if (arg.kind==K2RT_V04_PTR)
                assert(arg.value>=10 && arg.value<=12 && !(arg.offset&255) && arg.bytes);
            else
                assert(!arg.offset && !arg.bytes);
        }
    }
    s->plans.push_back({n-1,p});
    *graph=s->plans.size();
    return 0;
}
k2rt_status k2rt_v04_graph_execute(k2rt_v04_session* s, uint64_t graph, size_t* failed) {
    assert(graph>0 && graph<=s->plans.size() && *failed==SIZE_MAX);
    const auto& g=s->plans[graph-1];
    if (s->pending_error) {
        s->report.pending_mask=1u<<g.pd;
        *failed=2;
        return K2RT_BACKEND;
    }
    s->report.launches+=g.count;
    s->report.launch_attempts+=g.count;
    ++s->report.waits;
    return 0;
}
k2rt_status k2rt_v04_wait(k2rt_v04_session* s, uint32_t pd) {
    assert(s->report.pending_mask==(1u<<pd));
    s->report.pending_mask=0;
    return 0;
}
}

using U=unsigned long long;
using Bytes=std::vector<uint8_t>;
using gdn46::history_bytes;
using gdn46::state_bytes;
struct View { uint64_t id,offset,bytes; };
void check(bool ok,const char* tag) { if (!ok) throw std::runtime_error(tag); }
void rc(int n,const char* tag) { check(n==0,tag); }
uint64_t ns(){return 0;}
extern "C" {
k2rt_status k2rt_v04_bind(k2rt_v04_session*,uint32_t,const k2rt_v04_image*,const void*,size_t,uint64_t*) {
    return K2RT_INVALID;
}
k2rt_status k2rt_v04_bind_sd(k2rt_v04_session*,uint32_t,const k2rt_v04_image*,const void*,size_t,uint64_t*) {
    return K2RT_INVALID;
}
}
struct Owner {
    k2rt_v04_session* s{};
    uint64_t bound_count{},bound_bytes{},expected_launches{},expected_waits{},expected_h2d{},expected_d2h{},generation=15;
    uint64_t hot_h2d[2]{},hot_d2h[2]{};
    bool ready=true,trace=false;
    View view(unsigned,std::size_t,uint64_t,uint64_t);
    Bytes asset(const char*,std::size_t,const char*);
    void upload(unsigned,View,const Bytes&);
    struct Head { uint64_t quant{},mat{}; } heads[2]{};
#include <gdn_owner.inc>
    explicit Owner(k2rt_v04_session& session) : s(&session) {
        gdn_bound_=true;
        uint64_t handles[gdn46::image_count]{};
        for (unsigned i=0;i<gdn46::image_count;++i) handles[i]=40+i;
        for(unsigned p=0;p<2;++p) {
            gdn46::View arena[gdn46::arena_count]{};
            for (unsigned i=0;i<gdn46::arena_count;++i) arena[i]={10+i,256,gdn46::arena_bytes(p)[i]};
            assert(gdn_native_[p].configure(s,p,arena,handles));
        }
    }
};

int main() {
    ::setenv("K2RT46_GDN_CACHE_UPLOAD","1",1);
    k2rt_v04_session session{};
    session.report.pd_mask=session.report.pinned_mask=3;
    Owner owner(session);
    constexpr std::size_t bytes=history_bytes+state_bytes;
    std::vector<float> x(4096),y(4096),r(history_bytes/4),s(state_bytes/4);
    const auto zero_r=r;
    const auto zero_s=s;
    unsigned misses=0,hits=0;
    auto test=[&](unsigned layer,uint32_t rows,bool hit){
        const auto p=gdn46::get_layer(layer)->pd;
        const auto before=owner.gdn_state_hits_[p];
        const auto saved=owner.gdn_state_upload_saved_[p];
        const auto host_writes=session.report.h2d_bytes, device_reads=session.report.d2h_bytes;
        const auto waits=session.report.waits, launches=session.report.launches;
        assert(owner.gdn_run(layer,rows,x.data(),r.data(),s.data(),y.data(),r.data(),s.data())==0);
        assert(owner.gdn_state_hits_[p]==before+hit);
        assert(owner.gdn_state_upload_saved_[p]==saved+(hit ? bytes : 0));
        // Layer 0 and 2 use one 4096-B conv status. Other test layers
        // have per-shape status tiles; derive the exact overhead from D2H.
        const auto d2h=session.report.d2h_bytes-device_reads;
        const auto h2d=session.report.h2d_bytes-host_writes;
        assert(d2h>=bytes+8192*rows && h2d==d2h-(hit ? bytes : 0));
        assert(session.report.waits-waits==rows && session.report.launches>launches);
        assert(owner.expected_h2d==session.report.h2d_bytes && owner.expected_d2h==session.report.d2h_bytes);
        hit ? ++hits : ++misses;
    };
    test(0,2,false); // Cold prefill, followed by a warm token.
    test(0,1,true);
    auto r_prev=r, s_prev=s;
    std::vector<float> r_copy=r, s_copy=s;
    r.swap(r_copy); s.swap(s_copy);
    test(0,1,true); // Different pointers, same bytes.
    std::swap(r.front(),r.back());
    s.back()+=1.0f;
    test(0,1,false); // Same pointers, different final word.
    r=r_prev; s=s_prev;
    test(0,1,false); // Restore a prior prefix.
    auto a_r=r,a_s=s;
    test(22,1,false);
    auto b_r=r,b_s=s;
    r=a_r;s=a_s;
    test(0,1,true);  // Another domain's work cannot invalidate this layer.
    r=b_r;s=b_s;
    test(22,1,true);
    ++owner.generation;
    test(22,1,false);
    r=zero_r;s=zero_s;
    test(22,1,false);
    const auto last_r=r,last_s=s,last_y=y;
    session.inject_status=true;
    try {
        owner.gdn_run(22,1,x.data(),r.data(),s.data(),y.data(),r.data(),s.data());
        assert(false);
    } catch(const std::runtime_error&) {
        assert(!owner.ready && r==last_r && s==last_s && y==last_y);
        assert(!owner.gdn_state_cache_.take(22,owner.generation,true,r.data(),s.data()).reuse);
    }
    std::printf("native owner cache: %u hits, %u misses; %zu bytes skipped per hit; failed outputs unpublished\n",hits,misses,bytes);
}
