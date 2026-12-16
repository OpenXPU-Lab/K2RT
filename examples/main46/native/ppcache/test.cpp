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
    struct Plan { std::size_t count; uint32_t pd; unsigned parity; };
    std::vector<Plan> plans;
    k2rt_v04_report report{};
    bool inject_status{}, pending_error{}, report_error{};
    unsigned layer{}, parity{};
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
    if(s->report_error) return K2RT_BACKEND;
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
    unsigned parity=2;
    const auto* layer=gdn46::get_layer(s->layer);
    assert(layer && layer->pd==p);
    const gdn46::View arenas[]={{10,256,gdn46::arena_bytes(p)[0]},
                               {11,256,gdn46::arena_bytes(p)[1]},
                               {12,256,gdn46::arena_bytes(p)[2]}};
    const auto h=gdn46::region_view(arenas,s->layer,"history");
    const auto next=gdn46::region_view(arenas,s->layer,"next_history");
    for (std::size_t i=0;i<n-1;++i) {
        const auto& op=c[i];
        if (std::strcmp(gdn46::image_specs()[op.id-40].role,"conv")) continue;
        assert(op.args[0].offset==h.offset || op.args[0].offset==next.offset);
        parity=op.args[0].offset==h.offset ? 0 : 1;
        assert(op.args[3].offset==(parity ? h.offset : next.offset));
    }
    assert(parity<2);
    s->plans.push_back({n-1,p,parity});
    *graph=s->plans.size();
    return 0;
}
k2rt_status k2rt_v04_graph_execute(k2rt_v04_session* s, uint64_t graph, size_t* failed) {
    assert(graph>0 && graph<=s->plans.size() && *failed==SIZE_MAX);
    const auto& g=s->plans[graph-1];
    assert(g.parity==s->parity);
    s->parity^=1;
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
    uint64_t hot_h2d[2]{},hot_d2h[2]{},hc46_bound_per_pd[2]{};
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

int main(int argc,char** argv) {
    assert(argc==2);
    const bool batch=std::strcmp(argv[1],"batch")==0;
    assert(batch || std::strcmp(argv[1],"token")==0);
    ::setenv("K2RT46_GDN_CACHE_UPLOAD","1",1);
    if(batch) ::setenv("K2RT46_GDN_CACHE_BATCH","1",1);
    else ::unsetenv("K2RT46_GDN_CACHE_BATCH");
    k2rt_v04_session session{};
    session.report.pd_mask=session.report.pinned_mask=3;
    Owner owner(session);
    constexpr std::size_t bytes=history_bytes+state_bytes;
    std::vector<float> x(5*2048),y(5*2048),r(history_bytes/4),s(state_bytes/4);
    const auto zero_r=r, zero_s=s;
    unsigned misses=0,hits=0;
    uint64_t checksum=1469598103934665603ULL;
    std::array<unsigned,gdn46::layer_slots> parity{};
    auto step=[&](unsigned layer,uint32_t rows,bool hit){
        session.layer=layer;
        session.parity=hit?parity[layer]:0;
        const auto p=gdn46::get_layer(layer)->pd;
        const auto before=owner.gdn_state_hits_[p],saved=owner.gdn_state_upload_saved_[p];
        const auto host=session.report.h2d_bytes,device=session.report.d2h_bytes;
        const auto waits=session.report.waits,launches=session.report.launches;
        assert(owner.gdn_run(layer,rows,x.data(),r.data(),s.data(),y.data(),r.data(),s.data())==0);
        parity[layer]=session.parity;
        assert(owner.gdn_state_hits_[p]==before+hit && owner.gdn_state_upload_saved_[p]==saved+(hit?bytes:0));
        const auto d2h=session.report.d2h_bytes-device, h2d=session.report.h2d_bytes-host;
        assert(d2h>=bytes+8192*rows && h2d==d2h-(hit?bytes:0));
        assert(session.report.waits-waits==rows && session.report.launches-launches==(layer==0 ? 9 : 11)*rows);
        assert(owner.expected_h2d==session.report.h2d_bytes && owner.expected_d2h==session.report.d2h_bytes);
        for(const auto* buffer:{&r,&s,&y}) {
            const auto* words=reinterpret_cast<const unsigned char*>(buffer->data());
            for(std::size_t j=0;j<buffer->size()*sizeof(float);++j) checksum=(checksum^words[j])*1099511628211ULL;
        }
        hit ? ++hits : ++misses;
    };
    step(0,3,false);                   // Odd step count, retained bank one.
    const auto old_r=r,old_s=s;
    step(0,5,batch);                   // Batch 2, same bytes and distinct row count.
    const auto a_r=r,a_s=s;
    step(22,3,false);                  // Same buffers, foreign layer/domain.
    const auto b_r=r,b_s=s;
    r=a_r;s=a_s;
    step(0,2,batch);                   // Foreign PD did not replace layer epoch.
    r=b_r;s=b_s;
    step(22,4,batch);
    const auto token_r=r,token_s=s;
    std::vector<float> cloned_r=r,cloned_s=s;
    r.swap(cloned_r);s.swap(cloned_s);
    step(22,1,true);                   // Original one-token gate still hits.
    s.back()+=1.0f;
    step(22,2,false);                   // Same pointer, differing branch state.
    r=old_r;s=old_s;
    step(0,2,false);                    // Retired earlier prefix.
    r=token_r;s=token_s;
    ++owner.generation;
    step(22,2,false);
    r=zero_r;s=zero_s;
    step(0,2,false);
    auto last_r=r,last_s=s,last_y=y;
    session.layer=0;
    session.parity=batch?parity[0]:0;
    session.inject_status=true;
    try {
        owner.gdn_run(0,2,x.data(),r.data(),s.data(),y.data(),r.data(),s.data());
        assert(false);
    } catch(const std::runtime_error&) {
        assert(!owner.ready && r==last_r && s==last_s && y==last_y);
        assert(!owner.gdn_state_cache_.take(0,owner.generation,true,r.data(),s.data()).reuse);
    }
    session.inject_status=false;
    Owner fail_owner(session);
    r=zero_r;s=zero_s;
    session.layer=0;session.parity=0;
    assert(fail_owner.gdn_run(0,2,x.data(),r.data(),s.data(),y.data(),r.data(),s.data())==0);
    last_r=r;last_s=s;last_y=y;
    session.report_error=true;
    try {
        fail_owner.gdn_run(0,2,x.data(),r.data(),s.data(),y.data(),r.data(),s.data());
        assert(false);
    } catch(const std::runtime_error&) {
        assert(!fail_owner.ready && r==last_r && s==last_s && y==last_y);
        assert(!fail_owner.gdn_state_cache_.take(0,fail_owner.generation,true,r.data(),s.data()).reuse);
    }
    std::printf("%s: %u hits, %u misses, parity and exact state, unpublished failed outputs, checksum=%016llx\n",
                argv[1],hits,misses,static_cast<unsigned long long>(checksum));
}
