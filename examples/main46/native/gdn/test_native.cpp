// SPDX-License-Identifier: Apache-2.0
#include "gdn46_native.h"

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
k2rt_status k2rt_v04_upload(k2rt_v04_session*, uint32_t pd, uint64_t id, uint64_t off, const void* src, uint64_t n) {
    assert(pd<2 && id && !(off&63) && src && n);
    return 0;
}
k2rt_status k2rt_v04_download(k2rt_v04_session* s, uint32_t pd, uint64_t id, uint64_t off, void* dest, uint64_t n) {
    assert(pd<2 && id && !(off&63) && dest && n);
    std::memset(dest,0,n);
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
int main() {
    using namespace gdn46;
    k2rt_v04_session session{};
    session.report.pd_mask=session.report.pinned_mask=3;
    Native native[2];
    uint64_t h[image_count]{};
    for (unsigned i=0;i<image_count;++i) h[i]=40+i;
    for(unsigned pd=0;pd<2;++pd) {
        View arena[arena_count]{};
        for(unsigned i=0;i<arena_count;++i) arena[i]={10+i,256,arena_bytes(pd)[i]};
        assert(native[pd].configure(&session,pd,arena,h));
        assert(!native[pd].configure(&session,pd,arena,h));
    }
    std::array<uint8_t,history_bytes> r{};
    std::vector<uint8_t> s(state_bytes);
    std::array<uint8_t,row_bytes> x{};
    unsigned seen=0;
    for(unsigned il=0;il<layer_slots;++il) {
        const auto* l=get_layer(il);
        if(!l) continue;
        ++seen;
        auto& n=native[l->pd];
        Sequence seq{};
        assert(n.begin(il,r.data(),s.data(),seq)==0);
        assert(n.view(il,"history").bytes==history_bytes);
        assert(n.view(il,"state").bytes==state_bytes);
        assert(n.view(il,"x").bytes==row_bytes);
        assert(n.view(il,"y").bytes==row_bytes);
        for (unsigned i=0;i<3;++i) {
            StepReport stats{};
            auto old=seq;
            assert(n.upload_x(il,x.data())==0);
            assert(n.step(seq,stats)==0);
            assert(stats.launches && stats.waits==1 && stats.status_reads && seq.parity==(i+1)%2);
            assert(stats.status_upload_bytes==stats.status_download_bytes);
            assert(n.download_y(old,x.data())==K2RT_INVALID);
            assert(n.download_y(seq,x.data())==0);
        }
        assert(n.end(seq,r.data(),s.data())==0);
    }
    assert(seen==30 && session.plans.size()==60 && session.report.waits==90);
    Sequence seq{};
    auto& n=native[0];
    assert(n.begin(0,r.data(),s.data(),seq)==0 && n.upload_x(0,x.data())==0);
    session.inject_status=true;
    StepReport stats{};
    assert(n.step(seq,stats)==K2RT_FAILED && n.quarantined() && stats.retire_owner);
    assert(!seq.parity && !seq.next_step && n.download_y(seq,x.data())==K2RT_INVALID);
    auto& other=native[1];
    assert(other.begin(22,r.data(),s.data(),seq)==0 && other.upload_x(22,x.data())==0);
    session.pending_error=true;
    assert(other.step(seq,stats)==K2RT_BACKEND && stats.failed_command==2 && stats.retire_owner);
    assert(!stats.drain_status && !session.report.pending_mask && !seq.next_step);
    std::printf("30 layers x 3 rows, 60 cached plans, 90 one-tail waits; invalid status and failed launch retired\n");
}
