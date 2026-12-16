// SPDX-License-Identifier: Apache-2.0
#include "gdn46_native.h"

#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>

#ifdef NDEBUG
#error "This test requires active assertions"
#endif

struct k2rt_v04_session {
    struct Plan { std::size_t count; uint32_t pd; };
    std::vector<Plan> plans;
    k2rt_v04_report report{};
    bool corrupt_attempt_count{}, pending_error{};
    const gdn46::Native* current{};
    unsigned layer{}, parity{}, expected_launches{};
};
namespace {
constexpr unsigned front_layers[]={8,10,12,13,14,16,17,18,20,21,22,24,25,28};
constexpr unsigned back_layers[]={1,4,5,10,13,14,16,17,18,20,21,22,26,29,33,37};
constexpr unsigned layer_order[]={0,1,2,4,5,6,8,9,10,12,13,14,16,17,18,20,21,22,24,25,26,28,29,30,32,33,34,36,37,38};
constexpr unsigned launches[]={9,11,9,11,9,9,11,11,9,9,9,9,9,9,9,9,9,9,9,9,9,11,11,13,13,11,11,11,11,9};

template <std::size_t N>
bool contains(const unsigned (&layers)[N], unsigned layer) {
    for (const auto id : layers) if (id==layer) return true;
    return false;
}

const char* role(const k2rt_v04_graph_command& op) {
    return gdn46::image_specs()[op.id-40].role;
}

void ptr(const k2rt_v04_session& s, const k2rt_v04_graph_command& op, unsigned i,
         const char* name, uint64_t bytes) {
    assert(i<op.arg_count);
    const auto v=s.current->view(s.layer,name);
    const auto& a=op.args[i];
    assert(v.id && v.bytes==bytes && a.kind==K2RT_V04_PTR);
    assert(a.value==v.id && a.offset==v.offset && a.bytes==bytes);
}

void check_end(const k2rt_v04_session& s, const k2rt_v04_graph_command& enc,
               const k2rt_v04_graph_command& dot, bool front) {
    const uint64_t k=front ? 2048 : 4096;
    const uint64_t n=front ? 12288 : 2048;
    const char* q=front ? "q" : "bq4";
    const char* sums=front ? "sums" : "bsums4";
    const char* gain=front ? "gain" : "bgain4";
    assert(!std::strcmp(role(enc),front ? "d46enc" : "encode"));
    assert(!std::strcmp(role(dot),front ? "r4front" : "r4back"));
    assert(enc.arg_count==4 && dot.arg_count==6);
    ptr(s,enc,0,front ? "x" : "mid",4*k);
    ptr(s,enc,1,q,4*k+1024);
    ptr(s,enc,2,sums,4*k);
    ptr(s,enc,3,gain,64);
    ptr(s,dot,0,front ? "qkvz" : "y",4*n);
    ptr(s,dot,1,front ? "r4fw" : "r4bw",k*n);
    ptr(s,dot,2,q,4*k+1024);
    ptr(s,dot,3,front ? "r4fm_normal10" : "r4bm_normal10",36*n*(k/256));
    ptr(s,dot,4,sums,4*k);
    ptr(s,dot,5,gain,64);
    assert(gdn46::image_specs()[dot.id-40].sd);
    assert(gdn46::image_specs()[dot.id-40].cores==8);
}
}
extern "C" {
k2rt_status k2rt_v04_upload(k2rt_v04_session*, uint32_t pd, uint64_t id, uint64_t off, const void* src, uint64_t n) {
    assert(pd<2 && id && !(off&63) && src && n);
    return 0;
}
k2rt_status k2rt_v04_download(k2rt_v04_session*, uint32_t pd, uint64_t id, uint64_t off, void* dest, uint64_t n) {
    assert(pd<2 && id && !(off&63) && dest && n);
    std::memset(dest,0,n);
    if (n<=4096) {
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
    assert(n==s->expected_launches+1 && !*graph && *failed==SIZE_MAX);
    const auto p=c[0].pd;
    assert(p<2 && c[n-1].kind==K2RT_V04_GRAPH_WAIT && c[n-1].pd==p);
    for(std::size_t i=0;i<n-1;++i) {
        const auto& op=c[i];
        assert(op.kind==K2RT_V04_GRAPH_LAUNCH && op.pd==p && op.id>=40 && op.id<40+gdn46::image_count);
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
    const bool lane=s->layer==8 || s->layer==17;
    const bool front=contains(front_layers,s->layer) && !lane;
    if (lane) {
        const char* roles[]={"lane_encode","probe","probe","lane_fold"};
        for(unsigned i=0;i<4;++i) assert(!std::strcmp(role(c[i]),roles[i]));
        ptr(*s,c[0],0,"x",8192);
        ptr(*s,c[0],1,"lane_q",65536);
        ptr(*s,c[0],2,"lane_aux",320);
        for(unsigned i=1;i<3;++i) {
           ptr(*s,c[i],0,i==1?"lane_plo":"lane_phi",3145728);
           ptr(*s,c[i],1,i==1?"lane_wlo":"lane_whi",25165824);
           ptr(*s,c[i],2,"lane_q",65536);
        }
        ptr(*s,c[3],0,"lane_plo",3145728);
        ptr(*s,c[3],1,"lane_phi",3145728);
        ptr(*s,c[3],2,"lane_h",1572864);
        ptr(*s,c[3],3,"lane_aux",320);
        ptr(*s,c[3],4,"qkvz",49152);
        for(unsigned i=0;i<4;++i) {
           const unsigned count=c[i].arg_count;
           assert(c[i].args[count-2].value==2048 && c[i].args[count-1].value==12288);
        }
    }
    const bool back=contains(back_layers,s->layer);
    if (front) check_end(*s,c[0],c[1],true);
    if (back) check_end(*s,c[n-3],c[n-2],false);
    unsigned nfront=0,nback=0,conv=0,recur=0;
    for (std::size_t i=0;i<n-1;++i) {
        const char* r=role(c[i]);
        nfront+=!std::strcmp(r,"r4front");
        nback+=!std::strcmp(r,"r4back");
        if (!std::strcmp(r,"conv")) {
            ++conv;
            ptr(*s,c[i],0,s->parity ? "next_history" : "history",gdn46::history_bytes);
            ptr(*s,c[i],3,s->parity ? "history" : "next_history",gdn46::history_bytes);
                }
        const bool canonical=!std::strcmp(r,"lane_cmac");
        if (!std::strcmp(r,"recurrent") || canonical) {
            assert(canonical==(lane && gdn46::image_count==21));
            ++recur;
            ptr(*s,c[i],0,s->parity ? "next_state" : "state",gdn46::state_bytes);
            ptr(*s,c[i],2,s->parity ? "state" : "next_state",gdn46::state_bytes);
        }
    }
    assert(nfront==front && nback==back && conv==1 && recur==1);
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
    s->report.launch_attempts+=g.count - static_cast<unsigned>(s->corrupt_attempt_count);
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
    static_assert(image_count==19 || image_count==21);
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
    uint64_t pd_launches[2]{};
    for(unsigned il=0;il<layer_slots;++il) {
        const auto* l=get_layer(il);
        if(!l) continue;
        assert(il==layer_order[seen] && l->pd==(il>=22));
        session.expected_launches=launches[seen++]+2*(il==8 || il==17);
        pd_launches[l->pd]+=session.expected_launches;
        auto& n=native[l->pd];
        session.layer=il;
        session.current=&n;
        Sequence seq{};
        assert(n.begin(il,r.data(),s.data(),seq)==0);
        assert(n.view(il,"history").bytes==history_bytes);
        assert(n.view(il,"state").bytes==state_bytes);
        assert(n.view(il,"x").bytes==row_bytes);
        assert(n.view(il,"y").bytes==row_bytes);
        for (unsigned i=0;i<3;++i) {
            session.parity=i%2;
            StepReport stats{};
            auto old=seq;
            assert(n.upload_x(il,x.data())==0);
            assert(n.step(seq,stats)==0);
            assert(stats.launches==session.expected_launches && stats.waits==1 && stats.status_reads && seq.parity==(i+1)%2);
            assert(stats.status_upload_bytes==stats.status_download_bytes);
            assert(n.download_y(old,x.data())==K2RT_INVALID);
            assert(n.download_y(seq,x.data())==0);
        }
        assert(n.end(seq,r.data(),s.data())==0);
    }
    assert(seen==30 && session.plans.size()==60 && session.report.waits==90);
    assert(pd_launches[0]==165 && pd_launches[1]==137);
    assert(session.report.launches==906 && session.report.launch_attempts==906);
    Sequence seq{};
    auto& n=native[0];
    assert(n.begin(0,r.data(),s.data(),seq)==0 && n.upload_x(0,x.data())==0);
    session.corrupt_attempt_count=true;
    StepReport stats{};
    assert(n.step(seq,stats)==K2RT_FAILED && n.quarantined() && stats.retire_owner);
    assert(!seq.parity && !seq.next_step && n.download_y(seq,x.data())==K2RT_INVALID);
    session.corrupt_attempt_count=false;
    auto& other=native[1];
    assert(other.begin(22,r.data(),s.data(),seq)==0 && other.upload_x(22,x.data())==0);
    session.pending_error=true;
    assert(other.step(seq,stats)==K2RT_BACKEND && stats.failed_command==2 && stats.retire_owner);
    assert(!stats.drain_status && !session.report.pending_mask && !seq.next_step);
    std::printf("lane8: two W8 projections, 12 normal10 front and 16 back, 60 cached plans, 906 launches, 90 waits; invalid counters and failed launch retired\n");
}
