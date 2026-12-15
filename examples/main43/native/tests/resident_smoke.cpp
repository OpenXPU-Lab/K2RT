// SPDX-License-Identifier: Apache-2.0
#include "../src/dispatch.cpp"

#include <cassert>
#include <cstdio>
#include <map>
#include <utility>
#include <vector>

using namespace main41;

struct Event { uint64_t handle; int expert; unsigned phase; };
struct k2rt_v04_session {
    k2rt_v04_report report{};
    const Views *views=nullptr;
    const Experts *route=nullptr;
    std::vector<Event> expected;
    std::array<unsigned,4> boundaries{};
    std::array<unsigned,8> placement{};
    std::map<std::pair<uint64_t,uint64_t>,View> decoded;
    unsigned validations=0, launches=0, waits=0;
    bool fail_submit=false, fail_preflight=false, resident=false;
};

namespace {
constexpr Kernels images{1,2,3,4,5,6};
constexpr unsigned gu_phase=1, down_phase=3;

const View& view_slot(const k2rt_v04_session &s,Slot role){return (*s.views)[index(role)];}

void check_arg(const k2rt_v04_arg &arg,View v){
    assert(arg.kind==K2RT_V04_PTR && arg.value==v.id && arg.offset==v.offset && arg.bytes==v.bytes);
}

void examine(k2rt_v04_session &s,unsigned index,uint64_t handle,const k2rt_v04_arg *args,bool apply){
    assert(index<s.expected.size());
    const auto &event=s.expected[index];
    assert(event.handle==handle);
    if(event.expert<0) return;
    const auto i=static_cast<unsigned>(event.expert);
    const bool gu=event.phase==gu_phase;
    const auto &weight=gu?(*s.route)[i].gu:(*s.route)[i].down;
    const auto &bank=view_slot(s,gu?Slot::gu_wsd:Slot::down_wsd);
    const auto slot=bank.bytes/8;
    const auto wsd=s.resident?weight:sub(bank,s.placement[i]*slot,slot);
    const auto &partial=view_slot(s,gu?Slot::gu_p:Slot::down_p);
    const auto p=sub(partial,i*(partial.bytes/8),partial.bytes/8);
    auto key=std::make_pair(wsd.id,wsd.offset);
    if(handle==images.decode12){
        check_arg(args[0],weight);
        check_arg(args[2],wsd);
        if(apply) s.decoded[key]=weight;
    }else if(handle==images.sdnn){
        check_arg(args[0],p);
        auto weights=wsd;
        weights.bytes=(gu?2048*1024:512*2048)/2;
        check_arg(args[1],weights);
        const auto q=gu?view_slot(s,Slot::gu_q):sub(view_slot(s,Slot::down_q),i*3072,3072);
        check_arg(args[2],q);
        if(apply && !s.resident) assert(same_view(s.decoded.at(key),weight));
    }else{
        assert(handle==images.fold);
        check_arg(args[0],p);
        check_arg(args[1],wsd);
        const auto &output=view_slot(s,gu?Slot::pairs:Slot::down);
        check_arg(args[3],sub(output,i*(output.bytes/8),output.bytes/8));
        if(apply && !s.resident) assert(same_view(s.decoded.at(key),weight));
    }
}

Views new_views(unsigned key){
    Views out{};
    for(std::size_t i=0;i<out.size();++i) out[i]={100+i,0,slot_bytes[i]};
    out[index(Slot::gu_wsd)]={50,key*14352384ULL,slot_bytes[index(Slot::gu_wsd)]};
    out[index(Slot::down_wsd)]={50,key*14352384ULL+slot_bytes[index(Slot::gu_wsd)],slot_bytes[index(Slot::down_wsd)]};
    return out;
}

Experts new_route(const std::array<unsigned,8> &ids,unsigned down_bank=41){
    Experts out{};
    for(std::size_t i=0;i<ids.size();++i)
        out[i]={{40,ids[i]*gu_weight_bytes,gu_weight_bytes},{down_bank,ids[i]*down_weight_bytes,down_weight_bytes}};
    return out;
}

constexpr std::array<unsigned,8> identity{0,1,2,3,4,5,6,7};
constexpr std::array<bool,8> misses{};
constexpr std::array<bool,8> all_hits{true,true,true,true,true,true,true,true};

DispatchReport call(k2rt_v04_session &s,WsdCache &cache,const Views &views,const Experts &route,
                    uint32_t pd,uint32_t layer,const std::array<bool,8> &hits,
                    const std::array<unsigned,8> &slots,DispatchStatus expected=DispatchStatus::ok,
                    bool resident=false){
    s.views=&views; s.route=&route;
    s.resident=resident;
    s.placement=slots; s.expected.clear();
    s.validations=s.launches=s.waits=0;
    for(unsigned phase=0;phase<4;++phase){
        if(phase==0 || phase==2) s.expected.push_back({phase?images.group13:images.encode,-1,phase});
        else{
            for(unsigned i=0;i<8;++i){
                if(!hits[i]) s.expected.push_back({images.decode12,static_cast<int>(i),phase});
                s.expected.push_back({images.sdnn,static_cast<int>(i),phase});
                s.expected.push_back({images.fold,static_cast<int>(i),phase});
            }
            s.expected.push_back({images.combine,-1,phase});
        }
        s.boundaries[phase]=s.expected.size();
    }
    s.report={}; s.report.pd_mask=s.report.pinned_mask=3;
    std::array<float,model_width> x{}, y;
    std::array<float,expert_count> coeff{};
    coeff.fill(0.125f); y.fill(-17.0f);
    DispatchReport r{};
    auto kernels=images;
    if(resident) kernels.decode12=0;
    assert(dispatch(&s,pd,kernels,views,route,x.data(),coeff.data(),y.data(),r,
                    resident?nullptr:&cache,layer,resident)==expected);
    assert(r.wsd_hits==static_cast<unsigned>(std::count(hits.begin(),hits.end(),true)));
    if(expected==DispatchStatus::ok){
        if(!resident) assert(cache.owner==&s && cache.layer==layer && cache.pd==pd);
        assert(r.launches==s.expected.size() && r.launch_attempts==r.launches && r.waits==4);
        assert(s.validations==r.launches && s.launches==r.launches && s.waits==4);
        assert(r.h2d_bytes==8256 && r.d2h_bytes==60736);
        assert(std::all_of(y.begin(),y.end(),[](float f){return f==0.0f;}));
    }else{
        assert(!cache.owner && std::all_of(y.begin(),y.end(),[](float f){return f==-17.0f;}));
    }
    return r;
}
}  // namespace

extern "C" k2rt_status k2rt_v04_report_state(k2rt_v04_session* s,k2rt_v04_report* out){
    *out=s->report; return K2RT_OK;
}
extern "C" k2rt_status k2rt_v04_validate_launch(k2rt_v04_session* s,uint32_t,uint64_t handle,const k2rt_v04_arg* args,size_t){
    examine(*s,s->validations++,handle,args,false);
    return s->fail_preflight?K2RT_INVALID:K2RT_OK;
}
extern "C" k2rt_status k2rt_v04_launch(k2rt_v04_session* s,uint32_t pd,uint64_t handle,const k2rt_v04_arg* args,size_t){
    examine(*s,s->launches++,handle,args,true);
    s->report.pending_mask=1u<<pd;
    s->report.launch_attempts++;
    if(s->fail_submit && s->launches==2) return K2RT_BACKEND;
    s->report.launches++;
    return K2RT_OK;
}
extern "C" k2rt_status k2rt_v04_wait(k2rt_v04_session* s,uint32_t pd){
    assert(s->report.pending_mask==(1u<<pd));
    if(!s->fail_submit) assert(s->launches==s->boundaries[s->waits]);
    s->waits++; s->report.waits++; s->report.pending_mask=0;
    return K2RT_OK;
}
extern "C" k2rt_status k2rt_v04_upload(k2rt_v04_session* s,uint32_t,uint64_t,uint64_t,const void*,uint64_t bytes){
    s->report.h2d_bytes+=bytes; return K2RT_OK;
}
extern "C" k2rt_status k2rt_v04_download(k2rt_v04_session* s,uint32_t,uint64_t,uint64_t,void* data,uint64_t bytes){
    assert(!s->report.pending_mask);
    std::memset(data,0,bytes); s->report.d2h_bytes+=bytes; return K2RT_OK;
}

int main(){
    k2rt_v04_session owner{}, other{};
    WsdCache layer{}, secondary{};
    const auto views=new_views(0), views_b=new_views(1);
    const auto base=new_route(identity);
    const auto reversed=new_route({7,6,5,4,3,2,1,0});
    constexpr std::array<unsigned,8> reverse_slots{7,6,5,4,3,2,1,0};
    assert(call(owner,layer,views,base,0,7,misses,identity).launches==52);
    call(owner,secondary,views_b,base,0,15,misses,identity);
    assert(call(owner,layer,views,reversed,0,7,all_hits,reverse_slots).launches==36);
    const auto mixed=new_route({8,7,9,6,10,5,11,4});
    constexpr std::array<bool,8> alternating{false,true,false,true,false,true,false,true};
    constexpr std::array<unsigned,8> mixed_slots{0,7,1,6,2,5,3,4};
    assert(call(owner,layer,views,mixed,0,7,alternating,mixed_slots).launches==44);
    auto down_change=mixed;
    down_change[5].down.id=99;
    auto partial=all_hits; partial[5]=false;
    assert(call(owner,layer,views,down_change,0,7,partial,mixed_slots).launches==38);
    call(owner,secondary,views_b,reversed,0,15,all_hits,reverse_slots);
    call(owner,layer,views,base,1,7,misses,identity);  // same views, another PD
    call(other,layer,views,base,1,7,misses,identity);  // same views, another owner
    call(other,layer,views,base,1,8,misses,identity);  // same views, another layer
    call(other,layer,views_b,base,1,8,misses,identity); // same scope, other WSD storage
    other.fail_submit=true;
    const auto replace_first=new_route({8,1,2,3,4,5,6,7});
    auto misses_first=all_hits; misses_first[0]=false;
    const auto fail=call(other,layer,views_b,replace_first,1,8,misses_first,identity,DispatchStatus::native_error);
    assert(fail.owner_must_retire && !other.report.pending_mask);
    other.fail_submit=false;
    call(other,layer,views_b,base,1,8,misses,identity);
    other.fail_preflight=true;
    call(other,layer,views_b,base,1,8,all_hits,identity,DispatchStatus::native_error);
    assert(!other.launches);
    other.fail_preflight=false;
    call(other,layer,views_b,base,1,8,misses,identity);

    auto full_views=views;
    full_views[index(Slot::gu_wsd)]={};
    full_views[index(Slot::down_wsd)]={};
    auto full=reversed;
    constexpr std::array<unsigned,8> real_ids{59,109,138,210,118,92,169,235};
    for(unsigned i=0;i<expert_count;++i){
        const auto id=real_ids[i];
        full[i]={{40,id*gu_wsd_bytes,gu_wsd_bytes},{41,id*down_wsd_bytes,down_wsd_bytes}};
    }
    WsdCache unused{};
    const auto resident_report=call(owner,unused,full_views,full,0,7,all_hits,identity,DispatchStatus::ok,true);
    assert(resident_report.launches==36 && resident_report.compressed_weight_bytes==0 && !unused.owner);
    assert(resident_report.phase[0].launches==1 && resident_report.phase[1].launches==17);
    assert(resident_report.phase[2].launches==1 && resident_report.phase[3].launches==17);
    std::reverse(full.begin(),full.end());
    call(owner,unused,full_views,full,1,15,all_hits,identity,DispatchStatus::ok,true);

    std::array<float,model_width> x{}, y{};
    std::array<float,expert_count> coeff{};
    coeff.fill(0.125f); y.fill(-17.0f);
    DispatchReport rejected{};
    auto reject=[&](const Views& v,const Experts& e,WsdCache* cache,uint32_t id){
        const auto validations=owner.validations;
        assert(dispatch(&owner,0,images,v,e,x.data(),coeff.data(),y.data(),rejected,cache,id,true)
               ==DispatchStatus::invalid);
        assert(owner.validations==validations && rejected.launches==0);
        assert(std::all_of(y.begin(),y.end(),[](float f){return f==-17.0f;}));
    };
    reject(full_views,base,nullptr,7);
    reject(full_views,full,&layer,7);
    reject(full_views,full,nullptr,UINT32_MAX);
    auto alias=full;
    alias[1].gu=alias[0].gu;
    reject(full_views,alias,nullptr,7);
    auto bad_views=full_views;
    bad_views[index(Slot::down_wsd)].offset=256;
    reject(bad_views,full,nullptr,7);
    std::puts("MAIN43 WSD smoke PASS: resident 36/4, exact route pointers, invalid views rejected, old cache regressions passed");
}
