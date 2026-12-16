/* SPDX-License-Identifier: Apache-2.0 */
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>
#include "hc.h"
#include "shared.h"
#include "stream_batch.h"

using U=unsigned long long;
struct View {uint64_t id,offset,bytes;};
struct Pool {uint64_t id,size;};
struct HcLayer {
    std::array<std::array<Hc46View,HC46_COUNT>,2> hc{};
    std::array<Shared46View,S46_COUNT> shared{};
};
namespace hc46_plan {
struct Layer {unsigned pd;};
inline std::array<Layer,40> layers{};
}
static void check(bool ok,const char *reason) {if(!ok)throw std::runtime_error(reason);}
static void rc(int code,const char* reason){check(code==0,reason);}
static uint64_t ns(){static uint64_t t=0;return ++t;}
struct k2rt_v04_session {
    struct Command {uint64_t kernel; std::vector<k2rt_v04_arg> args;};
    std::array<std::vector<uint8_t>,2> mem;
    std::vector<Command> submitted;
    k2rt_v04_report report{};
    unsigned pending=0,max_pending=0,tile_uploads=0,reads=0,validated=0;
    unsigned fail_at=0,fail_validate=0;
    bool invalid_output=false;
};
extern "C" k2rt_status k2rt_v04_upload(k2rt_v04_session *s,uint32_t pd,uint64_t id,
                                      uint64_t at,const void *src,uint64_t n) {
    assert(!s->pending && id==pd+1 && at+n<=s->mem[pd].size());
    std::memcpy(s->mem[pd].data()+at,src,n);
    s->report.h2d_bytes+=n;
    ++s->tile_uploads;
    return K2RT_OK;
}
extern "C" k2rt_status k2rt_v04_download(k2rt_v04_session *s,uint32_t pd,uint64_t id,
                                        uint64_t at,void *dst,uint64_t n) {
    assert(!s->pending && id==pd+1 && at+n<=s->mem[pd].size());
    std::memcpy(dst,s->mem[pd].data()+at,n);
    s->report.d2h_bytes+=n;
    ++s->reads;
    return K2RT_OK;
}
extern "C" k2rt_status k2rt_v04_report_state(k2rt_v04_session *s,k2rt_v04_report *dest){
    *dest=s->report;
    return K2RT_OK;
}
extern "C" k2rt_status k2rt_v04_validate_launch(k2rt_v04_session *s,uint32_t pd,uint64_t handle,
                                               const k2rt_v04_arg *a,size_t n){
    assert(!s->pending && handle && n>=4 && n<=7);
    for(size_t j=0;j<n;++j) if(a[j].kind==K2RT_V04_PTR)
        assert(a[j].value==pd+1 && a[j].offset%256==0 && a[j].offset+a[j].bytes<=s->mem[pd].size());
    ++s->validated;
    return s->validated==s->fail_validate?K2RT_FAILED:K2RT_OK;
}
extern "C" k2rt_status k2rt_v04_launch(k2rt_v04_session *s,uint32_t pd,uint64_t handle,
                                      const k2rt_v04_arg *a,size_t n){
    ++s->report.launch_attempts;
    ++s->pending;
    s->max_pending=std::max(s->max_pending,s->pending);
    if(s->report.launch_attempts==s->fail_at)return K2RT_FAILED;
    ++s->report.launches;
    s->submitted.push_back({handle,{a,a+n}});
    if(n==5 && a[4].value==1) {
        float input;
        std::memcpy(&input,s->mem[pd].data()+a[1].offset,4);
        std::array<float,2048> y{};
        y.fill(s->invalid_output?std::numeric_limits<float>::quiet_NaN():input+37);
        std::memcpy(s->mem[pd].data()+a[3].offset,y.data(),8192);
    }
    if(handle==13 && n==5 && a[4].value==0) {
        float input;
        std::memcpy(&input,s->mem[pd].data()+a[1].offset,4);
        std::array<float,16> u{};
        std::fill_n(u.begin(),4,input/4);
        std::memcpy(s->mem[pd].data()+a[2].offset,u.data(),64);
    }
    return K2RT_OK;
}
extern "C" k2rt_status k2rt_v04_wait(k2rt_v04_session *s,uint32_t){
    assert(s->pending && s->pending<=48);
    s->pending=0;
    ++s->report.waits;
    return K2RT_OK;
}

struct Owner {
    std::array<HcLayer,40> hc_layers{};
    Pool hc46_pools[2]{};
    uint64_t hc46_handles[2][4]={{11,12,13,14},{11,12,13,14}};
    uint64_t shared46_handles[2][3]={{21,12,23},{21,12,23}};
    k2rt_v04_session context;
    k2rt_v04_session *s=&context;
    uint64_t expected_launches=0,expected_waits=0,expected_h2d=0,expected_d2h=0,hot_h2d[2]{},hot_d2h[2]{};
    bool ready=true;
    bool idle(const k2rt_v04_report &,int){return !s->pending;}
#include "hc_rows.inc"
    Owner(){
        hc_rows_enabled=true;
        for(unsigned pd=0;pd<2;++pd) {
            hc46_pools[pd]={pd+1,8388608+hc_rows_extra};
            context.mem[pd].resize(hc46_pools[pd].size);
        }
        context.report.pd_mask=context.report.pinned_mask=3;
        const std::array<uint64_t,HC46_COUNT> h{2359296,147456,2097152,131072,32768,262144,16384,1152,1024,64,8192,512,32768,8192};
        const std::array<uint64_t,S46_COUNT> ss{2097152,131072,1048576,65536,8192,8192,65536,4096,4096,2048,16384,1024,8192,8192};
        auto put=[](auto &parts,const auto &sizes,unsigned id){
            uint64_t at=0;
            for(size_t i=0;i<parts.size();++i){
                parts[i]={id,at,sizes[i]};
                at=(at+sizes[i]+255)&~uint64_t(255);
            }
        };
        for(unsigned l=0;l<40;++l) {
            const unsigned pd=l>=22;
            hc46_plan::layers[l].pd=pd;
            auto &v=hc_layers[l];
            for(auto &branch:v.hc)put(branch,h,pd+1);
            put(v.shared,ss,pd+1);
        }
    }
};

static void same_commands(unsigned layer,unsigned role){
    Owner owner;
    const unsigned pd=layer>=22;
    const auto &v=owner.hc_layers[layer];
    const auto &p=owner.hc46_pools[pd];
    const uint64_t base=p.size-owner.hc_rows_extra;
    uint64_t old_x,old_y,old_i=UINT64_MAX;
    if (role==2) {
        Shared46Result r{};
        assert(k2rt46_shared_v1(owner.s,pd,owner.shared46_handles[pd],v.shared.data(),&r)==0);
        assert(r.launches==6 && r.waits==1);
        old_x=v.shared[S46_X].offset;
        old_y=v.shared[S46_Y].offset;
    } else {
        Hc46Result r{};
        assert(k2rt46_hc_v1(owner.s,pd,owner.hc46_handles[pd],v.hc[role].data(),&r)==0);
        assert(r.launches==6 && r.waits==1);
        old_x=v.hc[role][HC46_X].offset;
        old_y=v.hc[role][HC46_Y].offset;
        old_i=v.hc[role][HC46_INJECT].offset;
    }
    assert(owner.s->submitted.size()==6);
    for(unsigned row=0;row<8;++row){
        const auto chain=owner.hc_rows_chain(layer,role,row);
        for(unsigned i=0;i<6;++i){
            const auto &ours=chain[i];
            const auto &orig=owner.s->submitted[i];
            assert(ours.kernel==orig.kernel && ours.count==orig.args.size());
            for(unsigned j=0;j<ours.count;++j){
                auto expected=orig.args[j];
                if(expected.kind==K2RT_V04_PTR) {
                    if(expected.offset==old_x)expected.offset=base+row*(role==2?8192:32768);
                    else if(expected.offset==old_y)expected.offset=base+owner.hc_rows_x+row*8192;
                    else if(expected.offset==old_i)expected.offset=base+owner.hc_rows_x+owner.hc_rows_y+row*256;
                }
                const auto &actual=ours.args[j];
                assert(actual.kind==expected.kind && actual.offset==expected.offset && actual.value==expected.value &&
                       actual.bytes==expected.bytes && actual.reserved==expected.reserved);
            }
        }
    }
}

static void positive(unsigned layer,unsigned role,unsigned rows){
    Owner a;
    unsigned width=role==2?2048:8192, words=role==2?2048:2112;
    std::vector<float> x(rows*width),y(rows*words,-99);
    for(unsigned i=0;i<rows;++i)x[i*width]=static_cast<float>(i);
    assert(a.hc_rows_run(layer,role,rows,x.data(),y.data())==0);
    unsigned chunks=(rows+7)/8;
    assert(a.expected_launches==6*rows && a.expected_waits==chunks && a.context.max_pending==6*std::min(rows,8U));
    assert(a.context.tile_uploads==chunks && a.context.reads==chunks*(role==2?1:2));
    for(unsigned i=0;i<rows;++i){
        assert(y[i*2048]==i+37);
        if(role<2) {
            auto start=y.begin()+rows*2048+i*64;
            for(unsigned j=0;j<64;++j) assert(start[j]==(j<4?i*.25f:0));
        }
    }
}

int main(){
    for(unsigned role=0;role<3;++role)
        for(unsigned layer:{0,39})same_commands(layer,role);
    for(unsigned rows:{2,7,8,9,17,33})
        for(unsigned role=0;role<3;++role)
            for(unsigned layer:{0,39})positive(layer,role,rows);
    for(unsigned kind=0;kind<4;++kind) {
        Owner a;
        std::vector<float> x(17*8192),y(17*2112,-17);
        if(kind==0)x.back()=std::numeric_limits<float>::infinity();
        if(kind==1)a.context.fail_at=49;
        if(kind==2)a.context.invalid_output=true;
        if(kind==3)a.context.fail_validate=49;
        bool threw=false;
        try { (void)a.hc_rows_run(39,0,17,x.data(),y.data()); }
        catch(const std::runtime_error &) {threw=true;}
        assert(threw && !a.ready && !a.context.pending);
        assert(std::all_of(y.begin(),y.end(),[](float v){return v==-17;}));
        if(kind==0)assert(a.context.report.launch_attempts==0);
        if(kind==1)assert(a.context.report.launch_attempts==49 && a.context.report.waits==2);
        if(kind==3)assert(a.context.report.launch_attempts==48 && a.context.report.waits==1);
    }
    Owner a;
    std::vector<float> x(2*8192);
    assert(a.hc_rows_run(39,1,2,x.data(),x.data())==-1);
    assert(a.hc_rows_run(39,1,1,x.data(),x.data())==-1);
}
