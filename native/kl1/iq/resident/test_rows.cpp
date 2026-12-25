// SPDX-License-Identifier: Apache-2.0
// Drive the resident ABI through its real owner thread and real dispatch.
#include "resident.cpp"

#include <cassert>
#include <limits>

struct k2rt_v04_session {
    k2rt_v04_report report{};
    struct Command {
        uint32_t pd;
        uint64_t kernel;
        std::vector<k2rt_v04_arg> args;
    };
    std::vector<Command> commands;
    struct Batch {
        uint32_t rows, groups;
    };
    std::vector<Batch> batches;
    uint32_t pd=0;
    size_t issued=0, gathers=0, y_downloads=0;
    uint64_t batch_start=0;
    enum class Fault { none, hidden, code, second_batch, repair, wrong_scale };
    Fault fault=Fault::none;
};

extern "C" k2rt_status k2rt_v04_report_state(k2rt_v04_session *s,k2rt_v04_report *out){
    *out=s->report;
    return K2RT_OK;
}
extern "C" k2rt_status k2rt_v04_validate_launch(k2rt_v04_session *s,uint32_t pd,uint64_t kernel,
                                                 const k2rt_v04_arg *args,size_t count){
    assert(pd==s->pd && !s->report.pending_mask && count<=17);
    if(s->issued==s->commands.size()) {
        s->commands.clear();
        s->issued=0;
    }
    s->commands.push_back({pd,kernel,{args,args+count}});
    return K2RT_OK;
}
extern "C" k2rt_status k2rt_v04_launch(k2rt_v04_session *s,uint32_t pd,uint64_t kernel,
                                        const k2rt_v04_arg *args,size_t count){
    const auto &cmd=s->commands.at(s->issued++);
    assert(pd==s->pd && cmd.pd==pd && cmd.kernel==kernel && count==cmd.args.size());
    for(size_t i=0;i<count;++i){
        const auto &a=args[i],&b=cmd.args[i];
        assert(a.value==b.value && a.offset==b.offset && a.bytes==b.bytes && a.kind==b.kind && a.reserved==b.reserved);
    }
    if(kernel==7) ++s->gathers;
    ++s->report.launch_attempts;
    ++s->report.launches;
    s->report.pending_mask=1u<<pd;
    return K2RT_OK;
}
extern "C" k2rt_status k2rt_v04_wait(k2rt_v04_session *s,uint32_t pd){
    const auto phase=s->report.waits%4;
    assert(pd==s->pd && s->report.pending_mask==(1u<<pd));
    const auto &batch=s->batches.at(s->report.waits/4);
    const auto project=17*batch.rows-4*batch.groups;
    const uint32_t cumulative[]={batch.rows,batch.rows+project,2*batch.rows+project,2*(batch.rows+project)};
    assert(s->report.launches-s->batch_start==cumulative[phase]);
    if(phase==3) s->batch_start=s->report.launches;
    s->report.pending_mask=0;
    ++s->report.waits;
    return K2RT_OK;
}
extern "C" k2rt_status k2rt_v04_upload(k2rt_v04_session *s,uint32_t pd,uint64_t id,
                                         uint64_t off,const void *src,uint64_t bytes){
    assert(pd==s->pd && !s->report.pending_mask && src && id && !(off%256));
    if((s->fault==k2rt_v04_session::Fault::repair || s->fault==k2rt_v04_session::Fault::wrong_scale)
           && (bytes==8192 || bytes==16384)){
        const auto *input=static_cast<const float*>(src);
        assert(input[0]==127.f && input[1]==0.f);
    }
    s->report.h2d_bytes+=bytes;
    return K2RT_OK;
}
extern "C" k2rt_status k2rt_v04_download(k2rt_v04_session *s,uint32_t pd,uint64_t id,
                                           uint64_t off,void *dst,uint64_t bytes){
    assert(pd==s->pd && !s->report.pending_mask && dst && id && !(off%256));
    std::memset(dst,0,bytes);
    const auto waits=s->report.waits;
    if(s->fault==k2rt_v04_session::Fault::repair || s->fault==k2rt_v04_session::Fault::wrong_scale){
        auto put=[&](size_t i,float v){std::memcpy(static_cast<unsigned char*>(dst)+4*i,&v,4);};
        if(waits==2){put(0,127.f);put(1,-0x1p-61f);}
        if(waits==1 || waits==3){
            if(bytes==9216 || bytes==24576) static_cast<unsigned char*>(dst)[0]=129;
            else{
                put(0,-127.f);
                put(waits==1?64:16,waits==3 && s->fault==k2rt_v04_session::Fault::wrong_scale?-2.f:-1.f);
            }
        }
    }
    if(waits%4==2 && (s->fault==k2rt_v04_session::Fault::hidden ||
                      (waits==6 && s->fault==k2rt_v04_session::Fault::second_batch))){
        assert(bytes==16384);
        const float tiny=0x1p-61f;
        std::memcpy(dst,&tiny,sizeof(tiny));
    }
    if(waits==3 && s->fault==k2rt_v04_session::Fault::code && bytes==24576)
        static_cast<unsigned char*>(dst)[0]=128;
    if(waits && waits%4==0){
        assert(bytes==8192);
        std::fill_n(static_cast<float*>(dst),2048,float(++s->y_downloads));
    }
    s->report.d2h_bytes+=bytes;
    return K2RT_OK;
}
extern "C" k2rt_status k2rt_v04_close(k2rt_v04_session **s){
    assert(*s && !(*s)->report.pending_mask);
    *s=nullptr;
    return K2RT_OK;
}

namespace {
using Fault=k2rt_v04_session::Fault;
enum class BadInput { none, layer, zero_rows, duplicate_id, bad_x, bad_coeff };
void exercise(unsigned rows,unsigned pd,bool repeat,std::initializer_list<k2rt_v04_session::Batch> batches,
              Fault fault=Fault::none,BadInput bad=BadInput::none){
    k2rt_v04_session device{};
    device.pd=pd;
    device.report.pd_mask=device.report.pinned_mask=3;
    device.batches=batches;
    device.fault=fault;
    Session session;
    session.owner.s=&device;
    for(const auto &r:plan::pools)
        session.owner.pools[r.index]={r.index+1,0,r.bytes,r.pd};
    auto &owner=session.owner;
    owner.kernels[pd]={1,11,2,3,4,5,6};
    uint64_t off=0;
    for(size_t i=0;i<main41::slot_bytes.size();++i){
        if(i==12 || i==14) continue;
        owner.views[pd][i]=owner.view(pd,plan::workspace[pd],off,main41::slot_bytes[i]);
        off=(off+main41::slot_bytes[i]+255)&~uint64_t(255);
    }
    const uint64_t extra[]={7,8,9,10};
    owner.layout46(pd,off,extra);
    session.owner.ready_report=device.report;
    session.owner.ready=true;
    std::vector<int32_t> ids(rows*8);
    std::vector<float> coeff(rows*8,0.125f), x(rows*2048), y(rows*2048,-1.f);
    for(unsigned r=0;r<rows;++r){
        for(unsigned slot=0;slot<8;++slot)
            ids[r*8+slot]=repeat?static_cast<int32_t>((r+slot)%8):static_cast<int32_t>(r*8+slot);
    }
    const unsigned layer=bad==BadInput::layer?UINT32_MAX:(pd?23u:7u);
    if(bad==BadInput::duplicate_id) ids.back()=ids[ids.size()-2];
    if(bad==BadInput::bad_x) x.back()=std::numeric_limits<float>::infinity();
    if(bad==BadInput::bad_coeff) coeff.back()=1.f;
    if(fault==Fault::repair || fault==Fault::wrong_scale)
        for(unsigned r=0;r<rows;++r){x[r*2048]=127.f;x[r*2048+1]=0x1p-61f;}
    const auto rc=k2rt46_top8_rows_v1(&session,layer,bad==BadInput::zero_rows?0u:rows,
                                    ids.data(),coeff.data(),x.data(),y.data());
    const bool pass=(fault==Fault::none || fault==Fault::repair) && bad==BadInput::none;
    assert((rc==0)==pass);
    if(pass){
        uint64_t launches=0, gathers=0;
        for(const auto &b:batches){
            launches+=36*b.rows-8*b.groups;
            gathers+=2*b.groups;
        }
        assert(device.report.launches==launches && device.report.waits==4*batches.size());
        assert(device.gathers==gathers && device.report.h2d_bytes==(8256ULL+(fault==Fault::repair?16384:0))*rows);
        assert(device.report.d2h_bytes==60736ULL*rows && session.owner.counts[pd]==rows);
        for(size_t i=0;i<y.size();++i) assert(y[i]==float(1+i/2048));
    }else{
        assert(std::all_of(y.begin(),y.end(),[](float v){return v==-1.f;}));
        if(fault==Fault::second_batch)
            assert(device.y_downloads==8 && device.report.waits==6);
        else if(fault==Fault::hidden) assert(device.report.waits==2);
        else if(fault==Fault::code || fault==Fault::wrong_scale) assert(device.report.waits==3);
        else if(bad==BadInput::layer || bad==BadInput::zero_rows)
            assert(!device.report.launches && !device.report.waits);
    }
    const auto close=session.finish();
    if(pass) assert(close==0);
    else assert(close!=0);
}
} // namespace

int main(){
    exercise(1,0,true,{{1,0}});
    exercise(5,0,true,{{5,8}});
    exercise(5,1,false,{{5,0}});
    exercise(8,1,true,{{8,16}});
    exercise(9,0,true,{{8,16},{1,0}});
    exercise(17,1,true,{{8,16},{8,16},{1,0}});
    exercise(4,1,true,{{4,8}},Fault::repair);
    exercise(4,0,true,{{4,8}},Fault::wrong_scale);
    exercise(5,0,true,{{5,8}},Fault::hidden);
    exercise(5,1,true,{{5,8}},Fault::code);
    exercise(9,0,true,{{8,16},{1,0}},Fault::second_batch);
    for(auto bad:{BadInput::layer,BadInput::zero_rows,BadInput::duplicate_id,BadInput::bad_x,BadInput::bad_coeff})
        exercise(5,0,true,{{5,8}},Fault::none,bad);
    std::puts("PASS resident multirow ABI: both domains, 1/4/5/8/9/17 rows, X/H recovery and nine failure controls");
}
