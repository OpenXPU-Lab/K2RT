// SPDX-License-Identifier: Apache-2.0
// Drive the resident ABI through its real owner thread and real dispatch.
#include "resident.cpp"

#include <cassert>
#include <limits>
#include <chrono>

struct k2rt_v04_session {
    k2rt_v04_report report{};
    std::thread::id opening_thread{};
    bool delay_during_gu=false;
    void check_thread() const { assert(opening_thread==std::this_thread::get_id()); }
    struct Command {
        uint32_t pd;
        uint64_t kernel;
        std::vector<k2rt_v04_arg> args;
    };
    std::vector<Command> commands;

    struct Batch {
        uint32_t rows, groups4, groups8=0, groups16=0, groups32=0;
        uint32_t groups() const { return groups4+groups8+groups16+groups32; }
        uint32_t projection() const { return 17*rows-4*groups4-10*groups8-22*groups16-46*groups32; }
    };
    std::vector<Batch> batches;
    uint32_t pd=0;
    size_t issued=0, gathers=0, y_downloads=0;
    std::array<uint64_t,20> launches_by_handle{};
    std::array<uint64_t,20> stage_launches{};
    std::vector<Command> grouped_weights;
    uint64_t batch_start=0;
    enum class Fault { none, hidden, code, second_batch, pending_first, repair, wrong_scale };
    Fault fault=Fault::none;
};

namespace {
void trace_command(const char *action,uint32_t pd,uint64_t kernel,
                   const k2rt_v04_arg *args,size_t count){
    std::printf("%s %u %llu %zu",action,pd,U(kernel),count);
    for(size_t i=0;i<count;++i){
        const auto &a=args[i];
        std::printf(" %llu,%llu,%llu,%u,%u",U(a.value),U(a.offset),U(a.bytes),
                    unsigned(a.kind),unsigned(a.reserved));
    }
    std::putchar('\n');
}
void trace_transfer(const char *action,uint32_t pd,uint64_t id,uint64_t off,uint64_t bytes){
    std::printf("%s %u %llu %llu %llu",action,pd,U(id),U(off),U(bytes));
}
void trace_payload(const void *src,size_t bytes){
    const auto *p=static_cast<const unsigned char*>(src);
    static constexpr char hex[]="0123456789abcdef";
    std::string line(bytes*2,'0');
    for(size_t i=0;i<bytes;++i){
        line[2*i]=hex[p[i]>>4];
        line[2*i+1]=hex[p[i]&15];
    }
    std::putchar(' ');
    std::fwrite(line.data(),1,line.size(),stdout);
}
} // namespace

extern "C" k2rt_status k2rt_v04_report_state(k2rt_v04_session *s,k2rt_v04_report *out){
    s->check_thread();
    std::puts("report");
    *out=s->report;
    return K2RT_OK;
}
extern "C" k2rt_status k2rt_v04_validate_launch(k2rt_v04_session *s,uint32_t pd,uint64_t kernel,
                                                 const k2rt_v04_arg *args,size_t count){
    s->check_thread();
    trace_command("validate",pd,kernel,args,count);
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
    s->check_thread();
    trace_command("launch",pd,kernel,args,count);
    if(s->delay_during_gu && s->report.waits==1 &&
       s->report.launches==s->batches.front().rows+1u){
        assert(s->report.pending_mask==(1u<<pd));
        s->delay_during_gu=false;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    const auto &cmd=s->commands.at(s->issued++);
    assert(pd==s->pd && cmd.pd==pd && cmd.kernel==kernel && count==cmd.args.size());
    for(size_t i=0;i<count;++i){
        const auto &a=args[i],&b=cmd.args[i];
        assert(a.value==b.value && a.offset==b.offset && a.bytes==b.bytes && a.kind==b.kind && a.reserved==b.reserved);
    }

    assert(kernel && kernel<s->launches_by_handle.size());
    ++s->launches_by_handle[kernel];
    ++s->stage_launches[kernel];
    if(kernel==7) ++s->gathers;
    const unsigned width=kernel==8 || kernel==9 ? 4 :
                         kernel==13 || kernel==14 ? 8 :
                         kernel==15 || kernel==16 ? 16 : kernel==17 || kernel==18 ? 32 : 0;
    if(width){
        const bool mac=kernel==8 || kernel==13 || kernel==15 || kernel==17;
        assert(count==(mac?5u:6u));
        const uint64_t k=args[count-2].value, n=args[count-1].value;
        const bool gu=k==2048 && n==1024;
        assert(gu || (k==512 && n==2048));
        assert(args[mac?2:0].bytes==k*n*width/8);
        if(mac){
            assert(args[0].bytes==k*32 && args[1].bytes==k*n/2);
            s->grouped_weights.push_back(cmd);
        }else{
            assert(!s->grouped_weights.empty());
            const auto &source=s->grouped_weights.back();
            assert(source.kernel+1==kernel);
            assert(source.args[1].value==args[1].value && source.args[1].offset==args[1].offset);
            assert(source.args[2].value==args[0].value && source.args[2].offset==args[0].offset);
            assert(args[1].bytes==k*n*146/256 && args[2].bytes==width*(gu?320:128));
            assert(args[3].bytes==n*width*4);
            s->grouped_weights.pop_back();
        }
    }
    ++s->report.launch_attempts;
    ++s->report.launches;
    s->report.pending_mask=1u<<pd;
    return K2RT_OK;
}
extern "C" k2rt_status k2rt_v04_wait(k2rt_v04_session *s,uint32_t pd){
    s->check_thread();
    std::printf("wait %u\n",pd);
    const auto phase=s->report.waits%4;
    assert(pd==s->pd && s->report.pending_mask==(1u<<pd));
    const auto &batch=s->batches.at(s->report.waits/4);
    const auto project=batch.projection();
    const uint32_t cumulative[]={batch.rows,batch.rows+project,2*batch.rows+project,2*(batch.rows+project)};
    assert(s->report.launches-s->batch_start==cumulative[phase]);
    if(phase==1 || phase==3){
        assert(s->stage_launches[7]==batch.groups());
        assert(s->stage_launches[8]==batch.groups4 && s->stage_launches[9]==batch.groups4);
        assert(s->stage_launches[13]==batch.groups8 && s->stage_launches[14]==batch.groups8);
        assert(s->stage_launches[15]==batch.groups16 && s->stage_launches[16]==batch.groups16);
        assert(s->stage_launches[17]==batch.groups32 && s->stage_launches[18]==batch.groups32);
        assert(s->stage_launches[19]==7*batch.groups32);
        assert(s->stage_launches[12]==batch.groups8+3*batch.groups16);
        assert(s->stage_launches[10]==batch.groups4+2*batch.groups8+4*batch.groups16+8*batch.groups32);
        assert(s->grouped_weights.empty());
    }
    s->stage_launches.fill(0);
    if(phase==3) s->batch_start=s->report.launches;
    s->report.pending_mask=0;
    ++s->report.waits;
    if(s->fault==k2rt_v04_session::Fault::pending_first && s->report.waits==2){
        std::puts("fault pending_first");
        return static_cast<k2rt_status>(-1);
    }
    return K2RT_OK;
}
extern "C" k2rt_status k2rt_v04_upload(k2rt_v04_session *s,uint32_t pd,uint64_t id,
                                         uint64_t off,const void *src,uint64_t bytes){
    s->check_thread();
    trace_transfer("upload",pd,id,off,bytes);
    trace_payload(src,bytes);
    std::putchar('\n');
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
    s->check_thread();
    trace_transfer("download",pd,id,off,bytes);
    std::putchar('\n');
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
    (*s)->check_thread();
    std::puts("close");
    *s=nullptr;
    return K2RT_OK;
}

namespace {
using Fault=k2rt_v04_session::Fault;
enum class Routing { repeat, unique, mixed, split, wide };
enum class BadInput { none, layer, zero_rows, duplicate_id, bad_x, bad_coeff };
void exercise(unsigned rows,unsigned pd,Routing routing,std::initializer_list<k2rt_v04_session::Batch> batches,
              Fault fault=Fault::none,BadInput bad=BadInput::none,unsigned layer_override=UINT32_MAX){
    k2rt_v04_session device{};
    device.pd=pd;
    device.report.pd_mask=device.report.pinned_mask=3;
    device.batches=batches;
    device.fault=fault;
    device.delay_during_gu=batches.size()>1 && bad==BadInput::none && std::getenv("MOE52_DELAY")!=nullptr;
    std::printf("case %u %u %u %u %u %u\n",rows,pd,unsigned(routing),
                unsigned(fault),unsigned(bad),layer_override);
    Session session;
    assert(session.invoke([&]{
        device.opening_thread=std::this_thread::get_id();
        session.owner.s=&device;
        std::puts("open");
        return 0;
    })==0);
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
    const uint64_t extra[]={7,8,9,10,12,13,14,15,16,17,18,19};
    owner.layout46(pd,off,extra);
    session.owner.ready_report=device.report;
    session.owner.ready=true;
    std::vector<int32_t> ids(rows*8);
    std::vector<float> coeff(rows*8,0.125f), x(rows*2048), y(rows*2048,-1.f);
    for(unsigned r=0;r<rows;++r){
        for(unsigned slot=0;slot<8;++slot) {
            const unsigned lane=(r+slot)%8;
            if(routing==Routing::repeat) ids[r*8+slot]=lane;
            else if(routing==Routing::split) ids[r*8+slot]=lane+8*((r/16)%2);
            else if(routing==Routing::wide){
                const bool common=lane<4 && !(r% (1u<<lane));
                ids[r*8+slot]=common ? lane : 8+7*r+lane-1;
            }
            else if(routing==Routing::unique) ids[r*8+slot]=r*8+slot;
            else if(lane==0 || (lane==1 && r%2==0) || (lane==2 && r%4==0))
                ids[r*8+slot]=lane;
            else ids[r*8+slot]=16+r*8+slot;
        }
    }
    if(bad==BadInput::none) {
        constexpr size_t slots=8,experts=256;
        auto require=[](bool ok,const char*){assert(ok);};
        #include "../counter53.inc"
        for(const auto& b:batches){
            g4-=b.groups4; g8-=b.groups8; g16-=b.groups16; g32-=b.groups32;
        }
        assert(!g4 && !g8 && !g16 && !g32);
    }
    const unsigned layer=bad==BadInput::layer ? UINT32_MAX :
                         layer_override!=UINT32_MAX ? layer_override : (pd?23u:7u);
    if(bad==BadInput::duplicate_id) ids.back()=ids[ids.size()-2];
    if(bad==BadInput::bad_x) x.front()=std::numeric_limits<float>::infinity();
    if(bad==BadInput::bad_coeff) coeff.back()=1.f;
    if(fault==Fault::repair || fault==Fault::wrong_scale)
        for(unsigned r=0;r<rows;++r){x[r*2048]=127.f;x[r*2048+1]=0x1p-61f;}
    const auto rc=k2rt46_top8_rows_v1(&session,layer,bad==BadInput::zero_rows?0u:rows,
                                    ids.data(),coeff.data(),x.data(),y.data());
    assert(!device.delay_during_gu);
    const bool pass=(fault==Fault::none || fault==Fault::repair) && bad==BadInput::none;
    assert((rc==0)==pass);
    if(pass){
        uint64_t launches=0, gathers=0;
        for(const auto &b:batches){
            launches+=2*(b.rows+b.projection());
            gathers+=2*b.groups();
        }
        assert(device.report.launches==launches && device.report.waits==4*batches.size());
        assert(device.gathers==gathers && device.report.h2d_bytes==(8256ULL+(fault==Fault::repair?16384:0))*rows);
        assert(device.report.d2h_bytes==60736ULL*rows && session.owner.counts[pd]==rows);
        for(size_t i=0;i<y.size();++i) assert(y[i]==float(1+i/2048));
    }else{
        assert(std::all_of(y.begin(),y.end(),[](float v){return v==-1.f;}));
        if(fault==Fault::second_batch)
            assert(device.y_downloads==device.batches[0].rows && device.report.waits==6 &&
                   device.report.launches==2*(device.batches[0].rows+device.batches[0].projection())+
                                              device.batches[1].rows+device.batches[1].projection());
        else if(fault==Fault::pending_first)
            assert(!device.y_downloads && device.report.waits==2 &&
                   device.report.launches==device.batches[0].rows+device.batches[0].projection());
        else if(fault==Fault::hidden) assert(device.report.waits==2);
        else if(fault==Fault::code || fault==Fault::wrong_scale) assert(device.report.waits==3);
        else if(bad==BadInput::layer || bad==BadInput::zero_rows)
            assert(!device.report.launches && !device.report.waits);
    }
    const auto close=session.finish();
    std::printf("result rc=%d close=%d rows=%llu y_sha256=%s\n",rc,close,
                U(session.owner.counts[pd]),digest(y.data(),y.size()*sizeof(float)).c_str());
    if(pass) assert(close==0);
    else assert(close!=0);
}
} // namespace

int main(){
    constexpr auto repeat=Routing::repeat, unique=Routing::unique, mixed=Routing::mixed;
    static_assert(std::size(plan::layers)==17);
    for(const auto &layer:plan::layers)
        exercise(16,layer.pd,mixed,{{16,1,1,1}},Fault::none,BadInput::none,layer.id);
    exercise(1,0,repeat,{{1,0}});
    exercise(5,0,repeat,{{5,8}});
    exercise(5,1,unique,{{5,0}});
    exercise(8,1,repeat,{{8,0,8}});
    exercise(9,0,repeat,{{9,0,8}});
    exercise(12,1,repeat,{{12,8,8}});
    exercise(15,0,repeat,{{15,8,8}});
    exercise(16,1,repeat,{{16,0,0,8}});
    exercise(16,0,unique,{{16,0}});
    exercise(16,0,mixed,{{16,1,1,1}});
    exercise(17,1,repeat,{{16,0,0,8},{1,0}},Fault::none,BadInput::bad_x);
    exercise(17,1,repeat,{{16,0,0,8},{1,0}});
    exercise(25,0,repeat,{{16,0,0,8},{9,0,8}});
    for(const auto &layer:plan::layers)
        exercise(32,layer.pd,Routing::wide,{{32,1,1,1,1}},Fault::none,BadInput::none,layer.id);
    exercise(32,1,repeat,{{32,0,0,0,8}});
    exercise(32,1,unique,{{16,0},{16,0}});
    exercise(32,0,Routing::split,{{16,0,0,8},{16,0,0,8}});
    exercise(65,1,repeat,{{32,0,0,0,8},{32,0,0,0,8},{1,0}});
    exercise(32,1,repeat,{{32,0,0,0,8}},Fault::repair);
    exercise(32,1,repeat,{{32,0,0,0,8}},Fault::wrong_scale);
    exercise(32,0,repeat,{{32,0,0,0,8}},Fault::code);
    exercise(32,0,repeat,{{32,0,0,0,8}},Fault::hidden);
    exercise(33,0,repeat,{{32,0,0,0,8},{1,0}},Fault::none,BadInput::duplicate_id);
    exercise(49,1,repeat,{{32,0,0,0,8},{16,0,0,8},{1,0}});
    exercise(49,0,repeat,{{32,0,0,0,8},{16,0,0,8},{1,0}},Fault::second_batch);
    exercise(49,0,repeat,{{32,0,0,0,8},{16,0,0,8},{1,0}},Fault::pending_first);
    exercise(4,1,repeat,{{4,8}},Fault::repair);
    exercise(4,0,repeat,{{4,8}},Fault::wrong_scale);
    exercise(8,0,repeat,{{8,0,8}},Fault::hidden);
    exercise(16,1,repeat,{{16,0,0,8}},Fault::code);
    exercise(17,0,repeat,{{16,0,0,8},{1,0}},Fault::second_batch);
    for(auto bad:{BadInput::layer,BadInput::zero_rows,BadInput::duplicate_id,BadInput::bad_x,BadInput::bad_coeff})
        exercise(5,0,repeat,{{5,8}},Fault::none,bad);
    std::puts("PASS resident multirow ABI: both domains, M4/M8/M16/M32, mixed non-adjacent routes, tails and failure controls");
}
