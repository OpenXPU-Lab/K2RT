// SPDX-License-Identifier: Apache-2.0
// Deferred host marker operations; not an emulator or a performance model.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <functional>
#include <mutex>
#include <vector>
#include <string>
#include <array>
#include <initializer_list>
namespace kunlun {
struct CommonQ4Weight;struct CommonQ4Workspace;struct Kernel;
#include "spec.inc"
std::recursive_mutex mutex;
enum class InputType{f32};
struct SwiGLULayout {int width,rows,gate,up,out;InputType t;};
const char* swiglu_reason(SwiGLULayout){return "";}
int current=0,waits=0,submitted=0;
size_t matmuls[2];
std::vector<std::function<void()>> fifo,late;
std::string fault;
void check(int rc){if(rc)std::abort();}
void require(bool b){if(!b)std::abort();}
int xpu_current_device(int* p){*p=current;return 0;}
void diagnostic_tensor(const char*){}
bool v7_gemv_enabled(){return true;}
size_t aligned(size_t n){return (n+255)&~size_t(255);}
struct Vendor{void* stream=nullptr;void* get_stream(){return stream;}};
struct Program{int id=0,fn=1,code=1,index=0;};
struct Kernel{struct State{int id=0;bool submit_glu=false;Vendor*vendor=nullptr;} state;State*impl_=&state;};
struct Buf{
    alignas(256) unsigned char memory[24576]{};
    size_t length=sizeof memory;
    size_t size(){return length;}
    void* data(){return memory;}
};
struct Activation{bool valid=false,profile=false;uint64_t epoch=3;Buf* quant=nullptr;Buf* scale=nullptr;};
void common_invalidate(Activation& a){++a.epoch;a.valid=false;}
struct State{
    int id=0;
    bool pending=false,preparing=false,post_pending=false,crop_pending=false,crop_running=false,
         tp_mode=false,tp_padded_output=false,prepare_only=false,submit_only=false,post_only=false,crop_only=false;
    Activation *activation=nullptr;
    Buf* w8_i32=nullptr;
    Program programs[68];
    void* last_scales=nullptr;void* last_values=nullptr;
    int last_components=0,last_rows=0,last_kp=0;
    struct Stats{size_t calls=0;}stats;
};
struct CommonQ4Workspace{State* impl_;};
struct CommonQ4Weight{
    int k,n,tag;void* p;
    struct Info{
        int device,k,n,kp,np,abi_version=1,quant_type=2,layout=1,scale_order=1;
        size_t scale_offset=0,payload_bytes=0;
    };
    Info info()const{Info i{0,k,n,k,n};i.scale_offset=size_t(k)*n/2;i.payload_bytes=size_t(k/32)*18*n;return i;}
    struct Stats{int uploads=1;};
    Stats statistics()const{return {};}
    void* data()const{return p;}
    const void* w8_scales_data()const{return static_cast<char*>(p)+info().payload_bytes;}
    uint64_t generation()const{return tag;}
    bool v7_ready()const{return true;}
    bool v7_wave60()const{return false;}
    bool v7_wave102()const{return k!=2048;}
    bool v7_super96()const{return false;}
    bool pp_w8_ready()const{return false;}
    bool pp_w4_ready()const{return false;}
};
int xpu_wait(){
    ++waits;
    if(fault=="wait" || (fault=="second" && waits==2))return 90;
    for(auto& task:fifo)task();
    fifo.clear();return 0;
}
using Byte=unsigned char;
using Word=uintptr_t;
template<class T> Word native_arg(T a){return Word(a);}
int native_launch_status(Program& p,std::initializer_list<Word> a,int cores){
    std::vector<Word> v(a);++submitted;
    if(p.index==57){
        assert(v.size()==4&&cores==16);
        fifo.push_back([v]{
            auto q=(Byte*)v[0],s=(Byte*)v[1];auto x=(const Byte*)v[2];
            q[0]=x[0];s[0]=v[3]/256;
        });
    }else{
        assert((p.index==59||p.index==64)&&cores==8);
        const bool down=p.index==64;
        if(down && fault=="issue")return 91;
        assert(!v[2]&&!v[5]&&!v[10]&&v.size()==(down?15:14));
        const unsigned count=down?v[14]:v[11],n=v[12],k=v[13];
        assert(count==1||(!down&&count==2));
        if(count==1)assert(!v[1]&&!v[4]&&!v[9]);
        if(down)assert(v[11]&&n==2048&&(k==5632||k==6144));
        if(fault=="overwrite" && down)fifo.insert(fifo.begin()+1,[v]{*(Byte*)v[6]=0;});
        fifo.push_back([v,count,k,n]{
            auto q=(Byte*)v[6],s=(Byte*)v[7];
            assert(s[0]==k/256);
            for(unsigned i=0;i<count;i++){
                auto w=(Byte*)v[3+i],ws=(Byte*)v[8+i],y=(Byte*)v[i];
                assert(w && ws==w+(k/32)*18*n && y);
                std::fill_n(y,n*4,Byte(*q+*w+*ws));
            }
        });
    }
    return 0;
}
bool swiglu_submit(Kernel&,int,void* h,size_t bytes,const void* a,size_t ab,const void* b,size_t bb,SwiGLULayout l){
    ++submitted;
    assert(bytes==ab&&ab==bb&&bytes==4u*l.width&&l.rows==1);
    (fault=="stream"?late:fifo).push_back([=]{
        std::fill_n((Byte*)h,bytes,Byte(2*(*(const Byte*)a)+(*(const Byte*)b)));
    });
    return true;
}
#include "queue56.inc"
static void test(int f,bool pair,bool segmented,int bad){
    const bool qkv=f==256;
    alignas(256) static Byte memory[3][8<<20];
    Buf out[3],hidden,x,scales,quant,identity;
    State state;
    Activation a;a.quant=&quant;a.scale=&scales;state.activation=&a;state.w8_i32=&identity;
    for(int i:{57,59,64})state.programs[i].index=i;
    CommonQ4Workspace work{&state};
    Kernel glu;Vendor vendor;glu.impl_->vendor=&vendor;
    QueueReport56 r{};
    QueueBranch56 v{};
    CommonQ4Weight weights[3];
    v.runtime=&mutex;v.generation=17;v.width=f;v.pair=pair;v.segmented=segmented;
    v.x={x.data(),x.size(),0};x.memory[0]=7;
    if(!qkv)v.h={hidden.data(),hidden.size(),0};
    for(int i=0;i<3;++i){
        auto& w=weights[i];
        w={i==2&&!qkv?f:2048,qkv?(i==0?2048:f):(i==2?2048:f),i+1,memory[i]};
        memory[i][0]=i+1;memory[i][w.info().payload_bytes]=2*(i+1);
        v.packed[i]={memory[i],sizeof memory[i],0};
        v.w[i]=&w;v.weight_generation[i]=w.generation();v.y[i]={out[i].data(),out[i].size(),0};
    }
    submitted=waits=0;current=0;
    switch(bad){
        case 1:a.valid=true;break;
        case 2:a.profile=true;break;
        case 3:v.runtime=nullptr;break;
        case 4:current=1;break;
        case 5:state.programs[59].fn=0;break;
        case 6:v.weight_generation[1]++;break;
        case 7:v.packed[2].offset=256;break;
        case 8:v.y[2]=v.y[1];break;
        case 9:v.x=v.packed[1];break;
        case 10:v.x.offset=4;break;
        case 11:state.pending=true;break;
        case 12:state.post_pending=true;break;
        case 13:state.tp_mode=true;break;
        case 14:scales.length=128;break;
        case 15:quant.length=2048;break;
        case 16:state.programs[57].id=1;break;
        case 17:v.y[2].bytes=UINT64_MAX;break;
        case 18:v.generation=0;break;
        case 19:vendor.stream=&v;break;
        case 20:glu.impl_->vendor=nullptr;break;
        case 21:identity.length=17407;break;
        case 22:state.programs[64].code=0;break;
        case 23:v.h=v.x;break;
        case 24:glu.impl_->submit_glu=true;break;
        case 25:quant.length=6144;break;
    }
    const bool ok=common_q4_queue56(work,glu,v,r);
    if(bad){
        assert(!ok&&!r.submitted&&!submitted&&!waits&&fifo.empty()&&late.empty()&&a.epoch==3);
        return;
    }
    assert(ok&&r.generation==17&&r.submitted==r.completed&&r.completed==unsigned(submitted));
    assert(r.waits==unsigned(waits)&&waits==(segmented?(qkv?3:4)-pair:1));
    assert(r.quant==(qkv?1u:2u)&&r.glu==unsigned(!qkv)&&r.wave==unsigned(!qkv));
    assert(r.generic==unsigned((qkv?3:2)-pair)&&state.stats.calls==3);
    for(int i=0;i<3;i++){
        const int expected=qkv||i!=2?7+3*(i+1):42;
        const auto end=out[i].memory+weights[i].n*4;
        if(!std::all_of(out[i].memory,end,[&](Byte v){return v==expected;})){
            std::fprintf(stderr,"marker mismatch output=%d\n",i);std::exit(72);
        }
    }
    assert(fifo.empty()&&late.empty());
}
}
int main(int argc,char**argv){
    using namespace kunlun;
    if(argc==2){fault=argv[1];test(6144,true,fault=="second",0);return 1;}
    for(int width:{256,5632,6144})for(bool pair:{false,true})for(bool split:{false,true})test(width,pair,split,0);
    for(int i=1;i<=25;i++)test(6144,true,false,i);
    for(int i=1;i<=18;i++)test(256,true,false,i);
    std::puts("queue56 deferred FIFO branches=12 zero_issue_negatives=43");
}
