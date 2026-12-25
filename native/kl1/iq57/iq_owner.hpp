// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ordered_chain.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cfenv>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>
#if defined(__FAST_MATH__)
#error strict input and output checks require IEEE floating point
#endif
namespace k2rt::iq57 {
using U=uint64_t;
using Arg=k2rt_v04_arg;
using Chain=kl1::OrderedChain<2048>;
enum Buffer { X,C,H,Y, GRAW,GROM,GQ,GDA,GS,GW,GP,GY, DRAW,DROM,DQ,DDA,DS,DW,DP,DY, NB };
enum Role { ENC,MAC,M4,COMB,QDEC,QFOLD,TDEC,TFOLD,NR };
constexpr const char* sha[NR]={
"c552b174cc7ffa8633965b8806afa64705adbf6712adee35ca2e81f879b41607",
"f2270f48e1d4a660612a3a32ffa411dff8ba0fd7fc98eb01da7729a05a87ae44",
"a21da0f39f56ecd79f7b7ecb5b03e6fbdf1087fa1ef8445ff8f6d93ce656a048",
"9a527bfd1315b0d823d38e5f802bdf0a51ee4495214a8a7ca7fb0f5a8acde700",
"aa97c750bdba0b1bd7e463c5dee08b4bbe370761c93c06161d5baba285ef4bb7",
"9ad4e5958f52cba75cf79d8c300a8284f76bf2e2551235031ac11c43ef1adefb",
"a1bf875d05dae380bbe95dce58ab051900bacd574ef9b5f99db86445a302be02",
"343c571e26ee5ad1ed1eefd361b55e1d3bc9ea39e54529e5ae762f15cc682bac"};
struct Binding {U id; const char* digest;};
// Body only. Parent owns allocation, guards, constant verification and reservations.
struct Region {U id,at,bytes,capacity;};
struct Lease {k2rt_v04_session* session; U generation,reservation,sequence; unsigned pd;};
struct Spec {
    Lease lease;
    unsigned layer,experts,gu,down; // GGUF type IDs 22 or 18
    std::vector<int32_t> bank;
    Region mem[NB];
    Binding code[NR];
};
struct Receipt {U launches=0, waits=0, upload=0, download=0, active=0, wide=0;};
enum Result { error=-1, ok=0, miss=1 };
inline void need(bool b){if(!b)throw error;}
inline Arg scalar(unsigned n){return {n,0,0,K2RT_V04_U32,0};}
inline U stride(unsigned type,unsigned k,unsigned n){return U(k)*n/256*(type==22?82:98);}
class Owner final {
    const Spec s;
    const std::thread::id thread=std::this_thread::get_id();
    U next;
    bool bad=false;
    Arg ptr(unsigned i,U pos,U bytes) const {
        const auto& v=s.mem[i];
        need(bytes && pos%256==0 && pos<=v.bytes && bytes<=v.bytes-pos);
        return {v.id,v.at+pos,bytes,K2RT_V04_PTR,0};
    }
    static void clean(k2rt_v04_session* t,k2rt_v04_report& a){
        need(!k2rt_v04_report_state(t,&a) && (a.pd_mask&1) && !a.failed &&
             !a.pending_mask && !a.ambiguous_mask && !a.closing && !a.status);
    }
public:
    explicit Owner(const Spec& b):s(b),next(s.lease.sequence) {
        need(s.lease.session && !s.lease.pd && s.lease.generation && s.lease.reservation && next);
        need(s.experts>=8 && s.experts<=256 && !s.bank.empty() && s.bank.size()<=s.experts);
        int last=-1;
        for(auto e:s.bank){need(e>last && unsigned(e)<s.experts);last=e;}
        for(auto t:{s.gu,s.down})need(t==22 || t==18);
        for(unsigned i=0;i<NR;i++){
            bool used=i<QDEC || (i<TDEC ? s.gu==22 || s.down==22 : s.gu==18 || s.down==18);
            auto z=s.code[i];
            if(!used){need(!z.id);continue;}
            need(z.id && z.digest && std::strcmp(z.digest,sha[i])==0);
            for(unsigned j=0;j<i;j++)need(s.code[j].id!=z.id);
        }
        for(unsigned i=0;i<NB;i++){
            auto v=s.mem[i];
            need(v.id && v.at%256==0 && v.bytes && v.at<=v.capacity && v.bytes<=v.capacity-v.at);
            for(unsigned j=0;j<i;j++){
                auto u=s.mem[j];
                if(u.id==v.id)need(u.capacity==v.capacity && (u.at+u.bytes<=v.at || v.at+v.bytes<=u.at));
            }
        }
        for(auto a:{GRAW,DRAW}){
            unsigned t=a==GRAW?s.gu:s.down;
            need(s.mem[a].bytes==s.bank.size()*stride(t,a==GRAW?2048:512,a==GRAW?1024:2048));
            need(s.mem[a+1].bytes==(t==22?8256:1216));
        }
    }
    Owner(const Owner&)=delete;
    Owner& operator=(const Owner&)=delete;
    // Build the same operations as top8.emit arm B. The owner serializes this call.
    Result rows(Lease lease,unsigned layer,unsigned m,const int32_t* ids,const float* coeff,
                const float* x,float* y,Receipt& receipt) noexcept try {
        receipt={};
        if(layer!=s.layer || m<4 || m>32)return miss;
        auto t=lease.session;
        need(!bad && std::fegetround()==FE_TONEAREST && thread==std::this_thread::get_id() && t==s.lease.session &&
             !lease.pd && lease.generation==s.lease.generation && lease.reservation==s.lease.reservation &&
             lease.sequence==next && next!=UINT64_MAX && ids && coeff && x && y);
        std::vector<std::pair<uintptr_t,uintptr_t>> spans;
        auto host=[&](const void* p,U n){
            auto a=reinterpret_cast<uintptr_t>(p);
            need(a%4==0 && n<=UINTPTR_MAX-a);
            for(auto b:spans)need(a+n<=b.first || a>=b.second);
            spans.emplace_back(a,a+n);
        };
        host(ids,32*m);host(coeff,32*m);host(x,8192*m);host(y,8192*m);
        std::array<std::vector<unsigned>,256> by;
        std::vector<float> c(64*m),out(2048*m);
        bool eligible=true;
        for(unsigned r=0;r<m;r++){
            double sum=0;
            for(unsigned i=8*r;i<8*r+8;i++){
                unsigned e=unsigned(ids[i]);
                need(e<s.experts && (by[e].empty() || by[e].back()/8!=r));
                need(std::isfinite(coeff[i]) && coeff[i]>=0 && coeff[i]<=1);
                by[e].push_back(i);
                c[64*r+i%8]=coeff[i];sum+=coeff[i];
                eligible &= coeff[i]>0;
            }
            need(std::abs(sum-1)<=0x1p-19);
            for(unsigned j=0;j<r;j++)eligible &= std::memcmp(x+2048*j,x+2048*r,8192)!=0;
            for(unsigned j=2048*r;j<2048*(r+1);j++){
                uint32_t w;std::memcpy(&w,x+j,4);w&=0x7fffffff;
                need(w<0x7f800000);eligible &= !w || (w>=0x2b800000 && w<=0x5f800000);
            }
        }
        if(!eligible)return miss;
        struct Job {unsigned bank,first,width;};
        std::vector<Job> jobs;
        std::vector<unsigned> slots;
        Receipt rec{};
        for(unsigned e=0;e<s.experts;e++)if(!by[e].empty()){
            auto b=std::lower_bound(s.bank.begin(),s.bank.end(),int(e));
            if(b==s.bank.end() || *b!=int(e))return miss;
            const auto& v=by[e];
            ++rec.active;
            for(unsigned j=0;j<v.size();){
                unsigned width=j+4<=v.size() && v[j+3]/8==v[j]/8+3?4:1;
                jobs.push_back({unsigned(b-s.bank.begin()),unsigned(slots.size()),width});
                slots.insert(slots.end(),v.begin()+j,v.begin()+j+width);
                rec.wide+=width==4;
                j+=width;
            }
        }
        if(!rec.wide)return miss;
        need(slots.size()==8*m);
        auto chain=std::make_unique<Chain>();
        auto issue=[&](unsigned role,std::initializer_list<Arg> args){
            k2rt_v04_graph_command cmd{};
            cmd.kind=K2RT_V04_GRAPH_LAUNCH;cmd.id=s.code[role].id;cmd.arg_count=args.size();
            std::copy(args.begin(),args.end(),cmd.args);
            need(chain->append(cmd));
        };
        for(unsigned mode=0;mode<2;mode++){
            unsigned a=mode?DRAW:GRAW,k=mode?512:2048,n=mode?2048:1024;
            unsigned type=mode?s.down:s.gu;
            U step=stride(type,k,n),p=U(k)*n/4,q=32*k;
            auto K=scalar(k),N=scalar(n);
            for(unsigned i=0;i<(mode?8*m:m);i++)
                issue(ENC,{ptr(mode?H:X,(mode?slots[i]:i)*4*k,4*k),ptr(a+2,i*q,q),
                      ptr(a+3,i*256,256),ptr(a+4,i*256,64),K,scalar(1)});
            int prev=-1;
            for(auto job:jobs){
                unsigned h=job.first,w=job.width;
                auto raw=ptr(a,job.bank*step,step),weight=ptr(a+5,0,k*n);
                if(int(job.bank)!=prev){
                    issue(type==22?QDEC:TDEC,{raw,ptr(a+1,0,s.mem[a+1].bytes),weight,K,N});
                    prev=int(job.bank);
                }
                issue(w==4?M4:MAC,{ptr(a+2,(mode?h:slots[h]/8)*q,w*q),weight,ptr(a+6,h*p,w*p),K,N});
                for(unsigned j=h;j<h+w;j++)
                    issue(type==22?QFOLD:TFOLD,{raw,ptr(a+6,j*p,p),ptr(a+3,(mode?j:slots[j]/8)*256,256),
                          ptr(a+7,slots[j]*4*n,4*n),K,N});
            }
            for(unsigned r=0;r<m;r++)
                issue(COMB,{ptr(a+7,r*n*32,n*32),ptr(C,r*256,64),
                      ptr(mode?Y:H,r*(mode?8192:16384),mode?8192:16384),scalar(mode)});
        }
        rec.launches=43*m+2*rec.active-6*rec.wide;
        need(chain->size()==rec.launches+1);
        rec.waits=1;rec.upload=m*(8192+256+9*256);rec.download=m*(8192+9*256);
        std::vector<uint32_t> status(9*m*64,0xa5a5a5a5u);
        auto g=ptr(GS,0,256*m),d=ptr(DS,0,8*256*m),o=ptr(Y,0,m*8192);
        k2rt_v04_report before{},after{};
        clean(t,before);
        for(size_t j=0;j<rec.launches;j++){
            auto& op=chain->data()[j];
            need(!k2rt_v04_validate_launch(t,0,op.id,op.args,op.arg_count));
        }
        auto put=[&](Arg v,const void* src){need(!k2rt_v04_upload(t,0,v.value,v.offset,src,v.bytes));};
        auto get=[&](Arg v,void* dst){need(!k2rt_v04_download(t,0,v.value,v.offset,dst,v.bytes));};
        put(ptr(X,0,8192*m),x);put(ptr(C,0,256*m),c.data());
        put(g,status.data());put(d,status.data()+m*64);
        for(size_t j=0;j<rec.launches;j++){
            auto& op=chain->data()[j];
            need(!k2rt_v04_launch(t,0,op.id,op.args,op.arg_count));
        }
        need(!k2rt_v04_wait(t,0));
        get(g,status.data());get(d,status.data()+m*64);get(o,out.data());
        for(unsigned j=0;j<9*m;j++)for(unsigned i=0;i<64;i++)
            need(status[64*j+i]==(i<16?unsigned(i==0):0xa5a5a5a5u));
        for(float z:out)need(std::isfinite(z));
        clean(t,after);
        need(after.launches-before.launches==rec.launches && after.launch_attempts-before.launch_attempts==rec.launches &&
             after.waits-before.waits==1 && after.h2d_bytes-before.h2d_bytes==rec.upload &&
             after.d2h_bytes-before.d2h_bytes==rec.download && after.bindings==before.bindings &&
             after.allocations==before.allocations && after.releases==before.releases);
        ++next;receipt=rec;std::memcpy(y,out.data(),m*8192);
        return ok;
    } catch(...){bad=true;return error;}
};
// Call from the existing owner thread. A miss belongs to the original router.
template<class Parent,class OriginalLayers>
Result offer(Parent& p,const OriginalLayers& original,Owner* add,Lease& ticket,unsigned layer,
             unsigned m,const int32_t* ids,const float* coeff,const float* x,float* y){
    if(!add || m<4 || m>32)return miss;
    for(auto& l:original)if(l.id==layer)return miss;
    if(!p.ready || p.s!=ticket.session || p.generation!=ticket.generation)return error;
    Receipt r;
    Result rc=add->rows(ticket,layer,m,ids,coeff,x,y,r);
    if(rc==ok){
        ++ticket.sequence;
        p.expected_launches+=r.launches;p.expected_waits+=r.waits;
        p.expected_h2d+=r.upload;p.expected_d2h+=r.download;
        p.hot_h2d[0]+=r.upload;p.hot_d2h[0]+=r.download;
    }
    return rc;
}
} // namespace k2rt::iq57
