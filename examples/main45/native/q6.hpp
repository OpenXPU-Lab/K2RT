// K2RT MAIN44. Borrow the admitted Native17 session, one owning thread.
#pragma once
#include "provider.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>
namespace q644 {
using u64=uint64_t;
using A=k2rt_v04_arg;
using S=k2rt_v04_session;
using Buf=std::vector<unsigned char>;
static constexpr int K=2048,N=248320;
static void require(bool ok){ if(!ok)throw std::runtime_error("Q6 shape, domain or aperture"); }
struct Q6KInfo {int k,n;size_t scale_offset,payload_bytes;};
#include "pack.inc"
inline Buf pack(const unsigned char *raw,size_t bytes,int n){
    require(n==N || n==N/2 || n==32000);
    return q6_pack(raw,bytes,{K,n,size_t(K)*n,size_t(K+K/4)*n});
}
inline void call(int rc,const char* op) {
    if(rc)throw std::runtime_error(std::string(op)+" failed "+std::to_string(rc));
}
inline A count(uint32_t n){return {n,0,0,K2RT_V04_U32,0};}
struct Weights {
    S *s;unsigned pd;
    u64 quant,mat;
    A w,sc,x,q,a,y;
    int capacity;
    std::array<A,5> enc;
    std::array<A,7> dot;
    int rows=0;
    void select(int n){
        require(n==32000||n==N||n==N/2);
        require(n<=capacity && s && pd<2 && quant && mat && mat!=quant);
        auto first=[](A view,u64 bytes){
            require(view.value && view.kind==K2RT_V04_PTR && !(view.offset%256) && view.bytes>=bytes);
            view.bytes=bytes;
            return view;
        };
        enc={first(q,131072),first(a,512),first(x,K*4),count(K),count(0)};
        dot={first(y,n*4),first(w,K*n),enc[0],count(K),count(n),first(sc,n*512),enc[1]};
        call(k2rt_v04_validate_launch(s,pd,quant,enc.data(),enc.size()),"validate quant");
        call(k2rt_v04_validate_launch(s,pd,mat,dot.data(),dot.size()),"validate onchip");
        rows=n;
    }
    void put(A v,const void *data){
        call(k2rt_v04_upload(s,pd,v.value,v.offset,data,v.bytes),"upload");
    }
    void get(A v,void *data){
        call(k2rt_v04_download(s,pd,v.value,v.offset,data,v.bytes),"download");
    }
    void submit(){
        require(rows>0);
        call(k2rt_v04_launch(s,pd,quant,enc.data(),enc.size()),"quant");
        call(k2rt_v04_launch(s,pd,mat,dot.data(),dot.size()),"onchip");
    }
    void finish(){call(k2rt_v04_wait(s,pd),"wait");}
};
inline void input(const float *x){
    require(x!=nullptr);
    for(int i=0;i<K;i++) {
        float f=std::fabs(x[i]);
        require(f==0 || (f>=0x1p-60f && f<=0x1p+60f));
    }
}
// Both domains enqueue before either waits. K remains whole, output indices stay in order.
inline void run(Weights *bank,unsigned domains,const float *x,float *y){
    require(bank && y && (domains==1 || domains==2));input(x);
    for(unsigned i=0;i<domains;i++) {
        require(bank[i].s==bank[0].s && bank[i].pd==i && bank[i].rows==bank[0].rows);
        bank[i].put(bank[i].x,x);
    }
    try {
        for(unsigned i=0;i<domains;i++)bank[i].submit();
        for(unsigned i=0;i<domains;i++)bank[i].finish();
    } catch(...) {
        for(unsigned i=0;i<domains;i++)k2rt_v04_wait(bank[i].s,i);
        throw;
    }
    for(unsigned i=0;i<domains;i++)bank[i].get(bank[i].dot[0],y+i*bank[i].rows);
}
}
