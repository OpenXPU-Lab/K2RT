// SPDX-License-Identifier: Apache-2.0
#include "fixture.hpp"
using namespace kv57;
static Case *c;
static int lane,workers;
static int core_id(){return lane%workers;}
static int cluster_id(){return lane/workers;}
static int core_num(){return workers;}
static uint64_t kv_reads,masked_reads;
static void in(const void *src,void *dst,int n){
    uintptr_t a=uintptr_t(src),x=uintptr_t(c->x.data()),y=uintptr_t(c->y.data());
    if(workers==16){
        need(a>=x);size_t z=a-x;
        if(z>=c->mo){
            size_t i=z-c->mo;
            int b=c->a.f16?2:4;
            need(n==4*b && i/c->ms<unsigned(c->a.m) && i%c->ms+n<=unsigned(c->a.s*b));
        }else{
            bool v=z>=c->vo;
            size_t i=z-(v?c->vo:c->ko);
            need(n==256 && i%256==0 && i<static_cast<size_t>(c->ks)*c->a.s);
            unsigned row=v && c->vs==256?i/256%c->a.s:i/c->ks;
            if(!c->seen[row])++masked_reads;
            need((row/4)%64==unsigned(lane));++kv_reads;
        }
    }else{
        need(lane==0||lane==8);
        need(a==y+Case::offset+(lane?256:0)&&n==256);
    }
    std::memcpy(dst,src,n);
}
static void out(const void *src,void *dst,int n){
    auto off=uintptr_t(dst)-uintptr_t(c->y.data());
    if(workers==16){
        need(n==4 && (off==Case::offset+4*lane || off==Case::offset+256+4*lane));
    }else{
        need(lane==0||lane==8);
        need((n==4 && off==Case::offset+512+(lane?256:0)) ||
             (n==32 && off==Case::peak+(lane?256:0)));
    }
    std::memcpy(dst,src,n);
}
#define __device__
#define __global__
#define __local__
#define GM2LM(a,b,n) in(a,b,n)
#define LM2GM(a,b,n) ::out(a,b,n)
#include "kunlun-kv-max-visible57.xpu"
#include "kunlun-kv-max-reduce.xpu"
static void run(Case& f,bool defect=false){
    c=&f;workers=16;
    auto before=kv_reads;
    auto b=f.y.data()+Case::offset;
    auto p=reinterpret_cast<unsigned int*>(b);
    for(lane=63;lane>=0;--lane)
        kunlun_kv_max_visible57(f.x.data()+f.ko,f.x.data()+f.vo,f.x.data()+f.mo,p,
            f.a.s,f.a.m,f.d,f.a.h,f.ks,f.kh,f.vs,f.vh,f.ms,f.a.f16);
    if(!defect)need(kv_reads-before==uint64_t(std::count(f.seen.begin(),f.seen.end(),true))*2*f.a.h);
    workers=8;
    for(lane=31;lane>=0;--lane)
        kunlun_kv_max_reduce(reinterpret_cast<float*>(f.y.data()+Case::peak),
                             p,p+64,0,0,64,p,p+64,-1,-1,p+128,p+192,-1,-1);
    need((f.y==f.expect)!=defect);
}
int main(){
    for(unsigned a=0;a<0x7c00;++a)need(as_word(kunlun_from_half(a))==oracle(a));
    int n=0;
    for(auto t:shapes){
        Case dirty(t);run(dirty);
        Case clean(t,true);run(clean);need(clean.y==dirty.y);++n;
    }
    need(!masked_reads);
    for(int f16:{0,1}){
        Case bad({512,1,2,f16,0});
        std::memset(bad.x.data()+bad.mo+17*(f16?2:4),0,f16?2:4);
        run(bad,true);
    }
    need(masked_reads==8);
    std::cout<<"PASS host-only KV57 cases="<<n<<" x 2, finite half magnitudes=31744, changed-mask controls=2\n";
}
