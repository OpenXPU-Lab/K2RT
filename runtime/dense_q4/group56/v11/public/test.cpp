// SPDX-License-Identifier: Apache-2.0
#include "chain56.hpp"
#include "fixture.inc"
namespace c=k2rt::chain56;
namespace kunlun {
CommonQ4Statistics CommonQ4Workspace::statistics() const{return test_stats;}
CommonQ4ActivationStatistics CommonQ4Workspace::activation_statistics() const{return test_acts;}
}
struct k2rt_dense_q4 {
    kunlun::CommonQ4Workspace workspace;
    k2rt_dense_stats_v1 info{};
    bool owner=true;
};
static c::Ref ref56(kunlun::CommonQ4Weight& w){
    return {nullptr,&w,{uintptr_t(w.data()),w.info().payload_bytes,0,0,0},w.generation(),&kunlun::runtime_mutex()};
}
static c::Matrix matrix56(Buf& b,size_t m,size_t offset=0){
    return {{uintptr_t(b.p),b.b,offset,0,0},(b.b-offset)/4/m,m,4,(b.b-offset)/m};
}
int main(){
    using namespace kunlun;
    k2rt_dense_q4 ctx{};
    c::API api{};
    api.base.major=api.base.minor=1;
    api.base.bytes=sizeof api;
    api.borrow_workspace=[](k2rt_dense_q4* t,const void* r,void** w)->int{
        if(!t->owner || r!=&runtime_mutex())return K2RT_OWNER;
        assert(w && !*w); *w=&t->workspace;return K2RT_OK;
    };
    api.base.stats=[](k2rt_dense_q4* t,k2rt_dense_stats_v1* s)->int{*s=t->info;return K2RT_OK;};
    Kernel kernel;
    int pass=0,negative=0;
    for(int width:{6144,5632,0}){
        const bool ff=width!=0;
        CommonQ4Weight a(0,2048,ff?width:2048),b(0,2048,ff?width:256),
                       d(0,ff?width:2048,ff?2048:256);
        for(size_t m:{1,3,127,128,129,511,512}){
            Buf x(m*8192+256),y0(m*4*a.info().n),y1(m*4*b.info().n),
                y2(m*4*b.info().n),y3(m*8192);
            for(size_t i=0;i<x.b/4;i++)x.p[i]=(int(i%157)-40)*0.0078125f;
            c::Group g{};
            g.op=ff?c::Op::ffn:c::Op::qkv;
            g.generation=472+m;
            g.x=matrix56(x,m,256);
            g.weights[0]=ref56(a);g.weights[1]=ref56(b);g.weights[2]=ref56(d);
            g.out[0]=matrix56(y0,m);g.out[1]=matrix56(y1,m);g.out[2]=matrix56(y2,m);
            if(ff)g.out[3]=matrix56(y3,m);
            Kernel* k=ff?&kernel:nullptr;
            c::Evidence ev;
            order.clear();
            assert(c::run(api,&ctx,k,g,&ev)==K2RT_OK && order==(ff?"GUHD":"GUD"));
            assert(ev.inner==0 && !ev.shared && !ev.prepares && ev.projections==3);
            std::vector<unsigned char> golden;
            for(int i=0;i<(ff?4:3);i++){
                auto r=g.out[i].allocation;
                auto p=reinterpret_cast<unsigned char*>(uintptr_t(r.base));
                golden.insert(golden.end(),p,p+r.bytes); std::memset(p,0xac,r.bytes);
            }
            order.clear();g.mode=f::Mode::shared;
            assert(c::run(api,&ctx,k,g,&ev)==K2RT_OK && order==(ff?"QGUHD":"QGUD"));
            assert(ev.inner==0 && ev.shared==(ff?2:3) && ev.prepares==1 && ev.projections==3);
            size_t offset=0;
            for(int i=0;i<(ff?4:3);i++){
                auto r=g.out[i].allocation;
                assert(!std::memcmp(golden.data()+offset,reinterpret_cast<void*>(uintptr_t(r.base)),r.bytes));
                offset+=r.bytes;
            }
            ++pass;
            auto deny=[&](const c::Group& bad,int reason){
                order.clear(); assert(c::run(api,&ctx,k,bad,&ev)==reason && order.empty()); ++negative;
            };
            auto t=g;t.weights[0].generation++;deny(t,K2RT_OWNER);
            t=g;t.weights[1].packed.bytes--;deny(t,K2RT_INVALID);
            t=g;t.weights[2].packed.base+=256;deny(t,K2RT_OWNER);
            t=g;t.weights[1].common_runtime=&ctx;deny(t,K2RT_OWNER);
            t=g;t.x.row_bytes++;deny(t,K2RT_UNSUPPORTED);
            t=g;t.x.allocation.pd=1;deny(t,K2RT_OWNER);
            t=g;t.x.allocation.offset=257;deny(t,K2RT_INVALID);
            t=g;t.out[2].allocation.bytes=UINT64_MAX;deny(t,K2RT_INVALID);
            t=g;t.out[2]=g.out[1];deny(t,K2RT_INVALID);
            t=g;t.generation=0;deny(t,K2RT_INVALID);
            ctx.owner=false;deny(g,K2RT_OWNER);ctx.owner=true;
            ctx.info.failed=1;deny(g,K2RT_FAILED);ctx.info.failed=0;
            ctx.info.arena_bytes=1;deny(g,K2RT_UNSUPPORTED);ctx.info.arena_bytes=0;
            api.base.minor=0;deny(g,K2RT_VERSION);api.base.minor=1;
            if(!ff){t=g;t.out[3]=g.x;deny(t,K2RT_INVALID);}
            else {assert(c::run(api,&ctx,nullptr,g)==K2RT_INVALID && order.empty());++negative;}
            reject=3;order.clear();
            assert(c::run(api,&ctx,k,g,&ev)==K2RT_BACKEND && order=="QG" && ev.inner==7);
            reject=0;++negative;
        }
    }
    std::printf("K2RT v1.1 workspace mock: paired=%d negatives=%d\n",pass,negative);
}
