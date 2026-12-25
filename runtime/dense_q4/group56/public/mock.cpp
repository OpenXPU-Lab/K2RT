// SPDX-License-Identifier: Apache-2.0
// Real provider declarations, synthetic memory and marker arithmetic. No driver.
#include "ffn56.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>
namespace kunlun {
std::recursive_mutex& runtime_mutex(){static std::recursive_mutex m;return m;}
std::string order;
int reject=0;
struct CommonQ4Weight::Impl {CommonQ4Info a;void* p;void* s;uint64_t gen;int tag;};
static int tags=0;
CommonQ4Weight::CommonQ4Weight(int pd,int k,int n,void*,size_t){
    const size_t b=size_t(k/32)*18*n;
    impl_=new Impl{{1,2,1,1,k,n,k,n,pd,0,b},std::aligned_alloc(256,b),
                   std::aligned_alloc(256,n*4),17,tags++%3};
}
CommonQ4Weight::~CommonQ4Weight(){free(impl_->p);free(impl_->s);delete impl_;}
CommonQ4Info CommonQ4Weight::info()const{return impl_->a;}
void* CommonQ4Weight::data()const{return impl_->p;}
uint64_t CommonQ4Weight::generation()const{return impl_->gen;}
bool CommonQ4Weight::v7_ready()const{return true;}
bool CommonQ4Weight::v7_wave102()const{return info().k!=2048;}
bool CommonQ4Weight::v7_wave60()const{return false;}
bool CommonQ4Weight::v7_super96()const{return false;}
bool CommonQ4Weight::pp_w4_ready()const{return false;}
bool CommonQ4Weight::pp_w8_ready()const{return false;}
const void* CommonQ4Weight::w8_scales_data()const{return impl_->s;}
Kernel::Kernel():impl_(nullptr){}
Kernel::~Kernel()=default;
CommonQ4Workspace::CommonQ4Workspace():impl_(nullptr){}
CommonQ4Workspace::~CommonQ4Workspace()=default;
struct CommonQ4ActivationLease::Impl{int pd,k,m;uint64_t g;const void* x;};
CommonQ4ActivationLease::CommonQ4ActivationLease():impl_(new Impl{}){}
CommonQ4ActivationLease::~CommonQ4ActivationLease(){delete impl_;}
bool CommonQ4ActivationLease::matches(int pd,int k,int m,InputType t,uint64_t g)const {
    return t==InputType::f32 && impl_->pd==pd && impl_->k==k && impl_->m==m && impl_->g==g;
}
size_t CommonQ4ActivationLease::chunks()const{return 1;}
bool common_q4_prepare(CommonQ4Workspace&,int pd,const void* x,int k,int m,InputType t,
                       uint64_t gen,CommonQ4ActivationLease& l){
    assert(t==InputType::f32 && k==2048);
    *l.impl_={pd,k,m,gen,x};order+='Q';return reject!=1;
}
void common_q4_matmul(CommonQ4Workspace&,int pd,void* y,const CommonQ4Weight& w,const void* x,int m,InputType t){
    auto a=w.info();int tag=w.impl_->tag;
    assert(t==InputType::f32 && pd==a.device);
    order+="GUD"[tag];
    for(int i=0;i<m;++i)for(int j=0;j<a.n;++j)
        static_cast<float*>(y)[i*a.n+j]=static_cast<const float*>(x)[i*a.k+(j*3+tag)%a.k]*(tag+1)+0.125f;
}
bool common_q4_matmul_shared(CommonQ4Workspace& ws,int pd,void* y,const CommonQ4Weight& w,
                             const CommonQ4ActivationLease& l,uint64_t gen){
    assert(l.matches(pd,w.info().k,l.impl_->m,InputType::f32,gen));
    if(reject==w.impl_->tag+2)return false;
    common_q4_matmul(ws,pd,y,w,l.impl_->x,l.impl_->m,InputType::f32);
    return true;
}
const char* swiglu_reason(const SwiGLULayout&){return "";}
bool swiglu(Kernel&,int,void* y,size_t bytes,const void* g,size_t gb,const void* u,size_t ub,
            const SwiGLULayout& a){
    if(reject==4)return false;
    order+='H';
    assert(a.type==InputType::f32 && a.width*4==a.gate_stride && a.up_stride==a.output_stride &&
           a.up_stride==a.gate_stride && bytes==gb && bytes==ub && bytes==size_t(a.rows)*a.width*4);
    for(size_t i=0;i<bytes/4;++i) {
        float v=static_cast<const float*>(g)[i];
        static_cast<float*>(y)[i]=(v/(1+std::exp(-v)))*static_cast<const float*>(u)[i];
    }
    return true;
}
}
namespace f=k2rt::ffn56;
struct Buf {
    size_t b;
    float* p;
    explicit Buf(size_t n):b(n),p(static_cast<float*>(std::aligned_alloc(256,n+256))){
        assert(p);std::memset(p,0x9a,n+256);
    }
    f::Output out()const{return {p,b};}
    ~Buf(){for(size_t i=b;i<b+256;i++)assert(reinterpret_cast<unsigned char*>(p)[i]==0x9a);free(p);}
};
int main(){
    using namespace kunlun;
    using S=f::Status;
    int tests=0;
    for(int pd:{0,1})for(int ff:{5632,6144}){
        CommonQ4Workspace work;
        Kernel kernel;
        CommonQ4Weight g(pd,2048,ff),u(pd,2048,ff),d(pd,ff,2048);
        f::Weights ws{f::borrow(g),f::borrow(u),f::borrow(d)};
        for(int m:{1,3,127,128,129,511,512}){
            auto b=f::sizes(m,ff);
            Buf x(b.io),y(b.io),a(b.temp),v(b.temp),h(b.temp);
            for(size_t i=0;i<b.io/4;i++)x.p[i]=(int(i%991)-411)/512.0f;
            f::Call c{pd,m,1,{x.p,b.io},y.out(),a.out(),v.out(),h.out()};
            auto check=[&](const f::Call& req,S status,const char* trace){
                order.clear();assert(f::run(work,kernel,ws,req)==status && order==trace);
            };
            check(c,S::ok,"GUHD");
            std::vector<unsigned char> gold;
            for(auto dst:{c.gate,c.up,c.h,c.y}){
                auto q=static_cast<unsigned char*>(dst.data);
                gold.insert(gold.end(),q,q+dst.bytes);
                std::memset(q,0xff,dst.bytes);
            }
            c.mode=f::Mode::shared;
            check(c,S::ok,"QGUHD");
            size_t i=0;
            for(auto dst:{c.gate,c.up,c.h,c.y}){
                assert(!std::memcmp(dst.data,gold.data()+i,dst.bytes));i+=dst.bytes;
            }
            auto bad=c;bad.x.bytes--;check(bad,S::range,"");
            bad=c;bad.h.data=a.p+16;check(bad,S::range,"");
            bad=c;bad.gate.data=g.data();check(bad,S::range,"");
            bad=c;bad.pd=1-pd;check(bad,S::weight,"");
            bad=c;bad.generation=0;check(bad,S::descriptor,"");
            bad=c;bad.rows=513;check(bad,S::descriptor,"");
            ws.down.generation++;check(c,S::weight,"");ws.down.generation--;
            setenv("KUNLUN_W8_PP","0",1);check(c,S::policy,"");unsetenv("KUNLUN_W8_PP");
            if(m==3){
                reject=1;check(c,S::prepare,"Q");
                reject=2;check(c,S::gate,"Q");
                reject=3;check(c,S::up,"QG");
                reject=4;check(c,S::glu,"QGU");
                reject=0;
            }
            tests++;
        }
    }
    std::printf("FFN56 synthetic cases=%d, negative=%d (no device arithmetic)\n",tests,tests*8+16);
}
