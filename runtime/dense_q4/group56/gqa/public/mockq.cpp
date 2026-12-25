// SPDX-License-Identifier: Apache-2.0
#define main prior_main
#include "mock.cpp"
#undef main
#include "qkv56.hpp"
namespace q=k2rt::qkv56;
int main(){
    using namespace kunlun;
    using S=q::Status;
    for(int pd:{0,1}) {
        CommonQ4Workspace w;
        CommonQ4Weight qw(pd,2048,2048),kw(pd,2048,256),vw(pd,2048,256);
        q::Weights weights{f::borrow(qw),f::borrow(kw),f::borrow(vw)};
        for(int m:{1,3,127,128,129,511,512}){
            auto b=q::sizes(m);
            Buf x(b.xq),a(b.xq),k(b.kv),v(b.kv);
            q::Call c{pd,m,2,{x.p,b.xq},a.out(),k.out(),v.out()};
            for(size_t i=0;i<b.xq/4;++i)x.p[i]=float(i%97)/128;
            auto test=[&](q::Call call,S result,const std::string& seq){
                order.clear(); assert(q::run(w,weights,call)==result && order==seq);
            };
            test(c,S::ok,"GUD");
            std::vector<float> ac(a.p,a.p+b.xq/4),kc(k.p,k.p+b.kv/4),vc(v.p,v.p+b.kv/4);
            c.mode=f::Mode::shared;
            std::memset(a.p,255,a.b);std::memset(k.p,255,k.b);std::memset(v.p,255,v.b);
            test(c,S::ok,"QGUD");
            assert(!std::memcmp(ac.data(),a.p,a.b) && !std::memcmp(kc.data(),k.p,k.b) && !std::memcmp(vc.data(),v.p,v.b));
            auto bad=c;bad.v=k.out();test(bad,S::range,"");
            bad=c;bad.k.bytes--;test(bad,S::range,"");
            bad=c;bad.q.data=x.p;test(bad,S::range,"");
            bad=c;bad.pd=1-pd;test(bad,S::weight,"");
            weights.v.generation++;test(c,S::weight,"");weights.v.generation--;
            if(m==1){
                reject=1;test(c,S::prepare,"Q");
                reject=2;test(c,S::query,"Q");
                reject=3;test(c,S::key,"QG");
                reject=4;test(c,S::value,"QGU");
                reject=0;
            }
        }
    }
    std::puts("QKV56 synthetic cases=14 negative=78; markers only");
}
