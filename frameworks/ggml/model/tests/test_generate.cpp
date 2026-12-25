// SPDX-License-Identifier: Apache-2.0
#include "fake.hpp"
#include "greedy.hpp"

int main(){
    exercise(1,true); // reuse the original mock and ensure the baseline still works
    auto prompt=[](U pos,U n){
        Floats x(n*width);for(U i=0;i<n;++i)x[i*width]=float(pos+i+1);return x;
    };
    auto noop=[](auto...){};
    unsigned tests=0;
    for(U p:{1u,17u,64u,65u,129u,193u,250u,256u}){
        for(U requested:{1u,2u,6u,64u}){
            const U limit=std::min(requested,257-p);
            for(U eos:{0u,1u,limit}){
                Run r;auto d=r.start();
                U heads=0,feeds=0,seen=0;
                float sum=float(p*(p+1)/2);
                auto head=[&](const Floats &x,U n){
                    assert(n==1 && x[0]==sum);
                    ++heads;
                    Floats logits(7,-1);
                    logits[5]=logits[6]=1;
                    if(heads==eos)logits[0]=2;
                    else if(heads%2==0)logits[2]=3;
                    return logits;
                };
                auto embed=[&](U id){
                    ++feeds;
                    assert(id==(feeds%2?5u:2u));
                    sum+=float(id);
                    return Floats(width,float(id));
                };
                auto observe=[&](U at,U m,U mode,const auto &report,U emitted){
                    ++seen;
                    assert(r.p.committed==at+m && r.p.revision==1+seen*5 && emitted==heads);
                    assert(report.delivered && report.uploaded_bytes==8192*m);
                    assert(report.downloaded_bytes==(at+m<p?0:8192));
                    assert(mode==U(at+m<p?K2RT_STACK_NONE:K2RT_STACK_LAST));
                };
                auto out=generate(d,p,limit,7,{0,6},prompt,embed,head,observe);
                assert(heads==(eos?eos:limit) && feeds+1==heads && d.position()==p+feeds);
                assert(out.ids.size()==heads && out.eog==bool(eos) && r.m.calls==seen);
                assert(out.hidden.size()==heads*width && out.scores.size()==heads*7);
                assert(out.trace.size()==4*heads);
                for(U i=0;i<heads;++i){
                    assert(out.trace[4*i]==i && out.trace[4*i+1]==p+i-1);
                    assert(out.trace[4*i+2]==(i?out.ids[i-1]:UINT32_MAX));
                    assert(out.trace[4*i+3]==out.ids[i]);
                }
                assert(out.batches==(p+63)/64+feeds && seen==out.batches);
                ++tests;
            }
        }
    }
    for(U i=0;i<12;++i){
        Run r;auto d=r.start();
        auto embed=[](U){return Floats(width,1.f);};
        auto head=[&](const Floats &,U){
            require(i!=10,"CPU postcommit failure");
            return Floats(i==11?2:7,i==9?NAN:1.f);
        };
        Ids end{2,4};
        if(i==0)end.clear();
        if(i==1)end={2,2};
        if(i==2)end={4,2};
        if(i==3)end={7};
        if(i==8)r.m.fault=3;
        reject([&]{generate(d,i==4?0:i==5?256:1,i==6?0:i==7?65:2,7,end,prompt,embed,head,noop);});
        if(i>=8){
            assert(r.p.committed==1 && r.m.calls==1);
            reject([&]{d.append(1,1,1,Floats(width),noop);});
            assert(r.m.calls==1);
        }else assert(!r.m.calls);
    }
    std::printf("PASS synthetic generation %u trajectories 12 rejections\n",tests);
}
