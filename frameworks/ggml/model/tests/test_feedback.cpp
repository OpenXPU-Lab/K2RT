// SPDX-License-Identifier: Apache-2.0
#include <cstring>
#include "fake.hpp"
#include "feedback.hpp"

int main(){
    exercise(1,true);
    auto prompt=[](U pos,U m){
        Floats x(m*width);for(U i=0;i<m;++i)x[i*width]=float(1+pos+i);return x;
    };
    U tests=0;
    for(U p:{1u,17u,64u,65u,129u,193u,250u,256u})for(U wanted:{1u,2u,6u,64u}){
        const U limit=std::min(wanted,257-p);
        for(U eos:{0u,1u,limit})for(U diverge:{0u,1u}){
            Run r;auto d=r.start();
            const U n=eos?eos:limit;
            U heads=0,feeds=0,cuts=0;
            auto embed=[&](U id){
                assert(n>1 && id==1+(feeds%(n-1))%3);++feeds;
                return Floats(width,float(id));
            };
            auto head=[&](const Floats &h,U count){
                const U i=heads<2*n?heads%n:heads-2*n+1;
                float sum=float(p*(p+1)/2);for(U j=0;j<i;++j)sum+=1+j%3;
                assert(count==1 && h.front()==sum);
                Floats z(7,-1.f);z[i+1==eos?0:1+i%3]=2.f;
                if(heads==n && diverge)z[5]=3.f; // must not feed 5 afterwards
                ++heads;return z;
            };
            auto event=[&](U st,U at,U m,U pick,const auto &report,U h){
                assert(h==heads && cuts==st && report.delivered && r.p.committed==at+m);
                assert(report.downloaded_bytes==(pick==K2RT_STACK_LAST?row:0));
            };
            auto cut_event=[&](U st,U keep){++cuts;assert(st==cuts && keep==(st==1?0:p));};
            auto out=feedback(d,p,limit,7,{0},prompt,embed,head,event,cut_event);
            assert(out.different==diverge && out.natural.eog==bool(eos) && out.natural.ids.size()==n);
            assert(feeds==3*(n-1) && heads==3*n-1 && cuts==1+U(n>1));
            assert(r.m.calls==out.batches && r.m.ledger.appended_rows==2*p+feeds &&
                   r.p.revision==1+5*out.batches+cuts && r.m.ledger.discarded_rows==p+2*(n-1));
            for(U j=0;j<2*n-1;++j){
                const U idx=j<n?j:j-n+1;
                assert(out.trace[4*j]==idx && out.trace[4*j+1]==p-1+idx &&
                       out.trace[4*j+2]==(idx?out.natural.ids[idx-1]:UINT32_MAX));
            }
            ++tests;
        }
    }
    for(U fault=1;fault<=10;++fault){
        Run r;auto d=r.start();U heads=0;
        auto event=[&](U st,U,U,U,const auto &,U h){
            if(st==0 && h==2)r.m.fault=fault;
        };
        auto head=[&](const Floats &,U){
            ++heads;require(fault!=10 || heads<3,"head after teacher commit");
            return Floats{1.f,0.f};
        };
        reject([&]{feedback(d,17,2,2,{1},prompt,[](U){return Floats(width);},head,event,[](U,U){});});
        const U calls=r.m.calls;
        assert(calls==(fault==6?2u:3u));
        reject([&]{d.append(d.position(),1,1,Floats(width),[](auto...){});});
        assert(r.m.calls==calls);
    }
    std::printf("PASS feedback %u trajectories, 10 terminal failures\n",tests);
}
