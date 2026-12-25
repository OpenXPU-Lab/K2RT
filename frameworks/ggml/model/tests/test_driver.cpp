// SPDX-License-Identifier: Apache-2.0
#include "fake.hpp"
#include <functional>
static void full_last_case(U prefix,U chunk,bool dirty){
    Run r;
    r.cfg.max_rows=chunk;
    auto d=r.start();
    U emitted=0,downloaded=0;
    walk(prefix,chunk,256,full_last,dirty,prefix+12,[&](Stage stage,U at,U src,U m,U pick){
        const bool pp=stage==Stage::prefill;
        const bool last=pp && at+m==prefix;
        assert(pick==(pp?(last?K2RT_STACK_ALL:K2RT_STACK_NONE):K2RT_STACK_LAST));
        Floats x(width*m);
        for(U j=0;j<m;++j)x[j*width]=float(src+j+1);
        const std::function<void(U,U,const Floats&)> check_delivery =
          [&](U first,U count,const Floats &h){
            assert(count && count<=chunk && count==(last?m:1u));
            assert(h.size()>=width && h.size()==B(count)*width);
            downloaded+=count;
            deliver_head(full_last,stage,first,count,h,[&](U pos,U n,const Floats &row_data){
                ++emitted;
                assert(n==1 && pos==at+m-1 && row_data.size()==width);
                assert(std::equal(row_data.begin(),row_data.end(),h.begin()+B(count-1)*width));
                if(stage!=Stage::dirty)assert(row_data.front()==float((pos+1)*(pos+2)/2));
            });
        };
        d.append(at,m,pick,x,check_delivery);
        assert(d.last().downloaded_bytes==(pick==K2RT_STACK_NONE?0u:m)*row);
    },[&](U keep){d.truncate(keep);});
    assert(d.position()==prefix+6 && emitted==(dirty?25u:13u));
    assert(downloaded==emitted+(prefix-1)%chunk);
}

int main(){
    static_assert(sizeof(k2rt_stack_io_v1)==200 && sizeof(k2rt_stack_io_report_v1)==368);
    for(U s=0;s<3;s++){exercise(s,false);exercise(s,true);}
    for(U m=1;m<=64;++m)full_last_case(64+m,64,m%2!=0);
    for(U m:{1u,17u,128u,129u})full_last_case(m,m,false);
    const auto no=[](U,U,const Floats&){};
    for(U words:{0u,width-1,width,2*width-1,2*width+1})
        reject([&]{deliver_head(full_last,Stage::prefill,0,2,Floats(words),no);});
    Floats x(width);
    for(U i=1;i<=10;++i){
        Run r;auto d=r.start();r.m.fault=i;
        reject([&]{
            d.append(0,1,0,x,[&](U,U,const Floats&){require(i!=10,"head failed");});
            if(i==6)d.truncate(0);
        });
        if(i==3)assert(d.last().execution.base.progress.committed && !d.last().delivered && r.p.committed==1);
        reject([&]{d.append(r.p.committed,1,0,x,no);});
        assert(r.m.calls==1);
    }
    for(U i=0;i<6;++i){
        Run r;
        reject([&]{auto d=r.start(i==0?2:4);
            if(i==1)++r.p.session;
            if(i==2)++r.p.revision;
            if(i==3)x[0]=65505.f;
            d.append(i==4,1,i==5?3:0,x,no);
        });
        x[0]=0;assert(!r.m.calls);
    }
    float z[3]={10000,10000,-10000};
    auto a=score(z,3,1);assert(a.top==0 && std::abs(a.nll-std::log(2.0))<1e-10);
    reject([&]{score(z,3,3);});
    z[1]=NAN;reject([&]{score(z,3,1);});
    std::puts("PASS Stack1.3 borrowed ABI, 6 trajectories, 68 full-last, 10 terminal faults, 6 pre-submit, scores (host only)");
}
