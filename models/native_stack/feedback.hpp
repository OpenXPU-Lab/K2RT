// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "greedy.hpp"
namespace stack_model {
// Teacher and replay always consume the actual natural choices. Replayed
// decisions remain diagnostic and never redirect the next input.
struct Feedback {
    Generation natural;
    Floats hidden,scores;
    Ids trace;
    U different=0,batches=0;
};

template<class Prompt,class Embed,class Project,class Append,class Cut>
Feedback feedback(Driver &d,U p,U limit,U vocab,const Ids &end,
                  Prompt prompt,Embed embed,Project &head,Append appended,Cut truncated){
    Feedback f;
    f.natural=generate(d,p,limit,vocab,end,prompt,embed,head,
       [&](U at,U m,U pick,const k2rt_stack_io_report_v1 &r,U returned){
           appended(0u,at,m,pick,r,returned);
       });
    const auto &g=f.natural;
    const U count=U(g.ids.size());
    f.batches=g.batches;
    f.hidden.reserve(B(2*count-1)*width);
    f.scores.reserve(B(2*count-1)*vocab);
    f.trace.reserve(4*(2*count-1));
    auto pass=[&](U stage,U m,U pick,U fed,const Floats &x){
        const U at=d.position();
        d.append(at,m,pick,x,[&](U first,U rows,const Floats &h){
            require(rows==1 && first+1>=p && first+1==at+m && pick==K2RT_STACK_LAST,"teacher row");
            const U i=first+1-p;
            require(i<count && fed==(i?g.ids[i-1]:UINT32_MAX),"teacher history");
            const auto z=head(h,1);
            require(z.size()==vocab,"teacher score extent");
            U top=0;
            for(U j=0;j<vocab;++j){
                require(std::isfinite(z[j]),"teacher nonfinite");
                if(z[j]>z[top])top=j;
            }
            const bool changed=std::memcmp(h.data(),g.hidden.data()+B(i)*width,width*sizeof(float))!=0 ||
                std::memcmp(z.data(),g.scores.data()+B(i)*vocab,vocab*sizeof(float))!=0;
            f.different+=U(changed);
            f.trace.insert(f.trace.end(),{i,first,fed,top});
            f.hidden.insert(f.hidden.end(),h.begin(),h.end());
            f.scores.insert(f.scores.end(),z.begin(),z.end());
        });
        ++f.batches;
        appended(stage,at,m,pick,d.last(),count+U(f.trace.size()/4));
    };
    for(U stage=1;stage<=2;++stage){
        if(stage==2 && count==1)break;
        const U keep=stage==1?0:p;
        d.truncate(keep);
        truncated(stage,d.position());
        if(stage==1){
            while(d.position()<p){
                const U at=d.position(),m=std::min(U(64),p-at);
                pass(stage,m,at+m==p?K2RT_STACK_LAST:K2RT_STACK_NONE,UINT32_MAX,prompt(at,m));
            }
        }
        for(U i=1;i<count;++i){
            const U id=g.ids[i-1];
            pass(stage,1,K2RT_STACK_LAST,id,embed(id));
        }
        require(d.position()==p+count-1,"teacher occupancy");
    }
    require(f.batches==2*((p+63)/64)+3*(count-1) && f.trace.size()==4*(2*count-1) &&
            f.hidden.size()==B(2*count-1)*width && f.scores.size()==B(2*count-1)*vocab,
            "teacher output extent");
    return f;
}
} // namespace stack_model
