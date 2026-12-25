// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "driver.hpp"
#include <algorithm>
namespace stack_model {
using Ids=std::vector<U>;
struct Generation {
    Ids ids,trace;
    Floats hidden,scores;
    bool eog=false;
    U batches=0;
};

inline void check_decode(U p,U limit,U vocab,const Ids &end){
    require(p && p<=256 && limit && limit<=64 && limit-1<=256-p &&
            vocab>=2 && vocab<=131072 && !end.empty() && end.size()<=64,"generation bounds");
    for(size_t i=0;i<end.size();++i)
        require(end[i]<vocab && (!i || end[i-1]<end[i]),"ordered EOG");
}

// One planned prompt, one cursor, one continuously held owner. Derived
// tokens are computed from the complete returned row, never from a draft.
template<class Prompt,class Embed,class Head,class Observe>
Generation generate(Driver &d,U p,U limit,U vocab,const Ids &end,
                    Prompt prompt,Embed embed,Head &head,Observe observe){
    check_decode(p,limit,vocab,end);
    require(d.position()==0,"nonempty session");
    Generation out;
    out.ids.reserve(limit);
    out.trace.reserve(4*limit);
    out.hidden.reserve(B(limit)*width);
    out.scores.reserve(B(limit)*vocab);
    auto pass=[&](U m,U mode,const Floats &x,U fed){
        const U at=d.position();
        const auto before=out.ids.size();
        d.append(at,m,mode,x,[&](U first,U count,const Floats &h){
            require(mode==K2RT_STACK_LAST && first==at+m-1 && count==1 &&
                    h.size()==width && before<limit,"last row");
            out.hidden.insert(out.hidden.end(),h.begin(),h.end());
            const Floats row=head(h,count);
            require(row.size()==vocab,"vocabulary");
            U best=0;
            for(U j=0;j<vocab;++j){
                require(std::isfinite(row[j]),"nonfinite score");
                if(row[j]>row[best])best=j;
            }
            out.scores.insert(out.scores.end(),row.begin(),row.end());
            out.trace.insert(out.trace.end(),{U(before),first,fed,best});
            out.ids.push_back(best);
            out.eog=std::binary_search(end.begin(),end.end(),best);
        });
        require(d.position()==at+m && out.ids.size()==before+U(mode==K2RT_STACK_LAST),"decision count");
        observe(at,m,mode,d.last(),U(out.ids.size()));
        ++out.batches;
    };
    while(d.position()<p){
        const U at=d.position(),m=std::min(U(64),p-at);
        pass(m,at+m==p?K2RT_STACK_LAST:K2RT_STACK_NONE,prompt(at,m),UINT32_MAX);
    }
    while(!out.eog && out.ids.size()<limit){
        const U id=out.ids.back();
        pass(1,K2RT_STACK_LAST,embed(id),id);
    }
    require(!out.ids.empty() && d.position()==p+out.ids.size()-1,"consumed rows");
    return out;
}
} // namespace stack_model
