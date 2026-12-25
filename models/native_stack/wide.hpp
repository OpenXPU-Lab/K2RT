// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "driver.hpp"

namespace wide_model {
using namespace stack_model;
using stack_model::require;

inline bool supported(U tokens,U m) {
#ifdef K2RT_WIDE_LONG
    if (tokens==768 || tokens==1024) return m==128 || m==129;
#endif
    return (m==64 && tokens==512) || ((m==128 || m==129) && (tokens==m || tokens==512));
}

template<class Lookup,class Head,class Sink,class Observer>
void evaluate(Driver &driver,U tokens,U m,U vocab,Lookup lookup,Head &head,Sink sink,Observer observed) {
    require(driver.position()==0 && supported(tokens,m) && vocab>=2 && vocab<=131072,"wide geometry");
#ifdef K2RT_WIDE_LONG
    require(driver.capacity()==std::max(512u,tokens),"wide capacity");
#endif
    U published=0;
    while(published<tokens){
        const U pos=published,n=std::min(m,tokens-pos);
        const auto x=lookup(pos,n);
        driver.append(pos,n,K2RT_STACK_ALL,x,[&](U at,U rows,const Floats &h){
            require(at==pos && at==published && rows==n && h.size()==B(rows)*width,"wide hidden");
            const auto z=head(h,rows);
            require(z.size()==B(rows)*vocab,"full vocabulary");
            for(float v:z)require(std::isfinite(v),"bad head word");
            sink(h,z);
            published+=rows;
        });
        require(published==driver.position() && published==pos+n,"incomplete wave");
        observed(pos,n,driver.last(),published);
    }
    require(published==tokens,"wide order");
}
#ifdef K2RT_CORPUS
// Lookup, sink and receipt addresses are global in the two archives.
// Position, causal visibility and the live KV cursor restart on each block.
constexpr U extent=512, wave=128, max_blocks=12;
inline U count_blocks(U tokens){
    require(tokens && tokens<=extent*max_blocks && tokens%extent==0,"corpus extent");
    return tokens/extent;
}
template<class Cut,class Lookup,class Head,class Sink,class Observer>
void corpus(Driver &driver,U tokens,U vocab,Cut cut,Lookup lookup,Head &head,Sink sink,Observer observed){
    const U count=count_blocks(tokens);
    require(driver.position()==0,"nonempty initial cursor");
    for(U index=0;index<count;++index){
        const U base=index*extent;
        if(index){
            driver.truncate(0);
            cut();
        }
        evaluate(driver,extent,wave,vocab,
            [&](U at,U n){return lookup(base+at,n);},head,sink,
            [&](U at,U n,const k2rt_stack_io_report_v1 &report,U published){
                observed(base+at,n,report,base+published);
            });
        require(driver.position()==extent,"incomplete block");
    }
}
#endif
} // namespace wide_model
