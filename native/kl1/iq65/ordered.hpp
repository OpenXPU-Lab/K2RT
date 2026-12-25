// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../iq58/iq_route.hpp"
#include "../iq63/consume.hpp"
#include <stdexcept>

namespace k2rt::iq65 {
using iq_route::Batch;
using iq_route::Block;
using Blocks=std::vector<Block>;
inline void require(bool ok){
    if(!ok)throw std::runtime_error("IQ65 callback conflict");
}

// Run inside one original owner invocation. Pinned immutable request;
// the existing parent's one Use cell covers the entire ordered vector.
// No calls to CPU or independent queues. Null records are handled upstream.
template<class Current,class Probe,class Run>
int ordered(const Batch& b,const Blocks& blocks,float* dst,iq63::Use& use,
            Current current,Probe probe,Run run) try {
    using iq63::Phase;
    require(use.at(Phase::ready) && current());
    require(b.rows>=4 && b.rows<=64 && b.id_count==8*b.rows &&
            b.coeff_count==b.id_count && b.x_count==2048*b.rows &&
            !blocks.empty() && blocks.size()<=b.rows/4);
    std::vector<std::pair<std::uintptr_t,std::uintptr_t>> spans;
    auto span=[&](const void* p,std::size_t n){
        auto a=reinterpret_cast<std::uintptr_t>(p);
        require(a && a%4==0 && a<=UINTPTR_MAX-n);
        for(auto v:spans)require(a+n<=v.first || a>=v.second);
        spans.emplace_back(a,a+n);
    };
    span(b.ids,32*b.rows);span(b.coeff,32*b.rows);
    span(b.x,8192*b.rows);span(dst,8192*b.rows);
    // The Registry checks uniqueness across block boundaries. Keep that
    // invariant even if an independent caller supplies a stale plan.
    for(unsigned i=0;i<b.rows;++i)
        for(unsigned j=0;j<i;++j)
            if(!std::memcmp(b.x+2048*i,b.x+2048*j,8192))return 1;
    std::vector<float> tmp(b.x_count);
    unsigned row=0;
    for(const auto& z:blocks){
        require(z.row==row && z.m>=4 && z.m<=32 && z.m<=b.rows-row &&
                z.wide && z.launches(true)<2048);
        row+=z.m;
    }
    require(row==b.rows);
    auto piece=[&](const Block& z){
        return Batch{b.layer,z.m,b.generation,b.ids+8*z.row,b.coeff+8*z.row,
                     b.x+2048*z.row,8*z.m,8*z.m,2048*z.m};
    };
    for(std::size_t i=0;i<blocks.size();++i){
        require(use.at(Phase::ready) && current());
        const auto& z=blocks[i];
        if(!probe(i,piece(z),tmp.data()+2048*z.row)){
            require(use.at(Phase::ready) && current());
            return 1;
        }
    }
    require(current() && use.claim());
    for(std::size_t i=0;i<blocks.size();++i){
        const auto& z=blocks[i];
        require(use.at(Phase::claimed) && current() &&
                run(i,piece(z),tmp.data()+2048*z.row));
    }
    require(current() && use.retire());
    std::memcpy(dst,tmp.data(),8192*b.rows);
    return 0;
} catch(...){
    use.stop();
    throw std::runtime_error("terminal IQ65 callback failure");
}
} // namespace k2rt::iq65
