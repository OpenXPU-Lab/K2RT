// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace qsa46 {
// CPU row-list attention counts each selected occurrence, including a cache
// cell that is present both in a picked block and the explicit tail.
inline unsigned occurrence(unsigned phys,unsigned extent,std::vector<unsigned>& row,unsigned cap) {
    if (!extent || extent>262144 || phys>=extent || row.size()>=cap || cap>128)
        throw std::invalid_argument("QSA selected physical cell or occurrence cap");
    unsigned ordinal=0;
    for (const auto tag:row) ordinal+=tag%extent==phys;
    return ordinal*extent+phys;
}
inline bool cache_cell(int32_t cell,unsigned extent) {
    if (cell==-1 || cell==static_cast<int32_t>(extent)) return false;
    if (cell<0 || static_cast<unsigned>(cell)>=extent)
        throw std::invalid_argument("QSA malformed selector physical cell");
    return true;
}

template<class Id,class Score,class Pool,class Tail>
std::vector<unsigned> ranked(unsigned extent,unsigned cap,unsigned top_count,unsigned pool_count,
                             unsigned pool_width,unsigned tail_width,Id id,Score score,Pool pool,Tail tail) {
    std::vector<int32_t> picks;
    for (unsigned i=0;i<top_count;++i) {
        const int32_t p=id(i);
        if (p>=0 && static_cast<unsigned>(p)<pool_count && score(p)>-std::numeric_limits<float>::infinity())
            picks.push_back(p);
    }
    std::sort(picks.begin(),picks.end());
    if (std::adjacent_find(picks.begin(),picks.end())!=picks.end())
        throw std::invalid_argument("QSA duplicate ranked pool");
    std::vector<unsigned> result;
    const auto keep=[&](int32_t k) {
        if (cache_cell(k,extent)) result.push_back(occurrence(static_cast<unsigned>(k),extent,result,cap));
    };
    for (const auto p:picks) for (unsigned c=0;c<pool_width;++c) keep(pool(c,p));
    for (unsigned c=0;c<tail_width;++c) keep(tail(c));
    return result;
}
}
