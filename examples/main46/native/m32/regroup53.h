// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace k53 {
// Permutation maps packed position to original row. Every row keeps its
// original ordered Top8. No data outside this one graph callback is used.
inline std::vector<size_t> permutation(const std::vector<int32_t>& ids) {
    size_t rows=ids.size()/8;
    if (!rows || rows>64 || ids.size()!=rows*8) throw std::invalid_argument("K53 extent");
    std::array<unsigned,256> hits{};
    for (size_t i=0; i<rows; ++i) {
        std::array<bool,256> seen{};
        for (size_t s=0; s<8; ++s) {
            const auto id=uint32_t(ids[i*8+s]);
            if (id>=256 || seen[id]) throw std::invalid_argument("K53 route");
            seen[id]=true;
            ++hits[id];
        }
    }
    std::vector<size_t> order(rows);
    std::iota(order.begin(),order.end(),size_t(0));
    if (rows<=32 || *std::max_element(hits.begin(),hits.end())<32) return order;
    // Keep a contiguous full bucket when it exists. Otherwise take the
    // first 32 occurrences of the most frequent expert (ties by ID).
    for (size_t start=0; start+32<=rows; start+=16) {
      for (size_t id=0; id<hits.size(); ++id) {
        if (hits[id]<32) continue;
        for (size_t j=0; j<32; ++j) {
            auto pos=ids.begin()+8*(start+j);
            if (std::find(pos,pos+8,int32_t(id))==pos+8) break;
            if (j==31) return order;
        }
      }
    }
    const int32_t hot=int32_t(std::max_element(hits.begin(),hits.end())-hits.begin());
    std::vector<size_t> chosen, rest;
    for (auto j:order) {
        auto pos=ids.begin()+8*j;
        if (chosen.size()<32 && std::find(pos,pos+8,hot)!=pos+8) chosen.push_back(j);
        else rest.push_back(j);
    }
    if (chosen.size()!=32) throw std::logic_error("K53 frequency");
    chosen.insert(chosen.end(),rest.begin(),rest.end());
    return chosen;
}
template<class T>
inline void pack(std::vector<T>& v, size_t stride, const std::vector<size_t>& order) {
    if (!stride || stride>2048 || order.empty() || order.size()>64 ||
        v.size()!=order.size()*stride) throw std::invalid_argument("K53 span");
    std::array<bool,64> seen{};
    bool moved=false;
    for (size_t i=0; i<order.size(); ++i) {
        if(order[i]>=order.size() || seen[order[i]]) throw std::logic_error("K53 index");
        seen[order[i]]=true;
        moved|=order[i]!=i;
    }
    if (!moved) return;
    std::vector<T> tmp(v.size());
    for (size_t i=0; i<order.size(); ++i)
        std::copy_n(v.data()+order[i]*stride,stride,tmp.data()+i*stride);
    v.swap(tmp);
}
} // namespace k53
