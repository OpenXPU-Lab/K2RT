// SPDX-License-Identifier: Apache-2.0
#include "arena.hpp"
#include <cassert>
#include <initializer_list>
#include <cstdio>

int main(){
    using lease_bounds::covers;
    constexpr auto bank=std::uint64_t{1}<<32;
    constexpr std::uint64_t g=256;
    static_assert(covers(bank+g,8192,8704));
    static_assert(covers(2*bank-8704+g,8192,8704));
    static_assert(!covers(bank,8192,8704)); // leading guard outside
    static_assert(!covers(bank-8192,8192,8704)); // payload ends exactly at boundary
    static_assert(!covers(bank+g,8192,8448));
    static_assert(!covers(bank+g,0,8704));
    static_assert(!covers(bank+g,8193,8960));
    static_assert(!covers(bank+g+1,8192,8704));
    static_assert(!covers(bank+g,8192,8705));
    static_assert(!covers(g,8192,8704));
    static_assert(!covers(UINT64_MAX-8447,8192,8704));
    unsigned cases=0;
    for(std::uint64_t n:{1u,17u,64u}){
        const auto row=n*8192;
        for(std::uint64_t prefix=0;prefix<g;++prefix){
            for(std::uint64_t cap:{33554432u,558292992u,1145241600u}){
                const auto x=2*bank-cap+g;
                const auto original=x-g-prefix;
                assert(covers(x,row,cap));
                assert(!covers(x+g,row,cap));
                assert((original+g-1)/g*g==x-g && original+cap<=2*bank);
                // No later aligned start in the wasted prefix.
                for(auto j=original;j<x-g;++j)assert(j%g);
                ++cases;
            }
        }
    }
    std::printf("PASS arena bounds %u alignments and sizes\n",cases);
}
