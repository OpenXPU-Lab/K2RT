/* SPDX-License-Identifier: Apache-2.0 */
#include "normal.cpp"
#include <cassert>
#include <cstdio>
#include <vector>

int main() {
    unsigned factors=0, coefficients=0;
    for (unsigned h=0;h<65536;++h) {
        auto t=factor_up(h);
        assert((t!=invalid)==((h&32767u)<=0x53ffu));
        if (t!=invalid) {
            assert(!(t&32767u) || ((t&32767u)>=1024 && (t&32767u)<0x7c00));
            assert(factor_down(t)==h);
            ++factors;
        }
        if (factor_down(h)!=invalid) assert(factor_up(factor_down(h))==h);
        if (scale(h,false)!=invalid) {
            assert(scale(scale(h,false),true)==h);
            ++coefficients;
        }
        if (scale(h,true)!=invalid) assert(scale(scale(h,true),false)==h);
    }
    assert(factors==43008 && coefficients==64);
    assert(factor_up(1)==0x0400 && factor_up(0x53ff)==0x7bff);
    assert(scale(0x53e0,false)==0x2be0 && scale(0x3c00,false)==0x1400);
    for (unsigned k : {2048u,4096u}) {
        unsigned n=k==2048 ? 12288 : 2048;
        size_t blocks=n*(k/256);
        std::vector<uint8_t> m(36*blocks);
        m[1]=0x3c;
        m[32*blocks]=1;
        auto orig=m;
        assert(!k2rt46b_meta_to_normal10(k,n,m.data(),m.size()));
        assert(m[1]==0x14 && m[32*blocks+1]==4);
        assert(!k2rt46b_meta_from_normal10(k,n,m.data(),m.size()) && m==orig);
        m.back()=0x54;
        orig=m;
        assert(k2rt46b_meta_to_normal10(k,n,m.data(),m.size())==-1 && m==orig);
        assert(k2rt46b_meta_from_normal10(k,n,m.data(),m.size())==-1 && m==orig);
        assert(k2rt46b_meta_to_normal10(k,n,m.data(),m.size()-1)==-1 && m==orig);
    }
    std::puts("PASS all 65536 FP16 words, 43008 signed factors, 64 coefficients, malformed metadata");
}
