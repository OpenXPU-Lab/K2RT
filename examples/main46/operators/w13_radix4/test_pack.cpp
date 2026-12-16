/* SPDX-License-Identifier: Apache-2.0 */
#include "pack.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

int main() {
    for (uint32_t k : {2048u,4096u}) {
        const uint32_t n = k == 2048 ? 12288u : 2048u;
        const size_t blocks = k/256;
        std::vector<uint8_t> raw(n*blocks*176), result(raw.size()), w(n*k), meta(n*blocks*36);
        uint32_t rng = 928;
        for (auto &v : raw) {
            rng = 1664525u*rng+1013904223u;
            v = rng >> 24;
        }
        for (size_t i=0;i<raw.size();i+=176) {
            raw[i+1] &= 0xbf;
            raw[i+3] &= 0xbf;
        }
        auto pack = [&] {
            return k2rt46b_pack_q5k_radix4(k,n,raw.data(),raw.size(),w.data(),w.size(),meta.data(),meta.size());
        };
        auto unpack = [&] {
            return k2rt46b_unpack_q5k_radix4(k,n,w.data(),w.size(),meta.data(),meta.size(),result.data(),result.size());
        };
        if (pack() || unpack() || result!=raw) return 1;
        for (size_t row=0;row<n;++row) {
            for (size_t column=0;column<k;++column) {
                const auto *block = &raw[(row*blocks+column/256)*176];
                const size_t g=column/32%8, c=column%32;
                const unsigned q=((block[48+g/2*32+c]>>((g%2)*4))&15u) |
                                 (((block[16+c]>>g)&1u)<<4);
                const size_t j=((row/32*k+column/2)*32+row%32);
                const unsigned shift=(c%2)*4;
                if (((w[j]>>shift)&15u)!=q/4 || ((w[j+k*16]>>shift)&15u)!=q%4) return 2;
            }
        }
        std::fill(result.begin(),result.end(),0xa5);
        w.back() |= 0x40u;
        if (unpack()!=-1 || !std::all_of(result.begin(),result.end(),[](uint8_t v){return v==0xa5;})) return 3;
        if (pack()) return 4;
        meta[0]=0;
        meta[1]=0x7c;
        if (unpack()!=-1) return 5;
        if (k2rt46b_pack_q5k_radix4(k,n,raw.data(),raw.size(),w.data(),w.size(),w.data(),meta.size())!=-1) return 6;
        std::printf("K%u N%u signed digits, round trip and malformed cases OK\n",k,n);
    }
}
