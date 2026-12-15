// SPDX-License-Identifier: Apache-2.0
#include "wsd43.h"
#include <algorithm>
#include <cassert>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>
#ifdef NDEBUG
#error tests require assertions
#endif
using namespace main41;
using namespace main41::wsd43;
using Byte=std::uint8_t;
using Bytes=std::vector<Byte>;
static Bytes get(const char* name,std::size_t n) {
    Bytes buf(n);
    std::ifstream f(name,std::ios::binary);
    assert(f.read(reinterpret_cast<char*>(buf.data()),n) && f.peek()==EOF);
    return buf;
}
static unsigned u(const Byte* p){return p[0]+256u*p[1];}
static void put(Byte* p,unsigned x){p[0]=Byte(x);p[1]=Byte(x>>8);}
static void limits() {
    auto ref=get("scales",43008*4), s=get("odd",32), grid=get("grid",2048);
    Bytes x(raw_bytes+2),y(down_bytes+2,0xd3);
    auto* a=x.data()+1;auto* out=y.data()+1;
    // Down: 2 K256 blocks per row. Include every D and every signed grid entry.
    for(unsigned first=0;first<43008;first+=4096){
        for(unsigned i=0;i<4096;++i){
            auto* p=a+110*i;
            put(p,u(ref.data()+4*((first+i)%43008)));
            for(unsigned j=0;j<64;++j) {
                unsigned code=(64*i+j)%8192;
                p[2+j]=Byte(code);
                if ((j%8)==0) p[66+j/8]=0;
                p[66+j/8]|=Byte(((code>>8)&1)<<(j%8));
                if ((j%2)==0) p[74+j/2]=0;
                p[74+j/2]|=Byte((code>>9)<<(4*(j%2)));
            }
            for(unsigned g=0;g<4;++g) p[106+g]=Byte(((i+2*g)%16)+16*((i+2*g+1)%16));
        }
        assert(pack43_down(a,out));
        for(unsigned i=0;i<4096;++i) {
            unsigned lane=(i/2)%32,tile=(i/64)*2+i%2;
            assert(u(out+down_w+down_s+64*tile+2*lane)==u(ref.data()+4*((first+i)%43008)+2));
            if(first)continue;
            for(unsigned j=0;j<64;++j) {
                unsigned code=(64*i+j)%8192;
                unsigned group=8*tile+j/8;
                assert(u(out+down_w+64*group+2*lane)==u(s.data()+2*((i+j/8)%16)));
                for(unsigned v=0;v<4;++v) {
                    int odd=grid[4*(code%512)+v];
                    if((code>>(9+v))&1)odd=-odd;
                    unsigned offset=group*512+(2*(j%8)+v/2)*32+lane;
                    int t=(out[offset]>>(4*(v%2)))&15;
                    if(t>=8)t-=16;
                    assert(odd==2*t+1);
                }
            }
        }
        assert(y.front()==0xd3 && y.back()==0xd3);
    }
    std::cout<<"43008 valid D, 16 S, 8192 signed grid entries PASS\n";
}
static void reject() {
    Bytes src(raw_bytes),other(raw_bytes),dst(gu_bytes,0x9b),alias(gu_bytes+raw_bytes);
    const auto before=dst;
    auto* a=src.data();auto* b=other.data();auto* o=dst.data();
    assert(!pack43_gu(nullptr,b,o)&&!pack43_gu(a,nullptr,o)&&!pack43_down(a,nullptr));
    assert(!gate_up({a,raw_bytes},{b,raw_bytes-1},{o,gu_bytes}));
    assert(!gate_up({a,raw_bytes+1},{b,raw_bytes},{o,gu_bytes}));
    assert(!down({a,raw_bytes},{o,down_bytes-1}));
    assert(!down({a,raw_bytes},{o,down_bytes+1}));
    assert(!pack43_gu(a,alias.data()+gu_bytes-1,alias.data()));
    assert(!pack43_gu(alias.data(),b,alias.data()+raw_bytes-1));
    assert(!pack43_down(alias.data(),alias.data()));
    assert(!pack43_down(alias.data()+down_bytes-1,alias.data()));
    unsigned invalid=0;
    for(unsigned word=0;word<65536;++word)if((word&0x7fff)>0x53ff){
        put(b,word);assert(!pack43_down(b,o));++invalid;
    }
    assert(invalid==22528);
    put(b,0);put(b+raw_bytes-110,0x5400);
    assert(!pack43_gu(a,b,o)&&!pack43_gu(b,a,o)&&!pack43_down(b,o));
    assert(before==dst);
    assert(pack43_down(alias.data(),alias.data()+raw_bytes));
    assert(pack43_down(alias.data()+down_bytes,alias.data()));
    std::cout<<"22528 invalid D, bounds, alias, late rejection, untouched output PASS\n";
}
int main() {
    limits();
    reject();
    Bytes g(raw_bytes), u(raw_bytes), pair(gu_bytes);
    for (size_t i=0; i<raw_bytes; i+=110) {
        g[i]=1;
        u[i]=2;
        for (int j=74; j<106; ++j) u[i+j]=255;
    }
    assert(pack43_gu(g.data(),u.data(),pair.data()));
    for(size_t i=0;i<down_w;++i) assert((pair[i]^pair[i+down_w])==255);
    assert(!std::memcmp(pair.data()+gu_w, pair.data()+gu_w+down_s, down_s));
    assert(std::memcmp(pair.data()+gu_w+gu_s,pair.data()+gu_w+gu_s+down_d,down_d));
}
