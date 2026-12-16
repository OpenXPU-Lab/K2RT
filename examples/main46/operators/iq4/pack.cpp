/* SPDX-License-Identifier: Apache-2.0 */
#include "pack.h"
#include <array>
#include <cmath>
#include <cstring>

namespace {
using Byte=uint8_t;
constexpr std::array<int8_t,16> codes{-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
constexpr auto make_reverse() {
    std::array<uint8_t,256> table{};
    for (auto &code:table) code=255;
    for (unsigned i=0; i<codes.size(); ++i) table[static_cast<uint8_t>(codes[i])]=i;
    return table;
}
constexpr auto reverse=make_reverse();

bool apart(const void *p,size_t a,const void *q,size_t b) {
    const auto l=reinterpret_cast<uintptr_t>(p),r=reinterpret_cast<uintptr_t>(q);
    return l<=r ? r-l>=a : l-r>=b;
}
unsigned load16(const Byte *p) { return p[0] | (unsigned(p[1])<<8); }
unsigned load32(const Byte *p) { return load16(p) | (load16(p+2)<<16); }
void store32(Byte *p,unsigned v) {
    for (unsigned i=0; i<4; ++i) p[i]=v>>(i*8);
}
unsigned widen(unsigned half) {
    const unsigned sign=(half&0x8000U)<<16, exponent=(half>>10)&31, fraction=half&1023;
    if (exponent) return sign | ((exponent+112)<<23) | (fraction<<13);
    if (!fraction) return sign;
    unsigned frac=fraction, exp=113;
    while (!(frac&1024)) { frac<<=1; --exp; }
    return sign | (exp<<23) | ((frac&1023)<<13);
}
bool narrow(unsigned word,unsigned &half) {
    const unsigned sign=(word>>16)&0x8000, exp=(word>>23)&255, frac=word&0x7fffff;
    if (!(word&0x7fffffff)) { half=sign; return true; }
    if (exp<103 || exp>142) return false;
    if (exp>=113) half=sign | ((exp-112)<<10) | (frac>>13);
    else half=sign | ((0x800000|frac)>>(126-exp));
    return widen(half)==word;
}
struct Slot {
    size_t weight,scale,factor;
    Slot(unsigned k,unsigned row,unsigned block,unsigned group) {
        const size_t tile=row/32, lane=row%32, groups=k/32, blocks=k/256;
        const auto g=tile*groups+block*8+group;
        weight=g*1024+lane;
        scale=g*32+lane;
        factor=((tile*blocks+block)*32+lane)*4;
    }
};
}

extern "C" int iq46_iq4_requirements(uint32_t k,uint32_t n,iq46_iq4_layout *layout) {
    if (!layout || !((k==2048&&n==12288)||(k==4096&&n==2048))) return -1;
    const size_t weights=size_t(k)*n, scales=weights/32, factors=weights/256*4;
    *layout={weights/256*136,weights+scales+factors,0,weights,weights+scales,weights,scales,factors};
    return 0;
}

extern "C" int iq46_iq4_pack(uint32_t k,uint32_t n,const void *raw,size_t raw_bytes,
                              void *packed,size_t packed_bytes) {
    iq46_iq4_layout l{};
    if (iq46_iq4_requirements(k,n,&l) || !raw || !packed || raw_bytes!=l.raw_bytes ||
        packed_bytes!=l.packed_bytes || !apart(raw,raw_bytes,packed,packed_bytes)) return -1;
    const auto *source=static_cast<const Byte *>(raw);
    auto *dst=static_cast<Byte *>(packed);
    for (size_t i=0; i<raw_bytes; i+=136)
        if ((load16(source+i)&0x7fff)>=0x7c00) return -2;
    const unsigned blocks=k/256;
    for (unsigned row=0; row<n; ++row) for (unsigned b=0; b<blocks; ++b) {
        const auto *x=source+(size_t(row)*blocks+b)*136;
        const unsigned hi=load16(x+2);
        store32(dst+l.factor_offset+Slot(k,row,b,0).factor,widen(load16(x)));
        for (unsigned g=0; g<8; ++g) {
            const Slot i(k,row,b,g);
            const int scale=int(((x[4+g/2]>>(4*(g%2)))&15)|(((hi>>(2*g))&3)<<4))-32;
            dst[l.scale_offset+i.scale]=static_cast<Byte>(scale);
            for (unsigned j=0; j<16; ++j) {
                const unsigned pairs=x[8+g*16+j];
                dst[i.weight+j*32]=static_cast<Byte>(codes[pairs&15]);
                dst[i.weight+(j+16)*32]=static_cast<Byte>(codes[pairs>>4]);
            }
        }
    }
    return 0;
}

extern "C" int iq46_iq4_restore(uint32_t k,uint32_t n,const void *packed,size_t packed_bytes,
                                 void *raw,size_t raw_bytes) {
    iq46_iq4_layout l{};
    if (iq46_iq4_requirements(k,n,&l) || !raw || !packed || raw_bytes!=l.raw_bytes ||
        packed_bytes!=l.packed_bytes || !apart(raw,raw_bytes,packed,packed_bytes)) return -1;
    const auto *src=static_cast<const Byte *>(packed);
    auto *dst=static_cast<Byte *>(raw);
    for (size_t i=0; i<l.weight_bytes; ++i) if (reverse[src[i]]==255) return -2;
    for (size_t i=l.scale_offset; i<l.factor_offset; ++i)
        if (src[i]>31 && src[i]<224) return -2;
    unsigned half=0;
    for (size_t i=l.factor_offset; i<packed_bytes; i+=4)
        if (!narrow(load32(src+i),half)) return -2;
    const unsigned blocks=k/256;
    for (unsigned row=0; row<n; ++row) for (unsigned b=0; b<blocks; ++b) {
        auto *x=dst+(size_t(row)*blocks+b)*136;
        std::memset(x,0,8);
        const Slot base(k,row,b,0);
        narrow(load32(src+l.factor_offset+base.factor),half);
        x[0]=half;
        x[1]=half>>8;
        for (unsigned g=0; g<8; ++g) {
            const Slot i(k,row,b,g);
            const unsigned scale=(unsigned(src[l.scale_offset+i.scale])+32)&255;
            x[2+g/4]|=(scale>>4)<<(2*(g%4));
            x[4+g/2]|=(scale&15)<<(4*(g%2));
            for (unsigned j=0; j<16; ++j)
                x[8+g*16+j]=reverse[src[i.weight+j*32]] | (reverse[src[i.weight+(j+16)*32]]<<4);
        }
    }
    return 0;
}
