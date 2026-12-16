/* SPDX-License-Identifier: Apache-2.0 */
#include "affine.h"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {
using Byte=unsigned char;
unsigned binary16(unsigned v) {
    if (!v) return 0;
    unsigned exponent=0;
    for (unsigned t=v; t>1; t>>=1) ++exponent;
    return ((15+exponent)<<10) | ((v<<(10-exponent))&1023);
}
void put(Byte *p,unsigned h) {
    p[0]=h;
    p[1]=h>>8;
}
bool distinct(const void *x,size_t xn,const void *y,size_t yn) {
    const auto a=reinterpret_cast<uintptr_t>(x), b=reinterpret_cast<uintptr_t>(y);
    return x && y && xn<=UINTPTR_MAX-a && yn<=UINTPTR_MAX-b && (a<b ? b-a>=xn : a-b>=yn);
}
}

extern "C" int gdn46_pack_q4_ew(unsigned k,unsigned n,const void *raw,size_t rn,
                                void *low,size_t ln,void *meta,size_t mn) try {
    if (!((k==2048&&n==12288)||(k==4096&&n==2048))) return -1;
    const unsigned blocks=k/256,groups=k/32;
    const size_t group=n*groups*2, factor=n*blocks*2, block_count=static_cast<size_t>(n)*blocks;
    if (rn!=block_count*144 || ln!=block_count*128 || mn!=2*(group+factor) ||
        !distinct(raw,rn,low,ln) || !distinct(raw,rn,meta,mn) || !distinct(low,ln,meta,mn)) return -1;
    std::vector<Byte> header(block_count*16);
    if (k2rt42_pack_affine_w13(4,k,low,ln,header.data(),header.size(),nullptr,0,raw,rn)) return -1;
    auto *plane=static_cast<Byte *>(meta);
    for (unsigned row=0;row<n;++row) {
        const unsigned tile=row/32,lane=row%32;
        for (unsigned block=0;block<blocks;++block) {
            const auto *p=header.data()+(size_t(row)*blocks+block)*16;
            const size_t d=((tile*blocks+block)*32+lane)*2;
            put(plane+2*group+d,p[0] | (unsigned(p[1])<<8));
            put(plane+2*group+factor+d,p[2] | (unsigned(p[3])<<8));
            for (unsigned g=0;g<8;++g) {
                const unsigned j=g&3;
                const unsigned sc=g<4 ? p[4+j]&63U : (p[12+j]&15U) | ((p[4+j]>>6)<<4);
                const unsigned mn=g<4 ? p[8+j]&63U : (p[12+j]>>4) | ((p[8+j]>>6)<<4);
                const auto index=((tile*groups+block*8+g)*32+lane)*2;
                put(plane+index,binary16(sc));
                put(plane+group+index,binary16(mn));
            }
        }
    }
    return 0;
} catch (...) {
    return -1;
}
