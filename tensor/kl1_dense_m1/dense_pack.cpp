// SPDX-License-Identifier: Apache-2.0
#include "dense_pack.h"
#include <cstring>

namespace {
using Byte=unsigned char;
bool apart(const void *dst,size_t size,const void *src,size_t bytes) {
    auto d=reinterpret_cast<uintptr_t>(dst),s=reinterpret_cast<uintptr_t>(src);
    return d && s && d<=UINTPTR_MAX-size && s<=UINTPTR_MAX-bytes && (d+size<=s || s+bytes<=d);
}
unsigned le16(const Byte *p) {return p[0] | (unsigned(p[1])<<8);}
}
extern "C" int k2rt_q5k_pack_n16(void *to,size_t cap,const void *raw,size_t bytes) {
    constexpr size_t block=176,tile=16*8*block;
    if (!bytes || bytes%tile || bytes>cap || !apart(to,bytes,raw,bytes)) return -1;
    auto *dst=static_cast<Byte *>(to);
    const auto *src=static_cast<const Byte *>(raw);
    for (size_t i=0;i<bytes;i+=block)
        if ((le16(src+i)&0x7c00)==0x7c00 || (le16(src+i+2)&0x7c00)==0x7c00) return -1;
    for (size_t i=0;i<bytes;i+=tile) for (unsigned b=0;b<8;b++) for (unsigned c=0;c<16;c++) {
        const Byte *p=src+i+(8*c+b)*block;
        Byte *q=dst+i+(16*b+c)*block;
        std::memcpy(q,p,48);
        for (unsigned j=48;j<block;j++) q[j]=p[j]^0x88;
    }
    return 0;
}
extern "C" int k2rt_q8k_pad320(void *to,size_t cap,const void *raw,size_t bytes) {
    if (bytes!=8*292 || cap<8*320 || !apart(to,8*320,raw,bytes)) return -1;
    auto *dst=static_cast<Byte *>(to);
    const auto *src=static_cast<const Byte *>(raw);
    for (unsigned b=0;b<8;b++) {
        auto *p=src+b*292;
        unsigned mag=le16(p) | ((le16(p+2)&32767)<<16);
        if (mag && (mag<0x33800000 || mag>0x47800000)) return -1;
        for (unsigned g=0;g<16;g++) {
            int sum=0;
            for (unsigned j=0;j<16;j++) {
                int q=p[4+16*g+j];
                if (q==128 || (!mag && q)) return -1;
                sum+=q>127?q-256:q;
            }
            if (static_cast<uint16_t>(sum)!=le16(p+260+g*2)) return -1;
        }
    }
    for (unsigned b=0;b<8;b++) {
        std::memcpy(dst+320*b,src+292*b,292);
        std::memset(dst+320*b+292,0,28);
    }
    return 0;
}

// MAC17 accepts 32 columns per panel and four isolated K16 input rows per K64.
// Emit int8 codes 0..31 and retain both affine terms in original GGUF order.
extern "C" int k2rt_q5k_pack_mac17(void *w,size_t wc,void *meta,size_t mc,const void *src,size_t bytes) {
    constexpr size_t rows=32, tile=rows*1408;
    size_t count=bytes/1408;
    if (!bytes || bytes%tile || count>wc/2048 || count>mc/128 ||
        !apart(w,count*2048,src,bytes) || !apart(meta,count*128,src,bytes) ||
        !apart(w,count*2048,meta,count*128)) return -1;
    const auto *raw=static_cast<const Byte *>(src);
    for (size_t i=0;i<bytes;i+=176)
        if ((le16(raw+i)&0x7c00)==0x7c00 || (le16(raw+i+2)&0x7c00)==0x7c00) return -1;
    auto *codes=static_cast<Byte *>(w);
    for (size_t r=0;r<count;r++) for (unsigned b=0;b<8;b++) {
        const auto *p=raw+(r*8+b)*176;
        std::memcpy(static_cast<Byte *>(meta)+(r*8+b)*16,p,16);
        for (unsigned g=0;g<4;g++) {
            Byte *row=codes+(((r/rows*32+4*b+g)*rows+r%rows)*64);
            for (unsigned i=0;i<32;i++) {
                unsigned v=p[48+32*g+i], hi=p[16+i]>>(2*g);
                row[i]=(v&15)|((hi&1)<<4);
                row[32+i]=(v>>4)|((hi&2)<<3);
            }
        }
    }
    return 0;
}

extern "C" int k2rt_q8k_pack_mac17(void *q,size_t qc,void *pad,size_t pc,const void *src,size_t bytes) {
    if (qc<65536 || pc<2560 || !apart(q,65536,pad,2560) || !apart(q,65536,src,bytes) ||
        k2rt_q8k_pad320(pad,pc,src,bytes)) return -1;
    auto *out=static_cast<Byte *>(q);
    std::memset(out,0,65536);
    for (unsigned panel=0;panel<32;panel++) for (unsigned lane=0;lane<4;lane++) {
        const auto *x=static_cast<const Byte *>(src)+(panel/4)*292+4+(panel%4)*64+lane*16;
        std::memcpy(out+panel*2048+lane*80,x,16);
    }
    return 0;
}
