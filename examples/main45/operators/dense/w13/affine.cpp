// SPDX-License-Identifier: Apache-2.0
#include "affine.h"
#include <cstdint>
#include <cstring>
namespace {
struct Span { const void *data; size_t bytes; };
bool distinct(const Span *a,unsigned count) {
    for (unsigned i=0;i<count;i++) {
        auto p=reinterpret_cast<uintptr_t>(a[i].data);
        if (!p || p>UINTPTR_MAX-a[i].bytes) return false;
        for (unsigned j=0;j<i;j++) {
            auto q=reinterpret_cast<uintptr_t>(a[j].data);
            if (p<q+a[j].bytes && q<p+a[i].bytes) return false;
        }
    }
    return true;
}
}
extern "C" int k2rt43_pack_q8k_w13(void *q,size_t q_bytes,void *aux,size_t aux_bytes,
                                    const void *raw,size_t raw_bytes) {
    const Span spans[]={{q,9216},{aux,320},{raw,2336}};
    if (q_bytes!=9216 || aux_bytes!=320 || raw_bytes!=2336 || !distinct(spans,3)) return -1;
    using Byte=unsigned char;
    const auto *x=static_cast<const Byte *>(raw);
    Byte metadata[320]{};
    for (unsigned b=0;b<8;++b) {
        const Byte *p=x+292*b;
        if ((p[3]&127)==127 && (p[2]&128)) return -1;
        std::memcpy(metadata+b*4,p,4);
        const bool zero=!(p[0]|p[1]|p[2]|(p[3]&127));
        for (unsigned g=0;g<8;++g) {
            int sum=0;
            for (unsigned half=0;half<2;++half) {
                int part=0;
                const unsigned h=2*g+half;
                for (unsigned j=0;j<16;++j) {
                    const int v=p[4+16*h+j];
                    if (v==128 || (zero && v)) return -1;
                    part+=v>127?v-256:v;
                }
                if ((p[260+2*h]+256*p[261+2*h])!=(part&65535)) return -1;
                sum+=part;
            }
            for (unsigned j=0;j<4;++j)
                metadata[32+4*(8*b+g)+j]=Byte(uint32_t(sum)>>(8*j));
        }
    }
    auto *out=static_cast<Byte *>(q);
    std::memset(out,0,9216);
    for (unsigned b=0;b<8;++b)
        for (unsigned g=0;g<8;++g)
            std::memcpy(out+64*(8*b+g),x+292*b+4+32*g,32);
    std::memcpy(aux,metadata,320);
    return 0;
}
extern "C" int k2rt42_pack_affine_w13(unsigned bits,unsigned k,
    void *low,size_t lc,void *header,size_t hc,void *masks,size_t mc,const void *raw,size_t bytes) {
    if ((bits!=4 && bits!=5) || (k!=2048 && k!=4096) || !bytes) return -1;
    const size_t width=bits==4?144:176,blocks=k/256,tile=32*blocks;
    if (bytes%(width*tile)) return -1;
    const size_t count=bytes/width;
    const Span ranges[]={{raw,bytes},{low,count*128},{header,count*16},{masks,count*32}};
    if (lc<count*128 || hc<count*16 || (bits==4?(masks || mc):(mc<count*32)) ||
        !distinct(ranges,bits==4?3:4)) return -1;
    using Byte=unsigned char;
    const auto *src=static_cast<const Byte *>(raw);
    auto *w=static_cast<Byte *>(low);
    auto *h=static_cast<Byte *>(header);
    auto *m=static_cast<Byte *>(masks);
    for (size_t i=0;i<bytes;i+=width)
        if ((src[i+1]&0x7c)==0x7c || (src[i+3]&0x7c)==0x7c) return -1;
    for (size_t first=0;first<count;first+=tile) {
        for (size_t lane=0;lane<32;lane++) for (size_t b=0;b<blocks;b++) {
            const size_t index=first+lane*blocks+b;
            const auto *p=src+index*width;
            std::memcpy(h+index*16,p,16);
            const auto *codes=p+width-128;
            for (size_t g=0;g<8;g++) {
                const size_t panel=(first/32+b)*8+g;
                const unsigned shift=(g&1)*4;
                const auto *pairs=codes+(g/2)*32;
                for (unsigned j=0;j<16;j++) {
                    const unsigned lo=(pairs[2*j]>>shift)&15;
                    const unsigned hi=(pairs[2*j+1]>>shift)&15;
                    w[(panel*16+j)*32+lane]=static_cast<Byte>((lo|(hi<<4))^0x88);
                }
                if (bits==5) for (unsigned j=0;j<4;j++) {
                    unsigned value=0;
                    for (unsigned i=0;i<8;i++) value|=((p[16+j*8+i]>>g)&1U)<<i;
                    m[(panel*4+j)*32+lane]=static_cast<Byte>(value);
                }
            }
        }
    }
    return 0;
}
