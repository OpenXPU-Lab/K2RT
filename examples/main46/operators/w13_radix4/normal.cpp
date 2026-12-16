/* SPDX-License-Identifier: Apache-2.0 */
#include "normal.h"

namespace {
constexpr unsigned invalid = 65536, delta = 10u << 10;

constexpr unsigned factor_up(unsigned h) {
    unsigned a = h & 32767u;
    if (a > 0x53ffu) return invalid;
    if (!a) return h;
    if (a >= 1024u) return h + delta;
    unsigned e = 11;
    while (a < 1024u) { a <<= 1; --e; }
    return (h & 32768u) | (e << 10) | (a & 1023u);
}

constexpr unsigned factor_down(unsigned h) {
    const unsigned a = h & 32767u, e = a >> 10;
    if (!a) return h;
    if (!e || e == 31) return invalid;
    if (e > 10) return h - delta;
    const unsigned orig = (h & 32768u) | ((1024u + (a & 1023u)) >> (11-e));
    return factor_up(orig) == h ? orig : invalid;
}

constexpr unsigned scale(unsigned h, bool inverse) {
    if (!h) return 0;
    if (inverse && (h < 0x1400u || h > 0x2be0u)) return invalid;
    const unsigned raw = inverse ? h + delta : h;
    if (raw < 0x3c00u || raw > 0x53e0u) return invalid;
    const unsigned step = 1u << (25u - (raw >> 10));
    if (raw & (step-1)) return invalid;
    return inverse ? raw : raw - delta;
}

int transform(uint32_t k, uint32_t n, void *meta, size_t bytes, bool inverse) {
    if (!meta || !((k==2048 && n==12288) || (k==4096 && n==2048))) return -1;
    const size_t blocks = n * (k/256u);
    if (bytes!=36*blocks || reinterpret_cast<uintptr_t>(meta)>UINTPTR_MAX-bytes) return -1;
    auto *p = static_cast<uint8_t *>(meta);
    for (unsigned write=0;write<2;++write) {
        for (size_t i=0;i<bytes;i+=2) {
            const unsigned h = p[i] | (p[i+1]<<8);
            const unsigned v = i<32*blocks ? scale(h,inverse)
                             : inverse ? factor_down(h) : factor_up(h);
            if (v==invalid) return -1;
            if (write) {
                p[i]=static_cast<uint8_t>(v);
                p[i+1]=static_cast<uint8_t>(v>>8);
            }
        }
    }
    return 0;
}
}
extern "C" int k2rt46b_meta_to_normal10(uint32_t k,uint32_t n,void *m,size_t nbytes) {
    return transform(k,n,m,nbytes,false);
}
extern "C" int k2rt46b_meta_from_normal10(uint32_t k,uint32_t n,void *m,size_t nbytes) {
    return transform(k,n,m,nbytes,true);
}
