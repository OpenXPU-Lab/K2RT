// SPDX-License-Identifier: Apache-2.0
// Private ABI of the synthetic host test only. Never register as a device provider.
#include "stripe.hpp"
#include <vector>

namespace {
using namespace iq5;
template<unsigned B,unsigned M>
int matrix(bool prepacked,Span raw,Span grid,Span q,unsigned k,unsigned n,byte* out) {
    using Op=Stripe32<B,M>;
    const unsigned depth=k/256;
    const std::size_t extent=std::size_t(depth)*32*B;
    if (!raw.data || raw.size!=extent*(n/32) || q.size!=292*M*depth) return 1;
    typename Op::Scratch s;
    typename Op::Output tile;
    std::vector<byte> packed(prepacked ? 0 : extent);
    for (unsigned start=0;start<n;start+=32) {
        const byte* stripe=raw.data+(start/32)*extent;
        if (!prepacked) {
            for (unsigned lane=0;lane<32;++lane)
                for (unsigned col=0;col<depth;++col)
                    std::memcpy(packed.data()+B*(32*col+lane),
                        raw.data+(std::size_t(start+lane)*depth+col)*B,B);
            stripe=packed.data();
        }
        if (!Op::run({stripe,extent},grid,q,s,tile)) return 2;
        for (unsigned j=0;j<32;++j)
            for (unsigned r=0;r<M;++r)
                std::memcpy(out+4*(r*n+start+j),&tile[j][r],4);
    }
    return 0;
}
template<unsigned B>
int width(bool prepacked,unsigned m,Span raw,Span grid,Span q,unsigned k,unsigned n,byte* out) {
    switch (m) {
#define IQ5_WIDTH(W) case W: return matrix<B,W>(prepacked,raw,grid,q,k,n,out)
        IQ5_WIDTH(1); IQ5_WIDTH(4); IQ5_WIDTH(8); IQ5_WIDTH(16); IQ5_WIDTH(32);
#undef IQ5_WIDTH
        default: return 1;
    }
}
}
extern "C" int iq5_host_v2(unsigned prepacked,unsigned b,unsigned m,unsigned k,unsigned n,
                       const byte* raw,std::size_t rw,const byte* grid,std::size_t gw,
                       const byte* q,std::size_t qw,byte* out,std::size_t ow) noexcept try {
    if (prepacked>1 || !k || k%256 || k>262144 || !n || n%32 || n>65536 || !m || m>32 ||
        !out || ow!=4*m*n) return 1;
    std::vector<byte> tmp(ow);
    int rc=1;
    switch (b) {
#define IQ5_FMT(B) case B: rc=width<B>(prepacked,m,{raw,rw},{grid,gw},{q,qw},k,n,tmp.data()); break
        IQ5_FMT(82); IQ5_FMT(98); IQ5_FMT(110);
#undef IQ5_FMT
        default: return 1;
    }
    if (!rc) std::memcpy(out,tmp.data(),ow);
    return rc;
} catch (...) { return 3; }
