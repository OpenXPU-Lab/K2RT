// SPDX-License-Identifier: Apache-2.0
// CPU research component. The caller authenticates the immutable codebook before use.
// MAIN47 integer lane order. No SDK, launch, registration, or allocation.
#pragma once
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace iq5 {
using byte = std::uint8_t;
struct Span { const byte* data; std::size_t size; };
using Lanes = std::array<std::int32_t,8>;

inline unsigned u16(const byte* p) {
    return p[0] | (unsigned(p[1]) << 8);
}
inline unsigned u32(const byte* p) {
    return u16(p) | (u16(p+2) << 16);
}
inline int signed8(byte v) { return v < 128 ? v : int(v)-256; }
inline float f32(const byte* p) {
    static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
    const auto v = std::uint32_t(u32(p));
    float f;
    std::memcpy(&f,&v,4);
    return f;
}
inline float f16(const byte* p) {
    const unsigned v=u16(p), e=(v>>10)&31, m=v&1023;
    const float a=std::ldexp(float(m+(e ? 1024 : 0)),e ? int(e)-25 : -24);
    return v&32768 ? -a : a;
}
inline bool valid_q(const byte* p) {
    if (!std::isfinite(f32(p))) return false;
    for (unsigned g=0;g<16;++g) {
        int s=0;
        for (unsigned j=0;j<16;++j) {
            const int v=signed8(p[4+16*g+j]);
            if (v==-128) return false;
            s+=v;
        }
        if ((unsigned(s)&65535u)!=u16(p+260+2*g)) return false;
    }
    return true;
}

template<unsigned B>
inline void decode32(const byte* p,const byte* grid,unsigned g,std::int16_t* w) {
    static_assert(B==82 || B==98 || B==110);
    const unsigned meta = B==98 ? u32(p+66+4*g) : 0;
    for (unsigned a=0;a<4;++a) {
        unsigned sign,scale;
        if constexpr (B==98) {
            sign=(meta>>(7*a))&127;
            unsigned parity=sign;
            parity^=parity>>4; parity^=parity>>2; parity^=parity>>1;
            sign|=(parity&1)<<7;
            scale=meta>>28;
        } else if constexpr (B==82) {
            sign=p[34+4*g+a];
            scale=(p[74+g]>>(4*(a/2)))&15;
        } else {
            sign=p[74+4*g+a];
            scale=(p[106+g/2]>>(4*(g%2)))&15;
        }
        constexpr unsigned width=B==82 ? 8 : 4;
        for (unsigned t=0;t<8/width;++t) {
            const unsigned j=a*(8/width)+t;
            unsigned index=p[2+g*(32/width)+j];
            if constexpr (B==82) index+=256*((p[66+g]>>(2*j))&3);
            if constexpr (B==110) index+=256*((p[66+g]>>j)&1);
            for (unsigned k=0;k<width;++k) {
                const unsigned bit=t*width+k;
                const int v=int(grid[width*index+k])*int(2*scale+1);
                w[8*a+bit]=std::int16_t(sign&(1u<<bit) ? -v : v);
            }
        }
    }
}

// q is M contiguous rows of K/256 original Q8_K blocks.
// One compressed output channel at a time. No materialized expert-sized expansion.
template<unsigned B,std::size_t M>
struct Dot {
    static_assert(M>0 && M<=32);
    static constexpr unsigned grid_size=B==82 ? 8192 : B==98 ? 1024 : 2048;
    using Partial=std::array<Lanes,M>;
    using Output=std::array<float,M>;

    static Partial block(const byte* w,const byte* grid,const byte* q,std::size_t stride) {
        Partial sums{};
        for (unsigned g=0;g<8;++g) {
            std::int16_t group[32];
            decode32<B>(w,grid,g,group);
            for (std::size_t r=0;r<M;++r) {
                const byte* a=q+stride*r+4+32*g;
                for (unsigned i=0;i<32;++i)
                    sums[r][i/4]+=group[i]*signed8(a[i]);
            }
        }
        return sums;
    }

    static bool run(Span w,Span grid,Span q,Output& output) {
        if (!w.data || !grid.data || !q.data || !w.size || w.size%B ||
            grid.size!=grid_size || q.size%(292*M) || q.size/(292*M)!=w.size/B)
            return false;
        const auto stride=q.size/M;
        for (std::size_t i=0;i<q.size;i+=292)
            if (!valid_q(q.data+i)) return false;
        std::array<std::array<float,8>,M> totals{};
        for (std::size_t i=0;i<w.size/B;++i) {
            const auto p=w.data+i*B, a=q.data+i*292;
            if ((u16(p)&0x7c00)==0x7c00) return false;
            const auto sums=block(p,grid.data,a,stride);
            for (std::size_t r=0;r<M;++r) {
                const float d=f16(p)*f32(a+r*stride);
                for (unsigned lane=0;lane<8;++lane)
                    totals[r][lane]=std::fma(float(sums[r][lane]),d,totals[r][lane]);
            }
        }
        Output result{};
        for (std::size_t r=0;r<M;++r) {
            auto& v=totals[r];
            for (unsigned step=4;step;step/=2)
                for (unsigned j=0;j<step;++j) v[j]+=v[j+step];
            result[r]=v[0]*(B==82 ? 0.125f : B==98 ? 0.25f : 1.f);
            if (!std::isfinite(result[r])) return false;
        }
        output=result;
        return true;
    }
};
} // namespace iq5
