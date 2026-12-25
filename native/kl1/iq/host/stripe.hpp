// SPDX-License-Identifier: Apache-2.0
// Host functional replay of compiler.kl1_iq_stripe. Logical ticks only.
#pragma once
#include "dot.hpp"

namespace iq5 {
template<unsigned B,std::size_t M>
struct Stripe32 {
    using Channel=Dot<B,M>;
    using Output=std::array<typename Channel::Output,32>;
    struct alignas(64) Scratch {
        byte raw[2][32*B];
        byte q[4][M][320];
        std::int16_t scaled[2][32][256];
        byte d[3][32][2];
        std::int32_t partial[2][32][M][8];
        float sum[32][M][8];
    };
    static_assert(sizeof(Scratch)==64*B+1280*M+32768+192+3072*M);

    // Single N32 stripe, source is [K/256][32][B]. Inputs, scratch and output
    // must be disjoint and the codebook authenticated by the caller.
    static bool run(Span source,Span grid,Span q,Scratch& s,Output& out) {
        if (!source.data || !grid.data || !q.data || grid.size!=Channel::grid_size ||
            !source.size || source.size%(32*B)) return false;
        const std::size_t count=source.size/(32*B);
        if (count>1024 || q.size!=count*292*M) return false;
        std::memset(s.sum,0,sizeof(s.sum));
        for (std::size_t t=0;t<count+3;++t) {
            if (t<count) {
                std::memcpy(s.raw[t%2],source.data+32*B*t,32*B);
                for (std::size_t r=0;r<M;++r) {
                    const auto a=q.data+292*(count*r+t);
                    if (!valid_q(a)) return false;
                    std::memcpy(s.q[t%4][r],a,292);
                }
            }
            if (t>=1 && t-1<count) {
                const auto k=t-1;
                for (unsigned n=0;n<32;++n) {
                    const auto p=s.raw[k%2]+B*n;
                    if ((u16(p)&0x7c00)==0x7c00) return false;
                    std::memcpy(s.d[k%3][n],p,2);
                    for (unsigned g=0;g<8;++g)
                        decode32<B>(p,grid.data,g,s.scaled[k%2][n]+32*g);
                }
            }
            if (t>=2 && t-2<count) {
                const auto k=t-2;
                for (unsigned n=0;n<32;++n)
                    for (std::size_t r=0;r<M;++r) {
                        auto& v=s.partial[k%2][n][r];
                        const auto a=s.q[k%4][r]+4;
                        const auto w=s.scaled[k%2][n];
                        for (unsigned lane=0;lane<8;++lane) {
                            int total=0;
                            for (unsigned g=0;g<8;++g)
                                for (unsigned j=0;j<4;++j) {
                                    const unsigned i=32*g+4*lane+j;
                                    total+=w[i]*signed8(a[i]);
                                }
                            v[lane]=total;
                        }
                    }
            }
            if (t>=3) {
                const auto k=t-3;
                for (unsigned n=0;n<32;++n)
                    for (std::size_t r=0;r<M;++r) {
                        const float d=f16(s.d[k%3][n])*f32(s.q[k%4][r]);
                        auto& v=s.sum[n][r];
                        for (unsigned i=0;i<8;++i)
                            v[i]=std::fma(float(s.partial[k%2][n][r][i]),d,v[i]);
                    }
            }
        }
        Output result;
        for (unsigned n=0;n<32;++n)
            for (std::size_t r=0;r<M;++r) {
                auto& v=s.sum[n][r];
                for (unsigned step=4;step;step/=2)
                    for (unsigned i=0;i<step;++i) v[i]+=v[i+step];
                result[n][r]=v[0]*(B==82 ? .125f : B==98 ? .25f : 1.f);
                if (!std::isfinite(result[n][r])) return false;
            }
        out=result;
        return true;
    }
};
}
