// SPDX-License-Identifier: Apache-2.0
#include "pack.h"
#include "tensor/kl1_encoder/host.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

HostGeometry geometry{};
HostTraffic traffic{};
std::vector<HostRegion> readable, writable;
extern "C" void lane_fold(const float*,const float*,const unsigned char*,const unsigned*,float*,unsigned,unsigned);

extern "C" void lane_encode(const unsigned*,unsigned*,unsigned*,unsigned,unsigned);

namespace {

constexpr int K=2048, N=12288, B=K/256;
struct alignas(4) Q8 { float d; int8_t q[256]; int16_t sums[16]; };
static_assert(sizeof(Q8)==292);
using Quant=std::array<Q8,B>;
using Q5Block=std::array<uint8_t,176>;
using Weights=std::array<Q5Block,B>;

float half(const uint8_t* p) {
    const unsigned bits=p[0]|(static_cast<unsigned>(p[1])<<8);
    const unsigned exp=(bits>>10)&31, frac=bits&1023;
    if(exp==31) throw std::runtime_error("nonfinite scale");
    const float value=std::ldexp(static_cast<float>(exp ? frac+1024 : frac),exp ? static_cast<int>(exp)-25 : -24);
    return bits&0x8000 ? -value : value;
}

bool same(float a,float b) { return std::memcmp(&a,&b,4)==0; }

Quant encode(const std::array<float,K>& x) {
    Quant out{};
    for(unsigned b=0;b<B;++b) {
        const float* row=x.data()+256*b;
        float peak=0.0f;
        for(unsigned i=0;i<256;++i) if(std::fabs(row[i])>std::fabs(peak))peak=row[i];
        if(!peak)continue;
        const float inv=-127.0f/peak;
        auto& q=out[b];
        q.d=1.0f/inv;
        for(unsigned i=0;i<256;++i) {
            q.q[i]=static_cast<int8_t>(std::min(127,static_cast<int>(std::nearbyint(row[i]*inv))));
            q.sums[i/16]+=q.q[i];
        }
    }
    return out;
}
struct Answer {float fma_min,separate_min,collapsed; int largest_lane;};
Answer replay(const Weights& row,const Quant& q8, float* panel, unsigned n) {
    float acc[8]{}, min_fused=0, min_plain=0, collapsed=0;
    int largest=0;
    for(unsigned b=0;b<B;++b) {
        const uint8_t* w=row[b].data();
        const auto& q=q8[b];
        const float d=q.d*half(w);
        const float dmin=-q.d*half(w+2);
        int a[8]{}, total_direct=0, correction=0;
        for(unsigned g=0;g<8;++g) {
            const int sc=g<4?w[4+g]&63:(w[8+g]&15)|((w[g]>>6)<<4);
            const int mn=g<4?w[8+g]&63:(w[8+g]>>4)|((w[g+4]>>6)<<4);
            correction+=mn*(q.sums[g*2]+q.sums[g*2+1]);
            const uint8_t* const high=w+16;
            const uint8_t* const low=w+48+(g/2)*32;
            const int8_t* const xv=q.q+g*32;
            int raw=0;
            for(unsigned l=0;l<8;++l){
                int piece=0;
                for(unsigned k=l*4;k<l*4+4;++k){
                    const int wl=((low[k]>>(4*(g&1)))&15) | (((high[k]>>g)&1)<<4);
                    piece+=wl*xv[k];
                }
                raw+=piece;
                a[l]+=sc*piece;
            }
            total_direct+=sc*raw;
        }
        int collapsed_i=0;
        for(unsigned i=0;i<8;++i) {
            largest=std::max(std::abs(a[i]),largest);
            collapsed_i+=a[i];
            panel[(((n/32)*B+b)*8+i)*32+n%32]=static_cast<float>(a[i]);
            acc[i]=std::fma(d,static_cast<float>(a[i]),acc[i]);
        }
        if(collapsed_i!=total_direct) throw std::runtime_error("integer P sum disagreement");
        min_fused=std::fma(dmin,static_cast<float>(correction),min_fused);
        min_plain+=dmin*static_cast<float>(correction);
        collapsed+=(d*static_cast<float>(collapsed_i))+(dmin*static_cast<float>(correction));
    }
    const float total=((acc[4]+acc[0])+(acc[6]+acc[2]))+((acc[5]+acc[1])+(acc[7]+acc[3]));
    return {total+min_fused,total+min_plain,collapsed,largest};
}
}
int main() try {
    std::vector<Weights> w(N);
    for(unsigned n=0;n<N;++n) for(unsigned b=0;b<B;++b) {
        auto& raw=w[n][b];
        for(unsigned i=4;i<raw.size();++i) raw[i]=(n*13+b*29+i*119)%256;
        raw[0]=static_cast<uint8_t>(n);
        raw[1]=0x34;
        raw[2]=static_cast<uint8_t>(b*9+n);
        raw[3]=0x30;
    }
    alignas(64) static unsigned char headers[N*B*16];
    alignas(64) static float panel[N*B*8], lo[N*B*8], hi[N*B*8], y[N];
    alignas(64) static unsigned aux[80], activation[K/32*256];
    static std::uint8_t wl[N*K], wh[N*K];
    if(!lane_producer::pack(reinterpret_cast<const std::uint8_t*>(w.data()),wl,wh,headers,K,N))
        throw std::runtime_error("pack");
    for(unsigned sample=0;sample<3;++sample) {
        alignas(64) std::array<float,K> x{};
        for(unsigned i=0;i<K;++i) {
            const int code=static_cast<int>((i*913+sample*3987+(i/13)*97)%1831)-915;
            x[i]=(sample==2 && i/256==3) ? 0.0f : std::ldexp(static_cast<float>(code),-12);
        }
        const auto ours=encode(x);
        std::array<float,N> wave{};
        for(unsigned n=0;n<N;++n) wave[n]=replay(w[n],ours,panel,n).fma_min;
        readable={{x.data(),sizeof x}};
        writable={{aux,sizeof aux},{activation,sizeof activation}};
        std::memset(activation,0xa5,sizeof activation);
        std::memset(aux,0xa5,sizeof aux);
        traffic={};
        for(unsigned worker=0;worker<64;++worker) {
            geometry={worker%4,worker/4,4,16};
            lane_encode(reinterpret_cast<const unsigned*>(x.data()),activation,aux,K,N);
        }
        if(traffic.writes!=69) throw std::runtime_error("encode DMA writes");
        const auto* data=reinterpret_cast<const int8_t*>(activation);
        for(unsigned b=0;b<B;++b) {
            float got;
            std::memcpy(&got,aux+b,4);
            if(!same(ours[b].d,got)) throw std::runtime_error("gain");
            for(unsigned l=0;l<8;++l) {
                if(aux[B+b*8+l]!=static_cast<unsigned>(ours[b].sums[2*l]+ours[b].sums[2*l+1]))
                    throw std::runtime_error("sum");
                const auto* input=data+(b*8+l)*1024;
                for(unsigned row=0;row<32;++row)
                    for(unsigned p=0;p<32;++p)
                        if(input[32*row+p]!=ours[b].q[(p/4)*32+l*4+p%4])
                            throw std::runtime_error("gathered Q");
            }
        }
        for(unsigned t=0;t<N/32;++t) {
            for(unsigned g=0;g<K/32;++g) {
                const unsigned base=(t*K/32+g)*1024;
                int a[32]{}, b[32]{};
                for(unsigned p=0;p<32;++p) {
                    const int q=data[g*1024+p];
                    for(unsigned col=0;col<32;++col) {
                        a[col]+=wl[base+p*32+col]*q;
                        b[col]+=wh[base+p*32+col]*q;
                    }
                }
                for(unsigned col=0;col<32;++col) {
                    const unsigned at=(t*K/32+g)*32+col;
                    if(static_cast<float>(a[col]+16*b[col])!=panel[at])
                        throw std::runtime_error("split integer MAC");
                    lo[at]=static_cast<float>(a[col]);
                    hi[at]=static_cast<float>(b[col]);
                }
            }
        }
        readable={{lo,sizeof lo},{hi,sizeof hi},{headers,sizeof headers},{aux,sizeof aux}};
        std::memset(y,0xa5,sizeof y);
        traffic={};
        for(unsigned worker=0;worker<64;++worker) {
            geometry={worker%4,worker/4,4,16};
            writable.clear();
            for(unsigned tile=worker;tile<N/32;tile+=64) writable.push_back({y+tile*32,128});
            lane_fold(lo,hi,headers,aux,y,K,N);
        }
        if(traffic.reads!=6592 || traffic.writes!=384 || std::memcmp(y,wave.data(),sizeof y))
            throw std::runtime_error("lane-fold output or traffic disagreement");
    }
    std::cout<<"Three synthetic vectors, 2359296 exact reconstructed P words, 36864 AVX2-order Y words\n";
    return 0;
} catch(const std::exception& e){ std::cerr<<e.what()<<'\n';return 1; }
