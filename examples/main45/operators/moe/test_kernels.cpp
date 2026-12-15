// SPDX-License-Identifier: Apache-2.0
// Execute the CL translation units on the host. Model the two SDNN results
// with integer arithmetic and check them against direct signed odd weights.
#include "host_ops.h"
#include <algorithm>
#include <cstdio>

HostGeometry geometry{};
HostTraffic traffic{};
std::vector<HostRegion> readable, writable;
using U = unsigned;
using H = unsigned short;
static_assert(sizeof(U)==4 && sizeof(float)==4 && sizeof(H)==2);
extern "C" {
void gather(const U*, const U*, const U*, const U*, const U*, const U*, const U*, const U*,
            U*, U*, U, U);
void scatter(const U*, U*, U*, U*, U*, U, U);
void correction(const float*, const H*, const float*, float*, U, U);
void finish(const float*, const H*, const float*, float*, U, U, U);
}

template<class F> void run(F fn) {
    traffic = {};
    for (U i=0; i<64; ++i) {
        geometry = {i%4, i/4, 4, 16};
        fn();
    }
}
static int signed_byte(unsigned char v) { return v < 128 ? v : int(v)-256; }

template<U K, U N> void check() {
    constexpr U G=K/32, B=K/256, A=K==2048?80:32, Q=K+256;
    alignas(256) static U q[4][Q], ar[4][128], panel[8*K], metadata[4*A];
    alignas(256) static U packed[4*N], output[4][N];
    alignas(256) static float p[4*N*G], u[4*N*B], u1[N*B], y[4*N], z[4*N], one[N];
    alignas(256) static H wsd[73*N*B];
    static float scale[4][A], ref[4*N];
    const auto x=reinterpret_cast<unsigned char*>(panel);
    for (U r=0; r<4; ++r) {
        auto raw=reinterpret_cast<unsigned char*>(q[r]);
        for (U g=0; g<G; ++g) {
            int sum=0;
            for (U j=0; j<32; ++j) {
                int code=int((j*11+g*37+r*71)%255)-127;
                raw[64*g+j]=static_cast<unsigned char>(code);
                sum+=code;
            }
            scale[r][g]=float(sum);
        }
        for (U b=0; b<B; ++b) scale[r][G+b]=(r+b)%2 ? -0.0078125f : 0.03125f;
        std::memcpy(ar[r],scale[r],sizeof(scale[r]));
        readable.push_back({q[r],sizeof(q[r])});
        readable.push_back({ar[r],4*A});
    }
    writable={{panel,sizeof(panel)},{metadata,sizeof(metadata)}};
    auto collect=[&](U k) {
        gather(q[0],q[1],q[2],q[3],ar[0],ar[1],ar[2],ar[3],panel,metadata,k,N);
    };
    run([&]{collect(K-32);});
    assert(!traffic.reads && !traffic.writes);
    std::memset(panel,0x55,sizeof(panel));
    run([&]{collect(K);});
    assert(traffic.write_bytes==sizeof(panel)+sizeof(metadata));
    assert(!std::memcmp(metadata,scale,sizeof(scale)));
    for (U g=0; g<G; ++g) {
        for (U r=0; r<4; ++r) assert(!std::memcmp(x+1024*g+32*r,q[r]+16*g,32));
        for (U j=128; j<1024; ++j) assert(x[1024*g+j]==0);
    }

    // Synthetic W4 panel, with variable S and signed normal or zero D.
    auto w=reinterpret_cast<unsigned char*>(wsd);
    constexpr H sh[]={0x3c00,0x4200,0x4700,0x4fc0}; // 1, 3, 7, 31
    constexpr int odd[]={1,3,7,31};
    constexpr H dh[]={0x3c00,0xc000,0x0400,0x8000,0x0000};
    constexpr float d[]={0x1p-10f,-0x1p-9f,0x1p-24f,-0.f,0.f};
    for (U i=0; i<K*N/2; ++i) w[i]=static_cast<unsigned char>(i*73+i/17+11);
    for (U c=0; c<N; ++c) for (U b=0; b<B; ++b) {
        const U pos=((c/32)*B+b)*32+c%32;
        const U di=(c+b)%5;
        wsd[K*N/4+G*N+pos]=dh[di];
        for (U r=0; r<4; ++r) {
            float tree[8]{};
            int direct=0;
            for (U g=b*8; g<b*8+8; ++g) {
                const U col=((c/32)*G+g)*32+c%32, si=(c+g)%4;
                wsd[K*N/4+col]=sh[si];
                int dot=0, value=0;
                for (U j=0; j<32; ++j) {
                    const U byte=w[((c/32*G+g)*16+j/2)*32+c%32];
                    int t=(byte>>(4*(j%2)))&15;
                    if (t>=8) t-=16;
                    dot+=t*signed_byte(x[1024*g+32*r+j]);
                    const auto raw=reinterpret_cast<const unsigned char*>(q[r]);
                    value+=(2*t+1)*signed_byte(raw[64*g+j]);
                }
                p[(col/32*4+r)*32+c%32]=float(dot);
                tree[g%8]=(2.f*float(dot)+scale[r][g])*float(odd[si]);
                direct+=value*odd[si];
            }
            for (U stride=4; stride; stride/=2)
                for (U j=0; j<stride; ++j) tree[j]+=tree[j+stride];
            assert(tree[0]==float(direct) && direct>=-15237120 && direct<=15237120);
            u[(pos/32*4+r)*32+c%32]=tree[0];
            if (!r) u1[pos]=tree[0];
            ref[r*N+c]+=float(direct)*(d[di]*scale[r][G+b]);
        }
    }
    for (auto& v:ref) if (v==0) v=0;
    alignas(256) float ar4[4*A];
    std::memcpy(ar4,metadata,sizeof(metadata));
    readable={{ar4,sizeof(ar4)},{wsd,sizeof(wsd)},{p,sizeof(p)}};
    writable={{y,sizeof(y)}};
    run([&]{correction(p,wsd,ar4,y,K,N);});
    assert(traffic.write_bytes==sizeof(y) && !std::memcmp(y,ref,sizeof(y)));
    readable={{ar4,sizeof(ar4)},{wsd,sizeof(wsd)},{u,sizeof(u)}};
    writable={{z,sizeof(z)}};
    run([&]{finish(u,wsd,ar4,z,K,N,4);});
    assert(traffic.write_bytes==sizeof(z) && !std::memcmp(z,ref,sizeof(z)));
    readable={{ar4,4*A},{wsd,sizeof(wsd)},{u1,sizeof(u1)}};
    writable={{one,sizeof(one)}};
    run([&]{finish(u1,wsd,ar4,one,K,N,1);});
    assert(traffic.write_bytes==sizeof(one) && !std::memcmp(one,ref,sizeof(one)));
    std::memcpy(packed,y,sizeof(y));
    readable={{packed,sizeof(packed)}};
    writable.clear();
    for (auto& row:output) writable.push_back({row,sizeof(row)});
    run([&]{scatter(packed,output[0],output[0],output[2],output[3],K,N);});
    assert(!traffic.reads && !traffic.writes);
    run([&]{scatter(packed,output[0],output[1],output[2],output[3],K,N);});
    assert(traffic.write_bytes==sizeof(output) && !std::memcmp(output,ref,sizeof(output)));
    readable.clear();
    std::printf("PASS CL host gather, fold, finish M1/M4, scatter K%u N%u\n",K,N);
}
int main() {
    static_assert(32*(-128)*(-8)==32768);
    static_assert(256*128*15*31 < (1<<24));
    // Include -128 as a stress code only. The provider rejects it.
    for (int q=-128; q<=127; ++q) for (int t=-8; t<=7; ++t) {
        const int p=32*q*t;
        const float value=8.f*31.f*(2.f*float(p)+float(32*q));
        assert(value==float(256*31*q*(2*t+1)));
    }
    check<2048,1024>();
    check<512,2048>();
}
