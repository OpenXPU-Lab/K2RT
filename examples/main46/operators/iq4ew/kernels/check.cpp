/* SPDX-License-Identifier: Apache-2.0 */
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
namespace fs=std::filesystem;
constexpr int max_dot=32*127*127;
static_assert(8*max_dot*4<16777216,"every tree intermediate is exact in binary32");

float tree(const std::array<float,8> &a) {
    const float b0=a[0]+a[4], b1=a[1]+a[5], b2=a[2]+a[6], b3=a[3]+a[7];
    const float c0=b0+b2, c1=b1+b3;
    return c0+c1;
}
unsigned word(float value) {
    unsigned w;
    std::memcpy(&w,&value,4);
    return w;
}
template<class T> std::vector<T> read(const fs::path &path,unsigned count) {
    std::ifstream stream(path,std::ios::binary|std::ios::ate);
    if (!stream || stream.tellg()!=static_cast<std::streamoff>(count*sizeof(T))) throw std::runtime_error("file extent");
    stream.seekg(0);
    std::vector<T> data(count);
    if (!stream.read(reinterpret_cast<char *>(data.data()),count*sizeof(T))) throw std::runtime_error("file read");
    return data;
}
float unpack(uint16_t x) {
    const unsigned exp=(x>>10)&31, f=x&1023;
    if (exp==31) throw std::runtime_error("nonfinite half");
    const float mag=exp?std::ldexp(float(f+1024),int(exp)-25):std::ldexp(float(f),-24);
    return x&0x8000?-mag:mag;
}
void adversarial() {
    std::mt19937 rng(39477);
    unsigned failures=0;
    for (unsigned t=0;t<20000;++t) {
        std::array<float,8> hi{},lo{},naive{};
        int sum=0;
        for (unsigned i=0;i<8;++i) {
            // Constant -127 weights. Any integer in the quantized sum interval is realizable.
            const int p=-127*(int(rng()%8129)-4064);
            const int s=int(rng()%64)-32;
            const int r=((s+4+32)&7)-4;
            hi[i]=float(p)*float((s-r)/8);
            lo[i]=float(p)*float(r);
            naive[i]=float(p*s);
            sum+=p*s;
        }
        if (word(8*tree(hi)+tree(lo))!=word(float(sum))) throw std::runtime_error("adversarial two moments");
        if (word(tree(naive))!=word(float(sum))) ++failures;
    }
    if (!failures) throw std::runtime_error("direct tree negative control missing");
    std::cout<<"direct signed FP32 tree differs in "<<failures<<" of 20000 legal stress cases\n";
}
}

int main(int argc,char **argv) try {
    if (std::fegetround()!=FE_TONEAREST || argc!=5) return 2;
    const fs::path path(argv[1]);
    const unsigned k=std::stoul(argv[3]), n=std::stoul(argv[4]), b=k/256;
    const auto meta=read<uint16_t>(argv[2],n*b*18);
    const auto source_scale=read<int8_t>(path/"s.bin",n*b*8);
    const auto source_d=read<float>(path/"d.bin",n*b);
    for (unsigned step=1;step<=3;++step) {
        const auto folder=path/("s"+std::to_string(step));
        const auto p=read<float>(folder/"p.bin",n*b*8);
        const auto gain=read<float>(folder/"gain.bin",16);
        const auto gold=read<float>(folder/"y.bin",n);
        for (unsigned row=0;row<n;++row) {
            const unsigned tile=row/32,lane=row%32;
            float acc=0;
            for (unsigned k256=0;k256<b;++k256) {
                const unsigned panel=tile*b+k256;
                const unsigned metadata=panel*576;
                std::array<float,8> hi{},lo{};
                int exact=0;
                for (unsigned g=0;g<8;++g) {
                    const auto i=(panel*8+g)*32+lane;
                    const float h=unpack(meta[metadata+g*32+lane]);
                    const float l=unpack(meta[metadata+256+g*32+lane]);
                    if (8*h+l!=source_scale[i] || std::fabs(p[i])>max_dot) throw std::runtime_error("contract");
                    hi[g]=p[i]*h; lo[g]=p[i]*l;
                    exact+=int(p[i])*source_scale[i];
                }
                const float reduced=8*tree(hi)+tree(lo);
                if (word(reduced)!=word(float(exact))) throw std::runtime_error("integer conversion");
                float d;
                std::memcpy(&d,meta.data()+metadata+512+2*lane,4);
                if (word(d)!=word(source_d[panel*32+lane])) throw std::runtime_error("block D");
                acc+=(d*gain[k256])*reduced;
            }
            if (word(acc)!=word(gold[row])) throw std::runtime_error("ordered full output");
        }
        std::cout << path.filename().string() << " step=" << step << ' ' << n << " Y exact\n";
    }
    if (path.filename()=="out08") adversarial();
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
