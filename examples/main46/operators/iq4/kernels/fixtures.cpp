/* SPDX-License-Identifier: Apache-2.0 */
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using Bytes = std::vector<std::uint8_t>;
using I8 = std::int8_t;
namespace fs = std::filesystem;
constexpr std::array<I8,16> lut{-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};

void require(bool ok, const char *what) {
    if (!ok) throw std::runtime_error(what);
}
Bytes read(const fs::path &path, std::size_t length) {
    std::ifstream input(path,std::ios::binary | std::ios::ate);
    require(input && input.tellg() == static_cast<std::streamoff>(length),"input extent");
    Bytes data(length);
    input.seekg(0);
    require(bool(input.read(reinterpret_cast<char *>(data.data()),length)),"input read");
    return data;
}
template<class T>
void write(const fs::path &path, const std::vector<T> &data) {
    std::ofstream stream(path,std::ios::binary);
    require(bool(stream.write(reinterpret_cast<const char *>(data.data()),data.size()*sizeof(T))),"write");
}
unsigned halfword(const std::uint8_t *p) { return p[0] | (unsigned(p[1]) << 8); }
float half_float(unsigned word) {
    const unsigned exp = (word >> 10) & 31, m = word & 1023;
    require(exp != 31,"nonfinite half");
    const float x = exp ? std::ldexp(float(m+1024),int(exp)-25) : std::ldexp(float(m),-24);
    return word & 32768 ? -x : x;
}
int nibble(I8 value) {
    for (int i=0; i<16; ++i)
        if (lut[i] == value) return i;
    throw std::runtime_error("illegal W8 code");
}
float load_float(const std::uint8_t *src) {
    float v;
    std::memcpy(&v,src,4);
    return v;
}
}

int main(int argc, char **argv) try {
    require(argc == 4 && std::fegetround() == FE_TONEAREST,"usage: fixtures CASE K N");
    const fs::path root(argv[1]);
    const unsigned k = std::stoul(argv[2]), n = std::stoul(argv[3]);
    require((k == 2048 && n == 12288) || (k == 4096 && n == 2048),"shape");
    const unsigned blocks = k/256, groups=k/32;
    const auto raw = read(root/"raw.bin",std::size_t(n)*blocks*136);
    std::vector<I8> w(std::size_t(n)*k), s(std::size_t(n)*groups);
    std::vector<float> d(std::size_t(n)*blocks);
    Bytes reconstructed(raw.size());
    for (unsigned row=0; row<n; ++row) {
        const unsigned tile=row/32, lane=row%32;
        for (unsigned b=0; b<blocks; ++b) {
            const auto orig=(row*blocks+b)*136, dest=(tile*blocks+b)*32+lane;
            const auto *src=raw.data()+orig;
            auto *back=reconstructed.data()+orig;
            d[dest]=half_float(halfword(src));
            const auto wide=d[dest];
            // Recover the exact half bits for all finite values, including signed zero.
            const unsigned sign = std::signbit(wide) ? 32768 : 0;
            int exponent=0;
            const auto frac=std::frexp(std::fabs(wide),&exponent);
            const unsigned half = sign | (exponent < -13 || wide == 0 ?
                unsigned(std::ldexp(std::fabs(wide),24)) :
                (unsigned(exponent+14)<<10) | unsigned(std::ldexp(frac,11)-1024));
            back[0]=half & 255;
            back[1]=half >> 8;
            for (unsigned g=0; g<8; ++g) {
                const unsigned pg=(tile*groups+b*8+g), xscale=pg*32+lane;
                s[xscale]=((src[4+g/2]>>(4*(g%2)))&15) +
                        (((halfword(src+2)>>(2*g))&3)*16) - 32;
                const unsigned bits=s[xscale]+32;
                back[2+g/4] |= (bits>>4) << (2*(g%4));
                back[4+g/2] |= (bits&15) << (4*(g%2));
                for (unsigned j=0; j<32; ++j) {
                    const unsigned code=(src[8+16*g+j%16]>>(4*(j/16)))&15;
                    const auto wi=pg*1024+j*32+lane;
                    w[wi]=lut[code];
                    back[8+16*g+j%16] |= nibble(w[wi]) << (4*(j/16));
                }
            }
        }
    }
    require(raw == reconstructed,"lossless weight round trip");
    write(root/"w.bin",w); write(root/"s.bin",s); write(root/"d.bin",d);
    for (unsigned step=1; step<=3; ++step) {
        const auto folder=root/("s"+std::to_string(step));
        const auto x=read(folder/"x.bin",blocks*320);
        std::vector<float> p(std::size_t(n)*groups), gain(16), y(n);
        std::vector<I8> q(std::size_t(k)*32);
        for (unsigned b=0; b<blocks; ++b) {
            const auto *xb=x.data()+b*320;
            gain[b]=load_float(xb);
            const auto mag=std::fabs(gain[b]);
            require(mag == 0 || (mag >= 0x1p-24f && mag <= 0x1p16f),"Q8_K gain");
            for (unsigned g=0; g<8; ++g) for (unsigned lane=0; lane<32; ++lane)
                std::memcpy(q.data()+((b*8+g)*32+lane)*32,xb+4+g*32,32);
            for (unsigned group=0; group<16; ++group) {
                int sum=0;
                for (unsigned j=0; j<16; ++j) {
                    const auto v=static_cast<I8>(xb[4+group*16+j]);
                    require(v != -128 && (mag != 0 || v == 0),"Q8_K digit");
                    sum+=v;
                }
                require(sum==static_cast<std::int16_t>(halfword(xb+260+group*2)),"Q8_K bsums");
            }
            for (unsigned byte=292; byte<320; ++byte) require(xb[byte]==0,"Q8_K tail");
        }
        for (unsigned row=0; row<n; ++row) {
            const unsigned tile=row/32, lane=row%32;
            float acc=0;
            for (unsigned b=0; b<blocks; ++b) {
                int total=0;
                for (unsigned g=0; g<8; ++g) {
                    const unsigned gx=b*8+g, pg=tile*groups+gx;
                    int dot=0;
                    for (unsigned j=0; j<32; ++j)
                        dot+=w[pg*1024+j*32+lane]*q[gx*1024+j];
                    p[pg*32+lane]=static_cast<float>(dot);
                    total+=dot*s[pg*32+lane];
                }
                acc+=(d[(tile*blocks+b)*32+lane]*gain[b])*static_cast<float>(total);
            }
            y[row]=acc==0 ? 0.f : acc;
        }
        write(folder/"p.bin",p); write(folder/"q.bin",q); write(folder/"gain.bin",gain);
        write(folder/"y.bin",y);
    }
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
