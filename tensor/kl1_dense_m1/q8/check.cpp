/* SPDX-License-Identifier: Apache-2.0 */
#define ENTRY host_q8_m1
#include "q8_m1.xpu"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>

alignas(64) static unsigned char raw[8192*272], packed_x[max_xbytes];
alignas(64) static float y[8192];

static void exact_read(const std::string &path, void *p, unsigned bytes) {
    std::ifstream f(path,std::ios::binary);
    assert(f.read(reinterpret_cast<char *>(p),bytes));
    assert(f.peek() == std::char_traits<char>::eof());
}

static float host_half(unsigned bits) {
    const int exp = (bits >> 10) & 31U, frac = bits & 1023U;
    assert(exp < 31);
    const float v = std::ldexp(exp ? frac+1024 : frac,exp ? exp-25 : -24);
    return bits & 32768U ? -v : v;
}

static int host_code(unsigned byte) { return byte < 128 ? int(byte) : int(byte)-256; }

static float reference(const unsigned char *w, const unsigned char *x, unsigned k) {
    float result = 0;
    for (unsigned b = 0; b < k/32; ++b) {
        const auto *pw = w+b*34, *px = x+b*34;
        int sum = 0;
        for (unsigned i = 2; i < 34; ++i) sum += host_code(pw[i])*host_code(px[i]);
        const float dw = host_half(pw[0] + 256U*pw[1]), dx = host_half(px[0] + 256U*px[1]);
        const float mul = (dw*dx)*static_cast<float>(sum);
        result = result + mul;
    }
    return result == 0 ? 0 : result;
}

static void poison() {
    std::fill(y,y+8192,42.0f);
}

static void execute(unsigned k,unsigned n,const unsigned char *x = packed_x) {
    rows12::calls_read = rows12::calls_write = rows12::read_bytes = rows12::write_bytes = 0;
    for (rows12::lane = 0; rows12::lane < 64; ++rows12::lane) host_q8_m1(raw,x,y,k,n);
}

static void test(unsigned k,unsigned n) {
    poison();
    execute(k,n);
    const unsigned stride = k/32*34;
    for (unsigned i = 0; i < n; ++i) assert(rows12::word(y[i]) == rows12::word(reference(raw+i*stride,packed_x,k)));
    for (unsigned i = n; i < 8192; ++i) assert(y[i] == 42.0f);
    const unsigned active = std::min(n/16,64U), xbytes = (stride+63U)&~63U;
    assert(rows12::calls_read == active+n/(k == 2048 ? 4 : 16));
    assert(rows12::read_bytes == active*xbytes+n*stride);
    assert(rows12::calls_write == n/16 && rows12::write_bytes == n*4);
    std::cout << k << 'x' << n << " exact to independent CPU. GM2LM " << rows12::calls_read << '/'
              << rows12::read_bytes << " B, LM2GM " << rows12::calls_write << '/'
              << rows12::write_bytes << " B\n";
}

static void synthetic(unsigned char *p,unsigned blocks,unsigned seed) {
    const unsigned scale[] = {0,1,0x8000U,0x8001U,0x3c01U,0x3bffU,0x7bffU,0xe000U};
    for (unsigned b = 0; b < blocks; ++b) {
        const unsigned d = scale[(b+seed)%8];
        p[34*b] = d & 255;
        p[34*b+1] = d >> 8;
        for (unsigned i = 0; i < 32; ++i) {
            const unsigned q = (157*seed + 89*i + 35*b) & 255U;
            p[34*b+2+i] = q;
        }
    }
}

int main(int argc,char **argv) {
    assert(argc == 1 || argc == 6);
    for (const auto &shape : {std::pair<unsigned,unsigned>{256,16},{256,512},{256,8192},{512,2048},{2048,512}}) {
        const unsigned k = shape.first, n = shape.second, stride = k/32*34;
        for (unsigned row = 0; row < n; ++row) synthetic(raw+row*stride,k/32,row);
        std::memset(packed_x,0,sizeof packed_x);
        synthetic(packed_x,k/32,15);
        test(k,n);
    }

    poison();
    execute(8192,260);
    assert(y[0] == 42.0f && rows12::calls_read == 0 && rows12::calls_write == 0);
    execute(256,16,raw);
    assert(y[0] == 42.0f && rows12::calls_read == 0 && rows12::calls_write == 0);
    execute(256,16,packed_x+1);
    assert(y[0] == 42.0f && rows12::calls_read == 0 && rows12::calls_write == 0);
    std::memset(packed_x,0,sizeof packed_x);
    execute(256,16);
    for (unsigned i = 0; i < 16; ++i) assert(rows12::word(y[i]) == 0);
    packed_x[272] = 1;
    execute(256,16);
    for (unsigned i = 0; i < 16; ++i) assert(rows12::word(y[i]) == qnan);
    packed_x[272] = 0;
    packed_x[1] = 0x7c;
    execute(256,16);
    for (unsigned i = 0; i < 16; ++i) assert(rows12::word(y[i]) == qnan);
    packed_x[1] = 0;
    raw[1] = 0x7c;
    execute(256,16);
    assert(rows12::word(y[0]) == qnan);
    for (unsigned i = 1; i < 16; ++i) assert(rows12::word(y[i]) == 0);
    std::cout << "PASS illegal shape, alias, alignment, nonfinite scales, padding and zero row\n";

    if (argc == 6) {
        const unsigned k = std::stoul(argv[1]), n = std::stoul(argv[2]);
        assert(supported(k,n));
        const unsigned row_bytes = k/32*34;
        exact_read(argv[3],raw,n*row_bytes);
        std::memset(packed_x,0,sizeof packed_x);
        exact_read(argv[4],packed_x,row_bytes);
        std::cout << "External raw W + Q8_0 X: ";
        test(k,n);
        static float gold[8192];
        exact_read(argv[5],gold,n*4);
        for (unsigned i = 0; i < n; ++i) assert(rows12::word(y[i]) == rows12::word(gold[i]));
        std::cout << n << " independent external gold words match\n";
    }
}
