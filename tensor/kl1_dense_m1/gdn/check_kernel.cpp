/* SPDX-License-Identifier: Apache-2.0 */
#define ENTRY test_kernel
#include "q5k_gdn.xpu"

#include <algorithm>
#include <cassert>
#include <fstream>
#include <iostream>
#include <string>

constexpr unsigned max_n = 12288, fixture_n = 512;
constexpr unsigned row_bytes = gdn::wblock*gdn::blocks;
alignas(64) static unsigned char weight[max_n*row_bytes], activation[gdn::xbytes];
alignas(64) static float expected[fixture_n], out[max_n];

template<class T> static void read(const std::string &path,T *ptr,unsigned n) {
    std::ifstream file(path,std::ios::binary);
    assert(file.read(reinterpret_cast<char *>(ptr),n*sizeof(T)));
    assert(file.peek() == std::char_traits<char>::eof());
}

static void execute(unsigned k, unsigned n, const unsigned char *x = activation, float *y = out) {
    rows12::calls_read = rows12::calls_write = rows12::read_bytes = rows12::write_bytes = 0;
    for (rows12::lane = 0; rows12::lane < 64; ++rows12::lane) test_kernel(weight,x,y,k,n);
}

static void poison() {
    std::fill(out,out+max_n,42.0f);
}

int main(int argc, char **argv) {
    assert(argc == 2);
    const std::string path = argv[1];
    read(path+"/N512.w5",weight,fixture_n*row_bytes);
    read(path+"/K2048.x8",activation,gdn::xbytes);
    read(path+"/N512.y",expected,fixture_n);
    for (unsigned c = fixture_n; c < max_n; c += fixture_n) {
        std::memcpy(weight+c*row_bytes,weight,fixture_n*row_bytes);
    }
    for (const unsigned n : {16U,512U,12288U}) {
        poison();
        execute(gdn::k,n);
        for (unsigned c = 0; c < n; ++c) assert(gdn::word(out[c]) == gdn::word(expected[c%fixture_n]));
        for (unsigned c = n; c < max_n; ++c) assert(out[c] == 42.0f);
        const unsigned tiles = n/gdn::tile, workers = std::min(64U,tiles);
        assert(rows12::calls_read == workers+tiles*gdn::blocks && rows12::calls_write == tiles);
        assert(rows12::read_bytes == workers*gdn::xbytes+n*row_bytes && rows12::write_bytes == 4*n);
        std::cout << n << " columns, output words match; GM2LM " << rows12::calls_read << '/'
                  << rows12::read_bytes << " B, LM2GM " << rows12::calls_write << '/'
                  << rows12::write_bytes << " B\n";
    }
    for (unsigned i = 0; i < 4; ++i) {
        poison();
        if (i == 0) execute(1792,16);
        if (i == 1) execute(gdn::k,528);
        if (i == 2) execute(gdn::k,16,activation+1);
        if (i == 3) execute(gdn::k,16,weight);
        assert(rows12::calls_read == 0 && rows12::calls_write == 0 && out[0] == 42.0f);
    }
    for (const unsigned index : {4U,260U,292U}) {
        poison();
        const auto old = activation[index];
        activation[index] = index == 4 ? 128U : old ^ 1U;
        execute(gdn::k,16);
        for (unsigned c = 0; c < 16; ++c) assert(gdn::word(out[c]) == 0x7fc00000U);
        assert(rows12::calls_read == 1 && rows12::calls_write == 1 && out[16] == 42.0f);
        activation[index] = old;
    }
    const auto backup = gdn::u16(weight);
    weight[0] = 0;
    weight[1] = 0x7c;
    execute(gdn::k,16);
    assert(gdn::word(out[0]) == 0x7fc00000U);
    for (unsigned c = 1; c < 16; ++c) assert(gdn::word(out[c]) == gdn::word(expected[c]));
    weight[0] = backup & 255U;
    weight[1] = backup >> 8;

    std::memset(activation,0,sizeof activation);
    execute(gdn::k,16);
    for (unsigned c = 0; c < 16; ++c) assert(gdn::word(out[c]) == 0);
    assert(gdn::word(gdn::half_finite(1)) == 0x33800000U);
    assert(gdn::word(gdn::half_finite(0x8001)) == 0xb3800000U);
    assert(gdn::word(gdn::half_finite(0x8000)) == 0x80000000U);
    assert(gdn::word(gdn::half_finite(0x7bff)) == 0x477fe000U);
    std::cout << "PASS shape, bounds, host alias, invalid Q8_K, invalid half, signed/subnormal half and zero row\n";
}
