/* SPDX-License-Identifier: Apache-2.0 */
#define ENTRY host_iq4xs
#include "iq4xs_m1.xpu"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

constexpr unsigned max_n = 12288;
static constexpr signed char host_lut[] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
alignas(64) static unsigned char raw[max_n*row_bytes], activation[xbytes];
alignas(64) static float y_storage[max_n+32];
static float *const y = y_storage+16;
static std::array<unsigned,max_n*row_bytes/64> reads;
static std::array<unsigned,max_n*4/64> writes;

template<class T> static std::vector<T> read(const std::string &path,unsigned n) {
    std::ifstream in(path,std::ios::binary);
    std::vector<T> data(n);
    assert(in.read(reinterpret_cast<char *>(data.data()),n*sizeof(T)));
    assert(in.peek() == std::char_traits<char>::eof());
    return data;
}

static float host_half(unsigned bits) {
    const int exp = (bits >> 10) & 31U, frac = bits & 1023U;
    assert(exp < 31);
    const float val = std::ldexp(exp ? frac+1024 : frac,exp ? exp-25 : -24);
    return bits & 32768U ? -val : val;
}

static float scalar(const unsigned char *w,const int *integer_gold) {
    float acc = 0.0f;
    for (unsigned b = 0; b < 8; ++b) {
        const auto *wb = w + b*136;
        const auto *x = activation + b*320;
        const unsigned meta = wb[2]+256U*wb[3];
        int by_value = 0;
        for (unsigned i = 0; i < 256; ++i) {
            const unsigned group = i/32, lane = i%32;
            const unsigned encoded = wb[8+group*16+lane%16];
            const unsigned nibble = lane < 16 ? encoded%16 : encoded/16;
            const int lows = group%2 ? wb[4+group/2]/16 : wb[4+group/2]%16;
            const int scale = lows+16*((meta >> (2*group))%4)-32;
            const int q = x[4+i] < 128 ? x[4+i] : x[4+i]-256;
            by_value += scale*host_lut[nibble]*q;
        }
        assert(by_value == dot_block(wb,reinterpret_cast<const signed char *>(x+4),host_lut));
        if (integer_gold) assert(by_value == integer_gold[b]);
        float dx;
        std::memcpy(&dx,x,4);
        const float scale = host_half(wb[0]+256U*wb[1])*dx;
        const float term = scale*static_cast<float>(by_value);
        acc = acc + term;
    }
    return acc == 0 ? 0.0f : acc;
}

static void run(unsigned n,const unsigned char *w = raw,const unsigned char *x = activation,
                float *out = y,unsigned k = fixed_k) {
    std::fill(y_storage,y_storage+max_n+32,42.0f);
    reads.fill(0); writes.fill(0);
    rows12::w = {reinterpret_cast<uintptr_t>(w),n*row_bytes};
    rows12::x = {reinterpret_cast<uintptr_t>(activation),xbytes};
    rows12::y = {reinterpret_cast<uintptr_t>(y),n*4};
    rows12::read_hits = reads.data(); rows12::write_hits = writes.data();
    rows12::calls_read_w = rows12::calls_read_x = rows12::calls_write = 0;
    for (rows12::lane = 0; rows12::lane < 64; ++rows12::lane) host_iq4xs(w,x,out,k,n);
    for (unsigned i = 0; i < 16; ++i) assert(y_storage[i] == 42.0f && y[max_n+i] == 42.0f);
    for (unsigned i = n; i < max_n; ++i) assert(y[i] == 42.0f);
}

static void valid(unsigned n,const unsigned char *w,const float *gold,const int *sums) {
    run(n,w);
    assert(rows12::calls_read_w == n/8 && rows12::calls_read_x == std::min(n/16,64U));
    assert(rows12::calls_write == n/16);
    for (unsigned i = 0; i < n*row_bytes/64; ++i) assert(reads[i] == 1);
    for (unsigned i = 0; i < n/16; ++i) assert(writes[i] == 1);
    for (unsigned i = 0; i < n; ++i) {
        const float expected = scalar(w+i*row_bytes,sums ? sums+i*8 : nullptr);
        assert(rows12::word(y[i]) == rows12::word(expected));
        if (gold) assert(rows12::word(y[i]) == rows12::word(gold[i]));
    }
}

static void no_dma() {
    assert(rows12::calls_read_w == 0 && rows12::calls_read_x == 0 && rows12::calls_write == 0);
    for (float a : y_storage) assert(a == 42.0f);
}

static void bad_x(unsigned byte,unsigned char value) {
    const auto original = activation[byte];
    activation[byte] = value;
    run(512);
    assert(rows12::calls_read_w == 0 && rows12::calls_read_x == 32 && rows12::calls_write == 32);
    for (unsigned i = 0; i < 512; ++i) assert(rows12::word(y[i]) == qnan);
    activation[byte] = original;
}

static void bounds() {
    run(16); no_dma();
    run(512,raw,activation,y,1792); no_dma();
    run(512,raw+1); no_dma();
    run(512,raw,activation+1); no_dma();
    run(512,raw,activation,y+1); no_dma();
    run(512,nullptr); no_dma();
    run(512,raw,raw); no_dma();
    run(512,raw,activation,reinterpret_cast<float *>(raw)); no_dma();
    bad_x(4,128);
    bad_x(260,activation[260]^1);
    bad_x(292,1);
    const auto saved = u16(activation+2);
    activation[2] = 0x80;
    bad_x(3,0x7f);
    activation[2] = saved & 255U;
    activation[3] = saved >> 8;
    const unsigned absent = 511*row_bytes+7*wblock;
    const auto orig = u16(raw+absent);
    raw[absent] = 1; raw[absent+1] = 0x7e;
    run(512);
    assert(rows12::word(y[511]) == qnan);
    for (unsigned row = 0; row < 511; ++row) assert(rows12::word(y[row]) == rows12::word(scalar(raw+row*row_bytes,nullptr)));
    raw[absent] = orig & 255U; raw[absent+1] = orig >> 8;

    const int shifts[] = {1<<24,1<<25,1<<26,132128700};
    for (int base : shifts) for (int i = base-63; i <= base+63; ++i) {
        assert(rows12::word(int_to_float(i)) == rows12::word(static_cast<float>(i)));
        assert(rows12::word(int_to_float(-i)) == rows12::word(static_cast<float>(-i)));
    }
    // Maximum magnitude through the real dot loop, both signs and tie boundaries.
    std::memset(raw,0,512*row_bytes);
    std::memset(activation,0,xbytes);
    for (unsigned b = 0; b < 8; ++b) {
        const unsigned gain = b == 0 ? 0xbfc00000U : 0x3f800000U;
        auto *x = activation+b*320;
        std::memcpy(x,&gain,4);
        std::fill(x+4,x+260,127);
        for (unsigned i = 0; i < 16; ++i) {
            const unsigned sum = 127U*16U;
            x[260+2*i] = sum & 255U; x[261+2*i] = sum >> 8;
        }
        assert(dot_block(raw+b*136,reinterpret_cast<const signed char *>(x+4),host_lut) == 132128768);
    }
    for (unsigned row = 0; row < 512; ++row) for (unsigned b = 0; b < 8; ++b) {
        auto *p = raw+row*row_bytes+b*wblock;
        p[0] = row%3 == 0 ? 0 : 1;
        p[1] = row%3 == 2 ? 0x80 : 0;
        if (row%2) std::fill(p+2,p+8,255);
    }
    valid(512,raw,nullptr,nullptr);
    std::memset(activation,0,xbytes);
    valid(512,raw,nullptr,nullptr);
    for (unsigned i = 0; i < 512; ++i) assert(rows12::word(y[i]) == 0);
    std::cout << "PASS sector coverage, guards, illegal requests, Q8_K metadata, half boundaries and large int32 rounding\n";
}

int main(int argc,char **argv) {
    assert(argc == 3);
    const std::string fixture = argv[1], full_w = argv[2];
    const auto full = read<unsigned char>(full_w,max_n*row_bytes);
    std::copy(full.begin(),full.end(),raw);
    for (unsigned step : {1U,2U,3U}) {
        const auto folder = fixture+"/s"+std::to_string(step)+"/";
        const auto x = read<unsigned char>(folder+"x.q8k-pad320",xbytes);
        std::copy(x.begin(),x.end(),activation);
        const auto full_gold = read<float>(folder+"y-12288.ordered.f32",max_n);
        valid(max_n,raw,full_gold.data(),nullptr);
        const auto ggml = read<float>(folder+"y-12288.ggml.f32",max_n);
        const auto captured = read<float>(folder+"z-capture.f32",4096);
        assert(!std::memcmp(ggml.data()+8192,captured.data(),4096*4));
        for (unsigned start : {0U,8192U}) {
            const auto stem = "-start"+std::to_string(start)+"-n512";
            const auto slice_gold = read<float>(folder+"y"+stem+".ordered.f32",512);
            const auto sums = read<int>(folder+"s"+stem+".i32",512*8);
            valid(512,raw+start*row_bytes,slice_gold.data(),sums.data());
        }
        std::cout << "t02 step " << step << ": 13312 words match ordered gold; 106496 integer blocks match scalar; "
                  << "8192 stored per-slice sums match and 4096 GGML Z words match capture\n";
    }
    bounds();
}
