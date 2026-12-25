/* SPDX-License-Identifier: Apache-2.0 */
#define ENTRY host_hc_down
#include "hc_down.xpu"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>

alignas(64) static unsigned char raw[weight_bytes], qx[row_bytes];
alignas(64) static float output[stored_n+32];
static float *const y = output+16;
static std::array<unsigned,weight_bytes/64> read_hits;
static std::array<unsigned,output_bytes/64> write_hits;

template<class T> static void exact_read(const std::string &path,T *p,unsigned n) {
    std::ifstream in(path,std::ios::binary);
    assert(in.read(reinterpret_cast<char *>(p),n*sizeof(T)));
    assert(in.peek() == std::char_traits<char>::eof());
}

static float host_half(unsigned bits) {
    const int exp = (bits >> 10) & 31U, frac = bits & 1023U;
    assert(exp < 31);
    const float v = std::ldexp(exp ? frac+1024 : frac,exp ? exp-25 : -24);
    return bits & 32768U ? -v : v;
}

static int host_code(unsigned byte) { return byte < 128 ? int(byte) : int(byte)-256; }

static float scalar(const unsigned char *w, const unsigned char *x, const int *sums) {
    float result = 0.0f;
    for (unsigned b = 0; b < blocks; ++b) {
        const auto *pw = w+b*34, *px = x+b*34;
        int sum = 0;
        for (unsigned i = 2; i < 34; ++i) sum += host_code(pw[i])*host_code(px[i]);
        assert(sum == dot32(reinterpret_cast<const signed char *>(pw+2),
                            reinterpret_cast<const signed char *>(px+2)));
        if (sums) assert(sum == sums[b]);
        const float dw = host_half(pw[0] + 256U*pw[1]), dx = host_half(px[0] + 256U*px[1]);
        const float mul = (dw*dx)*static_cast<float>(sum);
        result = result + mul;
    }
    return result == 0 ? 0 : result;
}

static void reset() {
    std::fill(output,output+stored_n+32,42.0f);
    read_hits.fill(0);
    write_hits.fill(0);
    rows12::w = {reinterpret_cast<uintptr_t>(raw),weight_bytes};
    rows12::x = {reinterpret_cast<uintptr_t>(qx),row_bytes};
    rows12::y = {reinterpret_cast<uintptr_t>(y),output_bytes};
    rows12::read_hits = read_hits.data();
    rows12::write_hits = write_hits.data();
    rows12::calls_read_w = rows12::calls_read_x = rows12::calls_write = 0;
}

static void run(unsigned k = fixed_k,unsigned n = fixed_n,const unsigned char *w = raw,
                const unsigned char *x = qx,float *out = y) {
    reset();
    for (rows12::lane = 0; rows12::lane < 64; ++rows12::lane) host_hc_down(w,x,out,k,n);
    for (unsigned i = 0; i < 16; ++i) assert(output[i] == 42.0f && y[stored_n+i] == 42.0f);
}

static void tail() {
    assert(rows12::calls_write == 17);
    for (unsigned i : write_hits) assert(i == 1);
    for (unsigned i = fixed_n; i < stored_n; ++i) assert(rows12::word(y[i]) == 0);
}

static void valid(const float *gold = nullptr,const int *sums = nullptr) {
    run();
    assert(rows12::calls_read_w == 2*fixed_n && rows12::calls_read_x == 17);
    for (unsigned i : read_hits) assert(i == 1);
    for (unsigned c = 0; c < fixed_n; ++c) {
        const float expect = scalar(raw+c*row_bytes,qx,sums ? sums+c*blocks : nullptr);
        assert(rows12::word(y[c]) == rows12::word(expect));
        if (gold) assert(rows12::word(y[c]) == rows12::word(gold[c]));
    }
    tail();
}

static void illegal() {
    assert(rows12::calls_read_w == 0 && rows12::calls_read_x == 0 && rows12::calls_write == 0);
    for (float v : output) assert(v == 42.0f);
}

static void invalid() {
    run(fixed_k,272); illegal();
    run(fixed_k,256); illegal();
    run(fixed_k/2,fixed_n); illegal();
    run(fixed_k,fixed_n,raw+1); illegal();
    run(fixed_k,fixed_n,raw,qx+1); illegal();
    run(fixed_k,fixed_n,raw,qx,y+1); illegal();
    run(fixed_k,fixed_n,nullptr); illegal();
    run(fixed_k,fixed_n,raw,raw); illegal();
    run(fixed_k,fixed_n,raw,qx,reinterpret_cast<float *>(qx)); illegal();
    run(fixed_k,fixed_n,raw,qx,reinterpret_cast<float *>(raw)); illegal();

    const unsigned xoff = row_bytes-34;
    const auto old_x = u16(qx+xoff);
    qx[xoff] = 0; qx[xoff+1] = 0x7c;
    run();
    assert(rows12::calls_read_w == 0 && rows12::calls_read_x == 17);
    for (unsigned i = 0; i < fixed_n; ++i) assert(rows12::word(y[i]) == qnan);
    tail();
    qx[xoff] = old_x & 255U; qx[xoff+1] = old_x >> 8;

    for (const unsigned offset : {weight_bytes-row_bytes,weight_bytes-34}) {
        const auto old_w = u16(raw+offset);
        raw[offset] = 1; raw[offset+1] = 0x7e;
        run();
        assert(rows12::calls_read_w == (offset < weight_bytes-stripe_bytes ? 519U : 520U));
        assert(rows12::word(y[fixed_n-1]) == qnan);
        for (unsigned i = 0; i < fixed_n-1; ++i)
            assert(rows12::word(y[i]) == rows12::word(scalar(raw+i*row_bytes,qx,nullptr)));
        tail();
        raw[offset] = old_w & 255U; raw[offset+1] = old_w >> 8;
    }
}

static void synthetic(unsigned char *p,unsigned seed) {
    const unsigned gains[] = {0,1,0x8000U,0x8001U,0x3c01U,0x3bffU,0x7bffU,0xe000U};
    for (unsigned b = 0; b < blocks; ++b) {
        const unsigned bits = gains[(b+seed)%8];
        p[34*b] = bits & 255; p[34*b+1] = bits >> 8;
        for (unsigned i = 0; i < 32; ++i) p[34*b+2+i] = (157*seed + 89*i + 35*b) & 255U;
    }
}

int main(int argc,char **argv) {
    assert(argc == 2);
    const std::string fixtures = argv[1];
    exact_read(fixtures+"/hc-down-w.q8_0",raw,weight_bytes);
    for (unsigned step : {1U,2U,3U}) {
        alignas(64) static float gold[fixed_n];
        static int sums[fixed_n*blocks];
        const std::string stem = fixtures+"/step"+std::to_string(step)+"/hc-down-";
        exact_read(stem+"x.q8_0",qx,row_bytes);
        exact_read(stem+"ordered.f32",gold,fixed_n);
        exact_read(stem+"sums.i32",sums,fixed_n*blocks);
        valid(gold,sums);
        std::cout << "t02 step " << step << ": 260 FP32 gold, 66560 integer block sums, 12 positive zero tail, "
                  << "17 X reads, 520 W reads and 17 Y writes exact\n";
    }
    invalid();
    for (unsigned c = 0; c < fixed_n; ++c) synthetic(raw+c*row_bytes,c);
    synthetic(qx,15);
    valid();
    std::memset(qx,0,row_bytes);
    valid();
    for (unsigned i = 0; i < stored_n; ++i) assert(rows12::word(y[i]) == 0);
    std::cout << "PASS DMA sector coverage and guards, no invalid-shape/alias/alignment traffic, and signed/zero/subnormal FP16 controls\n";
}
