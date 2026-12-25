/* SPDX-License-Identifier: Apache-2.0 */
#define ENTRY bf16_host
#include "bf16_m1.xpu"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>

HostGeometry geometry;
HostTraffic traffic;
std::vector<HostRegion> readable, writable;

constexpr unsigned max_n = 512, guard = 0x5a5a5a5aU;
alignas(64) static unsigned short model[max_n*width], input[width];
alignas(64) static float storage[max_n+32], expected[max_n];
static float *const output = storage+16;

static void read(const std::string &path, void *data, unsigned bytes) {
    std::ifstream source(path, std::ios::binary);
    assert(source.read(static_cast<char *>(data),bytes));
    assert(source.peek() == std::char_traits<char>::eof());
}

static void reset(unsigned n) {
    readable = {{model,n*row_bytes},{input,row_bytes}};
    writable = {{output,n*sizeof(float)}};
    std::fill(std::begin(storage),std::end(storage),rows12::value(guard));
    traffic = {};
}

static void run(unsigned n, bool good_x = true) {
    reset(n);
    for (unsigned i = 64; i > 0; --i) {
        const unsigned lane = i-1;
        geometry = {lane%4,lane/4,4,16};
        bf16_host(model,input,output,width,n);
    }
    assert(traffic.reads == n/tile+(good_x ? n : 0));
    assert(traffic.writes == n/tile);
    assert(traffic.read_bytes == (n/tile+(good_x ? n : 0))*row_bytes);
    assert(traffic.write_bytes == n*sizeof(float));
    for (unsigned i = 0; i < 16; ++i) assert(rows12::word(storage[i]) == guard);
    for (unsigned i = n; i < max_n+16; ++i) assert(rows12::word(output[i]) == guard);
}

static void invalid() {
    const unsigned n = 64;
    reset(n);
    geometry = {0,0,4,16};
    bf16_host(model,input,output,width-1,n);
    bf16_host(model,input,output,width,256);
    bf16_host(model+1,input,output,width,n);
    bf16_host(model,input+1,output,width,n);
    bf16_host(model,input,output+1,width,n);
    bf16_host(nullptr,input,output,width,n);
    bf16_host(model,nullptr,output,width,n);
    bf16_host(model,input,nullptr,width,n);
    bf16_host(model,model+32,output,width,n);
    bf16_host(model,input,reinterpret_cast<float *>(model+32),width,n);
    bf16_host(model,input,reinterpret_cast<float *>(input+32),width,n);
    geometry = {0,0,2,16};
    bf16_host(model,input,output,width,n);
    assert(traffic.reads == 0 && traffic.writes == 0);
    for (float f : storage) assert(rows12::word(f)==guard);
}

static void edges() {
    const unsigned n = 64;
    std::fill(model, model+n*width, static_cast<unsigned short>(0x4780U));
    std::fill(input, input+width, static_cast<unsigned short>(0x4780U));
    run(n);
    for (unsigned i = 0; i < n; ++i) assert(output[i] == 0x1p43f);
    model[width] = 0x7fc0U;
    model[2*width] = 0x0001U;
    run(n);
    for (unsigned i = 0; i < n; ++i) assert(rows12::word(output[i]) == (i == 1 || i == 2 ? qnan : 0x55000000U));
    std::fill(model, model+n*width, static_cast<unsigned short>(0x2780U));
    std::fill(input, input+width, static_cast<unsigned short>(0xa780U));
    run(n);
    for (unsigned i = 0; i < n; ++i) assert(output[i] == -0x1p-85f);
    std::fill(input, input+width, static_cast<unsigned short>(0x8000U));
    run(n);
    for (unsigned i = 0; i < n; ++i) assert(rows12::word(output[i]) == 0);
    for (auto code : {0x277fU,0x4781U,0x7f80U,0x7fc0U,0x0001U}) {
        input[0] = static_cast<unsigned short>(code);
        run(n,false);
        for (unsigned i = 0; i < n; ++i) assert(rows12::word(output[i]) == qnan);
    }
}

int main(int argc, char **argv) {
    assert(argc == 2);
    const std::string root(argv[1]);
    struct Case { const char *name; unsigned n; };
    for (const Case c : {Case{"beta-alpha",64}, {"qsa-key",512}, {"qsa-value",512}, {"index-key",128}, {"index-query",512}}) {
        const std::string name = root+"/"+c.name;
        read(name+"/w.bf16",model,c.n*row_bytes);
        for (unsigned step = 1; step <= 3; ++step) {
            const auto dir = name+"/s"+std::to_string(step);
            read(dir+"/x.bf16",input,row_bytes);
            read(dir+"/y.f32",expected,c.n*sizeof(float));
            run(c.n);
            assert(!std::memcmp(output,expected,c.n*sizeof(float)));
            std::cout << c.name << '\t' << step << '\t' << c.n << '\t' << traffic.read_bytes << '\t' << traffic.write_bytes << '\n';
        }
    }
    invalid();
    edges();
    std::cout << "all shapes, signed zeros, BF16 range and invalid views passed\n";
}
