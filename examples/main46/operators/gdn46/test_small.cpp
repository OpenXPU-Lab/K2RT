/* SPDX-License-Identifier: Apache-2.0 */
#define ENTRY bf16_small_host
#include "beta.xpu"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <immintrin.h>

HostGeometry geometry{};
HostTraffic traffic{};
std::vector<HostRegion> readable, writable;

namespace {
alignas(64) unsigned short weights[64 * 2048];
alignas(64) float x[2048], y[64];

void run(unsigned expected) {
    for (unsigned mode : {0U,64U,32768U,32832U}) {
        const auto saved = _mm_getcsr();
        _mm_setcsr((saved & ~(0x8040U | 0x6000U)) | mode);
        std::fill_n(y,64,1.0f);
        traffic = {};
        for (unsigned i = 0; i < 64; ++i) {
            geometry = {i%4,i/4,4,16};
            bf16_small_host(weights,x,y,2048,64);
        }
        _mm_setcsr(saved);
        assert(traffic.writes == 4 && traffic.write_bytes == 256);
        for (float v : y) assert(rows12::word(v) == expected);
    }
}

void single(unsigned in, unsigned weight, unsigned want) {
    x[0] = rows12::value(in);
    for (unsigned i = 0; i < 64; ++i) weights[2048*i] = weight;
    run(want);
}
}

int main() {
    readable = {{weights,sizeof(weights)},{x,sizeof(x)}};
    writable = {{y,sizeof(y)}};
    x[63] = rows12::value(0x414fcfaaU);
    single(0x12d1dc74U,0x3f80,0x12d20000U);
    single(0x12d08000U,0x3f80,0x12d00000U);
    for (unsigned sign : {0U,0x80000000U})
        for (unsigned m=1; m<128; ++m)
            single(sign | (m<<16),0x3f80,sign | (m<<16));
    // Smallest BF16 times 2^-16 becomes one FP32 subnormal quantum.
    single(0x10000,0x3780,1);
    single(0x10000,0x3700,0);
    single(0x30000,0x3700,2);
    single(0x80030000U,0x3700,0x80000002U);
    single(0x10000,0x2780,0);
    single(0x3f800000U,0x277f,0x7fc00000U);
    single(0x47808000U,0x3f80,0x47800000U);
    single(0x47808001U,0x3f80,0x7fc00000U);
    single(0xff800000U,0x3f80,0x7fc00000U);
    single(0xffffffffU,0x3f80,0x7fc00000U);
    std::puts("BF16 rounding, finite domain, FTZ and DAZ checks passed");
}
