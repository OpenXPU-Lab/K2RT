// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace lane_producer {
inline bool pack(const std::uint8_t* source, std::uint8_t* lo, std::uint8_t* hi,
                 std::uint8_t* headers, unsigned k, unsigned n) {
    if (!source || !lo || !hi || !headers ||
        !((k == 2048 && n == 12288) || (k == 4096 && n == 2048))) return false;
    const unsigned blocks = k/256, groups = k/32;
    for (unsigned row=0; row<n; ++row) {
        for (unsigned b=0; b<blocks; ++b) {
            const auto* w=source+(row*blocks+b)*176;
            std::memcpy(headers+(row*blocks+b)*16,w,16);
            for (unsigned g=0; g<8; ++g) {
                const unsigned scale=g<4 ? w[4+g]&63U : (w[8+g]&15U)|((w[g]>>6)<<4);
                for (unsigned pos=0; pos<32; ++pos) {
                    const unsigned q=((w[48+(g/2)*32+pos]>>(4*(g&1)))&15U)|(((w[16+pos]>>g)&1U)<<4);
                    const unsigned value=q*scale;
                    const std::size_t dst=(((row/32)*groups+b*8+pos/4)*32+g*4+pos%4)*32+row%32;
                    lo[dst]=value&15U;
                    hi[dst]=value>>4;
                }
            }
        }
    }
    return true;
}
} // namespace lane_producer
