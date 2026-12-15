/* SPDX-License-Identifier: Apache-2.0 */
#include "pack.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
using Byte = unsigned char;
constexpr unsigned k = K2RT44_Q6_OUT_K, n = K2RT44_Q6_OUT_N, blocks = k / 256;
constexpr unsigned raw_bytes = K2RT44_Q6_OUT_RAW_BYTES, w_bytes = K2RT44_Q6_OUT_W_BYTES;
constexpr unsigned s_bytes = K2RT44_Q6_OUT_SCALE_BYTES;
constexpr unsigned tail = 64;

struct Factor { unsigned bits; float value; };
const Factor factors[] = {
    {0x0000, 0.0f}, {0x8000, -0.0f}, {0x0001, 0x1p-24f}, {0x83ff, -0x1.ff8p-15f},
    {0x0400, 0x1p-14f}, {0xbc00, -1.0f}, {0x3c00, 1.0f}, {0x7bff, 65504.0f},
};

unsigned unsigned_code(unsigned row, unsigned block, unsigned index) {
    return (row * 11 + block * 39 + index * 47 + (index >> 5) * 9) % 64;
}
int signed_scale(unsigned row, unsigned block, unsigned group) {
    return int((row * 7 + block * 13 + group * 31) % 256) - 128;
}
const Factor &factor(unsigned row, unsigned block) {
    return factors[(row * 5 + block * 3) % 8];
}
uint32_t le_bits(const Byte *at) {
    return uint32_t(at[0]) | uint32_t(at[1]) << 8 | uint32_t(at[2]) << 16 | uint32_t(at[3]) << 24;
}
}  // namespace

int main() {
    std::vector<Byte> raw(raw_bytes);
    std::vector<Byte> w(w_bytes + tail, 0xCC), scale(s_bytes + tail, 0xD5);
    for (unsigned row = 0; row < n; ++row) {
        for (unsigned block = 0; block < blocks; ++block) {
            auto *dst = raw.data() + (row * blocks + block) * 210;
            for (unsigned half = 0; half < 2; ++half) {
                for (unsigned col = 0; col < 32; ++col) {
                    unsigned upper = 0;
                    for (unsigned quarter = 0; quarter < 4; ++quarter) {
                        const unsigned q = unsigned_code(row, block, half * 128 + quarter * 32 + col);
                        const unsigned location = half * 64 + col + (quarter & 1U) * 32;
                        dst[location] |= static_cast<Byte>((q % 16) << (quarter < 2 ? 0 : 4));
                        upper |= (q / 16) << (quarter * 2);
                    }
                    dst[128 + half * 32 + col] = static_cast<Byte>(upper);
                }
            }
            for (unsigned group = 0; group < 16; ++group)
                dst[192 + group] = static_cast<Byte>(signed_scale(row, block, group));
            const auto f = factor(row, block);
            dst[208] = static_cast<Byte>(f.bits);
            dst[209] = static_cast<Byte>(f.bits >> 8);
        }
    }
    assert(k2rt44_pack_q6k_out_onchip(raw.data(),raw_bytes,w.data(),w_bytes,scale.data(),s_bytes) == 0);
    size_t weight_at = 0, scale_at = 0;
    for (unsigned tile = 0; tile < n / 32; ++tile) {
        for (unsigned group = 0; group < k / 16; ++group) {
            const unsigned block = group / 16, sub = group % 16;
            for (unsigned lane = 0; lane < 32; ++lane) {
                const unsigned row = tile * 32 + lane;
                const float f = factor(row, block).value * signed_scale(row, block, sub);
                uint32_t expected;
                std::memcpy(&expected,&f,4);
                assert(le_bits(scale.data() + scale_at) == expected);
                scale_at += 4;
            }
            for (unsigned index = 0; index < 16; ++index) {
                for (unsigned lane = 0; lane < 32; ++lane) {
                    const unsigned row = tile * 32 + lane;
                    const unsigned expected = unsigned_code(row, block, sub * 16 + index);
                    assert(w[weight_at++] == static_cast<Byte>(int(expected)-32));
                }
            }
        }
    }
    assert(weight_at == w_bytes && scale_at == s_bytes);
    for (unsigned i = 0; i < tail; ++i) {
        assert(w[w_bytes + i] == 0xCC);
        assert(scale[s_bytes + i] == 0xD5);
    }
    const auto old_w = w, old_scale = scale;
    assert(k2rt44_pack_q6k_out_onchip(nullptr,raw_bytes,w.data(),w_bytes,scale.data(),s_bytes) == -1);
    assert(k2rt44_pack_q6k_out_onchip(raw.data(),raw_bytes-1,w.data(),w_bytes,scale.data(),s_bytes) == -1);
    assert(k2rt44_pack_q6k_out_onchip(raw.data(),raw_bytes,w.data(),w_bytes+1,scale.data(),s_bytes) == -1);
    assert(k2rt44_pack_q6k_out_onchip(raw.data(),raw_bytes,w.data(),w_bytes,scale.data(),s_bytes-1) == -1);
    assert(k2rt44_pack_q6k_out_onchip(raw.data(),raw_bytes,raw.data()+64,w_bytes,scale.data(),s_bytes) == -1);
    assert(k2rt44_pack_q6k_out_onchip(raw.data(),raw_bytes,w.data(),w_bytes,raw.data()+64,s_bytes) == -1);
    assert(k2rt44_pack_q6k_out_onchip(raw.data(),raw_bytes,w.data(),w_bytes,w.data()+64,s_bytes) == -1);
    const void *overflowing = reinterpret_cast<const void *>(UINTPTR_MAX - 128);
    assert(k2rt44_pack_q6k_out_onchip(overflowing,raw_bytes,w.data(),w_bytes,scale.data(),s_bytes) == -1);
    for (unsigned high : {0x7cU,0x7eU,0xfcU}) {
        raw.back()=static_cast<Byte>(high);
        assert(k2rt44_pack_q6k_out_onchip(raw.data(),raw_bytes,w.data(),w_bytes,scale.data(),s_bytes) == -1);
    }
    assert(w == old_w && scale == old_scale);
    std::puts("Q6 Out pack exact W8/F32 scale layout, signed half edges, overlap/length/nonfinite rejection passed");
}
