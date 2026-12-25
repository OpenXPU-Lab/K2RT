// SPDX-License-Identifier: Apache-2.0
#include "iq3xxs.h"
#include <cstdint>
#include <cstring>

namespace {
using byte = std::uint8_t;
constexpr size_t block_bytes = 98;
constexpr size_t tile_bytes = 32 * block_bytes;

bool separate(const void *a, size_t na, const void *b, size_t nb) {
    const auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    if (!x || !y || x > UINTPTR_MAX - na || y > UINTPTR_MAX - nb) return false;
    return x + na <= y || y + nb <= x;
}

bool valid(const byte *src, size_t bytes) {
    if (!src || bytes == 0 || bytes % block_bytes) return false;
    for (size_t i = 0; i < bytes; i += block_bytes)
        if ((src[i + 1] & 0x7c) == 0x7c) return false;
    return true;
}

// N32 rows by K256. Preserve original little-endian d and aux bits.
void convert(const byte *src, byte *dst, unsigned blocks, unsigned rows) {
    for (unsigned row = 0; row < rows; ++row) {
        const unsigned col = row & 31;
        for (unsigned b = 0; b < blocks; ++b, src += block_bytes) {
            byte *tile = dst + ((row / 32) * blocks + b) * tile_bytes;
            std::memcpy(tile + col * 2, src, 2);
            for (unsigned g=0; g<8; ++g)
                std::memcpy(tile + 64 + (32*g+col)*4, src + 66 + 4*g, 4);
            for (unsigned g=0; g<4; ++g)
                std::memcpy(tile + 1088 + (32*g+col)*16, src + 2 + 16*g, 16);
        }
    }
}
} // namespace

extern "C" int k2rt_iq3xxs_tile_pack(const uint8_t *src, size_t bytes, uint32_t k, uint32_t n,
                                     uint8_t *dst, size_t capacity) {
    if (!((k == 2048 && (n == 512 || n == 1024)) || (k == 512 && n == 2048)) ||
        bytes != size_t(k / 256) * n * block_bytes || capacity != bytes ||
        !separate(src, bytes, dst, capacity) || !valid(src, bytes)) return -1;
    convert(src, dst, k / 256, n);
    return 0;
}

extern "C" int k2rt_iq3xxs_tile_pair(const uint8_t *gate, size_t ng, const uint8_t *up, size_t nu,
                                     uint8_t *dst, size_t capacity) {
    if (ng != 401408 || nu != ng || capacity != ng + nu ||
        !separate(gate, ng, dst, capacity) || !separate(up, nu, dst, capacity) ||
        !valid(gate, ng) || !valid(up, nu)) return -1;
    convert(gate, dst, 8, 512);
    convert(up, dst + ng, 8, 512);
    return 0;
}

extern "C" int k2rt_iq3xxs_tile_rom(const uint8_t *grid, size_t bytes, uint8_t *dst, size_t capacity) {
    if (bytes != 1152 || capacity != 1216 || !separate(grid, bytes, dst, capacity)) return -1;
    std::memcpy(dst, grid, bytes);
    for (unsigned i=0; i<64; ++i) dst[bytes+i]=((i/4) >> (i%4) & 1) ? 255 : 0;
    return 0;
}
