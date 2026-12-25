/* SPDX-License-Identifier: Apache-2.0 */
#include "pack.h"
#include "../w13/affine.h"
#include <vector>

namespace {
using Byte = unsigned char;
constexpr unsigned blocks = 8, groups = 64, tile = 32;
constexpr size_t header_bytes = size_t(K2RT44_W13EW_N) * blocks * 16;

unsigned half_of_uint(unsigned value) {
    if (!value) return 0;
    unsigned exponent = 0;
    for (unsigned rest = value; rest > 1; rest >>= 1) ++exponent;
    return ((15 + exponent) << 10) | ((value << (10 - exponent)) & 1023);
}
void put_half(Byte *plane, size_t index, unsigned bits) {
    plane[index * 2] = static_cast<Byte>(bits);
    plane[index * 2 + 1] = static_cast<Byte>(bits >> 8);
}
bool distinct(const void *a, size_t an, const void *b, size_t bn) {
    const auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    return x < y ? y - x >= an : x - y >= bn;
}
}  // namespace

extern "C" int32_t k2rt44_pack_q4k_w13_ew(const void *raw, size_t raw_bytes,
                                        void *low, size_t low_bytes, void *metadata, size_t metadata_bytes) try {
    if (raw_bytes != K2RT44_W13EW_RAW_BYTES || low_bytes != K2RT44_W13EW_LOW_BYTES ||
        metadata_bytes != K2RT44_W13EW_METADATA_BYTES) return -1;
    if (!raw || !low || !metadata ||
        !distinct(raw, K2RT44_W13EW_RAW_BYTES, low, K2RT44_W13EW_LOW_BYTES) ||
        !distinct(raw, K2RT44_W13EW_RAW_BYTES, metadata, K2RT44_W13EW_METADATA_BYTES) ||
        !distinct(low, K2RT44_W13EW_LOW_BYTES, metadata, K2RT44_W13EW_METADATA_BYTES)) return -1;
    std::vector<Byte> headers(header_bytes);
    if (k2rt42_pack_affine_w13(4, K2RT44_W13EW_K, low, K2RT44_W13EW_LOW_BYTES, headers.data(), headers.size(),
                               nullptr, 0, raw, K2RT44_W13EW_RAW_BYTES)) return -1;
    constexpr size_t group_plane_bytes = size_t(K2RT44_W13EW_N) * groups * 2;
    constexpr size_t block_plane_bytes = size_t(K2RT44_W13EW_N) * blocks * 2;
    static_assert(2 * (group_plane_bytes + block_plane_bytes) == K2RT44_W13EW_METADATA_BYTES);
    auto *scale = static_cast<Byte *>(metadata);
    auto *minimum = scale + group_plane_bytes;
    auto *factor = minimum + group_plane_bytes;
    auto *factor_min = factor + block_plane_bytes;
    for (unsigned row = 0; row < K2RT44_W13EW_N; ++row) {
        const unsigned tile_index = row / tile, lane = row % tile;
        for (unsigned block = 0; block < blocks; ++block) {
            const auto *header = headers.data() + (row * blocks + block) * 16;
            const size_t block_index = (tile_index * blocks + block) * tile + lane;
            put_half(factor, block_index, header[0] | (unsigned(header[1]) << 8));
            put_half(factor_min, block_index, header[2] | (unsigned(header[3]) << 8));
            for (unsigned group = 0; group < 8; ++group) {
                const unsigned j = group & 3;
                const unsigned upper_scale = header[4 + j], upper_min = header[8 + j], mixed = header[12 + j];
                const unsigned sc = group < 4 ? upper_scale & 63U : (mixed & 15U) | ((upper_scale >> 6) << 4);
                const unsigned mn = group < 4 ? upper_min & 63U : (mixed >> 4) | ((upper_min >> 6) << 4);
                const size_t group_index = (tile_index * groups + block * 8 + group) * tile + lane;
                put_half(scale, group_index, half_of_uint(sc));
                put_half(minimum, group_index, half_of_uint(mn));
            }
        }
    }
    return 0;
} catch (...) {
    return -2;
}
