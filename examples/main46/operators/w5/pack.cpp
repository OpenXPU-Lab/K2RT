/* SPDX-License-Identifier: Apache-2.0 */
#include "pack.h"

#include <cstring>

namespace {
constexpr size_t tile_width = 32, groups_per_block = 8;
constexpr size_t header_stride = 16;

template<unsigned Bits> struct Block {
    static_assert(Bits == 4 || Bits == 5);
    static constexpr size_t codes_offset = header_stride + (Bits == 5 ? tile_width : 0);
    static constexpr size_t raw_stride = codes_offset + 128;
    static constexpr unsigned max_code = (1U << Bits) - 1U;
};

bool contains_extent(const void *p, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    return address != 0 && bytes <= UINTPTR_MAX - address;
}

bool disjoint(const void *a, size_t a_size, const void *b, size_t b_size) {
    const auto x = reinterpret_cast<uintptr_t>(a);
    const auto y = reinterpret_cast<uintptr_t>(b);
    return x < y ? y - x >= a_size : x - y >= b_size;
}

template<unsigned Bits>
bool valid(uint32_t k, uint32_t n, const void *raw, size_t raw_bytes,
           const void *w, size_t w_bytes, const void *header, size_t header_bytes) {
    const bool out_shape = k == 4096 && n == 2048;
    const bool qkvz_shape = Bits == 5 && k == 2048 && n == 12288;
    if (!out_shape && !qkvz_shape) return false;
    const size_t blocks = static_cast<size_t>(n) * (k / 256);
    return raw_bytes == blocks * Block<Bits>::raw_stride && w_bytes == static_cast<size_t>(n) * k
        && header_bytes == blocks * header_stride && contains_extent(raw, raw_bytes)
        && contains_extent(w, w_bytes) && contains_extent(header, header_bytes)
        && disjoint(raw, raw_bytes, w, w_bytes) && disjoint(raw, raw_bytes, header, header_bytes)
        && disjoint(w, w_bytes, header, header_bytes);
}

template<unsigned Bits>
int pack(uint32_t k, uint32_t n, const void *raw, size_t raw_bytes,
                                  void *w, size_t w_bytes, void *header, size_t header_bytes) {
    if (!valid<Bits>(k, n, raw, raw_bytes, w, w_bytes, header, header_bytes)) return -1;
    const auto *input = static_cast<const unsigned char *>(raw);
    auto *digits = static_cast<unsigned char *>(w);
    auto *headers = static_cast<unsigned char *>(header);
    const size_t blocks = k / 256;
    for (size_t tile = 0; tile < n / tile_width; ++tile) {
        for (size_t block = 0; block < blocks; ++block) {
            for (size_t lane = 0; lane < tile_width; ++lane) {
                const size_t index = (tile * tile_width + lane) * blocks + block;
                const auto *record = input + index * Block<Bits>::raw_stride;
                std::memcpy(headers + index * header_stride, record, header_stride);
                for (size_t group = 0; group < groups_per_block; ++group) {
                    const size_t panel = (tile * blocks + block) * groups_per_block + group;
                    auto *dest = digits + panel * tile_width * tile_width + lane;
                    const auto *low = record + Block<Bits>::codes_offset + group / 2 * tile_width;
                    for (size_t col = 0; col < tile_width; ++col) {
                        const unsigned nibble = (low[col] >> (4 * (group % 2))) & 15U;
                        unsigned code = nibble;
                        if constexpr (Bits == 5) {
                            const unsigned high = (record[header_stride + col] >> group) & 1U;
                            code |= high << 4;
                        }
                        dest[col * tile_width] = static_cast<unsigned char>(code);
                    }
                }
            }
        }
    }
    return 0;
}

template<unsigned Bits>
int unpack(uint32_t k, uint32_t n, const void *w, size_t w_bytes,
                                    const void *header, size_t header_bytes, void *raw, size_t raw_bytes) {
    if (!valid<Bits>(k, n, raw, raw_bytes, w, w_bytes, header, header_bytes)) return -1;
    const auto *digits = static_cast<const unsigned char *>(w);
    for (size_t i = 0; i < w_bytes; ++i) {
        if (digits[i] > Block<Bits>::max_code) return -1;
    }
    const auto *headers = static_cast<const unsigned char *>(header);
    auto *output = static_cast<unsigned char *>(raw);
    const size_t blocks = k / 256;
    for (size_t tile = 0; tile < n / tile_width; ++tile) {
        for (size_t block = 0; block < blocks; ++block) {
            for (size_t lane = 0; lane < tile_width; ++lane) {
                const size_t index = (tile * tile_width + lane) * blocks + block;
                auto *record = output + index * Block<Bits>::raw_stride;
                std::memcpy(record, headers + index * header_stride, header_stride);
                std::memset(record + header_stride, 0, Block<Bits>::raw_stride - header_stride);
                for (size_t group = 0; group < groups_per_block; ++group) {
                    const size_t panel = (tile * blocks + block) * groups_per_block + group;
                    const auto *src = digits + panel * tile_width * tile_width + lane;
                    auto *low = record + Block<Bits>::codes_offset + group / 2 * tile_width;
                    for (size_t col = 0; col < tile_width; ++col) {
                        const unsigned code = src[col * tile_width];
                        low[col] |= static_cast<unsigned char>((code & 15U) << (4 * (group % 2)));
                        if constexpr (Bits == 5) {
                            record[header_stride + col] |= static_cast<unsigned char>((code >> 4) << group);
                        }
                    }
                }
            }
        }
    }
    return 0;
}
} // namespace

extern "C" int k2rt46_pack_q5k_w8(uint32_t k, uint32_t n, const void *raw, size_t raw_bytes,
                                  void *w, size_t w_bytes, void *header, size_t header_bytes) {
    return pack<5>(k, n, raw, raw_bytes, w, w_bytes, header, header_bytes);
}

extern "C" int k2rt46_unpack_q5k_w8(uint32_t k, uint32_t n, const void *w, size_t w_bytes,
                                    const void *header, size_t header_bytes, void *raw, size_t raw_bytes) {
    return unpack<5>(k, n, w, w_bytes, header, header_bytes, raw, raw_bytes);
}

extern "C" int k2rt46_pack_q4k_out_w8(uint32_t k, uint32_t n, const void *raw, size_t raw_bytes,
                                  void *w, size_t w_bytes, void *header, size_t header_bytes) {
    return pack<4>(k, n, raw, raw_bytes, w, w_bytes, header, header_bytes);
}

extern "C" int k2rt46_unpack_q4k_out_w8(uint32_t k, uint32_t n, const void *w, size_t w_bytes,
                                    const void *header, size_t header_bytes, void *raw, size_t raw_bytes) {
    return unpack<4>(k, n, w, w_bytes, header, header_bytes, raw, raw_bytes);
}
