#include "pack.h"

#include <cstddef>
#include <cstring>

namespace main41 {
namespace {

constexpr std::size_t block_bytes = 110;
constexpr std::size_t tile_rows = 32;
constexpr std::size_t tile_bytes = block_bytes * tile_rows;
constexpr std::size_t matrix_bytes = 450560;

std::uint64_t field(const std::uint8_t* row, unsigned group) {
    const auto grid_high = (row[66 + group / 8] >> (group % 8)) & 1u;
    const auto sign = (row[74 + group / 2] >> (4 * (group % 2))) & 15u;
    return row[2 + group] | (grid_high << 8) | (sign << 9);
}

std::uint64_t pack_four(const std::uint8_t* row, std::size_t stride, unsigned group) {
    return field(row, group) | (field(row + stride, group) << 13) |
           (field(row + 2 * stride, group) << 26) | (field(row + 3 * stride, group) << 39);
}

void store_eight(std::uint8_t* out, std::uint64_t low, std::uint64_t high) {
    const std::uint64_t first = low | (high << 52);
    const auto next = static_cast<std::uint32_t>(high >> 12);
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    std::memcpy(out, &first, sizeof(first));
    std::memcpy(out + sizeof(first), &next, sizeof(next));
#else
    for (unsigned i = 0; i != 8; ++i) out[i] = static_cast<std::uint8_t>(first >> (8 * i));
    for (unsigned i = 0; i != 4; ++i) out[8 + i] = static_cast<std::uint8_t>(next >> (8 * i));
#endif
    out[12] = static_cast<std::uint8_t>(high >> 44);
}

bool valid_scales(const std::uint8_t* src) {
    for (std::size_t at = 0; at != matrix_bytes; at += block_bytes) {
        const unsigned magnitude = src[at] | ((src[at + 1] & 0x7fu) << 8);
        if (magnitude > 0x53ff) return false;
    }
    return true;
}

}  // namespace

bool pack13(const std::uint8_t* src, std::uint8_t* dst, unsigned k, unsigned n) noexcept {
    if (!src || !dst || !((k == 2048 && n == 512) || (k == 512 && n == 2048))) return false;
    const auto source = reinterpret_cast<std::uintptr_t>(src);
    const auto target = reinterpret_cast<std::uintptr_t>(dst);
    const auto distance = source < target ? target - source : source - target;
    if (distance < matrix_bytes || !valid_scales(src)) return false;

    const std::size_t blocks = k / 256;
    const std::size_t stride = blocks * block_bytes;
    for (unsigned tile_row = 0; tile_row != n; tile_row += tile_rows) {
        for (std::size_t block = 0; block != blocks; ++block, dst += tile_bytes) {
            const auto* input = src + tile_row * stride + block * block_bytes;
            for (std::size_t row = 0; row != tile_rows; ++row) {
                const auto* r = input + row * stride;
                dst[2 * row] = r[0];
                dst[2 * row + 1] = r[1];
                for (std::size_t j = 0; j != 4; ++j) dst[64 + 32 * j + row] = r[106 + j];
            }
            for (unsigned group = 0; group != 64; ++group) {
                auto* out = dst + 192 + 52 * group;
                for (std::size_t row = 0; row != tile_rows; row += 8, out += 13) {
                    const auto* r = input + row * stride;
                    store_eight(out, pack_four(r, stride, group), pack_four(r + 4 * stride, stride, group));
                }
            }
        }
    }
    return true;
}

}  // namespace main41
