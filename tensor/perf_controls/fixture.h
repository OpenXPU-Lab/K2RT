#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace controls {

constexpr size_t guard = 4096;
constexpr uint8_t poison = 0xa5;
constexpr unsigned group_rows = 32, block_cols = 32, tile_cols = 128, qbytes = 34;

inline void require(bool ok, const char *reason) {
    if (!ok) throw std::runtime_error(reason);
}

inline void write(const std::string &path, const uint8_t *data, size_t bytes) {
    std::ofstream out(path, std::ios::binary);
    require(bool(out.write(reinterpret_cast<const char *>(data), bytes)), "write evidence");
    out.close();
    require(bool(out), "close evidence");
}

struct Shape {
    unsigned n, k, t;
    unsigned pitch() const { return n + group_rows; }
    size_t y_bytes() const { return size_t(t) * pitch() * 4; }
    size_t group_count() const { return n / group_rows; }
    size_t tile_count() const { return k / tile_cols; }
};

inline uint32_t mix(uint32_t x) {
    x += 0x9e3779b9u;
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}

inline uint16_t weight_scale(unsigned row, unsigned block) {
    const uint32_t h = mix(row * 131071u + block + 0x1f67de35u);
    const unsigned exponent = (h & 31) ? 6 + (h >> 7) % 11 : 0;
    return uint16_t((h >> 16 & 0x8000u) | exponent << 10 | (h >> 21));
}

inline uint8_t weight_value(unsigned row, unsigned block, unsigned col) {
    return uint8_t(mix(row * 391097u + block * 37u + col + 0xba9e16d5u) >> 24);
}

inline float half_to_float(uint16_t half) {
    const unsigned e = (half >> 10) & 31, f = half & 1023;
    return std::ldexp(float((e ? 1024 : 0) + f) * (half & 32768 ? -1 : 1), e ? int(e) - 25 : -24);
}

struct Fixture {
    const Shape shape;
    const bool repeated;
    std::vector<uint8_t> panel, reuse, decoded, x, expected;

    Fixture(Shape s, bool repeat)
        : shape(s), repeated(repeat), panel(2 * guard + size_t(s.n) * s.k / block_cols * qbytes, poison),
          x(2 * guard + size_t(s.t) * s.k * 4, poison), expected(2 * guard + s.y_bytes(), poison) {
        require(s.n && s.n % group_rows == 0 && s.k && s.k % tile_cols == 0 && s.t && s.t <= 32,
                "fixture shape");
        const unsigned tiles = unsigned(s.tile_count()), blocks = s.k / block_cols;
        constexpr size_t packet = group_rows * (tile_cols / block_cols) * qbytes;
        if (repeat) {
            reuse.assign(2 * guard + s.group_count() * packet, poison);
            decoded.assign(2 * guard + size_t(s.n) * block_cols * 4, poison);
        }
        std::vector<float> weights(size_t(s.n) * s.k), activation(size_t(s.t) * s.k);
        for (unsigned row = 0; row < s.n; ++row) {
            for (unsigned block = 0; block < blocks; ++block) {
                const unsigned src = repeat ? 0 : block;
                const uint16_t scale = weight_scale(row, src);
                const unsigned tile = block / 4, in_tile = block % 4;
                const size_t offset = guard + (size_t(row / group_rows) * tiles + tile) * packet +
                                      (row % group_rows * 4 + in_tile) * qbytes;
                auto *bytes = panel.data() + offset;
                bytes[0] = uint8_t(scale);
                bytes[1] = uint8_t(scale >> 8);
                const float d = half_to_float(scale);
                for (unsigned col = 0; col < block_cols; ++col) {
                    const uint8_t q = weight_value(row, src, col);
                    bytes[2 + col] = q;
                    weights[size_t(row) * s.k + block * block_cols + col] = d * (q < 128 ? int(q) : int(q) - 256);
                }
                if (repeat && tile == 0) {
                    const size_t start = guard + (row / group_rows) * packet + (row % group_rows * 4 + in_tile) * qbytes;
                    std::memcpy(reuse.data() + start, bytes, qbytes);
                    if (block == 0) {
                        std::memcpy(decoded.data() + guard + size_t(row) * block_cols * 4,
                                    weights.data() + size_t(row) * s.k, block_cols * 4);
                    }
                }
            }
        }
        for (size_t i = 0; i < activation.size(); ++i) {
            activation[i] = float(int(mix(uint32_t(i) ^ 0xe2cb159eu) & 2047u) - 1024) / 1024;
        }
        std::memcpy(x.data() + guard, activation.data(), x.size() - 2 * guard);
        for (unsigned token = 0; token < s.t; ++token) {
            for (unsigned row = 0; row < s.n; ++row) {
                float sum = 0.0f;
                for (unsigned column = 0; column < s.k; ++column) {
                    sum += weights[size_t(row) * s.k + column] * activation[size_t(token) * s.k + column];
                }
                if (sum == 0.0f) sum = 0.0f;
                std::memcpy(expected.data() + guard + (size_t(token) * s.pitch() + row) * 4, &sum, 4);
            }
        }
    }

    const std::vector<uint8_t> &encoding(const std::string &kind) const {
        if (kind == "reuse") { require(repeated, "reuse requires repeated fixture"); return reuse; }
        if (kind == "decoded") { require(repeated, "decoded requires repeated fixture"); return decoded; }
        return panel;
    }
};

}  // namespace controls
