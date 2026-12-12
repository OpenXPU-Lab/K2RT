#pragma once

#include "contract.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>

namespace stacked_reference {
constexpr std::array<std::array<unsigned, 2>, 9> products_order{{
    {0, 0}, {0, 1}, {1, 0}, {1, 1}, {0, 2}, {2, 0}, {1, 2}, {2, 1}, {2, 2},
}};

struct Data {
    std::unique_ptr<float, decltype(&std::free)> base;
    const size_t count;

    explicit Data(size_t words)
        : base(static_cast<float *>(std::aligned_alloc(64, words * sizeof(float))), std::free), count(words) {
        if (!base || !words || words % 16) throw std::bad_alloc();
    }
    float *get() const { return base.get(); }
    float &operator[](size_t index) const { return base.get()[index]; }
    size_t bytes() const { return count * sizeof(float); }
};

struct Shape {
    unsigned n, folds, terms;
    unsigned width() const { return 3 * n * folds; }
    size_t word(unsigned activation, unsigned weight, unsigned column, unsigned fold) const {
        return size_t(activation * folds + fold) * width() + (weight * n + column) * folds + fold;
    }
};

inline uint32_t mix(uint32_t value) {
    value ^= value >> 16;
    value *= 0x7feb352du;
    value ^= value >> 15;
    value *= 0x846ca68bu;
    return value ^ (value >> 16);
}

inline float reference_column(const Data &p, const Data &amax, const Data &wmax, Shape shape, unsigned column) {
    float result = 0.f;
    for (unsigned f = 0; f < shape.folds; ++f) {
        float current = 0.f;
        for (unsigned i = 0; i < shape.terms; ++i) {
            const auto a = products_order[i][0], w = products_order[i][1];
            const float step_a = amax[16 * a] / 127.f, step_w = wmax[16 * w] / 127.f;
            const float contribution = p[shape.word(a, w, column, f)] * (step_a * step_w);
            current = i == 0 ? contribution : current + contribution;
        }
        result = f == 0 ? current : result + current;
    }
    return result;
}

struct Fixture {
    const Shape shape;
    Data p, am, wm, expected;

    explicit Fixture(Shape s) : shape(s), p(32 * s.width()), am(48), wm(48), expected(s.n) {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        std::fill_n(p.get(), p.count, nan);
        std::fill_n(am.get(), am.count, nan);
        std::fill_n(wm.get(), wm.count, nan);
        am[0] = 9.875f; am[16] = 0.04051173f; am[32] = 0.00017125f;
        wm[0] = 0.4601221f; wm[16] = 0.002752182f; wm[32] = 0.000007318f;
        for (unsigned t = 0; t < s.terms; ++t) {
            const auto a = products_order[t][0], w = products_order[t][1];
            for (unsigned f = 0; f < s.folds; ++f) {
                for (unsigned col = 0; col < s.n; ++col) {
                    const uint32_t seed = t * 0x16b15b23u + f * 0xa5c2a2d7u + col;
                    const int raw = int(mix(seed + 167131u) % (1u << 25)) - (1 << 24);
                    p[s.word(a, w, col, f)] = static_cast<float>(raw);
                }
            }
        }
        for (unsigned column = 0; column < s.n; ++column)
            expected[column] = reference_column(p, am, wm, s, column);
    }
};
}
