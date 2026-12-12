#pragma once

#include "contract.h"
#include "../kl1_stacked/reference.hpp"

namespace rect_reference {
using stacked_reference::Data;
using stacked_reference::mix;

constexpr std::array<unsigned, 6> activation{0, 0, 1, 1, 2, 2};
constexpr std::array<unsigned, 6> weight{0, 1, 0, 1, 0, 1};

struct Shape {
    unsigned n, rows, folds;
    unsigned width() const { return 2 * n * folds; }
    unsigned physical_rows() const { return rows == 1 ? 32 : 3 * 32; }
    size_t word(unsigned a, unsigned w, unsigned column, unsigned row, unsigned fold) const {
        const unsigned source_row = rows == 1 ? a * folds + fold : a * 32 + row;
        return size_t(source_row) * width() + (w * n + column) * folds + fold;
    }
};

struct Fixture {
    const Shape shape;
    Data p, am, wm, expected;
    explicit Fixture(Shape s)
        : shape(s), p(size_t(s.physical_rows()) * s.width()), am(48), wm(32), expected(size_t(s.n) * s.rows) {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        std::fill_n(p.get(), p.count, nan);
        std::fill_n(am.get(), am.count, nan);
        std::fill_n(wm.get(), wm.count, nan);
        am[0] = 9.875f;
        am[16] = 0.04051173f;
        am[32] = 0.00017125f;
        wm[0] = 0.4601221f;
        wm[16] = 0.002752182f;
        for (unsigned row = 0; row < s.rows; ++row) {
            for (unsigned column = 0; column < s.n; ++column) {
                float total = 0.f;
                for (unsigned f = 0; f < s.folds; ++f) {
                    float sum = 0.f;
                    for (unsigned i = 0; i < activation.size(); ++i) {
                        const auto a = activation[i], w = weight[i];
                        const uint32_t seed = (i + 1) * 0x16b15b23u + f * 0xa5c2a2d7u + row * 17797 + column;
                        const int code = int(mix(seed + 167131u) % (1u << 25)) - (1 << 24);
                        auto &raw = p[s.word(a, w, column, row, f)];
                        raw = float(code);
                        const float scale = (am[16 * a] / 127.f) * (wm[16 * w] / 127.f);
                        const float term = raw * scale;
                        sum = i ? sum + term : term;
                    }
                    total = f ? total + sum : sum;
                }
                expected[size_t(row) * s.n + column] = total;
            }
        }
    }
};
}
