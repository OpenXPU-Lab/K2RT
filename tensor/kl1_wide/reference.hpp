#pragma once

#include "../kl1_stacked/reference.hpp"

namespace wide_reference {
using stacked_reference::Data;
using stacked_reference::mix;
using stacked_reference::products_order;

struct Shape {
    unsigned n, m, terms;
    unsigned width() const { return 3 * n; }
    size_t word(unsigned a, unsigned row, unsigned w, unsigned column) const {
        return (size_t(a) * 32 + row) * width() + w * n + column;
    }
};

struct Fixture {
    Shape s;
    Data p, am, wm, expected;

    explicit Fixture(Shape shape) : s(shape), p(3 * 32 * size_t(s.width())), am(48), wm(48), expected(size_t(s.m) * s.n) {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        std::fill_n(p.get(), p.count, nan);
        std::fill_n(am.get(), am.count, nan);
        std::fill_n(wm.get(), wm.count, nan);
        am[0] = 15.3214f; am[16] = 0.0610311f; am[32] = 0.000223192f;
        wm[0] = 0.40832f; wm[16] = 0.00137412f; wm[32] = 0.0000088192f;
        for (unsigned t = 0; t < s.terms; ++t) {
            const auto a = products_order[t][0], w = products_order[t][1];
            for (unsigned row = 0; row < s.m; ++row) {
                for (unsigned col = 0; col < s.n; ++col) {
                    const uint32_t seed = t * 0x16b15b23u + row * 0xa5c2a2d7u + col;
                    p[s.word(a, row, w, col)] = float(int(mix(seed + 225679u) % (1u << 25)) - (1 << 24));
                }
            }
        }
        for (unsigned row = 0; row < s.m; ++row) {
            for (unsigned col = 0; col < s.n; ++col) {
                float result = 0.f;
                for (unsigned t = 0; t < s.terms; ++t) {
                    const auto a = products_order[t][0], w = products_order[t][1];
                    const float sa = am[a * 16] / 127.0f, sw = wm[w * 16] / 127.0f;
                    const float value = p[s.word(a, row, w, col)] * (sa * sw);
                    result = t == 0 ? value : result + value;
                }
                expected[row * s.n + col] = result;
            }
        }
    }
};
}
