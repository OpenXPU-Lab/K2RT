#pragma once
#include "../kl1_stacked/reference.hpp"

namespace merge_reference {
using stacked_reference::Data;
constexpr unsigned scale_words = 16, abi_words = 22;

struct Shape {
    unsigned rows, planes, terms;
    std::array<unsigned, 3> widths;
    unsigned columns() const { return widths[0] + widths[1] + widths[2]; }
    bool valid() const {
        const unsigned max = planes == 2 ? 65536 : 43690;
        return rows && rows <= 32 && (planes == 2 ? terms == 6 : planes == 3 && (terms == 6 || terms == 9)) &&
               std::all_of(widths.begin(), widths.end(), [max](unsigned n) { return n && n <= max && n % 32 == 0; }) &&
               columns() <= max;
    }
    unsigned raw_words() const { return (rows == 1 ? 32 : 96) * columns() * planes; }
    unsigned activation_plane(unsigned term) const {
        return planes == 2 ? term / 2 : stacked_reference::products_order[term][0];
    }
    unsigned weight_plane(unsigned term) const {
        return planes == 2 ? term % 2 : stacked_reference::products_order[term][1];
    }
    unsigned preceding(unsigned group) const {
        return group == 0 ? 0 : group == 1 ? widths[0] : widths[0] + widths[1];
    }
    size_t raw_index(unsigned group, unsigned term, unsigned row, unsigned channel) const {
        const unsigned product_row = activation_plane(term) * (rows == 1 ? 1 : 32) + row;
        return size_t(product_row) * planes * columns() + planes * preceding(group) +
               weight_plane(term) * widths[group] + channel;
    }
    size_t output_offset(unsigned group) const { return size_t(preceding(group)) * rows; }
};

struct Fixture {
    Shape shape;
    Data raw, as, ws, output;
    explicit Fixture(Shape s)
        : shape(s), raw(s.raw_words()), as(3 * scale_words), ws(3 * s.planes * scale_words),
          output(s.rows * s.columns()) {
        const auto nan = std::numeric_limits<float>::quiet_NaN();
        std::fill_n(raw.get(), raw.count, nan);
        std::fill_n(as.get(), as.count, nan);
        std::fill_n(ws.get(), ws.count, nan);
        as[0] = 9.875f;
        as[16] = 0.04051173f;
        as[32] = 0.00017125f;
        constexpr float scales[3][3] = {{0.4601221f, 0.002752182f, 0.000007318f},
                                        {0.072484f, 0.0048551f, 0.00001559f},
                                        {1.16213f, 0.000448822f, 0.000002379f}};
        for (unsigned group = 0; group < s.widths.size(); ++group) {
            auto *maxima = ws.get() + group * s.planes * scale_words;
            for (unsigned i = 0; i < s.planes; ++i) maxima[i * scale_words] = scales[group][i];
            auto *expected = output.get() + s.output_offset(group);
            for (unsigned row = 0; row < s.rows; ++row) {
                for (unsigned channel = 0; channel < s.widths[group]; ++channel) {
                    float sum = 0;
                    for (unsigned term = 0; term < s.terms; ++term) {
                        const auto i = s.raw_index(group, term, row, channel);
                        const auto bits = stacked_reference::mix(uint32_t(i * 7717 + term + 916u));
                        raw[i] = static_cast<float>(int(bits % (1u << 25)) - (1 << 24));
                        const float a = as[s.activation_plane(term) * scale_words] / 127.f;
                        const float w = maxima[s.weight_plane(term) * scale_words] / 127.f;
                        const float value = raw[i] * (a * w);
                        sum = term == 0 ? value : sum + value;
                    }
                    expected[row * s.widths[group] + channel] = sum;
                }
            }
        }
    }
};
}
