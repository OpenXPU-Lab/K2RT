#pragma once

// Included in the anonymous namespace in triple_c.cpp after pack3.

struct Pack3SeenScale {
    uint16_t half;
    std::array<uint8_t, 256> seen{};
    size_t first_pair = 0;
};

struct Pack3Pair {
    double residual;
    uint32_t codes;
    unsigned magnitude;
};

struct Pack3SignedCodes {
    std::array<uint32_t, 256> normal, inverted;

    // The codebook fills both scale signs and both raw signs for every
    // magnitude present in the immutable source before the output pass.
    Pack3SignedCodes() noexcept {}
};

int pack3_round(double ratio) {
    const double absolute = std::abs(ratio);
    const int whole = static_cast<int>(absolute);
    const int rounded = whole + (absolute - whole >= 0.5);
    return ratio < 0 ? -rounded : rounded;
}

uint32_t pack3_invert(uint32_t codes) {
    return ((0U - codes) & 0xffU) |
           ((0U - (codes & 0x00ff00U)) & 0x00ff00U) |
           ((0U - (codes & 0xff0000U)) & 0xff0000U);
}

int pack3_fast(const uint8_t *source, size_t bytes, size_t elements, int8_t *out) {
    std::array<uint16_t, half_count> index_by_half{};
    std::vector<Pack3SeenScale> scales;
    const size_t blocks = bytes / block_bytes;
    constexpr size_t dense_scale_count = half_count * 3 / 4;
    scales.reserve(blocks < dense_scale_count ? blocks : dense_scale_count);
    const auto *end = source + bytes;
    for (auto *block = source; block != end; block += block_bytes) {
        const unsigned half = half_bits(block) & 0x7fff;
        if (half >= half_count) return K2RT_INVALID;
        auto &index = index_by_half[half];
        if (!index) {
            // The legacy magnitude table has better locality for nearly exhaustive scales.
            if (scales.size() == dense_scale_count) return pack3(source, bytes, elements, out);
            scales.push_back({static_cast<uint16_t>(half)});
            index = static_cast<uint16_t>(scales.size());
        }
        auto &seen = scales[index - 1].seen;
        for (size_t i = 0; i < block_codes; ++i) seen[block[2 + i]] = 1;
    }

    std::vector<Pack3Pair> pairs;
    const size_t max_pairs = scales.size() * 128;
    pairs.reserve(elements < max_pairs ? elements : max_pairs);
    double peak = 0;
    for (auto &scale : scales) {
        const double value = positive_half(scale.half);
        scale.first_pair = pairs.size();
        for (unsigned m = 1; m <= 128; ++m) {
            if (!(scale.seen[m] | scale.seen[256 - m])) continue;
            pairs.push_back({m * value, 0, m});
        }
        if (pairs.size() > scale.first_pair && pairs.back().residual > peak) peak = pairs.back().residual;
    }

    std::array<float, planes> maxima{};
    for (unsigned p = 0; p < planes; ++p) {
        float bound = static_cast<float>(peak);
        if (double(bound) < peak) bound = std::nextafter(bound, std::numeric_limits<float>::infinity());
        maxima[p] = bound ? bound : 1.0f;
        const double step = maxima[p] / 127.0f;
        double next_peak = 0;
        for (auto &pair : pairs) {
            // The ceiling scale bounds the finite ratio near [-127, 127].
            // The fractional subtraction in pack3_round is exact in this interval.
            const int code = pack3_round(pair.residual / step);
            if (code < -127 || code > 127) return K2RT_INVALID;
            pair.codes |= (static_cast<unsigned>(code) & 0xffU) << (8 * p);
            if (p + 1 < planes) {
                pair.residual -= code * step;
                const double absolute = std::abs(pair.residual);
                if (absolute > next_peak) next_peak = absolute;
            }
        }
        peak = next_peak;
    }

    std::vector<Pack3SignedCodes> lookup(scales.size());
    for (size_t i = 0; i < scales.size(); ++i) {
        auto &table = lookup[i];
        table.normal[0] = table.inverted[0] = 0;
        const size_t stop = i + 1 < scales.size() ? scales[i + 1].first_pair : pairs.size();
        for (size_t j = scales[i].first_pair; j < stop; ++j) {
            const auto &pair = pairs[j];
            const unsigned m = pair.magnitude;
            const uint32_t negative = pack3_invert(pair.codes);
            table.normal[m] = table.inverted[256 - m] = pair.codes;
            // Raw byte 128 represents -128. Assign its negative mapping last.
            table.normal[256 - m] = table.inverted[m] = negative;
            if (m == 128) table.inverted[m] = pair.codes;
        }
    }

    auto *high = reinterpret_cast<uint8_t *>(out);
    auto *low = high + elements;
    auto *third = low + elements;
    for (auto *block = source; block != end; block += block_bytes, high += block_codes, low += block_codes, third += block_codes) {
        const unsigned bits = half_bits(block);
        const auto &row = lookup[index_by_half[bits & 0x7fff] - 1];
        const auto &codes = bits & 0x8000 ? row.inverted : row.normal;
        for (size_t i = 0; i < block_codes; ++i) {
            const uint32_t packed = codes[block[2 + i]];
            high[i] = static_cast<uint8_t>(packed);
            low[i] = static_cast<uint8_t>(packed >> 8);
            third[i] = static_cast<uint8_t>(packed >> 16);
        }
    }
    for (unsigned p = 0; p < planes; ++p) {
        std::array<float, slot_bytes / sizeof(float)> slot;
        slot.fill(maxima[p]);
        std::memcpy(third + p * slot_bytes, slot.data(), sizeof(slot));
    }
    return K2RT_OK;
}
