// Included after the reference packer in matrix_c.cpp's anonymous namespace.

struct DualSeenScale {
    uint16_t half;
    std::array<uint8_t, 256> seen{};
    size_t first_pair = 0;
};

struct DualPair {
    double residual;
    unsigned magnitude;
    int high = 0;
};

struct DualSignedCodes {
    std::array<uint16_t, 256> normal, inverted;

    // Only bytes present in the input, and their sign counterparts, are read.
    DualSignedCodes() noexcept {}
};

int dual_round(double ratio) {
    const double magnitude = std::abs(ratio);
    const int whole = static_cast<int>(magnitude);
    const int rounded = whole + (magnitude - whole >= 0.5);
    return ratio < 0 ? -rounded : rounded;
}

uint16_t dual_code(int high, int low) {
    return static_cast<uint16_t>(static_cast<uint8_t>(high)) |
           (static_cast<uint16_t>(static_cast<uint8_t>(low)) << 8);
}

int pack_dual_fast(const uint8_t *source, size_t bytes, size_t elements, int8_t *out) {
    std::vector<uint16_t> index_by_half(finite_half_count);
    std::vector<DualSeenScale> scales;
    const size_t blocks = bytes / block_bytes;
    // Bound the signed lookup to about 4 MiB. Let the reference handle
    // high-entropy scales before doing two complete source scans.
    constexpr size_t dense_limit = 4096;
    scales.reserve(blocks < dense_limit ? blocks : dense_limit);
    const auto *end = source + bytes;
    for (auto *block = source; block != end; block += block_bytes) {
        const unsigned half = half_bits(block) & 0x7fff;
        if (half >= finite_half_count) return K2RT_INVALID;
        auto &index = index_by_half[half];
        if (!index) {
            if (scales.size() == dense_limit) return K2RT_UNSUPPORTED;
            scales.push_back({static_cast<uint16_t>(half)});
            index = static_cast<uint16_t>(scales.size());
        }
        auto &seen = scales[index - 1].seen;
        for (size_t i = 0; i < block_codes; ++i) seen[block[2 + i]] = 1;
    }

    std::vector<DualPair> pairs;
    const size_t max_pairs = scales.size() * 128;
    pairs.reserve(elements < max_pairs ? elements : max_pairs);
    float peak = 0;
    for (auto &scale : scales) {
        scale.first_pair = pairs.size();
        const double value = positive_half(scale.half);
        for (unsigned m = 1; m <= 128; ++m)
            if (scale.seen[m] | scale.seen[256 - m]) pairs.push_back({m * value, m});
        if (pairs.size() != scale.first_pair) {
            const float maximum = static_cast<float>(pairs.back().residual);
            if (peak < maximum) peak = maximum;
        }
    }
    if (peak == 0.0f) peak = 1.0f;
    // This ABI uses double steps, unlike the three-plane packer.
    const double high_step = double(peak) / 127.0;
    double peak_residual = 0;
    for (auto &pair : pairs) {
        pair.high = dual_round(pair.residual / high_step);
        pair.residual -= pair.high * high_step;
        const double magnitude = std::abs(pair.residual);
        if (peak_residual < magnitude) peak_residual = magnitude;
    }
    float low_peak = static_cast<float>(peak_residual);
    if (double(low_peak) < peak_residual)
        low_peak = std::nextafter(low_peak, std::numeric_limits<float>::infinity());
    if (low_peak == 0.0f) low_peak = 1.0f;
    const double low_step = double(low_peak) / 127.0;

    std::vector<DualSignedCodes> lookup(scales.size());
    for (size_t i = 0; i < scales.size(); ++i) {
        auto &table = lookup[i];
        table.normal[0] = table.inverted[0] = 0;
        const size_t stop = i + 1 < scales.size() ? scales[i + 1].first_pair : pairs.size();
        for (size_t j = scales[i].first_pair; j < stop; ++j) {
            const auto &pair = pairs[j];
            const unsigned m = pair.magnitude;
            const int low = dual_round(pair.residual / low_step);
            const uint16_t positive = dual_code(pair.high, low);
            const uint16_t negative = dual_code(-pair.high, -low);
            table.normal[m] = table.inverted[256 - m] = positive;
            // Raw byte 128 denotes -128, so its negative mapping wins.
            table.normal[256 - m] = table.inverted[m] = negative;
            if (m == 128) table.inverted[m] = positive;
        }
    }

    auto *high = reinterpret_cast<uint8_t *>(out);
    auto *low = high + elements;
    for (auto *block = source; block != end; block += block_bytes, high += block_codes, low += block_codes) {
        const unsigned bits = half_bits(block);
        const auto &row = lookup[index_by_half[bits & 0x7fff] - 1];
        const auto &codes = bits & 0x8000 ? row.inverted : row.normal;
        for (size_t i = 0; i < block_codes; ++i) {
            const uint16_t packed = codes[block[2 + i]];
            high[i] = static_cast<uint8_t>(packed);
            low[i] = static_cast<uint8_t>(packed >> 8);
        }
    }
    store_maximum(out + 2 * elements, peak);
    store_maximum(out + 2 * elements + slot_bytes, low_peak);
    return K2RT_OK;
}
