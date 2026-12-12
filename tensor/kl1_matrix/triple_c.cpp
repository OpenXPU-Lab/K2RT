#include "triple_c.h"
#include "matrix_c.h"
#include "../../include/k2rt.h"

#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

namespace {
constexpr size_t slot_bytes = 64, block_codes = 32, block_bytes = 34;
constexpr unsigned half_count = 0x7c00, planes = 3;
constexpr size_t max_index = std::numeric_limits<int32_t>::max();
static_assert(sizeof(size_t) == 8 && sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

bool weight_shape(uint32_t n, uint32_t k) {
    return n && k && n % 32 == 0 && k % 32 == 0 && k <= max_index / (127 * 127) &&
           size_t(n) * k <= max_index;
}

struct Span {
    uintptr_t begin, end;
};

bool span(const void *pointer, size_t bytes, Span &out) {
    const auto base = reinterpret_cast<uintptr_t>(pointer);
    if (!base || !bytes || bytes > std::numeric_limits<uintptr_t>::max() - base) return false;
    out = {base, base + bytes};
    return true;
}

bool overlap(Span a, Span b) {
    return a.begin < b.end && b.begin < a.end;
}

uint16_t half_bits(const uint8_t *block) {
    return uint16_t(block[0] | (unsigned(block[1]) << 8));
}

double positive_half(uint16_t bits) {
    const unsigned exponent = bits >> 10, fraction = bits & 1023;
    return std::ldexp(double((exponent ? 1024 : 0) + fraction), exponent ? int(exponent) - 25 : -24);
}

unsigned magnitude(unsigned code) {
    return code <= 128 ? code : 256 - code;
}

struct Entry {
    std::array<int8_t, planes> code;
    bool seen;
};
using Codebook = std::array<Entry, 129>;

double residual(double value, const Entry &entry, const std::array<float, planes> &step, unsigned plane) {
    for (unsigned i = 0; i < plane; ++i) value -= double(entry.code[i]) * step[i];
    return value;
}

[[maybe_unused]] int pack3(const uint8_t *source, size_t bytes, size_t elements, int8_t *out) {
    std::vector<Codebook> codebook(half_count);
    std::array<bool, half_count> present{};
    std::vector<uint16_t> scales;
    scales.reserve(half_count);
    const auto *end = source + bytes;
    for (auto *block = source; block != end; block += block_bytes) {
        const auto bits = half_bits(block) & 0x7fff;
        if (unsigned(bits) >= half_count) return K2RT_INVALID;
        if (!present[bits]) {
            scales.push_back(static_cast<uint16_t>(bits));
            present[bits] = true;
        }
        auto &row = codebook[bits];
        for (size_t i = 0; i < block_codes; ++i) row[magnitude(block[2 + i])].seen = true;
    }

    std::array<float, planes> maxima{}, steps{};
    for (unsigned p = 0; p < planes; ++p) {
        double peak = 0;
        for (const uint16_t bits : scales) {
            const double d = positive_half(bits);
            const auto &row = codebook[bits];
            for (unsigned a = 1; a < row.size(); ++a) {
                if (!row[a].seen) continue;
                const double value = std::abs(residual(a * d, row[a], steps, p));
                if (peak < value) peak = value;
            }
        }
        float bound = static_cast<float>(peak);
        if (double(bound) < peak)
            bound = std::nextafter(bound, std::numeric_limits<float>::infinity());
        maxima[p] = bound ? bound : 1.0f;
        steps[p] = maxima[p] / 127.0f;
        for (const uint16_t bits : scales) {
            const double d = positive_half(bits);
            auto &row = codebook[bits];
            for (unsigned a = 1; a < row.size(); ++a) {
                if (!row[a].seen) continue;
                const auto q = std::lround(residual(a * d, row[a], steps, p) / steps[p]);
                if (q < -127 || q > 127) return K2RT_INVALID;
                row[a].code[p] = static_cast<int8_t>(q);
            }
        }
    }

    for (auto *block = source; block != end; block += block_bytes, out += block_codes) {
        const auto bits = half_bits(block);
        const auto &row = codebook[bits & 0x7fff];
        for (size_t i = 0; i < block_codes; ++i) {
            const unsigned q = block[2 + i];
            const int sign = (q ^ (bits >> 8)) & 0x80 ? -1 : 1;
            const auto &entry = row[magnitude(q)];
            out[i] = static_cast<int8_t>(sign * entry.code[0]);
            out[elements + i] = static_cast<int8_t>(sign * entry.code[1]);
            out[2 * elements + i] = static_cast<int8_t>(sign * entry.code[2]);
        }
    }
    // The moving output pointer now addresses the start of plane 1.
    auto *const scales_out = out + 2 * elements;
    for (unsigned p = 0; p < planes; ++p) {
        std::array<float, slot_bytes / sizeof(float)> slot;
        slot.fill(maxima[p]);
        std::memcpy(scales_out + p * slot_bytes, slot.data(), sizeof(slot));
    }
    return K2RT_OK;
}


#include "pack_fast.inc"

bool validate_views(void *const ptrs[24], size_t activation, size_t weights, size_t product) {
    std::array<Span, 24> ranges{};
    for (size_t i = 0; i < ranges.size(); ++i) {
        const size_t bytes = i < 3 ? activation : i >= 6 && i < 9 ? weights :
                             i >= 12 && i < 18 ? product : slot_bytes;
        auto &current = ranges[i];
        if (!span(ptrs[i], bytes, current) || current.begin % slot_bytes ||
            (current.begin >> 32) != ((current.end - 1) >> 32)) return false;
        for (size_t j = 0; j < i; ++j) if (overlap(current, ranges[j])) return false;
    }
    return true;
}
}

extern "C" int kl1m_pack3(const void *raw, size_t raw_bytes, uint32_t n, uint32_t k, uint32_t count,
                           void *out, size_t out_bytes) {
    if (count != planes || !weight_shape(n, k)) return K2RT_INVALID;
    const size_t elements = size_t(n) * k, packed = planes * (elements + slot_bytes);
    Span in_span{}, out_span{};
    if (raw_bytes != elements / block_codes * block_bytes || out_bytes < packed ||
        !span(raw, raw_bytes, in_span) || !span(out, packed, out_span) || overlap(in_span, out_span))
        return K2RT_INVALID;
    try {
        return pack3_fast(static_cast<const uint8_t *>(raw), raw_bytes, elements, static_cast<int8_t *>(out));
    } catch (const std::bad_alloc &) {
        return K2RT_NOMEM;
    } catch (...) {
        return K2RT_BACKEND;
    }
}

extern "C" int kl1m_run6(void *context, void *stream, uint32_t m, uint32_t n, uint32_t k,
                          void *const ptrs[24]) {
    const size_t activation = size_t(m) * k, outputs = size_t(m) * n;
    if (!context || !stream || !ptrs || !m || m % 32 || !weight_shape(n, k) ||
        activation > max_index || outputs > max_index ||
        !validate_views(ptrs, activation, size_t(n) * k, outputs * sizeof(float))) return K2RT_INVALID;
    void *leading[16] = {ptrs[0], ptrs[1], ptrs[3], ptrs[4], ptrs[6], ptrs[7], ptrs[9], ptrs[10],
                         ptrs[12], ptrs[13], ptrs[14], ptrs[15], ptrs[18], ptrs[19], ptrs[20], ptrs[21]};
    int rc = kl1m_run(context, stream, m, n, k, 4, leading);
    if (rc) return rc;
    void *cross[16] = {};
    cross[0] = ptrs[0]; cross[2] = ptrs[3]; cross[4] = ptrs[8]; cross[6] = ptrs[11];
    cross[8] = ptrs[16]; cross[12] = ptrs[22];
    rc = kl1m_run(context, stream, m, n, k, 1, cross);
    if (rc) return rc;
    cross[0] = ptrs[2]; cross[2] = ptrs[5]; cross[4] = ptrs[6]; cross[6] = ptrs[9];
    cross[8] = ptrs[17]; cross[12] = ptrs[23];
    return kl1m_run(context, stream, m, n, k, 1, cross);
}
