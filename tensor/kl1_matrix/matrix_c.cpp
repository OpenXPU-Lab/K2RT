#include "matrix_c.h"
#include "../../include/k2rt.h"
#include "../xdnn/int8_fc.h"
#include <xpu/runtime.h>

#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

namespace {
namespace xdnn = baidu::xpu::api;

constexpr uint32_t dimension_alignment = 32;
constexpr size_t slot_bytes = 64;
constexpr size_t block_codes = 32;
constexpr size_t block_bytes = 34;
constexpr unsigned finite_half_count = 0x7c00;
constexpr int8_t seen_code = -128;
constexpr uint64_t matrix_index_max = std::numeric_limits<int32_t>::max();
constexpr uint32_t dot_k_max = matrix_index_max / (127 * 127);
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
static_assert(sizeof(uintptr_t) == 8 && sizeof(size_t) == 8);

bool aligned_dimension(uint32_t value) {
    return value > 0 && value % dimension_alignment == 0;
}

bool weight_elements(uint32_t n, uint32_t k, size_t &elements) {
    if (!aligned_dimension(n) || !aligned_dimension(k) || k > dot_k_max)
        return false;
    elements = size_t(n) * k;
    return elements <= matrix_index_max;
}

struct AddressRange {
    uintptr_t begin, end;
};

bool address_range(const void *pointer, size_t bytes, AddressRange &range) {
    const auto start = reinterpret_cast<uintptr_t>(pointer);
    if (!start || !bytes || bytes > std::numeric_limits<uintptr_t>::max() - start)
        return false;
    range = {start, start + bytes};
    return true;
}

bool overlaps(AddressRange a, AddressRange b) {
    return a.begin < b.end && b.begin < a.end;
}

bool device_ranges(void *const ptrs[16], const std::array<size_t, 16> &sizes) {
    std::array<AddressRange, 16> ranges{};
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (!sizes[i]) continue;
        auto &range = ranges[i];
        if (!address_range(ptrs[i], sizes[i], range) || range.begin % slot_bytes ||
            (range.begin >> 32) != ((range.end - 1) >> 32))
            return false;
        for (size_t j = 0; j < i; ++j)
            if (sizes[j] && overlaps(range, ranges[j])) return false;
    }
    return true;
}

uint16_t half_bits(const uint8_t *block) {
    return uint16_t(block[0] | (unsigned(block[1]) << 8));
}

double positive_half(uint16_t bits) {
    const unsigned exponent = bits >> 10;
    const unsigned fraction = bits & 1023;
    return std::ldexp(double((exponent ? 1024 : 0) + fraction),
                      exponent ? int(exponent) - 25 : -24);
}

unsigned code_magnitude(unsigned byte) {
    return byte <= 128 ? byte : 256 - byte;
}

// Q8_0 values are determined by 16 scale bits and an 8-bit code. Work on
// magnitudes and restore the sign only when writing the output planes.
// The codebook is bounded by the source format, independent of the matrix size.
struct PlaneCodes {
    int8_t high, low;
};
using HalfCodes = std::array<PlaneCodes, 129>;

int8_t quantize(double value, double step) {
    return static_cast<int8_t>(std::lround(value / step));
}

void store_maximum(int8_t *out, float maximum) {
    std::array<float, slot_bytes / sizeof(float)> slot;
    slot.fill(maximum);
    std::memcpy(out, slot.data(), sizeof(slot));
}

template<bool dual>
void write_planes(const uint8_t *source, const uint8_t *end, int8_t *high,
                  size_t elements, const std::vector<HalfCodes> &codebook) {
    int8_t *low = high + elements;
    for (; source != end; source += block_bytes, high += block_codes) {
        const auto bits = half_bits(source);
        const auto &table = codebook[bits & 0x7fff];
        for (size_t i = 0; i < block_codes; ++i) {
            const unsigned code = source[2 + i];
            const bool negative = ((code ^ (bits >> 8)) & 0x80) != 0;
            const auto encoded = table[code_magnitude(code)];
            high[i] = negative ? -encoded.high : encoded.high;
            if constexpr (dual) low[i] = negative ? -encoded.low : encoded.low;
        }
        if constexpr (dual) low += block_codes;
    }
}

int pack(const uint8_t *source, size_t bytes, size_t elements, bool dual, int8_t *out) {
    std::vector<HalfCodes> codebook(finite_half_count);
    std::array<bool, finite_half_count> present{};
    std::vector<uint16_t> scales;
    scales.reserve(finite_half_count);
    const auto *end = source + bytes;
    for (auto *block = source; block != end; block += block_bytes) {
        const auto bits = half_bits(block) & 0x7fff;
        if (unsigned(bits) >= finite_half_count) return K2RT_INVALID;
        if (!present[bits]) {
            scales.push_back(static_cast<uint16_t>(bits));
            present[bits] = true;
        }
        auto &table = codebook[bits];
        for (size_t i = 0; i < block_codes; ++i)
            table[code_magnitude(block[2 + i])].low = seen_code;
    }

    // A decoded FP16 scale times an INT8 code is exactly representable in FP32.
    float peak = 0.0f;
    for (const uint16_t bits : scales) {
        const auto &table = codebook[bits];
        for (unsigned magnitude = 128; magnitude > 0; --magnitude) {
            if (table[magnitude].low != seen_code) continue;
            const float value = static_cast<float>(magnitude * positive_half(bits));
            if (peak < value) peak = value;
            break;
        }
    }
    if (peak == 0.0f) peak = 1.0f;
    const double high_step = double(peak) / 127.0;
    double peak_residual = 0.0;
    for (const uint16_t bits : scales) {
        const double scale = positive_half(bits);
        auto &table = codebook[bits];
        for (unsigned magnitude = 1; magnitude < table.size(); ++magnitude) {
            auto &entry = table[magnitude];
            if (entry.low != seen_code) continue;
            const double value = magnitude * scale;
            entry.high = quantize(value, high_step);
            if (dual) {
                const double residual = std::abs(value - entry.high * high_step);
                if (peak_residual < residual) peak_residual = residual;
            }
        }
    }

    float low_peak = static_cast<float>(peak_residual);
    if (dual) {
        if (double(low_peak) < peak_residual)
            low_peak = std::nextafter(low_peak, std::numeric_limits<float>::infinity());
        if (low_peak == 0.0f) low_peak = 1.0f;
        const double low_step = double(low_peak) / 127.0;
        for (const uint16_t bits : scales) {
            const double scale = positive_half(bits);
            auto &table = codebook[bits];
            table[0].low = 0;
            for (unsigned magnitude = 1; magnitude < table.size(); ++magnitude) {
                auto &entry = table[magnitude];
                if (entry.low != seen_code) continue;
                const double residual = magnitude * scale - entry.high * high_step;
                entry.low = quantize(residual, low_step);
            }
        }
        write_planes<true>(source, end, out, elements, codebook);
        store_maximum(out + 2 * elements, peak);
        store_maximum(out + 2 * elements + slot_bytes, low_peak);
    } else {
        write_planes<false>(source, end, out, elements, codebook);
        store_maximum(out + elements, peak);
    }
    return K2RT_OK;
}
#if defined(K2RT_ENABLE_FAST_DUAL) && K2RT_ENABLE_FAST_DUAL
#include "fast_dual.inc"
#endif
}  // namespace

extern "C" int kl1m_open(void *stream, void **context) {
    if (!stream || !context) return K2RT_INVALID;
    const auto xre_stream = static_cast<XPUStream>(stream);
    xdnn::Context *ctx = nullptr;
    int rc = K2RT_UNSUPPORTED;
    try {
        ctx = xdnn::create_context();
        if (!ctx) return K2RT_BACKEND;
        if (ctx->dev().type() == xdnn::kXPU1 && ctx->max_ptr_size() == 4) {
            ctx->set_stream(xre_stream, false);
            rc = ctx->set_ncluster(1);
            if (!rc) rc = ctx->set_nsdnn(4);
            if (!rc && (ctx->get_stream() != xre_stream || ctx->ncluster() != 1 || ctx->nsdnn() != 4))
                rc = K2RT_UNSUPPORTED;
        }
        if (!rc) {
            *context = ctx;
            return K2RT_OK;
        }
    } catch (const std::bad_alloc &) {
        rc = K2RT_NOMEM;
    } catch (...) {
        rc = K2RT_BACKEND;
    }
    if (ctx) {
        try { xdnn::destroy_context(ctx); }
        catch (...) { return K2RT_RELEASE; }
    }
    return rc;
}

extern "C" int kl1m_destroy(void *context) {
    if (!context) return K2RT_INVALID;
    try {
        auto *ctx = static_cast<xdnn::Context *>(context);
        ctx->set_stream(nullptr, false);
        xdnn::destroy_context(ctx);
        return K2RT_OK;
    } catch (...) {
        return K2RT_RELEASE;
    }
}

extern "C" int kl1m_run(void *context, void *stream, uint32_t m, uint32_t n, uint32_t k,
                         uint32_t terms, void *const ptrs[16]) {
    if (!context || !stream || !ptrs || (terms != 1 && terms != 3 && terms != 4))
        return K2RT_INVALID;
    size_t w_elements = 0;
    const size_t x_elements = size_t(m) * k, y_elements = size_t(m) * n;
    if (!aligned_dimension(m) || !weight_elements(n, k, w_elements) ||
        x_elements > matrix_index_max || y_elements > matrix_index_max)
        return K2RT_INVALID;

    std::array<size_t, 16> sizes{};
    const size_t planes = terms == 1 ? 1 : 2;
    for (size_t i = 0; i < planes; ++i) {
        sizes[i] = x_elements;
        sizes[2 + i] = slot_bytes;
        sizes[4 + i] = w_elements;
        sizes[6 + i] = slot_bytes;
    }
    for (size_t i = 0; i < terms; ++i) {
        sizes[8 + i] = y_elements * sizeof(float);
        sizes[12 + i] = slot_bytes;
    }
    if (!device_ranges(ptrs, sizes)) return K2RT_INVALID;

    auto *ctx = static_cast<xdnn::Context *>(context);
    const auto xre_stream = static_cast<XPUStream>(stream);
    try {
        if (ctx->get_stream() != xre_stream) return K2RT_OWNER;
        for (uint32_t term = 0; term < terms; ++term) {
            const unsigned a = term / 2, w = term % 2;
            const int rc = k2rt_xdnn_fc_i8(ctx, int(m), int(n), int(k),
                static_cast<const int8_t *>(ptrs[a]), static_cast<const int8_t *>(ptrs[4 + w]),
                static_cast<float *>(ptrs[8 + term]), static_cast<const float *>(ptrs[2 + a]),
                static_cast<const float *>(ptrs[6 + w]), static_cast<float *>(ptrs[12 + term]));
            if (rc) return rc;
            if (ctx->get_stream() != xre_stream) return K2RT_OWNER;
        }
        return K2RT_OK;
    } catch (...) {
        return K2RT_BACKEND;
    }
}

extern "C" int kl1m_pack(const void *raw, size_t raw_bytes, uint32_t n, uint32_t k,
                          uint32_t planes, void *out, size_t out_bytes) {
    size_t elements = 0;
    if ((planes != 1 && planes != 2) || !weight_elements(n, k, elements)) return K2RT_INVALID;
    const size_t packed_bytes = planes * (elements + slot_bytes);
    if (raw_bytes != elements / block_codes * block_bytes || out_bytes < packed_bytes)
        return K2RT_INVALID;
    AddressRange input{}, output{};
    if (!address_range(raw, raw_bytes, input) || !address_range(out, packed_bytes, output) ||
        overlaps(input, output)) return K2RT_INVALID;
    try {
#if defined(K2RT_ENABLE_FAST_DUAL) && K2RT_ENABLE_FAST_DUAL
        if (planes == 2) {
            try {
                const int rc = pack_dual_fast(static_cast<const uint8_t *>(raw), raw_bytes, elements,
                                              static_cast<int8_t *>(out));
                if (rc != K2RT_UNSUPPORTED) return rc;
            } catch (const std::bad_alloc &) {
                // No output was written. Retry with the reference's bounded workspace.
            }
        }
#endif
        return pack(static_cast<const uint8_t *>(raw), raw_bytes, elements, planes == 2, static_cast<int8_t *>(out));
    } catch (const std::bad_alloc &) {
        return K2RT_NOMEM;
    } catch (...) {
        return K2RT_BACKEND;
    }
}
