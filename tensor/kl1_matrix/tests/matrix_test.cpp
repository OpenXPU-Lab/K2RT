#include "../matrix_c.h"
#include "../../../include/k2rt.h"
#include <xpu/xdnn.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {
namespace xdnn = baidu::xpu::api;

std::vector<float> decode_q8(const std::vector<uint8_t> &raw) {
    std::vector<float> weights;
    for (size_t block = 0; block < raw.size(); block += 34) {
        const unsigned bits = raw[block] + 256 * unsigned(raw[block + 1]);
        const int exponent = (bits / 1024) % 32;
        const float fraction = float(bits % 1024) / 1024;
        float scale = exponent ? std::ldexp(1 + fraction, exponent - 15) : std::ldexp(fraction, -14);
        if (bits >= 32768) scale = -scale;
        for (size_t i = 2; i < 34; ++i) {
            const int code = raw[block + i];
            weights.push_back(scale * (code < 128 ? code : code - 256));
        }
    }
    return weights;
}

void check_pack(const std::vector<uint8_t> &raw, uint32_t n, uint32_t k, uint32_t planes) {
    const auto weights = decode_q8(raw);
    const size_t elements = weights.size();
    std::vector<int8_t> packed(planes * (elements + 64) + 64, -128);
    assert(kl1m_pack(raw.data(), raw.size(), n, k, planes, packed.data(), packed.size()) == K2RT_OK);
    const auto scale_slot = [&](unsigned plane, float peak) {
        for (size_t lane = 0; lane < 16; ++lane) {
            float actual;
            std::memcpy(&actual, packed.data() + planes * elements + plane * 64 + lane * 4, 4);
            assert(actual == peak);
        }
    };
    float max_weight = 0;
    for (const float value : weights) max_weight = std::max(max_weight, std::abs(value));
    if (max_weight == 0) max_weight = 1;
    const double scale = double(max_weight) / 127;
    double max_residual = 0;
    std::vector<double> residuals(elements);
    for (size_t i = 0; i < elements; ++i) {
        const auto high = std::lround(weights[i] / scale);
        assert(packed[i] == high);
        residuals[i] = weights[i] - high * scale;
        max_residual = std::max(max_residual, std::abs(residuals[i]));
    }
    scale_slot(0, max_weight);
    if (planes == 2) {
        float rounded_peak = static_cast<float>(max_residual);
        if (rounded_peak < max_residual)
            rounded_peak = std::nextafter(rounded_peak, std::numeric_limits<float>::infinity());
        if (rounded_peak == 0) rounded_peak = 1;
        scale_slot(1, rounded_peak);
        const double residual_step = double(rounded_peak) / 127;
        for (size_t i = 0; i < elements; ++i)
            assert(packed[elements + i] == std::lround(residuals[i] / residual_step));
    }
    const auto guard = packed.end() - 64;
    assert(std::all_of(guard, packed.end(), [](int8_t value) { return value == -128; }));
}

void check_pack_cases() {
    constexpr uint32_t n = 256, k = 128;
    std::vector<uint8_t> raw(n * k / 32 * 34);
    std::mt19937 random(97317);
    for (size_t i = 0; i < raw.size(); i += 34) {
        const uint16_t bits = uint16_t(random() % 0x7c00) | (random() & 0x8000);
        raw[i] = uint8_t(bits);
        raw[i + 1] = uint8_t(bits >> 8);
        for (size_t j = 2; j < 34; ++j) raw[i + j] = uint8_t(random());
    }
    // Signed source code -128, smallest subnormal, negative subnormal, and negative zero.
    raw[0] = raw[34] = 1;
    raw[1] = 0;
    raw[35] = raw[69] = 0x80;
    raw[68] = 0;
    raw[2] = raw[36] = raw[70] = 128;
    check_pack(raw, n, k, 1);
    check_pack(raw, n, k, 2);
    std::fill(raw.begin(), raw.end(), uint8_t(0));
    check_pack(raw, n, k, 2);

    std::vector<uint8_t> out(2 * (n * k + 64), 0xca);
    assert(kl1m_pack(raw.data(), raw.size(), n, k, 2, out.data(), out.size() - 1) == K2RT_INVALID);
    assert(kl1m_pack(raw.data(), raw.size() - 1, n, k, 2, out.data(), out.size()) == K2RT_INVALID);
    assert(kl1m_pack(raw.data(), raw.size(), n, k, 2, raw.data(), out.size()) == K2RT_INVALID);
    assert(kl1m_pack(raw.data(), raw.size(), n, k, 3, out.data(), out.size()) == K2RT_INVALID);
    raw[raw.size() - 33] = 0x7c;
    assert(kl1m_pack(raw.data(), raw.size(), n, k, 2, out.data(), out.size()) == K2RT_INVALID);
    assert(std::all_of(out.begin(), out.end(), [](uint8_t value) { return value == 0xca; }));
}

void check_submit() {
    // These deliberately unmapped views catch any host dereference by the wrapper.
    std::array<void *, 16> ptrs;
    for (size_t i = 0; i < ptrs.size(); ++i)
        ptrs[i] = reinterpret_cast<void *>((uint64_t(i + 16) << 32) + 64);
    const auto original = ptrs;
    int stream_id = 0, wrong_stream_id = 0;
    void *ctx = nullptr;
    assert(kl1m_open(nullptr, &ctx) == K2RT_INVALID && !ctx);
    assert(kl1m_open(&stream_id, &ctx) == K2RT_OK && ctx);
    for (const uint32_t terms : {1u, 3u, 4u}) {
        ptrs = original;
        if (terms == 1) for (unsigned index : {1u, 3u, 5u, 7u}) ptrs[index] = nullptr;
        for (uint32_t i = terms; i < 4; ++i) ptrs[8 + i] = ptrs[12 + i] = nullptr;
        xdnn::count = 0;
        assert(kl1m_run(ctx, &stream_id, 32, 130560, 8192, terms, ptrs.data()) == K2RT_OK);
        assert(xdnn::count == terms);
        for (uint32_t i = 0; i < terms; ++i) {
            const auto &call = xdnn::calls[i];
            const unsigned a = i / 2, w = i % 2;
            const std::array<const void *, 6> expected{
                ptrs[a], ptrs[4 + w], ptrs[8 + i], ptrs[2 + a], ptrs[6 + w], ptrs[12 + i]};
            const std::array<int64_t, 3> shape{32, 130560, 8192};
            assert(call.shape == shape && call.pointers == expected);
        }
    }
    ptrs = original;
    xdnn::count = 0;
    xdnn::fail_at = 2;
    assert(kl1m_run(ctx, &stream_id, 32, 256, 128, 4, ptrs.data()) == 77 && xdnn::count == 2);
    xdnn::count = xdnn::fail_at = 0;
    assert(kl1m_run(ctx, &wrong_stream_id, 32, 256, 128, 4, ptrs.data()) == K2RT_OWNER);
    assert(kl1m_run(ctx, &stream_id, 33, 256, 128, 4, ptrs.data()) == K2RT_INVALID);
    assert(kl1m_run(ctx, &stream_id, 32, 256, 129, 4, ptrs.data()) == K2RT_INVALID);
    assert(kl1m_run(ctx, &stream_id, 32, 256, 133152, 4, ptrs.data()) == K2RT_INVALID);
    assert(kl1m_run(ctx, &stream_id, 32, 262144, 8192, 4, ptrs.data()) == K2RT_INVALID);
    assert(kl1m_run(ctx, &stream_id, 32, 256, 128, 2, ptrs.data()) == K2RT_INVALID);
    ptrs[8] = ptrs[0];
    assert(kl1m_run(ctx, &stream_id, 32, 256, 128, 4, ptrs.data()) == K2RT_INVALID);
    ptrs = original;
    ptrs[4] = reinterpret_cast<void *>(0x1fffffffc0ULL);
    assert(kl1m_run(ctx, &stream_id, 32, 256, 128, 4, ptrs.data()) == K2RT_INVALID);
    ptrs = original;
    ptrs[6] = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(ptrs[6]) + 16);
    assert(kl1m_run(ctx, &stream_id, 32, 256, 128, 4, ptrs.data()) == K2RT_INVALID);
    assert(xdnn::count == 0);
    assert(kl1m_destroy(ctx) == K2RT_OK);
}
}

int main() {
    check_pack_cases();
    check_submit();
    std::puts("KL1 matrix host checks passed");
}
