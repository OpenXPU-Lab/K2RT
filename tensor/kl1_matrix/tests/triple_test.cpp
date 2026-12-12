#include "../triple_c.h"
#include "../matrix_c.h"
#include "../../../include/k2rt.h"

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
struct Call {
    uint32_t count;
    std::array<void *, 16> views;
};
std::array<Call, 3> calls{};
unsigned count = 0, fail_at = 0;
}

extern "C" int kl1m_run(void *context, void *stream, uint32_t m, uint32_t n, uint32_t k,
                         uint32_t terms, void *const ptrs[16]) {
    assert(context && stream && m == 32 && n == 256 && k == 128);
    auto &call = calls.at(count++);
    call.count = terms;
    std::copy(ptrs, ptrs + call.views.size(), call.views.begin());
    return count == fail_at ? 77 : 0;
}

namespace {
void check_dispatch() {
    int context = 0, stream = 0;
    std::array<void *, 24> p;
    for (size_t i = 0; i < p.size(); ++i) p[i] = reinterpret_cast<void *>((uint64_t(i + 1) << 32) + 64);
    assert(kl1m_run6(&context, &stream, 32, 256, 128, p.data()) == K2RT_OK);
    assert(count == 3 && calls[0].count == 4 && calls[1].count == 1 && calls[2].count == 1);
    constexpr std::array<unsigned, 16> leading{0, 1, 3, 4, 6, 7, 9, 10, 12, 13, 14, 15, 18, 19, 20, 21};
    for (size_t i = 0; i < leading.size(); ++i) assert(calls[0].views[i] == p[leading[i]]);
    const std::array<unsigned, 6> slots{0, 2, 4, 6, 8, 12};
    const std::array<unsigned, 6> cross1{0, 3, 8, 11, 16, 22}, cross2{2, 5, 6, 9, 17, 23};
    for (size_t i = 0; i < slots.size(); ++i) {
        assert(calls[1].views[slots[i]] == p[cross1[i]]);
        assert(calls[2].views[slots[i]] == p[cross2[i]]);
    }
    count = 0;
    fail_at = 2;
    assert(kl1m_run6(&context, &stream, 32, 256, 128, p.data()) == 77 && count == 2);
    count = 0;
    p[17] = p[12];
    assert(kl1m_run6(&context, &stream, 32, 256, 128, p.data()) == K2RT_INVALID && count == 0);
}

void check_pack() {
    constexpr unsigned n = 256, k = 128;
    constexpr size_t elements = size_t(n) * k, packed_size = 3 * (elements + 64);
    std::vector<uint8_t> raw(elements / 32 * 34);
    std::vector<double> residual(elements);
    std::mt19937 random(553901);
    for (size_t block = 0; block < elements / 32; ++block) {
        const uint16_t bits = block == 0 ? 1 : uint16_t(random() % 0x7c00) | (random() & 0x8000);
        raw[block * 34] = uint8_t(bits);
        raw[block * 34 + 1] = uint8_t(bits >> 8);
        const unsigned exponent = (bits >> 10) & 31;
        const unsigned fraction = bits & 1023;
        const double sign = bits & 0x8000 ? -1 : 1;
        const double scale = exponent ? std::ldexp(sign * (1 + double(fraction) / 1024), int(exponent) - 15) :
                                       std::ldexp(sign * fraction, -24);
        for (size_t col = 0; col < 32; ++col) {
            const int encoded = block == 0 ? 128 : uint8_t(random());
            raw[block * 34 + 2 + col] = uint8_t(encoded);
            residual[block * 32 + col] = (encoded >= 128 ? encoded - 256 : encoded) * scale;
        }
    }
    std::vector<int8_t> out(packed_size + 64, -128);
    assert(kl1m_pack3(raw.data(), raw.size(), n, k, 3, out.data(), out.size()) == K2RT_OK);
    std::array<double, 3> squared{};
    double unnormalized = 0;
    float previous_step = 0;
    for (unsigned p = 0; p < 3; ++p) {
        double absmax = 0;
        for (const auto value : residual) absmax = std::max(absmax, std::abs(value));
        float reported = static_cast<float>(absmax);
        if (reported < absmax) reported = std::nextafter(reported, std::numeric_limits<float>::infinity());
        if (reported == 0) reported = 1.0f;
        for (unsigned lane = 0; lane < 16; ++lane) {
            float maximum;
            std::memcpy(&maximum, out.data() + 3 * elements + p * 64 + lane * sizeof(float), sizeof(float));
            assert(maximum == reported);
        }
        const float step = reported / 127.0f;
        for (size_t i = 0; i < elements; ++i) {
            const long q = std::lround(residual[i] / step);
            assert(out[p * elements + i] == q);
            if (p == 2) {
                const auto bad = residual[i] - std::lround(residual[i] / previous_step) * double(previous_step);
                unnormalized += bad * bad;
            }
            residual[i] -= q * double(step);
            squared[p] += residual[i] * residual[i];
        }
        previous_step = step;
    }
    assert(squared[1] > squared[2] * 100 && unnormalized > squared[2] * 100);
    assert(std::all_of(out.begin() + packed_size, out.end(), [](int8_t v) { return v == -128; }));
    std::printf("triple pack residual L2 after 2=%g after 3=%g unnormalized third=%g\n",
                std::sqrt(squared[1]), std::sqrt(squared[2]), std::sqrt(unnormalized));
    std::fill(out.begin(), out.end(), -128);
    assert(kl1m_pack3(raw.data(), raw.size() - 1, n, k, 3, out.data(), out.size()) == K2RT_INVALID);
    assert(kl1m_pack3(raw.data(), raw.size(), n, k, 2, out.data(), out.size()) == K2RT_INVALID);
    assert(kl1m_pack3(raw.data(), raw.size(), n, k, 3, out.data(), packed_size - 1) == K2RT_INVALID);
    raw.back() = 0;
    raw[raw.size() - 33] = 0xfc;
    assert(kl1m_pack3(raw.data(), raw.size(), n, k, 3, out.data(), out.size()) == K2RT_INVALID);
    assert(std::all_of(out.begin(), out.end(), [](int8_t v) { return v == -128; }));
}
}

int main() {
    check_dispatch();
    check_pack();
    std::puts("KL1 triple matrix host checks passed");
}
