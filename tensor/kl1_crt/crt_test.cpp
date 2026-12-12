#include "integer_crt.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>

namespace {
namespace crt = k2rt::kl1_crt;

void plan_bounds() {
    assert(crt::code_limit(128) == 127 && crt::code_limit(2048) == 90 &&
           crt::code_limit(6144) == 52 && crt::code_limit(8192) == 45);
    std::mt19937 random(0x29a36dd1);
    for (unsigned k = 128; k <= 8192; k += 128) {
        const crt::Plan plan(k);
        const int32_t bound = int32_t(k * 128 * 128);
        assert(plan.product > 2u * bound && plan.product <= INT32_MAX);
        for (const auto &factor : plan.factors) {
            const int magnitude = factor.modulus / 2;
            assert(magnitude <= crt::code_limit(k));
            assert(k * magnitude * magnitude <= crt::fp32_integer_limit);
            const auto codes = crt::code_table(factor.modulus);
            for (int source = -128; source <= 127; ++source) {
                const int mapped = codes[uint8_t(source)];
                assert(std::abs(mapped) <= magnitude && (source - mapped) % factor.modulus == 0);
            }
        }
        for (unsigned trial = 0; trial < 512; ++trial) {
            const int32_t expected = trial < 2 ? (trial ? -bound : bound) :
                int32_t(random() % (2u * bound + 1)) - bound;
            uint32_t combined = 0;
            for (const auto &factor : plan.factors)
                combined = factor.extend(combined, expected % factor.modulus);
            assert(plan.signed_value(combined) == expected);
        }
    }
}

void dot_products() {
    std::mt19937 random(0x15041217);
    constexpr unsigned max_k = 8192;
    std::array<std::array<int8_t, max_k>, 4> a{}, b{};
    for (size_t row = 0; row < a.size(); ++row) {
        for (size_t col = 0; col < max_k; ++col) {
            a[row][col] = row ? int(random() % 256) - 128 : -128;
            b[row][col] = row ? int(random() % 256) - 128 : -128;
        }
    }
    for (const unsigned k : {128u, 2048u, 6144u, max_k}) {
        const crt::Plan plan(k);
        for (const auto &x : a) {
            for (const auto &w : b) {
                int32_t reference = 0;
                for (unsigned i = 0; i < k; ++i) reference += int(x[i]) * w[i];
                uint32_t reconstructed = 0;
                for (const auto &factor : plan.factors) {
                    const auto table = crt::code_table(factor.modulus);
                    int32_t residue = 0;
                    for (unsigned i = 0; i < k; ++i) residue += int(table[uint8_t(x[i])]) * table[uint8_t(w[i])];
                    const float device_model = residue;
                    assert(std::lround(device_model) == residue);
                    reconstructed = factor.extend(reconstructed, int32_t(std::lround(device_model)));
                }
                assert(plan.signed_value(reconstructed) == reference);
            }
        }
    }
}
}

int main() {
    plan_bounds();
    dot_products();
    std::puts("KL1 integer CRT host checks passed");
}
