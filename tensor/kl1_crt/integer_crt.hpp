#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace k2rt::kl1_crt {
constexpr int32_t fp32_integer_limit = 1 << 24;

inline int code_limit(unsigned k) {
    if (!k || k > 8192) throw std::invalid_argument("CRT K range");
    int limit = 127;
    while (uint64_t(limit * limit) * k > fp32_integer_limit) --limit;
    return limit;
}

inline int positive_mod(int x, int prime) {
    const int rem = x % prime;
    return rem < 0 ? rem + prime : rem;
}

inline std::array<int8_t, 256> code_table(int prime) {
    std::array<int8_t, 256> table{};
    for (int x = -128; x <= 127; ++x) {
        const int rem = positive_mod(x, prime);
        table[uint8_t(x)] = static_cast<int8_t>(rem > prime / 2 ? rem - prime : rem);
    }
    return table;
}

inline bool is_prime(int p) {
    if (p < 2) return false;
    for (int i = 2; i * i <= p; ++i) if (p % i == 0) return false;
    return true;
}

struct Factor {
    int modulus;
    uint32_t prefix;
    int inverse;

    uint32_t extend(uint32_t current, int32_t dot) const {
        const int difference = dot % modulus - static_cast<int>(current % modulus);
        const int digit = positive_mod(difference * inverse, modulus);
        return current + prefix * static_cast<uint32_t>(digit);
    }
};

struct Plan {
    uint32_t product = 1;
    std::vector<Factor> factors;

    explicit Plan(unsigned k) {
        const int max_prime = 2 * code_limit(k) + 1;
        // Original int8 operands may include -128, even though the centered
        // residues never use -128. Cover the entire signed dot range.
        const uint64_t twice_dot_bound = 2 * uint64_t(k) * 128 * 128;
        std::vector<int> primes;
        for (int candidate = max_prime; candidate >= 3; candidate -= 2)
            if (is_prime(candidate)) primes.push_back(candidate);
        for (size_t i = 0; product <= twice_dot_bound && i < primes.size(); ++i) {
            int prime = primes[i];
            if (uint64_t(product) * prime > twice_dot_bound) {
                // A smaller last modulus keeps reconstruction intermediates
                // in signed 32 bits for all admitted profiles.
                for (size_t j = primes.size(); j > i; --j) {
                    if (uint64_t(product) * primes[j - 1] <= twice_dot_bound) continue;
                    prime = primes[j - 1];
                    break;
                }
            }
            int inverse = 1;
            while ((product % prime * inverse) % prime != 1) ++inverse;
            if (uint64_t(product) * prime > std::numeric_limits<int32_t>::max())
                throw std::invalid_argument("CRT signed-32 product bound");
            factors.push_back({prime, product, inverse});
            product *= prime;
        }
        if (product <= twice_dot_bound) throw std::invalid_argument("insufficient CRT moduli");
    }

    int32_t signed_value(uint32_t value) const {
        return int32_t(value) - (value > product / 2 ? int32_t(product) : 0);
    }
};
}
