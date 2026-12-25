#pragma once

#include "device_contract.h"
#include "integer_crt.hpp"

namespace k2rt::kl1_crt {

inline k2rt_crt_device::Plan device_plan(const Plan &crt, unsigned k) {
    if (crt.factors.empty() || crt.factors.size() > k2rt_crt_device::max_factors)
        throw std::invalid_argument("device CRT factor count");
    k2rt_crt_device::Plan wire{};
    wire.count = static_cast<unsigned>(crt.factors.size());
    wire.product = crt.product;
    wire.dot_bound = k * 128 * 128;
    wire.k = k;
    for (size_t i = 0; i < crt.factors.size(); ++i) {
        const auto &factor = crt.factors[i];
        const unsigned p = static_cast<unsigned>(factor.modulus);
        wire.factors[i] = {p, factor.prefix, static_cast<unsigned>(factor.inverse),
                           static_cast<unsigned>((uint64_t(1) << 32) / p), k * (p / 2) * (p / 2)};
    }
    return wire;
}
}
