// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <limits>
#include <type_traits>

namespace lease_bounds {
// open_device has zero staging capacities. X is the first and lowest
// aligned lease of this arena. Neither the prefix nor the backing size
// is extended by acquiring a root. Include the entire first guard.
constexpr bool covers(std::uint64_t x,std::uint64_t bytes,std::uint64_t capacity){
    constexpr std::uint64_t g=256;
    constexpr auto last=std::numeric_limits<std::uint64_t>::max();
    if(x<=g || x%g || bytes==0 || bytes%g || capacity%g || capacity<=2*g ||
       bytes>capacity-2*g)return false;
    const auto begin=x-g;
    return capacity<=last-begin && ((begin^(begin+capacity-1))>>32)==0;
}
} // namespace lease_bounds
