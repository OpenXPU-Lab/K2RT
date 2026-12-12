// SPDX-License-Identifier: Apache-2.0
// Host-only C ABI for the separately supplied MIT kunlunK200_lib CPU packer.
#include <kunlun/k200.h>
#include <cstdlib>
#include <limits>

// The upstream generic runtime defines this calculation. Provide the same
// bounded 256-byte alignment locally so the CPU packer has no runtime dependency.
std::size_t kunlun::aligned(std::size_t bytes) {
    constexpr std::size_t padding = 255;
    if (bytes > std::numeric_limits<std::size_t>::max() - padding)
        std::abort();
    return (bytes + padding) & ~padding;
}

extern "C" __attribute__((visibility("default")))
std::size_t k2rt_reuse13_q4_size(int k, int n) {
    return kunlun::native_q4_size(k, n);
}

extern "C" __attribute__((visibility("default")))
int k2rt_reuse13_q4_pack(void *out, std::size_t out_bytes, const void *in,
                         std::size_t in_bytes, int k, int n) {
    if (!kunlun::native_q4_layout_supported(k, n) ||
        in_bytes != std::size_t(n) * std::size_t(k / 32) * 18)
        return 0;
    return kunlun::pack_native_q4(out, out_bytes, in, k, n);
}
